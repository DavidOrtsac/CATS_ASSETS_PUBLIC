"""glTF 2.0 binary writer (used by core.write_asset).

Per asset file:
  root node  = asset name, holds the untagged meshes (one primitive per material)
  child node = one per Mesh.node tag, translation = Mesh.pivot, vertices stored relative to it
             (optional Mesh.extras dict -> the node's glTF extras, e.g. {"hidden": true} for default-hidden nodes)
  light node = KHR_lights_punctual, child of the root or of a tagged node
  UCX nodes  = optional collision hulls as extra scene roots (Unreal combined file)
Per primitive: POSITION, NORMAL, TEXCOORD_0 (material-tiled), TEXCOORD_1 (lightmap, 0..1,
non-overlapping per glTF mesh), COLOR_0 (baked AO, RGBA8 normalised) when an AO baker is given.
Optional, only when a plugin asks for them (files without them are unchanged):
  Mesh.COL (n,3) 0..1 per-vertex tint -> COLOR_0 (times the AO when both exist; no AO edge refinement then)
  Mesh.WIND (n,4) 0..1 per-vertex wind data -> custom attribute _WIND (RGBA8 normalised; no AO edge refinement then)
  Mesh.extras on an UNTAGGED mesh -> the root node's glTF extras (e.g. a destructible layout)
  MATS[name]["variants"] = {"VariantName": "M_Other", ...} -> KHR_materials_variants: the listed materials are
  written too and every primitive using M_name maps each variant to its material (condition / skin swaps)
"""
import math, os
import numpy as np
from core import merge, _Bin, _glb, F32, U16, U32

ALLOWED_EXT = ("KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_materials_sheen",
               "KHR_materials_clearcoat", "KHR_materials_specular", "KHR_materials_transmission",
               "KHR_materials_ior", "KHR_texture_transform", "KHR_materials_variants")
U8 = 5121


def _clean(m, tile):
    """Zero-area drop, normal repair, unit normals, tiled UV0 (same as the original writer)."""
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ar = np.linalg.norm(fn, axis=1)
    m.I = m.I[ar > 1e-12]; fn = fn[ar > 1e-12]
    L = np.linalg.norm(m.N, axis=1); bad = L < .5
    if bad.any():
        acc = np.zeros_like(m.P)
        for k in range(3): np.add.at(acc, m.I[:, k], fn)
        m.N[bad] = acc[bad]; L = np.linalg.norm(m.N, axis=1)
    m.N = m.N / np.maximum(L, 1e-12)[:, None]
    m.UV = m.UV / tile
    return m


def _textures_in(obj, tex):
    """Resolve file names in a gltf_ext payload: keys ending in 'Texture' with a str value, or a
    dict with a 'file' key, become textureInfo objects."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k.endswith("Texture") and isinstance(v, str): out[k] = tex(v)
            elif k.endswith("Texture") and isinstance(v, dict) and "file" in v:
                out[k] = {**tex(v["file"]), **{kk: _textures_in(vv, tex) for kk, vv in v.items() if kk != "file"}}
            else: out[k] = _textures_in(v, tex)
        return out
    if isinstance(obj, (list, tuple)): return [_textures_in(v, tex) for v in obj]
    return obj


def _tex_infos(mat):
    """All textureInfo dicts in a material (for KHR_texture_transform)."""
    found = []
    def walk(o, key=""):
        if isinstance(o, dict):
            if key.endswith("Texture") and "index" in o: found.append(o)
            for k, v in o.items(): walk(v, k)
        elif isinstance(o, list):
            for v in o: walk(v, key)
    walk(mat); return found


def material(mname, M, tex, used_ext):
    pbr = {"baseColorFactor": list(M.get("color", (1, 1, 1))) + [M.get("alpha", 1.0)],
           "metallicFactor": M.get("metal", 1.0 if "orm" in M else 0.0),
           "roughnessFactor": M.get("rough", 1.0 if "orm" in M else 0.6)}
    if "bc" in M: pbr["baseColorTexture"] = tex(M["bc"])
    if "mr" in M: pbr["metallicRoughnessTexture"] = tex(M["mr"])
    elif "orm" in M: pbr["metallicRoughnessTexture"] = tex(M["orm"])
    mat = {"name": mname, "pbrMetallicRoughness": pbr}
    if "n" in M: mat["normalTexture"] = {**tex(M["n"]), "scale": M.get("nscale", 1.0)}
    if "ao" in M:
        mat["occlusionTexture"] = tex(M["ao"])
        if M.get("ao_strength", 1.0) != 1.0: mat["occlusionTexture"]["strength"] = M["ao_strength"]
    if "emit" in M:
        mat["emissiveFactor"] = list(M["emit"])
        if "emit_tex" in M: mat["emissiveTexture"] = tex(M["emit_tex"])
        if M.get("emit_strength", 1) != 1:
            mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": M["emit_strength"]}
            used_ext.add("KHR_materials_emissive_strength")
    if M.get("unlit"):
        mat.setdefault("extensions", {})["KHR_materials_unlit"] = {}; used_ext.add("KHR_materials_unlit")
    xform = None
    for ename, payload in (M.get("gltf_ext") or {}).items():
        if ename not in ALLOWED_EXT:
            raise ValueError(f"material {mname}: extension {ename} not allowed (allowed: {', '.join(ALLOWED_EXT)})")
        used_ext.add(ename)
        if ename == "KHR_texture_transform": xform = dict(payload); continue
        mat.setdefault("extensions", {})[ename] = _textures_in(dict(payload or {}), tex)
    if xform is not None:
        for ti in _tex_infos(mat): ti.setdefault("extensions", {})["KHR_texture_transform"] = xform
    if M.get("blend"): mat["alphaMode"] = "BLEND"
    if M.get("mask"): mat["alphaMode"] = "MASK"; mat["alphaCutoff"] = M["mask"]
    if M.get("double"): mat["doubleSided"] = True
    return mat


def _quat_from_dir(d):
    """Rotation taking the light's local -Z onto direction d."""
    d = np.asarray(d, float); d = d / (np.linalg.norm(d) + 1e-12)
    a = np.array([0.0, 0.0, -1.0]); c = float(np.dot(a, d))
    if c > 1 - 1e-9: return None
    if c < -1 + 1e-9: return [0.0, 1.0, 0.0, 0.0]
    ax = np.cross(a, d); s = math.sqrt((1 + c) * 2)
    q = [ax[0] / s, ax[1] / s, ax[2] / s, s / 2]
    return [round(float(x), 6) for x in q]


LIGHT_STD = ("type", "pos", "color", "lumens", "range_m", "node", "dir", "inner_deg", "outer_deg")


def kelvin_to_linear(k):
    """Blackbody colour (Tanner Helland fit, 1000-40000 K) as linear RGB, max channel = 1."""
    t = min(max(float(k), 1000.0), 40000.0) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    srgb = [min(max(c, 0.0), 255.0) / 255.0 for c in (r, g, b)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    m = max(lin) or 1.0
    return tuple(round(c / m, 4) for c in lin)


def light_color(L):
    if L.get("color") is not None: return tuple(float(c) for c in L["color"])
    if L.get("kelvin"): return kelvin_to_linear(L["kelvin"])
    return (1.0, 1.0, 1.0)


def light_extras(L):
    """Non-standard keys (kelvin, shadows, source_radius_m, shadow_near_m, flicker, name, ...)."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in L.items() if k not in LIGHT_STD}


def light_record(L):
    """catalog.json record of a light dict: everything, plus derived colour and candela."""
    rec = {"type": L.get("type", "point"), "pos": [round(float(x), 4) for x in L.get("pos", (0, 0, 0))],
           "color": [round(c, 4) for c in light_color(L)], "lumens": L.get("lumens", 800),
           "candela": round(float(L.get("lumens", 800)) / (4 * math.pi), 3), "range_m": L.get("range_m"),
           "node": L.get("node")}
    if rec["type"] == "spot":
        rec["dir"] = [round(float(x), 4) for x in L.get("dir", (0, -1, 0))]
        rec["inner_deg"] = L.get("inner_deg", 25); rec["outer_deg"] = L.get("outer_deg", 40)
    rec.update(light_extras(L))
    return rec


def light_json(L):
    """Light dict (type, pos, color | kelvin, lumens, range_m, node, [dir, inner_deg, outer_deg, name])
    -> KHR_lights_punctual light. Point and spot: candela = lumens / (4 pi)."""
    typ = L.get("type", "point")
    out = {"type": typ, "color": [round(float(c), 4) for c in light_color(L)],
           "intensity": round(float(L.get("lumens", 800)) / (4 * math.pi), 3)}
    if L.get("range_m"): out["range"] = float(L["range_m"])
    if typ == "spot":
        out["spot"] = {"innerConeAngle": math.radians(L.get("inner_deg", 25)), "outerConeAngle": math.radians(L.get("outer_deg", 40))}
    if L.get("name"): out["name"] = L["name"]
    return out


# ------------------------------------------------------------------ sockets
def _quat_from_matrix(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4; q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    q = np.asarray(q); q /= np.linalg.norm(q)
    if q[3] < 0: q = -q
    return [float(x) for x in q]


def socket_quat(S):
    """rot=(qx,qy,qz,qw) or euler_deg=(x,y,z): rotations about the asset's fixed X, then Y, then Z
    axes (R = Rz Ry Rx, Blender 'XYZ'). Returns a unit quaternion (x,y,z,w)."""
    if S.get("rot") is not None:
        q = np.asarray(S["rot"], float); n = np.linalg.norm(q)
        return [float(x) for x in (q / n if n > 0 else (0, 0, 0, 1))]
    if S.get("euler_deg") is not None:
        x, y, z = (math.radians(a) for a in S["euler_deg"])
        cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return _quat_from_matrix(Rz @ Ry @ Rx)
    return [0.0, 0.0, 0.0, 1.0]


def socket_record(S):
    return {"name": S["name"], "node": "SOCKET_" + S["name"], "pos": [round(float(x), 5) for x in S.get("pos", (0, 0, 0))],
            "rot": [round(x, 6) for x in socket_quat(S)], "parent": S.get("parent")}


def _add_sockets(g, name, sockets, node_of):
    seen = set()
    for S in sockets:
        nm = "SOCKET_" + S["name"]
        if nm in seen: raise ValueError(f"{name}: duplicate socket {S['name']}")
        seen.add(nm)
        parent = S.get("parent")
        if parent is not None and parent not in node_of:
            print(f"[writer] WARNING {name}: socket {S['name']} parent {parent} is not a tagged node; parented to the root")
        pi = node_of.get(parent, 0)
        base = node_of.get((parent, "pivot"), np.zeros(3)) if parent in node_of else np.zeros(3)
        nj = {"name": nm, "translation": [round(float(x), 6) for x in np.asarray(S.get("pos", (0, 0, 0)), float) - base]}
        q = socket_quat(S)
        if abs(q[3]) < 1 - 1e-9: nj["rotation"] = [round(x, 7) for x in q]
        g["nodes"].append(nj); g["nodes"][pi].setdefault("children", []).append(len(g["nodes"]) - 1)


def _reparent(g, name, parents, node_of, node_pivots):
    """parents {child: parent}: move tagged nodes under their parent (rest pose, no rotation), so the
    child's translation becomes its pivot minus the parent's. Missing parents become empty transforms
    at node_pivots[parent] (asset space). Sockets/lights parented to a node stay relative to its pivot."""
    if not parents: return
    node_pivots = node_pivots or {}
    todo = [(c, p) for c, p in parents.items()]
    changed = True
    while changed:   # create missing ancestors of every present node (fixpoint over chains)
        changed = False
        for c, p in todo:
            if p in node_of or c not in node_of: continue
            changed = True
            pv = np.asarray(node_pivots.get(p, (0, 0, 0)), float)
            if p not in node_pivots: print(f"[writer] WARNING {name}: parent node {p} has no pivot; using the asset origin")
            nj = {"name": p}
            if np.any(pv != 0): nj["translation"] = [round(float(x), 6) for x in pv]
            g["nodes"].append(nj); node_of[p] = len(g["nodes"]) - 1; node_of[(p, "pivot")] = pv
            g["nodes"][0].setdefault("children", []).append(node_of[p])
    for c, p in parents.items():
        if c not in node_of or p not in node_of: continue
        q, seen = p, {c}
        while q in parents:
            if q in seen: raise ValueError(f"{name}: node parent cycle through {q}")
            seen.add(q); q = parents[q]
        ci, pi = node_of[c], node_of[p]
        for nj in g["nodes"]:
            if ci in nj.get("children", ()): nj["children"].remove(ci)
        g["nodes"][pi].setdefault("children", []).append(ci)
        t = node_of[(c, "pivot")] - node_of[(p, "pivot")]
        if np.any(np.abs(t) > 0): g["nodes"][ci]["translation"] = [round(float(x), 6) for x in t]
        else: g["nodes"][ci].pop("translation", None)
    for nj in g["nodes"]:
        if nj.get("children") == []: del nj["children"]


def write_asset(path, name, meshes, MATS, tex_rel, lights=None, hulls=None, uv2=True, ao=None, ao_skip=None, ao_refine=0.15, sockets=None,
                parents=None, node_pivots=None):
    """meshes: list of Mesh, merged into one primitive per material per node.
    lights: list of light dicts (see light_json). hulls: list of UCX hull meshes to embed.
    uv2: write TEXCOORD_1 lightmap UVs. ao: bake.AOBaker (writes COLOR_0) or None.
    ao_skip: material names without AO (unlit/blend are skipped anyway). ao_refine: max fraction of
    extra triangles the AO edge refinement may add (0 = off). sockets: list of socket dicts (name, pos,
    rot | euler_deg, parent) written as empty nodes SOCKET_<name>. parents {child: parent} nests tagged
    nodes (see _reparent); node_pivots {node: pivot} supplies pivots of parents absent from this LOD."""
    nodes_m = {}
    for m in meshes:
        if m is None or not len(m.I): continue
        nodes_m.setdefault(m.node, []).append(m)
    order = ([None] if None in nodes_m else []) + [k for k in nodes_m if k is not None]
    used_mats = sorted({m.mat for ms in nodes_m.values() for m in ms})
    var_names, var_mats = [], []   # KHR_materials_variants (MATS[...]["variants"]): extra materials after the used ones
    for k in used_mats:
        for vn, vm in (MATS[k].get("variants") or {}).items():
            if vn not in var_names: var_names.append(vn)
            if vm not in used_mats and vm not in var_mats: var_mats.append(vm)
    mat_index = {k: i for i, k in enumerate(used_mats + var_mats)}
    g = {"asset": {"version": "2.0", "generator": "living_room_assets/tools"}, "scene": 0,
         "scenes": [{"nodes": [0]}], "nodes": [{"name": name}], "materials": [],
         "textures": [], "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]}
    used_ext = set(); img_index = {}; binb = _Bin(); tris = 0; gmeshes = []; lm_info = {}
    def tex(fn):
        if fn not in img_index:
            g["images"].append({"uri": tex_rel + fn, "name": os.path.splitext(fn)[0]})
            g["textures"].append({"sampler": 0, "source": len(g["images"]) - 1})
            img_index[fn] = len(g["textures"]) - 1
        return {"index": img_index[fn]}
    for mname in used_mats + var_mats: g["materials"].append(material(mname, MATS[mname], tex, used_ext))
    skip_ao = set(ao_skip or ())
    node_of = {}
    for nd in order:
        ms = nodes_m[nd]
        pivot = np.zeros(3)
        if nd is not None:
            pv = [m.pivot for m in ms if m.pivot is not None]
            pivot = np.asarray(pv[0] if pv else (0, 0, 0), float)
            if not pv: print(f"[writer] WARNING {name}: node {nd} has no pivot; using the asset origin")
            elif any(np.abs(np.asarray(p, float) - pivot).max() > 1e-6 for p in pv):
                print(f"[writer] WARNING {name}: meshes of node {nd} disagree on the pivot; using {pivot.tolist()}")
        by = {}
        for m in ms: by.setdefault(m.mat, []).append(m)
        parts = []
        for mname in sorted(by):
            M = MATS[mname]; m = _clean(merge(by[mname]), M.get("tile", 1.0)); parts.append((mname, m))
        # baked AO (COLOR_0): refine long edges where the AO gradient needs vertices, then bake + smooth
        if ao is not None:
            from bake import refine, smooth, area_correct
            live = [k for k, (mname, _) in enumerate(parts) if not (mname in skip_ao or MATS[mname].get("unlit") or MATS[mname].get("blend"))]
            if live:
                doubles = [bool(MATS[parts[k][0]].get("double")) for k in live]
                ms_ = [parts[k][1] for k in live]
                if ao_refine > 0 and not any(getattr(m, "COL", None) is not None or getattr(m, "WIND", None) is not None for m in ms_): ms_, aos = refine(ms_, ao, doubles, frac=ao_refine)
                else: aos = [ao.ao(m.P, m.N, d) for m, d in zip(ms_, doubles)]
                for k, m, a, d in zip(live, ms_, aos, doubles):
                    a = area_correct(m, a, ao, d)
                    m.AO = smooth(a, m.I, m.P, m.N); parts[k] = (parts[k][0], m)
        # lightmap UVs over the whole glTF mesh (all its primitives share one lightmap)
        if uv2:
            from lightmap import unwrap, split_vertices
            offs = np.cumsum([0] + [len(m.P) for _, m in parts])
            uvc = None
            # the default 256-cell packing grid first; only when it cannot hold every chart (thousands of small
            # charts, e.g. a merged ring of sandbags) retry on a finer grid (same gutter in cells, 0..1 UVs)
            for grid in (256, 512, 1024):
                try:
                    Pall, Iall = np.vstack([m.P for _, m in parts]), np.vstack([m.I + o for (_, m), o in zip(parts, offs)])
                    uvc, chart, info = unwrap(Pall, Iall) if grid == 256 else unwrap(Pall, Iall, grid=grid)
                    if grid != 256: info["grid"] = grid
                    break
                except Exception as e:  # never block a build on the unwrapper; the validator reports the gap
                    if grid < 1024 and "packing failed" in str(e): continue
                    print(f"[lightmap] WARNING {name}/{nd}: {e!r}; TEXCOORD_1 skipped")
                    break
            if uvc is not None: lm_info[nd or name] = info
            t0 = 0
            for k, (mname, m) in enumerate(parts if uvc is not None else ()):
                nt = len(m.I)
                src, I2, uv1 = split_vertices(m.I, chart[t0:t0 + nt], uvc[t0:t0 + nt]); t0 += nt
                m2 = m.copy(); m2.P, m2.N, m2.UV, m2.I = m.P[src], m.N[src], m.UV[src], I2; m2.UV1 = uv1
                if getattr(m, "AO", None) is not None: m2.AO = m.AO[src]
                if getattr(m, "COL", None) is not None: m2.COL = m.COL[src]
                if getattr(m, "WIND", None) is not None: m2.WIND = m.WIND[src]
                parts[k] = (mname, m2)
        prims = []
        for mname, m in parts:
            P = (m.P - pivot).astype(np.float32); Nn = m.N.astype(np.float32); UV = m.UV.astype(np.float32)
            I = m.I.reshape(-1).astype(np.uint16 if len(P) < 65536 else np.uint32)
            attrs = {"POSITION": binb.add(P, F32, "VEC3", 34962, True), "NORMAL": binb.add(Nn, F32, "VEC3", 34962),
                     "TEXCOORD_0": binb.add(UV, F32, "VEC2", 34962)}
            if getattr(m, "UV1", None) is not None:
                attrs["TEXCOORD_1"] = binb.add(m.UV1.astype(np.float32), F32, "VEC2", 34962)
            col = getattr(m, "COL", None)
            if getattr(m, "AO", None) is not None and col is None:
                c = np.clip(np.round(m.AO * 255), 0, 255).astype(np.uint8)
                attrs["COLOR_0"] = binb.add(np.c_[c, c, c, np.full_like(c, 255)], U8, "VEC4", 34962)
                binb.accs[-1]["normalized"] = True
            elif col is not None:   # per-vertex tint (times the AO when there is one)
                cf = np.asarray(col, float)[:, :3] * (np.asarray(m.AO, float)[:, None] if getattr(m, "AO", None) is not None else 1.0)
                c = np.clip(np.round(cf * 255), 0, 255).astype(np.uint8)
                attrs["COLOR_0"] = binb.add(np.c_[c, np.full(len(c), 255, np.uint8)], U8, "VEC4", 34962)
                binb.accs[-1]["normalized"] = True
            wd = getattr(m, "WIND", None)
            if wd is not None:   # application-specific vertex attribute: wind/animation data, RGBA8 normalised
                w = np.clip(np.round(np.asarray(wd, float)[:, :4] * 255), 0, 255).astype(np.uint8)
                attrs["_WIND"] = binb.add(w, U8, "VEC4", 34962)
                binb.accs[-1]["normalized"] = True
            ia = binb.add(I, U16 if I.dtype == np.uint16 else U32, "SCALAR", 34963)
            prims.append({"attributes": attrs, "indices": ia, "material": mat_index[mname]}); tris += len(m.I)
            vmap = MATS[mname].get("variants")
            if vmap:
                by_m = {}
                for vn, vm in vmap.items(): by_m.setdefault(mat_index[vm], []).append(var_names.index(vn))
                prims[-1]["extensions"] = {"KHR_materials_variants": {"mappings": [{"material": mi_, "variants": sorted(v_)} for mi_, v_ in by_m.items()]}}
        mesh_name = name if nd is None else f"{name}_{nd}"
        gmeshes.append({"name": mesh_name, "primitives": prims})
        if nd is None:
            g["nodes"][0]["mesh"] = len(gmeshes) - 1; node_of[None] = 0
            ex = next((m.extras for m in ms if getattr(m, "extras", None)), None)   # untagged Mesh.extras -> root node extras
            if ex: g["nodes"][0]["extras"] = dict(ex)
        else:
            nj = {"name": nd}
            if np.any(pivot != 0): nj["translation"] = [round(float(x), 6) for x in pivot]
            nj["mesh"] = len(gmeshes) - 1
            ex = next((m.extras for m in ms if getattr(m, "extras", None)), None)   # Mesh.extras -> node extras (e.g. hidden)
            if ex: nj["extras"] = dict(ex)
            g["nodes"].append(nj); node_of[nd] = len(g["nodes"]) - 1
            g["nodes"][0].setdefault("children", []).append(node_of[nd])
            node_of[(nd, "pivot")] = pivot
    g["meshes"] = gmeshes
    _reparent(g, name, parents, node_of, node_pivots)
    if sockets: _add_sockets(g, name, sockets, node_of)
    if lights:
        LJ = []
        for i, L in enumerate(lights):
            LJ.append(light_json(L))
            parent = L.get("node")
            pi = node_of.get(parent, 0); base = node_of.get((parent, "pivot"), np.zeros(3)) if parent in node_of else np.zeros(3)
            pos = np.asarray(L.get("pos", (0, 0, 0)), float) - base
            nj = {"name": L.get("name") or f"Light_{name}_{i:02d}", "translation": [round(float(x), 6) for x in pos]}
            if L.get("type") == "spot":
                q = _quat_from_dir(L.get("dir", (0, -1, 0)))
                if q: nj["rotation"] = q
            nj["extensions"] = {"KHR_lights_punctual": {"light": i}}
            if light_extras(L): nj["extras"] = light_extras(L)
            g["nodes"].append(nj); g["nodes"][pi].setdefault("children", []).append(len(g["nodes"]) - 1)
        g["extensions"] = {"KHR_lights_punctual": {"lights": LJ}}
        used_ext.add("KHR_lights_punctual")
    if hulls:
        for i, h in enumerate(hulls):
            pa = binb.add(h.P.astype(np.float32), F32, "VEC3", 34962, True)
            ia = binb.add(h.I.reshape(-1).astype(np.uint16), U16, "SCALAR", 34963)
            nm = f"UCX_{name}_{i:02d}"
            g["meshes"].append({"name": nm, "primitives": [{"attributes": {"POSITION": pa}, "indices": ia}]})
            nd = getattr(h, "node", None)
            if nd is not None and nd in node_of:   # moving-part hull rides its node (vertices relative to the pivot)
                g["meshes"][-1]["primitives"][0]["attributes"]["POSITION"] = binb.add((h.P - node_of[(nd, "pivot")]).astype(np.float32), F32, "VEC3", 34962, True)
                g["nodes"].append({"name": nm, "mesh": len(g["meshes"]) - 1}); g["nodes"][node_of[nd]].setdefault("children", []).append(len(g["nodes"]) - 1)
            else:
                g["nodes"].append({"name": nm, "mesh": len(g["meshes"]) - 1}); g["scenes"][0]["nodes"].append(len(g["nodes"]) - 1)
    if var_names:
        g.setdefault("extensions", {})["KHR_materials_variants"] = {"variants": [{"name": v} for v in var_names]}
        used_ext.add("KHR_materials_variants")
    if used_ext: g["extensionsUsed"] = sorted(used_ext)
    for k in ("textures", "images"):
        if not g[k]: del g[k]
    if "textures" not in g: del g["samplers"]
    size = _glb(path, g, binb)
    allP = np.vstack([m.P for ms in nodes_m.values() for m in ms])
    return {"tris": tris, "bytes": size, "materials": len(used_mats), "min": allP.min(0).round(4).tolist(),
            "max": allP.max(0).round(4).tolist(), "nodes": [n for n in order if n is not None],
            "lights": len(lights or ()), "lightmap": lm_info}


def write_lights(path, name, lights, nodes=None, parents=None):
    """<id>_lights.glb: KHR_lights_punctual only, same origin as the LOD files. nodes = {node name:
    pivot} of the asset's tagged nodes; each becomes an empty transform node with the same name and
    translation, so a light whose dict names node="X" sits under X and can be re-parented in-engine
    onto the LOD file's node X (and follows a door/lid/bulb). Root node: "<id>_Lights".
    JSON-only GLB (no binary chunk). Returns the number of lights."""
    import json, struct
    nodes = dict(nodes or {})
    for L in lights:
        if L.get("node") and L["node"] not in nodes:
            print(f"[writer] WARNING {name}: light parent node {L['node']} is not a tagged node; using the asset origin")
            nodes[L["node"]] = (0, 0, 0)
    g = {"asset": {"version": "2.0", "generator": "living_room_assets/tools"}, "scene": 0,
         "scenes": [{"nodes": [0]}], "nodes": [{"name": f"{name}_Lights"}],
         "extensionsUsed": ["KHR_lights_punctual"], "extensions": {"KHR_lights_punctual": {"lights": []}}}
    idx = {}
    for nd, pv in nodes.items():
        nj = {"name": nd}
        if np.any(np.asarray(pv, float) != 0): nj["translation"] = [round(float(x), 6) for x in pv]
        g["nodes"].append(nj); idx[nd] = len(g["nodes"]) - 1
        g["nodes"][0].setdefault("children", []).append(idx[nd])
    if parents:
        no = dict(idx); no.update({(k, "pivot"): np.asarray(v, float) for k, v in nodes.items()})
        _reparent(g, name, {c: p for c, p in parents.items() if c in nodes and p in nodes}, no, nodes)
    for i, L in enumerate(lights):
        g["extensions"]["KHR_lights_punctual"]["lights"].append(light_json(L))
        parent = L.get("node"); pi = idx.get(parent, 0)
        base = np.asarray(nodes[parent], float) if parent in idx else np.zeros(3)
        nj = {"name": L.get("name") or f"Light_{name}_{i:02d}",
              "translation": [round(float(x), 6) for x in np.asarray(L.get("pos", (0, 0, 0)), float) - base]}
        if L.get("type") == "spot":
            q = _quat_from_dir(L.get("dir", (0, -1, 0)))
            if q: nj["rotation"] = q
        nj["extensions"] = {"KHR_lights_punctual": {"light": i}}
        if light_extras(L): nj["extras"] = light_extras(L)
        g["nodes"].append(nj); g["nodes"][pi].setdefault("children", []).append(len(g["nodes"]) - 1)
    js = json.dumps(g, separators=(",", ":")).encode(); js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
    return len(lights)

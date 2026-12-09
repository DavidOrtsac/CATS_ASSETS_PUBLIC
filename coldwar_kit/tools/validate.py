"""Structural glTF 2.0 validator for this asset set (GLB framing, alignment, accessors,
index ranges, unit normals, min/max, material/texture refs, outward winding), plus:
  node hierarchy (single parent, no cycles, valid mesh/light refs, finite TRS, unit quaternions)
  extensions (allow-list, every material/node extension declared, no extensionsRequired)
  KHR_lights_punctual lights (type, colour, intensity, range, spot cones); lights only in
    <id>_lights.glb (JSON-only, no meshes), never in LOD files
  TEXCOORD_1 lightmap UVs on every render primitive: inside 0..1, no overlap within a glTF mesh
    (all its primitives rasterised together at 512 x 512)
  sockets: SOCKET_<name> nodes empty, unique, unit quaternion, identical set in every LOD of an asset
  COLOR_0 (baked AO): VEC3/VEC4, float or normalised integer, values in 0..1, not black."""
import json, struct, sys, os, glob, math
import numpy as np
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
ALLOWED_EXT = {"KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_materials_sheen",
               "KHR_materials_clearcoat", "KHR_materials_specular", "KHR_materials_transmission",
               "KHR_materials_ior", "KHR_texture_transform", "KHR_lights_punctual",
               "KHR_materials_variants"}
LM_RES = 512
JIT = (0.5 + 0.01371, 0.5 + 0.02913)


def raster_overlap(T, R=LM_RES):
    """Number of pixel samples covered strictly by more than one triangle. T: (m,3,2) in 0..1."""
    T = T.astype(np.float64) * R
    mn = T.min(1); mx = T.max(1)
    x0 = np.clip(np.ceil(mn[:, 0] - JIT[0]), 0, R - 1).astype(np.int64); x1 = np.clip(np.floor(mx[:, 0] - JIT[0]), -1, R - 1).astype(np.int64)
    y0 = np.clip(np.ceil(mn[:, 1] - JIT[1]), 0, R - 1).astype(np.int64); y1 = np.clip(np.floor(mx[:, 1] - JIT[1]), -1, R - 1).astype(np.int64)
    nx = np.maximum(x1 - x0 + 1, 0); ny = np.maximum(y1 - y0 + 1, 0); cnt = nx * ny
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    sg = np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    counts = np.zeros(R * R, np.int64)
    sel = np.nonzero(cnt)[0]
    for s in range(0, len(sel), 20000):
        ix_ = sel[s:s + 20000]; c_ = cnt[ix_]; rep = np.repeat(ix_, c_)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(c_) - c_, c_)
        ix = x0[rep] + k % nx[rep]; iy = y0[rep] + k // nx[rep]; px = ix + JIT[0]; py = iy + JIT[1]
        sgn = sg[rep]; inside = sgn != 0
        for (u, v) in ((a, b), (b, c), (c, a)):
            inside &= ((v[rep, 0] - u[rep, 0]) * (py - u[rep, 1]) - (v[rep, 1] - u[rep, 1]) * (px - u[rep, 0])) * sgn > 0
        np.add.at(counts, iy[inside] * R + ix[inside], 1)
    return int((counts > 1).sum())


def check(path):
    E = []; b = open(path, "rb").read()
    magic, ver, length = struct.unpack_from("<4sII", b)
    if magic != b"glTF" or ver != 2 or length != len(b): E.append("header")
    jl, jt = struct.unpack_from("<I4s", b, 12)
    if jt != b"JSON" or jl % 4: E.append("json chunk")
    g = json.loads(b[20:20 + jl]); off = 20 + jl; bin_ = b""
    if off < len(b):
        bl, bt = struct.unpack_from("<I4s", b, off)
        if bt != b"BIN\x00" or bl % 4: E.append("bin chunk")
        bin_ = b[off + 8: off + 8 + bl]
        if g["buffers"][0]["byteLength"] > bl: E.append("buffer length")
    if g.get("asset", {}).get("version") != "2.0": E.append("asset.version")
    used = set(g.get("extensionsUsed", []))
    for ext in used:
        if ext not in ALLOWED_EXT: E.append("ext " + ext)
    if g.get("extensionsRequired"): E.append("extensionsRequired present")
    def ext_names(o, acc):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "extensions" and isinstance(v, dict): acc.update(v.keys())
                ext_names(v, acc)
        elif isinstance(o, list):
            for v in o: ext_names(v, acc)
        return acc
    for e in ext_names({k: g.get(k) for k in ("materials", "nodes", "extensions")}, set()) - used:
        E.append("undeclared ext " + e)
    def acc(i):
        a = g["accessors"][i]; bv = g["bufferViews"][a["bufferView"]]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0); dt = np.dtype(CT[a["componentType"]])
        if o % dt.itemsize: E.append(f"acc{i} misaligned")
        nc = NC[a["type"]]; nbytes = a["count"] * nc * dt.itemsize
        if o + nbytes > bv.get("byteOffset", 0) + bv["byteLength"]: E.append(f"acc{i} overruns view")
        return a, np.frombuffer(bin_, dt, a["count"] * nc, o).reshape(a["count"], nc)
    nm = len(g.get("materials", [])); tris = 0
    for t in g.get("textures", []):
        im = g["images"][t["source"]]
        if "uri" in im and not os.path.exists(os.path.join(os.path.dirname(path), im["uri"])): E.append("missing " + im["uri"])
    # ---- nodes / scene / lights
    nodes = g.get("nodes", []); meshes = g.get("meshes", [])
    lights = g.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            if not (0 <= c < len(nodes)) or c == i: E.append("bad child ref"); continue
            if c in parent: E.append(f"node {c} has two parents")
            parent[c] = i
        if "mesh" in n and not (0 <= n["mesh"] < len(meshes)): E.append("bad mesh ref")
        for k, L in (("translation", 3), ("rotation", 4), ("scale", 3)):
            if k in n and (len(n[k]) != L or not np.isfinite(n[k]).all()): E.append(f"node {k}")
        if "rotation" in n and abs(np.linalg.norm(n["rotation"]) - 1) > 1e-3: E.append("rotation not unit")
        li = n.get("extensions", {}).get("KHR_lights_punctual", {}).get("light")
        if li is not None and not (0 <= li < len(lights)): E.append("bad light ref")
    roots = g.get("scenes", [{}])[g.get("scene", 0)].get("nodes", [])
    for r in roots:
        if r in parent: E.append("scene root has a parent")
    seen = set(); stack = list(roots)
    while stack:
        k = stack.pop()
        if k in seen: E.append("node cycle/dup"); break
        seen.add(k); stack += nodes[k].get("children", [])
    if len(seen) != len(nodes): E.append(f"{len(nodes) - len(seen)} nodes not in scene")
    names = [n.get("name") for n in nodes]
    if len(set(names)) != len(names): E.append("duplicate node names")
    fn = os.path.basename(path)
    if lights and "_LOD" in fn: E.append("lights inside a LOD file (they belong in <id>_lights.glb)")
    if fn.endswith("_lights.glb"):
        if not lights: E.append("lights file without lights")
        if g.get("meshes"): E.append("lights file contains meshes")
        if not all("KHR_lights_punctual" in nodes[i].get("extensions", {}) or "mesh" not in nodes[i] for i in range(len(nodes))): E.append("lights file node with mesh")
    for n in nodes:
        if str(n.get("name", "")).startswith("SOCKET_"):
            if "mesh" in n or n.get("children"): E.append(f"socket {n['name']} not empty")
            if "rotation" in n and abs(np.linalg.norm(n["rotation"]) - 1) > 1e-5: E.append(f"socket {n['name']} quaternion not normalised")
            if "scale" in n: E.append(f"socket {n['name']} has scale")
    for L in lights:
        if L.get("type") not in ("point", "spot", "directional"): E.append("light type")
        if not (L.get("intensity", 1) > 0) or len(L.get("color", (1, 1, 1))) != 3 or min(L.get("color", (1, 1, 1))) < 0: E.append("light colour/intensity")
        if "range" in L and not L["range"] > 0: E.append("light range")
        if L.get("type") == "spot":
            s = L.get("spot", {}); i0, o0 = s.get("innerConeAngle", 0), s.get("outerConeAngle", math.pi / 4)
            if not (0 <= i0 < o0 <= math.pi / 2): E.append("spot cone")
    # ---- meshes (TEXCOORD_1 is required on files written by this kit's tools; the imported plate is exempt)
    ours = g.get("asset", {}).get("generator", "").startswith("living_room_assets")
    for mi, mesh in enumerate(meshes):
        lm = []
        for p in mesh["primitives"]:
            if p.get("material", -1) >= nm: E.append("material ref")
            a, P = acc(p["attributes"]["POSITION"])
            for k, ai in p["attributes"].items():
                if g["accessors"][ai]["count"] != len(P): E.append(f"{k} count")
            if not np.isfinite(P).all(): E.append("pos nan")
            if "min" not in a or not np.allclose(a["min"], P.min(0), atol=1e-5) or not np.allclose(a["max"], P.max(0), atol=1e-5): E.append("pos min/max")
            if "NORMAL" in p["attributes"]:
                _, N = acc(p["attributes"]["NORMAL"]); L = np.linalg.norm(N, axis=1)
                if np.abs(L - 1).max() > 5e-4: E.append(f"normal len {np.abs(L-1).max():.4f}")
            if "TEXCOORD_0" in p["attributes"]:
                _, U = acc(p["attributes"]["TEXCOORD_0"])
                if not np.isfinite(U).all(): E.append("uv nan")
            U1 = None
            if "TEXCOORD_1" in p["attributes"]:
                _, U1 = acc(p["attributes"]["TEXCOORD_1"])
                if not np.isfinite(U1).all() or U1.min() < 0 or U1.max() > 1: E.append("uv1 outside 0..1")
            elif "NORMAL" in p["attributes"] and ours: E.append("no TEXCOORD_1")
            if "COLOR_0" in p["attributes"]:
                ca, C = acc(p["attributes"]["COLOR_0"])
                if ca["type"] not in ("VEC3", "VEC4"): E.append("COLOR_0 type")
                if ca["componentType"] != 5126 and not ca.get("normalized"): E.append("COLOR_0 not normalised")
                Cf = C.astype(np.float64) / (1 if ca["componentType"] == 5126 else np.iinfo(C.dtype).max)
                if not np.isfinite(Cf).all() or Cf.min() < 0 or Cf.max() > 1.0001: E.append("COLOR_0 range")
                elif Cf[:, :3].mean() < 0.25: E.append(f"COLOR_0 too dark ({Cf[:, :3].mean():.2f})")
            if "indices" in p:
                _, I = acc(p["indices"]); I = I.reshape(-1)
                if I.max() >= len(P): E.append("index range")
                if len(I) % 3: E.append("index count")
                tri = I.reshape(-1, 3); tris += len(tri)
                deg = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
                if deg.any(): E.append(f"{deg.sum()} degenerate idx")
                if U1 is not None: lm.append(U1[tri])
                if "NORMAL" in p["attributes"]:  # winding agrees with shading normals
                    t = P[tri]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    area = np.linalg.norm(fn, axis=1); ok = area > 1e-12
                    vn = N[tri].sum(1); dot = np.einsum("ij,ij->i", fn, vn)
                    frac = (dot[ok] < 0).mean() if ok.any() else 0
                    if frac > 0.02: E.append(f"winding {frac:.1%} faces disagree with normals")
        if lm:
            ov = raster_overlap(np.concatenate(lm))
            if ov > 2: E.append(f"lightmap overlap {ov} px @{LM_RES} in mesh {mesh.get('name', mi)}")
    return E, tris

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "../assets"
    files = sorted(glob.glob(os.path.join(root, "*", "*.glb"))); bad = 0
    import re
    sock = {}
    for f in files:
        E, _ = check(f)
        m = re.match(r"(.+)_LOD(\d+)\.glb$", os.path.basename(f))
        if m:
            b = open(f, "rb").read(); jl = struct.unpack_from("<I", b, 12)[0]
            names = sorted(n.get("name", "") for n in json.loads(b[20:20 + jl]).get("nodes", []) if str(n.get("name", "")).startswith("SOCKET_"))
            ref = sock.setdefault(m.group(1), names)
            if names != ref: E.append("sockets differ from the asset's other LODs")
        if E: bad += 1; print(os.path.basename(f), sorted(set(E)))
    print(f"{len(files)} GLBs checked, {bad} with issues")

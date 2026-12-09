"""Build every asset: LOD0..LODn GLBs, UCX collider GLB, catalog.json.

usage: python3 build.py [ids...] [--no-ao] [--no-uv2] [--ucx] [-j N] [--out DIR]
  --no-ao    skip the baked vertex ambient occlusion (COLOR_0)
  --no-uv2   skip the lightmap UVs (TEXCOORD_1)
  --ucx      also write <id>/<id>_LOD0_UCX.glb = LOD0 + UCX_<id>_NN hulls in one file (Unreal)
  -j N       parallel worker processes (default: up to 4)
  --out DIR  write assets somewhere else (testing); catalog.json is only written for full builds
"""
import json, os, sys, time, shutil, struct, math
import multiprocessing as mp
import numpy as np
from core import write_asset, write_colliders
from materials import MATS
from assets import REG
import ext
EXT_OWNER = ext.apply(REG, MATS)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OPT = dict(ao=True, uv2=True, ucx=False, jobs=min(4, os.cpu_count() or 1), out=os.path.join(ROOT, "assets"))


def build_one(aid):
    fn, catg, lods, place, desc = REG[aid]
    out = OPT["out"]; d = os.path.join(out, aid); os.makedirs(d, exist_ok=True)
    tex_rel = os.path.relpath(os.path.join(ROOT, "textures"), d).replace(os.sep, "/") + "/"
    rec = {"id": aid, "category": catg, "placement": place, "description": desc, "lods": []}
    aoo = ext.AO.get(aid, {}); baker = None
    lights = ext.LIGHTS.get(aid, []); sockets = ext.SOCKETS.get(aid, []); parents = ext.PARENTS.get(aid, {})
    piv0 = {}
    for q in range(lods):
        ms, hulls = fn(q)
        for m in ms:   # node pivots (LOD0 first) so a parent missing from a lower LOD still gets its place
            if m is not None and m.node is not None and m.node not in piv0 and m.pivot is not None: piv0[m.node] = tuple(float(x) for x in m.pivot)
        ymin = min(m.P[:, 1].min() for m in ms if len(m.P))
        if -0.01 < ymin < 0:  # angled leg rims / leaning books: flatten contact to the floor plane
            for m in ms: m.P[:, 1] = np.maximum(m.P[:, 1], 0.0)
        if q == 0 and OPT["ao"] and not aoo.get("off"):
            from bake import AOBaker, planes_for, RADIUS, STRENGTH
            live = [m for m in ms if m is not None and len(m.I)]
            occl = [m for m in live if not (MATS[m.mat].get("blend") or MATS[m.mat].get("unlit")
                    or "KHR_materials_transmission" in (MATS[m.mat].get("gltf_ext") or {}))] or live  # glass/flames do not occlude
            baker = AOBaker([(m.P, m.I) for m in occl], planes_for(np.vstack([m.P for m in live]), aoo),
                            radius=aoo.get("radius", RADIUS), strength=aoo.get("strength", STRENGTH))
        kw = dict(uv2=OPT["uv2"], ao=baker, ao_refine=aoo.get("refine", 0.15), sockets=sockets,
                  parents=parents, node_pivots=piv0)   # lights: <id>_lights.glb
        info = write_asset(os.path.join(d, f"{aid}_LOD{q}.glb"), aid, ms, MATS, tex_rel, **kw)
        rec["lods"].append({"file": f"{aid}_LOD{q}.glb", "tris": info["tris"], "kb": round(info["bytes"] / 1024, 1)})
        if q == 0:
            rec["materials"] = sorted({m.mat for m in ms}); rec["bounds_min"], rec["bounds_max"] = info["min"], info["max"]
            rec["size_m"] = [round(b - a, 3) for a, b in zip(info["min"], info["max"])]
            piv = {}
            for m in ms:
                if m is not None and m.node is not None and m.node not in piv:
                    piv[m.node] = [float(x) for x in (m.pivot if m.pivot is not None else (0, 0, 0))]
            if piv: rec["nodes"] = [dict({"name": k, "pivot": [round(x, 4) for x in v]}, **({"parent": parents[k]} if k in parents else {}))
                                    for k, v in piv.items()]
            lf = os.path.join(d, f"{aid}_lights.glb")
            if lights:
                from gltf_writer import write_lights
                write_lights(lf, aid, lights, {k: tuple(v) for k, v in piv.items()}, parents)
                rec["lights_file"] = f"{aid}_lights.glb"
                from gltf_writer import light_record
                rec["lights"] = [light_record(L) for L in lights]
            elif os.path.exists(lf): os.remove(lf)   # asset no longer has lights
            if sockets:
                from gltf_writer import socket_record
                rec["sockets"] = [socket_record(S) for S in sockets]
            if info.get("lightmap"): rec["lightmap_uv"] = "TEXCOORD_1"; rec["lightmap"] = info["lightmap"]
            rec["vertex_ao"] = baker is not None
            if hulls:
                rec["collider"] = {"file": f"{aid}_collider.glb", "hulls": write_colliders(os.path.join(d, f"{aid}_collider.glb"), aid, hulls, parents, piv0)}
                mv = {}
                for h in hulls:
                    if getattr(h, "node", None): mv[h.node] = mv.get(h.node, 0) + 1
                if mv: rec["collider"]["moving_hulls"] = mv   # hulls parented to animated nodes
                if OPT["ucx"]:
                    write_asset(os.path.join(d, f"{aid}_LOD0_UCX.glb"), aid, ms, MATS, tex_rel, hulls=hulls, **kw)
                    rec["collider"]["ucx_combined"] = f"{aid}_LOD0_UCX.glb"
    print(f"{aid:24s} " + " / ".join(str(l['tris']) for l in rec["lods"]).ljust(22) + f" size {rec['size_m']}  mats {len(rec['materials'])}  hulls {rec.get('collider',{}).get('hulls',0)}"
          + (f"  nodes {len(rec['nodes'])}" if rec.get("nodes") else "") + (f"  lights {len(rec['lights'])}" if rec.get("lights") else ""), flush=True)
    return rec


def main(only=None):
    out = OPT["out"]; os.makedirs(out, exist_ok=True)
    ids = [aid for aid in REG if not only or aid in only]
    if OPT["jobs"] > 1 and len(ids) > 1:
        try:  # biggest assets first (estimated from the last catalog) so the pool stays balanced
            est = {r["id"]: r["lods"][0]["tris"] for r in json.load(open(os.path.join(ROOT, "catalog.json")))}
        except Exception: est = {}
        order = sorted(ids, key=lambda a: -est.get(a, 5000))
        with mp.get_context("fork").Pool(OPT["jobs"]) as pool:
            res = dict(zip(order, pool.map(build_one, order, chunksize=1)))
        cat = [res[a] for a in ids]
    else:
        cat = [build_one(aid) for aid in ids]
    if not only or "DinnerPlate" in only: cat.append(import_plate(out))
    if not only and out == os.path.join(ROOT, "assets"):
        with open(os.path.join(ROOT, "catalog.json"), "w") as f: json.dump(cat, f, indent=1)
    return cat

def _glb_info(p):
    b = open(p, "rb").read(); jl = struct.unpack_from("<I", b, 12)[0]; g = json.loads(b[20:20 + jl])
    tris = sum(g["accessors"][pr["indices"]]["count"] // 3 for m in g["meshes"] for pr in m["primitives"])
    pos = [g["accessors"][pr["attributes"]["POSITION"]] for m in g["meshes"] for pr in m["primitives"]]
    mn = [round(min(a["min"][k] for a in pos), 4) for k in range(3)]; mx = [round(max(a["max"][k] for a in pos), 4) for k in range(3)]
    return g, tris, len(b), mn, mx

def import_plate(out):
    """The dining plate from the first deliverable, brought in under this set's naming.
    Self-contained (embedded PNG base colour + ORM), its own material M_Porcelain_GoldRim."""
    src = os.path.join(ROOT, "..", "dining_plate"); d = os.path.join(out, "DinnerPlate"); os.makedirs(d, exist_ok=True)
    rec = {"id": "DinnerPlate", "category": "Props", "placement": "console / coffee table",
           "description": "27 cm porcelain dinner plate, gold rim (embedded textures). Origin bottom centre.", "lods": []}
    for q in range(3):
        f = f"DinnerPlate_LOD{q}.glb"; shutil.copyfile(os.path.join(src, f"plate_LOD{q}.glb"), os.path.join(d, f))
        g, tris, nb, mn, mx = _glb_info(os.path.join(d, f)); rec["lods"].append({"file": f, "tris": tris, "kb": round(nb / 1024, 1)})
        if q == 0:
            rec["materials"] = [m["name"] for m in g["materials"]]; rec["bounds_min"], rec["bounds_max"] = mn, mx
            rec["size_m"] = [round(b - a, 3) for a, b in zip(mn, mx)]
    shutil.copyfile(os.path.join(src, "plate_collider.glb"), os.path.join(d, "DinnerPlate_collider.glb"))
    rec["collider"] = {"file": "DinnerPlate_collider.glb", "hulls": 1}
    print(f"{'DinnerPlate':24s} " + " / ".join(str(l['tris']) for l in rec["lods"]))
    return rec

def parse(argv):
    ids = []; it = iter(argv)
    for a in it:
        if a == "--no-ao": OPT["ao"] = False
        elif a == "--no-uv2": OPT["uv2"] = False
        elif a == "--ucx": OPT["ucx"] = True
        elif a == "-j": OPT["jobs"] = max(1, int(next(it)))
        elif a.startswith("-j") and a[2:].isdigit(): OPT["jobs"] = max(1, int(a[2:]))
        elif a == "--out": OPT["out"] = os.path.abspath(next(it))
        elif a.startswith("-"): sys.exit(f"unknown option {a}\n" + __doc__)
        else: ids.append(a)
    unknown = [a for a in ids if a not in REG and a != "DinnerPlate"]
    if unknown: print("WARNING unknown ids:", unknown)
    return ids or None

if __name__ == "__main__":
    t = time.time(); main(parse(sys.argv[1:])); print(round(time.time() - t, 1), "s")

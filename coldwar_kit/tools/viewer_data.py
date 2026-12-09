"""Export the built assets for the web viewer (artifact hosts cannot serve .glb).

usage: python3 viewer_data.py [ids...]
  viewer/data/<id>.json = {"lods": [b64 GLB...], "collider": b64|null, "lights": b64|null}
  also copies catalog.json, materials.json and every texture into viewer/.
  With no ids: every catalog entry, and stale data files for ids no longer in the catalog are removed.
"""
import base64, json, os, shutil, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
A, V = os.path.join(ROOT, "assets"), os.path.join(ROOT, "viewer")


def b64(path):
    if not os.path.exists(path): return None
    with open(path, "rb") as f: return base64.b64encode(f.read()).decode()


def export(rec):
    aid, d = rec["id"], os.path.join(A, rec["id"])
    out = {"lods": [b64(os.path.join(d, l["file"])) for l in rec["lods"]],
           "collider": b64(os.path.join(d, rec["collider"]["file"])) if rec.get("collider") else None,
           "lights": b64(os.path.join(d, rec["lights_file"])) if rec.get("lights_file") else None}
    if any(x is None for x in out["lods"]): raise FileNotFoundError(f"{aid}: missing LOD file")
    with open(os.path.join(V, "data", aid + ".json"), "w") as f: json.dump(out, f, separators=(",", ":"))
    return sum(len(x) for x in out["lods"]) * 3 // 4


def main(ids):
    cat = json.load(open(os.path.join(ROOT, "catalog.json")))
    os.makedirs(os.path.join(V, "data"), exist_ok=True)
    for name in ("catalog.json", "materials.json"): shutil.copy(os.path.join(ROOT, name), os.path.join(V, name))
    tv = os.path.join(V, "textures"); os.makedirs(tv, exist_ok=True)
    for t in os.listdir(os.path.join(ROOT, "textures")): shutil.copy2(os.path.join(ROOT, "textures", t), os.path.join(tv, t))
    todo = [r for r in cat if not ids or r["id"] in ids]
    total = 0
    for r in todo: total += export(r)
    if not ids:
        live = {r["id"] for r in cat}
        for f in os.listdir(os.path.join(V, "data")):
            if f.endswith(".json") and f[:-5] not in live: os.remove(os.path.join(V, "data", f))
        for f in os.listdir(tv):
            if not os.path.exists(os.path.join(ROOT, "textures", f)): os.remove(os.path.join(tv, f))
    print(f"{len(todo)} assets exported, {total / 1e6:.1f} MB of GLB")


if __name__ == "__main__":
    main(set(sys.argv[1:]))

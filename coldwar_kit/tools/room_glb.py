"""Small glTF 2.0 binary reader / transform helpers shared by room.py and room_check.py.

Read-only access to the kit's GLB files: node tree, world matrices, triangle soups per node and
material, collider hulls.  No dependency on the asset builders."""
import json, math, os, struct
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS = os.path.join(ROOT, "assets")
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class GLB:
    def __init__(self, path):
        self.path = path
        b = open(path, "rb").read()
        jl = struct.unpack_from("<I", b, 12)[0]
        self.g = json.loads(b[20:20 + jl])
        off = 20 + jl
        self.bin = b""
        if off < len(b):
            bl = struct.unpack_from("<I", b, off)[0]
            self.bin = b[off + 8: off + 8 + bl]
        self._world = None

    # ------------------------------------------------------------ accessors
    def acc(self, i):
        a = self.g["accessors"][i]; v = self.g["bufferViews"][a["bufferView"]]
        dt = CT[a["componentType"]]; n = NC[a["type"]]
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", 0)
        if stride and stride != n * np.dtype(dt).itemsize:
            raw = np.frombuffer(self.bin, np.uint8, count=stride * (a["count"] - 1) + n * np.dtype(dt).itemsize, offset=off)
            out = np.stack([np.frombuffer(raw[k * stride: k * stride + n * np.dtype(dt).itemsize].tobytes(), dt) for k in range(a["count"])])
        else:
            out = np.frombuffer(self.bin, dt, count=a["count"] * n, offset=off).reshape(a["count"], n)
        if a.get("normalized"):
            out = out.astype(np.float32) / float(np.iinfo(dt).max)
        return out if n > 1 else out[:, 0]

    # ------------------------------------------------------------ nodes
    @property
    def nodes(self): return self.g.get("nodes", [])

    def local(self, i):
        return node_matrix(self.nodes[i])

    def roots(self):
        return self.g["scenes"][self.g.get("scene", 0)]["nodes"]

    def world(self):
        """{node index: 4x4 matrix in file space}"""
        if self._world is None:
            W = {}
            def walk(i, M):
                W[i] = M @ self.local(i)
                for c in self.nodes[i].get("children", []): walk(c, W[i])
            for r in self.roots(): walk(r, np.eye(4))
            self._world = W
        return self._world

    def parent_of(self):
        P = {}
        for i, n in enumerate(self.nodes):
            for c in n.get("children", []): P[c] = i
        return P

    def node_index(self, name):
        for i, n in enumerate(self.nodes):
            if n.get("name") == name: return i
        return None

    def mesh_tris(self, mesh_index, M=None):
        """[(material name, P (n,3) world, I (m,3))] for one glTF mesh, transformed by M."""
        out = []
        for pr in self.g["meshes"][mesh_index]["primitives"]:
            P = self.acc(pr["attributes"]["POSITION"]).astype(np.float64)
            I = self.acc(pr["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in pr else np.arange(len(P)).reshape(-1, 3)
            if M is not None: P = P @ M[:3, :3].T + M[:3, 3]
            mi = pr.get("material")
            mn = self.g["materials"][mi]["name"] if mi is not None else None
            out.append((mn, P, I))
        return out

    def tris(self, skip_nodes=(), only_nodes=None, M=None, skip_mats=()):
        """All triangles in file space (optionally times M): list of (node name, material, P, I)."""
        W = self.world(); out = []
        for i, n in enumerate(self.nodes):
            if "mesh" not in n: continue
            nm = n.get("name")
            if nm in skip_nodes or (only_nodes is not None and nm not in only_nodes): continue
            MM = W[i] if M is None else M @ W[i]
            for mn, P, I in self.mesh_tris(n["mesh"], MM):
                if mn in skip_mats: continue
                out.append((nm, mn, P, I))
        return out


_cache = {}
def load(path):
    if path not in _cache: _cache[path] = GLB(path)
    return _cache[path]

def load_catalog():
    """catalog.json, plus records synthesized from disk for asset folders the catalog does not list yet
    (an id-only rebuild does not rewrite catalog.json).  Bounds come from LOD0's accessor min/max."""
    cat = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "catalog.json")))}
    for aid in sorted(os.listdir(ASSETS)):
        d = os.path.join(ASSETS, aid)
        if aid in cat or not os.path.isfile(os.path.join(d, f"{aid}_LOD0.glb")): continue
        lods, q = [], 0
        while os.path.isfile(os.path.join(d, f"{aid}_LOD{q}.glb")):
            g = GLB(os.path.join(d, f"{aid}_LOD{q}.glb"))
            lods.append({"file": f"{aid}_LOD{q}.glb", "tris": sum(g.g["accessors"][p["indices"]]["count"] // 3 for m in g.g["meshes"] for p in m["primitives"]),
                         "kb": round(os.path.getsize(os.path.join(d, f"{aid}_LOD{q}.glb")) / 1024, 1)}); q += 1
        g = GLB(os.path.join(d, f"{aid}_LOD0.glb"))
        pos = [g.g["accessors"][p["attributes"]["POSITION"]] for m in g.g["meshes"] for p in m["primitives"]]
        mn = [round(min(a["min"][k] for a in pos), 4) for k in range(3)]; mx = [round(max(a["max"][k] for a in pos), 4) for k in range(3)]
        rec = {"id": aid, "category": "Kit", "placement": "shell", "description": "(synthesized from disk: not yet in catalog.json)", "lods": lods,
               "materials": sorted({m["name"] for m in g.g.get("materials", [])}), "bounds_min": mn, "bounds_max": mx,
               "size_m": [round(b - a, 4) for a, b in zip(mn, mx)], "synthesized": True}
        if os.path.isfile(os.path.join(d, f"{aid}_collider.glb")): rec["collider"] = {"file": f"{aid}_collider.glb"}
        if os.path.isfile(os.path.join(d, f"{aid}_lights.glb")): rec["lights_file"] = f"{aid}_lights.glb"
        cat[aid] = rec
    return cat

def asset_file(aid, kind="LOD0"):
    if kind == "collider": return os.path.join(ASSETS, aid, f"{aid}_collider.glb")
    if kind == "lights": return os.path.join(ASSETS, aid, f"{aid}_lights.glb")
    return os.path.join(ASSETS, aid, f"{aid}_{kind}.glb")


# ---------------------------------------------------------------- math
def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 1e-12)) * 2
        q = [0.0] * 4; q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    q = np.asarray(q); q /= np.linalg.norm(q)
    if q[3] < 0: q = -q
    return [float(v) for v in q]

def node_matrix(n):
    if "matrix" in n: return np.array(n["matrix"], float).reshape(4, 4).T
    M = np.eye(4)
    R = quat_to_mat(n.get("rotation", (0, 0, 0, 1)))
    S = np.diag(n.get("scale", (1, 1, 1)))
    M[:3, :3] = R @ S; M[:3, 3] = n.get("translation", (0, 0, 0))
    return M

def trs(t=(0, 0, 0), q=(0, 0, 0, 1), s=(1, 1, 1)):
    M = np.eye(4); M[:3, :3] = quat_to_mat(q) @ np.diag(s); M[:3, 3] = t; return M

def yaw_quat(deg):
    a = math.radians(deg) / 2; return [0.0, math.sin(a), 0.0, math.cos(a)]

def axis_quat(axis, deg):
    a = math.radians(deg) / 2; ax = np.asarray(axis, float); ax /= np.linalg.norm(ax)
    return [float(ax[0] * math.sin(a)), float(ax[1] * math.sin(a)), float(ax[2] * math.sin(a)), math.cos(a)]

def qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]

def L2W(x, y, z=0.0):
    """layout (x east, y north, z up) -> world (x, z_up, -y)"""
    return np.array([x, z, -y], float)


# ---------------------------------------------------------------- vertical ray casting (support solver)
def surface_below(P, tris_P, tris_I, ytop=None):
    """For points P (n,3): highest triangle surface y at the point's (x,z) that lies at or below
    the point's y + 1e-4 (or below ytop if given).  -inf where none."""
    out = np.full(len(P), -np.inf)
    if len(tris_I) == 0: return out
    A, B, C = tris_P[tris_I[:, 0]], tris_P[tris_I[:, 1]], tris_P[tris_I[:, 2]]
    mnx = np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0]); mxx = np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0])
    mnz = np.minimum(np.minimum(A[:, 2], B[:, 2]), C[:, 2]); mxz = np.maximum(np.maximum(A[:, 2], B[:, 2]), C[:, 2])
    den = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
    ok = np.abs(den) > 1e-14
    for k, p in enumerate(P):
        sel = ok & (mnx <= p[0] + 1e-9) & (mxx >= p[0] - 1e-9) & (mnz <= p[2] + 1e-9) & (mxz >= p[2] - 1e-9)
        if not sel.any(): continue
        a, b, c, d = A[sel], B[sel], C[sel], den[sel]
        l1 = ((b[:, 2] - c[:, 2]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[2] - c[:, 2])) / d
        l2 = ((c[:, 2] - a[:, 2]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[2] - c[:, 2])) / d
        l3 = 1 - l1 - l2
        ins = (l1 >= -1e-7) & (l2 >= -1e-7) & (l3 >= -1e-7)
        if not ins.any(): continue
        y = l1[ins] * a[ins, 1] + l2[ins] * b[ins, 1] + l3[ins] * c[ins, 1]
        lim = (p[1] + 1e-4) if ytop is None else ytop
        y = y[y <= lim]
        if len(y): out[k] = y.max()
    return out

def surface_above(P, tris_P, tris_I):
    """Lowest triangle y above each point (x,z) (any height).  +inf where none."""
    out = np.full(len(P), np.inf)
    A, B, C = tris_P[tris_I[:, 0]], tris_P[tris_I[:, 1]], tris_P[tris_I[:, 2]]
    mnx = np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0]); mxx = np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0])
    mnz = np.minimum(np.minimum(A[:, 2], B[:, 2]), C[:, 2]); mxz = np.maximum(np.maximum(A[:, 2], B[:, 2]), C[:, 2])
    den = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
    ok = np.abs(den) > 1e-14
    for k, p in enumerate(P):
        sel = ok & (mnx <= p[0]) & (mxx >= p[0]) & (mnz <= p[2]) & (mxz >= p[2])
        if not sel.any(): continue
        a, b, c, d = A[sel], B[sel], C[sel], den[sel]
        l1 = ((b[:, 2] - c[:, 2]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[2] - c[:, 2])) / d
        l2 = ((c[:, 2] - a[:, 2]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[2] - c[:, 2])) / d
        l3 = 1 - l1 - l2
        ins = (l1 >= -1e-7) & (l2 >= -1e-7) & (l3 >= -1e-7)
        if not ins.any(): continue
        y = l1[ins] * a[ins, 1] + l2[ins] * b[ins, 1] + l3[ins] * c[ins, 1]
        out[k] = y.min()
    return out

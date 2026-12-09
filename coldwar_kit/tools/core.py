"""Mesh toolkit + glTF 2.0 binary writer for the living room asset set.

Conventions
  meters, +Y up, front of an asset faces +Z
  floor items: origin at bottom centre of the footprint
  wall items:  origin on the wall plane at floor level (install height is baked in), item sits in +Z
  ceiling items: origin at the ceiling attach point, item hangs in -Y
  UVs: tiling materials use metric box/cylindrical UVs divided by the material's tile size,
       so texel density is identical on every asset that shares a material.
"""
import json, math, struct, os
import numpy as np

# ------------------------------------------------------------------ matrices
def T(x=0, y=0, z=0):
    M = np.eye(4); M[:3, 3] = (x, y, z); return M
def S(x=1, y=None, z=None):
    y = x if y is None else y; z = x if z is None else z
    return np.diag([x, y, z, 1.0])
def Rx(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[1:3, 1:3] = [[c, -s], [s, c]]; return M
def Ry(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c; return M
def Rz(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[:2, :2] = [[c, -s], [s, c]]; return M
def chain(*Ms):
    R = np.eye(4)
    for M in Ms: R = R @ M
    return R
D = math.radians

# ------------------------------------------------------------------ mesh
class Mesh:
    def __init__(self, P, N, UV, I, mat):
        self.P = np.asarray(P, np.float64).reshape(-1, 3)
        self.N = np.asarray(N, np.float64).reshape(-1, 3)
        self.UV = np.asarray(UV, np.float64).reshape(-1, 2)
        self.I = np.asarray(I, np.int64).reshape(-1, 3)
        self.mat = mat
        self.node = None   # optional: name of a separate glTF child node (door, drawer, screen, lamp state...)
        self.pivot = None  # optional: (x,y,z) in asset space = that node's origin (hinge axis, slide origin)
    def copy(self, mat=None):
        m = Mesh(self.P.copy(), self.N.copy(), self.UV.copy(), self.I.copy(), mat or self.mat)
        m.node, m.pivot = self.node, self.pivot
        if getattr(self, "COL", None) is not None: m.COL = self.COL.copy()   # optional per-vertex RGB tint -> COLOR_0
        if getattr(self, "WIND", None) is not None: m.WIND = self.WIND.copy()   # optional per-vertex wind data (n,4) 0..1 -> _WIND
        return m
    def xf(self, M):
        m = self.copy()
        m.P = (np.c_[m.P, np.ones(len(m.P))] @ M.T)[:, :3]
        Nm = np.linalg.inv(M[:3, :3]).T
        n = m.N @ Nm.T
        m.N = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        if np.linalg.det(M[:3, :3]) < 0: m.I = m.I[:, ::-1].copy()
        return m
    def flip(self):
        m = self.copy(); m.I = m.I[:, ::-1].copy(); m.N = -m.N; return m
    @property
    def tris(self): return len(self.I)

def merge(meshes):
    meshes = [m for m in meshes if m is not None and len(m.I)]
    P, N, UV, I, off = [], [], [], [], 0
    for m in meshes:
        P.append(m.P); N.append(m.N); UV.append(m.UV); I.append(m.I + off); off += len(m.P)
    out = Mesh(np.vstack(P), np.vstack(N), np.vstack(UV), np.vstack(I), meshes[0].mat)
    if any(getattr(m, "COL", None) is not None for m in meshes):   # optional tint: meshes without one are white
        out.COL = np.vstack([m.COL if getattr(m, "COL", None) is not None else np.ones((len(m.P), 3)) for m in meshes])
    if any(getattr(m, "WIND", None) is not None for m in meshes):   # optional wind data: meshes without it are rigid (zeros)
        out.WIND = np.vstack([m.WIND if getattr(m, "WIND", None) is not None else np.zeros((len(m.P), 4)) for m in meshes])
    return out

def fix_winding(m):
    """Make every triangle CCW as seen from the side its vertex normals point to."""
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = m.N[m.I].sum(1)
    bad = np.einsum("ij,ij->i", fn, vn) < 0
    m.I[bad] = m.I[bad][:, ::-1]
    return m

def weld_normals(m, eps=1e-5, keep_sharp=None):
    """Area-weighted smooth normals, averaged across duplicate positions (seams).
    keep_sharp: degrees; vertices whose original normal differs more than this from the
    averaged one keep their own normal (preserves intended hard edges)."""
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    key = np.round(m.P / eps).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1)
    acc = np.zeros((inv.max() + 1, 3))
    for k in range(3): np.add.at(acc, inv[m.I[:, k]], fn)
    n = acc[inv]; n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    if keep_sharp is not None:
        dot = np.einsum("ij,ij->i", n, m.N)
        keep = dot < math.cos(D(keep_sharp))
        n[keep] = m.N[keep]
    m.N = n; return m

# ------------------------------------------------------------------ UV projections
def box_uv(m, grain=0):
    """Metric box projection in the mesh's current (local) frame. The V axis follows the
    grain axis (0=x,1=y,2=z) wherever the face allows it."""
    a = np.abs(m.N).argmax(1); uv = np.zeros((len(m.P), 2))
    for d in range(3):
        sel = a == d
        if not sel.any(): continue
        o = [k for k in range(3) if k != d]
        if grain in o:
            v_ax = grain; u_ax = o[0] if o[1] == grain else o[1]
        else:
            u_ax, v_ax = o
        uv[sel, 0] = m.P[sel, u_ax]; uv[sel, 1] = m.P[sel, v_ax]
    m.UV = uv; return m

# ------------------------------------------------------------------ primitives
def _samples(h, r, seg, div):
    hi = max(h - r, 0.0)
    mid = list(np.linspace(-hi, hi, div + 2)) if hi > 1e-9 else [0.0]
    if r <= 0 or seg == 0: return np.array(mid)
    band = [hi + r * math.tan(k / seg * math.pi / 4) for k in range(1, seg + 1)]
    return np.array([-b for b in band[::-1]] + mid + band)

def rbox(w, h, d, r=0.0, seg=2, mat="M", div=(0, 0, 0), grain=0, bulge=0.0, bulge_axis=1, center=False):
    """Rounded box. Origin bottom centre unless center=True. bulge inflates the faces normal to
    bulge_axis (cushions/pillows); needs div>0 on the other two axes to look soft."""
    r = min(r, w / 2, h / 2, d / 2) if (r > 0 and seg > 0) else 0.0  # seg 0 = hard box (LOD)
    hs = np.array([w / 2, h / 2, d / 2])
    smp = [_samples(hs[i], r, seg, div[i]) for i in range(3)]
    P, N, I = [], [], []
    for ax in range(3):
        a, b = [k for k in range(3) if k != ax]
        for sgn in (-1, 1):
            A, B = np.meshgrid(smp[a], smp[b], indexing="ij")
            p = np.zeros(A.shape + (3,)); p[..., a] = A; p[..., b] = B; p[..., ax] = sgn * hs[ax]
            p = p.reshape(-1, 3)
            if r > 0:
                inner = np.maximum(hs - r, 0)
                q = np.clip(p, -inner, inner); dv = p - q
                n = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-12)
                pos = q + n * r
            else:
                n = np.zeros_like(p); n[:, ax] = sgn; pos = p
            na, nb = A.shape; base = len(P) and sum(len(x) for x in P) or 0
            idx = np.arange(na * nb).reshape(na, nb) + base
            q0 = idx[:-1, :-1].ravel(); q1 = idx[1:, :-1].ravel(); q2 = idx[1:, 1:].ravel(); q3 = idx[:-1, 1:].ravel()
            I.append(np.c_[q0, q1, q2]); I.append(np.c_[q0, q2, q3])
            P.append(pos); N.append(n)
    m = Mesh(np.vstack(P), np.vstack(N), np.zeros((sum(len(x) for x in P), 2)), np.vstack(I), mat)
    fix_winding(m)
    if bulge:
        o = [k for k in range(3) if k != bulge_axis]
        f = np.clip(1 - (m.P[:, o[0]] / hs[o[0]]) ** 2, 0, 1) * np.clip(1 - (m.P[:, o[1]] / hs[o[1]]) ** 2, 0, 1)
        m.P[:, bulge_axis] += np.sign(m.P[:, bulge_axis]) * bulge * f ** 0.7
        weld_normals(m)
    box_uv(m, grain)
    if not center: m.P[:, 1] -= m.P[:, 1].min()
    return m

def box(w, h, d, mat="M", grain=0, center=False):
    return rbox(w, h, d, 0.0, 0, mat, grain=grain, center=center)

class Prof:
    """2D profile builder for lathes and slab edges: points (r, y)."""
    def __init__(self, r, y): self.p = [(r, y)]
    def line(self, r, y, n=1):
        r0, y0 = self.p[-1]
        for k in range(1, n + 1): self.p.append((r0 + (r - r0) * k / n, y0 + (y - y0) * k / n))
        return self
    def bez(self, c1, c2, e, n=6):
        p0 = np.array(self.p[-1]); c1, c2, e = map(np.array, (c1, c2, e))
        for k in range(1, n + 1):
            t = k / n; u = 1 - t
            self.p.append(tuple(u ** 3 * p0 + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t ** 3 * e))
        return self
    def arc(self, cr, cy, rad, a0, a1, n=4):
        for k in range(1, n + 1):
            a = D(a0 + (a1 - a0) * k / n); self.p.append((cr + rad * math.cos(a), cy + rad * math.sin(a)))
        return self
    def pts(self): return list(self.p)

def _profile_normals(pts, sharp):
    """Split a polyline profile into entries (r,y,nr,ny,s, connect_to_next)."""
    P = np.array(pts, float); n = len(P)
    seg = np.diff(P, axis=0); L = np.linalg.norm(seg, axis=1); L[L == 0] = 1e-12
    t = seg / L[:, None]; sn = np.c_[t[:, 1], -t[:, 0]]  # surface outside is on the right of the walk
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out = []
    for i in range(n):
        if i == 0: out.append((*P[i], *sn[0], s[i])); continue
        if i == n - 1: out.append((*P[i], *sn[-1], s[i])); continue
        a, b = sn[i - 1], sn[i]
        if np.dot(a, b) < math.cos(D(sharp)):
            out.append((*P[i], *a, s[i])); out.append((*P[i], *b, s[i]))
        else:
            nn = a + b; nn /= np.linalg.norm(nn) + 1e-12; out.append((*P[i], *nn, s[i]))
    return out

def lathe(pts, seg=24, mat="M", sharp=40, uv_scale=None, arc=(0, 360)):
    """Revolve a (r,y) profile around +Y. Walk the profile so the outside is on the right:
    bottom centre -> out -> up -> top centre for a solid."""
    prof = _profile_normals(pts, sharp)
    full = abs(arc[1] - arc[0]) >= 360
    R = max(max(p[0] for p in prof), 1e-3)
    cols = seg + 1
    P, N, UV = [], [], []
    for (r, y, nr, ny, s) in prof:
        for j in range(cols):
            a = D(arc[0] + (arc[1] - arc[0]) * j / seg)
            sa, ca = math.sin(a), math.cos(a)
            P.append((r * sa, y, r * ca)); N.append((nr * sa, ny, nr * ca))
            UV.append((a * R, s))
    I = []
    for i in range(len(prof) - 1):
        (r0, y0, *_), (r1, y1, *_) = prof[i][:2], prof[i + 1][:2]
        if abs(r0 - r1) < 1e-12 and abs(y0 - y1) < 1e-12: continue  # split corner
        for j in range(seg):
            a, b = i * cols + j, i * cols + j + 1
            c, d = (i + 1) * cols + j, (i + 1) * cols + j + 1
            if r0 < 1e-9: I.append((a, c, d))
            elif r1 < 1e-9: I.append((a, c, b))
            else: I += [(a, c, b), (b, c, d)]
    m = Mesh(P, N, UV, I, mat)
    return fix_winding(m)

def _frames(path):
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    up = np.array([0, 1, 0]) if abs(tg[0][1]) < 0.9 else np.array([1, 0, 0])
    nrm = np.cross(tg[0], up); nrm /= np.linalg.norm(nrm)
    Ns = [nrm]
    for i in range(1, n):
        v = np.cross(tg[i - 1], tg[i]); sv = np.linalg.norm(v)
        nn = Ns[-1]
        if sv > 1e-9:
            v /= sv; ang = math.acos(np.clip(np.dot(tg[i - 1], tg[i]), -1, 1))
            nn = nn * math.cos(ang) + np.cross(v, nn) * math.sin(ang) + v * np.dot(v, nn) * (1 - math.cos(ang))
        Ns.append(nn / np.linalg.norm(nn))
    Ns = np.array(Ns); Bs = np.cross(tg, Ns)
    return path, tg, Ns, Bs

def tube(path, radius, seg=8, mat="M", caps=(True, True), shape=None):
    """Sweep a circle (or a closed 2D cross-section `shape`, list of (x,y) CCW) along a 3D path.
    radius may be scalar or per-point array (scales the section)."""
    path, tg, Ns, Bs = _frames(path); n = len(path)
    rad = np.full(n, radius, float) if np.isscalar(radius) else np.asarray(radius, float)
    if shape is None:
        shape = [(math.cos(2 * math.pi * k / seg), math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    shape = np.asarray(shape, float); ns = len(shape)
    # section normals (2D) for a closed CCW polygon: average of edge normals
    e = np.roll(shape, -1, 0) - shape; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
    sn = en + np.roll(en, 1, 0); sn /= np.linalg.norm(sn, axis=1, keepdims=True)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    perim = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([shape, shape[:1]]), axis=0), axis=1))]
    P, N, UV = [], [], []
    for i in range(n):
        for k in range(ns + 1):
            kk = k % ns
            p = path[i] + (Ns[i] * shape[kk, 0] + Bs[i] * shape[kk, 1]) * rad[i]
            nn = Ns[i] * sn[kk, 0] + Bs[i] * sn[kk, 1]
            P.append(p); N.append(nn); UV.append((perim[k] * rad.mean(), L[i]))
    I = []
    W = ns + 1
    for i in range(n - 1):
        for k in range(ns):
            a, b, c, d = i * W + k, i * W + k + 1, (i + 1) * W + k, (i + 1) * W + k + 1
            I += [(a, b, d), (a, d, c)]
    m = Mesh(P, N, UV, I, mat); fix_winding(m)
    parts = [m]
    for end, on in ((0, caps[0]), (n - 1, caps[1])):
        if not on: continue
        c = path[end]; nn = -tg[0] if end == 0 else tg[-1]
        ring = [c + (Ns[end] * s[0] + Bs[end] * s[1]) * rad[end] for s in shape]
        cp = np.vstack([c] + ring)
        ci = [(0, 1 + k, 1 + (k + 1) % ns) for k in range(ns)]
        cm = Mesh(cp, np.tile(nn, (len(cp), 1)), np.zeros((len(cp), 2)), ci, mat); fix_winding(cm)
        parts.append(cm)
    return merge(parts)

def outline_rrect(w, d, r, n=4):
    pts = []
    for cx, cz, a0 in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180), (w / 2 - r, -d / 2 + r, 270)):
        for k in range(n + 1):
            a = D(a0 + 90 * k / n); pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts

def outline_super(w, d, e=4.0, n=48):
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n; c, s = math.cos(t), math.sin(t)
        pts.append((w / 2 * np.sign(c) * abs(c) ** (2 / e), d / 2 * np.sign(s) * abs(s) ** (2 / e)))
    return pts

def outline_circle(r, n=32):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]

def slab(outline, prof, mat="M", sharp=40, grain=0, caps=(True, True)):
    """Extrude a convex outline (x,z; any winding) with an edge profile [(offset_out, y)] walked
    bottom -> outer edge -> top. Bottom and top get flat fan caps."""
    O = np.asarray(outline, float)
    if np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]) < 0: O = O[::-1]
    k = len(O)
    e = np.roll(O, -1, 0) - O; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
    # outward normal for CCW in (x,z) with z "up" in 2D is (ey, -ex) -> check sign against centroid
    cen = O.mean(0)
    if np.dot(en[0], (O[0] + O[1]) / 2 - cen) < 0: en = -en
    vn = en + np.roll(en, 1, 0); vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    # scale offsets at corners so straight edges keep their offset distance
    cosh = np.einsum("ij,ij->i", vn, en); sc = 1 / np.clip(cosh, 0.3, 1)
    prof_e = _profile_normals([(o, y) for o, y in prof], sharp)
    P, N = [], []
    for (o, y, no, ny, s) in prof_e:
        for i in range(k + 1):
            ii = i % k
            P.append((O[ii, 0] + vn[ii, 0] * o * sc[ii], y, O[ii, 1] + vn[ii, 1] * o * sc[ii]))
            N.append((vn[ii, 0] * no, ny, vn[ii, 1] * no))
    I = []; W = k + 1
    for j in range(len(prof_e) - 1):
        if prof_e[j][:2] == prof_e[j + 1][:2]: continue
        for i in range(k):
            a, b, c, d = j * W + i, j * W + i + 1, (j + 1) * W + i, (j + 1) * W + i + 1
            I += [(a, b, d), (a, d, c)]
    side = fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, mat))
    parts = [side]
    for idx, ny, on in ((0, -1.0, caps[0]), (-1, 1.0, caps[1])):
        if not on: continue
        o, y = prof[idx]
        ring = [(O[i, 0] + vn[i, 0] * o * sc[i], y, O[i, 1] + vn[i, 1] * o * sc[i]) for i in range(k)]
        cp = np.vstack([(cen[0], y, cen[1])] + ring)
        ci = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)]
        parts.append(fix_winding(Mesh(cp, np.tile((0, ny, 0), (len(cp), 1)), np.zeros((len(cp), 2)), ci, mat)))
    m = merge(parts); box_uv(m, grain); return m

def grid(w, d, nu=1, nv=1, mat="M", uv01=False):
    """Flat +Y facing plane centred at origin."""
    xs = np.linspace(-w / 2, w / 2, nu + 1); zs = np.linspace(-d / 2, d / 2, nv + 1)
    X, Z = np.meshgrid(xs, zs, indexing="ij"); P = np.c_[X.ravel(), np.zeros(X.size), Z.ravel()]
    UV = np.c_[(X.ravel() / w + 0.5), (Z.ravel() / d + 0.5)] if uv01 else P[:, [0, 2]]
    idx = np.arange(X.size).reshape(X.shape); I = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, dd = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            I += [(a, dd, c), (a, c, b)]
    return fix_winding(Mesh(P, np.tile((0, 1, 0), (len(P), 1)), UV, I, mat))

# ------------------------------------------------------------------ glTF writer
F32, U16, U32 = 5126, 5123, 5125
class _Bin:
    def __init__(self): self.b = bytearray(); self.views = []; self.accs = []
    def add(self, arr, ctype, typ, target=None, minmax=False):
        while len(self.b) % 4: self.b += b"\0"
        data = arr.tobytes(); v = {"buffer": 0, "byteOffset": len(self.b), "byteLength": len(data)}
        if target: v["target"] = target
        self.b += data; self.views.append(v)
        a = {"bufferView": len(self.views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if minmax: a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
        self.accs.append(a); return len(self.accs) - 1

def _glb(path, gltf, binb):
    gltf["buffers"] = [{"byteLength": len(binb.b)}]
    gltf["bufferViews"] = binb.views; gltf["accessors"] = binb.accs
    js = json.dumps(gltf, separators=(",", ":")).encode(); js += b" " * ((4 - len(js) % 4) % 4)
    bb = bytes(binb.b) + b"\0" * ((4 - len(binb.b) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bb)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bb), 0x004E4942) + bb)
    return os.path.getsize(path)

def write_asset(path, name, meshes, MATS, tex_rel, **kw):
    """meshes: list of Mesh. Merged into one primitive per material per node (one draw call per
    material). Mesh.node / Mesh.pivot tags become child nodes. Optional keywords (see
    gltf_writer.write_asset): lights=[...], hulls=[...] (embed UCX), uv2=True (TEXCOORD_1 lightmap
    UVs), ao=bake.AOBaker (COLOR_0 ambient occlusion)."""
    try:
        import gltf_writer
    except ImportError:
        gltf_writer = None
    if gltf_writer is None: return _write_asset_legacy(path, name, meshes, MATS, tex_rel)
    return gltf_writer.write_asset(path, name, meshes, MATS, tex_rel, **kw)

def _write_asset_legacy(path, name, meshes, MATS, tex_rel):
    """meshes: list of Mesh. Merged into one primitive per material (one draw call per material)."""
    by = {}
    for m in meshes:
        if m is None or not len(m.I): continue
        by.setdefault(m.mat, []).append(m)
    g = {"asset": {"version": "2.0", "generator": "living_room_assets/tools"}, "scene": 0,
         "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}], "materials": [],
         "textures": [], "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]}
    used_ext = set(); img_index = {}; prims = []; binb = _Bin(); tris = 0
    def tex(fn):
        if fn not in img_index:
            g["images"].append({"uri": tex_rel + fn, "name": os.path.splitext(fn)[0]})
            g["textures"].append({"sampler": 0, "source": len(g["images"]) - 1})
            img_index[fn] = len(g["textures"]) - 1
        return {"index": img_index[fn]}
    for mi, (mname, ms) in enumerate(sorted(by.items())):
        M = MATS[mname]; m = merge(ms)
        t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ar = np.linalg.norm(fn, axis=1)
        m.I = m.I[ar > 1e-12]; fn = fn[ar > 1e-12]  # drop zero-area triangles
        L = np.linalg.norm(m.N, axis=1); bad = L < .5
        if bad.any():  # repair cancelled normals (e.g. knife-edge seams) from adjacent faces
            acc = np.zeros_like(m.P)
            for k in range(3): np.add.at(acc, m.I[:, k], fn)
            m.N[bad] = acc[bad]; L = np.linalg.norm(m.N, axis=1)
        m.N = m.N / np.maximum(L, 1e-12)[:, None]
        uv = m.UV / M.get("tile", 1.0)
        P = m.P.astype(np.float32); Nn = m.N.astype(np.float32); UV = uv.astype(np.float32)
        I = m.I.reshape(-1).astype(np.uint16 if len(P) < 65536 else np.uint32)
        attrs = {"POSITION": binb.add(P, F32, "VEC3", 34962, True), "NORMAL": binb.add(Nn, F32, "VEC3", 34962),
                 "TEXCOORD_0": binb.add(UV, F32, "VEC2", 34962)}
        ia = binb.add(I, U16 if I.dtype == np.uint16 else U32, "SCALAR", 34963)
        prims.append({"attributes": attrs, "indices": ia, "material": mi}); tris += len(m.I)
        pbr = {"baseColorFactor": list(M.get("color", (1, 1, 1))) + [M.get("alpha", 1.0)],
               "metallicFactor": M.get("metal", 0.0), "roughnessFactor": M.get("rough", 0.6)}
        if "bc" in M: pbr["baseColorTexture"] = tex(M["bc"])
        if "mr" in M: pbr["metallicRoughnessTexture"] = tex(M["mr"])
        mat = {"name": mname, "pbrMetallicRoughness": pbr}
        if "n" in M: mat["normalTexture"] = {**tex(M["n"]), "scale": M.get("nscale", 1.0)}
        if "emit" in M:
            mat["emissiveFactor"] = list(M["emit"])
            if "emit_tex" in M: mat["emissiveTexture"] = tex(M["emit_tex"])
            if M.get("emit_strength", 1) != 1:
                mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": M["emit_strength"]}
                used_ext.add("KHR_materials_emissive_strength")
        if M.get("unlit"):
            mat.setdefault("extensions", {})["KHR_materials_unlit"] = {}; used_ext.add("KHR_materials_unlit")
        if M.get("blend"): mat["alphaMode"] = "BLEND"
        if M.get("mask"): mat["alphaMode"] = "MASK"; mat["alphaCutoff"] = M["mask"]
        if M.get("double"): mat["doubleSided"] = True
        g["materials"].append(mat)
    g["meshes"] = [{"name": name, "primitives": prims}]
    if used_ext: g["extensionsUsed"] = sorted(used_ext)
    for k in ("textures", "images"):
        if not g[k]: del g[k]
    if "textures" not in g: del g["samplers"]
    size = _glb(path, g, binb)
    allP = np.vstack([m.P for ms in by.values() for m in ms])
    return {"tris": tris, "bytes": size, "materials": len(by), "min": allP.min(0).round(4).tolist(), "max": allP.max(0).round(4).tolist()}

def hull_box(cx, cy, cz, w, h, d, M=None):
    P = np.array([(x, y, z) for x in (-w / 2, w / 2) for y in (-h / 2, h / 2) for z in (-d / 2, d / 2)]) + (cx, cy, cz)
    I = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    m = Mesh(P, P - (cx, cy, cz), np.zeros((8, 2)), I, "UCX"); fix_winding(m)
    return m.xf(M) if M is not None else m

def hull_prism(cx, cz, r0, r1, y0, y1, n=12):
    """Convex frustum (cylinder approx), circumscribed so it contains the round shape."""
    k = 1 / math.cos(math.pi / n)
    ring = lambda r, y: [(cx + r * k * math.cos(2 * math.pi * i / n), y, cz + r * k * math.sin(2 * math.pi * i / n)) for i in range(n)]
    P = np.array(ring(r0, y0) + ring(r1, y1) + [(cx, y0, cz), (cx, y1, cz)])
    I = []
    for i in range(n):
        j = (i + 1) % n
        I += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    c = np.array((cx, (y0 + y1) / 2, cz))
    return fix_winding(Mesh(P, P - c, np.zeros((len(P), 2)), I, "UCX"))

def write_colliders(path, name, hulls, parents=None, node_pivots=None):
    """UCX_<name>_NN convex hulls. A hull with .node set (a moving part: gate arm, door) is written
    under an empty transform node of that name placed at its pivot (hull.pivot, else node_pivots),
    vertices relative to it, so the engine can drive the collider with the same node as the mesh.
    parents {child: parent} nests those holder nodes like the LOD files (rest pose)."""
    binb = _Bin(); nodes = []; meshes = []; roots = []; holder = {}; piv = {}
    node_pivots = dict(node_pivots or {})
    def hold(nd):
        if nd in holder: return holder[nd]
        pv = np.asarray(piv.get(nd, node_pivots.get(nd, (0, 0, 0))), float); piv[nd] = pv
        nj = {"name": nd, "children": []}
        par = (parents or {}).get(nd)
        if par is not None:
            pi = hold(par); t = pv - piv[par]
            nodes.append(nj); holder[nd] = len(nodes) - 1; nodes[pi]["children"].append(holder[nd])
        else:
            t = pv; nodes.append(nj); holder[nd] = len(nodes) - 1; roots.append(holder[nd])
        if np.any(np.abs(t) > 0): nj["translation"] = [round(float(x), 6) for x in t]
        return holder[nd]
    for h in hulls:
        nd = getattr(h, "node", None)
        if nd is not None and getattr(h, "pivot", None) is not None: piv.setdefault(nd, np.asarray(h.pivot, float))
    for i, h in enumerate(hulls):
        nd = getattr(h, "node", None); P = h.P
        if nd is not None:
            hi = hold(nd); P = P - piv[nd]
        pa = binb.add(P.astype(np.float32), F32, "VEC3", 34962, True)
        ia = binb.add(h.I.reshape(-1).astype(np.uint16), U16, "SCALAR", 34963)
        meshes.append({"name": f"UCX_{name}_{i:02d}", "primitives": [{"attributes": {"POSITION": pa}, "indices": ia}]})
        nodes.append({"name": f"UCX_{name}_{i:02d}", "mesh": len(meshes) - 1})
        if nd is not None: nodes[hi]["children"].append(len(nodes) - 1)
        else: roots.append(len(nodes) - 1)
    for nj in nodes:
        if nj.get("children") == []: del nj["children"]
    g = {"asset": {"version": "2.0", "generator": "living_room_assets/tools"}, "scene": 0,
         "scenes": [{"nodes": roots}], "nodes": nodes, "meshes": meshes}
    _glb(path, g, binb)
    return len(hulls)

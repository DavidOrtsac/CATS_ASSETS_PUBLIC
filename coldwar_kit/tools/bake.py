"""Per-vertex ambient occlusion baked into COLOR_0 (pure numpy).

AOBaker(meshes, planes)  voxelises the asset's surfaces (LOD0) into an occupancy grid
baker.ao(P, N, double=False) -> (n,) occlusion factor in [floor, 1] per vertex

Rays: cosine-weighted hemisphere (Fibonacci set, rotated per vertex by a position hash so
regular patterns do not band), marched through the grid with growing steps; the first hit at
distance t occludes with weight 1 - smoothstep(t/R) (soft contact falloff). Analytic planes add the
floor under floor pieces, the ceiling over pendants and the wall behind wall-mounted pieces.
"""
import math
import numpy as np

RADIUS = None        # AO reach in metres; None = auto: clip(0.3 * sqrt(size), 0.04, 0.35), <= 0.6 * size
STRENGTH = 1.0       # ao = 1 - STRENGTH * occlusion
FLOOR = 0.40         # never darker than this (COLOR_0 multiplies albedo)
PLANE_REACH = 2.5    # floor / wall / ceiling planes occlude up to PLANE_REACH * radius (big occluders)
GEO_EXP = 2.0        # geometry hit weight 1 - (t/R)^GEO_EXP
NDIR = 32
MAXDIM = 256         # voxels along the longest axis
MIN_VOX = 0.0015
STEPS = 14


def _fib_hemisphere(n):
    """Cosine-weighted directions around +Z."""
    k = np.arange(n) + 0.5
    r = np.sqrt(k / n); phi = k * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1 - r * r, 0))], 1)


def _frame(n):
    ref = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    t = np.cross(ref, n); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    b = np.cross(n, t)
    return t, b


def _hash01(P):
    k = np.round(P * 1e4).astype(np.int64)
    h = (k[:, 0] * 73856093) ^ (k[:, 1] * 19349663) ^ (k[:, 2] * 83492791)
    return (h % 10007) / 10007.0


class AOBaker:
    def __init__(self, meshes, planes=(), radius=RADIUS, strength=STRENGTH, floor=FLOOR, ndir=NDIR):
        """meshes: iterable of (P (n,3), I (m,3)) in asset space.
        planes: iterable of (axis, value, side) - an infinite occluder plane axis=value; side=+1 means
        the occluded half-space is where coord > value (ceiling over a pendant), -1 below (floor)."""
        Ps = [np.asarray(P, float) for P, I in meshes if len(I)]
        tris = [np.asarray(P, float)[np.asarray(I)] for P, I in meshes if len(I)]
        T = np.concatenate(tris, 0) if tris else np.zeros((0, 3, 3))
        allP = np.vstack(Ps) if Ps else np.zeros((1, 3))
        lo, hi = allP.min(0), allP.max(0); ext = hi - lo
        self.size = float(ext.max())
        if radius is None:
            radius = min(float(np.clip(0.3 * np.sqrt(self.size), 0.04, 0.35)), 0.6 * self.size)
        self.radius = max(radius, 0.005)
        h = max(self.size / MAXDIM, MIN_VOX)
        self.h = h
        self.lo = lo - 2 * h
        self.dims = np.ceil((ext + 4 * h) / h).astype(np.int64) + 1
        self.occ = np.zeros(tuple(self.dims), bool)
        self.planes = list(planes)
        self.strength, self.floor = strength, floor
        self.dirs = _fib_hemisphere(ndir)
        self._voxelise(T)

    def _voxelise(self, T):
        if not len(T): return
        h = self.h
        e = np.stack([np.linalg.norm(T[:, 1] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                      np.linalg.norm(T[:, 0] - T[:, 2], axis=1)], 1).max(1)
        k = np.clip(np.ceil(e / (0.6 * h)), 1, 400).astype(np.int64)
        for kk in np.unique(k):
            sel = T[k == kk]
            i, j = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1), indexing="ij")
            ok = i + j <= kk
            a = (i[ok] / kk); b = (j[ok] / kk); c = 1 - a - b
            W = np.stack([c, a, b], 1)  # (s,3)
            step = max(1, 2_000_000 // len(W))
            for c in range(0, len(sel), step):
                self._mark(np.matmul(W[None], sel[c:c + step]).reshape(-1, 3))

    def _mark(self, pts):
        idx = ((pts - self.lo) * (1.0 / self.h)).astype(np.int32)   # pts are inside the padded grid
        d = self.dims
        lin = (idx[:, 0] * int(d[1]) + idx[:, 1]) * int(d[2]) + idx[:, 2]
        self.occ.reshape(-1)[lin] = True

    def occlusion(self, P, N, chunk=6000):
        P = np.asarray(P, float); N = np.asarray(N, float)
        N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
        out = np.zeros(len(P))
        R = self.radius; h = self.h
        # step distances: start 1.5 voxels out, geometric growth to R
        t0 = 1.0 * h
        ts = t0 * (R / t0) ** (np.arange(1, STEPS + 1) / STEPS) if R > t0 else np.array([R])
        ts = np.r_[0.0, ts]  # distance travelled beyond the start offset
        off = 1.75 * h
        flat = self.occ.reshape(-1); dims = self.dims
        for s in range(0, len(P), chunk):
            p = P[s:s + chunk]; n = N[s:s + chunk]
            t, b = _frame(n)
            ang = 2 * math.pi * _hash01(p)
            ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
            dx = self.dirs[None, :, 0] * ca - self.dirs[None, :, 1] * sa
            dy = self.dirs[None, :, 0] * sa + self.dirs[None, :, 1] * ca
            dz = np.broadcast_to(self.dirs[None, :, 2], dx.shape)
            D = dx[..., None] * t[:, None] + dy[..., None] * b[:, None] + dz[..., None] * n[:, None]  # (B,K,3)
            ov = ((p + n * off - self.lo) / h).astype(np.float32)            # origin in voxel units
            Dx, Dy, Dz = (np.ascontiguousarray(D[..., k], dtype=np.float32) for k in range(3))
            ox, oy, oz = (ov[:, k:k + 1] for k in range(3))
            dist = np.full(D.shape[:2], np.inf)
            d0, d1, d2 = (int(x) for x in dims)
            for tj in ts:
                st = np.float32(tj / h)
                qx = ox + Dx * st; qy = oy + Dy * st; qz = oz + Dz * st
                ix = qx.astype(np.int32); iy = qy.astype(np.int32); iz = qz.astype(np.int32)
                inside = (qx >= 0) & (qy >= 0) & (qz >= 0) & (ix < d0) & (iy < d1) & (iz < d2)
                lin = (ix * d1 + iy) * d2 + iz
                lin[~inside] = 0
                hit = flat[lin] & inside & np.isinf(dist)
                dist[hit] = tj + off
            w = 1 - np.clip(dist / R, 0, 1) ** GEO_EXP          # geometry hits
            Rp = PLANE_REACH * R
            for (ax, val, side) in self.planes:
                d = D[..., ax]; p0 = p[:, ax][:, None]
                with np.errstate(divide="ignore", invalid="ignore"):
                    tp = (val - p0) / d
                front = (p0 - val) * side <= 1e-4    # vertex is on the free side of the plane
                ok = (tp >= 0) & front & (d * side > 0) & (tp < dist)   # plane before any geometry hit
                # contact term (geometry reach, any facing) + far term (plane reach) for faces that
                # look at the plane: table undersides see the floor, a chair leg's side mostly not
                facing = np.clip(-n[:, ax] * (-side), 0, 1)[:, None]
                wp = np.maximum(1 - np.clip(tp / (0.6 * R), 0, 1) ** GEO_EXP, facing * (1 - np.clip(tp / Rp, 0, 1)))
                w = np.where(ok, np.maximum(w, wp), w)
            out[s:s + chunk] = w.mean(1)
        return out

    def ao(self, P, N, double=False):
        occ = self.occlusion(P, N)
        if double:
            occ = np.minimum(occ, self.occlusion(P, -np.asarray(N, float)))
        return np.clip(1 - self.strength * occ, self.floor, 1.0)


def smooth(values, I, P, N=None, iters=2, eps=1e-5):
    """Average over welded positions (with similar normals, so hard edges stay distinct),
    then a light Laplacian over mesh edges."""
    key = np.round(np.asarray(P) / eps).astype(np.int64)
    if N is not None: key = np.c_[key, np.round(np.asarray(N) * 3).astype(np.int64)]
    _, w = np.unique(key, axis=0, return_inverse=True); w = w.reshape(-1)
    v = values.astype(float).copy()
    nw = w.max() + 1 if len(w) else 0
    e = np.concatenate([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]]) if len(I) else np.zeros((0, 2), np.int64)
    a, b = w[e[:, 0]], w[e[:, 1]]
    acc = np.bincount(w, v, nw) / np.maximum(np.bincount(w, None, nw), 1)
    for _ in range(iters):
        s = np.bincount(a, acc[b], nw) + np.bincount(b, acc[a], nw)
        c = np.bincount(a, None, nw) + np.bincount(b, None, nw)
        acc = np.where(c > 0, 0.5 * acc + 0.5 * s / np.maximum(c, 1), acc)
    return acc[w]


def planes_for(P, override=None):
    """Infer occluder planes from the asset's placement convention (see README):
    floor pieces and props sit on y=0 -> floor below; ceiling pieces hang from y=0 -> ceiling above;
    thin wall-mounted pieces start at z=0 and sit in +Z -> wall behind.
    override: dict(floor=bool, ceiling=bool, wall=bool) from an ext module's AO export."""
    P = np.asarray(P, float); lo, hi = P.min(0), P.max(0)
    f = dict(floor=abs(lo[1]) < 3e-3 and hi[1] > 3e-3,
             ceiling=abs(hi[1]) < 3e-3 and lo[1] < -3e-3,
             wall=abs(lo[2]) < 1e-3 and hi[2] < 0.12)
    f.update({k: v for k, v in (override or {}).items() if k in f})
    pl = []
    if f["floor"]: pl.append((1, 0.0, -1))
    if f["ceiling"]: pl.append((1, 0.0, 1))
    if f["wall"]: pl.append((2, 0.0, -1))
    return pl


# ------------------------------------------------------------------ AO-driven refinement
def _split_part(m, mark, mid_ao, ao):
    """Red-green split of one mesh. mark (t,3) bool per triangle edge (v_j, v_j+1);
    mid_ao (t,3) AO value at those midpoints. Returns new mesh and AO per vertex."""
    I = m.I; t = len(I)
    if not mark.any(): return m, ao
    a = I; b = np.roll(I, -1, axis=1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * (len(m.P) + 1) + hi
    uk, first, inv = np.unique(key[mark], return_index=True, return_inverse=True)
    nv = len(m.P); newid = np.full(mark.shape, -1, np.int64); newid[mark] = nv + inv
    la, lb = lo[mark][first], hi[mark][first]
    Pm = 0.5 * (m.P[la] + m.P[lb]); Nm = m.N[la] + m.N[lb]
    Nm /= np.linalg.norm(Nm, axis=1, keepdims=True) + 1e-12
    Um = 0.5 * (m.UV[la] + m.UV[lb])
    m2 = m.copy(); m2.P = np.vstack([m.P, Pm]); m2.N = np.vstack([m.N, Nm]); m2.UV = np.vstack([m.UV, Um])
    ao2 = np.r_[ao, mid_ao[mark][first]]
    k = mark.sum(1); out = [I[k == 0]]
    for kk in (1, 2, 3):
        sel = np.nonzero(k == kk)[0]
        if not len(sel): continue
        mk = mark[sel]
        if kk == 1: r = np.argmax(mk, 1)                      # marked edge -> e0
        elif kk == 2: r = (np.argmin(mk, 1) + 1) % 3          # unmarked edge -> e2
        else: r = np.zeros(len(sel), np.int64)
        idx = (np.arange(3)[None, :] + r[:, None]) % 3
        v = np.take_along_axis(I[sel], idx, 1); mm = np.take_along_axis(newid[sel], idx, 1)
        v0, v1, v2 = v.T; m0, m1, m2_ = mm.T
        if kk == 1: out += [np.c_[v0, m0, v2], np.c_[m0, v1, v2]]
        elif kk == 2: out += [np.c_[m0, v1, m1], np.c_[v0, m0, m1], np.c_[v0, m1, v2]]
        else: out += [np.c_[v0, m0, m2_], np.c_[m0, v1, m1], np.c_[m2_, m1, v2], np.c_[m0, m1, m2_]]
    m2.I = np.vstack(out)
    return m2, ao2


def refine(parts, baker, doubles, tol=0.07, lmin=0.035, frac=0.15, passes=4, eps=1e-5):
    """Split long edges where the AO at the midpoint deviates from the linear interpolation by more
    than tol, so contact gradients have vertices to live on. Conforming across all parts (edges are
    matched by welded position), so no T-junctions. Adds at most frac * triangles.
    Returns (parts, ao per part)."""
    aos = [baker.ao(m.P, m.N, d) for m, d in zip(parts, doubles)]
    budget = int(frac * sum(len(m.I) for m in parts)); added = 0
    for _ in range(passes):
        if added >= budget: break
        allP = np.vstack([m.P for m in parts])
        _, w = np.unique(np.round(allP / eps).astype(np.int64), axis=0, return_inverse=True); w = w.reshape(-1)
        offs = np.cumsum([0] + [len(m.P) for m in parts]); W = w.max() + 1
        cand = []  # per part: (edge welded key, err, len, mid ao) for every triangle edge
        for pi, (m, d) in enumerate(zip(parts, doubles)):
            a = m.I; b = np.roll(m.I, -1, axis=1)
            L = np.linalg.norm(m.P[a] - m.P[b], axis=2)
            ok = L > lmin
            mid_ao = np.ones(a.shape); err = np.zeros(a.shape)
            if ok.any():
                pa, pb = a[ok], b[ok]
                Pm = 0.5 * (m.P[pa] + m.P[pb]); Nm = m.N[pa] + m.N[pb]
                Nm /= np.linalg.norm(Nm, axis=1, keepdims=True) + 1e-12
                v = baker.ao(Pm, Nm, d)
                mid_ao[ok] = v; err[ok] = np.abs(v - 0.5 * (aos[pi][pa] + aos[pi][pb]))
            wa, wb = w[a + offs[pi]], w[b + offs[pi]]
            ek = np.minimum(wa, wb) * W + np.maximum(wa, wb)
            cand.append((ek, err, L, mid_ao))
        EK = np.concatenate([c[0].ravel() for c in cand]); ER = np.concatenate([c[1].ravel() for c in cand])
        LL = np.concatenate([c[2].ravel() for c in cand])
        uk, inv = np.unique(EK, return_inverse=True)
        e_err = np.zeros(len(uk)); np.maximum.at(e_err, inv, ER)
        e_len = np.zeros(len(uk)); np.maximum.at(e_len, inv, LL)
        e_cnt = np.bincount(inv, minlength=len(uk))       # triangles that get split per edge
        sel = np.nonzero(e_err > tol)[0]
        if not len(sel): break
        sel = sel[np.argsort(-(e_err[sel] * e_len[sel]))]
        cost = np.cumsum(e_cnt[sel]); sel = sel[cost <= budget - added]
        if not len(sel): break
        chosen = np.zeros(len(uk), bool); chosen[sel] = True
        pos = 0; new_parts, new_aos = [], []
        for pi, (m, (ek, err, L, mid_ao)) in enumerate(zip(parts, cand)):
            n = ek.size; mark = chosen[inv[pos:pos + n]].reshape(ek.shape); pos += n
            before = len(m.I)
            m2, a2 = _split_part(m, mark, mid_ao, aos[pi])
            added += len(m2.I) - before
            new_parts.append(m2); new_aos.append(a2)
        parts, aos = new_parts, new_aos
    return parts, aos


def area_correct(m, a, baker, double=False, lbig=0.25):
    """Vertices of big triangles (edge > lbig) only see AO at their corner, which interpolates into
    long false gradients (a 2.8 m wall darkened all the way up by floor contact). For those
    triangles the corner value becomes the mean of samples walked from the corner towards the
    centroid; vertices then take the area-weighted mean of their triangles' estimates."""
    I = m.I
    if not len(I): return a
    t = m.P[I]; L = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2).max(1)
    big = L > lbig
    if not big.any(): return a
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) + 1e-12
    est = a[I].astype(float)                                   # (t,3) corner estimates
    bi = np.nonzero(big)[0]; tb = t[bi]; cen = tb.mean(1, keepdims=True)
    nb = m.N[I[bi]]                                            # corner normals
    acc = est[bi].copy(); n = 1
    for f in (0.2, 0.4, 0.6):
        p = tb + f * (cen - tb)
        acc += baker.ao(p.reshape(-1, 3), nb.reshape(-1, 3), double).reshape(-1, 3); n += 1
    est[bi] = acc / n
    num = np.bincount(I.ravel(), (est * area[:, None]).ravel(), len(m.P))
    den = np.bincount(I.ravel(), np.repeat(area, 3), len(m.P))
    return np.where(den > 0, num / np.maximum(den, 1e-30), a)

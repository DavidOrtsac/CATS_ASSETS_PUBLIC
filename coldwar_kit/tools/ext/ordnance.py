"""The Prototype's ordnance and ground gear (owner: ordnance / ground-gear worker). 1962, US Army test article.

Visual game models only: what shows from outside, at real proportions. No internals, no manufacturing data.
All makers, model numbers, lots and serials are invented.

Frames (metres, +Y up, +Z forward = the aircraft's nose, aircraft LEFT = +X), each per the gunship interface:
  Turret_Proto_Minigun  origin = centre of the top face of the 0.60 m mounting ring; hangs in -Y; gun along +Z at rest.
                        Attaches to SOCKET_Turret with identity rotation.
  RocketPod_19 / _7     origin = midpoint between the two suspension lugs (14 in = 0.356 m apart along Z), on the top
                        of the store skin; the lug eyes rise +0.035 m above it into the rack. Attach to SOCKET_HP_*.
  Rocket_275            origin = centre of mass, +Z forward.
  GroundHandlingWheels_Proto  origin = skid-tube centreline at the jack fitting (SOCKET_GHW_L / _R). Symmetric
                        about X (one wheel each side of the skid), so the same asset fits both sides.
  RotorTieDown_Proto, IntakeCovers_Proto  authored in Prototype_Gunship space (same transform as the airframe).

Texturing: one shared 2048 atlas set (T_Ord_BC/N/ORM, material M_Ord_Atlas) with unique UVs, as in ext/rifle.py:
every part is projected into its own islands (box or cylindrical per part), and make_textures() rasterises the LOD0
parts into the atlas and shades every texel from its 3D position, normal and curvature (olive-drab paint over
aluminium/steel, chips, fading, soot, grime, rivets, panel lines, stencils). Repeated parts (tube mouths, rocket
noses, bolts) are instanced: one island, many copies. Lower LODs reuse the LOD0 islands. Canvas uses a tileable
OD duck texture (M_Ord_Canvas, T_Ord_Canvas_BC/N 512).
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, box_uv, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, chaikin

ATLAS = (2048, 2048)
GUN_MAKER = "KELLOR-DRAKE ARMAMENT DIV."
POD_MAKER = "HALVERSON AERO PRODUCTS"
WHEEL_MAKER = "TRI-STATE AIRCRAFT EQUIP. CO."

MATS = {
    "M_Ord_Atlas":  dict(bc="T_Ord_BC.jpg", n="T_Ord_N.jpg", orm="T_Ord_ORM.jpg", mr="T_Ord_ORM.jpg", tile=1.0,
                         rough=1.0, metal=1.0, nscale=1.0),
    "M_Ord_Cover":  dict(bc="T_Ord_Cover_BC.jpg", n="T_Ord_Cover_N.jpg", orm="T_Ord_Cover_ORM.jpg", mr="T_Ord_Cover_ORM.jpg", tile=1.0,
                         rough=1.0, metal=1.0, nscale=1.0,
                         gltf_ext={"KHR_materials_sheen": {"sheenColorFactor": [0.08, 0.08, 0.055], "sheenRoughnessFactor": 0.7}}),
    "M_Ord_Canvas": dict(bc="T_Ord_Canvas_BC.jpg", n="T_Ord_Canvas_N.jpg", tile=0.25, rough=0.94, metal=0.0, nscale=1.0,
                         gltf_ext={"KHR_materials_sheen": {"sheenColorFactor": [0.09, 0.09, 0.06], "sheenRoughnessFactor": 0.65}}),
}


# =================================================================== geometry helpers (metres)
def lz(prof, seg, x=0.0, y=0.0, sharp=40, arc=(0, 360)):
    """Lathe about an axis parallel to Z through (x, y). prof = [(r, z)] walked rear -> front, outside on the right."""
    return lathe(prof, seg, "M", sharp, arc=arc).xf(chain(T(x, y, 0), Rx(D(90))))

def lx(prof, seg, y=0.0, z=0.0, sharp=40):
    """Lathe about an axis parallel to X through (y, z). prof = [(r, x)] walked -X -> +X."""
    return lathe(prof, seg, "M", sharp).xf(chain(T(0, y, z), Rz(D(-90))))

def ly(prof, seg, x=0.0, z=0.0, sharp=40):
    """Lathe about an axis parallel to Y. prof = [(r, y)] walked bottom -> top."""
    return lathe(prof, seg, "M", sharp).xf(T(x, 0, z))

def bx(x0, x1, y0, y1, z0, z1, r=0.0, seg=2):
    m = rbox(x1 - x0, y1 - y0, z1 - z0, r, seg if r > 0 else 0, "M", center=True)
    return m.xf(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))

def _earclip(Q):
    Q = np.asarray(Q, float); idx = list(range(len(Q))); tris = []
    def cr(a, b, c): return (Q[b, 0] - Q[a, 0]) * (Q[c, 1] - Q[a, 1]) - (Q[b, 1] - Q[a, 1]) * (Q[c, 0] - Q[a, 0])
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1; done = False
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(a, b, c) <= 1e-12: continue
            ok = True
            for p in idx:
                if p in (a, b, c): continue
                if cr(a, b, p) >= -1e-12 and cr(b, c, p) >= -1e-12 and cr(c, a, p) >= -1e-12: ok = False; break
            if ok:
                tris.append((a, b, c)); idx.pop(k); done = True; break
        if not done:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3: tris.append(tuple(idx))
    return tris

def bevel_prof(w0, w1, b, n=2):
    if b <= 0 or n == 0: return [(0.0, w0), (0.0, w1)]
    p = [(-b + b * math.sin(t), w0 + b - b * math.cos(t)) for t in np.linspace(0, math.pi / 2, n + 1)]
    p += [(-b + b * math.cos(t), w1 - b + b * math.sin(t)) for t in np.linspace(0, math.pi / 2, n + 1)]
    return p

def pslab(poly, prof, sharp=35, csharp=40):
    """Extrude a simple polygon (u, v) along +w with an edge profile [(offset_out, w)] (see ext/rifle.py)."""
    O = np.asarray(poly, float)
    if np.allclose(O[0], O[-1]): O = O[:-1]
    if 0.5 * np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]) < 0: O = O[::-1]
    n = len(O)
    e = np.roll(O, -1, 0) - O; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True) + 1e-12
    prev = np.roll(en, 1, 0)
    vn = en + prev; vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    sc = 1 / np.clip(np.einsum("ij,ij->i", vn, en), 0.3, 1)
    off = vn * sc[:, None]
    sharpv = np.einsum("ij,ij->i", en, prev) < math.cos(D(sharp))
    ent = []
    for i in range(n):
        if sharpv[i]: ent += [(i, prev[i]), (i, en[i])]
        else: ent.append((i, vn[i]))
    pe = _profile_normals(prof, csharp); m = len(ent)
    P, N = [], []
    for (o, w, no, nw, s) in pe:
        for (i, n2) in ent:
            p = O[i] + off[i] * o
            P.append((p[0], p[1], w)); N.append((n2[0] * no, n2[1] * no, nw))
    I = []
    for j in range(len(pe) - 1):
        if abs(pe[j][0] - pe[j + 1][0]) < 1e-12 and abs(pe[j][1] - pe[j + 1][1]) < 1e-12: continue
        for k in range(m):
            k2 = (k + 1) % m
            if ent[k][0] == ent[k2][0]: continue
            a, b, c, d = j * m + k, j * m + k2, (j + 1) * m + k, (j + 1) * m + k2
            I += [(a, b, d), (a, d, c)]
    parts = [fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M"))]
    for idx, nz in ((0, -1.0), (-1, 1.0)):
        o, w = prof[idx]; ring = O + off * o
        tr = _earclip(ring)
        cp = np.c_[ring, np.full(len(ring), w)]
        parts.append(fix_winding(Mesh(cp, np.tile((0, 0, nz), (len(cp), 1)), np.zeros((len(cp), 2)), tr, "M")))
    return merge(parts)

_MX = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])   # (u,v,w) = (z,y,x)
_MY = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])   # (u,v,w) = (z,x,y)
def ex_x(poly_zy, x0, x1, b=0.0, nb=2): return pslab(poly_zy, bevel_prof(x0, x1, b, nb)).xf(_MX)
def ex_y(poly_zx, y0, y1, b=0.0, nb=2): return pslab(poly_zx, bevel_prof(y0, y1, b, nb)).xf(_MY)
def ex_z(poly_xy, z0, z1, b=0.0, nb=2): return pslab(poly_xy, bevel_prof(z0, z1, b, nb))

def loft(rings, caps=(True, True)):
    """Skin closed rings (list of (k,3) arrays, matching order). Smooth normals, fan caps."""
    R = np.asarray(rings, float); nr, k, _ = R.shape
    P = R.reshape(-1, 3); I = []
    for j in range(nr - 1):
        for i in range(k):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + i, (j + 1) * k + (i + 1) % k
            I += [(a, b, d), (a, d, c)]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
    weld_normals(m)
    cen = np.repeat(R.mean(1), k, axis=0)
    if np.einsum("ij,ij->", m.N, P - cen) < 0: m = m.flip()
    parts = [m]
    for j, sgn in ((0, -1), (nr - 1, 1)):
        if not caps[0 if j == 0 else 1]: continue
        ring = R[j]; c = ring.mean(0); ax = R[min(j + 1, nr - 1)].mean(0) - R[max(j - 1, 0)].mean(0)
        ax /= np.linalg.norm(ax) + 1e-12
        cp = np.vstack([c, ring]); ci = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)]
        parts.append(fix_winding(Mesh(cp, np.tile(ax * sgn, (len(cp), 1)), np.zeros((len(cp), 2)), ci, "M")))
    return merge(parts)

def rect_shape(w, h, c=0.0):
    """Closed CCW section (x, y) of a w x h rectangle with chamfer c (for tube(..., shape=))."""
    a, b = w / 2, h / 2
    if c <= 0: return [(a, -b), (a, b), (-a, b), (-a, -b)]
    return [(a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b), (a - c, -b)]

def sweep(path, shape, up=(0, 1, 0), scale=None, caps=True, side=None):
    """Sweep a closed 2D section along a path with frames built from a fixed up hint (no twist surprises).
    Section x -> side vector (tangent x up), section y -> the in-plane normal."""
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    upv = np.asarray(up, float)
    sd = np.cross(tg, upv); bad = np.linalg.norm(sd, axis=1) < 1e-6
    sd[bad] = np.cross(tg[bad], (1, 0, 0)); sd /= np.linalg.norm(sd, axis=1, keepdims=True)
    if side is not None:   # keep the section's x axis as close as possible to a fixed direction
        h = np.asarray(side, float); sd = h[None, :] - np.einsum("ij,j->i", tg, h)[:, None] * tg
        sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-12
    nr = np.cross(sd, tg)
    sh = np.asarray(shape, float); m = len(sh)
    if 0.5 * np.sum(sh[:, 0] * np.roll(sh[:, 1], -1) - np.roll(sh[:, 0], -1) * sh[:, 1]) < 0: sh = sh[::-1]
    e = np.roll(sh, -1, 0) - sh; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
    vn = en + np.roll(en, 1, 0); vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    sc = np.ones(n) if scale is None else np.asarray(scale, float)
    P = (path[:, None, :] + sc[:, None, None] * (sd[:, None, :] * sh[None, :, 0:1] + nr[:, None, :] * sh[None, :, 1:2])).reshape(-1, 3)
    N = (sd[:, None, :] * vn[None, :, 0:1] + nr[:, None, :] * vn[None, :, 1:2]).reshape(-1, 3)
    I = []
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            I += [(a, b, d), (a, d, c)]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([sh, sh[:1]]), axis=0), axis=1))][:m]
    UV = np.c_[np.tile(per, n), np.repeat(L, m)]
    parts = [fix_winding(Mesh(P, N, UV, I, "M"))]
    if caps:
        for i, sgn in ((0, -1), (n - 1, 1)):
            ring = P[i * m:(i + 1) * m]; cp = np.vstack([ring.mean(0), ring])
            parts.append(fix_winding(Mesh(cp, np.tile(tg[i] * sgn, (len(cp), 1)), np.zeros((len(cp), 2)),
                                          [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)], "M")))
    return merge(parts)

def resample(path, step):
    path = np.asarray(path, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    n = max(2, int(math.ceil(L[-1] / step)) + 1); s = np.linspace(0, L[-1], n)
    return np.c_[[np.interp(s, L, path[:, k]) for k in range(3)]].T

def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]; p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3

def hull_pts(pts):
    """Convex hull mesh (UCX) from a point cloud (gift-wrapping-free: brute force facets, fine for <= 40 points)."""
    P = np.unique(np.round(np.asarray(pts, float), 6), axis=0); n = len(P); c = P.mean(0); F = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nn = np.cross(P[j] - P[i], P[k] - P[i]); L = np.linalg.norm(nn)
                if L < 1e-10: continue
                nn /= L; d = (P - P[i]) @ nn
                if (d <= 1e-7).all(): F.append((i, j, k))
                elif (d >= -1e-7).all(): F.append((i, k, j))
    # drop duplicate coplanar facets: keep a fan triangulation per plane
    out = {};
    for f in F:
        nn = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]); nn /= np.linalg.norm(nn)
        key = tuple(np.round(np.r_[nn, nn @ P[f[0]]], 4)); out.setdefault(key, set()).update(f)
    I = []
    for key, vs in out.items():
        nn = np.array(key[:3]); vs = list(vs); Q = P[vs]; cc = Q.mean(0)
        a = np.cross(nn, (1, 0, 0) if abs(nn[0]) < 0.9 else (0, 1, 0)); a /= np.linalg.norm(a); b = np.cross(nn, a)
        ang = np.arctan2((Q - cc) @ b, (Q - cc) @ a); o = [vs[i] for i in np.argsort(ang)]
        I += [(o[0], o[i], o[i + 1]) for i in range(1, len(o) - 1)]
    m = Mesh(P, P - c, np.zeros((n, 2)), I, "UCX"); return fix_winding(m)

def cyl_pts(c, ax, r, a0, a1, n=8):
    """Points of a polygonal cylinder (circumscribed) along axis ax (0/1/2) centred at c, from a0 to a1."""
    k = 1 / math.cos(math.pi / n); out = []
    for t in (a0, a1):
        for i in range(n):
            u, v = r * k * math.cos(2 * math.pi * i / n), r * k * math.sin(2 * math.pi * i / n)
            p = list(c); o = [q for q in range(3) if q != ax]
            p[ax] = t; p[o[0]] += u; p[o[1]] += v; out.append(p)
    return out


# =================================================================== parts + atlas UVs
class It:
    """One part: local mesh + texturing data. post = list of instance transforms (4x4) or callables (mesh -> mesh),
    applied after the UVs, so instanced parts share one island and non-rigid bends keep a flat texture."""
    __slots__ = ("m", "part", "cls", "node", "post", "dens", "proj", "ax", "nsec", "polar")
    def __init__(s, m, part, cls="od", node=None, post=None, dens=1.0, proj="box", ax=2, nsec=4, polar=False):
        s.m, s.part, s.cls, s.node, s.post, s.dens, s.proj, s.ax, s.nsec, s.polar = m, part, cls, node, post, dens, proj, ax, nsec, polar

_PERM = {2: [0, 1, 2], 0: [1, 2, 0], 1: [2, 0, 1]}
_CACHE = {}

def _tri_n(m):
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return t, fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)

def _keys(m, info):
    t, fn = _tri_n(m); c = t.mean(1) - info["cen"]
    if info["proj"] == "cyl":
        A = c[:, _PERM[info["ax"]]]; Nn = fn[:, _PERM[info["ax"]]]
        cap = np.abs(Nn[:, 2]) > 0.72
        ang = np.arctan2(A[:, 0], -A[:, 1]); ns = info["nsec"]
        sec = np.floor((ang + math.pi) / (2 * math.pi / ns)).astype(int) % ns
        rl = np.linalg.norm(A[:, :2], axis=1) + 1e-12
        inner = (np.einsum("ij,ij->i", Nn[:, :2], A[:, :2]) / rl) < -0.3
        capk = 200 + sec + 8 * (Nn[:, 2] > 0) if info.get("polar") else 100 + (Nn[:, 2] > 0).astype(int)
        return np.where(cap, capk, sec + 8 * inner.astype(int))
    ax = np.abs(fn).argmax(1); sg = (fn[np.arange(len(fn)), ax] > 0).astype(int)
    d = c.copy(); d[:, info["major"]] = 0; dl = np.linalg.norm(d, axis=1)
    inner = ((np.einsum("ij,ij->i", fn, d) < -0.35 * dl) & (dl > 0.002)).astype(int)
    return ax * 2 + sg + 16 * inner

def _proj(P, key, info):
    if info["proj"] == "cyl":
        A = (P - info["cen"])[:, _PERM[info["ax"]]]
        if 100 <= key < 200: return np.c_[A[:, 0], -A[:, 1]]
        ns = info["nsec"]; ths = -math.pi + ((key % 8) + 0.5) * 2 * math.pi / ns
        ang = np.arctan2(A[:, 0], -A[:, 1]); d = (ang - ths + math.pi) % (2 * math.pi) - math.pi
        rr = np.linalg.norm(A[:, :2], axis=1); d[rr < 1e-7] = 0.0
        if key >= 200: return np.c_[info["R"] * d, rr]
        return np.c_[info["R"] * d, A[:, 2]]
    ax = (key % 16) // 2
    if ax == 0: return np.c_[P[:, 2], -P[:, 1]]
    if ax == 1: return np.c_[P[:, 2], P[:, 0]]
    return np.c_[P[:, 0], -P[:, 1]]

def _split(m, keys):
    out = {}
    for k in np.unique(keys):
        I = m.I[keys == k]; u, inv = np.unique(I.reshape(-1), return_inverse=True)
        out[int(k)] = Mesh(m.P[u], m.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), m.mat)
    return out

def _pack(rects, W, H, d, pad):
    sz = [(max(2, int(math.ceil(w * d * dm))) + 2 * pad, max(2, int(math.ceil(h * d * dm))) + 2 * pad) for w, h, dm in rects]
    order = sorted(range(len(sz)), key=lambda i: (-sz[i][1], -sz[i][0]))
    pos = [None] * len(sz); x = y = rowh = 0
    for i in order:
        w, h = sz[i]
        if w > W: return None
        if x + w > W: x = 0; y += rowh; rowh = 0
        if y + h > H: return None
        pos[i] = (x, y, w, h); x += w; rowh = max(rowh, h)
    return pos

def all_parts(q):
    return (turret_parts(q) + pod_parts(q, 19) + pod_parts(q, 7) + rocket_parts(q) + ghw_parts(q)
            + rtd_parts(q) + ic_parts(q))

def layout():
    if "layout" in _CACHE: return _CACHE["layout"]
    items = [it for it in all_parts(0) if it.cls not in ("canvas", "cover")]
    parts = {}
    for it in items: parts.setdefault(it.part, []).append(it)
    info, groups = {}, []
    for pn, pl in parts.items():
        allP = np.vstack([it.m.P for it in pl]); lo, hi = allP.min(0), allP.max(0); cen = (lo + hi) / 2
        f = pl[0]
        inf = dict(cen=cen, major=int(np.argmax(hi - lo)), proj=f.proj, ax=f.ax, nsec=f.nsec, dens=f.dens, polar=f.polar)
        if f.proj == "cyl":
            A = (allP - cen)[:, _PERM[f.ax]]; inf["R"] = float(np.linalg.norm(A[:, :2], axis=1).max())
        info[pn] = inf
        acc = {}
        for it in pl:
            for k, sm in _split(it.m, _keys(it.m, inf)).items(): acc.setdefault(k, []).append(_proj(sm.P, k, inf))
        for k, uvl in acc.items():
            uv = np.vstack(uvl); a, b = uv.min(0), uv.max(0)
            dm = f.dens.get(k, f.dens.get("d", 1.0)) if isinstance(f.dens, dict) else f.dens
            groups.append((pn, k, a[0], a[1], b[0] - a[0], b[1] - a[1], dm))
    W, H = ATLAS; pad = 4; lo_d, hi_d = 50.0, 8000.0
    for _ in range(30):
        d = (lo_d + hi_d) / 2
        if _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad) is None: hi_d = d
        else: lo_d = d
    d = lo_d; pos = _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad)
    isl = {}
    for g, p in zip(groups, pos):
        isl[(g[0], g[1])] = dict(x=p[0], y=p[1], w=p[2], h=p[3], u0=g[2], v0=g[3], d=d * g[6], pad=pad)
    lay = dict(info=info, isl=isl, d=d)
    _CACHE["layout"] = lay
    return lay

def _island_for(lay, part, k):
    isl = lay["isl"]
    if (part, k) in isl: return isl[(part, k)]
    alts = [k ^ 1, k ^ 16, k ^ 17, k ^ 8, (k % 8)] if k < 100 else ([k ^ 1] if k < 200 else [k ^ 8, 200 + (k % 8)])
    for kk in alts:
        if (part, kk) in isl: return isl[(part, kk)]
    cand = [v for (p, kk), v in isl.items() if p == part]
    return max(cand, key=lambda v: v["w"] * v["h"])

def uv_mesh(it, px=False):
    lay = layout(); info = lay["info"].get(it.part)
    if info is None: raise KeyError(f"part {it.part} is not in the LOD0 layout")
    W, H = ATLAS; out = []
    for k, sm in _split(it.m, _keys(it.m, info)).items():
        I = _island_for(lay, it.part, k)
        uv = _proj(sm.P, k if (it.part, k) in lay["isl"] else k, info)
        x = (uv[:, 0] - I["u0"]) * I["d"] + I["x"] + I["pad"]
        y = (uv[:, 1] - I["v0"]) * I["d"] + I["y"] + I["pad"]
        x = np.clip(x, I["x"] + 1, I["x"] + I["w"] - 1); y = np.clip(y, I["y"] + 1, I["y"] + I["h"] - 1)
        sm.UV = np.c_[x, y] if px else np.c_[x / W, y / H]
        sm.isl = (I["x"], I["y"]); out.append(sm)
    m = merge(out)
    if px: m.groups = out
    return m


# =================================================================== assembly
def _apply(m, f):
    if f is None: return m.copy()
    if isinstance(f, np.ndarray): return m.xf(f)
    return f(m)

def assemble(items, pivots, M=None):
    out = []
    for it in items:
        if it.cls == "canvas":
            base = it.m.copy(); base.mat = "M_Ord_Canvas"
        elif it.cls == "cover":
            base = it.m.copy(); base.mat = "M_Ord_Cover"
        else:
            base = uv_mesh(it); base.mat = "M_Ord_Atlas"
        for f in (it.post or [None]):
            m = _apply(base, f)
            if M is not None: m = m.xf(M)
            m.mat = base.mat
            m.node = it.node; m.pivot = tuple(float(v) for v in pivots[it.node]) if it.node else None
            out.append(m)
    return out


def sector(r0, r1, a0, a1, n):
    """Annular sector outline in (x, y); angles in degrees from -Y toward +X (matches lz arcs)."""
    out = [(r1 * math.sin(D(a)), -r1 * math.cos(D(a))) for a in np.linspace(a0, a1, n + 1)]
    inn = [(r0 * math.sin(D(a)), -r0 * math.cos(D(a))) for a in np.linspace(a1, a0, n + 1)]
    return out + inn

def lobed(r0, amp, n_lobes, phase_deg, k):
    return [((r0 + amp * math.cos(n_lobes * (t - D(phase_deg)))) * math.cos(t), (r0 + amp * math.cos(n_lobes * (t - D(phase_deg)))) * math.sin(t))
            for t in np.linspace(0, 2 * math.pi, k, endpoint=False)]


# =================================================================== 1. chin turret with the 7.62 mm six-barrel gun
# Low enclosed drum (0.30 m deep) under a bolted mounting flange; the gun cradle passes through a vertical elevation slot
# in the drum front, closed by a pleated rubber dust boot between two guide rails. Trunnion axis inside the drum front.
GY, TZ, BZ = -0.155, 0.20, 0.470       # gun axis height, trunnion z (inside the drum front), barrel-node pivot z (rotor)
DR = 0.280                             # drum wall radius
SLOT_A = 20.0                          # elevation slot half angle (deg) -> +-0.096 m at the wall
SLOT_Y = (-0.261, -0.050)              # slot bottom / top
BR = 0.036                             # barrel circle radius
MUZZLE_Z = 0.970
TUR_PIV = {"Turret_Yaw": (0.0, 0.0, 0.0), "Turret_Pitch": (0.0, GY, TZ), "Barrels": (0.0, GY, BZ)}
PARENTS = {"Turret_Proto_Minigun": {"Turret_Pitch": "Turret_Yaw", "Barrels": "Turret_Pitch"}}
SWV_X = (0.175, 0.262)                 # feed swivel on the trunnion axis, drum front-left
CHUTE_P = [np.array((0.276, GY, TZ)), np.array((0.345, GY, TZ + 0.004)), np.array((0.300, GY, 0.405)), np.array((0.120, GY, 0.400))]
LINK_W, LINK_T = 0.105, 0.048          # chute section: 105 mm deep (along the rounds) x 48 mm wide
SEG_P, SEG_L, SEG_TAPER = 0.0215, 0.026, 0.92   # segment pitch / length (4.5 mm overlap), nose scaled to nest in the next
SEG_WALL = 0.0016
AMMO_W, AMMO_T, AMMO_X = 0.0905, 0.038, -0.00075  # belted rounds filling the channel, top 8 mm below the lips

def chute_section(bead=True):
    """Open-topped channel (open toward +x = up), flat sides and floor, chamfered floor corners, rolled lips. CCW."""
    a, b, t, c = LINK_W / 2, LINK_T / 2, SEG_WALL, 0.004
    lip = lambda sg: ([(a, sg * b), (a + 0.0018, sg * (b + 0.0005)), (a + 0.0024, sg * (b - 0.0016)), (a + 0.0010, sg * (b - t - 0.0006))]
                      if bead else [(a, sg * b)])
    pts = (lip(1) + [(a - 0.002, b - t), (-a + t + c, b - t), (-a + t, b - t - c), (-a + t, -b + t + c), (-a + t + c, -b + t),
                     (a - 0.002, -b + t)] + lip(-1)[::-1] + [(-a + c, -b), (-a, -b + c), (-a, b - c), (-a + c, b)])
    P_ = np.array(pts); ar = 0.5 * np.sum(P_[:, 0] * np.roll(P_[:, 1], -1) - np.roll(P_[:, 0], -1) * P_[:, 1])
    return pts if ar > 0 else pts[::-1]
# mounting-ring bolts (azimuth phi = atan2(x, z), deg). A hand-fitted test-article ring: ~12 deg pitch, broken at the drum
# skin seams (a close pair either side of each lap joint), a tight 6 deg run over the access panel, one hole empty (rust
# ring, TUR_BOLT_MISSING), two replaced with long bolts on bright plain washers, two pairs lock-wired over the panel.
def _ring_bolts():
    seams = (-118.0, -62.0, 62.0, 118.0, 180.0)
    out = []
    for a in np.arange(-174.0, 180.0, 12.0):
        if any(abs((a - sm + 180) % 360 - 180) < 9.5 for sm in seams) or 74 < a < 116: continue
        out.append(float(a))
    for sm in seams: out += [sm - 3.6, sm + 3.6]
    out += [80.0, 86.0, 92.5, 98.0, 104.0, 110.0]
    jit = (0.6, -0.9, 0.3, 1.1, -0.4, 0.8, -1.2, 0.5, -0.2, 0.9, -0.7, 1.3, -0.5, 0.2, -1.0, 0.7, -0.3, 1.0, -0.8, 0.4, -0.6, 1.2,
           -1.1, 0.1, 0.9, -0.4, 0.6, -0.9, 0.3, -0.2, 1.1, -0.7, 0.5, -1.3, 0.8)
    out = sorted(((a + 180) % 360) - 180 for a in out)
    return [round(a + (jit[i % len(jit)] if not (74 < a < 116) else 0.0), 2) for i, a in enumerate(out)]
_BA = _ring_bolts()
TUR_BOLT_MISSING = min(_BA, key=lambda a: abs(a + 30.0))                      # empty hole, rust ring on the flange
TUR_BOLTS = [a for a in _BA if a != TUR_BOLT_MISSING]
TUR_BOLTS_L = [min(_BA, key=lambda a: abs(a + 150.0)), min(_BA, key=lambda a: abs(a - 30.0))]   # replaced: long bolt, bright washer
TUR_LOCKW = [(80.0, 86.0), (104.0, 110.0)]
HARN_PHI = 150.0                       # junction box on the drum wall, rear-left
EJECT = [np.array((-0.030, GY - 0.042, 0.430)), np.array((-0.062, GY - 0.056, 0.428)), np.array((-0.090, GY - 0.074, 0.424))]

def drum_r(y):
    """Drum outer radius at height y (wall, then the 45-deg-ish chamfer down to the shallow dome)."""
    y = np.asarray(y, float)
    return np.where(y >= -0.215, DR, 0.238 + (DR - 0.238) * np.clip((y + 0.262) / 0.047, 0, 1))

def dome_pts(n):
    rs = np.linspace(0.0, 0.238, n)
    return [(float(r), float(-0.262 - 0.038 * (1 - (r / 0.238) ** 2) ** 0.85)) for r in rs]

def chute_links(q):
    """Instance transforms of the articulated feed-chute links along CHUTE_P (local x = chute width -> world Y)."""
    path = resample(bezier(*CHUTE_P, 120), 0.002)
    Ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = lambda s_: np.array([np.interp(s_, Ls, path[:, k]) for k in range(3)])
    out = []; n = int((Ls[-1] - SEG_L) / SEG_P) + 1
    for k in range(n):
        p0 = at(k * SEG_P); t = at(k * SEG_P + SEG_L) - p0; t /= np.linalg.norm(t)
        sd = np.array((0, 1.0, 0)) - t * t[1]; sd /= np.linalg.norm(sd); nr = np.cross(t, sd)
        M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = sd, nr, t, p0; out.append(M)
    return out, path

def turret_parts(q):
    L = []
    def add(m, part, cls="od", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    s = lambda a, b, c, d: Lq(q, a, b, c, d)
    yaw, pit, bar = "Turret_Yaw", "Turret_Pitch", "Barrels"
    # --- mounting flange (fixed to the airframe: root), bolt ring under the flange
    ring = ([(0.226, -0.030), (0.288, -0.030), (0.288, -0.014), (0.297, -0.012), (0.300, -0.009), (0.300, 0.0),
             (0.226, 0.0), (0.226, -0.030)] if q < 1 else
            [(0.226, -0.030), (0.288, -0.030), (0.288, -0.012), (0.300, -0.012), (0.300, 0.0), (0.226, 0.0), (0.226, -0.030)])
    add(ly(ring, s(30, 22, 16, 12)), "tur_ring", proj="cyl", ax=1, nsec=6, polar=True,
        dens={208: 0.1, 209: 0.1, 210: 0.1, 211: 0.1, 212: 0.1, 213: 0.1, "d": 0.55})
    if q == 0:
        bolt = ly([(0, -0.0205), (0.0062, -0.0205), (0.0062, -0.012)], 6).xf(T(0.294, 0, 0))
        add(bolt, "tur_bolt", "steel", post=[Ry(D(a_ - 90.0)) for a_ in TUR_BOLTS if a_ not in TUR_BOLTS_L])
        lb = ly([(0, -0.0262), (0.0046, -0.0262), (0.0046, -0.0205), (0.0064, -0.0205), (0.0064, -0.0140), (0.0098, -0.0140),
                 (0.0098, -0.0121)], 6).xf(T(0.294, 0, 0))                       # long bolt, thread end proud, hex head on a washer
        add(lb, "tur_bolt2", "steel", post=[Ry(D(a_ - 90.0)) for a_ in TUR_BOLTS_L])
        for a0, a1 in TUR_LOCKW:                                                  # safety wire twisted between bolt heads
            p0 = np.array((0.294 * math.sin(D(a0)), -0.0175, 0.294 * math.cos(D(a0))))
            p1 = np.array((0.294 * math.sin(D(a1)), -0.0175, 0.294 * math.cos(D(a1))))
            mid = (p0 + p1) / 2 + np.array((math.sin(D((a0 + a1) / 2)), 0, math.cos(D((a0 + a1) / 2)))) * 0.006 + (0, -0.004, 0)
            wp = bezier(p0 + (0, -0.001, 0), mid, mid, p1 + (0, -0.001, 0), 7)
            add(tube(wp, 0.0009, 3, "M", caps=(False, False)), "tur_wire", "steel")
    # --- yaw: drum (closed top deck, bearing band, wall, chamfer, shallow dome) with the elevation slot in front
    seg = s(32, 24, 18, 12)
    top = ([(DR, -0.050), (0.283, -0.048), (0.283, -0.036), (0.279, -0.034), (0.222, -0.034), (0.222, -0.008), (0.218, -0.006), (0.0, -0.006)]
           if q < 2 else [(DR, -0.050), (0.283, -0.050), (0.283, -0.034), (0.222, -0.034), (0.222, -0.006), (0.0, -0.006)])
    r0 = float(drum_r(SLOT_Y[0]))
    if q <= 2:
        add(lathe(top, seg, "M", 40), "tur_drum", node=yaw, proj="cyl", ax=1, nsec=6, dens={101: 0.06, "d": 1.45})
        bot = dome_pts(s(7, 5, 4, 3)) + [(r0, SLOT_Y[0])]
        add(lathe(bot, seg, "M", 40), "tur_drum", node=yaw, proj="cyl", ax=1, nsec=6, dens={101: 0.06, "d": 1.45})
        ns = max(4, int(seg * (360 - 2 * SLOT_A) / 360))
        add(lathe([(r0, SLOT_Y[0]), (DR, -0.215), (DR, SLOT_Y[1])], ns, "M", 30, arc=(SLOT_A, 360 - SLOT_A)), "tur_drum", node=yaw,
            proj="cyl", ax=1, nsec=6, dens={101: 0.06, "d": 1.45})
        # pleated rubber dust boot in the slot, recessed 14 mm
        ys = np.linspace(SLOT_Y[0] + 0.006, SLOT_Y[1] - 0.006, s(22, 10, 2, 2))
        pl = [(float(drum_r(yy)) - 0.014 + (0.004 * (i % 2) if q < 2 else 0.0), float(yy)) for i, yy in enumerate(ys)]
        boot = [(r0, SLOT_Y[0]), (r0 - 0.014, SLOT_Y[0])] + pl + [(DR - 0.014, SLOT_Y[1]), (DR, SLOT_Y[1])]
        add(lathe(boot, s(6, 4, 3, 2), "M", 30, arc=(-SLOT_A - 1, SLOT_A + 1)), "tur_boot", "rubber", node=yaw, proj="cyl", ax=1, nsec=2)
        # slot guide rails
        if q <= 2:
            yy = np.linspace(SLOT_Y[1] + 0.006, SLOT_Y[0] - 0.008, s(6, 4, 3, 2))
            a = D(SLOT_A); rr = drum_r(yy) - 0.001
            path = np.c_[rr * math.sin(a), yy, rr * math.cos(a)]
            add(sweep(path, rect_shape(0.026, 0.018, s(0.003, 0.003, 0, 0)), side=(math.cos(a), 0, -math.sin(a))),
                "tur_rail", node=yaw, post=[None, S(-1, 1, 1)])
    else:
        add(lathe([(0, -0.300), (0.238, -0.262), (DR, -0.215), (DR, -0.034), (0.0, -0.006)], seg, "M", 40),
            "tur_drum", node=yaw, proj="cyl", ax=1, nsec=6, dens={101: 0.06, "d": 1.45})
    # azimuth drive housing on the rear of the drum
    if q <= 2:
        add(bx(-0.075, 0.075, -0.175, -0.065, -0.300, -0.235, s(0.010, 0.008, 0, 0), s(1, 1, 0, 0)), "tur_drive", node=yaw)
    # feed swivel on the trunnion axis (drum front-left) and the short duct up into the drum's side port
    if q <= 2:
        add(lx([(0, SWV_X[0]), (0.060, SWV_X[0]), (0.060, SWV_X[1] - 0.007), (0.056, SWV_X[1]), (0, SWV_X[1])] if q < 2 else
               [(0, SWV_X[0]), (0.060, SWV_X[0]), (0.060, SWV_X[1]), (0, SWV_X[1])], s(20, 12, 8, 6), y=GY, z=TZ),
            "tur_swivel", node=yaw, proj="cyl", ax=0)
        dp = bezier((0.218, GY + 0.04, TZ - 0.004), (0.218, -0.085, TZ - 0.004), (0.218, -0.07, TZ - 0.03), (0.218, -0.066, 0.150), s(8, 5, 3, 3))
        add(sweep(dp, rect_shape(0.072, 0.044, s(0.005, 0.004, 0, 0)), side=(1, 0, 0)), "tur_duct", node=yaw)
    # --- test wiring on the yaw drum: harness out of a grommet in the bearing band, P-clamped down the wall to a junction box
    # with a cannon plug, and a second bundle from the box round to the azimuth drive housing (all on Turret_Yaw)
    if q <= 2:
        ph = D(HARN_PHI); My = Ry(ph)
        add(bx(-0.036, 0.036, -0.158, -0.104, DR - 0.004, DR + 0.030, s(0.004, 0.003, 0, 0), s(1, 1, 0, 0)).xf(My), "tur_jbox", node=yaw)
    if q <= 1:
        add(ly([(0, 0.0), (0.0125, 0.0), (0.0125, 0.007), (0.0145, 0.008), (0.0145, 0.019), (0.0105, 0.021), (0.0105, 0.030), (0, 0.031)]
               if q == 0 else [(0, 0.0), (0.0145, 0.0), (0.0145, 0.019), (0.0105, 0.030), (0, 0.031)], s(8, 6, 0, 0), x=0.0, z=DR + 0.016)
            .xf(T(0, -0.104, 0)).xf(My), "tur_plug", "steel", node=yaw, proj="cyl", ax=1)
        def wall(phi_deg, y, off):      # point off the drum wall (radius DR + off) at azimuth phi, height y
            a_ = D(phi_deg); return (math.sin(a_) * (DR + off), y, math.cos(a_) * (DR + off))
        h1 = np.array([(0, -0.073, DR + 0.016), (0, -0.064, DR + 0.016), (0, -0.056, DR + 0.012)])
        h1 = np.vstack([(My[:3, :3] @ p_.T).T for p_ in [h1]] + [np.array([wall(HARN_PHI - 3, -0.050, 0.009), wall(HARN_PHI - 6, -0.045, 0.006),
                                                                         wall(HARN_PHI - 8, -0.040, 0.004)])])
        h1 = resample(np.vstack([h1[:3], bezier(h1[2], h1[3], h1[4], h1[5], 6)[1:]]), 0.008)
        add(tube(h1, 0.0075, s(5, 4, 0, 0), "M", caps=(True, False)), "tur_harness", "harness", node=yaw)
        add(bx(-0.013, 0.013, -0.047, -0.033, DR - 0.002, DR + 0.008).xf(Ry(D(HARN_PHI - 8))), "tur_grommet", "rubber", node=yaw)
        # second bundle: box -> round the wall -> into the side of the azimuth drive housing
        b0 = np.array(wall(HARN_PHI + 5.0, -0.128, 0.020)); b1 = np.array(wall(HARN_PHI + 11, -0.131, 0.010))
        b2 = np.array(wall(HARN_PHI + 15.5, -0.125, 0.008)); b3 = np.array((0.0735, -0.121, -0.287))
        h2 = resample(bezier(b0, b1, b2, b3, 10), 0.008)
        add(tube(h2, 0.0055, s(5, 4, 0, 0), "M", caps=(False, True)), "tur_harness", "harness", node=yaw)
        add(lx([(0, 0.066), (0.0085, 0.066), (0.0085, 0.078), (0, 0.078)], s(6, 6, 0, 0), y=-0.121, z=-0.287), "tur_plug", "steel", node=yaw)
        if q == 0:      # P-clamps holding the bundles to the wall (screwed through the skin)
            for (pp, yy) in ((HARN_PHI - 7.5, -0.047), (HARN_PHI + 11, -0.131)):
                add(bx(-0.009, 0.009, yy - 0.012, yy + 0.012, DR - 0.001, DR + 0.0035).xf(Ry(D(pp))), "tur_pclamp", "steel", node=yaw)
    # riveted repair doubler on the right-rear wall (raised 1.6 mm, edges feathered into the skin)
    if q <= 1:
        nu, nv = s(6, 3, 0, 0), s(4, 2, 0, 0); P_ = []
        for j in range(nv + 1):
            yy = -0.196 + 0.084 * j / nv
            for i in range(nu + 1):
                a_ = D(-150 + 21 * i / nu); e = 1.0 if 0 < i < nu and 0 < j < nv else 0.0
                rr = DR + 0.0004 + 0.0014 * e
                P_.append((rr * math.sin(a_), yy, rr * math.cos(a_)))
        I_ = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1) for j in range(nv) for i in range(nu)] + \
             [(j * (nu + 1) + i, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
        pm = Mesh(np.array(P_), np.zeros((len(P_), 3)), np.zeros((len(P_), 2)), I_, "M"); weld_normals(pm)
        if np.einsum("ij,ij->", pm.N, pm.P * (1, 0, 1)) < 0: pm = pm.flip()
        add(pm, "tur_patch", node=yaw)
    # --- pitch: cradle through the slot, receiver, feeder (left), drive motor + gear case (right), swivel collar, ejection chute
    add(bx(-0.066, 0.066, GY - 0.044, GY + 0.056, TZ - 0.010, 0.362, s(0.012, 0.008, 0, 0), s(2, 1, 0, 0)), "tur_cradle", node=pit)
    rec = ([(0, 0.330), (0.052, 0.330), (0.058, 0.336), (0.058, 0.440), (0.062, 0.444), (0.062, 0.462), (0.057, 0.468), (0.0, 0.468)] if q < 2 else
           [(0, 0.330), (0.058, 0.330), (0.058, 0.440), (0.062, 0.444), (0.062, 0.468), (0, 0.468)])
    add(lz(rec, s(24, 14, 10, 8), y=GY), "tur_gunbody", "gun", node=pit, proj="cyl")
    add(bx(0.052, 0.120, GY - 0.056, GY + 0.056, 0.340, 0.458, s(0.008, 0.006, 0, 0), s(1, 1, 0, 0)), "tur_feeder", "gun", node=pit)
    motp = [(0, 0.300), (0.022, 0.300), (0.029, 0.305), (0.033, 0.313), (0.033, 0.436), (0.029, 0.441), (0, 0.441)]
    add(lz(motp if q < 2 else [(0, 0.300), (0.033, 0.300), (0.033, 0.441), (0, 0.441)], s(18, 10, 8, 6), x=-0.092, y=GY + 0.022),
        "tur_motor", node=pit, proj="cyl")
    if q <= 1:
        add(lz([(0, 0.284), (0.0105, 0.284), (0.0105, 0.292), (0.0125, 0.293), (0.0125, 0.3005), (0, 0.3005)], s(8, 6, 0, 0),
               x=-0.090, y=GY + 0.026), "tur_plug", "steel", node=pit, proj="cyl")
        gc = resample(bezier((-0.090, GY + 0.026, 0.285), (-0.089, GY + 0.030, 0.262), (-0.066, GY + 0.034, 0.268), (-0.058, GY + 0.026, 0.248), 8), 0.007)
        add(tube(gc, 0.0062, s(5, 4, 0, 0), "M", caps=(False, False)), "tur_harness", "harness", node=pit)
    if q <= 2:
        add(bx(-0.112, -0.052, GY - 0.012, GY + 0.058, 0.432, 0.488, s(0.008, 0.006, 0, 0), s(1, 1, 0, 0)), "tur_gearcase", node=pit)
        add(lx([(0, SWV_X[1]), (0.064, SWV_X[1]), (0.064, 0.276), (0, 0.276)], s(20, 12, 8, 6), y=GY, z=TZ), "tur_collar", "gun", node=pit,
            proj="cyl", ax=0)
        add(sweep(np.array(EJECT), rect_shape(0.074, 0.024, s(0.004, 0.004, 0, 0)), side=(0, 0, 1), scale=[1.0, 1.06, 1.18]), "tur_eject", "gun", node=pit)
    # articulated feed chute: lobster-tail run of flat-sided stamped steel channel segments (open-topped, rolled lips), each
    # nesting 4.5 mm into the next with a hinge-pin head either side at the joint; the belted rounds show in the open top
    Ms, path = chute_links(q)
    if q <= 1:
        sec = chute_section(q == 0)
        seg = sweep(np.array([(0, 0, 0), (0, 0, SEG_L)]), sec, side=(1, 0, 0), scale=[1.0, SEG_TAPER], caps=False)
        if q == 0:
            zp = (SEG_L - SEG_P) / 2; b_ = LINK_T / 2
            for sy in (1, -1):
                y0, y1 = (b_ - 0.0002, b_ + 0.0016) if sy > 0 else (-b_ - 0.0016, -b_ + 0.0002)
                seg = merge([seg, bx(-0.0032, 0.0032, y0, y1, zp - 0.0032, zp + 0.0032)])
        add(seg, "tur_link", "chute", node=pit, post=Ms)
        core = [(x_ + AMMO_X, y_) for x_, y_ in rect_shape(AMMO_W, AMMO_T)]
        add(sweep(resample(path, s(0.025, 0.05, 0, 0)), core, side=(0, 1, 0), caps=False), "tur_ammo", "ammo", node=pit)
    else:
        add(sweep(resample(path, s(0, 0, 0.05, 0.1)), rect_shape(LINK_W, LINK_T), side=(0, 1, 0)), "tur_link", "chute", node=pit)
    # --- barrels node: rotor, six barrels, thin mid clamp, slim front clamp (muzzles proud of it)
    add(lz([(0, BZ - 0.002), (0.058, BZ - 0.002), (0.061, BZ + 0.002), (0.061, 0.500), (0.057, 0.505), (0, 0.505)] if q < 2 else
           [(0, BZ - 0.002), (0.061, BZ - 0.002), (0.061, 0.505), (0, 0.505)], s(20, 12, 10, 8), y=GY), "tur_spider", "gun", node=bar, proj="cyl")
    if q <= 2:
        bp = ([(0, 0.480), (0.0118, 0.480), (0.0118, 0.560), (0.0106, 0.600), (0.0100, 0.958), (0.0094, MUZZLE_Z),
               (0.0040, MUZZLE_Z), (0.0040, 0.952), (0, 0.952)] if q == 0 else
              [(0, 0.480), (0.0118, 0.480), (0.0104, 0.600), (0.0100, MUZZLE_Z), (0.004, MUZZLE_Z), (0, 0.955)] if q == 1 else
              [(0, 0.480), (0.0112, 0.480), (0.0100, 0.600), (0.0100, MUZZLE_Z), (0, MUZZLE_Z)])
        add(lz(bp, s(8, 7, 6, 6)), "tur_barrel", "gun", node=bar, proj="cyl",
            post=[T(BR * math.cos(D(90 + 60 * k)), GY + BR * math.sin(D(90 + 60 * k)), 0) for k in range(6)])
        add(ex_z(lobed(0.0485, 0.0050, 6, 90, s(24, 18, 12, 12)), 0.700, 0.711, s(0.002, 0, 0, 0), s(1, 0, 0, 0)).xf(T(0, GY, 0)),
            "tur_clamp", "gun", node=bar)
        add(ex_z(lobed(0.0490, 0.0055, 6, 90, s(24, 24, 12, 12)), 0.915, 0.931, s(0.002, 0, 0, 0), s(1, 0, 0, 0)).xf(T(0, GY, 0)),
            "tur_clamp2", "gun", node=bar)
    else:   # far LOD: the barrel cluster as one cylinder
        add(lz([(0, 0.48), (0.05, 0.48), (0.05, MUZZLE_Z), (0, MUZZLE_Z)], 6, y=GY), "tur_barrel", "gun", node=bar, proj="cyl")
    return L

def turret_hulls():
    return [hull_pts(cyl_pts((0, -0.15, 0), 1, 0.30, -0.300, 0.0, 10)),
            hull_pts([(x, y, z) for x in (-0.13, 0.38) for y in (GY - 0.075, GY + 0.07) for z in (0.13, 0.49)]),
            hull_pts(cyl_pts((0, GY, 0), 2, 0.055, 0.49, MUZZLE_Z, 8))]

def turret(q):
    return assemble(turret_parts(q), TUR_PIV), turret_hulls()


# =================================================================== 2/3. 2.75 in rocket launchers (19 and 7 tubes)
POD = {19: dict(R=0.198, z0=-0.80, z1=0.80, pre="p19"), 7: dict(R=0.125, z0=-0.69, z1=0.67, pre="p7")}
TRO, TRI = 0.0377, 0.0357               # launch tube outer / inner radius (2.75 in rocket = 69.85 mm)
LUG_Z = 0.1778                          # 14 in lug spacing -> +-7 in
LOADED = {19: (0, 1, 2, 4, 5, 7, 9, 10, 12, 13, 15, 16, 18), 7: (0, 1, 3, 4, 6)}
PAD_Z, CONN_Z = LUG_Z + 0.092, 0.080          # sway-brace pads, umbilical receptacle
PIG_TH = -2.0                                 # rear instrumentation receptacle: angle round the skin from the bottom (rad)

def tube_xy(n):
    s_ = 0.0762; out = [(0.0, 0.0)] + [(s_ * math.cos(D(90 + 60 * k)), s_ * math.sin(D(90 + 60 * k))) for k in range(6)]
    if n == 19:
        out += [(2 * s_ * math.cos(D(90 + 60 * k)), 2 * s_ * math.sin(D(90 + 60 * k))) for k in range(6)]
        out += [(s_ * math.sqrt(3) * math.cos(D(120 + 60 * k)), s_ * math.sqrt(3) * math.sin(D(120 + 60 * k))) for k in range(6)]
    return out

def pod_parts(q, n):
    c = POD[n]; R, zA, zF, pre = c["R"], c["z0"], c["z1"], c["pre"]; yc = -R; Ri = R - 0.0065
    L = []
    def add(m, part, cls="od", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    s = lambda a, b, c_, d: Lq(q, a, b, c_, d)
    seg = s(26, 16, 12, 8) if n == 19 else s(20, 12, 10, 8)
    if q <= 2:
        prof = [(Ri, zA + 0.03), (Ri, zA), (R + 0.006, zA), (R + 0.009, zA + 0.003), (R + 0.009, zA + 0.013), (R + 0.005, zA + 0.017),
                (R + 0.005, zA + 0.052), (R, zA + 0.056), (R, zF - 0.096), (R + 0.005, zF - 0.092), (R + 0.005, zF - 0.052),
                (R + 0.009, zF - 0.048), (R + 0.009, zF - 0.010), (R + 0.005, zF - 0.002), (R - 0.002, zF), (Ri, zF), (Ri, zF - 0.03)]
        if q == 2: prof = [(Ri, zA + 0.012), (Ri, zA), (R + 0.008, zA), (R + 0.008, zA + 0.015), (R + 0.004, zA + 0.05), (R, zA + 0.05),
                           (R, zF - 0.085), (R + 0.004, zF - 0.08), (R + 0.008, zF - 0.045), (R + 0.008, zF - 0.004), (Ri, zF), (Ri, zF - 0.03)]
        add(lz(prof[1:-1], seg, y=yc, sharp=30), pre + "_skin", proj="cyl", dens=0.95 if n == 19 else 1.2)
        add(lz(prof[:2], seg, y=yc), pre + "_lipA", "bulk", proj="cyl", dens=0.5)
        add(lz(prof[-2:], seg, y=yc), pre + "_lipF", "bulk", proj="cyl", dens=0.5)
        add(lz([(Ri + 0.0005, zF - 0.03), (0, zF - 0.03)], seg, y=yc), pre + "_front", "bulk")
        add(lz([(0, zA + 0.012), (Ri + 0.0005, zA + 0.012)], seg, y=yc), pre + "_aft", "bulk")
    else:
        add(lz([(R, zA), (R, zF)], seg, y=yc), pre + "_skin", proj="cyl", dens=0.95 if n == 19 else 1.2)
        add(lz([(R, zF), (0, zF)], seg, y=yc), pre + "_front", "bulk")
        add(lz([(0, zA), (R, zA)], seg, y=yc), pre + "_aft", "bulk")
    xy = tube_xy(n)
    if q <= 1:
        tp = ([(TRO, -0.034), (TRO, 0.0), (TRI, 0.0), (TRI, -0.115), (0, -0.115)] if q == 0 else
              [(TRO, 0.0), (TRI, 0.0), (TRI, -0.05), (0, -0.05)])
        add(lz(tp, s(12, 6, 6, 6)), pre + "_tube", "tube", proj="cyl", post=[T(x, yc + y, zF - 0.004) for x, y in xy])
        nose = ([(TRI - 0.0008, -0.078), (0.031, -0.045), (0.0215, -0.023), (0.0115, -0.009), (0.0, 0.0)] if q == 0 else [(TRI - 0.0008, -0.05), (0.011, -0.009), (0, 0)])
        add(lz(nose, s(6, 6, 6, 6)), pre + "_nose", "warhead", proj="cyl",
            post=[T(xy[i][0], yc + xy[i][1], zF - 0.004 - 0.045) for i in LOADED[n]])
    if q <= 2:
        eye = [(0.0085, -0.0075), (0.0175, -0.0075), (0.0175, 0.0075), (0.0085, 0.0075), (0.0085, -0.0075)]
        if q == 2: eye = [(0.0085, -0.0075), (0.0175, -0.0075), (0.0175, 0.0075), (0.0085, 0.0075), (0.0085, -0.0075)]
        lug = merge([lx(eye, s(12, 8, 6, 6), y=0.022),
                     ly([(0, -0.004), (0.017, -0.004), (0.017, 0.006), (0.012, 0.010), (0, 0.010)], 6)])
        add(lug, pre + "_lug", "steel", post=[T(0, 0, LUG_Z), T(0, 0, -LUG_Z)])
    if q <= 2:   # flat sway-brace contact pads fore and aft of the lugs (flat tops, bases sunk into the curved skin)
        sag = R - math.sqrt(R * R - 0.035 ** 2) + 0.002
        add(bx(-0.035, 0.035, -sag, 0.0035, -0.032, 0.032), pre + "_pad", "od",
            post=[T(0, 0, PAD_Z), T(0, 0, -PAD_Z)])
    if q == 0:   # firing-circuit (umbilical) receptacle with its screw cap, between the lugs
        rc = ([(0, -0.006), (0.024, -0.006), (0.024, 0.004), (0.0165, 0.006), (0.0165, 0.013), (0.0195, 0.014), (0.0195, 0.027),
               (0.0175, 0.030), (0, 0.030)] if q == 0 else [(0, -0.006), (0.024, -0.006), (0.024, 0.005), (0.0175, 0.006), (0.0195, 0.014), (0.0195, 0.029), (0, 0.030)])
        add(ly(rc, s(12, 8, 6, 6), z=CONN_Z), pre + "_conn", "od", proj="cyl", ax=1)
    # test-instrumentation pigtail at the rear: a cannon receptacle on the upper starboard shoulder just forward of the aft
    # fairing, its mated plug, and a short braided lead run forward along the skin through a P-clamp to a capped plug
    if q <= 1:
        th0, z0 = PIG_TH, zA + 0.10
        def skin(th, z, h):
            return np.array((math.sin(th) * (R + h), yc - math.cos(th) * (R + h), z))
        Mr = chain(T(0, yc, z0), Rz(th0 + math.pi), T(0, R - 0.003, 0))
        rp = ([(0, 0.0), (0.017, 0.0), (0.017, 0.006), (0.012, 0.007), (0.012, 0.016), (0.0135, 0.017), (0.0135, 0.031), (0.0085, 0.040),
               (0.0055, 0.045), (0, 0.046)] if q == 0 else [(0, 0.0), (0.017, 0.0), (0.017, 0.006), (0.0135, 0.017), (0.0135, 0.031), (0.006, 0.045), (0, 0.046)])
        add(ly(rp, s(8, 6, 6, 6)).xf(Mr), pre + "_pig", "steel", proj="cyl", ax=1)
        dn = skin(th0, z0, 0.043)
        pts = [skin(th0, z0, 0.040), skin(th0, z0 + 0.02, 0.034), skin(th0 + 0.04, z0 + 0.075, 0.0115), skin(th0 + 0.06, z0 + 0.13, 0.0065),
               skin(th0 + 0.07, z0 + 0.19, 0.0065), skin(th0 + 0.075, z0 + 0.235, 0.0085)]
        cp = chaikin(np.array(pts), s(2 if n == 19 else 1, 1, 0, 0)) if q == 0 else np.array(pts)
        add(tube(cp, 0.0045, s(5, 4, 0, 0), "M", caps=(False, False)), pre + "_lead", "harness")
        # capped plug at the end, lying along the skin (+Z), and the P-clamp holding the lead
        e = skin(th0 + 0.075, z0 + 0.235, 0.0115)
        cap = [(0, 0.0), (0.0085, 0.0), (0.0095, 0.008), (0.0115, 0.010), (0.0115, 0.030), (0.0095, 0.032), (0, 0.032)] if q == 0 else \
              [(0, 0.0), (0.0115, 0.0), (0.0115, 0.032), (0, 0.032)]
        add(lz(cap, s(8, 6, 6, 6)).xf(T(e[0], e[1], e[2] - 0.006)), pre + "_pig", "steel", proj="cyl", ax=2)
        if q == 0:
            c_ = skin(th0 + 0.065, z0 + 0.16, 0.0)
            add(bx(-0.0065, 0.0065, -0.0005, 0.0125, -0.009, 0.009).xf(chain(T(*c_), Rz(th0 + math.pi))), pre + "_pclamp", "steel")
    return L

def pod_hulls(n):
    c = POD[n]; return [hull_pts(cyl_pts((0, -c["R"], 0), 2, c["R"] + 0.002, c["z0"], c["z1"], 10)),
                        hull_box(0, 0.02, 0, 0.036, 0.04, 2 * LUG_Z + 0.036)]

def pod19(q): return assemble(pod_parts(q, 19), {}), pod_hulls(19)
def pod7(q): return assemble(pod_parts(q, 7), {}), pod_hulls(7)

def pod_sockets(n):
    c = POD[n]
    return [dict(name=f"Tube_{i:02d}", pos=(round(x, 5), round(-c["R"] + y, 5), c["z1"] - 0.004)) for i, (x, y) in enumerate(tube_xy(n))]


# =================================================================== 4. 2.75 in folding-fin rocket (fired projectile)
RK_PROF = [(0, 0.035), (0.010, 0.030), (0.019, 0.011), (0.0225, 0.0), (0.026, 0.0), (0.0295, 0.007), (0.031, 0.045), (0.0345, 0.049),
           (0.035, 0.053), (0.035, 0.995), (0.0342, 0.999), (0.0342, 1.003), (0.035, 1.007), (0.035, 1.072), (0.0342, 1.10),
           (0.0315, 1.135), (0.027, 1.17), (0.0205, 1.205), (0.0125, 1.236), (0.0112, 1.24), (0.0095, 1.262), (0.0058, 1.284),
           (0.0028, 1.293), (0.0, 1.295)]
def _rk_cg():
    # crude mass model: motor (incl. propellant) 6.2 kg spread over 0.05..1.0, warhead 2.8 kg centred at 1.13, fins/nozzle 0.4 kg at 0.02
    return (6.2 * 0.525 + 2.8 * 1.13 + 0.4 * 0.02) / 9.4
RK_CG = _rk_cg()
RK_HINGE_R, RK_HINGE_Z = 0.031, 0.022         # fin hinge (leading root corner), z from the nozzle exit
FIN_A = (45, 135, 225, 315)
FIN_FOLD_DEG = 68.0                           # +rotation about the fin's tangential hinge axis (-sin a, cos a, 0) folds it aft

def rocket_parts(q):
    L = []
    s = lambda a, b, c: Lq(q, a, b, c)
    prof = RK_PROF if q == 0 else [p for i, p in enumerate(RK_PROF) if i not in ((10, 11, 12, 18, 19) if q == 1 else (1, 5, 6, 10, 11, 12, 13, 15, 17, 18, 19, 21, 22))]
    L.append(It(lz(prof, s(20, 12, 7)).xf(T(0, 0, -RK_CG)), "rk_body", "rocket", proj="cyl", dens=0.65))
    fin = [(0.031, 0.022), (0.031, -0.004), (0.104, -0.026), (0.106, -0.008)] if q < 2 else [(0.031, 0.022), (0.031, -0.004), (0.105, -0.026), (0.105, -0.008)]
    fm = ex_y([(v, u) for u, v in fin], -0.0008, 0.0008, s(0.0004, 0, 0), s(1, 0, 0))
    if q == 0:   # hinge clevis on the nozzle housing
        fm = merge([fm, bx(0.0285, 0.0325, -0.0025, 0.0025, -0.006, 0.024, 0.0, 0)])
    base = fm.xf(T(0, 0, -RK_CG))       # fin 0 frame; all four share one island
    for k, a in enumerate(FIN_A): L.append(It(base, "rk_fin", "finmetal", node=f"Fin_{k}", post=[Rz(D(a))]))
    return L

def rocket_pivots():
    return {f"Fin_{k}": (RK_HINGE_R * math.cos(D(a)), RK_HINGE_R * math.sin(D(a)), RK_HINGE_Z - RK_CG) for k, a in enumerate(FIN_A)}

def rocket(q):
    return assemble(rocket_parts(q), rocket_pivots()), [hull_pts(cyl_pts((0, 0, 0), 2, 0.035, -RK_CG, 1.295 - RK_CG, 8)),
                                                       hull_pts([(x, y, z) for x in (-0.107, 0.107) for y in (-0.107, 0.107) for z in (-RK_CG - 0.03, -RK_CG + 0.03)])]


# =================================================================== 5. ground-handling wheels (one skid; symmetric about X)
SKID_R = 0.0445
WR = 0.180                               # tyre radius (0.36 m wheels)
AY, WX = WR - 0.0445, 0.108              # axle height above the skid centreline (tyres touch the ground unjacked), wheel offset in X
LEV_UP = 40.0                            # lever raised angle (deg above horizontal, pointing aft)
LEV_LEN = 0.95

def ghw_parts(q):
    L = []
    def add(m, part, cls="od", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    s = lambda a, b, c: Lq(q, a, b, c)
    add(ex_z(sector(SKID_R + 0.0005, SKID_R + 0.0095, 102, 258, s(10, 6, 4)), -0.046, 0.046, s(0.002, 0.0015, 0), s(1, 1, 0)), "ghw_saddle")
    add(bx(-0.032, 0.032, 0.032, AY + 0.022, -0.052, 0.052, s(0.008, 0.006, 0), s(1, 1, 0)), "ghw_block")
    add(lx([(0, -0.165), (0.0155, -0.165), (0.0155, 0.165), (0, 0.165)], s(12, 8, 6), y=AY), "ghw_axle", "steel", proj="cyl", ax=0)
    if q <= 1:
        if q == 0: add(lx([(0, 0.032), (0.021, 0.032), (0.021, 0.0625), (0, 0.0625)], s(10, 8, 6), y=AY), "ghw_spacer", proj="cyl", ax=0, post=[None, S(-1, 1, 1)])
        add(lx([(0, 0.150), (0.0145, 0.150), (0.0145, 0.163), (0.012, 0.166), (0, 0.166)], 6, y=AY), "ghw_nut", "steel", post=[None, S(-1, 1, 1)])
    if q == 0:
        # quick-release pin through the block into the airframe fitting lug, with its pull ring
        add(lx([(0, -0.04), (0.0055, -0.04), (0.0055, 0.034), (0.008, 0.036), (0.008, 0.044), (0, 0.046)], 10, y=0.062, z=-0.026), "ghw_pin", "steel", proj="cyl", ax=0)
        ringp = [(0.0175 + 0.0028 * math.cos(t), 0.0028 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)]
        add(lx([(r, x) for r, x in ringp[::-1]], s(12, 8, 6), y=0.0).xf(chain(T(0.052, 0.062 - 0.017, -0.026), Rz(D(90)))), "ghw_ring", "steel", proj="box")
    k_ = WR / 0.150
    hub = [(0, -0.046), (0.026, -0.045), (0.034, -0.035), (0.086 * k_, -0.029), (0.0985 * k_, -0.038),
           (0.0985 * k_, 0.038), (0.086 * k_, 0.029), (0.034, 0.035), (0.026, 0.045), (0, 0.046)]
    if q == 1: hub = [(0, -0.046), (0.034, -0.035), (0.0985 * k_, -0.038), (0.0985 * k_, 0.038), (0.034, 0.035), (0, 0.046)]
    if q == 2: hub = [(0, -0.044), (0.04, -0.03), (0.1 * k_, -0.036), (0.1 * k_, 0.036), (0.04, 0.03), (0, 0.044)]
    tyre = [(r * k_, x_) for r, x_ in [(0.097, -0.035), (0.112, -0.039), (0.133, -0.036), (0.146, -0.024), (0.150, -0.008),
            (0.150, 0.008), (0.146, 0.024), (0.133, 0.036), (0.112, 0.039), (0.097, 0.035)]]
    if q == 1: tyre = [(r * k_, x_) for r, x_ in [(0.097, -0.035), (0.133, -0.036), (0.146, -0.024), (0.150, -0.008), (0.150, 0.008), (0.146, 0.024), (0.133, 0.036), (0.097, 0.035)]]
    if q == 2: tyre = [(r * k_, x_) for r, x_ in [(0.097, -0.035), (0.13, -0.038), (0.148, -0.02), (0.148, 0.02), (0.13, 0.038), (0.097, 0.035)]]
    wpost = [T(WX, AY, 0), T(-WX, AY, 0)]
    add(lx(hub, s(16, 10, 8)), "ghw_hub", proj="cyl", ax=0, post=wpost, dens=0.8)
    add(lx(tyre, s(18, 11, 8), sharp=60), "ghw_tyre", "rubber", proj="cyl", ax=0, post=wpost, dens=0.8)
    # jack lever (node Lever, pivot on the axle axis): fork cheeks either side of the block, cross bar, handle, grip
    a = D(LEV_UP); dv = np.array((0.0, math.sin(a), -math.cos(a))); nv = np.array((0.0, math.cos(a), math.sin(a)))
    piv = np.array((0.0, AY, 0.0))
    outl = [(0.028 * math.cos(t), 0.028 * math.sin(t)) for t in np.linspace(D(90), D(270), s(7, 5, 4))]
    outl += [(0.10 + 0.017 * math.cos(t), 0.017 * math.sin(t)) for t in np.linspace(D(-90), D(90), s(5, 4, 3))]
    cheek_zy = [((piv + dv * u + nv * v)[2], (piv + dv * u + nv * v)[1]) for u, v in outl]
    add(ex_x(cheek_zy, 0.034, 0.044, s(0.002, 0.0015, 0), s(1, 1, 0)), "ghw_cheek", node="Lever", post=[None, S(-1, 1, 1)])
    Mlev = chain(T(*piv), Rx(D(180 + LEV_UP)))      # local +Z -> lever direction (aft, up)
    add(lx([(0, -0.046), (0.013, -0.046), (0.013, 0.046), (0, 0.046)], s(12, 8, 6)).xf(chain(T(*(piv + dv * 0.10)))), "ghw_crossbar", node="Lever", proj="cyl", ax=0)
    # lever socket: a short sleeve on the cam fork that the jack handle plugs into, with collar and cross pin
    sock = ([(0, 0.085), (0.021, 0.085), (0.021, 0.222), (0.0245, 0.225), (0.0245, 0.240), (0.0135, 0.240), (0.0135, 0.232), (0, 0.232)] if q < 2 else
            [(0, 0.085), (0.021, 0.085), (0.021, 0.240), (0, 0.240)])
    add(lz(sock, s(12, 8, 6)), "ghw_socket", node="Lever", proj="cyl", post=[Mlev])
    if q <= 1:
        add(lx([(0, -0.030), (0.0042, -0.030), (0.0042, 0.026), (0.0068, 0.026), (0.0068, 0.031), (0, 0.031)], 6).xf(T(0, 0, 0.165)),
            "ghw_lpin", "steel", node="Lever", post=[Mlev])
    add(lz([(0, 0.20), (0.0127, 0.20), (0.0127, LEV_LEN - 0.13), (0, LEV_LEN - 0.13)], s(12, 8, 6)), "ghw_handle", node="Lever", proj="cyl", post=[Mlev])
    add(lz([(0, LEV_LEN - 0.135), (0.0158, LEV_LEN - 0.135), (0.0162, LEV_LEN - 0.012), (0.0145, LEV_LEN - 0.002), (0.008, LEV_LEN), (0, LEV_LEN)],
           s(12, 8, 6)), "ghw_grip", "rubber", node="Lever", proj="cyl", post=[Mlev])
    return L

def ghw(q):
    hl = [hull_pts(cyl_pts((sx * WX, AY, 0), 0, WR, sx * WX - 0.04, sx * WX + 0.04, 8)) for sx in (-1, 1)]
    hl.append(hull_box(0, 0.08, 0, 0.09, 0.1, 0.104))
    return assemble(ghw_parts(q), {"Lever": (0.0, AY, 0.0)}), hl


# =================================================================== streamers (REMOVE BEFORE FLIGHT): flat local strip, bent on placement
def strip_local(w, L, n):
    """Two single-sided sheets 0.4 mm apart: x across, y from 0 down to -L; front faces +Z, back faces -Z."""
    ys = np.linspace(0, -L, n + 1); out = []
    for zz, nz in ((0.0002, 1.0), (-0.0002, -1.0)):
        P = np.array([(x, y, zz) for y in ys for x in (-w / 2, w / 2)]); I = []
        for i in range(n):
            a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
            I += [(a, b, d), (a, d, c)]
        out.append(fix_winding(Mesh(P, np.tile((0, 0, nz), (len(P), 1)), np.zeros((len(P), 2)), I, "M")))
    return merge(out)

def bend_fn(A, L, h, sway=0.25, wave=0.12, twist=0.5, lat0=None, M=None):
    """Hang a local strip from A: it falls along -Y, leans toward the horizontal direction h by `sway` rad at the
    end with a small wave, and twists `twist` rad about its length. Returns mesh -> mesh."""
    A = np.asarray(A, float); h = np.asarray(h, float); h = h / np.linalg.norm(h)
    l0 = np.cross((0, 1.0, 0), h) if lat0 is None else np.asarray(lat0, float); l0 = l0 / np.linalg.norm(l0)
    ss = np.linspace(0, L, 80); th = sway * ss / L + wave * np.sin(ss / L * 2.6 * math.pi)
    tg = np.c_[h[0] * np.sin(th), -np.cos(th), h[2] * np.sin(th)]; tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    C = A + np.r_[np.zeros((1, 3)), np.cumsum((tg[1:] + tg[:-1]) / 2 * np.diff(ss)[:, None], axis=0)]
    lat = []
    for s_, t_ in zip(ss, tg):
        a = twist * s_ / L; l = l0 - t_ * (l0 @ t_); l /= np.linalg.norm(l)
        b = np.cross(t_, l); lat.append(l * math.cos(a) + b * math.sin(a))
    lat = np.array(lat); nrm = np.cross(tg, lat)
    def f(m):
        m = m.copy(); s_ = np.clip(-m.P[:, 1], 0, L)
        Ci = np.c_[[np.interp(s_, ss, C[:, k]) for k in range(3)]].T
        li = np.c_[[np.interp(s_, ss, lat[:, k]) for k in range(3)]].T
        ni = np.c_[[np.interp(s_, ss, nrm[:, k]) for k in range(3)]].T
        m.P = Ci + li * m.P[:, 0:1] + ni * m.P[:, 2:3]
        n = ni * np.sign(m.N[:, 2:3]); m.N = n / np.linalg.norm(n, axis=1, keepdims=True)
        if M is not None: m = m.xf(M)
        return m
    return f


# =================================================================== airframe geometry probes (fit the Prototype_Gunship parts)
def _airframe_parts(names):
    """LOD0 meshes of the named Prototype_Gunship parts (ext/aircraft.py builders, asset space = gunship space)."""
    key = ("af",) + tuple(names)
    if key not in _CACHE:
        from ext import aircraft as A
        out = [it.m for it in A.lod0() if it.part in names]
        _CACHE[key] = out
    return _CACHE[key]

def _tris(meshes):
    return np.vstack([m.P[m.I] for m in meshes]) if meshes else np.zeros((0, 3, 3))

def _slice_z(T, z):
    """2D (x, y) points where the plane Z = z cuts the triangle soup T (n,3,3)."""
    a = T[:, :, 2] - z; pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        da, db = a[:, i], a[:, j]; m = da * db < 0
        t = da[m] / (da[m] - db[m]); pts.append(T[m, i] + (T[m, j] - T[m, i]) * t[:, None])
    return np.vstack(pts)[:, :2]

def _hull2(p):
    p = np.unique(np.round(np.asarray(p, float), 7), axis=0); p = p[np.lexsort((p[:, 1], p[:, 0]))]
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in p:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], q) <= 0: lo.pop()
        lo.append(q)
    for q in p[::-1]:
        while len(up) >= 2 and cr(up[-2], up[-1], q) <= 0: up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])

def _ray_hits(O, Dv, T):
    """Distance along each ray (O + t D) to the nearest triangle of T (inf if none). Moller-Trumbore, vectorised."""
    O = np.asarray(O, float); Dv = np.asarray(Dv, float); out = np.full(len(O), np.inf)
    v0, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    for s0 in range(0, len(O), 256):
        o = O[s0:s0 + 256, None, :]; d = Dv[s0:s0 + 256, None, :]
        pv = np.cross(d, e2[None]); det = np.einsum("rtk,tk->rt", pv, e1)
        ok = np.abs(det) > 1e-12; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        tv = o - v0[None]; u = np.einsum("rtk,rtk->rt", tv, pv) * inv
        qv = np.cross(tv, e1[None]); v = np.einsum("rtk,rtk->rt", d, qv) * inv
        t = np.einsum("tk,rtk->rt", e2, qv) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        out[s0:s0 + 256] = np.where(hit, t, np.inf).min(1)
    return out


# =================================================================== 6. rotor blade tie-down (Prototype_Gunship space)
# Fitted to the gunship's default rotor pose: MainRotor / MainRotor_Teeter unrotated, so one blade lies along the tail boom
# (-Z) with its tip at z = -6.705, leading edge to starboard (-X), trailing edge to port (+X). The sleeve is lofted on
# offsets of the real blade sections (sliced from the airframe's LOD0 blade), so it seats on the blade with a few mm of
# canvas clearance; the tether runs from a D-ring on the starboard (leading-edge) side of the tip cap down to a stake
# on the starboard side of the boom, away from the port tail rotor, aft of the stabiliser, clear of fin and boom.
TIP_Z = -6.705
SOCK_Z0 = TIP_Z + 1.0                    # open end of the 1.0 m sleeve
STAKE = np.array((-1.10, 0.0, -7.00))

def _blade_tris():
    if "blade_aft" not in _CACHE:
        T = _tris(_airframe_parts(("blade",)))
        _CACHE["blade_aft"] = T[T[:, :, 2].mean(1) < -3.0]           # the blade parked along the boom
    return _CACHE["blade_aft"]

def _foil(z, union=None):
    """Blade section at z as (x_le, x_te, y_up(x), y_lo(x)) callables, from the convex hull of the slice."""
    T = _blade_tris(); pts = _slice_z(T, z + 3e-5)                 # nudge off the blade's own ring planes
    for zu in ([] if union is None else np.atleast_1d(union)): pts = np.vstack([pts, _slice_z(T, zu + 3e-5)])
    H = _hull2(pts); xl, xt = H[:, 0].min(), H[:, 0].max()
    E0, E1 = H, np.roll(H, -1, 0)
    def ys(x):
        x = np.atleast_1d(x)[:, None]; dx = E1[None, :, 0] - E0[None, :, 0]
        t = (x - E0[None, :, 0]) / np.where(np.abs(dx) < 1e-12, 1e-12, dx)
        ok = (t >= -1e-9) & (t <= 1 + 1e-9) & (np.abs(dx) > 1e-12)
        y = E0[None, :, 1] + t * (E1[None, :, 1] - E0[None, :, 1])
        return np.where(ok, y, -np.inf).max(1), np.where(ok, y, np.inf).min(1)
    return xl, xt, ys

def blade_ring(k, z, off, union=None, zr=None):
    """Closed ring (k,3) around the blade section at z, offset outward by `off`; th = 0 at the trailing edge, upper
    surface for sin(th) > 0 (same parameterisation as an airfoil ring)."""
    xl, xt, ys = _foil(z, union)
    th = np.linspace(0, 2 * math.pi, k, endpoint=False); xc = 0.5 * (1 + np.cos(th))
    x = xl + 1e-4 + xc * (xt - xl - 2e-4); yu, yl = ys(x)
    y = np.where(np.sin(th) >= 0, yu, yl)
    y[np.isclose(np.sin(th), 0)] = 0.5 * (yu + yl)[np.isclose(np.sin(th), 0)]
    r = np.c_[x, y, np.full(k, z if zr is None else zr)]
    return ring_offset(r, off), th

def foil_ring(k, chord, thick, le_x, y0, z, tmin=0.006):
    th = np.linspace(0, 2 * math.pi, k, endpoint=False); xc = 0.5 * (1 + np.cos(th))
    yt = 5 * thick * (0.2969 * np.sqrt(xc) - 0.126 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4) * chord
    yt = np.maximum(yt, tmin * np.sqrt(np.clip(np.abs(np.sin(th)), 0, 1)))
    return np.c_[le_x - xc * chord, y0 + np.sign(np.sin(th)) * yt, np.full(k, z)], th

def ribbon(path, w, th, lat0, twist=0.0):
    """Flat web strap: four flat-shaded strips (two broad faces, two edges) along a path; `twist` rad over the length."""
    path = np.asarray(path, float); tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    Ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; L0 = Ls[-1]
    l0 = np.asarray(lat0, float); lat = []
    for t_, s_ in zip(tg, Ls):
        l = l0 - t_ * (l0 @ t_); l /= np.linalg.norm(l); b_ = np.cross(t_, l); a_ = twist * s_ / L0
        lat.append(l * math.cos(a_) + b_ * math.sin(a_))
    lat = np.array(lat); nrm = np.cross(tg, lat); out = []
    for (o1, o2, nn) in ((lat * w / 2 + nrm * th / 2, -lat * w / 2 + nrm * th / 2, nrm), (-lat * w / 2 - nrm * th / 2, lat * w / 2 - nrm * th / 2, -nrm),
                         (lat * w / 2 - nrm * th / 2, lat * w / 2 + nrm * th / 2, lat), (-lat * w / 2 + nrm * th / 2, -lat * w / 2 - nrm * th / 2, -lat)):
        P = np.stack([path + o1, path + o2], 1).reshape(-1, 3); N = np.repeat(nn, 2, axis=0); I = []
        for i in range(len(path) - 1):
            a0, b0, c0, d0 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3; I += [(a0, b0, d0), (a0, d0, c0)]
        out.append(fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M")))
    m = merge(out); box_uv(m, 1); return m

def ring_offset(r, d):
    """Offset a closed ring (k,3, constant z) outward by d in its plane."""
    t = np.roll(r, -1, 0) - np.roll(r, 1, 0); n = np.c_[t[:, 1], -t[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = r[:, :2].mean(0)
    if np.einsum("ij,ij->", n, r[:, :2] - c) < 0: n = -n
    out = r.copy(); out[:, :2] += d * n; return out

def _shrink(r, f, dz=0.0):
    c = r.mean(0); out = c + (r - c) * f; out[:, 2] = r[0, 2] + dz; return out

def sock_rings(q):
    k = Lq(q, 28, 18, 12)
    body = list(np.linspace(-5.84, -6.64, Lq(q, 7, 4, 2)))
    # (z, outward offset from the blade): flared open end, cinched band, loose body, tip
    ob = 0.008 if q < 2 else 0.016                    # the coarse far-LOD ring needs more room round the leading edge
    spec = ([(SOCK_Z0, 0.016), (SOCK_Z0 - 0.012, 0.012), (-5.775, 0.006), (-5.80, 0.0035), (-5.825, 0.006)] if q < 2 else
            [(SOCK_Z0, 0.020), (-5.80, 0.012)]) + [(z, ob) for z in body] + [(-6.69, ob + (0.004 if q < 2 else 0.012))]
    rings, zs = [], []
    for z, off in spec:
        # the last full section also wraps the drooped tip face, so the cap facets past it can't cut the blade
        r, th = blade_ring(k, z, off, union=(TIP_Z + 0.0001,) if z <= -6.69 else None)
        if -6.67 < z < -5.83:   # canvas: loose folds (never closer than 3.5 mm to the blade), the bag sags a little underneath
            w = 0.003 * np.sin(th * 5 + z * 23) * np.sin(z * 31 + 1.3) + 0.0015 * np.sin(th * 11 - z * 47)
            r[:, 1] += w * np.sign(np.sin(th)) - 0.008 * np.clip(-np.sin(th), 0, 1) ** 2 * (0.6 + 0.4 * math.sin(z * 9))
        rings.append(r); zs.append(z)
    # closed end past the tip: the blade's tip face droops below the last full section, so these rings wrap the union of both
    tipr, th = blade_ring(k, TIP_Z + 0.002, ob + (0.004 if q < 2 else 0.012), union=(TIP_Z + 0.0001, -6.69), zr=TIP_Z - 0.004)
    rings.append(tipr); zs.append(TIP_Z - 0.004)
    for dz, f in (((-0.013, 0.93), (-0.020, 0.70), (-0.024, 0.30)) if q < 2 else ((-0.016, 0.85), (-0.024, 0.30))):
        rings.append(_shrink(tipr, f, dz)); zs.append(TIP_Z - 0.004 + dz)
    return zs, rings, th

def rtd_parts(q):
    L = []
    s = lambda a, b, c: Lq(q, a, b, c)
    zs, rings, th = sock_rings(q); k = len(th)
    sock = loft(rings, caps=(q >= 2, True)); box_uv(sock, 2)
    L.append(It(sock, "rtd_sock", "canvas"))
    # lining near the open end (the blade fills the rest), so the sleeve reads hollow
    if q == 0:
        lin = [ring_offset(rings[0], -0.004)] + [blade_ring(k, zz, 0.0035)[0] for zz in (-5.86, -5.98)]
        lm = loft(lin, caps=(False, True)).flip(); box_uv(lm, 2)
        L.append(It(lm, "rtd_sock", "canvas"))
    # reinforced leather tip cap over the closed end
    i60 = [i for i, z in enumerate(zs) if z < -6.60]
    r60 = blade_ring(k, -6.60, 0.0105)[0]
    cap_rings = [r60] + [ring_offset(rings[i], 0.0025) for i in i60[:-1]] + [_shrink(rings[i60[-1]], 0.97, -0.002)]
    L.append(It(loft(cap_rings, caps=(False, True)), "rtd_cap", "leather"))
    # webbing cinch strap round the open end
    ci = [i for i, z in enumerate(zs) if -5.83 < z < -5.77]
    if q <= 1:
        cm = loft([ring_offset(rings[i], 0.003) for i in ci], caps=(False, False)); box_uv(cm, 2)
        L.append(It(cm, "rtd_web", "canvas"))
    # stitched seam welts: trailing edge (full length) and the tip-cap edge
    if q <= 1:
        te = np.array([r[0] for r, z in zip(rings, zs) if z > -6.70])
        L.append(It(tube(te + (0.003, 0, 0), 0.0035, s(5, 4, 3), "M", caps=(True, True)), "rtd_web", "canvas"))
        if q == 0: L.append(It(tube(np.vstack([cap_rings[0], cap_rings[0][:1]]), 0.003, 3, "M", caps=(False, False)), "rtd_web", "canvas"))
    # cam buckle on the cinch (underside, toward the trailing edge)
    rc = rings[ci[len(ci) // 2]] if ci else rings[1]
    bot = rc[int(k * 0.82)]
    L.append(It(bx(-0.024, 0.024, -0.006, 0.0, -0.022, 0.022, 0.0, 0).xf(T(bot[0], bot[1] - 0.003, bot[2])), "rtd_cbuckle", "steel"))
    # tether: flat 38 mm webbing from a D-ring under the leading-edge (starboard) corner of the tip cap, sagging slightly,
    # down to the ground stake on the starboard side of the boom
    cr = cap_rings[-2]; il = int(np.argmin(np.abs(th - 1.62 * math.pi)))      # lower surface, ~15 % chord from the LE
    A = cr[il] + (0, -0.006, 0)
    RC = STAKE + (0, 0.138, 0); G = RC + (0, 0.024, 0)
    hd = (A - G) * (1, 0, 1); hd /= np.linalg.norm(hd); perp = np.cross((0, 1.0, 0), hd)
    sagd = np.cross(G - A, perp); sagd /= np.linalg.norm(sagd)
    if sagd[1] > 0: sagd = -sagd
    SAG = 0.22                                    # catenary-ish sag of the lightly tensioned web (m, at mid-span)
    strap_at = lambda t: A + (G - A) * t + sagd * SAG * 4 * t * (1 - t)
    path = np.array([strap_at(t) for t in np.linspace(0, 1, s(28, 12, 5))])
    L.append(It(ribbon(path, 0.038, 0.0025, perp, twist=0.9), "rtd_strap", "canvas"))
    L.append(It(bx(-0.014, 0.014, -0.0025, 0.0045, -0.024, 0.024).xf(T(*(A + (0, 0.002, 0)))), "rtd_dring", "steel"))   # D-ring plate
    # cam buckle 1.1 m above the ground with the loose tail hanging from it
    tb = 1 - 1.1 / (A[1] - G[1]); Bp = strap_at(tb)
    td = strap_at(tb + 0.01) - strap_at(tb - 0.01); td /= np.linalg.norm(td)
    pb = perp - td * (perp @ td); pb /= np.linalg.norm(pb)
    lb = pb * math.cos(0.9 * tb) + np.cross(td, pb) * math.sin(0.9 * tb); perp_b = lb; nrm = np.cross(td, lb)
    Mb = np.eye(4); Mb[:3, 0] = perp_b; Mb[:3, 1] = nrm; Mb[:3, 2] = td; Mb[:3, 3] = Bp
    L.append(It(merge([bx(-0.027, 0.027, -0.004, 0.009, -0.034, 0.034, s(0.002, 0, 0), s(1, 0, 0)),
                       bx(-0.022, 0.022, 0.008, 0.013, -0.028, 0.02, 0.0, 0)]).xf(Mb), "rtd_buckle", "steel"))
    if q <= 1:
        tail = bezier(Bp + nrm * 0.006 + td * 0.03, Bp + nrm * 0.03 + td * 0.06, Bp + nrm * 0.05 + (0, -0.12, 0), Bp + nrm * 0.045 + (-0.02, -0.30, 0.03), s(10, 6, 3))
        L.append(It(ribbon(tail, 0.038, 0.0025, perp_b, twist=0.6), "rtd_strap", "canvas"))
    # steel stake with a forged ring
    L.append(It(ly([(0, -0.10), (0.0105, -0.10), (0.0105, 0.088), (0.0135, 0.092), (0.0135, 0.104), (0.009, 0.11), (0, 0.11)], s(10, 8, 6),
                   x=STAKE[0], z=STAKE[2]), "rtd_stake", "rust", proj="cyl", ax=1))
    ringp = [(0.028 + 0.0055 * math.cos(t), 0.0055 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, s(7, 6, 5))]
    ring = lx([(r, x) for r, x in ringp[::-1]], s(14, 10, 6))       # ring about X (lies in the YZ plane)
    L.append(It(ring.xf(chain(T(*RC), Ry(math.atan2(hd[0], hd[2])))), "rtd_ring", "rust", proj="box"))
    # red REMOVE BEFORE FLIGHT streamer (0.6 m) from the closed end of the cap, mid-chord, swaying to starboard
    endc = rings[-2].mean(0)
    SA = np.array((endc[0], rings[-2][:, 1].min() + 0.004, endc[2] - 0.002))
    L.append(It(strip_local(0.065, 0.60, s(16, 8, 3)), "rtd_streamer", "red",
                post=[bend_fn(SA, 0.60, (-0.35, 0, -1), sway=0.15, wave=0.08, twist=0.25, lat0=(0, 0, 1))]))
    return L

def rtd(q):
    return assemble(rtd_parts(q), {}), [hull_pts(cyl_pts((STAKE[0], 0.05, STAKE[2]), 1, 0.035, 0.0, 0.17, 8))]


# =================================================================== 7. engine-intake plugs (Prototype_Gunship space, fitted)
# Measured from the airframe: each side intake is a raised lip frame (35 mm wide, 23 mm proud of the skin) swept round a
# 0.72 x 0.48 m rounded rectangle (r 0.08) centred at z = -0.72, y = 2.56 on the cowl side. The plug is a stuffed OD
# canvas pad lofted on offsets of that outline and built ON the airframe: every underside vertex is ray-cast onto the real
# skin + lip triangles along the local cowl normal, so the pad presses onto the skin inside the frame, drapes over the
# lip (1.5 mm canvas clearance) and its welted skirt lands on the skin just outside it.
IC_ZC, IC_YC, IC_HZ, IC_HY, IC_R = -0.72, 2.56, 0.36, 0.24, 0.08

def _ic_outline(q):
    """Rounded-rectangle outline as (base point on the core rectangle, outward unit dir) in (dz, dy)."""
    na = Lq(q, 3, 2); nl = Lq(q, 3, 1); ns = Lq(q, 1, 0)
    cz, cy = IC_HZ - IC_R, IC_HY - IC_R; B, U = [], []
    for (sz, sy, a0) in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for i in range(na + 1):
            a = D(a0 + 90 * i / na); B.append((sz * cz, sy * cy)); U.append((math.cos(a), math.sin(a)))
        # straight side after this corner (counter-clockwise in (dz, dy))
        nn = ns if a0 in (0, 180) else nl
        p0 = np.array((sz * cz, sy * cy)); p1 = {0: (-cz, cy), 90: (-cz, -cy), 180: (cz, -cy), 270: (cz, cy)}[a0]
        u = {0: (0, 1), 90: (-1, 0), 180: (0, -1), 270: (1, 0)}[a0]
        for j in range(1, nn + 1):
            B.append(tuple(p0 + (np.array(p1) - p0) * j / (nn + 1))); U.append(u)
    return np.array(B, float), np.array(U, float)

def _ic_frame(side):
    """Skin + lip triangles near one intake and a normal function n(y) (cowl normal in XY, outward)."""
    key = ("icf", side)
    if key not in _CACHE:
        from ext import aircraft as A
        def near(T):
            c = T.mean(1); return T[(c[:, 0] * side > 0.2) & (np.abs(c[:, 1] - IC_YC) < 0.45) & (np.abs(c[:, 2] - IC_ZC) < 0.6)]
        skin = near(_tris(_airframe_parts(("fus_mid",)))); lip = near(_tris(_airframe_parts(("intake_lip",))))
        ys = np.linspace(IC_YC - 0.40, IC_YC + 0.40, 33)
        nrm = np.array([A.surf_normal(IC_ZC, y, side) for y in ys])
        _CACHE[key] = (np.vstack([skin, lip]), ys, nrm, skin)
    return _CACHE[key]

# Cover texture (M_Ord_Cover, 2048 x 1024, unique UVs): each side gets a 1024-wide half. Outer shell at COV_PPM px/m
# (unrolled over the lip and skirt), inner face at 300 px/m, the stencil patch at 2800 px/m, cord/toggle swatches.
COV_TEX = (2048, 1024); COV_PPM = 1100.0; COV_IN_PPM = 200.0; COV_PATCH_PPM = 2000.0
COV_T = 0.010                                       # shell thickness
PATCH_W, PATCH_H, PATCH_DY = 0.34, 0.12, -0.100    # sewn reinforcement patch under the stencil (footprint)

def _cov_uv(side, fz, fy, kind):
    """Footprint (m, intake-centred) -> cover texture UV (0..1). kind: 'out' shell, 'in' inner face."""
    ou = 0 if side > 0 else 1024; sg = -1 if side > 0 else 1          # texture right = the viewer's right from outside
    if kind == "out": u = ou + 512 + sg * fz * COV_PPM; v = 360 - fy * COV_PPM
    else: u = ou + 880 + sg * fz * COV_IN_PPM; v = 880 - fy * COV_IN_PPM
    return np.c_[u / COV_TEX[0], v / COV_TEX[1]]

def _ic_shell(q, side):
    """Stiff canvas boot: taut face at the lip-top level, wrapping over the 35 mm lip frame into a short skirt that lies on
    the skin, ending in a rolled drawstring hem. Built on the airframe: heights are measured along the cowl normal from the
    real skin, the inner sheet clears the real lip triangles (max envelope over each facet's span + 1.5 mm)."""
    T, ys, nrm, SK = _ic_frame(side); Bc, U = _ic_outline(q); k = len(Bc)
    def norm_at(y):
        n = np.c_[[np.interp(y, ys, nrm[:, j]) for j in range(3)]].T; return n / np.linalg.norm(n, axis=1, keepdims=True)
    def base(dzdy):
        y = IC_YC + dzdy[:, 1]; z = IC_ZC + dzdy[:, 0]
        O = np.c_[np.full(len(y), side * 1.5), y, z]; t = _ray_hits(O, np.tile((-side, 0, 0), (len(y), 1)), SK)
        return O + np.c_[-side * t, 0 * t, 0 * t], norm_at(y)
    def height(S, N):
        return 0.2 - _ray_hits(S + N * 0.2, -N, T)
    off = lambda d: Bc + U * (IC_R + d)
    scl = lambda f: (Bc + U * (IC_R - 0.06)) * f
    fine = np.arange(-0.070, 0.062, 0.002)
    Hf = np.array([height(*base(off(d))) for d in fine])
    def env(lo, hi):
        sel = (fine >= lo - 1e-9) & (fine <= hi + 1e-9); return Hf[sel].max(0)
    FACE = 0.0245
    if q == 0:
        outer = [(-0.025, 0.0355), (0.0, 0.0365), (0.014, 0.0365), (0.021, 0.034), (0.027, 0.027), (0.032, 0.016), (0.038, 0.0115),
                 (0.046, 0.0140), (0.0515, 0.0075)]
        din = [0.046, 0.030, 0.021, 0.008, -0.012]; face_s = (0.5, 1.0)
    else:
        outer = [(-0.010, 0.036), (0.016, 0.036), (0.027, 0.0275), (0.036, 0.0135), (0.046, 0.0145), (0.0515, 0.0075)]
        din = [0.046, 0.026, 0.008, -0.012]; face_s = (1.0,)
    sag = lambda f: 0.002 + 0.004 * (1 - f * f)                     # taut face, a few mm of sag toward the middle
    rings, attr = [], []                                           # attr: (fz, fy, dprof_unrolled, kind 0 out / 1 in / 2 hem)
    # unrolled distance along the outer profile, measured from the first offset ring
    pr = np.array([(-0.06, FACE - sag(1.0) + COV_T)] + outer); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    unroll = {d: -0.06 + L_[i + 1] for i, (d, h) in enumerate(outer)}
    for f in face_s:                                                # outer face, centre outward
        S, N = base(scl(f)); rings.append(S + N * (FACE - sag(f) + COV_T)); fp = scl(f)
        attr.append(np.c_[fp, np.full(k, -0.06 - (1 - f) * 0.2), np.zeros(k)])
    for d, h in outer:
        S, N = base(off(d)); rings.append(S + N * h)
        fp = Bc + U * (IC_R + unroll[d]); attr.append(np.c_[fp, np.full(k, unroll[d]), np.full(k, 2.0 if d >= 0.046 else 0.0)])
    for i, d in enumerate(din):                                     # inner sheet, hem inward
        lo = din[i + 1] if i + 1 < len(din) else -0.06; hi = din[i - 1] if i > 0 else din[0] + 0.006
        h = env(lo, hi) + 0.0015 + (0.0018 if abs(d) <= 0.026 else 0.0)
        if d <= 0.008: h = np.maximum(h, FACE + 0.0018)
        S, N = base(off(d)); rings.append(S + N * h[:, None])
        attr.append(np.c_[off(d), np.full(k, d), np.full(k, 2.0 if d >= 0.046 else 1.0)])
    for f in face_s[::-1]:
        S, N = base(scl(f)); rings.append(S + N * (FACE - sag(f))); attr.append(np.c_[scl(f), np.zeros(k), np.ones(k)])
    R = np.array(rings); A_ = np.array(attr); nr = len(R)
    S, N = base(np.zeros((2, 2)))
    poles = np.vstack([S[0] + N[0] * (FACE - sag(0) + COV_T), S[1] + N[1] * (FACE - sag(0))])
    # UV seam at the hem: the first inner ring (the roll under the hem) is mapped twice, once continuing the outer
    # island (hem strip) and once in the inner island (skirt lining), so no strip spans the two islands
    ji = len(face_s) + len(outer); u_last = unroll[outer[-1][0]]
    A_[ji] = np.c_[Bc + U * (IC_R + u_last + 0.010), np.full(k, u_last + 0.010), np.full(k, 2.0)]
    dup = np.c_[off(din[0]), np.full(k, din[0]), np.ones(k)]
    P = np.vstack([R.reshape(-1, 3), poles, R[ji]]); I = []; pt, pb = nr * k, nr * k + 1; db_ = nr * k + 2
    AT = np.vstack([A_.reshape(-1, 4), [(0, 0, -0.26, 0), (0, 0, 0, 1)], dup])
    for j in range(nr - 1):
        for i in range(k):
            a, b, c, d_ = j * k + i, j * k + (i + 1) % k, (j + 1) * k + i, (j + 1) * k + (i + 1) % k
            if j == ji: a, b = db_ + i, db_ + (i + 1) % k
            I += [(a, b, d_), (a, d_, c)]
    for i in range(k):
        I += [(pt, (i + 1) % k, i), (pb, (nr - 1) * k + i, (nr - 1) * k + (i + 1) % k)]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M"); weld_normals(m)
    if np.dot(m.N[pt], [side, 0, 0]) < 0: m = m.flip()
    inn = AT[:, 3] == 1
    m.UV = np.where(inn[:, None], _cov_uv(side, AT[:, 0], AT[:, 1], "in"), _cov_uv(side, AT[:, 0], AT[:, 1], "out"))
    # the inner face spans the convex cowl in long facets: check it clears the skin; lift (hidden) if needed
    gz, gy = np.meshgrid(np.linspace(-IC_HZ + 0.05, IC_HZ - 0.05, 13), np.linspace(-IC_HY + 0.05, IC_HY - 0.05, 9))
    G = np.c_[gz.ravel(), gy.ravel()]; S, N = base(G)
    gap = (_ray_hits(S - N * 0.05, N, m.P[m.I]) - 0.05) - np.clip(height(S, N), 0, None)
    info = dict(base=base, height=height, off=off, k=k, Bc=Bc, U=U, attr=AT, min_face_gap=float(gap.min()), outer=outer, unroll=unroll)
    return m, info

def _hw_uv(m, cu, cv):
    """Map a small hardware part (cord, toggle) into a uniform swatch of the cover texture."""
    m = m.copy(); p = m.P - m.P.mean(0)
    m.UV = np.c_[(cu + 6 * np.tanh(p[:, 0] * 40) + 3 * np.tanh(p[:, 2] * 40)) / COV_TEX[0], (cv + 4 * np.tanh(p[:, 1] * 40)) / COV_TEX[1]]
    return m

def ic_cover_parts(q, side):
    """[(mesh with cover UVs, kind)] for one side's boot; kind in shell / patch / cord / toggle."""
    out = []
    shell, inf = _ic_shell(q, side); out.append((shell, "shell"))
    base, off, k = inf["base"], inf["off"], inf["k"]; ST = shell.P[shell.I]
    def onshell(fp, lift):
        S, N = base(fp); t = _ray_hits(S + N * 0.3, -N, ST); return S + N * (0.3 - t + lift)[:, None], N
    # sewn reinforcement patch on the lower face, carrying the stencil (its own high-density island)
    nu, nv = Lq(q, 6, 2), Lq(q, 2, 1)
    zz, yy = np.meshgrid(np.linspace(-PATCH_W / 2, PATCH_W / 2, nu + 1), np.linspace(PATCH_DY - PATCH_H / 2, PATCH_DY + PATCH_H / 2, nv + 1))
    fp = np.c_[zz.ravel(), yy.ravel()]
    edge = (np.abs(np.abs(fp[:, 0]) - PATCH_W / 2) < 1e-9) | (np.abs(np.abs(fp[:, 1] - PATCH_DY) - PATCH_H / 2) < 1e-9)
    Pp, Np_ = onshell(fp, 0.0)
    Pp = Pp + Np_ * np.where(edge, 0.0005, 0.0016)[:, None]
    Ip = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1) for j in range(nv) for i in range(nu)] + \
         [(j * (nu + 1) + i, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
    pm = Mesh(Pp, np.zeros_like(Pp), np.zeros((len(Pp), 2)), Ip, "M"); weld_normals(pm)
    if np.dot(pm.N.mean(0), [side, 0, 0]) < 0: pm = pm.flip()
    sg = -1 if side > 0 else 1; ou = 0 if side > 0 else 1024
    pm.UV = np.c_[(ou + 20 + PATCH_W * COV_PATCH_PPM / 2 + sg * fp[:, 0] * COV_PATCH_PPM) / COV_TEX[0], (730 + PATCH_H * COV_PATCH_PPM / 2 - (fp[:, 1] - PATCH_DY) * COV_PATCH_PPM) / COV_TEX[1]]
    out.append((pm, "patch"))
    # drawstring: braided bungee cord riding in the open hem channel (LOD0), exiting at the aft lower corner through a
    # spring toggle, with two knotted tails
    o_hem = 0.0505; h_cord = 0.0122
    Sx, Nx = base(off(o_hem)); cp = Sx + Nx * h_cord
    if q == 0:
        out.append((_hw_uv(tube(np.vstack([cp, cp[:1]]), 0.0028, 4, "M", caps=(False, False)), ou + 40, 990), "cord"))
    cidx = [i for i in range(k) if inf["Bc"][i, 0] < 0 and inf["Bc"][i, 1] < 0]
    ci = cidx[len(cidx) // 2]
    Pc = cp[ci]; Nc = Nx[ci]
    tog = Pc + Nc * 0.010 + np.array((0, -0.050, 0))
    ly_ = ly([(0, 0.0), (0.0068, 0.0), (0.0072, 0.019), (0.0042, 0.021), (0.0042, 0.026), (0, 0.026)], Lq(q, 6, 4))
    out.append((_hw_uv(ly_.xf(T(*(tog + (0, -0.013, 0)))), ou + 100, 990), "toggle"))
    for sgn in ((1, -1) if q == 0 else (1,)):
        lat = np.cross(Nc, (0, 1.0, 0)); lat /= np.linalg.norm(lat); dl = lat * 0.0022 * sgn
        legs = bezier(Pc + dl, Pc + Nc * 0.006 + dl + (0, -0.015, 0), tog + dl + (0, 0.025, 0), tog + dl + (0, 0.013, 0), 4)
        tails = bezier(tog + dl * 1.4 + (0, -0.013, 0), tog + dl * 2 + (0, -0.03, 0), tog + dl * 3 + Nc * 0.004 + (0, -0.05, 0.004 * sgn),
                       tog + dl * 3.5 + Nc * 0.006 + (0.0, -0.068, 0.008 * sgn), 4)
        out.append((_hw_uv(tube(legs, 0.0026, 3, "M", caps=(False, False)), ou + 40, 990), "cord"))
        out.append((_hw_uv(tube(tails, 0.0026, 3, "M", caps=(False, True)), ou + 40, 990), "cord"))
    return out, inf

def ic_parts(q):
    L = []
    s = lambda a, b: Lq(q, a, b)
    for side, nd in ((1, "IntakeCover_L"), (-1, "IntakeCover_R")):
        parts, inf = ic_cover_parts(q, side)
        for m, kind in parts:
            L.append(It(m, "ic_" + kind, "cover", node=nd))
        # REMOVE BEFORE FLIGHT streamer sewn into the hem at the forward lower corner
        S, N = inf["base"](np.array([(IC_HZ - 0.14, -IC_HY - 0.048)])); A_ = S[0] + N[0] * 0.010
        L.append(It(strip_local(0.05, 0.5, s(14, 6)), "ic_streamer", "red", node=nd,
                    post=[bend_fn(A_, 0.5, N[0] * 0.5 + np.array((0, 0, -0.8)), sway=0.25, wave=0.06, twist=0.5 * side, lat0=(0, 0, 1))]))
    return L

def ic_pivots():
    out = {}
    for side, nd in ((1, "IntakeCover_L"), (-1, "IntakeCover_R")):
        T_, ys, nrm, SK = _ic_frame(side); O = np.array([[side * 1.5, IC_YC, IC_ZC]]); t = _ray_hits(O, np.array([[-side, 0, 0.0]]), SK)
        out[nd] = (float(O[0, 0] - side * t[0]), IC_YC, IC_ZC)
    return out

def ic(q):
    hl = []
    for side in (1, -1):
        T_, ys, nrm, SK = _ic_frame(side); pts = []
        for dz in (-IC_HZ - 0.055, IC_HZ + 0.055):
            for dy in (-IC_HY - 0.055, IC_HY + 0.055):
                O = np.array([[side * 1.5, IC_YC + dy, IC_ZC + dz]]); t = _ray_hits(O, np.array([[-side, 0, 0.0]]), SK)
                t = t if np.isfinite(t[0]) else np.array([1.5 - 0.42])
                x = side * (1.5 - t[0]); n = np.interp(IC_YC + dy, ys, nrm[:, 0]), np.interp(IC_YC + dy, ys, nrm[:, 1])
                for h in (0.0, 0.04): pts.append((x + n[0] * h, IC_YC + dy + n[1] * h, IC_ZC + dz))
        hl.append(hull_pts(pts))
    return assemble(ic_parts(q), ic_pivots()), hl


# =================================================================== registration
SOCKETS = {
    "Turret_Proto_Minigun": [
        dict(name="Muzzle", pos=(0.0, GY, MUZZLE_Z), parent="Turret_Pitch"),
        dict(name="Ejection", pos=tuple(float(v) for v in EJECT[-1]), euler_deg=(32.5, -98.1, 0.0), parent="Turret_Pitch")],
    "RocketPod_19": pod_sockets(19),
    "RocketPod_7": pod_sockets(7),
    "Rocket_275": [dict(name="Exhaust", pos=(0.0, 0.0, -RK_CG), euler_deg=(0.0, 180.0, 0.0))],
}
_HANG = dict(floor=False, ceiling=False, wall=False, refine=0.0)
AO = {"Turret_Proto_Minigun": _HANG, "RocketPod_19": _HANG, "RocketPod_7": _HANG, "Rocket_275": dict(off=True),
      "GroundHandlingWheels_Proto": dict(floor=True, ceiling=False, wall=False, refine=0.0),
      "RotorTieDown_Proto": dict(floor=True, ceiling=False, wall=False, refine=0.0),
      "IntakeCovers_Proto": _HANG}


# =================================================================== texture baking (shared with ext/rifle.py's approach)
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_N = "narrow"                     # FONT squeezed to 80 % width (stencil-like condensed gothic)

def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761 + 1013904223)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)

def vnoise(P, f, seed=0, aniso=(1.0, 1.0, 1.0)):
    X = P * (f * np.asarray(aniso, float)); i = np.floor(X).astype(np.int64); t = X - i; t = t * t * (3 - 2 * t)
    acc = np.zeros(len(P))
    for dx in (0, 1):
        wx = t[:, 0] if dx else 1 - t[:, 0]
        for dy in (0, 1):
            wy = t[:, 1] if dy else 1 - t[:, 1]
            for dz in (0, 1):
                wz = t[:, 2] if dz else 1 - t[:, 2]
                acc += wx * wy * wz * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return acc * 2 - 1

def fbm(P, f, octaves=4, seed=0, aniso=(1.0, 1.0, 1.0), gain=0.5):
    acc = np.zeros(len(P)); amp = 1.0; tot = 0.0
    for o in range(octaves):
        acc += amp * vnoise(P, f * 2 ** o, seed + 17 * o, aniso); tot += amp; amp *= gain
    return acc / tot

def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def _raster(items, W, H):
    FP = np.zeros((H, W, 3), np.float32); FN = np.zeros((H, W, 3), np.float32)
    PID = np.full((H, W), -1, np.int32); ISL = np.full((H, W), -1, np.int32); Q = np.full((H, W), -9.0, np.float32)
    parts, isl_ids = [], {}
    for it in items:
        m = uv_mesh(it, px=True); pid = len(parts); parts.append(it)
        for sm in m.groups:
            iid = isl_ids.setdefault((it.part, sm.isl), len(isl_ids))
            UV, PP, NN = sm.UV, sm.P, sm.N
            for tri in sm.I:
                uv = UV[tri]
                x0 = max(int(math.floor(uv[:, 0].min() - 1)), 0); x1 = min(int(math.ceil(uv[:, 0].max() + 1)), W)
                y0 = max(int(math.floor(uv[:, 1].min() - 1)), 0); y1 = min(int(math.ceil(uv[:, 1].max() + 1)), H)
                if x1 <= x0 or y1 <= y0: continue
                v0 = uv[1] - uv[0]; v1 = uv[2] - uv[0]; den = v0[0] * v1[1] - v1[0] * v0[1]
                if abs(den) < 1e-9: continue
                X, Y = np.meshgrid(np.arange(x0, x1) + 0.5 - uv[0, 0], np.arange(y0, y1) + 0.5 - uv[0, 1])
                b1 = (X * v1[1] - v1[0] * Y) / den; b2 = (v0[0] * Y - X * v0[1]) / den; b0 = 1 - b1 - b2
                g0 = np.linalg.norm(v1 - v0) / abs(den); g1 = np.linalg.norm(v1) / abs(den); g2 = np.linalg.norm(v0) / abs(den)
                qd = np.minimum(np.minimum(b0 / g0, b1 / g1), b2 / g2)
                sub = Q[y0:y1, x0:x1]; win = (qd > -0.75) & (qd > sub)
                if not win.any(): continue
                bb = np.clip(np.dstack([b0, b1, b2]), 0, 1); bb /= bb.sum(2, keepdims=True)
                p = bb @ PP[tri]; n = bb @ NN[tri]
                FP[y0:y1, x0:x1][win] = p[win]; FN[y0:y1, x0:x1][win] = n[win]
                PID[y0:y1, x0:x1][win] = pid; ISL[y0:y1, x0:x1][win] = iid; sub[win] = qd[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    return FP, FN, PID, ISL, parts

def _curv(FP, FN, ISL):
    acc = np.zeros(ISL.shape, np.float32); cnt = np.zeros(ISL.shape, np.float32)
    for ax in (0, 1):
        for sh in (1, -1):
            In = np.roll(ISL, -sh, ax); ok = (ISL >= 0) & (In == ISL)
            dP = np.roll(FP, -sh, ax) - FP; dN = np.roll(FN, -sh, ax) - FN
            k = (dN * dP).sum(2) / np.maximum((dP * dP).sum(2), 1e-6)
            acc += np.where(ok, k, 0); cnt += ok
    k = acc / np.maximum(cnt, 1)
    for _ in range(2):
        s_ = k.copy(); c = np.ones_like(k)
        for ax in (0, 1):
            for sh in (1, -1):
                ok = (np.roll(ISL, -sh, ax) == ISL) & (ISL >= 0)
                s_ += np.where(ok, np.roll(k, -sh, ax), 0); c += ok
        k = s_ / c
    return k

def _dilate(img, valid, iters=12):
    img = img.copy(); v = valid.copy()
    for _ in range(iters):
        acc = np.zeros_like(img); c = np.zeros(v.shape, np.float32)
        for ax in (0, 1):
            for sh in (1, -1):
                vs = np.roll(v, sh, ax); acc += np.where(vs[..., None], np.roll(img, sh, ax), 0); c += vs
        new = (~v) & (c > 0)
        img[new] = acc[new] / c[new][:, None]; v = v | new
    if (~v).any(): img[~v] = img[v].mean(0)
    return img

def _nmap_from_height(Hmm, valid, ISL, px_mm):
    h = _dilate(Hmm[..., None], valid, 4)[..., 0]
    gx = np.zeros_like(h); gy = np.zeros_like(h)
    for ax, g in ((1, gx), (0, gy)):
        hp, hm = np.roll(h, -1, ax), np.roll(h, 1, ax)
        ip, im = np.roll(ISL, -1, ax), np.roll(ISL, 1, ax)
        okp, okm = ip == ISL, im == ISL
        d = np.where(okp & okm, (hp - hm) * 0.5, np.where(okp, hp - h, np.where(okm, h - hm, 0)))
        g[:] = d / px_mm
    n = np.dstack([-gx, gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5

def _text_img(lines, size_px=64, track=2, font=FONT_N, align="c"):
    from PIL import Image, ImageDraw, ImageFont
    if font == FONT_N:
        a = _text_img(lines, size_px, track, FONT, align)
        im = Image.fromarray((a * 255).astype(np.uint8)).resize((max(1, int(a.shape[1] * 0.8)), a.shape[0]), Image.LANCZOS)
        return np.asarray(im, np.float32) / 255.0
    f = ImageFont.truetype(font, size_px)
    ws = [sum((f.getbbox(ch)[2] if ch != " " else f.getbbox("n")[2]) + track for ch in l) for l in lines]
    W = max(ws) + size_px // 2; Hh = int(len(lines) * size_px * 1.3 + size_px * 0.15)
    im = Image.new("L", (W, Hh), 0); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = (W - ws[i]) / 2 if align == "c" else size_px // 4; y = size_px * 0.02 + i * size_px * 1.3
        for ch in l:
            d.text((x, y), ch, fill=255, font=f); x += (f.getbbox(ch)[2] if ch != " " else f.getbbox("n")[2]) + track
    return np.asarray(im, np.float32) / 255.0

def _sample(img, u, v):
    Hh, Ww = img.shape; x = u * Ww - 0.5; y = v * Hh - 0.5
    ok = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    x0 = np.clip(np.floor(x).astype(int), 0, Ww - 1); y0 = np.clip(np.floor(y).astype(int), 0, Hh - 1)
    x1 = np.clip(x0 + 1, 0, Ww - 1); y1 = np.clip(y0 + 1, 0, Hh - 1); fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
    r = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(ok, r, 0)

def _stamp(P, N, img, c, au, av, su, sv, nax, nmin=0.5):
    d = P - np.asarray(c, float)
    u = d @ np.asarray(au, float) / su + 0.5; v = d @ np.asarray(av, float) / sv + 0.5
    return _sample(img, u, v) * (N @ np.asarray(nax, float) > nmin)

def text_mask(P, N, lines, c, au, av, h, nax, nmin=0.5, font=FONT_N, track=2):
    """Stencil text projected onto texels: line height h (m), centred at c, image right = au, image down = av."""
    img = _text_img(lines, 64, track, font); sv = h * img.shape[0] / 64.0; su = sv * img.shape[1] / img.shape[0]
    return _stamp(P, N, img, c, au, av, su, sv, nax, nmin)

def rivets(du, dv, r=0.0021):
    """Dome-head rivet field from distances (m) to the nearest rivet centre along/across a row."""
    d = np.hypot(du, dv) / r
    return np.clip(1 - d * d, 0, 1) ** 0.5

def row(coord, pitch):
    """Distance (m) to the nearest multiple of pitch."""
    return (coord / pitch + 0.5) % 1.0 * pitch - pitch / 2

C = lambda *v: np.array(v, float) / 255.0
OD = C(72, 70, 52); OD_CHALK = C(116, 112, 98); OD_DARK = C(58, 57, 42);   # = the airframe's OD / chalk / unfaded (aircraft.bake_ext)
ALU = C(168, 170, 170); ZINC = C(140, 142, 74)
GUN = C(62, 63, 60); SOOT = C(22, 20, 18); YELLOW = C(196, 156, 34); STENCIL = C(18, 18, 16)
PRIMER = C(118, 122, 70); BARE = C(112, 114, 112); FIBRE = C(104, 80, 50)          # zinc-chromate primer; dull bare steel / aluminium

def _tube_centres(P):
    """Centreline of a core.tube() sweep: rings of ns+1 vertices (seam vertex repeats the first), caps appended after."""
    W = next((w for w in range(4, 40) if w <= len(P) and np.linalg.norm(P[w - 1] - P[0]) < 1e-7), None)
    if W is None: return P[[0, -1]]
    C_ = []
    for i in range(len(P) // W):
        r = P[i * W:(i + 1) * W]
        if np.linalg.norm(r[-1] - r[0]) > 1e-7: break
        C_.append(r[:-1].mean(0))
    return np.array(C_) if len(C_) > 1 else P[[0, -1]]

def bake_atlas(out):
    W, H = ATLAS
    items = [it for it in all_parts(0) if it.cls not in ("canvas", "cover")]
    FP, FN, PID, ISL, parts = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP * 1000.0, FN, ISL)
    px_mm = 1000.0 / layout()["d"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    Pm = P * 1000.0; k = K[idx]
    part = np.array([it.part for it in parts])[PID[idx]]; cls = np.array([it.cls for it in parts])[PID[idx]]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    low = fbm(Pm, 1 / 140.0, 3, 1); mid = fbm(Pm, 1 / 14.0, 3, 2); brk = fbm(Pm, 1 / 4.0, 4, 4) * 0.5 + 0.5
    fine = fbm(Pm, 1 / 0.8, 2, 3)
    streak = fbm(Pm, 1 / 9.0, 3, 5, aniso=(1, 0.06, 1))
    edge = sstep(0.06, 0.45, k); cav = sstep(-0.03, -0.3, k)
    bc = np.tile(OD, (n, 1)); rough = np.full(n, 0.8); metal = np.zeros(n); occ = np.ones(n); hgt = 0.004 * fine
    paint = np.isin(cls, ["od", "bulk"])
    # ---------------- olive drab paint over aluminium / steel
    sel = paint
    tone = np.ones(n)
    for pn in np.unique(part[sel]): tone[part == pn] = 0.94 + 0.12 * _hash(np.array([sum(map(ord, pn))]), np.array([1]), np.array([2]), 9)[0]
    fade = np.clip(0.14 + 0.40 * np.clip(ny, 0, 1) ** 1.2 + 0.10 * low + 0.03 * mid, 0, 1)      # the airframe's fade law
    col = OD * tone[:, None] * (1 - fade[:, None]) + OD_CHALK * fade[:, None]
    col *= (1 + 0.05 * mid + 0.025 * fine)[:, None]
    # chips only where the paint gets touched: driven by edge proximity x a low-frequency patch noise (flat faces stay
    # painted); small chips show zinc-chromate primer, the worst edges dull bare metal, each with a darker rim
    lowc = fbm(Pm, 1 / 45.0, 3, 17) * 0.5 + 0.5
    chipv = edge * (0.35 + 0.9 * lowc) + 0.30 * brk + 0.05 * mid
    chip = sstep(0.98, 1.04, chipv); prim = sstep(0.78, 0.84, chipv) * (1 - chip)
    crim = sstep(0.70, 0.77, chipv) * (1 - chip - prim)
    grime = np.clip(0.5 * cav + 0.12 * sstep(0.1, -0.9, ny) + 0.12 * sstep(0.3, 0.9, streak) * sstep(0.3, -0.6, ny), 0, 1)
    col = col * (1 - 0.22 * crim[:, None]) + C(44, 42, 30) * 0.22 * crim[:, None]
    col = col * (1 - prim[:, None] * 0.85) + PRIMER * prim[:, None] * 0.85
    col = col * (1 - chip[:, None]) + BARE * (0.9 + 0.1 * mid[:, None]) * chip[:, None]
    col = col * (1 - 0.45 * grime[:, None]) + C(40, 36, 28) * 0.45 * grime[:, None]
    bc[sel] = col[sel]; rough[sel] = (0.80 + 0.06 * mid - 0.12 * grime * (low > 0.2) - 0.30 * chip)[sel]; metal[sel] = (0.85 * chip)[sel]
    hgt[sel] += (0.006 * mid - 0.035 * chip - 0.012 * prim)[sel]; occ[sel] = (1 - 0.35 * cav)[sel]
    # ---------------- bare aluminium, gun steel, plated steel, rust, rubber
    sel = cls == "gun"
    if sel.any():
        wear = sstep(0.12, 0.55, edge * 0.9 + 0.35 * brk - 0.2)
        g = GUN * (1 + 0.08 * low[:, None] + 0.06 * mid[:, None] + 0.05 * fine[:, None])
        g = g * (1 - wear[:, None]) + C(118, 118, 114) * wear[:, None]
        bc[sel] = g[sel]; rough[sel] = (0.58 + 0.08 * mid - 0.18 * sstep(0.1, 0.6, low) - 0.25 * wear)[sel]
        metal[sel] = (0.55 + 0.4 * wear)[sel]; occ[sel] = (1 - 0.4 * cav)[sel]; hgt[sel] += (0.003 * fine)[sel]
    sel = cls == "chute"
    if sel.any():
        wear = sstep(0.15, 0.6, edge + 0.3 * brk - 0.2)
        g = C(66, 67, 62) * (1 + 0.1 * low[:, None] + 0.06 * mid[:, None]) * (1 - wear[:, None]) + C(130, 130, 124) * wear[:, None]
        bc[sel] = g[sel]; rough[sel] = (0.55 - 0.2 * wear + 0.05 * mid)[sel]; metal[sel] = (0.7 + 0.25 * wear)[sel]; occ[sel] = (1 - 0.5 * cav)[sel]
    sel = cls == "steel"
    if sel.any():
        g = C(128, 126, 112) * (1 + 0.08 * low[:, None] + 0.06 * mid[:, None]) * (1 - 0.35 * cav[:, None])
        bc[sel] = g[sel]; rough[sel] = (0.42 + 0.08 * mid)[sel]; metal[sel] = 0.9
    sel = cls == "rust"
    if sel.any():
        r_ = sstep(-0.2, 0.5, fbm(Pm, 1 / 6.0, 4, 41)); g = C(70, 66, 60) * (1 - r_[:, None]) + C(96, 50, 26) * r_[:, None]
        g *= (1 + 0.15 * fine[:, None]); bc[sel] = g[sel]; rough[sel] = (0.55 + 0.35 * r_)[sel]; metal[sel] = (0.8 - 0.7 * r_)[sel]
        hgt[sel] += (0.05 * r_ * fine)[sel]
        dirt = sstep(0.06, 0.0, y) * (part == "rtd_stake")
        bc[sel] = (bc * (1 - 0.7 * dirt[:, None]) + C(70, 56, 40) * 0.7 * dirt[:, None])[sel]; rough[sel] += (0.2 * dirt)[sel]; metal[sel] *= (1 - dirt)[sel]
    sel = cls == "finmetal"
    if sel.any():
        g = C(96, 98, 94) * (1 + 0.1 * low[:, None] + 0.08 * mid[:, None])
        bc[sel] = g[sel]; rough[sel] = (0.45 + 0.1 * mid)[sel]; metal[sel] = 0.85
    sel = cls == "rubber"
    if sel.any():
        dust = np.clip(0.25 + 0.3 * low + 0.3 * edge, 0, 1)
        g = C(26, 26, 25) * (1 + 0.08 * mid[:, None]) * (1 - dust[:, None] * 0.4) + C(88, 82, 70) * dust[:, None] * 0.4
        bc[sel] = g[sel]; rough[sel] = (0.86 + 0.06 * mid)[sel]; metal[sel] = 0; hgt[sel] += (0.01 * fine)[sel]
    sel = cls == "red"
    if sel.any():
        dirt = sstep(0.1, 0.8, low * 0.5 + 0.5) * 0.3
        g = C(176, 22, 18) * (1 + 0.06 * mid[:, None] + 0.04 * fine[:, None]) * (1 - dirt[:, None]) + C(96, 70, 52) * dirt[:, None]
        bc[sel] = g[sel]; rough[sel] = 0.9; metal[sel] = 0
        wv = 0.5 + 0.5 * np.sin(Pm[:, 0] * 2 * math.pi / 0.45) * np.sin(Pm[:, 1] * 2 * math.pi / 0.45)
        hgt[sel] += (0.012 * wv)[sel]
    sel = cls == "leather"
    if sel.any():
        wear = sstep(0.3, 0.9, edge + 0.4 * brk)
        g = C(78, 56, 36) * (1 + 0.10 * low[:, None] + 0.08 * mid[:, None] + 0.05 * fine[:, None]) * (1 - 0.25 * wear[:, None]) + C(120, 96, 66) * 0.25 * wear[:, None]
        bc[sel] = g[sel]; rough[sel] = (0.72 + 0.08 * mid)[sel]; metal[sel] = 0; hgt[sel] += (0.02 * fine + 0.01 * mid)[sel]
    sel = cls == "tag"
    if sel.any():
        g = C(206, 198, 172) * (1 + 0.05 * mid[:, None] + 0.04 * fine[:, None]); bc[sel] = g[sel]; rough[sel] = 0.9; metal[sel] = 0
    bake_details(P, N, Pm, part, cls, bc, rough, metal, occ, hgt, edge, cav, low, mid, brk, fine)
    # ---------------- wiring: black braided sleeving, dusty on top, white heat-shrink ID sleeves near each end and waxed
    # lacing ties along the run (positions measured along each cable's own centreline)
    sel = cls == "harness"
    if sel.any():
        pid_ = PID[idx]; sa = np.zeros(n); La = np.ones(n)
        for j in np.unique(pid_[sel]):
            C_ = _tube_centres(parts[j].m.P); sg_ = np.diff(C_, axis=0); Ls = np.r_[0, np.cumsum(np.linalg.norm(sg_, axis=1))]
            w = pid_ == j; Q_ = P[w]; best = np.full(len(Q_), 1e9); sb = np.zeros(len(Q_))
            for i in range(len(sg_)):
                l2 = max(float(sg_[i] @ sg_[i]), 1e-12); t = np.clip(((Q_ - C_[i]) @ sg_[i]) / l2, 0, 1)
                d = np.linalg.norm(Q_ - (C_[i] + t[:, None] * sg_[i]), axis=1); b = d < best
                best[b] = d[b]; sb[b] = Ls[i] + t[b] * math.sqrt(l2)
            sa[w] = sb; La[w] = Ls[-1]
        k1 = Pm @ np.array([0.62, 0.55, 0.56]); k2 = Pm @ np.array([0.55, -0.62, 0.56])
        braid = np.abs(np.sin(k1 * 2 * math.pi / 1.1) * np.sin(k2 * 2 * math.pi / 1.1))
        dust = np.clip(0.15 + 0.35 * np.clip(ny, 0, 1) + 0.15 * low, 0, 0.6)
        g = C(30, 31, 27) * (0.8 + 0.4 * braid[:, None]) * (1 - dust[:, None] * 0.35) + C(96, 92, 70) * 0.35 * dust[:, None]
        rr_ = 0.62 - 0.12 * braid; hh = 0.10 * braid
        ends = np.minimum(sa, La - sa)
        idsl = ((sa > 0.010) & (sa < 0.021) & (La > 0.04)) | ((La > 0.12) & (La - sa > 0.018) & (La - sa < 0.036))
        g = np.where(idsl[:, None], C(196, 192, 172) * (1 + 0.05 * mid[:, None]) * (1 - 0.25 * dust[:, None]), g)
        rr_ = np.where(idsl, 0.5, rr_); hh = np.where(idsl, 0.12 + 0.0 * braid, hh)
        tie = (np.abs(np.mod(sa - 0.06, 0.07) - 0.035) < 0.0018) & (ends > 0.05)
        g = np.where(tie[:, None], C(150, 136, 96) * (1 + 0.1 * fine[:, None]), g); hh = np.where(tie, 0.25, hh)
        bc[sel] = g[sel]; rough[sel] = rr_[sel]; metal[sel] = 0; hgt[sel] += hh[sel]; occ[sel] = (1 - 0.3 * cav)[sel]
    # ---------------- image-space scratches on paint
    from textures import scratch_field, save
    BCi = np.zeros((H, W, 3), np.float32); BCi[idx] = np.clip(bc, 0, 1)
    RO = np.zeros((H, W), np.float32); RO[idx] = rough; MT = np.zeros((H, W), np.float32); MT[idx] = metal
    OC = np.zeros((H, W), np.float32); OC[idx] = occ; HG = np.zeros((H, W), np.float32); HG[idx] = hgt
    pm = np.zeros((H, W), bool); pm[idx] = paint
    scr = np.tile(scratch_field(1024, 260, 77, 4, 26, 1, curved=0.3), (H // 1024, W // 1024)) * pm
    BCi = BCi * (1 - 0.10 * scr[..., None]) + C(104, 104, 96)[None, None, :] * 0.10 * scr[..., None]
    RO -= 0.08 * scr; MT += 0.1 * scr; HG -= 0.01 * scr
    BC = _dilate(BCi, valid); ORM = _dilate(np.dstack([np.clip(OC, 0, 1), np.clip(RO, 0.05, 1), np.clip(MT, 0, 1)]), valid)
    NM = _dilate(_nmap_from_height(HG, valid, ISL, px_mm), valid)
    return [save(out, "T_Ord_BC.jpg", BC, q=88), save(out, "T_Ord_N.jpg", NM, q=86), save(out, "T_Ord_ORM.jpg", ORM, q=84)]


def bake_details(P, N, Pm, part, cls, bc, rough, metal, occ, hgt, edge, cav, low, mid, brk, fine):
    """Per-part details: panel lines, rivets, fasteners, stencils, soot, tube patterns, bands."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    def paint_text(sel, m, col=STENCIL, depth=0.004, worn=True):
        m = m * sel
        if worn: m = m * (0.75 + 0.25 * sstep(0.2, 0.7, brk)) * (1 - sstep(0.75, 0.95, edge * 0.85 + 0.42 * brk))
        bc[:] = bc * (1 - m[:, None]) + col * m[:, None]; hgt[:] += depth * m; rough[:] -= 0.04 * m
    def groove(sel, d, w=0.0006, depth=0.12, dark=0.35):
        g = sstep(w, 0.0, np.abs(d)) * sel
        hgt[:] -= depth * g; bc[:] *= (1 - dark * g)[:, None]; occ[:] -= 0.3 * g
        return g
    def bump(sel, f, h=0.25):
        hgt[:] += h * f * sel; bc[:] *= (1 + 0.04 * f * sel)[:, None]
    wz = fbm(Pm, 1 / 30.0, 3, 83) * 0.5 + 0.5
    def touch_chips(sel, boost):
        """Chips where hands, tools and parts touch: patch noise + per-area boost; flat untouched paint never passes."""
        v = (0.45 * wz + 0.45 * brk + boost) * sel                     # flat, untouched paint (no boost) stays below 0.95
        bare = sstep(1.12, 1.17, v); prim = sstep(0.95, 1.00, v) * (1 - bare); rim = sstep(0.87, 0.93, v) * (1 - prim - bare)
        bc[:] = bc * (1 - 0.22 * rim[:, None]) + C(44, 42, 30) * 0.22 * rim[:, None]
        bc[:] = bc * (1 - 0.85 * prim[:, None]) + PRIMER * 0.85 * prim[:, None]
        bc[:] = bc * (1 - bare[:, None]) + BARE * bare[:, None]
        metal[:] = np.maximum(metal, 0.85 * bare); rough[:] -= 0.3 * bare; hgt[:] -= 0.03 * bare + 0.012 * prim
    def soot(sel, amt):
        a = np.clip(amt, 0, 1) * sel
        bc[:] = bc * (1 - a[:, None]) + SOOT * a[:, None]; rough[:] = rough * (1 - a) + 0.9 * a; metal[:] *= (1 - a)

    # ---------------- turret
    s = part == "tur_drum"
    if s.any():
        phi = np.arctan2(x, z); rxz = np.hypot(x, z); u = phi * DR
        wall = s & (y > -0.214) & (y < -0.050); cham = s & (y <= -0.214) & (rxz > 0.236); bot = s & (rxz <= 0.236) & (ny < -0.5)
        band = s & (y >= -0.050)
        # skin seams, wall/chamfer joint, rivet rows (top and bottom of the wall, beside each seam), chamfer screws
        for a0 in (-62, 62, 118, -118, 180):
            g = (phi - D(a0) + math.pi) % (2 * math.pi) - math.pi
            groove(wall | cham, g * rxz, 0.0009, 0.30, 0.55)
            # brushed-on sealant bead either side of the lap joint: slightly raised, darker, uneven width
            sb_ = sstep(0.0032 + 0.0012 * mid, 0.0012, np.abs(g * rxz)) * (wall | cham) * (1 - sstep(0.0009, 0.0, np.abs(g * rxz)))
            hgt[:] += 0.06 * sb_; bc[:] = bc * (1 - 0.30 * sb_[:, None]) + C(58, 56, 38) * 0.30 * sb_[:, None]; rough[:] -= 0.10 * sb_
            bump(wall, rivets(g * DR - 0.010, row(y, 0.021), 0.0026) * (y < -0.062) * (y > -0.205), 0.6)
        groove(s, y + 0.2145, 0.0009, 0.30, 0.55); groove(s, y + 0.0505, 0.0008, 0.2, 0.45)
        rv = rivets(row(u, 0.024), y + 0.060, 0.0026) + rivets(row(u, 0.024), y + 0.206, 0.0026)
        slotz = np.abs(phi) < D(SLOT_A + 4)
        bump(wall & ~slotz, np.clip(rv, 0, 1), 0.6)
        bump(cham, rivets(row(phi * rxz, 0.03), rxz - 0.252, 0.0026) * ~slotz, 0.6)
        bump(bot, rivets(row(phi * 0.20, 0.026), rxz - 0.200, 0.0026), 0.6)
        # touch wear only: fastener heads, the slot surround (gun servicing), the access-panel edges
        zone = 0.40 * sstep(D(SLOT_A + 8), D(SLOT_A + 2), np.abs(phi)) * (z > 0) * (y < -0.045) + 0.28 * (np.clip(rv, 0, 1) > 0.35)
        touch_chips(s & (wall | cham | bot), zone)
        # bottom inspection plate (8 screws) and drain
        groove(bot, rxz - 0.088, 0.0007, 0.15)
        scr = sum(sstep(0.0045, 0.0035, np.hypot(x - 0.075 * math.sin(D(22.5 + 45 * i)), z - 0.075 * math.cos(D(22.5 + 45 * i)))) for i in range(8)) * bot
        hgt[:] -= 0.05 * scr; bc[:] = bc * (1 - 0.35 * scr[:, None]) + C(120, 120, 112) * 0.35 * scr[:, None]
        drain = sstep(0.004, 0.003, np.hypot(x - 0.03, z + 0.03)) * bot; bc[:] *= (1 - 0.85 * drain)[:, None]; hgt[:] -= 0.2 * drain
        # access panel on the left wall, six quarter-turn fasteners
        pa, py = (D(78), D(112)), (-0.188, -0.078)
        dd = np.maximum(np.maximum(pa[0] - phi, phi - pa[1]) * DR, np.maximum(py[0] - y, y - py[1]))
        groove(wall, dd, 0.0008, 0.18); bump(wall & (dd < -0.002) & (dd > -0.012), np.ones(len(x)), 0.03)
        touch_chips(wall & (np.abs(dd) < 0.007), 0.32)
        for fa in (pa[0] + 0.03, (pa[0] + pa[1]) / 2, pa[1] - 0.03):
            for fy in (py[0] + 0.008, py[1] - 0.008):
                fd = np.hypot((phi - fa) * DR, y - fy); f = sstep(0.0055, 0.0045, fd) * wall
                hgt[:] -= 0.06 * f; bc[:] = bc * (1 - 0.3 * f[:, None]) + C(120, 120, 110) * 0.3 * f[:, None]
                sl = f * sstep(0.0008, 0.0, np.abs(y - fy)); hgt[:] -= 0.12 * sl; bc[:] *= (1 - 0.5 * sl)[:, None]
        # feed port doubler around the duct entry (front-left)
        dp = np.maximum(np.abs(x - 0.218) - 0.050, np.abs(y + 0.070) - 0.032)
        groove(wall & (z > 0), dp, 0.0006, 0.12); bump(wall & (z > 0) & (dp < -0.003), rivets(row(x, 0.016), np.abs(y + 0.070) - 0.026), 0.3)
        # small stencils
        for ang, lines, h in ((-80, ["TURRET, ARMAMENT, 7.62MM", "TEST ITEM XM-T2  SER. 002", GUN_MAKER], 0.0095),
                              (180, ["CAUTION", "TURRET ROTATES - KEEP CLEAR"], 0.010),
                              (-42, ["NO HANDHOLD"], 0.009)):
            a_ = D(ang); yy = -0.105 if ang != -42 else -0.19
            paint_text(s, text_mask(P, N, lines, (DR * math.sin(a_), yy, DR * math.cos(a_)), (math.cos(a_), 0, -math.sin(a_)), (0, -1, 0), h,
                                    (math.sin(a_), 0, math.cos(a_)), 0.6))
        paint_text(band, text_mask(P, N, ["ALIGN", "|"], (0, -0.042, DR + 0.003), (1, 0, 0), (0, -1, 0), 0.004, (0, 0, 1), 0.6))
        # oil weeping from the bearing band and the slot, grime on the underside, gun-gas soot round the slot
        st_ = sstep(0.4, 0.85, fbm(Pm, 1 / 16.0, 3, 61, aniso=(1, 0.08, 1)) * 0.5 + 0.5)
        oil = (wall | cham) & (st_ > 0) ; ow = st_ * sstep(-0.05, -0.12, y) * (0.5 + 0.5 * sstep(0.3, 1.0, np.cos(phi)))
        bc[:] = bc * (1 - 0.30 * ow * oil)[:, None] + C(40, 34, 20) * (0.30 * ow * oil)[:, None]; rough[:] -= 0.25 * ow * oil
        # distinct oil runs: weeping from the bearing band at a few azimuths, from under the azimuth drive and the slot
        # corners; each run widens and thins as it goes down, wet (glossy) core, dust-caught dry edges
        wob = 0.004 * fbm(Pm, 1 / 6.0, 2, 63)
        for a0, y0, ln in ((-97, -0.052, 0.10), (-33, -0.052, 0.07), (47, -0.052, 0.13), (131, -0.052, 0.09), (171, -0.172, 0.06),
                           (-171, -0.170, 0.05), (SLOT_A + 3, -0.215, 0.04), (-SLOT_A - 3, -0.215, 0.05), (-139, -0.112, 0.06)):
            g = ((phi - D(a0) + math.pi) % (2 * math.pi) - math.pi) * rxz + wob
            dn_ = np.clip(y0 - y, 0, None); w_ = 0.0025 + 0.05 * dn_
            run = sstep(w_, w_ * 0.25, np.abs(g)) * sstep(-0.003, 0.004, dn_) * sstep(ln, ln * 0.45, dn_) * (wall | cham)
            run *= 0.65 + 0.35 * sstep(0.2, 0.8, fbm(Pm, 1 / 5.0, 2, 64, aniso=(1, 0.2, 1)) * 0.5 + 0.5)
            core = run * sstep(w_ * 0.6, 0.0, np.abs(g))
            bc[:] = bc * (1 - 0.55 * run[:, None]) + C(34, 28, 14) * 0.55 * run[:, None]
            rough[:] -= 0.35 * core; hgt[:] += 0.01 * core
        # scuffs: chalky horizontal abrasion on the lower wall and chamfer (tools, ammo cans, crew boots on the ground)
        uu = np.c_[phi * DR * 1000, y * 1000, 0 * y]
        scf = sstep(0.60, 0.74, fbm(uu, 1 / 22.0, 3, 65, aniso=(0.12, 1, 1)) * 0.5 + 0.5) * (wall | cham) * sstep(-0.11, -0.17, y)
        scf *= 0.5 + 0.5 * sstep(0.0, 0.6, np.abs(np.sin(uu[:, 1] / 1.3 + 3 * fbm(uu, 1 / 8.0, 1, 66))))
        bc[:] = bc * (1 - 0.40 * scf[:, None]) + C(132, 130, 106) * 0.40 * scf[:, None]; rough[:] += 0.05 * scf; hgt[:] -= 0.01 * scf
        touch_chips((wall | cham) & (scf > 0.5), 0.20)
        gb = bot | cham; bc[:] = bc * (1 - (0.22 * sstep(-0.2, 0.6, low) * gb)[:, None]) + C(46, 40, 30) * (0.22 * sstep(-0.2, 0.6, low) * gb)[:, None]
        soot(s, 0.55 * sstep(D(42), D(18), np.abs(phi)) * sstep(-0.07, -0.20, y) * (0.5 + 0.5 * brk) * (z > 0))
        deck = s & (ny > 0.8) & (y > -0.04)     # top deck (hidden in the airframe recess): plain paint, low texel density
        bc[deck] = (OD * (0.95 + 0.03 * low[:, None]))[deck]; metal[deck] = 0; rough[deck] = 0.8
    s = part == "tur_boot"
    if s.any():
        soot(s, 0.35 * (0.4 + 0.6 * brk) * sstep(-0.10, -0.24, y))
        bc[:] *= (1 - 0.15 * s * sstep(-0.1, 0.5, mid))[:, None]
    s = part == "tur_rail"
    if s.any():
        bump(s & (np.hypot(x, z) > 0.27), rivets(row(y, 0.032), 0 * y) * (np.abs(row(y, 0.032)) < 0.004), 0.0)
        for yy in np.arange(-0.065, -0.25, -0.036):
            bump(s, sstep(0.0042, 0.0032, np.hypot(y - yy, (np.arctan2(np.abs(x), z) - D(SLOT_A)) * DR)), 0.35)
        soot(s, 0.3 * sstep(-0.1, -0.24, y) * brk)
        touch_chips(s, 0.18)
    s = part == "tur_ring"
    if s.any():
        touch_chips(s & (np.hypot(x, z) > 0.296), 0.18)
        groove(s & (ny > 0.8), np.hypot(x, z) - 0.29, 0.0005, 0.05)
        # bolt seats under the flange: paint crushed round each head; the empty hole with a rust ring and a rust run down
        # the flange's outer edge; bright fresh-metal rings under the two replaced bolts
        und = s & (ny < -0.7) & (y > -0.0135)
        for a_ in TUR_BOLTS + [TUR_BOLT_MISSING]:
            db = np.hypot(x - 0.294 * math.sin(D(a_)), z - 0.294 * math.cos(D(a_)))
            if a_ == TUR_BOLT_MISSING:
                hole = und & (db < 0.0032); rr_ = und & (db >= 0.0032) & (db < 0.0085 + 0.0015 * fine)
                rst = sstep(0.0085, 0.004, db) * (0.6 + 0.4 * brk)
                bc[hole] = C(14, 12, 10); hgt[hole] -= 0.5
                bc[:] = np.where(rr_[:, None], bc * (1 - rst[:, None]) + C(110, 56, 26) * rst[:, None], bc); rough[rr_] = 0.9
                # rust bleeding from the empty hole down the flange's outer collar face below it (seen from the side)
                rxz_ = np.hypot(x, z); dphi = ((np.arctan2(x, z) - D(a_) + math.pi) % (2 * math.pi) - math.pi) * rxz_
                col_ = s & (np.abs(rxz_ - 0.288) < 0.0012) & (y < -0.0125)
                wr = 0.0065 - 0.0035 * sstep(-0.014, -0.030, y) + 0.0012 * fine
                run_ = sstep(wr, wr * 0.5, np.abs(dphi)) * col_ * (0.7 + 0.3 * brk)
                bc[:] = bc * (1 - 0.8 * run_[:, None]) + C(104, 52, 24) * 0.8 * run_[:, None]; rough[:] += 0.1 * run_
                ring_ = col_ & (np.abs(dphi) < 0.0085) & (y > -0.0175)
                bc[ring_] = bc[ring_] * 0.4 + C(90, 44, 20) * 0.6
            else:
                cr = und & (db > 0.0060) & (db < 0.0078)
                bc[cr] = bc[cr] * 0.6 + C(40, 38, 30) * 0.4
                if a_ in TUR_BOLTS_L:
                    br = und & (db < 0.0105); bc[br] = C(150, 148, 140); metal[br] = 0.9; rough[br] = 0.35
    s = part == "tur_drive"
    if s.any():
        sc = rivets(np.abs(x) - 0.062, np.abs(y + 0.120) - 0.042, 0.003) * (nz < -0.7)
        bump(s, np.clip(sc, 0, 1), 0.35)
        groove(s & (nz < -0.7), np.maximum(np.abs(x) - 0.068, np.abs(y + 0.120) - 0.048))
        paint_text(s, text_mask(P, N, ["AZIMUTH DRIVE", "28V DC"], (0, -0.120, -0.300), (-1, 0, 0), (0, -1, 0), 0.007, (0, 0, -1), 0.7))
    s = part == "tur_swivel"
    if s.any():
        r_ = np.hypot(y - GY, z - TZ); cap = s & (nx > 0.8)
        for a in range(6):
            bd = np.hypot(y - GY - 0.045 * math.cos(D(60 * a + 30)), z - TZ - 0.045 * math.sin(D(60 * a + 30)))
            bump(cap, sstep(0.0045, 0.0035, bd), 0.35)
        groove(s & (nx < 0.5), x - 0.228, 0.0006, 0.12)
        paint_text(s, text_mask(P, N, ["FEED SWIVEL"], (0.22, GY - 0.061, TZ), (1, 0, 0), (0, 0, -1), 0.0055, (0, -1, 0), 0.5))
    s = part == "tur_duct"
    if s.any():
        bump(s & (np.abs(nz) > 0.7), rivets(np.abs(x - 0.218) - 0.028, row(y, 0.02)), 0.3)
    s = part == "tur_cradle"
    if s.any():
        side = s & (np.abs(nx) > 0.7)
        bump(side, rivets(row(z, 0.022), np.abs(y - GY) - 0.044) * (z > 0.28), 0.32)
        bump(s & (ny > 0.7), rivets(np.abs(x) - 0.052, row(z, 0.022)) * (z > 0.28), 0.32)
        groove(side, z - 0.300, 0.0006, 0.12)
        paint_text(s, text_mask(P, N, ["CRADLE ASSY", "LIFT HERE"], (0.0665, GY + 0.016, 0.330), (0, 0, -1), (0, -1, 0), 0.0045, (1, 0, 0), 0.6))
        soot(s, 0.4 * sstep(0.30, 0.362, z) * (0.5 + 0.5 * brk) + 0.25 * (ny < -0.7) * brk)
        touch_chips(s, 0.12 + 0.25 * sstep(0.31, 0.27, z))
    s = part == "tur_gunbody"
    if s.any():
        flute = s & (z > 0.37) & (z < 0.438) & (np.hypot(x, y - GY) > 0.055)
        groove(flute, row(z, 0.017), 0.0012, 0.08)
        paint_text(s, text_mask(P, N, ["GUN, AUTOMATIC, 7.62MM", "EXP. MODEL KD-6  SER. 0004"],
                                (-0.028, GY + 0.050, 0.405), (0, 0, -1), (-0.48, -0.88, 0), 0.0045, (-0.48, 0.88, 0), 0.6),
                   C(150, 150, 140), -0.04, False)
        soot(s, 0.35 * sstep(0.43, 0.468, z) * brk)
    s = part == "tur_barrel"
    if s.any():
        foul = sstep(0.82, 0.95, z); heat = sstep(0.62, 0.86, z) * (1 - foul)
        bc[:] = np.where(s[:, None], bc * (1 - 0.18 * heat[:, None]) + C(44, 40, 62) * 0.18 * heat[:, None], bc)
        soot(s, 0.8 * foul * (0.6 + 0.4 * brk) + 0.3 * sstep(0.7, 0.95, z) * (ny < -0.2))
        bore = s & (np.hypot(x, y) < 0.0045) & (nz > 0.5); bc[bore] = C(8, 8, 8); rough[bore] = 0.5
        crown = s & (nz > 0.7) & (np.hypot(x, y) >= 0.0045); bc[crown] = C(96, 96, 92); metal[crown] = 0.9; rough[crown] = 0.35
    s = part == "tur_spider"
    if s.any(): soot(s, 0.25 * brk)
    s = np.isin(part, ["tur_clamp", "tur_clamp2"])
    if s.any():
        soot(s & (part == "tur_clamp2"), 0.65 * (0.6 + 0.4 * brk))
        for a in range(6):
            th = D(60 * a); bd = np.hypot(x - 0.045 * math.cos(th), y - GY - 0.045 * math.sin(th))
            bump(s & (np.abs(nz) > 0.7), sstep(0.0035, 0.0025, bd), 0.4)
    s = part == "tur_link"
    if s.any():   # chute segment (local: x = up/depth, y = across, z = along): parkerized steel, pressed stiffening rib on
        # each side wall, rolled lips worn bright, hinge-pin heads, oil sheen weeping from the joints, grime in the overlap
        a_, b_ = LINK_W / 2, LINK_T / 2
        side_ = s & (np.abs(ny) > 0.8) & (np.abs(y) > b_ - 0.0004)
        rib = sstep(0.0045, 0.0015, np.abs(x + 0.004)) * side_ * sstep(0.002, 0.005, z) * sstep(SEG_L - 0.002, SEG_L - 0.006, z)
        bump(s, rib, 0.35); occ[:] -= 0.15 * sstep(0.0012, 0.0, np.abs(np.abs(x + 0.004) - 0.0045)) * side_
        lipz = s & (x > a_ - 0.002)
        lw_ = sstep(0.3, 0.8, brk + 0.3 * fine) * lipz
        bc[:] = bc * (1 - 0.6 * lw_[:, None]) + C(138, 138, 132) * 0.6 * lw_[:, None]; metal[:] = np.maximum(metal, 0.9 * lw_); rough[:] -= 0.2 * lw_
        pinh = s & (np.abs(y) > b_ + 0.0001) & (np.abs(x) < 0.0034)
        pc = sstep(0.0022, 0.0010, np.hypot(x, z - (SEG_L - SEG_P) / 2)) * pinh
        bc[pinh] = C(52, 52, 50); metal[pinh] = 0.8; rough[pinh] = 0.5
        bc[:] = bc * (1 - 0.55 * pc[:, None]) + C(150, 150, 144) * 0.55 * pc[:, None]; hgt[:] += 0.2 * pc
        # overlap zone at the nose (inside the next segment): dark packed grime; oil wept back from the joint, glossy
        nose = s & (z > SEG_P + 0.0006)
        bc[nose] = bc[nose] * 0.55 + C(26, 24, 18) * 0.45; rough[nose] = 0.45
        ow = sstep(0.006, 0.0, z) * (0.5 + 0.5 * sstep(0.2, 0.8, mid * 0.5 + 0.5)) * s * (x < a_ - 0.002)
        ow += 0.35 * sstep(0.55, 0.8, fbm(Pm, 1 / 3.0, 2, 97, aniso=(0.3, 1, 0.3)) * 0.5 + 0.5) * s * (x < 0.02)
        ow = np.clip(ow, 0, 1)
        bc[:] = bc * (1 - 0.35 * ow[:, None]) + C(30, 26, 16) * 0.35 * ow[:, None]; rough[:] -= 0.28 * ow
    s = part == "tur_ammo"
    if s.any():   # belted 7.62 rounds standing across the channel: case heads in the open top, links between, brass below
        cp_ = chute_links(0)[1]; sg_ = np.diff(cp_, axis=0); Ls_ = np.r_[0, np.cumsum(np.linalg.norm(sg_, axis=1))]
        Q_ = P[s]; best = np.full(len(Q_), 1e9); sa_ = np.zeros(len(Q_)); off_ = np.zeros(len(Q_))
        for i in range(len(sg_)):
            l2 = float(sg_[i] @ sg_[i]); t_ = np.clip(((Q_ - cp_[i]) @ sg_[i]) / l2, 0, 1)
            pr = cp_[i] + t_[:, None] * sg_[i]; d_ = np.linalg.norm(Q_ - pr, axis=1); bb = d_ < best
            best[bb] = d_[bb]; sa_[bb] = Ls_[i] + t_[bb] * math.sqrt(l2)
            tn = sg_[i] / math.sqrt(l2); nn = np.cross(tn, (0, 1, 0)); off_[bb] = ((Q_ - pr) @ nn)[bb]
        pitch = 0.0127; ph_ = (np.mod(sa_, pitch) - pitch / 2)
        r_ = np.hypot(ph_, off_)
        top = ny[s] > 0.7
        g = np.tile(C(54, 54, 50), (len(Q_), 1))                                         # links (steel)
        case = r_ < 0.0059; rim = case & (r_ > 0.0050); prim = r_ < 0.0024
        g[case] = C(166, 126, 60); g[rim] = C(120, 90, 44); g[prim] = C(150, 104, 66)
        g[prim & (r_ > 0.0019)] = C(70, 52, 30)
        sidev = ~top
        g[sidev] = np.where((np.abs(ph_[sidev]) < 0.0048)[:, None], C(150, 112, 52), C(54, 54, 50))
        g = g * (1 - 0.25 * np.clip(fbm(Q_ * 1000, 1 / 4.0, 2, 98), 0, 1)[:, None])        # tarnish / oil film
        bc[s] = g; metal[s] = np.where(case | sidev, 0.85, 0.75); rough[s] = 0.42
        hgt[s] = np.where(top, 0.1 * case - 0.05 * (case & ~rim & ~prim), 0.0)
        occ[s] = 0.75                                                                     # down in the channel
    s = part == "tur_motor"
    if s.any():
        rearcap = s & (nz < -0.6); bc[rearcap] *= 0.85
        conn = s & (nz < -0.6) & (np.hypot(x + 0.092, y - GY - 0.022) < 0.012); bc[conn] = C(60, 60, 56); metal[conn] = 0.7; rough[conn] = 0.4
        plate = s & (z > 0.36) & (z < 0.41) & (ny > 0.55)
        bc[plate] = C(160, 156, 132); metal[plate] = 0.85; rough[plate] = 0.35
        paint_text(plate, text_mask(P, N, ["DRIVE MOTOR", "28 V DC  3 HP", "KD-6"], (-0.092, GY + 0.055, 0.385), (0, 0, 1), (1, 0, 0), 0.0042, (0, 1, 0), 0.5),
                   STENCIL, 0.02, False)
    s = part == "tur_feeder"
    if s.any():
        paint_text(s, text_mask(P, N, ["FEEDER-DELINKER"], (0.120, GY + 0.040, 0.40), (0, 0, -1), (0, -1, 0), 0.0055, (1, 0, 0), 0.7),
                   C(150, 150, 140), -0.03, False)
        bump(s & (nx > 0.7), sstep(0.004, 0.003, np.hypot(row(z - 0.35, 0.098), np.abs(y - GY) - 0.047)), 0.35)
    s = part == "tur_eject"
    if s.any(): soot(s, 0.5 * sstep(GY - 0.09, GY - 0.13, y))
    s = part == "tur_collar"
    if s.any(): soot(s, 0.2 * brk)
    def cadmium(sel):
        irid = fbm(Pm, 1 / 9.0, 3, 91)
        cad = C(122, 116, 88) + np.c_[0.06 * irid, 0.03 * irid, -0.07 * irid]
        bc[sel] = (cad * (1 + 0.06 * low[:, None]) * (1 - 0.35 * cav[:, None]))[sel]; rough[sel] = (0.50 + 0.1 * mid)[sel]; metal[sel] = 0.85
        dk = sel & (brk > 0.62); bc[dk] *= 0.72; rough[dk] += 0.15               # handling grime on the plating
    cadmium(np.isin(part, ["tur_plug", "tur_pclamp"]) | np.char.endswith(part.astype(str), "_pig") | np.char.endswith(part.astype(str), "_pclamp"))
    s = part == "tur_wire"
    if s.any(): bc[s] = (C(158, 156, 146) * (1 + 0.08 * mid[:, None]))[s]; rough[s] = 0.35; metal[s] = 0.95
    s = part == "tur_bolt2"
    if s.any():   # replacement bolts: plain black-oxide hex head, bright unpainted washer, red torque stripe across the head
        bc[s] = (C(46, 46, 44) * (1 + 0.08 * mid[:, None]))[s]; metal[s] = 0.8; rough[s] = (0.45 + 0.1 * mid)[s]
        rb = np.hypot(x - 0.294, z)
        wsh = s & (y > -0.0141) & (rb > 0.0060); bc[wsh] = (C(176, 176, 170) * (1 + 0.05 * fine[:, None]))[wsh]; metal[wsh] = 0.95; rough[wsh] = 0.3
        ts = s & (y < -0.0139) & (np.abs(z) < 0.0011) & (x > 0.294); bc[ts] = C(170, 40, 30); metal[ts] = 0; rough[ts] = 0.7
    s = part == "tur_jbox"
    if s.any():   # junction box: lid seam, four captive screws, stencil, oily thumb marks round the lid
        a_ = D(HARN_PHI); nax = np.array((math.sin(a_), 0, math.cos(a_))); au = np.array((-math.cos(a_), 0, math.sin(a_)))
        # repaint: the generic edge-chip pass reads the small box's bevels as all-edge and speckles it
        fd_ = np.clip(0.14 + 0.40 * np.clip(ny, 0, 1) ** 1.2 + 0.10 * low + 0.03 * mid, 0, 1)
        bc[s] = (OD * (0.97 + 0.04 * mid[:, None]) * (1 - fd_[:, None]) + OD_CHALK * fd_[:, None])[s]
        metal[s] = 0; rough[s] = 0.8; hgt[s] = (0.004 * fine)[s]
        lid = s & ((N @ nax) > 0.8); ctr = nax * (np.hypot(0.147, 0.254) + 0.0005) + np.array((0, -0.131, 0))
        lu = (P - ctr) @ au; lv = y + 0.131
        dd = np.maximum(np.abs(lu) - 0.031, np.abs(lv) - 0.021)
        groove(lid, dd, 0.0007, 0.2, 0.5)
        for su_ in (-1, 1):
            for sv_ in (-1, 1):
                fd = np.hypot(lu - su_ * 0.026, lv - sv_ * 0.016); f = sstep(0.0036, 0.0028, fd) * lid
                hgt[:] += 0.1 * f; bc[:] = bc * (1 - 0.5 * f[:, None]) + C(118, 114, 92) * 0.5 * f[:, None]
                sl = f * sstep(0.0006, 0.0, np.abs((lu - su_ * 0.026) * 0.7 + (lv - sv_ * 0.016) * 0.7)); hgt[:] -= 0.1 * sl; bc[:] *= (1 - 0.5 * sl)[:, None]
        paint_text(lid, text_mask(P, N, ["J12", "TURRET PWR"], ctr, tuple(-au), (0, -1, 0), 0.0045, tuple(nax), 0.6))
        touch_chips(s, 0.02 + 0.22 * sstep(0.004, -0.002, np.abs(dd)))
        th_ = s & (np.abs(dd) < 0.006) & (brk > 0.55); bc[th_] *= 0.75; rough[th_] -= 0.15
    s = part == "tur_patch"
    if s.any():   # riveted repair doubler: fresher paint, two rivet rows round the edge, sealant at the edge
        phi = np.arctan2(x, z); u = phi * DR; uc = D(-139.5) * DR; hw = D(10.5) * DR
        bc[s] = (bc * 0.85 + OD * 0.15 * (1.02 + 0.02 * mid[:, None]))[s]
        ru = np.abs(u - uc); rv_ = np.abs(y + 0.154)
        rvt = rivets(row(u - uc, 0.016), rv_ - 0.034, 0.0022) + rivets(ru - hw + 0.006, row(y + 0.154, 0.016), 0.0022)
        bump(s, np.clip(rvt, 0, 1), 0.6)
        ed = np.minimum(hw - ru, 0.042 - rv_); sea = sstep(0.003, 0.0, ed) * s
        bc[:] = bc * (1 - 0.35 * sea[:, None]) + C(56, 54, 36) * 0.35 * sea[:, None]
        touch_chips(s, 0.10 + 0.25 * (np.clip(rvt, 0, 1) > 0.3))

    # ---------------- rocket pods
    for n_ in (19, 7):
        c = POD[n_]; pre = c["pre"]; R_, zA, zF = c["R"], c["z0"], c["z1"]; yc = -R_
        xy = np.array(tube_xy(n_)); loaded = set(LOADED[n_])
        s = part == pre + "_skin"
        if s.any():
            th = np.arctan2(x, -(y - yc)); u = th * R_                       # 0 at the bottom, +-pi*R at the top
            for zr in ((-0.30, 0.25) if n_ == 19 else (-0.05,)):
                groove(s, z - zr, 0.0005, 0.1)
                bump(s, rivets(row(u, 0.022), z - zr - 0.007) + rivets(row(u, 0.022), z - zr + 0.007), 0.28)
            for zr in (zA + 0.028, zF - 0.071):      # fairing retaining bands: countersunk screws
                f = sstep(0.0028, 0.002, np.hypot(row(u, 0.045), z - zr)) * s
                hgt[:] -= 0.05 * f; bc[:] *= (1 - 0.25 * f)[:, None]
                sl = f * sstep(0.0006, 0.0, np.abs(z - zr)); hgt[:] -= 0.1 * sl; bc[:] *= (1 - 0.4 * sl)[:, None]
            groove(s & (np.abs(u) < 0.02), u, 0.0005, 0.08)
            # fairing join lines: the nose and tail fairings lap the centre skin (step joints) with a sealant fillet, and the
            # retaining bands' edges; dirt packs into the joints
            for zj, w_ in ((zA + 0.0545, 0.0010), (zF - 0.094, 0.0010), (zA + 0.0155, 0.0007), (zF - 0.0505, 0.0007)):
                gj = groove(s, z - zj, w_, 0.35, 0.65)
                fil = sstep(0.0035, 0.001, np.abs(z - zj)) * s * (1 - gj)
                bc[:] = bc * (1 - 0.25 * fil[:, None]) + C(50, 46, 32) * 0.25 * fil[:, None]; hgt[:] += 0.03 * fil
            touch_chips(s & ((np.abs(z - zA - 0.0545) < 0.008) | (np.abs(z - zF + 0.094) < 0.008)), 0.22)
            # longitudinal skin seams (upper sides) with rivet rows, and one access cover on the left side, aft
            for sg in (1, -1):
                us = sg * 2.25 * R_
                groove(s & (z > zA + 0.06) & (z < zF - 0.1), u - us, 0.0006, 0.14)
                bump(s & (z > zA + 0.06) & (z < zF - 0.1), rivets(u - us - 0.007, row(z, 0.024)), 0.32)
            ac_u, ac_z = (1.35 * R_ - 0.055, 1.35 * R_ + 0.055), (zA + 0.13, zA + 0.33)
            dd = np.maximum(np.maximum(ac_u[0] - u, u - ac_u[1]), np.maximum(ac_z[0] - z, z - ac_z[1]))
            groove(s, dd, 0.0008, 0.2); bump(s & (dd < -0.002), np.ones(len(x)), 0.02)
            for fu in (ac_u[0] + 0.009, ac_u[1] - 0.009):
                for fz_ in np.linspace(ac_z[0] + 0.01, ac_z[1] - 0.01, 4):
                    f = sstep(0.0035, 0.0026, np.hypot(u - fu, z - fz_)) * s
                    hgt[:] -= 0.06 * f; bc[:] = bc * (1 - 0.3 * f[:, None]) + C(130, 130, 120) * 0.3 * f[:, None]
            paint_text(s, text_mask(P, N, ["ACCESS - IGNITER CONTACTS"], (R_ * math.sin(1.35), yc + R_ * -math.cos(1.35) * -1 * -1, (ac_z[0] + ac_z[1]) / 2),
                                    (0, 0, -1), (0, -1, 0) if False else (-math.cos(1.35), -math.sin(1.35), 0), 0.0048 if n_ == 7 else 0.006,
                                    (math.sin(1.35), -math.cos(1.35), 0), 0.6) * (dd < -0.006))
            bump(s & (z > zA + 0.06) & (z < zF - 0.1), rivets(u - 0.008, row(z, 0.03)) + rivets(u + 0.008, row(z, 0.03)), 0.28)
            top = s & (np.abs(np.abs(th) - math.pi) < 0.35)
            for lz_ in (LUG_Z, -LUG_Z):    # lug doublers
                dd = np.maximum(np.abs(x) - 0.04, np.abs(z - lz_) - 0.055)
                groove(top, dd, 0.0005, 0.1)
                bump(top & (dd < -0.004), rivets(row(x, 0.016), np.abs(z - lz_) - 0.047) + rivets(np.abs(x) - 0.032, row(z - lz_, 0.016)), 0.3)
            # stencils, both sides
            sc = 0.0155 if n_ == 19 else 0.0135
            lines = ["LAUNCHER, AIRCRAFT ROCKET", f"2.75 IN. FFAR - {n_} TUBE", f"TEST ITEM XLR-{n_}-1   SER. 00{7 if n_ == 19 else 12}", POD_MAKER]
            for sx in (1, -1):
                ctr = (sx * (R_ * 0.98), yc + 0.01, 0.05 if n_ == 19 else 0.22)
                paint_text(s, text_mask(P, N, lines, ctr, (0, 0, -sx), (0, -1, 0), sc, (sx, 0, 0), 0.8))
                paint_text(s, text_mask(P, N, ["DANGER - ROCKET BLAST", "KEEP CLEAR OF FRONT AND REAR"], (sx * R_ * 0.98, yc + 0.03, zA + (0.30 if n_ == 19 else 0.43)),
                                        (0, 0, -sx), (0, -1, 0), 0.0116 if n_ == 19 else 0.0085, (sx, 0, 0), 0.8))
                paint_text(s, text_mask(P, N, ["MAX LOAD 19 RKTS" if n_ == 19 else "MAX LOAD 7 RKTS"], (sx * R_ * 0.98, yc - 0.035 if n_ == 7 else yc - 0.075, zF - 0.24),
                                        (0, 0, -sx), (0, -1, 0), sc * 0.8, (sx, 0, 0), 0.8))
            paint_text(top, text_mask(P, N, ["14 IN. SUSP"], (0, 0.0, 0.0), (1, 0, 0), (0, 0, 1), 0.007, (0, 1, 0), 0.8))
            yb = sstep(0.12, 0.0, np.abs(z - (zF - 0.14))) * 0
            # exhaust soot toward the aft end and blast fouling at the front rim, gravity streaks
            soot(s, (0.85 * sstep(zA + 0.22, zA, z) * (0.5 + 0.5 * brk) * (0.6 + 0.4 * sstep(0.0, -0.6, np.cos(th)))
                     + 0.35 * sstep(zF - 0.06, zF, z) * brk + 0.18 * sstep(0.3, 0.9, fbm(Pm, 1 / 12.0, 3, 71, aniso=(1, 1, 0.08)) * 0.5 + 0.5)
                     * sstep(zA + 0.6, zA, z)))
        for nm, zf in ((pre + "_front", zF - 0.03), (pre + "_aft", zA + 0.012)):
            s = part == nm
            if not s.any(): continue
            rr = np.full(len(x), 9.0); idn = np.zeros(len(x), int)
            for i, (tx, ty) in enumerate(xy):
                d_ = np.hypot(x - tx, y - yc - ty); b_ = d_ < rr; rr[b_] = d_[b_]; idn[b_] = i
            ld = np.isin(idn, list(loaded))
            bc[s] = (C(62, 64, 48) * (1 + 0.1 * mid[:, None]))[s]; rough[s] = 0.85; metal[s] = 0
            lip = s & (rr > TRI) & (rr < TRO + 0.0004)
            bc[lip] = (FIBRE * (0.85 + 0.1 * mid[:, None]))[lip]; metal[lip] = 0; rough[lip] = 0.7; hgt[:] += 0.3 * lip
            hole = s & (rr <= TRI)
            if nm.endswith("_front"):
                bc[hole] = C(12, 12, 11); rough[hole] = 0.9; metal[hole] = 0
                nose = hole & ld & (rr < 0.022); bc[nose] = (C(66, 76, 44) * (0.55 + 0.45 * sstep(0.022, 0.0, rr[:, None])))[nose]
                fz = hole & ld & (rr < 0.008); bc[fz] = C(120, 120, 116)
                # launch scorch: a burnt ring round every mouth with radial blast streaks out over the bulkhead
                ang_ = np.arctan2(x - xy[idn, 0], y - yc - xy[idn, 1])
                ray = 0.6 + 0.4 * sstep(0.1, 0.7, fbm(np.c_[np.cos(ang_) * 40 + idn * 7, np.sin(ang_) * 40, rr * 0 + idn], 1.0, 2, 95) * 0.5 + 0.5)
                soot(s & ~hole, (0.80 * sstep(0.014 * ray, 0.0, rr - TRO) + 0.25 * sstep(0.03, 0.0, rr - TRO) * brk) * (0.75 + 0.25 * brk))
                brn = s & ~hole & (rr - TRO < 0.004); bc[brn] = bc[brn] * 0.8 + C(70, 44, 22) * 0.2 * (rr[brn, None] > TRO)
            else:
                bc[hole] = C(16, 15, 14); rough[hole] = 0.9; metal[hole] = 0
                noz = hole & ld & (rr > 0.0195) & (rr < 0.026); bc[noz] = C(70, 68, 62); metal[noz] = 0.6; rough[noz] = 0.5
                fin = hole & ld & (rr > 0.026) & (np.abs(row(np.arctan2(x - xy[idn, 0], y - yc - xy[idn, 1]) - D(45), D(90))) * rr < 0.0012)
                bc[fin] = C(84, 84, 80)
                soot(s & ~hole & ~lip, 0.4 * (0.5 + 0.5 * brk))
                soot(lip, 0.45 + 0.35 * brk * brk)
        s = part == pre + "_tube"
        if s.any():
            r_ = np.hypot(x, y)
            front = s & (nz > 0.7) & (r_ >= TRI - 0.0003); cap = s & (nz > 0.7) & (r_ < TRI - 0.0003)
            inner = s & (nz <= 0.7) & ((nx * x + ny * y) < 0); outer = s & (nz <= 0.7) & ~inner
            # spiral-wound phenolic fibre tubes: resin-brown kraft strips with a helical lap seam (one per 45 mm), strip-to-strip
            # tone steps and fine fibre streaks; scorched and blistered at the mouth, sooted down the bore
            th_ = np.arctan2(x, y); hp = 0.045
            ph = th_ / (2 * math.pi) + z / hp; dz_ = (np.mod(ph + 0.5, 1.0) - 0.5) * hp
            strip = np.floor(ph); sh = np.mod(np.sin(strip * 12.9898 + 3.1) * 43758.5453, 1.0)
            fib = fbm(np.c_[np.cos(th_) * 3, np.sin(th_) * 3, ph * 60], 1.0, 2, 96)
            fcol = FIBRE * (0.90 + 0.12 * sh[:, None] + 0.05 * fib[:, None] + 0.04 * mid[:, None])
            seam_ = sstep(0.0009, 0.0, np.abs(dz_)); lap = sstep(0.0035, 0.0009, np.abs(dz_)) * (dz_ > 0)
            fcol = fcol * (1 - 0.45 * seam_[:, None]) * (1 + 0.06 * lap[:, None])
            vis = front | outer | inner
            bc[vis] = fcol[vis]; metal[vis] = 0; rough[vis] = (0.66 + 0.08 * fib)[vis]; hgt[:] += (0.06 * lap - 0.12 * seam_ + 0.01 * fib) * (outer | inner)
            ring = np.abs(np.sin((r_ - TRI) / (TRO - TRI + 1e-6) * math.pi * 3)); bc[front] *= (0.9 + 0.1 * ring[front, None])
            scorch = (0.55 + 0.35 * brk * brk) * front + 0.75 * sstep(-0.016, 0.0, z) * (0.6 + 0.4 * brk) * outer
            soot(front | outer, scorch)
            bl = (outer | front) & (fine > 0.35) & (brk > 0.5); hgt[:] += 0.08 * bl; bc[bl] = bc[bl] * 0.8 + C(84, 52, 26) * 0.2
            dk = np.exp(np.clip(z, -0.2, 0) / 0.018)
            bc[inner] = ((fcol * 0.7 * dk[:, None] + C(14, 12, 10) * (1 - dk[:, None])) * (1 - 0.35 * sstep(-0.025, 0.0, z)[:, None]))[inner]
            rough[inner] = 0.85
            bc[cap] = C(8, 8, 8); rough[cap] = 0.95; metal[cap] = 0
        s = part == pre + "_nose"
        if s.any():
            fz = s & (z > -0.0095); band = s & (z > -0.034) & (z < -0.026)
            bc[fz] = (C(128, 128, 122) * (1 + 0.06 * mid[:, None]))[fz]; metal[fz] = 0.9; rough[fz] = 0.4
            bc[band] = YELLOW; rough[band] = 0.7
            soot(s, 0.25 * brk)
        s = part == pre + "_lug"
        if s.any():
            irid = fbm(Pm, 1 / 9.0, 3, 91)        # dull cadmium plate with a faint yellow / blue-grey chromate iridescence
            cad = C(112, 108, 84) + np.c_[0.06 * irid, 0.03 * irid, -0.07 * irid]
            bc[s] = (cad * (1 + 0.06 * low[:, None]) * (1 - 0.3 * cav[:, None]))[s]; rough[s] = (0.55 + 0.1 * mid)[s]; metal[s] = 0.85
            wear = s & (y > 0.034) & (brk > 0.55); bc[wear] = C(132, 132, 126); rough[wear] = 0.4
        s = part == pre + "_conn"
        if s.any():   # cadmium body, OD screw cap with knurl, retaining chain lug, red ARM-SAFE dot
            r_ = np.hypot(x, z - CONN_Z); th_ = np.arctan2(x, z - CONN_Z)
            body = s & (y < 0.0135); bc[body] = C(132, 132, 120); metal[body] = 0.85; rough[body] = 0.5
            knurl = s & (y > 0.015) & (y < 0.026) & (np.abs(ny) < 0.5)
            hgt[:] -= 0.15 * knurl * sstep(0.3, 0.9, np.abs(np.sin(th_ * 36))); bc[:] *= (1 - 0.15 * knurl * np.abs(np.sin(th_ * 36)))[:, None]
            capt = s & (ny > 0.8) & (y > 0.025)
            paint_text(capt, text_mask(P, N, ["ARM"], (0, 0.031, CONN_Z), (1, 0, 0), (0, 0, 1), 0.006, (0, 1, 0), 0.6), STENCIL, 0.01, True)
            dot = s & (ny < 0.5) & (y > 0.0) & (y < 0.006) & (r_ > 0.02) & (np.abs(th_ - D(90)) < 0.25); bc[dot] = C(150, 30, 24)

    # ---------------- rocket
    s = part == "rk_body"
    if s.any():
        zt = z + RK_CG; r_ = np.hypot(x, y); th = np.arctan2(x, -y)
        noz = s & (zt < 0.047); mot = s & (zt >= 0.047) & (zt < 1.0); wh = s & (zt >= 1.0) & (zt < 1.236); fz = s & (zt >= 1.236)
        bc[noz] = (C(58, 58, 55) * (1 + 0.1 * mid[:, None]))[noz]; metal[noz] = 0.7; rough[noz] = 0.5
        soot(noz, 0.6 + 0.4 * (nz < -0.3))
        bc[mot] = (C(122, 124, 118) * (1 + 0.04 * mid[:, None] + 0.03 * low[:, None]))[mot]; metal[mot] = 0.0; rough[mot] = 0.5
        rub = mot & (sstep(0.55, 0.85, edge * 0.5 + 0.6 * brk) > 0.5); bc[rub] = C(150, 152, 150); metal[rub] = 0.9; rough[rub] = 0.35
        band = mot & (zt > 0.90) & (zt < 0.93); bc[band] = C(104, 66, 34)
        bc[wh] = (C(76, 82, 52) * (1 + 0.05 * mid[:, None]))[wh]; metal[wh] = 0; rough[wh] = 0.62
        yb = wh & (zt > 1.015) & (zt < 1.04); bc[yb] = YELLOW
        bc[fz] = (C(128, 128, 122) * (1 + 0.06 * mid[:, None]))[fz]; metal[fz] = 0.9; rough[fz] = 0.38
        tip = fz & (zt > 1.284); bc[tip] = C(60, 60, 58)
        groove(s, zt - 1.001, 0.0006, 0.15); groove(s & (zt > 0.04) & (zt < 0.06), zt - 0.049, 0.0006, 0.1)
        for sx in (1, -1):
            paint_text(mot, text_mask(P, N, ["ROCKET MOTOR 2.75 IN.", "LOT HAP-4-62   1/62"], (sx * 0.035, 0.0, 0.55 - RK_CG), (0, 0, -sx), (0, -1, 0), 0.0095,
                                      (sx, 0, 0), 0.5), STENCIL, 0.002, False)
            paint_text(wh, text_mask(P, N, ["HE"], (sx * 0.034, 0.0, 1.075 - RK_CG), (0, 0, -sx), (0, -1, 0), 0.009, (sx, 0, 0), 0.4), STENCIL, 0.002, False)
        soot(mot, 0.4 * sstep(0.10, 0.05, zt) * (0.5 + 0.5 * brk))
    s = part == "rk_fin"
    if s.any(): soot(s, 0.45 * sstep(0.06, 0.0, np.hypot(x, z + RK_CG)) * (0.6 + 0.4 * brk))

    # ---------------- ground-handling wheels
    s = part == "ghw_block"
    if s.any():
        sides = s & (np.abs(nz) > 0.7) & False
        plate = s & (nx > 0.8) & (np.abs(z) < 0.034) & (y > 0.05) & (y < 0.085)
        bc[plate] = C(156, 154, 140); metal[plate] = 0.85; rough[plate] = 0.35
        bump(plate, rivets(np.abs(z) - 0.03, np.abs(y - 0.0675) - 0.013, 0.0016), 0.3)
        paint_text(plate, text_mask(P, N, ["WHEEL, GND HANDLING", WHEEL_MAKER, "P/N 62-7741  CAP 1500 LB"], (0.032, 0.0675, 0.0), (0, 0, -1), (0, -1, 0), 0.0042,
                                    (1, 0, 0), 0.6), STENCIL, 0.02, False)
        paint_text(s & (nx < -0.8), text_mask(P, N, ["JACK"], (-0.032, 0.09, 0.0), (0, 0, 1), (0, -1, 0), 0.012, (-1, 0, 0), 0.6))
    s = part == "ghw_hub"
    if s.any():
        r_ = np.hypot(y, z); face = s & (np.abs(nx) > 0.8)
        for a in range(5):
            bd = np.hypot(y - 0.070 * math.cos(D(72 * a)), z - 0.070 * math.sin(D(72 * a)))
            f = sstep(0.0065, 0.0055, bd) * face; bump(face, f, 0.5); bc[:] = bc * (1 - 0.3 * f[:, None]) + C(130, 128, 118) * 0.3 * f[:, None]
        cap_ = face & (r_ < 0.026); bc[cap_] = (C(120, 118, 108) * (1 + 0.1 * mid[:, None]))[cap_]; metal[cap_] = 0.8; rough[cap_] = 0.4
        grease = face & (r_ < 0.006); bc[grease] = C(150, 120, 40)
    s = part == "ghw_tyre"
    if s.any():
        r_ = np.hypot(y, z)
        tread = s & (r_ > 0.174)
        g = sum(sstep(0.0018, 0.0008, np.abs(x - gx)) for gx in (-0.017, 0.0, 0.017)) * tread
        hgt[:] -= 0.8 * g; bc[:] *= (1 - 0.5 * g)[:, None]; occ[:] -= 0.3 * g
        side = s & (np.abs(nx) > 0.6) & (r_ > 0.135) & (r_ < 0.163)
        ang = np.arctan2(y, z)
        # raised sidewall lettering (wrapped around the wheel)
        from PIL import Image
        img = _text_img(["TRI-STATE   5.00-5   4 PLY   AIRCRAFT"], 48, 3, FONT)
        u = (ang / (2 * math.pi)) % 1.0; v = 1 - (r_ - 0.137) / 0.023
        tm = _sample(img, (u * 2) % 1.0, v) * side
        hgt[:] += 0.12 * tm; bc[:] *= (1 + 0.25 * tm)[:, None]
    s = part == "ghw_handle"
    if s.any():
        dl = z
        w = sstep(0.5, 0.75, dl) * (0.5 + 0.5 * brk) * s
        bc[:] = bc * (1 - 0.6 * w[:, None]) + C(120, 118, 110) * 0.6 * w[:, None]; metal[:] += 0.6 * w; rough[:] -= 0.3 * w
    s = part == "ghw_grip"
    if s.any():
        dl = z
        rib = s & (sstep(0.3, 0.7, np.sin(dl * 2 * math.pi / 0.008) * 0.5 + 0.5) > 0.5); hgt[:] += 0.15 * rib
    s = part == "ghw_cheek"
    if s.any(): paint_text(s & (np.abs(nx) > 0.8), text_mask(P, N, ["UP"], (0.044, AY + 0.04, -0.05), (0, 0.64, -0.77), (0, -0.77, -0.64), 0.009, (1, 0, 0), 0.6))
    s = part == "ghw_saddle"
    if s.any(): soot(s, 0.25 * cav)

    # ---------------- streamers + tag
    for pn, L_, th_ in (("rtd_streamer", 0.60, 0.030), ("ic_streamer", 0.5, 0.022)):
        s = part == pn
        if not s.any(): continue
        for yy in (-0.5 * L_,):
            for sgn in (1, -1):
                m = text_mask(P, N, ["REMOVE BEFORE FLIGHT"], (0, yy, 0), (0, -1, 0), (-sgn, 0, 0), th_, (0, 0, sgn), 0.5, FONT, 3)
                paint_text(s, m, C(226, 222, 210), 0.004, False)
        fray = s & (y < -L_ + 0.012); bc[fray] *= 0.8


def bake_canvas(out, n=512, T_=0.25):
    """Tileable cotton duck canvas (plain weave ~1 mm yarns at a 0.25 m tile), OD, with soil and fading."""
    from textures import noise, save, normal_map
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    per = 2.05                                    # px per yarn (~1 mm)
    pw = (xx / per) % 1.0; pf = (yy / per) % 1.0
    over = ((np.floor(xx / per) + np.floor(yy / per)) % 2) < 1
    h = np.where(over, np.sin(np.pi * pw) ** 0.6, np.sin(np.pi * pf) ** 0.6)
    slub = noise(n, n, 1.0, sx=1, sy=12, seed=81) * 0.5 + noise(n, n, 1.0, sx=12, sy=1, seed=82) * 0.5
    h = h + 0.12 * slub + 0.06 * noise(n, n, 0.3, seed=83)
    soil = noise(n, n, 1.5, seed=84); fadev = noise(n, n, 2.0, seed=85)
    base = np.array((92, 90, 60)) / 255
    col = base * (0.84 + 0.18 * h[..., None]) * (1 + 0.035 * soil[..., None]) * (1 + 0.03 * slub[..., None])
    col = col * (1 - 0.05 * np.clip(fadev, 0, None)[..., None]) + np.array((128, 124, 100)) / 255 * 0.05 * np.clip(fadev, 0, None)[..., None]
    return [save(out, "T_Ord_Canvas_BC.jpg", col, q=86), save(out, "T_Ord_Canvas_N.jpg", normal_map(h, 2.0), q=86)]

def _raster_uv(parts, W, H):
    """Rasterise [(mesh with UV 0..1, attr (n,k) or None, part id)] into texel maps of position, normal, attrs, part id."""
    na = max((a.shape[1] for _, a, _ in parts if a is not None), default=1)
    FP = np.zeros((H, W, 3), np.float32); FN = np.zeros((H, W, 3), np.float32); FA = np.zeros((H, W, na), np.float32)
    PID = np.full((H, W), -1, np.int32); Q = np.full((H, W), -9.0, np.float32)
    for m, A, pid in parts:
        UV = m.UV * (W, H); AA = A if A is not None else np.zeros((len(m.P), na))
        for tri in m.I:
            uv = UV[tri]
            x0 = max(int(math.floor(uv[:, 0].min() - 1)), 0); x1 = min(int(math.ceil(uv[:, 0].max() + 1)), W)
            y0 = max(int(math.floor(uv[:, 1].min() - 1)), 0); y1 = min(int(math.ceil(uv[:, 1].max() + 1)), H)
            if x1 <= x0 or y1 <= y0: continue
            v0 = uv[1] - uv[0]; v1 = uv[2] - uv[0]; den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-9: continue
            X, Y = np.meshgrid(np.arange(x0, x1) + 0.5 - uv[0, 0], np.arange(y0, y1) + 0.5 - uv[0, 1])
            b1 = (X * v1[1] - v1[0] * Y) / den; b2 = (v0[0] * Y - X * v0[1]) / den; b0 = 1 - b1 - b2
            g0 = np.linalg.norm(v1 - v0) / abs(den); g1 = np.linalg.norm(v1) / abs(den); g2 = np.linalg.norm(v0) / abs(den)
            qd = np.minimum(np.minimum(b0 / g0, b1 / g1), b2 / g2)
            sub = Q[y0:y1, x0:x1]; win = (qd > -0.75) & (qd > sub)
            if not win.any(): continue
            bb = np.clip(np.dstack([b0, b1, b2]), 0, 1); bb /= bb.sum(2, keepdims=True)
            FP[y0:y1, x0:x1][win] = (bb @ m.P[tri])[win]; FN[y0:y1, x0:x1][win] = (bb @ m.N[tri])[win]
            FA[y0:y1, x0:x1][win] = (bb @ AA[tri])[win]; PID[y0:y1, x0:x1][win] = pid; sub[win] = qd[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    return FP, FN, FA, PID

def bake_cover(out):
    """Intake-cover canvas: duck weave, sun fade on the upper face, dirt at the hem, grease smudges, stitched seams, the
    sewn patch with a crisp stencil. No cloudy mottle: the only low-frequency change is the directional sun fade."""
    from textures import save, normal_map
    W, H = COV_TEX; parts = []; kinds = {}
    for side in (1, -1):
        cps, inf = ic_cover_parts(0, side)
        for m, kind in cps:
            pid = len(kinds); kinds[pid] = (side, kind)
            parts.append((m, np.c_[inf["attr"], np.full(len(inf["attr"]), side)] if kind == "shell" else None, pid))
    FP, FN, FA, PID = _raster_uv(parts, W, H)
    valid = PID >= 0
    kind = np.full((H, W), "", object)
    for pid, (sd, kd) in kinds.items(): kind[PID == pid] = kd
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # weave: 2 px yarns (heavy duck at ~1.8 mm), warp/weft over-under, slubs
    per = 2.0; pw = (xx / per) % 1.0; pf = (yy / per) % 1.0
    over = ((np.floor(xx / per) + np.floor(yy / per)) % 2) < 1
    wv = np.where(over, np.sin(np.pi * pw) ** 0.7, np.sin(np.pi * pf) ** 0.7)
    Pm = FP.reshape(-1, 3).astype(np.float64) * 1000.0
    fine = fbm(Pm, 1 / 1.5, 2, 201).reshape(H, W); slub = fbm(Pm * [1, 1, 0.25], 1 / 6.0, 1, 202).reshape(H, W)
    ny = FN[..., 1]; fz, fy, dp, kd, sd = (FA[..., i] for i in range(5))
    shell = kind == "shell"; outer = shell & (kd != 1); inner = shell & (kd == 1); patch = kind == "patch"
    base = np.array((92, 90, 60)) / 255.0
    col = np.tile(base, (H, W, 1)) * (0.90 + 0.10 * wv[..., None]) * (1 + 0.03 * slub[..., None] + 0.02 * fine[..., None])
    hgt = 0.6 * wv + 0.15 * slub
    rough = np.full((H, W), 0.92); occ = np.ones((H, W))
    # sun fade: upper-facing cloth and the top of the face bleach toward a chalky khaki
    fade = np.clip(0.10 + 0.34 * np.clip(ny, 0, 1) + 0.10 * np.clip(fy / 0.25, -1, 1), 0, 0.6) * outer
    col = col * (1 - fade[..., None]) + np.array((138, 132, 104)) / 255.0 * fade[..., None]
    # inner face: unfaded, darker
    col[inner] *= 0.78
    # fold seam at the shoulder (canvas boxed over the lip): crease + two stitch rows; hem stitch row; dashes along the run
    u_sh = 0.0205; u_hem = 0.0395
    tpar = (fz * np.sign(fy + 1e-6) * 0.7 + fy * 1.3)          # monotonic-enough running coordinate along each edge
    run = np.where(np.abs(fy) > np.abs(fz) * 0.66, fz, fy) * COV_PPM
    dash = (np.mod(run / 6.5, 1.0) < 0.55)
    def stitch(center, w_px=1.2):
        dpx = np.abs(dp - center) * COV_PPM
        return np.clip(1.2 - dpx / w_px, 0, 1) * dash * outer
    st = np.maximum.reduce([stitch(u_sh - 0.004), stitch(u_sh + 0.004), stitch(u_hem)])
    crease = np.clip(1.5 - np.abs(dp - u_sh) * COV_PPM / 1.5, 0, 1) * outer
    hgt -= 1.2 * crease; occ -= 0.25 * crease; col *= (1 - 0.18 * crease[..., None])
    thread = np.array((132, 128, 96)) / 255.0
    col = col * (1 - 0.85 * st[..., None]) + thread * 0.85 * st[..., None]; hgt += 0.8 * st
    # dirt at the hem (heavier low down), a little caught in the weave above it
    dirt = sstep(0.030, 0.050, dp) * (0.30 + 0.40 * sstep(0.05, -0.25, fy)) * (0.75 + 0.25 * wv) * shell
    dirt += sstep(0.032, 0.0, dp - 0.012) * 0.0
    col = col * (1 - 0.55 * dirt[..., None]) + np.array((92, 78, 58)) / 255.0 * 0.55 * dirt[..., None]; rough = rough + 0.03 * dirt
    # grease smudges: two smeared hand marks (top forward corner, low aft), streaked along the hand stroke
    for (cz, cy, rz, ry, a) in ((0.25, 0.14, 0.050, 0.016, 0.38), (-0.26, -0.20, 0.075, 0.014, 0.32)):
        e = np.hypot((fz - cz) / rz, (fy - cy) / ry) + 0.35 * fbm(Pm, 1 / 9.0, 2, 210 + int(cz * 100)).reshape(H, W)
        g = sstep(1.0, 0.55, e) * a * outer * (0.8 + 0.2 * wv)
        col = col * (1 - g[..., None]) + np.array((40, 36, 26)) / 255.0 * g[..., None]; rough -= 0.35 * g
    # patch: slightly newer, darker canvas; double stitched border; stencil
    if patch.any():
        pu = (xx - np.where(xx >= 1024, 1024, 0) - 20) / COV_PATCH_PPM; pv = (yy - 730) / COV_PATCH_PPM     # m from the island corner
        pc = np.array((84, 84, 58)) / 255.0 * (0.90 + 0.10 * wv[..., None])
        col[patch] = pc[patch]
        ed = np.minimum(np.minimum(pu, PATCH_W - pu), np.minimum(pv, PATCH_H - pv))
        pdash = np.mod(np.where(np.minimum(pu, PATCH_W - pu) < np.minimum(pv, PATCH_H - pv), pv, pu) / 0.0035, 1.0) < 0.55
        pst = (np.clip(1.2 - np.abs(ed - 0.004) * COV_PATCH_PPM / 1.6, 0, 1) + np.clip(1.2 - np.abs(ed - 0.008) * COV_PATCH_PPM / 1.6, 0, 1)) * pdash * patch
        col = col * (1 - 0.85 * np.clip(pst, 0, 1)[..., None]) + thread * 0.85 * np.clip(pst, 0, 1)[..., None]; hgt += 0.8 * pst
        for ou, tag in ((0, "L.H."), (1024, "R.H.")):
            img = _text_img(["COVER, ENGINE INLET", "REMOVE BEFORE FLIGHT", "TEST ARTICLE - " + tag], 64, 3, FONT)
            bw, bh = int((PATCH_W - 0.028) * COV_PATCH_PPM), int((PATCH_H - 0.026) * COV_PATCH_PPM)
            sc = min(bw / img.shape[1], bh / img.shape[0])
            from PIL import Image
            ti = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((int(img.shape[1] * sc), int(img.shape[0] * sc)), Image.LANCZOS), np.float32) / 255
            x0 = ou + 20 + int((PATCH_W * COV_PATCH_PPM - ti.shape[1]) / 2); y0 = 730 + int((PATCH_H * COV_PATCH_PPM - ti.shape[0]) / 2)
            msk = np.zeros((H, W)); msk[y0:y0 + ti.shape[0], x0:x0 + ti.shape[1]] = ti
            msk *= patch * (0.82 + 0.18 * np.clip(wv, 0, 1)) * (1 - 0.25 * sstep(0.4, 0.9, fbm(Pm, 1 / 2.0, 2, 220).reshape(H, W)))
            col = col * (1 - msk[..., None]) + np.array((22, 22, 20)) / 255.0 * msk[..., None]; rough -= 0.05 * msk
    # hardware swatches: black braided bungee, olive-drab painted steel toggle
    cord = kind == "cord"; tog = kind == "toggle"
    col[cord] = (np.array((26, 26, 24)) / 255.0 * (0.85 + 0.3 * wv[..., None]))[cord]; rough[cord] = 0.75
    col[tog] = np.array((70, 72, 52)) / 255.0; rough[tog] = 0.6
    # dark cord seen in the hem channel on the outer hem (lower LODs have no cord geometry)
    chan = outer & (kd == 2) & (dp > 0.048)
    col[chan] = col[chan] * 0.70 + np.array((30, 30, 26)) / 255.0 * 0.30
    BC = _dilate(np.clip(col, 0, 1).astype(np.float32), valid, 8)
    ORM = _dilate(np.dstack([np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.zeros((H, W))]).astype(np.float32), valid, 8)
    NM = normal_map(np.where(valid, hgt, 0.3), 0.9)
    return [save(out, "T_Ord_Cover_BC.jpg", BC, q=90), save(out, "T_Ord_Cover_N.jpg", NM, q=88), save(out, "T_Ord_Cover_ORM.jpg", ORM, q=86)]

def make_textures(out):
    return bake_atlas(out) + bake_canvas(out) + bake_cover(out)


def _desc():
    c19, c7 = POD[19], POD[7]
    return {
    "Turret_Proto_Minigun":
        "Prototype chin turret, 1962 test article: compact enclosed olive-drab drum (0.56 m dia, 0.30 m deep) under a bolted "
        "0.60 m mounting flange (irregular hand-fitted bolt pattern: seam pairs, a tight lock-wired run over the access panel, two replaced long bolts on bright washers, one empty hole with a rust run), closed top deck, bearing band, chamfered shallow-domed underside, skin seams, rivet "
        "rows, access panel, inspection plate, azimuth drive housing on the rear. The 7.62 mm six-barrel rotary gun sits close "
        "against the drum front: its OD cradle runs through a vertical elevation slot closed by a pleated rubber dust boot between "
        "two guide rails; parkerized receiver with feeder-delinker (left), drive motor and gear case (right), side ejection spout, "
        "rotor, six 0.49 m barrels with a thin mid clamp and a slim front clamp, all six muzzles visible. Ammunition arrives "
        "through a lobster-tail feed chute of flat-sided, open-topped parkerized steel channel segments (0.105 x 0.048 m, rolled lips, hinge-pin heads, belted rounds showing in the open top) from a feed swivel on the trunnion axis at "
        "the drum's front-left (duct up into the drum side port) round to the feeder. Frame: origin = centre of the top face of "
        "the mounting ring (= SOCKET_Turret, identity rotation), hangs in -Y, gun along +Z at rest; 0.63 x 0.30 x 1.27 m. "
        f"Nodes (nested: Turret_Yaw > Turret_Pitch > Barrels; pivots listed in asset space): Turret_Yaw (0,0,0) about Y, +-110 deg; "
        f"Turret_Pitch (0,{GY},{TZ}) about X, +20 deg up to -50 deg down (glTF: up = negative rotation about +X); Barrels "
        f"(0,{GY},{BZ}), spin about +Z. Checked clear of the drum over the whole pitch range at any yaw (the cradle stays inside "
        "the slot); the chute's swivel lies on the trunnion axis so it stays connected at any elevation. Sockets: Muzzle "
        f"(0,{GY},{MUZZLE_Z}) +Z out of the cluster and Ejection at the spout (+Z = ejection direction, right/down), on "
        "Turret_Pitch. Gun-gas soot round the slot and muzzles, oil weeping, chipped paint. Invented maker (Kellor-Drake Armament Div.).",
    "RocketPod_19":
        f"19-tube 2.75 in folding-fin rocket launcher, test item: {2 * c19['R']:.2f} m dia x {c19['z1'] - c19['z0']:.2f} m olive-drab skin over an "
        "aluminium tube cluster (3 in tube pitch), raised reinforcing lip rings and fairing-retaining bands at both ends, open tube "
        "mouths in a dark front bulkhead with 13 rocket noses visible (OD warheads, yellow band, fuzes), aft tube ends with nozzles and "
        "blast soot, two cad-plated suspension lugs 14 in (0.356 m) apart on riveted doublers, two flat sway-brace pads fore and aft of "
        "the lugs, umbilical (firing-circuit) receptacle with screw cap between the lugs, longitudinal skin seams with rivet rows, an "
        "access cover, stencils. Frame: origin = "
        f"midpoint between the lugs on top of the skin (lug eyes rise to +0.04), axis at y = {-c19['R']:.3f}, +Z forward; attaches to "
        "SOCKET_HP_* with identity rotation. Sockets Tube_00..18 at each tube mouth (+Z = launch direction). Invented maker (Halverson Aero Products).",
    "RocketPod_7":
        f"7-tube 2.75 in rocket launcher, same family and details as RocketPod_19: {2 * c7['R']:.2f} m dia x {c7['z1'] - c7['z0']:.2f} m, "
        f"5 rocket noses visible, 14 in lugs. Origin = lug midpoint on top of the skin, axis at y = {-c7['R']:.3f}, +Z forward; attaches to SOCKET_HP_* with "
        "identity rotation. Sockets Tube_00..06.",
    "Rocket_275":
        "2.75 in folding-fin aircraft rocket as fired: 70 mm grey motor tube with brown band and stencils, OD high-explosive warhead "
        "with yellow band and point fuze, nozzle housing with four stamped fins deployed. 1.30 m long, fin span 0.21 m. Origin at the "
        f"centre of mass ({RK_CG:.3f} m ahead of the nozzle exit), +Z forward. Nodes Fin_0..3 (at 45/135/225/315 deg), each pivot on its hinge; "
        f"rotate Fin_k by +{FIN_FOLD_DEG:.0f} deg about its tangential axis (-sin a, cos a, 0) to fold it aft inside the motor diameter "
        "(the in-tube state; pods show only noses). Socket Exhaust at the nozzle, +Z pointing aft (trail / flame VFX). No AO.",
    "GroundHandlingWheels_Proto":
        "Ground-handling wheel assembly for one skid: saddle clamp over the top of the 0.089 m skid tube with a quick-release pin "
        "and pull ring, jack block, cross axle with two 0.36 m tyred wheels straddling the skid (as on the museum Cobra), OD hubs "
        "with 5 bolts, ribbed tread; jack cam fork with a lever socket (sleeve, collar, cross pin) that takes the 0.95 m jack handle "
        f"with rubber grip. Origin = skid-tube centreline at the jack fitting (SOCKET_GHW_L / _R, identity rotation; symmetric, so one "
        f"asset serves both sides). Tyres touch the ground with the skid resting (y = -0.0445); jacking raises the airframe in-game. "
        f"Node Lever, pivot (0,{AY:.4f},0) on the axle axis: modelled raised ({LEV_UP:.0f} deg up, aft); lowered = rotate -{LEV_UP:.0f} deg "
        "about +X (handle horizontal, aft).",
    "RotorTieDown_Proto":
        "Main-rotor blade tie-down, fitted to the Prototype_Gunship's default rotor pose (MainRotor and MainRotor_Teeter "
        "unrotated: one blade parked along the tail boom, tip at z = -6.705, leading edge to starboard). 1.0 m OD canvas sleeve "
        "lofted on offsets of the real blade sections (8 mm loose body, 3.5 mm at the cinch, flared open end), closed past the tip "
        "under a reinforced leather tip cap, stitched trailing-edge seam welt, webbing cinch with cam buckle at the open end "
        "(lined, so it reads hollow). Tether: a D-ring under the leading-edge corner of the cap, flat 38 mm web (slight twist, "
        "~0.2 m sag) through a cam buckle with loose tail to a steel ground stake with forged ring on the starboard side of the "
        f"boom at ({STAKE[0]:.2f}, 0, {STAKE[2]:.2f}): clear of the boom, fin, stabiliser, skids and the port tail rotor. "
        "0.6 m red REMOVE BEFORE FLIGHT streamer from the closed end. Authored in Prototype_Gunship space (give it the "
        "airframe's transform); rotate about the mast (Y) with the blade if it is parked elsewhere.",
    "IntakeCovers_Proto":
        "Engine-intake covers, both sides, fitted to the Prototype_Gunship intakes (0.72 x 0.48 m rounded-rectangle lip frames "
        f"centred at z = {IC_ZC}, y = {IC_YC} on the cowl sides): stiff 10 mm proofed-canvas boots built on the airframe's own "
        "skin and lip (ray-cast along the cowl normal): taut face ~18 mm off the skin, shoulder over the 35 mm lip with 1.5 mm "
        "clearance, short wrap-around skirt turned in behind the lip to a bungee hem (visible cord channel, cord ends knotted "
        "through an OD spring-lock toggle at the aft lower corner). Stitched shoulder and hem seams, sewn-on reinforcement "
        "0.34 x 0.12 m sewn reinforcement patch carrying a sharp stencil (COVER, ENGINE INLET / REMOVE BEFORE FLIGHT / TEST ARTICLE - L.H. or R.H.) on its own 2048 x 1024 "
        "texture, canvas weave, sun fade on the upper face, hem dirt and grease smudges, red REMOVE BEFORE FLIGHT streamer. "
        "Authored in "
        "Prototype_Gunship space (same transform as the airframe). Nodes IntakeCover_L / _R, pivots at the intake centres on "
        "the skin: hide or animate them off to remove the covers.",
    }
DESC = _desc()

REG = {
    "Turret_Proto_Minigun": (turret, "Vehicles", 4, "attach to Prototype_Gunship SOCKET_Turret (identity rotation)", DESC["Turret_Proto_Minigun"]),
    "RocketPod_19": (pod19, "Vehicles", 4, "attach to Prototype_Gunship SOCKET_HP_LO/LI/RI/RO (identity rotation)", DESC["RocketPod_19"]),
    "RocketPod_7": (pod7, "Vehicles", 4, "attach to Prototype_Gunship SOCKET_HP_LO/LI/RI/RO (identity rotation)", DESC["RocketPod_7"]),
    "Rocket_275": (rocket, "Props", 3, "spawned projectile (launch from a pod SOCKET_Tube_NN)", DESC["Rocket_275"]),
    "GroundHandlingWheels_Proto": (ghw, "Vehicles", 3, "attach to Prototype_Gunship SOCKET_GHW_L and SOCKET_GHW_R (identity rotation)", DESC["GroundHandlingWheels_Proto"]),
    "RotorTieDown_Proto": (rtd, "Vehicles", 3, "Prototype_Gunship space (same transform as the airframe)", DESC["RotorTieDown_Proto"]),
    "IntakeCovers_Proto": (ic, "Vehicles", 2, "Prototype_Gunship space (same transform as the airframe)", DESC["IntakeCovers_Proto"]),
}

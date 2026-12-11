"""F-4B Phantom II stores and engine FX, late 1962 US Navy (owner: stores / FX worker).

Visual game models only: what shows from outside, at real proportions. No internals, no technical data, no maker names.

Frame (PHANTOM_BRIEF): metres, +Y up, +Z forward (the aircraft's nose), aircraft LEFT (port) = +X.
  Pylon_F4_Inboard / _Outboard / _Centerline  origin = top centre of the attach face (fore-aft middle of the footprint);
        the pylon hangs in -Y. SOCKET_Store = bottom face of the ejector rack at the lug midpoint (lugs 30 in apart).
        The inboard pylon carries two LAU-7 rails on shoulder standoffs (nodes Rail_L / Rail_R) with SOCKET_Rail_L/_R.
  Tank_F4_370 / Tank_F4_600  origin = top centreline of the skin at the midpoint between the two lugs (0.762 m apart).
  AIM9B_Sidewinder  origin = the forward hanger on the top centreline, at the rail's slot face (12 mm above the skin).
  AIM7D_Sparrow     origin = midpoint between the two hooks (0.762 m apart) on their shoulder face, 25 mm above the skin.
  F4B_Burner_Plume / F4B_Dry_Exhaust  origin = closed-nozzle exit centre (= SOCKET_Exhaust_L/_R, whose +Z points aft); the
        effect extends along +Z. The burner is built for the open 0.86 m nozzle and starts at the open lip (BURN_DZ aft),
        the dry exhaust for the closed 0.62 m nozzle.

Texturing: one shared 2048 atlas set (T_F4S_BC/N/ORM, material M_F4S_Atlas) with unique UVs: every part is projected
into its own islands and make_textures() shades every texel from its 3D position, normal and curvature (gloss insignia
white and light gull grey paint, cadmium-plated lugs, panel lines, rivets, weld seams, stencils, deck grime). The missile
colour bands are separate materials (M_F4S_Band*) with KHR_materials_variants Live / Practice / Inert. The FX use small
RGBA gradient textures (T_F4S_FX_*.png) on unlit, alpha-blended, double-sided cards meant to be drawn additively.
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, chaikin

ATLAS = (2048, 2048)
NOATLAS = ("fx", "fxdisc")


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
    """Extrude a simple polygon (u, v) along +w with an edge profile [(offset_out, w)]."""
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

def layout():
    if "layout" in _CACHE: return _CACHE["layout"]
    items = [it for it in all_parts(0) if it.cls not in NOATLAS]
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





# =================================================================== texture baking helpers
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



# =================================================================== shared geometry
LUG = 0.381                              # 30 in suspension: lugs / hooks at z = +-15 in

def skin(rings, inner, closed=True):
    """Smooth skin through rings (nr, k, 3). closed: each ring wraps; else open strips. inner: (nr, 3) interior points
    used to orient the normals outward."""
    R = np.asarray(rings, float); nr, k, _ = R.shape
    P = R.reshape(-1, 3); I = []
    for j in range(nr - 1):
        for i in range(k if closed else k - 1):
            i2 = (i + 1) % k
            a, b, c, d = j * k + i, j * k + i2, (j + 1) * k + i, (j + 1) * k + i2
            I += [(a, b, d), (a, d, c)]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
    weld_normals(m)
    cen = np.repeat(np.asarray(inner, float), k, axis=0)
    if np.einsum("ij,ij->", m.N, P - cen) < 0: m = m.flip()
    return m

def fan(ring, normal):
    ring = np.asarray(ring, float); c = ring.mean(0); cp = np.vstack([c, ring]); k = len(ring)
    return fix_winding(Mesh(cp, np.tile(normal, (len(cp), 1)), np.zeros((len(cp), 2)),
                            [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], "M"))

def rrect_ring(hw, hh, r, n, cy=0.0):
    """Closed CCW rounded rectangle (x, y) centred at (0, cy); n segments per corner."""
    r = min(r, hw * 0.98, hh * 0.98); out = []
    for cx, cyy, a0 in ((hw - r, hh - r, 0), (-hw + r, hh - r, 90), (-hw + r, -hh + r, 180), (hw - r, -hh + r, 270)):
        for k in range(n + 1):
            a = D(a0 + 90 * k / n); out.append((cx + r * math.cos(a), cy + cyy + r * math.sin(a)))
    return out

def ribbon(path, w, side, th=0.0004):
    """Two-sheet streamer along a path: x across = side vector, sheets th apart (front / back faces)."""
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    sd = np.asarray(side, float)[None, :] - np.einsum("ij,j->i", tg, side)[:, None] * tg
    sd /= np.linalg.norm(sd, axis=1, keepdims=True)
    nr = np.cross(sd, tg); out = []
    for s_ in (1.0, -1.0):
        P = np.vstack([path + sd * (w / 2) + nr * th * s_ / 2, path - sd * (w / 2) + nr * th * s_ / 2])
        N = np.vstack([nr * s_, nr * s_]); I = []
        for i in range(n - 1): I += [(i, i + 1, n + i + 1), (i, n + i + 1, n + i)]
        out.append(fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M")))
    return merge(out)

def plate(poly_rz, t, b, nb, ang, ya, x0=0.0):
    """Fin / wing plate: planform polygon in (r, z) (r = distance from the body axis), thickness t, edge bevel b,
    rotated to angle ang (deg, from +X toward +Y) about a body axis at (0, ya)."""
    m = ex_y([(z, r) for r, z in poly_rz], -t / 2, t / 2, b, nb)
    return m.xf(chain(T(0, ya, 0), Rz(D(ang))))

def radial_pivot(r, z, ang, ya):
    return (r * math.cos(D(ang)), ya + r * math.sin(D(ang)), z)


# =================================================================== 1. pylons
# Side outline: flat top (the attach face) from zf to za; the leading edge rakes down from the nose (zf, 0) to the
# flat bottom at zl (depth H, ejector rack plate below it), the trailing edge rises from zt to a thin TE at za.
PYL = {
    "in":  dict(zf=1.10, za=-1.10, zl=0.55, zt=-0.70, H=0.36, hw=0.075, te=0.06, pre="pi", sb=0.52, padR=0.36, padx=0.11),
    "out": dict(zf=0.80, za=-0.80, zl=0.48, zt=-0.50, H=0.30, hw=0.070, te=0.05, pre="po", sb=0.44, padR=0.363, padx=0.11),
    "ctr": dict(zf=0.70, za=-0.70, zl=0.45, zt=-0.50, H=0.18, hw=0.100, te=0.05, pre="pc", sb=0.42, padR=0.39, padx=0.15),
}
RACK_T = 0.008                           # ejector rack plate under the body; its face is at y = -H (SOCKET_Store)
RAIL_S = (0.315, -0.425, 0.55)           # SOCKET_Rail_L (forward missile hanger on the slot face); Rail_R mirrored in X
RAIL_CANT = 45.0                         # deg: missile "up" points inboard-up
RAIL_W, RAIL_H, RAIL_F, RAIL_A = 0.107, 0.137, 0.65, -2.14    # LAU-7: 4.2 x 5.4 in section, 110 in long (z rel. socket)

def pyl_outline(c, z):
    """(half width, bottom y) of the pylon body at station z."""
    zf, za, zl, zt, H, hw, te = c["zf"], c["za"], c["zl"], c["zt"], c["H"] - RACK_T * 0.5, c["hw"], c["te"]
    if z > zl: yb = -H * (1 - ((z - zl) / (zf - zl)) ** 1.7)
    elif z < zt: yb = -H + (H - te) * ((zt - z) / (zt - za)) ** 1.6
    else: yb = -H
    u = np.clip((zf - z) / 0.32, 0, 1); v = np.clip((z - za) / 0.55, 0, 1)
    a = hw * math.sqrt(1 - (1 - u) ** 2) * (0.18 + 0.82 * math.sqrt(1 - (1 - v) ** 2))
    return max(a, 0.004), min(yb, -0.006)

def pyl_ring(a, yb, z, ns, nc):
    h = -yb; rb = min(0.035, a * 0.9, h * 0.45); pts = []
    taper = lambda y: 1 - 0.14 * (-y / h)           # sides lean in toward the bottom
    for t in np.linspace(0, 1, ns, endpoint=False):
        y = -t * (h - rb); pts.append((a * taper(y), y))
    ab = a * taper(-h)
    for t in np.linspace(0, math.pi / 2, nc + 1): pts.append((ab - rb + rb * math.cos(t), -h + rb - rb * math.sin(t)))
    for t in np.linspace(math.pi / 2, math.pi, nc + 1): pts.append((-ab + rb + rb * math.cos(t), -h + rb - rb * math.sin(t)))
    for t in np.linspace(0, 1, ns + 1)[1:]:
        y = -(h - rb) * (1 - t); pts.append((-a * taper(y), y))
    return [(x, y, z) for x, y in pts]

def pyl_body(c, q):
    nz = Lq(q, 26, 16, 10); ns = Lq(q, 3, 2, 1); nc = Lq(q, 3, 2, 1)
    t = (1 - np.cos(np.linspace(0, math.pi, nz))) / 2
    zs = c["zf"] - 0.0005 - (c["zf"] - c["za"]) * t
    # make sure the rack ends and the lug stations sit on rings (clean flat bottom)
    rings, inner = [], []
    for z in zs:
        a, yb = pyl_outline(c, z); rings.append(pyl_ring(a, yb, z, ns, nc)); inner.append((0, yb / 2, z))
    side = skin(rings, inner, closed=False)
    R = np.asarray(rings)
    top = []
    for j in range(len(R) - 1):   # flat attach face
        top.append(Mesh([R[j, 0], R[j, -1], R[j + 1, 0], R[j + 1, -1]], [(0, 1, 0)] * 4, np.zeros((4, 2)), [(0, 1, 3), (0, 3, 2)], "M"))
    top = fix_winding(merge(top))
    return merge([side, top, fan(R[0], (0, 0, 1)), fan(R[-1], (0, 0, -1))])

def sway_brace(c, zb, sx, q):
    """Sway-brace arm from the body's lower edge out to a pad seated on a store of radius padR."""
    H, R_, xp = c["H"], c["padR"], c["padx"]
    yc = -H - R_                                  # store axis
    py = yc + math.sqrt(R_ * R_ - xp * xp)        # store skin under the pad centre
    n = np.array((xp, py - yc)) / R_
    a0, _ = pyl_outline(c, zb)
    p0 = np.array((sx * (a0 * 0.80 - 0.01), -H + 0.035, zb)); p1 = np.array((sx * xp, py, zb)) + np.array((sx * n[0], n[1], 0)) * 0.030
    arm = tube([p0, (p0 + p1) / 2, p1], Lq(q, 0.011, 0.011, 0.012), Lq(q, 6, 5, 4), "M", caps=(False, False))
    th = math.atan2(-sx * n[0], n[1])
    pad = ly([(0, 0.0), (0.024, 0.0), (0.024, 0.008), (0.013, 0.013), (0.013, 0.030), (0, 0.030)] if q == 0 else
             [(0, 0.0), (0.024, 0.0), (0.024, 0.010), (0.013, 0.030), (0, 0.030)], Lq(q, 8, 6, 4))
    pad = pad.xf(chain(T(sx * xp, py, zb), Rz(th)))
    return arm, pad

def streamer_path(kind, q):
    """Safety-pin streamer centreline. Inboard pylon: hangs free. Tank pylons: drops onto the tank and drapes over its
    shoulder 5 mm off the skin (it would otherwise pass through the tank)."""
    c = PYL[kind]; H = c["H"]; a, _ = pyl_outline(c, -0.20); x = a * (1 - 0.14 * 0.55); z = -0.20; L = 0.30
    p0 = np.array((x + 0.012, -H * 0.55 - 0.03, z))
    if kind == "in":
        return [p0 + np.array((0.004 * math.sin(3 * t), -L * t, -0.10 * t * t)) for t in np.linspace(0, 1, Lq(q, 9, 5, 3))]
    Rd = c["padR"] + 0.005; yc = -H - c["padR"]; th0 = math.asin(p0[0] / Rd); drop = p0[1] - (yc + Rd * math.cos(th0))
    ss = sorted(set(list(np.linspace(0, drop, Lq(q, 4, 3, 2))) + list(np.linspace(drop, L, Lq(q, 10, 6, 3)))))
    out = []
    for s_ in ss:
        dz = -0.10 * (s_ / L) ** 2
        if s_ <= drop: out.append(np.array((p0[0], p0[1] - s_, z + dz)))
        else:
            th = th0 + (s_ - drop) / Rd; out.append(np.array((Rd * math.sin(th), yc + Rd * math.cos(th), z + dz)))
    return out

def unroll_streamer(P, path):
    """Texel positions on a (draped) streamer mapped back onto its straight hanging plane: (x0, y0 - arc length, z)."""
    path = np.asarray(path); seg = np.diff(path, axis=0); L = np.linalg.norm(seg, axis=1); cum = np.r_[0, np.cumsum(L)]
    best = np.full(len(P), np.inf); s = np.zeros(len(P))
    for i in range(len(seg)):
        t = np.clip(((P - path[i]) @ seg[i]) / (L[i] ** 2), 0, 1); d = np.linalg.norm(P - (path[i] + t[:, None] * seg[i]), axis=1)
        m = d < best; best[m] = d[m]; s[m] = cum[i] + t[m] * L[i]
    return np.c_[np.full(len(P), path[0][0]), path[0][1] - s, P[:, 2]]

def pin_streamer(x, y, z, q, side=1.0, path=None):
    """Ejector safety pin pushed in from the side (+X if side > 0) with a red streamer hanging down and aft."""
    ring = lz([(0.0105, -0.003), (0.016, -0.003), (0.016, 0.003), (0.0105, 0.003), (0.0105, -0.003)], Lq(q, 10, 6, 6),
              x=x + side * 0.012, y=y - 0.016).xf(T(0, 0, z))
    head = lx([(0, 0.0), (0.008, 0.0), (0.008, 0.012), (0, 0.012)] if side > 0 else [(0, -0.012), (0.008, -0.012), (0.008, 0.0), (0, 0.0)],
              Lq(q, 8, 6, 6), y=y, z=z).xf(T(x, 0, 0))
    if path is None:
        L = 0.30; p0 = np.array((x + side * 0.012, y - 0.03, z))
        path = [p0 + np.array((side * 0.004 * math.sin(3 * t), -L * t, -0.10 * t * t)) for t in np.linspace(0, 1, Lq(q, 9, 5, 3))]
    st = ribbon(path, 0.045, (0, 0, 1))
    return ring, head, st

def lau7(q):
    """LAU-7 rail in its local frame: slot face (missile side) at y = 0, body y 0..RAIL_H, z RAIL_A..RAIL_F, socket at 0."""
    L = []
    nseg = Lq(q, 3, 2, 1)
    zs = [RAIL_A, RAIL_A + 0.02] + list(np.linspace(-1.9, 0.30, 2)) + list(RAIL_F - 0.35 * (1 - np.cos(np.linspace(0, math.pi / 2, Lq(q, 6, 4, 2))))[::-1][1:])
    zs = sorted(set(round(z, 4) for z in zs + [RAIL_F - 0.001]))
    rings, inner = [], []
    for z in zs:
        f = 1.0 if z <= RAIL_F - 0.35 else math.sqrt(max(1 - ((z - (RAIL_F - 0.35)) / 0.35) ** 2, 0.02))
        g = 0.96 if z < RAIL_A + 0.02 else 1.0
        hw, hh = RAIL_W / 2 * (0.35 + 0.65 * f) * g, RAIL_H / 2 * (0.30 + 0.70 * f) * g
        cy = RAIL_H - hh                          # the nose fairing tapers down onto the back (pylon side)
        rings.append([(x, y, z) for x, y in rrect_ring(hw, hh, 0.022 * f + 0.004, nseg, cy)]); inner.append((0, cy, z))
    body = skin(rings, inner)
    R_ = np.asarray(rings)
    body = merge([body, fan(R_[0], (0, 0, -1)), fan(R_[-1], (0, 0, 1))])
    L.append(It(body, "rl_body", "grey", proj="box"))
    if q <= 1:   # hanger channel lips on the slot face and the forward snubber / detent block
        for sx in (1, -1):
            L.append(It(bx(sx * 0.0115, sx * 0.024, -0.005, 0.002, RAIL_A + 0.06, RAIL_F - 0.30), "rl_lip", "alu"))
        L.append(It(bx(-0.024, 0.024, -0.007, 0.002, 0.07, 0.15, 0.003 if q == 0 else 0, 1), "rl_snub", "dark"))
    if q == 0:   # umbilical / sight-cooling access cover screws: a raised access panel on each side
        L.append(It(bx(-RAIL_W / 2 - 0.0015, RAIL_W / 2 + 0.0015, 0.030, 0.105, -0.95, -0.35, 0.004, 1), "rl_panel", "grey"))
    return L

def adapter_poly(sx):
    """Shoulder standoff between the pylon side and the rail back (x, y), mirrored by sx."""
    c, s = math.cos(D(RAIL_CANT)), math.sin(D(RAIL_CANT))
    def w(xl, yl): return (RAIL_S[0] + xl * c - yl * s, RAIL_S[1] + xl * s + yl * c)
    p = [(0.045, -0.255), (0.045, -0.335), w(-RAIL_W / 2 + 0.008, RAIL_H - 0.004), w(RAIL_W / 2 - 0.008, RAIL_H - 0.004)]
    return [(sx * x, y) for x, y in p]

def rail_xf(sx):
    return chain(T(sx * RAIL_S[0], RAIL_S[1], RAIL_S[2]), Rz(D(sx * RAIL_CANT)))

def pylon_parts(q, kind):
    c = PYL[kind]; pre = c["pre"]; H = c["H"]; L = []
    def add(m, part, cls="white", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    add(pyl_body(c, q), pre + "_body", dens=1.5)
    # ejector rack plate: its bottom face is the SOCKET_Store plane
    rz0, rz1 = c["zt"] + 0.06, c["zl"] - 0.05
    add(bx(-0.042, 0.042, -H, -H + RACK_T + 0.003, rz0, rz1, Lq(q, 0.004, 0.003, 0), Lq(q, 1, 1, 0)), pre + "_rack", "grey")
    if q <= 1:   # hook housings (lug slots are painted dark in the atlas)
        add(bx(-0.032, 0.032, -H + 0.002, -H + RACK_T + 0.010, -0.06, 0.06, 0.004 if q == 0 else 0, 1), pre + "_hook", "grey",
            post=[T(0, 0, LUG), T(0, 0, -LUG)])
    if q <= 2:
        for zb in (c["sb"], -c["sb"]):
            for sx in (1, -1):
                arm, pad = sway_brace(c, zb, sx, q)
                add(arm, pre + "_sbarm", "cad"); add(pad, pre + "_sbpad", "cad")
    if q == 0:   # ejector cartridge breech caps on both sides, between the hooks
        for sx in (1, -1):
            a, yb = pyl_outline(c, 0.0); x = sx * a * (1 - 0.14 * 0.72)
            cap = lx([(0, -0.004), (0.024, -0.004), (0.022, 0.007), (0, 0.008)] if sx > 0 else
                     [(0, -0.008), (0.022, -0.007), (0.024, 0.004), (0, 0.004)], 8, y=-H * 0.72, z=0.10)
            add(cap.xf(T(x, 0, 0)), pre + "_breech", "cad", post=[None, T(0, 0, -0.20)])
    if q <= 1:   # ejector safety pin with REMOVE BEFORE FLIGHT streamer (node SafetyPin: hide in flight)
        a, yb = pyl_outline(c, -0.20); x = a * (1 - 0.14 * 0.55)
        ring, head, st = pin_streamer(x, -H * 0.55, -0.20, q, path=streamer_path(kind, q))
        add(head, pre + "_pin", "cad", node="SafetyPin"); add(ring, pre + "_pin", "cad", node="SafetyPin")
        add(st, pre + "_streamer", "red", node="SafetyPin", dens=4.5)
    if kind == "in":
        for sx, nd in ((1, "Rail_L"), (-1, "Rail_R")):
            M = rail_xf(sx)
            for z0, z1 in ((0.26, 0.56), (-0.72, -0.42)):
                poly = adapter_poly(sx)
                add(ex_z(poly, z0, z1, Lq(q, 0.006, 0.004, 0), Lq(q, 1, 1, 0)), "pi_adapter", "alu", node=nd)
            for it in lau7(q):
                it.node = nd; it.post = [M]; L.append(it)
    return L

def pylon_pivots(kind):
    if kind != "in": return {"SafetyPin": (0.0, -PYL[kind]["H"] * 0.55, -0.20)}
    return {"SafetyPin": (0.0, -PYL[kind]["H"] * 0.55, -0.20),
            "Rail_L": (0.06, -0.24, 0.0), "Rail_R": (-0.06, -0.24, 0.0)}

def pylon_hulls(kind):
    c = PYL[kind]; pts = []
    for z in np.linspace(c["zf"], c["za"], 7):
        a, yb = pyl_outline(c, z); pts += [(a, 0, z), (-a, 0, z), (a * 0.86, yb, z), (-a * 0.86, yb, z)]
    hl = [hull_pts(pts)]
    if kind == "in":
        for sx, nd in ((1, "Rail_L"), (-1, "Rail_R")):
            loc = [(x, y, z) for x in (-RAIL_W / 2, RAIL_W / 2) for y in (0.0, RAIL_H) for z in (RAIL_A, RAIL_F)]
            P = (np.c_[np.array(loc), np.ones(8)] @ rail_xf(sx).T)[:, :3]
            ad = [(x, y, z) for x, y in adapter_poly(sx) for z in (-0.72, 0.56)]
            h = hull_pts(np.vstack([P, ad])); h.node = nd; hl.append(h)
    return hl

def pyl_in(q): return assemble(pylon_parts(q, "in"), pylon_pivots("in")), pylon_hulls("in")
def pyl_out(q): return assemble(pylon_parts(q, "out"), pylon_pivots("out")), pylon_hulls("out")
def pyl_ctr(q): return assemble(pylon_parts(q, "ctr"), pylon_pivots("ctr")), pylon_hulls("ctr")


# =================================================================== 2. external fuel tanks
# Lathed about an axis at y = -R (top of the skin at the lug station = origin). Profiles: ogive nose, straight centre
# body, long tapering tail cone; both are welded shells (seam beads in the normal map).
TANK = {
    370: dict(R=0.363, zn=2.38, zc0=0.80, zc1=-0.70, zt=-2.52, rt=0.045, pre="t3", nn=1.60, tn=1.80),
    600: dict(R=0.390, zn=3.25, zc0=1.30, zc1=-1.30, zt=-3.30, rt=0.047, pre="t6", nn=1.80, tn=1.70),
}

def tank_prof(c, q):
    R, zn, zc0, zc1, zt, rt = c["R"], c["zn"], c["zc0"], c["zc1"], c["zt"], c["rt"]
    nN = Lq(q, 14, 8, 5); nT = Lq(q, 12, 7, 4)
    pts = [(0.0, zt - 0.035), (rt * 0.55, zt - 0.028), (rt * 0.92, zt - 0.010), (rt, zt)]
    for s in np.linspace(0, 1, nT + 1)[1:]:        # tail cone: tangent ogive, pointed
        z = zt + (zc1 - zt) * s; pts.append((tank_r(c, z), z))
    pts.append((R, zc0))
    for s in np.linspace(0, 1, nN + 1)[1:]:        # tangent-ogive nose
        z = zc0 + (zn - zc0) * s; rho = ((zn - zc0) ** 2 + R * R) / (2 * R)
        r = math.sqrt(max(rho * rho - (z - zc0) ** 2, 0)) + R - rho; pts.append((max(r, 0.0), z))
    pts[-1] = (0.0, zn)
    if q <= 1: pts.insert(-1, (0.010, zn - 0.0025))
    return pts

def tank_r(c, z):
    """Skin radius of the tank at station z."""
    R, zn, zc0, zc1, zt, rt = c["R"], c["zn"], c["zc0"], c["zc1"], c["zt"], c["rt"]
    if zc1 <= z <= zc0: return R
    if z < zc1:   # tangent ogive that would close 0.12 m aft of the tail cap; cut at zt (radius ~rt)
        Lt = zc1 - zt + 0.12; rho = (Lt * Lt + R * R) / (2 * R)
        return max(math.sqrt(max(rho * rho - (zc1 - z) ** 2, 0)) + R - rho, 0.0)
    rho = ((zn - zc0) ** 2 + R * R) / (2 * R); return math.sqrt(max(rho * rho - (z - zc0) ** 2, 0)) + R - rho

def tank_volume(c):
    p = np.array(tank_prof(c, 0)); r, z = p[:, 0], p[:, 1]
    return float(np.sum(math.pi / 3 * np.diff(z) * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2)))

def tank_parts(q, gal):
    c = TANK[gal]; R = c["R"]; ya = -R; pre = c["pre"]; L = []
    def add(m, part, cls="white", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    seg = Lq(q, 28, 16, 10)
    add(lz(tank_prof(c, q), seg, y=ya, sharp=50), pre + "_shell", proj="cyl", nsec=4, dens=0.5)
    if q <= 2:   # suspension lugs (cad plated) on riveted doubler pads
        eye = [(0.0085, -0.0075), (0.018, -0.0075), (0.018, 0.0075), (0.0085, 0.0075), (0.0085, -0.0075)]
        lug = merge([lx(eye, Lq(q, 12, 8, 6), y=0.024),
                     ly([(0, -0.012), (0.019, -0.012), (0.019, 0.006), (0.013, 0.011), (0, 0.011)], Lq(q, 10, 6, 6))])
        add(lug, pre + "_lug", "cad", post=[T(0, 0, LUG), T(0, 0, -LUG)])
    if q <= 1:   # fuel / air-pressure couplings between the lugs (self-sealing, mate with the pylon's rack)
        cp = [(0, -0.015), (0.030, -0.015), (0.030, 0.004), (0.024, 0.008), (0.024, 0.022), (0.019, 0.026), (0, 0.026)]
        add(ly(cp, Lq(q, 12, 8, 6), z=0.13), pre + "_coupling", "cad", post=[None, T(0, 0, -0.26)] if q == 0 else [None])
    if q <= 1:   # gravity filler cap (aft top) with its raised ring
        zf_ = -0.95 if gal == 370 else -1.45; yf = ya + tank_r(c, zf_)
        fc = [(0, -0.010), (0.058, -0.010), (0.058, 0.004), (0.052, 0.008), (0.040, 0.008), (0.036, 0.012), (0.012, 0.012), (0.012, 0.018), (0, 0.018)]
        add(ly(fc, Lq(q, 16, 10, 6), z=zf_).xf(T(0, yf, 0)), pre + "_filler", "white", proj="cyl", ax=1)
    if q == 0:   # drain valve under the tail, vent mast stub
        add(ly([(0, -0.012), (0.016, -0.012), (0.016, 0.004), (0.011, 0.010), (0, 0.010)], 10).xf(chain(T(0, ya - tank_r(c, c["zc1"] - 0.30), c["zc1"] - 0.30), Rx(D(180)))),
            pre + "_drain", "cad")
    if gal == 370:   # small horizontal stabilising flange on the outboard side of the tail cone (node Flange)
        zr0, zr1 = -1.48, -2.12
        rr = lambda z: tank_r(c, z)
        poly = [(rr(zr0) - 0.01, zr0), (rr(zr0) + 0.05, zr0 - 0.08), (rr(zr1) + 0.17, zr1 + 0.04), (rr(zr1) + 0.17, zr1), (rr(zr1) - 0.01, zr1)]
        fl = plate(poly, 0.008, Lq(q, 0.003, 0.002, 0), Lq(q, 1, 1, 0), 0.0, ya)
        add(fl, "t3_flange", node="Flange")
        if q <= 1:
            add(plate([(rr(zr0 - 0.02) - 0.01, zr0 - 0.02), (rr(zr0 - 0.02) + 0.03, zr0 - 0.06), (rr(zr1 + 0.06) + 0.02, zr1 + 0.06), (rr(zr1 + 0.06) - 0.01, zr1 + 0.06)],
                        0.024, Lq(q, 0.006, 0.004, 0), 1, 0.0, ya), "t3_flroot", node="Flange")
    if gal == 600 and q <= 1:   # aft sway-brace fitting (the centreline tank is steadied by an aft strut on the belly)
        yt = ya + tank_r(c, -1.96)
        add(bx(-0.030, 0.030, yt - 0.012, yt + 0.022, -2.02, -1.90, 0.006 if q == 0 else 0, 1), "t6_aftfit", "cad")
        add(lx([(0.008, -0.034), (0.016, -0.034), (0.016, 0.034), (0.008, 0.034), (0.008, -0.034)], 10, y=yt + 0.026, z=-1.96), "t6_aftfit", "cad")
    return L

def tank_pivots(gal):
    return {"Flange": (0.0, -TANK[gal]["R"], 0.0)} if gal == 370 else {}

def tank_hulls(gal):
    c = TANK[gal]; p = tank_prof(c, 2); R = c["R"]
    zs = [z for r, z in p]; rs = [r for r, z in p]
    def pts(z0, z1):
        sel = [(r, z) for r, z in zip(rs, zs) if z0 - 1e-6 <= z <= z1 + 1e-6]
        out = []
        for r, z in sel:
            for i in range(8):
                a = 2 * math.pi * i / 8; k = 1 / math.cos(math.pi / 8)
                out.append((r * k * math.cos(a), -R + r * k * math.sin(a), z))
        return out
    hl = [hull_pts(pts(c["zt"] - 0.04, c["zc1"])), hull_pts(pts(c["zc1"], c["zn"]))]
    return hl

def tank370(q): return assemble(tank_parts(q, 370), tank_pivots(370)), tank_hulls(370)
def tank600(q): return assemble(tank_parts(q, 600), tank_pivots(600)), tank_hulls(600)


# =================================================================== 3. AIM-9B Sidewinder (ex AAM-N-7)
# 2.83 m, 5 in (0.127 m) body, blunt IR seeker dome, four delta canards on the guidance section, four swept fins at the
# tail with rollerons (air-driven wheels) at the tip trailing corners. Canards and fins in an X (45 deg off the hangers).
R9 = 0.0635
Y9 = -(R9 + 0.012)                       # body axis below the origin (forward hanger on the rail slot face)
N9, T9 = 0.75, 0.75 - 2.83               # nose / tail z
HANG9 = (0.0, -0.62, -1.57)              # hanger stations (z)
X4 = (45.0, 135.0, 225.0, 315.0)
J9 = {"guid": N9 - 0.62, "war": N9 - 0.92}     # section joints (z)
B9 = {"Y": (J9["guid"] - 0.115, J9["guid"] - 0.085), "B": (J9["war"] - 0.085, J9["war"] - 0.055)}   # warhead / motor bands
CAN9 = [(R9 - 0.002, N9 - 0.300), (0.232, N9 - 0.486), (0.232, N9 - 0.500), (R9 - 0.002, N9 - 0.500)]
FIN9 = [(R9 - 0.002, T9 + 0.420), (0.250, T9 + 0.085), (0.280, T9 + 0.045), (0.280, T9 + 0.005), (R9 - 0.002, T9 + 0.005)]
ROLL9 = (0.262, T9 + 0.030)              # rolleron hub (r, z) in the fin plane
CAN9_PIV, FIN9_PIV = N9 - 0.40, T9 + 0.20

def a9_prof(q):
    zg, zw, zd = J9["guid"], J9["war"], N9 - 0.065
    p = [(0.0, T9 + 0.10), (0.030, T9 + 0.10), (0.036, T9 + 0.03), (0.040, T9 + 0.004), (0.050, T9), (0.059, T9), (R9, T9 + 0.05)]
    p += [(R9, B9["B"][0]), (R9, B9["B"][1])]
    if q <= 1: p += [(R9, zw - 0.004), (R9 - 0.0015, zw - 0.002), (R9 - 0.0015, zw + 0.002), (R9, zw + 0.004)]
    p += [(R9, B9["Y"][0]), (R9, B9["Y"][1])]
    if q <= 1: p += [(R9, zg - 0.004), (R9 - 0.0015, zg - 0.002), (R9 - 0.0015, zg + 0.002), (R9, zg + 0.004)]
    p += [(R9, N9 - 0.12), (R9 - 0.004, zd - 0.02), (0.056, zd - 0.004), (0.0545, zd)]
    return p

def a9_dome(q):
    zd = N9 - 0.065; n = Lq(q, 8, 5, 3)
    return [(0.0545 * math.cos(t), zd + 0.065 * math.sin(t)) for t in np.linspace(0, math.pi / 2, n + 1)][:-1] + [(0.0, N9)]

def split_lathe(prof, cuts, seg, ya, sharp=40):
    """Lathe a profile in pieces between z cut values: returns [(mesh, z0, z1)]."""
    out = []; pts = list(prof)
    bounds = sorted(cuts)
    idx = [0]
    for zc in bounds:
        k = next(i for i, (r, z) in enumerate(pts) if abs(z - zc) < 1e-9)
        idx.append(k)
    idx.append(len(pts) - 1)
    for a, b in zip(idx[:-1], idx[1:]):
        out.append(lz(pts[a:b + 1], seg, y=ya, sharp=sharp))
    return out

def a9_parts(q):
    L = []
    def add(m, part, cls="white", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    seg = Lq(q, 18, 12, 8)
    prof = a9_prof(q)
    cuts = [B9["B"][0], B9["B"][1], B9["Y"][0], B9["Y"][1]]
    pieces = split_lathe(prof, cuts, seg, Y9)
    add(pieces[0], "a9_body", proj="cyl", dens=3.0)
    add(pieces[1], "a9_bandB", "bandB", proj="cyl", dens=3.0)
    add(pieces[2], "a9_body", proj="cyl", dens=3.0)
    add(pieces[3], "a9_bandY", "bandY", proj="cyl", dens=3.0)
    add(pieces[4], "a9_body", proj="cyl", dens=3.0)
    add(lz(a9_dome(q), seg, y=Y9, sharp=60), "a9_dome", "dome", proj="cyl")
    # canards (moving: Canard_k) with a shaft fairing; fins (Fin_k) with rollerons (Rolleron_k, child of Fin_k)
    tc = Lq(q, 0.007, 0.007, 0.006)
    for k, a in enumerate(X4):
        add(plate(CAN9, tc, Lq(q, 0.0025, 0.002, 0), Lq(q, 1, 1, 0), a, Y9), "a9_canard", node=f"Canard_{k}")
        add(plate(FIN9, tc, Lq(q, 0.0025, 0.002, 0), Lq(q, 1, 1, 0), a, Y9), "a9_fin", node=f"Fin_{k}")
        if q <= 1:
            wheel = [(0.0, -0.005), (0.026, -0.005), (0.031, -0.0035), (0.031, 0.0035), (0.026, 0.005), (0.0, 0.005)]
            whl = ly(wheel, Lq(q, 14, 8, 6)).xf(chain(T(0, Y9, 0), Rz(D(a)), T(ROLL9[0], 0, ROLL9[1]), Ry(0)))
            add(whl, "a9_roll", "alu", node=f"Rolleron_{k}")
    if q <= 1:   # canard actuator collars on the guidance skin
        add(lz([(R9, N9 - 0.52), (R9 + 0.006, N9 - 0.51), (R9 + 0.006, N9 - 0.29), (R9, N9 - 0.28)], seg, y=Y9), "a9_collar", proj="cyl", dens=3.0)
    # hangers: neck from the skin up through the rail slot face to a T-head inside the rail
    hang = merge([bx(-0.007, 0.007, -0.0145, 0.004, -0.022, 0.022, 0.0015 if q == 0 else 0, 1),
                  bx(-0.016, 0.016, 0.004, 0.011, -0.026, 0.026)])
    if q <= 2:
        add(hang, "a9_hanger", "cad", post=[T(0, 0, z) for z in HANG9])
    if q <= 1:   # umbilical connector fairing just aft of the forward hanger
        add(bx(-0.016, 0.016, -0.016, -0.004, -0.20, -0.09, 0.005 if q == 0 else 0, 1), "a9_umb", "white")
    if q <= 1:   # seeker-dome cover with REMOVE BEFORE FLIGHT streamer (node DomeCover: hide before launch)
        n = Lq(q, 7, 4)
        cov = [(R9 + 0.0005, N9 - 0.130), (R9 + 0.0035, N9 - 0.127), (R9 + 0.0035, N9 - 0.080), (0.0585, N9 - 0.060)]
        cov += [(0.0585 * math.cos(t), N9 - 0.060 + 0.067 * math.sin(t)) for t in np.linspace(0, math.pi / 2, n + 1)[1:-1]] + [(0.0, N9 + 0.007)]
        add(lz(cov, seg, y=Y9, sharp=50), "a9_cover", "red", node="DomeCover", proj="cyl", dens=1.4)
        p0 = np.array((0.0, Y9 - R9 - 0.002, N9 - 0.10))
        path = [p0 + np.array((0.003 * math.sin(4 * t), -0.26 * t, 0.05 * t - 0.03 * t * t)) for t in np.linspace(0, 1, Lq(q, 8, 4))]
        add(ribbon(path, 0.040, (1, 0, 0)), "a9_streamer", "red", node="DomeCover", dens=4.5)
    return L

def a9_pivots():
    pv = {"DomeCover": (0.0, Y9, N9)}
    for k, a in enumerate(X4):
        pv[f"Canard_{k}"] = radial_pivot(R9, CAN9_PIV, a, Y9)
        pv[f"Fin_{k}"] = radial_pivot(R9, FIN9_PIV, a, Y9)
        pv[f"Rolleron_{k}"] = radial_pivot(ROLL9[0], ROLL9[1], a, Y9)
    return pv

def a9_hulls():
    hl = [hull_pts(cyl_pts((0, Y9, 0), 2, R9, T9, N9, 8))]
    for a in (45.0, 135.0):   # each diagonal pair of fins / canards as a thin slab
        ca, sa = math.cos(D(a)), math.sin(D(a))
        for poly in (FIN9, CAN9):
            r1 = max(r for r, z in poly); z0 = min(z for r, z in poly); z1 = max(z for r, z in poly)
            pts = [(s * r1 * ca + t * -sa, Y9 + s * r1 * sa + t * ca, z) for s in (-1, 1) for t in (-0.005, 0.005) for z in (z0, z1)]
            hl.append(hull_pts(pts))
    return hl

def aim9(q): return assemble(a9_parts(q), a9_pivots()), a9_hulls()


# =================================================================== 4. AIM-7D Sparrow III (ex AAM-N-6a)
# 3.66 m, 8 in (0.203 m) body: ogive radome, guidance, warhead, control section with four moving delta wings (span
# 1.02 m), rocket motor with four fixed clipped-delta tail fins (span 0.81 m). Wings and fins in an X.
R7 = 0.1015
Y7 = -(R7 + 0.025)
N7, T7 = 1.70, 1.70 - 3.66
J7 = {"rad": 1.20, "guid": 0.65, "ctl": -0.15, "war": -0.50}     # joints: radome | guidance | control | warhead | motor
B7 = {"Y": (-0.30, -0.26), "B": (-0.62, -0.58)}
WING7 = [(R7 - 0.002, 0.60), (0.500, 0.000), (0.510, -0.030), (0.510, -0.125), (R7 - 0.002, -0.125)]
FIN7 = [(R7 - 0.002, T7 + 0.470), (0.395, T7 + 0.110), (0.405, T7 + 0.095), (0.405, T7 + 0.030), (R7 - 0.002, T7 + 0.030)]
WING7_PIV = 0.16
FIN7_PIV = T7 + 0.20

def a7_prof(q):
    p = [(0.0, T7 + 0.14), (0.044, T7 + 0.14), (0.052, T7 + 0.05), (0.058, T7 + 0.008), (0.070, T7), (0.088, T7), (R7, T7 + 0.06)]
    def joint(zj):
        return [(R7, zj - 0.004), (R7 - 0.0015, zj - 0.002), (R7 - 0.0015, zj + 0.002), (R7, zj + 0.004)] if q <= 1 else []
    p += [(R7, B7["B"][0]), (R7, B7["B"][1])] + joint(J7["war"]) + [(R7, B7["Y"][0]), (R7, B7["Y"][1])]
    p += joint(J7["ctl"]) + joint(J7["guid"])
    p += [(R7, J7["rad"] - 0.006), (R7 - 0.002, J7["rad"])]
    return p

def a7_radome(q):
    n = Lq(q, 14, 8, 5); zr, Lr = J7["rad"], N7 - J7["rad"]; Rr = R7 - 0.002
    rho = (Lr * Lr + Rr * Rr) / (2 * Rr); out = [(Rr, zr)]
    for s in np.linspace(0, 1, n + 1)[1:]:
        z = zr + Lr * s; r = math.sqrt(max(rho * rho - (z - zr) ** 2, 0)) + Rr - rho; out.append((max(r, 0.0), z))
    out[-1] = (0.0, N7)
    if q <= 1: out.insert(-1, (0.008, N7 - 0.004))
    return out

def a7_parts(q):
    L = []
    def add(m, part, cls="white", node=None, **kw): L.append(It(m, part, cls, node, **kw)); return m
    seg = Lq(q, 22, 14, 9)
    pieces = split_lathe(a7_prof(q), [B7["B"][0], B7["B"][1], B7["Y"][0], B7["Y"][1]], seg, Y7)
    add(pieces[0], "a7_body", proj="cyl", dens=2.2)
    add(pieces[1], "a7_bandB", "bandB", proj="cyl", dens=2.2)
    add(pieces[2], "a7_body", proj="cyl", dens=2.2)
    add(pieces[3], "a7_bandY", "bandY", proj="cyl", dens=2.2)
    add(pieces[4], "a7_body", proj="cyl", dens=2.2)
    add(lz(a7_radome(q), seg, y=Y7, sharp=60), "a7_radome", "radome", proj="cyl", dens=1.4)
    tw = Lq(q, 0.010, 0.010, 0.008)
    for k, a in enumerate(X4):
        add(plate(WING7, tw, Lq(q, 0.0035, 0.003, 0), Lq(q, 1, 1, 0), a, Y7), "a7_wing", node=f"Wing_{k}")
        add(plate(FIN7, tw, Lq(q, 0.0035, 0.003, 0), Lq(q, 1, 1, 0), a, Y7), "a7_fin", node=f"Fin_{k}")
        if q <= 1:   # wing hinge fairing (moves with the wing) and fin root fillet strip
            fair = lz([(0.0, -0.05), (0.020, -0.045), (0.022, -0.020), (0.022, 0.030), (0.016, 0.050), (0.0, 0.055)], Lq(q, 8, 6))
            fair = fair.xf(chain(T(0, Y7, 0), Rz(D(a)), T(R7 - 0.004, 0, WING7_PIV), Ry(0), S(0.55, 1.0, 1.0)))
            add(fair, "a7_hinge", node=f"Wing_{k}")
    # hooks: shoulder block on the skin up to y = 0, hook eye rising into the launcher
    if q <= 2:
        eye = [(0.009, -0.009), (0.019, -0.009), (0.019, 0.009), (0.009, 0.009), (0.009, -0.009)]
        hk = merge([bx(-0.018, 0.018, -0.032, 0.0, -0.040, 0.040, 0.003 if q == 0 else 0, 1), lx(eye, Lq(q, 12, 8, 6), y=0.012)])
        add(hk, "a7_hook", "cad", post=[T(0, 0, LUG), T(0, 0, -LUG)])
    if q <= 1:   # umbilical connector and its fairing on the top centreline between the hooks; aft rear-receiver fairings
        add(bx(-0.022, 0.022, -0.034, -0.012, -0.06, 0.10, 0.008 if q == 0 else 0, 2 if q == 0 else 0), "a7_umb", "white")
        for sy in (1, -1):
            add(lz([(0.0, T7 + 0.06), (0.014, T7 + 0.07), (0.016, T7 + 0.16), (0.012, T7 + 0.24), (0.0, T7 + 0.26)], Lq(q, 8, 6)).xf(
                T(0, Y7 + sy * (R7 - 0.004), 0)), "a7_rrant", "dark")
    return L

def a7_pivots():
    pv = {}
    for k, a in enumerate(X4):
        pv[f"Wing_{k}"] = radial_pivot(R7, WING7_PIV, a, Y7)
        pv[f"Fin_{k}"] = radial_pivot(R7, FIN7_PIV, a, Y7)
    return pv

def a7_hulls():
    hl = [hull_pts(cyl_pts((0, Y7, 0), 2, R7, T7, N7, 8)), hull_box(0, -0.016, 0, 0.04, 0.032, 2 * LUG + 0.08)]
    for a in (45.0, 135.0):
        ca, sa = math.cos(D(a)), math.sin(D(a))
        for poly in (WING7, FIN7):
            r1 = max(r for r, z in poly); z0 = min(z for r, z in poly); z1 = max(z for r, z in poly)
            pts = [(s * r1 * ca + t * -sa, Y7 + s * r1 * sa + t * ca, z) for s in (-1, 1) for t in (-0.006, 0.006) for z in (z0, z1)]
            hl.append(hull_pts(pts))
    return hl

def aim7(q): return assemble(a7_parts(q), a7_pivots()), a7_hulls()


# =================================================================== 5. afterburner plume / dry exhaust (FX)
# Layers are authored for a 0.80 m exit, then built at the F4B_Phantom nozzle sizes (control "nozzle" 0..1, exit 0.62 -> 0.86 m):
# the burner plume at the OPEN nozzle (X/Y x 0.86/0.80) and moved BURN_DZ aft so it starts at the open petal lip (the
# Exhaust socket stays at the closed-lip centre; the opened petal trailing edges sit 26.5-31.6 mm aft of it), the dry exhaust at the CLOSED nozzle
# (X/Y x 0.62/0.80) at the socket. +Z = downstream. Each layer is a set of crossed cards about the jet axis (and an end-on disc
# for the core) so the plume reads from the side, three-quarter and from behind. Unlit, alpha-blended, double-sided;
# draw them ADDITIVELY in-engine (premultiplied colour = rgb * a in the textures). Node per layer for scale / fade.
EXIT_D = 0.80
BURN_D, DRY_D, BURN_DZ = 0.86, 0.62, 0.033
TURB_Z, TURB_R = -1.08, 0.35

def _fit(m, d, dz=0.0):
    out = m.xf(chain(T(0, 0, dz), S(d / EXIT_D, d / EXIT_D, 1.0))); out.mat, out.node = m.mat, m.node; return out

def cards(z0, z1, w0, w1, n_planes, nz=1, phase=0.0):
    """n crossed quads about +Z, width w0 at z0 to w1 at z1, UV u across 0..1, v along 0..1 (v = 0 at z0)."""
    out = []
    for k in range(n_planes):
        a = math.pi * k / n_planes + phase; d = np.array((math.cos(a), math.sin(a), 0.0)); nrm = np.array((-math.sin(a), math.cos(a), 0.0))
        P, UV, I = [], [], []
        for i in range(nz + 1):
            t = i / nz; z = z0 + (z1 - z0) * t; w = w0 + (w1 - w0) * t
            P += [d * (-w / 2) + (0, 0, z), d * (w / 2) + (0, 0, z)]; UV += [(0.0, t), (1.0, t)]
        for i in range(nz): I += [(2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2)]
        out.append(fix_winding(Mesh(P, np.tile(nrm, (len(P), 1)), UV, I, "M")))
    return merge(out)

def disc(r, z, n, normal_z=1.0):
    P = [(0.0, 0.0, z)] + [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    UV = [(0.5, 0.5)] + [(0.5 + 0.5 * math.cos(2 * math.pi * i / n), 0.5 + 0.5 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return fix_winding(Mesh(P, [(0, 0, normal_z)] * (n + 1), UV, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], "M"))

def turbine_face(q):
    """Hot turbine face deep in the tailpipe: an emissive disc facing aft (node TurbineFace)."""
    n = Lq(q, 24, 12)
    m = disc(TURB_R, TURB_Z, n); m.mat = "M_F4S_TurbineFace"
    return [m]

def plume(q):
    n = Lq(q, 4, 2)
    core = cards(0.0, 1.9, 0.66, 0.10, n, 1); core.mat = "M_F4S_PlumeCore"; core.node = "Plume_Core"
    cap = disc(0.37, 0.004, Lq(q, 20, 10)); cap.mat = "M_F4S_PlumeCap"; cap.node = "Plume_Core"
    flame = cards(0.0, 5.6, 0.86, 0.80, n, Lq(q, 3, 1), phase=math.pi / (2 * n)); flame.mat = "M_F4S_PlumeFlame"; flame.node = "Plume_Flame"
    dia = cards(0.25, 4.6, 0.66, 0.46, n, 1, phase=math.pi / (4 * n)); dia.mat = "M_F4S_PlumeDiamonds"; dia.node = "Plume_Diamonds"
    tf = turbine_face(q)
    for m in tf: m.node = "TurbineFace"; m.extras = {"hidden": True}
    out = [_fit(m, BURN_D, BURN_DZ) for m in (core, cap, flame, dia)] + tf
    for m in out: m.pivot = (0.0, 0.0, TURB_Z) if m.node == "TurbineFace" else (0.0, 0.0, BURN_DZ)
    return out, []

def dry(q):
    n = Lq(q, 4, 2)
    glow = cards(0.0, 0.9, 0.78, 0.55, n, 1); glow.mat = "M_F4S_DryGlow"; glow.node = "Dry_Glow"
    gcap = disc(0.38, 0.004, Lq(q, 20, 10)); gcap.mat = "M_F4S_DryCap"; gcap.node = "Dry_Glow"
    smoke = cards(0.10, 9.0, 0.80, 2.6, n, Lq(q, 4, 2), phase=math.pi / (2 * n)); smoke.mat = "M_F4S_DrySmoke"; smoke.node = "Dry_Smoke"
    tf = turbine_face(q)
    for m in tf: m.node = "TurbineFace"; m.extras = {"hidden": True}
    out = [_fit(m, DRY_D) for m in (glow, gcap, smoke)] + tf
    for m in out: m.pivot = (0.0, 0.0, TURB_Z) if m.node == "TurbineFace" else (0.0, 0.0, 0.0)
    return out, []


# =================================================================== atlas parts / assembly
def all_parts(q):
    return (pylon_parts(q, "in") + pylon_parts(q, "out") + pylon_parts(q, "ctr") + tank_parts(q, 370) + tank_parts(q, 600)
            + a9_parts(q) + a7_parts(q))

BAND_MAT = {"bandY": "M_F4S_BandWarhead", "bandB": "M_F4S_BandMotor"}

def assemble(items, pivots, M=None):
    out = []
    for it in items:
        base = uv_mesh(it); base.mat = BAND_MAT.get(it.cls, "M_F4S_Dome" if it.cls == "dome" else "M_F4S_Atlas")
        for f in (it.post or [None]):
            m = _apply(base, f)
            if M is not None: m = m.xf(M)
            m.mat = base.mat
            m.node = it.node; m.pivot = tuple(float(v) for v in pivots[it.node]) if it.node else None
            if it.node in ("SafetyPin", "DomeCover"): m.extras = {"remove_before_flight": True}
            out.append(m)
    return out

def _apply(m, f):
    if f is None: return m.copy()
    if isinstance(f, np.ndarray): return m.xf(f)
    return f(m)


# =================================================================== atlas bake
C = lambda *v: np.array(v, float) / 255.0
WHITE = C(226, 226, 219); GULL = C(172, 173, 167); CAD = C(176, 166, 112); ALU = C(170, 172, 172)
DARK = C(44, 42, 40); SOOT = C(26, 24, 22); CREAM = C(214, 206, 182); RED = C(184, 30, 24); STENCIL = C(22, 22, 20)
GRIME = C(104, 98, 86); FUEL = C(150, 128, 92)

def bake_atlas(out):
    from textures import save, scratch_field
    W, H = ATLAS
    items = [it for it in all_parts(0) if it.cls not in NOATLAS]
    FP, FN, PID, ISL, parts = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP * 1000.0, FN, ISL)
    px_mm = 1000.0 / layout()["d"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    Pm = P * 1000.0; k = K[idx]
    part = np.array([it.part for it in parts])[PID[idx]]; cls = np.array([it.cls for it in parts])[PID[idx]]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    low = fbm(Pm, 1 / 160.0, 3, 1); mid = fbm(Pm, 1 / 16.0, 3, 2); brk = fbm(Pm, 1 / 4.0, 4, 4) * 0.5 + 0.5
    fine = fbm(Pm, 1 / 0.8, 2, 3)
    streak = fbm(Pm, 1 / 10.0, 3, 5, aniso=(1, 1, 0.05))        # streaks run fore-aft (along z)
    edge = sstep(0.06, 0.45, k); cav = sstep(-0.03, -0.3, k)
    bc = np.tile(WHITE, (n, 1)); rough = np.full(n, 0.3); metal = np.zeros(n); occ = np.ones(n); hgt = 0.002 * fine
    paint = np.isin(cls, ["white", "grey", "bandY", "bandB", "radome"])
    # ---------------- gloss enamel (insignia white / light gull grey): slight orange peel, deck grime on the undersides
    # and in recesses, fore-aft streaks, rare edge chips to bare aluminium
    base = np.where((cls == "grey")[:, None], GULL, WHITE)
    tk = np.isin(part, [c_["pre"] + "_shell" for c_ in TANK.values()])   # tank shells: clean gloss white
    col = base * (1 + 0.012 * mid[:, None] + 0.006 * fine[:, None] - (0.02 * sstep(0.2, 0.8, low) * (1 - tk))[:, None])
    under = sstep(0.1, -0.8, ny)
    grime = np.clip(0.10 * under * (0.6 + 0.4 * low) + 0.35 * cav + 0.10 * sstep(0.35, 0.9, streak) * (0.4 + under), 0, 0.6)
    keel = np.exp(-(x / 0.09) ** 2) * sstep(-0.80, -0.97, ny)             # light deck grime along the bottom centreline only
    grime = np.where(tk, np.clip(0.30 * cav + 0.07 * keel * (0.75 + 0.25 * sstep(0.2, 0.9, streak)), 0, 0.4), grime)
    lowc = fbm(Pm, 1 / 40.0, 3, 17) * 0.5 + 0.5
    chip = sstep(1.02, 1.07, edge * (0.30 + 0.8 * lowc) + 0.28 * brk)
    col = col * (1 - grime[:, None]) + GRIME * grime[:, None]
    col = col * (1 - chip[:, None]) + ALU * chip[:, None]
    bc[paint] = col[paint]
    rough[paint] = (0.24 + 0.05 * mid + 0.25 * grime - 0.05 * chip)[paint]; metal[paint] = (0.9 * chip)[paint]
    hgt[paint] += (0.0015 * mid + 0.002 * fine - 0.01 * chip)[paint]; occ[paint] = (1 - 0.35 * cav)[paint]
    sel = cls == "radome"   # fibreglass radome: creamy, a little less glossy
    bc[sel] = (CREAM * (1 + 0.02 * mid[:, None]) * (1 - grime[:, None] * 0.6) + GRIME * 0.6 * grime[:, None])[sel]; rough[sel] = (0.40 + 0.05 * mid)[sel]
    sel = cls == "cad"      # cadmium-plated steel: olive-gold, mottled, darker in recesses
    if sel.any():
        iri = fbm(Pm, 1 / 6.0, 3, 21)
        g = CAD * (1 + 0.10 * iri[:, None] + 0.06 * mid[:, None]) * (1 - 0.4 * cav[:, None])
        g = g * (1 - 0.25 * under[:, None]) + GRIME * 0.25 * under[:, None]
        bc[sel] = g[sel]; rough[sel] = (0.36 + 0.08 * mid)[sel]; metal[sel] = 0.85; occ[sel] = (1 - 0.4 * cav)[sel]
    sel = cls == "alu"
    bc[sel] = (ALU * (1 + 0.06 * mid[:, None]))[sel]; rough[sel] = (0.30 + 0.08 * mid)[sel]; metal[sel] = 0.9
    sel = cls == "dark"
    bc[sel] = (DARK * (1 + 0.1 * mid[:, None]))[sel]; rough[sel] = 0.65; metal[sel] = 0.3; occ[sel] = 0.7
    sel = cls == "red"      # streamer / dome-cover cloth
    bc[sel] = (RED * (1 + 0.06 * mid[:, None] + 0.04 * fine[:, None]))[sel]; rough[sel] = 0.85; metal[sel] = 0
    hgt[sel] += (0.01 * (0.5 + 0.5 * np.sin(Pm[:, 0] * 2 * math.pi / 0.6) * np.sin(Pm[:, 2] * 2 * math.pi / 0.6)))[sel]
    bake_details(P, N, Pm, part, cls, bc, rough, metal, occ, hgt, edge, cav, low, mid, brk, fine, px_mm)
    # ---------------- image-space hairline scratches on the enamel
    BCi = np.zeros((H, W, 3), np.float32); BCi[idx] = np.clip(bc, 0, 1)
    RO = np.zeros((H, W), np.float32); RO[idx] = rough; MT = np.zeros((H, W), np.float32); MT[idx] = metal
    OC = np.zeros((H, W), np.float32); OC[idx] = occ; HG = np.zeros((H, W), np.float32); HG[idx] = hgt
    pm = np.zeros((H, W), bool); pm[idx] = paint
    scr = np.tile(scratch_field(1024, 160, 91, 4, 22, 1, curved=0.3), (H // 1024, W // 1024)) * pm
    BCi = BCi * (1 - 0.06 * scr[..., None]) + C(150, 150, 146)[None, None, :] * 0.06 * scr[..., None]
    RO += 0.10 * scr; HG -= 0.005 * scr
    BC = _dilate(BCi, valid); ORM = _dilate(np.dstack([np.clip(OC, 0, 1), np.clip(RO, 0.05, 1), np.clip(MT, 0, 1)]), valid)
    NM = _dilate(_nmap_from_height(HG, valid, ISL, px_mm), valid)
    return [save(out, "T_F4S_BC.jpg", BC, q=88), save(out, "T_F4S_N.jpg", NM, q=86), save(out, "T_F4S_ORM.jpg", ORM, q=84)]


def bake_details(P, N, Pm, part, cls, bc, rough, metal, occ, hgt, edge, cav, low, mid, brk, fine, px_mm):
    """Per-part panel lines, rivets, weld seams, stencils, soot, slots."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    pw = max(px_mm / 1000.0, 0.0004)                 # one texel in metres
    def ink(sel, m, col=STENCIL, depth=0.003, worn=True):
        m = np.clip(m, 0, 1) * sel
        if worn: m = m * (0.85 + 0.15 * sstep(0.2, 0.7, brk))
        bc[:] = bc * (1 - m[:, None]) + col * m[:, None]; hgt[:] += depth * m; rough[:] += 0.06 * m
    def groove(sel, d, w=None, depth=0.10, dark=0.45):
        w = w or 1.1 * pw
        g = sstep(w, 0.0, np.abs(d)) * sel
        hgt[:] -= depth * g; bc[:] *= (1 - dark * g)[:, None]; occ[:] -= 0.35 * g
        return g
    def bead(sel, d, w=0.004, h=0.25):
        b = sstep(w, 0.0, np.abs(d)) * sel
        hgt[:] += h * np.sqrt(np.clip(1 - (d / w) ** 2, 0, 1)) * sel; bc[:] *= (1 - 0.04 * b)[:, None]
    def rivets(sel, du, dv, r=0.0022, h=0.12):
        d = np.hypot(du, dv) / r; f = np.clip(1 - d * d, 0, 1) ** 0.5 * sel
        hgt[:] += h * f; bc[:] *= (1 - 0.05 * f)[:, None]
    def screws(sel, du, dv, r=0.0032):
        d = np.hypot(du, dv) / r; f = np.clip(1 - d * d, 0, 1) ** 0.5 * sel
        slot = (np.abs(du) < r * 0.22) * (d < 0.8) * sel
        hgt[:] += 0.10 * f - 0.15 * slot; bc[:] *= (1 - 0.10 * f - 0.25 * slot)[:, None]; occ[:] -= 0.2 * slot
    def rowd(c_, p): return (c_ / p + 0.5) % 1.0 * p - p / 2
    def rect(sel, u, v, u0, u1, v0, v1):
        """distance field of a rectangle outline in (u, v) plus the inside mask"""
        inside = (u > u0) & (u < u1) & (v > v0) & (v < v1)
        d = np.minimum(np.minimum(np.abs(u - u0), np.abs(u - u1)), np.minimum(np.abs(v - v0), np.abs(v - v1)))
        on = ((u > u0 - 0.004) & (u < u1 + 0.004) & (v > v0 - 0.004) & (v < v1 + 0.004))
        return np.where(on, d, 1.0), inside
    def text(sel, lines, c_, au, av, h, nax, nmin=0.5, col=STENCIL, worn=True):
        ink(sel, text_mask(P, N, lines, c_, au, av, h, nax, nmin), col, worn=worn)

    # ---------------- pylons
    for kind, c in PYL.items():
        pre = c["pre"]; H = c["H"]
        sel = part == pre + "_body"
        if sel.any():
            side = sel & (np.abs(nx) > 0.55)
            groove(side, y + 0.045)                                   # top fairing strip line
            rivets(side & (y > -0.06), rowd(z, 0.028), y + 0.022)
            for zz in (c["zl"] - 0.02, 0.0, c["zt"] + 0.04):          # vertical frame lines with rivet rows
                groove(side & (y < -0.05) & (y > -H + 0.02), z - zz)
                rivets(side & (y < -0.06) & (y > -H + 0.03), z - zz - 0.012, rowd(y, 0.026))
            d, ins = rect(side, z, y, -0.38, -0.06, -H + 0.05, -0.085)    # access panel with screws
            groove(side, d); screws(side & (np.abs(d) < 0.012), rowd(z + 0.02, 0.07), np.minimum(np.abs(y + H - 0.062), np.abs(y + 0.097)))
            bot = sel & (ny < -0.6)
            groove(bot, np.abs(x) - 0.05)
            text(side & (nx > 0), ["NO STEP"], (a_x(c, 0.25), -0.09, 0.25), (0, 0, -1), (0, -1, 0), 0.030, (1, 0, 0))
            text(side & (nx < 0), ["NO STEP"], (-a_x(c, 0.25), -0.09, 0.25), (0, 0, 1), (0, -1, 0), 0.030, (-1, 0, 0))
            lab = {"in": "STA 2 / 8", "out": "STA 1 / 9", "ctr": "STA 5"}[kind]
            text(side & (nx > 0), [lab], (a_x(c, -0.55), -0.11, -0.55 if kind != "ctr" else -0.30), (0, 0, -1), (0, -1, 0), 0.03, (1, 0, 0))
            text(side & (nx < 0), [lab], (-a_x(c, -0.55), -0.11, -0.55 if kind != "ctr" else -0.30), (0, 0, 1), (0, -1, 0), 0.03, (-1, 0, 0))
            text(side & (nx > 0), ["SAFETY PIN"], (a_x(c, -0.20), -H * 0.55 + 0.035, -0.20), (0, 0, -1), (0, -1, 0), 0.012, (1, 0, 0))
            # exhaust-free underside: a little hydraulic seep down the trailing edge
            seep = sel & (z < c["zt"] + 0.1) & (np.abs(nx) > 0.5)
            ink(seep, 0.25 * sstep(0.3, 0.9, fbm(Pm, 1 / 6.0, 3, 61, aniso=(1, 0.1, 1))), C(120, 104, 70), 0.0, worn=False)
        sel = part == pre + "_rack"
        if sel.any():
            bot = sel & (ny < -0.6)
            for zz in (LUG, -LUG):   # hook slots in the rack face
                d, ins = rect(bot, x, z, -0.011, 0.011, zz - 0.024, zz + 0.024)
                ink(bot & ins, 1.0, SOOT, -0.3, worn=False); groove(bot, d)
            screws(bot & (np.abs(np.abs(x) - 0.030) < 0.006), np.abs(x) - 0.030, rowd(z, 0.08))
    # ---------------- LAU-7 rail (local frame: slot face y = 0 facing -Y)
    sel = part == "rl_body"
    if sel.any():
        face = sel & (ny < -0.6)
        ink(face & (np.abs(x) < 0.0115), 0.9, DARK, -0.25, worn=False)         # hanger slot
        side = sel & (np.abs(nx) > 0.6)
        for zz in (0.30, -0.35, -0.95, -1.55):
            groove(sel & (z < 0.40), z - zz)
        rivets(side & (z < 0.40), rowd(z, 0.03), y - 0.120)
        text(side & (nx > 0), ["LAU-7/A"], (RAIL_W / 2, 0.075, -0.65), (0, 0, -1), (0, -1, 0), 0.018, (1, 0, 0))
        text(side & (nx < 0), ["LAU-7/A"], (-RAIL_W / 2, 0.075, -0.65), (0, 0, 1), (0, -1, 0), 0.018, (-1, 0, 0))
        nose = sel & (z > RAIL_F - 0.36)
        ink(nose, 0.12 * sstep(0.0, 0.8, mid * 0.5 + 0.5), GRIME, 0.0, worn=False)
    sel = part == "rl_panel"
    if sel.any():
        sd = sel & (np.abs(nx) > 0.6); screws(sd, rowd(z, 0.06), np.minimum(np.abs(y - 0.036), np.abs(y - 0.099)))
    # ---------------- tanks
    for gal, c in TANK.items():
        pre = c["pre"]; R = c["R"]; sel = part == pre + "_shell"
        if not sel.any(): continue
        r_ = np.hypot(x, y + R)
        for zz in (c["zc0"], c["zc1"], (c["zc0"] + c["zc1"]) / 2 + 0.2, c["zt"] + 0.30):
            bead(sel, z - zz, 0.0035, 0.20)
        bead(sel & (z < c["zc0"]) & (z > c["zt"] + 0.3), x, 0.003, 0.15)          # longitudinal seam along the bottom
        top = sel & (y > -0.02)
        for zz in (LUG, -LUG):   # riveted lug doublers
            d, ins = rect(top, x, z, -0.055, 0.055, zz - 0.085, zz + 0.085)
            groove(top, d, depth=0.06, dark=0.25)
            nearx = np.abs(np.abs(x) - 0.055) < np.abs(np.abs(z - zz) - 0.085)
            rivets(top & ins & (d < 0.016), np.where(nearx, rowd(z - zz, 0.02), rowd(x, 0.02)), d - 0.009)
        lab = f"{gal} GAL"
        for s_ in (1, -1):
            sd = sel & (s_ * x > R * 0.6)
            text(sd, [lab], (s_ * R, -R, 0.35), (0, 0, -s_), (0, -1, 0), 0.055, (s_, 0, 0))
            text(sd, ["FUEL TANK - JP-5"], (s_ * R, -R - 0.075, 0.35), (0, 0, -s_), (0, -1, 0), 0.020, (s_, 0, 0))
        zf_ = -0.95 if gal == 370 else -1.45
        text(top, ["JP-5"], (0.0, 0.0, zf_ + 0.11), (-1, 0, 0), (0, 0, -1), 0.022, (0, 1, 0), 0.3)
        text(top, ["NO STEP"], (0.0, 0.0, 0.62), (-1, 0, 0), (0, 0, -1), 0.026, (0, 1, 0), 0.3)
        # fuel weep from the filler aft, deck grime on the belly, exhaust-side soiling on the tail cone
        dzf = zf_ - z
        weep = sel & (dzf > 0) & (dzf < 0.9) & (np.abs(x) < 0.06 + 0.10 * dzf)
        ink(weep, 0.16 * np.exp(-np.abs(x) / 0.03) * sstep(0.9, 0.0, dzf) * (0.6 + 0.4 * fine), FUEL, 0.0, worn=False)
        # handling grime ring round the filler cap, scuffs under the sway-brace pads, faint streaks aft of the fittings
        df = np.hypot(x, z - zf_)
        ink(top, 0.10 * sstep(0.105, 0.065, df) * sstep(0.055, 0.062, df), GRIME, 0.0, worn=False)
        pk = PYL["out" if gal == 370 else "ctr"]
        for zb in (pk["sb"], -pk["sb"]):
            for sx in (1, -1):
                dp = np.hypot(x - sx * pk["padx"], z - zb)
                ink(top, 0.13 * sstep(0.05, 0.025, dp) * (0.7 + 0.3 * fine), GRIME, 0.0, worn=False)
        for z0, w0 in ((LUG, 0.02), (-LUG, 0.02), (0.13, 0.03), (-0.13, 0.03)) + (((-1.96, 0.03),) if gal == 600 else ()):
            dz0 = z0 - z
            ink(top & (dz0 > 0.02), 0.06 * np.exp(-(x / (w0 + 0.05 * dz0)) ** 2) * sstep(0.7, 0.0, dz0) * (0.8 + 0.2 * fine), GRIME, 0.0, worn=False)
        zd = c["zc1"] - 0.30; dzd = zd - z
        ink(sel & (y < -2 * R + 0.06) & (dzd > 0.01), 0.07 * np.exp(-(x / (0.015 + 0.04 * dzd)) ** 2) * sstep(0.8, 0.0, dzd), FUEL, 0.0, worn=False)
    for gal in (370, 600):
        pre = TANK[gal]["pre"]
        sel = part == pre + "_filler"
        if sel.any():
            screws(sel & (ny > 0.6), rowd(np.degrees(np.arctan2(x, z - (-0.95 if gal == 370 else -1.45))) / 360.0 * 0.30, 0.0375), np.hypot(x, z - (-0.95 if gal == 370 else -1.45)) - 0.048)
    # ---------------- missiles
    def body_marks(prefix, Rb, Ya, joints, nose_z, tail_z, labels, desig, desig_z, th):
        sel = np.isin(part, [prefix + "_body", prefix + "_bandY", prefix + "_bandB"])
        if not sel.any(): return
        r_ = np.hypot(x, y - Ya); ang = np.arctan2(y - Ya, x)
        for zz in joints:   # section joints: screws round the ring
            screws(sel, rowd(ang * Rb, 2 * math.pi * Rb / 8), z - zz - 0.012, 0.0028)
            screws(sel, rowd(ang * Rb + math.pi * Rb / 8, 2 * math.pi * Rb / 8), z - zz + 0.012, 0.0028)
        noz = sel & (z < tail_z + 0.16) & (r_ < Rb * 0.92)
        ink(noz, 1.0, SOOT, 0.0, worn=False); rough[noz] = 0.8
        soot = sel & (z < tail_z + 0.10) & (r_ >= Rb * 0.92)
        ink(soot, 0.45 * sstep(tail_z + 0.10, tail_z, z), SOOT, 0.0, worn=False)
        for s_ in (1, -1):
            sd = sel & (s_ * nx > 0.75)
            for zc, txt in labels:
                text(sd, [txt], (s_ * Rb, Ya, zc), (0, 0, -s_), (0, -1, 0), th, (s_, 0, 0), 0.75, worn=False)
            text(sd, [desig], (s_ * Rb, Ya - 0.035 if Rb > 0.08 else Ya - 0.024, desig_z), (0, 0, -s_), (0, -1, 0), th * 0.8, (s_, 0, 0), 0.75, worn=False)
    body_marks("a9", R9, Y9, (J9["guid"], J9["war"]), N9, T9,
               [(N9 - 0.36, "GUIDANCE SECTION"), (J9["war"] + 0.20, "WARHEAD"), (-0.95, "ROCKET MOTOR")], "AIM-9B", -0.95, 0.011)
    body_marks("a7", R7, Y7, (J7["guid"], J7["ctl"], J7["war"]), N7, T7,
               [(J7["guid"] + 0.28, "GUIDANCE SECTION"), (J7["war"] + 0.17, "WARHEAD"), (-1.05, "ROCKET MOTOR")], "AIM-7D", J7["guid"] + 0.28, 0.016)
    sel = part == "a7_radome"
    if sel.any():
        rough[sel] += (0.06 * sstep(N7 - 0.25, N7, z))[sel]
        ink(sel, 0.25 * sstep(N7 - 0.12, N7, z) * (0.5 + 0.5 * brk), GRIME, 0.0, worn=False)     # rain-erosion dulling at the tip
    for pfx in ("a9_fin", "a9_canard", "a7_wing", "a7_fin"):
        sel = part == pfx
        if sel.any():   # leading-edge dulling and a hinge-line screw row
            le = sel & (edge > 0.3)
            ink(le, 0.15, GRIME, 0.0, worn=False)
    # ---------------- REMOVE BEFORE FLIGHT streamers (both faces)
    for pfx in ("pi", "po", "pc"):
        sel = part == pfx + "_streamer"
        if sel.any():
            c = PYL[{"pi": "in", "po": "out", "pc": "ctr"}[pfx]]
            a, _ = pyl_outline(c, -0.20); x0 = a * (1 - 0.14 * 0.55) + 0.012
            Pu = P if pfx == "pi" else unroll_streamer(P, streamer_path({"pi": "in", "po": "out", "pc": "ctr"}[pfx], 0))
            mk = text_mask(Pu, N, ["REMOVE BEFORE FLIGHT"], (x0, -c["H"] * 0.55 - 0.18, -0.24), (0, -1, 0), (0, 0, -1), 0.020, (1, 0, 0), -2.0)
            ink(sel, mk, C(236, 232, 220), 0.0, worn=False)
    sel = part == "a9_streamer"
    if sel.any():
        mk = text_mask(P, N, ["REMOVE BEFORE FLIGHT"], (0.0, Y9 - R9 - 0.14, N9 - 0.08), (0, -1, 0), (1, 0, 0), 0.018, (0, 0, 1), -2.0)
        ink(sel, mk, C(236, 232, 220), 0.0, worn=False)

def a_x(c, z):
    a, _ = pyl_outline(c, z); return a


# =================================================================== FX textures (premultiplied for additive use)
def bake_fx(out):
    from textures import save
    rng = np.random.default_rng(7)
    def nz(h, w, sy, seed):
        from textures import noise
        return noise(h, w, 2.0, sx=1.0, sy=sy, seed=seed)
    files = []
    # core: blue-white cone, bright on the axis
    h, w = 512, 128; v = (np.arange(h)[:, None] + 0.5) / h; u = (np.arange(w)[None, :] + 0.5) / w * 2 - 1
    e = np.clip(1 - np.abs(u) ** 2, 0, 1) ** 2.2
    env = np.clip(v / 0.03, 0, 1) * (1 - v) ** 0.9
    a = np.clip(e * env * (0.95 + 0.05 * nz(h, w, 8, 1)), 0, 1) * 0.75
    col = np.dstack([0.55 + 0.35 * e, 0.70 + 0.25 * e, np.ones_like(e)]) * a[..., None]
    files.append(save(out, "T_F4S_FX_Core.png", col, alpha=a))
    # flame: yellow-orange at the exit to deep orange-red, soft turbulent edges
    h, w = 512, 128; v = (np.arange(h)[:, None] + 0.5) / h; u = (np.arange(w)[None, :] + 0.5) / w * 2 - 1
    turb = nz(h, w, 10, 2); turb2 = nz(h, w, 3, 3)
    width = 0.55 + 0.35 * np.clip(v / 0.35, 0, 1) - 0.25 * np.clip((v - 0.6) / 0.4, 0, 1)
    e = np.clip(1 - (np.abs(u) / (width + 0.06 * turb2)) ** 2, 0, 1) ** 1.6
    env = np.clip(v / 0.04, 0, 1) * np.clip((1 - v) / 0.55, 0, 1) ** 1.3
    a = np.clip(e * env * (0.80 + 0.25 * turb), 0, 1) * 0.85
    hot = np.clip(1 - v / 0.45, 0, 1)
    col = np.dstack([np.ones_like(v) * 1.0 + 0 * u, 0.30 + 0.38 * hot + 0 * u, 0.06 + 0.16 * hot ** 2 + 0 * u])
    col = col * (0.75 + 0.25 * e[..., None]) * a[..., None]
    files.append(save(out, "T_F4S_FX_Flame.png", col, alpha=a))
    # shock diamonds: 5 soft elliptical lozenges, evenly spaced on the jet axis, shrinking and fading downstream
    h, w = 512, 128; v = (np.arange(h)[:, None] + 0.5) / h; u = (np.arange(w)[None, :] + 0.5) / w * 2 - 1
    a = np.zeros((h, w))
    for i in range(5):
        vc = 0.08 + 0.19 * i; hw = 0.80 - 0.08 * i; hh = 0.100 - 0.009 * i
        d2 = (np.abs(u) / hw) ** 1.6 + (np.abs(v - vc) / hh) ** 1.6       # rounded lozenge (between ellipse and rhombus)
        a = a + np.clip(1 - d2, 0, 1) ** 1.1 * (0.80 - 0.14 * i)
    a = np.clip(a, 0, 1)
    hot = np.clip(1 - v / 0.9, 0, 1)
    col = np.dstack([np.ones_like(a), 0.72 + 0.22 * hot + 0 * a, 0.45 + 0.40 * hot + 0 * a]) * a[..., None]
    files.append(save(out, "T_F4S_FX_Diamonds.png", col, alpha=a))
    # end-on disc (core cap / dry glow cap): radial, white (tinted by the material factor)
    n = 128; yy, xx = np.mgrid[0:n, 0:n]; r = np.hypot(xx + 0.5 - n / 2, yy + 0.5 - n / 2) / (n / 2)
    a = np.clip(1 - r ** 2, 0, 1) ** 1.5
    files.append(save(out, "T_F4S_FX_Cap.png", np.dstack([a, a, a]), alpha=a))
    # dry-thrust heat glow: faint dull orange, short
    h, w = 256, 64; v = (np.arange(h)[:, None] + 0.5) / h; u = (np.arange(w)[None, :] + 0.5) / w * 2 - 1
    e = np.clip(1 - np.abs(u) ** 2, 0, 1) ** 2; a = np.clip(e * np.clip(v / 0.05, 0, 1) * (1 - v) ** 2.0, 0, 1) * 0.6
    col = np.dstack([np.ones_like(a), 0.42 + 0 * a, 0.16 + 0 * a]) * a[..., None]
    files.append(save(out, "T_F4S_FX_Glow.png", col, alpha=a))
    # J79 dry smoke trail: charcoal wisps (normal alpha blend, not additive)
    h, w = 512, 128; v = (np.arange(h)[:, None] + 0.5) / h; u = (np.arange(w)[None, :] + 0.5) / w * 2 - 1
    t1 = nz(h, w, 6, 11); t2 = nz(h, w, 2, 12)
    width = 0.45 + 0.50 * v ** 0.6
    e = np.clip(1 - (np.abs(u + 0.05 * t2) / width) ** 2, 0, 1) ** 1.3
    env = np.clip(v / 0.10, 0, 1) * np.clip((1 - v) / 0.6, 0, 1)
    a = np.clip(e * env * (0.55 + 0.35 * t1), 0, 1) * 0.60
    col = np.dstack([0.25 + 0.04 * t1, 0.245 + 0.04 * t1, 0.24 + 0.04 * t1]) * np.ones_like(a)[..., None]
    files.append(save(out, "T_F4S_FX_Smoke.png", np.clip(col, 0, 1), alpha=a))
    # hot turbine face: dark centre cone, glowing blade ring dark red to orange, dark duct edge
    n = 256; yy, xx = np.mgrid[0:n, 0:n]; dx = xx + 0.5 - n / 2; dy = yy + 0.5 - n / 2
    r = np.hypot(dx, dy) / (n / 2); th = np.arctan2(dy, dx)
    blades = 0.5 + 0.5 * np.cos(th * 32 + r * 3.0)
    ring = sstep(0.22, 0.32, r) * sstep(1.0, 0.86, r)
    heat = ring * (0.55 + 0.45 * blades) * (1 - 0.35 * r)
    col = np.dstack([0.10 + 0.90 * heat, 0.01 + 0.36 * heat ** 2, 0.005 + 0.08 * heat ** 3])
    cone = sstep(0.24, 0.10, r)
    col = col * (1 - cone[..., None]) + np.array([0.20, 0.03, 0.01]) * cone[..., None]
    col *= (r < 1.0)[..., None]
    files.append(save(out, "T_F4S_FX_Turbine.png", np.clip(col, 0, 1)))
    return files

def make_textures(out):
    return bake_atlas(out) + bake_fx(out)


# =================================================================== materials
def _lin(*s): return tuple(round((c / 255) ** 2.2, 4) for c in s)
_ATL = dict(n="T_F4S_N.jpg", orm="T_F4S_ORM.jpg", mr="T_F4S_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0)
_VAR = ("Live", "Practice", "Inert")
MATS = {
    "M_F4S_Atlas":        dict(bc="T_F4S_BC.jpg", **_ATL),
    # missile colour bands (1962 Navy practice): yellow = live high-explosive warhead, brown = live rocket motor,
    # blue = inert / practice. Variants: Live (yellow + brown), Practice (blue warhead band, live motor), Inert (both blue)
    "M_F4S_BandWarhead":  dict(color=_lin(214, 168, 24), **_ATL,
                               variants={"Live": "M_F4S_BandWarhead", "Practice": "M_F4S_BandPractice", "Inert": "M_F4S_BandPractice"}),
    "M_F4S_BandMotor":    dict(color=_lin(104, 66, 38), **_ATL,
                               variants={"Live": "M_F4S_BandMotor", "Practice": "M_F4S_BandMotor", "Inert": "M_F4S_BandPractice"}),
    "M_F4S_BandPractice": dict(color=_lin(38, 86, 160), **_ATL),
    "M_F4S_Dome":         dict(color=_lin(58, 62, 58), rough=0.06, metal=0.0, tile=1.0,
                               gltf_ext={"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.03}}),
    "M_F4S_PlumeCore":    dict(bc="T_F4S_FX_Core.png", tile=1.0, unlit=True, blend=True, double=True),
    "M_F4S_PlumeCap":     dict(bc="T_F4S_FX_Cap.png", color=(0.85, 0.92, 1.0), tile=1.0, unlit=True, blend=True, double=True),
    "M_F4S_PlumeFlame":   dict(bc="T_F4S_FX_Flame.png", tile=1.0, unlit=True, blend=True, double=True),
    "M_F4S_PlumeDiamonds": dict(bc="T_F4S_FX_Diamonds.png", tile=1.0, unlit=True, blend=True, double=True),
    "M_F4S_DryGlow":      dict(bc="T_F4S_FX_Glow.png", tile=1.0, unlit=True, blend=True, double=True),
    "M_F4S_DryCap":       dict(bc="T_F4S_FX_Cap.png", color=(0.55, 0.20, 0.06), alpha=0.5, tile=1.0, unlit=True, blend=True, double=True),
    "M_F4S_DrySmoke":     dict(bc="T_F4S_FX_Smoke.png", tile=1.0, rough=1.0, metal=0.0, blend=True, double=True),
    "M_F4S_TurbineFace":  dict(bc="T_F4S_FX_Turbine.png", emit_tex="T_F4S_FX_Turbine.png", emit=(1.0, 1.0, 1.0), emit_strength=2.0,
                               tile=1.0, rough=0.9, metal=0.0, double=True),
}


# =================================================================== registration
def _sock(name, pos, euler=None, parent=None):
    d = dict(name=name, pos=tuple(round(float(v), 5) for v in pos))
    if euler is not None: d["euler_deg"] = euler
    if parent: d["parent"] = parent
    return d

SOCKETS = {
    "Pylon_F4_Inboard": [_sock("Store", (0, -PYL["in"]["H"], 0)),
                         _sock("Rail_L", RAIL_S, (0.0, 0.0, RAIL_CANT), "Rail_L"),
                         _sock("Rail_R", (-RAIL_S[0], RAIL_S[1], RAIL_S[2]), (0.0, 0.0, -RAIL_CANT), "Rail_R")],
    "Pylon_F4_Outboard": [_sock("Store", (0, -PYL["out"]["H"], 0))],
    "Pylon_F4_Centerline": [_sock("Store", (0, -PYL["ctr"]["H"], 0))],
    "AIM9B_Sidewinder": [_sock("Exhaust", (0, Y9, T9), (0.0, 180.0, 0.0)), _sock("Seeker", (0, Y9, N9))],
    "AIM7D_Sparrow": [_sock("Exhaust", (0, Y7, T7), (0.0, 180.0, 0.0)), _sock("Seeker", (0, Y7, N7))],
}
PARENTS = {"AIM9B_Sidewinder": {f"Rolleron_{k}": f"Fin_{k}" for k in range(4)}}
LIGHTS = {"F4B_Burner_Plume": [dict(type="point", name="BurnerGlow", pos=(0.0, 0.0, 1.4 + BURN_DZ), color=(1.0, 0.48, 0.16),
                                    lumens=90000, range_m=35.0, node="Plume_Flame", shadows=False, flicker=0.15)]}
_HANG = dict(floor=False, ceiling=False, wall=False, refine=0.0)
# vertex AO is off on the thin-plate stores (voxel AO blackens fin and canard roots); occlusion lives in the ORM maps
AO = {"Pylon_F4_Inboard": dict(off=True), "Pylon_F4_Outboard": dict(off=True), "Pylon_F4_Centerline": dict(off=True),
      "Tank_F4_370": _HANG, "Tank_F4_600": _HANG, "AIM9B_Sidewinder": dict(off=True), "AIM7D_Sparrow": dict(off=True),
      "F4B_Burner_Plume": dict(off=True), "F4B_Dry_Exhaust": dict(off=True)}


def _desc():
    ci, co, cc = PYL["in"], PYL["out"], PYL["ctr"]
    def fp(c): return f"{c['zf'] - c['za']:.2f} x {2 * c['hw']:.2f} m"
    v370, v600 = tank_volume(TANK[370]) / 0.0037854, tank_volume(TANK[600]) / 0.0037854
    pin = ("Node SafetyPin (extras remove_before_flight): ejector safety pin with a red REMOVE BEFORE FLIGHT streamer; hide it in "
           "flight. ")
    return {
    "Pylon_F4_Inboard":
        f"F-4B inboard wing pylon (stations 2 / 8, the Navy Sparrow-launcher pylon) with two LAU-7/A Sidewinder rails on shoulder "
        f"standoffs. Gloss insignia white swept pylon, footprint {fp(ci)} (attach face), {ci['H']:.2f} m deep to the ejector rack; "
        "raked leading edge, tapered trailing edge, panel lines, rivet rows, screwed access panel, light gull grey rack plate with "
        "two hook slots 30 in (0.762 m) apart, four cad-plated sway-brace arms and pads, cartridge breech caps, stencils. Rails: "
        f"light gull grey, 2.79 x 0.107 x 0.137 m, rounded nose fairing, hanger slot, canted {RAIL_CANT:.0f} deg outboard-down. "
        "Origin = top centre of the attach face (= SOCKET_Sta2 / Sta8, identity); hangs in -Y; symmetric, one asset for both wings. "
        f"Sockets: Store (0,-{ci['H']:.2f},0) at the rack face, lug midpoint (tanks / bombs); Rail_L ({RAIL_S[0]},{RAIL_S[1]},{RAIL_S[2]}) "
        f"euler (0,0,+{RAIL_CANT:.0f}) and Rail_R (-{RAIL_S[0]},{RAIL_S[1]},{RAIL_S[2]}) euler (0,0,-{RAIL_CANT:.0f}): forward missile-hanger "
        "point on each rail's slot face, oriented so AIM9B_Sidewinder attaches with no extra rotation (its +Y points at the rail). "
        "Nodes Rail_L / Rail_R (rail + standoffs; hide both for a clean pylon; the rail sockets ride them). " + pin +
        "Hulls: pylon body, plus one per rail under holders Rail_L / Rail_R.",
    "Pylon_F4_Outboard":
        f"F-4B outboard wing pylon (stations 1 / 9, wet, for the 370 gal tank). Gloss insignia white, footprint {fp(co)}, "
        f"{co['H']:.2f} m deep; raked leading edge, panel lines, rivets, access panel, grey rack plate with hook slots 0.762 m apart, "
        "four sway braces seated on the 0.73 m 370 gal tank, stencils. Origin = top centre of the attach face (= SOCKET_Sta1 / Sta9, identity); "
        f"hangs in -Y; symmetric. Socket Store (0,-{co['H']:.2f},0): Tank_F4_370 attaches with identity rotation. " + pin + "1 hull.",
    "Pylon_F4_Centerline":
        f"F-4B centreline pylon (station 5). Gloss insignia white, footprint {fp(cc)}, {cc['H']:.2f} m deep; panel lines, rivets, "
        "rack with hook slots 0.762 m apart, sway braces seated on the 0.78 m 600 gal tank, STA 5 stencil. Origin = top centre of "
        f"the attach face (= SOCKET_Sta5, identity); hangs in -Y. Socket Store (0,-{cc['H']:.2f},0): Tank_F4_600 attaches with identity "
        "rotation. " + pin + "1 hull.",
    "Tank_F4_370":
        f"370 US gal external wing tank (outboard stations): welded gloss insignia white shell {2 * TANK[370]['R']:.2f} m dia x "
        f"{TANK[370]['zn'] - TANK[370]['zt'] + 0.035:.2f} m (lathed volume {v370:.0f} gal), ogive nose, long tapering tail cone, "
        "seam beads, bottom seam, two cad-plated lugs 30 in apart on riveted doublers, fuel / air couplings, gravity filler cap, drain "
        "valve, 370 GAL / FUEL TANK - JP-5 / NO STEP stencils, filler weep and belly grime. Origin = top centreline at the lug midpoint "
        f"(axis at y = -{TANK[370]['R']:.2f}); attaches to Pylon_F4_Outboard SOCKET_Store with identity rotation. Node Flange: small "
        "horizontal stabilising flange on the tail cone, modelled on the +X side (left wing outboard); for the RIGHT wing rotate "
        "Flange 180 deg about +Z (pivot on the tank axis) so it sits outboard. 2 hulls.",
    "Tank_F4_600":
        f"600 US gal external centreline tank: welded gloss insignia white shell {2 * TANK[600]['R']:.2f} m dia x "
        f"{TANK[600]['zn'] - TANK[600]['zt'] + 0.035:.2f} m (lathed volume {v600:.0f} gal), pointed ogive nose and tail, seam beads, "
        "two lugs 30 in apart on riveted doublers, couplings, filler cap, aft sway-brace fitting on the tail cone, drain valve, "
        "600 GAL / JP-5 / NO STEP stencils, weep and grime. Origin = top centreline at the lug midpoint (axis at y = -0.39); attaches "
        "to Pylon_F4_Centerline SOCKET_Store with identity rotation. 2 hulls.",
    "AIM9B_Sidewinder":
        f"AIM-9B Sidewinder (ex AAM-N-7), visual model: 2.83 m, 0.127 m body, gloss white, blunt dark IR seeker dome, guidance "
        f"section with four delta canards (span 0.46 m), warhead and rocket-motor sections with screwed joint rings, four swept tail "
        f"fins (span 0.56 m) with natural-metal rollerons, three cad-plated hangers on the top centreline (z = 0, -0.62, -1.57), "
        "umbilical fairing, nozzle soot, black stencils. Bands are swappable materials (KHR_materials_variants): Live = yellow "
        "warhead band + brown motor band; Practice = blue warhead band; Inert = both blue. Origin = forward hanger on the top "
        f"centreline at the rail slot face, 12 mm above the skin (body axis at y = {Y9:.4f}); +Z forward; attaches to Pylon_F4_Inboard "
        "SOCKET_Rail_L / _R with no extra rotation. Canards and fins in an X (45 deg off the hangers). Nodes: Canard_0..3 (moving "
        f"controls: rotate about the radial axis (cos a, sin a, 0), a = 45/135/225/315 deg, pivot on the shaft at z = {CAN9_PIV:.2f}); "
        "Fin_0..3 (fixed, separate for damage); Rolleron_0..3 (children of Fin_k, spin about the fin normal (-sin a, cos a, 0)); "
        "DomeCover (red seeker-dome cover with a REMOVE BEFORE FLIGHT streamer, extras remove_before_flight; hide before launch). "
        "Sockets Exhaust (tail, +Z aft) and Seeker (dome tip). 5 hulls.",
    "AIM7D_Sparrow":
        f"AIM-7D Sparrow III (ex AAM-N-6a), visual model: 3.66 m, 0.203 m (8 in) body, gloss white with a cream ogive radome, "
        "guidance, control, warhead and motor sections with screwed joint rings, four moving delta wings (span 1.02 m) on hinge "
        "fairings, four fixed clipped-delta tail fins (span 0.81 m), two cad-plated suspension hooks 30 in (0.762 m) apart, umbilical "
        "fairing, aft rear-receiver fairings, nozzle soot, black stencils. Bands as AIM9B (Live / Practice / Inert variants). "
        f"Origin = midpoint between the hooks on their shoulder face, 25 mm above the skin (body axis at y = {Y7:.4f}); +Z forward; "
        "attaches to F4B_Phantom SOCKET_Well_LF / LR / RF / RR with identity rotation (semi-recessed: the top ~0.06 m of the body sits in "
        "the well). Wings and fins in an X. Nodes Wing_0..3 (rotate about the radial axis (cos a, sin a, 0), a = 45/135/225/315 deg, "
        f"pivot at z = {WING7_PIV}) and Fin_0..3 (fixed). Sockets Exhaust (+Z aft) and Seeker. 6 hulls.",
    "F4B_Burner_Plume":
        f"J79 afterburner plume FX for one engine, built for the OPEN nozzle: {BURN_D:.2f} m exit (F4B_Phantom control nozzle = 1), "
        f"starting at the open petal lip {BURN_DZ * 1000:.0f} mm aft of the socket (layer pivots there; for a smaller opening scale "
        f"X/Y by D / {BURN_D:.2f} about the pivot; scale Z for thrust). Crossed cards about the jet axis, unlit, alpha-blended, double-sided, textures "
        "premultiplied: DRAW ADDITIVELY in-engine. Nodes (one per layer, pivot at the open-lip centre, scale / fade each): Plume_Core "
        "(blue-white core cone 1.9 m + end-on exit disc), Plume_Flame (orange outer flame, 5.6 m), Plume_Diamonds (five shock "
        f"diamonds over 4.4 m); TurbineFace (optional emissive disc, 0.70 m dia, {-TURB_Z:.2f} m up the tailpipe, faces aft; HIDDEN BY "
        "DEFAULT (node extras hidden=true) because F4B_Phantom carries its own TurbineGlow_L/_R and tail cone 1.27 m inside the exit; "
        "show it only on an airframe without one). "
        "Origin = closed-nozzle exit centre, +Z downstream: attach at F4B_Phantom SOCKET_Exhaust_L / _R (its +Z points aft). One orange "
        "point light (BurnerGlow, 90,000 lm, node Plume_Flame) in the lights file. No collider.",
    "F4B_Dry_Exhaust":
        f"J79 dry (military / cruise) exhaust FX for one engine, same frame as F4B_Burner_Plume but built for the CLOSED nozzle: "
        f"{DRY_D:.2f} m exit (control nozzle = 0), starting at the socket (layer pivots there; scale X/Y by D / {DRY_D:.2f} for "
        "another opening). Dry_Glow (faint "
        "dull-orange heat glow 0.9 m + end-on disc, additive), Dry_Smoke (the J79's charcoal smoke trail, 9 m, normal alpha "
        "blend, lit) and TurbineFace (optional emissive disc, hidden by default as in the burner plume). Swap with the burner plume when the afterburner lights. "
        "No collider, no light.",
    }
DESC = _desc()

REG = {
    "Pylon_F4_Inboard": (pyl_in, "Vehicles", 3, "attach to F4B_Phantom SOCKET_Sta2 / SOCKET_Sta8 (identity rotation)", DESC["Pylon_F4_Inboard"]),
    "Pylon_F4_Outboard": (pyl_out, "Vehicles", 3, "attach to F4B_Phantom SOCKET_Sta1 / SOCKET_Sta9 (identity rotation)", DESC["Pylon_F4_Outboard"]),
    "Pylon_F4_Centerline": (pyl_ctr, "Vehicles", 3, "attach to F4B_Phantom SOCKET_Sta5 (identity rotation)", DESC["Pylon_F4_Centerline"]),
    "Tank_F4_370": (tank370, "Vehicles", 3, "attach to Pylon_F4_Outboard SOCKET_Store (identity rotation)", DESC["Tank_F4_370"]),
    "Tank_F4_600": (tank600, "Vehicles", 3, "attach to Pylon_F4_Centerline SOCKET_Store (identity rotation)", DESC["Tank_F4_600"]),
    "AIM9B_Sidewinder": (aim9, "Vehicles", 3, "attach to Pylon_F4_Inboard SOCKET_Rail_L / SOCKET_Rail_R", DESC["AIM9B_Sidewinder"]),
    "AIM7D_Sparrow": (aim7, "Vehicles", 3, "attach to F4B_Phantom SOCKET_Well_LF / LR / RF / RR (identity rotation)", DESC["AIM7D_Sparrow"]),
    "F4B_Burner_Plume": (plume, "FX", 2, "attach to F4B_Phantom SOCKET_Exhaust_L / SOCKET_Exhaust_R", DESC["F4B_Burner_Plume"]),
    "F4B_Dry_Exhaust": (dry, "FX", 2, "attach to F4B_Phantom SOCKET_Exhaust_L / SOCKET_Exhaust_R", DESC["F4B_Dry_Exhaust"]),
}

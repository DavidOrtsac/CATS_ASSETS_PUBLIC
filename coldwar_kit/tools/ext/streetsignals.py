"""Street and railroad signals of a small American town, 1960-62 (owner: street-signals worker).

Real hardware of the period at real dimensions, as game models (what shows from outside, plus the controller interior):
  TrafficSignal_Pedestal     corner pedestal signal: footing, cast transformer base, 4.5 in pole, two back-to-back 3-section
                             8 in heads on a post-top slipfitter, WALK / DONT WALK pedestrian signal, push-button box
  TrafficSignal_Head3_Span   one 3-section 8 in head with span-wire clamp, balance adjuster and disconnect hanger box
  TrafficController_Cabinet  pole-mounted sheet-steel controller cabinet: hinged door, police sub-door, louvres, hasp and
                             padlock, conduit + LB into the pole; inside an electromechanical dial timer with cam stack,
                             relays, terminal strips and laced wiring
  RRCrossing_FlasherMast     grade-crossing flashing-light signal: foundation, 5 in mast, crossbuck, 2 TRACKS sign, crossarm with
                             two pairs of back-to-back 12 in roundels (hoods, black backgrounds with white rings), bell, junction box
  RRCrossing_Gate            the same mast with a gate mechanism, counterweights and an 8.7 m striped wood arm with three lamps

All makers, model numbers and plates are invented (Vantree Signal Co., Oswell Foundry, Graymoor Signal & Supply Co.).
Paint: traffic heads, pedestrian signal, push-button box and slipfitter in federal yellow over cast aluminium; pole,
transformer base and controller cabinet in dark highway green over steel / cast iron; railroad mast and gate mechanism
in aluminium paint, flasher backgrounds, hoods and bell housing in black.

Frames: metres, +Y up, y = 0 at grade, front (traffic-facing side) +Z. The span head hangs from its origin (the span wire
clamp); the cabinet's origin is the axis of the 4.5 in pole it clamps to, at grade.

Texturing (as ext/ordnance.py): one 2048 atlas set T_Sig_BC/N/ORM (material M_Sig_Atlas) with unique per-part islands
(box or cylindrical projection, instanced parts share islands). make_textures() rasterises the LOD0 parts into the atlas
and shades every texel from its 3D position, normal and curvature: paint over primer over metal, chips only at edges and
touch points, rust bleeding from fasteners, road grime low down, sun fade on top, cast-in lettering and parting lines.
Sign faces use T_Sig_Signs_BC/N/ORM (2048 x 1024, M_Sig_Signs); the gate arm a tileable striped wood set
T_Sig_ArmWood_BC/N/ORM (2048 x 1024 over 1.63 x 0.81 m, M_Sig_ArmWood); lenses a 512 fresnel set T_Sig_Lens_BC/N and the
pedestrian messages T_Sig_Ped_BC (1024 x 512).
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, box_uv, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, chaikin

ATLAS = (2048, 2048)
SIGNS = (2048, 1024)
SIG_MAKER = "VANTREE SIGNAL CO."
FOUNDRY = "OSWELL FDRY."
RR_MAKER = "GRAYMOOR SIGNAL & SUPPLY CO."
ARM_TILE = 1.6256                       # metres per arm texture repeat along the arm (two 16 in stripe pairs)


def _lin(*s): return tuple(round((c / 255.0) ** 2.2, 4) for c in s)

# lamp colours: (off-state glass base colour sRGB, emissive linear colour, emissive strength)
LAMP = {"R": ((150, 20, 12), (1.0, 0.010, 0.004), 2.6), "Y": ((176, 98, 10), (1.0, 0.30, 0.008), 2.2),
        "G": ((22, 112, 92), (0.0, 0.85, 0.42), 1.4), "W": ((40, 40, 42), (0.86, 0.92, 1.0), 2.4),
        "O": ((40, 40, 42), (1.0, 0.30, 0.02), 2.4)}
LAMP_MAT = {"R": "M_Sig_LensRed", "Y": "M_Sig_LensAmber", "G": "M_Sig_LensGreen", "W": "M_Sig_Walk", "O": "M_Sig_DontWalk"}

MATS = {
    "M_Sig_Atlas":   dict(bc="T_Sig_BC.jpg", n="T_Sig_N.jpg", orm="T_Sig_ORM.jpg", mr="T_Sig_ORM.jpg", tile=1.0,
                          rough=1.0, metal=1.0, nscale=1.0),
    "M_Sig_Signs":   dict(bc="T_Sig_Signs_BC.jpg", n="T_Sig_Signs_N.jpg", orm="T_Sig_Signs_ORM.jpg", mr="T_Sig_Signs_ORM.jpg",
                          tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Sig_ArmWood": dict(bc="T_Sig_ArmWood_BC.jpg", n="T_Sig_ArmWood_N.jpg", orm="T_Sig_ArmWood_ORM.jpg", mr="T_Sig_ArmWood_ORM.jpg",
                          tile=ARM_TILE, rough=1.0, metal=0.0, nscale=1.0),
}
for _k, _mn in LAMP_MAT.items():
    _off, _em, _st = LAMP[_k]
    _tex = "T_Sig_Ped_BC.jpg" if _k in "WO" else "T_Sig_Lens_BC.jpg"
    _base = dict(bc=_tex, tile=1.0, metal=0.0)
    if _k not in "WO": _base["n"] = "T_Sig_Lens_N.jpg"; _base["nscale"] = 0.35
    MATS[_mn + "_Off"] = dict(_base, color=tuple(min(1.0, c * (1.0 if _k not in "WO" else 1.0)) for c in _lin(*_off)), rough=0.12)
    MATS[_mn + "_On"] = dict(_base, color=_lin(*_off), rough=0.12, emit=_em, emit_tex=_tex, emit_strength=_st)


# =================================================================== geometry helpers (metres)
def lz(prof, seg, x=0.0, y=0.0, sharp=40, arc=(0, 360)):
    """Lathe about an axis parallel to Z through (x, y). prof = [(r, z)] walked rear -> front, outside on the right."""
    return lathe(prof, seg, "M", sharp, arc=arc).xf(chain(T(x, y, 0), Rx(D(90))))

def lx(prof, seg, y=0.0, z=0.0, sharp=40, arc=(0, 360)):
    """Lathe about an axis parallel to X through (y, z). prof = [(r, x)] walked -X -> +X."""
    return lathe(prof, seg, "M", sharp, arc=arc).xf(chain(T(0, y, z), Rz(D(-90))))

def ly(prof, seg, x=0.0, z=0.0, sharp=40, arc=(0, 360)):
    """Lathe about an axis parallel to Y. prof = [(r, y)] walked bottom -> top."""
    return lathe(prof, seg, "M", sharp, arc=arc).xf(T(x, 0, z))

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
    """Skyline bottom-left packer (tallest first): returns [(x, y, w, h)] or None when it does not fit."""
    sz = [(max(2, int(math.ceil(w * d * dm))) + 2 * pad, max(2, int(math.ceil(h * d * dm))) + 2 * pad) for w, h, dm in rects]
    order = sorted(range(len(sz)), key=lambda i: (-sz[i][1], -sz[i][0]))
    sky = [[0, 0, W]]                                   # segments: x, y, width
    pos = [None] * len(sz)
    for i in order:
        w, h = sz[i]
        if w > W: return None
        best = None
        for j in range(len(sky)):
            x0 = sky[j][0]
            if x0 + w > W: break
            top = 0; rem = w; k = j
            while rem > 0:
                top = max(top, sky[k][1]); rem -= sky[k][2]; k += 1
            if top + h <= H and (best is None or top < best[0] or (top == best[0] and x0 < best[1])): best = (top, x0, j)
        if best is None: return None
        top, x0, j = best
        pos[i] = (x0, top, w, h)
        # replace covered segments
        new = [[x0, top + h, w]]; end = x0 + w; k = j
        while k < len(sky) and sky[k][0] < end:
            sx, sy_, sw = sky[k]
            if sx + sw > end: new.append([end, sy_, sx + sw - end])
            k += 1
        sky[j:k] = new
        m = [sky[0]]                                   # merge equal heights
        for sgm in sky[1:]:
            if sgm[1] == m[-1][1]: m[-1][2] += sgm[2]
            else: m.append(sgm)
        sky = m
    return pos


# =================================================================== parts, atlas UVs, assembly
class It:
    """One part: mesh in its group frame + texturing data. post = instance transforms (4x4) applied after the UVs,
    so instanced parts share one island. mat None = atlas part (UVs made here); else the mesh carries final UVs
    for that material. node / piv (asset space) tag lamp inserts and moving parts."""
    __slots__ = ("m", "part", "cls", "node", "post", "dens", "proj", "ax", "nsec", "polar", "mat", "piv")
    def __init__(s, m, part, cls="yel", node=None, post=None, dens=1.0, proj="box", ax=2, nsec=4, polar=False, mat=None, piv=None):
        s.m, s.part, s.cls, s.node, s.post, s.dens, s.proj, s.ax, s.nsec, s.polar, s.mat, s.piv = \
            m, part, cls, node, post, dens, proj, ax, nsec, polar, mat, piv

def place(items, M, **fmt):
    """Instance a group: compose M onto every item's instance transforms, format node names, move pivots."""
    out = []
    for it in items:
        posts = [M @ (p if p is not None else np.eye(4)) for p in (it.post or [None])]
        piv = None if it.piv is None else tuple(float(v) for v in (M @ np.r_[np.asarray(it.piv, float), 1.0])[:3])
        out.append(It(it.m, it.part, it.cls, it.node.format(**fmt) if it.node else None, posts, it.dens, it.proj, it.ax,
                      it.nsec, it.polar, it.mat, piv))
    return out

def layout():
    if "layout" in _CACHE: return _CACHE["layout"]
    items = atlas_items()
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
    W, H = ATLAS; pad = 4; lo_d, hi_d = 150.0, 1200.0
    for _ in range(13):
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
        uv = _proj(sm.P, k, info)
        x = (uv[:, 0] - I["u0"]) * I["d"] + I["x"] + I["pad"]
        y = (uv[:, 1] - I["v0"]) * I["d"] + I["y"] + I["pad"]
        x = np.clip(x, I["x"] + 1, I["x"] + I["w"] - 1); y = np.clip(y, I["y"] + 1, I["y"] + I["h"] - 1)
        sm.UV = np.c_[x, y] if px else np.c_[x / W, y / H]
        sm.isl = (I["x"], I["y"]); out.append(sm)
    m = merge(out)
    if px: m.groups = out
    return m

def assemble(items):
    out = []
    for it in items:
        if it.part == "_skip": continue
        if it.mat is None: base = uv_mesh(it); base.mat = "M_Sig_Atlas"
        else: base = it.m.copy(); base.mat = it.mat
        for M in (it.post or [None]):
            m = base.copy() if M is None else base.xf(M)
            m.mat = base.mat
            if it.node:
                m.node = it.node; m.pivot = tuple(float(v) for v in it.piv)
            out.append(m)
    return out


# =================================================================== shape helpers
def rrect2(w, h, r, nc=4, ns=1):
    """Rounded rectangle (k,2), CCW, starting at the right side; nc segments per corner, ns extra points per side."""
    cs = [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]
    pts = []
    for i, (cx, cy, a0) in enumerate(cs):
        if nc == 0 or r <= 1e-7:
            pts.append((cx + r * math.cos(D(a0 + 45)) * 1.414, cy + r * math.sin(D(a0 + 45)) * 1.414))
        else:
            for k in range(nc + 1):
                a = D(a0 + 90 * k / nc); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        nx_, ny_, a1 = cs[(i + 1) % 4]
        q1 = (nx_ + r * math.cos(D(a1)), ny_ + r * math.sin(D(a1))) if (nc and r > 1e-7) else \
             (nx_ + r * math.cos(D(a1 + 45)) * 1.414, ny_ + r * math.sin(D(a1 + 45)) * 1.414)
        p0 = pts[-1]
        for j in range(1, ns + 1):
            t = j / (ns + 1); pts.append((p0[0] + (q1[0] - p0[0]) * t, p0[1] + (q1[1] - p0[1]) * t))
    return np.array(pts, float)

def cham2(hw, hd, c):
    """Chamfered rectangle (octagon) half sizes hw, hd, chamfer c; CCW from the right side."""
    return np.array([(hw, -hd + c), (hw, hd - c), (hw - c, hd), (-hw + c, hd), (-hw, hd - c), (-hw, -hd + c), (-hw + c, -hd), (hw - c, -hd)], float)

def rr_ang(w, h, r, n):
    """Rounded rectangle sampled at n uniform angles about its centre (CCW from +X), so a round bore can share the ring."""
    d = np.array(rrect2(w, h, r, 12, 6)); a = np.arctan2(d[:, 1], d[:, 0]); rr = np.hypot(d[:, 0], d[:, 1])
    o = np.argsort(a); a, rr = a[o], rr[o]
    t = np.linspace(-math.pi, math.pi, n, endpoint=False) + math.pi / n
    rad = np.interp(t, np.r_[a - 2 * math.pi, a, a + 2 * math.pi], np.r_[rr, rr, rr])
    return np.c_[rad * np.cos(t), rad * np.sin(t)]

def like_circle(p2, rad):
    a = np.arctan2(p2[:, 1], p2[:, 0]); return np.c_[rad * np.cos(a), rad * np.sin(a)]

def like_rect(p2, hw, hh):
    """Project each point's direction onto a centred rectangle (convex, so rays from the centre are unique)."""
    a = np.arctan2(p2[:, 1], p2[:, 0]); c, s = np.cos(a), np.sin(a)
    t = np.minimum(hw / np.maximum(np.abs(c), 1e-9), hh / np.maximum(np.abs(s), 1e-9))
    return np.c_[c * t, s * t]

def ring_z(p2, z): return np.c_[p2[:, 0], p2[:, 1], np.full(len(p2), z)]
def ring_y(p2, y): return np.c_[p2[:, 0], np.full(len(p2), y), -p2[:, 1]]
def ring_x(p2, x): return np.c_[np.full(len(p2), x), p2[:, 0], p2[:, 1]]

def skin(rings, sharp=20.0, caps=(False, False), closed=True):
    """Skin matching rings (walk with the outside on the right: rings CCW about the walk axis). Flat quads welded
    smooth below `sharp` degrees, so chamfers and cast edges stay crisp while rounded corners shade round."""
    R = [np.asarray(r, float) for r in rings]; k = len(R[0]); P, N, I = [], [], []
    nseg = k if closed else k - 1
    for j in range(len(R) - 1):
        A, B = R[j], R[j + 1]
        for i in range(nseg):
            i2 = (i + 1) % k
            a, b, c, d = A[i], A[i2], B[i2], B[i]
            fn2 = np.cross(c - a, d - a) + np.cross(b - a, c - a)
            nn = fn2 / (np.linalg.norm(fn2) + 1e-12)
            o = len(P); P += [a, b, c, d]; N += [nn] * 4; I += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    m = Mesh(np.array(P), np.array(N), np.zeros((len(P), 2)), I, "M")
    weld_normals(m, 1e-6, keep_sharp=sharp)
    parts = [m]
    for idx, on in ((0, caps[0]), (-1, caps[1])):
        if not on: continue
        ring = R[idx]; c = ring.mean(0)
        ax = R[min(1, len(R) - 1)].mean(0) - R[0].mean(0) if idx == 0 else R[-1].mean(0) - R[-2].mean(0)
        ax = ax / (np.linalg.norm(ax) + 1e-12) * (-1 if idx == 0 else 1)
        cp = np.vstack([c, ring]); ci = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)]
        parts.append(fix_winding(Mesh(cp, np.tile(ax, (len(cp), 1)), np.zeros((len(cp), 2)), ci, "M")))
    return merge(parts)

def hexp(af, rot=30.0):
    r = af / 2 / math.cos(D(30)); return [(r * math.cos(D(rot + 60 * i)), r * math.sin(D(rot + 60 * i))) for i in range(6)]

def nut_y(af, h, x, y0, z, b=0.0012):
    """Hex nut / bolt head, vertical axis, chamfered top and bottom."""
    return ex_y(hexp(af), y0, y0 + h, b, 1).xf(T(x, 0, z))

def nut_z(af, h, x, y, z0, b=0.001, rot=30.0):
    return ex_z(hexp(af, rot), z0, z0 + h, b, 1).xf(T(x, y, 0))

def disc_y(r, y0, y1, x=0.0, z=0.0, seg=12, ch=0.0, bottom=True):
    pr = [(0, y0), (r, y0), (r, y1 - ch), (r - ch, y1), (0, y1)] if ch > 0 else [(0, y0), (r, y0), (r, y1), (0, y1)]
    if not bottom: pr = pr[1:]
    return ly(pr, seg, x, z, sharp=30)

def disc_z(r, z0, z1, x=0.0, y=0.0, seg=12, ch=0.0, bottom=True):
    pr = [(0, z0), (r, z0), (r, z1 - ch), (r - ch, z1), (0, z1)] if ch > 0 else [(0, z0), (r, z0), (r, z1), (0, z1)]
    if not bottom: pr = pr[1:]
    return lz(pr, seg, x, y, sharp=30)

def lens_uv(m, R, cx=0.0, cy=0.0):
    m.UV = np.c_[0.5 + (m.P[:, 0] - cx) / (2.02 * R), 0.5 - (m.P[:, 1] - cy) / (2.02 * R)]; return m


# =================================================================== canonical fasteners (built along +Z at the origin, instanced)
def orient(p, d=(0, 0, 1), roll=0.0):
    """4x4 taking +Z to direction d at point p, rolled about d (deg)."""
    z = np.asarray(d, float); z = z / np.linalg.norm(z)
    up = np.array((0, 1.0, 0)) if abs(z[1]) < 0.9 else np.array((1.0, 0, 0))
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, p
    return M @ Rz(D(roll))

UP = Rx(D(-90))                       # +Z -> +Y

def _wing(q):
    wing = [(-0.004, 0.0), (0.004, 0.0), (0.006, 0.010), (0.004, 0.019), (0.0, 0.021), (-0.002, 0.018), (-0.004, 0.010)]
    wn = [nut_z(0.012, 0.010, 0, 0, 0, 0.0)]
    if q == 0:
        for sg in (-1, 1):
            pts = [(x, sg * (y + 0.004)) for x, y in wing]
            wn.append(ex_z(pts if sg > 0 else pts[::-1], 0.0025, 0.0075))
    else:
        wn.append(bx(-0.003, 0.003, -0.022, 0.022, 0.003, 0.007))
    return merge(wn)

def fmesh(kind, q):
    b = 0.001 if q == 0 else 0.0
    if kind == "hex17": return nut_z(0.017, 0.008, 0, 0, 0, b)                      # 3/8 in bolt head
    if kind == "hex19": return nut_z(0.019, 0.011, 0, 0, 0, b)                      # 7/16 set screw head
    if kind == "hex24": return nut_z(0.024, 0.013, 0, 0, 0, b)                      # 5/8 in bolt head / nut
    if kind == "lock50": return nut_z(0.050, 0.012, 0, 0, 0, b)                     # 1.5 in conduit locknut
    if kind == "cap20": return disc_z(0.020, 0, 0.012, seg=Lq(q, 12, 8), ch=0.004, bottom=False)
    if kind == "screw8": return disc_z(0.0075, 0, 0.0035, seg=Lq(q, 8, 6), ch=Lq(q, 0.0015, 0), bottom=False)
    if kind == "tscrew": return disc_z(0.0055, 0, 0.003, seg=6, bottom=False)                # terminal binding screw
    if kind == "vscrew": return disc_z(0.0042, 0, 0.003, seg=6, bottom=False)
    if kind == "wing": return _wing(q)
    if kind == "carriage": return lz([(0.014, 0), (0.0135, 0.002), (0.009, 0.0055), (0, 0.0065)], Lq(q, 8, 6), sharp=50)
    if kind == "anchor":   # 1 in anchor rod with plate washer and heavy hex nut, on +Z
        return merge([disc_z(0.026, 0, 0.004, seg=Lq(q, 12, 8), bottom=False), nut_z(0.041, 0.025, 0, 0, 0.004, Lq(q, 0.0025, 0)),
                      disc_z(0.0127, 0.029, 0.054, seg=Lq(q, 8, 6), ch=Lq(q, 0.002, 0), bottom=False)])
    raise KeyError(kind)

def F(kind, q, Ms, cls="galv"):
    if q >= 1 and kind not in ("anchor", "lock50", "cap20"):
        return It(None, "_skip", cls)                    # small fasteners exist at LOD0 only
    return It(fmesh(kind, q), "f_" + kind, cls, post=list(Ms))


# =================================================================== 8 in signal section and 3-section head
SW, SH, SD = 0.300, 0.300, 0.200      # section body width, height, depth (door plane z = 0, body back z = -SD)
SP = 0.306                            # section pitch (6 mm cast hub between sections)
LR = 0.104                            # visible 8 in lens radius
VL = 0.240                            # tunnel visor length (top); cut away underneath
HUBZ = -0.100                         # hub axis (top / bottom bosses) in z

def _visor(r_in, r_out, z0, L_top, L_bot, seg, cut_deg=150):
    """Tunnel visor: thin cylinder about Z with its front edge cut back underneath (long on top, short below)."""
    m = lz([(r_out, z0), (r_out, z0 + 1.0), (r_in, z0 + 1.0), (r_in, z0)], seg, sharp=60)
    ang = np.degrees(np.arctan2(m.P[:, 0], -m.P[:, 1]))          # 0 at the bottom
    f = np.clip(np.abs(ang) / cut_deg, 0, 1); f = f * f * (3 - 2 * f)
    L = L_bot + (L_top - L_bot) * f
    far = m.P[:, 2] > z0 + 0.5
    m.P[far, 2] = z0 + L[far]
    return m

def section_parts(q, i):
    """One section (i = 0 bottom .. 2 top) in its own frame: centre of the door face at the origin, front +Z."""
    s = lambda *v: Lq(q, *v)
    pre = f"hd{i}_"
    L = []
    def add(m, part, cls="yel", **kw): L.append(It(m, pre + part if not part.startswith("hd_") else part, cls, **kw))
    if q <= 2:
        na = s(32, 24, 16)
        front = rr_ang(SW, SH, 0.020, na); flange = rr_ang(SW + 0.003, SH + 0.003, 0.0215, na)
        back = rr_ang(SW - 0.014, SH - 0.010, 0.028, na)
        if q == 0:
            add(skin([ring_z(back, -SD), ring_z(front, -0.011), ring_z(flange, -0.011), ring_z(flange, -0.001)], 20, caps=(True, False)),
                "body", dens=0.8)
        else:
            add(skin([ring_z(back, -SD), ring_z(flange, 0.0)], 30, caps=(True, False)), "body", dens=0.8)
        # door: square cast frame, chamfered face, round lens bore
        dch = rr_ang(SW - 0.006, SH - 0.006, 0.017, na)
        bore = like_circle(front, LR + 0.004)
        if q == 0:
            add(skin([ring_z(front, 0.0), ring_z(front, 0.021), ring_z(dch, 0.024), ring_z(bore, 0.024), ring_z(bore, 0.012)], 20),
                "door")
        else:
            add(skin([ring_z(front, 0.0), ring_z(front, 0.024), ring_z(bore, 0.024)], 30), "door")
        # tunnel visor
        vs = s(28, 18, 12, 8)
        add(_visor(0.1235, 0.1255, 0.024, VL, s(0.035, 0.035, 0.05, 0.05), vs), "visor", proj="cyl", ax=2, nsec=4, dens=0.7)
        if q <= 1:
            # visor ring screws (4) and the cast hub bosses top and bottom
            for a in (45, 135, 225, 315):
                ca, sa = math.cos(D(a)), math.sin(D(a))
                L.append(F("vscrew", q, [orient((0.1255 * ca, 0.1255 * sa, 0.042), (ca, sa, 0))]))
            for sg in (-1, 1):
                add(disc_y(0.031, 0, 0.0035, seg=s(12, 8), bottom=False).xf(T(0, sg * SH / 2 - (0.0035 if sg < 0 else 0), HUBZ)), "hub", dens=0.5)
        # hinge (left): two cast lugs on the body, door knuckle, pin
        if q <= 1:
            for yy in (-0.105, 0.075):
                add(bx(-0.163, -0.146, yy, yy + 0.030, -0.016, 0.004), "hinge")
            add(bx(-0.163, -0.146, -0.072, 0.072, 0.003, 0.020), "hinge")
            add(tube([(-0.158, -0.110, 0.006), (-0.158, 0.110, 0.006)], 0.0045, 6, "M"), "hd_pin", "galv")
            # latch (right): body lug, swing eye-bolt, slotted door lug, wing nut
            add(bx(0.146, 0.166, -0.014, 0.014, -0.030, -0.004), "latch")
            for yy in (-0.016, 0.006):
                add(bx(0.146, 0.170, yy, yy + 0.010, 0.002, 0.024), "latch")
            add(tube([(0.161, 0.0, -0.020), (0.161, 0.0, 0.036)], 0.0042, 6, "M"), "hd_bolt", "galv")
            L.append(F("wing", q, [T(0.161, 0.0, 0.024)], "bronze"))
    else:
        add(bx(-SW / 2, SW / 2, -SH / 2, SH / 2, -SD, 0.024), "body", dens=0.8)
        add(_visor(0.120, 0.126, 0.024, VL, 0.05, 6), "visor", proj="cyl", ax=2, nsec=4, dens=0.7)
    return L

def lens_mesh(q, R=LR, z0=0.012, bulge=0.020, rim=None):
    seg = Lq(q, 20, 16, 12, 8); rim = R + 0.002 if rim is None else rim
    pr = ([(0, z0 + bulge), (0.6 * R, z0 + bulge * 0.62), (R, z0 + 0.0015), (rim, z0)] if q < 1 else
          [(0, z0 + bulge * 0.8), (rim, z0)])[::-1]        # rim -> centre: rear -> front, outside on the right
    return lens_uv(lz(pr, seg, sharp=80), R)

HEAD_COL = ("G", "Y", "R")             # bottom .. top

def head_parts(q, sec=(0, 1, 2), cols=HEAD_COL):
    """3-section head in its frame: x = 0 centre, y = 0 at the bottom of the bottom section, z = 0 door plane, front +Z.
    Lamp inserts: nodes Lamp_<c>{suf}_Off / _On (format suf when placing)."""
    L = []
    for i in sec:
        yc = SH / 2 + i * SP
        for it in section_parts(q, i):
            it.post = [T(0, yc, 0) @ (p if p is not None else np.eye(4)) for p in (it.post or [None])]; L.append(it)
        c = cols[i]; lm = lens_mesh(q, LR, 0.012, 0.020, rim=LR + 0.006)
        for st, dz in (("Off", 0.0), ("On", 0.0006)):
            L.append(It(lm.xf(T(0, 0, dz)), "lens", node=f"Lamp_{c}{{suf}}_{st}", post=[T(0, yc, 0)], mat=f"{LAMP_MAT[c]}_{st}",
                        piv=(0.0, yc, 0.025)))
    top = SH / 2 + 2 * SP + SH / 2
    if q <= 1:   # bottom hub nipple + locknut, top hub boss + closure plug
        L.append(It(disc_y(0.024, -0.016, 0.0, 0, HUBZ, Lq(q, 16, 10)), "hd_nipple", "galv", proj="cyl", ax=1))
        L.append(It(nut_y(0.056, 0.009, 0, -0.0125, HUBZ), "hd_locknut", "galv"))
        L.append(It(disc_y(0.031, top, top + 0.006, 0, HUBZ, Lq(q, 16, 10), 0.002), "hd_tophub"))
    return L, top


# =================================================================== pedestrian signal (WALK / DONT WALK) and push button
PB_W, PB_H, PB_D = 0.40, 0.58, 0.20   # housing
PB_Z0 = 0.160                         # housing back, from the pole axis
PED_MSG = (0.320, 0.200)              # message glass

def _door_rect(w, h, ow, oh, z0, z1, q):
    """Flat cast door frame with a rectangular message opening (outer rounded rect -> inner rect)."""
    nc = Lq(q, 3, 2, 1, 1)
    o = rrect2(w, h, 0.012, nc, 1); ch = rrect2(w - 0.005, h - 0.005, 0.010, nc, 1); inn = like_rect(o, ow / 2, oh / 2)
    if q <= 1: return skin([ring_z(o, z0), ring_z(o, z1 - 0.003), ring_z(ch, z1), ring_z(inn, z1), ring_z(inn, z0 + 0.004)], 20)
    return skin([ring_z(o, z0), ring_z(o, z1), ring_z(inn, z1)], 30)

def ped_parts(q):
    """Two-message pedestrian signal in its frame: pole axis at the origin, housing on the +Z side, y = 0 at the housing
    bottom. Upper message DONT WALK (orange), lower WALK (lunar white). Nodes Walk_On/Off, DontWalk_On/Off."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="yel", **kw): L.append(It(m, part, cls, **kw))
    z0, z1 = PB_Z0, PB_Z0 + PB_D
    if q <= 2:
        o = rrect2(PB_W, PB_H, 0.014, s(3, 2, 1, 1), 1); bk = rrect2(PB_W - 0.010, PB_H - 0.010, 0.018, s(3, 2, 1, 1), 1)
        add(skin([ring_z(bk, z0), ring_z(o, z1)], 25, caps=(True, False)).xf(T(0, PB_H / 2, 0)), "ped_body", dens=0.8)
    else:
        add(bx(-PB_W / 2, PB_W / 2, 0, PB_H, z0, z1 + 0.02), "ped_body", dens=0.8)
    dh = (PB_H - 0.010) / 2
    for j, (msg, c) in enumerate((("Walk", "W"), ("DontWalk", "O"))):
        yc = 0.0025 + dh / 2 + j * (dh + 0.005)
        if q <= 2: add(_door_rect(PB_W - 0.006, dh, PED_MSG[0] + 0.016, PED_MSG[1] + 0.016, z1, z1 + 0.022, q).xf(T(0, yc, 0)), "ped_door")
        # three-sided hood (top + sides), sheet aluminium, front edge cut back toward the bottom
        hw, ht, hb = 0.178, yc + dh / 2 - 0.012, yc - dh / 2 + 0.012
        hz0, hz1 = z1 + 0.022, z1 + 0.022 + s(0.165, 0.165, 0.165, 0.12)
        if q <= 2:
            t = 0.0016
            add(bx(-hw - t, hw + t, ht, ht + t, hz0, hz1), "ped_hood", dens=0.6)
            side = [(hz0, hb), (hz0 + 0.06, hb), (hz1, ht), (hz0, ht)]
            for sg in (-1, 1):
                add(ex_x(side, sg * hw - (t if sg < 0 else 0), sg * hw + (t if sg > 0 else 0)), "ped_hood", dens=0.6)
        else:
            add(bx(-hw, hw, ht, ht + 0.004, hz0, hz1), "ped_hood", dens=0.6)
        g = Mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [(0, 0, 1)] * 4,
                 [(0, 1), (1, 1), (1, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)], "M")
        g = g.xf(S(PED_MSG[0] + 0.024, PED_MSG[1] + 0.024, 1))
        v0 = 0.0 if c == "W" else 0.5         # T_Sig_Ped_BC: top half WALK, bottom half DONT WALK (v down)
        g.UV = np.c_[g.UV[:, 0], v0 + g.UV[:, 1] * 0.5]
        zg = z1 + 0.022 - 0.008
        for st, dz in (("Off", 0.0), ("On", 0.0006)):
            L.append(It(g.xf(T(0, yc, zg + dz)), "ped_glass", node=f"{msg}_{st}", mat=f"{LAMP_MAT[c]}_{st}", piv=(0.0, yc, zg)))
        if q <= 1:   # door hinge knuckles (left) and wing-nut latch (right)
            add(tube([(-PB_W / 2 - 0.006, yc - 0.09, z1 + 0.008), (-PB_W / 2 - 0.006, yc + 0.09, z1 + 0.008)], 0.0045, s(8, 6)), "ped_pin", "galv")
            add(bx(PB_W / 2 - 0.004, PB_W / 2 + 0.014, yc - 0.012, yc + 0.012, z1 - 0.02, z1 + 0.022), "ped_latch")
            L.append(F("wing", q, [T(PB_W / 2 + 0.006, yc, z1 + 0.022)], "bronze"))
    # pole clamps: clamshell band, cast arm, flange on the housing back (top and bottom)
    for yb in (0.10, PB_H - 0.10):
        if q <= 2:
            add(ly([(0.0572, yb - 0.022), (0.0640, yb - 0.022), (0.0640, yb + 0.022), (0.0572, yb + 0.022)], s(24, 16, 10, 8), sharp=60),
                "ped_band", proj="cyl", ax=1)
            add(ex_z(cham2(0.028, 0.022, 0.006), 0.060, z0, s(0.002, 0, 0, 0), 1).xf(T(0, yb, 0)), "ped_arm")
            add(bx(-0.050, 0.050, yb - 0.040, yb + 0.040, z0 - 0.010, z0, s(0.002, 0, 0, 0), 1), "ped_flange")
            if q <= 1:
                for sg in (-1, 1):   # band ears with bolts across the split
                    add(bx(sg * 0.060 - 0.008, sg * 0.060 + 0.008, yb - 0.016, yb + 0.016, -0.020, 0.010), "ped_band")
                    L.append(F("hex17", q, [chain(T(sg * 0.060, yb + 0.016, -0.005), UP)]))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        L.append(F("hex17", q, [orient((sx * 0.036, yb + sy * 0.026, z0 - 0.010), (0, 0, -1))]))
    return L

def pushbutton_parts(q):
    """Pedestrian push-button box in its frame: pole axis at the origin, box on +Z, y = 0 at the button centre."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="yel", **kw): L.append(It(m, part, cls, **kw))
    zb0, zb1 = 0.0625, 0.118
    add(ly([(0.0572, -0.105), (0.0645, -0.105), (0.0645, 0.085), (0.0572, 0.085)], s(16, 10, 6, 4), sharp=60, arc=(-42, 42))
, "pb_saddle", proj="cyl", ax=1)
    if q <= 2:
        add(ex_z(cham2(0.048, 0.090, 0.008), zb0, zb1, s(0.003, 0.002, 0, 0), 1).xf(T(0, -0.010, 0)), "pb_box")
    else:
        add(bx(-0.048, 0.048, -0.10, 0.08, zb0, zb1), "pb_box")
    if q <= 1:
        for yy in (-0.112, 0.092):   # bolting lugs top and bottom, hex bolts into the pole
            add(bx(-0.016, 0.016, yy - 0.010, yy + 0.010, 0.060, 0.074, 0.002, 1), "pb_box")
            L.append(F("hex17", q, [T(0, yy, 0.074)]))
        # cast bezel and the mushroom button (1.25 in)
        add(lz([(0, zb1), (0.025, zb1), (0.025, zb1 + 0.006), (0.019, zb1 + 0.009), (0, zb1 + 0.009)], s(20, 12), y=-0.050, sharp=40), "pb_bezel")
        add(lz([(0, zb1 + 0.006), (0.016, zb1 + 0.006), (0.0165, zb1 + 0.012), (0.012, zb1 + 0.0175), (0, zb1 + 0.019)], s(20, 12), y=-0.050, sharp=50),
            "pb_button", "chrome")
    # instruction plate (signs sheet) riveted to the upper face
    pw, ph = 0.080, 0.088; zp = zb1 + 0.0012
    g = Mesh([(-pw / 2, -ph / 2, 0), (pw / 2, -ph / 2, 0), (pw / 2, ph / 2, 0), (-pw / 2, ph / 2, 0)], [(0, 0, 1)] * 4,
             np.array([(0, 1), (1, 1), (1, 0), (0, 0)], float), [(0, 1, 2), (0, 2, 3)], "M")
    g.UV = sign_uv(g.UV, "pushplate")
    L.append(It(g.xf(T(0, 0.022, zp)), "pb_plate", mat="M_Sig_Signs"))
    if q <= 1:
        add(bx(-pw / 2 - 0.002, pw / 2 + 0.002, 0.022 - ph / 2 - 0.002, 0.022 + ph / 2 + 0.002, zb1, zp - 0.0003), "pb_platebk", "galv")
    return L


# =================================================================== TrafficSignal_Pedestal
POLE_R = 0.0572                       # 4.5 in OD steel pipe
POLE_TOP = 3.300
BASE_TOP = 0.470
HEAD_Y0 = 3.418                       # bottom of the heads (on the slipfitter bosses)
HEAD_Z = 0.235                        # door plane of each head from the pole axis (backs 35 mm apart)
PED_Y0 = 2.250
PB_Y = 1.070

def pedestal_own(q):
    """Footing, cast transformer base with access door and anchor bolts, pole, slipfitter, cluster pipe and top bracket."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="grn", **kw): L.append(It(m, part, cls, **kw))
    # concrete footing, top 3 mm proud of the sidewalk, chamfered
    add(ex_y([(-0.35, -0.35), (0.35, -0.35), (0.35, 0.35), (-0.35, 0.35)], -0.30, 0.003, s(0.012, 0.012, 0, 0), 1), "footing", "conc",
        dens=0.55)
    # cast-iron transformer base: chamfered square flange, tapered (drafted) body, top deck, socket collar
    y0 = 0.003
    if q <= 2:
        fl = cham2(0.215, 0.215, 0.030); flc = cham2(0.211, 0.211, 0.028)
        b0 = cham2(0.158, 0.158, 0.040); b1 = cham2(0.122, 0.122, 0.030); b2 = cham2(0.116, 0.116, 0.028)
        rings = [ring_y(fl, y0), ring_y(fl, y0 + 0.024), ring_y(flc, y0 + 0.028), ring_y(b0, y0 + 0.028), ring_y(b1, BASE_TOP - 0.014),
                 ring_y(b2, BASE_TOP)] if q <= 1 else [ring_y(fl, y0), ring_y(fl, y0 + 0.028), ring_y(b0, y0 + 0.028), ring_y(b2, BASE_TOP)]
        add(skin(rings, 20, caps=(True, True)), "base", dens=0.9)
        add(ly([(0.080, BASE_TOP - 0.002), (0.080, BASE_TOP + 0.052), (0.074, BASE_TOP + 0.060), (POLE_R + 0.001, BASE_TOP + 0.060)],
               s(28, 18, 12), sharp=40), "base_collar", proj="cyl", ax=1)
    else:
        add(skin([ring_y(cham2(0.215, 0.215, 0.03), y0), ring_y(cham2(0.215, 0.215, 0.03), y0 + 0.028),
                  ring_y(cham2(0.158, 0.158, 0.04), y0 + 0.028), ring_y(cham2(0.116, 0.116, 0.028), BASE_TOP)], 20, caps=(True, True)), "base", dens=0.9)
    # access door on the +Z face (follows the face's draft), cast rim, two screws
    zf0, zf1 = 0.158, 0.122; ang = math.atan2(zf0 - zf1, BASE_TOP - 0.031)
    yd = 0.235; zd = zf0 - (zf0 - zf1) * (yd - 0.031) / (BASE_TOP - 0.031)
    Md = chain(T(0, yd, zd), Rx(-ang))
    if q <= 1:
        add(ex_z(cham2(0.088, 0.122, 0.012), -0.002, 0.007, s(0.0025, 0.002), 1).xf(Md), "base_door")
        for yy in (-0.095, 0.095):
            L.append(F("screw8", q, [chain(Md, T(0, yy, 0.007))]))
    elif q == 2:
        add(ex_z(cham2(0.088, 0.122, 0.012), -0.002, 0.006).xf(Md), "base_door")
    # anchor bolts: 1 in rod, plate washer, heavy hex nut
    if q <= 1:
        for sx in (-1, 1):
            for sz in (-1, 1):
                x, z = sx * 0.180, sz * 0.180; yt = y0 + 0.028
                L.append(F("anchor", q, [chain(T(x, yt, z), UP)]))
    # pole
    seg = s(28, 18, 12, 8)
    add(ly([(0, BASE_TOP + 0.04), (POLE_R, BASE_TOP + 0.04), (POLE_R, POLE_TOP), (0, POLE_TOP)], seg, sharp=60), "pole",
        proj="cyl", ax=1, nsec=4, dens=0.45)
    if q <= 1:   # collar set screws
        for a in (0, 120, 240):
            L.append(F("hex19", q, [chain(T(0, BASE_TOP + 0.030, 0), Ry(D(a + 60)), T(0, 0, 0.078))]))
    # post-top slipfitter: collar over the pole top, two-way arm along Z with bosses under each head hub
    yc0, yc1 = POLE_TOP - 0.105, POLE_TOP + 0.045
    add(ly([(POLE_R + 0.0005, yc0), (0.071, yc0), (0.071, yc1 - 0.006), (0.065, yc1), (0.0, yc1)] if q <= 1 else
           [(POLE_R + 0.0005, yc0), (0.071, yc0), (0.071, yc1), (0, yc1)], s(28, 18, 12, 8), sharp=40), "sf_collar", "yel", proj="cyl", ax=1)
    ya0, ya1 = yc1 - 0.020, HEAD_Y0 - 0.016
    add(ex_z(cham2(0.034, (ya1 - ya0) / 2, s(0.008, 0.008, 0.004, 0)), -0.168, 0.168, s(0.003, 0.002, 0, 0), 1).xf(T(0, (ya0 + ya1) / 2, 0)),
        "sf_arm", "yel")
    if q <= 1:
        for a in (30, 150, 270):
            L.append(F("hex19", q, [chain(T(0, yc0 + 0.040, 0), Ry(D(a)), T(0, 0, 0.071))]))
    # cluster pipe between the heads (wiring) and the top bracket over both top hubs
    ytop = HEAD_Y0 + (SH / 2 + 2 * SP + SH / 2)
    if q <= 2:
        add(ly([(0.0, ya1), (0.0241, ya1), (0.0241, ytop + 0.010), (0, ytop + 0.010)], s(14, 10, 6), sharp=60), "cl_pipe", "galv", proj="cyl", ax=1)
    add(ex_z(cham2(0.030, 0.008, s(0.003, 0.002, 0, 0)), -0.170, 0.170, s(0.002, 0, 0, 0), 1).xf(T(0, ytop + 0.014, 0)), "sf_top", "yel")
    if q <= 1:
        for z in (-HEAD_Z - HUBZ, HEAD_Z + HUBZ):
            L.append(F("lock50", q, [chain(T(0, ytop + 0.022, z), UP)]))
        L.append(F("cap20", q, [chain(T(0, ytop + 0.022, 0), UP)]))
    return L, ytop

PED_ROT = Ry(D(90))                   # pedestrian signal faces +X (across the crosswalk)
PB_ROT = Ry(D(-90))                   # push button faces -X (the waiting pedestrian)

def pedestal_items(q):
    L, ytop = pedestal_own(q)
    hp, _ = head_parts(q)
    L += place(hp, T(0, HEAD_Y0, HEAD_Z), suf="_F")
    L += place(hp, chain(T(0, HEAD_Y0, -HEAD_Z), Ry(D(180))), suf="_B")
    L += place(ped_parts(q), chain(T(0, PED_Y0, 0), PED_ROT))
    L += place(pushbutton_parts(q), chain(T(0, PB_Y, 0), PB_ROT))
    return L

def pedestal(q):
    ms = assemble(pedestal_items(q))
    ytop = HEAD_Y0 + (SH / 2 + 2 * SP + SH / 2)
    hl = [hull_pts([(x, y, z) for x in (-0.35, 0.35) for y in (-0.05, 0.003) for z in (-0.35, 0.35)]),
          hull_pts([(sx * a, y, sz * a) for (a, y) in ((0.215, 0.003), (0.215, 0.031), (0.158, 0.031), (0.116, BASE_TOP), (0.08, BASE_TOP + 0.06))
                    for sx in (-1, 1) for sz in (-1, 1)]),
          hull_pts(cyl_pts((0, 0, 0), 1, POLE_R, BASE_TOP, POLE_TOP - 0.11, 10)),
          hull_pts([(x, y, z) for x in (-0.168, 0.168) for y in (POLE_TOP - 0.11, ytop + 0.03) for z in (-HEAD_Z - VL - 0.03, HEAD_Z + VL + 0.03)]),
          hull_pts([(x, y, z) for x in (0.057, PB_Z0 + PB_D + 0.19) for y in (PED_Y0, PED_Y0 + PB_H) for z in (-PB_W / 2 - 0.01, PB_W / 2 + 0.01)]),
          hull_pts([(x, y, z) for x in (-0.122, -0.055) for y in (PB_Y - 0.125, PB_Y + 0.105) for z in (-0.05, 0.05)])]
    return ms, hl


# =================================================================== TrafficSignal_Head3_Span
SPAN_HEAD_TOP = -0.440                # head top (top hub) below the span wire

def span_own(q):
    """Span-wire clamp on the messenger (along X through the origin), clevis, balance adjuster, disconnect hanger box,
    cable drip loop. Frame: origin on the wire axis, head hangs in -Y, front +Z."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="yel", **kw): L.append(It(m, part, cls, **kw))
    # span-wire clamp: cast body under the wire with a grooved seat, keeper plate on top, two bolts
    body = [(-0.028, -0.072), (0.028, -0.072), (0.030, -0.040), (0.022, -0.012), (0.012, -0.004), (-0.012, -0.004), (-0.022, -0.012), (-0.030, -0.040)]
    add(ex_x(body, -0.060, 0.060, s(0.003, 0.002, 0, 0), 1), "sp_clamp", "galv")
    add(bx(-0.060, 0.060, 0.0045, 0.014, -0.024, 0.024, s(0.002, 0, 0, 0), 1), "sp_keeper", "galv")
    if q <= 1:
        for x in (-0.040, 0.040):
            add(tube([(x, -0.035, 0.0), (x, 0.030, 0.0)], 0.0055, s(8, 6)), "sp_bolt", "galv")
        L.append(F("hex17", q, [chain(T(x, 0.014, 0), UP) for x in (-0.040, 0.040)]))
        # lug with clevis pin under the clamp
        add(bx(-0.010, 0.010, -0.100, -0.068, -0.016, 0.016), "sp_clamp", "galv")
        add(tube([(0, -0.088, -0.026), (0, -0.088, 0.026)], 0.0065, s(10, 6)), "sp_pin", "galv")
    # clevis + threaded rod with jam nuts down to the balance adjuster
    if q <= 2:
        for sz in (-1, 1):
            add(bx(-0.012, 0.012, -0.118, -0.076, sz * 0.020 - 0.004, sz * 0.020 + 0.004), "sp_clevis", "galv")
        add(bx(-0.012, 0.012, -0.128, -0.116, -0.024, 0.024), "sp_clevis", "galv")
        add(ly([(0, -0.215), (0.008, -0.215), (0.008, -0.126), (0, -0.126)], s(10, 8, 6), sharp=60), "sp_rod", "galv", proj="cyl", ax=1)
        if q <= 1:
            L.append(F("hex24", q, [chain(T(0, y, 0), UP) for y in (-0.150, -0.208)]))
    # balance adjuster: cast plate (in YZ) with a row of holes; the rod's eye pins through one of them
    adj = [(-0.090, -0.300), (0.090, -0.300), (0.090, -0.250), (0.060, -0.222), (-0.060, -0.222), (-0.090, -0.250)]
    add(ex_x(adj, -0.008, 0.008, s(0.002, 0.0015, 0, 0), 1), "sp_adjust")
    if q <= 1:
        add(tube([(-0.014, -0.230, 0.030), (0.014, -0.230, 0.030)], 0.006, s(10, 6)), "sp_pin", "galv")
        add(bx(-0.006, 0.006, -0.232, -0.205, 0.022, 0.038), "sp_rod", "galv")
    # disconnect hanger box: cast body, bolted side cover, cable entrance on top, 1.5 in hub to the head
    yb0, yb1 = SPAN_HEAD_TOP + 0.030, -0.300
    if q <= 2:
        add(skin([ring_y(cham2(0.080, 0.070, s(0.012, 0.012, 0.01)), yb0), ring_y(cham2(0.080, 0.070, s(0.012, 0.012, 0.01)), yb1 - 0.012),
                  ring_y(cham2(0.072, 0.062, s(0.010, 0.010, 0.008)), yb1)], 20, caps=(True, True)), "sp_box")
        add(ex_x(cham2(0.062, (yb1 - yb0) / 2 - 0.012, 0.010), 0.080, 0.090, s(0.002, 0, 0), 1).xf(T(0, (yb0 + yb1) / 2, 0)), "sp_cover")
        if q <= 1:
            L.append(F("screw8", q, [orient((0.090, (yb0 + yb1) / 2 + dy, dz), (1, 0, 0)) for dy in (-0.045, 0.045) for dz in (-0.045, 0.045)]))
            # cable entrance fitting (weatherhead-style bushing) on the box top, rear corner
            add(disc_y(0.016, yb1, yb1 + 0.022, 0.040, -0.030, 10, 0.004), "sp_entrance", "galv")
    else:
        add(bx(-0.08, 0.08, yb0, yb1, -0.07, 0.07), "sp_box")
    add(disc_y(0.024, SPAN_HEAD_TOP, yb0, 0, 0, s(14, 10, 6)), "sp_nipple", "galv", proj="cyl", ax=1)
    if q <= 1:
        L.append(F("lock50", q, [chain(T(0, SPAN_HEAD_TOP + 0.006, 0), UP)]))
    # signal cable: drip loop from the clamp's cable saddle down and into the entrance fitting
    if q <= 2:
        p = bezier((0.040, yb1 + 0.020, -0.030), (0.045, yb1 + 0.12, -0.035), (0.11, -0.10, -0.02), (0.060, -0.012, -0.020), s(14, 8, 5))
        add(tube(p, 0.0085, s(6, 5, 4), "M"), "sp_cable", "cable", dens=0.6)
        add(bx(0.040, 0.075, -0.030, -0.004, -0.032, -0.008), "sp_clamp", "galv")
    return L

def span_items(q):
    hp, top = head_parts(q)
    return span_own(q) + place(hp, T(0, SPAN_HEAD_TOP - top, -HUBZ), suf="")

def span(q):
    ms = assemble(span_items(q))
    y0 = SPAN_HEAD_TOP - (SH / 2 + 2 * SP + SH / 2)
    hl = [hull_pts([(x, y, z) for x in (-0.17, 0.17) for y in (y0 - 0.005, SPAN_HEAD_TOP + 0.005) for z in (-SD - HUBZ, -HUBZ + VL + 0.03)]),
          hull_pts([(x, y, z) for x in (-0.09, 0.09) for y in (SPAN_HEAD_TOP, 0.015) for z in (-0.09, 0.09)])]
    return ms, hl


# =================================================================== TrafficController_Cabinet (pad mounted)
CW, CH, CD = 0.420, 0.700, 0.300      # cabinet body
PAD_Y = 0.300                         # top of the concrete plinth
CY0 = PAD_Y + 0.006                   # cabinet bottom (on the base flange)
CZ0 = -0.150                          # back (origin = centre of the cabinet footprint at grade)
CZ1 = CZ0 + CD                        # front opening
TK = 0.0025                           # 12 ga sheet
HINGE = (-CW / 2 - 0.006, CY0 + CH / 2, CZ1 + 0.012)
PP = dict(x0=0.030, x1=0.175, y0=CY0 + 0.420, y1=CY0 + 0.600)       # police sub-door opening in the main door
PP_HINGE = (PP["x0"] - 0.012, (PP["y0"] + PP["y1"]) / 2, CZ1 + 0.012 + TK + 0.004)   # police sub-door hinge axis (vertical, on the door face)
DOOR_T = 0.028                        # door pan depth (face to return edge)

def cabinet_items(q):
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="grn", **kw): L.append(It(m, part, cls, **kw))
    x0, x1, y0, y1 = -CW / 2, CW / 2, CY0, CY0 + CH
    # --- body: formed sheet shell, sharp bends; inner faces painted gloss white
    add(bx(x0, x1, y0, y1, CZ0, CZ0 + TK), "cb_back")
    for sx in (-1, 1):
        add(bx(sx * CW / 2 - (TK if sx > 0 else 0), sx * CW / 2 + (0 if sx > 0 else TK), y0, y1, CZ0, CZ1), "cb_side")
    add(bx(x0, x1, y0, y0 + TK, CZ0, CZ1), "cb_bottom")
    # roof: overhangs front and sides, drip lip folded down at the front
    add(bx(x0 - 0.018, x1 + 0.018, y1, y1 + TK, CZ0 - 0.004, CZ1 + 0.040), "cb_roof")
    if q <= 2:
        add(bx(x0 - 0.018, x1 + 0.018, y1 - 0.016, y1, CZ1 + 0.040 - TK, CZ1 + 0.040), "cb_roof")
        for sx in (-1, 1):
            add(bx(sx * (CW / 2 + 0.018) - TK / 2, sx * (CW / 2 + 0.018) + TK / 2, y1 - 0.016, y1, CZ0 - 0.004, CZ1 + 0.040), "cb_roof")
    # front return flange (door stop) inside the opening
    if q <= 1:
        fw = 0.016
        add(bx(x0 + TK, x1 - TK, y1 - fw, y1, CZ1 - 0.012, CZ1 - 0.012 + TK), "cb_flange")
        add(bx(x0 + TK, x1 - TK, y0, y0 + fw, CZ1 - 0.012, CZ1 - 0.012 + TK), "cb_flange")
        for sx in (-1, 1):
            add(bx(sx * (CW / 2 - TK) - (fw if sx > 0 else 0), sx * (CW / 2 - TK) + (0 if sx > 0 else fw), y0, y1, CZ1 - 0.012, CZ1 - 0.012 + TK), "cb_flange")
    # stamped louvres on both sides (low, open downward)
    if q <= 2:
        for sx in (-1, 1):
            for k in range(4):
                yl = y0 + 0.070 + k * 0.032; xs = sx * CW / 2
                tri = [(xs, yl), (xs + sx * 0.007, yl), (xs, yl + 0.020)]
                add(ex_z(tri if sx > 0 else tri[::-1], CZ0 + 0.080, CZ1 - 0.080, 0, 0), "cb_louvre", dens=1.0)
            for k in range(2):
                yl = y1 - 0.110 + k * 0.032; xs = sx * CW / 2
                tri = [(xs, yl), (xs + sx * 0.007, yl), (xs, yl + 0.020)]
                add(ex_z(tri if sx > 0 else tri[::-1], CZ0 + 0.080, CZ1 - 0.080, 0, 0), "cb_louvre", dens=1.0)
    # --- pad mount: cast concrete plinth (chamfered top arris), formed base flange bolted down on four anchor bolts,
    #     conduit hub through the bottom into the pad (field wiring comes up through the plinth)
    px_, pz0_, pz1_ = CW / 2 + 0.090, CZ0 - 0.080, CZ1 + 0.110
    add(bx(-px_, px_, -0.150, PAD_Y, pz0_, pz1_, s(0.012, 0.012, 0), 1), "cb_plinth", "conc", dens=0.6)
    fl = 0.040
    add(bx(x0 - fl, x1 + fl, PAD_Y, PAD_Y + 0.005, CZ0 - fl, CZ1 - 0.012 + fl * 0.5), "cb_baseflange")
    if q <= 1:
        for sx in (-1, 1):   # corner gussets tying the flange to the body sides
            for zz in (CZ0 + 0.004, CZ1 - 0.046):
                add(bx(min(sx * CW / 2, sx * (CW / 2 + 0.004)), max(sx * CW / 2, sx * (CW / 2 + 0.004)), PAD_Y + 0.005, PAD_Y + 0.040, zz, zz + 0.030),
                    "cb_baseflange")
    L.append(F("anchor", q, [chain(T(sx * (CW / 2 + 0.022), PAD_Y + 0.005, zz), UP) for sx in (-1, 1) for zz in (CZ0 - 0.020, CZ1 - 0.030)], "galv"))
    zc = CZ0 + 0.120
    add(ly([(0.030, CY0 - 0.001), (0.030, CY0 + 0.018), (0, CY0 + 0.018)], s(12, 8, 6), sharp=40, z=zc), "cb_hub", "galv")
    if q <= 1: L.append(F("lock50", q, [chain(T(0, CY0 + 0.018, zc), UP)]))
    # ground rod clamp and bare copper bond wire down the back corner into the pad
    if q <= 1:
        add(tube(np.array([(x0 + 0.030, CY0 + 0.060, CZ0 - 0.002), (x0 + 0.030, PAD_Y + 0.040, CZ0 - 0.012), (x0 + 0.030, PAD_Y + 0.001, CZ0 - 0.040)]),
                 0.0026, 5, "M"), "cb_bond", "brass")
    # --- door (node Door, hinge on the left): pan door with returns, continuous hinge, handle, hasp tab, police sub-door
    dz1 = CZ1 + 0.012 + TK; dz0 = dz1 - DOOR_T
    dx0, dx1, dy0, dy1 = x0 - 0.002, x1 + 0.002, y0 + 0.004, y1 - 0.004
    D_ = dict(node="Door", piv=HINGE)
    ox0, ox1, oy0, oy1 = PP["x0"], PP["x1"], PP["y0"], PP["y1"]
    # face panel with the police opening (four boxes round the opening)
    add(bx(dx0, dx1, dy0, oy0, dz1 - TK, dz1), "cb_door", **D_)
    add(bx(dx0, dx1, oy1, dy1, dz1 - TK, dz1), "cb_door", **D_)
    add(bx(dx0, ox0, oy0, oy1, dz1 - TK, dz1), "cb_door", **D_)
    add(bx(ox1, dx1, oy0, oy1, dz1 - TK, dz1), "cb_door", **D_)
    add(bx(dx0, dx0 + TK, dy0, dy1, dz0, dz1 - TK), "cb_door", **D_)
    add(bx(dx1 - TK, dx1, dy0, dy1, dz0, dz1 - TK), "cb_door", **D_)
    add(bx(dx0, dx1, dy0, dy0 + TK, dz0, dz1 - TK), "cb_door", **D_)
    add(bx(dx0, dx1, dy1 - TK, dy1, dz0, dz1 - TK), "cb_door", **D_)
    # police compartment box on the inside of the door behind the sub-door (switches inside)
    add(bx(ox0 - 0.006, ox1 + 0.006, oy0 - 0.006, oy1 + 0.006, dz1 - TK - 0.070, dz1 - TK), "cb_police", **D_)
    # police sub-door (node PolicePanel, child of Door): pressed plate over the opening, two hinge knuckles, key-lock cylinder
    P_ = dict(node="PolicePanel", piv=PP_HINGE)
    add(bx(ox0 - 0.008, ox1 + 0.008, oy0 - 0.008, oy1 + 0.008, dz1 + 0.0004, dz1 + 0.0029), "cb_ppanel", **P_)
    if q <= 1:
        add(bx(ox0 - 0.002, ox1 - 0.002, oy0 + 0.010, oy1 - 0.010, dz1 + 0.0029, dz1 + 0.0044, 0.0012, 1), "cb_ppanel", **P_)   # stiffening emboss
        for yy in (oy0 + 0.020, oy1 - 0.050):
            add(ly([(0.0040, yy), (0.0040, yy + 0.030)], 8, x=PP_HINGE[0], z=PP_HINGE[2], sharp=60), "cb_ppknuckle", "grn", **P_)
            add(bx(PP_HINGE[0], ox0 - 0.006, yy, yy + 0.030, dz1 + 0.0029, dz1 + 0.0044), "cb_ppknuckle", "grn", **P_)
        add(ly([(0.0040, oy0 - 0.010), (0.0040, oy0 + 0.020)], 8, x=PP_HINGE[0], z=PP_HINGE[2], sharp=60), "cb_ppknuckle", "grn", **D_)
        add(ly([(0.0040, oy1 - 0.020), (0.0040, oy1 + 0.010)], 8, x=PP_HINGE[0], z=PP_HINGE[2], sharp=60), "cb_ppknuckle", "grn", **D_)
        add(lz([(0, dz1 + 0.0029), (0.010, dz1 + 0.0029), (0.010, dz1 + 0.009), (0.008, dz1 + 0.011), (0, dz1 + 0.011)], 12,
               x=ox1 - 0.022, y=(oy0 + oy1) / 2, sharp=40), "cb_pplock", "chrome", **P_)
    if q <= 1:
        for k, xx in enumerate((ox0 + 0.040, ox1 - 0.040)):       # AUTO/FLASH and SIGNALS ON/OFF toggles, manual cord jack
            add(bx(xx - 0.018, xx + 0.018, oy0 + 0.060, oy0 + 0.110, dz1 - 0.040, dz1 - 0.034), "cb_swplate", "bake", **D_)
            add(tube([(xx, oy0 + 0.085, dz1 - 0.034), (xx, oy0 + 0.095, dz1 - 0.016)], 0.003, 6), "cb_toggle", "chrome", **D_)
        add(lz([(0, dz1 - 0.040), (0.011, dz1 - 0.040), (0.011, dz1 - 0.030), (0, dz1 - 0.030)], 10, x=(ox0 + ox1) / 2, y=oy0 + 0.150), "cb_jack", "bake", **D_)
    # continuous (piano) hinge on the left edge: leaf on the body, knuckles, pin
    if q <= 2:
        add(bx(x0 - TK - 0.002, x0 - TK, y0 + 0.010, y1 - 0.010, CZ1 - 0.020, CZ1 + 0.012), "cb_hingeleaf", "grn")
        add(ly([(0.0055, y0 + 0.012), (0.0055, y1 - 0.012)], s(10, 8, 6), x=HINGE[0], z=HINGE[2], sharp=60), "cb_knuckle", "grn", proj="cyl", ax=1)
        add(bx(HINGE[0], dx0 + 0.020, y0 + 0.010, y1 - 0.010, dz1 - 0.001, dz1 + 0.0015), "cb_hingeleaf", "grn", **D_)
    # handle (cam latch) and hasp tab on the right side of the door
    yh = CY0 + 0.330
    if q <= 1:
        add(lz([(0, dz1), (0.018, dz1), (0.018, dz1 + 0.008), (0.014, dz1 + 0.012), (0, dz1 + 0.012)], 14, x=x1 - 0.050, y=yh, sharp=40), "cb_handle", "chrome", **D_)
        add(bx(x1 - 0.056, x1 - 0.044, yh - 0.075, yh + 0.004, dz1 + 0.012, dz1 + 0.024, 0.003, 1), "cb_handle", "chrome", **D_)
    add(bx(dx1 - 0.004, dx1 + 0.024, yh + 0.060, yh + 0.090, dz1 - 0.006, dz1 - 0.002), "cb_hasptab", "grn", **D_)
    # hasp staple on the body side and the padlock (own node: remove it to open the door)
    hx, hy, hz = x1 + 0.018, yh + 0.075, dz1 + 0.010
    add(bx(x1, x1 + 0.006, hy - 0.030, hy + 0.030, CZ1 - 0.060, CZ1 - 0.010), "cb_staple", "galv")
    if q <= 2:
        add(tube([(hx, hy - 0.012, CZ1 - 0.035), (hx, hy - 0.012, hz)], 0.0035, 6), "cb_staple", "galv")
        add(tube([(hx, hy + 0.012, CZ1 - 0.035), (hx, hy + 0.012, hz)], 0.0035, 6), "cb_staple", "galv")
        add(tube([(hx, hy - 0.012, hz), (hx, hy + 0.012, hz)], 0.0035, 6), "cb_staple", "galv")
        zs = dz1 + 0.002
        PL = dict(node="Padlock", piv=(hx, hy, zs))
        arc = [(hx + 0.012 * math.cos(D(a)), hy - 0.008 + 0.012 * math.sin(D(a)), zs) for a in np.linspace(0, 180, s(9, 5, 3))]
        path = np.array([(hx + 0.012, hy - 0.030, zs)] + arc + [(hx - 0.012, hy - 0.030, zs)])
        add(tube(path, 0.0034, s(8, 6, 4), "M"), "cb_shackle", "chrome", **PL)
        add(bx(hx - 0.018, hx + 0.018, hy - 0.075, hy - 0.026, zs - 0.009, zs + 0.009, s(0.004, 0.003, 0), 1), "cb_lock", "brass", **PL)
    # --- interior: back panel, dial timer with motor, cam stack with contacts, relays, flasher, terminal strips, wiring
    zp = CZ0 + TK + 0.012
    if q <= 2:
        add(bx(x0 + 0.020, x1 - 0.020, y0 + 0.020, y1 - 0.020, CZ0 + TK, zp), "cb_panel", "int", dens=0.6)
    if q <= 2:
        # dial timer: housing, dial, keys, knob, motor can
        tx, ty = -0.080, CY0 + 0.500
        add(bx(tx - 0.105, tx + 0.105, ty - 0.100, ty + 0.100, zp, zp + 0.110, s(0.004, 0.003, 0), 1), "cb_timer", "timer")
        add(lz([(0, zp + 0.110), (0.078, zp + 0.110), (0.078, zp + 0.118), (0.074, zp + 0.122), (0, zp + 0.122)], s(32, 18, 10), x=tx, y=ty, sharp=40),
            "cb_dial", "dial", dens=2.2)
        if q <= 1:
            add(lz([(0, zp + 0.122), (0.016, zp + 0.122), (0.016, zp + 0.138), (0.012, zp + 0.142), (0, zp + 0.142)], s(14, 8), x=tx, y=ty, sharp=40),
                "cb_knob", "bake")
            for a in ((20, 75, 150, 230, 290) if q == 0 else ()):      # interval keys in the dial rim slots
                ca, sa = math.cos(D(a)), math.sin(D(a))
                add(bx(-0.004, 0.004, 0.0, 0.022, 0.0, 0.010).xf(chain(T(tx + 0.068 * ca, ty + 0.068 * sa, zp + 0.118), Rz(D(a - 90)))), "cb_key", "brass")
            add(lx([(0, tx + 0.105), (0.032, tx + 0.105), (0.032, tx + 0.150), (0.026, tx + 0.156), (0, tx + 0.156)], 14, y=ty + 0.040, z=zp + 0.050, sharp=40),
                "cb_motor", "motor")
        # cam stack: end plates, shaft, cams, insulated contact block with leaf springs, stepping solenoid
        cx0, cx1, cy = -0.150, 0.110, CY0 + 0.300
        for xx in (cx0, cx1):
            add(bx(xx - 0.003, xx + 0.003, cy - 0.050, cy + 0.070, zp, zp + 0.090), "cb_camplate", "steelp")
        add(lx([(0.005, cx0), (0.005, cx1)], 8, y=cy, z=zp + 0.050, sharp=60), "cb_camshaft", "steelp")
        nc = s(12, 12, 6)
        for k in range(nc):
            xx = cx0 + 0.016 + k * (cx1 - cx0 - 0.032) / max(nc - 1, 1)
            if q == 0:
                cam = [((0.026 + (0.006 if (math.cos(D(a) * 1.0 + k * 0.9) > 0.35) else 0.0)) * math.cos(D(a)),
                        (0.026 + (0.006 if (math.cos(D(a) * 1.0 + k * 0.9) > 0.35) else 0.0)) * math.sin(D(a))) for a in range(0, 360, 20)]
                add(ex_x([(p[0], p[1]) for p in cam], xx - 0.004, xx + 0.004).xf(T(0, cy, zp + 0.050)), "cb_cam", "fiber")
                add(bx(xx - 0.003, xx + 0.003, cy + 0.030, cy + 0.034, zp + 0.035, zp + 0.075), "cb_leaf", "brass")
            else:
                add(lx([(0, xx - 0.004), (0.028, xx - 0.004), (0.028, xx + 0.004), (0, xx + 0.004)], 8, y=cy, z=zp + 0.050), "cb_cam", "fiber")
        add(bx(cx0 + 0.006, cx1 - 0.006, cy + 0.034, cy + 0.060, zp + 0.020, zp + 0.080), "cb_contactblk", "bake")
        if q <= 1:
            add(lx([(0, cx1 + 0.003), (0.024, cx1 + 0.003), (0.024, cx1 + 0.050), (0, cx1 + 0.050)], 12, y=cy, z=zp + 0.050, sharp=40), "cb_solenoid", "motor")
        # relays (octal-base cans) and the flasher unit
        for k in range(3):
            rx = 0.040 + k * 0.055
            add(lz([(0, zp), (0.024, zp), (0.024, zp + 0.012), (0.022, zp + 0.014), (0.022, zp + 0.085), (0.018, zp + 0.090), (0, zp + 0.090)],
                   s(14, 8, 6), x=rx, y=CY0 + 0.530, sharp=40), "cb_relay", "relay")
        add(bx(0.040, 0.150, CY0 + 0.400, CY0 + 0.470, zp, zp + 0.065, s(0.004, 0.003, 0), 1), "cb_flasher", "relay")
        # terminal strips (two barrier strips) with screw heads
        for k, ty_ in enumerate((CY0 + 0.085, CY0 + 0.150)):
            add(bx(-0.170, 0.170, ty_ - 0.016, ty_ + 0.016, zp, zp + 0.020), "cb_tstrip", "bake")
            if q == 0:
                for j in range(12):
                    xs = -0.154 + j * 0.028
                    add(bx(xs + 0.0125, xs + 0.0155, ty_ - 0.016, ty_ + 0.016, zp + 0.020, zp + 0.028), "cb_tbar", "bake")
                L.append(F("tscrew", q, [orient((-0.154 + j * 0.028, ty_ + dy, zp + 0.020), (0, 0, 1)) for j in range(12) for dy in (-0.008, 0.008)], "brass"))
        # wiring: laced trunk up the left side, branches to strips, timer, cam block, relays
        if q <= 1:
            W = []
            W.append(("cb_wire_trunk", [(-0.185, CY0 + 0.050, zp + 0.012), (-0.185, CY0 + 0.300, zp + 0.016), (-0.180, CY0 + 0.600, zp + 0.016),
                                        (-0.120, CY0 + 0.640, zp + 0.016), (0.150, CY0 + 0.640, zp + 0.014)], 0.010))
            for k, (ty_, tx_) in enumerate(((CY0 + 0.085, -0.140), (CY0 + 0.150, -0.140), (CY0 + 0.300, cx0), (CY0 + 0.530, 0.040),
                                            (CY0 + 0.500, tx - 0.105), (CY0 + 0.430, 0.040))):
                W.append((f"cb_wire_b{k}", [(-0.185, ty_ + 0.012, zp + 0.014), (-0.175, ty_ + 0.004, zp + 0.024), (tx_ - 0.010, ty_, zp + 0.024)], 0.005))
            W.append(("cb_wire_up", [(0.150, CY0 + 0.640, zp + 0.014), (0.168, CY0 + 0.560, zp + 0.020), (0.168, CY0 + 0.180, zp + 0.020),
                                     (0.150, CY0 + 0.160, zp + 0.024)], 0.007))
            W.append(("cb_wire_in", [(0.0, CY0 + 0.005, zc), (-0.020, CY0 + 0.040, zc - 0.030), (-0.120, CY0 + 0.060, zp + 0.020),
                                     (-0.185, CY0 + 0.050, zp + 0.012)], 0.012))
            for nm, path, r in (W if q == 0 else W[:1]):
                pts = chaikin(np.array(path), 2 if q == 0 else 1)
                add(tube(pts, r, s(6, 4), "M"), nm, "wire", dens=0.8)
        # main switch box (safety switch) lower right
        add(bx(0.100, 0.175, CY0 + 0.200, CY0 + 0.330, zp, zp + 0.055, s(0.003, 0.002, 0), 1), "cb_switch", "grn")
        if q <= 1:
            add(bx(0.175, 0.182, CY0 + 0.250, CY0 + 0.300, zp + 0.020, zp + 0.035), "cb_switch", "grn")
            add(bx(0.179, 0.186, CY0 + 0.300, CY0 + 0.345, zp + 0.022, zp + 0.033), "cb_swhandle", "grn")
    # inside of the door: timing chart card (signs sheet)
    if q <= 1:
        g = Mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [(0, 0, -1)] * 4, np.array([(1, 1), (0, 1), (0, 0), (1, 0)], float),
                 [(0, 2, 1), (0, 3, 2)], "M").xf(S(0.180, 0.120, 1))
        g.UV = sign_uv(g.UV, "timing")
        L.append(It(g.xf(T(-0.070, CY0 + 0.240, dz1 - TK - 0.0008)), "cb_card", mat="M_Sig_Signs", node="Door", piv=HINGE))
        # maker's plate on the door face
        g2 = Mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [(0, 0, 1)] * 4, np.array([(0, 1), (1, 1), (1, 0), (0, 0)], float),
                  [(0, 1, 2), (0, 2, 3)], "M").xf(S(0.100, 0.050, 1))
        g2.UV = sign_uv(g2.UV, "cabplate")
        L.append(It(g2.xf(T(-0.090, CY0 + 0.590, dz1 + 0.0008)), "cb_plate", mat="M_Sig_Signs", node="Door", piv=HINGE))
    return L

def cabinet(q):
    ms = assemble(cabinet_items(q))
    hl = [hull_pts([(x, y, z) for x in (-CW / 2 - 0.02, CW / 2 + 0.03) for y in (CY0, CY0 + CH + 0.004) for z in (CZ0 - 0.01, CZ1 + 0.012)]),
          hull_pts([(x, y, z) for x in (-CW / 2 - 0.09, CW / 2 + 0.09) for y in (-0.15, PAD_Y + 0.006) for z in (CZ0 - 0.08, CZ1 + 0.11)])]
    dh = hull_pts([(x, y, z) for x in (-CW / 2 - 0.006, CW / 2 + 0.024) for y in (CY0 + 0.004, CY0 + CH - 0.004)
                   for z in (CZ1 + 0.012 + TK - DOOR_T, CZ1 + 0.040)])
    dh.node = "Door"; dh.pivot = HINGE
    return ms, hl + [dh]


# =================================================================== railroad crossing: mast, flasher units, signs, bell
MAST_R = 0.0635                        # 5 in OD mast
FND_TOP = 0.150                        # foundation top above grade
MAST_TOP = 4.750
XARM_Y = 2.450                         # light centres (8 ft)
UNIT_X = 0.380                         # 30 in light spacing
DISC_Z = 0.090                         # background disc plane (front units +, back units -)
DISC_R = 0.254                         # 20 in background
RLR = 0.150                            # 12 in roundel
HOOD_L = 0.300
TRACKS_Y = 3.050                       # 2 TRACKS sign centre (27 x 18 in)
TRK_W, TRK_H = 0.686, 0.457
XB_Y = 4.000                           # crossbuck centre
XB_L, XB_W, XB_T = 1.219, 0.229, 0.022 # 48 x 9 in boards, 7/8 in thick
XB_Z0 = 0.115                          # back face of the rear board
JB_Y0, JB_Y1 = 0.880, 1.140            # junction box (mast back)
BELL_Y = MAST_TOP

def flasher_unit(q):
    """One 12 in flashing light unit in its frame: background disc face at z = 0, light toward +Z, centre at the origin.
    Lamp insert node: Flash_{side}_{st} (format side when placing)."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="blk", **kw): L.append(It(m, part, cls, **kw))
    seg = s(32, 24, 14, 8)
    if q <= 2:
        add(lz([(0, -0.003), (DISC_R - 0.014, -0.003), (DISC_R - 0.014, -0.016), (DISC_R, -0.016), (DISC_R, 0.0), (0, 0.0)] if q == 0 else
               [(0, -0.003), (DISC_R, -0.003), (DISC_R, 0.0), (0, 0.0)], seg, sharp=40), "fl_disc", "disc", proj="cyl", ax=2, nsec=4, polar=True)
    else:
        add(lz([(0, -0.003), (DISC_R, -0.003), (DISC_R, 0.0), (0, 0.0)], seg, sharp=40), "fl_disc", "disc", proj="cyl", ax=2, nsec=4, polar=True)
    hs = s(24, 16, 10, 6)
    if q <= 2:
        add(lz([(0, -0.092), (0.034, -0.092), (0.034, -0.068), (0.130, -0.046), (0.158, 0.0), (0.158, 0.128), (0.14, 0.128)] if q == 0 else
               [(0, -0.07), (0.130, -0.046), (0.158, 0.0), (0.158, 0.128), (0.14, 0.128)],
               hs, sharp=40), "fl_housing", proj="cyl", ax=2, nsec=4, polar=True)
        add(lz([(RLR, 0.126), (0.173, 0.126), (0.173, 0.153), (0.167, 0.159), (RLR, 0.159), (RLR, 0.148)] if q == 0 else
               [(RLR, 0.126), (0.173, 0.126), (0.173, 0.159), (RLR, 0.159)], hs, sharp=40), "fl_door", proj="cyl", ax=2, nsec=4)
    else:
        add(lz([(0, -0.07), (0.158, -0.07), (0.158, 0.159), (0, 0.159)], hs, sharp=40), "fl_housing", proj="cyl", ax=2, nsec=4, polar=True)
    add(_visor(0.1765, 0.1785, 0.150, HOOD_L, s(0.10, 0.10, 0.12, 0.12), s(28, 18, 12, 8), cut_deg=160), "fl_hood", "hood", proj="cyl", ax=2, nsec=4, dens=0.6)
    if q <= 1:
        add(bx(-0.190, -0.170, -0.020, 0.020, 0.120, 0.145), "fl_hinge")
        add(tube([(-0.181, -0.032, 0.140), (-0.181, 0.032, 0.140)], 0.004, 6, "M"), "fl_hingepin", "galv")
        add(bx(0.168, 0.190, -0.016, 0.016, 0.110, 0.150), "fl_latch")
        L.append(F("wing", q, [orient((0.181, 0.0, 0.150), (0, 0, 1))], "bronze"))
        L.append(F("carriage", q, [orient((0.205 * math.cos(D(a)), 0.205 * math.sin(D(a)), 0.0), (0, 0, 1)) for a in (45, 135, 225, 315)]))
    lm = lens_mesh(q, RLR, 0.146, 0.030, rim=RLR + 0.003)
    for st, dz in (("Off", 0.0), ("On", 0.0006)):
        L.append(It(lm.xf(T(0, 0, dz)), "rr_lens", node=f"Flash_{{side}}_{st}", mat=f"{LAMP_MAT['R']}_{st}", piv=(0.0, 0.0, -DISC_Z)))
    return L

UNIT_M = {(side, face): (chain(T(sx * UNIT_X, XARM_Y, DISC_Z), Ry(0)) if face == "F" else chain(T(sx * UNIT_X, XARM_Y, -DISC_Z), Ry(D(180))))
          for side, sx in (("L", -1), ("R", 1)) for face in ("F", "B")}

def _blade(L, q, text, ang, z0):
    """Crossbuck board: painted wood blank (atlas) + face (signs sheet)."""
    M = chain(T(0, XB_Y, 0), Rz(D(ang)))
    c = Lq(q, 0.002, 0.0015, 0, 0)
    b = ex_z(cham2(XB_L / 2, XB_W / 2, 0.003 if q <= 1 else 0.0), z0, z0 + XB_T, c, 1)
    # drop the front cap (replaced by the sign face)
    tri = b.P[b.I]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    keep = ~((fn[:, 2] > 0.99) & (tri[:, :, 2].min(1) > z0 + XB_T - 1e-6))
    b = Mesh(b.P, b.N, b.UV, b.I[keep], "M")
    L.append(It(b, f"xb_board_{text}", "wood_w", post=[M], dens=0.5))
    hw, hh = XB_L / 2 - c - 0.003, XB_W / 2 - c
    nu = Lq(q, 8, 4, 1, 1)
    P = [(x, y, z0 + XB_T) for y in (-hh, hh) for x in np.linspace(-hw, hw, nu + 1)]
    I = []
    for i in range(nu): I += [(i, i + 1, nu + 2 + i), (i, nu + 2 + i, nu + 1 + i)]
    g = Mesh(P, [(0, 0, 1)] * len(P), np.zeros((len(P), 2)), I, "M")
    g.UV = sign_uv(np.c_[(g.P[:, 0] + hw) / (2 * hw), (hh - g.P[:, 1]) / (2 * hh)], text)
    L.append(It(g, f"xb_face_{text}", mat="M_Sig_Signs", post=[M]))

def mast_items(q):
    """Foundation, cast mast base, 5 in mast, crossarm fitting and arms, flasher units, 2 TRACKS sign, crossbuck, bell,
    junction box and conduit (asset frame)."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="alum", **kw): L.append(It(m, part, cls, **kw))
    # concrete foundation, 6 in above grade
    add(ex_y([(-0.33, -0.33), (0.33, -0.33), (0.33, 0.33), (-0.33, 0.33)], -0.60, FND_TOP, s(0.015, 0.012, 0, 0), 1), "rr_fnd", "conc", dens=0.55)
    # cast-iron mast base: square flange, bell socket with four gussets
    fy0, fy1 = FND_TOP, FND_TOP + 0.025
    if q <= 2:
        add(ex_y(cham2(0.180, 0.180, 0.030), fy0, fy1, s(0.003, 0.002, 0), 1), "rr_base")
        add(ly([(0.115, fy1 - 0.001), (0.100, fy1 + 0.050), (0.086, fy1 + 0.170), (0.086, fy1 + 0.205), (0.080, fy1 + 0.212), (MAST_R + 0.001, fy1 + 0.212)]
               if q <= 1 else [(0.115, fy1), (0.086, fy1 + 0.17), (0.086, fy1 + 0.212), (MAST_R, fy1 + 0.212)], s(28, 18, 10), sharp=35), "rr_socket",
            proj="cyl", ax=1)
        if q <= 1:
            for a in (0, 90, 180, 270):
                gus = [(0.090, fy1), (0.170, fy1), (0.170, fy1 + 0.022), (0.092, fy1 + 0.130)]
                add(ex_x([(z, y) for z, y in gus], -0.007, 0.007).xf(Ry(D(a))), "rr_gusset")
            L.append(F("anchor", q, [chain(T(sx * 0.140, fy1, sz * 0.140), UP) for sx in (-1, 1) for sz in (-1, 1)]))
    else:
        add(ex_y(cham2(0.180, 0.180, 0.030), fy0, fy1), "rr_base")
        add(ly([(0.115, fy1), (0.086, fy1 + 0.212), (MAST_R, fy1 + 0.212)], 8, sharp=35), "rr_socket", proj="cyl", ax=1)
    # mast: lower and upper lengths screwed into the crossarm cross fitting
    seg = s(28, 18, 10, 8)
    add(ly([(MAST_R, fy1 + 0.18), (MAST_R, XARM_Y - 0.090)], seg, sharp=60), "rr_mast_lo", proj="cyl", ax=1, nsec=4, dens=0.4)
    add(ly([(MAST_R, XARM_Y + 0.090), (MAST_R, MAST_TOP), (0, MAST_TOP)], seg, sharp=60), "rr_mast_hi", proj="cyl", ax=1, nsec=4, dens=0.4)
    # crossarm: cast cross fitting, two 2-3/8 in pipe arms, end tees carrying the back-to-back units
    if q <= 2:
        add(ly([(0.076, XARM_Y - 0.100), (0.080, XARM_Y - 0.092), (0.080, XARM_Y + 0.092), (0.076, XARM_Y + 0.100), (MAST_R, XARM_Y + 0.100)]
               if q <= 1 else [(0.078, XARM_Y - 0.1), (0.078, XARM_Y + 0.1), (MAST_R, XARM_Y + 0.1)], s(24, 16, 10), sharp=35), "rr_cross", proj="cyl", ax=1)
        add(ly([(MAST_R + 0.0005, XARM_Y - 0.100), (0.076, XARM_Y - 0.100)], s(24, 16, 10), sharp=35), "rr_cross", proj="cyl", ax=1)
        add(lx([(0.046, -0.130), (0.046, 0.130)], s(20, 12, 8), y=XARM_Y, sharp=40), "rr_crosshub", proj="cyl", ax=0)
        for sx in (-1, 1):
            add(lx([(0.0302, 0.125), (0.0302, UNIT_X - 0.060)] if sx > 0 else [(0.0302, -(UNIT_X - 0.060)), (0.0302, -0.125)], s(14, 10, 6), y=XARM_Y, sharp=40),
                "rr_arm", "alum", proj="cyl", ax=0)
            xa, xb = sorted((sx * (UNIT_X - 0.065), sx * (UNIT_X + 0.065)))
            add(lx([(0, xa), (0.044, xa), (0.044, xb), (0, xb)], s(20, 12, 8), y=XARM_Y, sharp=40), "rr_tee", "blk", proj="cyl", ax=0)
    else:
        add(lx([(0.04, -UNIT_X), (0.04, UNIT_X)], 6, y=XARM_Y), "rr_arm", proj="cyl", ax=0)
    fu = flasher_unit(q)
    for (side, face), M in UNIT_M.items():
        L += place(fu, M, side=side)
    # 2 TRACKS sign: flanged steel blank, two channel brackets with U-bolts round the mast
    zs = MAST_R + 0.036
    if q <= 2:
        for dy in (-0.140, 0.140):
            add(bx(-0.200, 0.200, TRACKS_Y + dy - 0.020, TRACKS_Y + dy + 0.020, MAST_R - 0.002, zs - 0.002), "rr_trkbr", "galv")
            if q <= 1:
                ub = [(0.010 * 0 + MAST_R * 1.08 * math.sin(D(a)), TRACKS_Y + dy, MAST_R * 1.08 * math.cos(D(a))) for a in np.linspace(90, 270, 9)]
                add(tube(np.array([(MAST_R * 1.08, TRACKS_Y + dy, MAST_R)] + ub + [(-MAST_R * 1.08, TRACKS_Y + dy, MAST_R)]), 0.0055, 6, "M"),
                    "rr_ubolt", "galv")
    tb = ex_z(cham2(TRK_W / 2, TRK_H / 2, 0.020), zs - 0.014, zs, 0, 0).xf(T(0, TRACKS_Y, 0))
    tri = tb.P[tb.I]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    tb = Mesh(tb.P, tb.N, tb.UV, tb.I[~((fn[:, 2] > 0.99) & (tri[:, :, 2].min(1) > zs - 1e-6))], "M")
    add(tb, "rr_trkblank", "signback", dens=0.4)
    g = Mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [(0, 0, 1)] * 4, np.array([(0, 1), (1, 1), (1, 0), (0, 0)], float),
             [(0, 1, 2), (0, 2, 3)], "M")
    o2 = cham2(TRK_W / 2, TRK_H / 2, 0.020)   # chamfered-corner face: fan from the centre
    P = np.vstack([(0, 0), o2]); I = [(0, 1 + i, 1 + (i + 1) % 8) for i in range(8)]
    g = Mesh(np.c_[P, np.zeros(len(P))], [(0, 0, 1)] * len(P), np.zeros((len(P), 2)), I, "M"); fix_winding(g)
    g.UV = sign_uv(np.c_[P[:, 0] / TRK_W + 0.5, 0.5 - P[:, 1] / TRK_H], "tracks")
    L.append(It(g.xf(T(0, TRACKS_Y, zs)), "rr_trkface", mat="M_Sig_Signs"))
    if q <= 1:
        L.append(F("carriage", q, [orient((sx * 0.150, TRACKS_Y + dy, zs), (0, 0, 1)) for sx in (-1, 1) for dy in (-0.140, 0.140)]))
    # crossbuck: cast bracket (split collar + web + diamond pad), rear board RAILROAD, front board CROSSING
    if q <= 2:
        add(ly([(MAST_R + 0.0005, XB_Y - 0.090), (0.076, XB_Y - 0.090), (0.076, XB_Y + 0.090), (MAST_R + 0.0005, XB_Y + 0.090)], s(24, 14, 8), sharp=40),
            "xb_collar", "alum", proj="cyl", ax=1)
        add(bx(-0.022, 0.022, XB_Y - 0.075, XB_Y + 0.075, 0.070, XB_Z0 - 0.012), "xb_web", "alum")
        add(ex_z(cham2(0.085, 0.085, 0.030), XB_Z0 - 0.014, XB_Z0, s(0.002, 0, 0), 1).xf(chain(T(0, XB_Y, 0), Rz(D(45)))), "xb_pad", "alum")
        if q <= 1:
            for sx in (-1, 1):
                add(bx(sx * 0.082 - 0.010, sx * 0.082 + 0.010, XB_Y - 0.060, XB_Y + 0.060, -0.022, 0.022), "xb_collar", "alum")
            L.append(F("hex17", q, [orient((sx * 0.092, XB_Y + dy, 0.0), (sx, 0, 0)) for sx in (-1, 1) for dy in (-0.035, 0.035)]))
    _blade(L, q, "railroad", -45, XB_Z0)
    _blade(L, q, "crossing", 45, XB_Z0 + XB_T)
    if q <= 1:
        L.append(F("carriage", q, [orient((dx, XB_Y + dy, XB_Z0 + 2 * XB_T), (0, 0, 1)) for dx, dy in ((0, 0.072), (0, -0.072), (0.072, 0), (-0.072, 0))]))
    # bell: mast-top cap, cast mechanism housing, gong on its centre stud, striker under the rim
    add(ly([(0.0, BELL_Y - 0.040), (0.074, BELL_Y - 0.040), (0.074, BELL_Y + 0.012), (0.070, BELL_Y + 0.016), (0, BELL_Y + 0.016)], s(24, 14, 8),
           sharp=35), "bl_cap", "blk", proj="cyl", ax=1)
    hy0, hy1 = BELL_Y + 0.016, BELL_Y + 0.150
    if q <= 2:
        add(skin([ring_y(cham2(0.080, 0.064, 0.014), hy0), ring_y(cham2(0.080, 0.064, 0.014), hy1 - 0.016), ring_y(cham2(0.066, 0.050, 0.012), hy1)],
                 20, caps=(True, True)), "bl_house", "blk")
        if q <= 1:
            add(ex_z(cham2(0.062, 0.050, 0.010), 0.064, 0.070, 0.0015, 1).xf(T(0, (hy0 + hy1) / 2 - 0.006, 0)), "bl_cover", "blk")
            L.append(F("screw8", q, [orient((dx, (hy0 + hy1) / 2 - 0.006 + dy, 0.070), (0, 0, 1)) for dx in (-0.048, 0.048) for dy in (-0.036, 0.036)]))
    else:
        add(bx(-0.08, 0.08, hy0, hy1, -0.064, 0.064), "bl_house", "blk")
    gy = hy1 - 0.030
    gs = s(36, 22, 12, 8)
    if q <= 1:
        gong = [(0, gy + 0.100), (0.055, gy + 0.096), (0.100, gy + 0.076), (0.132, gy + 0.042), (0.146, gy + 0.004), (0.150, gy),
                (0.155, gy), (0.155, gy + 0.004), (0.150, gy + 0.030), (0.137, gy + 0.062), (0.104, gy + 0.090), (0.057, gy + 0.106), (0, gy + 0.110)]
    else:
        gong = [(0, gy + 0.100), (0.13, gy + 0.05), (0.15, gy), (0.155, gy), (0.14, gy + 0.06), (0, gy + 0.11)]
    add(ly(gong, gs, sharp=50), "bl_gong", "gong", proj="cyl", ax=1, polar=True, dens=0.9)
    if q <= 1:
        L.append(F("cap20", q, [chain(T(0, gy + 0.108, 0), UP)], "gong"))
        add(bx(0.060, 0.126, hy1 - 0.050, hy1 - 0.038, -0.008, 0.008), "bl_striker", "steelp")
        add(bx(0.118, 0.136, hy1 - 0.060, hy1 - 0.030, -0.011, 0.011, 0.003, 1), "bl_striker", "steelp")
    # junction box on the mast back: cast body, bolted cover, straps; 1 in conduit down into the foundation
    jz0 = -(MAST_R + 0.016)
    if q <= 2:
        jp = cham2(0.100, (JB_Y1 - JB_Y0) / 2, 0.016)
        add(skin([ring_z(jp, 0.0), ring_z(jp, 0.095)], 20, caps=(True, False)).xf(chain(T(0, (JB_Y0 + JB_Y1) / 2, jz0), Ry(D(180)))), "jb_body")
        add(ex_z(cham2(0.104, (JB_Y1 - JB_Y0) / 2 + 0.004, 0.018), 0.0, 0.010, s(0.002, 0, 0), 1)
            .xf(chain(T(0, (JB_Y0 + JB_Y1) / 2, jz0 - 0.095), Ry(D(180)))), "jb_cover")
        if q <= 1:
            L.append(F("screw8", q, [orient((dx, (JB_Y0 + JB_Y1) / 2 + dy, jz0 - 0.105), (0, 0, -1)) for dx in (-0.082, 0.082) for dy in (-0.110, 0.110)]))
            for yb in (JB_Y0 + 0.040, JB_Y1 - 0.040):
                add(ly([(MAST_R, yb - 0.016), (MAST_R + 0.004, yb - 0.016), (MAST_R + 0.004, yb + 0.016), (MAST_R, yb + 0.016)], s(24, 14), sharp=60),
                    "jb_strap", "galv", proj="cyl", ax=1)
                add(bx(-0.030, 0.030, yb - 0.016, yb + 0.016, jz0 + 0.0, -MAST_R + 0.002), "jb_strap", "galv")
    else:
        add(bx(-0.1, 0.1, JB_Y0, JB_Y1, jz0 - 0.095, jz0), "jb_body")
    cx_, cz_ = 0.050, jz0 - 0.050
    add(ly([(0.0167, FND_TOP - 0.004), (0.0167, JB_Y0)], s(12, 8, 6), x=cx_, z=cz_, sharp=60), "jb_conduit", "galv", proj="cyl", ax=1)
    if q <= 1:
        add(ly([(0.0, JB_Y0 - 0.020), (0.026, JB_Y0 - 0.020), (0.026, JB_Y0 + 0.002), (0, JB_Y0 + 0.002)], 12, x=cx_, z=cz_, sharp=40), "jb_hub", "galv")
        add(ly([(0.0, FND_TOP), (0.024, FND_TOP), (0.024, FND_TOP + 0.030), (0, FND_TOP + 0.030)], 12, x=cx_, z=cz_, sharp=40), "jb_hub", "galv")
    return L

def mast_hulls():
    hl = [hull_pts([(x, y, z) for x in (-0.33, 0.33) for y in (-0.05, FND_TOP) for z in (-0.33, 0.33)]),
          hull_pts([(x, y, z) for x in (-0.18, 0.18) for y in (FND_TOP, FND_TOP + 0.24) for z in (-0.18, 0.18)]),
          hull_pts(cyl_pts((0, 0, 0), 1, MAST_R, FND_TOP + 0.24, MAST_TOP + 0.02, 10)),
          hull_pts([(x, y, z) for x in (-UNIT_X - DISC_R, -UNIT_X + 0.185) for y in (XARM_Y - DISC_R, XARM_Y + DISC_R)
                    for z in (-DISC_Z - 0.16 - HOOD_L, DISC_Z + 0.16 + HOOD_L)]),
          hull_pts([(x, y, z) for x in (UNIT_X - 0.185, UNIT_X + DISC_R) for y in (XARM_Y - DISC_R, XARM_Y + DISC_R)
                    for z in (-DISC_Z - 0.16 - HOOD_L, DISC_Z + 0.16 + HOOD_L)]),
          hull_pts([(x, y, z) for x in (-UNIT_X + 0.185, UNIT_X - 0.185) for y in (XARM_Y - 0.11, XARM_Y + 0.11) for z in (-0.09, 0.09)]),
          hull_pts([(x, y, z) for x in (-TRK_W / 2, TRK_W / 2) for y in (TRACKS_Y - TRK_H / 2, TRACKS_Y + TRK_H / 2) for z in (MAST_R, MAST_R + 0.04)]),
          hull_pts([(x, y, z) for x in (-0.11, 0.11) for y in (JB_Y0, JB_Y1) for z in (-0.19, -MAST_R)])]
    for ang, z0 in ((-45, XB_Z0), (45, XB_Z0 + XB_T)):
        M = chain(T(0, XB_Y, 0), Rz(D(ang)))
        hl.append(hull_box(0, 0, z0 + XB_T / 2, XB_L, XB_W, XB_T, M))
    hl.append(hull_pts([(x, y, z) for x in (-0.16, 0.16) for y in (BELL_Y - 0.04, BELL_Y + 0.235) for z in (-0.16, 0.16)]))
    return hl

def flasher_mast(q):
    return assemble(mast_items(q)), mast_hulls()


# =================================================================== RRCrossing_Gate
GP = (0.0, 1.150, 0.600)               # arm shaft axis (pivot), rotation about +Z
ARM_S0, ARM_S1 = 0.100, 8.800          # wood arm from / to (distance from the pivot toward -X)
ARM_H0, ARM_H1 = 0.152, 0.076          # arm depth at the butt / tip
ARM_W0, ARM_W1 = 0.102, 0.064          # arm thickness
LAMP_S = {"ArmLamp_1": 3.700, "ArmLamp_2": 6.200, "ArmLamp_Tip": 8.600}
MECH = dict(x=0.200, y0=0.700, y1=1.300, z0=0.075, z1=0.415)

def arm_h(sv): return ARM_H0 + (ARM_H1 - ARM_H0) * (sv - ARM_S0) / (ARM_S1 - ARM_S0)
def arm_w(sv): return ARM_W0 + (ARM_W1 - ARM_W0) * (sv - ARM_S0) / (ARM_S1 - ARM_S0)

def arm_uv(m):
    """Metric UVs for the tileable stripe set: U = distance along the arm, V = 2 x height (or width on the top/bottom)."""
    sv = -(m.P[:, 0] - GP[0]); vy = m.P[:, 1] - GP[1]; vz = (m.P[:, 2] - GP[2])
    side = np.abs(m.N[:, 2]) >= np.abs(m.N[:, 1])
    v = np.where(side, vy * np.sign(m.N[:, 2] + 1e-9), vz * np.sign(m.N[:, 1] + 1e-9) + np.sign(m.N[:, 1]) * arm_h(sv) / 2)
    m.UV = np.c_[sv, 2.0 * v]; return m

def gate_own(q):
    """Mechanism housing on the mast front, shaft; node GateArm: hub, arm bracket, wood arm, counterweights, arm lamps."""
    s = lambda *v: Lq(q, *v); L = []
    def add(m, part, cls="alum", **kw): L.append(It(m, part, cls, **kw))
    x, y0, y1, z0, z1 = MECH["x"], MECH["y0"], MECH["y1"], MECH["z0"], MECH["z1"]
    zc, hd = (z0 + z1) / 2, (z1 - z0) / 2
    yb = y1 - 0.100
    if q <= 2:
        base = cham2(x, hd, 0.026); lip = cham2(x + 0.006, hd + 0.006, 0.028)
        add(skin([ring_y(base, y0), ring_y(base, yb - 0.012), ring_y(lip, yb - 0.012), ring_y(lip, yb)] if q <= 1 else
                 [ring_y(base, y0), ring_y(base, yb)], 20, caps=(True, False)).xf(T(0, 0, zc)), "gm_body")
        arch = [(x + 0.006, yb), (x + 0.006, yb + 0.030)] + [((x + 0.006) * math.cos(D(a)), yb + 0.030 + 0.070 * math.sin(D(a)))
                                                             for a in np.linspace(15, 165, s(9, 6, 4))] + [(-x - 0.006, yb + 0.030), (-x - 0.006, yb)]
        add(ex_z(arch, z0 - 0.006, z1 + 0.006, s(0.004, 0.003, 0), 1), "gm_cover")
        if q <= 1:
            # hand-crank access cover on the field side (+X), cover hinge bolt, cast lettering by texture
            add(lx([(0, x), (0.052, x), (0.052, x + 0.008), (0.046, x + 0.012), (0, x + 0.012)], 20, y=1.000, z=zc, sharp=40), "gm_crank")
            L.append(F("hex17", q, [orient((x + 0.012, 1.000 + 0.034, zc), (1, 0, 0))]))
            # cover clamp bolts along the lip, lifting eye
            L.append(F("hex17", q, [orient((sx * (x + 0.006), yb - 0.006, zc + dz), (sx, 0, 0)) for sx in (-1, 1) for dz in (-0.10, 0.10)]))
    else:
        add(bx(-x, x, y0, y1, z0, z1), "gm_body")
    # mounting to the mast: saddle pad + two U-bolts round the mast back
    add(bx(-0.080, 0.080, y0 + 0.060, y1 - 0.160, MAST_R - 0.004, z0), "gm_saddle")
    if q <= 2:
        for yy in (y0 + 0.110, y1 - 0.210):
            ub = [(MAST_R * 1.08 * math.sin(D(a)), yy, MAST_R * 1.08 * math.cos(D(a))) for a in np.linspace(90, 270, s(9, 7, 5))]
            add(tube(np.array([(MAST_R * 1.08, yy, z0)] + ub + [(-MAST_R * 1.08, yy, z0)]), 0.0075, s(8, 6, 4), "M"), "gm_ubolt", "galv")
    # shaft bearing boss and shaft
    add(lz([(0.060, z1 - 0.002), (0.060, z1 + 0.022), (0.054, z1 + 0.030), (0, z1 + 0.030)], s(24, 14, 8), y=GP[1], sharp=40), "gm_boss")
    add(lz([(0.032, z1 + 0.030), (0.032, GP[2] - 0.050)], s(18, 12, 8), y=GP[1], sharp=60), "gm_shaft", "steelp", proj="cyl", ax=2)
    # ---- GateArm node
    G = dict(node="GateArm", piv=GP)
    px, py, pz = GP
    add(lz([(0.0, pz - 0.060), (0.090, pz - 0.060), (0.090, pz - 0.044), (0.060, pz - 0.040), (0, pz - 0.040)], s(28, 16, 10), x=px, y=py, sharp=40),
        "ga_hub", "blk", **G)
    wb = ARM_W0 / 2
    plate = [(px + 0.110, py - 0.095), (px + 0.110, py + 0.095), (px - 0.950, py + 0.085), (px - 0.950, py - 0.085)]
    for sz in (-1, 1):
        za = pz + sz * (wb + 0.001); zb_ = pz + sz * (wb + 0.011)
        add(ex_z(plate, min(za, zb_), max(za, zb_), s(0.002, 0.0015, 0), 1), "ga_plate", "blk", **G)
    if q <= 1:
        bxs = (-0.170, -0.420, -0.670, -0.900)
        L.append(F("hex24", q, [orient((px + bx_, py, pz + wb + 0.011), (0, 0, 1)) for bx_ in bxs], "galv"))
        L[-1].node, L[-1].piv = "GateArm", GP
        L.append(F("hex24", q, [orient((px + bx_, py, pz - wb - 0.011), (0, 0, -1)) for bx_ in bxs], "galv"))
        L[-1].node, L[-1].piv = "GateArm", GP
    # counterweight arm (flat bar) and the cast-iron weight stack with two tie rods
    add(bx(px, px + 0.860, py - 0.040, py + 0.040, pz - 0.060, pz - 0.046), "ga_cwarm", "blk", **G)
    nwt = 6; wt = 0.034
    outline = ([(0.070 + 0.085 * math.cos(D(a)), 0.095 * math.sin(D(a))) for a in np.linspace(-90, 90, s(7, 5, 3))] +
               [(-0.070 + 0.085 * math.cos(D(a)), 0.095 * math.sin(D(a))) for a in np.linspace(90, 270, s(7, 5, 3))])
    zst0 = pz - 0.044
    if q == 0:
        for k in range(nwt):
            add(ex_z(outline, zst0 + k * wt + 0.0008, zst0 + (k + 1) * wt - 0.0008, s(0.003, 0.002), 1).xf(T(px + 0.640, py, 0)), "ga_weight", "iron", **G)
        for xr in (px + 0.570, px + 0.710):
            add(lz([(0.011, zst0 - 0.022), (0.011, zst0 + nwt * wt + 0.024)], 8, x=xr, y=py, sharp=60), "ga_tierod", "galv", **G)
        L.append(F("hex24", q, [orient((px + xr, py, zst0 + nwt * wt), (0, 0, 1)) for xr in (0.570, 0.710)] +
                   [orient((px + xr, py, zst0 - 0.0), (0, 0, -1)) for xr in (0.570, 0.710)], "galv"))
        L[-1].node, L[-1].piv = "GateArm", GP
    else:
        add(ex_z(outline, zst0, zst0 + nwt * wt).xf(T(px + 0.640, py, 0)), "ga_weight", "iron", **G)
    # wood arm: tapered, chamfered arrises; tileable striped wood set with metric UVs
    ns = s(9, 6, 3, 2); c = s(0.008, 0.008, 0.006, 0.0)
    rings = []
    for sv in np.linspace(ARM_S1, ARM_S0, ns):
        hh, ww = arm_h(sv) / 2, arm_w(sv) / 2
        sec = cham2(hh, ww, c) if c > 0 else np.array([(hh, -ww), (hh, ww), (-hh, ww), (-hh, -ww)], float)
        rings.append(ring_x(sec, px - sv) + (0, py, pz))
    arm = skin(rings, 20, caps=(True, True))
    L.append(It(arm_uv(arm), "ga_arm", mat="M_Sig_ArmWood", **G))
    # arm lamps: two-faced cast lamp on a clamp bracket; lens inserts per lamp (On/Off), parented to GateArm
    for nm, sv in LAMP_S.items():
        xl = px - sv; yt = py + arm_h(sv) / 2; ybt = py - arm_h(sv) / 2; ww = arm_w(sv) / 2; yl = yt + 0.078
        LP = dict(node="GateArm", piv=GP)
        if q <= 2:
            add(bx(xl - 0.040, xl + 0.040, yt, yt + 0.010, pz - ww - 0.006, pz + ww + 0.006), f"al_bracket{nm[-1]}", "blk", **LP)
            add(bx(xl - 0.016, xl + 0.016, yt + 0.010, yl - 0.040, pz - 0.020, pz + 0.020), f"al_bracket{nm[-1]}", "blk", **LP)
        if q <= 1:
            for sz in (-1, 1):
                add(bx(xl - 0.012, xl + 0.012, ybt - 0.006, yt, pz + sz * ww - (0.004 if sz < 0 else 0), pz + sz * ww + (0.004 if sz > 0 else 0)),
                    f"al_strap{nm[-1]}", "galv", **LP)
            add(bx(xl - 0.012, xl + 0.012, ybt - 0.006, ybt, pz - ww - 0.004, pz + ww + 0.004), f"al_strap{nm[-1]}", "galv", **LP)
        hs = s(18, 12, 8, 6)
        add(lz([(0, -0.046), (0.048, -0.046), (0.052, -0.040), (0.052, 0.040), (0.048, 0.046), (0, 0.046)] if q <= 1 else
               [(0, -0.046), (0.052, -0.046), (0.052, 0.046), (0, 0.046)], hs, x=xl, y=yl, sharp=40).xf(T(0, 0, pz)), f"al_body{nm[-1]}", "blk", **LP)
        if q <= 2:
            for sz in (-1, 1):
                v = _visor(0.0475, 0.0490, 0.046, 0.055, 0.018, s(18, 12, 8), cut_deg=150)
                add(v.xf(chain(T(xl, yl, pz), Ry(D(0 if sz > 0 else 180)))), f"al_visor{nm[-1]}", "hood", **LP)
        lm = lens_mesh(q, 0.040, 0.0465, 0.010)
        for st_, dz in (("Off", 0.0), ("On", 0.0006)):
            ms_ = [lm.xf(chain(T(xl, yl, pz), Ry(D(a)), T(0, 0, dz))) for a in (0, 180)]
            L.append(It(merge(ms_), "al_lens", node=f"{nm}_{st_}", mat=f"{LAMP_MAT['R']}_{st_}", piv=(xl, yl, pz)))
    # lamp cable along the arm top, clipped, dropping into each lamp bracket
    if q == 0:
        pts = []
        for sv in np.linspace(0.30, LAMP_S["ArmLamp_Tip"] - 0.03, 30):
            pts.append((px - sv, py + arm_h(sv) / 2 + 0.006, pz + 0.024))
        add(tube(np.array(pts), 0.0055, 6, "M"), "ga_cable", "cable", dens=0.3, **G)
    return L

def gate_items(q):
    return mast_items(q) + gate_own(q)

def gate(q):
    ms = assemble(gate_items(q))
    hl = mast_hulls()
    x, y0, y1, z0, z1 = MECH["x"], MECH["y0"], MECH["y1"], MECH["z0"], MECH["z1"]
    hl.append(hull_pts([(xx, yy, zz) for xx in (-x - 0.01, x + 0.02) for yy in (y0, y1 + 0.07) for zz in (MAST_R - 0.004, z1 + 0.03)]))
    px, py, pz = GP
    arm_hulls = []
    cuts = [-0.12, 2.2, 4.4, 6.6, ARM_S1 + 0.01]
    for a, b in zip(cuts[:-1], cuts[1:]):
        top = max(arm_h(max(a, ARM_S0)) / 2, arm_h(b) / 2) + (0.14 if any(a <= sv <= b for sv in LAMP_S.values()) else 0.01)
        hw = (max(arm_w(max(a, ARM_S0)), arm_w(b)) / 2 + 0.015) if not any(a <= sv <= b for sv in LAMP_S.values()) else 0.105
        hb = max(arm_h(max(a, ARM_S0)), arm_h(b)) / 2 + 0.01
        arm_hulls.append(hull_pts([(px - sv, py + yy, pz + zz) for sv in (a, b) for yy in (-hb, top) for zz in (-hw, hw)]))
    arm_hulls.append(hull_pts([(px + xx, py + yy, zz) for xx in (-0.03, 0.86) for yy in (-0.10, 0.10) for zz in (pz - 0.07, pz - 0.044 + 6 * 0.034 + 0.03)]))
    for h in arm_hulls:
        h.node = "GateArm"; h.pivot = GP
    return ms, hl + arm_hulls


# =================================================================== signs sheet layout (px in the 2048 x 1024 T_Sig_Signs set)
SIGN_RECTS = {
    "railroad":  (0, 0, 1952, 366),           # 1219 x 229 mm board face, 1.6 px/mm
    "crossing":  (0, 372, 1952, 738),
    "tracks":    (0, 744, 412, 1018),         # 686 x 457 mm, 0.6 px/mm
    "pushplate": (420, 744, 580, 920),        # 80 x 88 mm, 2 px/mm
    "cabplate":  (590, 744, 790, 844),        # 100 x 50 mm
    "timing":    (800, 744, 1160, 984),       # 180 x 120 mm card, 2 px/mm
}

def sign_uv(uv01, name):
    """Map 0..1 face UVs (u right, v down) into the sign's rectangle of the signs sheet (1 px inset)."""
    x0, y0, x1, y1 = SIGN_RECTS[name]; W, H = SIGNS
    uv = np.asarray(uv01, float)
    return np.c_[(x0 + 1 + uv[:, 0] * (x1 - x0 - 2)) / W, (y0 + 1 + uv[:, 1] * (y1 - y0 - 2)) / H]


# =================================================================== registration
def atlas_items():
    """Every atlas part once (LOD0), for the layout and the bake."""
    hp, _ = head_parts(0)
    groups = [hp, ped_parts(0), pushbutton_parts(0), pedestal_own(0)[0], span_own(0), cabinet_items(0), flasher_unit(0),
              [it for it in mast_items(0) if not it.part.startswith(("fl_", "rr_lens"))], gate_own(0)]
    seen, out = set(), []
    for g in groups:
        for it in g:
            if it.mat is not None: continue
            key = (it.part, id(it.m))
            if it.part == "_skip" or (it.part.startswith("f_") and it.part in seen): continue     # canonical fastener: one copy
            if key in seen: continue
            seen.add(key); seen.add(it.part); out.append(it)
    return out

def _lamp_lights(prefix_pos, col, lumens=160, rng=18.0, outer=32):
    return [dict(type="spot", name=n, node=nd, pos=p, dir=d, color=col, lumens=lumens, range_m=rng, inner_deg=12, outer_deg=outer)
            for n, nd, p, d in prefix_pos]

def _ped_lights():
    L = []
    hy = {"G": SH / 2, "Y": SH / 2 + SP, "R": SH / 2 + 2 * SP}
    for face, zs in (("F", 1), ("B", -1)):
        for c, yc in hy.items():
            p = (0.0, HEAD_Y0 + yc, zs * (HEAD_Z + 0.06))
            L += _lamp_lights([(f"Light_Lamp_{c}_{face}", f"Lamp_{c}_{face}_On", p, (0, -0.12, zs))], LAMP[c][1])
    dh = (PB_H - 0.010) / 2
    for j, (msg, c) in enumerate((("Walk", "W"), ("DontWalk", "O"))):
        yc = PED_Y0 + 0.0025 + dh / 2 + j * (dh + 0.005)
        L += _lamp_lights([(f"Light_{msg}", f"{msg}_On", (PB_Z0 + PB_D + 0.05, yc, 0.0), (1, -0.1, 0))], LAMP[c][1], 60, 10.0, 45)
    return L

def _span_lights():
    top = SH / 2 + 2 * SP + SH / 2; y0 = SPAN_HEAD_TOP - top
    return sum((_lamp_lights([(f"Light_Lamp_{c}", f"Lamp_{c}_On", (0.0, y0 + SH / 2 + i * SP, -HUBZ + 0.06), (0, -0.15, 1))], LAMP[c][1])
                for i, c in enumerate(HEAD_COL)), [])

def _flash_lights():
    L = []
    for (side, face), M in UNIT_M.items():
        p = (M @ np.array((0, 0, 0.21, 1.0)))[:3]; d = (M[:3, :3] @ np.array((0, -0.06, 1.0)))
        L += _lamp_lights([(f"Light_Flash_{side}_{face}", f"Flash_{side}_On", tuple(float(v) for v in p), tuple(float(v) for v in d))],
                          LAMP["R"][1], 220, 30.0, 26)
    return L

def _arm_lights():
    L = []
    for nm, sv in LAMP_S.items():
        p = (GP[0] - sv, GP[1] + arm_h(sv) / 2 + 0.078, GP[2])
        L.append(dict(type="point", name=f"Light_{nm}", node=f"{nm}_On", pos=p, color=LAMP["R"][1], lumens=40, range_m=6.0))
    return L

LIGHTS = {"TrafficSignal_Pedestal": _ped_lights(), "TrafficSignal_Head3_Span": _span_lights(),
          "RRCrossing_FlasherMast": _flash_lights(), "RRCrossing_Gate": _flash_lights() + _arm_lights()}

PARENTS = {"TrafficController_Cabinet": {"PolicePanel": "Door"},
           "RRCrossing_Gate": {f"{nm}_{st}": "GateArm" for nm in LAMP_S for st in ("On", "Off")}}

def _yup(name, pos, parent=None, fwd=None):
    d = dict(name=name, pos=tuple(float(v) for v in pos))
    if fwd is not None: d["euler_deg"] = fwd
    if parent: d["parent"] = parent
    return d

SOCKETS = {
    "TrafficSignal_Pedestal": [_yup("PushButton", (-(0.118 + 0.019), PB_Y - 0.050, 0.0), fwd=(0, -90, 0)),
                               _yup("PedSignal", (PB_Z0 + PB_D + 0.03, PED_Y0 + PB_H / 2, 0.0), fwd=(0, 90, 0)),
                               _yup("Head_F", (0.0, HEAD_Y0 + 0.46, HEAD_Z + 0.03)), _yup("Head_B", (0.0, HEAD_Y0 + 0.46, -HEAD_Z - 0.03), fwd=(0, 180, 0)),
                               _yup("BaseDoor", (0.0, 0.235, 0.152))],
    "TrafficSignal_Head3_Span": [_yup("SpanWire", (0.0, 0.0, 0.0)), _yup("Head", (0.0, SPAN_HEAD_TOP - 0.46, -HUBZ + 0.03))],
    "TrafficController_Cabinet": [_yup("Pad", (0.0, 0.0, 0.0)), _yup("DoorHandle", (CW / 2 - 0.050, CY0 + 0.330, CZ1 + 0.03), parent="Door"),
                                  _yup("PolicePanel", ((PP["x0"] + PP["x1"]) / 2, (PP["y0"] + PP["y1"]) / 2, CZ1 + 0.02)),
                                  _yup("Timer", (-0.080, CY0 + 0.500, CZ0 + 0.14))],
    "RRCrossing_FlasherMast": [_yup("Bell", (0.0, BELL_Y + 0.17, 0.0)), _yup("JunctionBox", (0.0, (JB_Y0 + JB_Y1) / 2, -0.20), fwd=(0, 180, 0)),
                               _yup("Lights", (0.0, XARM_Y, 0.0))],
    "RRCrossing_Gate": [_yup("Bell", (0.0, BELL_Y + 0.17, 0.0)), _yup("Mechanism", (MECH["x"] + 0.012, 1.000, (MECH["z0"] + MECH["z1"]) / 2), fwd=(0, 90, 0)),
                        _yup("ArmTip", (GP[0] - ARM_S1, GP[1], GP[2]), parent="GateArm", fwd=(0, -90, 0)),
                        _yup("JunctionBox", (0.0, (JB_Y0 + JB_Y1) / 2, -0.20), fwd=(0, 180, 0)), _yup("Lights", (0.0, XARM_Y, 0.0))],
}

AO = {"TrafficSignal_Head3_Span": dict(floor=False, ceiling=False, wall=False, refine=0.0),
      "TrafficController_Cabinet": dict(floor=True, ceiling=False, wall=False, refine=0.1),
      "TrafficSignal_Pedestal": dict(floor=True, ceiling=False, wall=False, refine=0.1),
      "RRCrossing_FlasherMast": dict(floor=True, ceiling=False, wall=False, refine=0.1),
      "RRCrossing_Gate": dict(floor=True, ceiling=False, wall=False, refine=0.1)}

_LAMPS = ("Lamp nodes come in pairs: <name>_Off (dark glass) and <name>_On (emissive, 0.6 mm proud of the Off insert); show exactly one "
          "of each pair (hide the other). ")

def _desc():
    return {
    "TrafficSignal_Pedestal":
        "1960 corner pedestal traffic signal. Concrete footing pad 0.70 m square flush with the sidewalk (top +3 mm), dark-green cast-iron "
        "transformer base 0.43 m square x 0.47 m (drafted body, chamfered corners, bolted access door on the +Z face, four 1 in anchor rods "
        "with plate washers and heavy hex nuts, socket collar with set screws), 4.5 in (114 mm) steel pole to 3.30 m, federal-yellow cast "
        "post-top slipfitter carrying two back-to-back 3-section 8 in cast-aluminium heads (doors hinged left with bronze wing-nut latches, "
        "tunnel visors cut away underneath, flat black inside), cluster pipe and top bracket; 4.36 m overall. Pedestrian signal (WALK lunar "
        "white below, DONT WALK orange above, incandescent lettered glass, three-sided hoods) on clamshell pole clamps at 2.25-2.83 m facing +X; "
        "push-button box with instruction plate at 1.07 m facing -X. Paint: heads, ped signal, push button and slipfitter federal yellow; pole "
        "and base dark highway green. " + _LAMPS +
        "Vehicle lamps: Lamp_R_F / Lamp_Y_F / Lamp_G_F (front head, faces +Z) and Lamp_R_B / Lamp_Y_B / Lamp_G_B (back head, faces -Z), "
        "pivot at each lens centre; pedestrian: Walk_On/Off, DontWalk_On/Off. Lights (spots, parented to the _On nodes): Light_Lamp_<c>_<F|B>, "
        "Light_Walk, Light_DontWalk; enable the one whose _On node is shown. Sockets: PushButton (+Z out of the button), PedSignal, Head_F, "
        "Head_B, BaseDoor. Colliders: footing, base, pole, head cluster, ped signal, push button.",
    "TrafficSignal_Head3_Span":
        "Span-wire mounted 3-section 8 in traffic signal head (same castings as the pedestal heads, federal yellow, no backplate). Hanger "
        "from the top: galvanized span-wire clamp with keeper plate and two bolts on a 3/8 in messenger running along X through the origin, "
        "clevis and threaded rod with jam nuts, cast balance adjuster plate (row of holes to trim the hang), cast disconnect hanger box with "
        "a bolted side cover and cable entrance, 1.5 in nipple and locknut into the head's top hub; signal cable drip loop from the clamp's "
        "cable saddle into the box. Origin on the span wire at the clamp = SOCKET_SpanWire (identity: wire along X, head faces +Z, hangs -Y); "
        "head bottom at y = -1.37. " + _LAMPS + "Nodes Lamp_R / Lamp_Y / Lamp_G with _On/_Off; lights Light_Lamp_R/Y/G (spots along +Z, "
        "parented to the _On nodes). Sockets SpanWire, Head.",
    "TrafficController_Cabinet":
        "Pad-mounted 1960 fixed-time controller cabinet, formed 12 ga sheet steel in dark highway green: 0.42 x 0.70 x 0.30 m body, roof "
        "with overhang and drip lip, stamped louvres low and high on both sides, pan door on a continuous hinge (left), cam handle, padlock "
        "hasp with brass padlock, police sub-door (AUTO/FLASH and SIGNALS toggles, manual cord jack inside), maker's plate. Stands on a "
        "0.60 x 0.49 m cast concrete plinth 0.30 m above grade (0.15 m below), base flange with corner gussets on four 1 in anchor bolts; "
        "field conduits come up through the plinth into the bottom hub; bare copper bond wire down the back corner. Origin = centre of the "
        "footprint at grade, door faces +Z, cabinet bottom at 0.306 m. "
        "Inside (gloss white): electromechanical dial timer with interval keys and "
        "synchronous motor, 12-cam stack with leaf contacts and stepping solenoid, three plug-in relays, flasher unit, safety switch, two "
        "barrier terminal strips, laced wiring, timing chart card on the door. Nodes: Door (pivot on the hinge axis; open = negative rotation "
        "about +Y, up to -110 deg), PolicePanel (child of Door, hinge at its left edge; open = negative about +Y, up to -100 deg), Padlock "
        "(hide or drop it before opening the door). Sockets Pad, DoorHandle (on Door), PolicePanel, Timer. Colliders: body, plinth, door "
        "(rides the Door node).",
    "RRCrossing_FlasherMast":
        "Railroad grade-crossing flashing-light signal, about 1960. Concrete foundation 0.66 m square, 0.15 m above grade; cast-iron mast "
        "base with gussets and four anchor rods; 5 in (127 mm) mast in aluminium paint to 4.75 m. Crossarm at 2.45 m (cast cross fitting, "
        "two pipe arms, end tees) with two pairs of back-to-back 12 in red roundel lights 0.76 m apart: cast housings, hinged doors with wing "
        "nuts, 0.30 m deep hoods cut away underneath, 20 in black background discs with white border rings. 27 x 18 in 2 TRACKS sign at "
        "3.05 m, crossbuck of two 48 x 9 in white boards (RAILROAD / CROSSING) bolted to a cast bracket at 4.0 m, electric crossing bell (cast "
        "housing, 12 in gong) on the mast top, junction box with conduit into the foundation on the mast back (-Z). " + _LAMPS +
        "Nodes Flash_L_On/Off (both lamps at the -X end, front and back) and Flash_R_On/Off (+X end): alternate L and R about 45 times a "
        "minute. Lights: red spots Light_Flash_<L|R>_<F|B> parented to Flash_L_On / Flash_R_On. Sockets Bell (sound), JunctionBox, Lights.",
    "RRCrossing_Gate":
        "Automatic crossing gate on the flasher mast (same mast, lights, signs and bell as RRCrossing_FlasherMast). Cast gate mechanism "
        "housing (0.40 x 0.66 x 0.34 m, aluminium paint) U-bolted to the mast front with a hand-crank access cover on the +X side; 64 mm "
        "shaft along Z. Node GateArm, pivot (0, 1.15, 0.60) on the shaft axis, authored LOWERED (horizontal, pointing -X across the road). "
        "Raise = rotate about +Z by a NEGATIVE angle (-85 to -90 deg; the tip swings up, the counterweights down). GateArm carries the hub, "
        "the forked arm bracket with four through-bolts, a flat counterweight arm with six cast-iron weights on two tie rods, the 8.7 m "
        "tapered wood arm (152 x 102 mm at the butt, 76 x 64 mm at the tip) painted in black-and-white 16 in diagonal stripes, a lamp cable "
        "and three two-faced red arm lamps: ArmLamp_1 (3.7 m) and ArmLamp_2 (6.2 m) flash with Flash_L and Flash_R respectively, "
        "ArmLamp_Tip (8.6 m) burns steady. " + _LAMPS + "ArmLamp_*_On/Off are children of GateArm (PARENTS); point lights "
        "Light_ArmLamp_* ride them. Colliders: static mast set + mechanism; five GateArm hulls (four along the arm, one counterweight) are "
        "written under a GateArm node at the pivot, so they follow the arm. Sockets Bell, Mechanism (crank cover), ArmTip (on GateArm), "
        "JunctionBox, Lights.",
    }

DESC = _desc()
REG = {
    "TrafficSignal_Pedestal": (pedestal, "Street", 4, "ground: street corner (y = 0 at sidewalk grade), +Z faces the main traffic", DESC["TrafficSignal_Pedestal"]),
    "TrafficSignal_Head3_Span": (span, "Street", 4, "hang from a span wire (SOCKET_SpanWire on the wire, wire along X)", DESC["TrafficSignal_Head3_Span"]),
    "TrafficController_Cabinet": (cabinet, "Street", 4, "on its concrete plinth at grade (origin = footprint centre), door +Z", DESC["TrafficController_Cabinet"]),
    "RRCrossing_FlasherMast": (flasher_mast, "Railroad", 4, "ground beside the road at a grade crossing, +Z faces approaching traffic", DESC["RRCrossing_FlasherMast"]),
    "RRCrossing_Gate": (gate, "Railroad", 4, "ground at the road edge, arm reaching across the lane toward -X, +Z faces approaching traffic", DESC["RRCrossing_Gate"]),
}


# =================================================================== texture baking (noise / raster helpers shared with ext/ordnance.py's approach)
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_N = "narrow"                     # FONT squeezed to 80 % width (condensed gothic)

def C(*rgb): return np.array(rgb, float) / 255.0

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


# =================================================================== texture baking
FONT_NB = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"     # squeezed in _draw_text_box (condensed gothic)
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
RUST = {}          # host part -> list of (x, y, z, strength) in the part's own frame (fastener heads that bleed rust)

def rust(parts, pts, s=1.0):
    for p in parts:
        lst = RUST.setdefault(p, [])
        for q_ in pts:
            e = (round(float(q_[0]), 5), round(float(q_[1]), 5), round(float(q_[2]), 5), s)
            if e not in lst: lst.append(e)

WORLD = ("footing", "base", "pole", "sf_", "cl_", "rr_", "xb_", "bl_", "jb_", "gm_", "ga_", "cb_")
#           fresh paint          chalked / sun-faded    primer               bare metal under it
PAINT = {"yel":  (C(204, 150, 26), C(214, 192, 142), C(150, 150, 118), C(150, 150, 144)),   # federal yellow / zinc chromate / cast aluminium
         "grn":  (C(38, 60, 44),   C(84, 98, 84),    C(122, 56, 38),   C(84, 50, 32)),      # highway green / red oxide / rusting steel
         "alum": (C(156, 158, 156), C(150, 150, 146), C(122, 56, 38),  C(84, 50, 32)),      # aluminium paint on steel
         "blk":  (C(30, 30, 29),   C(66, 66, 64),    C(122, 56, 38),   C(72, 46, 32)),
         "hood": (C(30, 30, 29),   C(66, 66, 64),    C(122, 56, 38),   C(72, 46, 32)),
         "disc": (C(24, 24, 24),   C(58, 58, 57),    C(122, 56, 38),   C(72, 46, 32)),
         "wood_w": (C(216, 213, 202), C(222, 220, 210), C(176, 170, 150), C(124, 112, 92)),  # white paint / undercoat / weathered wood
         "int":  (C(206, 205, 196), C(206, 205, 196), C(150, 150, 140), C(110, 106, 100)),
         "iron": (C(34, 33, 31),   C(62, 60, 56),    C(96, 52, 32),    C(70, 44, 30))}
GALV = C(136, 138, 134); BRONZE = C(96, 74, 44); CHROME = C(176, 176, 174); BRASS = C(160, 124, 62); RUSTC = C(98, 52, 28)
CONC = C(150, 147, 138); DIRT = C(66, 58, 46); WIRE = {"trunk": C(34, 32, 30), "b0": C(120, 36, 30), "b1": C(30, 30, 30), "b2": C(196, 190, 170),
                                                       "b3": C(48, 84, 52), "b4": C(170, 120, 40), "b5": C(52, 70, 110), "up": C(34, 32, 30), "in": C(26, 26, 26)}

def _touch(part, x, y, z, nx, ny, nz):
    """Extra chip probability where hands, tools, ladders and keys touch each part (its own frame)."""
    t = np.zeros(len(x))
    pp = part
    if pp.endswith("_door") and pp.startswith("hd"):
        t = 0.30 * sstep(0.10, 0.15, x) + 0.12 * sstep(0.13, 0.15, np.abs(y))      # latch side, top and bottom edges
    elif pp.endswith("_visor"): t = 0.20 * sstep(0.20, 0.26, z)                     # visor lip
    elif pp in ("base_door",): t = np.full(len(x), 0.35)
    elif pp == "base": t = 0.55 * sstep(0.16, 0.0, y) + 0.25        # kicked, mowed and plowed at the bottom
    elif pp in ("pb_bezel", "pb_box"): t = np.full(len(x), 0.25)
    elif pp == "ped_door": t = 0.25 * sstep(0.12, 0.19, x)
    elif pp in ("cb_door",): t = 0.40 * sstep(0.12, 0.21, x) * sstep(0.35, 0.10, np.abs(y - (CY0 + 0.36)))
    elif pp in ("gm_crank", "jb_cover", "bl_cover"): t = np.full(len(x), 0.35)
    elif pp in ("gm_cover",): t = 0.15 * np.ones(len(x))
    elif pp in ("ga_plate", "ga_hub", "ga_weight", "ga_cwarm"): t = np.full(len(x), 0.30)
    elif pp in ("rr_mast_lo",): t = 0.25 * sstep(0.9, 0.4, y)
    elif pp in ("pole",): t = 0.22 * sstep(1.3, 0.5, y)
    elif pp.startswith("xb_board"): t = np.full(len(x), 0.20)
    return t

def _streaks(P, Ps, w=0.005, L=0.10, nfn=None):
    """Rust run-off below fastener points (same frame): narrow at the head, widening and fading downward."""
    acc = np.zeros(len(P))
    for (sx, sy, sz, s) in Ps:
        d = P - (sx, sy, sz); dy = -d[:, 1]
        lat = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2)
        below = sstep(-0.004, 0.004, dy)
        ww = w * (1 + 2.5 * np.clip(dy, 0, None) / L)
        streak = np.exp(-(lat / ww) ** 2) * np.exp(-np.clip(dy, 0, None) / L) * below
        halo = np.exp(-(np.linalg.norm(d, axis=1) / (w * 1.8)) ** 2)
        acc = np.maximum(acc, s * np.maximum(streak, 0.8 * halo))
    return acc

def _sharp_keys(m, ang=32.0):
    """Set of welded-position edge keys that are sharp (dihedral > ang deg) or open (one face)."""
    Pk = np.round(m.P / 2e-5).astype(np.int64)
    _, vid = np.unique(Pk, axis=0, return_inverse=True); vid = vid.reshape(-1)
    rp = np.zeros(vid.max() + 1, np.int64); rp[vid[::-1]] = np.arange(len(vid))[::-1]
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    E = {}
    for f, tri in enumerate(m.I):
        for a_, b_ in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            k = (min(vid[a_], vid[b_]), max(vid[a_], vid[b_]))
            E.setdefault(k, []).append(f)
    cs = math.cos(D(ang)); sharp = set()
    for k, fs in E.items():
        if len(fs) == 1 or min(float(fn[fs[0]] @ fn[g]) for g in fs[1:]) < cs:
            sharp.add((tuple(Pk[rp[k[0]]]), tuple(Pk[rp[k[1]]])))
    return sharp

def _raster_e(items, W, H):
    """_raster plus EDG: 3D distance (mm) from each texel to the nearest sharp / open edge of its triangle."""
    FP = np.zeros((H, W, 3), np.float32); FN = np.zeros((H, W, 3), np.float32); EDG = np.full((H, W), 99.0, np.float32)
    PID = np.full((H, W), -1, np.int32); ISL = np.full((H, W), -1, np.int32); Q = np.full((H, W), -9.0, np.float32)
    parts, isl_ids = [], {}
    for it in items:
        sk = _sharp_keys(it.m)
        sk = sk | {(b_, a_) for a_, b_ in sk}
        m = uv_mesh(it, px=True); pid = len(parts); parts.append(it)
        for sm in m.groups:
            iid = isl_ids.setdefault((it.part, sm.isl), len(isl_ids))
            UV, PP, NN = sm.UV, sm.P, sm.N
            Kp = [tuple(v) for v in np.round(PP / 2e-5).astype(np.int64)]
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
                ed = np.full(p.shape[:2], 99.0)
                for ia, ib in ((0, 1), (1, 2), (2, 0)):
                    if (Kp[tri[ia]], Kp[tri[ib]]) in sk:
                        A, B = PP[tri[ia]], PP[tri[ib]]; ab = B - A; L = np.linalg.norm(ab) + 1e-12
                        ed = np.minimum(ed, np.linalg.norm(np.cross(p - A, ab), axis=2) / L * 1000.0)
                FP[y0:y1, x0:x1][win] = p[win]; FN[y0:y1, x0:x1][win] = n[win]; EDG[y0:y1, x0:x1][win] = ed[win]
                PID[y0:y1, x0:x1][win] = pid; ISL[y0:y1, x0:x1][win] = iid; sub[win] = qd[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    return FP, FN, PID, ISL, parts, EDG

def bake_atlas(out):
    W, H = ATLAS
    items = atlas_items()
    FP, FN, PID, ISL, parts, EDG = _raster_e(items, W, H)
    valid = PID >= 0; K = _curv(FP * 1000.0, FN, ISL)
    px_mm = 1000.0 / layout()["d"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    Pm = P * 1000.0; k = K[idx]
    part = np.array([it.part for it in parts])[PID[idx]]; cls = np.array([it.cls for it in parts])[PID[idx]]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    world = np.zeros(n, bool)
    for pre in WORLD: world |= np.char.startswith(part.astype(str), pre)
    low = fbm(Pm, 1 / 150.0, 3, 1); mid = fbm(Pm, 1 / 14.0, 3, 2); brk = fbm(Pm, 1 / 4.0, 4, 4) * 0.5 + 0.5
    fine = fbm(Pm, 1 / 0.8, 2, 3); lowc = fbm(Pm, 1 / 40.0, 3, 17) * 0.5 + 0.5
    ed = EDG[idx].astype(np.float64)
    edge = np.maximum(sstep(6.0, 0.5, ed), sstep(0.004, 0.03, k)); cav = sstep(-0.002, -0.015, k)
    edgew = sstep(3.0 + 14.0 * lowc * brk, 0.0, ed)              # wide, broken-up wear zone along sharp edges
    bc = np.tile(C(128, 128, 128), (n, 1)); rough = np.full(n, 0.7); metal = np.zeros(n); occ = np.ones(n); hgt = 0.003 * fine
    touch = np.zeros(n)
    for pn in np.unique(part):
        s_ = part == pn; touch[s_] = _touch(pn, x[s_], y[s_], z[s_], nx[s_], ny[s_], nz[s_])
    # rust run-off from fasteners (sources registered per host part by the builders)
    rst = np.zeros(n)
    for pn, srcs in RUST.items():
        s_ = part == pn
        if s_.any(): rst[s_] = _streaks(P[s_], srcs) * (0.55 + 0.45 * sstep(0.2, 0.8, fbm(Pm[s_], 1 / 3.0, 3, 23) * 0.5 + 0.5))
    # ground grime: road splash and soil low down on world-frame parts
    gl = world * (sstep(0.45, 0.0, y) * (0.55 + 0.45 * sstep(-0.3, 0.6, low)))
    splash = world * sstep(0.50, 0.80, fbm(Pm, 1 / 2.5, 3, 29) * 0.5 + 0.5 + 0.25 * sstep(0.45, 0.0, y)) * sstep(0.42, 0.02, y)
    under = sstep(-0.3, -0.9, ny) * 0.25
    # ------------------------------------------------ painted classes
    for cl, (fresh, faded, primer, bare) in PAINT.items():
        sel = cls == cl
        if not sel.any(): continue
        fade = np.clip(0.22 + 0.75 * np.clip(ny, 0, 1) ** 0.7 + 0.25 * low, 0, 1) * {"yel": 0.85, "grn": 0.7, "int": 0.0}.get(cl, 0.5)
        col = fresh * (1 - fade[:, None]) + faded * fade[:, None]
        col = col * (1 + 0.045 * mid + 0.02 * fine)[:, None]
        chipv = edgew * (0.10 + 1.0 * lowc) * sstep(0.3, 0.55, brk) + touch * (0.45 + 0.9 * lowc) * sstep(0.35, 0.6, brk) + 0.40 * (brk - 0.5) + 0.06 * mid
        if cl == "int": chipv *= 0.5
        if cl == "wood_w": chipv *= 0.7
        bare_ = sstep(0.86, 0.90, chipv); prim = sstep(0.66, 0.70, chipv) * (1 - bare_); rim = sstep(0.58, 0.64, chipv) * (1 - prim - bare_)
        col = col * (1 - 0.25 * rim[:, None]) + DIRT * 0.25 * rim[:, None]
        col = col * (1 - 0.9 * prim[:, None]) + primer * 0.9 * prim[:, None]
        bm = bare * (0.9 + 0.12 * mid[:, None])
        if cl in ("grn", "alum", "blk", "hood", "disc", "iron"):   # steel: bare spots rust
            rr = sstep(0.3, 0.8, fbm(Pm, 1 / 2.0, 3, 31) * 0.5 + 0.5)
            bm = bm * (1 - rr[:, None] * 0.6) + RUSTC * rr[:, None] * 0.6
        col = col * (1 - bare_[:, None]) + bm * bare_[:, None]
        rain = sstep(0.45, 0.85, fbm(Pm, 1 / 45.0, 2, 77, aniso=(1, 0.12, 1)) * 0.5 + 0.5) * (np.abs(ny) < 0.7) * 0.10
        g = np.clip(0.75 * gl + 0.40 * cav + under + 0.55 * splash + rain, 0, 0.9)
        col = col * (1 - g[:, None]) + DIRT * g[:, None]
        rs = np.clip(rst, 0, 1)
        col = col * (1 - 0.65 * rs[:, None]) + RUSTC * (0.65 * rs)[:, None]
        bc[sel] = col[sel]
        rp = {"yel": 0.52, "grn": 0.50, "alum": 0.46, "blk": 0.50, "hood": 0.55, "disc": 0.55, "wood_w": 0.72, "int": 0.30, "iron": 0.70}[cl]
        rough[sel] = (rp + 0.10 * fade + 0.05 * mid + 0.25 * g + 0.15 * rs - 0.10 * bare_ * (cl == "yel"))[sel]
        mv = (0.55 if cl == "alum" else 0.0) * (1 - fade * 0.5) * (1 - g)
        metal[sel] = np.clip(mv + bare_ * (0.85 if cl == "yel" else 0.45) * (1 - 0.6 * rs), 0, 1)[sel]
        occ[sel] = (1 - 0.35 * cav)[sel]
        hgt[sel] += (0.008 * mid - 0.030 * bare_ - 0.012 * prim + 0.02 * rs * fine)[sel]
    # interior faces of visors and hoods: flat black
    inner = np.zeros(n, bool)
    for pn in np.unique(part):
        if not (("_visor" in pn) or pn == "fl_hood"): continue
        s_ = part == pn; cx_, cy_ = (x[s_].min() + x[s_].max()) / 2, (y[s_].min() + y[s_].max()) / 2
        if pn.startswith("hd") or pn == "fl_hood": cx_, cy_ = 0.0, 0.0
        inner |= s_ & ((nx * (x - cx_) + ny * (y - cy_)) < 0)
    s_ = part == "ped_hood"; inner |= s_ & ((ny < -0.5) | ((np.abs(nx) > 0.5) & (nx * x < 0)))
    bc[inner] = (C(20, 20, 19) * (1 + 0.05 * mid[:, None]))[inner]; rough[inner] = 0.9; metal[inner] = 0
    # ------------------------------------------------ other materials
    sel = cls == "galv"
    if sel.any():
        wr = sstep(0.55, 0.85, fbm(Pm, 1 / 3.0, 3, 41) * 0.5 + 0.5)            # white rust blooms
        rr = sstep(0.62, 0.9, fbm(Pm, 1 / 1.6, 3, 42) * 0.5 + 0.5 + 0.3 * edge)  # red rust at edges
        g = GALV * (1 + 0.08 * low[:, None] + 0.06 * mid[:, None]); g = g * (1 - 0.3 * wr[:, None]) + C(186, 186, 178) * 0.3 * wr[:, None]
        g = g * (1 - 0.7 * rr[:, None]) + RUSTC * 0.7 * rr[:, None]
        gg = np.clip(0.7 * gl + 0.4 * cav + 0.5 * splash, 0, 0.85); g = g * (1 - gg[:, None]) + DIRT * gg[:, None]
        bc[sel] = g[sel]; rough[sel] = (0.55 + 0.1 * mid + 0.2 * rr + 0.1 * wr)[sel]; metal[sel] = (0.75 - 0.5 * rr - 0.3 * wr)[sel]
        occ[sel] = (1 - 0.4 * cav)[sel]
    for cl, col0, r0, m0 in (("bronze", BRONZE, 0.45, 0.9), ("chrome", CHROME, 0.22, 1.0), ("brass", BRASS, 0.38, 1.0), ("steelp", C(150, 146, 128), 0.4, 0.85)):
        sel = cls == cl
        if not sel.any(): continue
        tar = sstep(0.1, 0.9, fbm(Pm, 1 / 6.0, 3, 51) * 0.5 + 0.5) * 0.5 + 0.4 * cav
        g = col0 * (1 + 0.06 * mid[:, None]) * (1 - 0.45 * tar[:, None])
        if cl == "bronze": g = g * (1 - 0.35 * cav[:, None]) + C(70, 96, 78) * 0.35 * cav[:, None]
        g = g * (1 - 0.3 * edge[:, None]) + col0 * 1.25 * 0.3 * edge[:, None]
        bc[sel] = np.clip(g, 0, 1)[sel]; rough[sel] = (r0 + 0.2 * tar)[sel]; metal[sel] = m0; occ[sel] = (1 - 0.4 * cav)[sel]
    sel = cls == "conc"
    if sel.any():
        agg = sstep(0.55, 0.8, fbm(Pm, 1 / 5.0, 2, 61) * 0.5 + 0.5)
        pores = sstep(0.80, 0.95, fbm(Pm, 1 / 2.5, 2, 62) * 0.5 + 0.5)
        g = CONC * 0.86 * (1 + 0.10 * low[:, None] + 0.06 * mid[:, None] + 0.015 * fine[:, None]) * (1 - 0.10 * agg[:, None]) * (1 - 0.25 * pores[:, None])
        stain = sstep(0.2, -0.05, y) * 0.3 + 0.4 * sstep(-0.2, 0.6, low) * sstep(0.12, 0.0, y)
        g = g * (1 - stain[:, None]) + DIRT * stain[:, None]
        rs = np.clip(rst, 0, 1); g = g * (1 - 0.6 * rs[:, None]) + RUSTC * 0.6 * rs[:, None]
        g = g * (1 - 0.15 * edge[:, None]) + C(160, 156, 146) * 0.15 * edge[:, None]
        bc[sel] = g[sel]; rough[sel] = 0.92; metal[sel] = 0; hgt[sel] += (-0.15 * pores + 0.03 * fine + 0.04 * agg)[sel]
    for cl, col0, r0 in (("cable", C(26, 26, 25), 0.75), ("motor", C(24, 24, 23), 0.5), ("bake", C(34, 24, 18), 0.35), ("fiber", C(104, 56, 34), 0.6),
                         ("timer", C(104, 108, 104), 0.5), ("relay", C(112, 114, 110), 0.45), ("dial", C(178, 178, 172), 0.35), ("gong", C(118, 92, 54), 0.45)):
        sel = cls == cl
        if not sel.any(): continue
        g = col0 * (1 + 0.06 * mid[:, None] + 0.03 * fine[:, None])
        if cl == "timer":   # hammertone grey
            g *= (1 + 0.10 * fbm(Pm, 1 / 1.5, 2, 71)[:, None])
        if cl == "gong":    # weathered bronze bell metal: dark streaks down from the top, green in the recesses
            sk = sstep(0.3, 0.8, fbm(Pm, 1 / 6.0, 3, 72, aniso=(1, 0.08, 1)) * 0.5 + 0.5)
            g = g * (1 - 0.35 * sk[:, None]) + C(64, 84, 70) * 0.25 * (cav + 0.3 * (ny < -0.2))[:, None]
            metal[sel] = 0.85
        if cl == "cable":
            dust = np.clip(0.2 + 0.5 * np.clip(ny, 0, 1) + 0.2 * low, 0, 1) * 0.35
            g = g * (1 - dust[:, None]) + C(110, 104, 92) * dust[:, None]
        bc[sel] = g[sel]; rough[sel] = r0 + 0.05 * mid[sel]; occ[sel] = (1 - 0.4 * cav)[sel]
        if cl in ("dial",): metal[sel] = 0.8
        if cl in ("relay",): metal[sel] = 0.7
    sel = cls == "wire"
    if sel.any():
        for key, col0 in WIRE.items():
            s_ = sel & (part == f"cb_wire_{key}")
            bc[s_] = (col0 * (1 + 0.06 * mid[:, None]))[s_]
        # cloth braid texture + waxed lacing cord every 30 mm on the trunk
        hgt[sel] += (0.02 * np.sin(Pm[sel, 0] * 2.1 + Pm[sel, 1] * 2.1))
        lace = (part == "cb_wire_trunk") & (np.abs(((Pm[:, 1] + Pm[:, 0]) / 30.0) % 1.0 - 0.5) < 0.06)
        bc[lace] = C(170, 156, 120); hgt[lace] += 0.15
        rough[sel] = 0.8; metal[sel] = 0
    bake_details(P, N, Pm, part, cls, bc, rough, metal, occ, hgt, edge, cav, low, mid, brk, fine)
    # write
    from textures import save
    def img(vals, ch):
        a = np.zeros((H, W, ch), np.float32); a[idx] = vals.reshape(n, ch); return a
    BC = _dilate(img(np.clip(bc, 0, 1), 3), valid)
    ORM = _dilate(img(np.c_[np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], 3), valid)
    NM = _dilate(_nmap_from_height(img(hgt, 1)[..., 0], valid, ISL, px_mm), valid)
    return [save(out, "T_Sig_BC.jpg", BC, q=88), save(out, "T_Sig_N.jpg", NM, q=86), save(out, "T_Sig_ORM.jpg", ORM, q=84)]

def bake_details(P, N, Pm, part, cls, bc, rough, metal, occ, hgt, edge, cav, low, mid, brk, fine):
    """Cast lettering, parting lines, seams, dial graduations, disc rings, louvre shadows."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    def raised(sel, m, h=0.25, wear=0.35):
        m = m * sel
        hgt[:] += h * m; bc[:] = bc * (1 + 0.06 * m[:, None])
        w = m * sstep(0.45, 0.85, brk) * wear
        bc[:] = bc * (1 - w[:, None]) + C(150, 150, 140) * w[:, None]
    def ridge(sel, d, w=0.0009, h=0.18):
        r = sstep(w, 0.0, np.abs(d)) * sel; hgt[:] += h * r; return r
    def groove(sel, d, w=0.0007, depth=0.15, dark=0.4):
        g = sstep(w, 0.0, np.abs(d)) * sel; hgt[:] -= depth * g; bc[:] *= (1 - dark * g)[:, None]; occ[:] -= 0.3 * g; return g
    def text(sel, lines, c, au, av, h, nax, font=FONT_N):
        return text_mask(P, N, lines, c, au, av, h, nax, 0.6, font=font) * sel
    st = part.astype(str)
    # --- signal sections: parting line round the body at mid depth, door gap, cast maker name on the top section's back
    body = np.char.endswith(st, "_body") & np.char.startswith(st, "hd")
    ridge(body & (np.abs(nz) < 0.5), z + 0.100, 0.0009, 0.22)
    groove(np.char.endswith(st, "_door") & np.char.startswith(st, "hd"), z - 0.0005, 0.0006, 0.2, 0.5)
    # door gasket: the body flange's front face reads as a black rubber ring between body and door
    gk = body & (nz > 0.8) & (z > -0.004)
    bc[gk] = (C(24, 24, 23) * (1 + 0.08 * mid[:, None]))[gk]; rough[gk] = 0.85; metal[gk] = 0
    # grime and rust-tinted run-off streaking down the door face below each visor
    dr_ = np.char.startswith(st, "hd") & np.char.endswith(st, "_door") & (nz > 0.5) & (y < -0.095)
    stk = sstep(0.30, 0.75, fbm(Pm, 1 / 7.0, 3, 91, aniso=(1, 0.06, 1)) * 0.5 + 0.5) * sstep(0.135, 0.09, np.abs(x)) * sstep(-0.150, -0.11, y)
    stk = np.where(dr_, stk, 0) * 0.55
    bc[:] = bc * (1 - stk[:, None]) + C(78, 62, 40) * stk[:, None]; rough[:] += 0.15 * stk
    raised(part == "hd2_body", text(np.ones(len(x)), [SIG_MAKER], (0, 0.030, -SD), (-1, 0, 0), (0, -1, 0), 0.016, (0, 0, -1)), 0.35)
    raised(part == "hd1_body", text(np.ones(len(x)), ["PAT. 2,604,117"], (0, 0.0, -SD), (-1, 0, 0), (0, -1, 0), 0.011, (0, 0, -1)), 0.3)
    raised(part == "hd0_body", text(np.ones(len(x)), ["8 IN"], (0, -0.04, -SD), (-1, 0, 0), (0, -1, 0), 0.016, (0, 0, -1)), 0.3)
    # --- transformer base: parting lines down the chamfered corners, cast name on the sides, door gap
    s_ = part == "base"
    diag = (np.abs(np.abs(nx) - np.abs(nz)) < 0.3) & (np.abs(ny) < 0.6)
    ridge(s_ & diag, np.abs(x) - np.abs(z), 0.0012, 0.3)
    for sx in (-1, 1):
        raised(s_, text(np.ones(len(x)), [FOUNDRY], (sx * 0.142, 0.300, 0), (0, 0, sx), (0, -1, 0), 0.022, (sx, 0, 0)), 0.45)
        raised(s_, text(np.ones(len(x)), ["T-17"], (sx * 0.150, 0.170, 0), (0, 0, sx), (0, -1, 0), 0.020, (sx, 0, 0)), 0.45)
    raised(s_, text(np.ones(len(x)), [SIG_MAKER], (0, 0.270, -0.142), (-1, 0, 0), (0, -1, 0), 0.016, (0, 0, -1)), 0.4)
    raised(part == "base_door", text(np.ones(len(x)), ["TRAFFIC"], (0, 0.250, 0.145), (1, 0, 0), (0, -1, 0), 0.020, (0, 0.1, 1)), 0.35)
    # --- pole: ERW seam, stencilled pole number low on the back
    s_ = part == "pole"
    ridge(s_, x - 0.0, 0.0006, 0.05)
    m_ = text(s_, ["P-14"], (0, 1.70, -POLE_R), (-1, 0, 0), (0, -1, 0), 0.040, (0, 0, -1))
    bc[:] = bc * (1 - 0.85 * m_[:, None]) + C(220, 216, 200) * 0.85 * m_[:, None]
    # --- slipfitter parting line, maker
    ridge(part == "sf_arm", y - (POLE_TOP + 0.045 - 0.020 + HEAD_Y0 - 0.016) / 2, 0.0008, 0.2)
    # --- ped signal: housing seam, maker on the back
    raised(part == "ped_body", text(np.ones(len(x)), [SIG_MAKER, "PED. SIGNAL"], (0, PB_H / 2, PB_Z0), (-1, 0, 0), (0, -1, 0), 0.018, (0, 0, -1)), 0.35)
    # --- push button box: ARROW / cast lettering
    raised(part == "pb_box", text(np.ones(len(x)), ["PUSH"], (0, -0.085, 0.118), (1, 0, 0), (0, -1, 0), 0.010, (0, 0, 1)), 0.3)
    # --- railroad background discs: white border ring on the face, black field
    s_ = part == "fl_disc"
    r_ = np.hypot(x, y); face = s_ & (nz > 0.9) & (z > -0.002)
    ring = face * sstep(0.2135, 0.2155, r_) * sstep(0.2525, 0.2505, r_)
    wc = C(214, 212, 202) * (1 + 0.04 * mid[:, None]); fade = np.clip(0.3 + 0.4 * np.clip(y / 0.25, -1, 1), 0, 1) * 0.0
    ringw = ring * (1 - sstep(0.85, 1.0, edge * 0.6 + 0.5 * brk))
    bc[:] = bc * (1 - ringw[:, None]) + wc * ringw[:, None]; rough[:] = np.where(ringw > 0.5, 0.6, rough)
    # --- bell housing / gate mechanism / junction box cast names
    raised(part == "bl_cover", text(np.ones(len(x)), ["GRAYMOOR"], (0, BELL_Y + 0.077, 0.070), (1, 0, 0), (0, -1, 0), 0.012, (0, 0, 1)), 0.35)
    raised(part == "gm_body", text(np.ones(len(x)), ["GRAYMOOR SIGNAL", "MODEL G-10"], (0, 0.960, MECH["z1"]), (1, 0, 0), (0, -1, 0), 0.022, (0, 0, 1)), 0.4)
    raised(part == "gm_crank", text(np.ones(len(x)), ["CRANK"], (MECH["x"] + 0.012, 0.985, (MECH["z0"] + MECH["z1"]) / 2), (0, 0, -1), (0, -1, 0), 0.010,
                                    (1, 0, 0)), 0.35)
    raised(part == "jb_cover", text(np.ones(len(x)), ["GRAYMOOR"], (0, (JB_Y0 + JB_Y1) / 2, -(MAST_R + 0.016) - 0.105), (-1, 0, 0), (0, -1, 0), 0.016, (0, 0, -1)), 0.35)
    ridge(part == "gm_body", np.abs(x) - np.abs(z - (MECH["z0"] + MECH["z1"]) / 2) * 0 - MECH["x"] + 0.0, 0.0008, 0.0)
    # mast: stencilled crossing number low on the back
    m_ = text(part == "rr_mast_lo", ["X-412"], (0, 1.50, -MAST_R), (-1, 0, 0), (0, -1, 0), 0.034, (0, 0, -1))
    bc[:] = bc * (1 - 0.85 * m_[:, None]) + C(24, 24, 24) * 0.85 * m_[:, None]
    # --- cabinet: louvre openings dark underneath, door seams, embossed TRAFFIC CONTROL on the door
    s_ = part == "cb_louvre"; dk = s_ & (ny < -0.3); bc[dk] *= 0.15; occ[dk] = 0.2
    s_ = part == "cb_side"
    for k_ in list(range(4)) + list(range(2)):
        pass
    m_ = text(part == "cb_door", ["TRAFFIC  CONTROL"], (-0.010, CY0 + 0.200, CZ1 + 0.012 + TK), (1, 0, 0), (0, -1, 0), 0.020, (0, 0, 1))
    raised(part == "cb_door", m_, 0.3)
    # --- timer dial: graduations 0-100 and numerals every 10
    s_ = part == "cb_dial"
    dx, dy = x + 0.080, y - (CY0 + 0.500); r_ = np.hypot(dx, dy); th = np.arctan2(dx, dy) % (2 * np.pi)
    face = s_ & (nz > 0.8)
    tk = (th / (2 * np.pi) * 100.0) % 1.0; tk = np.minimum(tk, 1 - tk)
    minor = face * sstep(0.12, 0.05, tk) * sstep(0.0640, 0.0650, r_) * sstep(0.0740, 0.0730, r_)
    tk10 = (th / (2 * np.pi) * 10.0) % 1.0; tk10 = np.minimum(tk10, 1 - tk10)
    major = face * sstep(0.020, 0.010, tk10) * sstep(0.0560, 0.0570, r_) * sstep(0.0740, 0.0730, r_)
    gr = np.clip(minor + major, 0, 1); bc[:] = bc * (1 - 0.85 * gr[:, None]) + C(20, 20, 20) * 0.85 * gr[:, None]
    cen = face & (r_ < 0.021); bc[cen] *= 0.5
    m_ = text(face, ["VANTREE"], (-0.080, CY0 + 0.470, CZ0 + TK + 0.012 + 0.122), (1, 0, 0), (0, -1, 0), 0.008, (0, 0, 1), FONT)
    bc[:] = bc * (1 - 0.8 * m_[:, None]) + C(30, 30, 30) * 0.8 * m_[:, None]
    # --- relays: label band
    s_ = part == "cb_relay"; band = s_ & (np.abs(nz) < 0.5) & (np.abs(z - (CZ0 + TK + 0.012 + 0.050)) < 0.012)
    bc[band] = C(190, 180, 150); rough[band] = 0.7; metal[band] = 0

# ------------------------------------------------------------------ signs sheet (2D)
def _font(path, px):
    from PIL import ImageFont
    return ImageFont.truetype(path, int(px))

def _draw_text_box(dr, box, text, font_path, h_px, fill=255, track=0.0, squeeze=0.84):
    """Draw `text` centred in box with cap height ~h_px; returns the glyph image pasted (letters keep inside box)."""
    from PIL import Image, ImageDraw
    f = _font(font_path, h_px * 1.38)
    bb = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=f)
    tw = 0; ws = []
    for ch in text:
        b = f.getbbox(ch) if ch != " " else f.getbbox("n"); ws.append((b[2] if ch != " " else b[2]) + track); tw += ws[-1]
    tw -= track
    im = Image.new("L", (int(tw) + 8, int(bb[3] - bb[1]) + 8), 0); d = ImageDraw.Draw(im); xx = 4
    for ch, w_ in zip(text, ws):
        d.text((xx, 4 - bb[1]), ch, fill=fill, font=f); xx += w_
    if squeeze != 1.0: im = im.resize((max(1, int(im.width * squeeze)), im.height), Image.LANCZOS)
    x0, y0, x1, y1 = box
    sc = min(1.0, (x1 - x0) / im.width, (y1 - y0) / im.height)
    if sc < 1.0: im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
    return im, (int((x0 + x1 - im.width) / 2), int((y0 + y1 - im.height) / 2))

def bake_signs(out):
    from PIL import Image, ImageDraw, ImageFilter
    from textures import noise, save
    W, H = SIGNS
    MASK = Image.new("L", (W, H), 0)           # black lettering
    dr = ImageDraw.Draw(MASK)
    # crossbuck boards: 4 + 4 letters with a clear centre where the other board crosses (bolts)
    for name, (a, b) in (("railroad", ("RAIL", "ROAD")), ("crossing", ("CROS", "SING"))):
        x0, y0, x1, y1 = SIGN_RECTS[name]; pxm = (x1 - x0) / XB_L
        cap = 0.127 * pxm                                     # 5 in letters
        half = (x1 - x0) / 2; gap = 0.150 * pxm; mg = 0.030 * pxm
        for txt, bx0, bx1 in ((a, x0 + mg, x0 + half - gap), (b, x0 + half + gap, x1 - mg)):
            im, pos = _draw_text_box(dr, (bx0, y0 + 0.040 * pxm, bx1, y1 - 0.040 * pxm), txt, FONT_NB, cap, track=0.020 * pxm)
            MASK.paste(Image.fromarray(np.maximum(np.asarray(MASK.crop((pos[0], pos[1], pos[0] + im.width, pos[1] + im.height))), np.asarray(im))), pos)
    x0, y0, x1, y1 = SIGN_RECTS["tracks"]; pxm = (x1 - x0) / TRK_W
    im, pos = _draw_text_box(dr, (x0 + 0.05 * pxm, y0 + 0.10 * pxm, x1 - 0.05 * pxm, y1 - 0.10 * pxm), "2 TRACKS", FONT_NB, 0.115 * pxm, track=0.012 * pxm)
    MASK.paste(im, pos)
    x0, y0, x1, y1 = SIGN_RECTS["pushplate"]; pxm = (x1 - x0) / 0.080
    lines = ["PUSH", "BUTTON", "FOR", "WALK", "SIGNAL"]; lh = (y1 - y0 - 0.012 * pxm) / len(lines)
    for i, l in enumerate(lines):
        im, pos = _draw_text_box(dr, (x0 + 0.006 * pxm, y0 + 0.006 * pxm + i * lh, x1 - 0.006 * pxm, y0 + 0.006 * pxm + (i + 1) * lh), l, FONT_NB,
                                 0.0105 * pxm, track=0.0008 * pxm)
        MASK.paste(im, pos)
    x0, y0, x1, y1 = SIGN_RECTS["cabplate"]; pxm = (x1 - x0) / 0.100
    for i, (l, hh) in enumerate((("VANTREE SIGNAL CO.", 0.0075), ("FIXED-TIME CONTROLLER", 0.0052), ("TYPE FT-2   SER. 60-1147", 0.0048), ("115 V   60 CY   5 A", 0.0048))):
        yy = y0 + (0.006 + i * 0.0105) * pxm
        im, pos = _draw_text_box(dr, (x0 + 0.005 * pxm, yy, x1 - 0.005 * pxm, yy + 0.0095 * pxm), l, FONT_NB if i == 0 else FONT_N_PATH, hh * pxm)
        MASK.paste(im, pos)
    M = np.asarray(MASK, np.float32) / 255.0
    MD = np.asarray(MASK.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(4)), np.float32) / 255.0   # lettering halo
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    nz_ = noise(H, W, 1.5, seed=301); nf = noise(H, W, 0.5, seed=302); nl = noise(H, W, 2.8, seed=303)
    bc = np.zeros((H, W, 3)); rough = np.full((H, W), 0.6); metal = np.zeros((H, W)); hgt = 0.02 * nf
    def rect(name):
        x0, y0, x1, y1 = SIGN_RECTS[name]; m = np.zeros((H, W), bool); m[y0:y1, x0:x1] = True; return m, (x0, y0, x1, y1)
    # crossbuck boards: white enamel over primed wood, checking along the grain, edge flaking, rust bleed from the centre bolts
    for name, ang in (("railroad", -45), ("crossing", 45)):
        m, (x0, y0, x1, y1) = rect(name); pxm = (x1 - x0) / XB_L
        u = (xx - x0) / pxm; v = (yy - y0) / pxm                     # metres along / across (v down)
        grain = noise(H, W, 1.0, sx=1, sy=40, seed=310 + ang)[m]
        check = np.clip(np.abs(noise(H, W, 1.2, sx=1, sy=30, seed=320 + ang)) < 0.035, 0, 1)[m].astype(float)
        de = np.minimum(np.minimum(u[m], XB_L - u[m]), np.minimum(v[m], XB_W - v[m]))
        nfl = noise(H, W, 1.3, seed=330 + ang)[m]
        flake = sstep(1.6, 2.0, nfl + 0.8 * nl[m] + 1.6 * sstep(0.025, 0.0, de)) * (1 - MD[m])   # flaking: rare, board edges, never on letters
        wc = C(214, 211, 199) * (1 + 0.03 * nz_[m, None] + 0.02 * grain[:, None])
        # downhill direction on the board (world -Y) in face coordinates
        du, dv = (math.sin(D(-ang)) * -1, math.cos(D(ang))) if False else ((0.7071, 0.7071) if ang < 0 else (-0.7071, 0.7071))
        along = (u[m] - XB_L / 2) * du + (v[m] - XB_W / 2) * dv; across = -(u[m] - XB_L / 2) * dv + (v[m] - XB_W / 2) * du
        dirt = sstep(-0.4, 0.6, along / (XB_W)) * 0.10 + 0.12 * sstep(0.2, 0.9, nl[m] * 0.5 + 0.5)
        col = wc * (1 - dirt[:, None]) + DIRT * dirt[:, None]
        rs = np.zeros(len(u[m]))
        for (bx_, by_) in ((0, 0.072), (0, -0.072), (0.072, 0), (-0.072, 0)):
            rr_ = np.array([[math.cos(D(-ang)), -math.sin(D(-ang))], [math.sin(D(-ang)), math.cos(D(-ang))]]) @ np.array((bx_, by_))
            bu, bv = XB_L / 2 + rr_[0], XB_W / 2 - rr_[1]
            da = (u[m] - bu) * du + (v[m] - bv) * dv; dc = -(u[m] - bu) * dv + (v[m] - bv) * du
            rs = np.maximum(rs, np.exp(-(dc / (0.004 + 0.02 * np.clip(da, 0, None))) ** 2) * np.exp(-np.clip(da, 0, None) / 0.09) * sstep(-0.01, 0.005, da))
        rs *= (0.6 + 0.4 * nf[m])
        col = col * (1 - 0.55 * rs[:, None]) + RUSTC * 0.55 * rs[:, None]
        let = M[m] * (1 - 0.25 * sstep(0.6, 0.9, nl[m] * 0.5 + 0.5) * sstep(0.2, 0.6, nf[m] * 0.5 + 0.5))   # sun-greyed black, never broken
        col = col * (1 - let[:, None]) + C(22, 22, 22) * (1 + 0.15 * nz_[m, None]) * let[:, None]
        wood = C(126, 114, 94) * (1 + 0.1 * grain[:, None])
        fl = flake * sstep(2.1, 2.5, nfl + 0.8 * nl[m] + 1.6 * sstep(0.025, 0.0, de)) * (1 - MD[m])   # deeper flakes expose grey weathered wood
        col = col * (1 - fl[:, None]) + wood * fl[:, None]
        col *= (1 - 0.25 * check[:, None])
        bc[m] = col; rough[m] = 0.62 - 0.08 * let + 0.2 * fl; hgt[m] = 0.03 * grain - 0.15 * check + 0.06 * let - 0.2 * fl
    # 2 TRACKS: enamelled steel, rust at the bolt holes and the edges
    m, (x0, y0, x1, y1) = rect("tracks"); pxm = (x1 - x0) / TRK_W
    u = (xx - x0) / pxm; v = (yy - y0) / pxm
    de = np.minimum(np.minimum(u[m], TRK_W - u[m]), np.minimum(v[m], TRK_H - v[m]))
    col = C(212, 210, 200) * (1 + 0.03 * nz_[m, None])
    rs = sstep(0.012, 0.0, de) * sstep(0.4, 0.8, nl[m] * 0.5 + 0.5)
    for bu in (TRK_W / 2 - 0.150, TRK_W / 2 + 0.150):
        for bv in (TRK_H / 2 - 0.140, TRK_H / 2 + 0.140):
            dv_ = v[m] - bv; du_ = u[m] - bu
            rs = np.maximum(rs, np.exp(-(du_ / (0.004 + 0.03 * np.clip(dv_, 0, None))) ** 2) * np.exp(-np.clip(dv_, 0, None) / 0.12) * sstep(-0.012, 0.004, dv_))
    rs *= (0.5 + 0.5 * nf[m])
    col = col * (1 - 0.6 * rs[:, None]) + RUSTC * 0.6 * rs[:, None]
    dirt = 0.15 * sstep(0.1, 0.45, v[m]) * sstep(0.2, 0.9, nl[m] * 0.5 + 0.5); col = col * (1 - dirt[:, None]) + DIRT * dirt[:, None]
    col = col * (1 - M[m, None]) + C(22, 22, 22) * M[m, None]
    bc[m] = col; rough[m] = 0.45 + 0.3 * rs; hgt[m] = 0.04 * M[m] - 0.05 * rs
    # push-button plate: black lettering on cream enamel
    m, _ = rect("pushplate")
    col = C(220, 214, 192) * (1 + 0.03 * nz_[m, None]); col = col * (1 - M[m, None]) + C(20, 20, 20) * M[m, None]
    bc[m] = col; rough[m] = 0.35; hgt[m] = 0.04 * M[m]
    # controller nameplate: stamped aluminium, raised bright letters on black ground
    m, _ = rect("cabplate")
    col = C(30, 30, 30) * (1 - M[m, None]) + C(186, 186, 180) * M[m, None]
    bc[m] = col; rough[m] = 0.4 - 0.1 * M[m]; metal[m] = 0.2 + 0.7 * M[m]; hgt[m] = 0.3 * M[m]
    # timing chart card: yellowed paper, ruled grid, typed intervals
    m, (x0, y0, x1, y1) = rect("timing")
    card = Image.new("L", (x1 - x0, y1 - y0), 0); d = ImageDraw.Draw(card); f = _font(FONT_MONO, 13); f2 = _font(FONT_NB, 17)
    d.text((10, 6), "TIMING CHART  -  MAIN ST & 3RD", fill=255, font=f2)
    rows = [("INT", "1", "2", "3", "4", "5", "6"), ("SEC", "24", "4", "2", "18", "4", "2"), ("MAIN", "G", "Y", "R", "R", "R", "R"),
            ("SIDE", "R", "R", "R", "G", "Y", "R"), ("PED", "W", "DW", "DW", "DW", "DW", "DW")]
    for i, r in enumerate(rows):
        for j, c_ in enumerate(r):
            d.text((10 + j * 48, 40 + i * 30), c_, fill=255, font=f)
    for i in range(6): d.line((6, 34 + i * 30, card.width - 8, 34 + i * 30), fill=170, width=1)
    for j in range(8): d.line((6 + j * 48, 34, 6 + j * 48, 34 + 150), fill=170, width=1)
    d.text((10, 196), "CYCLE 54 SEC   SET 6-14-60  R.D.", fill=255, font=f)
    cm = np.asarray(card, np.float32) / 255.0
    col = C(204, 190, 150) * (1 + 0.05 * nz_[m, None]) * (1 - 0.15 * sstep(0.3, 0.9, nl[m, None] * 0.5 + 0.5))
    col = col * (1 - cm.reshape(-1, 1) * 0.85) + C(40, 40, 60) * cm.reshape(-1, 1) * 0.85
    bc[m] = col; rough[m] = 0.9
    from textures import save as _save
    occ = np.ones((H, W))
    BC = np.clip(bc, 0, 1); ORM = np.dstack([occ, np.clip(rough, 0.05, 1), metal])
    gy, gx = np.gradient(hgt * 6.0)
    NM = np.dstack([-gx, gy, np.ones_like(gx)]); NM /= np.linalg.norm(NM, axis=2, keepdims=True); NM = NM * 0.5 + 0.5
    return [_save(out, "T_Sig_Signs_BC.jpg", BC, q=90), _save(out, "T_Sig_Signs_N.jpg", NM, q=88), _save(out, "T_Sig_Signs_ORM.jpg", ORM, q=86)]

FONT_N_PATH = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"

def bake_arm(out, w=2048, h=1024):
    """Tileable striped wood arm: U = 1.6256 m along the arm (two 16 in black/white pairs), V = 0.8128 m across."""
    from textures import noise, save
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    U = xx / w; V = yy / h
    ph = 4.0 * U + 2.0 * V                                          # stripe phase (16 in stripes, 45 deg)
    wob = noise(h, w, 1.6, seed=401) * 0.012 + noise(h, w, 0.6, seed=402) * 0.004
    f = (ph + wob) % 2.0
    edge_d = np.minimum(np.abs(f - 1.0), np.minimum(f, 2.0 - f))   # distance (phase) to the nearest stripe boundary
    black = sstep(0.995, 1.005, f) * sstep(2.0, 1.99, f) + 0 * f
    black = ((f > 1.0) & (f < 2.0)).astype(float)
    soft = sstep(0.0, 0.004, edge_d)
    grain = noise(h, w, 1.1, sx=60, sy=1, seed=403); grain2 = noise(h, w, 0.7, sx=25, sy=1, seed=404)
    cracks = (np.abs(noise(h, w, 1.3, sx=45, sy=1, seed=405)) < 0.02).astype(float) * sstep(0.3, 1.2, noise(h, w, 2.0, seed=408))
    nl = noise(h, w, 2.6, seed=406); nm = noise(h, w, 1.8, seed=407)
    nfk = noise(h, w, 1.4, sx=3, sy=1, seed=409)
    flake = sstep(1.7, 2.0, nfk + 0.5 * nl + 0.2 * grain2)      # small flakes elongated along the grain
    white = C(212, 208, 194) * (1 + 0.03 * nm[..., None]); blk = C(30, 30, 29) * (1 + 0.15 * nm[..., None])
    chalk = sstep(-0.3, 0.8, nl) * 0.35
    blk = blk * (1 - chalk[..., None]) + C(84, 84, 80) * chalk[..., None]
    dirt = 0.10 * sstep(-0.2, 0.9, nm)
    white = white * (1 - dirt[..., None]) + DIRT * dirt[..., None]
    col = white * (1 - black[..., None]) + blk * black[..., None]
    wood = C(118, 104, 84) * (1 + 0.12 * grain[..., None] + 0.05 * grain2[..., None])
    under = C(170, 164, 148)                                        # primer / older white coat under the black
    col = col * (1 - 0.5 * flake[..., None] * black[..., None]) + under * 0.5 * (flake * black)[..., None]
    deep = flake * sstep(2.1, 2.4, nfk + 0.5 * nl + 0.2 * grain2)
    col = col * (1 - deep[..., None]) + wood * deep[..., None]
    col *= (1 - 0.30 * cracks[..., None])
    rough = 0.55 + 0.12 * black * chalk + 0.25 * deep + 0.1 * cracks
    hgt = 0.05 * grain + 0.02 * grain2 - 0.3 * cracks - 0.35 * deep - 0.1 * flake * black
    gy, gx = np.gradient(hgt * 3.0)
    NM = np.dstack([-gx, gy, np.ones_like(gx)]); NM /= np.linalg.norm(NM, axis=2, keepdims=True); NM = NM * 0.5 + 0.5
    ORM = np.dstack([np.ones_like(rough) - 0.3 * cracks, np.clip(rough, 0.05, 1), np.zeros_like(rough)])
    return [save(out, "T_Sig_ArmWood_BC.jpg", np.clip(col, 0, 1), q=88), save(out, "T_Sig_ArmWood_N.jpg", NM, q=86),
            save(out, "T_Sig_ArmWood_ORM.jpg", ORM, q=84)]

def bake_lens(out, n=512):
    """Fresnel lens: concentric prism rings (normal), hot centre (emission and glass depth), moulded maker ring."""
    from textures import noise, save
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    u = (xx + 0.5) / n * 2 - 1; v = (yy + 0.5) / n * 2 - 1; r = np.hypot(u, v) * 1.01
    hgt = np.where(r < 0.98, 0.5 + 0.5 * np.cos(2 * np.pi * r * 15.0), 0) * (0.4 + 0.6 * r)   # 15 soft prism rings, stronger outward
    hot = 0.70 + 0.30 * np.exp(-(r / 0.42) ** 2)
    bcv = hot * (0.93 + 0.07 * np.cos(2 * np.pi * r * 15.0)) * np.where(r < 1.0, 1.0, 0.6)
    bcv *= (1 + 0.02 * noise(n, n, 0.6, seed=501))
    gy, gx = np.gradient(hgt * 1.0)
    NM = np.dstack([-gx * 6, gy * 6, np.ones_like(gx)]); NM /= np.linalg.norm(NM, axis=2, keepdims=True)
    return [save(out, "T_Sig_Lens_BC.jpg", np.dstack([bcv] * 3), q=90), save(out, "T_Sig_Lens_N.jpg", NM * 0.5 + 0.5, q=90)]

def bake_ped(out, w=1024, h=1024):
    """WALK (top half) / DONT WALK (bottom half) lettered glass masks: white letters on black, soft incandescent edges."""
    from PIL import Image, ImageDraw, ImageFilter
    from textures import noise, save
    gw, gh = PED_MSG[0] + 0.024, PED_MSG[1] + 0.024
    hh = int(w * gh / gw)
    out_img = np.zeros((h, w), np.float32)
    for j, lines in enumerate((["WALK"], ["DONT", "WALK"])):
        im = Image.new("L", (w, hh), 0); dr = ImageDraw.Draw(im); pxm = w / gw
        cap = (0.090 if len(lines) == 1 else 0.074) * pxm
        tot = len(lines) * cap + (len(lines) - 1) * 0.026 * pxm
        for i, l in enumerate(lines):
            yc = hh / 2 - tot / 2 + i * (cap + 0.026 * pxm)
            g, pos = _draw_text_box(dr, (0.030 * pxm, yc, w - 0.030 * pxm, yc + cap * 1.02), l, FONT_NB, cap, track=0.012 * pxm)
            im.paste(g, pos)
        im = im.filter(ImageFilter.GaussianBlur(1.2)).resize((w, h // 2), Image.LANCZOS)
        out_img[j * (h // 2):(j + 1) * (h // 2)] = np.asarray(im, np.float32) / 255.0
    frost = 0.04 * (1 + noise(h, w, 0.5, seed=601))
    val = np.clip(out_img * (0.95 + 0.03 * noise(h, w, 2.5, seed=602)) + frost * 0.15, 0, 1)
    return [save(out, "T_Sig_Ped_BC.jpg", np.dstack([val] * 3), q=90)]

RUSTY = ("hex17", "hex19", "hex24", "screw8", "carriage", "anchor", "cap20", "lock50")
RUST_HOSTS = ("yel", "grn", "alum", "blk", "hood", "disc", "iron", "conc", "wood_w")

def rust_sources():
    """Steel fasteners bleed rust onto the part they sit on: for every LOD0 group, each steel fastener instance is
    taken into the frame of each painted / concrete part whose (expanded) bounds contain it."""
    RUST.clear()
    hp, _ = head_parts(0)
    groups = [hp, ped_parts(0), pushbutton_parts(0), pedestal_own(0)[0], span_own(0), cabinet_items(0), flasher_unit(0),
              [it for it in mast_items(0) if not it.part.startswith(("fl_", "rr_lens"))], gate_own(0)]
    for g in groups:
        fas = [it for it in g if it.part.startswith("f_") and it.part[2:] in RUSTY and it.cls == "galv"]
        hosts = [it for it in g if it.mat is None and it.cls in RUST_HOSTS and it.m is not None]
        for h in hosts:
            lo, hi = h.m.P.min(0) - 0.012, h.m.P.max(0) + 0.012
            for hp_ in (h.post or [None]):
                Hi = np.linalg.inv(hp_) if hp_ is not None else np.eye(4)
                pts = []
                for f in fas:
                    for fp in f.post:
                        c = (Hi @ fp)[:3, 3]
                        if np.all(c >= lo) and np.all(c <= hi): pts.append(c)
                if pts: rust([h.part], pts, 0.8)

def rust_extra():
    """Hinge pins, latch eye-bolts and the cabinet piano hinge weep rust too (they are tubes, not canonical fasteners)."""
    for i in range(3):
        rust([f"hd{i}_body", f"hd{i}_door", f"hd{i}_hinge"], [(-0.158, 0.105, 0.006), (-0.158, -0.075, 0.006), (-0.158, 0.045, 0.006)], 0.9)
        rust([f"hd{i}_door", f"hd{i}_latch", f"hd{i}_body"], [(0.161, 0.010, 0.024), (0.161, 0.0, -0.018)], 0.9)
    rust(["cb_side", "cb_door"], [(HINGE[0], CY0 + CH * f, HINGE[2]) for f in (0.15, 0.5, 0.85)], 0.7)
    rust(["fl_housing", "fl_door", "fl_disc"], [(-0.181, 0.03, 0.140), (0.181, 0.0, 0.150)], 0.8)

def make_textures(out):
    _CACHE.clear()
    rust_sources(); rust_extra()
    return bake_atlas(out) + bake_signs(out) + bake_arm(out) + bake_lens(out) + bake_ped(out)

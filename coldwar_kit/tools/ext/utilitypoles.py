"""Wooden telephone / utility poles of a small American town, 1960-62 (owner: street-signals worker). No wires or cables.

  TelephonePole_Crossarm   Class 4, 35 ft creosoted southern pine pole (8.90 m above grade, origin at grade on the pole axis):
                           real taper (0.30 m at grade, 0.20 m at the top), a slight sweep, drying checks, roof cut with a
                           galvanised pole cap, burned-in brand, aluminium pole-number tag, galvanised step bolts from 2.4 m,
                           ground wire under a half-round wood molding then stapled to the top, staple scars, nail holes and
                           torn flyer remnants. Two 8 ft Douglas fir crossarms (3.5 x 4.5 in) with flat galvanised braces,
                           5/8 in through-bolts with square washers, locust-wood and steel pins and glass pin insulators.
  TelephonePole_Bare       the same pole (different sweep) with a single crossarm and four insulators.

All makers are invented: Halvorsen Creosoting & Timber Co. (pole brand "HCT"), Castellan Glass Co. (insulators), Orchard Valley
Telephone Co. (pole tag "OVT").

Frames: metres, +Y up, y = 0 at grade on the pole axis; the crossarms are bolted to the +Z (street) face and run along X (wires,
when strung, run along Z through the SOCKET_Wire_* sockets).

Texturing:
  T_Pole_Shaft_BC/N/ORM  2048 x 2048, M_Pole_Shaft: the pole skin, unwrapped as four length strips (u = angle round the pole,
                         v = height), baked analytically from (angle, height): creosote black at the ground line, chocolate
                         brown to about 2.5 m, sun-bleached grey-brown with raised grain above; checks, climbing-gaff scars,
                         staples and nail holes, flyer scraps, the burned brand, tar bleed, ground-line dirt and splash, rust
                         runs below every fastener, the ground-wire molding, wire and staples (those meshes map onto the
                         pole texels they cover).
  T_Pole_BC/N/ORM        2048 x 1024, M_Pole_Atlas: the crossarm unwrap (one 8 ft arm, shared by every arm: weathered fir,
                         checks, bolt rust, bird lime) plus every galvanised / aluminium / pin part, packed (as ext/ordnance.py).
  T_Pole_Glass_BC/N/ORM  1024 x 512, shared by M_Pole_GlassAqua / GlassGreen / GlassPurple (dust, embossing, mould seams,
                         drip points); refractive via KHR_materials_transmission + KHR_materials_ior 1.52, alpha 0.55 fallback.
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, box_uv, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, chaikin

ATLAS = (2048, 1024)                   # M_Pole_Atlas (arm + hardware)
SHAFT = (2048, 2048)                   # M_Pole_Shaft (pole skin)
GLASS = (1024, 512)

H_TOP = 8.90                           # mean height of the roof cut above grade (35 ft pole set 5.8 ft deep)
Y_BOT = -0.30                          # modelled butt end (the rest of the 1.77 m setting depth is underground)
R_BOT, R_TOP = 0.150, 0.100            # radius at Y_BOT / at H_TOP (Class 4: ~33 in circumference near grade, ~21 in at the top)
ROOF = math.tan(D(22.0))               # roof cut: the top falls 22 deg toward -Z (back)
BUTT_Y = -1.77                         # the real butt (for the brand: 10 ft from the butt)
BRAND_Y = BUTT_Y + 3.05                # 1.28 m above grade
TAG_Y = 1.80
TH_WIRE = D(150.0)                     # ground wire / molding azimuth (from +Z toward +X)
MOLD_TOP = 2.44                        # 8 ft molding
WIRE_TOP = 8.78
STEP_Y0, STEP_DY, STEP_N = 2.40, 0.45, 12

ARM_L, ARM_W, ARM_H = 2.438, 0.0889, 0.1143   # 8 ft x 3.5 in (Z) x 4.5 in (Y)
ARM_Y = {"Upper": 8.545, "Lower": 7.935}      # arm centres (upper arm top 0.30 m under the roof, 24 in spacing)
PIN_X = (-1.143, -0.762, -0.381, 0.381, 0.762, 1.143)   # six-pin arm, 30 in climbing space between the pole pins
BRACE_X, BRACE_DROP = 0.400, 0.460     # 28 in flat braces (24 in between holes): arm bolts at +-0.40 m, lag 0.46 m under the arm centre
SWEEP = {"A": (0.045, 0.014, 0.0), "B": (-0.032, 0.022, 1.1)}

# shaft strips: (y0, y1, x0 px, width px) -- widths follow the circumference, the ground-line strip gets the most
COLS = [(-0.30, 2.00, 0, 640), (2.00, 4.30, 640, 520), (4.30, 6.60, 1160, 460), (6.60, 8.98, 1620, 428)]
CPAD = 6

GLASS_COL = {"aqua": ((0.36, 0.70, 0.64), "M_Pole_GlassAqua"), "green": ((0.48, 0.74, 0.40), "M_Pole_GlassGreen"),
             "purple": ((0.60, 0.44, 0.74), "M_Pole_GlassPurple")}

def _glass(col):
    return dict(bc="T_Pole_Glass_BC.jpg", n="T_Pole_Glass_N.jpg", mr="T_Pole_Glass_ORM.jpg", color=col, alpha=0.78, tile=1.0,
                rough=1.0, metal=0.0, nscale=1.0, blend=True,
                gltf_ext={"KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": 1.52}})

MATS = {
    "M_Pole_Shaft": dict(bc="T_Pole_Shaft_BC.jpg", n="T_Pole_Shaft_N.jpg", orm="T_Pole_Shaft_ORM.jpg", mr="T_Pole_Shaft_ORM.jpg",
                         tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Pole_Atlas": dict(bc="T_Pole_BC.jpg", n="T_Pole_N.jpg", orm="T_Pole_ORM.jpg", mr="T_Pole_ORM.jpg", tile=1.0,
                         rough=1.0, metal=1.0, nscale=1.0),
}
for _c, (_rgb, _mn) in GLASS_COL.items(): MATS[_mn] = _glass(_rgb)
# =================================================================== geometry helpers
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


def orient(p, d=(0, 0, 1), roll=0.0):
    """4x4 taking +Z to direction d at point p, rolled about d (deg)."""
    z = np.asarray(d, float); z = z / np.linalg.norm(z)
    up = np.array((0, 1.0, 0)) if abs(z[1]) < 0.9 else np.array((1.0, 0, 0))
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, p
    return M @ Rz(D(roll))

UP = Rx(D(-90))                       # +Z -> +Y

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

def _pack(rects, W, H, d, pad, sky0=None):
    """Skyline bottom-left packer (tallest first): returns [(x, y, w, h)] or None when it does not fit."""
    sz = [(max(2, int(math.ceil(w * d * dm))) + 2 * pad, max(2, int(math.ceil(h * d * dm))) + 2 * pad) for w, h, dm in rects]
    order = sorted(range(len(sz)), key=lambda i: (-sz[i][1], -sz[i][0]))
    sky = [list(g) for g in sky0] if sky0 else [[0, 0, W]]   # segments: x, y, width (y = first free row)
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
        if pl[0].proj == "manual": continue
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
    W, H = ATLAS; pad = 4; lo_d, hi_d = 300.0, 4000.0
    for _ in range(13):
        d = (lo_d + hi_d) / 2
        if _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad, SKY0) is None: hi_d = d
        else: lo_d = d
    d = lo_d; pos = _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad, SKY0)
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
    if it.proj == "manual":
        W, H = ATLAS; m = it.m.copy()
        if px:
            m.UV = m.UV * (W, H); g = m.copy(); g.UV = m.UV; g.isl = (it.part, 0); m.groups = [g]
        return m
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
        if it.mat is None: base = uv_mesh(it); base.mat = "M_Pole_Atlas"
        else: base = it.m.copy(); base.mat = it.mat
        for M in (it.post or [None]):
            m = base.copy() if M is None else base.xf(M)
            m.mat = base.mat
            if it.node:
                m.node = it.node; m.pivot = tuple(float(v) for v in it.piv)
            out.append(m)
    return out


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



# =================================================================== pole shape (shared by geometry, colliders and the shaft bake)
def prad(y): return R_BOT + (R_TOP - R_BOT) * (np.asarray(y, float) - Y_BOT) / (H_TOP - Y_BOT)

def paxis(y, v="A"):
    """Pole axis offset (x, z) at height y: a slight sweep, zero at grade and at the top."""
    ax_, az_, ph = SWEEP[v]; y = np.asarray(y, float)
    return ax_ * np.sin(math.pi * y / H_TOP), az_ * (np.sin(2 * math.pi * y / H_TOP + ph) - math.sin(ph))

def rfac(th, y):
    """Out-of-round factor (natural pole: slightly oval, gently lumpy)."""
    return 1 + 0.014 * np.cos(2 * th - 0.7) + 0.006 * np.sin(3 * th + 1.3 * y) + 0.004 * np.sin(2.1 * y)

def prad_at(th, y): return prad(y) * rfac(th, y)

def surf(th, y, v="A", off=0.0):
    th = np.asarray(th, float); y = np.asarray(y, float) + 0 * th
    ax_, az_ = paxis(y, v); r = prad_at(th, y) + off
    return np.stack([ax_ + r * np.sin(th), y, az_ + r * np.cos(th)], -1)

def pframe(th, y, v="A", off=0.0):
    """4x4 frame on the pole surface: x = tangent (increasing angle), y = up, z = outward normal."""
    p = surf(th, y, v, off); M = np.eye(4)
    M[:3, 0] = (math.cos(th), 0, -math.sin(th)); M[:3, 1] = (0, 1, 0); M[:3, 2] = (math.sin(th), 0, math.cos(th)); M[:3, 3] = p
    return M

def roof_y(z_rel): return H_TOP + ROOF * np.asarray(z_rel, float)

def col_of(y):
    for c, (y0, y1, _, _) in enumerate(COLS):
        if y <= y1 + 1e-9: return c
    return len(COLS) - 1

def shaft_uv(th, y, c):
    y0, y1, x0, w = COLS[c]; W, H = SHAFT
    u = (x0 + CPAD + (np.asarray(th, float) + math.pi) / (2 * math.pi) * (w - 2 * CPAD)) / W
    v = (CPAD + (y1 - np.asarray(y, float)) / (y1 - y0) * (H - 2 * CPAD)) / H
    u, v = np.broadcast_arrays(np.atleast_1d(u), np.atleast_1d(v))
    return np.c_[u, v]

# =================================================================== pole skin (explicit strip UVs)
def _levels(q):
    st = (0.25, 0.5, 1.0, 2.4)[q]; top = H_TOP - 0.10
    out = []
    for c, (y0, y1, _, _) in enumerate(COLS):
        a, b = y0, min(y1, top)
        n = max(1, int(math.ceil((b - a) / st - 0.2)))
        ys = list(np.linspace(a, b, n + 1))
        if c == 0 and q <= 1: ys = sorted(set([round(v, 4) for v in ys] + [0.0, 0.10, 0.45]))
        out.append(ys)
    return out

def pole_skin(q, v="A"):
    seg = (18, 12, 9, 7)[q]
    th = np.linspace(-math.pi, math.pi, seg + 1)
    parts = []
    for c, ys in enumerate(_levels(q)):
        rings, uvs = [], []
        for y in ys:
            rings.append(surf(th, y, v)); uvs.append(shaft_uv(th, y, c))
        if c == len(COLS) - 1:                          # roof-cut ring
            ax_, az_ = paxis(H_TOP, v)
            r = surf(th, H_TOP, v); yr = roof_y(r[:, 2] - az_); r[:, 1] = yr
            rings.append(r); uvs.append(shaft_uv(th, yr, c))
        P = np.vstack(rings); UV = np.vstack(uvs); k = seg + 1
        N = np.tile(np.c_[np.sin(th), np.full(k, 0.0054), np.cos(th)], (len(rings), 1))
        I = []
        for j in range(len(rings) - 1):
            for i in range(seg):
                a, b, cc, d = j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i
                I += [(a, cc, b), (a, d, cc)]
        parts.append(fix_winding(Mesh(P, N, UV, I, "M_Pole_Shaft")))
        if c == 0:                                      # butt end (underground)
            r0 = rings[0][:-1]; cp = np.vstack([r0.mean(0), r0]); m_ = len(r0)
            uv0 = np.vstack([shaft_uv(0.0, Y_BOT + 0.01, 0), uvs[0][:-1]])
            parts.append(fix_winding(Mesh(cp, np.tile((0, -1.0, 0), (len(cp), 1)), uv0,
                                          [(0, 1 + i, 1 + (i + 1) % m_) for i in range(m_)], "M_Pole_Shaft")))
        if c == len(COLS) - 1:                          # roof face (under the cap)
            r0 = rings[-1][:-1]; ax_, az_ = paxis(H_TOP, v)
            cen = np.array([ax_, H_TOP, az_]); cp = np.vstack([cen, r0]); m_ = len(r0)
            nr = np.array([0, 1.0, -ROOF]); nr /= np.linalg.norm(nr)
            uv0 = np.vstack([shaft_uv(0.0, H_TOP, c), uvs[-1][:-1]])
            parts.append(fix_winding(Mesh(cp, np.tile(nr, (len(cp), 1)), uv0,
                                          [(0, 1 + i, 1 + (i + 1) % m_) for i in range(m_)], "M_Pole_Shaft")))
    return merge(parts)

def onpole(sec, th0, ys, v="A", closed=False, cap_top=False):
    """Strip lying on the pole at azimuth th0: section (t along the tangent, n along the normal) swept up through ys.
    UVs map onto the shaft texels it covers (the shaft bake paints molding / wire / staples there)."""
    sec = np.asarray(sec, float); k = len(sec)
    ys = sorted(set([round(float(y), 5) for y in ys] + [COLS[c][1] for c in range(len(COLS) - 1) if ys[0] < COLS[c][1] < ys[-1]]))
    tn = np.array([math.cos(th0), 0, -math.sin(th0)]); nr = np.array([math.sin(th0), 0, math.cos(th0)])
    parts = []
    for c in range(len(COLS)):
        yy = [y for y in ys if COLS[c][0] - 1e-6 <= y <= COLS[c][1] + 1e-6]
        if len(yy) < 2: continue
        P, UV, N = [], [], []
        for y in yy:
            b = surf(th0, y, v); r = float(prad_at(th0, y))
            for t, n in sec:
                P.append(b + tn * t + nr * n); UV.append(shaft_uv(th0 + t / r, y, c)[0])
        # normals: section outward directions
        cen = sec.mean(0) if closed else np.array([0.0, sec[:, 1].min()])
        dn = sec - cen; dn /= np.linalg.norm(dn, axis=1, keepdims=True) + 1e-12
        N = np.vstack([np.outer(dn[:, 0], tn) + np.outer(dn[:, 1], nr)] * len(yy))
        I = []; nseg = k if closed else k - 1
        for j in range(len(yy) - 1):
            for i in range(nseg):
                i2 = (i + 1) % k
                a, b_, cc, d = j * k + i, j * k + i2, (j + 1) * k + i2, (j + 1) * k + i
                I += [(a, b_, cc), (a, cc, d)]
        parts.append(fix_winding(Mesh(np.array(P), N, np.array(UV), I, "M_Pole_Shaft")))
        if cap_top and c == col_of(ys[-1]):
            top = np.array(P[-k:]); cp = np.vstack([top.mean(0), top]); uvt = np.vstack([np.array(UV[-k:]).mean(0), UV[-k:]])
            ci = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k if closed else k - 1)]
            parts.append(fix_winding(Mesh(cp, np.tile((0, 1.0, 0), (len(cp), 1)), uvt, ci, "M_Pole_Shaft")))
    return merge(parts)

MOLD_R = 0.017
WIRE_R = 0.0024
STAPLE_YS = [round(MOLD_TOP + 0.20 + 0.60 * i, 3) for i in range(11)]

def molding(q, v="A"):
    n = (7, 5, 3, 3)[q]
    sec = [(MOLD_R * math.cos(a), MOLD_R * math.sin(a) - 0.0028) for a in np.linspace(0, math.pi, n)]
    ys = list(np.arange(Y_BOT + 0.02, MOLD_TOP, (0.30, 0.6, 1.2, 2.4)[q])) + [MOLD_TOP]
    return onpole(sec, TH_WIRE, ys, v, closed=False, cap_top=True)

def ground_wire(q, v="A"):
    n = (5, 4, 3, 3)[q]
    sec = [(WIRE_R * math.cos(a), WIRE_R + WIRE_R * math.sin(a) - 0.0008) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    ys = list(np.arange(MOLD_TOP - 0.06, WIRE_TOP, (0.6, 1.2, 2.4, 3.0)[q])) + [WIRE_TOP]
    return onpole(sec, TH_WIRE, ys, v, closed=True, cap_top=True)

def staples(v="A"):
    """Fence staples over the ground wire (LOD0 only), mapped onto the shaft texels under them."""
    out = []
    U = [(-0.0052, -0.002), (-0.0052, 0.0063), (0.0052, 0.0063), (0.0052, -0.002), (0.0038, -0.002), (0.0038, 0.0049),
         (-0.0038, 0.0049), (-0.0038, -0.002)]
    for ys in STAPLE_YS:
        m = ex_z(U, -0.0009, 0.0009, 0.0, 1)          # x = t, y = n, z = -dy
        M = pframe(TH_WIRE, ys, v); F_ = M.copy(); F_[:3, 1] = M[:3, 2]; F_[:3, 2] = -M[:3, 1]
        mm = m.xf(F_); r = float(prad_at(TH_WIRE, ys))
        mm.UV = shaft_uv(TH_WIRE + m.P[:, 0] / r, ys - m.P[:, 2], col_of(ys)); mm.mat = "M_Pole_Shaft"
        out.append(mm)
    return merge(out)

# =================================================================== canonical hardware (built along +Z at the origin, instanced)
def orient(p, d=(0, 0, 1), roll=0.0):
    z = np.asarray(d, float); z = z / np.linalg.norm(z)
    up = np.array((0, 1.0, 0)) if abs(z[1]) < 0.9 else np.array((1.0, 0, 0))
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, p
    return M @ Rz(D(roll))

def fmesh(kind, q):
    if kind == "sqw":                                  # 2-1/4 in square washer, 3/16 in
        return bx(-0.0286, 0.0286, -0.0286, 0.0286, 0.0, 0.0048, 0.0, 1)
    if kind == "nut": return nut_z(0.027, 0.014, 0, 0, 0.0, b=0.0)
    if kind == "bhead": return nut_z(0.024, 0.010, 0, 0, 0.0, b=0.0)
    if kind == "bend": return disc_z(0.0079, -0.002, 0.024, seg=(6, 5, 4, 4)[q], ch=0.0016 if q == 0 else 0.0, bottom=False)
    if kind == "chead":                                # carriage bolt dome
        n = (4, 3, 2, 2)[q]
        pr = [(0.0175 * math.cos(a), 0.0075 * math.sin(a)) for a in np.linspace(0, math.pi / 2, n)]
        return lz(pr, (8, 6, 5, 4)[q], sharp=60)
    if kind == "rwash": return disc_z(0.0185, 0.0, 0.0030, seg=(12, 8, 6, 4)[q], bottom=False)
    if kind == "lag": return nut_z(0.019, 0.009, 0, 0, 0.0, b=0.001 if q == 0 else 0.0)
    if kind == "nail_al": return disc_z(0.0042, -0.0005, 0.0012, seg=(8, 6, 4, 4)[q], ch=0.0006 if q == 0 else 0.0, bottom=False)
    raise KeyError(kind)

FCLS = {"sqw": "galvr", "nut": "galvr", "bhead": "galvr", "bend": "galvr", "chead": "galvr", "rwash": "galvr", "lag": "galvr",
        "nail_al": "alum"}

def F(kind, q, Ms, node=None, piv=None):
    if q >= 3 or (q == 2 and kind in ("bend", "rwash", "nail_al", "chead")): return It(None, "_skip")
    return It(fmesh(kind, q), "f_" + kind, FCLS[kind], node=node, post=list(Ms), piv=piv)

def step_bolt(q):
    """5/8 in galvanised pole step: hex drive shoulder, shank 0.13 m out, forged upturned end."""
    L = []
    if q <= 1: L.append(nut_z(0.026, 0.012, 0, 0, -0.002, b=0.0))
    path = [(0, 0, 0.008), (0, 0, 0.118)]
    nb = (3, 1, 1, 1)[q]
    for a in np.linspace(0, math.pi / 2, nb + 2)[1:-1]:
        path.append((0, 0.017 - 0.017 * math.cos(a), 0.118 + 0.017 * math.sin(a)))
    path += [(0, 0.017, 0.135), (0, 0.040, 0.135)]
    L.append(tube(np.array(path), 0.0080, (7, 5, 4, 4)[q], "M", caps=(False, True)))
    return merge(L)

def pole_cap(q):
    """Galvanised roof-cut pole cap, built about the top of the pole axis (x = z = 0)."""
    seg = (20, 14, 10, 8)[q]
    th = np.linspace(-math.pi, math.pi, seg + 1)[:-1]
    r = prad_at(th, H_TOP) + 0.0030
    def ring(rr, dy):
        z = rr * np.cos(th); return np.c_[rr * np.sin(th), roof_y(z) + dy, z]
    rings = [ring(r, -0.040), ring(r + 0.0035, -0.004), ring(r + 0.0035, 0.0010), ring(r - 0.004, 0.0048)]
    if q >= 2: rings = [rings[0], rings[2], rings[3]]
    m = skin(rings, 35, caps=(False, False))
    top = rings[-1]; cen = np.array([0.0, H_TOP + 0.0075, 0.0]); cp = np.vstack([cen, top]); k = len(top)
    nr = np.array([0, 1.0, -ROOF]); nr /= np.linalg.norm(nr)
    fan = fix_winding(Mesh(cp, np.tile(nr, (len(cp), 1)), np.zeros((len(cp), 2)), [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], "M"))
    weld_normals(fan, 1e-6, keep_sharp=25)
    return merge([m, fan])

TAG_W, TAG_H = 0.083, 0.041
def pole_tag(q):
    """Embossed aluminium pole-number tag, curved to the pole (local: x tangent, y up, z out, origin on the surface)."""
    R = float(prad(TAG_Y)); nx_ = (9, 5, 3, 2)[q]; ny_ = (4, 2, 2, 2)[q]
    xs = np.linspace(-TAG_W / 2, TAG_W / 2, nx_); ys = np.linspace(-TAG_H / 2, TAG_H / 2, ny_)
    def pt(x, y, dz):
        a = x / R; return ((R + 0.0012 + dz) * math.sin(a), y, (R + 0.0012 + dz) * math.cos(a) - R)
    def grid(dz, flip):
        P = []; N = []
        for y in ys:
            for x in xs:
                c = 0.0022
                if abs(abs(x) - TAG_W / 2) < 1e-9 and abs(abs(y) - TAG_H / 2) < 1e-9: x, y = x - np.sign(x) * c, y - np.sign(y) * c * 0.0
                p = pt(x, y, dz); P.append(p); a = x / R; N.append((math.sin(a) * flip, 0, math.cos(a) * flip))
        I = []
        for j in range(ny_ - 1):
            for i in range(nx_ - 1):
                a_, b_, c_, d_ = j * nx_ + i, j * nx_ + i + 1, (j + 1) * nx_ + i + 1, (j + 1) * nx_ + i
                I += [(a_, b_, c_), (a_, c_, d_)]
        return fix_winding(Mesh(np.array(P), np.array(N), np.zeros((len(P), 2)), I, "M"))
    front = grid(0.0010, 1.0); back = grid(0.0, -1.0)
    # rim: walk the grid border
    bi = [i for i in range(nx_)] + [j * nx_ + nx_ - 1 for j in range(1, ny_)] + [(ny_ - 1) * nx_ + i for i in range(nx_ - 2, -1, -1)] + \
         [j * nx_ for j in range(ny_ - 2, 0, -1)]
    A, B = front.P[bi], back.P[bi]; k = len(bi); P, N, I = [], [], []
    c0 = np.array([0, 0, 0.0])
    for i in range(k):
        i2 = (i + 1) % k; a, b, c, d = A[i], A[i2], B[i2], B[i]
        o = len(P); P += [a, b, c, d]
        e = b - a; nn = np.cross(e, (a - d)); nn = nn / (np.linalg.norm(nn) + 1e-12)
        mid = (a + b) / 2; mid[2] = 0
        if nn @ (np.array([mid[0], mid[1], 0])) < 0: nn = -nn
        N += [nn] * 4; I += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    rim = fix_winding(Mesh(np.array(P), np.array(N), np.zeros((len(P), 2)), I, "M"))
    return merge([front, back, rim])

# =================================================================== crossarm (manual unwrap into the atlas band)
ARM_SEC = None
def _arm_section():
    """Section (z, y), walked: top face back->front, front face down, bottom front->back, back face up (3 mm chamfers)."""
    hw, hh, c = ARM_W / 2, ARM_H / 2, 0.003
    return np.array([(-hw + c, hh), (hw - c, hh), (hw, hh - c), (hw, -hh + c), (hw - c, -hh), (-hw + c, -hh), (-hw, -hh + c),
                     (-hw, hh - c)], float)

ARM_PX = (ATLAS[0] - 8) / ARM_L                       # px per metre in the arm band
ARM_PER = float(np.sum(np.linalg.norm(np.diff(np.vstack([_arm_section(), _arm_section()[:1]]), axis=0), axis=1)))
ARM_ROWS = int(math.ceil(ARM_PER * ARM_PX)) + 8
END_RECT = [(1846, ARM_ROWS + 4), (1846 + 98, ARM_ROWS + 4)]      # (x, y) of the two end-grain rects (w = 0.0889, h = 0.1143 m)
SKY0 = [[0, ARM_ROWS + 4, 1842], [1842, ARM_ROWS + 4 + int(ARM_H * ARM_PX) + 12, ATLAS[0] - 1842]]

def arm_mesh(q):
    W, H = ATLAS
    sec = _arm_section(); k = len(sec)
    per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([sec, sec[:1]]), axis=0), axis=1))]   # k + 1 values
    nx_ = (13, 7, 3, 2)[q]; xs = np.linspace(-ARM_L / 2, ARM_L / 2, nx_)
    P, UV, I = [], [], []
    ring = np.vstack([sec, sec[:1]])
    for x in xs:
        for j in range(k + 1):
            z, y = ring[j]; P.append((x, y, z))
            UV.append(((4 + (x + ARM_L / 2) * ARM_PX) / W, (4 + per[j] * ARM_PX) / H))
    kk = k + 1
    for i in range(nx_ - 1):
        for j in range(k):
            a, b, c, d = i * kk + j, i * kk + j + 1, (i + 1) * kk + j + 1, (i + 1) * kk + j
            I += [(a, b, c), (a, c, d)]
    P = np.array(P)
    m = Mesh(P, np.zeros_like(P), np.array(UV), I, "M")
    # flat-face normals then weld with sharp corners kept
    t = P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    cen = np.c_[np.zeros(len(t)), t.mean(1)[:, 1], t.mean(1)[:, 2]]
    flip = np.einsum("ij,ij->i", fn, cen) < 0
    m.I[flip] = m.I[flip][:, ::-1]
    Nn = np.zeros_like(P)
    for f, tri in enumerate(m.I):
        n_ = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]]); n_ /= np.linalg.norm(n_) + 1e-12
        for vtx in tri: Nn[vtx] += n_
    m.N = Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12)
    parts = [m]
    for e, (sx, (rx, ry)) in enumerate(zip((-1, 1), END_RECT)):
        x = sx * ARM_L / 2; cp = np.c_[np.full(k, x), sec[:, 1], sec[:, 0]]
        uv = np.c_[(rx + 2 + (sec[:, 0] + ARM_W / 2) * ARM_PX) / W, (ry + 2 + (ARM_H / 2 - sec[:, 1]) * ARM_PX) / H]
        cc = np.vstack([[x, 0, 0], cp]); uvc = np.vstack([uv.mean(0), uv])
        parts.append(fix_winding(Mesh(cc, np.tile((sx, 0, 0.0), (len(cc), 1)), uvc, [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], "M")))
    return merge(parts)

def brace_mesh(q, dz):
    """Flat 1-1/4 x 1/4 in galvanised strap along +X from the arm bolt (origin) to the pole lag (x = BL), lying in
    z = [-t, 0] and bent forward by dz over its last 0.12 m so the foot sits on the pole face."""
    BL = math.hypot(BRACE_X, BRACE_DROP); t = 0.0064; w = 0.0318
    xs = [-0.028, 0.0, BL - 0.135, BL - 0.085, BL - 0.030, BL + 0.028] if q <= 1 else [-0.028, BL - 0.13, BL - 0.06, BL + 0.028]
    def zoff(x): return dz * float(sstep(BL - 0.135, BL - 0.070, np.array([x]))[0])
    rings = []
    for x in xs:
        z = zoff(x)
        rings.append(np.array([(x, -w / 2, z - t), (x, w / 2, z - t), (x, w / 2, z), (x, -w / 2, z)]))
    # skin along +X: rings are (y,z) loops
    return skin([r[::-1] for r in rings], 30, caps=(True, True))

def pin_mesh(kind, q):
    """Crossarm pins, base on the arm top (y = 0): kind wood (locust, 1-1/2 in shank) or steel (lead thread head)."""
    seg = (8, 6, 4, 4)[q]
    if kind == "wood":
        pr = [(0.0, -0.002), (0.0245, -0.002), (0.0245, 0.006), (0.0225, 0.013), (0.0165, 0.020), (0.0138, 0.110), (0.0100, 0.1145),
              (0.0, 0.1155)]
        if q >= 1: pr = [(0.0, -0.002), (0.0245, -0.002), (0.0225, 0.013), (0.0165, 0.060), (0.0138, 0.110), (0.0, 0.1155)]
    else:
        pr = [(0.0, -0.002), (0.0230, -0.002), (0.0230, 0.006), (0.0110, 0.010), (0.0100, 0.040), (0.0138, 0.046), (0.0138, 0.108),
              (0.0105, 0.1145), (0.0, 0.1155)]
        if q >= 1: pr = [(0.0, -0.002), (0.0230, -0.002), (0.0110, 0.010), (0.0138, 0.046), (0.0138, 0.108), (0.0, 0.1155)]
    return ly(pr, seg, sharp=35)

# =================================================================== glass pin insulator (CD 154 style, invented Castellan Glass Co.)
INS_IN = [(0.0, 0.0740), (0.0135, 0.0710), (0.0160, 0.0360), (0.0300, 0.0240), (0.0356, 0.0)]
INS_OUT = [(0.0400, 0.0), (0.0428, 0.0050), (0.0434, 0.0130), (0.0418, 0.0270), (0.0340, 0.0440), (0.0305, 0.0520), (0.0256, 0.0570),
           (0.0256, 0.0690), (0.0305, 0.0730), (0.0262, 0.0870), (0.0140, 0.0955), (0.0, 0.0975)]
INS_PIN_TOP = 0.0710                              # pin top seats here (local)
INS_GROOVE = 0.0630

def insulator_mesh(q, chip=None):
    if q == 0: pr = INS_IN + [INS_OUT[i] for i in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)]; seg = 11; nin = 5
    elif q == 1: pr = [INS_IN[0], INS_IN[2], INS_IN[4]] + [INS_OUT[i] for i in (0, 2, 4, 6, 8, 10, 11)]; seg = 8; nin = 3
    elif q == 2: pr = [INS_IN[0], INS_IN[4]] + [INS_OUT[i] for i in (0, 2, 4, 7, 10, 11)]; seg = 6; nin = 2
    else: pr = [(0.0, 0.0), (0.0400, 0.0), (0.0434, 0.013), (0.0300, 0.052), (0.0305, 0.073), (0.0, 0.0975)]; seg = 5; nin = 0
    m = lathe(pr, seg, "M", 32)
    # UVs: u round the insulator, v = arc length with the inside compressed (outer surface gets 3x the texels)
    prof = np.array(pr, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    wt = np.where(np.arange(len(L) - 1) < nin - 1, 0.33, 1.0); W_ = np.r_[0, np.cumsum(np.diff(L) * wt)]
    if q == 3: W_ = L.copy(); W_[1:] += 0.0
    tot = W_[-1]
    rr = np.hypot(m.P[:, 0], m.P[:, 2]); ang = np.arctan2(m.P[:, 0], m.P[:, 2])
    Rmax = max(p[0] for p in pr)
    u = m.UV[:, 0] / (Rmax * 1.0) / (2 * math.pi)
    # map each vertex back to its profile index via (r, y) nearest
    pv = np.c_[rr, m.P[:, 1]]; d = ((pv[:, None, :] - prof[None, :, :]) ** 2).sum(2); idx = d.argmin(1)
    v = W_[idx] / tot
    if q == 3:   # solid LOD3: map the bottom disc onto the inside band
        v = np.where(m.P[:, 1] < 1e-5, 0.1 * (rr / 0.04), 0.3 + 0.7 * W_[idx] / tot)
    m.UV = np.c_[u, 0.02 + 0.96 * v]
    if chip is not None:
        a0, a1, depth = chip
        da = (ang - a0) % (2 * math.pi); inside = da < (a1 - a0)
        tch = np.sin(math.pi * np.clip(da / (a1 - a0), 0, 1)) ** 0.6
        cy = depth * tch * (1 + 0.25 * np.sin(da * 23.0))
        hit = inside & (m.P[:, 1] < cy)
        m.P[hit, 1] = cy[hit]
        mm = m.copy(); weld_normals(mm, 1e-7)
        near = inside & (m.P[:, 1] < depth * 1.6)
        m.N[near] = mm.N[near]
    return m


# =================================================================== assembly
# per variant: arms -> (pins {pos: kind}, insulators {pos: (colour, chipped)})
ARMS = {
    "A": [("Upper", {1: "wood", 2: "wood", 3: "steel", 4: "steel", 5: "wood", 6: "wood"},
           {1: ("aqua", False), 3: ("green", False), 4: ("aqua", True), 5: ("aqua", False), 6: ("purple", False)}),   # 2: missing
          ("Lower", {1: "wood", 2: "wood", 5: "wood", 6: "wood"},
           {1: ("green", False), 2: ("aqua", False), 5: ("aqua", False), 6: ("green", False)})],
    "B": [("Upper", {1: "wood", 3: "steel", 4: "steel", 6: "wood"},
           {1: ("aqua", False), 3: ("aqua", False), 4: ("green", False), 6: ("aqua", False)})],
}
BRACE_T = 0.0064

def arm_frame(arm, v):
    yA = ARM_Y[arm]; ax_, az_ = paxis(yA, v)
    zc = float(az_ + prad_at(0.0, yA) * 0.97 + ARM_W / 2)
    return T(float(ax_), yA, zc), zc

def _pole_front_local(arm, v, dy):
    M, zc = arm_frame(arm, v); y = ARM_Y[arm] + dy; ax_, az_ = paxis(y, v)
    return float(az_ + prad_at(0.0, y)) - zc

def _brace_dz():
    vals = [_pole_front_local(a, v, -BRACE_DROP) for v in ARMS for a, _, _ in ARMS[v]]
    return max(vals) + ARM_W / 2 + BRACE_T + 0.0006

BRACE_DZ = None
def brace_dz():
    global BRACE_DZ
    if BRACE_DZ is None: BRACE_DZ = _brace_dz()
    return BRACE_DZ

def _rng(*key):
    h = 2166136261
    for ch in repr(key): h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return np.random.default_rng(h)

def arm_items(q, arm, pins, ins, v):
    node = f"Crossarm_{arm}"; M, zc = arm_frame(arm, v); piv = tuple(float(x) for x in M[:3, 3])
    L = [It(arm_mesh(q), "arm", "arm", node=node, post=[M], proj="manual", piv=piv)]
    hw = ARM_W / 2
    # 5/8 in through-bolt: square washer, nut and bolt end on the arm face, washer and head on the back of the pole
    zbk = float(paxis(ARM_Y[arm], v)[1] - prad_at(math.pi, ARM_Y[arm])) - zc
    BK = Ry(D(180))
    L += [F("sqw", q, [M @ T(0, 0, hw)], node, piv), F("nut", q, [M @ T(0, 0, hw + 0.0048) @ Rz(D(12))], node, piv),
          F("bend", q, [M @ T(0, 0, hw + 0.0048 + 0.014)], node, piv),
          F("sqw", q, [M @ T(0, 0, zbk) @ BK], node, piv), F("bhead", q, [M @ T(0, 0, zbk - 0.0048) @ BK @ Rz(D(7))], node, piv)]
    # braces: carriage bolts through the arm, straps on the pole side, one lag into the pole face
    dz = brace_dz()
    for sx, part, dzz in ((1, "brace_a", dz), (-1, "brace_b", dz + BRACE_T + 0.0006)):
        ang = math.atan2(-BRACE_DROP, -sx * BRACE_X)
        L.append(It(brace_mesh(q, dzz), part, "galv", node=node, post=[M @ T(sx * BRACE_X, 0, -hw) @ Rz(ang)], piv=piv))
        L += [F("chead", q, [M @ T(sx * BRACE_X, 0, hw)], node, piv),
              F("rwash", q, [M @ T(sx * BRACE_X, 0, -hw - BRACE_T) @ BK], node, piv),
              F("nut", q, [M @ T(sx * BRACE_X, 0, -hw - BRACE_T - 0.003) @ BK @ Rz(D(20 * sx))], node, piv),
              F("bend", q, [M @ T(sx * BRACE_X, 0, -hw - BRACE_T - 0.017) @ BK], node, piv)]
    zf = -hw + dz + BRACE_T + 0.0006
    L += [F("rwash", q, [M @ T(0, -BRACE_DROP, zf)], node, piv), F("lag", q, [M @ T(0, -BRACE_DROP, zf + 0.003) @ Rz(D(9))], node, piv)]
    # pins and insulators
    for pos, kind in pins.items():
        g = _rng(v, arm, pos); x = PIN_X[pos - 1]
        Mp = M @ T(x, ARM_H / 2, 0) @ Rz(D(g.uniform(-2.2, 2.2))) @ Rx(D(g.uniform(-1.5, 1.5)))
        prot = g.uniform(0, 360)
        if q < 3: L.append(It(pin_mesh(kind, q), "pin_" + kind, "pin" + kind, node=node, post=[Mp @ Ry(D(prot))], proj="cyl", ax=1,
                    nsec=4, polar=True, piv=piv))
        if pos in ins:
            col, chip = ins[pos]
            irot = g.uniform(0, 360)
            Mi = Mp @ T(0, 0.1155 - INS_PIN_TOP, 0) @ Ry(D(irot))
            nd = f"Insulator_{arm}_{pos}"; pv = tuple(float(c) for c in Mi[:3, 3])
            a0 = (-irot - 27.0) % 360.0                 # chip faces the street (+Z), slightly toward +X
            m = insulator_mesh(q, chip=(D(a0), D(a0 + 75.0), 0.024) if chip else None)
            L.append(It(m, "_glass", mat=GLASS_COL[col][1], node=nd, post=[Mi], piv=pv))
    return L

def insulator_sockets(v):
    out = []
    for arm, pins, ins in ARMS[v]:
        M, zc = arm_frame(arm, v)
        for pos in sorted(ins):
            g = _rng(v, arm, pos); x = PIN_X[pos - 1]
            Mp = M @ T(x, ARM_H / 2, 0) @ Rz(D(g.uniform(-2.2, 2.2))) @ Rx(D(g.uniform(-1.5, 1.5)))
            g.uniform(0, 360)
            Mi = Mp @ T(0, 0.1155 - INS_PIN_TOP, 0) @ Ry(D(g.uniform(0, 360)))
            p = (Mi @ np.r_[0, INS_GROOVE, 0, 1.0])[:3]
            out.append(dict(name=f"Wire_{arm}_{pos}", pos=tuple(round(float(c), 5) for c in p), parent=f"Insulator_{arm}_{pos}"))
    return out

def steps():
    return [(STEP_Y0 + STEP_DY * i, math.pi / 2 if i % 2 == 0 else -math.pi / 2) for i in range(STEP_N)]

def pole_items(q, v):
    node, piv = "Pole", (0.0, 0.0, 0.0)
    L = [It(pole_skin(q, v), "_shaft", mat="M_Pole_Shaft", node=node, piv=piv),
         It(molding(q, v), "_shaft", mat="M_Pole_Shaft", node=node, piv=piv)]
    if q <= 2: L.append(It(ground_wire(q, v), "_shaft", mat="M_Pole_Shaft", node=node, piv=piv))
    if q == 0: L.append(It(staples(v), "_shaft", mat="M_Pole_Shaft", node=node, piv=piv))
    ax_, az_ = paxis(H_TOP, v)
    L.append(It(pole_cap(q), "cap", "galv", node=node, post=[T(float(ax_), 0, float(az_))], proj="cyl", ax=1, nsec=4, polar=True, piv=piv))
    if q <= 2:
        L.append(It(step_bolt(q), "step", "galvr", node=node, post=[pframe(th, y, v) for y, th in steps()], piv=piv))
        Mt = pframe(0.0, TAG_Y, v)
        L.append(It(pole_tag(q), "tag", "alum", node=node, post=[Mt], dens=2.6, piv=piv))
        if q <= 1:
            L.append(F("nail_al", q, [Mt @ T(sx * 0.0335, 0.0, 0.0022) for sx in (-1, 1)], node, piv))
    return L

def variant_items(q, v):
    L = pole_items(q, v)
    for arm, pins, ins in ARMS[v]: L += arm_items(q, arm, pins, ins, v)
    return L

def atlas_items():
    seen, out = set(), []
    for it in variant_items(0, "A"):
        if it.mat is not None or it.part == "_skip" or it.part in seen: continue
        seen.add(it.part); out.append(it)
    return out

def pole_hulls(v):
    hl = []
    bands = [(Y_BOT, 2.2), (2.2, 4.6), (4.6, 6.8), (6.8, None)]
    th = np.linspace(-math.pi, math.pi, 12, endpoint=False)
    for y0, y1 in bands:
        a0 = paxis(y0, v); lo = surf(th, y0, v, 0.004); lo[:, 0] = a0[0] + (lo[:, 0] - a0[0]) / math.cos(math.pi / 12)
        lo[:, 2] = a0[1] + (lo[:, 2] - a0[1]) / math.cos(math.pi / 12)
        if y1 is None:
            ax_, az_ = paxis(H_TOP, v); hi = surf(th, H_TOP, v, 0.008); hi[:, 1] = roof_y(hi[:, 2] - az_) + 0.012
            hi[:, 0] = ax_ + (hi[:, 0] - ax_) / math.cos(math.pi / 12); hi[:, 2] = az_ + (hi[:, 2] - az_) / math.cos(math.pi / 12)
        else:
            a1 = paxis(y1, v); hi = surf(th, y1, v, 0.004)
            hi[:, 0] = a1[0] + (hi[:, 0] - a1[0]) / math.cos(math.pi / 12); hi[:, 2] = a1[1] + (hi[:, 2] - a1[1]) / math.cos(math.pi / 12)
        h = hull_pts(np.vstack([lo, hi])); h.node = "Pole"; h.pivot = (0.0, 0.0, 0.0); hl.append(h)
    for arm, _, _ in ARMS[v]:
        M, zc = arm_frame(arm, v)
        h = hull_box(0, 0, 0, ARM_L + 0.004, ARM_H + 0.004, ARM_W + 0.004, M=M)
        h.node = f"Crossarm_{arm}"; h.pivot = tuple(float(x) for x in M[:3, 3]); hl.append(h)
    return hl

def _builder(v):
    def fn(q):
        return assemble(variant_items(q, v)), pole_hulls(v)
    return fn

pole_crossarm = _builder("A")
pole_bare = _builder("B")


# =================================================================== registration
def _parents(v):
    p = {f"Crossarm_{arm}": "Pole" for arm, _, _ in ARMS[v]}
    for arm, _, ins in ARMS[v]:
        for pos in ins: p[f"Insulator_{arm}_{pos}"] = f"Crossarm_{arm}"
    return p

def _climb(v):
    y0 = 0.0; ax0, az0 = paxis(y0, v)
    yt, tht = steps()[-1]; tip = (pframe(tht, yt, v) @ np.r_[0, 0.040, 0.135, 1.0])[:3]
    return [dict(name="Climb_Base", pos=(round(float(ax0 + prad(0.0) + 0.40), 4), 0.0, round(float(az0), 4)), euler_deg=(0, -90, 0), parent="Pole"),
            dict(name="Climb_Top", pos=tuple(round(float(c), 4) for c in tip), euler_deg=(0, 90 if tht < 0 else -90, 0), parent="Pole")]

PARENTS = {"TelephonePole_Crossarm": _parents("A"), "TelephonePole_Bare": _parents("B")}
SOCKETS = {"TelephonePole_Crossarm": insulator_sockets("A") + _climb("A"), "TelephonePole_Bare": insulator_sockets("B") + _climb("B")}
LIGHTS = {}
AO = {k: dict(floor=True, ceiling=False, wall=False, refine=0.03) for k in ("TelephonePole_Crossarm", "TelephonePole_Bare")}

_COMMON = ("Class 4, 35 ft southern yellow pine, full-length creosote treated (brand 'HCT / 57 / SPC / 4-35' burned in 10 ft from the "
           "butt = 1.28 m above grade; Halvorsen Creosoting & Timber Co., invented), set 1.77 m deep: 8.90 m above grade, 0.30 m at "
           "grade tapering to 0.20 m, slight sweep, drying checks, roof cut 22 deg with a galvanised cap. Near-black and tar-bled at "
           "the ground line, chocolate brown to ~2.5 m, sun-bleached grey-brown with raised grain above; gaff scars, staple scars, "
           "nail holes and torn flyer scraps 1-2.6 m, aluminium pole-number tag 'OVT 1047' at 1.80 m, twelve galvanised 5/8 in step "
           "bolts from 2.40 m every 0.45 m alternating +X / -X, ground wire under a half-round wood molding to 8 ft then stapled to "
           "the top (part of the pole). 8 ft x 3.5 x 4.5 in weathered Douglas fir crossarm(s) on the +Z face (along X): 5/8 in "
           "through-bolt with square washers, two 28 in flat galvanised braces to one lag, locust-wood and steel pins, CD 154-style "
           "glass pin insulators (Castellan Glass Co., invented) in M_Pole_GlassAqua / Green / Purple. Node Pole (pivot at grade) > "
           "Crossarm_<Upper|Lower> (pivot at the arm centre, carries its bolts, braces and pins) > Insulator_<arm>_<pin 1..6, -X to "
           "+X> (pivot at the insulator base) via PARENTS, so destruction can drop arms and knock insulators off. Sockets "
           "Wire_<arm>_<pin> at each insulator's wire groove (parented to the insulator; wires run along Z), Climb_Base (at grade, "
           "+X side, facing the pole) and Climb_Top (top step). Colliders: four stacked hulls following the taper and sweep (node "
           "Pole) and one box per crossarm under its Crossarm node; none on insulators. No wires or cables.")

DESC = {
    "TelephonePole_Crossarm": "1960-62 wooden telephone pole with two crossarms. " + _COMMON + " Upper arm at 8.55 m: six pins, "
        "insulators on 1, 3, 4 (chipped skirt), 5, 6 (sun-purpled), pin 2 bare (insulator missing); lower arm at 7.94 m: pins and "
        "insulators 1, 2, 5, 6.",
    "TelephonePole_Bare": "1960-62 wooden telephone pole, single crossarm (variety; same materials, different sweep). " + _COMMON +
        " One arm at 8.55 m with pins and insulators 1, 3, 4, 6; the holes, bolt rust and unweathered gain of a removed lower arm "
        "remain on the pole at 7.94 m.",
}

REG = {
    "TelephonePole_Crossarm": (pole_crossarm, "Street", 4, "ground: sidewalk edge / roadside (origin at grade on the pole axis), +Z faces the street, "
                               "line (wires) along Z", DESC["TelephonePole_Crossarm"]),
    "TelephonePole_Bare": (pole_bare, "Street", 4, "ground: sidewalk edge / roadside (origin at grade on the pole axis), +Z faces the street, "
                           "line (wires) along Z", DESC["TelephonePole_Bare"]),
}


# =================================================================== texture baking
RUSTC = C(104, 54, 28); DIRT = C(70, 60, 48); SOIL = C(86, 72, 56); GALV = C(128, 130, 126)

def _wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

class Shaft:
    """Full-image maps for the pole skin strips: angle, height, strip id; stamps work in (arc m, height m) windows."""
    def __init__(s):
        W, H = SHAFT; s.W, s.H = W, H
        s.TH = np.zeros((H, W)); s.YY = np.zeros((H, W)); s.CI = np.zeros((H, W), int)
        for c, (y0, y1, x0, w) in enumerate(COLS):
            th = (np.arange(w) + 0.5 - CPAD) / (w - 2 * CPAD) * 2 * math.pi - math.pi
            yy = y1 - (np.arange(H) + 0.5 - CPAD) / (H - 2 * CPAD) * (y1 - y0)
            s.TH[:, x0:x0 + w] = th[None, :]; s.YY[:, x0:x0 + w] = yy[:, None]; s.CI[:, x0:x0 + w] = c
        s.R = prad(s.YY)
        s.BC = np.zeros((H, W, 3)); s.HG = np.zeros((H, W)); s.RO = np.zeros((H, W)); s.OC = np.ones((H, W)); s.ME = np.zeros((H, W))

    def windows(s, th, y, hu, hv):
        """Yield (slice rows, slice cols, du, dv) for every strip window covering arc half-width hu, height half-span hv."""
        H = s.H
        for c, (y0, y1, x0, w) in enumerate(COLS):
            m = 0.012
            if y + hv < y0 - m or y - hv > y1 + m: continue
            r0 = int(max(0, math.floor(CPAD + (y1 - (y + hv)) / (y1 - y0) * (H - 2 * CPAD)) - 1))
            r1 = int(min(H, math.ceil(CPAD + (y1 - (y - hv)) / (y1 - y0) * (H - 2 * CPAD)) + 1))
            if r1 <= r0: continue
            R = float(prad(y)); dth = hu / R + 1e-4
            for off in (-2 * math.pi, 0.0, 2 * math.pi):
                tc = th + off
                if tc + dth < -math.pi - 0.05 or tc - dth > math.pi + 0.05: continue
                c0 = int(max(x0, math.floor(x0 + CPAD + (tc - dth + math.pi) / (2 * math.pi) * (w - 2 * CPAD)) - 1))
                c1 = int(min(x0 + w, math.ceil(x0 + CPAD + (tc + dth + math.pi) / (2 * math.pi) * (w - 2 * CPAD)) + 1))
                if c1 <= c0: continue
                rs, cs = slice(r0, r1), slice(c0, c1)
                du = (s.TH[rs, cs] - tc) * s.R[rs, cs]; dv = s.YY[rs, cs] - y
                yield rs, cs, du, dv

def _text_rgba(lines, px_h, font=None, track=0.06, squeeze=0.84, lead=1.35):
    """White-on-black text image; cap height px_h per line; returns float array (h, w)."""
    from PIL import Image, ImageDraw
    font = font or FONT
    ims = []
    for ln in lines:
        im, _ = _draw_text_box(ImageDraw.Draw(Image.new("L", (1, 1))), (0, 0, 10000, 10000), ln, font, px_h, 255, track * px_h, squeeze)
        ims.append(im)
    W = max(i.width for i in ims) + 8; lh = int(px_h * lead); Hh = lh * len(ims) + 8
    out = Image.new("L", (W, Hh), 0)
    for k, i in enumerate(ims): out.paste(i, ((W - i.width) // 2, 4 + k * lh + (lh - i.height) // 2))
    return np.asarray(out, np.float32) / 255.0

def _samp(img, x, y):
    """Bilinear sample of img at pixel coords (x right, y down); zero outside."""
    Hh, Ww = img.shape
    ok = (x >= 0) & (x <= Ww - 1) & (y >= 0) & (y <= Hh - 1)
    x = np.clip(x, 0, Ww - 1.001); y = np.clip(y, 0, Hh - 1.001); x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx = x - x0; fy = y - y0
    r = img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy
    return np.where(ok, r, 0.0)

def _blur(a, r):
    from PIL import Image, ImageFilter
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(im, np.float32) / 255.0

_DIE = {   # narrow stamping-die letterforms: strokes on a 4 x 8 grid (y down)
    "H": [[(0, 0), (0, 8)], [(4, 0), (4, 8)], [(0, 4), (4, 4)]],
    "C": [[(4, 1.2), (3, 0), (1, 0), (0, 1.2), (0, 6.8), (1, 8), (3, 8), (4, 6.8)]],
    "T": [[(0, 0), (4, 0)], [(2, 0), (2, 8)]],
    "5": [[(4, 0), (0.3, 0), (0, 3.8), (3, 3.6), (4, 4.8), (4, 6.9), (3, 8), (1, 8), (0, 7)]],
    "7": [[(0, 0), (4, 0), (1.6, 8)]],
    "S": [[(4, 1.1), (3, 0), (1, 0), (0, 1.1), (0, 2.8), (1, 3.8), (3, 4.2), (4, 5.2), (4, 6.9), (3, 8), (1, 8), (0, 6.9)]],
    "P": [[(0, 8), (0, 0), (3, 0), (4, 1), (4, 3), (3, 4), (0, 4)]],
    "4": [[(3.1, 8), (3.1, 0), (0, 5.6), (4, 5.6)]],
    "-": [[(0.6, 4.4), (3.4, 4.4)]],
    "3": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2.9), (3, 3.9), (1.4, 3.9)], [(3, 3.9), (4, 4.9), (4, 7), (3, 8), (1, 8), (0, 7)]],
}

_BC_CACHE = {}
def _blur_c(img):
    k = id(img)
    if k not in _BC_CACHE: _BC_CACHE[k] = _blur(img, 1.6)
    return _BC_CACHE[k]

def _die_text(lines, px_mm, cap_mm=23.0, adv=6.6, lead=11.2, stroke=1.6):
    """Stamped-die brand lettering (white on black): narrow mono-line glyphs, blunt rounded stroke ends."""
    from PIL import Image, ImageDraw
    u = cap_mm / 8.0 * px_mm                                   # px per grid unit
    W = int(max(len(l) for l in lines) * adv * u + 4 * u); Hh = int(len(lines) * lead * u + 2 * u)
    im = Image.new("L", (W, Hh), 0); d = ImageDraw.Draw(im); w = max(2, int(stroke * u))
    for k, ln in enumerate(lines):
        x0 = (W - (len(ln) * adv - (adv - 4)) * u) / 2; y0 = u + k * lead * u + (lead - 8) * u / 2
        for j, ch in enumerate(ln):
            for st in _DIE.get(ch, []):
                pts = [(x0 + (j * adv + px) * u, y0 + py * u) for px, py in st]
                d.line(pts, fill=255, width=w, joint="curve")
                for px, py in (pts[0], pts[-1]): d.ellipse((px - w / 2, py - w / 2, px + w / 2, py + w / 2), fill=255)
    return np.asarray(im, np.float32) / 255.0

def rust_sources_pole(v="A"):
    S_ = []
    for y, th in steps(): S_.append((th, y + 0.004, 0.95, 0.010, 0.22))
    for arm in ARM_Y:
        S_.append((math.pi, ARM_Y[arm] - 0.026, 0.9, 0.030, 0.30))
        S_.append((0.0, ARM_Y[arm] - BRACE_DROP - 0.008, 0.8, 0.012, 0.20))
    R = float(prad(TAG_Y))
    for sx in (-1, 1): S_.append((sx * 0.0335 / R, TAG_Y - 0.004, 0.5, 0.004, 0.08))
    for ys in STAPLE_YS: S_.append((TH_WIRE, ys - 0.002, 0.45, 0.005, 0.07))
    return S_

def bake_shaft(out):
    from PIL import Image
    S_ = Shaft(); W, H = SHAFT; g = np.random.default_rng(1961)
    TH, YY, R = S_.TH, S_.YY, S_.R
    P3 = surf(TH + 0.035 * YY, YY, "A").reshape(-1, 3) * 1000.0           # mm, with a little spiral grain
    sh = (H, W)
    F_ = lambda f, o, sd, an=(1, 1, 1), gn=0.5: fbm(P3, f, o, sd, an, gn).reshape(sh)
    low = F_(1 / 500.0, 3, 5); mid = F_(1 / 60.0, 3, 6)
    grain = F_(1 / 2.2, 3, 7, (1, 0.012, 1)); grain2 = F_(1 / 9.0, 3, 8, (1, 0.02, 1)); fine = F_(1 / 0.7, 2, 9)
    # ---- creosote colour by height
    h1 = 0.42 + 0.10 * low; h2 = 2.45 + 0.45 * F_(1 / 900.0, 2, 11)
    t1 = sstep(h1 - 0.22, h1 + 0.25, YY); t2 = sstep(h2 - 0.55, h2 + 0.55, YY); t3 = sstep(3.0, 8.6, YY)
    BLACK, CHOC, CHOC2, GREY, GREY2 = C(22, 17, 13), C(58, 40, 28), C(74, 54, 38), C(108, 96, 82), C(132, 121, 106)
    choc = CHOC + (CHOC2 - CHOC) * sstep(0.6, 2.4, YY)[..., None]
    grey = GREY + (GREY2 - GREY) * t3[..., None]
    col = BLACK * (1 - t1[..., None]) + choc * t1[..., None]
    col = col * (1 - t2[..., None]) + grey * t2[..., None]
    amp = 0.10 + 0.14 * t2
    col = col * (1 + amp[..., None] * grain[..., None] + 0.07 * grain2[..., None] + 0.05 * mid[..., None] + 0.02 * fine[..., None])
    # dark creosote bleed streaks running down the weathered upper pole
    bleed = sstep(0.25, 0.75, F_(1 / 40.0, 3, 12, (1, 0.05, 1)) * 0.5 + 0.5) * t2
    col = col * (1 - 0.40 * bleed[..., None]) + C(50, 38, 28) * 0.40 * bleed[..., None]
    sun = 0.5 + 0.5 * np.cos(TH - 0.5)                                    # sun side (+Z / +X) bleached, back side darker, mossy
    col = col * (1 + 0.10 * t2 * (sun - 0.5))[..., None]
    moss = t2 * (1 - sun) * sstep(0.55, 0.8, F_(1 / 30.0, 3, 13, (1, 0.12, 1)) * 0.5 + 0.5)
    col = col * (1 - 0.35 * moss[..., None]) + C(70, 74, 54) * 0.35 * moss[..., None]
    silver = t2 * sstep(0.55, 0.85, F_(1 / 15.0, 3, 14, (1, 0.04, 1)) * 0.5 + 0.5) * sun
    col = col * (1 - 0.25 * silver[..., None]) + C(160, 154, 142) * 0.25 * silver[..., None]
    hg = (0.08 + 0.42 * t2) * grain + 0.10 * grain2 + 0.04 * fine
    rough = 0.50 + 0.18 * t1 + 0.18 * t2 + 0.04 * mid
    occ = np.ones(sh); met = np.zeros(sh)
    # ---- tar bleed and oily black at the ground line
    tar = sstep(0.55, 0.78, F_(1 / 28.0, 3, 61, (1, 0.18, 1)) * 0.5 + 0.5 + 0.25 * sstep(0.7, 0.0, YY)) * sstep(0.95, 0.15, YY)
    col = col * (1 - 0.85 * tar[..., None]) + C(12, 9, 7) * 0.85 * tar[..., None]
    rough = rough * (1 - tar) + 0.16 * tar; hg += 0.25 * tar
    rough = np.where(YY < 0.45, np.minimum(rough, 0.38 + 0.25 * sstep(0.0, 0.45, YY)), rough)
    # ---- check (drying crack) field
    def crack(th0, y0, y1, wmax, depth=2.6, seed=0):
        L = y1 - y0; k = g.uniform(0, 6)
        for rs, cs, du, dv in S_.windows(th0, (y0 + y1) / 2, wmax * 4 + 0.03, L / 2 + 0.01):
            yy = S_.YY[rs, cs]; s = np.clip((yy - y0) / L, 0, 1)
            cen = 0.010 * np.sin(1.3 * yy + k) + 0.004 * np.sin(5.1 * yy + 2 * k) + 0.002 * np.sin(17.0 * yy + k)
            d = np.abs(du - cen)
            w = wmax * np.sin(math.pi * s) ** 0.7 * (0.75 + 0.5 * (0.5 + 0.5 * np.sin(23.0 * yy + k)))
            inr = (yy > y0) & (yy < y1)
            m = sstep(w / 2 + 0.0006, w / 2 - 0.0002, d) * inr
            lip = sstep(w / 2 + 0.0045, w / 2, d) * (1 - m) * inr * (w > 0.0004)
            col[rs, cs] = col[rs, cs] * (1 - 0.88 * m[..., None]) + C(10, 8, 7) * 0.88 * m[..., None]
            col[rs, cs] *= (1 - 0.12 * lip)[..., None]
            hg[rs, cs] += -depth * m + 0.18 * lip; occ[rs, cs] *= 1 - 0.65 * m; rough[rs, cs] = np.maximum(rough[rs, cs], 0.85 * m)
    for th0, y0, y1, wm in ((0.45, 3.1, 6.9, 0.0062), (2.25, 4.4, 8.75, 0.0052), (-1.95, 0.9, 4.3, 0.0042), (-0.62, 5.7, 8.80, 0.0048),
                            (2.95, 0.25, 2.7, 0.0032), (1.32, 6.3, 8.85, 0.0040), (-2.6, 2.9, 5.4, 0.0036), (1.0, -0.25, 1.05, 0.0026)):
        crack(th0, y0, y1, wm)
    for i in range(70):
        y0 = g.uniform(-0.2, 8.6) if i < 55 else g.uniform(-0.2, 2.5); L = g.uniform(0.06, 0.55)
        crack(g.uniform(-math.pi, math.pi), y0, min(y0 + L, 8.86), g.uniform(0.0006, 0.0016) * (1.5 if y0 > 2.5 else 1.0), 1.2)
    # ---- climbing-gaff scars (wedge gouges, older ones weathered dark)
    for i in range(520):
        side = g.choice([-1, 1]); th0 = side * math.pi / 2 + g.normal(0, 0.55); y0 = g.uniform(0.35, 8.2)
        if i < 220: y0 = g.uniform(0.35, 2.45)
        age = g.uniform(0.35, 1); Lg = g.uniform(0.014, 0.030); wg = g.uniform(0.0025, 0.0045)
        for rs, cs, du, dv in S_.windows(th0, y0, 0.01, Lg):
            s_ = np.clip((dv + Lg) / (2 * Lg), 0, 1)
            ww = wg * (0.15 + 0.85 * s_) / 2
            m = sstep(ww + 0.0005, ww - 0.0002, np.abs(du)) * (np.abs(dv) < Lg)
            fresh = C(92, 68, 48) if y0 < 2.5 else C(128, 116, 100)
            cc = fresh * (1 - age) + C(40, 30, 22) * age
            col[rs, cs] = col[rs, cs] * (1 - 0.7 * m[..., None]) + cc * 0.7 * m[..., None]
            hg[rs, cs] -= 1.6 * m * s_; occ[rs, cs] *= 1 - 0.25 * m; rough[rs, cs] = rough[rs, cs] * (1 - m) + 0.85 * m
    # ---- staple scars, nail holes, leftover staples and nails (posting zone 1.0 - 2.6 m)
    BRANDZ = (0.0, BRAND_Y, 0.07, 0.11); TAGZ = (0.0, TAG_Y, 0.06, 0.04)
    def clear(th0, y0):
        for tz, yz, hu, hv in (BRANDZ, TAGZ):
            if abs(_wrap(th0 - tz)) * float(prad(y0)) < hu and abs(y0 - yz) < hv: return False
        if abs(_wrap(th0 - TH_WIRE)) * float(prad(y0)) < 0.03: return False
        return True
    def dot(th0, y0, r, colr, depth, halo, hc=None):
        for rs, cs, du, dv in S_.windows(th0, y0, r * 4 + 0.004, r * 4 + 0.004):
            d = np.hypot(du, dv)
            m = sstep(r + 0.0004, r - 0.0002, d); h_ = np.exp(-(d / (r * 2.6)) ** 2) * halo * (1 - m)
            col[rs, cs] = col[rs, cs] * (1 - m[..., None]) + colr * m[..., None]
            if hc is not None: col[rs, cs] = col[rs, cs] * (1 - h_[..., None]) + hc * h_[..., None]
            hg[rs, cs] += depth * m; occ[rs, cs] *= 1 - 0.4 * m * (depth < 0)
    def bar(th0, y0, ang, L, w, colr, height, rough_v=0.55, metal_v=0.4):
        ca, sa = math.cos(ang), math.sin(ang)
        for rs, cs, du, dv in S_.windows(th0, y0, L, L):
            a = du * ca + dv * sa; b = -du * sa + dv * ca
            m = sstep(L / 2 + 0.0004, L / 2 - 0.0002, np.abs(a)) * sstep(w / 2 + 0.0003, w / 2 - 0.0001, np.abs(b))
            col[rs, cs] = col[rs, cs] * (1 - m[..., None]) + colr * m[..., None]
            hg[rs, cs] += height * m; rough[rs, cs] = rough[rs, cs] * (1 - m) + rough_v * m; met[rs, cs] = met[rs, cs] * (1 - m) + metal_v * m
    def streak(th0, y0, s, w0, L):
        for rs, cs, du, dv in S_.windows(th0, y0 - L / 2, w0 * 5 + 0.01, L / 2 + 0.02):
            down = np.clip(-dv, 0, None); ww = w0 * (1 + 2.2 * down / L)
            st = np.exp(-(du / ww) ** 2) * np.exp(-down / (0.45 * L)) * sstep(-0.004, 0.003, -dv)
            halo = np.exp(-(np.hypot(du, dv) / (w0 * 1.6)) ** 2)
            br = 0.6 + 0.4 * sstep(0.2, 0.8, (np.sin(du * 900 + dv * 140) * 0.5 + 0.5))
            a = np.clip(s * np.maximum(st * br, 0.8 * halo), 0, 1) * 0.7
            col[rs, cs] = col[rs, cs] * (1 - a[..., None]) + RUSTC * a[..., None]; rough[rs, cs] += 0.1 * a
    for i in range(170):                               # staple scars: two punctures ~11 mm apart
        th0 = g.uniform(-math.pi, math.pi); y0 = g.uniform(1.0, 2.6) if i < 140 else g.uniform(2.6, 4.2)
        if not clear(th0, y0): continue
        ang = g.normal(0, 0.35); R = float(prad(y0)); ca, sa = math.cos(ang) * 0.0055, math.sin(ang) * 0.0055
        for sgn in (-1, 1): dot(th0 + sgn * ca / R, y0 + sgn * sa, 0.0007, C(16, 12, 10), -0.8, 0.35, RUSTC * 0.9 + C(30, 20, 14) * 0.1)
        if g.uniform() < 0.25: streak(th0, y0, 0.35, 0.002, 0.05)
    for i in range(70):                                # nail holes
        th0 = g.uniform(-math.pi, math.pi); y0 = g.uniform(0.9, 2.7) if i < 55 else g.uniform(2.7, 6.0)
        if not clear(th0, y0): continue
        dot(th0, y0, g.uniform(0.0014, 0.0024), C(12, 10, 8), -1.5, 0.6, C(70, 42, 26))
        if g.uniform() < 0.5: streak(th0, y0, 0.5, 0.003, g.uniform(0.04, 0.12))
    for i in range(26):                                # staples still in the wood
        th0 = g.uniform(-math.pi, math.pi); y0 = g.uniform(1.1, 2.5)
        if not clear(th0, y0): continue
        bar(th0, y0, g.normal(0, 0.3), 0.0115, 0.0016, C(118, 104, 90) if g.uniform() < 0.5 else C(112, 64, 36), 0.55)
        streak(th0, y0, 0.55, 0.0025, g.uniform(0.04, 0.10))
    for i in range(7):                                 # old nails
        th0 = g.uniform(-math.pi, math.pi); y0 = g.uniform(1.0, 2.6)
        if not clear(th0, y0): continue
        dot(th0, y0, 0.0042, C(92, 56, 34), 1.0, 0.9, C(86, 50, 30)); streak(th0, y0, 0.8, 0.005, 0.15)
    # ---- torn flyer remnants (faded paper under rusty staples; no legible text)
    PAPER = [C(168, 158, 132), C(176, 138, 126), C(140, 150, 152), C(178, 164, 112), C(156, 158, 136), C(170, 162, 146)]
    FLY = [(-0.78, 1.62, 0.085, 0.050), (0.62, 1.95, 0.110, 0.035), (1.15, 1.48, 0.060, 0.060), (-1.42, 2.18, 0.095, 0.028),
           (2.05, 1.70, 0.070, 0.045), (-2.25, 1.38, 0.050, 0.030), (0.55, 2.42, 0.075, 0.022), (-0.45, 2.05, 0.040, 0.040),
           (2.65, 2.30, 0.065, 0.032)]
    for k, (th0, y0, w, h) in enumerate(FLY):
        pc = PAPER[k % len(PAPER)]; sd = 300 + k
        for rs, cs, du, dv in S_.windows(th0, y0, w / 2 + 0.01, h + 0.01):
            Pl = np.stack([du * 1000, dv * 1000, np.full(du.shape, k * 50.0)], -1).reshape(-1, 3)
            tear = fbm(Pl, 1 / 7.0, 3, sd).reshape(du.shape); bite = fbm(Pl, 1 / 25.0, 2, sd + 1).reshape(du.shape)
            top = h * 0.5; bot = -h * (0.15 + 0.55 * (0.5 + 0.5 * np.sin(du * 60 + k) * (0.5 + 0.5 * bite)))
            sdf = np.minimum(np.minimum(w / 2 - np.abs(du), top - dv), dv - bot) + 0.0025 * tear
            m = sstep(-0.0003, 0.0004, sdf)
            edge = sstep(0.0035, 0.0, sdf) * m
            wx = fbm(Pl, 1 / 18.0, 3, sd + 2).reshape(du.shape)
            wst = sstep(-0.3, 0.6, wx); tide = sstep(0.04, 0.0, np.abs(wx - 0.15)) * 0.5
            pcol = pc * (1 - 0.45 * wst)[..., None] + C(120, 106, 82) * 0.45 * wst[..., None]
            pcol = pcol * (1 - tide[..., None]) + C(96, 80, 60) * tide[..., None]
            pcol = pcol * (1 - 0.30 * sstep(0.2, 0.8, fbm(Pl, 1 / 1.5, 2, sd + 5).reshape(du.shape) * 0.5 + 0.5))[..., None]
            pcol = pcol * (1 - 0.45 * edge[..., None]) + C(92, 78, 60) * 0.45 * edge[..., None]
            pcol = pcol * (1 - 0.35 * sstep(-0.02, -0.08, dv - top))[..., None]
            if k % 3 != 2:                             # ghost of print: eroded bars and blobs, illegible
                gx = np.floor((du + 0.2) / 0.011); gy = np.floor((dv + 0.2) / 0.016)
                blk = (np.sin(gx * 12.9898 + gy * 78.233 + k) * 43758.5453) % 1.0
                ink = (blk > 0.55) * sstep(0.1, 0.5, fbm(Pl, 1 / 2.0, 2, sd + 3).reshape(du.shape) * 0.5 + 0.5)
                ink *= (dv < top - 0.006)
                inkc = [C(60, 50, 58), C(150, 62, 52), C(54, 62, 92)][k % 3]
                pcol = pcol * (1 - 0.45 * ink[..., None]) + inkc * 0.45 * ink[..., None]
            col[rs, cs] = col[rs, cs] * (1 - m[..., None]) + pcol * m[..., None]
            hg[rs, cs] += m * (0.35 + 0.35 * edge); rough[rs, cs] = rough[rs, cs] * (1 - m) + 0.92 * m
        R = float(prad(y0))
        for sx in ((-1, 1) if w > 0.06 else (0,)):
            ths = th0 + sx * (w / 2 - 0.010) / R; ys = y0 + h * 0.5 - 0.007
            bar(ths, ys, g.normal(0, 0.2), 0.0115, 0.0016, C(112, 70, 42), 0.6)
            streak(ths, ys - 0.001, 0.6, 0.002, 0.06)
    # ---- rust and tar runs below every fastener on the pole
    for th0, y0, s, w0, L in rust_sources_pole():
        streak(th0, y0, s, w0, L)
        for rs, cs, du, dv in S_.windows(th0, y0, w0 * 3, w0 * 3):
            t_ = np.exp(-(np.hypot(du, dv) / (w0 * 2.2)) ** 2) * 0.5
            col[rs, cs] *= (1 - t_)[..., None]; rough[rs, cs] = rough[rs, cs] * (1 - t_) + 0.3 * t_
    # ---- removed-arm ghost (only visible on the bare pole): unweathered gain, bolt holes
    yL = ARM_Y["Lower"]
    for rs, cs, du, dv in S_.windows(0.0, yL, ARM_W * 0.5, ARM_H * 0.5 + 0.004):
        m = sstep(0.004, 0.0, np.abs(du) - ARM_W * 0.42) * sstep(0.003, 0.0, np.abs(dv) - ARM_H * 0.5)
        col[rs, cs] = col[rs, cs] * (1 - 0.7 * m[..., None]) + C(86, 64, 46) * 0.7 * m[..., None]; hg[rs, cs] -= 0.4 * m
    dot(0.0, yL, 0.0085, C(10, 8, 7), -3.0, 0.7, C(80, 46, 28)); dot(0.0, yL - BRACE_DROP, 0.005, C(10, 8, 7), -3.0, 0.7, C(80, 46, 28))
    dot(math.pi, yL, 0.0085, C(10, 8, 7), -3.0, 0.7, C(80, 46, 28))
    # ---- woodpecker hole near the top, back side
    for rs, cs, du, dv in S_.windows(2.55, 7.62, 0.05, 0.05):
        d = np.hypot(du, dv * 1.15); m = sstep(0.0215, 0.0195, d); ring = sstep(0.034, 0.020, d) * (1 - m)
        col[rs, cs] = col[rs, cs] * (1 - m[..., None]) + C(8, 6, 5) * m[..., None]
        col[rs, cs] = col[rs, cs] * (1 - 0.6 * ring[..., None]) + C(150, 128, 100) * 0.6 * ring[..., None]
        hg[rs, cs] += -6 * m - 1.0 * ring; occ[rs, cs] *= 1 - 0.8 * m
    # ---- hot-stamped brand (supplier / year / species-treatment / class-length), 10 ft from the butt, street face:
    #      narrow die letters burned ~1.8 mm deep, charred darkest in the bottom, scorch halo, weathered with the pole
    img = _die_text(["HCT", "57", "SPC", "4-35"], 8.0)      # 8 px per mm
    s_mm = 8.0
    core_ = _blur(img, 4.5)                                  # bowl-shaped recess (deepest along the stroke centre)
    halo_ = _blur(img, 14.0)                                 # scorch halo ~2-3 mm
    for rs, cs, du, dv in S_.windows(0.0, BRAND_Y, 0.07, 0.11):
        x = du * 1000 * s_mm + img.shape[1] / 2; y = -dv * 1000 * s_mm + img.shape[0] / 2
        Pl = np.stack([du * 1000, dv * 1000, np.zeros(du.shape)], -1).reshape(-1, 3)
        rag = fbm(Pl, 1 / 0.9, 3, 77).reshape(du.shape); fade = sstep(-0.6, 0.5, fbm(Pl, 1 / 7.0, 2, 78).reshape(du.shape))
        gr = grain[rs, cs]; gr2 = grain2[rs, cs]
        cov = _samp(img, x, y); core = _samp(core_, x, y); hal = _samp(halo_, x, y)
        m = sstep(0.30, 0.70, _samp(_blur_c(img), x, y) + 0.22 * rag)               # irregular die edge (burr, split fibres)
        deep = np.clip(sstep(0.15, 0.80, core + 0.08 * rag), 0, 1) * m
        wear = 0.70 + 0.30 * fade                               # weathered: a little faded in patches
        char = C(48, 30, 19) * (1 - deep[..., None]) + C(13, 8, 5) * deep[..., None]
        char = char * (1 + 0.35 * gr[..., None] + 0.15 * gr2[..., None])        # grain shows through the char
        grime = sstep(0.55, 0.85, fbm(Pl, 1 / 2.5, 2, 79).reshape(du.shape) * 0.5 + 0.5) * deep * 0.45
        char = char * (1 - grime[..., None]) + C(66, 50, 36) * grime[..., None]   # recess part filled with grime
        a = m * wear * 0.92
        col[rs, cs] = col[rs, cs] * (1 - a[..., None]) + char * a[..., None]
        sc_ = np.clip(hal * 2.2 - m, 0, 1) * (0.6 + 0.4 * fade) * 0.60        # scorch: browned, darker wood round the letters
        col[rs, cs] = col[rs, cs] * (1 - sc_[..., None]) + C(30, 20, 13) * sc_[..., None]
        hg[rs, cs] += -1.8 * (0.25 * m + 0.75 * deep) * (0.85 + 0.15 * fade) + 0.25 * gr * m - 0.5 * grime
        rough[rs, cs] = rough[rs, cs] * (1 - m) + (0.88 - 0.10 * deep) * m
        occ[rs, cs] *= 1 - 0.45 * deep
    # ---- ground line: soil below grade, mud band, splash
    soilm = sstep(0.01, -0.03, YY)
    sc = SOIL * (1 + 0.12 * mid[..., None] + 0.08 * fine[..., None])
    col = col * (1 - 0.92 * soilm[..., None]) + sc * 0.92 * soilm[..., None]
    band = sstep(0.065 + 0.03 * mid, 0.0, YY) * (1 - soilm) * (0.55 + 0.45 * sstep(-0.4, 0.5, mid))
    col = col * (1 - 0.7 * band[..., None]) + C(66, 54, 40) * 0.7 * band[..., None]
    splash = sstep(0.66, 0.78, F_(1 / 5.0, 3, 71) * 0.5 + 0.5 + 0.20 * sstep(0.40, 0.0, YY) + 0.08 * fine) * sstep(0.42, 0.04, YY)
    dust = sstep(0.40, 0.0, YY) * 0.22 * (0.6 + 0.4 * sstep(-0.5, 0.5, mid))
    splash *= 0.45 + 0.3 * sstep(0.3, 0.9, fine * 0.5 + 0.5)
    col = col * (1 - (0.5 * splash + dust)[..., None]) + C(78, 66, 52) * (0.5 * splash + dust)[..., None]
    algae = sstep(0.6, 0.0, YY) * sstep(1.2, 2.6, np.abs(TH)) * sstep(0.45, 0.7, F_(1 / 20.0, 2, 72) * 0.5 + 0.5)
    col = col * (1 - 0.45 * algae[..., None]) + C(48, 56, 38) * 0.45 * algae[..., None]
    rough = np.clip(rough + 0.45 * (soilm + band + splash) * (1 - tar), 0, 1); hg += 0.5 * splash + 0.6 * soilm * fine
    # ---- molding, ground wire and staples (the meshes map onto these texels)
    dth = _wrap(TH - TH_WIRE) * R
    mold = sstep(MOLD_R * 1.03 + 0.0006, MOLD_R * 1.03, np.abs(dth)) * sstep(MOLD_TOP + 0.004, MOLD_TOP, YY)
    mg = F_(1 / 1.8, 3, 81, (1, 0.02, 1))
    mc = C(112, 102, 88) * (1 + 0.12 * mg[..., None]) * (1 - 0.25 * sstep(0.6, 1.0, np.abs(dth) / MOLD_R))[..., None]
    mc = mc * (1 - 0.6 * sstep(0.35, 0.0, YY)[..., None]) + SOIL * 0.6 * sstep(0.35, 0.0, YY)[..., None]
    col = col * (1 - mold[..., None]) + mc * mold[..., None]; hg = hg * (1 - mold) + mold * (0.3 * mg); rough = rough * (1 - mold) + 0.86 * mold
    for yn in np.arange(0.25, MOLD_TOP, 0.45):
        dot(TH_WIRE, yn, 0.0028, C(80, 48, 30), 0.4, 0.8, C(96, 56, 32)); streak(TH_WIRE, yn - 0.003, 0.6, 0.003, 0.10)
    wire = sstep(WIRE_R * 1.7, WIRE_R * 1.3, np.abs(dth)) * (YY > MOLD_TOP - 0.07) * (YY < WIRE_TOP + 0.004)
    pat = sstep(0.55, 0.75, F_(1 / 6.0, 3, 82) * 0.5 + 0.5)
    wc = C(104, 64, 40) * (1 + 0.15 * mid[..., None]); wc = wc * (1 - 0.6 * pat[..., None]) + C(86, 120, 100) * 0.6 * pat[..., None]
    col = col * (1 - wire[..., None]) + wc * wire[..., None]; rough = rough * (1 - wire) + (0.45 + 0.3 * pat) * wire
    met = met * (1 - wire) + 0.55 * (1 - pat) * wire; hg = hg * (1 - wire)
    for ys in STAPLE_YS:
        bar(TH_WIRE, ys, 0.0, 0.0115, 0.0022, C(122, 112, 100), 0.4, 0.5, 0.5)
    # ---- write (per-strip height gradients with true texel sizes)
    from textures import save
    mmy = np.array([(y1 - y0) * 1000 / (H - 2 * CPAD) for (y0, y1, x0, w) in COLS])[S_.CI]
    mmx = 2 * math.pi * R * 1000 / np.array([w - 2 * CPAD for (_, _, _, w) in COLS])[S_.CI]
    gx = np.zeros(sh); gy = np.zeros(sh)
    ok_r = (np.roll(S_.CI, -1, 1) == S_.CI) & (np.roll(S_.CI, 1, 1) == S_.CI)
    gx = np.where(ok_r, (np.roll(hg, -1, 1) - np.roll(hg, 1, 1)) * 0.5, 0) / mmx
    gy[1:-1] = (hg[2:] - hg[:-2]) * 0.5; gy /= mmy
    n = np.dstack([-gx, gy, np.ones(sh)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    names = [save(out, "T_Pole_Shaft_BC.jpg", np.clip(col, 0, 1), q=90),
             save(out, "T_Pole_Shaft_N.jpg", n * 0.5 + 0.5, q=88),
             save(out, "T_Pole_Shaft_ORM.jpg", np.dstack([np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(met, 0, 1)]), q=84,
                  size=(1024, 1024))]
    return names

# ------------------------------------------------------------------- arm + hardware atlas
ARM_CHECKS = [("top", 0.006, -1.10, -0.22, 0.0026), ("top", -0.016, 0.28, 1.08, 0.0021), ("front", 0.014, -0.95, 0.15, 0.0019),
              ("front", -0.022, 0.55, 1.20, 0.0024), ("back", 0.010, -1.20, -0.55, 0.0021), ("bottom", 0.004, -0.45, 0.42, 0.0015),
              ("top", -0.024, 1.00, 1.219, 0.0032), ("top", 0.021, -1.219, -0.98, 0.0030), ("front", 0.030, -1.219, -1.06, 0.0026),
              ("front", -0.004, 1.08, 1.219, 0.0028), ("top", 0.030, -0.40, 0.10, 0.0012), ("back", -0.030, 0.40, 1.0, 0.0016)]

def rust_sources_arm():
    hw = ARM_W / 2
    S_ = [(0.0, -0.0286, hw + 0.002, 1.0), (BRACE_X, -0.012, hw + 0.002, 0.8), (-BRACE_X, -0.012, hw + 0.002, 0.8),
          (BRACE_X, -0.020, -hw - 0.002, 0.8), (-BRACE_X, -0.020, -hw - 0.002, 0.8)]
    for x in PIN_X[2:4]: S_ += [(x + 0.026, ARM_H / 2, 0.0, 0.5), (x - 0.026, ARM_H / 2, 0.0, 0.5)]
    return S_

def bake_atlas(out):
    from textures import save
    W, H = ATLAS
    items = atlas_items()
    FP, FN, PID, ISL, parts, EDG = _raster_e(items, W, H)
    valid = PID >= 0
    px_mm = 1000.0 / layout()["d"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    Pm = P * 1000.0
    part = np.array([it.part for it in parts])[PID[idx]]; cls = np.array([it.cls for it in parts])[PID[idx]]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    low = fbm(Pm, 1 / 150.0, 3, 1); mid = fbm(Pm, 1 / 14.0, 3, 2); brk = fbm(Pm, 1 / 4.0, 4, 4) * 0.5 + 0.5
    fine = fbm(Pm, 1 / 0.8, 2, 3); lowc = fbm(Pm, 1 / 40.0, 3, 17) * 0.5 + 0.5
    ed = EDG[idx].astype(np.float64); edge = sstep(5.0, 0.4, ed)
    bc = np.tile(C(128, 128, 128), (n, 1)); rough = np.full(n, 0.7); metal = np.zeros(n); occ = np.ones(n); hgt = 0.003 * fine
    # ------------------------------------------------ crossarm: weathered, unpainted Douglas fir
    sel = cls == "arm"
    if sel.any():
        Ps = P[sel]; Pms = Pm[sel]; xs, ys, zs = Ps[:, 0], Ps[:, 1], Ps[:, 2]; Ns = N[sel]
        warp = 0.014 * fbm(Pms, 1 / 420.0, 2, 31, aniso=(0.05, 1, 1)) + 0.0025 * fbm(Pms, 1 / 50.0, 2, 32, aniso=(0.08, 1, 1))
        d = np.hypot(ys + 0.080, zs + 0.140) + warp
        rw = 0.0046 * (1 + 0.35 * fbm(np.c_[d * 1000, np.zeros_like(d), np.zeros_like(d)], 1 / 30.0, 2, 30))
        ring = (d / rw) % 1.0
        late = sstep(0.66, 0.78, ring) * sstep(1.0, 0.90, ring)
        fib = fbm(Pms, 1 / 1.1, 3, 33, aniso=(0.03, 1, 1)); fib2 = fbm(Pms, 1 / 6.0, 2, 34, aniso=(0.04, 1, 1))
        top = Ns[:, 1] > 0.6; bot = Ns[:, 1] < -0.6; endf = np.abs(Ns[:, 0]) > 0.6
        base = np.where(top[:, None], C(140, 136, 128), np.where(bot[:, None], C(104, 90, 74), C(126, 119, 108)))
        blot = sstep(0.3, 0.9, fbm(Pms, 1 / 60.0, 3, 40) * 0.5 + 0.5)
        base = base * (1 - 0.25 * blot[:, None]) + C(92, 86, 76) * 0.25 * blot[:, None]
        lw = np.where(bot[:, None], C(78, 64, 50), C(96, 90, 82))
        c_ = base * (1 - 0.75 * late[:, None]) + lw * 0.75 * late[:, None]
        c_ = c_ * (1 + 0.07 * fib[:, None] + 0.06 * fib2[:, None] + 0.04 * mid[sel][:, None])
        # end grain: darker, rings round the pith, radial checks
        if endf.any():
            ec = C(86, 76, 64) * (1 - 0.35 * late[:, None]) + C(58, 50, 42) * 0.35 * late[:, None]
            c_[endf] = ec[endf] * (1 + 0.06 * fib[endf][:, None])
        h_ = 0.45 * late - 0.15 + 0.10 * fib
        h_[endf] = 0.2 * late[endf] + 0.1 * fib[endf]
        # rain-washed dark streaks down the faces from the top edge, dirt underneath
        streaky = sstep(0.3, 0.8, fbm(Pms, 1 / 25.0, 3, 35, aniso=(1, 0.08, 1)) * 0.5 + 0.5) * (np.abs(Ns[:, 2]) > 0.6)
        c_ *= (1 - 0.18 * streaky * sstep(-ARM_H / 2, ARM_H / 2, ys))[:, None]
        r_ = 0.82 + 0.06 * fib - 0.05 * late
        # checks
        for face, co, x0, x1, w in ARM_CHECKS:
            fs = {"top": top, "bottom": bot, "front": Ns[:, 2] > 0.6, "back": Ns[:, 2] < -0.6}[face]
            cc = zs if face in ("top", "bottom") else ys
            cen = co + 0.0025 * np.sin(xs * 7.0 + co * 300) + 0.0010 * np.sin(xs * 31.0 + co * 100)
            s = np.clip((xs - x0) / (x1 - x0), 0, 1)
            taper = np.sin(math.pi * s) ** 0.6 if (abs(x1) < 1.2 and abs(x0) < 1.2) else np.where(np.abs(xs) > 1.0, s ** 0.5 if x1 > 0 else (1 - s) ** 0.5, 0)
            ww = w * taper * (0.75 + 0.25 * np.sin(xs * 53.0))
            m = fs * (xs > x0) * (xs < x1) * sstep(ww / 2 + 0.0005, ww / 2 - 0.0002, np.abs(cc - cen))
            c_ = c_ * (1 - 0.85 * m[:, None]) + C(28, 24, 20) * 0.85 * m[:, None]; h_ -= 2.0 * m; r_ = np.maximum(r_, 0.9 * m)
        for sx in (-1, 1):                              # radial end checks on the end faces
            fsel = endf & (np.sign(xs) == sx)
            ang = np.arctan2(ys + 0.080, zs + 0.140)
            for a0, w in ((0.95 + 0.1 * sx, 0.0022), (0.55, 0.0016), (1.25, 0.0014)):
                m = fsel * sstep(w / 2 / 0.15 + 0.004, w / 2 / 0.15, np.abs(ang - a0))
                c_ = c_ * (1 - 0.85 * m[:, None]) + C(24, 20, 16) * 0.85 * m[:, None]; h_ -= 1.5 * m
        # pin holes on the top face (hidden under pin collars where a pin is fitted)
        for px in PIN_X:
            dd = np.hypot(xs - px, zs); m = top * sstep(0.0195, 0.0180, dd); halo = top * sstep(0.034, 0.018, dd) * (1 - m)
            c_ = c_ * (1 - m[:, None]) + C(20, 16, 13) * m[:, None]; c_ *= (1 - 0.25 * halo)[:, None]; h_ -= 4 * m
        # lichen and bird lime on the top face, runs down the front
        lich = top * sstep(0.62, 0.75, fbm(Pms, 1 / 9.0, 3, 36) * 0.5 + 0.5) * sstep(0.2, 0.6, fbm(Pms, 1 / 120.0, 2, 37) * 0.5 + 0.5)
        c_ = c_ * (1 - 0.55 * lich[:, None]) + C(134, 142, 116) * 0.55 * lich[:, None]; h_ += 0.3 * lich
        lime = np.zeros(len(xs))
        for bx_, bz in ((-0.95, 0.01), (0.62, 0.0), (1.02, -0.01)):
            dd = np.hypot(xs - bx_, (zs - bz) * 1.2)
            spl = top * sstep(0.020, 0.004, dd * (1 + 0.5 * fbm(Pms, 1 / 3.0, 2, 38)))
            lime = np.maximum(lime, spl)
        c_ = c_ * (1 - 0.8 * lime[:, None]) + C(214, 212, 202) * 0.8 * lime[:, None]; r_ = r_ * (1 - lime) + 0.7 * lime; h_ += 0.25 * lime
        # rusty bolt stains
        rs_ = _streaks(Ps, rust_sources_arm(), w=0.006, L=0.05)
        rs_ *= 0.6 + 0.4 * sstep(0.2, 0.8, fbm(Pms, 1 / 3.0, 3, 39) * 0.5 + 0.5)
        c_ = c_ * (1 - 0.7 * rs_[:, None]) + RUSTC * 0.7 * rs_[:, None]
        # underside dirt and soot
        c_ *= (1 - 0.15 * bot)[:, None]
        bc[sel] = c_; rough[sel] = r_; metal[sel] = 0; hgt[sel] = h_; occ[sel] = 1 - 0.25 * (h_ < -1.0)
    # ------------------------------------------------ galvanised hardware (dull, white rust, red rust at edges and threads)
    for cl, rl in (("galv", 0.0), ("galvr", 0.18)):
        sel = cls == cl
        if not sel.any(): continue
        wr = sstep(0.50, 0.85, fbm(Pm, 1 / 3.0, 3, 41) * 0.5 + 0.5)
        rr = sstep(0.62 - rl, 0.92 - rl, fbm(Pm, 1 / 1.6, 3, 42) * 0.5 + 0.5 + 0.35 * edge + 0.15 * (lowc - 0.5))
        g_ = GALV * (1 + 0.10 * low[:, None] + 0.07 * mid[:, None])
        g_ = g_ * (1 - 0.35 * wr[:, None]) + C(184, 184, 176) * 0.35 * wr[:, None]
        g_ = g_ * (1 - 0.75 * rr[:, None]) + RUSTC * (0.85 + 0.2 * fine[:, None]) * 0.75 * rr[:, None]
        dirt = np.clip(0.25 * sstep(-0.2, -0.8, ny) + 0.2 * sstep(0.3, 0.9, ny) * (cl == "galv"), 0, 0.5)
        g_ = g_ * (1 - dirt[:, None]) + DIRT * dirt[:, None]
        r_ = 0.55 + 0.10 * mid + 0.25 * rr + 0.10 * wr; m_ = np.clip(0.72 - 0.55 * rr - 0.30 * wr, 0, 1)
        # boot-polished tops of the pole steps
        st = (part == "step") & (ny > 0.35) & (z > 0.02)
        g_[st] = (g_ * 0.5 + C(160, 160, 154) * 0.5)[st]; r_[st] = 0.38; m_[st] = 0.85
        bc[sel] = g_[sel]; rough[sel] = r_[sel]; metal[sel] = m_[sel]; hgt[sel] += (0.08 * rr * fine + 0.05 * wr)[sel]
        # cap: nail heads round the skirt
    sel = part == "cap"
    if sel.any():
        a_ = np.arctan2(x, z); nails = (np.abs(((a_ + math.pi) / (2 * math.pi) * 6) % 1.0 - 0.5) < 0.035) & (np.abs(y - (H_TOP - 0.045 + ROOF * z)) < 0.005)
        nails &= sel & (np.abs(ny) < 0.5)
        bc[nails] = RUSTC * 0.9; hgt[nails] += 0.6; rough[nails] = 0.8; metal[nails] = 0.2
    # ------------------------------------------------ pins
    sel = cls == "pinwood"
    if sel.any():
        a_ = np.arctan2(x, z); thr = np.sin(2 * math.pi * (y / 0.0042 + a_ / (2 * math.pi)))
        fibp = fbm(Pm, 1 / 1.0, 2, 51, aniso=(1, 0.05, 1))
        pc = C(116, 104, 88) * (1 + 0.10 * fibp[:, None] + 0.05 * mid[:, None])
        thz = (y > 0.074) & (y < 0.112)
        pc = np.where(thz[:, None], pc * (0.78 + 0.12 * thr[:, None]), pc)
        pc = pc * (1 - 0.3 * sstep(0.03, 0.0, y))[:, None]
        bc[sel] = pc[sel]; rough[sel] = 0.85; metal[sel] = 0; hgt[sel] = (0.25 * fibp + np.where(thz, 0.5 * thr, 0))[sel]
    sel = cls == "pinsteel"
    if sel.any():
        a_ = np.arctan2(x, z); thr = np.sin(2 * math.pi * (y / 0.0042 + a_ / (2 * math.pi)))
        lead = y > 0.046
        sc_ = GALV * (1 + 0.08 * mid[:, None]); rr = sstep(0.55, 0.85, fbm(Pm, 1 / 2.0, 3, 52) * 0.5 + 0.5 + 0.2 * edge)
        sc_ = sc_ * (1 - 0.7 * rr[:, None]) + RUSTC * 0.7 * rr[:, None]
        lc = C(150, 150, 146) * (0.82 + 0.10 * thr[:, None]) * (1 + 0.05 * mid[:, None])
        pc = np.where(lead[:, None], lc, sc_)
        bc[sel] = pc[sel]; rough[sel] = np.where(lead, 0.62, 0.5 + 0.3 * rr)[sel]; metal[sel] = np.where(lead, 0.6, 0.7 - 0.5 * rr)[sel]
        hgt[sel] = np.where(lead, 0.5 * thr, 0)[sel]
    # ------------------------------------------------ aluminium pole tag (embossed) and its nails
    sel = cls == "alum"
    if sel.any():
        ox = sstep(0.45, 0.8, fbm(Pm, 1 / 2.5, 3, 61) * 0.5 + 0.5)
        ac = C(166, 168, 166) * (1 + 0.06 * mid[:, None]); ac = ac * (1 - 0.35 * ox[:, None]) + C(196, 196, 190) * 0.35 * ox[:, None]
        bc[sel] = ac[sel]; rough[sel] = (0.48 + 0.2 * ox)[sel]; metal[sel] = (0.85 - 0.3 * ox)[sel]
        ts = (part == "tag") & (nz > 0.5) & (z > 0.0008)
        if ts.any():
            R_ = float(prad(TAG_Y)); u_ = np.arcsin(np.clip(x / (R_ + 0.002), -1, 1)) * (R_ + 0.002)
            big = _text_rgba(["1047"], 64, track=0.06, squeeze=0.88); small = _text_rgba(["O V T"], 64, track=0.10, squeeze=1.0)
            m = np.zeros(n)
            for img, cy_, hmm in ((big, -0.0045, 15.5), (small, 0.0125, 5.5)):
                s_ = 64 / hmm
                m = np.maximum(m, _samp(img, u_ * 1000 * s_ + img.shape[1] / 2, -(y - cy_) * 1000 * s_ + img.shape[0] / 2))
            frame = sstep(0.0011, 0.0004, np.abs(np.minimum(TAG_W / 2 - 0.0035 - np.abs(u_), TAG_H / 2 - 0.0035 - np.abs(y))))
            m = np.maximum(m, frame) * ts
            recess = ts * (1 - m)
            bc[ts] = (bc * (1 - 0.30 * recess[:, None]) + DIRT * 0.30 * recess[:, None])[ts]
            bc[ts] = (bc * (1 + 0.18 * m[:, None]))[ts]
            hgt[ts] += (0.55 * m)[ts]; rough[ts] = (rough - 0.12 * m)[ts]
    # ------------------------------------------------ write
    def img_(vals, ch):
        a = np.zeros((H, W, ch), np.float32); a[idx] = vals.reshape(n, ch); return a
    BC = _dilate(img_(np.clip(bc, 0, 1), 3), valid)
    ORM = _dilate(img_(np.c_[np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], 3), valid)
    # the arm band is a manual unwrap at ARM_PX; hardware islands at the packed density: use the finer one for gradients
    NM = _dilate(_nmap_from_height(img_(hgt, 1)[..., 0], valid, ISL, min(px_mm, 1000.0 / ARM_PX)), valid)
    return [save(out, "T_Pole_BC.jpg", BC, q=90), save(out, "T_Pole_N.jpg", NM, q=84), save(out, "T_Pole_ORM.jpg", ORM, q=84)]

# ------------------------------------------------------------------- glass
def bake_glass(out):
    from textures import save
    W, H = GLASS
    prof = np.array(INS_IN + INS_OUT, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    wt = np.where(np.arange(len(L) - 1) < len(INS_IN) - 1, 0.33, 1.0); Wc = np.r_[0, np.cumsum(np.diff(L) * wt)]; tot = Wc[-1]
    vrow = lambda i: (0.02 + 0.96 * Wc[i] / tot) * H
    rows = np.arange(H) + 0.5
    # profile height at each row (interpolated through the weighted arc)
    yrow = np.interp(rows, [vrow(i) for i in range(len(prof))], prof[:, 1]); rrow = np.interp(rows, [vrow(i) for i in range(len(prof))], prof[:, 0])
    outer = rows > vrow(len(INS_IN))
    U = (np.arange(W) + 0.5) / W
    UU, YY = np.meshgrid(U, yrow); OUT = np.repeat(outer[:, None], W, 1); RR = np.repeat(rrow[:, None], W, 1)
    P3 = np.stack([np.sin(UU * 2 * math.pi) * RR, YY, np.cos(UU * 2 * math.pi) * RR], -1).reshape(-1, 3) * 1000
    nz_ = lambda f, o, s: fbm(P3, f, o, s).reshape(H, W)
    dust = np.clip(sstep(0.060, 0.092, YY) * OUT * (0.55 + 0.45 * nz_(1 / 6.0, 3, 1)) + 0.25 * (~OUT) * sstep(0.02, 0.07, YY), 0, 1)
    groove = OUT * sstep(0.004, 0.0, np.abs(YY - INS_GROOVE)) * (0.5 + 0.5 * nz_(1 / 2.0, 2, 2))
    bc = np.ones((H, W, 3)) * 0.96
    bc = bc * (1 - 0.45 * dust[..., None]) + C(170, 158, 136) * 0.45 * dust[..., None]
    bc = bc * (1 - 0.5 * groove[..., None]) + C(96, 84, 70) * 0.5 * groove[..., None]
    rough = 0.05 + 0.50 * dust + 0.25 * groove + 0.04 * nz_(1 / 3.0, 2, 3)
    # embossing (height in mm), mould seams, drip points round the rim, wavy hand-finished glass
    hg = 0.05 * nz_(1 / 9.0, 2, 4)
    px_u = W / (2 * math.pi * 0.0428 * 1000)          # px per mm round the skirt
    px_v = 0.96 * H / (tot * 1000)
    yc = 0.0165; vc = np.interp(yc, prof[len(INS_IN):, 1], [vrow(i) for i in range(len(INS_IN), len(prof))])
    for txt, uc in (("CASTELLAN", 0.25), ("No 16  U.S.A.", 0.75)):
        img = _text_rgba([txt], 64, track=0.10, squeeze=0.9)[::-1]          # flipped: v runs up the outside
        s_mm = 64 / 5.2
        xs = (UU - uc) * W / px_u * s_mm + img.shape[1] / 2
        ys = (rows[:, None] - vc) / px_v * s_mm * np.ones((1, W)) + img.shape[0] / 2
        m = _samp(img, xs, ys) * OUT
        hg += 0.45 * m
    for us in (0.0, 0.5, 1.0):
        hg += 0.10 * sstep(0.0018, 0.0, np.abs(UU - us)) * OUT
    rim = OUT * sstep(0.006, 0.0, YY)
    hg += 0.6 * rim * (0.5 + 0.5 * np.cos(UU * 2 * math.pi * 22)) ** 4
    gx = (np.roll(hg, -1, 1) - np.roll(hg, 1, 1)) * 0.5 * px_u; gy = (np.roll(hg, -1, 0) - np.roll(hg, 1, 0)) * 0.5 * px_v
    nn = np.dstack([-gx, gy, np.ones((H, W))]); nn /= np.linalg.norm(nn, axis=2, keepdims=True)
    return [save(out, "T_Pole_Glass_BC.jpg", np.clip(bc, 0, 1), q=86, size=(512, 256)),
            save(out, "T_Pole_Glass_N.jpg", nn * 0.5 + 0.5, q=88),
            save(out, "T_Pole_Glass_ORM.jpg", np.dstack([np.ones((H, W)), np.clip(rough, 0.03, 1), np.zeros((H, W))]), q=86, size=(512, 256))]

def make_textures(out):
    _CACHE.clear()
    return bake_shaft(out) + bake_atlas(out) + bake_glass(out)

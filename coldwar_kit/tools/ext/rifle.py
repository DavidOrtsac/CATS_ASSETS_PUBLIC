"""US 7.62 mm service rifle M14, as issued 1960-62 (owner: service rifle worker).

Visual game model only: what is visible on the assembled rifle, at real proportions (overall length
1126 mm, 559 mm barrel, 679 mm sight radius). No internal mechanism beyond what shows from outside.

Frames
  Authoring frame (mm): z from the buttplate face (0) to the flash suppressor tip (1126), y = 0 on the bore
  axis, +Y up. Muzzle forward = +Z, so the shooter's RIGHT is -X (op rod handle, windage knob, selector).
  Asset frame (m): the same axes scaled to metres, origin moved to the Grip_R socket (pistol-grip wrist).

Assets
  Rifle_M14          4 LODs (first-person viewmodel / third-person / world / far), nodes, sockets, 5 hulls
  Magazine_M14       the 20-round box magazine with its top round (pickup; stands on its floorplate)
  Cartridge_762NATO  7.62x51 ball round (pickup; stands on its case head)
  Sling_M1           the cotton web sling with its keepers, in Rifle_M14 space (same transform as the rifle)

Texturing
  Metal and wood use unique atlas UVs: every part is box-projected into its own islands (per part, per
  dominant axis/sign, inner faces apart), packed at uniform texel density. make_textures() rasterises the
  LOD0 parts into the atlas and shades every texel from its 3D position, normal and surface curvature, so
  wood grain, crystalline phosphate, edge wear, handling marks and stampings are continuous across seams.
  Lower LODs reuse the same islands (same projection, clamped to the island).
  T_M14_Metal_BC/N/ORM  2048 x 2048  parkerized steel, bright wear, brass, gilding metal, markings
  T_M14_Walnut_BC/N/ORM 2048 x 2048  oil-finished walnut stock + handguard, handling, dents, cartouches
  T_M14_Webbing_BC/N    512 x 512    tileable cotton twill webbing (OD), metric UVs
All names, manufacturer, serial and inspector marks are invented.
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MAKER = "NORVALE ARMS CO."        # invented manufacturer
SERIAL = "1047362"                # invented serial
INSPECTOR = "RWK"                 # invented inspector initials
ATLAS_METAL = (2048, 2048)
ATLAS_WOOD = (2048, 2048)
GRIP = np.array((0.0, -78.0, 300.0))   # Grip_R socket in the authoring frame (mm) = asset origin

MATS = {
    "M_M14_Metal":   dict(bc="T_M14_Metal_BC.jpg", n="T_M14_Metal_N.jpg", orm="T_M14_Metal_ORM.jpg", tile=1.0,
                          rough=1.0, metal=1.0, nscale=1.0),
    "M_M14_Walnut":  dict(bc="T_M14_Walnut_BC.jpg", n="T_M14_Walnut_N.jpg", orm="T_M14_Walnut_ORM.jpg", tile=1.0,
                          rough=1.0, metal=0.0, nscale=1.0),
    "M_M14_Webbing": dict(bc="T_M14_Webbing_BC.jpg", n="T_M14_Webbing_N.jpg", tile=0.05, rough=0.93, metal=0.0, nscale=1.0,
                          gltf_ext={"KHR_materials_sheen": {"sheenColorFactor": [0.10, 0.10, 0.07], "sheenRoughnessFactor": 0.6}}),
}
MATNAME = {"metal": "M_M14_Metal", "wood": "M_M14_Walnut", "web": "M_M14_Webbing"}


# =================================================================== geometry helpers (mm)
def lz(prof, seg, x=0.0, y=0.0, sharp=40, arc=(0, 360)):
    """Lathe about an axis parallel to Z through (x, y). prof = [(r, z)] walked rear -> front with the
    outside on the right (solid: (0,z0) -> out -> forward -> (0,z1)). arc angles start at -Y toward +X."""
    return lathe(prof, seg, "M", sharp, arc=arc).xf(chain(T(x, y, 0), Rx(D(90))))

def lx(prof, seg, y=0.0, z=0.0, sharp=40):
    """Lathe about an axis parallel to X through (y, z). prof = [(r, x)] walked -X -> +X."""
    return lathe(prof, seg, "M", sharp).xf(chain(T(0, y, z), Rz(D(-90))))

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
            if cr(a, b, c) <= 1e-9: continue
            ok = True
            for p in idx:
                if p in (a, b, c): continue
                if cr(a, b, p) >= -1e-9 and cr(b, c, p) >= -1e-9 and cr(c, a, p) >= -1e-9: ok = False; break
            if ok:
                tris.append((a, b, c)); idx.pop(k); done = True; break
        if not done:  # degenerate: fan the rest
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3: tris.append(tuple(idx))
    return tris

def bevel_prof(w0, w1, b, n=2):
    if b <= 0 or n == 0: return [(0.0, w0), (0.0, w1)]
    p = [(-b + b * math.sin(t), w0 + b - b * math.cos(t)) for t in np.linspace(0, math.pi / 2, n + 1)]
    p += [(-b + b * math.cos(t), w1 - b + b * math.sin(t)) for t in np.linspace(0, math.pi / 2, n + 1)]
    return p

def pslab(poly, prof, sharp=35, csharp=40):
    """Extrude a simple polygon (u, v) along +w with an edge profile [(offset_out, w)] walked bottom -> out
    -> top. Concave outlines are fine (ear-clipped caps, mitred offsets). Output coords (u, v, w)."""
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
def ex_x(poly_zy, x0, x1, b=0.0, nb=2):
    """Extrude a side-profile polygon (z, y) across X from x0 to x1 with an edge bevel b."""
    return pslab(poly_zy, bevel_prof(x0, x1, b, nb)).xf(_MX)
def ex_y(poly_zx, y0, y1, b=0.0, nb=2):
    """Extrude a plan polygon (z, x) along Y from y0 to y1 with an edge bevel b."""
    return pslab(poly_zx, bevel_prof(y0, y1, b, nb)).xf(_MY)
def ex_z(poly_xy, z0, z1, b=0.0, nb=2):
    return pslab(poly_xy, bevel_prof(z0, z1, b, nb))

def loft(rings, caps=(True, True)):
    """Skin closed rings (list of (k,3) arrays with matching vertex order). Smooth normals, fan caps."""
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

def split_z(m, cuts):
    """Split a mesh into pieces by triangle-centroid z (normals kept, so no shading seam)."""
    cz = m.P[m.I].mean(1)[:, 2]; edges = [-1e9] + list(cuts) + [1e9]; out = []
    for a, b in zip(edges[:-1], edges[1:]):
        I = m.I[(cz >= a) & (cz < b)]; u, inv = np.unique(I.reshape(-1), return_inverse=True)
        out.append(Mesh(m.P[u], m.N[u], m.UV[u], inv.reshape(-1, 3), m.mat))
    return out

def strap_yz(path, shape):
    """Sweep a 2D section (radial r, lateral x) along a path in the YZ plane with explicit frames
    (r = in-plane normal, x = X axis), so a flat strap keeps its flats facing +-X. Flat-shaded flats,
    smooth eased corners."""
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nr = np.c_[np.zeros(n), -tg[:, 2], tg[:, 1]]          # rotate tangent 90 deg in YZ
    sh = np.asarray(shape, float); m = len(sh)
    e = np.roll(sh, -1, 0) - sh; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
    if 0.5 * np.sum(sh[:, 0] * np.roll(sh[:, 1], -1) - np.roll(sh[:, 0], -1) * sh[:, 1]) < 0: en = -en
    vn = en + np.roll(en, 1, 0); vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    X = np.array((1.0, 0, 0))
    P = (path[:, None, :] + nr[:, None, :] * sh[None, :, 0:1] + X[None, None, :] * sh[None, :, 1:2]).reshape(-1, 3)
    N = (nr[:, None, :] * vn[None, :, 0:1] + X[None, None, :] * vn[None, :, 1:2]).reshape(-1, 3)
    I = []
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            I += [(a, b, d), (a, d, c)]
    parts = [fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M"))]
    for i, sgn in ((0, -1), (n - 1, 1)):
        ring = P[i * m:(i + 1) * m]; cp = np.vstack([ring.mean(0), ring])
        parts.append(fix_winding(Mesh(cp, np.tile(tg[i] * sgn, (len(cp), 1)), np.zeros((len(cp), 2)), [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)], "M")))
    return merge(parts)

def ring_tube(path, r, seg, closed=False):
    """Round wire along a path (swivel loops)."""
    path = np.asarray(path, float)
    if closed: path = np.vstack([path, path[:1]])
    m = tube(path, r, seg, "M", caps=(not closed, not closed))
    return m

def knurl(m, axis, r_min, teeth, depth):
    """Scallop the radius of vertices beyond r_min around a lathe axis (0 = X, 2 = Z) -> knurled knob."""
    a, b = [k for k in range(3) if k != axis]
    c = np.array([m.P[:, a].mean(), m.P[:, b].mean()])
    u = m.P[:, a] - c[0]; v = m.P[:, b] - c[1]; r = np.hypot(u, v); th = np.arctan2(v, u)
    sel = r >= r_min - 1e-6
    f = 1 - depth * (0.5 + 0.5 * np.cos(teeth * th)) ** 2
    m.P[sel, a] = c[0] + u[sel] * f[sel]; m.P[sel, b] = c[1] + v[sel] * f[sel]
    return weld_normals(m, 1e-4, keep_sharp=50)

def sector(r0, r1, a0, a1, n):
    """Annular sector outline in (x, y); angles in degrees from -Y toward +X (matches lz arcs)."""
    out = [(r1 * math.sin(D(a)), -r1 * math.cos(D(a))) for a in np.linspace(a0, a1, n + 1)]
    inn = [(r0 * math.sin(D(a)), -r0 * math.cos(D(a))) for a in np.linspace(a1, a0, n + 1)]
    return out + inn

def smooth_table(tab, z, it=2):
    p = np.asarray(tab, float)
    from assets import chaikin
    c = chaikin(p, it)
    return np.interp(z, c[:, 0], c[:, 1])


# =================================================================== the rifle (authoring frame, mm)
class It:
    """One part: mesh in the authoring frame + its texturing/hierarchy data."""
    __slots__ = ("m", "part", "mat", "node", "cls", "dens", "grp")
    def __init__(s, m, part, mat="metal", node=None, cls="park", dens=1.0, grp="rifle"):
        s.m, s.part, s.mat, s.node, s.cls, s.dens, s.grp = m, part, mat, node, cls, dens, grp

# stock outline tables (z, value)  -- side profile and widths
ST_TOP = [(4, -25), (60, -23), (200, -16.5), (290, -11.5), (322, -9.5), (345, -6.5), (360, -5), (575, -5), (600, -6.5), (850, -8.5), (876, -10)]
ST_BOT = [(4, -161), (60, -150), (150, -133), (225, -116), (255, -117), (280, -119), (296, -115), (308, -104), (317, -88),
          (323, -71), (329, -59), (337, -52), (350, -50), (512, -50), (530, -43), (565, -37.5), (700, -35), (850, -31), (876, -29)]
ST_WT = [(4, 19.0), (200, 18.0), (290, 18.0), (325, 19.5), (348, 23.5), (560, 23.5), (610, 21.5), (850, 19), (876, 17)]
ST_WB = [(4, 21.5), (150, 20), (235, 17.5), (285, 17.0), (320, 17.5), (348, 21.5), (515, 21.5), (565, 20.5), (850, 17), (876, 15)]
ST_E = [(4, 2.7), (200, 2.5), (280, 2.2), (320, 2.4), (350, 3.4), (560, 3.4), (620, 2.8), (876, 2.6)]
REC_Z0, REC_Z1, RING_Z0 = 345.0, 578.0, 525.0
MAG_Z0, MAG_Z1, MAG_Y0, MAG_Y1 = 418.0, 500.0, -148.0, -20.0
SIGHT_Y = 30.0
RS_Z, FS_Z = 386.0, 1063.0     # rear aperture / front blade: 677 mm sight radius

def st(tab, z, it=2): return smooth_table(tab, z, it)

# corner radius as a fraction of the half width (1 = fully round), and side fullness (mm)
ST_RT = [(4, 0.80), (200, 0.85), (255, 1.0), (318, 1.0), (340, 0.75), (352, 0.5), (570, 0.5), (620, 0.75), (876, 0.8)]
ST_RB = [(4, 0.70), (200, 0.85), (245, 1.0), (330, 1.0), (345, 0.6), (515, 0.6), (560, 0.95), (876, 1.0)]
ST_BUL = [(4, 3.0), (200, 2.6), (280, 2.2), (330, 1.5), (350, 0.6), (570, 0.6), (620, 1.6), (876, 1.2)]

def stock_ring(z, k):
    """Stock section at z: rounded rectangle (top half width wt, bottom wb) with generous corner radii
    and gently convex sides, resampled to k points by arc length (start mid right side, CCW)."""
    yt, yb = float(st(ST_TOP, z)), float(st(ST_BOT, z))
    wt, wb = float(st(ST_WT, z)), float(st(ST_WB, z))
    h = yt - yb
    rt = min(float(st(ST_RT, z)) * wt, 0.48 * h); rb = min(float(st(ST_RB, z)) * wb, 0.48 * h)
    bul = float(st(ST_BUL, z))
    pts = []
    na = 24
    # right side, bottom -> top (convex bulge)
    for u in np.linspace(0, 1, 12, endpoint=False):
        y = yb + rb + (yt - rt - yb - rb) * u
        x = wb + (wt - wb) * u + bul * math.sin(math.pi * u)
        pts.append((x, y))
    for a in np.linspace(0, 90, na, endpoint=False):          # top right corner
        pts.append((wt - rt + rt * math.cos(D(a)), yt - rt + rt * math.sin(D(a))))
    for a in np.linspace(90, 180, na, endpoint=False):        # top left
        pts.append((-wt + rt + rt * math.cos(D(a)), yt - rt + rt * math.sin(D(a))))
    for u in np.linspace(0, 1, 12, endpoint=False):           # left side, top -> bottom
        y = yt - rt - (yt - rt - yb - rb) * u
        x = -(wt + (wb - wt) * u + bul * math.sin(math.pi * u))
        pts.append((x, y))
    for a in np.linspace(180, 270, na, endpoint=False):       # bottom left
        pts.append((-wb + rb + rb * math.cos(D(a)), yb + rb + rb * math.sin(D(a))))
    for a in np.linspace(270, 360, na, endpoint=False):       # bottom right
        pts.append((wb - rb + rb * math.cos(D(a)), yb + rb + rb * math.sin(D(a))))
    Pp = np.array(pts); Pp = np.vstack([Pp[6:], Pp[:6]])     # start at mid right side
    seg = np.linalg.norm(np.diff(np.vstack([Pp, Pp[:1]]), axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
    tt = (np.arange(k) + 0.5) / k * cs[-1]
    closed = np.vstack([Pp, Pp[:1]])
    x = np.interp(tt, cs, closed[:, 0]); y = np.interp(tt, cs, closed[:, 1])
    return np.c_[x, y, np.full(k, z)]

def stock_zs(q):
    sp = Lq(q, 12, 30, 60, 110); spg = Lq(q, 5, 12, 24, 45)
    z = list(np.arange(4, 877, sp)) + list(np.arange(222, 345, spg)) + [4, 5.5, 7, 870, 873, 876]
    z += [c[0] for c in ST_BOT if q < 2]
    z = np.unique(np.round(np.clip(z, 4, 876), 1))
    keep = [z[0]]
    for v in z[1:]:
        if v - keep[-1] >= Lq(q, 1.2, 2.5, 8, 20) or v == z[-1]: keep.append(v)
    return np.array(keep)

def op_handle(q):
    """M14 operating-rod handle: a thumb piece that leaves the rod sideways, sweeps back and ends in a
    rounded knob. Lofted from rounded-rectangle sections along its centre line (right side, -X)."""
    k = Lq(q, 16, 8, 6, 4)
    spine = np.array([(-22.0, 7.0, 505.0), (-27.0, 7.2, 501.5), (-31.5, 7.4, 497.0), (-35.0, 7.6, 492.5), (-37.0, 7.8, 489.5)])
    hz = [9.0, 8.6, 8.2, 8.0, 7.2]      # half height (y)
    hw = [8.5, 7.0, 6.0, 5.6, 4.0]      # half width (along the rod)
    t = np.linspace(0, 2 * np.pi, k, endpoint=False) + np.pi / k
    rings = []
    for i, c in enumerate(spine):
        d = spine[min(i + 1, 4)] - spine[max(i - 1, 0)]; d /= np.linalg.norm(d)
        a = np.cross(d, (0, 1, 0)); a /= np.linalg.norm(a)
        e = 3.2
        u = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / e); v = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / e)
        rings.append(c[None] + a[None] * (hw[i] * u)[:, None] + np.array((0, 1.0, 0))[None] * (hz[i] * v)[:, None])
    tip = spine[-1] + (spine[-1] - spine[-2]) / np.linalg.norm(spine[-1] - spine[-2]) * 1.6
    rings.append((rings[-1] - spine[-1]) * 0.55 + tip)
    return loft(rings)

def build_parts(q):
    """All parts of the rifle family at LOD q (authoring frame, mm). Returns [It]."""
    L = []
    def add(m, part, mat="metal", node=None, cls="park", dens=1.0, grp="rifle"):
        L.append(It(m, part, mat, node, cls, dens, grp)); return m
    hi = q == 0; mid = q <= 1; lo3 = q >= 3
    sg = lambda a, b, c, d: Lq(q, a, b, c, d)
    bev = lambda b: Lq(q, b, b * 0.8, 0, 0)

    # ---------------------------------------------------------------- stock (walnut, one piece)
    k = sg(27, 12, 10, 6)
    rings = [stock_ring(z, k) for z in stock_zs(q)]
    for sub, nm in zip(split_z(loft(rings), (338.0, 606.0)), ("stock_butt", "stock_mid", "stock_fore")):
        add(sub, nm, "wood", cls="wood")
    # rear handguard (walnut) over the barrel, receiver ring to front band
    kh = sg(22, 10, 8, 5)
    def hg_ring(z):
        hw = float(np.interp(z, [582, 600, 845, 862], [16.5, 18.0, 17.0, 15.5]))
        top = float(np.interp(z, [582, 592, 850, 862], [12.5, 16.5, 16.0, 14.5]))
        yb = -6.0
        t = np.linspace(0, np.pi, kh)
        e = 2.6
        x = hw * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / e)
        y = yb + (top - yb) * np.abs(np.sin(t)) ** (2 / e)
        arch = np.c_[x, y]
        return np.c_[arch[:, 0], arch[:, 1], np.full(len(arch), z)]
    hz = np.unique(np.r_[np.linspace(582, 862, sg(16, 6, 4, 2)), [583.5, 586, 589, 859, 861]] if q < 2 else np.linspace(582, 862, sg(16, 6, 4, 2)))
    add(loft([hg_ring(z) for z in hz]), "handguard", "wood", cls="wood")

    # ---------------------------------------------------------------- buttplate (hinged trap door, shoulder rest)
    ring0 = stock_ring(5.5, sg(40, 18, 10, 6))[:, :2]
    bp = ex_z(ring0 * 1.012, 0.0, 6.2, bev(1.0), 2)
    add(bp, "buttplate", cls="park")
    if q <= 2:
        # top tang running onto the comb
        tang = [(0, -11.5), (0, 11.5), (22, 9.5), (29, 6), (29, -6), (22, -9.5)]
        tm = ex_y(tang, -1.1, 0.0, bev(0.5), 1)
        ytop0 = float(st(ST_TOP, 5)); ytop1 = float(st(ST_TOP, 30))
        ang = math.atan2(ytop1 - ytop0, 25)
        add(tm.xf(chain(T(0, ytop0 + 0.55, 1.0), Rx(-ang))), "bp_tang", cls="park")
    trap = None
    if q <= 2:
        trap = ex_z([(-10.5, -118), (10.5, -118), (11.5, -116), (11.5, -78), (10.5, -76), (-10.5, -76), (-11.5, -78), (-11.5, -116)],
                    -0.7, 0.4, Lq(q, 0.35, 0, 0, 0), 1)
        add(trap, "bp_trap", node="ButtplateTrap", cls="park")
        if q <= 1:  # hinged shoulder rest, folded, and its hinge knuckle
            sr = ex_z([(-13, -70), (13, -70), (14, -66), (14, -38), (12, -33), (-12, -33), (-14, -38), (-14, -66)], -0.6, 0.4, Lq(q, 0.3, 0), 1)
            add(sr, "bp_rest", cls="park")
            add(lz([(0.01, -15), (1.6, -15), (1.6, 15), (0.01, 15)], sg(10, 6, 4, 4)).xf(chain(T(0, -71.5, -0.6), Ry(D(90)))), "bp_hinge", cls="park")

    # ---------------------------------------------------------------- receiver
    rb = Lq(q, 1.2, 0, 0, 0)
    for sx in (-1, 1):   # side walls of the bolt way
        add(bx(min(9 * sx, 16 * sx), max(9 * sx, 16 * sx), -16, 11, REC_Z0, RING_Z0 + 1, rb, sg(2, 1, 0, 0)), "rcv_side_" + ("L" if sx > 0 else "R"))
    if q <= 1:
        add(bx(-9.2, 9.2, -16, -12, REC_Z0, MAG_Z0 - 1), "rcv_floor", dens=0.4)
        add(bx(-9.2, 9.2, -16, -12, MAG_Z1 + 1, REC_Z1 - 2), "rcv_floor", dens=0.4)
    # rear bridge with the heel (markings on its top flat)
    bridge = [(REC_Z0, -6), (REC_Z0, 11.0), (REC_Z0 + 1.6, 14.6), (REC_Z0 + 4.0, 16), (414, 16), (416, 13.5), (416, -6)]
    add(ex_x(bridge, -16, 16, Lq(q, 1.4, 1.0, 0, 0), sg(3, 1, 0, 0)), "rcv_bridge", dens={3: 2.6})
    # receiver ring around the chamber
    add(lz([(14.8, RING_Z0), (16.2, RING_Z0), (16.2, REC_Z1 - 2.5), (15.6, REC_Z1 - 0.6), (14.6, REC_Z1), (14.2, REC_Z1)] if q < 2 else
           [(14.8, RING_Z0), (16.2, RING_Z0), (16.2, REC_Z1), (0.01, REC_Z1)], sg(32, 16, 8, 6)), "rcv_ring")
    if q <= 2:
        # op rod rail on the right, bolt stop / clip guide on the left
        add(bx(-19.5, -15.5, 1.0, 7.0, 398, RING_Z0 + 2, Lq(q, 0.8, 0, 0, 0), 1), "rcv_rail")
    if q <= 1:
        add(bx(15.6, 17.6, -2, 6, 466, 494, Lq(q, 0.7, 0), 1), "rcv_boltstop")
        add(lx([(0.01, 17.4), (2.2, 17.4), (2.2, 19.0), (0.01, 19.0)], sg(12, 8, 6, 6), y=2, z=470), "rcv_boltstop")
        for sx in (-1, 1):   # stripper clip guide
            add(bx(sx * 4.6 - 1.3, sx * 4.6 + 1.3, 15.5, 26, 407.5, 414.5, Lq(q, 0.5, 0), 1), "rcv_clipguide")
        add(bx(-6.6, 6.6, 15.5, 18.5, 407.5, 414.5, Lq(q, 0.5, 0), 1), "rcv_clipguide")
        # hammer / bolt way behind the bolt (dark gap)
        add(bx(-8.8, 8.8, -12, 4, 416, 431), "rcv_inner", cls="dark")

    # ---------------------------------------------------------------- rear sight (aperture, ears, knobs)
    if not lo3: add(bx(-11.5, 11.5, 15.4, 20.5, 368, 404, Lq(q, 0.8, 0, 0, 0), 1), "rs_base")
    ear = [(370, 20), (370, 31), (373, 38.5), (377, 42), (395.5, 42), (400, 38.5), (403, 31), (403, 20)]
    if not lo3:
        for sx in (-1, 1):
            add(ex_x(ear, min(7 * sx, 10.2 * sx), max(7 * sx, 10.2 * sx), Lq(q, 0.6, 0, 0, 0), sg(2, 1, 0, 0)), "rs_ears")
    else:
        add(bx(-10.2, 10.2, 20, 42, 369, 403), "rs_ears")
    ap = []
    if q <= 2:
        ap.append(add(lz([(0.9, RS_Z - 1.4), (5.6, RS_Z - 1.4), (6.0, RS_Z - 1.0), (6.0, RS_Z + 1.0), (5.6, RS_Z + 1.4), (0.9, RS_Z + 1.4), (0.9, RS_Z - 1.4)]
                         if q < 1 else [(0.01, RS_Z - 1.4), (6.0, RS_Z - 1.4), (6.0, RS_Z + 1.4), (0.01, RS_Z + 1.4)], sg(28, 10, 6, 6), y=SIGHT_Y),
                      "rs_aperture", node="RearSightAperture"))
        ap.append(add(bx(-5.5, 5.5, 20.5, SIGHT_Y - 4.5, RS_Z - 1.4, RS_Z + 1.4, Lq(q, 0.4, 0, 0, 0), 1), "rs_aperture", node="RearSightAperture"))
    if q <= 1:
        # elevation knob (left, +X) and windage knob (right, -X), knurled
        ek = lx([(0.01, 16.0), (4.5, 16.0), (4.5, 17.2), (8.6, 17.4), (9.2, 18.0), (9.2, 23.0), (8.6, 23.6), (5.0, 24.0), (0.01, 24.0)], sg(40, 12, 10, 6), y=24, z=RS_Z - 2)
        if q == 0: ek = knurl(ek, 0, 9.0, 30, 0.10)
        add(ek, "rs_eknob", dens=Lq(q, 1.4, 1, 1, 1))
        wk = lx([(0.01, -21.5), (4.8, -21.5), (6.4, -21.0), (6.4, -17.6), (4.0, -17.2), (4.0, -16.0), (0.01, -16.0)], sg(32, 10, 10, 6), y=24, z=RS_Z - 2)
        if q == 0: wk = knurl(wk, 0, 6.3, 24, 0.10)
        add(wk, "rs_wknob", dens=Lq(q, 1.4, 1, 1, 1))

    # ---------------------------------------------------------------- selector (right side, locked shaft)
    if q <= 1:
        sel = [add(lx([(0.01, -19.4), (4.4, -19.4), (5.0, -18.6), (5.0, -16.0), (0.01, -16.0)] if q < 1 else [(0.01, -19.4), (5.0, -19.4), (5.0, -16.0), (0.01, -16.0)],
                      sg(24, 10, 6, 6), y=4.0, z=392), "selector", node="Selector")]
        if q <= 1:
            sel.append(add(ex_x([(388.5, 4), (388.5, 13.5), (390, 15), (394, 15), (395.5, 13.5), (395.5, 4)], -21.2, -18.6, Lq(q, 0.5, 0), 1), "selector", node="Selector"))

    # ---------------------------------------------------------------- bolt (node Bolt) with roller
    bolt = [] if lo3 else [add(lz([(0.01, 431), (7.5, 431), (9.0, 433), (9.0, 517.5), (8.0, 519), (0.01, 519)] if q < 2 else [(0.01, 431), (9.0, 431), (9.0, 519), (0.01, 519)],
                                  sg(24, 12, 6, 6)), "bolt", node="Bolt", cls="bolt")]
    if q <= 2:
        bolt.append(add(bx(-12.0, -8.0, -1.0, 7.0, 503, 516, Lq(q, 0.6, 0, 0, 0), 1), "bolt_lug", node="Bolt", cls="bolt"))
        bolt.append(add(bx(8.0, 11.0, -1.0, 7.0, 503, 516, Lq(q, 0.6, 0, 0, 0), 1), "bolt_lug", node="Bolt", cls="bolt"))
    if q <= 1:
        bolt.append(add(lx([(0.01, -16.2), (3.4, -16.2), (3.7, -15.8), (3.7, -12.4), (3.4, -12.0), (0.01, -12.0)], sg(18, 10, 6, 6), y=5.5, z=509.5), "bolt_roller", node="Bolt", cls="bright"))
        bolt.append(add(bx(-10.2, -8.4, -3.0, 3.0, 492, 518.5, 0.4, 1), "bolt_extractor", node="Bolt", cls="bolt"))
        bolt.append(add(bx(-3.5, 3.5, 6.5, 9.6, 440, 500, 0.6, 1), "bolt_top", node="Bolt", cls="bolt"))

    # ---------------------------------------------------------------- operating rod (node OpRod) and handle
    oprod = []
    hump = [(466, 1.0), (466, 9.0), (470, 13.5), (518, 13.5), (524, 10.0), (540, 8.0), (600, 7.0), (600, 1.0)]
    oprod.append(add(ex_x(hump, -24.0, -17.0, Lq(q, 1.0, 0, 0, 0), 1), "oprod_rear", node="OpRod", cls="oprod"))
    if lo3: oprod.append(add(bx(-36, -21, 3, 12, 489, 505), "oprod_handle", node="OpRod", cls="oprod"))
    else: oprod.append(add(op_handle(q), "oprod_handle", node="OpRod", cls="oprod", dens=Lq(q, 1.5, 1, 1, 1)))
    if q <= 1:
        path = np.array([(-20.5, 4.0, 595), (-20.0, 3.0, 612), (-15.0, 0.5, 640), (-11.0, -4.0, 700), (-8.0, -10.0, 790), (-3.0, -17.0, 850), (0.0, -20.5, 878)])
        from assets import chaikin
        path = chaikin(path, 2)
        if q == 1: path = path[::2]
        oprod.append(add(tube(path, 4.2, sg(10, 5, 5, 5), "M"), "oprod_body", node="OpRod", cls="oprod", dens=0.45))

    # ---------------------------------------------------------------- barrel, gas system, front band, ferrule
    add(lz([(0.01, 519), (15.0, 519), (15.0, 560), (14.0, 578), (12.4, 600), (11.0, 650), (10.5, 870), (10.4, 900), (0.01, 900)],
           sg(20, 10, 8, 6)), "barrel_hidden", dens=0.25) if q <= 1 else None
    add(lz([(0.01, 900) if q <= 1 else (0.01, 860), (10.4, 900), (10.0, 1000), (9.7, 1050), (0.01, 1050)] if q < 3 else [(0.01, 900), (10.2, 900), (9.7, 1050), (0.01, 1050)],
           sg(28, 14, 8, 6)), "barrel")
    gs = sg(28, 14, 8, 6)
    if not lo3:
        add(lz([(0.01, 871), (13.0, 871), (14.5, 873), (14.5, 960.5), (13.5, 962), (0.01, 962)] if q < 2 else [(0.01, 871), (14.5, 871), (14.5, 962), (0.01, 962)], gs), "gas_sleeve")
        add(lz([(0.01, 872), (9.0, 872), (10.5, 874), (10.5, 960), (9.5, 962), (0.01, 962)] if q < 2 else [(0.01, 872), (10.5, 872), (10.5, 962), (0.01, 962)], gs, y=-21.0), "gas_tube")
        add(bx(-8.5, 8.5, -21, -6, 874, 960, Lq(q, 1.0, 0, 0, 0), 1), "gas_web")
    else:
        add(bx(-14.5, 14.5, -31.5, 14.5, 871, 962), "gas_sleeve")
    if q <= 1:
        add(lz([(0.01, 961), (7.6, 961), (8.4, 962), (8.4, 970), (7.6, 971.5), (0.01, 971.5)], sg(6, 6, 6, 6), y=-21.0), "gas_plug")
        add(lz([(0.01, 962), (12.0, 962), (13.0, 963), (13.0, 973), (12.0, 975), (0.01, 975)], gs), "gas_lock")
        add(bx(-6.5, 6.5, -15, -6, 962, 974, Lq(q, 0.8, 0, 0, 0), 1), "gas_lock")
    # bayonet lug under the front of the gas cylinder
    if q <= 1:
        add(ex_x([(934, -29), (934, -36.5), (936, -38.5), (961, -38.5), (961, -29)], -3.6, 3.6, Lq(q, 0.5, 0, 0, 0), 1), "baylug")
        add(ex_x([(938, -36.5), (938, -41.5), (959, -41.5), (961, -39.5), (961, -36.5)], -6.2, 6.2, Lq(q, 0.5, 0, 0, 0), 1), "baylug")
    # front band (over the handguard nose) and stock ferrule
    if not lo3:
        add(lz([(15.9, 855), (17.3, 855), (17.5, 856), (17.5, 867), (17.3, 868), (15.9, 868), (15.9, 855)], sg(30, 14, 6, 6), arc=(66, 294)), "fband")
    fr = [stock_ring(z, k) for z in (852, 860, 873, 876.5)]
    for i, s_ in enumerate((1.0, 1.045, 1.045, 0.93)):
        c = fr[i].mean(0); fr[i] = (fr[i] - c) * (s_, s_, 1) + c
    fr[0][:, 2] = 852; fr[1][:, 2] = 853.2
    if not lo3: add(loft(fr), "ferrule")
    # front sling swivel on the gas cylinder
    if q <= 2: add(bx(-5.5, 5.5, -37.5, -30.5, 877, 893, Lq(q, 0.8, 0, 0, 0), 1), "fsw_mount")
    FSW = np.array((0.0, -35.5, 885.0)); RSW_Z = 158.0
    RSW = np.array((0.0, float(st(ST_BOT, RSW_Z)) - 4.0, RSW_Z))

    def swivel(pin, ang, inner_w=35.0, drop=17.0, wr=2.0):
        hw = inner_w / 2 + wr
        nseg = sg(3, 1, 0, 0)
        cr = 4.5
        pts = [(hw, 0.0), (hw, -drop + cr)]
        pts += [(hw - cr + cr * math.cos(D(a)), -drop + cr + cr * math.sin(D(a))) for a in np.linspace(0, -90, nseg + 2)[1:]]
        pts += [(-hw + cr + cr * math.cos(D(a)), -drop + cr + cr * math.sin(D(a))) for a in np.linspace(-90, -180, nseg + 2)]
        pts += [(-hw, 0.0)]
        P3 = np.array([(x, y, 0.0) for x, y in pts])
        m = ring_tube(P3 if q < 3 else P3[[0, 1, len(P3) - 2, len(P3) - 1]], wr, sg(8, 5, 4, 3), closed=True)
        pin_m = lx([(0.01, -hw - 2.2), (2.6, -hw - 2.2), (2.6, hw + 2.2), (0.01, hw + 2.2)], sg(12, 8, 6, 4))
        M = chain(T(*pin), Rx(D(ang)))
        bar = np.array((0.0, -drop + wr * 0.2, 0.0, 1.0))
        return m.xf(M), pin_m.xf(T(*pin)), (M @ bar)[:3]
    fsw, fpin, FBAR = swivel(FSW, 38)
    add(fsw, "fswivel")
    if q <= 1: add(fpin, "fswivel")
    # rear swivel on the butt (plate + loop)
    if q <= 2:
        a_r = math.atan2(float(st(ST_BOT, RSW_Z + 20) - st(ST_BOT, RSW_Z - 20)), 40)
        plate = bx(-7.5, 7.5, -1.4, 0.4, -19, 19, Lq(q, 0.5, 0, 0, 0), 1)
        add(plate.xf(chain(T(0, float(st(ST_BOT, RSW_Z)), RSW_Z), Rx(-a_r))), "rsw_mount")
        add(bx(-4.5, 4.5, -4.5, 0.0, -6, 6, Lq(q, 0.6, 0, 0, 0), 1).xf(chain(T(0, float(st(ST_BOT, RSW_Z)) - 1.0, RSW_Z), Rx(-a_r))), "rsw_mount")
    rsw, rpin, RBAR = swivel(RSW, -42, drop=16.0)
    add(rsw, "rswivel")
    if q <= 1: add(rpin, "rswivel")

    # ---------------------------------------------------------------- muzzle: castle nut, flash suppressor, front sight
    if not lo3: add(lz([(9.6, 1037.5), (11.4, 1037.5), (12.1, 1038.3), (12.1, 1047.4), (11.4, 1048.2), (9.6, 1048.2)] if q < 2 else [(9.6, 1037.5), (12.1, 1037.5), (12.1, 1048.2), (9.6, 1048.2)], sg(30, 14, 8, 6)), "castnut")
    fs_n = sg(36, 12, 8, 6)
    if q <= 1:
        add(lz([(6.0, 1046), (11.0, 1046), (12.4, 1047.4), (12.6, 1049), (12.6, 1077.5), (12.0, 1079.5), (11.4, 1080), (9.0, 1080), (9.0, 1078),
                (4.2, 1078), (4.2, 1060), (0.01, 1060)], fs_n), "fsupp")
    else:
        add(lz([(0.01, 1046), (12.6, 1046), (12.6, 1080), (0.01, 1080)] if q == 2 else [(0.01, 1046), (12.4, 1046), (11.6, 1126), (0.01, 1126)], fs_n), "fsupp")
    if q <= 1:
        n_arc = Lq(q, 6, 2, 2, 1)
        for i in range(5):
            a0 = i * 72 - 25 + (0 if q < 2 else 0); a1 = i * 72 + 25
            prong = ex_z(sector(9.0, 11.4, a0, a1, n_arc), 1080, 1116.5, Lq(q, 0.45, 0, 0, 0), 1)
            add(prong, "fsupp_prong")
        add(lz([(9.0, 1116), (11.4, 1116), (11.4, 1124.6), (10.8, 1126), (9.6, 1126), (9.0, 1125.4), (9.0, 1116)], fs_n), "fsupp_ring")
    elif q == 2:
        add(lz([(0.01, 1080), (11.4, 1080), (11.4, 1126), (4.0, 1126), (4.0, 1118), (0.01, 1118)], fs_n), "fsupp_ring")
    # front sight: base, protective ears, blade
    add(bx(-6.2, 6.2, 9.5, 16.5, 1052, 1073, Lq(q, 0.8, 0, 0, 0), 1), "fs_base")
    if q <= 1:
        fear = [(1055, 16), (1055, 24.5), (1058, 28.6), (1068, 28.6), (1071, 24.5), (1071, 16)]
        for sx in (-1, 1):
            add(ex_x(fear, min(3.4 * sx, 5.6 * sx), max(3.4 * sx, 5.6 * sx), Lq(q, 0.45, 0, 0, 0), 1), "fs_ears")
    blade = [(1059.5, 16), (1060.8, SIGHT_Y + 0.4), (1065.0, SIGHT_Y + 0.4), (1067.0, 16)]
    if not lo3: add(ex_x(blade, -1.05, 1.05, Lq(q, 0.2, 0, 0, 0), 1), "fs_blade")
    else: add(bx(-2.5, 2.5, 12, SIGHT_Y, 1058, 1068), "fs_blade")

    # ---------------------------------------------------------------- trigger guard, trigger, safety, magazine latch
    gpath = np.array([(0, -50, 327.0), (0, -58, 328.5), (0, -69, 332.5), (0, -78, 340), (0, -82.5, 352), (0, -83, 372), (0, -80.5, 390), (0, -73, 401),
                      (0, -62, 406.0), (0, -50, 407.0)])
    from assets import chaikin
    gpath = chaikin(gpath, Lq(q, 2, 1, 0, 0))
    def rrect(w, h, r, n):
        pts = []
        for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
            for kk in range(n + 1):
                a = D(a0 + 90 * kk / max(n, 1)); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return pts if n > 0 else [(w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)]
    if q == 3: gpath = gpath[::2]
    add(strap_yz(gpath, rrect(4.6, 10.8, Lq(q, 1.0, 0.9, 0.9, 0.9), Lq(q, 2, 0, 0, 0))), "tguard")
    if q <= 1:   # latch tab at the rear of the guard
        add(ex_x([(322, -50), (322, -54), (325, -57.5), (331, -58), (331, -50)], -5.8, 5.8, 0.5, 1), "tguard")
    if q <= 2:
        tpath = chaikin(np.array([(0, -46, 357.5), (0, -56, 356.5), (0, -64, 353.5), (0, -70, 349.5), (0, -72.5, 346.5)]), Lq(q, 2, 1, 0, 0))
        trig = add(strap_yz(tpath, rrect(4.0, 6.6, 1.0, Lq(q, 2, 0, 0, 0))), "trigger", node="Trigger", cls="trigger")
        saf = add(ex_x([(392.5, -50), (392.5, -56.5), (394.5, -59), (399, -59.5), (403.5, -57), (403.5, -50)], -4.8, 4.8, Lq(q, 0.6, 0, 0, 0), 1),
                  "safety", node="Safety", cls="trigger")
        add(bx(-6.5, 6.5, -57.5, -49, 408, 416.5, Lq(q, 0.8, 0, 0, 0), 1), "maglatch")

    # ---------------------------------------------------------------- magazine (node Magazine) with the top round
    mg = "mag"
    mb = add(bx(-13.5, 13.5, MAG_Y0, MAG_Y1, MAG_Z0, MAG_Z1, Lq(q, 2.0, 1.6, 0, 0), sg(2, 1, 0, 0)), "mag_body", node="Magazine", grp=mg)
    add(bx(-15.2, 15.2, MAG_Y0 - 4.2, MAG_Y0 - 1.6, MAG_Z0 - 3.5, MAG_Z1 + 4.0, Lq(q, 1.0, 0, 0, 0), sg(2, 1, 0, 0)), "mag_floor", node="Magazine", grp=mg)
    if q <= 1:   # floorplate lip turned up around the body
        add(bx(-14.6, 14.6, MAG_Y0 - 2.0, MAG_Y0 + 1.6, MAG_Z0 - 2.6, MAG_Z1 + 3.1, Lq(q, 0.8, 0), 1), "mag_floor", node="Magazine", grp=mg)
    if q <= 1:
        for sx in (-1, 1):   # two pressed stiffening ribs down each side
            for zc in (MAG_Z0 + 20.0, MAG_Z1 - 20.0):
                y0r, y1r = MAG_Y0 + 3, -34.0
                rib = lathe([(0.01, y0r), (1.6, y0r + 0.3), (2.5, y0r + 1.6), (2.6, y0r + 3), (2.6, y1r - 3), (2.5, y1r - 1.6), (1.6, y1r - 0.3), (0.01, y1r)]
                            if q == 0 else [(0.01, y0r), (2.6, y0r + 1), (2.6, y1r - 1), (0.01, y1r)], sg(12, 6, 6, 6), "M", sharp=50)
                add(rib.xf(chain(T(sx * 12.2, 0, zc), S(0.75, 1, 1))), "mag_rib_" + ("L" if sx > 0 else "R"), node="Magazine", grp=mg)
        # front catch lug (hooks the receiver) and rear latch lug
        add(ex_x([(MAG_Z1 - 0.5, -21), (MAG_Z1 + 4.5, -21), (MAG_Z1 + 4.5, -27.5), (MAG_Z1 + 2.5, -29.5), (MAG_Z1 - 0.5, -29.5)], -5.5, 5.5, Lq(q, 0.6, 0), 1),
            "mag_catch_f", node="Magazine", grp=mg)
        add(ex_x([(MAG_Z0 + 0.5, -36), (MAG_Z0 - 3.5, -37.5), (MAG_Z0 - 3.5, -44), (MAG_Z0 + 0.5, -45)], -6.5, 6.5, Lq(q, 0.6, 0), 1),
            "mag_catch_r", node="Magazine", grp=mg)
        for sx in (-1, 1):   # feed lips
            add(bx(min(8.0 * sx, 13.5 * sx), max(8.0 * sx, 13.5 * sx), MAG_Y1 - 1, MAG_Y1 + 1.6, MAG_Z0 + 22, MAG_Z1 - 3, Lq(q, 0.7, 0), 1), "mag_lips", node="Magazine", grp=mg)
    cseg = sg(20, 8, 8, 6)
    CART_Z0 = 425.0
    def cartridge(seg, detail):
        if detail:
            prof = [(0.01, 0), (5.2, 0), (5.97, 0.6), (5.97, 1.3), (4.95, 1.6), (4.95, 2.8), (5.97, 3.6), (5.95, 10), (5.77, 39.6), (4.4, 43.6), (4.39, 51.0),
                    (3.91, 51.2), (3.91, 55.5), (3.6, 60.5), (2.7, 65.5), (1.5, 69.4), (0.7, 71.0), (0.01, 71.1)]
        else:
            prof = [(0.01, 0), (5.97, 0), (5.77, 39.6), (4.39, 43.6), (4.39, 51.2), (3.91, 51.2), (2.4, 66), (0.01, 71.1)]
        i = next(j for j, p in enumerate(prof) if p[1] >= 51.15)
        case = lz(prof[:i] + [(0.01, prof[i - 1][1])], seg, sharp=30)
        bull = lz([(0.01, prof[i][1])] + prof[i:], seg, sharp=30)
        return case, bull
    if q <= 1:
        cs, bl = cartridge(cseg, q == 0)
        M = T(2.6, -14.6, CART_Z0)
        add(cs.xf(M), "cart_case", node="Magazine", cls="brass", grp=mg)
        add(bl.xf(M), "cart_bullet", node="Magazine", cls="copper", grp=mg)
        if q == 0:   # second round, staggered left, just showing between the lips
            add(cs.xf(T(-3.4, -24.2, CART_Z0 + 0.0)), "cart_case2", node="Magazine", cls="brass", grp=mg)
    # standalone pickup round (not part of the rifle)
    cs, bl = cartridge(Lq(q, 28, 16, 8, 6), q <= 1)
    add(cs.xf(T(200, 0, 0)), "cartx_case", cls="brass", grp="cart", dens=2.0)
    add(bl.xf(T(200, 0, 0)), "cartx_bullet", cls="copper", grp="cart", dens=2.0)

    # ---------------------------------------------------------------- sling (cotton web, keepers)
    sling(add, q, FBAR, RBAR)
    return L

def sling(add, q, FB, RB):
    """M1-pattern web sling hanging in a carry loop between the swivel bars (yz plane)."""
    from assets import chaikin
    sgn = lambda a, b, c, d: Lq(q, a, b, c, d)
    W, TH, OFF = 31.8, 2.0, 3.1
    n = sgn(40, 18, 11, 5)
    f2 = np.array((FB[2], FB[1])); r2 = np.array((RB[2], RB[1]))   # (z, y)
    t = np.linspace(0, 1, n)
    sag = 150.0
    C = f2[None] + (r2 - f2)[None] * t[:, None]
    C[:, 1] -= sag * np.sin(np.pi * t) ** 1.15
    def tn(C):
        tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        nn = np.c_[-tg[:, 1], tg[:, 0]]
        nn *= np.sign(nn[:, 1:2] + 1e-9)          # normal toward the rifle (up)
        return tg, nn
    tg, nn = tn(C)
    main = C - nn * OFF
    def arclen(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = arclen(C)
    TAIL = 82.0
    tf = s <= TAIL; tr = s >= s[-1] - TAIL
    tail_f = (C + nn * OFF)[tf][::-1]          # from TAIL back to the front bar
    tail_r = (C + nn * OFF)[tr][::-1]          # from the rear bar forward
    def wrap(c, a_from, a_to, m):
        return np.array([(c[0] + OFF * math.cos(a), c[1] + OFF * math.sin(a)) for a in np.linspace(a_from, a_to, m)])[1:-1]
    m_w = sgn(7, 5, 3, 2)
    a_up_f = math.atan2(nn[0, 1], nn[0, 0]); a_dn_f = a_up_f + math.pi
    a_up_r = math.atan2(nn[-1, 1], nn[-1, 0]); a_dn_r = a_up_r + math.pi
    # front: tail runs toward the bar on the inner side, wraps around the front (+z side) of the bar
    def go_round(a0, a1, through):
        # choose direction so that the midpoint lies toward `through` (unit vector)
        for d in (1, -1):
            a1x = a0 + d * (((a1 - a0) * d) % (2 * math.pi))
            mid = (a0 + a1x) / 2
            if math.cos(mid) * through[0] + math.sin(mid) * through[1] > 0: return a1x
        return a1
    away_f = -tg[0]; away_r = tg[-1]
    w_f = wrap(f2, a_up_f, go_round(a_up_f, a_dn_f, away_f), m_w + 2)
    w_r = wrap(r2, a_dn_r, go_round(a_dn_r, a_up_r, away_r), m_w + 2)
    path2 = np.vstack([tail_f, w_f, main, w_r, tail_r])
    P3 = np.c_[np.zeros(len(path2)), path2[:, 1], path2[:, 0]]
    k = Lq(q, 1, 0, 0, 0)
    sh = []
    for cx, cy, a0 in ((W / 2 - 0.9, TH / 2 - 0.9, 0), (-W / 2 + 0.9, TH / 2 - 0.9, 90), (-W / 2 + 0.9, -TH / 2 + 0.9, 180), (W / 2 - 0.9, -TH / 2 + 0.9, 270)):
        for kk in range(k + 1):
            a = D(a0 + 90 * kk / max(k, 1)); sh.append((cx + 0.9 * math.cos(a), cy + 0.9 * math.sin(a)))
    if k == 0: sh = [(W / 2, TH / 2), (-W / 2, TH / 2), (-W / 2, -TH / 2), (W / 2, -TH / 2)]
    strap = tube(P3, 1.0, 4, "M", caps=(True, True), shape=sh)
    strap.UV = strap.UV * 0.001
    add(strap, "sling_strap", "web", node="Sling", cls="web", grp="sling")
    # keepers (brass loops binding both layers) + the end hook and rear buckle
    if q <= 1:
        def frame_at(sv):
            i = int(np.argmin(np.abs(s - sv)))
            c = C[i]; tt = tg[i]; nv = nn[i]
            M = np.eye(4)
            M[:3, 0] = (1, 0, 0); M[:3, 1] = (0, nv[1], nv[0]); M[:3, 2] = (0, tt[1], tt[0]); M[:3, 3] = (0, c[1], c[0])
            return M
        def keeper(sv, part, length=9.0):
            M = frame_at(sv); hw, hh, tk = W / 2 + 1.1, OFF + TH / 2 + 0.7, 1.0
            r = Lq(q, 0.45, 0, 0, 0); g = 1
            for b in (bx(-hw - tk, hw + tk, hh, hh + tk, -length / 2, length / 2, r, g), bx(-hw - tk, hw + tk, -hh - tk, -hh, -length / 2, length / 2, r, g),
                      bx(-hw - tk, -hw, -hh, hh, -length / 2, length / 2, r, g), bx(hw, hw + tk, -hh, hh, -length / 2, length / 2, r, g)):
                add(b.xf(M), part, node="Sling", cls="brass", grp="sling")
        keeper(52.0, "sling_keeper_f"); keeper(s[-1] - 52.0, "sling_keeper_r")
        # front hook at the tail end (stamped brass plate turned over the web)
        M = frame_at(TAIL - 4)
        add(bx(-W / 2 - 0.6, W / 2 + 0.6, OFF + TH / 2, OFF + TH / 2 + 1.2, -9, 9, Lq(q, 0.4, 0, 0, 0), 1).xf(M), "sling_hook_f", node="Sling", cls="brass", grp="sling")
        add(bx(-5, 5, OFF + TH / 2 + 1.0, OFF + TH / 2 + 4.0, 4, 14, Lq(q, 0.8, 0), 1).xf(M), "sling_hook_f2", node="Sling", cls="brass", grp="sling")
        M = frame_at(s[-1] - TAIL + 4)
        add(bx(-W / 2 - 0.6, W / 2 + 0.6, OFF + TH / 2, OFF + TH / 2 + 1.2, -9, 9, Lq(q, 0.4, 0, 0, 0), 1).xf(M), "sling_hook_r", node="Sling", cls="brass", grp="sling")


# =================================================================== atlas UVs (per part, per box-projection face group)
_CACHE = {}

def _tri_keys(m, cen, major):
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    ax = np.abs(fn).argmax(1); sg = (fn[np.arange(len(fn)), ax] > 0).astype(int)
    d = t.mean(1) - cen; d[:, major] = 0
    dl = np.linalg.norm(d, axis=1)
    inner = ((np.einsum("ij,ij->i", fn, d) < -0.35 * dl) & (dl > 0.6)).astype(int)
    return ax * 4 + sg * 2 + inner

def _proj(P, key):
    ax = key // 4
    if ax == 0: return np.c_[P[:, 2], -P[:, 1]]
    if ax == 1: return np.c_[P[:, 2], P[:, 0]]
    return np.c_[P[:, 0], -P[:, 1]]

def _split(m, keys):
    out = {}
    for k in np.unique(keys):
        I = m.I[keys == k]; u, inv = np.unique(I.reshape(-1), return_inverse=True)
        sm = Mesh(m.P[u], m.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), m.mat)
        out[int(k)] = sm
    return out

def _pack(rects, W, H, dens, pad):
    """Shelf packing. rects: list of (w_mm, h_mm, dmul). Returns list of (x, y, w, h) px or None."""
    sz = [(max(2, int(math.ceil(w * dens * dm))) + 2 * pad, max(2, int(math.ceil(h * dens * dm))) + 2 * pad) for w, h, dm in rects]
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
    items = build_parts(0)
    lay = {"parts": {}, "isl": {}, "dens": {}}
    for mat, (W, H) in (("metal", ATLAS_METAL), ("wood", ATLAS_WOOD)):
        its = [it for it in items if it.mat == mat]
        parts = {}
        for it in its: parts.setdefault(it.part, []).append(it)
        groups = []   # (part, key, umin, vmin, w, h, dmul)
        for pname, pl in parts.items():
            allP = np.vstack([it.m.P for it in pl]); lo, hi = allP.min(0), allP.max(0)
            cen = (lo + hi) / 2; major = int(np.argmax(hi - lo))
            lay["parts"][pname] = (cen, major, pl[0].dens, mat)
            acc = {}
            for it in pl:
                keys = _tri_keys(it.m, cen, major)
                for k, sm in _split(it.m, keys).items(): acc.setdefault(k, []).append(_proj(sm.P, k))
            for k, uvl in acc.items():
                uv = np.vstack(uvl); a, b = uv.min(0), uv.max(0)
                dm = pl[0].dens.get(k // 2, 1.0) if isinstance(pl[0].dens, dict) else pl[0].dens
                groups.append((pname, k, a[0], a[1], b[0] - a[0], b[1] - a[1], dm))
        pad = 3
        lo_d, hi_d = 0.2, 30.0
        for _ in range(28):
            d = (lo_d + hi_d) / 2
            if _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad) is None: hi_d = d
            else: lo_d = d
        d = lo_d; pos = _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad)
        lay["dens"][mat] = d
        for g, p in zip(groups, pos):
            lay["isl"][(g[0], g[1])] = dict(x=p[0], y=p[1], w=p[2], h=p[3], u0=g[2], v0=g[3], d=d * g[6], pad=pad, W=W, H=H, mat=mat)
    _CACHE["layout"] = lay
    return lay

def _island_for(lay, part, k):
    isl = lay["isl"]
    if (part, k) in isl: return isl[(part, k)]
    for kk in (k ^ 1, (k // 4) * 4, (k // 4) * 4 + 2, (k // 4) * 4 + 1, (k // 4) * 4 + 3):
        if (part, kk) in isl: return isl[(part, kk)]
    cand = [v for (p, kk), v in isl.items() if p == part]
    return max(cand, key=lambda v: v["w"] * v["h"]) if cand else None

def uv_mesh(it, px=False):
    """Unweld the part into its box-projection groups and give each atlas UVs (0..1, or px if px=True)."""
    lay = layout()
    if it.part not in lay["parts"]: raise KeyError(f"part {it.part} not in the LOD0 layout")
    cen, major, _, _ = lay["parts"][it.part]
    keys = _tri_keys(it.m, cen, major)
    out = []
    for k, sm in _split(it.m, keys).items():
        I = _island_for(lay, it.part, k)
        uv = _proj(sm.P, (k // 4) * 4)
        x = (uv[:, 0] - I["u0"]) * I["d"] + I["x"] + I["pad"]
        y = (uv[:, 1] - I["v0"]) * I["d"] + I["y"] + I["pad"]
        x = np.clip(x, I["x"] + 1, I["x"] + I["w"] - 1); y = np.clip(y, I["y"] + 1, I["y"] + I["h"] - 1)
        sm.UV = np.c_[x, y] if px else np.c_[x / I["W"], y / I["H"]]
        sm.isl = (I["x"], I["y"])
        out.append(sm)
    m = merge(out); m.mat = it.mat
    if px: m.groups = out
    return m


# =================================================================== assets
PIVOTS = {"OpRod": (-31.0, 7.0, 493.0), "Bolt": (0.0, 0.0, 475.0), "Trigger": (0.0, -40.0, 358.5), "Safety": (0.0, -47.0, 401.0),
          "Selector": (-17.7, 4.0, 392.0), "Magazine": (0.0, -22.0, MAG_Z1), "RearSightAperture": (0.0, SIGHT_Y, RS_Z),
          "ButtplateTrap": (0.0, -76.0, -0.15), "Sling": (0.0, -52.0, 893.0)}
M_RIFLE = chain(S(0.001), T(*(-GRIP)))
M_MAG = chain(S(0.001), T(0, -(MAG_Y0 - 4.2), -(MAG_Z0 + MAG_Z1) / 2))
M_CART = chain(S(0.001), Rx(D(-90)), T(-200, 0, 0))

def _assemble(q, grps, M, keep_nodes):
    out = []
    for it in build_parts(q):
        if it.grp not in grps: continue
        m = it.m.copy() if it.mat == "web" else uv_mesh(it)
        m = m.xf(M); m.mat = MATNAME[it.mat]
        nd = it.node if (it.node in keep_nodes) else None
        m.node = nd
        m.pivot = tuple(float(v) for v in (M @ np.r_[PIVOTS[nd], 1.0])[:3]) if nd else None
        out.append(m)
    return out

def _hexa(z0, z1, yb0, yt0, yb1, yt1, hw):
    """Convex hexahedron: side trapezoid (z0: yb0..yt0, z1: yb1..yt1) extruded across +-hw (mm)."""
    h = hull_box(0, 0, 0, 1, 1, 1)
    for i, (x, y, z) in enumerate([(x, y, z) for x in (-1, 1) for y in (0, 1) for z in (0, 1)]):
        zz = z0 if z == 0 else z1
        yy = (yb0 if z == 0 else yb1) if y == 0 else (yt0 if z == 0 else yt1)
        h.P[i] = (x * hw, yy, zz)
    h.N = h.P - h.P.mean(0)
    return fix_winding(h).xf(M_RIFLE)

def rifle_hulls():
    return [_hexa(0, 255, -162, -24, -120, -10, 23.5),           # butt
            _hexa(255, 580, -84, 43, -52, 43, 24.5),             # wrist, grip, trigger guard, receiver, rear sight
            _hexa(MAG_Z0 - 3, MAG_Z1 + 4, -153, -50, -153, -50, 15.5),   # magazine
            _hexa(580, 976, -42, 21, -42, 21, 21.0),             # fore-end, handguard, gas cylinder, swivel, lug
            _hexa(976, 1126, -13, 31, -13, 31, 12.8)]            # barrel, suppressor, front sight

NODES_HI = ("OpRod", "Bolt", "Trigger", "Safety", "Selector", "Magazine", "RearSightAperture", "ButtplateTrap", "Sling")
NODES_LO = ("Magazine", "Sling")

def rifle_m14(q):
    return _assemble(q, ("rifle", "mag", "sling"), M_RIFLE, NODES_HI if q <= 1 else NODES_LO), rifle_hulls()

def magazine_m14(q):
    ms = _assemble(q, ("mag",), M_MAG, ())
    return ms, [hull_box(0, 0.066, 0, 0.030, 0.132, 0.087)]

def cartridge_762(q):
    ms = _assemble(q, ("cart",), M_CART, ())
    from core import hull_prism
    return ms, [hull_prism(0, 0, 0.006, 0.0044, 0, 0.0711, 8)]

def sling_m1(q):
    return _assemble(q, ("sling",), M_RIFLE, ()), []

def _sock(name, p_mm, fwd=(0, 0, 1), up=(0, 1, 0), parent=None):
    """Socket at p_mm (authoring frame) with local +Z = fwd, +Y = up (orthonormalised)."""
    z = np.asarray(fwd, float); z /= np.linalg.norm(z)
    y = np.asarray(up, float); y = y - z * np.dot(y, z); y /= np.linalg.norm(y)
    x = np.cross(y, z); R = np.c_[x, y, z]
    from gltf_writer import _quat_from_matrix
    p = (M_RIFLE @ np.r_[np.asarray(p_mm, float), 1.0])[:3]
    d = dict(name=name, pos=tuple(round(float(v), 6) for v in p), rot=tuple(_quat_from_matrix(R)))
    if parent: d["parent"] = parent
    return d

def _sockets():
    fw = (0, 0, 1)
    grip_axis = np.array((0.0, 75.0, 32.0)); grip_axis /= np.linalg.norm(grip_axis)
    fb = np.array((0.0, -35.5 - 17 * math.cos(D(38)), 885.0 - 17 * math.sin(D(38))))
    rb_y = float(st(ST_BOT, 158.0)) - 4.0
    rb = np.array((0.0, rb_y - 16 * math.cos(D(-42)), 158.0 - 16 * math.sin(D(-42))))
    return [
        _sock("Grip_R", GRIP, fwd=np.cross((1.0, 0, 0), grip_axis), up=grip_axis),   # +Y up the grip axis, +Z forward
        _sock("Support_L", (0.0, -38.0, 655.0), fw, (0, 1, 0)),                          # palm under the fore-end, +Y into the stock
        _sock("Trigger_Finger", (0.0, -62.0, 352.5), fw),                                 # on the trigger face
        _sock("Shoulder_Stock", (0.0, -94.0, -0.6), fw),                                  # buttplate centre, +Z forward
        _sock("Cheek_Weld", (8.0, -13.5, 268.0), fw, (0.25, 1, 0)),                       # left side of the comb
        _sock("Muzzle", (0.0, 0.0, 1126.0), fw),
        _sock("EjectionPort", (-6.0, 11.0, 475.0), (-0.55, 0.65, 0.52), (0, 0, -1)),      # +Z = ejection direction (right, up, forward)
        _sock("MagWell", (0.0, -50.0, (MAG_Z0 + MAG_Z1) / 2), (0, 0, 1), (0, 1, 0)),     # +Y = insertion direction
        _sock("Sight_Rear", (0.0, SIGHT_Y, RS_Z), fw, parent=None),                       # aperture centre (ADS camera)
        _sock("Sight_Front", (0.0, SIGHT_Y + 0.4, FS_Z), fw),                             # front blade tip
        _sock("Sling_Front", tuple(fb), fw),
        _sock("Sling_Rear", tuple(rb), fw),
        _sock("Bayonet_Lug", (0.0, -40.0, 948.0), fw),
    ]

SOCKETS = {"Rifle_M14": _sockets()}
AO = {k: dict(floor=False, ceiling=False, wall=False, refine=0.0) for k in ("Rifle_M14", "Magazine_M14", "Cartridge_762NATO", "Sling_M1")}

REG = {
    "Rifle_M14": (rifle_m14, "Weapons", 4, "hand / weapon (first- and third-person); rack or floor when dropped",
                  "US Rifle 7.62 mm M14 as issued 1960-62: one-piece oil-finished walnut stock with semi-pistol-grip wrist, walnut handguard, "
                  "parkerized steel. 1126 mm long, 559 mm barrel, 677 mm sight radius, 20-round magazine fitted, M1-pattern cotton web sling "
                  "in a carry loop. Frame: bore axis along +Z (muzzle forward), +Y up, shooter's right = -X, origin at the Grip_R socket "
                  "(pistol-grip wrist, middle-finger height); bore axis at y = +0.078 m. Nodes: OpRod (slides -Z, 95 mm stroke), Bolt (on the bore axis), "
                  "Trigger, Safety, Selector, Magazine (pivot at the front catch: rock forward, drop), RearSightAperture (elevation, +Y), "
                  "ButtplateTrap (hinge at its top edge), Sling. LOD0 first-person viewmodel, LOD1 third person, LOD2 world 10-30 m, LOD3 far "
                  "(LOD2/3 keep only the Magazine and Sling nodes). Sockets SOCKET_*: +Z forward / +Y up unless noted (Grip_R +Y up the grip axis, "
                  "EjectionPort +Z = ejection direction, MagWell +Y = insertion axis). Invented maker and serial."),
    "Magazine_M14": (magazine_m14, "Weapons", 3, "pickup (floor, table, ammo pouch)",
                     "20-round 7.62 mm box magazine for the M14, parkerized steel with pressed side panels, floorplate, feed lips and the "
                     "top two rounds showing. 30 x 87 x 132 mm. Stands on its floorplate, origin bottom centre, front (catch) toward +Z. "
                     "Same mesh as the Magazine node of Rifle_M14."),
    "Cartridge_762NATO": (cartridge_762, "Weapons", 3, "pickup",
                          "7.62 x 51 mm NATO ball round: brass case with extractor groove, gilding-metal jacketed bullet. 71.1 mm long, 11.9 mm "
                          "case head. Stands on its case head, origin bottom centre, bullet toward +Y."),
    "Sling_M1": (sling_m1, "Weapons", 3, "attach to Rifle_M14 (same transform)",
                 "M1-pattern 32 mm cotton web sling, olive drab, doubled back through both swivels with brass keepers and end hook, hanging "
                 "in a carry loop. Authored in Rifle_M14 space: give it the rifle's transform. Same mesh as the Sling node of Rifle_M14."),
}


# =================================================================== texture baking
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_N = "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf"

def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761 + 1013904223)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)

def vnoise(P, f, seed=0, aniso=(1.0, 1.0, 1.0)):
    """3D value noise in [-1, 1]; P (n,3) mm, f = cycles per mm, aniso scales the axes (fibre direction)."""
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
    """Rasterise parts (UVs in px) into the atlas: world position, normal, part id, island id per texel."""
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
                q = np.minimum(np.minimum(b0 / g0, b1 / g1), b2 / g2)       # signed distance (px) inside the triangle
                sub = Q[y0:y1, x0:x1]; win = (q > -0.75) & (q > sub)
                if not win.any(): continue
                bb = np.clip(np.dstack([b0, b1, b2]), 0, 1); bb /= bb.sum(2, keepdims=True)
                p = bb @ PP[tri]; n = bb @ NN[tri]
                FP[y0:y1, x0:x1][win] = p[win]; FN[y0:y1, x0:x1][win] = n[win]
                PID[y0:y1, x0:x1][win] = pid; ISL[y0:y1, x0:x1][win] = iid; sub[win] = q[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    return FP, FN, PID, ISL, parts

def _curv(FP, FN, ISL):
    """Mean surface curvature per texel (1/mm, + convex), from neighbouring texels of the same island."""
    acc = np.zeros(ISL.shape, np.float32); cnt = np.zeros(ISL.shape, np.float32)
    for ax in (0, 1):
        for sh in (1, -1):
            In = np.roll(ISL, -sh, ax); ok = (ISL >= 0) & (In == ISL)
            dP = np.roll(FP, -sh, ax) - FP; dN = np.roll(FN, -sh, ax) - FN
            k = (dN * dP).sum(2) / np.maximum((dP * dP).sum(2), 1e-6)
            acc += np.where(ok, k, 0); cnt += ok
    k = acc / np.maximum(cnt, 1)
    for _ in range(2):   # light smoothing inside islands
        s = k.copy(); c = np.ones_like(k)
        for ax in (0, 1):
            for sh in (1, -1):
                ok = (np.roll(ISL, -sh, ax) == ISL) & (ISL >= 0)
                s += np.where(ok, np.roll(k, -sh, ax), 0); c += ok
        k = s / c
    return k

def _dilate(img, valid, iters=10):
    """Grow island colours into the gutters (mip/bilinear safety)."""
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
    """Tangent-space normal map (OpenGL/glTF, as textures.normal_map) from a height field in mm."""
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

def _text_img(lines, size_px, track=0, font=FONT):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(font, size_px)
    ws = [f.getbbox(l)[2] + track * len(l) for l in lines]
    W = max(ws) + size_px; Hh = int(len(lines) * size_px * 1.45 + size_px * 0.4)
    im = Image.new("L", (W, Hh), 0); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = (W - ws[i]) / 2; y = size_px * 0.25 + i * size_px * 1.45
        for ch in l:
            d.text((x, y), ch, fill=255, font=f); x += f.getbbox(ch)[2] + track if ch != " " else f.getbbox("n")[2] + track
    return np.asarray(im, np.float32) / 255.0

def _sample(img, u, v):
    """Bilinear sample of a 2D array at normalised coords (0..1); outside -> 0."""
    Hh, Ww = img.shape; x = u * Ww - 0.5; y = v * Hh - 0.5
    ok = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    x0 = np.clip(np.floor(x).astype(int), 0, Ww - 1); y0 = np.clip(np.floor(y).astype(int), 0, Hh - 1)
    x1 = np.clip(x0 + 1, 0, Ww - 1); y1 = np.clip(y0 + 1, 0, Hh - 1); fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
    r = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(ok, r, 0)

def _stamp(P, N, img, c, au, av, su, sv, nax, nmin=0.5):
    """Project a stamp image onto texels: centre c, axes au (image right), av (image down), size su x sv mm,
    only on texels whose normal . nax > nmin."""
    d = P - np.asarray(c, float)
    u = d @ np.asarray(au, float) / su + 0.5; v = d @ np.asarray(av, float) / sv + 0.5
    m = _sample(img, u, v)
    return m * (N @ np.asarray(nax, float) > nmin)

def _cartouche(px=400):
    """Invented inspection cartouche: double ring, three stars, initials, year."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (px, px), 0); d = ImageDraw.Draw(im); c = px / 2
    for r, w in ((0.48, 0.035), (0.40, 0.022)):
        d.ellipse([c - r * px, c - r * px, c + r * px, c + r * px], outline=255, width=int(w * px))
    f = ImageFont.truetype(FONT, int(px * 0.2)); t = INSPECTOR
    bb = d.textbbox((0, 0), t, font=f); d.text((c - (bb[2] - bb[0]) / 2, c - (bb[3] - bb[1]) / 2 - px * 0.06), t, fill=255, font=f)
    f2 = ImageFont.truetype(FONT, int(px * 0.11)); t2 = "1960"
    bb = d.textbbox((0, 0), t2, font=f2); d.text((c - (bb[2] - bb[0]) / 2, c + px * 0.13), t2, fill=255, font=f2)
    for a in (-30, 0, 30):
        x = c + 0.3 * px * math.sin(D(a)); y = c - 0.3 * px * math.cos(D(a)) + px * 0.02; s_ = px * 0.035
        pts = [(x + s_ * math.sin(D(k * 72)) * (1 if k % 1 == 0 else 1), y - s_ * math.cos(D(k * 72))) for k in range(5)]
        star = [pts[i] for i in (0, 2, 4, 1, 3)]
        d.polygon(star, fill=255)
    return np.asarray(im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(px * 0.004)), np.float32) / 255.0

def _boxstamp(text, px=96):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(FONT, px); bb = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=f)
    w, h = bb[2] - bb[0] + px // 2, bb[3] - bb[1] + px // 2
    im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
    d.rectangle([2, 2, w - 3, h - 3], outline=255, width=max(2, px // 12)); d.text((px // 4 - bb[0], px // 4 - bb[1]), text, fill=255, font=f)
    return np.asarray(im, np.float32) / 255.0

def _circle_letter(ch, px=160):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (px, px), 0); d = ImageDraw.Draw(im)
    d.ellipse([4, 4, px - 5, px - 5], outline=255, width=px // 14)
    f = ImageFont.truetype(FONT, int(px * 0.62)); bb = d.textbbox((0, 0), ch, font=f)
    d.text(((px - (bb[2] - bb[0])) / 2 - bb[0], (px - (bb[3] - bb[1])) / 2 - bb[1]), ch, fill=255, font=f)
    return np.asarray(im, np.float32) / 255.0

def _img_scatter(valid, n, rad_px, seed, weight=None):
    """Image-space dents: sum of small gaussian pits at random valid texels (0..1 field)."""
    rng = np.random.default_rng(seed); H_, W_ = valid.shape
    ys, xs = np.nonzero(valid)
    if weight is not None:
        w = weight[ys, xs].astype(np.float64) + 1e-6; w /= w.sum(); pick = rng.choice(len(ys), n, p=w)
    else: pick = rng.integers(0, len(ys), n)
    out = np.zeros(valid.shape, np.float32)
    for k in pick:
        r = rad_px * rng.uniform(0.4, 1.0); R = int(r * 2.5) + 1; cy, cx = ys[k], xs[k]
        y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, H_), max(cx - R, 0), min(cx + R + 1, W_)
        yy, xx = np.mgrid[y0:y1, x0:x1]; e = rng.uniform(0.6, 1.0)
        g = np.exp(-(((xx - cx) * e) ** 2 + ((yy - cy) / e) ** 2) / (2 * (r * 0.55) ** 2)) * rng.uniform(0.4, 1.0)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], g)
    return out

def _metal_tone(part):
    """Per-part parkerizing tone (sRGB 0..1) - refinished parts never quite match."""
    base = np.array((74, 77, 71)) / 255
    t = {"mag": (70, 72, 67), "barrel": (66, 69, 64), "fsupp": (64, 66, 62), "castnut": (66, 68, 64), "fs_": (66, 68, 64),
         "gas": (70, 73, 67), "baylug": (70, 73, 67), "oprod": (71, 76, 67), "bolt": (82, 83, 80), "tguard": (70, 71, 67),
         "trigger": (68, 69, 66), "safety": (68, 69, 66), "button": (66, 66, 64), "bp": (64, 65, 62), "buttplate": (64, 65, 62),
         "rs_": (70, 72, 67), "fband": (66, 68, 64), "ferrule": (68, 70, 65), "rsw": (70, 71, 67), "fsw": (70, 71, 67)}
    for k, v in t.items():
        if part.startswith(k): return np.array(v) / 255
    return base

def _handling_metal(part, P, N, n):
    """Extra wear (0..1) where hands, slings, pouches and the ground rub each part."""
    w = np.zeros(n)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    if part == "oprod_handle": w = 0.32 + 0.3 * (nx < -0.75) * sstep(-33, -37.5, x) + 0.12 * (ny > 0.6)
    elif part == "oprod_rear": w = 0.25 * (ny > 0.6) + 0.25 * (nx < -0.6)
    elif part.startswith("bolt"): w = 0.55 * (ny > 0.4) + 0.15
    elif part == "trigger": w = 0.55 * (nz < -0.3) + 0.15
    elif part == "safety": w = 0.45
    elif part == "buttplate":   # toe/heel: crisp bright crests on the rear-face serrations, not a broad glow
        rear = nz < -0.6
        crest = sstep(0.55, 0.9, 0.5 + 0.5 * np.cos(2 * np.pi * y / 1.5))
        toe = sstep(-136, -152, y); heel = sstep(-40, -30, y)
        w = 0.08 * rear + rear * crest * (0.95 * toe + 0.6 * heel) + (~rear) * (0.22 * toe + 0.12 * heel)
    elif part in ("bp_trap", "bp_rest", "bp_tang"): w = np.full(n, 0.18)
    elif part == "mag_floor": w = 0.45 * (ny < -0.6) + 0.2 + 0.3 * (np.abs(nz) > 0.6)
    elif part == "mag_lips": w = 0.45 + 0.35 * (ny > 0.5)
    elif part.startswith("mag_rib"): w = np.full(n, 0.3)
    elif part.startswith("mag_catch"): w = np.full(n, 0.4)
    elif part.startswith("mag_"): w = np.full(n, 0.12) + 0.2 * sstep(-120, -147, y)
    elif part in ("rcv_ring", "rcv_side_L", "rcv_side_R", "rcv_rail"): w = 0.15 * (ny > 0.3)
    elif part in ("fs_ears", "rs_ears", "fs_blade"): w = 0.25 * (ny > 0.5)
    elif part == "fsupp_ring": w = 0.5 * (nz > 0.6) + 0.1
    elif part in ("fswivel", "rswivel"): w = np.full(n, 0.5)
    elif part == "tguard": w = 0.45 * (ny < -0.5) + 0.1
    elif part in ("rs_eknob", "rs_wknob", "selector"): w = np.full(n, 0.3)
    elif part in ("castnut", "baylug", "gas_lock", "gas_plug", "maglatch"): w = np.full(n, 0.25)
    return np.asarray(w, float) * np.ones(n)

def bake_metal(out):
    W, H = ATLAS_METAL
    items = [it for it in build_parts(0) if it.mat == "metal"]
    FP, FN, PID, ISL, parts = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP, FN, ISL)
    px_mm = 1.0 / layout()["dens"]["metal"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    pid = PID[idx]; k = K[idx]
    names = np.array([it.part for it in parts]); clss = np.array([it.cls for it in parts]); dens = np.array(
        [(it.dens if not isinstance(it.dens, dict) else 1.0) for it in parts])
    part = names[pid]; cls = clss[pid]
    # --- per-texel fields
    low = fbm(P, 1 / 22.0, 3, 11)                      # mottling of the phosphate
    mid = fbm(P, 1 / 4.0, 3, 12)
    rng = np.random.default_rng(5)
    cr_img = rng.standard_normal((H, W)).astype(np.float32)
    from textures import blur_wrap
    cr_img = 0.6 * cr_img + 0.8 * blur_wrap(cr_img, 0.9) / (blur_wrap(cr_img, 0.9).std() + 1e-6)
    crystal = cr_img[idx] / 1.2                         # crystalline phosphate: per-texel sparkle
    brk = fbm(P, 1 / 3.0, 4, 13) * 0.5 + 0.5           # wear breakup
    tone = np.zeros((n, 3))
    for nm in np.unique(names): tone[part == nm] = _metal_tone(nm)
    hand = np.zeros(n)
    for nm in np.unique(part):
        s_ = part == nm; hand[s_] = _handling_metal(nm, P[s_], N[s_], s_.sum())
    edge = sstep(0.16, 0.6, k)
    cav = sstep(-0.04, -0.25, k)
    patch = sstep(0.35, 0.75, brk)
    brk2 = fbm(P, 1 / 9.0, 3, 15) * 0.5 + 0.5           # broad, soft variation for hand-polished areas
    wear = np.clip(edge * (0.1 + 0.75 * patch) + hand * (0.82 + 0.3 * brk2) + 0.15 * hand * brk - 0.1, 0, 1.2)
    wear *= np.where(np.isin(cls, ["park", "bolt", "oprod", "trigger"]), 1.0, 0.0)
    bright = sstep(0.62, 0.9, wear); burn = sstep(0.2, 0.6, wear)
    # --- base colour (sRGB)
    bc = tone * (1 + 0.07 * low[:, None] + 0.035 * mid[:, None] + 0.055 * crystal[:, None])
    bc = bc * (1 - 0.18 * burn[:, None]) + np.array((0.36, 0.37, 0.38)) * 0.0
    steel = np.array((0.60, 0.60, 0.58)) * (1 + 0.06 * mid[:, None])
    bc = bc * (1 - bright[:, None]) + steel * bright[:, None]
    bc *= (1 - 0.35 * cav)[:, None]
    rough = 0.74 + 0.05 * low + 0.07 * crystal - 0.10 * sstep(0.2, 0.7, fbm(P, 1 / 30.0, 2, 14) * 0.5 + 0.5)   # oil patches
    rough = rough * (1 - 0.35 * burn) * (1 - 0.35 * bright) + 0.0
    metal = 0.35 + 0.25 * burn + 0.4 * bright
    occ = 1 - 0.3 * cav
    hgt = 0.007 * crystal + 0.004 * mid
    # brass (cartridge case, sling hardware), gilding-metal bullet, bright steel, dark interior
    sel = cls == "brass"
    if sel.any():
        aged = np.isin(part, ["sling_keeper_f", "sling_keeper_r", "sling_hook_f", "sling_hook_f2", "sling_hook_r"])
        b = np.where(aged[sel, None], np.array((0.62, 0.48, 0.26)), np.array((0.80, 0.62, 0.34)))
        tar = sstep(0.1, 0.9, fbm(P[sel], 1 / 6.0, 3, 21) * 0.5 + 0.5) * np.where(aged[sel], 0.5, 0.22)
        b = b * (1 - 0.35 * tar[:, None]) * (1 + 0.04 * mid[sel, None]) + edge[sel, None] * np.where(aged[sel, None], 0.2, 0.05) * np.array((0.3, 0.26, 0.15))
        bc[sel] = b; rough[sel] = np.where(aged[sel], 0.42, 0.26) + 0.18 * tar + 0.02 * crystal[sel]; metal[sel] = 1.0
        hgt[sel] = 0.0015 * crystal[sel]
    sel = cls == "copper"
    bc[sel] = np.array((0.78, 0.47, 0.32)) * (1 + 0.05 * mid[sel, None]); rough[sel] = 0.28 + 0.03 * mid[sel]; metal[sel] = 1.0; hgt[sel] = 0.001 * crystal[sel]
    sel = cls == "bright"
    bc[sel] = np.array((0.62, 0.62, 0.6)) * (1 + 0.05 * mid[sel, None]); rough[sel] = 0.3; metal[sel] = 1.0
    sel = cls == "dark"
    bc[sel] = np.array((0.08, 0.08, 0.075)); rough[sel] = 0.8; metal[sel] = 0.2; occ[sel] = 0.5
    # cartridge case: extractor-groove shadow + primer (case head disc)
    for cp, off in (("cart_case", np.array((2.6, -14.6, 425.0))), ("cartx_case", np.array((200.0, 0, 0))), ("cart_case2", np.array((-3.4, -24.2, 425.0)))):
        sel = part == cp
        if not sel.any(): continue
        d = P[sel] - off; r = np.hypot(d[:, 0], d[:, 1]); head = (d[:, 2] < 0.05) & (N[sel, 2] < -0.8)
        prim = head & (r < 2.7)
        b = bc[sel]; b[prim] = np.array((0.7, 0.6, 0.42)); b[head & (r > 2.7) & (r < 3.0)] *= 0.45; bc[sel] = b
        hh = hgt[sel]; hh[head & (r > 2.7) & (r < 3.0)] -= 0.08; hgt[sel] = hh
        # invented headstamp
        hs = _text_img(["N A C  6 1"], 60)
        ang = np.arctan2(d[:, 1], d[:, 0]); u = (ang / (2 * np.pi)) % 1.0; v = (r - 3.3) / 1.6
        txt = _sample(hs, (u * 2) % 1.0, 1 - v) * head * (r > 3.3) * (r < 4.9)
        hgt[sel] -= 0.05 * txt; bc[sel] *= (1 - 0.25 * txt)[:, None]
    # castle nut: six notches in the rear rim (texture: recess + dark)
    sel = part == "castnut"
    if sel.any():
        ang = np.degrees(np.arctan2(P[sel, 0], -P[sel, 1])) % 60.0
        notch = sstep(4.2, 3.2, np.abs(ang - 30.0)) * sstep(1041.0, 1040.2, P[sel, 2])
        bc[sel] *= (1 - 0.75 * notch)[:, None]; hgt[sel] -= 0.5 * notch; occ[sel] -= 0.5 * notch; rough[sel] += 0.1 * notch
    # buttplate rear-face serrations, knurled knobs
    sel = np.isin(part, ["buttplate", "bp_trap", "bp_rest"]) & (N[:, 2] < -0.7)
    ser = 0.5 + 0.5 * np.cos(2 * np.pi * P[sel, 1] / 1.5)
    hgt[sel] += 0.16 * ser ** 3; rough[sel] *= 1 + 0.08 * ser
    sel = np.isin(part, ["rs_eknob", "rs_wknob"]) & (np.abs(N[:, 0]) < 0.6)
    ang = np.arctan2(P[sel, 1] - 24.0, P[sel, 2] - (RS_Z - 2)); kn = 0.5 + 0.5 * np.cos(ang * 60)
    hgt[sel] += 0.06 * kn
    # receiver heel markings (read from behind: text right = -X, text down = -Z)
    lines = ["U.S. RIFLE", "7.62-MM M14", MAKER, SERIAL]
    txt = _text_img(lines, 64, track=6)
    asp = txt.shape[1] / txt.shape[0]; hz = 15.2; wx = min(hz * asp, 27.0)
    sel = part == "rcv_bridge"
    st_ = _stamp(P[sel], N[sel], txt, (0, 16, 358.4), (-1, 0, 0), (0, 0, -1), wx, hz, (0, 1, 0), 0.85)
    hgt[sel] -= 0.09 * st_; bc[sel] *= (1 - 0.28 * st_)[:, None]; rough[sel] += 0.06 * st_; occ[sel] -= 0.25 * st_
    # floorplate maker's code, op rod / bolt part numbers (small)
    for pn, img, c, au, av, su, sv, nax in (
            ("mag_floor", _text_img(["NAC"], 64, 4), (0, MAG_Y0 - 4.2, (MAG_Z0 + MAG_Z1) / 2), (0, 0, -1), (1, 0, 0), 14, 6, (0, -1, 0)),
            ("oprod_rear", _text_img(["7790720-NAC"], 48, 2), (-24, 7.5, 556), (0, 0, 1), (0, -1, 0), 24, 3.2, (-1, 0, 0)),
            ("bolt", _text_img(["7790186"], 48, 2), (0, 9.0, 468), (0, 0, 1), (1, 0, 0), 14, 2.4, (0, 1, 0)),
            ("barrel", _text_img([SERIAL[-4:] + " 3-61"], 48, 2), (0, 10.2, 1015), (0, 0, 1), (1, 0, 0), 15, 2.4, (0, 1, 0))):
        sel = part == pn
        if not sel.any(): continue
        st_ = _stamp(P[sel], N[sel], img, c, au, av, su, sv, nax, 0.6)
        hgt[sel] -= 0.06 * st_; bc[sel] *= (1 - 0.25 * st_)[:, None]; occ[sel] -= 0.2 * st_
    # --- write images
    def img(vals, ch):
        a = np.zeros((H, W, ch), np.float32); a[idx] = vals.reshape(n, ch); return a
    from textures import save
    BC = _dilate(img(np.clip(bc, 0, 1), 3), valid)
    ORM = _dilate(img(np.c_[np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], 3), valid)
    Hm = img(hgt, 1)[..., 0]
    NM = _dilate(_nmap_from_height(Hm, valid, ISL, px_mm), valid)
    return [save(out, "T_M14_Metal_BC.jpg", BC, q=90), save(out, "T_M14_Metal_N.jpg", NM, q=90), save(out, "T_M14_Metal_ORM.jpg", ORM, q=88)]

def bake_wood(out):
    W, H = ATLAS_WOOD
    items = [it for it in build_parts(0) if it.mat == "wood"]
    FP, FN, PID, ISL, parts = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP, FN, ISL)
    px_mm = 1.0 / layout()["dens"]["wood"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P); k = K[idx]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    hg = np.array([it.part for it in parts])[PID[idx]] == "handguard"
    # --- solid walnut: soft growth rings around a log axis nearly along the stock, fibre streaks,
    #     darker mineral streaks and fine open pores (semi-ring-porous: low early/late contrast)
    yo = np.where(hg, -40.0, -230.0) + 0.045 * z
    xo = np.where(hg, 55.0, 70.0) - 0.02 * z
    # straight, long grain: warp varies across the section and only very slowly along the stock, so the
    # lines run straight and converge slightly; ring spacing, line width and contrast vary year to year
    warp = fbm(P, 1 / 140.0, 2, 31, aniso=(1, 1, 0.03)) * 5.0 + fbm(P, 1 / 30.0, 2, 32, aniso=(1, 1, 0.015)) * 0.7
    r = np.hypot(x - xo, y - yo) * (1 + 0.00022 * (z - 450)) + warp
    R1 = np.c_[r, np.zeros(n), np.zeros(n)]
    ring = r / 2.5 + 0.8 * fbm(R1, 1 / 11.0, 2, 33)                   # irregular spacing (still monotonic in r)
    fr = ring - np.floor(ring)
    yi = np.floor(ring).astype(np.int64); z0 = np.zeros(n, np.int64)
    yr = _hash(yi, z0, z0, 7); yw = _hash(yi, z0, z0, 8)               # per-year contrast and latewood width
    wdt = 0.12 + 0.38 * yw
    late = sstep(1 - wdt - 0.12, 1 - wdt, fr) * (1 - sstep(0.94, 1.0, fr)) * (0.2 + 0.9 * yr ** 1.5)
    # figure: soft chatoyant light/dark bands ACROSS the grain, only in a few patches
    pw = sstep(215, 245, z) * (1 - sstep(315, 340, z)) * (1 - hg)
    pb = sstep(60, 90, z) * (1 - sstep(170, 200, z)) * sstep(0.0, 0.35, fbm(P, 1 / 45.0, 2, 46) * 0.5 + 0.5) * (1 - hg)
    pf = 0.5 * sstep(640, 665, z) * (1 - sstep(705, 730, z))
    fmask = np.clip(pw + 0.8 * pb + pf, 0, 1) * (0.6 + 0.4 * (fbm(P, 1 / 20.0, 2, 47) * 0.5 + 0.5))
    fph = 2 * np.pi * (z + 0.35 * (y + 0.6 * x) + 9.0 * fbm(P, 1 / 40.0, 2, 48)) / 13.0
    figure = fmask * np.sin(fph + 0.6 * np.sin(fph * 0.5))
    streak = fbm(P, 1 / 7.0, 4, 34, aniso=(1, 1, 0.04))                  # long colour streaks along the fibre
    mineral = sstep(0.42, 0.75, fbm(P, 1 / 14.0, 3, 39, aniso=(1, 1, 0.03)))
    fib = fbm(P, 1 / 0.7, 2, 40, aniso=(1, 1, 0.05))
    pore = np.clip(vnoise(P, 1 / 0.32, 35, aniso=(1, 1, 0.07)) - 0.62, 0, None) * 3.0
    tonev = fbm(P, 1 / 90.0, 3, 36)
    base = np.array((104, 64, 39)) / 255
    bc = base * (1 + 0.14 * tonev[:, None] + 0.13 * streak[:, None] + 0.04 * fib[:, None])
    bc *= (1 - 0.30 * late)[:, None]
    bc *= (1 + 0.07 * figure)[:, None]
    fwd = sstep(330, 620, z)                                              # blank shifts: butt browner, forend redder/lighter
    bc *= ((1 - fwd)[:, None] * np.array((0.95, 0.95, 0.97)) + fwd[:, None] * np.array((1.07, 1.02, 0.95)))
    bc = bc * (1 - 0.45 * mineral[:, None]) + np.array((58, 38, 26)) / 255 * 0.45 * mineral[:, None]
    bc *= (1 - 0.28 * np.clip(pore, 0, 1))[:, None]
    bc = np.where(hg[:, None], bc * np.array((1.03, 1.0, 0.97)), bc)     # handguard from another blank
    # --- handling: wrist, fore-end, comb (oil and sweat darken, polish)
    wrist = sstep(205, 250, z) * (1 - sstep(330, 350, z))
    fore = sstep(560, 610, z) * (1 - sstep(760, 830, z)) * sstep(-8, -25, y)
    comb = sstep(140, 210, z) * (1 - sstep(300, 330, z)) * sstep(0.2, 0.7, N[:, 1] + 0.5 * N[:, 0])
    hgrip = sstep(560, 600, z) * (1 - sstep(780, 840, z)) * hg
    hm = np.clip(0.9 * wrist + 0.85 * fore + 0.7 * comb + 0.55 * hgrip, 0, 1) * (0.7 + 0.3 * fbm(P, 1 / 12.0, 3, 37))
    grime = np.clip(sstep(14, 4, z) + sstep(842, 856, z) * 0.8 + sstep(8, 0, np.abs(z - 345)) * sstep(-14, -4, y) * 0.6
                    + sstep(10, 0, np.abs(y - st(ST_TOP, z))) * sstep(350, 360, z) * (1 - sstep(575, 590, z)) * 0.5, 0, 1)
    bc *= (1 - 0.42 * hm - 0.3 * grime)[:, None]
    # worn edges: finish rubbed through, slightly lighter and greyer
    edge = sstep(0.05, 0.25, k) * (0.4 + 0.6 * (fbm(P, 1 / 5.0, 3, 38) * 0.5 + 0.5))
    bc = bc * (1 - 0.25 * edge[:, None]) + np.array((0.52, 0.40, 0.30)) * 0.25 * edge[:, None]
    rough = 0.62 - 0.03 * figure + 0.06 * tonev + 0.10 * np.clip(pore, 0, 1) - 0.18 * hm + 0.08 * edge + 0.05 * grime
    hgt = -0.03 * np.clip(pore, 0, 1) + 0.010 * fib + 0.008 * late + 0.004 * streak
    # --- stamps: cartouche (left side of the wrist), inspector box, circle-P proof on the grip
    for img, c, au, av, su, sv, nax, depth in ((_cartouche(), (0, -38, 300), (0, 0, -1), (0, -1, 0), 21, 21, (1, 0, 0), 0.22),
                                               (_boxstamp(INSPECTOR), (0, -31, 470), (0, 0, -1), (0, -1, 0), 13.5, 6.0, (1, 0, 0), 0.18),
                                               (_circle_letter("P"), (0, -118.5, 287), (0, 0, 1), (1, 0, 0), 9.5, 9.5, (0, -1, 0), 0.2)):
        s_ = _stamp(P, N, img, c, au, av, su, sv, nax, 0.55)
        hgt -= depth * s_; bc *= (1 - 0.42 * s_)[:, None]; rough += 0.1 * s_
    def img(vals, ch):
        a = np.zeros((H, W, ch), np.float32); a[idx] = vals.reshape(n, ch); return a
    BC = img(np.clip(bc, 0, 1), 3); RO = img(rough, 1)[..., 0]; Hm = img(hgt, 1)[..., 0]
    # dents (more on the butt toe, fore-end and the edges) and scratches, in atlas space
    wgt = np.zeros((H, W), np.float32)
    wgt[idx] = 0.4 + 1.2 * sstep(-120, -160, y) + 0.8 * fore + 1.0 * edge + 0.6 * sstep(100, 10, z)
    dn = _img_scatter(valid, 900, 1.3 / px_mm, 41, wgt) + 0.6 * _img_scatter(valid, 2500, 0.45 / px_mm, 42, wgt)
    from textures import scratch_field, save
    scr = np.tile(scratch_field(1024, 700, 43, 6, 55, 1, curved=0.4), (H // 1024 + 1, W // 1024 + 1))[:H, :W]
    scr *= valid
    Hm -= 0.12 * dn + 0.03 * scr
    BC *= (1 - 0.18 * dn - 0.10 * scr)[..., None]
    RO += 0.06 * scr
    occ = np.clip(1 - 0.5 * dn, 0, 1)
    BC = _dilate(BC, valid); ORM = _dilate(np.dstack([occ, np.clip(RO, 0.2, 1), np.zeros_like(RO)]), valid)
    NM = _dilate(_nmap_from_height(Hm, valid, ISL, px_mm), valid)
    return [save(out, "T_M14_Walnut_BC.jpg", BC, q=90), save(out, "T_M14_Walnut_N.jpg", NM, q=90), save(out, "T_M14_Walnut_ORM.jpg", ORM, q=88)]

def bake_webbing(out, n=512, T_=0.05):
    """Tileable cotton twill web (2/1 twill, ~0.55 mm yarns at a 50 mm tile), olive drab, with slubs and soil."""
    from textures import noise, save, normal_map
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    per = 6.4                                           # px per yarn (0.6 mm)
    warp_ph = (xx / per) % 1.0; weft_ph = (yy / per) % 1.0
    k = (np.floor(xx / per) + np.floor(yy / per)) % 3   # 2/1 twill float pattern
    over = k < 2
    yarn_w = np.sin(np.pi * warp_ph) ** 0.7; yarn_f = np.sin(np.pi * weft_ph) ** 0.7
    h = np.where(over, yarn_w * (0.8 + 0.2 * np.sin(np.pi * weft_ph)), yarn_f * 0.75)
    slub = noise(n, n, 1.0, sx=1, sy=18, seed=61); fuzz = noise(n, n, 0.4, seed=62)
    h = h + 0.15 * slub + 0.08 * fuzz
    soil = noise(n, n, 2.6, seed=63)
    base = np.array((80, 78, 52)) / 255
    col = base * (0.80 + 0.22 * h[..., None]) * (1 + 0.07 * soil[..., None]) * (1 + 0.03 * slub[..., None])
    return [save(out, "T_M14_Webbing_BC.jpg", col, q=88), save(out, "T_M14_Webbing_N.jpg", normal_map(h, 2.4), q=88)]

def make_textures(out):
    return bake_metal(out) + bake_wood(out) + bake_webbing(out)

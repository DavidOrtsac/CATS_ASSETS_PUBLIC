"""Sidearm (owner: sidearm worker): US service pistol M1911A1 (.45 ACP) as issued 1960-62, plus a
loose magazine and a loose cartridge for pickups.

WEAPON CONVENTION (all three ids)
  metres; bore axis along +Z (muzzle forward), +Y up, +X = the pistol's LEFT side (the side with the
  thumb safety, slide stop and magazine catch; the ejection port is on -X).
  Pistol_M1911A1 origin = the Grip_R socket: the middle of the grip (half way between front strap and
  back strap, on the centre plane) at middle-finger height, so the weapon parents straight onto a hand
  bone with an identity offset plus the socket's rotation (grip axis 18 deg back from vertical).

Modelled from the outside at real proportions (216 mm long, 135 mm high from magazine floor plate to
rear sight, 32 mm over the grips, 127 mm barrel). Everything is built in a millimetre design frame
(bore = z axis, slide rear face z = 0, bore centre y = 0) and moved to the weapon frame at the end.

Textures (all generated here, one unique-UV atlas):
  T_1911_BC.jpg / T_1911_N.jpg / T_1911_ORM.jpg   2048 atlas (parkerized steel, worn steel, brown plastic,
      stamped markings, checkering, serrations). 2048 is justified: the first-person camera sits 40 cm away.
  T_1911_Cartridge_BC.jpg / _ORM.jpg              256 strip for the .45 ACP round (brass case, gilding-metal jacket)
"""
import math, os
import numpy as np
from core import Mesh, merge, fix_winding, weld_normals, lathe, tube, hull_box, T, S, Rx, Ry, Rz, chain, D
from assets import Lq

# ====================================================================== design constants (mm)
SIN18, COS18 = math.sin(D(18)), math.cos(D(18))
GA = np.array([-SIN18, -COS18])          # (z, y) unit vector down the grip axis
GF = np.array([COS18, -SIN18])           # (z, y) unit vector forward, perpendicular to the grip axis
Q0 = np.array([23.5, -30.0])             # grip frame origin: back line at y = -30
S_BOT = 72.3 / COS18                     # grip bottom plane (s along GA from Q0)
T_FRONT = 51.0                           # front strap face (t along GF from the back line)
SLIDE_W, FRAME_W = 11.6, 11.4            # half widths
SLIDE_TOP, SLIDE_BOT, SIDE_FLAT = 11.5, -15.5, 5.0
NOSE_Z, MUZ_Z, DUST_BOT = 173.0, 203.0, -24.4
BREECH_Z = 76.5
PORT = (80.0, 108.0, -6.0, 4.5)          # ejection port z0, z1, y0, y1 (right side, -X)
HAMMER_PIN = (7.0, -18.6)                # (z, y)
SAFETY_PIN = (2.5, -25.5)
STOP_PIN = (99.5, -20.6)
MAGCATCH = (68.6, -34.4)
TRIG_Z = 94.0                            # trigger face
LOCKBACK = 44.0                          # slide travel to lock back (mm)
COCK_DEG = -45.0                         # hammer rotation when cocked (deg about +X)


def G(s, t):
    """Grip coordinates -> design (z, y): s down the grip axis from Q0, t forward from the back line."""
    p = Q0 + s * GA + t * GF
    return float(p[0]), float(p[1])


def S_at_y(y, t=0.0):
    return (Q0[1] + t * GF[1] - y) / COS18


# ====================================================================== 2D helpers
def area2(P):
    P = np.asarray(P, float)
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def ccw(P):
    P = np.asarray(P, float)
    return P if area2(P) > 0 else P[::-1].copy()


def ear_clip(P):
    """Simple polygon (n,2), CCW. Returns (m,3) int triangles, CCW."""
    P = np.asarray(P, float); idx = list(range(len(P))); tris = []
    def cr(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1; m = len(idx); found = False
        best = None
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cr(a, b, c) <= 1e-12: continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2): continue
                p = P[j]
                if cr(a, b, p) >= -1e-12 and cr(b, c, p) >= -1e-12 and cr(c, a, p) >= -1e-12:
                    ok = False; break
            if ok:
                # prefer the fattest ear (better triangles)
                e = [np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)]
                q = cr(a, b, c) / (max(e) ** 2 + 1e-12)
                if best is None or q > best[0]: best = (q, k)
                found = True
        if not found:
            k = 0
        else:
            k = best[1]
        tris.append((idx[k - 1], idx[k], idx[(k + 1) % m])); idx.pop(k)
    if len(idx) == 3: tris.append(tuple(idx))
    return np.array(tris, int).reshape(-1, 3)


def round_poly(P, radii, n=4):
    """Replace vertex i by a fillet arc of radius radii[i] (0 = keep sharp)."""
    P = np.asarray(P, float); N = len(P)
    if n <= 0: return P.copy()
    if np.isscalar(radii): radii = [radii] * N
    out = []
    for i in range(N):
        r = radii[i]; p = P[i]
        if r <= 0: out.append(p); continue
        a = P[i - 1] - p; b = P[(i + 1) % N] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b); a /= la; b /= lb
        cosang = np.clip(np.dot(a, b), -1, 1); ang = math.acos(cosang)
        if ang < 1e-3 or ang > math.pi - 1e-3: out.append(p); continue
        d = min(r / math.tan(ang / 2), 0.45 * la, 0.45 * lb); rr = d * math.tan(ang / 2)
        p0, p1 = p + a * d, p + b * d
        bis = a + b; bis /= np.linalg.norm(bis); c = p + bis * (rr / math.sin(ang / 2))
        a0 = math.atan2(*(p0 - c)[::-1]); a1 = math.atan2(*(p1 - c)[::-1])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        for k in range(n + 1):
            t = a0 + da * k / n; out.append(c + rr * np.array([math.cos(t), math.sin(t)]))
    return np.array(out)


def safe_radii(P, radii, rim):
    """Fillet radii that survive an inset of `rim` (the slab's rounded rims): a convex fillet smaller than
    the rim radius would fold the inset cap, so it is raised to the rim radius; where the neighbouring
    edges are too short to hold that fillet the corner stays sharp (a mitred sharp corner insets cleanly)."""
    P = np.asarray(P, float); N = len(P); out = []
    for i in range(N):
        r = radii[i]
        if r <= 0: out.append(0.0); continue
        a = P[i - 1] - P[i]; b = P[(i + 1) % N] - P[i]; la, lb = np.linalg.norm(a), np.linalg.norm(b)
        convex = (a[0] * b[1] - a[1] * b[0]) * (1 if area2(P) > 0 else -1) < 0
        r = max(r, rim + 0.1) if convex else r
        ang = math.acos(np.clip(np.dot(a / la, b / lb), -1, 1))
        d = r / max(math.tan(ang / 2), 1e-6)
        out.append(r if d <= 0.45 * min(la, lb) else 0.0)
    return out


def shrink(P, d, c):
    """Pull a (roughly star-shaped about c) polygon inward by d mm."""
    P = np.asarray(P, float); v = P - np.asarray(c, float); L = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return np.asarray(c, float) + v * np.clip(1 - d / L, 0, 1)


def arc_pts(c, r, a0, a1, n):
    return [(c[0] + r * math.cos(D(a0 + (a1 - a0) * k / n)), c[1] + r * math.sin(D(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]


def dedup(P, eps=1e-6):
    P = np.asarray(P, float); out = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p - out[-1]) > eps: out.append(p)
    if np.linalg.norm(out[0] - out[-1]) <= eps: out.pop()
    return np.array(out)


# ====================================================================== solids
def clip_half(P, ycut, keep_above):
    """Sutherland-Hodgman clip of a polygon against the half plane y >= ycut (or <=)."""
    out = []; n = len(P)
    inside = lambda p: (p[1] >= ycut) if keep_above else (p[1] <= ycut)
    for i in range(n):
        a, b = P[i - 1], P[i]
        ia, ib = inside(a), inside(b)
        if ib:
            if not ia: t = (ycut - a[1]) / (b[1] - a[1]); out.append(a + t * (b - a))
            out.append(b)
        elif ia: t = (ycut - a[1]) / (b[1] - a[1]); out.append(a + t * (b - a))
    return np.array(out)


def cap_tris(Q, cut):
    """Triangulate a cap polygon; with cut, split it along y = cut first (needs 2 crossings)."""
    if cut is None or not (Q[:, 1].min() < cut < Q[:, 1].max()): return Q, ear_clip(Q)
    pts, tris = [], []
    for above in (True, False):
        R = dedup(clip_half(Q, cut, above))
        if len(R) < 3: continue
        R = ccw(R); t = ear_clip(R) + len(pts); pts += list(R); tris += list(t)
    return np.array(pts), np.array(tris).reshape(-1, 3)


def extrude(P2, z0, z1, r=0.0, seg=2, mat="M", sharp=38, caps=(True, True), cap_cut=None):
    """Extrude a simple polygon (local XY) along local Z from z0 to z1. r = edge round radius at the
    z0 / z1 rims (scalar or pair); seg = steps per round. Hard corners (> sharp deg) split normals."""
    P = ccw(dedup(P2)); n = len(P)
    r0, r1 = (r, r) if np.isscalar(r) else r
    if seg == 0: r0 = r1 = 0.0
    e = np.roll(P, -1, 0) - P; L = np.linalg.norm(e, axis=1) + 1e-12
    en = np.c_[e[:, 1], -e[:, 0]] / L[:, None]                       # outward edge normals
    prev = np.roll(en, 1, 0)
    bis = prev + en; bl = np.linalg.norm(bis, axis=1)
    bis = np.where(bl[:, None] > 1e-9, bis / (bl[:, None] + 1e-12), en)
    cosh = np.einsum("ij,ij->i", bis, en)
    miter = -bis / np.clip(cosh, 0.35, 1)[:, None]                     # inward offset per unit inset
    ent = []                                                            # (vertex, normal2d)
    Lp = np.roll(L, 1)
    for i in range(n):
        if np.dot(prev[i], en[i]) < math.cos(D(sharp)): ent += [(i, prev[i]), (i, en[i])]
        elif L[i] > 3.0 * Lp[i]: ent.append((i, en[i]))          # start of a long flat after a short fillet step
        elif Lp[i] > 3.0 * L[i]: ent.append((i, prev[i]))        # end of a long flat before a short fillet step
        else: ent.append((i, bis[i]))
    prof = []                                                           # (inset, z, ns, nz)
    if r0 > 0:
        for k in range(seg + 1):
            f = D(90 * k / seg); prof.append((r0 * (1 - math.sin(f)), z0 + r0 * (1 - math.cos(f)), math.sin(f), -math.cos(f)))
    else: prof.append((0.0, z0, 1.0, 0.0))
    if r1 > 0:
        for k in range(seg, -1, -1):
            f = D(90 * k / seg); prof.append((r1 * (1 - math.sin(f)), z1 - r1 * (1 - math.cos(f)), math.sin(f), math.cos(f)))
    else: prof.append((0.0, z1, 1.0, 0.0))
    Pp, Nn = [], []
    for (ins, z, ns, nz) in prof:
        for (i, nv) in ent:
            q = P[i] + miter[i] * ins
            Pp.append((q[0], q[1], z)); Nn.append((nv[0] * ns, nv[1] * ns, nz))
    m_ = len(ent); I = []
    for j in range(len(prof) - 1):
        if abs(prof[j][1] - prof[j + 1][1]) < 1e-9 and abs(prof[j][0] - prof[j + 1][0]) < 1e-9: continue
        for k in range(m_):
            k2 = (k + 1) % m_
            if ent[k][0] == ent[k2][0]: continue
            a, b, c, d = j * m_ + k, j * m_ + k2, (j + 1) * m_ + k, (j + 1) * m_ + k2
            I += [(a, b, d), (a, d, c)]
    parts = [fix_winding(Mesh(Pp, Nn, np.zeros((len(Pp), 2)), I, mat))]
    for (on, ins, z, nz) in ((caps[0], r0, z0, -1.0), (caps[1], r1, z1, 1.0)):
        if not on: continue
        Q, tri = cap_tris(P + miter * ins, cap_cut)
        cp = np.c_[Q, np.full(len(Q), z)]
        parts.append(fix_winding(Mesh(cp, np.tile((0, 0, nz), (len(Q), 1)), np.zeros((len(Q), 2)), tri, mat)))
    return merge(parts)


SWAP_XZ = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)


def xslab(outline_zy, x0, x1, r=0.0, seg=2, mat="M", sharp=38, caps=(True, True), cap_cut=None):
    """Side-profile slab: outline in (z, y), thickness along x from x0 to x1, rims rounded."""
    return extrude(outline_zy, x0, x1, r, seg, mat, sharp, caps, cap_cut).xf(SWAP_XZ)


def zprism(section_xy, z0, z1, r=0.0, seg=2, mat="M", sharp=38, caps=(True, True)):
    """Cross-section prism: section in (x, y), extruded along z."""
    return extrude(section_xy, z0, z1, r, seg, mat, sharp, caps)


def ray_poly(c, ang, poly):
    """Distance from c along direction ang to the closed polyline poly (first hit)."""
    d = np.array([math.cos(ang), math.sin(ang)]); best = None
    P = np.asarray(poly, float)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a; M = np.array([[d[0], -e[0]], [d[1], -e[1]]])
        det = np.linalg.det(M)
        if abs(det) < 1e-12: continue
        t, u = np.linalg.solve(M, a - c)
        if t > 1e-9 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best): best = t
    return best


def ring_face(outer, inner_fn, c, z, n, mat, nz=1.0):
    """Flat face at depth z between a convex outer polygon and an inner star-shaped boundary
    (inner_fn(angle) -> radius from c). Normal (0,0,nz)."""
    P, I = [], []
    for k in range(n + 1):
        a = 2 * math.pi * k / n
        ro = ray_poly(np.array(c), a, outer); ri = inner_fn(a)
        d = np.array([math.cos(a), math.sin(a)])
        P += [(c[0] + d[0] * ro, c[1] + d[1] * ro, z), (c[0] + d[0] * ri, c[1] + d[1] * ri, z)]
    for k in range(n):
        a, b, cc, dd = 2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 3
        I += [(a, b, dd), (a, dd, cc)]
    return fix_winding(Mesh(P, np.tile((0, 0, nz), (len(P), 1)), np.zeros((len(P), 2)), I, mat))


def lathe_x(prof, seg, mat, c_zy=(0, 0), sharp=40):
    """Lathe a (r, x) profile around an axis parallel to X through (z, y) = c_zy."""
    m = lathe(prof, seg, mat, sharp=sharp)          # axis +Y
    return m.xf(chain(T(0, c_zy[1], c_zy[0]), Rz(D(-90))))


def lathe_z(prof, seg, mat, c_xy=(0, 0), sharp=40, rot=0.0):
    """Lathe a (r, z) profile around an axis parallel to Z through (x, y) = c_xy."""
    m = lathe(prof, seg, mat, sharp=sharp)
    return m.xf(chain(T(c_xy[0], c_xy[1], 0), Rz(rot), Rx(D(90))))


def mirror_x(m):
    return m.xf(S(-1, 1, 1))


def rot_about_x(m, c_zy, deg):
    """Rotate mesh about an axis parallel to X through (z, y) = c_zy."""
    return m.xf(chain(T(0, c_zy[1], c_zy[0]), Rx(D(deg)), T(0, -c_zy[1], -c_zy[0])))


def slide_top(q):
    """Slide top from (+W, ~SIDE_FLAT) over to (-W, ~SIDE_FLAT): one circular arc (r 13.6) meeting the flat
    sides at a crease that is softened by a small fillet."""
    n = Lq(q, 18, 8, 4, 2); c = -2.1; R = SLIDE_TOP - c
    a_s = math.degrees(math.atan2(SIDE_FLAT - c, SLIDE_W))
    arc = [(R * math.cos(D(a)), c + R * math.sin(D(a))) for a in np.linspace(a_s, 180.0 - a_s, n + 1)]
    arc[0] = (SLIDE_W, SIDE_FLAT); arc[-1] = (-SLIDE_W, SIDE_FLAT)
    nf = Lq(q, 2, 1, 0, 0)
    if not nf: return arc
    poly = [(SLIDE_W, SIDE_FLAT - 6.0)] + arc + [(-SLIDE_W, SIDE_FLAT - 6.0)]
    rad = [0.0, 3.2] + [0.0] * (n - 1) + [3.2, 0.0]
    return [tuple(p) for p in round_poly(np.array(poly), rad, n=nf)[1:-1]]


SERR_Z0, SERR_Z1, SERR_N, SERR_GW, SERR_D = 4.0, 37.6, 23, 0.68, 0.6     # rear grip grooves
SERR_L = (SERR_Z1 - SERR_Z0 - SERR_N * SERR_GW) / (SERR_N + 1)            # land width


def serr_y():
    """Groove span on the flat side: from just above the bottom chamfer to the top crease."""
    return SLIDE_BOT + 0.85, slide_top(0)[0][1]


# ====================================================================== part collection
class Parts:
    def __init__(self): self.d = {}
    def add(self, part, m, node=None):
        if m is None or not len(m.I): return
        self.d.setdefault((part, node), []).append(m)
    def items(self):
        for (part, node), ms in self.d.items(): yield part, node, merge(ms)


NODE_PIVOT = {   # design (x, y, z) mm
    "Slide": (0.0, 0.0, 0.0),
    "Hammer": (0.0, HAMMER_PIN[1], HAMMER_PIN[0]),
    "Trigger": (0.0, -30.0, 90.0),
    "ThumbSafety": (0.0, SAFETY_PIN[1], SAFETY_PIN[0]),
    "GripSafety": (0.0, SAFETY_PIN[1], SAFETY_PIN[0]),
    "SlideStop": (0.0, STOP_PIN[1], STOP_PIN[0]),
}

M_STEEL = "M_1911_Steel"
M_CART = "M_1911_Cartridge"


# ---------------------------------------------------------------- slide
def slide_sections(q):
    top = slide_top(q)
    bev = 0.6 if q < 3 else 0.0
    sideR = [(-SLIDE_W, SLIDE_BOT + bev)] + ([(-SLIDE_W + bev, SLIDE_BOT)] if bev else [])
    sideL = ([(SLIDE_W - bev, SLIDE_BOT)] if bev else []) + [(SLIDE_W, SLIDE_BOT + bev)]
    breech = sideR + [(-6.2, SLIDE_BOT), (-6.2, -7.5), (6.2, -7.5), (6.2, SLIDE_BOT)] + sideL + top
    na = Lq(q, 8, 6, 4, 2)
    a0, a1 = math.degrees(math.atan2(3.69, -8.1)), math.degrees(math.atan2(3.69, 8.1))
    inner = [(8.9 * math.cos(D(a0 + (a1 - a0) * i / na)), 8.9 * math.sin(D(a0 + (a1 - a0) * i / na))) for i in range(na + 1)]
    U = sideR + [(-8.1, SLIDE_BOT)] + inner + [(8.1, SLIDE_BOT)] + sideL + top
    # ejection port: right wall (-X) cut between PORT y0..y1
    y0, y1 = PORT[2], PORT[3]
    low = sideR + [(-8.1, SLIDE_BOT), (-8.1, y0), (-SLIDE_W, y0)]
    xa = -math.sqrt(8.9 ** 2 - y1 ** 2); aa = math.degrees(math.atan2(y1, xa))
    inner2 = [(8.9 * math.cos(D(aa + (a1 - aa) * i / na)), 8.9 * math.sin(D(aa + (a1 - aa) * i / na))) for i in range(na + 1)]
    main = [(-SLIDE_W, y1)] + inner2 + [(8.1, SLIDE_BOT)] + sideL + top
    # serrated zone (LOD0): the flat sides drop to the groove floor between ya and yb; lands are added on top
    ya, yb = serr_y(); W_ = SLIDE_W; F_ = SLIDE_W - SERR_D
    serr = (sideR + [(-6.2, SLIDE_BOT), (-6.2, -7.5), (6.2, -7.5), (6.2, SLIDE_BOT)] + sideL +
            [(W_, ya), (F_, ya), (F_, yb)] + top + [(-F_, yb), (-F_, ya), (-W_, ya)])
    # nose: closed bottom around the recoil spring plug
    rn = 5.2
    nose = round_poly([(-SLIDE_W, DUST_BOT), (SLIDE_W, DUST_BOT)] + top, [rn, rn] + [0] * len(top), n=Lq(q, 4, 3, 1, 1))
    cav = [(-8.1, SLIDE_BOT)] + inner + [(8.1, SLIDE_BOT)]          # the bore-side cavity (breech face / nose back)
    return dict(breech=np.array(breech), U=np.array(U), low=np.array(low), main=np.array(main), serr=np.array(serr), nose=np.array(nose),
                cav=np.array(cav))


def keyhole_r(a, c=(0.0, -7.9)):
    """Distance from c to the keyhole boundary (bushing hole r 8.9 at y 0 U plug hole r 6.6 at y -14.5)."""
    d = np.array([math.cos(a), math.sin(a)]); best = 0.0
    for (cy, r) in ((0.0, 8.9), (-14.5, 6.6)):
        o = np.array(c) - (0, cy); b = np.dot(o, d); cc = np.dot(o, o) - r * r
        disc = b * b - cc
        if disc >= 0: best = max(best, -b + math.sqrt(disc))
    return best


def build_slide(P, q):
    sec = slide_sections(q)
    rr = Lq(q, 0.8, 0.6, 0.0, 0.0); sg = Lq(q, 2, 1, 0, 0)
    serr_on = q == 0
    # breech block (rear), rear rim rounded
    if q <= 2:   # keep the LOD0 section breaks so lower LODs land on the same atlas charts
        P.add("slide", zprism(sec["breech"], 0.0, 4.0, (rr, 0), sg, M_STEEL, caps=(True, False)), "Slide")
        P.add("slide", zprism(sec["serr" if serr_on else "breech"], 4.0, 37.6, 0, 0, M_STEEL, caps=(False, False)), "Slide")
        P.add("slide", zprism(sec["breech"], 37.6, BREECH_Z, 0, 0, M_STEEL, caps=(False, False)), "Slide")
    else:
        P.add("slide", zprism(sec["breech"], 0.0, BREECH_Z, (rr, 0), sg, M_STEEL, caps=(True, False)), "Slide")
    # breech face (visible through the port)
    Bp = shrink(ccw(sec["cav"]), 0.1, (0.0, -3.0)); bf = ear_clip(Bp)
    if q <= 2: P.add("slide_in", fix_winding(Mesh(np.c_[Bp, np.full(len(Bp), BREECH_Z + 0.5)], np.tile((0, 0, 1.0), (len(Bp), 1)), np.zeros((len(Bp), 2)), bf, M_STEEL)), "Slide")
    z0, z1 = PORT[0], PORT[1]
    if q <= 2:
        P.add("slide", zprism(sec["U"], BREECH_Z, z0, 0, 0, M_STEEL, caps=(False, False)), "Slide")
        P.add("slide", zprism(sec["low"], z0, z1, 0, 0, M_STEEL, caps=(False, False)), "Slide")
        P.add("slide", zprism(sec["main"], z0, z1, 0, 0, M_STEEL, caps=(False, False)), "Slide")
        P.add("slide", zprism(sec["U"], z1, NOSE_Z, 0, 0, M_STEEL, caps=(False, False)), "Slide")
        # port edge faces
        y0, y1 = PORT[2], PORT[3]
        xa = -math.sqrt(8.9 ** 2 - y1 ** 2)
        quad = np.array([(-SLIDE_W, y0), (-8.1, y0), (-8.1, 3.69), (xa, y1), (-SLIDE_W, y1)])
        for z, nz in ((z0, 1.0), (z1, -1.0)):
            tri = ear_clip(ccw(quad)); Q = ccw(quad)
            P.add("slide_port", fix_winding(Mesh(np.c_[Q, np.full(len(Q), z)], np.tile((0, 0, nz), (len(Q), 1)), np.zeros((len(Q), 2)), tri, M_STEEL)), "Slide")
    else:
        P.add("slide", zprism(sec["U"], BREECH_Z, NOSE_Z, 0, 0, M_STEEL, caps=(False, False)), "Slide")
    # nose: tube with keyhole bore, front rim bevelled
    nose = sec["nose"]
    if q <= 1:
        P.add("slide", zprism(nose, NOSE_Z, MUZ_Z - 0.8, 0, 0, M_STEEL, caps=(False, False)), "Slide")
        Nc = shrink(ccw(sec["cav"]), 0.1, (0.0, -3.0))
        P.add("slide", fix_winding(Mesh(np.c_[Nc, np.full(len(Nc), NOSE_Z - 0.5)], np.tile((0, 0, -1.0), (len(Nc), 1)), np.zeros((len(Nc), 2)), ear_clip(Nc), M_STEEL)), "Slide")
        # bevel ring: offset the nose outline inward by 0.8 at the front face
        cn = np.array([0.0, -6.0])
        Pn = ccw(nose); e = np.roll(Pn, -1, 0) - Pn; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
        bis = en + np.roll(en, 1, 0); bis /= np.linalg.norm(bis, axis=1, keepdims=True)
        inner = Pn - bis * 0.8
        nn = len(Pn); Pp = []; Nn = []; I = []
        for k in range(nn):
            Pp += [(Pn[k, 0], Pn[k, 1], MUZ_Z - 0.8), (inner[k, 0], inner[k, 1], MUZ_Z)]
            nv = np.array([bis[k, 0], bis[k, 1], 1.0]); nv /= np.linalg.norm(nv); Nn += [nv, nv]
        for k in range(nn):
            a, b, c, d = 2 * k, 2 * k + 1, 2 * ((k + 1) % nn), 2 * ((k + 1) % nn) + 1
            I += [(a, c, d), (a, d, b)]
        P.add("slide", fix_winding(Mesh(Pp, Nn, np.zeros((len(Pp), 2)), I, M_STEEL)), "Slide")
        nf = Lq(q, 48, 32)
        P.add("slide", ring_face(inner, keyhole_r, (0.0, -7.9), MUZ_Z, nf, M_STEEL), "Slide")
        # keyhole tunnel (inside, dark)
        kh = [(0.0 + keyhole_r(2 * math.pi * k / nf) * math.cos(2 * math.pi * k / nf), -7.9 + keyhole_r(2 * math.pi * k / nf) * math.sin(2 * math.pi * k / nf)) for k in range(nf)]
        P.add("dark", zprism(kh, MUZ_Z - 9, MUZ_Z, 0, 0, M_STEEL, caps=(False, False)).flip(), "Slide")
    else:
        P.add("slide", zprism(nose, NOSE_Z, MUZ_Z, 0, 0, M_STEEL, caps=(True, True)), "Slide")
    # serrations (LOD0): real grooves cut into the flat sides; lands + groove walls as part 'serr'
    if serr_on:
        ya, yb = serr_y(); W_ = SLIDE_W; F_ = SLIDE_W - SERR_D
        Pp, Nn, I = [], [], []
        def quad(a, b, c, d, n):
            k = len(Pp); Pp.extend([a, b, c, d]); Nn.extend([n] * 4); I.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)])
        z = SERR_Z0
        for k in range(SERR_N + 1):
            z2 = z + SERR_L
            quad((W_, ya, z), (W_, ya, z2), (W_, yb, z2), (W_, yb, z), (1.0, 0, 0))
            if k < SERR_N:
                quad((F_, ya, z2), (W_, ya, z2), (W_, yb, z2), (F_, yb, z2), (0, 0, 1.0))
                z3 = z2 + SERR_GW
                quad((F_, ya, z3), (W_, ya, z3), (W_, yb, z3), (F_, yb, z3), (0, 0, -1.0))
            z = z2 + SERR_GW
        lands = fix_winding(Mesh(Pp, Nn, np.zeros((len(Pp), 2)), I, M_STEEL))
        P.add("serr", lands, "Slide"); P.add("serr", mirror_x(lands), "Slide")
    # sights
    fs = [(191.6, 10.0), (199.8, 10.0), (199.8, 10.9), (198.6, 12.2), (196.6, 13.6), (194.4, 14.25), (192.0, 14.25), (191.6, 13.9)]
    if q == 3:
        fs = [(191.6, 10.0), (199.8, 10.0), (194.4, 14.25), (191.6, 14.25)]
    P.add("sights", xslab(fs, -1.0, 1.0, Lq(q, 0.3, 0.25, 0, 0), Lq(q, 1, 1, 0, 0), M_STEEL), "Slide")
    rs = [(26.0, 8.0), (36.5, 8.0), (36.5, 10.8), (34.6, 13.9), (33.2, 16.0), (26.4, 16.0), (26.0, 15.6)]
    if q <= 1:
        for xa_, xb_ in ((1.2, 5.6), (-5.6, -1.2)):
            P.add("sights", xslab(rs, xa_, xb_, Lq(q, 0.35, 0.3, 0, 0), Lq(q, 1, 1, 0, 0), M_STEEL), "Slide")
        rsc = [(p[0], min(p[1], 14.5)) for p in rs]
        rsc = dedup(np.array([(26.0, 8.0), (36.5, 8.0), (36.5, 10.8), (35.0, 13.3), (34.2, 14.5), (26.0, 14.5)]))
        P.add("sights", xslab(rsc, -1.3, 1.3, 0, 0, M_STEEL), "Slide")
    else:
        if q == 3: rs = [(26.0, 8.0), (36.5, 8.0), (33.2, 16.0), (26.0, 16.0)]
        P.add("sights", xslab(rs, -5.6, 5.6, 0, 0, M_STEEL), "Slide")
    # bushing collar, recoil spring plug
    sb = Lq(q, 40, 16, 8, 8)
    if q <= 2:
        P.add("bushing", lathe_z([(8.78, 196.0), (8.78, 203.35), (8.5, 203.9), (7.5, 203.9), (7.5, 196.0)], sb, M_STEEL), "Slide")
    if q <= 1:
        P.add("plug", lathe_z([(6.3, 196.0), (6.3, 203.25), (6.05, 203.65), (5.4, 203.75), (4.6, 203.55), (2.4, 203.2), (0.0, 203.12)], Lq(q, 32, 14), M_STEEL, c_xy=(0, -14.5)), "Slide")
    elif q == 2:
        P.add("plug", lathe_z([(6.3, 200.0), (6.3, 203.5), (0.0, 203.3)], 8, M_STEEL, c_xy=(0, -14.5)), "Slide")
    if q <= 1:
        # firing pin stop, firing pin, extractor tail on the rear face
        fps = round_poly([(-5.0, -7.2), (5.0, -7.2), (5.0, 7.6), (-5.0, 7.6)], [1.2, 1.2, 0.6, 0.6], n=2)
        P.add("slide_rear", zprism(fps, -0.35, 0.3, (0.2, 0), 1, M_STEEL, caps=(True, False)), "Slide")
        if q == 0: P.add("slide_rear", lathe_z([(0.0, -0.6), (1.4, -0.55), (1.75, -0.4), (1.75, 0.2)], 16, M_STEEL), "Slide")
        ext = round_poly([(-8.9, 2.2), (-5.4, 2.2), (-5.4, 6.4), (-8.9, 6.4)], 0.5, n=1)
        P.add("slide_rear", zprism(ext, -0.3, 0.3, (0.15, 0), 1, M_STEEL, caps=(True, False)), "Slide")


# ---------------------------------------------------------------- barrel (frame-fixed; no tilt)
def build_barrel(P, q):
    sb = Lq(q, 40, 14, 8, 6)
    if q >= 3: return
    if q == 2:
        P.add("barrel", lathe_z([(7.35, 180.0), (7.35, 204.0), (5.95, 204.0)], sb, M_STEEL))
        P.add("dark", lathe_z([(5.95, 204.0), (5.6, 199.0), (0.0, 199.0)], sb, M_STEEL))
        return
    P.add("barrel", lathe_z([(0.0, BREECH_Z), (8.5, BREECH_Z), (8.5, 98.0), (7.35, 101.0), (7.35, 203.5), (7.0, 204.0), (5.95, 204.0)], sb, M_STEEL))
    P.add("dark", lathe_z([(5.95, 204.0), (5.6, 203.6), (5.6, 196.0), (0.0, 196.0)], sb, M_STEEL))
    hood = round_poly([(-5.4, 3.0), (5.4, 3.0), (5.4, 7.9), (-5.4, 7.9)], [0, 0, 1.2, 1.2], n=2)
    P.add("barrel", zprism(hood, BREECH_Z, 92.0, 0, 0, M_STEEL, caps=(True, True)))


# ---------------------------------------------------------------- frame
def frame_outline(q):
    """Side outline of the frame (z, y) incl. dust cover, guard opening top, grip; relief cut excluded."""
    fs_top = G(S_at_y(-41.6, T_FRONT), T_FRONT)
    scallop = [(86.0, DUST_BOT), (81.4, DUST_BOT - 0.8), (77.6, -27.2), (75.2, -30.2), (74.3, -34.5), (fs_top[0], fs_top[1])]
    bot_f = G(S_BOT, T_FRONT); bot_r = G(S_BOT, 1.5)
    rear = [G(s, 1.5) for s in np.linspace(S_BOT, S_at_y(-40.0, 1.5), 4)]
    tang = [(13.0, -34.0), (6.6, -29.4), (2.4, -25.4), (0.2, -21.0), (-0.2, -17.5), (0.6, -15.0)]
    pts = [(0.6, -14.5), (NOSE_Z, -14.5), (NOSE_Z, DUST_BOT)] + scallop + [bot_f, bot_r] + rear[1:] + tang
    pts = dedup(np.array(pts))
    rad = np.full(len(pts), 1.0)
    for i, p in enumerate(pts):
        if abs(p[0] - NOSE_Z) < 1e-6 and abs(p[1] - DUST_BOT) < 1e-6: rad[i] = 1.6
        if np.allclose(p, bot_f): rad[i] = 2.2
        if np.allclose(p, bot_r): rad[i] = 1.5
        if np.allclose(p, fs_top): rad[i] = 2.0
    return round_poly(pts, safe_radii(pts, rad, 1.6), n=Lq(q, 4, 2, 1, 0)), scallop


def build_frame(P, q):
    out, scallop = frame_outline(q)
    r = Lq(q, 1.5, 1.3, 1.0, 0.0); sg = Lq(q, 4, 1, 1, 0)
    fr = xslab(out, -FRAME_W, FRAME_W, r, sg, M_STEEL, cap_cut=GRIP_CUT)
    g, sgn, cen = _groups(fr)
    low = (g == 0) & (cen[:, 1] < GRIP_CUT) & (cen[:, 2] < 76.0)
    P.add("frame", submesh(fr, ~low)); P.add("frame_grip", submesh(fr, low))
    # relief cut behind the trigger: crescent at reduced width
    if q <= 1:
        sc = np.array(scallop)
        inner = [(p[0] + 0.9, p[1]) for p in sc]
        Qp = [sc[0] + (0.6, 0.0)] + [tuple(p) for p in sc[1:]][::-1][0:0]
        crescent = np.array([(87.0, DUST_BOT)] + [(p[0] - 0.9, p[1] - 0.2) for p in sc[1:-1]] + [(sc[-1][0] - 0.6, sc[-1][1] - 0.6),
                             G(S_at_y(-41.6, T_FRONT) + 0.6, T_FRONT - 0.2), (sc[-1][0] + 3.2, sc[-1][1] + 6.5), (80.0, DUST_BOT)])
        P.add("frame", xslab(crescent, -RELIEF_W, RELIEF_W, 1.6, 3, M_STEEL))
    # trigger guard: flat-sided slab (9.2 wide, 4.6 deep section) with a rounded front, grown out of the dust
    # cover and the front strap (its ends are buried in the frame)
    P.add("guard", xslab(guard_outline(q), -GUARD_W, GUARD_W, Lq(q, 1.1, 1.0, 0.6, 0), Lq(q, 2, 1, 1, 0), M_STEEL))


RELIEF_W, GUARD_W = 7.9, 4.6


def guard_outline(q):
    na = Lq(q, 20, 8, 4, 3)
    c = (106.5, -31.0); th = 4.6
    zr = G(S_at_y(-44.0, T_FRONT), T_FRONT)[0] - 4.0                 # rear ends buried in the front strap
    outer = [(c[0] + 13.0 * math.cos(D(a)), c[1] + 14.4 * math.sin(D(a))) for a in np.linspace(62, -90, na + 1)]
    inner = [(c[0] + (13.0 - th) * math.cos(D(a)), c[1] + (14.4 - th) * math.sin(D(a))) for a in np.linspace(-90, 62, na + 1)]
    yb = c[1] - 14.4
    return np.array(outer + [(zr, yb), (zr, yb + th)] + inner)

def loft(rings, cap_end=True, mat=M_STEEL):
    """Rings (k, n, 3) with matching vertex order -> side quads (+ fan cap on the last ring)."""
    R = np.asarray(rings, float); k, n, _ = R.shape
    Pp = R.reshape(-1, 3); I = []
    for j in range(k - 1):
        for i in range(n):
            a, b, c, d = j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n
            I += [(a, b, d), (a, d, c)]
    m = Mesh(Pp, np.zeros_like(Pp), np.zeros((len(Pp), 2)), I, mat)
    m = weld_normals(m, keep_sharp=50) if "keep_sharp" in weld_normals.__code__.co_varnames else weld_normals(m)
    parts = [m]
    if cap_end:
        L = R[-1]; cen = L.mean(0); d = R[-1].mean(0) - R[-2].mean(0); d /= np.linalg.norm(d) + 1e-12
        cp = np.vstack([L, cen]); ci = [(i, (i + 1) % n, n) for i in range(n)]
        parts.append(Mesh(cp, np.tile(d, (n + 1, 1)), np.zeros((n + 1, 2)), ci, mat))
    out = merge(parts)
    return fix_winding_outward(out)


def fix_winding_outward(m):
    """Orient triangles away from the mesh centroid (convex-ish lofts) and set flat-ish normals if missing."""
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); c = m.P.mean(0)
    bad = np.einsum("ij,ij->i", fn, t.mean(1) - c) < 0
    m.I[bad] = m.I[bad][:, ::-1]
    return m


def tang_rings(q):
    """Grip safety tang behind the frame: sections (x, y) at z from +1 (inside the body) to the tip."""
    nz_ = Lq(q, 11, 5, 3, 2); nr = Lq(q, 3, 1, 0, 0)
    zs = list(np.linspace(1.0, -8.2, nz_ // 2 + 1)) + [-8.2 - 4.1 * math.sin(D(90 * k / (nz_ - nz_ // 2))) for k in range(1, nz_ - nz_ // 2 + 1)]
    rings = []
    for z in zs:
        u = np.clip((1.0 - z) / 13.3, 0, 1)
        top = -19.55 - 1.9 * u ** 2.0                                  # top droops toward the tip
        bot = -27.9 + 1.9 * u ** 0.9                                   # tapering underside
        w = 7.5 - 0.6 * u
        if z < -8.2: w = 3.4 + (w - 3.4) * math.sqrt(max(0.0, 1 - ((-8.2 - z) / 4.15) ** 2))
        hw = max(w, 1.2); hh = (top - bot) / 2; yc = (top + bot) / 2
        rr = min(1.3, hw * 0.45, hh * 0.45)
        sec = round_poly(np.array([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]), [rr] * 4, n=max(nr, 1)) if nr else np.array([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)])
        rings.append([(p[0], p[1] + yc, z) for p in sec])
    return rings


def build_grip_safety(P, q):
    zb = G(S_at_y(-52.0), 0.0)
    out = [(6.0, -20.0), (-0.2, -19.55), (-0.2, -27.9), (1.0, -28.9),
           (5.0, -30.6), (10.5, -33.8), (15.0, -37.8), (G(S_at_y(-43.0), 0)[0], -43.0), zb, G(S_at_y(-52.0) + 1.5, 10.0), (24.0, -38.0), (14.0, -27.0)]
    out = round_poly(np.array(out), [0, 0, 0, 0, 0, 0, 0, 3.0, 0.6, 0, 0, 0], n=Lq(q, 3, 2, 1, 0))
    P.add("gripsafety", xslab(out, -7.7, 7.7, Lq(q, 1.0, 0.9, 0.6, 0), Lq(q, 2, 1, 1, 0), M_STEEL), "GripSafety")
    if q <= 2: P.add("gripsafety", loft(tang_rings(q)), "GripSafety")
    else: P.add("gripsafety", xslab(np.array([(0.5, -19.6), (-12.0, -20.6), (-12.4, -24.4), (0.5, -27.9)]), -7.0, 7.0, 0, 0, M_STEEL), "GripSafety")

def msh_bulge(u):
    sm = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    return 6.0 * np.sin(0.5 * math.pi * np.clip(u / 0.78, 0, 1)) ** 1.15 * (1 - 0.32 * sm(0.80, 1.0, u))


def build_msh(P, q):
    s0 = S_at_y(-52.0); n = Lq(q, 24, 8, 4, 2)
    back = [G(s0 + (S_BOT - s0) * k / n, -msh_bulge(k / n)) for k in range(n + 1)]
    out = back + [G(S_BOT, 10.0), G(s0, 10.0)]
    P.add("msh", xslab(np.array(out), -7.9, 7.9, Lq(q, 1.1, 1.0, 0.7, 0), Lq(q, 2, 1, 1, 0), M_STEEL))
    if q <= 1:
        # lanyard loop (axis along X) below the bottom rear
        c = G(S_BOT + 1.2, 4.6)
        from assets import torus_ring
        m = torus_ring(3.0, 1.05, 0.0, Lq(q, 16, 10), M_STEEL, n=Lq(q, 8, 6))
        m = m.xf(chain(T(0, c[1], c[0]), Rz(D(90))))
        P.add("lanyard", m)


# ---------------------------------------------------------------- grips
PANEL_TOP = -29.6


def panel_outline(q):
    """Grip panel: rounded rectangle (top edge parallel to the slide, front / rear edges along the grip axis,
    bottom flush with the frame) with a concave relief around the magazine catch at the front-top corner."""
    sb = S_BOT - 0.4; t0, t1 = 2.2, 47.0; rn_ = 5.9
    cz, cy = MAGCATCH
    # relief arc end points: on the top edge (y = PANEL_TOP) and on the front edge (t = t1)
    zt = cz - math.sqrt(rn_ ** 2 - (PANEL_TOP - cy) ** 2)
    sc = (cz - Q0[0]) * GA[0] + (cy - Q0[1]) * GA[1]
    tc = (cz - Q0[0]) * GF[0] + (cy - Q0[1]) * GF[1]
    sf = sc + math.sqrt(rn_ ** 2 - (t1 - tc) ** 2)
    pf = G(sf, t1)
    a0 = math.atan2(pf[1] - cy, pf[0] - cz); a1 = math.atan2(PANEL_TOP - cy, zt - cz)
    corner = np.array(G(S_at_y(PANEL_TOP, t1), t1)); na = Lq(q, 8, 5, 3, 2)
    best = None
    for a1c in (a1, a1 - 2 * math.pi, a1 + 2 * math.pi):          # sweep through the panel side (away from the corner)
        if abs(a1c - a0) > 2 * math.pi: continue
        am = (a0 + a1c) / 2; dm = np.hypot(cz + rn_ * math.cos(am) - corner[0], cy + rn_ * math.sin(am) - corner[1])
        if best is None or dm > best[0]: best = (dm, a1c)
    a1 = best[1]
    arc = [(cz + rn_ * math.cos(a0 + (a1 - a0) * k / na), cy + rn_ * math.sin(a0 + (a1 - a0) * k / na)) for k in range(na + 1)]
    tr = G(S_at_y(PANEL_TOP, t0), t0)
    pts = [G(sb, t0), G(sb, t1)] + arc + [tr]
    rad = [6.5, 4.5] + [1.2] + [0] * (len(arc) - 2) + [1.2] + [4.0]
    return round_poly(np.array(pts), safe_radii(pts, rad, 2.3), n=Lq(q, 5, 3, 2, 0))

SCREWS = [(S_at_y(-40.5, 24.0), 24.0, 28.0), (S_BOT - 10.5, 24.6, -61.0)]   # (s, t, slot angle deg)


def build_grips(P, q):
    out = panel_outline(q)
    pl = xslab(out, FRAME_W, FRAME_W + 4.3, (0, Lq(q, 2.2, 2.0, 0, 0)), Lq(q, 4, 2, 0, 0), M_STEEL)
    P.add("grip_L", pl); P.add("grip_R", mirror_x(pl))
    if q >= 2: return
    xo = FRAME_W + 4.3
    for (s, t, ang) in SCREWS:
        z, y = G(s, t)
        if q == 1:   # third person: ring + domed head, slot in the texture
            m = merge([lathe_x([(6.3, xo - 0.2), (5.6, xo + 0.42), (3.45, xo + 0.42)], 10, M_STEEL, (z, y)),
                       lathe_x([(3.3, xo + 0.1), (2.4, xo + 0.65), (0.0, xo + 0.8)], 10, M_STEEL, (z, y))])
            P.add("screws", m); P.add("screws_R", mirror_x(m)); continue
        nr = 40
        donut = lathe_x([(3.45, xo - 0.2), (3.45, xo + 0.42), (5.4, xo + 0.42), (6.05, xo + 0.25), (6.4, xo - 0.2)][::-1], nr, M_STEEL, (z, y))
        hp = []
        for sgn in (1, -1):
            half = [(0.45, -3.15), (0.45, 3.15)] + [(3.2 * math.cos(D(a)), 3.2 * math.sin(D(a))) for a in np.linspace(80, -80, 9)]
            hp.append(np.array([(sgn * p[0], p[1]) for p in half]))
        for side, part in ((1, "screws"), (-1, "screws_R")):
            ms = [donut]
            for half in hp:
                h = xslab(half, xo - 0.1, xo + 0.75, (0, 0.45), 2, M_STEEL)
                ms.append(h.xf(chain(T(0, y, z), Rx(D(ang)))))
            ms.append(lathe_x([(0.6, xo - 0.1), (0.6, xo + 0.25), (0.0, xo + 0.25)], 8, M_STEEL, (z, y)))
            m = merge(ms)
            if side < 0: m = mirror_x(m)
            P.add(part, m)


# ---------------------------------------------------------------- hammer, trigger, controls
def hammer_outline():
    """A1 wide spur hammer, down: spur (top ~2.5 mm under the slide top, rear end rounded, checkered in the
    maps) over a short concave neck; below it the body's rear face is an arc about the hammer pin (r 15) so
    it swings clear of the grip safety tang."""
    spur = [(-0.3, 6.6), (-2.8, 8.6), (-6.0, 9.1), (-8.8, 8.3), (-10.4, 6.2), (-10.6, 3.6), (-9.7, 1.1), (-8.4, -2.0), (-7.6, -5.6)]
    hz, hy = HAMMER_PIN; R_ = 15.0
    arc = [(hz + R_ * math.cos(D(a)), hy + R_ * math.sin(D(a))) for a in np.linspace(150, 168, 6)]
    body = [(-5.0, -18.0), (0.0, -19.6), (6.0, -22.0), (12.4, -18.4), (10.6, -13.8), (5.0, -12.2), (-0.3, -12.5)]
    pts = spur + arc + body
    rad = [1.0, 1.6, 2.4, 2.2, 1.8, 1.6, 1.8, 2.0, 1.5] + [0] * len(arc) + [1.0, 1.0, 1.5, 2.0, 1.5, 0, 0]
    return np.array(pts), rad


HAMMER, HAMMER_R = hammer_outline()

def build_hammer(P, q):
    out = round_poly(np.array(HAMMER), HAMMER_R, n=Lq(q, 4, 2, 0, 0))
    if q == 3: out = np.array([HAMMER[i] for i in (0, 2, 3, 5, 7, 9, 12, 15, 18, 20)])
    P.add("hammer", xslab(out, -3.7, 3.7, Lq(q, 0.8, 0.7, 0, 0), Lq(q, 2, 1, 0, 0), M_STEEL), "Hammer")


TRIGGER = [(84.0, -21.0), (93.7, -21.0), (94.1, -24.5), (94.3, -28.5), (94.1, -32.4), (93.5, -35.0), (85.4, -35.3),
           (84.8, -31.5), (84.3, -26.0)]

def build_trigger(P, q):
    """A1 trigger: short solid bow, flat front face (vertical grooves in the maps), rounded toe."""
    out = round_poly(np.array(TRIGGER), [0, 0, 0, 0, 0, 1.6, 1.2, 0, 0], n=Lq(q, 3, 2, 1, 0))
    if q == 3: out = np.array([TRIGGER[i] for i in (0, 1, 3, 5, 6, 8)])
    P.add("trigger", xslab(out, -4.1, 4.1, Lq(q, 0.6, 0.5, 0, 0), Lq(q, 2, 1, 0, 0), M_STEEL), "Trigger")

def build_controls(P, q):
    xs = FRAME_W - 0.2
    # thumb safety (left), shown 'off' (down)
    if q == 3: return
    c = SAFETY_PIN; nr = Lq(q, 10, 6, 3, 2)
    lobe = arc_pts(c, 4.3, 90, 270, nr)
    body = [(14.0, -28.4), (26.0, -26.6), (31.4, -26.3), (33.2, -24.9), (32.8, -22.0), (26.0, -21.3)]
    sa = round_poly(np.array(lobe + body), [0] * len(lobe) + [0, 2.0, 1.2, 1.2, 1.0, 0], n=Lq(q, 2, 1, 1, 1))
    P.add("safety", xslab(sa, xs, xs + 1.8, (0, Lq(q, 0.5, 0.4, 0, 0)), Lq(q, 1, 1, 0, 0), M_STEEL), "ThumbSafety")
    # thumb pad: a short shelf standing out from the lever, checkered on top and face (maps)
    pad = round_poly(np.array([(25.2, -26.4), (31.4, -26.3), (33.2, -24.9), (32.8, -22.0), (25.2, -21.4)]), [0.8, 1.2, 1.2, 1.0, 0.8], n=Lq(q, 2, 1, 1, 0))
    if q <= 1:
        P.add("safety", xslab(pad, xs, xs + 4.3, (0, Lq(q, 0.7, 0.6, 0.3, 0)), Lq(q, 2, 1, 1, 0), M_STEEL), "ThumbSafety")
    # slide stop (left): pin head at the front, slim lever along the frame edge, raised checkered thumb piece
    c = STOP_PIN
    head = arc_pts(c, 4.7, 100, -110, Lq(q, 12, 7, 4, 2))
    ss = np.array(head + [(84.0, -23.6), (72.6, -22.4), (70.8, -24.4), (64.2, -24.9), (60.9, -23.5), (60.5, -17.8), (62.5, -15.9),
                          (STOP_PIN[0] - 0.9, -15.9)])
    ss = round_poly(ss, [0] * len(head) + [3.0, 1.2, 1.4, 1.6, 1.4, 1.4, 1.0, 0], n=Lq(q, 2, 1, 1, 0))
    P.add("slidestop", xslab(ss, xs, xs + 1.9, (0, Lq(q, 0.5, 0.4, 0, 0)), Lq(q, 1, 1, 0, 0), M_STEEL), "SlideStop")
    if q <= 1:
        tp = round_poly(np.array([(60.9, -23.5), (64.2, -24.9), (70.8, -24.4), (71.4, -16.2), (62.5, -15.9), (60.5, -17.8)]), [1.0, 1.4, 1.4, 1.0, 1.0, 1.0], n=Lq(q, 2, 1, 1, 0))
        P.add("slidestop", xslab(tp, xs, xs + 3.5, (0, Lq(q, 0.7, 0.6, 0.3, 0)), Lq(q, 2, 1, 1, 0), M_STEEL), "SlideStop")
    if q <= 1:
        P.add("slidestop", lathe_x([(0.0, xs + 2.45), (1.6, xs + 2.4), (2.1, xs + 2.15), (2.25, xs + 1.4)], Lq(q, 16, 10), M_STEEL, c), "SlideStop")
    # magazine catch button (left) and flush end (right)
    if q <= 1:
        nr = Lq(q, 28, 12, 8)
        P.add("magcatch", lathe_x([(0.0, FRAME_W + 2.4), (3.9, FRAME_W + 2.35), (4.55, FRAME_W + 2.0), (4.8, FRAME_W + 1.4), (4.8, FRAME_W - 0.5)], nr, M_STEEL, MAGCATCH))
        P.add("magcatch", mirror_x(lathe_x([(0.0, FRAME_W + 0.4), (3.2, FRAME_W + 0.38), (3.8, FRAME_W + 0.1), (3.8, FRAME_W - 0.5)], nr, M_STEEL, MAGCATCH)))
    if q <= 1:
        # plunger tube between safety and slide stop
        cz = (FRAME_W + 2.15, -19.4)
        prof = [(0.0, 34.0), (1.25, 34.1), (1.45, 34.9), (2.45, 35.1), (2.8, 35.6), (2.8, 58.2), (2.45, 58.7), (1.45, 58.9), (1.25, 59.6), (0.0, 59.7)]
        P.add("plunger", lathe_z(prof, Lq(q, 20, 8), M_STEEL, c_xy=cz))
        # pins: (z, y, r, sides)
        pins = [(HAMMER_PIN, 2.0, (1, -1)), ((16.0, -24.0), 1.6, (-1,)), (SAFETY_PIN, 2.5, (-1,)), (STOP_PIN, 2.2, (-1,)),
                (G(S_BOT - 3.4, 3.3), 1.45, (1, -1))]
        for (c, r, sides) in pins:
            m = lathe_x([(0.0, FRAME_W + 0.42), (r * 0.8, FRAME_W + 0.38), (r, FRAME_W + 0.2), (r, FRAME_W - 0.4)][Lq(q, 0, 1):], Lq(q, 20, 6), M_STEEL, c)
            for sd in sides: P.add("pins", m if sd > 0 else mirror_x(m))


# ---------------------------------------------------------------- magazine + cartridge
MAG_T0, MAG_T1, MAG_HW = 14.4, 48.0, 7.15


def mag_cut_y(z):
    """Top of the magazine tube (horizontal cut planes): feed lips at the rear, lower at the front."""
    return -9.6 if z < 58.0 else -9.6 - (z - 58.0) * 0.55


def cartridge_profile(q):
    nb = Lq(q, 7, 5, 3, 2)
    p = [(0.0, 0.0), (2.3, 0.0), (5.7, 0.0), (6.02, 0.3), (6.02, 1.0), (5.75, 1.25), (5.1, 1.6), (5.1, 2.25), (6.02, 3.05),
         (6.0, 22.0), (5.98, 22.8), (5.74, 22.8), (5.74, 25.0)]
    if q >= 2: p = [(0.0, 0.0), (6.02, 0.0), (6.02, 1.0), (5.2, 1.6), (5.2, 2.2), (6.02, 3.0), (5.98, 22.8), (5.74, 22.8), (5.74, 25.0)]
    for k in range(1, nb + 1):
        f = D(90 * k / nb); p.append((5.74 * math.cos(f) ** 0.92 if k < nb else 0.0, 25.0 + 7.4 * math.sin(f)))
    return p


def cartridge_mesh(q):
    """.45 ACP round along +Z, case head at z = 0 (mm). UV: u = around, v = position along the round."""
    prof = cartridge_profile(q)
    m = lathe(prof, Lq(q, 18, 12, 8, 6), M_CART, sharp=50)
    # v from the profile's axial/radial walk: base disc 0..0.18, case 0.18..0.70, bullet 0.70..1
    y = m.P[:, 1]; r = np.sqrt(m.P[:, 0] ** 2 + m.P[:, 2] ** 2)
    v = np.where(y < 0.01, 0.17 * r / 6.02, np.where(y < 22.79, 0.18 + 0.52 * y / 22.8, 0.70 + 0.30 * (y - 22.8) / 9.6))
    v = np.where((y >= 22.79) & (r > 5.9) & (y < 22.81), 0.70 - 0.004, v)
    u = (np.arctan2(m.P[:, 0], m.P[:, 2]) / (2 * math.pi)) % 1.0
    m.UV = np.c_[u, v]
    return m.xf(Rx(D(90)))


def build_magazine(P, q, with_round=True):
    """Magazine in the pistol (design frame), node 'Magazine'."""
    nd = "Magazine"
    # body tube: rounded-rect section (x, t) extruded along the grip axis from the floor plate to above the cut
    sec_t = round_poly(np.array([(-MAG_HW, MAG_T0), (MAG_HW, MAG_T0), (MAG_HW, MAG_T1), (-MAG_HW, MAG_T1)]), [1.2, 1.2, 4.5, 4.5], n=Lq(q, 3, 2, 1, 0))
    ring = []
    for (x, t) in sec_t:
        zb, yb = G(S_BOT, t)
        # top: along -GA until y = cut(z)
        # solve yb + k*COS18 = cut(zb + k*SIN18)
        lo, hi = 0.0, 140.0
        for _ in range(40):
            k = (lo + hi) / 2; z = zb + k * SIN18; yy = yb + k * COS18
            if yy < mag_cut_y(z): lo = k
            else: hi = k
        ring.append(((x, yb, zb), (x, yb + lo * COS18, zb + lo * SIN18)))
    n = len(ring); Pp, Nn, I = [], [], []
    for (x, t), (b, tp) in zip(sec_t, ring):
        Pp += [b, tp]
    Pp = np.array(Pp)
    cen = np.array([0.0, *G(S_BOT, (MAG_T0 + MAG_T1) / 2)[::-1]])
    for k in range(n):
        a, b_, c, d = 2 * k, 2 * k + 1, 2 * ((k + 1) % n), 2 * ((k + 1) % n) + 1
        I += [(a, c, d), (a, d, b_)]
    # outward normals: from the section centre, perpendicular to the axis
    axis = np.array([0.0, COS18, SIN18])
    Nn = []
    for p in Pp:
        v = p - cen; v = v - axis * np.dot(v, axis); Nn.append(v / (np.linalg.norm(v) + 1e-9))
    body = fix_winding(Mesh(Pp, Nn, np.zeros((len(Pp), 2)), I, M_STEEL))
    if q <= 2:
        P.add("mag", body, nd)
        P.add("mag_in", body.flip(), nd)
    # floor plate: slightly larger, 1.2 mm below the frame bottom
    fp = round_poly(np.array([(-MAG_HW - 0.45, MAG_T0 - 0.7), (MAG_HW + 0.45, MAG_T0 - 0.7), (MAG_HW + 0.45, MAG_T1 + 0.8), (-MAG_HW - 0.45, MAG_T1 + 0.8)]), [1.4, 1.4, 4.6, 4.6], n=Lq(q, 3, 2, 1, 0))
    plate = extrude(fp, -1.2, 0.05, (Lq(q, 0.5, 0.4, 0, 0), 0), Lq(q, 1, 1, 0, 0), M_STEEL)   # local: x=x, y=t, z=-s
    Mfp = np.eye(4); Mfp[:3, 0] = (1, 0, 0); Mfp[:3, 1] = (0, GF[1], GF[0]); Mfp[:3, 2] = (0, -GA[1], -GA[0])
    zb0, yb0 = G(S_BOT, 0.0); Mfp[:3, 3] = (0, yb0, zb0)
    P.add("magbase", plate.xf(Mfp), nd)
    if q >= 2 or not with_round: return
    # feed lips (rear 15 mm), follower, top round
    zr0 = G(S_at_y(-12.0, MAG_T0), MAG_T0)[0]
    for sgn in (1, -1):
        lip = np.array([(sgn * (MAG_HW - 0.1), -9.6), (sgn * (MAG_HW - 0.1), -10.8), (sgn * 4.6, -9.9), (sgn * 4.9, -9.2)])
        P.add("mag", zprism(lip, zr0 + 1.0, zr0 + 17.0, 0, 0, M_STEEL), nd)
    cz = zr0 + 0.8
    rnd = cartridge_mesh(Lq(q, 1, 2)).xf(T(0.0, -13.85, cz))
    P.add("round", rnd, nd)


# ====================================================================== atlas (unique UVs)
ATLAS_W = 2048
FLAT_PARTS = {"dark", "slide_in", "mag_in"}          # interiors: one dark swatch
NO_ATLAS = {"round"}                                  # cartridge has its own material / UVs
NOSPLIT = {"serr"}
DENS = {"mag": 0.5, "frame_grip": 0.4, "barrel": 0.75, "plug": 0.8, "slide_in": 1.0}
_ATLAS = {}
GRIP_CUT = -33.0                                      # frame side faces below this line live under the grip panels


def _proj(P, g, sg):
    """Chart projection (u, v) in mm and depth (larger = nearer the viewer along the chart axis)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    if g == 0: uv = np.c_[-z, -y] if sg > 0 else np.c_[z, -y]; dep = sg * x
    elif g == 1: uv = np.c_[z, x] if sg > 0 else np.c_[z, -x]; dep = sg * y
    else: uv = np.c_[x, -y] if sg > 0 else np.c_[-x, -y]; dep = sg * z
    return uv, dep


def _groups(m):
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    g = np.abs(fn).argmax(1); sg = np.sign(fn[np.arange(len(fn)), g]); sg[sg == 0] = 1
    return g, sg.astype(int), t.mean(1)


def _hidden(part, g, sg, c):
    """Faces nobody sees (against the frame / under the slide) -> dark swatch."""
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    h = np.zeros(len(c), bool)
    if part == "grip_L": h |= (g == 0) & (sg < 0)
    if part == "grip_R": h |= (g == 0) & (sg > 0)
    if part in ("frame", "frame_grip"): h |= (g == 1) & (sg > 0) & (y > -15.2) & (z > 0.8) & (z < 60.0)
    if part in ("safety", "slidestop", "screws", "plunger"): h |= (g == 0) & (sg < 0) & (np.abs(x) < FRAME_W + 0.3)
    if part in ("screws_R",): h |= (g == 0) & (sg > 0)
    return h


def _components(m, sel):
    """Connected components (shared positions) of the selected triangles."""
    tri = np.nonzero(sel)[0]
    key = np.round(m.P / 1e-4).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.reshape(-1)
    par = np.arange(vid.max() + 1)
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for t in tri:
        a, b, c = vid[m.I[t]]
        ra, rb, rc = find(a), find(b), find(c)
        par[rb] = ra; par[find(rc)] = ra
    roots = np.array([find(vid[m.I[t, 0]]) for t in tri])
    _, comp = np.unique(roots, return_inverse=True)
    return tri, comp


def _shelf(rects, W, H):
    """Skyline bottom-left packer. rects: (key, w, h) px. Returns {key: (x, y)} or None."""
    sky = [[0, 0, W]]; out = {}
    for key, w, h in sorted(rects, key=lambda r: (-r[2], -r[1])):
        best = None
        for i in range(len(sky)):
            x = sky[i][0]
            if x + w > W: break
            yy = 0; ww = 0; j = i
            while ww < w:
                yy = max(yy, sky[j][1]); ww += sky[j][2]; j += 1
                if j >= len(sky) and ww < w: yy = None; break
            if yy is None: continue
            if yy + h <= H and (best is None or yy < best[1] or (yy == best[1] and x < best[0])): best = (x, yy, i)
        if best is None: return None
        x, yy, i = best; out[key] = (x, yy)
        # update skyline
        new = [x, yy + h, w]; rest = []; end = x + w
        for seg in sky:
            sx, sy, sw = seg
            if sx + sw <= x or sx >= end: rest.append(seg); continue
            if sx < x: rest.append([sx, sy, x - sx])
            if sx + sw > end: rest.append([end, sy, sx + sw - end])
        rest.append(new); rest.sort(key=lambda q: q[0])
        merged = []
        for seg in rest:
            if merged and merged[-1][1] == seg[1] and merged[-1][0] + merged[-1][2] == seg[0]: merged[-1][2] += seg[2]
            else: merged.append(seg)
        sky = merged
    return out


def atlas():
    """Chart layout from the LOD0 parts (design mm), cached: one chart per (part, axis, sign, island).
    Every LOD maps through the same charts (nearest chart of its part/axis)."""
    if _ATLAS: return _ATLAS
    P = build_pistol_parts(0)
    raw = {}
    for part, node, m in P.items():
        if part in FLAT_PARTS or part in NO_ATLAS: continue
        g, sg, cen = _groups(m); hid = _hidden(part, g, sg, cen)
        for gg in range(3):
            for ss in (1, -1):
                sel = (g == gg) & (sg == ss) & ~hid
                if not sel.any(): continue
                tri, comp = _components(m, sel)
                if part in NOSPLIT: comp = np.zeros_like(comp)
                for ci in range(comp.max() + 1):
                    vid = np.unique(m.I[tri[comp == ci]]); uv, _ = _proj(m.P[vid], gg, ss)
                    raw[(part, gg, ss, ci)] = (uv.min(0) - 0.6, uv.max(0) + 0.6)
    pad = 5; W = ATLAS_W
    lo, hi = 2.0, 20.0; best = None
    for _ in range(22):
        rho = (lo + hi) / 2
        rects = []
        for k, b in raw.items():
            r_ = rho * DENS.get(k[0], 1.0)
            rects.append((k, int(math.ceil((b[1][0] - b[0][0]) * r_)) + 2 * pad, int(math.ceil((b[1][1] - b[0][1]) * r_)) + 2 * pad))
        rects.append((("__flat", 0, 0, 0), 24, 24))
        lay = _shelf(rects, W, W)
        if lay: lo = rho; best = (rho, lay)
        else: hi = rho
    rho, lay = best
    _ATLAS.update(rho=rho, pad=pad, lay=lay, raw=raw)
    return _ATLAS


def _chart_uv(key, uvmm):
    A = atlas(); r_ = A["rho"] * DENS.get(key[0], 1.0); pad = A["pad"]
    lo, hi = A["raw"][key]; x0, y0 = A["lay"][key]
    uvmm = np.clip(uvmm, lo, hi)
    px = x0 + pad + (uvmm[:, 0] - lo[0]) * r_; py = y0 + pad + (uvmm[:, 1] - lo[1]) * r_
    return np.c_[px, py] / ATLAS_W


def _pick_chart(part, gg, ss, uvc):
    """Chart of (part, axis, sign) whose rectangle is nearest to the projected triangle centre."""
    A = atlas(); best = None
    cands = [k for k in A["raw"] if k[0] == part and k[1] == gg and k[2] == ss] or \
            [k for k in A["raw"] if k[0] == part and k[1] == gg] or [k for k in A["raw"] if k[0] == part]
    for k in cands:
        lo, hi = A["raw"][k]; d = np.linalg.norm(np.maximum(lo - uvc, 0) + np.maximum(uvc - hi, 0))
        if best is None or d < best[0]: best = (d, k)
    return best[1] if best else None


def atlas_uv(part, m):
    """Split vertices per chart and assign atlas UVs (design-frame mesh in, new mesh out)."""
    A = atlas()
    if part in NO_ATLAS: return m
    fx, fy = A["lay"][("__flat", 0, 0, 0)]; flat_uv = ((fx + 12) / ATLAS_W, (fy + 12) / ATLAS_W)
    if part in FLAT_PARTS:
        m = m.copy(); m.UV = np.tile(flat_uv, (len(m.P), 1)); return m
    g, sg, cen = _groups(m); hid = _hidden(part, g, sg, cen)
    keys = {}; I2 = np.zeros_like(m.I); src = []; uvs = []; tri_keys = []
    # LOD0 uses its own islands exactly; other LODs pick the nearest chart
    for t in range(len(m.I)):
        if hid[t]: key = None
        else:
            uvc, _ = _proj(cen[t:t + 1], int(g[t]), int(sg[t]))
            key = _pick_chart(part, int(g[t]), int(sg[t]), uvc[0])
        tri_keys.append(key)
        for c in range(3):
            vi = m.I[t, c]; kk = (vi, key)
            if kk not in keys:
                keys[kk] = len(src); src.append(vi)
                if key is None: uvs.append(flat_uv)
                else:
                    uvmm, _ = _proj(m.P[vi:vi + 1], key[1], key[2]); uvs.append(_chart_uv(key, uvmm)[0])
            I2[t, c] = keys[kk]
    src = np.array(src)
    out = Mesh(m.P[src], m.N[src], np.array(uvs), I2, m.mat); out.node, out.pivot = m.node, m.pivot
    out.tri_chart = tri_keys
    return out


def submesh(m, sel):
    I = m.I[sel]; used = np.unique(I); remap = -np.ones(len(m.P), int); remap[used] = np.arange(len(used))
    out = Mesh(m.P[used], m.N[used], m.UV[used], remap[I], m.mat); out.node, out.pivot = m.node, m.pivot
    return out


# ====================================================================== weapon frame transform
def grip_origin():
    s = S_at_y(-65.0, 25.5)
    z, y = G(s, 25.5)
    return np.array([0.0, y, z])


def build_pistol_parts(q, magazine=True):
    P = Parts()
    build_slide(P, q); build_barrel(P, q); build_frame(P, q); build_grip_safety(P, q); build_msh(P, q)
    build_grips(P, q); build_hammer(P, q); build_trigger(P, q); build_controls(P, q)
    if magazine: build_magazine(P, q)
    return P


def mag_pivot():
    return np.array([0.0, *G(S_BOT, (MAG_T0 + MAG_T1) / 2)[::-1]])


def finish(P, M=None, origin=None, uv=True):
    """Design-frame parts -> metre meshes (atlas UVs, node/pivot tags)."""
    o = grip_origin() if origin is None else origin
    M = chain(S(0.001), T(*-o)) if M is None else M
    out = []
    for part, node, m in P.items():
        if uv: m = atlas_uv(part, m)
        m = m.xf(M); m.part = part
        if node:
            m.node = node
            piv = mag_pivot() if node == "Magazine" else np.array(NODE_PIVOT[node])
            m.pivot = tuple(np.round((M @ np.r_[piv, 1.0])[:3], 6))
        out.append(m)
    return out


def pistol(q):
    ms = finish(build_pistol_parts(q))
    o = grip_origin()
    hulls = [hull_box(*((np.array([0, -6.2, 101.5]) - o) * 0.001), 0.0234, 0.0356, 0.217)]
    gz, gy = G(S_BOT / 2 - 1.0, 25.5)
    gc = (np.array([0, gy, gz]) - o) * 0.001
    hulls.append(hull_box(0, 0, 0, 0.0324, (S_BOT + 7) * 0.001, 0.056, chain(T(*gc), Rx(D(18)))))
    hulls.append(hull_box(*((np.array([0, -35.5, 99.0]) - o) * 0.001), 0.0088, 0.023, 0.052))
    return ms, hulls


# ---------------------------------------------------------------- loose magazine / cartridge props
def magazine_loose(q):
    """Loaded 7-round magazine standing on its floor plate: axis +Y, cartridges point +Z, origin at the
    floor plate centre on y = 0."""
    P = Parts(); build_magazine(P, q)
    piv = mag_pivot()
    # rotate the grip-tilted magazine upright (-18 deg about X around the floor plate centre)
    M = chain(S(0.001), T(0, 1.2 * COS18, 0), Rx(D(-18)), T(*-piv))
    ms = finish(P, M=M)
    for m in ms: m.node = None; m.pivot = None
    lo = np.vstack([m.P for m in ms]).min(0)
    ms = [m.xf(T(0, -lo[1], 0)) for m in ms]
    for m in ms: m.part = getattr(m, "part", None)
    hulls = [hull_box(0, 0.06, 0.0005, 0.0152, 0.12, 0.0355)]
    hulls = [hull_box(0, 0.0, 0.0, 0.0152, 0.118, 0.035, chain(T(0, 0.059, 0.0)))]
    return ms, hulls


def cartridge_loose(q):
    """.45 ACP ball round lying on its side: axis +Z (bullet forward), case head at z = 0, resting on y = 0."""
    m = cartridge_mesh(q).xf(chain(T(0, 0.00602, 0), S(0.001)))
    return [m], [hull_box(0, 0.006, 0.0162, 0.012, 0.012, 0.0324)]


# ====================================================================== textures
def _font(sz):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p, int(sz))
    return ImageFont.load_default()


def _text_img(lines, h_mm, ppm, gap=1.25, box=False, xscale=0.82):
    """Render stamp text centred; returns (array float 0..1, ppm). Letters h_mm tall (cap height)."""
    from PIL import Image, ImageDraw
    f = _font(h_mm * ppm * 1.38)
    W_ = int(ppm * 80); H_ = int(ppm * (len(lines) * h_mm * gap + 6))
    im = Image.new("L", (W_, H_), 0); d = ImageDraw.Draw(im)
    y = (H_ - len(lines) * h_mm * gap * ppm) / 2
    for ln in lines:
        bb = d.textbbox((0, 0), ln, font=f)
        d.text(((W_ - (bb[2] - bb[0])) / 2 - bb[0], y - bb[1] + (h_mm * gap - h_mm) * ppm / 2), ln, fill=255, font=f)
        y += h_mm * gap * ppm
    if box:
        a = np.asarray(im); ys, xs = np.nonzero(a > 40)
        if len(xs):
            m_ = 0.45 * ppm
            d.rectangle([xs.min() - m_, ys.min() - m_, xs.max() + m_, ys.max() + m_], outline=255, width=max(1, int(0.22 * ppm)))
    if xscale != 1.0:
        im = im.resize((int(W_ * xscale), H_), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def _bomb_img(size_mm, ppm):
    """Small ordnance 'flaming bomb' inspection stamp (US government mark, simplified)."""
    from PIL import Image, ImageDraw
    n = int(size_mm * ppm * 1.6); im = Image.new("L", (n, n), 0); d = ImageDraw.Draw(im)
    c = n / 2; r = size_mm * ppm * 0.28
    d.ellipse([c - r, c + 0.05 * n - r, c + r, c + 0.05 * n + r], fill=255)
    for k in range(5):
        a = math.radians(-90 + (k - 2) * 22)
        x1, y1 = c + math.cos(a) * r * 2.1, c + 0.05 * n + math.sin(a) * r * 2.1
        d.polygon([(c + math.cos(a + 0.25) * r * 0.9, c + 0.05 * n + math.sin(a + 0.25) * r * 0.9), (x1, y1),
                   (c + math.cos(a - 0.25) * r * 0.9, c + 0.05 * n + math.sin(a - 0.25) * r * 0.9)], fill=255)
    return np.asarray(im, np.float32) / 255.0


# decals: (side +1 left / -1 right, parts, centre (z, y), lines, letter height mm, box)
DECALS = [
    (1, {"slide"}, (146.0, -4.6), ["ASHGROVE ARMS CO. INC.", "ALBANY, N.Y. U.S.A."], 2.2, False),
    (-1, {"frame"}, (148.5, -18.4), ["UNITED STATES PROPERTY"], 2.1, False),
    (-1, {"frame"}, (69.0, -18.6), ["M1911 A1 U.S. ARMY"], 2.1, False),
    (-1, {"frame"}, (66.0, -24.2), ["No. 2481937"], 2.3, False),
    (1, {"frame"}, (112.5, -19.0), ["P"], 2.4, False),
    (1, {"frame"}, (53.0, -25.8), ["H.D.M."], 1.5, True),
    (1, {"slide"}, (186.0, -10.5), ["P"], 1.6, False),
    (1, {"barrel"}, (84.0, 5.4), ["P"], 1.4, False),
]


def _sample(img, ppm, u, v):
    """Bilinear sample of a decal image at mm coords (u right, v down) around its centre."""
    H_, W_ = img.shape; x = u * ppm + W_ / 2; y = v * ppm + H_ / 2
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = x - x0; fy = y - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < W_ - 1) & (y0 < H_ - 1)
    x0 = np.clip(x0, 0, W_ - 2); y0 = np.clip(y0, 0, H_ - 2)
    r = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return np.where(ok, r, 0.0)


def _raster():
    """Rasterise the LOD0 parts into the atlas: per texel design position, normal, part id, chart id."""
    A = atlas(); W = ATLAS_W
    Pmap = np.zeros((W, W, 3), np.float32); Nmap = np.zeros((W, W, 3), np.float32)
    pid = np.full((W, W), -1, np.int16); cid = np.full((W, W), -1, np.int16); dep = np.full((W, W), -1e9, np.float32)
    parts = []; charts = list(A["raw"].keys())
    cidx = {k: i for i, k in enumerate(charts)}
    for part, node, m in build_pistol_parts(0).items():
        if part in FLAT_PARTS or part in NO_ATLAS: continue
        parts.append(part); pi = len(parts) - 1
        mu = atlas_uv(part, m); g, sg, _ = _groups(mu)
        UVp = mu.UV * W
        for t in range(len(mu.I)):
            if mu.tri_chart[t] is None: continue
            ia, ib, ic = mu.I[t]
            a, b, c = UVp[ia], UVp[ib], UVp[ic]
            x0 = int(max(math.floor(min(a[0], b[0], c[0]) - 0.5), 0)); x1 = int(min(math.ceil(max(a[0], b[0], c[0]) + 0.5), W - 1))
            y0 = int(max(math.floor(min(a[1], b[1], c[1]) - 0.5), 0)); y1 = int(min(math.ceil(max(a[1], b[1], c[1]) + 0.5), W - 1))
            if x1 < x0 or y1 < y0: continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(det) < 1e-12: continue
            l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / det
            l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / det
            l2 = 1 - l0 - l1
            ins = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
            if not ins.any(): continue
            Pt = l0[..., None] * mu.P[ia] + l1[..., None] * mu.P[ib] + l2[..., None] * mu.P[ic]
            Nt = l0[..., None] * mu.N[ia] + l1[..., None] * mu.N[ib] + l2[..., None] * mu.N[ic]
            gg, ss = mu.tri_chart[t][1], mu.tri_chart[t][2]; d_ = ss * Pt[..., gg]
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            win = ins & (d_ > dep[sl])
            if not win.any(): continue
            dep[sl] = np.where(win, d_, dep[sl]); Pmap[sl] = np.where(win[..., None], Pt, Pmap[sl])
            Nmap[sl] = np.where(win[..., None], Nt, Nmap[sl]); pid[sl] = np.where(win, pi, pid[sl])
            cid[sl] = np.where(win, cidx[mu.tri_chart[t]], cid[sl])
    Nmap /= np.linalg.norm(Nmap, axis=2, keepdims=True) + 1e-9
    valid = pid >= 0
    # dilate into the padding (8 passes of 4-neighbour fill)
    for _ in range(8):
        inv = ~valid
        if not inv.any(): break
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sv = np.roll(valid, (dy, dx), (0, 1)); take = inv & sv & ~valid
            if not take.any(): continue
            for arr in (Pmap, Nmap, pid, cid):
                arr[take] = np.roll(arr, (dy, dx), (0, 1))[take]
            valid = valid | take
    return Pmap, Nmap, pid, cid, valid, parts, charts


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def _blur(a, sig):
    from textures import blur_wrap
    return blur_wrap(a, sig)


def _diamonds(u, v, pitch, ang_deg, sharp=1.0):
    """Checkering pyramids in a 2D frame: two groove families at +-ang to the u axis. 1 = flat top,
    0 = groove bottom."""
    a = math.radians(ang_deg)
    p1 = (u * math.cos(a) + v * math.sin(a)) / pitch; p2 = (u * math.cos(a) - v * math.sin(a)) / pitch
    t1 = 1 - 2 * np.abs(p1 - np.floor(p1) - 0.5); t2 = 1 - 2 * np.abs(p2 - np.floor(p2) - 0.5)
    return np.clip(np.minimum(t1, t2) * 1.35 * sharp, 0, 1)


def _poly_dist(z, y, poly):
    """Unsigned distance from points to a closed polygon boundary (mm)."""
    P = np.asarray(poly); best = np.full(z.shape, 1e9)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; e = b - a; L2 = e @ e + 1e-12
        t = np.clip(((z - a[0]) * e[0] + (y - a[1]) * e[1]) / L2, 0, 1)
        dz = z - (a[0] + t * e[0]); dy = y - (a[1] + t * e[1]); best = np.minimum(best, np.sqrt(dz * dz + dy * dy))
    return best


def vnoise3(P, scale, seed=0):
    """Seamless 3D value noise (zero mean, ~unit std) at design positions P (..., 3) mm."""
    Q = P / scale + seed * 17.13; i0 = np.floor(Q).astype(np.int64); f = Q - i0; f = f * f * (3 - 2 * f)
    tab = np.random.default_rng(seed + 99).standard_normal(65536).astype(np.float32)
    def h(ix, iy, iz): return tab[((ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)) & 65535]
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + w * h(i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz)
    return out / 0.55


def fbm3(P, scale, seed, oct=3):
    return sum(vnoise3(P, scale / 2 ** o, seed + o) * 0.5 ** o for o in range(oct)) / 1.2


def make_textures(out_dir):
    from textures import noise, normal_map, save
    os.makedirs(out_dir, exist_ok=True)
    A = atlas(); rho = A["rho"]; W = ATLAS_W
    Pm, Nm, pid, cid, valid, parts, charts = _raster()
    x, y, z = Pm[..., 0], Pm[..., 1], Pm[..., 2]; nx, ny, nz = Nm[..., 0], Nm[..., 1], Nm[..., 2]
    part = np.array(parts + ["<none>"], dtype=object)[np.where(pid >= 0, pid, len(parts))]
    isp = lambda *names: np.isin(part, names)
    rng = np.random.default_rng(1911)
    # ---------------- curvature (convex edges) from neighbouring texels of the same chart
    k = np.zeros((W, W), np.float32)
    for ax in (0, 1):
        Pp, Pn_ = np.roll(Pm, -1, ax), np.roll(Pm, 1, ax); Np_, Nn_ = np.roll(Nm, -1, ax), np.roll(Nm, 1, ax)
        same = (np.roll(cid, -1, ax) == cid) & (np.roll(cid, 1, ax) == cid)
        dP = Pp - Pn_; dN = Np_ - Nn_; L2 = np.einsum("ijk,ijk->ij", dP, dP)
        kk = np.einsum("ijk,ijk->ij", dN, dP) / (L2 + 1e-6)
        kk = np.where(same & (L2 < (4.0 / rho) ** 2) & (L2 > 1e-8), kk, 0)
        k = np.maximum(k, kk)
    edge = _smooth(k, 0.28, 1.0)
    edge = np.clip(_blur(edge, 1.6) * 1.6, 0, 1)
    # ---------------- noises (texture space)
    n_lo = fbm3(Pm, 14.0, 11); n_mid = fbm3(Pm, 3.5, 12); n_hi = fbm3(Pm, 0.9, 13, 2)
    grain = rng.standard_normal((W, W)).astype(np.float32)
    sparkle = (rng.random((W, W)) > 0.985).astype(np.float32)
    # ---------------- region wear (holster, hands, rails)
    s_g = (z - Q0[0]) * GA[0] + (y - Q0[1]) * GA[1]; t_g = (z - Q0[0]) * GF[0] + (y - Q0[1]) * GF[1]
    steel = ~isp("grip_L", "grip_R", "<none>")
    # contact map: where hands and the holster actually reach (0..1). Edges elsewhere only burnish.
    con = np.full((W, W), 0.10, np.float32)
    con = np.maximum(con, isp("slide", "sights", "serr", "bushing", "barrel", "plug") * _smooth(z, 120, 200) * 0.75)   # holster: front half
    con = np.maximum(con, isp("slide", "bushing", "barrel", "plug", "sights") * _smooth(z, 193, 203.5))                 # muzzle end
    con = np.maximum(con, isp("slide", "serr") * (1 - _smooth(z, 30, 45)) * 0.55)                                       # cocking grip
    con = np.maximum(con, isp("frame") * (t_g > 45.5) * (s_g > -2) * 0.85)                                              # front strap
    con = np.maximum(con, isp("frame") * _smooth(z, 150, 172) * 0.55)                                                   # dust cover nose
    con = np.maximum(con, isp("safety") * _smooth(z, 22, 28) * 0.95 + isp("slidestop") * (1 - _smooth(z, 70, 76)) * 0.95)
    con = np.maximum(con, isp("magcatch") * (x > FRAME_W + 1.5) * 0.9 + isp("trigger") * 0.8 + isp("hammer") * (z < -4) * 0.85)
    con = np.maximum(con, isp("gripsafety") * (1 - _smooth(z, -9, -4)) * 0.6 + isp("lanyard") * 0.7 + isp("magbase") * 0.4)
    con = np.maximum(con, isp("guard") * np.maximum(_smooth(z, 108, 118), (ny < -0.6) * 0.6) * 0.5)
    pe = isp("slide", "slide_port") & (x < -9.5) & (z > PORT[0] - 0.8) & (z < PORT[1] + 0.8) & (y > PORT[2] - 0.8) & (y < PORT[3] + 0.8)
    con = np.maximum(con, pe * 0.85)                                                                                    # ejection port edge
    con = con * (0.8 + 0.25 * np.clip(n_lo, -1.2, 1.2))                                                                 # large-scale variation only
    # flat-area polish (no edge needed): muzzle crown, trigger face, serration land edges, front strap sheen
    area = np.zeros((W, W), np.float32)
    area += isp("bushing", "barrel", "plug") * _smooth(z, 202.0, 204.2) * 0.9
    area += isp("trigger") * (nz > 0.5) * 0.55
    zr2 = np.mod(z - SERR_Z0, SERR_L + SERR_GW); dl2 = np.minimum(zr2, SERR_L - zr2)
    landf = (isp("serr") | (isp("slide") & (np.abs(x) < SLIDE_W - 0.3) & (z > SERR_Z0) & (z < SERR_Z1) & (zr2 < SERR_L))) & (np.abs(nx) > 0.9)
    area += landf * (1 - _smooth(dl2, 0.04, 0.22)) * 0.5 * _smooth(y, SLIDE_BOT + 1.0, SLIDE_BOT + 6.0)
    area += isp("frame") * (t_g > 46.5) * (s_g > 0) * (s_g < S_BOT) * 0.3
    area += isp("magbase") * 0.15
    wear_raw = np.maximum(edge * con, area) * steel
    wear_raw = _blur(wear_raw, 1.6)                                                     # continuous bands, no dashes
    bright = 0.9 * _smooth(wear_raw, 0.40, 0.90)                                        # bare, polished steel
    burn = _smooth(_blur(wear_raw, 2.2), 0.06, 0.40)                                     # rubbed phosphate: darker, smoother
    thin = 0.75 * np.clip(burn - bright, 0, 1)
    # ---------------- height field (mm), albedo modifiers
    hgt = np.zeros((W, W), np.float32)
    hgt += steel * (0.006 * grain + 0.004 * n_hi)                                                # phosphate crystals
    flats = isp("slide") & (np.abs(nx) > 0.9)
    hgt += flats * 0.003 * np.sin(y * 2 * math.pi / 0.32 + 2.0 * n_mid)                          # faint machining lines under the finish
    cav = np.zeros((W, W), np.float32)                                                           # 1 = groove / cavity
    # serration groove floors (inset flats in the serrated zone)
    # (LOD0 sees the floor only between the lands; LOD1+ map their flat side onto this chart, so the land
    #  pattern is painted here too: dark grooves, lit lands with polished edges)
    ya_, yb_ = serr_y()
    groove = isp("slide") & (np.abs(nx) > 0.9) & (np.abs(x) < SLIDE_W - 0.3) & (z > SERR_Z0) & (z < SERR_Z1)
    zr_ = np.mod(z - SERR_Z0, SERR_L + SERR_GW); land = zr_ < SERR_L
    dl_ = np.where(land, np.minimum(zr_, SERR_L - zr_), 0.0)
    inband = (y > ya_ + 0.1) & (y < yb_ - 0.1)
    cav += groove * np.where(land & inband, 0.1, 0.8)
    hgt += groove * np.where(land | ~inband, 0.0, -0.3)
    # slide stop notch (lower left edge of the slide)
    notch = isp("slide") & (x > 9) & (np.hypot((z - 118.0) / 3.6, (y - SLIDE_BOT) / 3.2) < 1)
    hgt -= notch * 0.5; cav += notch * 0.6
    # grip panels: checkering inside a smooth border, smooth donut rings around the screws
    panel = panel_outline(0)
    outer = isp("grip_L", "grip_R") & (np.abs(nx) > 0.6) & (np.abs(x) > FRAME_W + 3.0)
    bd = np.where(outer, _poly_dist(z, y, panel), 0)
    dn = np.full((W, W), 99.0, np.float32)
    for (ss_, tt_, _) in SCREWS:
        zc, yc = G(ss_, tt_); dn = np.minimum(dn, np.hypot(z - zc, y - yc))
    chk_mask = outer * _smooth(bd, 2.3, 3.0) * _smooth(dn, 6.6, 7.3)
    dia = _diamonds(s_g, t_g, 1.32, 31.0)
    hgt += chk_mask * (dia - 1) * 0.42
    cav += chk_mask * (1 - dia) * 0.8
    # mainspring housing checkering (back face)
    back = isp("msh") & ((nz * GF[0] + ny * GF[1]) < -0.55)
    mchk = back * _smooth(s_g, S_at_y(-52.0) + 1.8, S_at_y(-52.0) + 2.4) * (1 - _smooth(s_g, S_BOT - 2.2, S_BOT - 1.6)) * (np.abs(x) < 6.4)
    mdia = _diamonds(s_g, x, 1.05, 45.0)
    hgt += mchk * (mdia - 1) * 0.3; cav += mchk * (1 - mdia) * 0.85
    # hammer spur checkering (top/back of the spur), safety pad, slide stop thumb piece, mag catch face
    hs = isp("hammer") & (z < -3.0) & (np.abs(x) < 3.2) & ((ny > 0.35) | (nz < -0.5)) & (y > -2)
    hdia = _diamonds(z + y, x, 0.95, 45.0); hgt += hs * (hdia - 1) * 0.25; cav += hs * (1 - hdia) * 0.8
    sp = (isp("safety") & (z > 25.4) & ((x > FRAME_W + 3.0) | ((ny > 0.6) & (x > FRAME_W + 1.7)))) | (isp("slidestop") & (x > FRAME_W + 2.6) & (z < 72.0))
    sdia = _diamonds(z, y, 0.85, 45.0); hgt += sp * (sdia - 1) * 0.22; cav += sp * (1 - sdia) * 0.8
    mc = isp("magcatch") & (x > FRAME_W + 2.0) & (nx > 0.85)
    cdia = _diamonds(z, y, 0.75, 45.0); hgt += mc * (cdia - 1) * 0.2; cav += mc * (1 - cdia) * 0.8
    # trigger face: vertical grooves across the width
    tf = isp("trigger") & (nz > 0.45)
    tg = 1 - 2 * np.abs((x / 0.9) - np.floor(x / 0.9) - 0.5); tg = np.clip(tg * 1.6, 0, 1)
    hgt += tf * (tg - 1) * 0.22; cav += tf * (1 - tg) * 0.8
    # stamped markings
    stamp = np.zeros((W, W), np.float32)
    ppm = 24.0
    for (side, pset, (zc, yc), lines, hmm, box) in DECALS:
        img = _text_img(lines, hmm, ppm, box=box)
        img = _blur_img(img, 0.6)
        sel = np.isin(part, list(pset)) & (side * nx > 0.8)
        u = (zc - z) if side > 0 else (z - zc); v = yc - y
        stamp = np.maximum(stamp, np.where(sel, _sample(img, ppm, u, v), 0))
    bomb = _blur_img(_bomb_img(3.4, ppm), 0.6)
    sel = isp("frame") & (nx > 0.8)
    stamp = np.maximum(stamp, np.where(sel, _sample(bomb, ppm, 43.0 - z, -26.0 - y), 0))
    hgt -= stamp * 0.07; cav += stamp * 0.55
    cav = np.clip(cav, 0, 1)
    # ---------------- base colours (sRGB 0..1) and ORM
    C = lambda *c: np.array(c, np.float32) / 255.0
    nl = np.clip(n_lo, -1.5, 1.5)[..., None]; nm_ = np.clip(n_mid, -2, 2)[..., None]
    park = C(60, 63, 58)[None, None, :] * (1 + 0.035 * nl + 0.02 * nm_ + 0.045 * grain[..., None])   # greenish-grey phosphate
    blue = C(44, 47, 52)[None, None, :] * (1 + 0.04 * n_lo[..., None])                    # rubbed phosphate, darker blue-grey
    worn = C(150, 151, 148)[None, None, :] * (1 + 0.03 * n_lo[..., None])                 # bare steel, metallic grey
    mag_blue = C(34, 36, 42)[None, None, :] * (1 + 0.07 * n_mid[..., None])
    plast = C(71, 38, 24)[None, None, :] * (1 + 0.025 * np.clip(n_lo, -1.5, 1.5)[..., None])   # dark brown phenolic (chocolate)
    bc = park.copy()
    ismag = isp("mag", "magbase")[..., None]
    bc = np.where(ismag, mag_blue, bc)
    isb = isp("barrel")[..., None]
    bc = np.where(isb, C(50, 53, 55)[None, None, :] * (1 + 0.05 * nm_), bc)                     # barrel: darker, smoother phosphate
    # inside the ejection port: the barrel falls into shadow toward the port edges (reads as an opening)
    dpo = np.minimum(np.minimum(y - PORT[2], PORT[3] - y), np.minimum(z - PORT[0], PORT[1] - z))
    inport = isp("barrel") & (x < -2.0) & (z > PORT[0] - 1.5) & (z < PORT[1] + 1.5) & (y > PORT[2] - 1.5) & (y < PORT[3] + 1.5)
    port_ao = np.where(inport, 0.35 + 0.65 * _smooth(dpo, -0.5, 3.2), 1.0)
    relief = isp("frame") & (np.abs(x) < RELIEF_W + 0.3) & (np.abs(nx) > 0.7) & (z > 70) & (z < 90)
    cav += relief * 0.18
    bc = np.where(isp("screws", "screws_R", "pins", "plunger")[..., None], bc * 0.82, bc)
    bc = bc * (1 - thin[..., None]) + blue * thin[..., None]
    bc = bc * (1 - bright[..., None]) + worn * bright[..., None]
    isg = isp("grip_L", "grip_R")[..., None]
    gpeak = chk_mask * dia
    pl = plast * (1 - 0.22 * cav[..., None]) * (1 + 0.12 * gpeak[..., None])
    bc = np.where(isg, pl, bc)
    bc = bc * (1 - 0.30 * cav[..., None] * (~isg))
    bc = np.where((pid < 0)[..., None], C(30, 30, 30)[None, None, :], bc)
    # flat dark swatch for interiors
    fx, fy = A["lay"][("__flat", 0, 0, 0)]
    bc[fy:fy + 24, fx:fx + 24] = C(22, 22, 21)
    rough = np.full((W, W), 0.76, np.float32) + 0.015 * n_mid + 0.012 * n_lo + 0.02 * grain - 0.10 * sparkle   # matte, even phosphate
    metal = np.full((W, W), 0.32, np.float32) + 0.25 * sparkle
    rough = np.where(ismag[..., 0], 0.40 + 0.06 * n_mid, rough); metal = np.where(ismag[..., 0], 0.85, metal)
    rough = rough * (1 - thin) + 0.52 * thin; metal = metal * (1 - thin) + 0.6 * thin
    rough = rough * (1 - bright) + 0.30 * bright; metal = metal * (1 - bright) + 1.0 * bright
    rough = np.where(isg[..., 0], 0.60 - 0.08 * gpeak + 0.12 * cav + 0.02 * n_mid, rough); metal = np.where(isg[..., 0], 0.0, metal)
    rough += 0.08 * cav * (~isg[..., 0])
    occ = (1 - 0.55 * cav) * port_ao
    bc = bc * (0.45 + 0.55 * port_ao[..., None])
    rough = np.where(isp("barrel"), (0.55 + 0.05 * n_mid) * (1 - bright) + 0.3 * bright, rough); metal = np.where(isp("barrel"), np.maximum(metal, 0.6), metal)
    rough[fy:fy + 24, fx:fx + 24] = 0.7; metal[fy:fy + 24, fx:fx + 24] = 0.4; occ[fy:fy + 24, fx:fx + 24] = 0.5
    # ---------------- normal map from height (mm -> px slope)
    hgt = np.where(valid, hgt, 0)
    nm = normal_map(hgt, rho)
    files = [save(out_dir, "T_1911_BC.jpg", np.clip(bc, 0, 1), q=90),
             save(out_dir, "T_1911_N.jpg", nm, q=90),
             save(out_dir, "T_1911_ORM.jpg", np.dstack([np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)]), q=88, size=(1024, 1024))]
    files += tex_cartridge(out_dir)
    return files


def _blur_img(img, sig_px):
    from PIL import Image, ImageFilter
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sig_px))
    return np.asarray(im, np.float32) / 255.0


def tex_cartridge(out_dir):
    """256x256 strip for the .45 ACP round: v = position along the round (see cartridge_mesh)."""
    from textures import noise, save
    n = 256; v = (np.arange(n) + 0.5)[:, None] / n * np.ones((1, n)); u = (np.arange(n) + 0.5)[None, :] / n * np.ones((n, 1))
    nz = noise(n, n, 1.4, seed=45); nh = noise(n, n, 0.7, seed=46)
    C = lambda *c: np.array(c, np.float32) / 255.0
    brass = C(196, 150, 82); gild = C(184, 112, 70); primer = C(205, 168, 105); dark = C(120, 90, 50)
    col = np.where((v < 0.18)[..., None], brass, np.where((v < 0.70)[..., None], brass, gild)).astype(np.float32) * np.ones((n, n, 3), np.float32)
    col = np.where((v < 0.065)[..., None], primer, col)                     # primer cup (r < 2.3 mm)
    ring = (np.abs(v - 0.066) < 0.004)
    col = np.where(ring[..., None], dark, col)
    # headstamp band on the base (r 3.0-5.0): four short marks, invented
    hs = (v > 0.088) & (v < 0.13) & (np.abs(((u * 4) % 1) - 0.5) < 0.09)
    col = np.where(hs[..., None], col * 0.72, col)
    tarn = 1 + 0.08 * nz[..., None] + 0.04 * nh[..., None]
    col = col * tarn
    col = np.where((np.abs(v - 0.70) < 0.012)[..., None], col * 0.6, col)   # case mouth crimp shadow
    rough = 0.30 + 0.08 * nz + 0.1 * (v > 0.7); metal = np.ones((n, n))
    return [save(out_dir, "T_1911_Cartridge_BC.jpg", np.clip(col, 0, 1), q=90),
            save(out_dir, "T_1911_Cartridge_ORM.jpg", np.dstack([np.ones((n, n)), np.clip(rough, 0, 1), metal]), q=90)]


# ====================================================================== materials, sockets, registry
MATS = {
    # one unique-UV atlas for the whole pistol + magazine: parkerized, worn steel, blued magazine and
    # brown plastic grips are all driven by the maps (ORM G = roughness, B = metalness).
    M_STEEL: dict(bc="T_1911_BC.jpg", n="T_1911_N.jpg", orm="T_1911_ORM.jpg", ao="T_1911_ORM.jpg", ao_strength=0.8,
                  metal=1.0, rough=1.0, nscale=1.0, tile=1.0),
    M_CART: dict(bc="T_1911_Cartridge_BC.jpg", orm="T_1911_Cartridge_ORM.jpg", metal=1.0, rough=1.0, tile=1.0),
}


def _w(p):
    return [round(float(c), 5) for c in to_weapon(p)]


def to_weapon(p):
    return (np.asarray(p, float) - grip_origin()) * 0.001


def _sockets():
    gz, gy = G(S_at_y(-65.0, 25.5), 25.5)
    port_c = (-SLIDE_W, (PORT[2] + PORT[3]) / 2, (PORT[0] + PORT[1]) / 2)
    ej = np.array([-1.0, 0.55, -0.18]); ej /= np.linalg.norm(ej)
    # EjectionPort: local +Z = ejection direction (right, up, slightly back), +Y roughly up
    zax = ej; yax = np.array([0, 1.0, 0]) - zax * zax[1]; yax /= np.linalg.norm(yax); xax = np.cross(yax, zax)
    from gltf_writer import _quat_from_matrix
    q_ej = _quat_from_matrix(np.c_[xax, yax, zax])
    sd = S_at_y(-74.0, 25.5)
    return [
        dict(name="Grip_R", pos=(0.0, 0.0, 0.0), euler_deg=(18, 0, 0)),
        dict(name="Grip_L_Support", pos=_w((30.0, *G(sd, 40.0)[::-1])), euler_deg=(18, 0, 0)),
        dict(name="Grip_L_CupSaucer", pos=_w((0.0, *G(S_BOT + 9.0, 30.0)[::-1])), euler_deg=(18, 0, 0)),
        dict(name="Trigger_Finger", pos=_w((0.0, -30.5, TRIG_Z + 0.3)), parent="Trigger"),
        dict(name="Muzzle", pos=_w((0.0, 0.0, 204.0))),
        dict(name="EjectionPort", pos=_w(port_c), rot=q_ej, parent="Slide"),
        dict(name="MagWell", pos=_w((0.0, *G(S_BOT, (MAG_T0 + MAG_T1) / 2)[::-1])), euler_deg=(18, 0, 0)),
        dict(name="Sight_Rear", pos=_w((0.0, 14.5, 26.0)), parent="Slide"),
        dict(name="Sight_Front", pos=_w((0.0, 14.25, 192.0)), parent="Slide"),
        dict(name="Holster_Attach", pos=_w((0.0, SLIDE_BOT, 100.0))),
    ]


SOCKETS = {"Pistol_M1911A1": _sockets()}
# vertex AO off: long flat faces would smear it; occlusion lives in the atlas (ORM R + albedo cavities)
AO = {"Pistol_M1911A1": dict(off=True), "Magazine_1911": dict(off=True), "Cartridge_45ACP": dict(off=True)}

_DESC = ("US M1911A1 .45 ACP service pistol as issued 1960-62: arsenal parkerized (zinc/manganese phosphate, greenish grey) "
         "with holster and handling wear, brown checkered plastic grips with screw-ring 'donuts' and slotted screws, "
         "arched checkered mainspring housing with lanyard loop, A1 short solid grooved trigger, flat-sided guard, frame relief cuts, slide with radiused top, cut rear grooves and rounded nose, wide checkered "
         "spur hammer (arced body clears the tang), A1 grip safety with a rounded, tapering tang, GI fixed sights, invented maker marks (ASHGROVE ARMS CO. INC., ALBANY, N.Y.). "
         "216 x 135 x 33 mm, 127 mm barrel. WEAPON FRAME: bore axis +Z (muzzle forward), +Y up, +X = pistol's left; origin = "
         "Grip_R socket (grip centre at middle-finger height) so it parents straight onto a hand bone. Nodes: Slide (translate -Z, "
         f"lock-back {LOCKBACK:.0f} mm), Hammer (rotate about X, cocked {COCK_DEG:.0f} deg), Trigger (translate -Z ~3 mm), "
         "Magazine (translate along the grip axis, local (0,-cos18,-sin18)), ThumbSafety (shown off; on = rotate +X ~14 deg), "
         "SlideStop (lock-back = +6 deg about X), GripSafety (squeezed = -4 deg about X). LOD0 first-person / LOD1 third-person / "
         "LOD2 dropped 10-30 m / LOD3 far.")

REG = {
    "Pistol_M1911A1": (pistol, "Weapons", 4, "hand (Grip_R socket) / holster / table", _DESC),
    "Magazine_1911": (magazine_loose, "Weapons", 3, "table / pickup",
                      "Loose 7-round M1911 .45 magazine (blued, flat floor plate), loaded, top round in the feed lips. Standing on its floor "
                      "plate: origin at the floor plate centre on y = 0, magazine axis +Y, cartridges point +Z. Same atlas as the pistol."),
    "Cartridge_45ACP": (cartridge_loose, "Weapons", 3, "table / pickup",
                        ".45 ACP ball round (brass case, gilding-metal round-nose jacket), 32.4 mm long, 12 mm rim. Lying on its side: "
                        "axis +Z (bullet forward), case head at z = 0, resting on y = 0."),
}

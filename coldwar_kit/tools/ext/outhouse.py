"""Outhouse: a one-hole board-and-batten privy, rural Louisiana 1962 (owner: outhouse worker).

  Outhouse   1.10 x 1.20 m framed box, 2.10 m to the high front eave, on two timber skids with a loose step board.
             Patchwork of reclaimed rough-sawn boards over 2x4 framing, single-slope shed roof of rusted corrugated
             iron on purlins, ledged-and-braced plank door on leather strap hinges, with a CAT HEAD and a star cut
             through the door where the crescent moon usually is. Bench seat with one hole and a hinged lid inside.

Frames: metres, +Y up, origin at grade under the centre of the footprint, the door faces +Z.
  walls (outside of the sheathing): x = +-0.55, z = +-0.60; floor top 0.142; front top plate 1.918, back 1.721.
  roof: corrugated sheets from z = +0.74 (front edge, crest top 2.10) falling 10.5 deg to z = -0.77, 15 cm side overhang.

Construction (every board is its own piece of geometry, merged into one mesh per node):
  boards  22 mm rough-sawn, widths 9-18 cm, 1-9 mm gaps; columns of one to three pieces butted end to end on the
          two girt lines (0.62 / 1.22 m); cupped, twisted, a few proud/loose, uneven rotted bottom ends, two split
          boards (real V-notch), chamfered edges (3 mm, rounded-edge normals), end grain on every cut.
  frame   2x4 (38 x 89) plates, studs, girts, door header, vent blocking; 4 rafters, 3 purlins, fascia and barge boards.
  door    five boards (two spliced) on two ledges and a diagonal brace on the inside face (Z-brace), two leather strap
          hinges with rusty iron battens and cut nails, whittled pull handle, wooden turn-button on the jamb, hook and
          eye inside. The cat head (21 cm, ears up) spans the joint between two door boards; the star sits on a butt
          joint. Both are real through-holes with pale knife-cut end grain on the inner walls.
  inside  bench seat box across the back with an oval hole over a black void, hinged lid (cleats, knob), toilet
          paper roll on a nail, a mail-order catalogue (invented: TRI-PARISH MERCANTILE) on a nail, screened vent high
          on the back wall, spider web card in the back right corner; darker, dustier wood (COLOR_0).

Texturing:
  T_Outhouse_Wood_BC/N/ORM   1024 x 2048 atlas, 1.1 x 2.2 m (0.93 px/mm): five 0.20 m board skins (lanes) + one
                             0.10 m end-grain lane. Each board samples its own lane window (offset, u-mirror) and gets
                             a COLOR_0 tint jitter, a damp/moss gradient on the bottom 20 cm and a dusty interior tint.
                             Lane edges carry a dark gap + bevel band that only LOD1-3 (boards merged into panels) show.
  T_Outhouse_Metal_BC/N/ORM  512 x 1024: one corrugated sheet (0.76 x 1.6 m, crest-aligned rust, zinc and streaks),
                             rusty black iron, oiled harness leather, galvanised underside.
  T_Outhouse_Decal_BC.png    512 x 512 RGBA: nail-head rust bleeds, moss, spider web, insect screen, catalogue cover,
                             page edges, paper, and the painted cat/star cutout for LOD3.
"""
import math, os
import numpy as np
from core import Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, T, S, Rx, Ry, Rz, chain, D

AID = "Outhouse"

# =================================================================== dimensions
HW, HD = 0.55, 0.60             # half width / half depth to the outside of the sheathing
TB = 0.022                      # board thickness
ST_W, ST_D = 0.038, 0.089       # 2x4 (dressed 1.5 x 3.5 in)
Y_FLOOR = 0.142                 # floor top (floor boards 0.120 .. 0.142 on the skids)
Y_SKID = 0.120
GIRTS = (0.62, 1.22)            # girt centre lines (joints of the wall boards land on them)
SLOPE = 0.185                   # roof fall (10.5 deg) toward the back
Z_FASC = 0.712                  # front face of the front fascia (z)
Y_FASC = 2.080                  # purlin top / sheet underside at the fascia
SH_F, SH_B = 0.740, -0.770      # corrugated sheet front / back edge (z)
CORR_P, CORR_A = 0.076, 0.018   # corrugation pitch / depth (3 in x 3/4 in)
SH_W = 10 * CORR_P              # one sheet across (10 pitches)
SH_X0 = -0.703                  # left edge of the left sheet
SH_LAP = 1.5 * CORR_P
PUR_H, RAF_H = 0.038, 0.089

def y_s(z): return Y_FASC + (np.asarray(z, float) - Z_FASC) * SLOPE    # purlin top / sheet underside
Y_TOP_F = float(y_s(0.5335) - PUR_H - RAF_H)    # front top plate top (rafter seat)
Y_TOP_B = float(y_s(-0.5335) - PUR_H - RAF_H)   # back top plate top
Y_FB_TOP = 1.838                # front wall boards stop here: the open vent gap up to the header board
Y_HDR = (1.880, 1.992)          # horizontal header board over the gap (covers the top plate and the rafter seats)
Z_IN = HD - TB                  # inner face of front/back sheathing
X_IN = HW - TB                  # inner face of the side sheathing

# door
DOOR_X0, DOOR_X1 = -0.303, 0.313          # 8 mm shadow gap to the opening each side
DOOR_Y0, DOOR_Y1 = 0.262, 1.835
OPEN_X0, OPEN_X1 = -0.311, 0.321      # rough opening between the jamb boards
HINGE = (-0.3075, 0.6035)             # hinge axis (x, z): outer face of the door at its left edge (strap thickness)
DOOR_OPEN_DEG = -100.0                # about +Y: negative = the free edge swings out (+Z)
CAT_C = (-0.088, 1.585)               # cat head centre on the door (x, y)
CAT_W = 0.210                         # across the cheeks
STAR_C, STAR_R, STAR_ROT = (0.111, 1.566), 0.043, 9.0
LEDGES = ((0.330, 0.425), (1.725, 1.815))
# seat
Y_SEAT = Y_FLOOR + 0.420              # seat top
SEAT_Z0, SEAT_Z1 = -0.575, -0.055     # seat top boards (back edge .. front edge)
SEAT_JOINT = -0.329
HOLE_C, HOLE_R = (0.0, -0.292), (0.105, 0.125)
LID_Z0, LID_Z1, LID_W = -0.458, -0.128, 0.34
LID_T = 0.020
LID_PIV = (0.0, Y_SEAT + LID_T, LID_Z0 + 0.004)
LID_OPEN_DEG = -96.0
# vent (back wall, u = -x)
VENT_U, VENT_V = (-0.100, 0.100), (1.445, 1.585)

LANE_W, N_LANES = 0.20, 5             # wood atlas: board skins
WOOD_MU, WOOD_MV = 1.10, 2.20         # metres covered by the wood atlas
EG_U0 = 1.0                           # end-grain lane u (0.10 m wide); v < 1.1 weathered ends, v >= 1.1 fresh cuts
LANE_M = 0.008                        # LOD0 boards stay this far from the lane edge bands


# =================================================================== small math
def nrm(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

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
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# =================================================================== 2D polygons
def area2(Q):
    Q = np.asarray(Q, float); return 0.5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1])

def ccw(Q):
    Q = np.asarray(Q, float); return Q if area2(Q) > 0 else Q[::-1].copy()

def earclip(Q):
    """Ear clipping of a simple CCW polygon -> list of index triples."""
    Q = np.asarray(Q, float); idx = list(range(len(Q))); tris = []
    def cr(a, b, c): return (Q[b, 0] - Q[a, 0]) * (Q[c, 1] - Q[a, 1]) - (Q[b, 1] - Q[a, 1]) * (Q[c, 0] - Q[a, 0])
    guard = 0
    while len(idx) > 3 and guard < 20000:
        guard += 1; best = None
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(a, b, c) <= 1e-14: continue
            ok = True
            for p in idx:
                if p in (a, b, c) or np.allclose(Q[p], Q[a]) or np.allclose(Q[p], Q[b]) or np.allclose(Q[p], Q[c]): continue
                if cr(a, b, p) >= -1e-14 and cr(b, c, p) >= -1e-14 and cr(c, a, p) >= -1e-14: ok = False; break
            if ok:   # prefer fat ears (fewer slivers): smallest max/min edge ratio of the first few candidates
                e = [np.linalg.norm(Q[a] - Q[b]), np.linalg.norm(Q[b] - Q[c]), np.linalg.norm(Q[c] - Q[a])]
                q = cr(a, b, c) / (max(e) ** 2 + 1e-12)
                if best is None or q > best[0]: best = (q, k)
        if best is None:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
        k = best[1]; a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
        tris.append((a, b, c)); idx.pop(k)
    if len(idx) == 3: tris.append(tuple(idx))
    return tris

def clip_half(Q, axis, val, keep_ge):
    """Sutherland-Hodgman against axis-aligned half plane; points on the line are snapped exactly."""
    out = []; n = len(Q)
    for i in range(n):
        a, b = Q[i], Q[(i + 1) % n]
        ia = (a[axis] >= val) if keep_ge else (a[axis] <= val)
        ib = (b[axis] >= val) if keep_ge else (b[axis] <= val)
        if ia: out.append(a)
        if ia != ib:
            t = (val - a[axis]) / (b[axis] - a[axis]); p = a + t * (b - a); p = p.copy(); p[axis] = val; out.append(p)
    return np.array(out) if out else np.zeros((0, 2))

def rect_minus(rect, hole):
    """rect (u0, v0, u1, v1) minus a hole polygon that crosses exactly one rect edge (once in, once out).
    Returns (outline CCW, kinds) where kinds[i] is the kind of edge i -> i+1: 'L' long side, 'E' end, 'C' cut."""
    u0, v0, u1, v1 = rect
    H = ccw(np.asarray(hole, float))
    for ax, val, ge in ((0, u0, True), (0, u1, False), (1, v0, True), (1, v1, False)): H = clip_half(H, ax, val, ge)
    if len(H) < 3: return None
    corners = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    ckind = ["E", "L", "E", "L"]        # bottom end, right side, top end, left side
    def on_edge(p):
        for e, (ax, val) in enumerate(((1, v0), (0, u1), (1, v1), (0, u0))):
            if abs(p[ax] - val) < 1e-9: return e
        return -1
    n = len(H); touch = None
    for i in range(n):
        ea, eb = on_edge(H[i]), on_edge(H[(i + 1) % n])
        if ea >= 0 and ea == eb and np.linalg.norm(H[i] - H[(i + 1) % n]) > 1e-7: touch = (i, ea)
    if touch is None: raise ValueError("hole does not touch the board edge")
    i, e = touch
    chain_ = [H[(i - k) % n] for k in range(n)]          # H[i], H[i-1], ..., H[i+1]
    out, kinds = [], []
    for c in range(4):
        out.append(corners[c]); kinds.append(ckind[c])
        if c == e:
            for k, p in enumerate(chain_):
                out.append(p); kinds.append("C" if k < n - 1 else ckind[c])
    # drop coincident points
    O, K = [], []
    for p, k in zip(out, kinds):
        if O and np.linalg.norm(p - O[-1]) < 1e-7: K[-1] = k; continue
        O.append(p); K.append(k)
    if np.linalg.norm(O[0] - O[-1]) < 1e-7: O.pop(); K.pop()
    return np.array(O), K

def inset(O, offs):
    """Offset a CCW polygon inward; offs[i] = offset of edge i (i -> i+1)."""
    n = len(O); out = []
    for i in range(n):
        p0, p1, p2 = O[i - 1], O[i], O[(i + 1) % n]
        d1 = nrm(p1 - p0); d2 = nrm(p2 - p1)
        n1 = np.array([-d1[1], d1[0]]); n2 = np.array([-d2[1], d2[0]])
        a = p1 + n1 * offs[i - 1]; b = p1 + n2 * offs[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6: q = (a + b) / 2
        else:
            t = ((b - a)[0] * d2[1] - (b - a)[1] * d2[0]) / den; q = a + d1 * t
        lim = 2.5 * max(offs[i - 1], offs[i])
        if np.linalg.norm(q - p1) > lim: q = p1 + nrm(q - p1) * lim
        out.append(q)
    return np.array(out)

def poly_normals(O, sharp=35.0):
    """Outward in-plane normals at the vertices of a CCW polygon: (left-of-vertex, right-of-vertex) pairs;
    equal (averaged) where the corner is gentler than `sharp` degrees."""
    n = len(O); e = np.roll(O, -1, 0) - O; e = nrm(e); en = np.c_[e[:, 1], -e[:, 0]]   # outward for CCW
    prev = np.roll(en, 1, 0)
    avg = nrm(en + prev); smooth = np.einsum("ij,ij->i", en, prev) > math.cos(D(sharp))
    nin = np.where(smooth[:, None], avg, prev); nout = np.where(smooth[:, None], avg, en)
    return nin, nout           # nin: normal used by the edge ending here, nout: by the edge starting here

def cat_head(cx, cy, width, n_arc=5):
    """Front-facing cat head silhouette (CCW): round skull, wide cheeks, two tall pointed ears."""
    s = width / 1.0
    # control points (normalised: cheeks span x -0.5..0.5), walked CCW from the chin
    R = [(0.00, -0.392), (0.15, -0.382), (0.290, -0.330), (0.405, -0.240), (0.478, -0.130), (0.502, -0.030),
         (0.484, 0.065), (0.445, 0.140)]
    ear_o = (0.418, 0.190)                # ear outer base (temples narrower than the cheeks)
    tip = (0.448, 0.600)                  # ear tip: up and a little out
    ear_i = (0.135, 0.318)                # ear inner base
    top = [(0.066, 0.332), (0.0, 0.336)]
    from assets import chaikin
    side = chaikin(np.array(R + [ear_o]), 2)
    ear_out = np.array([ear_o, (0.426, 0.320), (0.437, 0.465), tip])
    ear_in = np.array([tip, (0.370, 0.522), (0.258, 0.420), ear_i])
    crown = chaikin(np.array([ear_i] + top), 1)[1:]
    half = np.vstack([side, ear_out[1:], ear_in[1:], crown])      # x >= 0, chin -> crown centre
    half = half[half[:, 0] > 1e-6] if False else half
    left = half[::-1].copy(); left[:, 0] *= -1                    # mirror for x <= 0 (crown -> chin)
    P = np.vstack([half[:-1], left[:-1]])
    # tidy: merge near-duplicates
    Q = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p - Q[-1]) > 0.004: Q.append(p)
    P = np.array(Q) * s + (cx, cy)
    return ccw(P)

def star(cx, cy, r, rot_deg=0.0, ratio=0.40):
    pts = []
    for k in range(10):
        a = D(90 + rot_deg + 36 * k); rr = r if k % 2 == 0 else r * ratio
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return ccw(np.array(pts))

def ellipse(cx, cy, rx, ry, n=28):
    return ccw(np.array([(cx + rx * math.cos(2 * math.pi * k / n), cy + ry * math.sin(2 * math.pi * k / n)) for k in range(n)]))


# =================================================================== board builders
class Frame:
    """Board frame: world = O + u*U + v*V + w*W (U x V = W, W outward = the board's show face)."""
    def __init__(s, O, U, V, W):
        s.O, s.U, s.V, s.W = (np.asarray(x, float) for x in (O, U, V, W))
    def P(s, u, v, w):
        u, v, w = (np.asarray(x, float) for x in (u, v, w))
        return s.O + u[..., None] * s.U + v[..., None] * s.V + w[..., None] * s.W
    def N(s, nu, nv, nw):
        return nrm(np.asarray(nu, float)[..., None] * s.U + np.asarray(nv, float)[..., None] * s.V + np.asarray(nw, float)[..., None] * s.W)

class Deform:
    """Small out-of-plane distortions of a board, as w(u, v) offsets in its frame."""
    def __init__(s, u0, u1, v0, v1, cup=0.0, twist=0.0, bow=0.0, proud=0.0, lean=0.0, tilt=0.0):
        s.uc, s.hw = (u0 + u1) / 2, max((u1 - u0) / 2, 1e-3); s.vc, s.hl = (v0 + v1) / 2, max((v1 - v0) / 2, 1e-3)
        s.cup, s.twist, s.bow, s.proud, s.lean, s.tilt = cup, twist, bow, proud, lean, tilt
    def d(s, u, v):
        a = (np.asarray(u, float) - s.uc) / s.hw; b = (np.asarray(v, float) - s.vc) / s.hl
        return (s.proud + s.lean * (v - s.vc) + s.tilt * (u - s.uc) + s.cup * (a * a - 1 / 3)
                + s.twist * (u - s.uc) * (v - s.vc) + s.bow * (1 - b * b))
    def grad(s, u, v):
        a = (np.asarray(u, float) - s.uc) / s.hw; b = (np.asarray(v, float) - s.vc) / s.hl
        du = s.tilt + s.cup * 2 * a / s.hw + s.twist * (v - s.vc)
        dv = s.lean + s.twist * (u - s.uc) - s.bow * 2 * b / s.hl
        return du, dv

NODEF = Deform(0, 1, 0, 1)

class Skin:
    """Where a board samples the wood atlas: lane (0..4), offset inside the lane, u-mirror, v offset; and its
    COLOR_0 tints. map_face(u, v) -> atlas UV (0..1)."""
    def __init__(s, lane, uoff, voff, mirror, u0, v0, w, tint=(1, 1, 1), back_lane=None, back_off=(0.0, 0.0),
                 back_tint=(0.62, 0.58, 0.54), damp=None, eoff=(0.0, 0.0)):
        s.lane, s.uoff, s.voff, s.mirror, s.u0, s.v0, s.w = lane, uoff, voff, mirror, u0, v0, w
        s.tint = np.asarray(tint, float); s.back_tint = np.asarray(back_tint, float)
        s.back_lane = (lane + 2) % N_LANES if back_lane is None else back_lane; s.back_off = back_off
        s.damp = damp        # None or (y_ground_ref, strength, greenish)
        s.eoff = eoff
    def face(s, u, v, back=False):
        du = np.asarray(u, float) - s.u0
        if s.mirror: du = s.w - du
        lane = s.back_lane if back else s.lane
        uo, vo = (s.back_off if back else (s.uoff, s.voff))
        um = lane * LANE_W + uo + du; vm = vo + (np.asarray(v, float) - s.v0)
        return np.c_[np.ravel(um) / WOOD_MU, np.ravel(vm) / WOOD_MV]
    def side(s, along, depth):
        um = s.lane * LANE_W + s.uoff + 0.004 + np.asarray(depth, float); vm = s.voff + np.asarray(along, float) - s.v0
        return np.c_[np.ravel(um) / WOOD_MU, np.ravel(vm) / WOOD_MV]
    def end(s, across, depth, fresh=False):
        um = EG_U0 + 0.012 + s.eoff[0] + np.asarray(depth, float)
        vm = (1.12 if fresh else 0.02) + s.eoff[1] + np.asarray(across, float)
        return np.c_[np.ravel(um) / WOOD_MU, np.ravel(vm) / WOOD_MV]
    def col(s, P, n_out, back=False):
        """per-vertex tint: board tint, damp/moss bottom gradient, interior dust."""
        c = np.tile(s.back_tint if back else s.tint, (len(P), 1))
        if s.damp is not None:
            yref, k, g = s.damp
            f = 1 - sstep(yref + 0.0, yref + 0.20, P[:, 1])       # 1 at the bottom -> 0 at +20 cm
            dark = np.array([0.40, 0.36, 0.30]) if not back else np.array([0.55, 0.50, 0.45])
            if g: dark = np.array([0.33, 0.38, 0.24]) if not back else dark
            c = c * (1 - k * f[:, None]) + c * dark * (k * f[:, None])
        return np.clip(c, 0, 1)


class MB:
    """Mesh accumulator: lists of P, N, UV, COL, I for one material."""
    def __init__(s, mat, inner=None):
        s.mat = mat; s.P, s.N, s.UV, s.C, s.I = [], [], [], [], []; s.n = 0
        s.inner = MB(inner) if inner else None     # board back faces (the interior side) go here: darker dusty material
    def bk(s): return s.inner if s.inner is not None else s
    def add(s, P, N, UV, C, I):
        P = np.asarray(P, float).reshape(-1, 3)
        s.P.append(P); s.N.append(np.asarray(N, float).reshape(-1, 3)); s.UV.append(np.asarray(UV, float).reshape(-1, 2))
        s.C.append(np.ones((len(P), 3)) if C is None else np.asarray(C, float).reshape(-1, 3))
        s.I.append(np.asarray(I, np.int64).reshape(-1, 3) + s.n); s.n += len(P)
    def quads(s, P, N, UV, C, rows, cols):
        """P etc. laid out (rows, cols) row-major; emits (rows-1)*(cols-1) quads."""
        idx = np.arange(rows * cols).reshape(rows, cols)
        a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); d = idx[1:, :-1].ravel()
        s.add(P, N, UV, C, np.r_[np.c_[a, b, c], np.c_[a, c, d]])
    def mesh(s, node=None, pivot=None):
        if not s.P: return None
        m = Mesh(np.vstack(s.P), np.vstack(s.N), np.vstack(s.UV), np.vstack(s.I), s.mat)
        m.COL = np.vstack(s.C); fix_winding(m)
        m.node = node; m.pivot = pivot
        return m


def board_grid(mb, F, u0, u1, vb, vt, skin, t=TB, c=0.003, dfm=None, rows=None, back=True, ends=(True, True),
               sides=(True, True), back_cols=3):
    """A rectangular-ish board. vb(u) / vt(u): callables or numbers (bottom / top end along v, piecewise in u).
    Front face (w = t) inset by the chamfer c, rounded-edge normals; side walls, ends (end grain), back face.
    rows: interior row fractions (0..1) in addition to 0 and 1."""
    dfm = dfm or NODEF
    fb = vb if callable(vb) else (lambda u, _v=vb: np.full(np.shape(u), _v, float))
    ft = vt if callable(vt) else (lambda u, _v=vt: np.full(np.shape(u), _v, float))
    um = (u0 + u1) / 2
    tr = np.array([0.0] + sorted(rows or []) + [1.0])
    def V(u, t_, inset=0.0):
        b = fb(u) + inset; e = ft(u) - inset; return b + np.outer(t_, np.ones(np.shape(u))) * (e - b) if np.ndim(u) else b + t_ * (e - b)
    def W(u, v, w0): return w0 + dfm.d(u, v)
    def fn(u, v):
        du, dv = dfm.grad(u, v); return F.N(-du, -dv, np.ones_like(du))
    R = len(tr)
    # ---- front face: columns B, M, C at w = t
    cu = np.array([u0 + c, um, u1 - c])
    vv = np.stack([V(np.array([x]), tr, c)[:, 0] for x in cu], 1)                 # (R, 3)
    UU = np.tile(cu, (R, 1))
    P = F.P(UU, vv, W(UU, vv, t)); N = fn(UU, vv)
    mb.quads(P.reshape(-1, 3), N.reshape(-1, 3), skin.face(UU, vv), skin.col(P.reshape(-1, 3), None), R, 3)
    # ---- long chamfers + sides
    for side, (uf, ue, sgn) in enumerate(((u0 + c, u0, -1.0), (u1 - c, u1, 1.0))):
        if not sides[side]: continue
        vf = V(np.array([uf]), tr, c)[:, 0]; ve = V(np.array([ue]), tr, 0.0)[:, 0]
        Pf = F.P(np.full(R, uf), vf, W(uf, vf, t)); Pe = F.P(np.full(R, ue), ve, W(ue, ve, t - c))
        Ns = F.N(np.full(R, sgn), np.zeros(R), np.zeros(R))
        cols = [Pf, Pe] if sgn < 0 else [Pe, Pf]; ncol = [fn(np.full(R, uf), vf), Ns] if sgn < 0 else [Ns, fn(np.full(R, uf), vf)]
        uvc = [skin.face(np.full(R, uf), vf), skin.face(np.full(R, ue), ve)]
        if sgn > 0: uvc = uvc[::-1]
        Pq = np.stack(cols, 1); Nq = np.stack(ncol, 1); UVq = np.stack(uvc, 1)
        mb.quads(Pq.reshape(-1, 3), Nq.reshape(-1, 3), UVq.reshape(-1, 2), skin.col(Pq.reshape(-1, 3), None), R, 2)
        # side wall: from w = t - c to 0
        Pb = F.P(np.full(R, ue), ve, W(ue, ve, 0.0))
        Pq = np.stack([Pe, Pb], 1) if sgn > 0 else np.stack([Pb, Pe], 1)
        Nq = np.stack([Ns, Ns], 1)
        dep = np.array([0.0, t - c]) if sgn > 0 else np.array([t - c, 0.0])
        UVq = np.stack([skin.side(ve, np.full(R, d_)) for d_ in (dep if sgn > 0 else dep)], 1)
        Cq = skin.col(Pq.reshape(-1, 3), None)
        if t < 0.03:      # sheathing: the board edges sit in the dark gaps (deeper = darker)
            Cq = (Cq.reshape(R, 2, 3) * (np.array([0.7, 0.3]) if sgn > 0 else np.array([0.3, 0.7]))[None, :, None]).reshape(-1, 3)
        mb.quads(Pq.reshape(-1, 3), Nq.reshape(-1, 3), UVq.reshape(-1, 2), Cq, R, 2)
    # ---- end chamfers and end walls (bottom: t=0 row, top: t=1 row)
    for k, (ti, sgn) in enumerate(((0.0, -1.0), (1.0, 1.0))):
        if not ends[k]: continue
        cf = cu; vf = np.array([V(np.array([x]), np.array([ti]), c)[0, 0] for x in cf])
        ce = np.array([u0, um, u1]); ve = np.array([V(np.array([x]), np.array([ti]), 0.0)[0, 0] for x in ce])
        Pf = F.P(cf, vf, W(cf, vf, t)); Pe = F.P(ce, ve, W(ce, ve, t - c))
        # end direction: along -V at the bottom, +V at the top (tilted by the end's slope)
        dvdu = (ve[2] - ve[0]) / max(u1 - u0, 1e-6)
        ne = F.N(np.full(3, -dvdu * sgn), np.full(3, sgn), np.zeros(3))
        rowsP = [Pe, Pf] if sgn < 0 else [Pf, Pe]; rowsN = [ne, fn(cf, vf)] if sgn < 0 else [fn(cf, vf), ne]
        rowsUV = [skin.face(ce, ve), skin.face(cf, vf)] if sgn < 0 else [skin.face(cf, vf), skin.face(ce, ve)]
        Pq = np.stack(rowsP, 0); mb.quads(Pq.reshape(-1, 3), np.stack(rowsN, 0).reshape(-1, 3), np.stack(rowsUV, 0).reshape(-1, 2),
                                          skin.col(Pq.reshape(-1, 3), None), 2, 3)
        Pb = F.P(ce, ve, W(ce, ve, 0.0))
        rowsP = [Pb, Pe] if sgn < 0 else [Pe, Pb]
        dep = [0.0, t - c] if sgn < 0 else [t - c, 0.0]
        UVq = np.stack([skin.end(ce - u0, np.full(3, d_)) for d_ in dep], 0)
        Pq = np.stack(rowsP, 0)
        mb.quads(Pq.reshape(-1, 3), np.stack([ne, ne], 0).reshape(-1, 3), UVq.reshape(-1, 2), skin.col(Pq.reshape(-1, 3), None), 2, 3)
    # ---- back face (w = 0), columns A, (M), D
    if back:
        bc = np.array([u0, um, u1]) if back_cols == 3 else np.array([u0, u1])
        vv = np.stack([V(np.array([x]), tr, 0.0)[:, 0] for x in bc], 1)
        UU = np.tile(bc, (R, 1))
        P = F.P(UU, vv, W(UU, vv, 0.0)); du, dv = dfm.grad(UU, vv); N = F.N(du, dv, -np.ones_like(du))
        Pr = P.reshape(-1, 3)
        mb.bk().quads(Pr, N.reshape(-1, 3), skin.face(UU, vv, back=True), skin.col(Pr, None, back=True), R, len(bc))


def board_poly(mb, F, O, kinds, skin, t=TB, c=0.003, c_cut=0.0015, dfm=None, back=True, smooth_cut=40.0):
    """A board of any simple outline O (CCW in (u, v)), kinds[i] = 'L' / 'E' / 'C' for edge i -> i+1.
    Cut edges ('C': the cat, the star, the seat hole, splits) get a small chamfer and fresh end grain."""
    dfm = dfm or NODEF
    O = np.asarray(O, float); n = len(O)
    offs = np.array([c_cut if k == "C" else c for k in kinds])
    I_ = inset(O, offs)
    cv = np.minimum(offs, np.roll(offs, 1))            # per-vertex chamfer depth
    def W(u, v, w0): return w0 + dfm.d(u, v)
    def fn(u, v):
        du, dv = dfm.grad(u, v); return F.N(-du, -dv, np.ones_like(np.asarray(du, float)))
    # front
    tri = np.array(earclip(I_))
    Pf = F.P(I_[:, 0], I_[:, 1], W(I_[:, 0], I_[:, 1], t)); Nf = fn(I_[:, 0], I_[:, 1])
    mb.add(Pf, Nf, skin.face(I_[:, 0], I_[:, 1]), skin.col(Pf, None), tri)
    # back
    if back:
        trb = np.array(earclip(O))[:, ::-1]
        Pb = F.P(O[:, 0], O[:, 1], W(O[:, 0], O[:, 1], 0.0)); du, dv = dfm.grad(O[:, 0], O[:, 1])
        mb.bk().add(Pb, F.N(du, dv, -np.ones(n)), skin.face(O[:, 0], O[:, 1], back=True), skin.col(Pb, None, back=True), trb)
    # chamfer + side per edge
    nin, nout = poly_normals(O, smooth_cut)
    arc = 0.0
    for i in range(n):
        j = (i + 1) % n; k = kinds[i]
        a, b = O[i], O[j]; ia, ib = I_[i], I_[j]
        na, nb = nout[i], nin[j]
        L = np.linalg.norm(b - a)
        Pc = np.array([F.P(ia[0], ia[1], W(ia[0], ia[1], t)), F.P(ib[0], ib[1], W(ib[0], ib[1], t)),
                       F.P(b[0], b[1], W(b[0], b[1], t - cv[j])), F.P(a[0], a[1], W(a[0], a[1], t - cv[i]))])
        Nc = np.array([fn(ia[0], ia[1]), fn(ib[0], ib[1]), F.N(nb[0], nb[1], 0.0), F.N(na[0], na[1], 0.0)])
        UVc = skin.face(np.array([ia[0], ib[0], b[0], a[0]]), np.array([ia[1], ib[1], b[1], a[1]]))
        mb.add(Pc, Nc, UVc, skin.col(Pc, None), [(0, 1, 2), (0, 2, 3)])
        Ps = np.array([F.P(a[0], a[1], W(a[0], a[1], t - cv[i])), F.P(b[0], b[1], W(b[0], b[1], t - cv[j])),
                       F.P(b[0], b[1], W(b[0], b[1], 0.0)), F.P(a[0], a[1], W(a[0], a[1], 0.0))])
        Ns = np.array([F.N(na[0], na[1], 0.0), F.N(nb[0], nb[1], 0.0), F.N(nb[0], nb[1], 0.0), F.N(na[0], na[1], 0.0)])
        if k == "L":
            UVs = skin.side(np.array([a[1], b[1], b[1], a[1]]), np.array([t, t, 0, 0]))
        else:
            UVs = skin.end(np.array([arc, arc + L, arc + L, arc]) % 0.9, np.array([t, t, 0, 0]), fresh=(k == "C"))
        mb.add(Ps, Ns, UVs, skin.col(Ps, None), [(0, 1, 2), (0, 2, 3)])
        arc += L


def timber(mb, p0, p1, up, w, h, skin, c=0.003, rows=None, ends=(True, True)):
    """A sawn timber from p0 to p1 (centre line of its BACK face... no: centre line of the piece), width w along
    `up` x dir, height h along `up`. Built as a board (show face = +up side)."""
    p0, p1, up = (np.asarray(x, float) for x in (p0, p1, up))
    V = nrm(p1 - p0); Wd = nrm(up - np.dot(up, V) * V); U = np.cross(V, Wd)
    L = np.linalg.norm(p1 - p0)
    O = p0 - U * (w / 2) - Wd * (h / 2)
    F = Frame(O, U, V, Wd)
    board_grid(mb, F, 0.0, w, 0.0, L, skin, t=h, c=c, rows=rows, ends=ends)
    return F


# =================================================================== layout (deterministic)
WALLF = {
    "Front": Frame((0, 0, Z_IN), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "Back": Frame((0, 0, -Z_IN), (-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "Left": Frame((-X_IN, 0, 0), (0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "Right": Frame((X_IN, 0, 0), (0, 0, -1), (0, 1, 0), (1, 0, 0)),
}
WALL_U = {"Front": (-HW, HW), "Back": (-HW, HW), "Left": (-Z_IN, Z_IN), "Right": (-Z_IN, Z_IN)}
WALL_NODE = {k: "Wall_" + k for k in WALLF}
WALL_PIVOT = {"Front": (0.0, 0.095, HD), "Back": (0.0, 0.095, -HD), "Left": (-HW, 0.095, 0.0), "Right": (HW, 0.095, 0.0)}

def wall_top(wall, u):
    u = np.asarray(u, float)
    if wall == "Front": return np.full(u.shape, Y_FB_TOP)
    if wall == "Back": return np.full(u.shape, Y_TOP_B)
    z = u if wall == "Left" else -u
    return y_s(z) - PUR_H - 0.003

def wall_members(wall):
    """Horizontal framing centre lines the boards are nailed to (y), as functions of u."""
    top = (lambda u: np.full(np.shape(u), 1.800)) if wall == "Front" else \
          (lambda u, w=wall: wall_top(w, u) - (0.019 if w == "Back" else 0.105))
    return [lambda u: np.full(np.shape(u), Y_FLOOR + 0.019), lambda u: np.full(np.shape(u), GIRTS[0]),
            lambda u: np.full(np.shape(u), GIRTS[1]), top]

class Piece:
    def __init__(s, **k): s.__dict__.update(k)

# tints: silver grey, warm worn tan, dark grey, blue-grey (multiplied with the lane's own colour)
TINTS = [(1.0, 0.98, 0.95), (1.0, 0.92, 0.82), (0.74, 0.73, 0.72), (0.90, 0.91, 0.92), (0.96, 0.90, 0.83), (0.80, 0.78, 0.76)]

def _columns(rng, a, b, fixed=()):
    """Board columns over [a, b]: widths 9.5-17.5 cm, gaps 1-9 mm; `fixed` = list of (u0, u1) columns to keep."""
    segs = []; cur = a
    for f0, f1 in sorted(fixed) + [(b, b)]:
        span = f0 - cur
        if span > 0.02:
            n = max(1, int(round(span / 0.135)))
            w = rng.uniform(0.75, 1.25, n); g = rng.choice([0.0015, 0.002, 0.004, 0.005, 0.007, 0.009], n - 1, p=[.3, .2, .2, .12, .1, .08]) if n > 1 else np.zeros(0)
            w = w / w.sum() * (span - g.sum() - (0.003 if f0 < b else 0.0))
            x = cur
            for i in range(n):
                segs.append((x, x + w[i])); x += w[i] + (g[i] if i < n - 1 else 0)
        if f0 < b: segs.append((f0, f1)); cur = f1 + rng.choice([0.002, 0.004, 0.006])
    return segs

def _split_v(rng, vb, vt, mode):
    """Butt joints of one column: on the girt lines (+- 3 cm)."""
    cuts = []
    if mode in (1, 3): cuts.append(GIRTS[0] + rng.uniform(-0.03, 0.03))
    if mode in (2, 3): cuts.append(GIRTS[1] + rng.uniform(-0.03, 0.03))
    edges = [vb] + sorted(cuts) + [vt]; out = []
    for i in range(len(edges) - 1):
        g = rng.uniform(0.0015, 0.005) / 2
        out.append((edges[i] + (g if i > 0 else 0), edges[i + 1] - (g if i < len(edges) - 2 else 0)))
    return out

_LAYOUT = {}
def layout():
    """All exterior wall board pieces (and the door boards) with their skins and distortions."""
    if _LAYOUT: return _LAYOUT
    rng = np.random.default_rng(1962)
    pieces = []
    spec = {
        # explicit front (matches the photo: two columns each side of the door, joints on the girts)
        "Front": [((-HW, -0.437), (1,)), ((-0.433, OPEN_X0), (3,)), ((OPEN_X1, 0.432), (1,)), ((0.437, HW), (2,))],
    }
    cols = {"Front": spec["Front"]}
    for wall, seed in (("Left", 11), ("Right", 12), ("Back", 13)):
        r = np.random.default_rng(seed)
        fixed = [(-0.100, -0.0015), (0.0015, 0.100)] if wall == "Back" else []
        segs = _columns(r, WALL_U[wall][0], WALL_U[wall][1], fixed)
        modes = r.choice([0, 1, 2, 3], len(segs), p=[0.30, 0.25, 0.25, 0.20])
        cols[wall] = [((a, b), (int(m),)) for (a, b), m in zip(segs, modes)]
    lane_prev = {}
    for wall, cl in cols.items():
        r = np.random.default_rng({"Front": 21, "Left": 22, "Right": 23, "Back": 24}[wall])
        prev_lane = -1
        for ci, ((u0, u1), (mode,)) in enumerate(cl):
            vb0 = 0.095 + r.uniform(-0.010, 0.006)
            vt0 = float(wall_top(wall, (u0 + u1) / 2)) if wall in ("Front", "Back") else None
            top_ref = float(wall_top(wall, np.array([u0, u1])).max())
            vspans = _split_v(r, vb0, top_ref, mode)
            if wall == "Back" and abs((u0 + u1) / 2) < 0.1:          # the vent: these two columns stop for it
                vspans = [(vb0, GIRTS[1] - 0.002), (GIRTS[1] + 0.002, VENT_V[0]), (VENT_V[1], top_ref)]
            for pi, (va, vb_) in enumerate(vspans):
                lane = int(r.integers(N_LANES))
                while lane in (prev_lane if pi == 0 else -9, lane_prev.get((wall, ci - 1, pi), -9), lane_prev.get((wall, ci, pi - 1), -9),
                               lane_prev.get((wall, ci - 1, pi + 1), -9)):
                    lane = int(r.integers(N_LANES))
                lane_prev[(wall, ci, pi)] = lane
                # piece width jitter: pieces of one column are not quite the same board
                wj = r.uniform(-0.004, 0.003) if 0 < ci < len(cl) - 1 else 0.0
                pu0, pu1 = (u0 + (wj if pi % 2 else 0.0), u1 + (0.0 if pi % 2 else wj))
                pu0, pu1 = (u0, u1) if (u1 - u0) < 0.09 else (pu0, pu1)
                w = pu1 - pu0; L = vb_ - va
                bottom = pi == 0; top = pi == len(vspans) - 1
                tint = np.array(TINTS[int(r.integers(len(TINTS)))]) * r.uniform(0.94, 1.04, 3) ** 0.3 * r.uniform(0.93, 1.03)
                p = Piece(wall=wall, col=ci, idx=pi, u0=pu0, u1=pu1, va=va, vb=vb_, lane=lane,
                          uoff=LANE_M + r.uniform(0, max(LANE_W - 2 * LANE_M - w, 0.0)),
                          voff=r.uniform(0.01, max(WOOD_MV - L - 0.04, 0.02)), mirror=bool(r.integers(2)),
                          tint=np.clip(tint, 0, 1),
                          back_tint=np.clip(np.array([0.80, 0.76, 0.70]) * r.uniform(0.9, 1.08) * r.uniform(0.96, 1.04, 3), 0, 1),
                          cup=r.uniform(0.0008, 0.0026) * (1 if r.random() < 0.8 else -1), twist=r.uniform(-0.035, 0.035),
                          bow=r.uniform(-0.002, 0.003), proud=0.0, lean=0.0, tilt=r.uniform(-0.006, 0.006),
                          jag_b=(r.uniform(-0.006, 0.004, 3) if bottom else np.zeros(3)), jag_t=np.zeros(3) + r.uniform(-0.003, 0.0),
                          damp=((vb0, r.uniform(0.55, 0.85), bool(r.random() < 0.35)) if bottom else None),
                          top_follow=(wall in ("Left", "Right")) and top, kind="grid", poly=None, back_lane=int(r.integers(N_LANES)),
                          back_off=(LANE_M + r.uniform(0, 0.05), r.uniform(0.02, 0.6)), eoff=(r.uniform(0, 0.06), r.uniform(0, 0.15)))
                pieces.append(p)
            prev_lane = lane_prev[(wall, ci, 0)]
    # ---- character boards (hand-placed, like the photo)
    def find(wall, col, idx=0): return next(p for p in pieces if p.wall == wall and p.col == col and p.idx == idx)
    def last(wall, col): return max((p for p in pieces if p.wall == wall and p.col == col), key=lambda q: q.idx)
    # loose / proud boards
    for wall, col, pr, ti, le in (("Left", 2, 0.007, 0.05, -0.006), ("Back", 6, 0.005, -0.04, 0.0), ("Right", 5, 0.004, 0.0, -0.010)):
        p = find(wall, min(col, max(q.col for q in pieces if q.wall == wall)))
        p.proud, p.tilt, p.lean = pr, ti, le
    # rotted, broken bottom ends
    for wall, col, jag in (("Left", 4, (-0.002, 0.030, 0.012)), ("Front", 3, (0.010, 0.022, -0.004)), ("Back", 1, (0.020, -0.004, 0.026)),
                           ("Right", 1, (0.0, 0.026, 0.034))):
        p = find(wall, min(col, max(q.col for q in pieces if q.wall == wall))); p.jag_b = np.array(jag)
    # split boards (a real V crack up from the bottom end) and a cracked top end
    for wall, col, frac, h, wd in (("Left", 6, 0.42, 0.26, 0.006), ("Back", 3, 0.55, 0.19, 0.005), ("Front", 0, 0.38, 0.33, 0.004)):
        p = find(wall, min(col, max(q.col for q in pieces if q.wall == wall)))
        p.kind = "split"; p.split = (frac, h, wd, "b")
    p = last("Right", 3); p.kind = "split"; p.split = (0.6, 0.21, 0.004, "t")
    _LAYOUT["pieces"] = pieces
    _LAYOUT["door"] = door_layout()
    return _LAYOUT


def door_layout():
    r = np.random.default_rng(77)
    cols = [(-0.303, -0.214, (0.472,)), (-0.212, -0.087, (0.702,)), (-0.085, 0.045, (1.022,)), (0.047, 0.185, (STAR_C[1],)),
            (0.187, 0.313, ())]
    lanes = [3, 0, 4, 1, 2]
    out = []
    for ci, (u0, u1, cuts) in enumerate(cols):
        edges = [DOOR_Y0 + r.uniform(-0.0005, 0.0005)] + list(cuts) + [DOOR_Y1 - r.uniform(0, 0.001)]   # door ends sawn square
        for pi in range(len(edges) - 1):
            va = edges[pi] + (0.0015 if pi > 0 else 0); vb = edges[pi + 1] - (0.0015 if pi < len(edges) - 2 else 0)
            w = u1 - u0; L = vb - va
            lane = lanes[ci] if pi == 0 else (lanes[ci] + 2) % N_LANES
            tint = np.array(TINTS[[0, 1, 3, 2, 4][ci] if pi == 0 else 5]) * r.uniform(0.95, 1.03)
            out.append(Piece(wall="Door", col=ci, idx=pi, u0=u0, u1=u1, va=va, vb=vb, lane=lane,
                             uoff=LANE_M + r.uniform(0, LANE_W - 2 * LANE_M - w), voff=r.uniform(0.02, WOOD_MV - L - 0.04),
                             mirror=bool(r.integers(2)), tint=np.clip(tint, 0, 1),
                             back_tint=np.clip(np.array([0.80, 0.76, 0.70]) * r.uniform(0.92, 1.05), 0, 1),
                             cup=r.uniform(0.0004, 0.0012), twist=r.uniform(-0.01, 0.01), bow=0.0, proud=0.0, lean=0.0,
                             tilt=r.uniform(-0.003, 0.003), jag_b=np.zeros(3), jag_t=np.zeros(3), damp=None, top_follow=False,
                             kind="grid", poly=None, back_lane=int(r.integers(N_LANES)), back_off=(LANE_M + r.uniform(0, 0.05), r.uniform(0.02, 0.6)),
                             eoff=(r.uniform(0, 0.06), r.uniform(0, 0.15))))
    # the cut pieces
    cat = cat_head(*CAT_C, CAT_W); st = star(*STAR_C, STAR_R, STAR_ROT)
    for p in out:
        for hole in (cat, st):
            if p.u1 < hole[:, 0].min() or p.u0 > hole[:, 0].max() or p.vb < hole[:, 1].min() or p.va > hole[:, 1].max(): continue
            res = rect_minus((p.u0, p.va, p.u1, p.vb), hole)
            if res is not None: p.kind = "poly"; p.poly = res
    return out


def skin_of(p):
    return Skin(p.lane, p.uoff, p.voff, p.mirror, p.u0, p.va, p.u1 - p.u0, tint=p.tint, back_lane=p.back_lane,
                back_off=p.back_off, back_tint=p.back_tint, damp=p.damp, eoff=p.eoff)

def dfm_of(p):
    return Deform(p.u0, p.u1, p.va, p.vb, cup=p.cup, twist=p.twist, bow=p.bow, proud=p.proud, lean=p.lean, tilt=p.tilt)

def piece_ends(p, wall):
    um = (p.u0 + p.u1) / 2
    xs = np.array([p.u0, um, p.u1])
    vb = lambda u, p=p, xs=xs: np.interp(u, xs, p.va + p.jag_b)
    if p.top_follow:
        vt = lambda u, p=p, w=wall: wall_top(w, u) + p.jag_t[0] - 0.0005
    else:
        vt = lambda u, p=p, xs=xs: np.interp(u, xs, p.vb + p.jag_t)
    return vb, vt

def piece_rows(p, vb, vt):
    um = (p.u0 + p.u1) / 2; L = float(vt(um) - vb(um))
    rows = []
    if p.damp is not None and L > 0.32: rows.append(0.20 / L)
    k = int(L / 0.70)
    rows += [i / (k + 1) for i in range(1, k + 1) if all(abs(i / (k + 1) - r) > 0.08 for r in rows)]
    return rows

def split_outline(p, vb, vt):
    """Outline of a board with a V crack from one end (CCW), densified along the long sides."""
    frac, h, wd, end = p.split
    u0, u1 = p.u0, p.u1; uc = u0 + frac * (u1 - u0); w = u1 - u0
    ys = lambda u: float(vb(u)); yt = lambda u: float(vt(u))
    L = yt((u0 + u1) / 2) - ys((u0 + u1) / 2)
    rows = sorted(set([0.2 / L] + [i / 4 for i in (1, 2, 3)]))
    left = [(u0, ys(u0) + t * (yt(u0) - ys(u0))) for t in rows][::-1]
    right = [(u1, ys(u1) + t * (yt(u1) - ys(u1))) for t in rows]
    if end == "b":
        bottom = [(u0, ys(u0)), (uc - wd / 2, ys(uc)), (uc + 0.0004, ys(uc) + h * 0.55), (uc, ys(uc) + h), (uc + 0.0012, ys(uc) + h * 0.5),
                  (uc + wd / 2, ys(uc)), (u1, ys(u1))]
        top = [(u1, yt(u1)), (u0, yt(u0))]
        O = bottom + right + top + left
        K = ["E", "C", "C", "C", "C", "E"] + ["L"] * (len(right) + 1) + ["E"] + ["L"] * (len(left) + 1)
    else:
        bottom = [(u0, ys(u0)), (u1, ys(u1))]
        top = [(u1, yt(u1)), (uc + wd / 2, yt(uc)), (uc + 0.001, yt(uc) - h * 0.5), (uc, yt(uc) - h), (uc - 0.0006, yt(uc) - h * 0.6),
               (uc - wd / 2, yt(uc)), (u0, yt(u0))]
        O = bottom + right + top + left
        K = ["E"] + ["L"] * (len(right) + 1) + ["E", "C", "C", "C", "C", "E"] + ["L"] * (len(left) + 1)
    O = np.array(O); assert len(O) == len(K), (len(O), len(K))
    if area2(O) < 0: raise ValueError("split outline not CCW")
    return O, K


def build_piece(mb, F, p, wall, q=0):
    vb, vt = piece_ends(p, wall)
    sk = skin_of(p); dfm = dfm_of(p)
    if q == 0:
        if p.kind == "grid":
            board_grid(mb, F, p.u0, p.u1, vb, vt, sk, dfm=dfm, rows=piece_rows(p, vb, vt))
        elif p.kind == "split":
            O, K = split_outline(p, vb, vt); board_poly(mb, F, O, K, sk, dfm=dfm)
        else:
            O, K = p.poly; board_poly(mb, F, O, K, sk, dfm=dfm)
    else:   # LOD1: one face strip per piece, the lane's gap band at its edges (boards merged into a panel)
        if p.kind == "poly":
            O, K = p.poly; board_poly(mb, F, O, K, sk, c=0.0, c_cut=0.0, dfm=None, back=False); return
        um = (p.u0 + p.u1) / 2
        u0, u1 = p.u0 - 0.0025, p.u1 + 0.0025
        rows = [0.0] + ([0.2 / max(float(vt(um) - vb(um)), 0.3)] if p.damp is not None else []) + [1.0]
        UU = np.array([[u0, u1]] * len(rows)); VV = np.array([[float(vb(u0)) + t * (float(vt(u0)) - float(vb(u0))),
                                                               float(vb(u1)) + t * (float(vt(u1)) - float(vb(u1)))] for t in rows])
        P = F.P(UU, VV, np.full(UU.shape, TB)).reshape(-1, 3); N = np.tile(F.W, (len(P), 1))
        lane_u0 = p.lane * LANE_W
        uu = (lane_u0 + np.where(UU - u0 < (u1 - u0) / 2, 0.0, LANE_W) if not p.mirror else lane_u0 + np.where(UU - u0 < (u1 - u0) / 2, LANE_W, 0.0))
        UV = np.c_[uu.ravel() / WOOD_MU, (p.voff + VV.ravel() - p.va) / WOOD_MV]
        mb.quads(P, N, UV, sk.col(P, None), len(rows), 2)


# =================================================================== framing and timbers
INT_TINT = np.array([0.80, 0.76, 0.70])   # with M_Outhouse_WoodIn (base colour factor ~0.2)
WOOD_IN = "M_Outhouse_WoodIn"

def fskin(r, w, L, tint=None, ext=False):
    lane = int(r.integers(N_LANES))
    t = (np.asarray(tint, float) if tint is not None else INT_TINT * r.uniform(0.9, 1.08) * r.uniform(0.96, 1.04, 3))
    return Skin(lane, LANE_M + r.uniform(0, max(LANE_W - 2 * LANE_M - w, 0.0)), r.uniform(0.02, max(WOOD_MV - L - 0.04, 0.03)),
                bool(r.integers(2)), 0.0, 0.0, w, tint=np.clip(t, 0, 1),
                back_tint=np.clip(t * (0.92 if not ext else 0.68), 0, 1), eoff=(r.uniform(0, 0.06), r.uniform(0, 0.3)))

_STICK_VOL = []      # when a list is pushed here, stick() adds its volumes (destruction masses)

def stick(mb, r, lo, hi, grain, show, tint=None, ext=False, c=0.0025, rows=None):
    """Axis-aligned sawn timber between corners lo, hi; grain axis 0/1/2; show = axis of the show face (w)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if _STICK_VOL: _STICK_VOL[-1].append(float(np.prod(np.abs(hi - lo))))
    cen = (lo + hi) / 2; ext_ = hi - lo
    p0 = cen.copy(); p0[grain] = lo[grain]; p1 = cen.copy(); p1[grain] = hi[grain]
    up = np.zeros(3); up[show] = 1.0
    V = nrm(p1 - p0); U = np.cross(V, up)
    w = abs(float(np.dot(U, ext_))); h = ext_[show]
    timber(mb, p0, p1, up, w, h, fskin(r, w, ext_[grain], tint, ext), c=c, rows=rows)

def framing(wall, mb, r):
    """2x4 frame of one wall (inside the sheathing)."""
    d, t = ST_D, ST_W
    y0, y1 = Y_FLOOR, Y_FLOOR + t
    if wall == "Front":
        zi, zo = Z_IN - d, Z_IN
        stick(mb, r, (-X_IN, y0, zi), (X_IN, y1, zo), 0, 1)                                     # bottom plate (also the inside sill)
        stick(mb, r, (-X_IN, Y_TOP_F - t, zi), (X_IN, Y_TOP_F, zo), 0, 1)                       # top plate
        for xa in (-X_IN, OPEN_X0 - t, OPEN_X1, X_IN - t):
            stick(mb, r, (xa, y1, zi), (xa + t, Y_TOP_F - t, zo), 1, 2)
        for g in GIRTS + (1.800,):
            for xa, xb in ((-X_IN + t, OPEN_X0 - t), (OPEN_X1 + t, X_IN - t)):
                stick(mb, r, (xa, g - d / 2, Z_IN - t), (xb, g + d / 2, Z_IN), 0, 2)
        stick(mb, r, (OPEN_X0 - 0.002, y1, Z_IN - 0.05), (OPEN_X1 + 0.002, y1 + 0.05, Z_IN), 0, 1)   # raised inside sill
    elif wall == "Back":
        zi, zo = -Z_IN, -Z_IN + d
        stick(mb, r, (-X_IN, y0, zi), (X_IN, y1, zo), 0, 1)
        stick(mb, r, (-X_IN, Y_TOP_B - t, zi), (X_IN, Y_TOP_B, zo), 0, 1)
        studs = (-X_IN, -0.25 - t / 2, 0.25 - t / 2, X_IN - t)
        for xa in studs: stick(mb, r, (xa, y1, zi), (xa + t, Y_TOP_B - t, zo), 1, 2)
        for g in GIRTS:
            for xa, xb in zip(studs[:-1], studs[1:]):
                stick(mb, r, (xa + t, g - d / 2, -Z_IN), (xb, g + d / 2, -Z_IN + t), 0, 2)
        for ya, yb in ((VENT_V[0] - t, VENT_V[0]), (VENT_V[1], VENT_V[1] + t)):                   # vent sill / head blocking
            stick(mb, r, (-0.25 + t / 2, ya, -Z_IN), (0.25 - t / 2, yb, -Z_IN + d), 0, 1)
    else:
        sg = -1 if wall == "Left" else 1
        xo = sg * X_IN; xi = xo - sg * d
        xa, xb = min(xo, xi), max(xo, xi)
        zf, zb = Z_IN - d, -Z_IN + d
        stick(mb, r, (xa, y0, zb), (xb, y1, zf), 2, 1)
        # sloped top plate under the rafter
        p0 = np.array([(xa + xb) / 2, 0, zf]); p1 = np.array([(xa + xb) / 2, 0, zb])
        p0[1] = float(y_s(zf) - PUR_H - RAF_H) - t / 2; p1[1] = float(y_s(zb) - PUR_H - RAF_H) - t / 2
        V = nrm(p1 - p0); up = nrm(np.cross(V, (1, 0, 0)) * (1 if np.cross(V, (1, 0, 0))[1] > 0 else -1))
        timber(mb, p0, p1, up, d, t, fskin(r, d, 1.0))
        zs = (zf - t, -t / 2, zb)
        for z in zs:
            ytop = float(min(y_s(z), y_s(z + t)) - PUR_H - RAF_H - t)
            stick(mb, r, (xa, y1, z), (xb, ytop, z + t), 1, 0)
        for g in GIRTS:
            for za, zb_ in ((zb + t, -t / 2), (t / 2, zf - t)):
                gx = (xo - sg * t, xo)
                stick(mb, r, (min(gx), g - d / 2, za), (max(gx), g + d / 2, zb_), 2, 0)


def wall_lod0(wall):
    """Boards + frame of one wall, LOD0 (wood MB)."""
    L = layout(); F = WALLF[wall]
    mb = MB("M_Outhouse_Wood", inner=WOOD_IN)
    for p in L["pieces"]:
        if p.wall == wall: build_piece(mb, F, p, wall, 0)
    r = np.random.default_rng({"Front": 31, "Back": 32, "Left": 33, "Right": 34}[wall])
    if wall == "Front":
        # header board over the door and the kick board under it (horizontal boards on the face)
        for (ya, yb, xa, xb), seed in (((Y_HDR[0], Y_HDR[1], -HW, HW), 41), ((0.093, DOOR_Y0 - 0.008, OPEN_X0, OPEN_X1), 42)):
            rr = np.random.default_rng(seed)
            Fh = Frame((xa, yb, Z_IN), (0, -1, 0), (1, 0, 0), (0, 0, 1))
            sk = Skin(int(rr.integers(N_LANES)), LANE_M + rr.uniform(0, 0.02), rr.uniform(0.05, 1.3), False, 0.0, 0.0, yb - ya,
                      tint=np.array(TINTS[int(rr.integers(len(TINTS)))]) * 0.97, eoff=(0.02, 0.4))
            if ya < 0.2: sk.damp = None
            board_grid(mb, Fh, 0.0, yb - ya, 0.0, xb - xa, sk,
                       dfm=Deform(0, yb - ya, 0, xb - xa, cup=0.001, twist=0.01, bow=0.002), rows=[0.5])
    framing(wall, mb.inner, r)
    return mb


# =================================================================== metal atlas regions (UV 0..1)
MET_ROOF = ((0.0, 0.0, 0.5, 0.75), (0.5, 0.0, 1.0, 0.75))   # left / right sheet: u0, v0, u1, v1
MET_IRON = (0.0, 0.75, 0.25, 1.0)
MET_LEATHER = (0.25, 0.75, 0.5, 1.0)
MET_ZINC = (0.5, 0.75, 0.75, 1.0)
MET_NAIL = (0.75, 0.75, 1.0, 1.0)

def reg_uv(reg, s, t):
    """(s, t) in 0..1 inside an atlas region."""
    u0, v0, u1, v1 = reg
    return np.c_[u0 + (u1 - u0) * np.ravel(np.clip(s, 0, 1)), v0 + (v1 - v0) * np.ravel(np.clip(t, 0, 1))]

def box_mesh(lo, hi, mat="M_Outhouse_Metal", reg=MET_IRON, scale=0.1, M=None):
    """Plain box with each face mapped into an atlas region (metric, `scale` m per region)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = rbox(*(hi - lo), 0.0, 0, mat, center=True).xf(T(*((lo + hi) / 2)))
    m.UV = reg_uv(reg, (m.UV[:, 0] / scale) % 1.0, (m.UV[:, 1] / scale) % 1.0)
    if M is not None: m = m.xf(M)
    return m

def nail_head(c, n, r=0.0042, h=0.0022, seg=5, reg=MET_NAIL, rot=0.0):
    """Hammered cut-nail / wire-nail head: low faceted dome on the surface point c with normal n."""
    c, n = np.asarray(c, float), nrm(n)
    a = nrm(np.cross(n, (0.0, 1.0, 0.0) if abs(n[1]) < 0.9 else (1.0, 0.0, 0.0))); b = np.cross(n, a)
    ring = [c + (a * math.cos(rot + 2 * math.pi * k / seg) + b * math.sin(rot + 2 * math.pi * k / seg)) * r - n * 0.0005 for k in range(seg)]
    top = c + n * h
    P = np.array(ring + [top]); N = np.array([nrm(p - c + n * 0.004) for p in ring] + [n])
    I = [(k, (k + 1) % seg, seg) for k in range(seg)]
    UV = reg_uv(reg, np.r_[0.5 + 0.4 * np.cos(np.arange(seg) * 2 * math.pi / seg), 0.5], np.r_[0.5 + 0.4 * np.sin(np.arange(seg) * 2 * math.pi / seg), 0.5])
    return fix_winding(Mesh(P, N, UV, I, "M_Outhouse_Metal"))


# =================================================================== door
def door_frames():
    Fo = WALLF["Front"]
    Fi = Frame((0, 0, Z_IN), (-1, 0, 0), (0, 1, 0), (0, 0, -1))
    return Fo, Fi

def brace_geom():
    """Diagonal brace on the inside: centre line from the hinge-side bottom to the latch-side top (x, y)."""
    a = np.array([-0.240, LEDGES[0][1]]); b = np.array([0.268, LEDGES[1][0]]); w = 0.088
    return a, b, w

def door_lod0():
    """Door node meshes: boards, ledges + brace, hinges (door halves), pull handle, hook."""
    Fo, Fi = door_frames(); D_ = layout()["door"]
    mb = MB("M_Outhouse_Wood", inner=WOOD_IN); ms = []
    for p in D_: build_piece(mb, Fo, p, "Door", 0)
    r = np.random.default_rng(5)
    for (ya, yb) in LEDGES:      # ledges: horizontal boards on the inside face (frame Fi: u = -x)
        Fl = Frame((0.300, yb, Z_IN - 0.0), (0, -1, 0), (-1, 0, 0), (0, 0, -1))
        sk = fskin(r, yb - ya, 0.6, tint=INT_TINT * 1.02)
        board_grid(mb.inner, Fl, 0.0, yb - ya, 0.0, 0.59, sk, dfm=Deform(0, yb - ya, 0, 0.59, cup=0.001, bow=0.001), rows=[0.5])
    a, b, w = brace_geom()
    d = nrm(b - a); L = np.linalg.norm(b - a)
    # brace in its own frame (grain along its length): V = along, U = V x W (W = -Z)
    V3 = np.array([d[0], d[1], 0.0]); W3 = np.array([0, 0, -1.0]); U3 = np.cross(V3, W3)
    Fb = Frame((a[0], a[1], Z_IN), U3, V3, W3)
    # outline: the two long edges offset +-w/2, ends cut level with the ledges
    def lv(p): q = np.asarray(p, float) - a; return np.array([np.dot(q, U3[:2]), np.dot(q, V3[:2])])
    def hit(off, y):     # point on the offset line (in xy) at height y
        n2 = U3[:2]; p0 = a + n2 * off; t = (y - p0[1]) / d[1]; return p0 + d * t
    O = np.array([lv(hit(-w / 2, a[1])), lv(hit(w / 2, a[1])), lv(hit(w / 2, b[1])), lv(hit(-w / 2, b[1]))])
    O = ccw(O)
    sk = fskin(r, w, L, tint=INT_TINT * 1.05)
    sk.u0 = O[:, 0].min(); sk.v0 = O[:, 1].min(); sk.w = w
    K = []
    for i in range(4):
        e = O[(i + 1) % 4] - O[i]; K.append("L" if abs(e[1]) > abs(e[0]) else "E")
    board_poly(mb.inner, Fb, O, K, sk)
    ms.append(mb)
    # pull handle: whittled bar on two stand-off blocks (on board 5)
    hx = 0.252; zf = HD
    hb = MB("M_Outhouse_Wood")
    rr = np.random.default_rng(8)
    for yb in (1.015, 1.195):
        stick(hb, rr, (hx - 0.016, yb - 0.017, zf), (hx + 0.016, yb + 0.017, zf + 0.026), 2, 2, tint=(0.60, 0.53, 0.45), ext=True, c=0.004)
    bar = rbox(0.030, 0.250, 0.026, 0.009, 1, "M_Outhouse_Wood", div=(0, 2, 0), center=True)
    bar.P[:, 0] *= 1 + 0.12 * np.cos(bar.P[:, 1] / 0.125 * math.pi / 2) ** 2   # fatter in the middle, carved ends
    bar = bar.xf(chain(T(hx, 1.105, zf + 0.026 + 0.013), Rz(D(1.5))))
    sk = fskin(rr, 0.03, 0.25, tint=(0.56, 0.47, 0.38), ext=True)          # hand-polished, grimy
    bar.UV = sk.face(bar.P[:, 0] - hx + 0.015, bar.P[:, 1] - 0.98); bar.COL = np.tile(sk.tint, (len(bar.P), 1))
    # hinges (door halves): leather strap + iron batten + nails
    hw = MB("M_Outhouse_Metal")
    out = [bar, hb]
    for (ya, yb) in ((0.300, 0.452), (1.662, 1.814)):
        out += hinge_half(ya, yb, door=True)
    # hook (inside, near the latch edge), hanging down unlatched
    hk = hook_and_eye(hook=True)
    return [mb, hb, bar] + out[2:] + hk

def hinge_half(ya, yb, door=True):
    """Leather strap hinge: the strap bridges the gap at x = HINGE[0]; door half (x > hinge) or jamb half."""
    hx, hz = HINGE
    x0, x1 = (hx, hx + 0.078) if door else (hx - 0.062, hx)
    zf = HD
    out = []
    # leather strap, 5 mm, slightly bulged, rounded outer end
    m = rbox(x1 - x0, yb - ya, 0.0045, 0.0, 0, "M_Outhouse_Metal", div=(1, 2, 0), center=True)
    m = m.xf(T((x0 + x1) / 2, (ya + yb) / 2, zf + 0.00225 + 0.0004))
    s = (m.P[:, 0] - x0) / (x1 - x0); t = (m.P[:, 1] - ya) / (yb - ya)
    m.P[:, 2] += 0.0012 * np.sin(np.pi * t) * (1 - np.abs(s - 0.5))
    m.UV = reg_uv(MET_LEATHER, s * 0.5 + (0.5 if door else 0.0), t)
    out.append(m)
    # iron batten over the strap's outer end, three nails through it
    bx = (x1 - 0.018, x1 - 0.002) if door else (x0 + 0.002, x0 + 0.018)
    bt = box_mesh((bx[0], ya + 0.004, zf + 0.0049), (bx[1], yb - 0.004, zf + 0.0074), reg=MET_IRON, scale=0.16)
    out.append(bt)
    for k in range(4):
        y = ya + 0.016 + k * (yb - ya - 0.032) / 3
        out.append(nail_head(((bx[0] + bx[1]) / 2, y, zf + 0.0074), (0, 0, 1), r=0.0055, h=0.003, rot=k * 0.7))
    if door:   # second row of nails through the leather only, nearer the gap
        for k in range(3):
            y = ya + 0.028 + k * (yb - ya - 0.056) / 2
            out.append(nail_head((hx + 0.022, y, zf + 0.0050), (0, 0, 1), r=0.0050, h=0.003, rot=k))
    else:
        for k in range(3):
            y = ya + 0.028 + k * (yb - ya - 0.056) / 2
            out.append(nail_head((hx - 0.020, y, zf + 0.0050), (0, 0, 1), r=0.0050, h=0.003, rot=k + 2))
    return out

def hook_and_eye(hook=True):
    """Bent-wire gate hook on the door (inside face, free edge) / the eye on the jamb stud."""
    out = []
    y = 1.128
    if hook:
        # staple eye on the door ledge-free zone, the hook hanging down from it
        piv = np.array([0.282, y, Z_IN - 0.006])
        eye = tube([piv + (0, -0.006, 0.006), piv + (0, -0.006, 0.0), piv + (0, 0.0, -0.003), piv + (0, 0.006, 0.0), piv + (0, 0.006, 0.006)],
                   0.0016, 5, "M_Outhouse_Metal", caps=(False, False))
        pts = [piv + (0, 0.0, -0.003), piv + (0.0, -0.030, -0.006), piv + (0.0, -0.062, -0.006), piv + (0.0, -0.070, -0.012),
               piv + (0.0, -0.064, -0.018)]
        from assets import chaikin
        hk = tube(chaikin(np.array(pts), 1), 0.0021, 4, "M_Outhouse_Metal")
        for m in (eye, hk): m.UV = reg_uv(MET_IRON, (m.UV[:, 0] * 8) % 1, (m.UV[:, 1] * 4) % 1)
        out += [eye, hk]
    else:
        c = np.array([OPEN_X1, y, Z_IN - 0.030])
        ring = [c + (-0.006 - 0.006 * math.cos(2 * math.pi * k / 10), 0.006 * math.sin(2 * math.pi * k / 10), 0) for k in range(11)]
        shank = [c + (0.004, 0, 0), c + (-0.001, 0, 0)]
        eye = tube(ring, 0.0016, 5, "M_Outhouse_Metal", caps=(False, False))
        sh = tube(shank + [c + (-0.0005, 0, 0)], 0.0020, 5, "M_Outhouse_Metal")
        for m in (eye, sh): m.UV = reg_uv(MET_IRON, (m.UV[:, 0] * 8) % 1, (m.UV[:, 1] * 4) % 1)
        out += [eye, sh]
    return out

def turn_button():
    """Wooden turn button on the right jamb board (node TurnButton, pivot = its nail), turned up (unlatched)."""
    cx, cy = OPEN_X1 + 0.030, 1.120
    rr = np.random.default_rng(9)
    m = rbox(0.030, 0.105, 0.018, 0.004, 1, "M_Outhouse_Wood", center=True)
    m = m.xf(chain(T(cx, cy, HD + 0.009 + 0.0005), Rz(D(-12))))
    sk = fskin(rr, 0.030, 0.11, tint=(0.58, 0.51, 0.43), ext=True)
    m.UV = sk.face(m.P[:, 0] - cx + 0.015, m.P[:, 1] - cy + 0.055); m.COL = np.tile(sk.tint, (len(m.P), 1))
    n = nail_head((cx, cy, HD + 0.0185), (0, 0, 1), r=0.0055, h=0.0028, seg=6)
    return [m, n], (cx, cy, HD)


# =================================================================== roof
SHEETS = [(SH_X0, 0), (SH_X0 + SH_W - SH_LAP, 1)]       # (left edge x, region index); the right sheet laps over the left
CREST0 = SH_X0 + CORR_P / 2                               # a crest every CORR_P from here (sheet edges turned down)

def corr(x): return CORR_A * (0.5 + 0.5 * np.cos(2 * np.pi * (np.asarray(x, float) - CREST0) / CORR_P))
def dcorr(x): return -CORR_A * 0.5 * np.sin(2 * np.pi * (np.asarray(x, float) - CREST0) / CORR_P) * 2 * np.pi / CORR_P

def sheet_lift(x, z, k):
    """Damage: the front corner of the right sheet curls up, the front edges are a little wavy."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    d = 0.0016 * np.sin(x * 23.0 + k * 2.1) * sstep(SH_F - 0.12, SH_F, z)
    if k == 0: d = d + 0.010 * sstep(-0.50, -0.703, x) ** 2 * sstep(SH_B + 0.25, SH_B, z) ** 1.5
    return d + (0.0015 if k == 1 else 0.0)

def sheet(k, x0, spw=8, zrows=None, under=True, spw_under=8):
    """One corrugated sheet (top + underside), corrugations down the slope (along z)."""
    nx = int(round(SH_W / CORR_P * spw)); xs = x0 + np.linspace(0, SH_W, nx + 1)
    zs = np.array(zrows if zrows is not None else [SH_F, SH_F - 0.16, -0.30, SH_B])
    X, Z = np.meshgrid(xs, zs)            # rows = z (front -> back), cols = x
    lift = sheet_lift(X, Z, k)
    Y = y_s(Z) + corr(X) + lift
    # normals from the analytic slope + finite difference of the lift
    eps = 1e-3
    dlx = (sheet_lift(X + eps, Z, k) - sheet_lift(X - eps, Z, k)) / (2 * eps)
    dlz = (sheet_lift(X, Z + eps, k) - sheet_lift(X, Z - eps, k)) / (2 * eps)
    N = nrm(np.dstack([-(dcorr(X) + dlx), np.ones_like(X), -(SLOPE + dlz)]))
    s = (X - x0) / SH_W; t = (SH_F - Z) / (SH_F - SH_B)
    out = []
    top = MB("M_Outhouse_Metal")
    P = np.dstack([X, Y + 0.0008, Z]).reshape(-1, 3)
    top.quads(P, N.reshape(-1, 3), reg_uv(MET_ROOF[k], s, t), None, len(zs), len(xs))
    out.append(top)
    if under:
        nx = int(round(SH_W / CORR_P * spw_under)); xs = x0 + np.linspace(0, SH_W, nx + 1)
        zs = np.array([zs[0], zs[-1]])        # underside: one span front to back (no lift on it)
        X, Z = np.meshgrid(xs, zs); lift = sheet_lift(X, Z, k); Y = y_s(Z) + corr(X) + lift - 0.0015
        dlx = (sheet_lift(X + eps, Z, k) - sheet_lift(X - eps, Z, k)) / (2 * eps)
        dlz = (sheet_lift(X, Z + eps, k) - sheet_lift(X, Z - eps, k)) / (2 * eps)
        N = nrm(np.dstack([-(dcorr(X) + dlx), np.ones_like(X), -(SLOPE + dlz)]))
        s = (X - x0) / SH_W; t = (SH_F - Z) / (SH_F - SH_B)
        bot = MB("M_Outhouse_Metal")
        P = np.dstack([X, Y, Z]).reshape(-1, 3)
        bot.quads(P, -N.reshape(-1, 3), reg_uv(MET_ZINC, s, t), np.full((len(P), 3), 0.45), len(zs), len(xs))
        out.append(bot)
    return out

def roof_frame(mb, r):
    """Rafters on the plates, purlins across them, fascia + barge boards round the sheets."""
    t = ST_W
    for xc in (-X_IN + t / 2, -0.17, 0.17, X_IN - t / 2):
        p0 = np.array([xc, 0, Z_FASC - TB]); p1 = np.array([xc, 0, -0.748])
        for p in (p0, p1): p[1] = float(y_s(p[2]) - PUR_H - RAF_H / 2)
        V = nrm(p1 - p0); up = np.array([0, V[2], -V[1]]) * (-1 if V[2] > 0 else 1)
        up = nrm(np.cross(np.cross(V, (0, 1, 0)), V))
        timber(mb, p0, p1, up, t, RAF_H, fskin(r, t, 1.5, tint=(0.52, 0.49, 0.45)))
    for zc in (Z_FASC - TB - 0.045, 0.0, -0.748 + 0.045):
        yc = float(y_s(zc) - PUR_H / 2)
        p0 = np.array([-0.660, yc, zc]); p1 = np.array([0.660, yc, zc])
        up = nrm(np.array([0, 1.0, SLOPE]))
        timber(mb, p0, p1, up, 0.089, PUR_H, fskin(r, 0.089, 1.4, tint=(0.40, 0.38, 0.35)))
    # fascia (front, back) and barge boards (sides): weathered exterior boards, 22 x 140
    fh = 0.090
    rr = np.random.default_rng(55)
    def ext_skin(w, L, seed):
        q = np.random.default_rng(seed)
        return Skin(int(q.integers(N_LANES)), LANE_M + q.uniform(0, 0.03), q.uniform(0.05, 0.5), bool(q.integers(2)), 0.0, 0.0, w,
                    tint=np.array(TINTS[int(q.integers(len(TINTS)))]) * q.uniform(0.85, 0.95) * np.array([0.80, 0.64, 0.50]), back_tint=(0.45, 0.42, 0.38), eoff=(0.03, 0.5))
    # front fascia: frame U = -Y (u down), V = +X, W = +Z
    yt = float(y_s(Z_FASC)) + 0.004
    F = Frame((-0.682, yt, Z_FASC - TB), (0, -1, 0), (1, 0, 0), (0, 0, 1))
    board_grid(mb, F, 0.0, fh, 0.0, 1.364, ext_skin(fh, 1.364, 61), dfm=Deform(0, fh, 0, 1.364, cup=0.0015, bow=0.003, twist=0.01), rows=[0.33, 0.66])
    yt = float(y_s(-0.770)) + 0.004
    F = Frame((0.682, yt, -0.770 + TB), (0, -1, 0), (-1, 0, 0), (0, 0, -1))
    board_grid(mb, F, 0.0, fh, 0.0, 1.364, ext_skin(fh, 1.364, 62), dfm=Deform(0, fh, 0, 1.364, cup=0.001, bow=-0.002), rows=[0.5])
    # barge boards: along the slope
    for sg, seed in ((-1, 63), (1, 64)):
        xo = sg * 0.682
        za, zb = Z_FASC, -0.770
        pa = np.array([xo - sg * TB, float(y_s(za)) + 0.004, za]); pb = np.array([xo - sg * TB, float(y_s(zb)) + 0.004, zb])
        V = nrm(pb - pa) if sg > 0 else nrm(pa - pb)
        Wv = np.array([sg, 0.0, 0.0]); U = np.cross(V, Wv)
        O = pa if sg > 0 else pb
        F = Frame(O, U, V, Wv)
        L = np.linalg.norm(pb - pa)
        if U[1] > 0:   # u must run downward from the top edge
            F = Frame(O, -U, -V, Wv); L_ = L
            board_grid(mb, F, 0.0, fh, -L_, 0.0, ext_skin(fh, L_, seed), dfm=Deform(0, fh, -L_, 0, cup=0.001, bow=0.002), rows=[0.5])
        else:
            board_grid(mb, F, 0.0, fh, 0.0, L, ext_skin(fh, L, seed), dfm=Deform(0, fh, 0, L, cup=0.001, bow=0.002), rows=[0.5])

def roof_nails():
    """Lead-less domed washers + nail heads at the crests over the purlins."""
    out = []
    for zc in (Z_FASC - TB - 0.045, 0.0, -0.748 + 0.045):
        for k, (x0, reg) in enumerate(SHEETS):
            for j in range(1, 10, 2):
                x = CREST0 + CORR_P * (j + (13 if k else 0)) if False else None
            xs = [CREST0 + CORR_P * i for i in range(-1, 20)]
            xs = [x for x in xs if x0 + 0.02 < x < x0 + SH_W - 0.02]
            pick = xs[::2] if k == 0 else xs[1::2]
            for i, x in enumerate(pick):
                if (zc == 0.0 and i % 2) or (zc != 0.0 and i % 3 == 2): continue
                y = float(y_s(zc) + corr(x) + sheet_lift(x, zc, k)) + 0.0008
                n = nrm(np.array([0.0, 1.0, -SLOPE]))
                c = np.array([x, y, zc])
                out.append(washer(c, n, i + k * 7))
    return out

def washer(c, n, seed):
    """Domed iron washer (r 11 mm) with a nail head, as one small faceted mesh."""
    a = nrm(np.cross(n, (1.0, 0.0, 0.0))); b = np.cross(n, a)
    seg = 6; rot = seed * 0.9
    P, N, UV, I = [], [], [], []
    rings = [(0.0115, 0.0002), (0.0075, 0.0028), (0.0042, 0.0046), (0.0, 0.0054)]
    for j, (rr, hh) in enumerate(rings):
        for k in range(seg if rr > 0 else 1):
            ang = rot + 2 * math.pi * k / seg
            d = a * math.cos(ang) + b * math.sin(ang)
            P.append(c + d * rr + n * hh); N.append(nrm(n * 1.2 + d * (0.9 if j < 2 else 0.3)))
            UV.append((0.5 + 0.45 * rr / 0.0115 * math.cos(ang), 0.5 + 0.45 * rr / 0.0115 * math.sin(ang)))
    for j in range(len(rings) - 2):
        for k in range(seg):
            a0, a1 = j * seg + k, j * seg + (k + 1) % seg; b0, b1 = a0 + seg, a1 + seg
            I += [(a0, a1, b1), (a0, b1, b0)]
    cidx = len(P) - 1; base = (len(rings) - 2) * seg
    I += [(base + k, base + (k + 1) % seg, cidx) for k in range(seg)]
    m = Mesh(np.array(P), np.array(N), reg_uv(MET_NAIL, np.array(UV)[:, 0], np.array(UV)[:, 1]), I, "M_Outhouse_Metal")
    return fix_winding(m)

def roof_lod0():
    r = np.random.default_rng(71)
    wood = MB("M_Outhouse_Wood"); roof_frame(wood, r)
    out = [wood]
    for k, (x0, reg) in enumerate(SHEETS): out += sheet(k, x0)
    out += roof_nails()
    return out


# =================================================================== base: skids, floor, step
SKID_X = (-0.40, 0.40)
def base_lod0():
    r = np.random.default_rng(81)
    mb = MB("M_Outhouse_Wood", inner=WOOD_IN)
    for x in SKID_X:     # 4x5 skids, ends weathered, the front end proud of the wall
        sk = fskin(r, 0.095, 1.30, tint=(0.70, 0.66, 0.60), ext=True)
        sk.damp = (0.0, 0.85, True)
        Fk = Frame((x - 0.0475, 0.0, 0.0), (1, 0, 0), (0, 0, -1), (0, 1, 0))
        board_grid(mb, Fk, 0.0, 0.095, -0.650, 0.640, sk, t=Y_SKID, c=0.006, dfm=Deform(0, 0.095, -0.65, 0.64, bow=-0.003), rows=[0.08, 0.5, 0.92])
    # floor boards across the skids (x), 7 boards front to back
    zs = np.linspace(-Z_IN, Z_IN, 8)
    for i in range(7):
        za, zb = zs[i] + 0.0015, zs[i + 1] - 0.0015
        sk = fskin(r, zb - za, 1.06, tint=INT_TINT * r.uniform(0.95, 1.1) * np.array([1.0, 0.98, 0.95]))
        Ff = Frame((0.0, Y_SKID, zb), (0, 0, -1), (1, 0, 0), (0, 1, 0))
        board_grid(mb.inner, Ff, 0.0, zb - za, -X_IN, X_IN, sk, t=Y_FLOOR - Y_SKID, c=0.002,
                   dfm=Deform(0, zb - za, -X_IN, X_IN, cup=0.0012, twist=r.uniform(-0.01, 0.01)), rows=[0.5])
    return mb

def step_lod0():
    """Loose step board on two offcut blocks in front of the door (node Step)."""
    r = np.random.default_rng(91)
    mb = MB("M_Outhouse_Wood")
    for x in (-0.36, 0.36):
        stick(mb, r, (x - 0.045, 0.0, 0.66), (x + 0.045, 0.046, 0.86), 2, 1, tint=(0.62, 0.58, 0.52), ext=True, c=0.004)
    sk = fskin(r, 0.27, 1.0, tint=(0.92, 0.90, 0.86), ext=True)
    sk.damp = (0.046, 0.35, True)
    Fs = Frame((0.0, 0.046, 0.895), (0, 0, -1), (1, 0, 0), (0, 1, 0))
    board_grid(mb, Fs, 0.0, 0.270, -0.495, 0.505, sk, t=0.044, c=0.005,
               dfm=Deform(0, 0.27, -0.495, 0.505, cup=0.0025, twist=0.012, bow=-0.002), rows=[0.25, 0.5, 0.75])
    return mb


# =================================================================== seat
def seat_lod0():
    """Bench seat box across the back: front boards, two top boards cut by the oval hole, frame, void below."""
    r = np.random.default_rng(101)
    mb = MB(WOOD_IN)
    t = ST_W
    xi = X_IN - ST_D        # inside face of the side studs
    # frame: cleats on the side walls under the seat, a front rail
    for sg in (-1, 1):
        xa = sg * xi
        stick(mb, r, (min(xa, xa - sg * t), Y_SEAT - TB - ST_D, SEAT_Z0 + 0.09), (max(xa, xa - sg * t), Y_SEAT - TB, SEAT_Z1 - 0.03), 2, 0)
    stick(mb, r, (-xi, Y_SEAT - TB - ST_D, SEAT_Z1 - 0.030 - t), (xi, Y_SEAT - TB, SEAT_Z1 - 0.030), 0, 2)
    stick(mb, r, (-xi, Y_SEAT - TB - ST_D, -Z_IN), (xi, Y_SEAT - TB, -Z_IN + t), 0, 2)           # ledger on the back wall
    # front boards (vertical), face at z = SEAT_Z1 - 0.008
    zf = SEAT_Z1 - 0.008
    Fs = Frame((0, 0, zf - TB), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    xs = [-xi, -0.215, 0.012, 0.226, xi]
    for i in range(4):
        u0, u1 = xs[i] + (0.001 if i else 0), xs[i + 1] - (0.001 if i < 3 else 0)
        sk = fskin(r, u1 - u0, 0.42, tint=INT_TINT * r.uniform(1.1, 1.2))
        sk.u0 = u0; sk.v0 = Y_FLOOR; sk.damp = (Y_FLOOR, 0.35, False)
        board_grid(mb, Fs, u0, u1, Y_FLOOR + 0.002, Y_SEAT - TB - 0.001, sk,
                   dfm=Deform(u0, u1, 0, 0.4, cup=0.0015, twist=r.uniform(-0.02, 0.02)), rows=[0.5])
    # top boards (along x), the hole crossing their joint
    hole = ellipse(HOLE_C[1], HOLE_C[0], HOLE_R[1], HOLE_R[0], 30)     # in (u = z, v = x)... rebuilt below in board coords
    for (za, zb), seed in (((SEAT_Z0, SEAT_JOINT - 0.001), 1), ((SEAT_JOINT + 0.001, SEAT_Z1), 2)):
        rr = np.random.default_rng(110 + seed)
        # frame: U = -Z (u = -z), V = +X, W = +Y  -> (-Z) x X = -Y ... use U = +Z, V = +X, W = -Y? no: U = -Z, V = X gives W = -(Z x X) = -Y.
        Ft = Frame((0, Y_SEAT - TB, 0), (0, 0, 1), (-1, 0, 0), (0, 1, 0))     # u = z, v = -x, w up
        H = ellipse(HOLE_C[1], -HOLE_C[0], HOLE_R[1], HOLE_R[0], 30)
        sk = fskin(rr, zb - za, 1.0, tint=np.array([1.0, 0.96, 0.90]) * rr.uniform(0.95, 1.0))
        sk.u0 = za; sk.v0 = -xi
        res = rect_minus((za, -xi, zb, xi), H)
        O, K = res
        # the seat is worn smooth: polished face (handled in the texture via the paler lane), sanded hole edge
        board_poly(mb, Ft, O, K, sk, c=0.003, c_cut=0.004)
    # void under the hole (the pit): black, faces inward
    vm = MB("M_Outhouse_Void")
    x0, x1 = -0.135, 0.135; z0, z1 = HOLE_C[1] - 0.14, HOLE_C[1] + 0.14; y0, y1 = 0.02, Y_SEAT - TB - 0.002
    for (P, n) in (([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, 1, 0)),
                   ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, 1)),
                   ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, -1)),
                   ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (1, 0, 0)),
                   ([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (-1, 0, 0))):
        vm.add(P, np.tile(n, (4, 1)), np.full((4, 2), 0.5), None, [(0, 1, 2), (0, 2, 3)])
    return [mb, vm]

def lid_lod0():
    """Hinged lid: two boards with two cleats underneath (they drop into the hole), a knob, leather hinges."""
    r = np.random.default_rng(121)
    mb = MB(WOOD_IN)
    Ft = Frame((0, Y_SEAT, 0), (1, 0, 0), (0, 0, -1), (0, 1, 0))     # u = x, v = -z, w = up
    xs = (-LID_W / 2, -0.001, 0.001, LID_W / 2)
    for i in range(2):
        u0, u1 = xs[2 * i], xs[2 * i + 1]
        sk = fskin(r, u1 - u0, 0.33, tint=np.array([1.0, 0.96, 0.90]) * r.uniform(0.92, 1.0)); sk.u0 = u0; sk.v0 = -LID_Z1
        board_grid(mb, Ft, u0, u1, -LID_Z1, -LID_Z0, sk, t=LID_T, dfm=Deform(u0, u1, -LID_Z1, -LID_Z0, cup=0.0015), rows=[0.5])
    for zc in (HOLE_C[1] - 0.085, HOLE_C[1] + 0.075):
        stick(mb, r, (-0.075, Y_SEAT - 0.020, zc - 0.012), (0.075, Y_SEAT - 0.0005, zc + 0.012), 0, 1, c=0.002)
    stick(mb, r, (-0.03, Y_SEAT + LID_T, LID_Z1 - 0.040), (0.03, Y_SEAT + LID_T + 0.018, LID_Z1 - 0.018), 0, 1, c=0.003)   # knob
    out = [mb]
    for xc in (-0.12, 0.12):        # small leather hinges at the back (lid halves)
        m = rbox(0.050, 0.004, 0.040, 0.0, 0, "M_Outhouse_Metal", center=True).xf(T(xc, Y_SEAT + LID_T + 0.002, LID_Z0 + 0.024))
        m.UV = reg_uv(MET_LEATHER, (m.P[:, 0] - xc) / 0.05 + 0.5, (m.P[:, 2] - LID_Z0) / 0.06)
        out.append(m)
        for dx in (-0.015, 0.015):
            out.append(nail_head((xc + dx, Y_SEAT + LID_T + 0.004, LID_Z0 + 0.030), (0, 1, 0), r=0.0032))
    return out

def lid_hinge_fixed():
    out = []
    for xc in (-0.12, 0.12):
        m = rbox(0.050, 0.004, 0.034, 0.0, 0, "M_Outhouse_Metal", center=True).xf(T(xc, Y_SEAT + 0.002, LID_Z0 - 0.017))
        m.UV = reg_uv(MET_LEATHER, (m.P[:, 0] - xc) / 0.05 + 0.5, (m.P[:, 2] - LID_Z0 + 0.04) / 0.06)
        out.append(m)
        for dx in (-0.015, 0.015):
            out.append(nail_head((xc + dx, Y_SEAT + 0.004, LID_Z0 - 0.020), (0, 1, 0), r=0.0032))
    return out


# =================================================================== decal atlas regions
DEC_WEB = (0.0, 0.0, 0.5, 0.5)
DEC_RUST = [(0.5 + 0.125 * i, 0.0, 0.625 + 0.125 * i, 0.25) for i in range(4)]
DEC_MOSS = [(0.5, 0.25, 0.75, 0.5), (0.75, 0.25, 1.0, 0.5)]
DEC_COVER = (0.0, 0.5, 0.40, 1.0)
DEC_PAGES = (0.40, 0.5, 0.5, 1.0)
DEC_PAPER = (0.5, 0.5, 0.625, 1.0)
DEC_SCREEN = (0.625, 0.5, 0.875, 0.75)
DEC_CAT = (0.75, 0.75, 1.0, 1.0)
DEC_BACK = (0.875, 0.5, 1.0, 0.75)        # catalogue back cover / cardboard core


# =================================================================== props
def tp_roll():
    """Toilet paper roll on a nail in the right wall's middle stud (roll axis along x), with a hanging tail."""
    xs = X_IN - ST_D                    # stud face
    ny = 0.805
    nail = tube([(xs + 0.004, ny, 0.0), (xs - 0.072, ny + 0.004, 0.0)], 0.0020, 5, "M_Outhouse_Metal")
    nail.UV = reg_uv(MET_IRON, (nail.UV[:, 0] * 6) % 1, (nail.UV[:, 1] * 3) % 1)
    head = nail_head((xs - 0.072, ny + 0.004, 0.0), (-1, 0, 0), r=0.0034, seg=5)
    ri, ro, L = 0.0215, 0.054, 0.108
    cy = ny - ri + 0.002; x1 = xs - 0.006; x0 = x1 - L
    seg = 14
    mb = MB("M_Outhouse_Props")
    ang = np.linspace(0, 2 * np.pi, seg + 1)
    sq = 1 - 0.06 * np.cos(2 * (ang - 0.4))          # a little squashed
    for r_, sgn, reg in ((ro, 1, DEC_PAPER), (ri, -1, DEC_BACK)):
        P = np.array([[(x, cy + r_ * s * math.sin(a), r_ * s * math.cos(a)) for a, s in zip(ang, sq)] for x in (x0, x1)]).reshape(-1, 3)
        N = np.array([[(0, sgn * math.sin(a), sgn * math.cos(a)) for a in ang] for x in (x0, x1)]).reshape(-1, 3)
        UV = reg_uv(reg, np.tile(ang / (2 * np.pi), 2), np.repeat([0.05, 0.95], seg + 1))
        mb.quads(P, N, UV, None, 2, seg + 1)
    for x, sgn in ((x0, -1), (x1, 1)):      # annulus ends (paper spiral end grain)
        P = np.array([[(x, cy + r_ * s * math.sin(a), r_ * s * math.cos(a)) for a, s in zip(ang, sq)] for r_ in (ri, ro)]).reshape(-1, 3)
        N = np.tile((sgn, 0, 0), (len(P), 1))
        UV = reg_uv(DEC_PAPER, np.tile(ang / (2 * np.pi), 2) * 0.3, np.repeat([0.0, 0.04], seg + 1))
        mb.quads(P, N, UV, np.full((len(P), 3), 0.82), 2, seg + 1)
    # tail: from the front of the roll, hanging down 11 cm with a torn end
    a0 = 0.15
    zt = ro * math.cos(a0); yt = cy + ro * math.sin(a0)
    ys = [yt, yt - 0.04, yt - 0.08, yt - 0.115]; zz = [zt + 0.001, zt + 0.004, zt + 0.006, zt + 0.012]
    P = np.array([[(x0 + 0.004, y, z), (x1 - 0.004, y, z)] for y, z in zip(ys, zz)]).reshape(-1, 3)
    P[-2:, 1] += np.array([0.006, -0.004])
    N = np.tile((0, 0.1, 1.0), (len(P), 1))
    UV = reg_uv(DEC_PAPER, np.tile([0.1, 0.9], 4), np.repeat(np.linspace(0.1, 0.5, 4), 2))
    mb.quads(P, nrm(N), UV, None, 4, 2)
    mb.quads(P + (0, 0, -0.0006), -nrm(N), UV, np.full((len(P), 3), 0.85), 4, 2)
    out = [nail, head, mb]
    return out

def catalogue():
    """Worn mail-order catalogue hanging from a nail on the left wall girt (cover faces +x, into the room)."""
    xg = -X_IN + ST_W                    # girt face
    zc, yn = -0.205, GIRTS[1] + 0.012
    W_, H_, Tk = 0.214, 0.276, 0.024
    nail = tube([(xg - 0.004, yn, zc), (xg + 0.048, yn + 0.006, zc)], 0.0020, 5, "M_Outhouse_Metal")
    nail.UV = reg_uv(MET_IRON, (nail.UV[:, 0] * 6) % 1, (nail.UV[:, 1] * 3) % 1)
    head = nail_head((xg + 0.048, yn + 0.006, zc), (1, 0.1, 0), r=0.0034)
    # the book hangs from a hole near the top edge, its bottom kicked out by its own thickness, pages a bit fanned
    rows = 4
    ys = np.linspace(0, 1, rows)                       # 0 = top, 1 = bottom
    def frame_pt(s, t, d):      # s across (z), t down, d through thickness (0 = back against the wall, 1 = cover)
        y = yn + 0.016 - t * H_
        x = xg + 0.001 + d * Tk * (1 - 0.25 * t) + t * 0.010 + 0.004 * math.sin(t * 2.4) * (d > 0.5)
        z = zc - W_ / 2 + s * W_ + 0.012 * t * (s - 0.5)
        return (x, y, z)
    mb = MB("M_Outhouse_Props")
    # cover (front, +x) and back (against the wall)
    for d, n, reg in ((1.0, (1, 0, 0), DEC_COVER), (0.0, (-1, 0, 0), DEC_BACK)):
        P = np.array([[frame_pt(s, t, d) for s in (0.0, 0.5, 1.0)] for t in ys]).reshape(-1, 3)
        S_, Tt = np.meshgrid([0.0, 0.5, 1.0], ys)
        UV = reg_uv(reg, 1 - S_.ravel() if d > 0.5 else S_.ravel(), Tt.ravel())     # cover read from +x: its right edge is -z
        mb.quads(P, np.tile(n, (len(P), 1)), UV, None, rows, 3)
    # page edges: bottom, front (fore-edge), top
    for (sa, ta, sb, tb), n in (((0, 1, 1, 1), (0, -1, 0)), ((1, 0, 1, 1), (0, 0, 1)), ((0, 0, 1, 0), (0, 1, 0)), ((0, 0, 0, 1), (0, 0, -1))):
        ts = np.linspace(0, 1, 2 if ta == tb else rows); ss = np.linspace(sa, sb, 2 if sa != sb else 1)
        pts = [(s, t) for t in ts for s in ss] if sa != sb else [(sa, t) for t in ts]
        P = np.array([[frame_pt(s, t, d) for d in (0.0, 1.0)] for (s, t) in pts]).reshape(-1, 3)
        UV = reg_uv(DEC_PAGES, np.tile([0.0, 1.0], len(pts)), np.repeat(np.linspace(0, 1, len(pts)), 2))
        mb.quads(P, np.tile(n, (len(P), 1)), UV, np.full((len(P), 3), 0.9 if n[2] >= 0 else 0.6), len(pts), 2)
    return [nail, head, mb]

def spider_web():
    """Web card spanning the back right corner under the top plate (double sided, alpha)."""
    xr = X_IN - ST_D; zb = -Z_IN + ST_D
    A = (xr, 1.648, -0.300); B = (0.205, 1.662, zb); C = (xr - 0.004, 1.372, zb + 0.004); Dd = (xr, 1.662, zb)
    mb = MB("M_Outhouse_Card")
    P = np.array([A, B, C]); n = nrm(np.cross(np.array(B) - A, np.array(C) - A))
    UV = reg_uv(DEC_WEB, np.array([0.98, 0.02, 0.98]), np.array([0.02, 0.02, 0.98]))
    mb.add(P, np.tile(n, (3, 1)), UV, None, [(0, 1, 2)])
    # a second, smaller sheet lower in the front left corner under the seat
    xl = -(X_IN - ST_D)
    A = (xl, 0.150, SEAT_Z1 - 0.06); B = (xl + 0.16, 0.146, SEAT_Z1 - 0.03); C = (xl, 0.34, SEAT_Z1 - 0.03)
    P = np.array([A, B, C]); n = nrm(np.cross(np.array(B) - A, np.array(C) - A))
    mb.add(P, np.tile(n, (3, 1)), reg_uv(DEC_WEB, np.array([0.05, 0.95, 0.05]), np.array([0.95, 0.95, 0.05])), None, [(0, 1, 2)])
    return mb

def vent():
    """Insect screen over the vent opening (inside face of the back boards) and four thin battens."""
    out = []
    x0, x1 = -0.112, 0.112; y0, y1 = VENT_V[0] - 0.012, VENT_V[1] + 0.012; z = -Z_IN + 0.0012
    mb = MB("M_Outhouse_Card")
    P = np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    mb.add(P, np.tile((0, 0, 1), (4, 1)), reg_uv(DEC_SCREEN, np.array([0, 1, 1, 0.0]), np.array([1, 1, 0, 0.0])), np.full((4, 3), 0.35), [(0, 1, 2), (0, 2, 3)])
    out.append(mb)
    wb = MB("M_Outhouse_Wood", inner=WOOD_IN); r = np.random.default_rng(131)
    for lo, hi, g in (((x0 - 0.004, y0 - 0.016, z), (x1 + 0.004, y0, z + 0.008), 0), ((x0 - 0.004, y1, z), (x1 + 0.004, y1 + 0.016, z + 0.008), 0),
                      ((x0 - 0.004, y0, z), (x0 + 0.012, y1, z + 0.008), 1), ((x1 - 0.012, y0, z), (x1 + 0.004, y1, z + 0.008), 1)):
        stick(wb.inner, r, lo, hi, g, 2, c=0.0015)
    # weather hood outside: top board, two cheeks and a front apron, open underneath, so the vent breathes
    # without letting the sky show straight through the cat cutout
    hz0, hz1 = -HD - 0.112, -HD; ya, yb = VENT_V[0] - 0.010, VENT_V[1] + 0.058; xo = 0.150
    ht = (0.62, 0.60, 0.56)
    stick(wb, r, (-xo, yb - 0.022, hz0 - 0.022), (xo, yb, hz1), 0, 1, tint=ht, ext=True, c=0.003)
    for sg in (-1, 1):
        xa, xb = (sg * xo, sg * (xo - 0.022))
        stick(wb, r, (min(xa, xb), ya + 0.035, hz0), (max(xa, xb), yb - 0.022, hz1), 1, 0, tint=ht, ext=True, c=0.003)
    stick(wb, r, (-xo, ya, hz0 - 0.022), (xo, yb - 0.022, hz0), 0, 2, tint=ht, ext=True, c=0.003)
    out.append(wb)
    return out


# =================================================================== decals: nails with rust bleed, moss
def _decal(mb, P4, n, reg):
    mb.add(P4, np.tile(n, (4, 1)), reg_uv(reg, np.array([0, 1, 1, 0.0]), np.array([1, 1, 0, 0.0])), None, [(0, 1, 2), (0, 2, 3)])

def board_decal(mb, F, dfm, u, v, w_, h_, reg, top_frac=0.25, off=0.0007, t=TB):
    us = np.array([u - w_ / 2, u + w_ / 2, u + w_ / 2, u - w_ / 2]); vs = np.array([v - h_ * (1 - top_frac)] * 2 + [v + h_ * top_frac] * 2)
    P = F.P(us, vs, t + dfm.d(us, vs) + off)
    du, dv = dfm.grad(u, v); n = F.N(-du, -dv, 1.0)
    _decal(mb, P, n, reg)

def wall_decals(wall, rng):
    L = layout(); F = WALLF[wall]
    mb = MB("M_Outhouse_Decal")
    members = wall_members(wall)
    for p in L["pieces"]:
        if p.wall != wall: continue
        dfm = dfm_of(p); w = p.u1 - p.u0; um = (p.u0 + p.u1) / 2
        us = [p.u0 + w * 0.27, p.u0 + w * 0.73] if w > 0.13 else [um + rng.uniform(-0.2, 0.2) * w]
        for mf in members:
            ym = float(mf(np.array([um]))[0])
            if not (p.va + 0.012 < ym + 0.03 and ym - 0.03 < p.vb - 0.012): continue
            for u in us:
                v = ym + rng.uniform(-0.012, 0.012)
                if v < p.va + 0.018: v = p.va + 0.018 + rng.uniform(0, 0.006)
                if v > p.vb - 0.016: v = p.vb - 0.016 - rng.uniform(0, 0.006)
                k = int(rng.choice(4, p=[0.35, 0.3, 0.2, 0.15]))
                s = rng.uniform(0.85, 1.15)
                board_decal(mb, F, dfm, u + rng.uniform(-0.008, 0.008), v, 0.030 * s, 0.075 * s, DEC_RUST[k])
        # moss on the damp bottom ends
        if p.damp is not None and p.damp[2]:
            for _ in range(int(rng.integers(1, 3))):
                u = rng.uniform(p.u0 + 0.02, p.u1 - 0.02); s = rng.uniform(0.05, 0.09)
                board_decal(mb, F, dfm, u, p.va + s * 0.35, s * 1.1, s * 0.7, DEC_MOSS[int(rng.integers(2))], top_frac=0.5, off=0.0009)
    return mb

def door_decals(rng):
    Fo, Fi = door_frames(); mb = MB("M_Outhouse_Decal")
    a, b, w = brace_geom()
    for p in layout()["door"]:
        dfm = dfm_of(p); wd = p.u1 - p.u0
        for (ya, yb) in LEDGES:
            yc = (ya + yb) / 2
            if not (p.va < yc < p.vb): continue
            for f in ((0.3, 0.7) if wd > 0.1 else (0.5,)):
                u = p.u0 + wd * f + rng.uniform(-0.006, 0.006); v = yc + rng.uniform(-0.015, 0.015)
                k = int(rng.choice(4)); board_decal(mb, Fo, dfm, u, v, 0.028, 0.07, DEC_RUST[k])
                # clinched tip on the ledge inside: a small rust spot (frame Fi: u = -x)
                board_decal(mb, Fi, NODEF, -u, v, 0.018, 0.030, DEC_RUST[3], top_frac=0.5, t=2 * TB)
        um = (p.u0 + p.u1) / 2
        yb_ = a[1] + (um - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
        if p.va + 0.02 < yb_ < p.vb - 0.02:
            board_decal(mb, Fo, dfm, um + rng.uniform(-0.01, 0.01), yb_, 0.028, 0.07, DEC_RUST[int(rng.choice(4))])
    return mb

def base_decals(rng):
    mb = MB("M_Outhouse_Decal")
    # moss on the skid ends and the step board ends
    for x in SKID_X:
        for z, n in ((0.640 + 0.0008, (0, 0, 1)), (-0.650 - 0.0008, (0, 0, -1))):
            c = np.array([x + rng.uniform(-0.02, 0.02), 0.035, z]); s = rng.uniform(0.07, 0.10)
            a = np.array([1.0, 0, 0]) * (1 if n[2] > 0 else -1); up = np.array([0, 1.0, 0])
            P = np.array([c - a * s / 2 - up * s * 0.3, c + a * s / 2 - up * s * 0.3, c + a * s / 2 + up * s * 0.4, c - a * s / 2 + up * s * 0.4])
            _decal(mb, P, n, DEC_MOSS[int(rng.integers(2))])
    return mb

def step_decals(rng):
    mb = MB("M_Outhouse_Decal")
    for x, k in ((-0.42, 0), (0.33, 1), (0.47, 0)):
        c = np.array([x, 0.0905, 0.885 - rng.uniform(0, 0.04)]); s = rng.uniform(0.08, 0.12)
        P = np.array([c + (-s / 2, 0, s * 0.3), c + (s / 2, 0, s * 0.3), c + (s / 2, 0, -s * 0.5), c + (-s / 2, 0, -s * 0.5)])
        _decal(mb, P, (0, 1, 0), DEC_MOSS[k])
    for x in (-0.36, 0.36):
        for z in (0.70, 0.83):
            c = np.array([x + rng.uniform(-0.01, 0.01), 0.0905, z])
            P = np.array([c + (-0.013, 0, -0.03), c + (0.013, 0, -0.03), c + (0.013, 0, 0.012), c + (-0.013, 0, 0.012)])
            _decal(mb, P, (0, 1, 0), DEC_RUST[int(rng.integers(4))])
    return mb

def roof_decals(rng):
    """Nails in the fascia and barge boards."""
    mb = MB("M_Outhouse_Decal")
    yf = float(y_s(Z_FASC)) - 0.055
    for x in np.linspace(-0.62, 0.62, 5):
        c = np.array([x + rng.uniform(-0.01, 0.01), yf + rng.uniform(-0.01, 0.01), Z_FASC + 0.0008])
        P = np.array([c + (-0.014, -0.052, 0), c + (0.014, -0.052, 0), c + (0.014, 0.018, 0), c + (-0.014, 0.018, 0)])
        _decal(mb, P, (0, 0, 1), DEC_RUST[int(rng.integers(4))])
    for sg in (-1, 1):
        for z in (0.68, 0.0, -0.70):
            y = float(y_s(z)) - 0.06
            c = np.array([sg * 0.682 + sg * 0.0008, y, z])
            P = np.array([c + (0, -0.052, -0.014 * sg), c + (0, -0.052, 0.014 * sg), c + (0, 0.018, 0.014 * sg), c + (0, 0.018, -0.014 * sg)])
            _decal(mb, P, (sg, 0, 0), DEC_RUST[int(rng.integers(4))])
    return mb


# =================================================================== nodes
ROOF_PIV = (0.0, 1.985, -0.015)
SEAT_PIV = (0.0, Y_FLOOR, (SEAT_Z0 + SEAT_Z1) / 2)
STEP_PIV = (0.0, 0.0, 0.78)
DOOR_PIV = (HINGE[0], DOOR_Y0, HINGE[1])
PIVOTS = {"Wall_" + k: v for k, v in WALL_PIVOT.items()}
PIVOTS.update({"Door": DOOR_PIV, "Lid": LID_PIV, "Roof": ROOF_PIV, "Seat": SEAT_PIV, "Step": STEP_PIV})
PARENTS = {AID: {"Door": "Wall_Front", "Lid": "Seat", "TurnButton": "Wall_Front"}}

def _flat(items):
    out = []
    for x in items:
        if x is None: continue
        if isinstance(x, (list, tuple)): out += _flat(x); continue
        if isinstance(x, MB):
            for y in (x, x.inner):
                m = y.mesh() if y is not None else None
                if m is not None and len(m.I): out.append(m)
            continue
        if x is not None and len(x.I): out.append(x)
    return out

def tag(ms, node):
    for m in ms:
        m.node = node; m.pivot = PIVOTS.get(node) if node else None
    return ms

def lod0():
    rng = np.random.default_rng(404)
    out = []
    out += tag(_flat([base_lod0(), base_decals(rng)]), None)
    for wall in ("Front", "Back", "Left", "Right"):
        parts = [wall_lod0(wall), wall_decals(wall, rng)]
        if wall == "Front":
            parts += [hinge_half(0.300, 0.452, door=False), hinge_half(1.662, 1.814, door=False), hook_and_eye(hook=False)]
        if wall == "Back": parts += [vent(), spider_web()]
        if wall == "Left": parts += [catalogue()]
        if wall == "Right": parts += [tp_roll()]
        out += tag(_flat(parts), "Wall_" + wall)
    out += tag(_flat([door_lod0(), door_decals(rng)]), "Door")
    tb, piv = turn_button()
    out += tag(_flat(tb), "TurnButton")
    out += tag(_flat([roof_lod0(), roof_decals(rng)]), "Roof")
    out += tag(_flat([seat_lod0(), lid_hinge_fixed()]), "Seat")
    out += tag(_flat(lid_lod0()), "Lid")
    out += tag(_flat([step_lod0(), step_decals(rng)]), "Step")
    return out


# =================================================================== colliders
def hull_pts(P):
    """Convex hull of a few points (box-like sets) -> Mesh (gift wrapping over all triples; fine for <= 16 points)."""
    P = np.asarray(P, float); n = len(P); c = P.mean(0); I = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nn = np.cross(P[j] - P[i], P[k] - P[i]); L = np.linalg.norm(nn)
                if L < 1e-10: continue
                nn /= L; d = (P - P[i]) @ nn
                if (d > 1e-7).any() and (d < -1e-7).any(): continue
                if np.dot(c - P[i], nn) > 0: I.append((i, k, j))
                else: I.append((i, j, k))
    # drop duplicate coplanar fan triangles: keep a triangulation per face plane
    I = np.array(I); fn = nrm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]))
    keep, seen = [], {}
    for t, nv in zip(I, fn):
        key = tuple(np.round(np.r_[nv, np.dot(nv, P[t[0]])], 5))
        seen.setdefault(key, []).append(t)
    for key, ts in seen.items():
        vs = sorted(set(np.array(ts).ravel()))
        nv = np.array(key[:3]); cen = P[vs].mean(0)
        a = nrm(np.cross(nv, (1, 0, 0) if abs(nv[0]) < 0.9 else (0, 1, 0))); b = np.cross(nv, a)
        ang = np.arctan2((P[vs] - cen) @ b, (P[vs] - cen) @ a); order = [vs[i] for i in np.argsort(ang)]
        for i in range(1, len(order) - 1): keep.append((order[0], order[i], order[i + 1]))
    m = Mesh(P, P - c, np.zeros((n, 2)), keep, "UCX"); fix_winding(m)
    return m

def box_hull(lo, hi, node=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    h = hull_box(*((lo + hi) / 2), *(hi - lo))
    if node: h.node = node; h.pivot = PIVOTS[node]
    return h

def hulls():
    H = []
    d = ST_D
    H.append(box_hull((-HW, 0.0, -HD + 0.02), (HW, Y_FLOOR, HD - 0.02)))                                          # floor + skids
    H.append(box_hull((-HW, 0.095, Z_IN - d), (OPEN_X0, Y_HDR[1], HD), "Wall_Front"))
    H.append(box_hull((OPEN_X1, 0.095, Z_IN - d), (HW, Y_HDR[1], HD), "Wall_Front"))
    H.append(box_hull((OPEN_X0, DOOR_Y1 + 0.003, Z_IN - d), (OPEN_X1, Y_HDR[1], HD), "Wall_Front"))
    H.append(box_hull((OPEN_X0, 0.095, Z_IN - 0.05), (OPEN_X1, Y_FLOOR + ST_W + 0.05, HD), "Wall_Front"))         # kick board + sill
    H.append(box_hull((-HW, 0.095, -HD), (HW, Y_TOP_B, -Z_IN + d), "Wall_Back"))
    for wall, sg in (("Left", -1), ("Right", 1)):
        zf, zb = Z_IN - d, -Z_IN + d
        top_f, top_b = float(y_s(zf) - PUR_H), float(y_s(zb) - PUR_H)
        xo, xi = sg * HW, sg * (X_IN - d)
        P = [(x, y, z) for x in (xo, xi) for (y, z) in ((0.095, zf), (0.095, zb), (top_f, zf), (top_b, zb))]
        h = hull_pts(P); h.node = "Wall_" + wall; h.pivot = PIVOTS[h.node]; H.append(h)
    H.append(box_hull((-(X_IN - d), Y_FLOOR, SEAT_Z0), (X_IN - d, Y_SEAT, SEAT_Z1), "Seat"))
    H.append(box_hull((-LID_W / 2, Y_SEAT, LID_Z0), (LID_W / 2, Y_SEAT + LID_T + 0.018, LID_Z1), "Lid"))
    H.append(box_hull((DOOR_X0, DOOR_Y0, Z_IN - TB), (DOOR_X1, DOOR_Y1, HD + 0.005), "Door"))
    H.append(box_hull((-0.50, 0.0, 0.655), (0.51, 0.092, 0.897), "Step"))
    # roof: one sloped slab over sheets, fascia and rafters
    pts = []
    for z in (SH_F, SH_B):
        for x in (-0.703, 0.703):
            yt = float(y_s(z)) + CORR_A + 0.002; pts += [(x, yt, z), (x, float(y_s(z)) - PUR_H - RAF_H, z)]
    h = hull_pts(pts); h.node = "Roof"; h.pivot = PIVOTS["Roof"]; H.append(h)
    return H


# =================================================================== textures
WOOD_PX = (1024, 2048)        # (W, H): 1.10 x 2.20 m
METAL_PX = (1024, 1024)
DECAL_PX = (512, 512)

def _n2(X, Y, f, seed, ax=1.0, ay=1.0, octaves=1, gain=0.5):
    P = np.c_[X.ravel() * ax, Y.ravel() * ay, np.full(X.size, 0.37 * seed % 7.0)]
    r = fbm(P, f, octaves, seed, gain=gain) if octaves > 1 else vnoise(P, f, seed)
    return r.reshape(X.shape)

def _blur(a, r):
    """Separable box blur (radius r px, edge clamped), applied twice ~ gaussian."""
    if r < 1: return a
    out = a.astype(np.float64)
    for _ in range(2):
        for ax in (0, 1):
            pad = [(0, 0)] * out.ndim; pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=ax)
            n = out.shape[ax]
            sl1 = [slice(None)] * out.ndim; sl0 = [slice(None)] * out.ndim
            sl1[ax] = slice(2 * r + 1, 2 * r + 1 + n); sl0[ax] = slice(0, n)
            out = (c[tuple(sl1)] - c[tuple(sl0)]) / (2 * r + 1)
    return out

def _blur_wrap_y(a, r):
    """Box blur, wrapping in y (axis 0), clamped in x."""
    if r < 1: return a
    out = a.astype(np.float64)
    for _ in range(2):
        acc = np.zeros_like(out)
        for d in range(-r, r + 1): acc += np.roll(out, d, 0)
        out = acc / (2 * r + 1)
        pad = np.pad(out, ((0, 0), (r, r)) + ((0, 0),) * (out.ndim - 2), mode="edge")
        acc = np.zeros_like(out)
        for d in range(2 * r + 1): acc += pad[:, d:d + out.shape[1]]
        out = acc / (2 * r + 1)
    return out

def _normal(Hm, px_m, strength=1.0):
    """Tangent-space normal map (0..1) from a height field in metres; u right, v down the image (glTF)."""
    gx = (np.roll(Hm, -1, 1) - np.roll(Hm, 1, 1)) / (2 * px_m)
    gy = (np.roll(Hm, -1, 0) - np.roll(Hm, 1, 0)) / (2 * px_m)
    gx[:, 0] = gx[:, 1]; gx[:, -1] = gx[:, -2]
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(Hm)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5

def _mix(a, b, t):
    t = np.asarray(t, float)
    if t.ndim == 2 and (np.ndim(a) == 3 or np.ndim(b) == 3 or np.ndim(a) == 1 or np.ndim(b) == 1): t = t[..., None]
    return a * (1 - t) + b * t

def C(*rgb): return np.array(rgb, float) / 255.0

# per-lane character: base colour (sRGB, matched to the photo's boards), ring spacing, pith (offset, depth), features
LANES = [
    dict(col=C(164, 156, 146), ring=0.0075, pith=(0.32, 0.050), checks=22, gash=9, knots=1, holes=1, lichen=0, paint=0.0, mottle=0.9, seed=1),
    dict(col=C(156, 145, 132), ring=0.0060, pith=(0.10, 0.024), checks=14, gash=6, knots=2, holes=1, lichen=0, paint=0.0, mottle=1.1, seed=2),
    dict(col=C(132, 127, 120), ring=0.0085, pith=(-0.18, 0.035), checks=20, gash=12, knots=2, holes=2, lichen=1, paint=0.0, mottle=1.0, seed=3),
    dict(col=C(166, 162, 154), ring=0.0058, pith=(0.40, 0.080), checks=18, gash=8, knots=1, holes=1, lichen=0, paint=0.8, mottle=0.8, seed=4),
    dict(col=C(150, 141, 130), ring=0.0070, pith=(0.08, 0.016), checks=20, gash=10, knots=2, holes=1, lichen=0, paint=0.2, mottle=1.3, seed=5),
]

def _wood_lane(k, Xl, Y):
    """One board skin. Xl: metres across the lane (0..0.2), Y: metres along (0..2.2).
    Returns (rgb sRGB, height m, ao, rough). Weathered rough-sawn softwood: soft eroded grain, fuzzy fibres,
    mottled sun-bleaching and staining, short dark gashes and long checks, knots, old nail holes, lichen."""
    L = LANES[k]; rng = np.random.default_rng(300 + k); sd = L["seed"] * 31
    H_, W_ = Xl.shape
    # ---- grain: flat-sawn rings around a pith axis behind the board, wandering slowly along the length
    xc = LANE_W * (0.5 + L["pith"][0]) + 0.012 * _n2(Xl, Y, 0.6, sd + 1, 0.0, 1.0)
    dp = L["pith"][1] * (1 + 0.45 * _n2(Xl, Y, 0.35, sd + 2, 0.0, 1.0)) + 0.004 * np.sin(Y * 1.3 + k)
    warp = 0.0060 * _n2(Xl, Y, 1.0, sd + 3, 30.0, 1.6, octaves=3) + 0.0010 * _n2(Xl, Y, 1.0, sd + 4, 160.0, 9.0, octaves=3)
    knots = []
    for _ in range(L["knots"]):
        kx = rng.uniform(0.03, 0.17); ky = rng.uniform(0.1, 2.1); kr = rng.uniform(0.005, 0.014)
        knots.append((kx, ky, kr, rng.random() < 0.15))
        dx, dy = (Xl - kx), (Y - ky) / 2.6
        warp += 0.6 * kr * np.exp(-(dx * dx + dy * dy) / (2.6 * kr) ** 2)
    r = np.sqrt((Xl - xc) ** 2 + dp ** 2) + warp
    sp = L["ring"] * (1 + 0.55 * _n2(Xl, Y, 1.0, sd + 5, 25.0, 0.6, octaves=2))
    ph = r / sp; f = ph - np.floor(ph)
    lw = sstep(0.50, 0.72, f) * (1 - sstep(0.88, 1.0, f))            # latewood band
    lw = lw * (0.75 + 0.25 * sstep(-0.4, 0.4, _n2(Xl, Y, 1.0, sd + 11, 90.0, 4.0)))   # broken, irregular ridges
    fib = _n2(Xl, Y, 1.0, sd + 6, 430.0, 9.0)                         # fine fibre streaks (below the texel Nyquist)
    fib2 = _n2(Xl, Y, 1.0, sd + 7, 600.0, 7.0, octaves=3)
    fuzz = _n2(Xl, Y, 1.0, sd + 12, 380.0, 70.0)                      # torn rough-sawn fibres
    # circular-saw arcs from the mill, softened by weather (blade radius ~0.3 m, ~4 mm feed)
    arc = np.sqrt((Xl + 0.28) ** 2 + ((Y * 1.0) % 0.9 - 0.45) ** 2 * 0.0 + 0.0) * 0
    ys = Y - 0.30 + np.sqrt(np.clip(0.30 ** 2 - (Xl - 0.1 + 0.03 * np.sin(k)) ** 2, 0, None))
    saw = 0.5 + 0.5 * np.sin(ys * 2 * np.pi / 0.0042 + 2.0 * _n2(Xl, Y, 1.0, sd + 13, 6.0, 6.0))
    sawm = sstep(0.1, 0.6, _n2(Xl, Y, 1.0, sd + 14, 4.0, 1.2, octaves=2))
    # weathered relief: soft earlywood eroded, latewood stands proud, fibres raised
    Hm = 0.00085 * lw + 0.00008 * fib + 0.00010 * fib2 + 0.00004 * fuzz + 0.00005 * saw * sawm
    Hm += 0.00030 * _n2(Xl, Y, 1.0, sd + 8, 60.0, 1.5, octaves=2)
    # ---- colour: low-contrast grain, mottled bleaching and staining elongated along the grain
    col = L["col"][None, None] * np.ones(Xl.shape + (3,))
    big = _n2(Xl, Y, 1.0, sd + 9, 9.0, 0.9, octaves=4)                 # large mottling
    mot = _n2(Xl, Y, 1.0, sd + 10, 32.0, 3.2, octaves=4)               # board-scale patches along the grain
    streak = _n2(Xl, Y, 1.0, sd + 15, 110.0, 1.1, octaves=3)          # long weather streaks
    stain = sstep(0.05, 0.55, mot) * L["mottle"]                       # darker brown-grey stained zones
    bleach = sstep(0.15, 0.7, -mot) * 0.8                              # chalky sun-bleached zones
    col = col * (1 + 0.10 * big + 0.06 * fib + 0.03 * fuzz + 0.025 * saw * sawm)[..., None]
    col = col * (1 - 0.30 * lw + 0.06)[..., None]                       # ridged latewood lines, dirt in the grooves
    # weathered grain lines: thin dark streaks in the eroded grooves, broken along their length
    gl = sstep(0.42, 0.80, _n2(Xl, Y, 1.0, sd + 17, 190.0, 1.6, octaves=2))
    gl = gl * sstep(-0.35, 0.45, _n2(Xl, Y, 1.0, sd + 18, 12.0, 0.9, octaves=2))
    gl2 = sstep(0.55, 0.85, _n2(Xl, Y, 1.0, sd + 19, 320.0, 3.5))
    col = col * (1 - 0.30 * gl - 0.14 * gl2)[..., None]
    Hm_gl = -0.00016 * gl - 0.00008 * gl2
    col = _mix(col, col * C(128, 116, 104) / C(190, 178, 160), np.clip(stain * 0.6, 0, 1))
    col = _mix(col, np.minimum(col * 1.12 + 0.03, 1.0) * C(214, 210, 200) / C(200, 196, 190), np.clip(bleach * 0.45, 0, 1))
    col = col * (1 - 0.24 * sstep(0.2, 0.8, streak))[..., None]
    band = sstep(0.25, 0.75, _n2(Xl, Y, 1.0, sd + 21, 48.0, 0.7, octaves=2)) * sstep(-0.2, 0.4, _n2(Xl, Y, 1.0, sd + 22, 5.0, 0.4))
    col = col * (1 - 0.30 * band)[..., None]                          # dirty grooves: long dark bands along the grain

    # mildew speckle (tiny dark dots) in the stained zones
    Hm = Hm + Hm_gl
    spk = sstep(0.62, 0.80, _n2(Xl, Y, 1.0, sd + 16, 900.0, 600.0)) * sstep(0.0, 0.5, mot)
    col = _mix(col, C(58, 52, 46), spk * 0.6)
    ao = np.ones_like(Hm); rough = 0.86 + 0.05 * fib2 - 0.03 * lw + 0.04 * stain
    # ---- knots
    for kx, ky, kr, hole in knots:
        dx, dy = (Xl - kx), (Y - ky) / 1.55
        d = np.sqrt(dx * dx + dy * dy) / kr
        body = sstep(1.1, 0.85, d + 0.15 * _n2(Xl, Y, 1.0, sd + 70, 400, 400))
        rings = 0.5 + 0.5 * np.sin(d * 14)
        kc = _mix(C(104, 84, 66), C(70, 56, 46), rings)
        col = _mix(col, kc, body * 0.9)
        Hm += body * (0.00015 * rings - 0.0002)
        halo = sstep(2.2, 1.0, d) * (1 - body); col = col * (1 - 0.15 * halo)[..., None]
        if hole:
            hb = sstep(0.8, 0.55, d + 0.2 * _n2(Xl, Y, 1.0, sd + 71, 300, 300)); col = _mix(col, C(22, 18, 15), hb)
            Hm -= 0.006 * hb; ao *= 1 - 0.85 * hb
        crack = sstep(0.0012, 0.0002, np.abs(dx - 0.25 * dy)) * sstep(1.3, 0.8, d)
        col = _mix(col, C(36, 30, 25), crack * 0.85); Hm -= 0.0018 * crack
        run = sstep(kr * 1.4, 0.0, np.abs(dx)) * sstep(0.0, kr, ky - Y) * np.exp(-np.clip(ky - Y, 0, None) / 0.08)
        col = col * (1 - 0.22 * run)[..., None]
    # ---- checks (long) and gashes (short, wide, fuzzy brown halo, like the photo)
    feats = [("check", L["checks"]), ("gash", L["gash"])]
    for kind, cnt in feats:
        for _ in range(cnt):
            x0 = rng.uniform(0.012, 0.188); y0 = rng.uniform(-0.1, 2.2)
            if kind == "check":
                ln = rng.choice([0.08, 0.15, 0.3, 0.55, 0.9], p=[.25, .3, .2, .15, .1]); wmax = rng.uniform(0.0005, 0.0016)
            else:
                ln = rng.uniform(0.012, 0.06); wmax = rng.uniform(0.0012, 0.0032)
            r0 = max(int(y0 / 2.2 * H_) - 3, 0); r1 = min(int((y0 + ln) / 2.2 * H_) + 3, H_)
            if r1 <= r0: continue
            yy = Y[r0:r1]; xx = Xl[r0:r1]
            t = np.clip((yy - y0) / ln, 0, 1)
            path = x0 + 0.0010 * np.sin(yy * rng.uniform(10, 30) + rng.uniform(0, 6)) + rng.uniform(-0.003, 0.003) * t
            mod = 1 + 0.45 * _n2(xx, yy, 1.0, int(rng.integers(1000)), 1.0, 60.0)
            wdt = wmax * np.sin(np.pi * t) ** (0.6 if kind == "check" else 0.4) * mod
            dist = np.abs(xx - path)
            m = sstep(wdt / 2 + 0.0004, wdt / 2 - 0.0001, dist) * (t > 0) * (t < 1)
            hw_ = (0.0065 if kind == "gash" else 0.0026) * np.sin(np.pi * t) ** 0.5
            halo = sstep(wdt / 2 + hw_ + 0.0004, wdt / 2, dist) * (1 - m) * (t > 0) * (t < 1)
            col[r0:r1] = _mix(col[r0:r1], col[r0:r1] * C(118, 94, 74) / C(185, 170, 150), halo * (0.6 if kind == "gash" else 0.35))
            col[r0:r1] = _mix(col[r0:r1], C(52, 41, 33), m * (0.78 if kind == "gash" else 0.88))
            Hm[r0:r1] -= 0.0025 * m + 0.00012 * halo; ao[r0:r1] *= 1 - 0.75 * m; rough[r0:r1] += 0.08 * m
    # ---- old nail holes (the boards' previous life), rust bleeding down the wall (toward smaller Y)
    for _ in range(L["holes"] * 2):
        hx = rng.uniform(0.02, 0.18); hy = rng.uniform(0.05, 2.15); hr = rng.uniform(0.0011, 0.0019)
        dx, dy = Xl - hx, Y - hy; d = np.sqrt(dx * dx + dy * dy)
        hole = sstep(hr * 1.2, hr * 0.8, d)
        halo = np.exp(-(d / (hr * 3.5)) ** 2)
        ln = rng.uniform(0.03, 0.10)
        run = np.exp(-(dx / (0.0018 + 0.0035 * np.clip(-dy / ln, 0, 1))) ** 2) * sstep(0.0, -0.004, dy) * np.exp(-np.clip(-dy, 0, None) / ln)
        rust = np.clip(halo * 0.7 + run * 0.5, 0, 1) * rng.uniform(0.35, 0.8)
        col = _mix(col, C(112, 78, 54), rust * 0.6)
        col = _mix(col, C(26, 20, 16), hole); Hm -= 0.004 * hole; ao *= 1 - 0.8 * hole
    # ---- lichen: clusters of pale grey-green and a few orange crust spots
    for _ in range(L["lichen"]):
        cx, cy = rng.uniform(0.02, 0.18), rng.uniform(0.05, 2.1); rad = rng.uniform(0.010, 0.030)
        for _ in range(int(rng.integers(40, 110))):
            a = rng.uniform(0, 2 * np.pi); rr = rad * np.sqrt(rng.random())
            sx, sy = cx + rr * np.cos(a), cy + rr * np.sin(a) * 1.4; sr = rng.uniform(0.0005, 0.0026)
            r0 = max(int((sy - 0.006) / 2.2 * H_), 0); r1 = min(int((sy + 0.006) / 2.2 * H_) + 1, H_)
            if r1 <= r0: continue
            d = np.sqrt((Xl[r0:r1] - sx) ** 2 + (Y[r0:r1] - sy) ** 2) / sr
            m = sstep(1.0, 0.55, d + 0.35 * _n2(Xl[r0:r1], Y[r0:r1], 1.0, sd + 50, 2000, 2000))
            lc = C(172, 178, 156) if rng.random() < 0.75 else (C(188, 150, 84) if rng.random() < 0.6 else C(120, 126, 104))
            col[r0:r1] = _mix(col[r0:r1], lc * rng.uniform(0.85, 1.0), m * 0.55)
            Hm[r0:r1] += 0.00015 * m; rough[r0:r1] = _mix(rough[r0:r1], 0.93, m)
    # ---- old paint caught in the valleys and checks
    if L["paint"] > 0:
        pm = sstep(0.05, 0.40, _n2(Xl, Y, 1.0, sd + 60, 25.0, 2.5, octaves=3)) * (1 - lw * 0.8)
        pm = pm * sstep(-0.3, 0.3, fib2 + 0.3 * fuzz) * L["paint"]
        pcol = C(206, 212, 196) if k == 3 else C(150, 70, 52)
        col = _mix(col, pcol, np.clip(pm, 0, 1) * 0.8)
        rough = _mix(rough, 0.66, np.clip(pm, 0, 1)); Hm += 0.00010 * pm
    cav = _blur(Hm, 3) - Hm
    ao = ao * np.clip(1 - 900.0 * np.clip(cav, 0, None), 0.35, 1)
    col = col * (0.82 + 0.18 * ao)[..., None]
    g = col.mean(2, keepdims=True); col = g + (col - g) * 1.0           # weathered silver-grey / grey-brown (saturation knob)
    return np.clip(col, 0, 1), Hm, ao, np.clip(rough, 0.3, 1)

def _lane_edges(Xl, rgb, Hm, ao):
    """Board edge bands at the lane edges (dark gap + rounded bevel), seen only by the merged-panel LODs."""
    for e in (Xl, LANE_W - Xl):
        gap = sstep(0.0028, 0.0018, e)
        bev = sstep(0.0018, 0.0028, e) * sstep(0.0062, 0.0035, e)
        rgb[:] = _mix(rgb, C(22, 20, 18), gap * 0.95)
        rgb[:] = rgb * (1 + 0.10 * bev)[..., None]
        Hm -= 0.0012 * (1 - sstep(0.0, 0.006, e)) ** 2; ao *= 1 - 0.8 * gap
    return rgb, Hm, ao

def _end_grain(X, Y):
    """End-grain lane: X = metres across (0..0.1), Y metres (0..2.2); Y < 1.1 weathered ends, Y >= 1.1 fresh cuts."""
    rgb = np.zeros(X.shape + (3,)); Hm = np.zeros(X.shape); rough = np.full(X.shape, 0.9); ao = np.ones(X.shape)
    for fresh, sl in ((False, Y < 1.1), (True, Y >= 1.1)):
        x = X; y = Y
        cy = 0.05 * np.floor(y / 0.25) + 0.11 + 0.03 * np.sin(np.floor(y / 0.25) * 2.3)
        r = np.sqrt(((y % 0.25) - 0.125 - 0.05 * np.sin(np.floor(y / 0.25))) ** 2 + (x + 0.04 + 0.02 * np.cos(np.floor(y / 0.25))) ** 2)
        r += 0.0008 * _n2(x, y, 1.0, 900 + fresh, 200, 200)
        f = (r / 0.0052) % 1.0
        lw = sstep(0.55, 0.72, f) * (1 - sstep(0.9, 1.0, f))
        pores = sstep(0.55, 0.8, _n2(x, y, 1.0, 910 + fresh, 2600, 2600)) * (1 - lw)
        if not fresh:
            base = _mix(C(118, 108, 96)[None, None], C(78, 70, 62)[None, None], lw)
            base = base * (1 + 0.08 * _n2(x, y, 1.0, 920, 60, 60, octaves=2))[..., None]
            chk = sstep(0.0008, 0.0002, np.abs(((y * 37.0) % 1.0) - 0.5) * 0.027) * sstep(0.2, 0.6, _n2(x, y, 1.0, 921, 5, 30))
            base = _mix(base, C(30, 26, 22), chk * 0.9)
            h = 0.0003 * lw - 0.0015 * chk - 0.0002 * pores
        else:
            base = _mix(C(206, 178, 138)[None, None], C(168, 132, 92)[None, None], lw)
            marks = 0.5 + 0.5 * np.sin(y * 2 * np.pi / 0.0016 + 3 * _n2(x, y, 1.0, 930, 40, 40))     # saw kerf striations
            facets = _n2(x, y, 1.0, 931, 8, 60)                                                         # knife facets
            base = base * (1 + 0.05 * (marks - 0.5) + 0.06 * facets)[..., None]
            base = _mix(base, C(150, 140, 126), 0.35 * sstep(0.010, 0.022, x - 0.012))               # outer face end greyed
            h = 0.00025 * lw + 0.00008 * marks + 0.0002 * facets - 0.00015 * pores
        base = base * (1 - 0.25 * pores)[..., None]
        rgb[sl] = base[sl]; Hm[sl] = h[sl]; rough[sl] = 0.95 if not fresh else 0.8
    return rgb, Hm, ao, rough

def bake_wood(out):
    from textures import save
    W, H = WOOD_PX
    u = (np.arange(W) + 0.5) / W * WOOD_MU; v = (np.arange(H) + 0.5) / H * WOOD_MV
    U, Vv = np.meshgrid(u, v)
    rgb = np.zeros((H, W, 3)); Hm = np.zeros((H, W)); ao = np.ones((H, W)); rough = np.ones((H, W))
    for k in range(N_LANES):
        sl = (U >= k * LANE_W) & (U < (k + 1) * LANE_W)
        cols = np.where(sl[0])[0]; c0, c1 = cols[0], cols[-1] + 1
        Xl = U[:, c0:c1] - k * LANE_W; Y = Vv[:, c0:c1]
        a, h, o, r = _wood_lane(k, Xl, Y)
        a, h, o = _lane_edges(Xl, a, h, o)
        rgb[:, c0:c1] = a; Hm[:, c0:c1] = h; ao[:, c0:c1] = o; rough[:, c0:c1] = r
    cols = np.where(U[0] >= EG_U0)[0]; c0 = cols[0]
    a, h, o, r = _end_grain(U[:, c0:] - EG_U0, Vv[:, c0:])
    rgb[:, c0:] = a; Hm[:, c0:] = h; ao[:, c0:] = o; rough[:, c0:] = r
    nm = _normal(Hm, WOOD_MU / W, 1.0)
    return [save(out, "T_Outhouse_Wood_BC.jpg", rgb, q=86), save(out, "T_Outhouse_Wood_N.jpg", nm, q=84),
            save(out, "T_Outhouse_Wood_ORM.jpg", np.dstack([ao, rough, np.zeros_like(ao)]), q=82)]


def _roof_sheet_tex(S, Tt, k, rng):
    """One corrugated sheet. S: metres across (0..0.76), Tt: metres down the slope from the front edge (0..1.6).
    Crest-aligned: zinc survives on the crests near the top, rust runs in the troughs and down from the nails."""
    x0 = SHEETS[k][0]
    xw = x0 + S                                         # world x
    ph = np.cos(2 * np.pi * (xw - CREST0) / CORR_P)     # +1 crest, -1 trough
    sd = 500 + 40 * k
    big = _n2(S, Tt, 1.0, sd, 3.0, 1.2, octaves=4)
    mid = _n2(S, Tt, 1.0, sd + 1, 14.0, 4.0, octaves=4)
    fine = _n2(S, Tt, 1.0, sd + 2, 260.0, 260.0, octaves=2)
    lng = Tt.max()
    # where the zinc is gone: more toward the low (back) end, in the troughs, at the edges
    rustiness = 0.66 + 0.42 * big + 0.30 * mid + 0.16 * (Tt / lng) - 0.035 * ph + 0.06 * fine
    edge = np.minimum(np.minimum(S, 0.76 - S), np.minimum(Tt, lng - Tt))
    rustiness += 0.35 * sstep(0.06, 0.0, edge)
    rust = sstep(0.36, 0.52, rustiness)
    deep = sstep(0.75, 1.05, rustiness + 0.2 * fine)
    zinc = _mix(C(132, 136, 136)[None, None], C(168, 170, 166)[None, None], np.clip(0.5 + 0.6 * mid, 0, 1)) * np.ones(S.shape + (3,))
    zinc = _mix(zinc, C(196, 196, 188), sstep(0.3, 0.8, fine) * 0.3)                 # white rust bloom
    zinc = _mix(zinc, C(92, 94, 96), sstep(0.2, 0.7, -mid) * 0.5)                     # dark weathered zinc
    rcol = _mix(C(136, 76, 42)[None, None], C(92, 52, 32)[None, None], np.clip(0.5 + 0.8 * mid + 0.3 * fine, 0, 1)) * np.ones(S.shape + (3,))
    rcol = _mix(rcol, C(60, 40, 30), deep * 0.8)
    rcol = _mix(rcol, C(146, 88, 52), sstep(0.4, 0.9, fine) * (1 - deep) * 0.25)        # bright orange flakes
    col = _mix(zinc, rcol, rust)
    # streaks down the slope: from nail lines and random spots, dark brown, running in the troughs
    streaks = np.zeros(S.shape)
    nail_t = [SH_F - z for z in (Z_FASC - TB - 0.045, 0.0, -0.748 + 0.045)]
    srcs = []
    for tn in nail_t:
        xs = [CREST0 + CORR_P * i - x0 for i in range(-1, 20)]
        srcs += [(x, tn) for x in xs if 0.02 < x < 0.74]
    srcs += [(rng.uniform(0.02, 0.74), rng.uniform(0.0, 1.3)) for _ in range(26)]
    for (sx, st) in srcs:
        ln = rng.uniform(0.10, 0.55); wd = rng.uniform(0.004, 0.012)
        dx = S - sx - 0.006 * np.sin((Tt - st) * 9 + sx * 20); dt = Tt - st
        m = np.exp(-(dx / (wd * (1 + 1.5 * np.clip(dt / ln, 0, 1)))) ** 2) * sstep(-0.005, 0.01, dt) * np.exp(-np.clip(dt, 0, None) / ln)
        streaks = np.maximum(streaks, m * rng.uniform(0.5, 1.0))
    # water runs along the troughs
    trough = sstep(-0.3, -0.9, ph) * sstep(0.1, 0.6, _n2(S, Tt, 1.0, sd + 5, 40.0, 1.2, octaves=2))
    streaks = np.maximum(streaks, trough * 0.6 * sstep(0.1, 0.6, Tt / lng))
    col = _mix(col, C(70, 36, 20), np.clip(streaks, 0, 1) * 0.75)
    # nail spots: rust blooms round the washers
    for (sx, st) in srcs[:len(srcs) - 26]:
        d = np.sqrt((S - sx) ** 2 + (Tt - st) ** 2)
        col = _mix(col, C(84, 42, 22), np.exp(-(d / 0.016) ** 2) * 0.8)
    Hm = 0.00025 * rust * (0.6 * fine + 0.4 * mid) + 0.0003 * deep * fine
    metal = _mix(np.full(S.shape, 0.75), np.full(S.shape, 0.05), np.clip(rust + streaks * 0.5, 0, 1))
    rough = _mix(np.full(S.shape, 0.48) + 0.1 * mid, np.full(S.shape, 0.86) + 0.06 * fine, np.clip(rust + streaks * 0.5, 0, 1))
    return col, Hm, metal, rough

def bake_metal(out):
    from textures import save
    W, H = METAL_PX
    col = np.zeros((H, W, 3)); Hm = np.zeros((H, W)); met = np.zeros((H, W)); rough = np.ones((H, W)); ao = np.ones((H, W))
    rng = np.random.default_rng(600)
    def region(reg):
        u0, v0, u1, v1 = reg
        c0, c1, r0, r1 = int(round(u0 * W)), int(round(u1 * W)), int(round(v0 * H)), int(round(v1 * H))
        s = (np.arange(c0, c1) + 0.5 - c0) / (c1 - c0); t = (np.arange(r0, r1) + 0.5 - r0) / (r1 - r0)
        Sg, Tg = np.meshgrid(s, t)
        return (slice(r0, r1), slice(c0, c1)), Sg, Tg
    for k in range(2):
        sl, Sg, Tg = region(MET_ROOF[k])
        c, h, m, r = _roof_sheet_tex(Sg * SH_W, Tg * (SH_F - SH_B), k, rng)
        col[sl], Hm[sl], met[sl], rough[sl] = c, h, m, r
    # rusty black iron (battens, hook, eye, nails): 0.16 m per region
    sl, Sg, Tg = region(MET_IRON)
    X, Y = Sg * 0.16, Tg * 0.16
    n1 = _n2(X, Y, 1.0, 610, 60, 60, octaves=4); n2 = _n2(X, Y, 1.0, 611, 400, 400, octaves=2)
    rr = sstep(0.0, 0.5, n1 + 0.3 * n2)
    c = _mix(C(38, 34, 31)[None, None] * np.ones(X.shape + (3,)), C(112, 58, 30), rr * 0.85)
    c = _mix(c, C(150, 86, 42), sstep(0.4, 0.8, n2) * rr * 0.6)
    col[sl] = c; Hm[sl] = 0.0002 * rr * n2; met[sl] = 0.55 * (1 - rr); rough[sl] = 0.55 + 0.4 * rr
    # oiled harness leather (hinge straps): dark brown, cracked, scuffed lighter at the edges
    sl, Sg, Tg = region(MET_LEATHER)
    X, Y = Sg * 0.10, Tg * 0.15
    n1 = _n2(X, Y, 1.0, 620, 40, 40, octaves=4); n2 = _n2(X, Y, 1.0, 621, 700, 700, octaves=2)
    cr = sstep(0.55, 0.62, np.abs(_n2(X, Y, 1.0, 622, 120, 60, octaves=2))) * 0.0
    crack = sstep(0.025, 0.0, np.abs(_n2(X, Y, 1.0, 623, 90, 70, octaves=2)))
    edge = sstep(0.06, 0.0, np.minimum(np.minimum(Sg % 0.5, 0.5 - Sg % 0.5) * 2, np.minimum(Tg, 1 - Tg)))
    c = _mix(C(34, 25, 20)[None, None] * np.ones(X.shape + (3,)), C(62, 44, 33), np.clip(0.5 + 0.6 * n1, 0, 1))
    c = _mix(c, C(96, 76, 60), edge * 0.35); c = _mix(c, C(28, 18, 12), crack * 0.7)
    c = c * (1 + 0.06 * n2)[..., None]
    col[sl] = c; Hm[sl] = 0.0002 * n1 - 0.00025 * crack; met[sl] = 0.0; rough[sl] = 0.62 + 0.15 * n2 + 0.15 * edge
    # galvanised underside: grey zinc, white rust, a few rust runs at the laps
    sl, Sg, Tg = region(MET_ZINC)
    X, Y = Sg * SH_W, Tg * (SH_F - SH_B)
    n1 = _n2(X, Y, 1.0, 630, 6, 3, octaves=4); n2 = _n2(X, Y, 1.0, 631, 80, 80, octaves=2)
    c = _mix(C(118, 122, 124)[None, None] * np.ones(X.shape + (3,)), C(160, 162, 158), np.clip(0.5 + 0.6 * n1, 0, 1))
    c = _mix(c, C(196, 196, 186), sstep(0.35, 0.8, n2) * 0.4)
    rr = sstep(-0.25, 0.25, n1 + 0.3 * sstep(0.85, 1.0, Sg) + 0.2 * Tg) * 0.92          # old sheets: rusted through from below too
    c = _mix(c, _mix(C(104, 60, 36)[None, None] * np.ones(X.shape + (3,)), C(70, 42, 28), np.clip(0.5 + 0.8 * n2, 0, 1)), rr)
    col[sl] = c; Hm[sl] = 0.0001 * n2; met[sl] = 0.7 * (1 - rr); rough[sl] = 0.5 + 0.35 * rr
    # nail heads / washers: hammered rusty iron disc, darker rim
    sl, Sg, Tg = region(MET_NAIL)
    d = np.sqrt((Sg - 0.5) ** 2 + (Tg - 0.5) ** 2) / 0.45
    n1 = _n2(Sg, Tg, 1.0, 640, 30, 30, octaves=3)
    c = _mix(C(96, 58, 34)[None, None] * np.ones(Sg.shape + (3,)), C(52, 40, 34), np.clip(0.5 + 0.7 * n1, 0, 1))
    c = _mix(c, C(132, 74, 38), sstep(0.3, 0.7, n1) * 0.5)
    col[sl] = c * (1 - 0.25 * sstep(0.7, 1.0, d))[..., None]; Hm[sl] = 0.0003 * n1; met[sl] = 0.25; rough[sl] = 0.7 + 0.2 * n1
    nm = _normal(Hm, 1.6 / H, 1.0)
    return [save(out, "T_Outhouse_Metal_BC.jpg", np.clip(col, 0, 1), q=86), save(out, "T_Outhouse_Metal_N.jpg", nm, q=82),
            save(out, "T_Outhouse_Metal_ORM.jpg", np.dstack([ao, np.clip(rough, 0.05, 1), np.clip(met, 0, 1)]), q=84)]


def bake_decal(out):
    """RGBA decal atlas: rust bleeds, moss, web, screen, catalogue cover / pages, paper, painted cat (LOD3)."""
    from textures import save
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    W, H = DECAL_PX
    rgb = np.zeros((H, W, 3)); A = np.zeros((H, W))
    rng = np.random.default_rng(700)
    def region(reg):
        u0, v0, u1, v1 = reg
        c0, c1, r0, r1 = int(round(u0 * W)), int(round(u1 * W)), int(round(v0 * H)), int(round(v1 * H))
        s = (np.arange(c0, c1) + 0.5 - c0) / (c1 - c0); t = (np.arange(r0, r1) + 0.5 - r0) / (r1 - r0)
        Sg, Tg = np.meshgrid(s, t)
        return (slice(r0, r1), slice(c0, c1)), Sg, Tg, (c0, r0, c1, r1)
    # ---- rust bleeds under nail heads (head at 25 % from the top, run downward = +t)
    for i, reg in enumerate(DEC_RUST):
        sl, S_, T_, _ = region(reg)
        X = (S_ - 0.5) * 0.030; Y = (T_ - 0.25) * 0.075              # metres, +Y down the wall
        d = np.sqrt(X ** 2 + Y ** 2)
        hr = 0.0036 if i < 3 else 0.0022
        head = sstep(hr, hr * 0.75, d)
        n1 = _n2(X, Y, 1.0, 710 + i, 400, 400, octaves=3)
        halo = np.exp(-(d / (hr * (1.6 + 0.3 * (i % 3)))) ** 2) * (0.75 + 0.25 * n1)
        ln = (0.020, 0.040, 0.055, 0.008)[i]
        wd = 0.0018 + 0.003 * np.clip(Y / max(ln, 1e-3), 0, 1)
        run = np.exp(-((X - 0.0012 * np.sin(Y * 300 + i)) / wd) ** 2) * sstep(-0.001, 0.003, Y) * np.exp(-np.clip(Y, 0, None) / ln)
        run *= 0.7 + 0.3 * sstep(-0.5, 0.5, _n2(X, Y, 1.0, 720 + i, 60, 600))
        a = np.clip(np.maximum(halo * 0.5, run * 0.42), 0, 1)
        c = _mix(C(92, 66, 48)[None, None] * np.ones(X.shape + (3,)), C(118, 86, 60), np.clip(0.5 + 0.5 * n1, 0, 1))
        hc = _mix(C(44, 40, 37)[None, None] * np.ones(X.shape + (3,)), C(88, 76, 64), np.clip(0.4 + 0.6 * n1, 0, 1))
        hc = hc * (1 + 0.35 * np.clip(-(X + Y) / hr, -1, 1) * head)[..., None]          # hammered head catches light top-left
        rgb[sl] = _mix(c, hc, head); A[sl] = np.maximum(a, head) * sstep(0.0, 0.08, np.minimum(np.minimum(S_, 1 - S_), np.minimum(T_, 1 - T_)))
    # ---- moss tufts (bottom edge of the sprite sits on the wood)
    for i, reg in enumerate(DEC_MOSS):
        sl, S_, T_, _ = region(reg)
        n1 = _n2(S_, T_, 1.0, 730 + i, 9, 9, octaves=5); n2 = _n2(S_, T_, 1.0, 732 + i, 60, 60, octaves=2)
        shape = (1 - ((S_ - 0.5) / 0.48) ** 2) * sstep(0.0, 0.35, T_) * (1.0 - 0.75 * (1 - T_) ** 2)
        m = sstep(0.12, 0.35, shape + 0.45 * n1)
        c = _mix(C(58, 74, 30)[None, None] * np.ones(S_.shape + (3,)), C(118, 128, 52), np.clip(0.5 + 0.8 * n2, 0, 1))
        c = _mix(c, C(40, 46, 24), sstep(0.3, 0.0, n1) * 0.6)
        rgb[sl] = c; A[sl] = m * (0.75 + 0.25 * n2)
    # ---- spider web: radial threads + a ragged spiral from a hub near the room corner, dusty
    sl, S_, T_, box = region(DEC_WEB)
    im = Image.new("L", (1024, 1024), 0); dr = ImageDraw.Draw(im)
    hub = np.array([800.0, 260.0])
    for k in range(17):
        ang = np.deg2rad(95 + k * 11.5 + rng.uniform(-4, 4)); L = rng.uniform(500, 1100)
        p1 = hub + L * np.array([np.cos(ang), np.sin(ang)])
        dr.line([tuple(hub), tuple(p1)], fill=int(rng.uniform(150, 230)), width=2)
    for k in range(260):
        a0 = np.deg2rad(95 + rng.uniform(0, 190)); rr = 30 + k * 2.6 + rng.uniform(-8, 8); da = np.deg2rad(rng.uniform(6, 16))
        p0 = hub + rr * np.array([np.cos(a0), np.sin(a0)]); p1 = hub + (rr + rng.uniform(-6, 10)) * np.array([np.cos(a0 + da), np.sin(a0 + da)])
        dr.line([tuple(p0), tuple(p1)], fill=int(rng.uniform(90, 200)), width=1)
    for k in range(40):     # loose sagging strands and dust clumps
        p0 = rng.uniform(0, 1024, 2); p1 = p0 + rng.uniform(-300, 300, 2)
        dr.line([tuple(p0), tuple(p1)], fill=int(rng.uniform(60, 140)), width=1)
        c = rng.uniform(0, 1024, 2); rr = rng.uniform(2, 7); dr.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], fill=int(rng.uniform(120, 220)))
    web = np.asarray(im.filter(ImageFilter.GaussianBlur(0.8)).resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), float) / 255.0
    rgb[sl] = C(214, 210, 200); A[sl] = np.clip(web * 1.6, 0, 0.95)
    # ---- insect screen (galvanised wire, a little rust and dust)
    sl, S_, T_, box = region(DEC_SCREEN)
    px = (np.arange(box[2] - box[0])[None, :] % 4 == 0) | (np.arange(box[3] - box[1])[:, None] % 4 == 0)
    n1 = _n2(S_, T_, 1.0, 750, 6, 6, octaves=3)
    rgb[sl] = _mix(C(96, 98, 96)[None, None] * np.ones(S_.shape + (3,)), C(120, 70, 40), sstep(0.2, 0.6, n1))
    A[sl] = np.where(px, 0.92, 0.10 + 0.12 * sstep(0.0, 0.5, n1))
    # ---- catalogue cover
    sl, S_, T_, box = region(DEC_COVER)
    cw, ch = box[2] - box[0], box[3] - box[1]
    sc = 4; im = Image.new("RGB", (cw * sc, ch * sc), (222, 208, 170)); dr = ImageDraw.Draw(im)
    def font(name, px): return ImageFont.truetype(name, px)
    SERB = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"; SANB = "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"
    SAN = "/usr/share/fonts/truetype/freefont/FreeSans.ttf"
    Wc, Hc = cw * sc, ch * sc
    dr.rectangle([0, 0, Wc, int(Hc * 0.25)], fill=(150, 40, 34))
    def ctext(y, txt, f, fill):
        w = dr.textlength(txt, font=f); dr.text(((Wc - w) / 2, y), txt, font=f, fill=fill)
    ctext(int(Hc * 0.035), "TRI-PARISH", font(SERB, int(Wc * 0.135)), (240, 226, 196))
    ctext(int(Hc * 0.135), "MERCANTILE CO.", font(SANB, int(Wc * 0.085)), (240, 226, 196))
    ctext(int(Hc * 0.27), "FALL & WINTER  1961-62", font(SANB, int(Wc * 0.07)), (40, 36, 34))
    # illustration panel: farmhouse, oak and a pickup under a big sun, in two-colour print
    x0, y0, x1, y1 = int(Wc * 0.08), int(Hc * 0.36), int(Wc * 0.92), int(Hc * 0.80)
    dr.rectangle([x0, y0, x1, y1], fill=(118, 160, 176))
    dr.rectangle([x0, int(y0 + (y1 - y0) * 0.66), x1, y1], fill=(120, 140, 70))
    sx, sy, sr = int(x0 + (x1 - x0) * 0.75), int(y0 + (y1 - y0) * 0.25), int((x1 - x0) * 0.11)
    dr.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(236, 196, 90))
    hx0, hy0 = int(x0 + (x1 - x0) * 0.12), int(y0 + (y1 - y0) * 0.42)
    hw_, hh_ = int((x1 - x0) * 0.42), int((y1 - y0) * 0.30)
    dr.rectangle([hx0, hy0, hx0 + hw_, hy0 + hh_], fill=(236, 228, 210))
    dr.polygon([(hx0 - 12, hy0), (hx0 + hw_ // 2, hy0 - int(hh_ * 0.6)), (hx0 + hw_ + 12, hy0)], fill=(150, 40, 34))
    for wx in (0.15, 0.62):
        dr.rectangle([hx0 + int(hw_ * wx), hy0 + int(hh_ * 0.25), hx0 + int(hw_ * (wx + 0.2)), hy0 + int(hh_ * 0.6)], fill=(60, 70, 80))
    tx = int(x0 + (x1 - x0) * 0.72)
    dr.rectangle([tx - 8, int(y0 + (y1 - y0) * 0.45), tx + 8, int(y0 + (y1 - y0) * 0.72)], fill=(80, 60, 40))
    dr.ellipse([tx - 70, int(y0 + (y1 - y0) * 0.22), tx + 70, int(y0 + (y1 - y0) * 0.55)], fill=(60, 96, 50))
    ctext(int(Hc * 0.83), "EVERYTHING FOR FARM & HOME", font(SANB, int(Wc * 0.058)), (40, 36, 34))
    ctext(int(Hc * 0.885), "Catalog No. 62  -  Houma, Louisiana", font(SAN, int(Wc * 0.05)), (60, 54, 50))
    ctext(int(Hc * 0.935), "PRICES GOOD THRU MARCH 1962", font(SAN, int(Wc * 0.045)), (60, 54, 50))
    cov = np.asarray(im.resize((cw, ch), Image.LANCZOS), float) / 255.0
    n1 = _n2(S_, T_, 1.0, 760, 5, 5, octaves=4); n2 = _n2(S_, T_, 1.0, 761, 60, 60, octaves=2)
    cov = cov * (0.86 + 0.10 * n1)[..., None]
    cov = _mix(cov, C(196, 170, 120), sstep(0.2, 0.7, n1) * 0.35)                           # water / sun stains
    cov = _mix(cov, C(230, 220, 196), sstep(0.65, 0.0, S_) * 0.25)                          # sun-faded left side
    crease = sstep(0.012, 0.0, np.abs(T_ - 0.58 - 0.08 * S_)) * 0.25 + sstep(0.01, 0.0, np.abs(S_ - 0.85 + 0.2 * T_)) * 0.2
    cov = cov * (1 - crease)[..., None]
    cov = _mix(cov, C(120, 100, 76), sstep(0.15, 0.0, np.minimum(np.minimum(S_, 1 - S_), np.minimum(T_, 1 - T_))) * 0.35)   # handled edges
    hole = sstep(0.035, 0.02, np.sqrt((S_ - 0.5) ** 2 + ((T_ - 0.045) * ch / cw) ** 2))
    tear = (T_ < 0.05 + 0.06 * sstep(0.62, 0.98, S_) + 0.01 * n2) & (S_ > 0.6)
    cov = _mix(cov, C(30, 26, 22), hole); cov[tear] = cov[tear] * 0.55 + C(200, 186, 150) * 0.45
    rgb[sl] = cov; A[sl] = 1.0
    # ---- page edges (lines along t), back cover / cardboard, toilet paper
    sl, S_, T_, _ = region(DEC_PAGES)
    pg = 0.5 + 0.5 * np.sin(S_ * 2 * np.pi * 34 + 2 * _n2(S_, T_, 1.0, 770, 8, 3))
    n1 = _n2(S_, T_, 1.0, 771, 4, 6, octaves=3)
    rgb[sl] = _mix(C(214, 200, 168)[None, None] * np.ones(S_.shape + (3,)), C(170, 150, 116), np.clip(0.3 * pg + 0.5 * sstep(0.0, 0.6, n1), 0, 1)); A[sl] = 1.0
    sl, S_, T_, _ = region(DEC_BACK)
    n1 = _n2(S_, T_, 1.0, 780, 6, 6, octaves=4)
    rgb[sl] = _mix(C(150, 126, 94)[None, None] * np.ones(S_.shape + (3,)), C(112, 92, 66), np.clip(0.5 + 0.7 * n1, 0, 1)); A[sl] = 1.0
    sl, S_, T_, _ = region(DEC_PAPER)
    n1 = _n2(S_, T_, 1.0, 790, 5, 5, octaves=3); emb = 0.5 + 0.5 * np.sin(S_ * 160) * np.sin(T_ * 640)
    rgb[sl] = (C(226, 222, 206)[None, None] * (0.95 + 0.04 * n1 + 0.02 * emb)[..., None]); A[sl] = 1.0
    # ---- painted cat + star (LOD3 door decal): the same outlines as the cut, dark interior
    sl, S_, T_, box = region(DEC_CAT)
    cw = box[2] - box[0]; sc = 4
    im = Image.new("L", (cw * sc, cw * sc), 0); dr = ImageDraw.Draw(im)
    # decal quad spans x in [CAT_C.x - 0.13, STAR_C.x + 0.07], y = CAT_C.y +- 0.15
    qx0, qx1, qy0, qy1 = CAT_DECAL
    for P in (cat_head(*CAT_C, CAT_W), star(*STAR_C, STAR_R, STAR_ROT)):
        dr.polygon([((x - qx0) / (qx1 - qx0) * cw * sc, (qy1 - y) / (qy1 - qy0) * cw * sc) for x, y in P], fill=255)
    m = np.asarray(im.resize((cw, cw), Image.LANCZOS), float) / 255.0
    rgb[sl] = C(14, 12, 11); A[sl] = m
    return [save(out, "T_Outhouse_Decal_BC.png", np.clip(rgb, 0, 1), alpha=np.clip(A, 0, 1))]

CAT_DECAL = (CAT_C[0] - 0.125, STAR_C[0] + 0.075, CAT_C[1] - 0.15, CAT_C[1] + 0.15)   # x0, x1, y0, y1 (door face)

def make_textures(out):
    return bake_wood(out) + bake_metal(out) + bake_decal(out)


# =================================================================== materials
MATS = {
    "M_Outhouse_Wood": dict(bc="T_Outhouse_Wood_BC.jpg", n="T_Outhouse_Wood_N.jpg", orm="T_Outhouse_Wood_ORM.jpg", mr="T_Outhouse_Wood_ORM.jpg",
                            ao="T_Outhouse_Wood_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=2.2),
    "M_Outhouse_WoodIn": dict(bc="T_Outhouse_Wood_BC.jpg", n="T_Outhouse_Wood_N.jpg", orm="T_Outhouse_Wood_ORM.jpg", mr="T_Outhouse_Wood_ORM.jpg",
                              ao="T_Outhouse_Wood_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.2, color=(0.125, 0.115, 0.105)),
    "M_Outhouse_Metal": dict(bc="T_Outhouse_Metal_BC.jpg", n="T_Outhouse_Metal_N.jpg", orm="T_Outhouse_Metal_ORM.jpg", mr="T_Outhouse_Metal_ORM.jpg",
                             tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Outhouse_Decal": dict(bc="T_Outhouse_Decal_BC.png", tile=1.0, rough=0.9, metal=0.0, blend=True),
    "M_Outhouse_Card": dict(bc="T_Outhouse_Decal_BC.png", tile=1.0, rough=0.9, metal=0.0, blend=True, double=True),
    "M_Outhouse_Props": dict(bc="T_Outhouse_Decal_BC.png", tile=1.0, rough=0.88, metal=0.0),
    "M_Outhouse_Void": dict(color=(0.006, 0.005, 0.005), rough=1.0, metal=0.0),
}


# =================================================================== registration
# =================================================================== LOD1..3
TB_PIV = (OPEN_X1 + 0.030, 1.120, HD)      # TurnButton pivot (its nail)
PIVOTS["TurnButton"] = TB_PIV

def _quad(mb, P4, n, UV4, col=None):
    mb.add(np.asarray(P4, float), np.tile(np.asarray(n, float), (4, 1)), np.asarray(UV4, float),
           None if col is None else np.tile(np.asarray(col, float), (4, 1)), [(0, 1, 2), (0, 2, 3)])

def wbox(mb, lo, hi, grain, rng, tint=(1, 1, 1), skip=()):
    """Plain sawn box (12 tris) in the wood atlas: long faces in a board lane (grain along atlas v), end grain at the ends."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); ext = hi - lo
    lane = int(rng.integers(N_LANES)); L = ext[grain]
    voff = rng.uniform(0.02, max(0.03, WOOD_MV - L - 0.04))
    tint = np.clip(np.asarray(tint, float), 0, 1)
    for ax in range(3):
        for sd in (0, 1):
            if (ax, sd) in skip: continue
            o = [a for a in range(3) if a != ax]
            P = []
            for (i, j) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p_ = np.zeros(3); p_[ax] = (lo, hi)[sd][ax]; p_[o[0]] = (lo, hi)[i][o[0]]; p_[o[1]] = (lo, hi)[j][o[1]]; P.append(p_)
            P = np.array(P); n = np.zeros(3); n[ax] = 1.0 if sd else -1.0
            if ax == grain:
                a, b = P[:, o[0]] - lo[o[0]], P[:, o[1]] - lo[o[1]]
                UV = np.c_[(EG_U0 + 0.012 + np.minimum(a, 0.08)) / WOOD_MU, (0.03 + np.minimum(b, 0.9)) / WOOD_MV]
            else:
                acr = [a for a in o if a != grain][0]; e = max(ext[acr], 1e-6)
                k = min(1.0, (LANE_W - 2 * LANE_M - 0.002) / e)
                uo = LANE_M + rng.uniform(0, max(0.0, LANE_W - 2 * LANE_M - e * k))
                UV = np.c_[(lane * LANE_W + uo + (P[:, acr] - lo[acr]) * k) / WOOD_MU, (voff + P[:, grain] - lo[grain]) / WOOD_MV]
            _quad(mb, P, n, UV, tint)

def wall_uv(wall, u, v, inner=False):
    """Planar 'impostor' mapping of a whole wall onto the 5 board lanes (LOD2/3): the lane edge bands draw the gaps."""
    a, b = WALL_U[wall]; vo = {"Front": 0.02, "Back": 0.11, "Left": 0.06, "Right": 0.15}[wall] + (0.04 if inner else 0.0)
    uu = (np.asarray(u, float) - a) / (b - a) * (N_LANES * LANE_W)
    if wall in ("Back", "Right"): uu = N_LANES * LANE_W - uu
    return np.c_[np.ravel(uu) / WOOD_MU, (vo + np.ravel(v)) / WOOD_MV]

def wall_panel(mb, wall, u0, u1, v0, top, inner=False, rows=(0.30,), tint=(0.95, 0.93, 0.90)):
    """Flat wall face from u0..u1, bottom v0 to top(u) (linear), w = TB outside / 0 inside, damp rows at the bottom."""
    F = WALLF[wall]; w = 0.0 if inner else TB
    vs = [v0] + [r for r in rows if r > v0 + 0.02]
    t0, t1 = float(top(u0)), float(top(u1))
    UU = np.array([[u0, u1]] * (len(vs) + 1)); VV = np.array([[v, v] for v in vs] + [[t0, t1]])
    P = F.P(UU, VV, np.full(UU.shape, w)).reshape(-1, 3)
    N = np.tile(F.W * (-1 if inner else 1), (len(P), 1))
    f = 1 - sstep(0.095, 0.30, P[:, 1])
    C_ = np.asarray(tint, float)[None] * (1 - 0.5 * f[:, None]) + np.array([0.33, 0.36, 0.24])[None] * 0.5 * f[:, None]
    if inner: C_ = np.tile(INT_TINT, (len(P), 1))
    (mb.bk() if inner else mb).quads(P, N, wall_uv(wall, UU, VV, inner), C_, len(vs) + 1, 2)

def strip_back(mb, F, p, wall):
    """Back face (w = 0) of a LOD1 face strip."""
    vb, vt = piece_ends(p, wall); sk = skin_of(p)
    u0, u1 = p.u0 - 0.0025, p.u1 + 0.0025
    UU = np.array([[u0, u1]] * 2); VV = np.array([[float(vb(u0)), float(vb(u1))], [float(vt(u0)), float(vt(u1))]])
    P = F.P(UU, VV, np.zeros(UU.shape)).reshape(-1, 3)
    mb.bk().quads(P, np.tile(-F.W, (4, 1)), sk.face(UU, VV, back=True), sk.col(P, None, back=True), 2, 2)

def door_cols():
    """Door slab split into 4 columns so each cutout crosses one column edge (rect_minus): real holes at LOD2."""
    xs = [DOOR_X0, CAT_C[0], 0.040, STAR_C[0], DOOR_X1]
    return [(xs[i], xs[i + 1]) for i in range(4)]

def door_slab(mb, n_arc=2):
    """LOD2 door: a 22 mm slab with the cat and the star cut through (front, back and the cut walls)."""
    Fo, _ = door_frames()
    cat = cat_head(*CAT_C, CAT_W, n_arc=n_arc); st = star(*STAR_C, STAR_R, STAR_ROT)
    for i, (u0, u1) in enumerate(door_cols()):
        sk = Skin(0, LANE_M, 0.40, False, DOOR_X0, DOOR_Y0, DOOR_X1 - DOOR_X0, tint=(0.96, 0.94, 0.91),
                  back_lane=0, back_off=(LANE_M, 0.2), back_tint=INT_TINT)
        hole = cat if i < 2 else st
        res = rect_minus((u0, DOOR_Y0, u1, DOOR_Y1), hole)
        if res is None:
            O = np.array([(u0, DOOR_Y0), (u1, DOOR_Y0), (u1, DOOR_Y1), (u0, DOOR_Y1)]); K = ["E", "L", "E", "L"]
        else: O, K = res
        board_poly(mb, Fo, O, K, sk, c=0.0, c_cut=0.0)

def _leather_quad(x0, x1, ya, yb, s0):
    mb = MB("M_Outhouse_Metal")
    _quad(mb, [(x0, ya, HD + 0.004), (x1, ya, HD + 0.004), (x1, yb, HD + 0.004), (x0, yb, HD + 0.004)], (0, 0, 1),
          reg_uv(MET_LEATHER, np.array([s0, s0 + 0.5, s0 + 0.5, s0]), np.array([0, 0, 1, 1.0])))
    return mb

def lod_walls(q, out):
    L = layout()
    for wall in ("Front", "Back", "Left", "Right"):
        F = WALLF[wall]; r = np.random.default_rng(600 + len(wall))
        mb = MB("M_Outhouse_Wood", inner=WOOD_IN); parts = [mb]
        a, b = WALL_U[wall]; top = lambda u, w_=wall: wall_top(w_, u)
        if q == 3 and wall == "Back": top = lambda u: np.full(np.shape(u), Y_TOP_B + 0.035)   # up into the roof slab
        if q == 3 and wall in ("Left", "Right"): top = lambda u, w_=wall: wall_top(w_, u) + 0.03
        spans = [(a, OPEN_X0), (OPEN_X1, b)] if wall == "Front" else [(a, b)]
        if q == 1:
            for p in L["pieces"]:
                if p.wall == wall: build_piece(mb, F, p, wall, 1)
            for u0, u1 in spans: wall_panel(mb, wall, u0, u1, 0.095, top, inner=True, rows=())
            framing(wall, mb.inner, r)
        else:
            for u0, u1 in spans:
                wall_panel(mb, wall, u0, u1, 0.095, top if (q == 2 or wall != "Front") else (lambda u: np.full(np.shape(u), Y_HDR[1])),
                           rows=(0.30,) if q == 2 else ())
                if q == 2: wall_panel(mb, wall, u0, u1, 0.095, top, inner=True, rows=())
        if wall == "Front" and q == 3:
            for (xa, xb, ya, yb) in ((OPEN_X0, OPEN_X1, DOOR_Y1, Y_HDR[1]), (OPEN_X0, OPEN_X1, 0.095, DOOR_Y0)):
                P = np.array([(xa, ya, HD), (xb, ya, HD), (xb, yb, HD), (xa, yb, HD)])
                _quad(mb, P, (0, 0, 1), wall_uv("Front", P[:, 0], P[:, 1]), (0.92, 0.90, 0.86))
        if q == 3 and wall != "Front":     # dark inside face, seen only when the door is open
            for u0, u1 in spans: wall_panel(mb, wall, u0, u1, 0.095, top, inner=True, rows=())
        if wall == "Front" and q < 3:
            wbox(mb, (-HW, Y_HDR[0], Z_IN), (HW, Y_HDR[1], HD), 0, r, tint=(0.92, 0.90, 0.86))
            wbox(mb, (OPEN_X0, 0.093, Z_IN), (OPEN_X1, DOOR_Y0 - 0.008, HD), 0, r, tint=(0.90, 0.88, 0.84))
        if wall in ("Front", "Back") and q < 3:          # the end grain of the front / back sheathing at the corners
            for sg in (-1, 1):
                x = sg * HW; zs = (Z_IN, HD) if wall == "Front" else (-HD, -Z_IN)
                yt = Y_HDR[1] if wall == "Front" else Y_TOP_B
                P = [(x, 0.095, zs[0]), (x, 0.095, zs[1]), (x, yt, zs[1]), (x, yt, zs[0])]
                _quad(mb, P, (sg, 0, 0), np.array([[EG_U0 + 0.01, 0.05], [EG_U0 + 0.03, 0.05], [EG_U0 + 0.03, 0.95], [EG_U0 + 0.01, 0.95]]) / (WOOD_MU, WOOD_MV), (0.8, 0.78, 0.75))
        if wall == "Front" and q < 3:          # jamb hinge halves
            for (ya, yb) in ((0.300, 0.452), (1.662, 1.814)):
                parts.append(box_mesh((HINGE[0] - 0.062, ya, HD), (HINGE[0], yb, HD + 0.004), reg=MET_LEATHER, scale=0.1) if q == 1 else
                             _leather_quad(HINGE[0] - 0.062, HINGE[0], ya, yb, 0.5))
        if wall == "Back" and q < 3:
            hz0, hz1 = -HD - 0.112, -HD; ya, yb = VENT_V[0] - 0.010, VENT_V[1] + 0.058
            if q == 1: parts += [vent(), spider_web()]
            else: wbox(mb, (-0.150, ya, hz0 - 0.022), (0.150, yb, hz1), 0, r, tint=(0.62, 0.60, 0.56), skip=((1, 0),))
        if q == 1 and wall == "Left": parts += [catalogue()]
        if q == 1 and wall == "Right": parts += [tp_roll()]
        out += tag(_flat(parts), "Wall_" + wall)

def lod_door(q):
    Fo, Fi = door_frames(); r = np.random.default_rng(700 + q)
    mb = MB("M_Outhouse_Wood", inner=WOOD_IN); parts = [mb]
    if q == 1:
        for p in layout()["door"]:
            if p.kind == "poly":
                O, K = p.poly; board_poly(mb, Fo, O, K, skin_of(p), c=0.0, c_cut=0.0)
            else:
                build_piece(mb, Fo, p, "Door", 1); strip_back(mb, Fo, p, "Door")
        for (ya, yb) in LEDGES: wbox(mb.inner, (DOOR_X0 + 0.005, ya, Z_IN - TB), (DOOR_X1 - 0.005, yb, Z_IN), 0, r, tint=INT_TINT)
        a, b, w = brace_geom(); d = nrm(b - a); n2 = np.array([-d[1], d[0]])
        O = np.array([a - n2 * w / 2, a + n2 * w / 2, b + n2 * w / 2, b - n2 * w / 2])
        sk = fskin(r, w, 1.4, tint=INT_TINT); sk.u0 = -O[:, 0].max(); sk.v0 = O[:, 1].min()
        board_poly(mb.inner, Frame((0, 0, Z_IN), (-1, 0, 0), (0, 1, 0), (0, 0, -1)), ccw(O * (-1, 1)), ["L", "E", "L", "E"], sk, c=0.0, c_cut=0.0, back=False)
    elif q == 2:
        door_slab(mb)
    else:
        sk_uv = lambda x, y: np.c_[(LANE_M + np.asarray(x) - DOOR_X0) / WOOD_MU, (0.4 + np.asarray(y) - DOOR_Y0) / WOOD_MV]
        P = np.array([(DOOR_X0, DOOR_Y0, HD), (DOOR_X1, DOOR_Y0, HD), (DOOR_X1, DOOR_Y1, HD), (DOOR_X0, DOOR_Y1, HD)])
        _quad(mb, P, (0, 0, 1), sk_uv(P[:, 0], P[:, 1]), (0.96, 0.94, 0.91))
        dm = MB("M_Outhouse_Decal"); x0, x1, y0, y1 = CAT_DECAL
        _decal(dm, np.array([(x0, y0, HD + 0.0015), (x1, y0, HD + 0.0015), (x1, y1, HD + 0.0015), (x0, y1, HD + 0.0015)]), (0, 0, 1), DEC_CAT)
        parts.append(dm)
    if q < 3:
        hx = 0.252
        wbox(mb, (hx - 0.016, 0.98, HD), (hx + 0.016, 1.23, HD + 0.045), 1, r, tint=(0.56, 0.47, 0.38), skip=((2, 0),))
        for (ya, yb) in ((0.300, 0.452), (1.662, 1.814)):
            parts.append(box_mesh((HINGE[0], ya, HD), (HINGE[0] + 0.078, yb, HD + 0.004), reg=MET_LEATHER, scale=0.1) if q == 1 else
                         _leather_quad(HINGE[0], HINGE[0] + 0.078, ya, yb, 0.0))
    return tag(_flat(parts), "Door")

def lod_roof(q):
    r = np.random.default_rng(800 + q); out = []
    wood = MB("M_Outhouse_Wood")
    if q == 1:
        for k, (x0, reg) in enumerate(SHEETS): out += sheet(k, x0, spw=6, zrows=[SH_F, SH_B], spw_under=6)
        roof_frame(wood, r)
    elif q == 2:
        for k, (x0, reg) in enumerate(SHEETS): out += sheet(k, x0, spw=4, zrows=[SH_F, SH_B], spw_under=4)
        yf = float(y_s(Z_FASC)); yb_ = float(y_s(-0.748))
        wbox(wood, (-0.682, yf - 0.086, Z_FASC - TB), (0.682, yf + 0.004, Z_FASC), 0, r, tint=(0.80, 0.78, 0.74))
        wbox(wood, (-0.682, yb_ - 0.120, -0.770), (0.682, yb_ - 0.02, -0.748), 0, r, tint=(0.80, 0.78, 0.74))
        for sg in (-1, 1):
            for xo, n in ((sg * 0.704, (sg, 0, 0)), (sg * 0.682, (-sg, 0, 0))):
                zf_, zb_ = Z_FASC, -0.770
                P = np.array([(xo, float(y_s(zf_)) - 0.086, zf_), (xo, float(y_s(zb_)) - 0.086, zb_), (xo, float(y_s(zb_)) + 0.004, zb_), (xo, float(y_s(zf_)) + 0.004, zf_)])
                Lz = zf_ - zb_
                _quad(wood, P, n, np.array([[LANE_M, 0.2], [LANE_M, 0.2 + Lz], [LANE_M + 0.09, 0.2 + Lz], [LANE_M + 0.09, 0.2]]) / (WOOD_MU, WOOD_MV),
                      (0.80, 0.78, 0.74) if n[0] == sg else (0.4, 0.38, 0.35))
    else:
        mb = MB("M_Outhouse_Metal")
        Pt = np.array([(-0.703, float(y_s(SH_F)) + CORR_A, SH_F), (0.703, float(y_s(SH_F)) + CORR_A, SH_F),
                       (0.703, float(y_s(SH_B)) + CORR_A, SH_B), (-0.703, float(y_s(SH_B)) + CORR_A, SH_B)])
        _quad(mb, Pt, nrm(np.array([0, 1.0, SLOPE])), reg_uv(MET_ROOF[0], np.array([0, 1, 1, 0.0]), np.array([0, 0, 1, 1.0])))
        Pb = Pt - (0, CORR_A + 0.09, 0)
        um = MB(WOOD_IN)
        _quad(um, Pb[::-1], -nrm(np.array([0, 1.0, SLOPE])), np.array([[0.02, 0.1], [0.02, 1.5], [0.18, 1.5], [0.18, 0.1]]) / (WOOD_MU, WOOD_MV), (0.8, 0.8, 0.8))
        out += [mb, um]
        for (i, j, n) in ((0, 1, (0, 0, 1)), (2, 3, (0, 0, -1)), (3, 0, (-1, 0, 0)), (1, 2, (1, 0, 0))):
            P = np.array([Pt[i] - (0, CORR_A + 0.09, 0), Pt[j] - (0, CORR_A + 0.09, 0), Pt[j], Pt[i]])
            Lx = np.linalg.norm(P[1] - P[0])
            _quad(wood, P, n, np.array([[LANE_M, 0.1], [LANE_M, 0.1 + Lx], [LANE_M + 0.1, 0.1 + Lx], [LANE_M + 0.1, 0.1]]) / (WOOD_MU, WOOD_MV), (0.8, 0.78, 0.74))
    out.append(wood)
    return tag(_flat(out), "Roof")

def lod_interior(q):
    r = np.random.default_rng(900 + q); out = []
    bm = MB("M_Outhouse_Wood", inner=WOOD_IN)          # base: skids + floor (root)
    for x in SKID_X:
        wbox(bm, (x - 0.0475, 0.0, -0.650), (x + 0.0475, Y_SKID, 0.640), 2, r, tint=(0.80, 0.76, 0.70), skip=((1, 0),))
    if q < 3:
        wbox(bm.inner, (-X_IN, Y_SKID, -Z_IN), (X_IN, Y_FLOOR, Z_IN), 0, r, tint=INT_TINT, skip=((1, 0),))
    out += tag(_flat([bm]), None)
    if q == 1:
        out += tag(_flat([seat_lod0(), lid_hinge_fixed()]), "Seat")
        out += tag(_flat(lid_lod0()), "Lid")
    else:
        sm = MB(WOOD_IN); xi = X_IN - ST_D
        if q == 2:
            wbox(sm, (-xi, Y_FLOOR, SEAT_Z1 - 0.03), (xi, Y_SEAT - TB, SEAT_Z1 - 0.008), 0, r, tint=INT_TINT * 1.15, skip=((1, 0),))
            Ft = Frame((0, Y_SEAT - TB, 0), (0, 0, 1), (-1, 0, 0), (0, 1, 0))
            H = ellipse(HOLE_C[1], -HOLE_C[0], HOLE_R[1], HOLE_R[0], 12)
            for (za, zb) in ((SEAT_Z0, SEAT_JOINT - 0.001), (SEAT_JOINT + 0.001, SEAT_Z1)):
                sk = fskin(r, zb - za, 1.0, tint=(1.0, 0.96, 0.90)); sk.u0 = za; sk.v0 = -xi
                O, K = rect_minus((za, -xi, zb, xi), H); board_poly(sm, Ft, O, K, sk, c=0.0, c_cut=0.0, back=False)
            vm = MB("M_Outhouse_Void")
            x0, x1 = -0.13, 0.13; z0, z1 = HOLE_C[1] - 0.135, HOLE_C[1] + 0.135; yv = Y_SEAT - 0.08
            _quad(vm, [(x0, yv, z0), (x1, yv, z0), (x1, yv, z1), (x0, yv, z1)], (0, 1, 0), np.full((4, 2), 0.5))
            out += tag(_flat([sm, vm]), "Seat")
            lm = MB(WOOD_IN)
            wbox(lm, (-LID_W / 2, Y_SEAT, LID_Z0), (LID_W / 2, Y_SEAT + LID_T, LID_Z1), 2, r, tint=(1.0, 0.96, 0.9), skip=((1, 0),))
            out += tag(_flat([lm]), "Lid")
        else:
            P = [(-xi, Y_SEAT, SEAT_Z0), (xi, Y_SEAT, SEAT_Z0), (xi, Y_SEAT, SEAT_Z1), (-xi, Y_SEAT, SEAT_Z1)]
            _quad(sm, P, (0, 1, 0), np.array([[0.02, 0.1], [0.02, 1.0], [0.18, 1.0], [0.18, 0.1]]) / (WOOD_MU, WOOD_MV), (0.9, 0.9, 0.9))
            out += tag(_flat([sm]), "Seat")
            lm = MB(WOOD_IN)
            P = [(-LID_W / 2, Y_SEAT + LID_T, LID_Z0), (LID_W / 2, Y_SEAT + LID_T, LID_Z0), (LID_W / 2, Y_SEAT + LID_T, LID_Z1), (-LID_W / 2, Y_SEAT + LID_T, LID_Z1)]
            _quad(lm, P, (0, 1, 0), np.array([[0.02, 0.1], [0.02, 0.5], [0.18, 0.5], [0.18, 0.1]]) / (WOOD_MU, WOOD_MV), (0.9, 0.9, 0.9))
            out += tag(_flat([lm]), "Lid")
    st = MB("M_Outhouse_Wood")
    wbox(st, (-0.495, 0.046, 0.625), (0.505, 0.090, 0.895), 0, r, tint=(0.92, 0.90, 0.86), skip=((1, 0),))
    if q < 3:
        for x in (-0.36, 0.36): wbox(st, (x - 0.045, 0.0, 0.66), (x + 0.045, 0.046, 0.86), 2, r, tint=(0.62, 0.58, 0.52), skip=((1, 0), (1, 1)))
    out += tag(_flat([st]), "Step")
    tb = MB("M_Outhouse_Wood"); cx, cy, cz = TB_PIV
    if q < 3: wbox(tb, (cx - 0.015, cy - 0.052, HD + 0.0005), (cx + 0.015, cy + 0.052, HD + 0.0185), 1, r, tint=(0.58, 0.51, 0.43), skip=((2, 0),))
    else: _quad(tb, [(cx - 0.011, cy - 0.039, HD + 0.002), (cx + 0.011, cy - 0.039, HD + 0.002), (cx + 0.011, cy + 0.039, HD + 0.002), (cx - 0.011, cy + 0.039, HD + 0.002)],
                (0, 0, 1), np.array([[0.02, 0.1], [0.04, 0.1], [0.04, 0.18], [0.02, 0.18]]) / (WOOD_MU, WOOD_MV), (0.86, 0.82, 0.76))
    out += tag(_flat([tb]), "TurnButton")
    return out

def lod_low(q):
    out = []
    lod_walls(q, out)
    out += lod_door(q)
    out += lod_roof(q)
    out += lod_interior(q)
    return out


# =================================================================== destruction layout, sockets
RHO_WOOD = 480.0          # kg/m3, weathered pine
SHEET_KG = 4.8            # one 0.76 x 1.51 m corrugated sheet (26 gauge)

def _q_from_axes(U, V, W):
    from gltf_writer import _quat_from_matrix
    return _quat_from_matrix(np.c_[U, V, W])

def _captured(fn, *a):
    _STICK_VOL.append([])
    try: fn(*a)
    finally: v = _STICK_VOL.pop()
    return float(sum(v))

_DESTR = None
def destruction():
    """Root extras: one record per breakable panel (node, mass, bounds, pivot, how it hinges or falls) and one row
    per sheathing / door board, so a destruction system can swap a panel for loose boards on a hit."""
    global _DESTR
    if _DESTR is not None: return _DESTR
    L = layout(); boards = []; bvol = {}
    for p in L["pieces"] + L["door"]:
        wall = "Door" if p in L["door"] else p.wall
        F = door_frames()[0] if wall == "Door" else WALLF[wall]
        vb, vt = piece_ends(p, wall); um = (p.u0 + p.u1) / 2
        va, vz = float(vb(um)), float(vt(um)); w = p.u1 - p.u0; l = vz - va
        area = w * l
        if p.kind == "poly": area = abs(area2(p.poly[0]))
        bvol[wall] = bvol.get(wall, 0.0) + area * TB
        c = F.P(um, (va + vz) / 2, TB / 2)
        q = _q_from_axes(F.U, F.V, F.W)
        boards.append(dict(node="Door" if wall == "Door" else "Wall_" + wall,
                           c=[round(float(x), 4) for x in c], q=[round(x, 5) for x in q],
                           wlt=[round(w, 4), round(l, 4), TB], cut=p.kind in ("poly", "split")))
    r = np.random.default_rng(0)
    fr = {w: _captured(framing, w, MB("x"), r) for w in WALLF}
    fr["Front"] += (2 * HW) * (Y_HDR[1] - Y_HDR[0]) * TB + (OPEN_X1 - OPEN_X0) * (DOOR_Y0 - 0.097) * TB
    a_, b_, bw = brace_geom()
    door_extra = 2 * 0.59 * 0.09 * TB + np.linalg.norm(b_ - a_) * bw * TB
    seat_v = _captured(seat_lod0) + 2 * (X_IN - ST_D) * (Y_SEAT - Y_FLOOR) * TB + \
        (2 * (X_IN - ST_D) * (SEAT_Z1 - SEAT_Z0) - np.pi * HOLE_R[0] * HOLE_R[1]) * TB
    lid_v = LID_W * (LID_Z1 - LID_Z0) * LID_T + 2 * 0.15 * 0.024 * 0.02
    roof_v = 4 * 1.50 * ST_W * RAF_H + 3 * 1.32 * 0.089 * PUR_H + 2 * 1.364 * 0.09 * TB + 2 * 1.50 * 0.09 * TB
    base_v = 2 * 0.095 * Y_SKID * 1.29 + 2 * X_IN * 2 * Z_IN * (Y_FLOOR - Y_SKID)
    step_v = 1.0 * 0.27 * 0.044 + 2 * 0.09 * 0.046 * 0.20
    ms = lod0(); bb = {}
    for m in ms:
        k = m.node or AID
        lo, hi = m.P.min(0), m.P.max(0)
        if k in bb: bb[k] = (np.minimum(bb[k][0], lo), np.maximum(bb[k][1], hi))
        else: bb[k] = (lo, hi)
    def rec(node, kg, **kw):
        lo, hi = bb[node]
        d = dict(node=node, mass_kg=round(float(kg), 1), center=[round(float(x), 3) for x in (lo + hi) / 2],
                 size=[round(float(x), 3) for x in hi - lo], pivot=[round(float(x), 4) for x in (PIVOTS.get(node) or (0, 0, 0))])
        d.update(kw); return d
    panels = [
        rec("Wall_Front", (bvol["Front"] + fr["Front"]) * RHO_WOOD, fall=dict(axis=[1, 0, 0], deg=90), children=["Door", "TurnButton"]),
        rec("Wall_Back", (bvol["Back"] + fr["Back"]) * RHO_WOOD, fall=dict(axis=[1, 0, 0], deg=-90)),
        rec("Wall_Left", (bvol["Left"] + fr["Left"]) * RHO_WOOD, fall=dict(axis=[0, 0, 1], deg=90)),
        rec("Wall_Right", (bvol["Right"] + fr["Right"]) * RHO_WOOD, fall=dict(axis=[0, 0, 1], deg=-90)),
        rec("Door", (bvol["Door"] + door_extra) * RHO_WOOD + 0.4, hinge=dict(axis=[0, 1, 0], open_deg=DOOR_OPEN_DEG), parent="Wall_Front"),
        rec("Roof", roof_v * RHO_WOOD + 2 * SHEET_KG, free=True),
        rec("Seat", seat_v * RHO_WOOD, children=["Lid"]),
        rec("Lid", lid_v * RHO_WOOD + 0.1, hinge=dict(axis=[1, 0, 0], open_deg=LID_OPEN_DEG), parent="Seat"),
        rec("Step", step_v * RHO_WOOD, loose=True),
        rec(AID, base_v * RHO_WOOD, static=True),
    ]
    _DESTR = dict(outhouse_destruction=dict(
        version=1, units="m, kg; asset space (+Y up, front +Z); quaternions x,y,z,w",
        note=("panels: one per breakable node. fall: rotate the node about axis (through its pivot, the wall's bottom "
              "outer edge) by deg to drop it outward. hinge: rotate about axis through the pivot by open_deg to open. "
              "boards: sheathing/door boards in their rest pose: c = centre, q = rotation (columns U across, V along "
              "the grain, W out of the face), wlt = width, length, thickness; cut = notched (cutout / split)."),
        total_mass_kg=round(sum(p_["mass_kg"] for p_ in panels), 1), panels=panels, boards=boards))
    return _DESTR

def _sock(name, pos, parent=None, euler=(0, 0, 0)):
    d = dict(name=name, pos=tuple(round(float(x), 5) for x in pos), euler_deg=tuple(euler))
    if parent: d["parent"] = parent
    return d

SOCKETS = {AID: [
    _sock("Door_Handle", (0.252, 1.105, HD + 0.052), "Door"),                       # grip point on the pull bar, +Z out
    _sock("Seat", (0.0, Y_SEAT, -0.20), "Seat"),                                    # sitting point, facing the door (+Z)
    _sock("Interior_Center", (0.0, Y_FLOOR, 0.15)),                                 # floor in front of the seat
    _sock("Entrance", (0.0, 0.0, 1.10), None, (0, 180, 0)),                         # on the ground in front of the step, facing the door (-Z)
    _sock("CatCutout", (CAT_C[0], CAT_C[1], HD), "Door"),                           # centre of the cat cutout, +Z out
    _sock("Lamp_Hook", (0.0, float(y_s(0.0)) - PUR_H - 0.01, 0.0), "Roof"),        # nail under the middle purlin (lantern / interior light)
]}

def build(q):
    ms = lod0() if q == 0 else lod_low(q)
    root = next((m for m in ms if m.node is None), None)
    if root is not None: root.extras = destruction()
    return ms, hulls()

AO = {AID: dict(floor=False, refine=0.0, radius=1.3, strength=1.0)}
_DESC = ("Rural outhouse, 1.1 x 1.2 m, 2.1 m to the high front eave: 2x4 framed box sheathed in weathered, patchwork "
         "butt-jointed vertical boards (every board its own geometry), single-slope corrugated-iron roof falling to the back "
         "with an open vent gap under the front eave, a cat-head and a star cut right through the door, a one-hole bench seat "
         "inside with a hinged lid, screened back vent under a weather hood, toilet paper on a nail and an old mail-order "
         "catalogue. Two timber skids and a loose step board. "
         "NODES (rest pose; the root holds skids + floor): Wall_Front / Wall_Back / Wall_Left / Wall_Right pivot on the bottom "
         "outer edge of the wall (fall outward: Front +90 about X, Back -90 about X, Left +90 about Z, Right -90 about Z); "
         "Door (child of Wall_Front) pivots on the strap-hinge axis at x -0.3075 z 0.6035, opens -100 deg about +Y (swings out); "
         "TurnButton (child of Wall_Front) pivots on its nail, rotate -78 deg about +Z to latch (bar across the door edge); Roof pivots at its centre "
         "(free body); Seat pivots at the floor under the seat box; Lid (child of Seat) hinges on its back edge, opens -96 deg "
         "about +X; Step is a separate loose board. "
         "DESTRUCTIBLE: root extras 'outhouse_destruction' give every panel's mass, bounds, pivot and fall/hinge axis plus a "
         "per-board list (centre, rotation, width/length/thickness) for swapping a panel for loose boards. "
         "Colliders: thin hulls per wall panel, floor, seat, roof slab, step; moving hulls for Door, Lid, Roof. "
         "Sockets: Door_Handle, Seat, Interior_Center, Entrance, CatCutout, Lamp_Hook. "
         "Interior wood uses M_Outhouse_WoodIn (same textures, base colour factor 0.125) so the cutouts read dark by day; "
         "a light at Lamp_Hook shines out through the cat, the star and the board gaps at night.")
REG = {AID: (build, "Architecture", 4, "ground", _DESC)}

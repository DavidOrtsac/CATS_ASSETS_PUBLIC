"""Pet props (owner: pet worker): a mid-century cat feeding bowl and its kibble fill states.

All ids share ONE origin: bottom centre of the bowl's rubber foot ring on the floor (y = 0), +Z front.
Place CatBowl once, then put exactly one fill asset at the SAME transform (or none) and swap it as the
cat eats. STATES lists the order.

Geometry contract between the bowl and the fill: the glazed interior is a lathe of the polyline
_INNER (fixed point count at every LOD). Kibble is placed against B(r) = that polyline evaluated at
r / cos(pi / 48), the inner-most position of the 48-segment faceted LOD0 surface, so no piece pokes
through the glaze; the heap core is pushed 1.5 mm under the glaze wherever there is no kibble.

Textures (all generated here):
  T_Kibble_BC.jpg / _N.jpg / _ORM.jpg   512  pieces: 2x2 tone atlas (two main browns + two variants),
                                              porous baked crumb, pits, toasted flecks; ORM G breaks the sheen.
  T_KibbleHeap_BC.jpg / _N.jpg         1024  tileable top-down render of packed kibble (3 layers, same
                                              shapes and tones), 6.4 cm per repeat, crevices baked dark.
"""
import math, os
from functools import lru_cache
import numpy as np
from core import Mesh, merge, fix_winding, weld_normals, box_uv, Prof, lathe, hull_prism, T, Ry, chain, D
from assets import Lq, put
from materials import lin

# =================================================================== bowl dimensions (metres)
RUB = 0.003                   # black rubber non-slip foot ring
PL_H = 0.022                  # turned walnut plinth
PL_TOP = RUB + PL_H           # 0.025 top of the walnut ledge
PL_RB, PL_RT = 0.0625, 0.0705 # plinth radius at the bottom / top: tapered pedestal, the rim overhangs it
Y_SEAT = PL_TOP - 0.006       # recess floor = ceramic foot bottom
Y0 = Y_SEAT + 0.010           # glazed interior floor (10 mm heavy stoneware base)
RIM_C, RIM_RAD = 0.0723, 0.0043   # rolled rim: centre radius / tube radius
WALL_TOP = 0.0315             # interior wall top (above Y0) where the rim roll starts
RIM_Y = Y0 + WALL_TOP + RIM_RAD   # 0.0648 top of the rim
R_OUT = RIM_C + RIM_RAD       # 0.0766 -> 15.3 cm across the rim
SEG0 = 40                     # LOD0 lathe segments (B() compensates their chord sag)

def _inner_pts():
    """Interior glaze profile (r, h above Y0), r increasing, ending at the rim apex."""
    p = Prof(0, 0).line(0.036, 0, 3).bez((0.050, 0), (0.0615, 0.008), (0.0655, 0.022), 7).line(0.068, WALL_TOP)
    p.arc(RIM_C, WALL_TOP, RIM_RAD, 180, 90, 3)
    return np.array(p.pts())
_INNER = _inner_pts()
R_APEX = RIM_C

def f_in(r):
    """Height of the glaze above Y0 at radius r (exact on the lathe's profile vertices)."""
    return np.interp(r, _INNER[:, 0], _INNER[:, 1], right=1.0)

def bowl_surf(seg):
    """Exact height of the faceted glaze of a `seg`-segment lathe at world x,z. Lathe quads are planar
    trapezoids, so inside the wedge around mid-angle m the surface is the profile evaluated at
    (p . u_m) / cos(pi / seg)."""
    d = 2 * math.pi / seg; c = math.cos(d / 2)
    def S(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        m = (np.floor(np.mod(np.arctan2(x, z), 2 * math.pi) / d) + 0.5) * d
        return Y0 + f_in((x * np.sin(m) + z * np.cos(m)) / c)
    return S

_SURF = {}
def S_lod(q):
    """Glaze surface of the CatBowl LOD q (40 / 26 / 14 segments)."""
    seg = Lq(q, SEG0, 26, 14)
    if seg not in _SURF: _SURF[seg] = bowl_surf(seg)
    return _SURF[seg]

def B(x, z):
    """Glaze height at world x,z on the actual CatBowl LOD0 mesh (faceted, not the smooth profile)."""
    return S_lod(0)(x, z)

def B_true(x, z): return Y0 + f_in(np.hypot(x, z))

def r_wall(h):
    """Interior radius at height h above Y0 (h >= 0)."""
    k = int(np.nonzero(_INNER[:, 1] > 0)[0][0]) - 1  # skip the flat floor so xp is strictly increasing
    return np.interp(h, _INNER[k:, 1], _INNER[k:, 0])

# =================================================================== the bowl
def _ceramic_profile(n):
    """Full ceramic outline: foot -> outer wall -> rolled rim -> interior -> centre. Returns
    (points, index of the glaze line on the outer wall)."""
    p = Prof(0, Y_SEAT).line(0.049, Y_SEAT).arc(0.049, Y_SEAT + 0.0035, 0.0035, -90, 0, max(2, n // 2))
    p.line(0.0525, Y_SEAT + 0.0055)
    p.bez((0.0525, Y_SEAT + 0.011), (0.0745, Y0 + 0.008), (R_OUT, Y0 + WALL_TOP), n)
    ext = p.pts()
    rim = Prof(R_OUT, Y0 + WALL_TOP).arc(RIM_C, Y0 + WALL_TOP, RIM_RAD, 0, 90, 3).pts()[1:]
    inner = [(r, Y0 + h) for r, h in _INNER[::-1]][1:]   # apex is the last rim point
    return ext, rim, inner

def _r_ext_at(y):
    ext, _, _ = _ceramic_profile(24); e = np.array(ext[3:])
    return float(np.interp(y, e[:, 1], e[:, 0]))

R_REC = round(_r_ext_at(PL_TOP) + 0.0015, 4)   # recess in the walnut ledge: 1.5 mm shadow gap
GLAZE_Y = Y0 + 0.0135                          # dipped glaze line on the outside, ~2.3 cm under the rim

def bowl_meshes(q):
    seg = Lq(q, SEG0, 26, 14); n = Lq(q, 6, 4, 3)
    ext, rim, inner = _ceramic_profile(n)
    E = np.array(ext); k = int(np.searchsorted(E[:, 1], GLAZE_Y))
    # split the outer wall at the glaze line; matte stoneware below, teal glaze above
    a, b = E[k - 1], E[k]; t = (GLAZE_Y - a[1]) / (b[1] - a[1]); g = a + (b - a) * t
    matte = [tuple(p) for p in E[:k]] + [tuple(g)]
    th = 0.0004   # glaze thickness: a small rolled edge at the dip line, fading out over the rim
    glaze = [tuple(g), (g[0] + th, g[1] + 0.0006)] + [(r + th, y) for r, y in E[k:]]
    glaze += [(r + th * math.cos(D(90 * (i + 1) / len(rim))), y) for i, (r, y) in enumerate(rim)] + inner
    # the flat glazed floor is its own disc with planar UVs (lathe UVs pinch into a star at the centre)
    kf = next(i for i, (r, y) in enumerate(glaze) if abs(y - Y0) < 1e-9 and r <= 0.0361)
    floor = lathe(glaze[kf:], seg, "M_CeramicTeal", sharp=50); floor.UV = floor.P[:, [0, 2]].copy()
    ms = [lathe(matte, seg, "M_CeramicMatteWhite", sharp=50), lathe(glaze[:kf + 1], seg, "M_CeramicTeal", sharp=50), floor]
    # turned walnut plinth with a recess the foot sits in
    yb = RUB if q < 2 else 0.0
    pl = Prof(0, yb).line(PL_RB - 0.0025, yb).arc(PL_RB - 0.0025, yb + 0.0025, 0.0025, -90, 0, Lq(q, 3, 2, 1))
    pl.line(PL_RT, PL_TOP - 0.004).arc(PL_RT - 0.004, PL_TOP - 0.004, 0.004, 0, 90, Lq(q, 4, 2, 1))
    pl.line(R_REC + 0.0015, PL_TOP).line(R_REC, PL_TOP - 0.0015).line(R_REC, Y_SEAT).line(0, Y_SEAT)
    wal = lathe(pl.pts(), seg, "M_Walnut", sharp=50); box_uv(wal, 0); ms.append(wal)
    if q < 2:   # inlaid brass band, proud by 0.3 mm
        y0, y1 = RUB + 0.0085, RUB + 0.0115
        rs = lambda y: PL_RB + (PL_RT - PL_RB) * (y - RUB - 0.0025) / (PL_TOP - 0.004 - RUB - 0.0025)
        ms.append(lathe([(rs(y0) - 0.0002, y0), (rs(y0) + 0.0003, y0 + 0.0004), (rs(y1) + 0.0003, y1 - 0.0004), (rs(y1) - 0.0002, y1)],
                        seg, "M_Brass", sharp=50))
        rub = Prof(0.043, RUB).line(0.043, 0.001).line(0.044, 0.0).line(0.0585, 0.0).line(0.0595, 0.001).line(0.0595, RUB)
        ms.append(lathe(rub.pts(), Lq(q, 24, 16), "M_PetRubber", sharp=50))
    return ms

def cat_bowl(q):
    hulls = [hull_prism(0, 0, PL_RB, PL_RT, 0, PL_TOP, 12), hull_prism(0, 0, 0.060, R_OUT, PL_TOP, RIM_Y, 12)]
    return bowl_meshes(q), hulls

# =================================================================== kibble pieces
KINDS = ("tri", "disc", "fish")
TONES = 4   # atlas quadrants: 0 medium brown, 1 dark reddish brown, 2 light tan, 3 mid-dark
TONE_P = (0.44, 0.38, 0.08, 0.10)
UV_PER_M = 0.5 / 0.024   # one atlas quadrant = 2.4 cm of kibble surface

# outlines in units of R, CCW. All convex except the fish's tail notch (its caps fan from the nose,
# which sees every other vertex, so the fan never folds).
_OUT = {
    "tri":  [(math.cos(D(90 + 120 * k + sg * 17)), math.sin(D(90 + 120 * k + sg * 17))) for k in range(3) for sg in (-1, 1)],
    "fish": [(1.0, 0.0), (0.0, 0.6), (-0.95, 0.42), (-0.76, 0.0), (-0.95, -0.42), (0.0, -0.6)],   # plump body, shallow tail notch
}

def _outline(kind, R, rng):
    if kind == "disc":
        a0 = rng.uniform(0, 1); P = [(math.cos(2 * math.pi * (i + a0) / 6), math.sin(2 * math.pi * (i + a0) / 6)) for i in range(6)]
    elif kind == "crumb":   # broken fragment: irregular convex pentagon
        ang = np.sort(2 * math.pi * (np.arange(5) + rng.uniform(-0.25, 0.25, 5)) / 5)
        P = [(math.cos(t), math.sin(t)) for t in ang]
    else:
        P = _OUT[kind]
    P = np.array(P, float) * R * (1 + np.clip(rng.normal(0, 0.035, (len(P), 1)), -0.07, 0.07))
    if kind == "fish": P[:, 0] -= 0.05 * R
    area = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if area > 0 else P[::-1]

def _inset(O, d):
    """Offset a CCW polygon inward by d (mitred, miter length capped)."""
    e = np.roll(O, -1, 0) - O; e /= np.linalg.norm(e, axis=1, keepdims=True)
    nin = np.c_[-e[:, 1], e[:, 0]]                      # inward normal of each edge (CCW)
    a, b = np.roll(nin, 1, 0), nin                       # edges meeting at each vertex
    m = a + b; m /= np.linalg.norm(m, axis=1, keepdims=True)
    k = 1 / np.clip(np.einsum("ij,ij->i", m, b), 0.45, 1)
    return O + m * (d * k)[:, None]

def piece_mesh(kind, R, t, rng, tone, squash=(1.0, 1.0)):
    """One extruded, puffed kibble piece in its local frame: flat in XZ, thickness t along Y, centred.
    Three rings (top cap edge inset ~1 mm, equator, bottom cap edge) with authored normals, so every edge
    shades as a full radius and there is no apex anywhere; the caps fan from vertex 0 (6n-4 tris: 32 for n=6).
    The disc ('cushion') has a centre vertex on top, sunk 0.4 mm, for its dimple (34 tris)."""
    O = _outline(kind, R, rng) * np.array(squash); n = len(O)
    Oin = _inset(O, min(0.0011, 0.3 * R))
    h = 0.5 * t
    P = [(x, h, z) for x, z in Oin] + [(x, 0.0, z) for x, z in O] + [(x, -h, z) for x, z in Oin]
    T_, E_, B_ = (lambda i: i % n), (lambda i: n + i % n), (lambda i: 2 * n + i % n)
    I = []
    if kind == "disc":
        P.append((0.0, h - 0.0004, 0.0)); c = 3 * n
        I += [(c, T_(i + 1), T_(i)) for i in range(n)]
    else:
        I += [(T_(0), T_(i + 1), T_(i)) for i in range(1, n - 1)]
    I += [(B_(0), B_(i), B_(i + 1)) for i in range(1, n - 1)]
    for i in range(n):
        j = i + 1
        I += [(T_(i), E_(j), E_(i)), (T_(i), T_(j), E_(j)), (E_(i), B_(j), B_(i)), (E_(i), E_(j), B_(j))]
    P = np.array(P, float)
    # authored normals: caps face almost straight up/down and turn over the ~1 mm radius to horizontal
    # at the equator, so the piece shades as a flat-topped pillow with round edges (no apex highlight)
    out = O - Oin; out /= np.linalg.norm(out, axis=1, keepdims=True)
    N = np.zeros_like(P)
    N[:n] = np.c_[out[:, 0] * 0.2, np.full(n, 0.95), out[:, 1] * 0.2]
    N[n:2 * n] = np.c_[out[:, 0], np.zeros(n), out[:, 1]]
    N[2 * n:3 * n] = np.c_[out[:, 0] * 0.2, np.full(n, -0.95), out[:, 1] * 0.2]
    if kind == "disc": N[3 * n] = (0, 1, 0)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    m = Mesh(P, N, np.zeros((len(P), 2)), I, "M_Kibble")
    # atlas UV: planar top view into the piece's tone quadrant, random offset and rotation
    qu, qv = (tone % 2) * 0.5, (tone // 2) * 0.5
    span = 2 * R * UV_PER_M; a = rng.uniform(0, 2 * math.pi)
    cu = qu + rng.uniform(0.03 + span / 2, 0.47 - span / 2); cv = qv + rng.uniform(0.03 + span / 2, 0.47 - span / 2)
    u = (P[:, 0] * math.cos(a) - P[:, 2] * math.sin(a)) * UV_PER_M; v = (P[:, 0] * math.sin(a) + P[:, 2] * math.cos(a)) * UV_PER_M
    m.UV = np.c_[cu + u, cv + v]
    return m

def _rot_to(nrm):
    """Rotation matrix taking +Y to unit vector nrm."""
    y = np.array([0, 1.0, 0]); n = nrm / np.linalg.norm(nrm); v = np.cross(y, n); s = np.linalg.norm(v); c = float(np.dot(y, n))
    if s < 1e-9: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)

def _axis_rot(ax, ang):
    ax = ax / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def _orient(rng, nrm, jumble):
    """Random yaw, a random tilt (jumble = typical degrees), then align local up with nrm."""
    yaw = np.array([[math.cos(a := rng.uniform(0, 2 * math.pi)), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    tilt = abs(rng.normal(0, jumble));
    if jumble and rng.random() < 0.08: tilt = rng.uniform(55, 80)   # a few on edge, propped by neighbours
    if rng.random() < 0.5 and jumble: yaw = yaw @ np.diag([1, -1, -1])   # upside down
    ax = rng.normal(size=3); ax[1] = 0
    return _rot_to(nrm) @ _axis_rot(ax, D(min(tilt, 85))) @ yaw

def _place(m, Rm, x, z, surf, sink, clear=0.0):
    """Rotate piece m by Rm, put it over (x, z) so its lowest point sits `sink` into surf(x, z),
    then lift it if any vertex is under the glaze (B, the real LOD0 facets) or the floor, so the
    lowest vertex touches the glaze exactly (piece faces stay above it: the glaze is convex)."""
    P = m.P @ Rm.T; N = m.N @ Rm.T
    P[:, 0] += x; P[:, 2] += z
    d = np.min(P[:, 1] - surf(P[:, 0], P[:, 2]))
    P[:, 1] += -sink - d
    inside = np.hypot(P[:, 0], P[:, 2]) < R_APEX
    if inside.any():
        lift = clear - np.min(P[inside, 1] - B(P[inside, 0], P[inside, 2]))
        if lift > 0: P[:, 1] += lift
    if (~inside).any(): P[:, 1] += max(0.0, -np.min(P[~inside, 1]))
    out = m.copy(); out.P, out.N = P, N
    return out

# =================================================================== fill states (height fields)
STATES = {   # fill fraction -> asset shown at the CatBowl transform (None = bowl alone). Step through in this order.
    1.0: "CatKibble_100", 0.8: "CatKibble_80", 0.6: "CatKibble_60", 0.4: "CatKibble_40", 0.2: "CatKibble_20",
    0.0: "CatKibble_Crumbs"}   # or None for a clean empty bowl
STATE_ORDER = ["CatKibble_100", "CatKibble_80", "CatKibble_60", "CatKibble_40", "CatKibble_20", "CatKibble_Crumbs", None]

def _noise(seed, amp, wl):
    rng = np.random.default_rng(seed); comps = []
    for k, (w, a) in enumerate(((wl, 1.0), (wl * 0.55, 0.5), (wl * 0.3, 0.25))):
        for _ in range(3):
            th = rng.uniform(0, 2 * math.pi); comps.append((2 * math.pi / w * math.cos(th), 2 * math.pi / w * math.sin(th), rng.uniform(0, 2 * math.pi), a))
    norm = math.sqrt(sum(c[3] ** 2 for c in comps) / 2)
    return lambda x, z: amp * sum(a * np.sin(kx * x + kz * z + p) for kx, kz, p, a in comps) / norm

def _g(x, z, cx, cz, r): return np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / r ** 2)
def _ss(e0, e1, v): t = np.clip((v - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def _dome(x, z, cx, cz, R, p=1.15): return np.clip(1 - ((x - cx) ** 2 + (z - cz) ** 2) / R ** 2, 0, 1) ** p
def _lip(x, z, cx, cz, r, w): return np.exp(-((np.hypot(x - cx, z - cz) - r) / w) ** 2)

def _fill(state):
    """Kibble top surface F(x, z) (absolute y) for a state. The cat eats from the front (+Z),
    slightly right of centre: crater in the top first, then the front half down to the glaze,
    leaving kibble banked against the back and side walls. Lower states are a thickness over the glaze."""
    if state == 100:
        nz = _noise(11, 0.0015, 0.026)
        return lambda x, z: Y0 + 0.0145 + 0.0285 * _dome(x, z, 0, 0, 0.068, 1.45) + nz(x, z)
    if state == 80:
        nz = _noise(12, 0.0017, 0.024)
        return lambda x, z: (Y0 + 0.0145 + 0.0215 * _dome(x, z, -0.004, -0.014, 0.072, 1.4) - 0.0165 * _g(x, z, 0.010, 0.026, 0.025)
                             + 0.0025 * _lip(x, z, 0.010, 0.026, 0.031, 0.008) + nz(x, z))
    if state == 60:
        nz = _noise(13, 0.0019, 0.022)
        return lambda x, z: (Y0 + 0.0145 + 0.0105 * _dome(x, z, -0.008, -0.022, 0.07) - 0.0045 * z / 0.07
                             - 0.011 * _g(x, z, 0.012, 0.03, 0.03) + 0.0018 * _lip(x, z, 0.012, 0.03, 0.034, 0.009) + nz(x, z))
    if state == 40:
        nz = _noise(14, 0.0012, 0.026)
        def F(x, z):
            r = np.hypot(x, z); back = _ss(0.035, -0.045, z)
            T = (-0.003 + 0.0175 * back + 0.0085 * _ss(0.03, 0.06, r) * (0.5 + 0.5 * back) - 0.0065 * _g(x, z, 0.012, 0.036, 0.028)
                 + 0.003 * _g(x, z, -0.046, 0.016, 0.015) + nz(x, z))
            return np.minimum(B_true(x, z) + T, Y0 + 0.0175 + 0.0095 * back + nz(x + 0.03, z) * 1.5)
        return F
    if state == 20:
        nz = _noise(15, 0.0009, 0.024); ang = _noise(25, 1.0, 0.045)
        def F(x, z):
            r = np.hypot(x, z); w = _ss(0.034, 0.06, r); back = _ss(0.04, -0.05, z)
            T = (-0.004 + w * (0.0175 + 0.004 * ang(x, z)) * (0.5 + 0.5 * back)
                 + 0.0085 * _g(x, z, -0.036, -0.033, 0.015) + 0.0075 * _g(x, z, 0.045, -0.01, 0.013) + nz(x, z))
            return np.minimum(B_true(x, z) + T, Y0 + 0.0125 + 0.0055 * back + 0.005 * (_g(x, z, -0.036, -0.033, 0.018) + _g(x, z, 0.045, -0.01, 0.016)) + nz(x + 0.02, z))
        return F
    return None   # crumbs: no core

RECIPE = {100: 0.0082, 80: 0.0082, 60: 0.0082, 40: 0.0090, 20: 0.0096}   # heap piece spacing (m)
# leftovers on bare glaze: group sizes; 'w' = group sits against the foot of the bank
LOOSE = {100: [], 80: [], 60: [], 40: [3, 2, "w2", 1], 20: [3, 3, 2, 2, "w3", "w2", 1, 1]}
FLOOR_N = {100: 0, 80: 2, 60: 3, 40: 5, 20: 6}
# pushed-out pieces on the floor accumulate as the cat eats (the same pieces stay put across states)
FLOOR = [(14, 0.118), (-38, 0.104), (58, 0.142), (-9, 0.168), (97, 0.112), (-74, 0.15)]

SIZES = {   # kind: (R range m, thickness range m, share)  -> ~9 x 9 x 4.5 mm triangles, 9 x 5 mm cushions, 9 mm fish
    "tri": ((0.0050, 0.0056), (0.0042, 0.0049), 0.42), "disc": ((0.0043, 0.0048), (0.0046, 0.0053), 0.33),
    "fish": ((0.0046, 0.0051), (0.0039, 0.0045), 0.25)}

def _rand_piece(rng, crumb=False):
    if crumb:
        R = rng.uniform(0.0016, 0.0027)
        return "crumb", R, R * rng.uniform(0.8, 1.1), rng.choice(TONES, p=TONE_P)
    kind = rng.choice(KINDS, p=[SIZES[k][2] for k in KINDS])
    return kind, rng.uniform(*SIZES[kind][0]), rng.uniform(*SIZES[kind][1]), rng.choice(TONES, p=TONE_P)

def _poisson(rng, ok, dmin, tries=24000, existing=()):
    pts = list(existing); out = []
    for _ in range(tries):
        x, z = rng.uniform(-R_APEX, R_APEX, 2)
        if x * x + z * z > R_APEX ** 2 or not ok(x, z): continue
        if pts:
            A = np.array(pts)
            if np.min((A[:, 0] - x) ** 2 + (A[:, 1] - z) ** 2) < dmin ** 2: continue
        pts.append((x, z)); out.append((x, z))
    return out

def _clusters(rng, ok, groups, existing, dmin=0.0078):
    """Leftover pieces in small groups: each group starts at a random bare spot (or, for 'wN', right at
    the foot of the bank) and grows by touching neighbours 8-9 mm apart."""
    pts = [tuple(p) for p in existing]; out = []
    def free(x, z, d=dmin):
        if not pts: return True
        A = np.array(pts); return np.min((A[:, 0] - x) ** 2 + (A[:, 1] - z) ** 2) >= d * d
    for gspec in groups:
        wall = isinstance(gspec, str); n = int(gspec[1:]) if wall else gspec
        for _ in range(4000):   # seed
            x, z = rng.uniform(-0.056, 0.056, 2)
            if not ok(x, z) or not free(x, z, 0.016 if not wall else dmin): continue
            if wall and ok(x * 1.12, z * 1.12): continue       # must be the last bare spot before the bank
            break
        else:
            continue
        grp = [(x, z)]; pts.append((x, z))
        for _ in range(n - 1):
            for _ in range(200):
                bx, bz = grp[rng.integers(len(grp))]; a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.0081, 0.0092)
                cx, cz = bx + d * math.cos(a), bz + d * math.sin(a)
                if ok(cx, cz) and free(cx, cz): grp.append((cx, cz)); pts.append((cx, cz)); break
        out += grp
    return out

def _surf_normal(S, x, z, e=0.0015):
    dx = (S(x + e, z) - S(x - e, z)) / (2 * e); dz = (S(x, z + e) - S(x, z - e)) / (2 * e)
    n = np.array([-dx, 1.0, -dz]); return n / np.linalg.norm(n)

@lru_cache(maxsize=None)
def kibble_layout(state):
    """Deterministic piece list for a state: [(mesh, group)] with group 'heap' | 'loose' | 'floor'."""
    rng = np.random.default_rng(1000 + (state if isinstance(state, int) else 7))
    F = _fill(state); items = []
    floor_surf = lambda x, z: np.zeros_like(x)
    def floor_piece(ang, rad, crumb=False):
        kind, R, t, tone = _rand_piece(rng, crumb)
        m = piece_mesh(kind, R, t, rng, tone)
        x, z = rad * math.sin(D(ang)), rad * math.cos(D(ang))
        Rm = _orient(rng, np.array([0, 1.0, 0]), 4)
        return _place(m, Rm, x, z, floor_surf, -0.0)
    if F is not None:
        S = lambda x, z: np.maximum(F(x, z), B(x, z))
        spacing = RECIPE[state]
        def ok(x, z):
            f = F(x, z); h = f - Y0
            return f - B(x, z) > 0.0022 and math.hypot(x, z) < r_wall(min(max(h, 0.0), WALL_TOP)) - 0.0035
        heap = _poisson(rng, ok, spacing)
        for x, z in heap:
            kind, R, t, tone = _rand_piece(rng)
            m = piece_mesh(kind, R, t, rng, tone)
            g = float(F(x, z) - B(x, z))
            Rm = _orient(rng, _surf_normal(S, x, z), 24)
            items.append((_place(m, Rm, x, z, S, rng.uniform(0.25, 0.5) * t * min(1.0, g / 0.006)), "heap"))
        # ring every place where the heap sheet tapers into the glaze (bank feet, holes) with real pieces
        # that overlap the taper, so no sheet edge is ever exposed
        placed = list(heap)
        def edge(x, z):
            g = F(x, z) - B(x, z)
            if np.linalg.norm(_surf_normal(B_true, x, z)[[0, 2]]) > 0.45: return False   # glaze too steep to rest on
            return -0.0016 < g < 0.0026 and math.hypot(x, z) < (0.0635 if state in (40, 20) else 0.058)   # 100-60 meet the wall cleanly
        ring = _poisson(rng, edge, 0.0068, 12000, existing=placed)
        placed += ring
        for x, z in ring:
            kind, R, t, tone = _rand_piece(rng)
            m = piece_mesh(kind, R, t, rng, tone)
            g = float(F(x, z) - B(x, z))
            Rm = _orient(rng, _surf_normal(S, x, z), 16)
            items.append((_place(m, Rm, x, z, S, rng.uniform(0.1, 0.3) * t * float(np.clip(g / 0.004, 0, 1))), "heap"))
        # loose leftovers on the bare glaze: pairs and threes, a few at the foot of the bank, lone strays
        def bare(x, z):
            return F(x, z) - B(x, z) < -0.0016 and math.hypot(x, z) < 0.056
        for x, z in _clusters(rng, bare, LOOSE[state], placed):
            kind, R, t, tone = _rand_piece(rng)
            m = piece_mesh(kind, R, t, rng, tone)
            items.append((_place(m, _orient(rng, _surf_normal(lambda a, b: B_true(a, b), x, z), 7), x, z, B, 0.0), "loose"))
        for ang, rad in FLOOR[:FLOOR_N[state]]:
            items.append((floor_piece(ang, rad), "floor"))
    else:   # crumbs: a few whole pieces and fragments left in the bottom, mostly against the wall
        spots = [(-0.050, -0.026, 0), (-0.018, -0.054, 0), (0.044, -0.034, 0), (0.051, 0.017, 0), (-0.008, 0.012, 0), (0.016, -0.02, 0),
                 (-0.045, -0.032, 1), (-0.041, -0.022, 1), (-0.024, -0.05, 1), (0.04, -0.039, 1), (0.047, -0.026, 1), (0.053, 0.008, 1),
                 (0.002, 0.008, 1), (-0.012, 0.019, 1), (0.025, -0.012, 1), (-0.054, 0.004, 1), (0.03, 0.045, 1), (-0.02, -0.028, 1)]
        for x, z, crumb in spots:
            kind, R, t, tone = _rand_piece(rng, bool(crumb))
            m = piece_mesh(kind, R, t, rng, tone, squash=(1.0, rng.uniform(0.6, 1.0)) if crumb else (1, 1))
            items.append((_place(m, _orient(rng, _surf_normal(lambda a, b: B_true(a, b), x, z), 6), x, z, B, 0.0), "loose"))
        items.append((floor_piece(*FLOOR[0]), "floor"))
        items.append((floor_piece(-30, 0.135, crumb=True), "floor"))
    return items

def heap_mesh(state, q):
    """Height-field core of the heap, clipped exactly to where it lies on or above the glaze of the
    matching CatBowl LOD: along the clip line the sheet tapers to zero thickness and touches the glaze
    (no cut edge, nothing under the ceramic)."""
    F = _fill(state)
    if F is None: return None
    S = S_lod(q)
    nr, ns = Lq(q, 10, 7, 5), Lq(q, 34, 22, 14)
    # outer ring follows the contact line where the kibble meets the wall (found per direction)
    th = 2 * math.pi * np.arange(ns) / ns; rs = np.linspace(R_APEX, 0.0, 600)
    X, Z = np.outer(np.sin(th), rs), np.outer(np.cos(th), rs); G = F(X, Z) - S(X, Z)
    r_out = np.zeros(ns)
    for j in range(ns):
        k = np.nonzero(G[j] > 0)[0]
        if len(k):
            k = k[0]; r_out[j] = rs[k] if k == 0 else rs[k - 1] + (rs[k] - rs[k - 1]) * (-G[j, k - 1]) / (G[j, k] - G[j, k - 1])
    r_out = np.where(r_out > 0.05, r_out, R_APEX)   # only snap rays whose kibble actually reaches the wall
    fr = (np.arange(1, nr + 1) / nr) ** 0.75
    P = [(0.0, 0.0)] + [(fr[i] * r_out[j] * math.sin(th[j]), fr[i] * r_out[j] * math.cos(th[j])) for i in range(nr) for j in range(ns)]
    P = np.array(P); x, z = P[:, 0], P[:, 1]
    g = F(x, z) - S(x, z)
    o = slice(1 + (nr - 1) * ns, None); snap = r_out < R_APEX - 1e-9
    g[o] = np.where(snap, 0.0, g[o])                 # contact-line vertices: exactly on the glaze
    g = np.where(np.abs(g) < 2e-5, 0.0, g)           # no slivers from near-zero thickness
    I = [(0, 1 + (j + 1) % ns, 1 + j) for j in range(ns)]
    for i in range(nr - 1):
        a0, a1 = 1 + i * ns, 1 + (i + 1) * ns
        for j in range(ns):
            j1 = (j + 1) % ns
            A, Bq, C, Dq = a0 + j, a0 + j1, a1 + j1, a1 + j
            # rays of very different length make thin non-convex quads: take the diagonal that keeps
            # both triangles unfolded in plan view
            ar = lambda u, v, w: (P[v, 0] - P[u, 0]) * (P[w, 1] - P[u, 1]) - (P[v, 1] - P[u, 1]) * (P[w, 0] - P[u, 0])
            s1 = np.sign([ar(A, Bq, C), ar(A, C, Dq)])
            I += [(A, Bq, C), (A, C, Dq)] if s1[0] == s1[1] else [(A, Bq, Dq), (Bq, C, Dq)]
    # clip every triangle to g >= 0 (marching triangles); clip points shared per edge
    V = [(P[k, 0], P[k, 1]) for k in range(len(P))]; cut = {}
    def ep(u, v):
        key = (min(u, v), max(u, v))
        if key not in cut:
            t = g[u] / (g[u] - g[v]); cut[key] = len(V); V.append(tuple(P[u] + (P[v] - P[u]) * t))
        return cut[key]
    out = []
    for tri in I:
        ins = [g[k] >= 0 for k in tri]; n_in = sum(ins)
        if n_in == 3: out.append(tri); continue
        if n_in == 0: continue
        r = ins.index(n_in == 1)        # the odd vertex out (inside if 1 in, outside if 2 in)
        a_, b_, c_ = tri[r], tri[(r + 1) % 3], tri[(r + 2) % 3]
        if n_in == 1:
            out.append((a_, ep(a_, b_), ep(a_, c_)))
        else:
            e1, e2 = ep(a_, b_), ep(a_, c_)
            out += [(e1, b_, c_), (e1, c_, e2)]
    V = np.array(V); x, z = V[:, 0], V[:, 1]
    y = np.maximum(F(x, z), S(x, z)); y[len(P):] = S(x[len(P):], z[len(P):])
    y[:len(P)] = np.where(g == 0, S(x[:len(P)], z[:len(P)]), y[:len(P)])
    I = np.array(out, int)
    if not len(I): return None
    W = np.c_[x, y, z]
    e = W[I]; area = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1)
    I = I[area > 2e-10]
    m = Mesh(W, np.tile((0, 1.0, 0), (len(W), 1)), V.copy(), I, "M_KibbleHeap")
    fix_winding(m); weld_normals(m)
    used = np.unique(m.I); remap = -np.ones(len(W), int); remap[used] = np.arange(len(used))
    m.P, m.N, m.UV, m.I = m.P[used], m.N[used], m.UV[used], remap[m.I]
    return m

def _seat(m, q):
    """Re-seat a LOD0-placed piece on the glaze of CatBowl LOD q (coarser lathes sit higher between
    segments): pieces that touch the LOD0 glaze touch this one, none go through it."""
    if q == 0: return m
    P = m.P; k = np.hypot(P[:, 0], P[:, 2]) < R_APEX
    if not k.any(): return m
    g0 = np.min(P[k, 1] - B(P[k, 0], P[k, 2])); gq = np.min(P[k, 1] - S_lod(q)(P[k, 0], P[k, 2]))
    dy = -gq if (g0 < 1e-6 or gq < 0) else 0.0
    if dy == 0.0: return m
    out = m.copy(); out.P = P + np.array([0.0, dy, 0.0]); return out

def kibble(state):
    def build(q):
        items = kibble_layout(state)
        heap = [m for m, g in items if g == "heap"]
        rest = [m for m, g in items if g != "heap"]
        if q == 1:
            heap = heap[::2]
            if state == "crumbs": rest = rest[:6] + rest[6:][::2]   # whole pieces + half the crumbs
        elif q == 2:   # heap mesh + a few pieces at most
            heap = heap[::max(1, len(heap) // 4)][:4] if heap else []
            rest = [m for m, g in items if g == "loose"][::3][:4 if state == "crumbs" else 2]
        ms = [heap_mesh(state, q)] + [_seat(m, q) for m in heap + rest]
        return [m for m in ms if m is not None], []
    return build

def kibble_volume_ml(state, n=200):
    F = _fill(state)
    if F is None: return 0.0
    g = np.linspace(-R_APEX, R_APEX, n); X, Z = np.meshgrid(g, g)
    d = np.clip(F(X, Z) - B_true(X, Z), 0, None) * (np.hypot(X, Z) < R_APEX)
    return float(d.sum() * (g[1] - g[0]) ** 2 * 1e6)

# =================================================================== textures
KIB_TONES = [(134, 84, 46), (92, 52, 30), (158, 106, 60), (112, 68, 37)]   # sRGB

def _poly_sdf(X, Y, P):
    """Exact signed distance (negative inside) from points to a closed polygon P (n,2)."""
    d = np.full(X.shape, np.inf); inside = np.zeros(X.shape, bool)
    for i in range(len(P)):
        ax, ay = P[i]; bx, by = P[(i + 1) % len(P)]
        ex, ey = bx - ax, by - ay; wx, wy = X - ax, Y - ay
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, np.hypot(wx - t * ex, wy - t * ey))
        inside ^= ((ay > Y) != (by > Y)) & (X < ax + (Y - ay) * ex / (ey + 1e-12))
    return np.where(inside, -d, d)

def make_textures(out_dir):
    import textures as tx
    os.makedirs(out_dir, exist_ok=True)
    files = []
    # ---- pieces: 2x2 tone atlas, porous baked crumb
    n = 512; q = n // 2
    fine = tx.noise(n, n, 0.6, seed=301); mid = tx.noise(n, n, 1.8, seed=302); pits = tx.noise(n, n, 0.2, seed=303)
    fleck = tx.noise(n, n, 0.4, seed=304)
    pit = tx.ss(1.6, 2.6, pits)                       # small round holes
    fl = tx.ss(2.2, 3.0, fleck)                        # paler flour/fat flecks
    col = np.zeros((n, n, 3));
    for k, c in enumerate(KIB_TONES):
        u0, v0 = (k % 2) * q, (k // 2) * q
        col[v0:v0 + q, u0:u0 + q] = np.array(c) / 255.0
    shade = 1 + 0.10 * mid + 0.05 * fine
    col = col * shade[..., None]
    col = col * (1 - 0.55 * pit)[..., None] + fl[..., None] * 0.10
    hgt = 0.6 * fine + 0.35 * mid - 2.2 * pit
    rough = np.clip(0.86 + 0.06 * mid + 0.12 * pit - 0.05 * fl, 0, 1)
    orm = np.dstack([np.clip(1 - 0.35 * pit, 0, 1), rough, np.zeros_like(rough)])
    # textures are sampled by row 0 = top: v grows downward in glTF, matching array rows
    files += [tx.save(out_dir, "T_Kibble_BC.jpg", col), tx.save(out_dir, "T_Kibble_N.jpg", tx.normal_map(hgt, 1.2), q=88),
              tx.save(out_dir, "T_Kibble_ORM.jpg", orm)]
    # ---- heap: tileable top-down render of densely packed puffed pieces (same outlines, sizes, tones
    # as the 3D pieces). Height is in pixels (16 px per mm); every piece is a flat-topped pillow with a
    # 1.1 mm radiused edge, so outlines stay crisp; cavities are darkened by a short-range horizon AO.
    n = 1024; ppm = n / 0.064
    rng = np.random.default_rng(77)
    zb = np.full((n, n), -1e9); edge = np.zeros((n, n)); tone = np.zeros((n, n), int); dimp = np.zeros((n, n))
    for base, count in ((0.0, 120), (30.0, 100), (60.0, 85)):
        for _ in range(count):
            kind, R, t, tn = _rand_piece(rng)
            O = _outline(kind, R, rng) * ppm; tp = t * ppm
            a = rng.uniform(0, 2 * math.pi); sq = rng.uniform(0.72, 1.0)    # tilted pieces look foreshortened
            ca, sa = math.cos(a), math.sin(a)
            Q = np.c_[O[:, 0] * ca - O[:, 1] * sa * sq, O[:, 0] * sa + O[:, 1] * ca * sq]
            w = int(np.abs(Q).max()) + 2
            yy, xx = np.mgrid[-w:w + 1, -w:w + 1].astype(float)
            rc = min(1.6e-3, 0.4 * R) * ppm                            # radiused outline corners
            sd = _poly_sdf(xx, yy, _inset(Q, rc)) - rc
            s_in = -sd; bev = 1.1e-3 * ppm
            u = np.clip(s_in / bev, 0, 1)
            h = 0.5 * tp * np.sqrt(1 - (1 - u) ** 2) + 0.06 * tp * u
            gx, gy = rng.normal(0, 0.07, 2); h = h + (gx * xx + gy * yy) * sq * (s_in > 0)
            dm = np.zeros_like(h)
            if kind == "disc": dm = np.clip(1 - (xx ** 2 + yy ** 2) / (0.4 * R * ppm) ** 2, 0, 1); h -= 0.4e-3 * ppm * dm
            z = base + rng.uniform(0, 22) + h
            iy = (np.arange(-w, w + 1) + int(rng.uniform(0, n))) % n; ix = (np.arange(-w, w + 1) + int(rng.uniform(0, n))) % n
            sub = zb[np.ix_(iy, ix)]; win = (s_in > 0) & (z > sub)
            for arr, val in ((zb, z), (edge, np.clip(s_in / (1.6 * bev), 0, 1)), (dimp, dm)):
                blk = arr[np.ix_(iy, ix)]; blk[win] = val[win]; arr[np.ix_(iy, ix)] = blk
            blk = tone[np.ix_(iy, ix)]; blk[win] = tn; tone[np.ix_(iy, ix)] = blk
    gap = zb < -1e8; zb[gap] = -40.0
    occ = np.zeros_like(zb)
    for k in range(12):
        dx, dy = math.cos(2 * math.pi * k / 12), math.sin(2 * math.pi * k / 12); best = np.zeros_like(zb)
        for dist in (3, 7, 14, 26):
            sh = np.roll(np.roll(zb, int(round(dy * dist)), 0), int(round(dx * dist)), 1)
            best = np.maximum(best, (sh - zb) / dist)
        occ += best / np.sqrt(1 + best ** 2) / 12
    ao = np.clip(1 - 1.4 * occ, 0.08, 1)
    depth = np.clip((zb + 40) / 150, 0, 1)                       # lower layers sit in the pile's shadow
    rim = 0.55 + 0.45 * edge ** 0.6                              # crisp dark crease at every outline
    pores = tx.noise(n, n, 0.6, seed=311); pit = tx.ss(1.7, 2.7, tx.noise(n, n, 0.2, seed=312))
    tc = np.array(KIB_TONES, float)[tone] / 255.0
    shade = ao * rim * (0.5 + 0.5 * depth) * (1 + 0.06 * pores) * (1 - 0.35 * pit) * (1 - 0.05 * dimp)
    colh = tc * shade[..., None]
    colh[gap] = np.array((22, 13, 8)) / 255.0
    hh = np.clip(zb, -40, None) / 16.0 + 0.04 * pores - 0.12 * pit     # mm
    files += [tx.save(out_dir, "T_KibbleHeap_BC.jpg", colh), tx.save(out_dir, "T_KibbleHeap_N.jpg", tx.normal_map(hh, 6.0), q=86)]
    return files

# =================================================================== registry
MATS = {
    "M_Kibble":     dict(bc="T_Kibble_BC.jpg", n="T_Kibble_N.jpg", mr="T_Kibble_ORM.jpg", rough=0.62, nscale=1.0),
    "M_KibbleHeap": dict(bc="T_KibbleHeap_BC.jpg", n="T_KibbleHeap_N.jpg", tile=0.064, rough=0.8, nscale=1.0),
    "M_PetRubber":  dict(color=lin(36, 34, 32), rough=0.86),
}

_SHARED = " Shares the CatBowl origin (bottom centre of the foot ring on the floor, +Z front): place at the CatBowl transform."
REG = {
    "CatBowl": (cat_bowl, "Props", 3, "floor (pet corner)",
                "Mid-century cat feeding bowl, 15.3 cm across x 6.5 cm tall. Whisker-friendly wide, shallow stoneware bowl "
                "(15.3 cm rim, 3.6 cm deep glazed well, rolled 8.6 mm rim, 10 mm heavy base) with a teal glaze dipped over the rim and "
                "2.3 cm down the outside over a matte speckled oat body, its foot seated in a recess of a tapered turned-walnut pedestal "
                "(14.1 cm top, 12.5 cm base, 2.2 cm tall, inlaid brass band; the rim overhangs it) on a 3 mm black rubber non-slip foot "
                "ring. Holds about 1 cup of kibble heaped. Origin bottom centre on the floor, +Z front. Fill states (same transform): "
                "CatKibble_100 -> _80 -> _60 -> _40 -> _20 -> CatKibble_Crumbs or nothing (see ext/pet.py STATES)."),
    "CatKibble_100": (kibble(100), "Props", 3, "with CatBowl",
                      "Fill state 1/6 (full): heaped mound of dry cat kibble (~1.2 cups), peak ~7 mm above the rim, meeting the walls ~1.7 cm "
                      "below it; textured heap core plus ~140 individual 8-10.5 mm pieces (rounded triangles, dimpled discs, fish) in two "
                      "main brown tones, randomly oriented on the heap surface." + _SHARED),
    "CatKibble_80": (kibble(80), "Props", 3, "with CatBowl",
                     "Fill state 2/6: the top of the mound eaten into a crater from the front, a lip of pushed-up kibble around it, "
                     "2 pieces pushed out onto the floor in front." + _SHARED),
    "CatKibble_60": (kibble(60), "Props", 3, "with CatBowl",
                     "Fill state 3/6: settled below the rim, deep front crater nearly to the glaze, kibble higher at the back, uneven "
                     "surface, 3 pieces on the floor." + _SHARED),
    "CatKibble_40": (kibble(40), "Props", 3, "with CatBowl",
                     "Fill state 4/6: the front eaten down to the glaze with loose pieces on the bare bottom; kibble banked against the "
                     "back and side walls; 5 pieces on the floor." + _SHARED),
    "CatKibble_20": (kibble(20), "Props", 3, "with CatBowl",
                     "Fill state 5/6: sparse layer: thin banks and two clusters against the walls, single pieces scattered over the bare "
                     "glaze, 6 pieces on the floor." + _SHARED),
    "CatKibble_Crumbs": (kibble("crumbs"), "Props", 3, "with CatBowl",
                         "Fill state 6/6 (empty dressing): 6 whole pieces and 12 broken crumbs in the bottom, mostly against the wall, one "
                         "piece and one crumb on the floor. For a clean empty bowl show CatBowl alone." + _SHARED),
}
AO = {k: dict(floor=True) for k in REG if k.startswith("CatKibble")}

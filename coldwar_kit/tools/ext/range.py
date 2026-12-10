"""Range props (owner: range worker). Early-1960s US Army style cardboard silhouette target on
wooden lath sticks, and a period 2x4 lumber target stand.

Ids
  Target_Cardboard_Fresh   new target on its two lath sticks (origin = bottom centre of the sticks)
  Target_Cardboard_Used    the same target after a range session: torn entry/exit holes, gummed
                           pasters (tan on the kraft, black on the silhouette), a torn top edge, mud
  Target_Stand             1960 Douglas-fir 2x4 stand, nailed, two lath sleeves (origin = base bottom centre)
  Target_OnStand           fresh target + stand; the target is node "Target", pivot = stick bottoms
  Target_Cardboard_Fresh_X, Target_Cardboard_Used_X, Target_OnStand_X
                           no-shoot variants: the silhouette crossed out with a hand-brushed red enamel X, a decal
                           node "PaintX" (M_Target_PaintX) under the board's node (root, or "Target" on the stand).
                           Painted before the shooting: on Used_X the decal is cut by the bullet holes and clipped
                           by the torn top edge; entry sprites, pasters, mud and tear fringe are lifted over it.

Board: 0.61 x 0.91 m single-wall corrugated, 4.8 mm, 8 mm flutes running vertically. The cut edges
are real geometry (liners + fluted medium cells); the faces carry the flute washboard in the normal
map, phase-locked to the geometry. The olive-drab silhouette is part of the face mesh (constrained
triangulation), so it is pin sharp at any distance and bullet holes cut through it.

Snap: a target's origin goes to Target_Stand space (0, 0.082, 0): the chisel tips rest on the
crossbar inside the sleeves at x = +-0.275 (see SNAP, written to <id>_zones.json too).

Zones: assets/<id>/<id>_zones.json, generated from the same numbers that draw the print.

Textures (generated here):
  T_Range_Kraft_BC.jpg / _N.jpg   1024, tileable kraft liner, 0.24 m repeat = 30 flutes exactly
  T_Range_Print.png               1024 RGBA atlas (alpha-tested): stencils, nomenclature, hole
                                  sprites, pasters, stains, scuffs, lumber grade stamp, lane stencil
  T_Range_Pine_BC.jpg / _N.jpg    1024, planed fir/pine long grain (grain along V), 0.5 m repeat
  T_Range_PineDirt_BC.jpg         1024, same grain with ground dirt (stand feet)
  T_Range_EndGrain_BC.jpg / _N.jpg 512, sawn end grain rings (per-cap UVs)
  T_Range_PaintX_BC.png           2048 RGBA (alpha-tested) red enamel X over board x -0.30..0.30, y 0.02..0.92 (planar UVs),
  T_Range_PaintX_N.jpg / _ORM.jpg 2048 normal (brush ridges, drips, washboard through the film) / 1024 ORM (rough in G)
"""
import math, os, json, functools
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, lathe, tube, hull_box,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put
from materials import lin, tint, METAL

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =================================================================== dimensions (metres)
BW, BH = 0.61, 0.91              # board (24 x 36 in)
TH = 0.0048                      # corrugated board thickness
TL = 0.00035                     # liner thickness
PITCH = 0.008                    # flute pitch (vertical flutes); kraft texture repeat 0.24 = 30 flutes
STK_X, STK_W, STK_D = 0.275, 0.038, 0.019   # lath sticks: centre x, width (x), depth (z)
STK_L, STK_TOP = 1.52, 0.88      # stick length; stick top in board coordinates
BOARD_Y = STK_L - STK_TOP        # board bottom above the stick bottoms (0.64)
ZM0 = STK_D / 2 + TH / 2         # nominal board mid-plane z (board back sits on the stick fronts)
ZF0 = STK_D / 2 + TH             # nominal printed face plane z
TIP = 0.07                       # chisel point length
# stand (1960 surfaced-dry 2x4 = 1-5/8 x 3-5/8 in)
L2, W2 = 0.041, 0.092
FOOT_L, BAR_L, SLV_H = 0.66, 0.80, 0.30
BAR_TOP = 2 * L2                 # crossbar top = pocket floor
SNAP = (0.0, BAR_TOP, 0.0)       # target origin in stand space

# =================================================================== the printed silhouette
def _seg(a, b, step):
    n = max(1, int(math.ceil(math.dist(a, b) / step)))
    return [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]

def _sarc(cx, cy, rx, ry, a0, a1, n, e=2.6):
    out = []
    for k in range(1, n + 1):
        a = math.radians(a0 + (a1 - a0) * k / n); c, s = math.cos(a), math.sin(a)
        out.append((cx + rx * math.copysign(abs(c) ** (2 / e), c), cy + ry * math.copysign(abs(s) ** (2 / e), s)))
    return out

def silhouette_half(q=0):
    """Right half of the head-and-torso silhouette, bottom centre -> top centre (board coords).
    Boxy late-1950s training-silhouette proportions: square shoulders, short neck, squarish head."""
    st = Lq(q, 0.05, 0.08, 0.2); na = Lq(q, 11, 5, 2)
    p = [(0.0, 0.075), (0.236, 0.075)]
    p += _seg(p[-1], (0.252, 0.47), st)                      # torso side, slight taper
    p += _sarc(0.112, 0.47, 0.14, 0.13, 0, 90, na + 2, 3.0)  # squared shoulder to (0.112, 0.60)
    neck = [(0.090, 0.603), (0.075, 0.610), (0.066, 0.622), (0.062, 0.640), (0.062, 0.656), (0.068, 0.668), (0.082, 0.677), (0.094, 0.690)]
    p += neck if q < 2 else [neck[0], neck[3], neck[4], neck[-1]]
    p += _seg(p[-1], (0.098, 0.80), st)
    p += _sarc(0.0, 0.80, 0.098, 0.074, 0, 90, na + 2, 3.2)  # squarish crown to (0, 0.874)
    return p

def silhouette(q=0):
    h = silhouette_half(q)
    right = h[1:-1]
    left = [(-x, y) for x, y in right[::-1]]
    return [h[0]] + right + [h[-1]] + left          # CCW, starts at bottom centre

def rrect(cx, cy, w, h, r, n=4):
    pts = []
    for (ox, oy, a0) in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n); pts.append((cx + ox + r * math.cos(a), cy + oy + r * math.sin(a)))
    return pts

# Scoring zones, printed as thin black contours and written to <id>_zones.json from the same functions.
# Period qualification-silhouette layout: 5 head, 5 centre mass (oval on the chest), 4 torso inset 6 cm,
# 3 rest of the silhouette, 0 on the board.
def _sell(cx, cy, rx, ry, e, n):
    """Superellipse loop, CCW from the right, 4n points spaced by turning angle + arc length
    (more points in the rounded corners, few on the flat sides). Symmetric about both axes."""
    a = np.linspace(0, math.pi / 2, 721); c, s = np.cos(a), np.sin(a)
    q = np.c_[rx * c ** (2 / e), ry * s ** (2 / e)]
    d = np.diff(q, axis=0); ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    w = np.r_[0, np.cumsum(np.abs(np.diff(np.r_[ang[0], ang])) + np.linalg.norm(d, axis=1) / 0.1)]
    k = np.interp(np.linspace(0, w[-1], n + 1), w, np.arange(len(w)))
    quad = np.c_[np.interp(k, np.arange(len(q)), q[:, 0]), np.interp(k, np.arange(len(q)), q[:, 1])]
    pts = [tuple(p) for p in quad[:-1]] + [(-x, y) for x, y in quad[::-1][:-1]]
    pts += [(-x, -y) for x, y in quad[:-1]] + [(x, -y) for x, y in quad[::-1][:-1]]
    return [(cx + x, cy + y) for x, y in pts]

ZONE_HEAD = dict(cx=0.0, cy=0.775, rx=0.062, ry=0.066, e=3.0)
ZONE_COM = dict(cx=0.0, cy=0.40, rx=0.095, ry=0.105, e=2.4)
AIM = (0.0, 0.40)
INSET = 0.06
def zone_poly(z, n=10): return _sell(z["cx"], z["cy"], z["rx"], z["ry"], z["e"], n)

def zone_mid(n=8):
    """Torso outline inset by 6 cm: sides, squared shoulders, flat top under the neck (CCW from bottom centre)."""
    r = [(0.236 - INSET, 0.075 + INSET)] + _seg((0.236 - INSET, 0.075 + INSET), (0.252 - INSET, 0.47), 0.06)
    r += _sarc(0.112, 0.47, 0.14 - INSET, 0.13 - INSET, 0, 90, n, 3.0)      # ends at (0.112, 0.54)
    r = [p for p in r if p[0] > 1e-6]
    left = [(-x, y) for x, y in r[::-1]]
    return [(0.0, 0.075 + INSET)] + r + [(0.0, 0.60 - INSET)] + left
# stencilled zone values (board coords): (digit, x, y)
ZONE_DIGITS = [("5", 0.0, 0.815), ("5", 0.0, 0.322), ("4", -0.142, 0.43), ("3", 0.214, 0.30)]

# =================================================================== used-target damage (board coords)
def _holes():
    rng = np.random.default_rng(1961); H = []
    com = [(0.012, 0.47), (-0.03, 0.43), (0.045, 0.41), (-0.01, 0.505), (0.02, 0.38), (-0.06, 0.47), (0.07, 0.49),
           (0.0, 0.445), (-0.045, 0.37), (0.058, 0.53), (0.03, 0.44)]
    torso = [(-0.16, 0.30), (0.14, 0.23), (-0.09, 0.19), (0.18, 0.43), (-0.20, 0.52), (0.09, 0.30)]
    head = [(0.018, 0.79), (-0.05, 0.70)]
    stray = [(0.215, 0.80), (-0.17, 0.69), (0.12, 0.061), (0.04, 0.897)]
    for grp, pts in (("com", com), ("torso", torso), ("head", head), ("stray", stray)):
        for (x, y) in pts:
            H.append(dict(x=x + rng.uniform(-.004, .004), y=y + rng.uniform(-.004, .004), r=rng.uniform(.0033, .0040),
                          el=1.0 + (0.45 if rng.random() < 0.12 else rng.uniform(0, .12)), rot=rng.uniform(0, math.pi),
                          var=int(rng.integers(0, 4)), seed=int(rng.integers(0, 1 << 30)), grp=grp))
    return H
HOLES = _holes()
# pasters: hole index -> (colour, rotation deg, shot_through, peeling)
PASTERS = {0: ("black", 4, False, False), 1: ("black", -7, False, True), 2: ("black", 11, False, False), 4: ("black", -3, True, False),
           11: ("black", 8, False, False), 13: ("black", -12, False, False), 16: ("black", 2, False, False),
           19: ("tan", -6, False, False), 20: ("tan", 9, False, True)}
PASTER = 0.0222                   # 7/8 in gummed paster
TEAR = [(0.115, BH), (0.125, BH - 0.006), (0.131, BH - 0.017), (0.143, BH - 0.021), (0.152, BH - 0.029), (0.162, BH - 0.024),
        (0.171, BH - 0.027), (0.180, BH - 0.014), (0.188, BH - 0.009), (0.197, BH)]
CRUSH = (-BW / 2, BH)             # dog-eared top-left corner
STAPLES_Y = (0.05, 0.25, 0.47, 0.67, 0.855)

def outline(used):
    L = CREASE * math.sqrt(2)
    o = [(-BW / 2, 0.0), (BW / 2, 0.0), (BW / 2, BH)]
    if used: o += TEAR[::-1]
    o += [(-BW / 2 + L + 0.002, BH), (-BW / 2 + L, BH), (-BW / 2 + L - 0.003, BH), (-BW / 2, BH),
          (-BW / 2, BH - L + 0.003), (-BW / 2, BH - L), (-BW / 2, BH - L - 0.002)]
    return o

# =================================================================== board surface
def _ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def crush(x, y):
    d = np.hypot(np.asarray(x) - CRUSH[0], np.asarray(y) - CRUSH[1])
    return np.clip(1 - d / 0.055, 0, 1) ** 2

CREASE = 0.036   # dog-ear: the corner is folded forward along a diagonal crease this far from the corner
def dogear(x, y):
    """Distance past the crease towards the corner (>0 inside the folded flap)."""
    t = ((np.asarray(x) - CRUSH[0]) + (CRUSH[1] - np.asarray(y))) / math.sqrt(2)
    return CREASE - t

def mid(x, y):
    """Board mid-surface z: humidity bow between the sticks, slight forward lean of the top,
    a dog-eared top-left corner and faint waviness. Flat where it is stapled to the sticks."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    u = np.clip(np.abs(x) / (STK_X - STK_W / 2 - 0.004), 0, 1)
    bulge = (1 - u * u) ** 2
    c = crush(x, y)
    z = ZM0 + 0.0042 * bulge * (0.55 + 0.45 * _ss(0, 0.6, y))
    z += 0.0025 * (np.clip(y - 0.80, 0, None) / (BH - 0.80)) ** 2 * (1 - u)
    z += 0.0005 * bulge * np.sin(9.0 * x + 3.1 * y) * np.sin(5.3 * y)
    f = dogear(x, y); f = np.where(f > 0.003, f - 0.0015, f * f / 0.006 * (f > 0))   # rounded crease
    z += math.tan(math.radians(24)) * f + 0.0006 * c * np.sin(260 * (x - y))
    return z

def half(x, y):
    return TH / 2 * (1 - 0.45 * crush(x, y)) * (1 - 0.35 * np.exp(-(dogear(x, y) / 0.0025) ** 2))

def dimple(x, y, holes):
    z = np.zeros(np.shape(x))
    for h in holes:
        d2 = ((np.asarray(x) - h["x"]) ** 2 + (np.asarray(y) - h["y"]) ** 2) / (h["r"] * 1.7) ** 2
        z -= 0.0005 * np.exp(-d2)
    return z

def zf(x, y, holes=()): return mid(x, y) + half(x, y) + (dimple(x, y, holes) if holes else 0)
def zb(x, y, holes=()): return mid(x, y) - half(x, y) + (dimple(x, y, holes) if holes else 0)

def surf_n(f, x, y, side):
    e = 1e-4; x = np.asarray(x, float); y = np.asarray(y, float)
    gx = (f(x + e, y) - f(x - e, y)) / (2 * e); gy = (f(x, y + e) - f(x, y - e)) / (2 * e)
    n = np.stack([-gx * side, -gy * side, np.full_like(gx, float(side))], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)

# =================================================================== 2D triangulation (Bowyer-Watson + conforming refinement)
def _circ(X, t):
    a, b, c = X[t[0]], X[t[1]], X[t[2]]
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-18: return (0.0, 0.0, 1e30)
    aa, bb, cc = a @ a, b @ b, c @ c
    ux = (aa * (b[1] - c[1]) + bb * (c[1] - a[1]) + cc * (a[1] - b[1])) / d
    uy = (aa * (c[0] - b[0]) + bb * (a[0] - c[0]) + cc * (b[0] - a[0])) / d
    return (ux, uy, (a[0] - ux) ** 2 + (a[1] - uy) ** 2)

def delaunay(P):
    P = np.asarray(P, float); n = len(P)
    P = P + np.random.default_rng(n).uniform(-2e-7, 2e-7, P.shape)     # break exact collinearity
    c = (P.min(0) + P.max(0)) / 2; R = np.ptp(P, 0).max() * 30 + 1
    X = np.vstack([P, [[c[0] - R, c[1] - R], [c[0] + R, c[1] - R], [c[0], c[1] + R]]])
    tris = [(n, n + 1, n + 2)]; CC = [_circ(X, tris[0])]
    for i in np.random.default_rng(n + 1).permutation(n):
        p = X[i]; cc = np.asarray(CC)
        bad = np.nonzero((cc[:, 0] - p[0]) ** 2 + (cc[:, 1] - p[1]) ** 2 < cc[:, 2] * (1 - 1e-12))[0]
        cnt = {}
        for k in bad:
            a, b, cc_ = tris[k]
            for e in ((a, b), (b, cc_), (cc_, a)): cnt[frozenset(e)] = cnt.get(frozenset(e), 0) + 1
        poly = []
        for k in bad:
            a, b, cc_ = tris[k]
            for e in ((a, b), (b, cc_), (cc_, a)):
                if cnt[frozenset(e)] == 1: poly.append(e)
        bs = set(bad.tolist())
        tris = [t for j, t in enumerate(tris) if j not in bs]; CC = [t for j, t in enumerate(CC) if j not in bs]
        for (a, b) in poly:
            t = (a, b, i); tris.append(t); CC.append(_circ(X, t))
    return np.array([t for t in tris if max(t) < n], np.int64)

def _pip(pts, poly):
    pts = np.asarray(pts, float); poly = np.asarray(poly, float)
    x, y = pts[:, 0:1], pts[:, 1:2]; x0, y0 = poly[:, 0], poly[:, 1]; x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cond = (y0 > y) != (y1 > y)
    xi = x0 + (y - y0) * (x1 - x0) / np.where(np.abs(y1 - y0) < 1e-15, 1e-15, y1 - y0)
    return (np.sum(cond & (x < xi), 1) % 2) == 1

def _seg_dist(pts, loops):
    pts = np.asarray(pts, float); best = np.full(len(pts), 1e9)
    for L in loops:
        A = np.asarray(L, float); B = np.roll(A, -1, 0); d = B - A; dd = (d * d).sum(1) + 1e-18
        t = np.clip(((pts[:, None, :] - A[None]) * d[None]).sum(2) / dd[None], 0, 1)
        q = A[None] + t[..., None] * d[None]
        best = np.minimum(best, np.sqrt(((pts[:, None, :] - q) ** 2).sum(2)).min(1))
    return best

def _densify(loop, step):
    out = []
    for i in range(len(loop)):
        a, b = loop[i], loop[(i + 1) % len(loop)]
        out.append(a); out += _seg(a, b, step)[:-1]
    return out

def triangulate(outer, inner_loops, holes, spacing, refine=(), seed=0):
    """Conforming Delaunay of a polygon with constraint loops (kept as edges) and hole loops (cut).
    Returns points (n,2), tris (m,3), list of constraint loops actually used (refined)."""
    loops = [list(outer)] + [list(l) for l in inner_loops] + [list(h) for h in holes]
    rng = np.random.default_rng(seed)
    xs = np.arange(-BW / 2 + spacing / 2, BW / 2, spacing); ys = np.arange(spacing / 2, BH, spacing * 0.866)
    G = np.array([(x + (spacing / 2 if k % 2 else 0), y) for k, y in enumerate(ys) for x in xs])
    G = G + rng.uniform(-spacing * 0.08, spacing * 0.08, G.shape)
    extra = [np.asarray(r, float).reshape(-1, 2) for r in refine if len(r)]
    if extra: G = np.vstack([G] + extra)
    G = G[_pip(G, outer)]
    for h in holes: G = G[~_pip(G, h)]
    G = G[_seg_dist(G, loops) > spacing * 0.42]
    if holes:
        hc = np.array([np.mean(h, 0) for h in holes])
        G = G[np.min(np.hypot(G[:, None, 0] - hc[None, :, 0], G[:, None, 1] - hc[None, :, 1]), 1) > 0.013]
    for it in range(12):
        offs = np.cumsum([0] + [len(l) for l in loops])
        P = np.vstack([np.asarray(l, float) for l in loops] + [G])
        tri = delaunay(P)
        E = set()
        for a, b, c in tri: E.update((frozenset((a, b)), frozenset((b, c)), frozenset((c, a))))
        changed = False
        for li, L in enumerate(loops):
            o = offs[li]; NL = []
            for i in range(len(L)):
                j = (i + 1) % len(L); NL.append(L[i])
                if frozenset((o + i, o + j)) not in E:
                    NL.append(((L[i][0] + L[j][0]) / 2, (L[i][1] + L[j][1]) / 2)); changed = True
            loops[li] = NL
        if not changed: break
    cen = P[tri].mean(1)
    keep = _pip(cen, loops[0])
    for h in loops[1 + len(inner_loops):]: keep &= ~_pip(cen, h)
    tri = tri[keep]
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri[cr < 0] = tri[cr < 0][:, ::-1]
    return P, tri, loops

# =================================================================== mesh helpers
def flat_tris(tris3, mat, uvf=None, face=None, vals=None):
    """Triangle soup from (k,3,3) positions; flat normals; oriented so normal.face > 0 when face given (k,3).
    vals: optional (k,3,2) per-corner UVs, flipped along with the winding."""
    t = np.asarray(tris3, float).reshape(-1, 3, 3)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vv = None if vals is None else np.asarray(vals, float).reshape(-1, 3, 2).copy()
    if face is not None:
        bad = (fn * np.asarray(face, float).reshape(-1, 3)).sum(1) < 0
        t[bad] = t[bad][:, ::-1]; fn[bad] = -fn[bad]
        if vv is not None: vv[bad] = vv[bad][:, ::-1]
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15
    P = t.reshape(-1, 3); N = np.repeat(fn, 3, 0)
    UV = vv.reshape(-1, 2) if vv is not None else (uvf(P) if uvf else np.zeros((len(P), 2)))
    return Mesh(P, N, UV, np.arange(len(P)).reshape(-1, 3), mat)

def to_target(m):
    m = m.copy(); m.P[:, 1] += BOARD_Y; return m

# =================================================================== board faces
def hole_rings(holes, q):
    """Front (entry) and back (exit) jagged rings per hole, same vertex count (wall quads join them)."""
    nv = Lq(q, 9, 6, 6); fr, br = [], []
    for h in holes:
        rng = np.random.default_rng(h["seed"]); a = h["rot"] + np.arange(nv) * 2 * math.pi / nv
        rf = h["r"] * (1 + rng.uniform(-0.16, 0.16, nv)); rb = h["r"] * (1.3 + rng.uniform(-0.12, 0.35, nv))
        ca, sa = np.cos(a), np.sin(a); el = h["el"]
        def ring(r):
            lx, ly = r * ca * el, r * sa
            c, s = math.cos(h["rot"]), math.sin(h["rot"])
            return np.c_[h["x"] + lx * c - ly * s, h["y"] + lx * s + ly * c]
        fr.append(ring(rf)); br.append(ring(rb))
    return fr, br

def board_faces(used, q):
    holes = HOLES if (used and q < 2) else []
    fr, br = hole_rings(holes, q)
    out = outline(used)
    sp_o, sp_i = Lq(q, 0.05, 0.07, 0.15), Lq(q, 0.08, 0.095, 0.15)
    sil = silhouette(q)
    ref = []
    if q == 0:  # denser around the dog-eared corner
        g = np.array([(CRUSH[0] + dx, CRUSH[1] - dy) for dx in np.arange(0.008, 0.07, 0.014) for dy in np.arange(0.008, 0.07, 0.014)])
        ref.append(g[np.hypot(g[:, 0] - CRUSH[0], g[:, 1] - CRUSH[1]) < 0.065])
        L = CREASE * math.sqrt(2)
        for off in (-0.002, 0.0, 0.003):   # vertices along the crease so the fold is a crisp line
            ref.append(np.array([(CRUSH[0] + (L + off * 1.414) * k, CRUSH[1] - (L + off * 1.414) * (1 - k)) for k in np.linspace(0.1, 0.9, 6)]))
    if q < 2:   # exact surface under the staples
        ref.append(np.array([(sx * STK_X + dx, y + dy) for sx in (-1, 1) for y in STAPLES_Y for dx, dy in ((-0.012, -0.012), (0.012, 0.012))]))
    hp = holes
    outF = _densify(out, sp_o)
    PF, TF, LF = triangulate(outF, [_densify(sil, 0.06 if q < 2 else 1)], [r.tolist() for r in fr], sp_i, ref, seed=3 + q)
    PB, TB, LB = triangulate(outF, [], [r.tolist() for r in br], Lq(q, 0.085, 0.11, 0.2), ref, seed=7 + q)
    meshes = []
    for side, P2, Tr, f in ((1, PF, TF, zf), (-1, PB, TB, zb)):
        z = f(P2[:, 0], P2[:, 1], hp)
        P = np.c_[P2[:, 0], P2[:, 1], z]
        N = surf_n(f, P2[:, 0], P2[:, 1], side)     # shading ignores the tiny hole dimples (no streaks across big facets)
        UV = np.c_[P2[:, 0] + (0 if side > 0 else PITCH / 2), P2[:, 1]]
        I = Tr if side > 0 else Tr[:, ::-1]
        if side > 0:
            ins = _pip(P2[Tr].mean(1), sil)
            for sel, mat in ((~ins, "M_Cardboard_Target"), (ins, "M_Target_InkOD")):
                if sel.any(): meshes.append(Mesh(P, N, UV, I[sel], mat))
        else:
            meshes.append(Mesh(P, N, UV, I, "M_Cardboard_TargetBack"))
    return meshes, LF[0], fr, br

# =================================================================== cut edges with corrugation
def _cell_uv(p3, x0, s):
    """Atlas UV of a point of a flute cell: u = flute phase from the cell's starting crest (back cells start
    half a period into the 1.5-period image), v = position across the core (+1 front liner, -1 back)."""
    px, py, pw, ph, _, _ = LAYOUT["cell"]
    ph_ = (p3[0] - x0) / PITCH + (0.0 if s > 0 else 0.5)
    v = (p3[2] - mid(p3[0], p3[1])) / max(half(p3[0], p3[1]) - TL, 1e-5)
    return ((px + 0.5 + np.clip(ph_ / 1.5, 0, 1) * (pw - 1)) / 1024, (py + 0.5 + (1 - np.clip(v, -1, 1)) / 2 * (ph - 1)) / 1024)

def _earclip(ring, n2):
    """Triangulate a simple polygon lying in the vertical cut plane with in-plane axes (along the edge, z)."""
    t = np.array([-n2[1], n2[0]])
    pts = [np.array([np.dot(p[:2], t), p[2]]) for p in ring]
    area = sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))
    idx = list(range(len(pts)))
    if area < 0: idx = idx[::-1]
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    out = []
    while len(idx) > 3:
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cr(a, b, c) <= 1e-14: continue
            if any(cr(a, b, pts[j]) > 0 and cr(b, c, pts[j]) > 0 and cr(c, a, pts[j]) > 0 for j in idx if j not in (i0, i1, i2)): continue
            out.append((ring[i0], ring[i1], ring[i2])); idx.pop(k); break
        else:
            break
    if len(idx) == 3: out.append(tuple(ring[i] for i in idx))
    return out

def edge_mesh(loop, q, torn_from=None):
    """Cut edge of the board along the (closed) outline loop: liner strips + flute cells bounded by a sine medium
    (8 nodes per period at LOD0), flush with the cut and mapped with the C-flute section image; torn cuts are
    recessed and ragged. Edges parallel to the flutes show open channels. LOD2: one flat strip."""
    tris, face = [], []
    ctris, cface, cuv = [], [], []      # flute cavities: atlas gradient, light at the lip -> dark at the bottom
    px, py, pw, ph, _, _ = LAYOUT["flute"]
    lip, deep = ((px + 0.06 * pw) / 1024, (py + ph / 2) / 1024), ((px + 0.97 * pw) / 1024, (py + ph / 2) / 1024)
    rng = np.random.default_rng(5)
    dcell = 0.0016
    for i in range(len(loop)):
        A = np.array(loop[i], float); B = np.array(loop[(i + 1) % len(loop)], float)
        dv = B - A; L = np.linalg.norm(dv)
        if L < 1e-6: continue
        n2 = np.array([dv[1], -dv[0]]) / L; n3 = np.array([n2[0], n2[1], 0.0])
        torn = torn_from is not None and torn_from(A, B)
        nseg = max(1, int(math.ceil(L / (0.12 if abs(dv[0]) < 1e-5 else 0.08))))
        ts = np.linspace(0, 1, nseg + 1)
        if q >= 2:   # one flat strip from face to face
            for t0, t1 in zip(ts[:-1], ts[1:]):
                p0, p1 = A + dv * t0, A + dv * t1
                a = [(p0[0], p0[1], zf(*p0)), (p1[0], p1[1], zf(*p1)), (p1[0], p1[1], zb(*p1)), (p0[0], p0[1], zb(*p0))]
                tris += [[a[0], a[1], a[2]], [a[0], a[2], a[3]]]; face += [n3, n3]
            continue
        # liner cut faces (front and back)
        for t0, t1 in zip(ts[:-1], ts[1:]):
            p0, p1 = A + dv * t0, A + dv * t1
            for s in (1, -1):
                f0, f1 = (zf(*p0), zf(*p1)) if s > 0 else (zb(*p0), zb(*p1))
                a = [(p0[0], p0[1], f0), (p1[0], p1[1], f1), (p1[0], p1[1], f1 - s * TL), (p0[0], p0[1], f0 - s * TL)]
                tris += [[a[0], a[1], a[2]], [a[0], a[2], a[3]]]; face += [n3, n3]
        def zmed(p, w):
            h = half(*p); m = mid(*p); return m + (h - TL) * w     # medium glued to the liners at the crests
        def zli(p, s): return mid(*p) + s * (half(*p) - TL)
        if abs(dv[0]) < 1e-5:   # parallel to the flutes: two open channels
            w = math.sin(2 * math.pi * A[0] / PITCH)
            for t0, t1 in zip(ts[:-1], ts[1:]):
                p0, p1 = A + dv * t0, A + dv * t1
                for s in (1, -1):
                    r = [(p, zli(p, s), zmed(p, w)) for p in (p0, p1)]
                    q0 = [(p0[0], p0[1], r[0][1]), (p1[0], p1[1], r[1][1])]
                    qm = [(p0[0] - n2[0] * dcell, p0[1] - n2[1] * dcell, (r[0][1] + r[0][2]) / 2),
                          (p1[0] - n2[0] * dcell, p1[1] - n2[1] * dcell, (r[1][1] + r[1][2]) / 2)]
                    q1 = [(p0[0], p0[1], r[0][2]), (p1[0], p1[1], r[1][2])]
                    for u0, u1, c0, c1 in ((q0, qm, lip, deep), (qm, q1, deep, lip)):
                        ctris += [[u0[0], u0[1], u1[1]], [u0[0], u1[1], u1[0]]]; cface += [n3, n3]
                        cuv += [[c0, c0, c1], [c0, c1, c1]]
            continue
        # crossing the flutes: wave nodes every 1/8 pitch at LOD0 (rounded sine), crests only at LOD1
        x0, x1 = sorted((A[0], B[0]))
        flat_cells = True           # cells flush with the cut: the section texture shows the round tunnels
        qs = PITCH / 8 if q == 0 else PITCH / 2; ph = 0 if q == 0 else PITCH / 4   # sine medium: 8 segments per flute at LOD0
        ks = np.arange(math.ceil((x0 - ph) / qs + 1e-6), math.floor((x1 - ph) / qs - 1e-6) + 1)
        tn = sorted(set([0.0, 1.0] + [float((k * qs + ph - A[0]) / dv[0]) for k in ks]))
        nodes = [A + dv * t for t in tn]
        W = [math.sin(2 * math.pi * p[0] / PITCH) for p in nodes]
        for s in (1, -1):
            bnd = [0] + [k for k in range(1, len(nodes) - 1) if W[k] * s > 0.999] + [len(nodes) - 1]
            for b0, b1 in zip(bnd[:-1], bnd[1:]):
                if b1 == b0: continue
                pc = (nodes[b0] + nodes[b1]) / 2
                dep = dcell * (1 + (rng.uniform(0.3, 1.4) if torn else 0))
                wl = [zmed(nodes[k], W[k]) for k in range(b0, b1 + 1)]
                zc = (zli(pc, s) + (min(wl) if s > 0 else max(wl))) / 2
                C = (pc[0] - n2[0] * dep, pc[1] - n2[1] * dep, zc)
                ring = [(nodes[b0][0], nodes[b0][1], zli(nodes[b0], s))]
                ring += [(nodes[k][0], nodes[k][1], zmed(nodes[k], W[k])) for k in range(b0, b1 + 1)]
                ring += [(nodes[b1][0], nodes[b1][1], zli(nodes[b1], s))]
                # section texture: planar (board x, z across the core) -> one flute period of the 'cell' image
                xm = min(nodes[b0][0], nodes[b1][0]); xc = PITCH / 4 if s > 0 else 3 * PITCH / 4
                x0 = xc + math.floor((xm - xc) / PITCH + 1e-6) * PITCH
                uvc = lambda p3: _cell_uv(p3, x0, s)
                if flat_cells:
                    rr = [ring[0]] + [p for p in ring[1:] if math.dist(p, ring[0]) > 2e-5]
                    rr = [p for k, p in enumerate(rr) if k == 0 or math.dist(p, rr[k - 1]) > 2e-5]
                    for a_, b_, c_ in _earclip(rr, n2):
                        ctris.append([a_, b_, c_]); cface.append(n3); cuv.append([uvc(a_), uvc(b_), uvc(c_)])
                    continue
                for j in range(len(ring)):
                    a, b = ring[j], ring[(j + 1) % len(ring)]
                    if math.dist(a, b) < 2e-5: continue
                    ctris.append([C, a, b]); cface.append(n3); cuv.append([uvc(C), uvc(a), uvc(b)])
    m = flat_tris(tris, "M_Cardboard_Target", face=face)
    m.UV = np.c_[m.P[:, 0] + m.P[:, 1], m.P[:, 2] * 3]     # metric: along the edge / across the thickness
    out = [m]
    if ctris: out.append(flat_tris(ctris, "M_Target_Print", face=cface, vals=cuv))
    return out

def torn_flaps(q):
    """Delaminated liner flaps along the torn notch: the front liner tears further than the core."""
    if q > 0: return []
    rng = np.random.default_rng(11); tris, face = [], []
    pts = [np.array(p, float) for p in TEAR]
    for s, z_of, scale in ((1, zf, 1.0), (-1, zb, 0.6)):
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]; dv = b - a; L = np.linalg.norm(dv)
            n2 = np.array([dv[1], -dv[0]]) / L
            if (n2 @ np.array([0, -1])) < -0.95 and i in (0, len(pts) - 2): continue
            e0, e1 = rng.uniform(0.0006, 0.0028, 2) * scale
            a2, b2 = a + n2 * e0, b + n2 * e1
            lift = s * rng.uniform(0.0, 0.0009)
            za, zb_ = z_of(*a), z_of(*b)
            top = [(a[0], a[1], za), (b[0], b[1], zb_), (b2[0], b2[1], zb_ + lift), (a2[0], a2[1], za + lift)]
            bot = [(p[0], p[1], p[2] - s * TL) for p in top]
            nf = np.array([0, 0, s], float)
            tris += [[top[0], top[1], top[2]], [top[0], top[2], top[3]]]; face += [nf, nf]
            tris += [[bot[0], bot[2], bot[1]], [bot[0], bot[3], bot[2]]]; face += [-nf, -nf]
            n3 = np.array([n2[0], n2[1], 0])
            tris += [[top[3], top[2], bot[2]], [top[3], bot[2], bot[3]]]; face += [n3, n3]
    m = flat_tris(tris, "M_Cardboard_Target", face=face)
    m.UV = m.P[:, :2].copy(); return [m]

def hole_walls(fr, br, holes, q):
    tris, face = [], []
    rng = np.random.default_rng(3)
    for h, F, Bk in zip(holes, fr, br):
        n = len(F); c = np.array([h["x"], h["y"]])
        zF = zf(F[:, 0], F[:, 1], holes); zB = zb(Bk[:, 0], Bk[:, 1], holes)
        for k in range(n):
            j = (k + 1) % n
            a, b = (F[k][0], F[k][1], zF[k]), (F[j][0], F[j][1], zF[j])
            c2, d = (Bk[j][0], Bk[j][1], zB[j]), (Bk[k][0], Bk[k][1], zB[k])
            mp = (F[k] + F[j]) / 2; inward = np.r_[c - mp, 0]
            tris += [[a, b, c2], [a, c2, d]]; face += [inward, inward]
        if q == 0:   # exit petals: torn liner pushed out behind the board
            for k in range(0, n, 2):
                j = (k + 1) % n; mp = (Bk[k] + Bk[j]) / 2; rd = mp - c; rd /= np.linalg.norm(rd) + 1e-12
                L = rng.uniform(0.0016, 0.0032)
                apex = (mp[0] + rd[0] * L * 0.6, mp[1] + rd[1] * L * 0.6, zb(mp[0], mp[1], holes) - L * 0.75)
                a, b = (Bk[k][0], Bk[k][1], zB[k]), (Bk[j][0], Bk[j][1], zB[j])
                nb = np.array([0, 0, -1.0]); tris += [[a, b, apex], [a, apex, b]]; face += [nb, -nb]
    if not tris: return []
    m = flat_tris(tris, "M_Cardboard_Target", face=face); m.UV = m.P[:, :2] * 1.0
    return [m]

# =================================================================== print atlas decals
ATLAS = {}   # name -> (u0, v0, u1, v1) filled by _atlas_layout()

def _atlas_layout():
    """Element sizes in metres and pixel density; shelf-packed into 1024 x 1024. Shared by the
    texture generator and the mesh code so UVs always match the drawn pixels."""
    E = [("us", 0.135, 0.058, 3.4), ("num", 0.085, 0.058, 3.4),
         ("nom1", 0.40, 0.0145, 2.5), ("nom2", 0.30, 0.011, 3.0), ("small", 0.125, 0.030, 5.0),
         ("backstamp", 0.13, 0.085, 2.4), ("grade", 0.11, 0.052, 3.6), ("lane", 0.22, 0.05, 2.2),
         ("dash", 0.010, 0.0016, 10.0), ("d3", 0.013, 0.018, 5.0), ("d4", 0.013, 0.018, 5.0), ("d5", 0.013, 0.018, 5.0),
         ("aim", 0.032, 0.032, 4.0)]
    E += [(f"entry{i}", 0.022, 0.022, 5.8) for i in range(4)] + [(f"exit{i}", 0.026, 0.026, 4.9) for i in range(3)]
    E += [("tide", 0.13, 0.10, 1.5), ("mud", 0.24, 0.06, 1.7), ("scuff0", 0.16, 0.02, 2.6), ("scuff1", 0.12, 0.016, 2.6),
          ("dimple", 0.014, 0.006, 8.0), ("flute", 0.032, 0.004, 4.0), ("cell", 0.012, 0.0041, 20.0), ("fringe", 0.10, 0.012, 3.6), ("hammer", 0.02, 0.02, 4.0), ("corner", 0.06, 0.06, 2.0)]
    items = sorted([(n, int(round(w * d * 1000)) + 4, int(round(h * d * 1000)) + 4, w, h) for n, w, h, d in E], key=lambda t: -t[2])
    shelves = []; out = {}     # [y, height, x_used]; an item goes on the first shelf with room (tallest first)
    for n, pw, ph, w, h in items:
        sh = next((s for s in shelves if s[1] >= ph and s[2] + pw <= 1024), None)
        if sh is None:
            sh = [sum(s[1] for s in shelves), ph, 0]; shelves.append(sh)
        out[n] = (sh[2] + 2, sh[0] + 2, pw - 4, ph - 4, w, h); sh[2] += pw
    assert sum(s[1] for s in shelves) <= 1024, f"atlas overflow {sum(s[1] for s in shelves)}"
    return out

LAYOUT = _atlas_layout()

def decal(cx, cy, name, side=1, off=0.00025, rot=0.0, scale=1.0, holes=(), sub=None, w=None, h=None, flipx=False, mat="M_Target_Print"):
    """Quad (subdivided to follow the bowed board) carrying atlas element `name`, centred at board (cx, cy)."""
    px, py, pw, ph, ew, eh = LAYOUT[name]
    ew = (w or ew) * scale; eh = (h or eh) * scale
    nu, nv = sub or (max(1, int(ew / 0.06)), max(1, int(eh / 0.06)))
    us, vs = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    us, vs = us.ravel(), vs.ravel()
    lx, ly = (us - 0.5) * ew, (vs - 0.5) * eh
    if side < 0 or flipx: lx = -lx                   # read correctly from behind
    c, s = math.cos(rot), math.sin(rot)
    x = cx + lx * c - ly * s; y = cy + lx * s + ly * c
    f = (lambda a, b: zf(a, b, holes)) if side > 0 else (lambda a, b: zb(a, b, holes))
    N = surf_n(f, x, y, side)
    P = np.c_[x, y, f(x, y)] + N * off
    UV = np.c_[(px + us * pw) / 1024, (py + (1 - vs) * ph) / 1024]
    idx = np.arange(len(us)).reshape(nu + 1, nv + 1)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    I = np.r_[np.c_[a, b, cc], np.c_[a, cc, d]]
    m = Mesh(P, N, UV, I, mat); return fix_winding(m)

LINE_W = 0.0015      # printed zone contour width

def _runs(loop, used, step):
    """Closed loop -> (polylines, closed): long segments subdivided (to follow the bow), gaps where a
    bullet hole cuts the printed line (used board)."""
    pts = np.array(loop + [loop[0]], float)
    hs = [(np.array([h["x"], h["y"]]), h["r"] * h["el"] + 0.0012) for h in HOLES] if used else []
    seq = []
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a; n = max(1, int(math.ceil(np.linalg.norm(d) / step))); ts = [k / n for k in range(n)]
        for c, R in hs:   # parameter interval of the segment inside the hole circle
            f = a - c; A = d @ d; B = 2 * f @ d; C = f @ f - R * R; disc = B * B - 4 * A * C
            if disc > 0:
                ts += [t for t in ((-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)) if 0 < t < 1]
        seq += [a + d * t for t in sorted(set(ts))]
    inside = lambda p: any(np.linalg.norm(p - c) < R - 1e-7 for c, R in hs)
    n = len(seq)
    ok = [not inside(seq[i]) and not inside(seq[(i + 1) % n]) and not inside((seq[i] + seq[(i + 1) % n]) / 2) for i in range(n)]
    if all(ok): return [seq], True
    k0 = ok.index(False) + 1; runs = [[]]          # start right after a gap
    for j in range(n):
        i = (k0 + j) % n
        if ok[i]:
            if not runs[-1]: runs[-1].append(seq[i])
            runs[-1].append(seq[(i + 1) % n])
        elif runs[-1]: runs.append([])
    return [r for r in runs if len(r) > 1], False

def ribbon(run, w, off, closed=False):
    """Printed line of width w along a board-space polyline, following the bowed face, atlas 'dash' (ping-pong u)."""
    P2 = np.array(run, float); n = len(P2)
    T = np.zeros_like(P2)
    for i in range(n):
        if closed: a, b = P2[i - 1], P2[(i + 1) % n]
        else: a, b = P2[max(i - 1, 0)], P2[min(i + 1, n - 1)]
        T[i] = (b - a) / (np.linalg.norm(b - a) + 1e-12)
    Nn = np.c_[-T[:, 1], T[:, 0]]
    if closed: P2 = np.r_[P2, P2[:1]]; Nn = np.r_[Nn, Nn[:1]]; n += 1
    S_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]
    px, py, pw, ph, ew, eh = LAYOUT["dash"]
    ph_u = np.abs(((S_ / ew) % 2) - 1)            # 0..1..0 along the run: no seams
    Q = np.r_[P2 + Nn * w / 2, P2 - Nn * w / 2]
    f = lambda x, y: zf(x, y, ())
    N = surf_n(f, Q[:, 0], Q[:, 1], 1)
    P = np.c_[Q, f(Q[:, 0], Q[:, 1])] + N * off
    u = (px + 1 + ph_u * (pw - 2)) / 1024
    UV = np.c_[np.r_[u, u], np.r_[np.full(n, (py + 1) / 1024), np.full(n, (py + ph - 1) / 1024)]]
    k = np.arange(n - 1)
    I = np.r_[np.c_[k, k + 1, n + k + 1], np.c_[k, n + k + 1, n + k]]
    return fix_winding(Mesh(P, N, UV, I, "M_Target_Print"))

def zone_lines(q, used):
    """Printed scoring form: thin black contours of the head, centre-mass and inner-torso zones (the same
    polygons as the zones JSON, finer at LOD0), stencilled zone values and an aiming cross at centre mass."""
    if q >= 2: return []
    nq = Lq(q, 8, 5, 3); step = Lq(q, 0.07, 0.1, 0.2)
    out = []
    for loop in (zone_poly(ZONE_HEAD, nq), zone_poly(ZONE_COM, nq), zone_mid(Lq(q, 6, 4, 2))):
        runs, closed = _runs(loop, used, step)
        for r in runs:
            out.append(ribbon(r, LINE_W, 0.00045, closed=closed))
    for dg, x, y in ZONE_DIGITS:
        out.append(decal(x, y, "d" + dg, off=0.0005, sub=(1, 1)))
    out.append(decal(AIM[0], AIM[1], "aim", off=0.0005, sub=(1, 1)))
    return out

def markings(q, used, lift=None):
    """lift: optional callable (x, y) -> extra offset for the layers applied after a painted marking (mud, tear fringe)."""
    if q == 2: return _markings_far()
    lf = lift or (lambda x, y: 0.0)
    ms = [decal(-0.19, 0.835, "us", rot=D(0.6), off=0.00045), decal(0.236, 0.835, "num", rot=D(-0.8), off=0.00045),
          decal(-0.035, 0.040, "nom1", off=0.00045), decal(-0.085, 0.0145, "nom2", off=0.00045)]
    if q < 2:
        ms += [decal(0.215, 0.026, "small", sub=(2, 1), off=0.00045), decal(0.05, 0.62, "backstamp", side=-1, rot=D(1.5), off=0.00045)]
    if q == 0:
        ms += [decal(0.29, 0.45, "scuff1", rot=D(90), off=0.0003), decal(-0.05, 0.011, "scuff0", off=0.0003),
               decal(0.24, 0.012, "scuff1", side=-1, off=0.0003), decal(-0.235, 0.10, "tide", side=-1, off=0.0003),
               decal(0.21, 0.868, "tide", rot=D(180), scale=0.5, off=0.0003)]
        if used:
            ms += [decal(0.0, 0.03, "mud", off=0.0003 + lf(0.0, 0.03), sub=(4, 1)), decal(-0.16, 0.045, "mud", rot=D(178), scale=0.7, off=0.0003 + lf(-0.16, 0.045)),
                   decal(0.10, 0.03, "mud", side=-1, scale=0.8, off=0.0003), decal(-0.29, 0.30, "scuff0", rot=D(-90), off=0.0003)]
            # light fibre fringe along the tear, both faces
            for s in (1, -1):
                for i in range(0, len(TEAR) - 1, 2):
                    a, b = np.array(TEAR[i]), np.array(TEAR[min(i + 2, len(TEAR) - 1)]); c = (a + b) / 2 - np.array([0, 0.003])
                    ms.append(decal(c[0], c[1], "fringe", side=s, rot=math.atan2(*(b - a)[::-1]), w=np.linalg.norm(b - a) * 1.1, h=0.008,
                                    off=0.0003 + (lf(c[0], c[1]) if s > 0 else 0.0), sub=(1, 1)))
        for sx in (-1, 1):
            for k, y in enumerate(STAPLES_Y):
                ms.append(decal(sx * STK_X + 0.003 * math.sin(k * 2.1 + sx), y, "dimple", rot=_staple_rot(sx, k), off=0.0003, sub=(1, 1)))
    return ms

def _markings_far():
    """LOD2: only the big print, lifted 1.5 mm so coarse facets never swallow it."""
    return [decal(-0.19, 0.835, "us", rot=D(0.6), off=0.0015), decal(0.236, 0.835, "num", rot=D(-0.8), off=0.0015),
            decal(-0.035, 0.040, "nom1", off=0.0015)]

def _staple_rot(sx, k): return math.radians(90 + 14 * math.sin(3.7 * k + sx) + (8 if k % 2 else -5))

def hole_decals(holes, q, lift=None):
    ms = []
    for i, h in enumerate(holes):
        p = PASTERS.get(i); lf = lift(h["x"], h["y"]) if lift else 0.0
        if p is None or p[2]:   # covered holes: no entry sprite (the paster hides it)
            ms.append(decal(h["x"], h["y"], f"entry{h['var']}", rot=h["rot"], scale=h["r"] / 0.0036 * 0.95, w=0.022 * h["el"], h=0.022,
                            holes=HOLES, off=(0.0006 if p is None else 0.0009) + lf, sub=(1, 1)))
        ms.append(decal(h["x"], h["y"], f"exit{h['var'] % 3}", side=-1, rot=h["rot"], scale=h["r"] / 0.0036, w=0.026 * h["el"], h=0.026,
                        holes=HOLES, off=0.00045, sub=(1, 1)))
    return ms

def pasters(q, lift=None):
    out = []
    for i, (col, rd, through, peel) in PASTERS.items():
        h = HOLES[i]; mat = "M_Paster_Black" if col == "black" else "M_Paster_Tan"
        rot = math.radians(rd); c, s = math.cos(rot), math.sin(rot)
        hw = PASTER / 2
        sq = np.array([(-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw)])
        if through:   # shot again after pasting: ragged octagonal hole through the paster
            rng = np.random.default_rng(i); ang = np.arange(8) * math.pi / 4 + 0.3
            hole = np.c_[np.cos(ang), np.sin(ang)] * h["r"] * (1 + rng.uniform(-.15, .15, (8, 1)))
            d = np.c_[np.cos(ang), np.sin(ang)]; sq8 = d / np.abs(d).max(1, keepdims=True) * hw
            pts2 = np.vstack([sq8, hole, sq])
            I = []
            for k in range(8):
                j = (k + 1) % 8; I += [(k, j, 8 + j), (k, 8 + j, 8 + k)]
            for k in range(4):   # the four true corners: fan from the nearest outer-ring points
                cc = 16 + k; ds = np.linalg.norm(sq8 - sq[k], axis=1); a_, b_ = np.argsort(ds)[:2]
                I.append((a_, b_, cc))
            I = np.array(I)
        else:
            pts2 = np.vstack([sq, [(0, 0)]]) if peel else sq
            I = np.array([(4, 0, 1), (4, 1, 2), (4, 2, 3), (4, 3, 0)]) if peel else np.array([(0, 1, 2), (0, 2, 3)])
        x = h["x"] + pts2[:, 0] * c - pts2[:, 1] * s; y = h["y"] + pts2[:, 0] * s + pts2[:, 1] * c
        N = surf_n(lambda a, b: zf(a, b, HOLES), x, y, 1)
        P = np.c_[x, y, zf(x, y, HOLES)] + N * (0.00045 + (lift(h["x"], h["y"]) if lift else 0.0))
        if peel: P[1] += np.array([0, 0, 0.0016]); P[1, :2] += (np.array([x[1], y[1]]) - [h["x"], h["y"]]) * -0.08
        UV = np.c_[x, y] * 1.0
        fm = fix_winding(Mesh(P, N, UV, I, mat))
        bm = fix_winding(Mesh(P - N * 0.00008, -N, UV, I.copy(), mat))
        out += [fm, bm]
    return out

# =================================================================== sticks, staples
def section_rr(w, h, r, seg):
    """Rounded-rectangle section (CCW) points + outward normals. seg=0: hard corners."""
    if seg == 0 or r <= 0:
        pts = [(w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2)]
        nrm = [(1, 0), (1, 0), (-1, 0), (-1, 0)]
        P, N = [], []
        for (a, b, nn) in (((w / 2, -h / 2), (w / 2, h / 2), (1, 0)), ((w / 2, h / 2), (-w / 2, h / 2), (0, 1)),
                           ((-w / 2, h / 2), (-w / 2, -h / 2), (-1, 0)), ((-w / 2, -h / 2), (w / 2, -h / 2), (0, -1))):
            P += [a, b]; N += [nn, nn]
        return np.array(P, float), np.array(N, float), True
    P, N = [], []
    for (cx, cy, a0) in ((w / 2 - r, -h / 2 + r, -90), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180)):
        for k in range(seg + 1):
            a = math.radians(a0 + 90 * k / seg); P.append((cx + r * math.cos(a), cy + r * math.sin(a))); N.append((math.cos(a), math.sin(a)))
    return np.array(P, float), np.array(N, float), False

def beam(origin, axis, up, w, h, r, seg, L=None, planes=None, mat="M_Lumber_Pine", end="M_Lumber_EndGrain", seed=0,
         rings=None, caps=(True, True)):
    """Lumber piece: rounded-rect section (w across `side`, h along `up`) extruded along `axis` from
    origin, ends cut square at 0/L or by planes [(n, p), (n, p)] (world). Long grain on V, per-cap
    end-grain UVs. rings: optional [(t, sx)] scale along the length (chisel point)."""
    o = np.asarray(origin, float); ax = np.asarray(axis, float); ax /= np.linalg.norm(ax)
    upv = np.asarray(up, float); upv -= ax * (upv @ ax); upv /= np.linalg.norm(upv); sd = np.cross(upv, ax)
    sec, sn, hard = section_rr(w, h, r, seg)
    rng = np.random.default_rng(seed)
    if planes is None: planes = [(-ax, o), (ax, o + ax * L)]
    base = o[None] + sec[:, 0:1] * sd[None] + sec[:, 1:2] * upv[None]
    def cut(pn, pp):
        pn = np.asarray(pn, float); pp = np.asarray(pp, float)
        t = ((pp - base) @ pn) / (ax @ pn); return t
    t0, t1 = cut(*planes[0]), cut(*planes[1])
    stations = [(t0, 1.0), (t1, 1.0)] if rings is None else [(t0 + (t1 - t0) * f, sx) for f, sx in rings]
    voff = rng.uniform(0, 3); uoff = rng.uniform(0, 3)
    ns = len(sec); per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([sec, sec[:1]]), axis=0), axis=1))]
    P, N, UV, I = [], [], [], []
    for si, (tt, sx) in enumerate(stations):
        for k in range(ns + 1):
            kk = k % ns
            p = o + sec[kk, 0] * sx * sd + sec[kk, 1] * upv + ax * (tt[kk] if np.ndim(tt) else tt)
            nn = sn[kk, 0] * sd + sn[kk, 1] * upv
            P.append(p); N.append(nn); UV.append((per[k] + uoff, (tt[kk] if np.ndim(tt) else tt) + voff))
    W = ns + 1
    for si in range(len(stations) - 1):
        for k in range(ns):
            if hard and k % 2 == 1: continue
            a, b, c, d = si * W + k, si * W + k + 1, (si + 1) * W + k, (si + 1) * W + k + 1
            I += [(a, b, d), (a, d, c)]
    side = fix_winding(Mesh(P, N, UV, I, mat))
    if rings is not None: weld_normals(side, keep_sharp=40)
    out = [side]
    for ci, (st, sgn) in enumerate(((stations[0], -1), (stations[-1], 1))):
        if not caps[ci]: continue
        tt, sx = st
        ring = [o + sec[k, 0] * sx * sd + sec[k, 1] * upv + ax * (tt[k] if np.ndim(tt) else tt) for k in range(ns)]
        if hard: ring = ring[::2]
        cen = np.mean(ring, 0); cp = np.vstack([cen] + ring)
        nrm = np.asarray(planes[ci][0], float) if rings is None else ax * sgn
        nrm = nrm / np.linalg.norm(nrm)
        loc = np.c_[(cp - o) @ sd, (cp - o) @ upv]
        ang = rng.uniform(0, 2 * math.pi); off = rng.uniform(0.05, 0.075) * np.array([math.cos(ang), math.sin(ang)])
        uv = (loc + off) / 0.2 + 0.5
        ci_ = [(0, 1 + k, 1 + (k + 1) % len(ring)) for k in range(len(ring))]
        out.append(fix_winding(Mesh(cp, np.tile(nrm, (len(cp), 1)), uv, ci_, end)))
    return out

def sticks(q):
    ms = []
    for sx in (-1, 1):
        ms += beam((sx * STK_X, 0, 0), (0, 1, 0), (0, 0, 1), STK_W, STK_D, 0.002, Lq(q, 2, 1, 1), L=STK_L, seed=4 + sx,
                   rings=[(0.0, 0.16), (TIP / STK_L, 1.0), (1.0, 1.0)] if q < 2 else [(0.0, 0.3), (1.0, 1.0)])
    return ms

def staple(cx, cy, rot, q):
    """Flattened-wire T50-type staple, 3/8 in crown pressed into the face; legs vanish into the board."""
    cw, ww, wt = 0.0047, 0.00115, 0.0006
    prof = [(-cw, -0.0001), (-cw + 0.0003, 0.00022), (cw - 0.0003, 0.00022), (cw, -0.0001)] if q == 0 else \
           [(-cw, 0.00022), (cw, 0.00022)]
    c, s = math.cos(rot), math.sin(rot)
    nrm = surf_n(zf, np.array([cx]), np.array([cy]), 1)[0]
    lxd = np.array([c, s, 0.0]); lyd = np.array([-s, c, 0.0])
    def W(a, oy, h):
        x = cx + a * c - oy * s; y = cy + a * s + oy * c
        return np.array([x, y, zf(x, y)]) + nrm * h
    tris, face = [], []
    pts = np.array(prof)
    for k in range(len(pts) - 1):
        (a0, h0), (a1, h1) = pts[k], pts[k + 1]
        tg = np.array([a1 - a0, h1 - h0]); tg /= np.linalg.norm(tg); nn = np.array([-tg[1], tg[0]])
        cr = lambda a, h, ox, oy: W(a + nn[0] * ox * wt / 2, oy * ww / 2, h + nn[1] * ox * wt / 2)
        A = [cr(a0, h0, 1, -1), cr(a0, h0, 1, 1), cr(a1, h1, 1, 1), cr(a1, h1, 1, -1)]
        Bq = [cr(a0, h0, -1, -1), cr(a0, h0, -1, 1), cr(a1, h1, -1, 1), cr(a1, h1, -1, -1)]
        on = nrm * nn[1] + lxd * nn[0]
        tris += [[A[0], A[1], A[2]], [A[0], A[2], A[3]]]; face += [on, on]
        if q == 0 and abs(h1 - h0) < 1e-6:   # wire sides on the crown only (the bends are 0.3 mm)
            tris += [[A[1], Bq[1], Bq[2]], [A[1], Bq[2], A[2]]]; face += [lyd, lyd]
            tris += [[A[0], Bq[3], Bq[0]], [A[0], A[3], Bq[3]]]; face += [-lyd, -lyd]
    return tris, face

def staples(q, used):
    if q >= 2: return []
    tris, face = [], []
    for sx in (-1, 1):
        for k, y in enumerate(STAPLES_Y):
            t, f = staple(sx * STK_X + 0.003 * math.sin(k * 2.1 + sx), y, _staple_rot(sx, k), q); tris += t; face += f
    m = flat_tris(tris, "M_Range_Steel", face=face); m.UV = m.P[:, :2] * 4
    return [m]

# =================================================================== target builder
@functools.lru_cache(maxsize=None)
def _target_cached(used, q):
    return _target_meshes(used, q)

def _target_meshes(used, q, lift=None):
    """lift: optional callable (x, y) -> extra offset for everything applied after a painted marking
    (entry sprites, pasters, mud, tear fringe), so it sits over the paint (see the red X variants)."""
    faces, loop, fr, br = board_faces(used, q)
    ms = list(faces)
    torn = (lambda A, B: A[1] > BH - 0.035 and 0.11 < A[0] < 0.2) if used else None
    ms += edge_mesh(outline(used), q, torn)
    if used:
        ms += torn_flaps(q)
        if q < 2: ms += hole_walls(fr, br, HOLES, q)
    ms += markings(q, used, lift)
    if q < 2: ms += zone_lines(q, used)
    if used and q < 2:
        ms += hole_decals(HOLES, q, lift) + pasters(q, lift)
    ms = [to_target(m) for m in ms]
    ms += sticks(q) + [to_target(m) for m in staples(q, used)]
    return ms

def target_hulls(dy=0.0):
    zlo, zhi = ZM0 - TH, ZF0 + 0.012
    hs = [hull_box(0, BOARD_Y + BH / 2 + dy, (zlo + zhi) / 2, BW, BH, zhi - zlo)]
    for sx in (-1, 1): hs.append(hull_box(sx * STK_X, STK_L / 2 + dy, 0, STK_W, STK_L, STK_D))
    return hs

def target(used):
    def build(q):
        ms = [m.copy() for m in _target_cached(used, q)]
        if q == 0: write_zones("Target_Cardboard_Used" if used else "Target_Cardboard_Fresh", used)
        return ms, target_hulls()
    return build

# =================================================================== zones JSON
def write_zones(aid, used, extra=None):
    d = os.path.join(ROOT, "assets", aid); os.makedirs(d, exist_ok=True)
    tx = lambda poly: [[round(x, 5), round(y + BOARD_Y, 5)] for x, y in poly]
    data = {
        "asset": aid, "units": "metres", "space": "asset local (target): origin = bottom centre of the lath sticks, +Y up, +X right, the printed face looks down +Z",
        "face_plane": {"z": round(ZF0, 5), "normal": [0, 0, 1], "note": "nominal flat print plane; the modelled board bows forward up to ~5 mm. Project hits along -Z onto this plane (drop z)."},
        "scoring": "test zones in 'priority' order; the first polygon containing the hit (x, y) wins. Outside 'board' = miss.",
        "zones": [
            {"name": "head", "priority": 0, "value": 5, "polygon": tx(zone_poly(ZONE_HEAD))},
            {"name": "centre_mass", "priority": 1, "value": 5, "polygon": tx(zone_poly(ZONE_COM))},
            {"name": "torso_inner", "priority": 2, "value": 4, "polygon": tx(zone_mid())},
            {"name": "silhouette", "priority": 3, "value": 3, "polygon": tx(silhouette(0))},
            {"name": "board", "priority": 4, "value": 0, "polygon": tx(outline(used))},
        ],
        "aim_point": [AIM[0], round(AIM[1] + BOARD_Y, 5)],
        "print": {"contour_width_m": LINE_W, "note": "head, centre_mass and torso_inner are printed as black contours of exactly these polygons; values stencilled inside each zone; aiming cross at aim_point"},
        "snap": {"stand_asset": "Target_Stand", "target_origin_in_stand_space": list(SNAP),
                 "note": "place the target's origin at this point of Target_Stand (no rotation): the stick tips rest on the crossbar inside the two sleeves at x = +-0.275"},
        "sticks": {"x": [-STK_X, STK_X], "section_m": [STK_W, STK_D], "length_m": STK_L, "board_bottom_y": round(BOARD_Y, 4)},
    }
    if used:
        data["holes"] = [{"x": round(h["x"], 4), "y": round(h["y"] + BOARD_Y, 4), "pasted": i in PASTERS and not PASTERS[i][2]} for i, h in enumerate(HOLES)]
    if extra: data.update(extra)
    with open(os.path.join(d, f"{aid}_zones.json"), "w") as f: json.dump(data, f, indent=1)

# =================================================================== stand
def nail(p, nrm, q, seed=0):
    """Common nail head, 7 mm, a hair proud of the wood; LOD0 has the slight dome."""
    nrm = np.asarray(nrm, float); nrm = nrm / np.linalg.norm(nrm)
    pts = [(0.0036, -0.0003), (0.0036, 0.00042), (0.0022, 0.00066), (0.0, 0.00074)] if q == 0 else [(0.0036, -0.0002), (0.0036, 0.0005), (0.0, 0.0006)]
    m = lathe(pts, Lq(q, 8, 6, 6), "M_Range_Steel", sharp=50)
    rng = np.random.default_rng(seed)
    a = np.array([0, 1.0, 0]); v = np.cross(a, nrm); cth = float(a @ nrm)
    if np.linalg.norm(v) < 1e-9: R = np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + vx + vx @ vx / (1 + cth)
    M = np.eye(4); M[:3, :3] = R @ Ry(rng.uniform(0, 6.28))[:3, :3] @ Rx(rng.uniform(-0.06, 0.06))[:3, :3]; M[:3, 3] = p
    m = m.xf(M); m.UV = m.P[:, [0, 2]] * 4; return m

BR_C1 = 0.345                  # brace upper face: |z| + y = BR_C1
CHEEK_Z = 0.0105 + L2          # outer face of a sleeve cheek

def brace_corners(x, sz):
    """8 corners of a 45-degree brace (bottom cut level on the foot, top cut plumb on the cheek)."""
    s2 = math.sqrt(2); c1, c2 = BR_C1, BR_C1 - L2 * s2
    quad = [(c1 - L2, L2), (c2 - L2, L2), (CHEEK_Z, c2 - CHEEK_Z), (CHEEK_Z, c1 - CHEEK_Z)]
    return np.array([(x + dx, ay, sz * az) for dx in (-W2 / 2, W2 / 2) for (az, ay) in quad])

def stand_parts(q):
    sg, r = Lq(q, 2, 1, 1), Lq(q, 0.0032, 0.0032, 0.004)
    ms, nails = [], []
    def lum(o, ax, up, w, h, L=None, planes=None, mat="M_Lumber_Pine", seed=0):
        ms.extend(beam(o, ax, up, w, h, r, sg, L=L, planes=planes, mat=mat, seed=seed))
    s2 = math.sqrt(2)
    for k, sx in enumerate((-1, 1)):
        x = sx * STK_X
        lum((x, L2 / 2, -FOOT_L / 2), (0, 0, 1), (0, 1, 0), W2, L2, L=FOOT_L, mat="M_Lumber_PineDirt", seed=10 + k)   # foot
        # sleeve: two 2x4 cheeks (front/back) + two lath spacers -> 40 x 21 mm pocket for the stick
        for sz in (-1, 1):
            lum((x, BAR_TOP, sz * (0.0105 + L2 / 2)), (0, 1, 0), (0, 0, 1), W2, L2, L=SLV_H, seed=20 + k * 2 + (sz > 0))
        for sxx in (-1, 1):
            lum((x + sxx * 0.033, BAR_TOP, 0), (0, 1, 0), (0, 0, 1), 0.026, 0.021, L=SLV_H, seed=30 + k * 2 + (sxx > 0))
        for sz in (-1, 1):   # braces
            cm = BR_C1 - L2 * s2 / 2
            ax = np.array([0, 1, -sz]) / s2; upv = np.array([0, 1, sz]) / s2
            lum((x, L2, sz * (cm - L2)), ax, upv, W2, L2, planes=[((0, -1, 0), (0, L2, 0)), ((0, 0, -sz), (0, 0, sz * CHEEK_Z))], seed=40 + k * 2 + (sz > 0))
            az = CHEEK_Z + 0.032; nails.append(nail((x + 0.012, BR_C1 - az, sz * az), upv, q, 1 + k * 4 + (sz > 0)))
            az = BR_C1 - L2 - 0.03; nails.append(nail((x - 0.015, BR_C1 - az, sz * az), upv, q, 2 + k * 4 + (sz > 0)))
            for j, (dx, y) in enumerate(((-0.033, BAR_TOP + 0.04), (0.033, BAR_TOP + 0.075), (-0.033, BAR_TOP + 0.262), (0.033, BAR_TOP + 0.283))):
                if q > 0 and j % 2: continue
                nails.append(nail((x + dx, y, sz * CHEEK_Z), (0, 0, sz), q, 50 + j + k * 10 + (sz > 0) * 5))
        for dz in (-0.022, 0.024):   # crossbar into the feet
            nails.append(nail((x + 0.030 * sx, BAR_TOP, dz), (0, 1, 0), q, 70 + k + int(dz > 0) * 3))
    lum((-BAR_L / 2, L2 * 1.5, 0), (1, 0, 0), (0, 1, 0), W2, L2, L=BAR_L, seed=5)        # crossbar on the feet
    deco = []
    if q < 2:
        deco.append(_flat_decal((0.0, BAR_TOP + 0.0004, 0.0), (1, 0, 0), (0, 0, -1), "lane", 0.20, 0.046))      # stencilled lane number
        deco.append(_flat_decal((STK_X, BAR_TOP + 0.17, CHEEK_Z + 0.0004), (1, 0, 0), (0, 1, 0), "grade", 0.075, 0.035))  # mill grade stamp
    if q == 0:
        for (x, z) in ((STK_X + 0.030, -0.022), (-STK_X - 0.030, 0.024)):
            deco.append(_flat_decal((x - 0.004, BAR_TOP + 0.0003, z + 0.006), (1, 0, 0), (0, 0, -1), "hammer", 0.02, 0.02))
    if q >= 2: nails = []
    return ms + nails + deco

def _flat_decal(c, u, v, name, w, h):
    """Planar atlas quad at c; u = right, v = up (as seen from the front of the decal)."""
    c, u, v = (np.asarray(a, float) for a in (c, u, v))
    px, py, pw, ph, _, _ = LAYOUT[name]
    P = np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2])
    UV = np.array([(px, py + ph), (px + pw, py + ph), (px + pw, py), (px, py)], float) / 1024
    n = np.cross(u, v); n /= np.linalg.norm(n)
    return fix_winding(Mesh(P, np.tile(n, (4, 1)), UV, [(0, 1, 2), (0, 2, 3)], "M_Target_Print"))

def stand_hulls():
    hs = [hull_box(0, L2 * 1.5, 0, BAR_L, L2, W2)]
    for sx in (-1, 1):
        x = sx * STK_X
        hs.append(hull_box(x, L2 / 2, 0, W2, L2, FOOT_L))
        for sz in (-1, 1): hs.append(hull_box(x, BAR_TOP + SLV_H / 2, sz * (0.0105 + L2 / 2), W2, SLV_H, L2))
        for sxx in (-1, 1): hs.append(hull_box(x + sxx * 0.033, BAR_TOP + SLV_H / 2, 0, 0.026, SLV_H, 0.021))
        for sz in (-1, 1): hs.append(_hull_from_hex(brace_corners(x, sz)))
    return hs

def _hull_from_hex(P):
    """Convex hull of 8 points (two parallel quads) as triangles, outward wound."""
    c = P.mean(0); tri = []
    n = len(P)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nn = np.cross(P[j] - P[i], P[k] - P[i]); L = np.linalg.norm(nn)
                if L < 1e-12: continue
                d = (P - P[i]) @ nn / L
                if (d > 1e-7).any() and (d < -1e-7).any(): continue
                if (d > 1e-7).any(): tri.append((i, k, j))
                else: tri.append((i, j, k))
    # drop duplicate coplanar triangulations: keep a fan per plane
    planes = {}
    for t in tri:
        nn = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]); nn /= np.linalg.norm(nn)
        key = tuple(np.round(np.r_[nn, nn @ P[t[0]]], 5))
        planes.setdefault(key, set()).update(t)
    I = []
    for key, vs in planes.items():
        nn = np.array(key[:3]); vs = list(vs); cc = P[vs].mean(0)
        e1 = P[vs[0]] - cc; e1 /= np.linalg.norm(e1); e2 = np.cross(nn, e1)
        vs.sort(key=lambda v: math.atan2((P[v] - cc) @ e2, (P[v] - cc) @ e1))
        for k in range(1, len(vs) - 1): I.append((vs[0], vs[k], vs[k + 1]))
    return Mesh(P, P - c, np.zeros((len(P), 2)), I, "UCX")

def stand_builder(q):
    return stand_parts(q), stand_hulls()

def onstand_builder(q):
    ms = stand_parts(q)
    for m in _target_cached(False, q):
        m = m.copy(); m.P = m.P + np.array(SNAP); m.node = "Target"; m.pivot = tuple(SNAP); ms.append(m)
    return ms, stand_hulls() + target_hulls(SNAP[1])

# =================================================================== red painted X (no-shoot variants)
# Client design: the human-silhouette practice targets on the cat's range are crossed out with a big hand-brushed
# red enamel X. The X is one planar decal (node "PaintX", parented like the board, so it rides the knock-down rig)
# a fraction of a millimetre over the printed face: alpha-tested, its own texture set (T_Range_PaintX_*), and
# the mesh hugs the paint. It was painted after printing and BEFORE the shooting: on the used board the decal
# is cut by the bullet holes and clipped by the torn top edge, and the entry sprites, pasters, mud and tear
# fringe are lifted over it.
PX_DOM = (-0.30, 0.30, 0.02, 0.92)       # texture domain, board coords x0, x1, y0, y1 (u -> +x, v -> -y)
PX_RES = 2048                            # BC / N resolution (ORM is half)
PX_T0 = 70e-6                            # nominal brushed enamel film, m
# strokes in painting order (the second goes over the first): start, end, width (3-in. sash brush), bow, seed
PX_STROKES = (dict(a=(-0.178, 0.858), b=(0.214, 0.112), w=0.078, bow=0.008, seed=11),
              dict(a=(0.166, 0.906), b=(-0.222, 0.118), w=0.071, bow=-0.006, seed=23))
PX_OFF = (0.0008, 0.001, 0.0022)         # decal height over the face per LOD (print <= 0.5 mm; LOD2 markings at 1.5 mm)
PX_OFF_EDGE = (0.0003, 0.0005, 0.0012)   # ... eased down within 4 mm of the board's cut / torn edge
PX_LIFT = (0.00075, 0.001)               # entry sprites, pasters, mud and tear fringe go this much higher (LOD0, LOD1)
PX_CLEAR = (0.0003, 0.0004, 0.0006)      # minimum height over anything under the paint (board facets, print) at its vertices
PX_TEAR_RIM = 0.003                      # the paint film cracked back this far from the tear (the liner flaps are bare)
PX_RED = (146, 18, 14)                   # enamel, sRGB (a full coat)

def _n1(n, beta, seed):
    """1D power-law noise (amplitude ~ k^-beta), zero mean, unit std."""
    F = np.fft.rfft(np.random.default_rng(seed).standard_normal(n)); k = np.arange(len(F), dtype=float); k[0] = 1
    F /= k ** beta; F[0] = 0; r = np.fft.irfft(F, n); return r / (r.std() + 1e-12)

def _lerp1(arr, x0, dx, x):
    """Linear interpolation of a regularly sampled 1D array at x (clamped)."""
    f = np.clip((x - x0) / dx, 0, len(arr) - 1.000001); i = f.astype(np.int64); t = f - i
    return arr[i] * (1 - t) + arr[i + 1] * t

class _Brush:
    """One brushed stroke: centreline with a slight hand bow, ragged edges, paint load running out along the
    stroke (dry-brush streaks at the end), bristle striations, a few splayed bristle trails and flicked spatter."""
    def __init__(self, a, b, w, bow, seed):
        self.A = np.array(a, float); B = np.array(b, float); self.L = float(np.linalg.norm(B - self.A))
        self.t = (B - self.A) / self.L; self.n = np.array([-self.t[1], self.t[0]]); self.w, self.bow = w, bow
        rng = np.random.default_rng(seed); L = self.L
        self.s0, self.ds = -0.03, 0.00025; ns = int((L + 0.08) / self.ds) + 1
        S = self.s0 + np.arange(ns) * self.ds; u = np.clip(S / L, 0, 1)
        hw = w / 2 * (1 + 0.035 * _n1(ns, 2.2, seed + 1)) * (1 + 0.05 * np.exp(-((S - 0.05) / 0.05) ** 2)) * (1 - 0.12 * _ss(0.75, 1.0, u))
        rag = lambda k: 0.0011 * _n1(ns, 2.0, seed + k) + 0.00028 * _n1(ns, 0.55, seed + k + 1) + 0.0005 * _n1(ns, 1.2, seed + k + 2)
        self.eL, self.eR = hw + rag(2), hw + rag(5)
        self.load = (0.8 + 0.6 * np.exp(-np.clip(S, 0, None) / 0.07)) * (1 - 0.3 * _ss(0.5, 1.0, u)) * (1 + 0.07 * _n1(ns, 1.8, seed + 8))
        # across-brush profiles: touchdown edge, lift-off edge (outer bristles lift first)
        self.dv0, self.dv = -0.07, 0.0001; nv = 1401; V = self.dv0 + np.arange(nv) * self.dv
        self.start = 0.0024 * _n1(nv, 1.3, seed + 9) + 0.0008 * _n1(nv, 0.5, seed + 12) + 0.12 * V
        self.end = L + 0.006 * _n1(nv, 1.1, seed + 10) - 0.028 * (np.abs(V) / (w / 2)) ** 3
        # bristle field: s along rows (1 mm), across columns (0.1 mm); streaks run along the stroke
        self.bs0, self.bds = -0.03, 0.001; nb = int((L + 0.08) / self.bds) + 1
        F = np.fft.fft2(rng.standard_normal((nb, nv)))
        fs = np.fft.fftfreq(nb, self.bds)[:, None]; fv = np.fft.fftfreq(nv, self.dv)[None, :]
        F *= np.exp(-(fs * 0.045) ** 2) * (np.abs(fv) + 40.0) ** -0.8 * np.exp(-(fv * 0.0003) ** 2)
        Bf = np.real(np.fft.ifft2(F)); self.B = (Bf - Bf.mean()) / Bf.std()
        # bristle grooves: the zero crossings of a streaky band-pass field are long, nearly parallel lines
        G = np.fft.fft2(np.random.default_rng(seed + 13).standard_normal((nb, nv)))
        G *= np.exp(-(fs * 0.12) ** 2) * np.exp(-((np.abs(fv) - 900.0) / 450.0) ** 2)
        Gf = np.real(np.fft.ifft2(G)); self.G = Gf / Gf.std()
        # splayed single-bristle trails just outside an edge
        self.trails = [dict(side=rng.choice((-1, 1)), s0=rng.uniform(0.25, 0.92) * L, ln=rng.uniform(0.015, 0.07),
                            e0=rng.uniform(0.0006, 0.0022), dr=rng.uniform(-0.0012, 0.0012), wd=rng.uniform(0.00022, 0.00045))
                       for _ in range(int(rng.integers(4, 7)))]
        # flicked spatter: past the lift-off end, a few at the touchdown
        sp = []
        for k in range(int(rng.integers(14, 20))):
            ss_ = L + rng.uniform(-0.01, 0.035) if k % 4 else rng.uniform(-0.012, 0.01)
            sp.append((ss_, rng.normal(0, 0.016), rng.uniform(0.00022, 0.0009) * (1.6 if rng.random() < 0.15 else 1)))
        self.spatter = sp

    def local(self, X, Y):
        rx, ry = X - self.A[0], Y - self.A[1]
        s = rx * self.t[0] + ry * self.t[1]; p = rx * self.n[0] + ry * self.n[1]
        u = np.clip(s / self.L, 0, 1); return s, p - 4 * self.bow * u * (1 - u)

    def bristle(self, s, d, B=None):
        fi = np.clip((s - self.bs0) / self.bds, 0, self.B.shape[0] - 1.000001); fj = np.clip((d - self.dv0) / self.dv, 0, self.B.shape[1] - 1.000001)
        i, j = fi.astype(np.int64), fj.astype(np.int64); ti, tj = fi - i, fj - j
        B = self.B if B is None else B
        return (B[i, j] * (1 - ti) + B[i + 1, j] * ti) * (1 - tj) + (B[i, j + 1] * (1 - ti) + B[i + 1, j + 1] * ti) * tj

    def fields(self, X, Y, px):
        """Soft coverage (0..1) and film thickness (units of PX_T0) on board-space sample points."""
        s, d = self.local(X, Y)
        cov = np.zeros(X.shape); T = np.zeros(X.shape)
        near = (np.abs(d) < 0.07) & (s > -0.03) & (s < self.L + 0.05)
        s, d = s[near], d[near]
        e = np.where(d >= 0, _lerp1(self.eL, self.s0, self.ds, s), _lerp1(self.eR, self.s0, self.ds, s))
        c_edge = e - np.abs(d)                                         # >0 inside the edges, metres
        q0 = s - _lerp1(self.start, self.dv0, self.dv, d)              # past the touchdown edge
        q1 = _lerp1(self.end, self.dv0, self.dv, d) - s                # before the lift-off edge
        r = 0.006                                                      # rounded touchdown corners
        cr = np.where((c_edge < r) & (q0 < r), r - np.hypot(r - np.clip(c_edge, None, r), r - np.clip(q0, None, r)), 1.0)
        Bv = self.bristle(s, d); u = s / self.L
        groove = np.exp(-(self.bristle(s, d, self.G) / 0.22) ** 2) * (0.6 + 0.4 * np.clip(-Bv, 0, 1))
        thr = -3.2 + 4.3 * _ss(0.7, 1.03, u)                           # paint running out: streaks break up
        dry = Bv - thr
        sd = np.minimum.reduce([c_edge, q0, q1, cr])
        c = np.clip(0.5 + sd / px, 0, 1) * np.clip(0.5 + dry / 0.22, 0, 1)
        v = np.abs(d) / np.maximum(e, 1e-4)
        t = (_lerp1(self.load, self.s0, self.ds, s) * (1 + 0.25 * Bv) * (1 - 0.4 * groove) * (1 + 0.2 * np.exp(-((v - 0.93) / 0.05) ** 2))
             * np.clip(dry / 1.1, 0.15, 1) * _ss(0.0, 0.0005, sd))
        # bristle trails
        for tr in self.trails:
            k = (s - tr["s0"]) / tr["ln"]; m = (k > 0) & (k < 1)
            if not m.any(): continue
            off = e + tr["e0"] + tr["dr"] * k
            dd = np.abs(tr["side"] * d - off) - tr["wd"] / 2 * np.sin(np.pi * np.clip(k, 0, 1)) ** 0.5
            ct = np.where(m, np.clip(0.5 - dd / px, 0, 1), 0)
            t = np.where(ct > c, 0.45, t); c = np.maximum(c, ct)
        cov[near], T[near] = c, np.where(c > 0, np.maximum(t, 0.1), 0)
        for (ss_, dd_, rr) in self.spatter:
            cx, cy = self.A + self.t * ss_ + self.n * dd_
            m = (np.abs(X - cx) < 0.003) & (np.abs(Y - cy) < 0.003)
            if not m.any(): continue
            rd = np.hypot(X[m] - cx, Y[m] - cy); cd = np.clip(0.5 + (rr - rd) / px, 0, 1)
            T[m] = np.where(cd > cov[m], 0.9 * np.sqrt(np.clip(1 - (rd / rr) ** 2, 0.05, 1)), T[m]); cov[m] = np.maximum(cov[m], cd)
        return cov, T

@functools.lru_cache(maxsize=None)
def _px_brushes():
    return tuple(_Brush(**k) for k in PX_STROKES)

def _isect(p, u, q, v):
    M = np.array([[u[0], -v[0]], [u[1], -v[1]]]); a = np.linalg.solve(M, q - p); return p + u * a[0]

@functools.lru_cache(maxsize=None)
def _px_drips():
    """Runs of paint hanging from the strokes' lower edges where the paint was heaviest: under the crossing,
    from the first stroke's loaded touchdown, a short one off the second stroke's upper arm. Each run starts
    3 mm inside the painted edge found straight above its x."""
    b1, b2 = _px_brushes()
    # the first stroke's lower edge faces down-left (its right side), the second's down-right (its left side)
    xc = _isect(b1.A - b1.n * b1.w / 2, b1.t, b2.A + b2.n * b2.w / 2, b2.t)      # bottom corner of the crossing
    s1, s2 = 0.075, 0.21 * b2.L
    cand = [(xc[0] + 0.004, xc[1], 0.066, 0.0034, 0.0044, 1.55, 31),
            (*(b1.A + b1.t * s1 - b1.n * b1.w / 2 * 0.9), 0.044, 0.003, 0.0042, 1.5, 37),
            (*(b2.A + b2.t * s2 + b2.n * b2.w / 2 * 0.9), 0.023, 0.0026, 0.0036, 1.45, 41)]
    out = []
    for x, y, ln, w, neck, bead, seed in cand:
        ys = y + np.arange(-0.03, 0.03, 0.00025); xs = np.full_like(ys, x)
        c = np.max([br.fields(xs, ys, 0.0003)[0] for br in (b1, b2)], 0) > 0.95
        run = np.array([c[i:i + 40].all() for i in range(len(c))])     # 1 cm of solid paint (not a bristle trail or a fleck)
        y_edge = ys[np.argmax(run)]                                    # the stroke's edge straight above x
        out.append(dict(x=x, y=y_edge + 0.003, ln=ln + 0.003, w=w, neck=neck, bead=bead, seed=seed))
    return out

def _drip_fields(X, Y, px):
    cov = np.zeros(X.shape); T = np.zeros(X.shape)
    for dr in _px_drips():
        rng = np.random.default_rng(dr["seed"])
        m = (np.abs(X - dr["x"]) < 0.014) & (Y < dr["y"] + 0.004) & (Y > dr["y"] - dr["ln"] - 0.008)
        x, y = X[m], Y[m]; dep = dr["y"] - y                           # depth below the origin
        ph = rng.uniform(0, 6.3, 3)
        xc = dr["x"] + 0.0006 * np.sin(dep / 0.011 + ph[0]) + 0.0004 * np.sin(dep / 0.0047 + ph[1]) + 0.025 * dep * rng.uniform(-0.06, 0.06)
        k = np.clip(dep / dr["ln"], 0, 1)
        wd = dr["w"] * (1 + 0.12 * np.sin(dep / 0.006 + ph[2])) * (1 - 0.15 * k) + (dr["neck"] - dr["w"]) * np.exp(-np.clip(dep, 0, None) / 0.003)
        bh, bw = dr["w"] * dr["bead"] * 1.35, dr["w"] * dr["bead"]       # bead at the end of the run
        by = dr["y"] - dr["ln"] + bh * 0.5
        sd_run = np.minimum.reduce([wd / 2 - np.abs(x - xc), dep + 0.004, y - by + 0.2 * bh])
        eb = np.hypot((x - xc) / (bw / 2), (y - by) / (bh / 2))
        sd_bead = (1 - eb) * min(bw, bh) / 2
        sd = np.maximum(sd_run, sd_bead)
        c = np.clip(0.5 + sd / px, 0, 1)
        prof = np.sqrt(np.clip(1 - ((x - xc) / (np.maximum(wd, 1e-4) / 2)) ** 2, 0, 1))
        t = np.where(sd_bead > sd_run, 4.6 * np.sqrt(np.clip(1 - eb ** 2, 0, 1)), (2.2 + 0.8 * np.exp(-np.clip(dep, 0, None) / 0.006)) * prof)
        t *= _ss(-0.004, 0.003, dep)                                   # grows out of the stroke's film, no step at the top
        cm = cov[m]; T[m] = np.where(c > cm, np.maximum(t, 0.2), T[m]); cov[m] = np.maximum(cm, c)
    return cov, T

def _blur_fft(a, sx, sy):
    """Gaussian blur (sigma in pixels along x / y) by FFT; the paint never reaches the borders."""
    h, w = a.shape; fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.rfftfreq(w)[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (math.pi ** 2) * ((fx * sx) ** 2 + (fy * sy) ** 2)), s=a.shape)

def paintx_fields(nx, ny):
    """The X on a (ny, nx) grid over PX_DOM (row 0 = top). Returns X, Y, paint coverage, film thickness
    (PX_T0 units, the strokes add up where they cross), drip mask, soak (oil halo) coverage and final alpha."""
    x0, x1, y0, y1 = PX_DOM; dx, dy = (x1 - x0) / nx, (y1 - y0) / ny; px = min(dx, dy) * 1.1
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * dx, y1 - (np.arange(ny) + 0.5) * dy)
    cov = np.zeros(X.shape); T = np.zeros(X.shape)
    for br in _px_brushes():                                          # the strokes add up where they cross
        c, t = br.fields(X, Y, px); T += t * c; cov = np.maximum(cov, c)
    cd, td = _drip_fields(X, Y, px)
    T = np.where(cd > 0, np.maximum(T, td * cd), T); cov = np.maximum(cov, cd)
    cov *= np.clip(0.5 + (BH - Y) / px, 0, 1)                         # nothing past the top edge
    # the enamel's oil wicks into the kraft ahead of the pigment: a thin feathery darker fringe, further along the
    # (mostly horizontal) liner fibres than across them
    fib = _blur_fft(np.random.default_rng(77).standard_normal(X.shape), 0.0012 / dx, 0.00012 / dy)
    fib /= fib.std() + 1e-12
    H = _blur_fft(cov * np.clip(T / 1.2, 0, 1), 0.0007 / dx, 0.0003 / dy)     # thin dry-brushed paint has little oil to give
    soak = np.clip(0.5 + (H - np.clip(0.3 - 0.14 * fib, 0.1, 0.6)) / 0.04, 0, 1) * np.clip(0.5 + (BH - Y) / px, 0, 1)
    alpha = np.maximum(cov, soak)
    return dict(X=X, Y=Y, dx=dx, dy=dy, cov=cov, T=T, drip=cd, soak=soak, alpha=alpha)

# ------------------------------------------------------------------- decal outline (hugs the paint, per LOD)
def _maxf(a, rx, ry):
    """Separable max filter (rectangular dilation) by rx / ry pixels."""
    t = a.copy()
    for k in range(1, rx + 1): t[:, k:] = np.maximum(t[:, k:], a[:, :-k]); t[:, :-k] = np.maximum(t[:, :-k], a[:, k:])
    o = t.copy()
    for k in range(1, ry + 1): o[k:] = np.maximum(o[k:], t[:-k]); o[:-k] = np.maximum(o[:-k], t[k:])
    return o

_MS = {1: (("L", "B"),), 2: (("B", "R"),), 3: (("L", "R"),), 4: (("T", "R"),), 5: (("T", "R"), ("B", "L")), 6: (("T", "B"),),
       7: (("T", "L"),), 8: (("L", "T"),), 9: (("T", "B"),), 10: (("L", "T"), ("R", "B")), 11: (("T", "R"),), 12: (("L", "R"),),
       13: (("B", "R"),), 14: (("L", "B"),)}

def _contours(M):
    """Marching squares on a 0/1 grid (row 0 = top): closed loops as (col, row) points (pixel-centre units)."""
    M = np.pad(M.astype(np.int64), 1)
    case = M[:-1, :-1] * 8 + M[:-1, 1:] * 4 + M[1:, 1:] * 2 + M[1:, :-1]
    adj = {}
    for r, c in zip(*np.nonzero((case > 0) & (case < 15))):
        ek = {"T": ("h", r, c), "B": ("h", r + 1, c), "L": ("v", r, c), "R": ("v", r, c + 1)}
        for a, b in _MS[int(case[r, c])]:
            adj.setdefault(ek[a], []).append(ek[b]); adj.setdefault(ek[b], []).append(ek[a])
    pt = lambda e: (e[2] + 0.5 - 1, e[1] - 1) if e[0] == "h" else (e[2] - 1, e[1] + 0.5 - 1)
    seen, loops = set(), []
    for e0 in adj:
        if e0 in seen: continue
        loop, prev, cur = [], None, e0
        while True:
            seen.add(cur); loop.append(pt(cur))
            a = adj[cur]; prev, cur = cur, (a[0] if a[0] != prev else a[1])
            if cur == e0: break
        loops.append(np.array(loop, float))
    return loops

def _dp(P, tol):
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True; st = [(0, len(P) - 1)]
    while st:
        i, j = st.pop()
        if j <= i + 1: continue
        d = P[j] - P[i]; L = math.hypot(*d); sg = P[i + 1:j] - P[i]
        dist = np.abs(sg[:, 0] * d[1] - sg[:, 1] * d[0]) / L if L > 1e-12 else np.hypot(sg[:, 0], sg[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol: keep[i + 1 + k] = True; st += [(i, i + 1 + k), (i + 1 + k, j)]
    return P[keep]

def _simple(P):
    """True if the closed polygon has no crossing edges."""
    A = P; B = np.roll(P, -1, 0); n = len(P)
    def orient(p, q, r): return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    for i in range(n):
        j = np.arange(i + 2, n) if i else np.arange(2, n - 1)
        if not len(j): continue
        o1 = orient(A[i], B[i], A[j]); o2 = orient(A[i], B[i], B[j]); o3 = orient(A[j], B[j], A[i]); o4 = orient(A[j], B[j], B[i])
        if np.any((o1 * o2 < 0) & (o3 * o4 < 0)): return False
    return True

@functools.lru_cache(maxsize=None)
def _px_alpha_lo():
    F = paintx_fields(1024, 1024); return F["alpha"], F["dx"], F["dy"]

PX_DIL = ((0.006, 0.0025), (0.010, 0.004), (0.016, 0.007))    # per LOD: outline margin around the paint, simplification

@functools.lru_cache(maxsize=None)
def _px_outline(used, q):
    """Simple polygon (board coords) around everything the X texture paints at LOD q. On the used board, bullet
    holes next to the paint are pulled inside so the decal can be cut around them."""
    a, dx, dy = _px_alpha_lo(); x0, x1, y0, y1 = PX_DOM; ny, nx = a.shape
    m = (a > 0.004).astype(np.uint8)
    if used:
        cy, cx = np.mgrid[0:ny, 0:nx]; X = x0 + (cx + 0.5) * dx; Y = y1 - (cy + 0.5) * dy
        for h in HOLES:
            near = np.hypot(X - h["x"], Y - h["y"]) < 0.016
            if (m[near] > 0).any(): m[np.hypot(X - h["x"], Y - h["y"]) < 0.0095] = 1
    dil, tol = PX_DIL[q]
    m = _maxf(m, int(math.ceil(dil / dx)), int(math.ceil(dil / dy)))
    loops = _contours(m)
    area = lambda L: abs(np.sum(L[:, 0] * np.roll(L[:, 1], -1) - np.roll(L[:, 0], -1) * L[:, 1])) / 2
    L = max(loops, key=area)
    P = np.c_[x0 + (L[:, 0] + 0.5) * dx, y1 - (L[:, 1] + 0.5) * dy]
    k = int(np.argmax(np.hypot(*(P - P[0]).T)))
    P = np.vstack([_dp(P[:k + 1], tol)[:-1], _dp(np.vstack([P[k:], P[:1]]), tol)[:-1]])
    assert _simple(P), "paint outline self-intersects"
    return tuple(map(tuple, P))

def _px_lift(q):
    """(x, y) -> extra height at LOD q for decals applied after the painting that land on or next to the paint."""
    poly = _px_outline(True, 0)
    return lambda x, y: PX_LIFT[q] if (_pip([(x, y)], poly)[0] or _seg_dist([(x, y)], [poly])[0] < 0.02) else 0.0

def _clip_half(poly, nrm, c):
    """Sutherland-Hodgman: keep the part of a convex polygon with nrm . p <= c."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = nrm[0] * p[0] + nrm[1] * p[1] - c, nrm[0] * q[0] + nrm[1] * q[1] - c
        if fp <= 0: out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp): t = fp / (fp - fq); out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out

def _px_clip(P2, tri, used):
    """Clip the decal triangles to the board: the top edge, and on the used board the torn notch minus a bare rim
    PX_TEAR_RIM wide (TEAR is a function of x, so the board top is convex inside each slab between two tear points)."""
    if used:
        xs = [p[0] for p in TEAR]; slabs = [(-1.0, xs[0], (0.0, 1.0), BH)]
        for i in range(len(TEAR) - 1):
            m_ = (TEAR[i + 1][1] - TEAR[i][1]) / (xs[i + 1] - xs[i])
            slabs.append((xs[i], xs[i + 1], (-m_, 1.0), TEAR[i][1] - m_ * xs[i] - PX_TEAR_RIM * math.hypot(m_, 1.0)))
        slabs.append((xs[-1], 1.0, (0.0, 1.0), BH))
        ylim = min(p[1] for p in TEAR) - PX_TEAR_RIM * 3
    else:
        slabs, ylim = [(-1.0, 1.0, (0.0, 1.0), BH)], BH
    pts = [tuple(p) for p in P2]; idx = {}
    def vid(p):
        k = (round(p[0], 9), round(p[1], 9))
        if k not in idx: idx[k] = len(pts); pts.append(p)
        return idx[k]
    out = []
    for t in tri:
        tp = [pts[i] for i in t]
        if max(p[1] for p in tp) <= ylim: out.append(tuple(t)); continue
        for xlo, xhi, nrm, c in slabs:
            if max(p[0] for p in tp) <= xlo or min(p[0] for p in tp) >= xhi: continue
            poly = _clip_half(_clip_half(_clip_half(tp, (-1.0, 0.0), -xlo), (1.0, 0.0), xhi), nrm, c)
            if len(poly) < 3: continue
            ids = []
            for p in poly:
                hit = [t[k] for k in range(3) if p == tp[k]]
                ids.append(hit[0] if hit else vid(p))
            for k in range(1, len(ids) - 1): out.append((ids[0], ids[k], ids[k + 1]))
    return np.array(pts, float), np.array(out, np.int64)

def _px_under(used, q):
    """Front-facing triangles (board coords) of everything the paint covers at LOD q: the board face facets and the
    print laid before the painting (decals whose vertices sit at most 0.5 mm over the face; 1.5 mm at LOD2)."""
    hp = HOLES if (used and q < 2) else (); lim = 0.0016 if q == 2 else 0.00056; out = []
    for m in _target_cached(used, q):
        if m.node is not None or m.mat not in ("M_Cardboard_Target", "M_Target_InkOD", "M_Target_Print") or not len(m.I): continue
        P = m.P - np.array([0.0, BOARD_Y, 0.0])
        if np.median(P[:, 2] - zf(P[:, 0], P[:, 1], hp)) > lim: continue
        t = P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); L = np.linalg.norm(fn, axis=1) + 1e-18
        out.append(t[fn[:, 2] / L > 0.3])
    return np.concatenate(out)

def _z_over(T, pts):
    """Highest z of the triangle soup T (k,3,3) at the points (n,2); -inf where none covers."""
    z = np.full(len(pts), -np.inf); mn, mx = T[:, :, :2].min(1), T[:, :, :2].max(1)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); ok = np.abs(det) > 1e-14
    for i, p in enumerate(np.asarray(pts, float)):
        k = np.nonzero(ok & (p[0] >= mn[:, 0] - 1e-9) & (p[0] <= mx[:, 0] + 1e-9) & (p[1] >= mn[:, 1] - 1e-9) & (p[1] <= mx[:, 1] + 1e-9))[0]
        if not len(k): continue
        l1 = ((b[k, 1] - c[k, 1]) * (p[0] - c[k, 0]) + (c[k, 0] - b[k, 0]) * (p[1] - c[k, 1])) / det[k]
        l2 = ((c[k, 1] - a[k, 1]) * (p[0] - c[k, 0]) + (a[k, 0] - c[k, 0]) * (p[1] - c[k, 1])) / det[k]
        l3 = 1 - l1 - l2; h = (l1 >= -1e-7) & (l2 >= -1e-7) & (l3 >= -1e-7)
        if h.any(): z[i] = np.max((l1 * a[k, 2] + l2 * b[k, 2] + l3 * c[k, 2])[h])
    return z

def paintx_mesh(used, q):
    """The X decal at LOD q, in target space, node PaintX (pivot = target origin)."""
    outer = list(_px_outline(used, q)); holes, rims = [], []
    if used and q < 2:      # the shots went through the paint: cut the same jagged entry rings as the board face
        fr, _ = hole_rings(HOLES, q)
        for h, r in zip(HOLES, fr):
            if not (_pip(r, outer).all() and _seg_dist(r, [outer]).min() > 0.002): continue
            holes.append(r.tolist())
            # a ring of vertices just past the printed lines' gap round the hole: the paint follows the dimple inside it
            rr = h["r"] * h["el"] * 1.16 + 0.0016; a = h["rot"] + np.arange(10) * math.pi / 5
            c = np.c_[h["x"] + rr * np.cos(a), h["y"] + rr * np.sin(a)]
            if _pip(c, outer).all() and _seg_dist(c, [outer]).min() > 0.001: rims.append(c.tolist())
    P2, tri, _ = triangulate(outer, rims, holes, (0.035, 0.06, 0.12)[q], seed=50 + q)
    P2, tri = _px_clip(P2, tri, used)
    used_v = np.unique(tri); remap = -np.ones(len(P2), np.int64); remap[used_v] = np.arange(len(used_v)); P2 = P2[used_v]; tri = remap[tri]
    hp = HOLES if (used and q < 2) else ()
    f = lambda a, b: zf(a, b, hp)
    N = surf_n(f, P2[:, 0], P2[:, 1], 1)
    off = PX_OFF_EDGE[q] + (PX_OFF[q] - PX_OFF_EDGE[q]) * _ss(0.0, 0.004, _seg_dist(P2, [outline(used)]))
    z = np.maximum(f(P2[:, 0], P2[:, 1]) + off, _z_over(_px_under(used, q), P2) + PX_CLEAR[q])   # over the facets and the print
    P = np.c_[P2, z]                                    # straight out along z: same footprint as the board's holes
    x0, x1, y0, y1 = PX_DOM
    UV = np.c_[(P2[:, 0] - x0) / (x1 - x0), (y1 - P2[:, 1]) / (y1 - y0)]
    m = fix_winding(Mesh(P, N, UV, tri, "M_Target_PaintX")); m.node = "PaintX"; m.pivot = (0.0, 0.0, 0.0)
    return to_target(m)

@functools.lru_cache(maxsize=None)
def _target_x_cached(used, q):
    return _target_meshes(used, q, lift=_px_lift(q) if q < 2 else None) + [paintx_mesh(used, q)]

def _px_zone_extra(base, node=None):
    tx_ = lambda p: [round(p[0], 4), round(p[1] + BOARD_Y, 4)]
    mk = {"type": "red_x", "meaning": "no-shoot (human silhouette)", "no_shoot": True,
          "note": "The human silhouette is crossed out with a hand-brushed red enamel X: a do-not-shoot target on this range "
                  "(the cat does not train on people). A game should score any hit on this target as a no-shoot penalty; "
                  "the scoring zones are kept for reference.",
          "node": "PaintX", "material": "M_Target_PaintX", "texture": "T_Range_PaintX_BC.png",
          "color_srgb": list(PX_RED), "finish": "brushed red enamel, one coat, painted after printing and before shooting",
          "strokes": [{"order": k + 1, "from": tx_(s["a"]), "to": tx_(s["b"]), "width_m": s["w"]} for k, s in enumerate(PX_STROKES)],
          "drips": [{"x": round(d["x"], 4), "y_top": round(d["y"] + BOARD_Y, 4), "length_m": round(d["ln"], 3)} for d in _px_drips()]}
    out = {"base_asset": base, "marking": mk}
    if node: out.update(node=node, space=f"node '{node}' local space (= {base}_X asset space): origin = bottom centre of the lath sticks; "
                                         f"in {node}'s parent (asset) space add the node pivot {list(SNAP)}. +Y up, the printed face looks down +Z")
    return out

def target_x(used):
    def build(q):
        ms = [m.copy() for m in _target_x_cached(used, q)]
        if q == 0:
            base = "Target_Cardboard_Used" if used else "Target_Cardboard_Fresh"
            write_zones(base + "_X", used, extra=_px_zone_extra(base))
        return ms, target_hulls()
    return build

def onstand_x_builder(q):
    ms = stand_parts(q)
    for m in _target_x_cached(False, q):
        m = m.copy(); m.P = m.P + np.array(SNAP); m.node = "PaintX" if m.node == "PaintX" else "Target"; m.pivot = tuple(SNAP); ms.append(m)
    if q == 0:
        write_zones("Target_OnStand_X", False, extra=_px_zone_extra("Target_Cardboard_Fresh", node="Target"))
    return ms, stand_hulls() + target_hulls(SNAP[1])

PARENTS = {"Target_OnStand_X": {"PaintX": "Target"}}

# =================================================================== AO overrides
# The board is a 5 mm sheet on 6 mm voxels: the baked AO self-shadows its back (and smears the stick contact
# across big back facets), turning the kraft chocolate brown. Targets: no baked AO (nothing deep to occlude);
# the composite keeps a gentle bake for the stand's feet and sleeves.
AO = {"Target_Cardboard_Fresh": dict(off=True), "Target_Cardboard_Used": dict(off=True),
      "Target_OnStand": dict(strength=0.45),
      "Target_Cardboard_Fresh_X": dict(off=True), "Target_Cardboard_Used_X": dict(off=True), "Target_OnStand_X": dict(strength=0.45)}

# =================================================================== materials
OD = (60, 62, 40)        # olive-drab ink, sRGB
KRAFT = (164, 128, 88)   # texture average, sRGB
MATS = {
    "M_Cardboard_Target": dict(bc="T_Range_Kraft_BC.jpg", n="T_Range_Kraft_N.jpg", tile=0.24, rough=0.9, metal=0.0, nscale=1.0),
    "M_Cardboard_TargetBack": dict(bc="T_Range_Kraft_BC.jpg", n="T_Range_Kraft_N.jpg", tile=0.24, rough=0.9, metal=0.0, nscale=1.0,
                               color=(0.88, 0.88, 0.88)),     # same unbleached kraft liner, ~6 % darker (unprinted, weathered)
    "M_Target_InkOD":     dict(bc="T_Range_Kraft_BC.jpg", n="T_Range_Kraft_N.jpg", tile=0.24, rough=0.74, metal=0.0, nscale=0.8,
                               color=tuple(round(min(1.0, a / b), 4) for a, b in zip(lin(*OD), lin(*KRAFT)))),
    "M_Target_Print":     dict(bc="T_Range_Print.png", mask=0.5, rough=0.8, metal=0.0),
    "M_Paster_Tan":       dict(color=lin(182, 148, 104), n="T_Range_Kraft_N.jpg", tile=0.06, nscale=0.35, rough=0.72, metal=0.0),
    "M_Paster_Black":     dict(color=lin(24, 23, 22), n="T_Range_Kraft_N.jpg", tile=0.06, nscale=0.35, rough=0.74, metal=0.0),
    "M_Lumber_Pine":      dict(bc="T_Range_Pine_BC.jpg", n="T_Range_Pine_N.jpg", tile=0.5, rough=0.78, metal=0.0, nscale=0.9),
    "M_Lumber_PineDirt":  dict(bc="T_Range_PineDirt_BC.jpg", n="T_Range_Pine_N.jpg", tile=0.5, rough=0.86, metal=0.0, nscale=1.0),
    "M_Lumber_EndGrain":  dict(bc="T_Range_EndGrain_BC.jpg", n="T_Range_EndGrain_N.jpg", tile=1.0, rough=0.88, metal=0.0, nscale=1.0),
    "M_Range_Steel":      dict(color=(0.24, 0.23, 0.22), metal=0.85, rough=0.62, tile=0.05, **METAL),
    # brushed red enamel X (no-shoot marking): planar decal UVs over PX_DOM, alpha-tested, semi-gloss (rough in G)
    "M_Target_PaintX":    dict(bc="T_Range_PaintX_BC.png", n="T_Range_PaintX_N.jpg", mr="T_Range_PaintX_ORM.jpg", mask=0.5,
                               rough=1.0, metal=0.0, nscale=1.0, tile=1.0),
}

# =================================================================== registry
DESC_X = ("NO-SHOOT variant: the human silhouette is crossed out with a big hand-brushed red enamel X (two 7-8 cm strokes "
          "corner to corner, ragged edges, dry-brush streaks, heavier paint where they cross, three drips, oil soaked into "
          "the kraft at the edges). Decal node 'PaintX' (M_Target_PaintX, alpha-tested) under the board's node; zones JSON "
          "carries marking.type = red_x so a game can treat it as do-not-shoot. ")
DESC_T = ("Early-1960s US Army style practice target: rectangular single-wall corrugated board 61 x 91 cm (4.8 mm, real fluted "
          "cut edges, flute washboard, slight bow, dog-eared corner, scuffs) with an olive-drab head-and-torso silhouette, printed "
          "scoring contours (head 5, centre-mass 5, inner torso 4, silhouette 3) with an aiming cross, stencilled U.S. / number and nomenclature (FSN, contract, lot), stapled to two 19 x 38 mm "
          "lath sticks 1.52 m long with chisel points. Origin = bottom centre of the sticks. Snap into Target_Stand at (0, 0.082, 0). "
          "Scoring zones: <id>_zones.json.")
REG = {
    "Target_Cardboard_Fresh": (target(False), "Props", 3, "range", "Fresh target. " + DESC_T),
    "Target_Cardboard_Used": (target(True), "Props", 3, "range", "Target after a range session: 23 torn entry holes (grey bullet wipe, fibre fringe) and "
                              "ragged exit holes with petals on the back, gummed pasters (black on the silhouette, tan on the kraft, one shot through, two peeling), "
                              "a torn top edge with delaminated liners, mud spatter. " + DESC_T),
    "Target_Stand": (stand_builder, "Props", 3, "range", "1960 range target stand from surfaced-dry Douglas-fir 2x4s (41 x 92 mm): two feet, crossbar, two "
                     "sleeves (2x4 cheeks + lath spacers, 40 x 21 mm pockets at x = +-0.275), four 45-degree braces, common nails, mill grade stamp, "
                     "stencilled LANE 7, dirt on the feet. 0.80 x 0.66 x 0.38 m. Origin = base bottom centre; target snap point (0, 0.082, 0)."),
    "Target_OnStand": (onstand_builder, "Props", 3, "range", "Target_Stand with Target_Cardboard_Fresh in its sleeves. The target is child node 'Target' "
                       "(pivot at the stick tips, (0, 0.082, 0)) so a game can knock it over or swap it."),
    "Target_Cardboard_Fresh_X": (target_x(False), "Props", 3, "range", DESC_X + "Fresh board. " + DESC_T),
    "Target_Cardboard_Used_X": (target_x(True), "Props", 3, "range", DESC_X + "Used board: the X was painted before the shooting, so the 23 bullet "
                                "holes and the torn top edge go through the paint; the gummed pasters, bullet wipe, tear fringe and mud sit over it. " + DESC_T),
    "Target_OnStand_X": (onstand_x_builder, "Props", 3, "range", DESC_X + "Target_Stand with Target_Cardboard_Fresh_X in its sleeves. The target is "
                         "child node 'Target' (pivot at the stick tips, (0, 0.082, 0)) and the paint node 'PaintX' is its child, so the X "
                         "falls with the board when a game knocks it over. Zones: Target_OnStand_X_zones.json (Target node space)."),
}

# =================================================================== textures

# =================================================================== textures
def _tx():
    import textures as tx
    return tx

FONT_DIRS = ["/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/freefont",
             "/usr/share/fonts/truetype/crosextra"]

def _font(name, size):
    from PIL import ImageFont
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p): return ImageFont.truetype(p, int(size))
    return ImageFont.load_default()

def _wrap_lines(img, n, rng, count, lmin, lmax, spread, vals, width=1):
    """Short fibre strokes, tile-safe (drawn with wrap-around copies)."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    for _ in range(count):
        x, y = rng.uniform(0, n, 2); L = rng.uniform(lmin, lmax); a = rng.normal(0, spread)
        v = int(rng.choice(vals)); dx, dy = math.cos(a) * L, math.sin(a) * L
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                if -L < x + ox < n + L and -L < y + oy < n + L:
                    d.line([(x + ox, y + oy), (x + ox + dx, y + oy + dy)], fill=v, width=width)

def tex_kraft(out, n=1024):
    from PIL import Image, ImageFilter
    tx = _tx(); rng = np.random.default_rng(42)
    u = np.arange(n)[None, :] / n
    wb = np.sin(2 * math.pi * 30 * u) * np.ones((n, 1))          # flute washboard, locked to the geometry phase
    mott = tx.noise(n, n, 2.6, seed=1); fine = tx.noise(n, n, 0.8, seed=2); cloud = tx.noise(n, n, 1.8, sx=0.5, seed=3)
    fib = Image.new("L", (n, n), 128)
    _wrap_lines(fib, n, rng, 26000, 3, 16, 0.35, (78, 96, 160, 176, 190))
    fib = np.asarray(fib.filter(ImageFilter.GaussianBlur(0.6)), float) / 128 - 1
    spk = np.zeros((n, n))
    for _ in range(900):
        x, y = rng.integers(0, n, 2); r = rng.uniform(0.6, 1.8); yy, xx = np.ogrid[-3:4, -3:4]
        spk[(y + yy) % n, (x + xx) % n] = np.maximum(spk[(y + yy) % n, (x + xx) % n], np.clip(1.2 - np.hypot(xx, yy) / r, 0, 1) * rng.uniform(.4, 1))
    base = tx.C(*KRAFT)
    lum = 1 + 0.025 * mott + 0.02 * fine + 0.05 * fib + 0.012 * cloud + 0.012 * wb
    col = base[None, None] * lum[..., None]
    col = tx.lerp(col, tx.C(70, 52, 36), np.clip(spk * 0.85, 0, 1))
    hgt = 0.55 * wb + 0.22 * fine + 0.55 * fib - 0.8 * spk
    return [tx.save(out, "T_Range_Kraft_BC.jpg", col), tx.save(out, "T_Range_Kraft_N.jpg", tx.normal_map(hgt, 0.9), q=86)]

def tex_pine(out, n=1024):
    tx = _tx()
    late, streak, pores, tone = tx.wood_field(n, n, 27, 1.1, seed=71)
    late2, _, _, _ = tx.wood_field(n, n, 61, 0.7, seed=77)
    yy = np.arange(n)[:, None] / n
    plane = np.sin(2 * math.pi * 90 * yy + 0.8 * tx.noise(n, n, 3, seed=74)) * np.ones((1, n))   # faint planer knife marks
    t = np.clip(0.42 * late + 0.12 * late2 + 0.2 * streak + 0.22 * tone + 0.3, 0, 1)
    col = tx.lerp(tx.C(212, 184, 140), tx.C(164, 120, 78), t)
    g = col.mean(2, keepdims=True); col = col * 0.8 + g * 0.2 * np.array([1.0, 0.98, 0.94])   # a season outdoors: slightly greyed
    # a couple of small tight knots (tile-safe: placed away from the borders)
    Y, X = np.mgrid[0:n, 0:n]
    knot = np.zeros((n, n))
    for (kx, ky, rx, ry) in ((300, 610, 9, 15), (760, 180, 6, 10)):
        d = np.hypot((X - kx) / rx, (Y - ky) / ry); knot = np.maximum(knot, np.clip(1.4 - d, 0, 1))
        ring = np.exp(-((d - 1.6) / 0.5) ** 2) * 0.6; col = col * (1 - 0.25 * ring[..., None])
    col = tx.lerp(col, tx.C(92, 56, 30), np.clip(knot, 0, 1))
    hgt = -0.5 * late - 0.15 * late2 + 0.15 * streak - 0.6 * np.clip(pores, 0, 1) + 0.04 * plane + 0.8 * knot
    files = [tx.save(out, "T_Range_Pine_BC.jpg", col), tx.save(out, "T_Range_Pine_N.jpg", tx.normal_map(hgt, 1.6), q=84)]
    # dirty, weathered variant for the feet: greyed, mud mottling and splash specks
    rng = np.random.default_rng(9)
    grey = col.mean(2, keepdims=True); wcol = col * 0.6 + grey * 0.4 * np.array([1.0, 0.97, 0.92])
    dm = tx.ss(0.2, 1.4, tx.noise(n, n, 2.2, seed=12) + 0.5 * tx.noise(n, n, 1.2, seed=13))
    spk = np.zeros((n, n))
    for _ in range(1400):
        x, y = rng.integers(0, n, 2); r = rng.uniform(0.6, 2.2) if rng.random() < .9 else rng.uniform(2.5, 4.5)
        s = int(r) + 2; yy_, xx_ = np.ogrid[-s:s + 1, -s:s + 1]
        spk[(y + yy_) % n, (x + xx_) % n] = np.maximum(spk[(y + yy_) % n, (x + xx_) % n], np.clip((r - np.hypot(xx_, yy_)) / 1.2, 0, 1))
    dcol = tx.lerp(wcol, tx.C(104, 88, 70), np.clip(0.45 * dm + 0.6 * spk, 0, 0.85))
    files.append(tx.save(out, "T_Range_PineDirt_BC.jpg", dcol))
    return files

def tex_endgrain(out, n=512):
    tx = _tx()
    Y, X = np.mgrid[0:n, 0:n] - n / 2
    r = np.hypot(X, Y) + 6 * tx.noise(n, n, 2.8, seed=31) + 0.04 * np.hypot(X, Y) * np.sin(np.arctan2(Y, X) * 3)
    rr = np.linspace(0, n, 2048); wdt = 10.5 * np.exp(0.35 * np.sin(rr / 37) + 0.25 * np.sin(rr / 13 + 1) + 0.2 * np.random.default_rng(3).standard_normal(2048).cumsum() / 30)
    idx = np.cumsum((rr[1] - rr[0]) / wdt); ring = np.interp(np.clip(r, 0, n), rr, idx) % 1.0
    late = tx.ss(0.62, 0.78, ring) * (1 - tx.ss(0.9, 1.0, ring))
    pores = np.clip(tx.noise(n, n, 0.5, seed=32) - 1.6, 0, None)
    saw = np.sin(2 * math.pi * np.hypot(X + 900, Y - 300) / 4.2)          # circular-saw arcs
    rays = np.clip(np.cos(np.arctan2(Y, X) * 140 + 3 * tx.noise(n, n, 2, seed=33)), 0, 1) ** 30
    col = tx.lerp(tx.C(196, 158, 112), tx.C(132, 88, 52), np.clip(late * 0.9, 0, 1))
    col *= (1 - 0.05 * saw * 0.5 - 0.15 * pores - 0.05 * rays)[..., None]
    # one drying check from the pith
    chk = np.exp(-((np.arctan2(Y, X) - 0.7) * np.hypot(X, Y) / 1.2) ** 2) * (np.hypot(X, Y) < 230)
    col = tx.lerp(col, tx.C(60, 40, 24), np.clip(chk, 0, 1))
    hgt = 0.6 * late + 0.35 * saw - 0.8 * pores - 1.5 * chk
    return [tx.save(out, "T_Range_EndGrain_BC.jpg", col), tx.save(out, "T_Range_EndGrain_N.jpg", tx.normal_map(hgt, 1.2), q=86)]

# ------------------------------------------------------------------- print atlas
INK = (27, 26, 24)

def _text_mask(lines, font, cap_px, w, h, squeeze=1.0, track=0.0, align="l", lh=1.35, ss=3):
    """Render lines of caps into an 'L' mask of size (w, h) (supersampled, horizontally squeezed)."""
    from PIL import Image, ImageDraw
    W, H = int(w * ss / squeeze), int(h * ss)
    img = Image.new("L", (W, H), 0); d = ImageDraw.Draw(img)
    f = _font(font, cap_px * ss / 0.72)
    y = (H - (len(lines) - 1) * cap_px * ss * lh - cap_px * ss) / 2 - cap_px * ss * 0.28
    for ln in lines:
        tw = sum(d.textlength(ch, font=f) for ch in ln) + track * ss * (len(ln) - 1)
        x = {"l": 2 * ss, "c": (W - tw) / 2, "r": W - tw - 2 * ss}[align]
        for ch in ln:
            d.text((x, y), ch, font=f, fill=255); x += d.textlength(ch, font=f) + track * ss
        y += cap_px * ss * lh
    return np.asarray(img.resize((w, h), Image.LANCZOS), float) / 255

def _stencil(text, font, w, h, rng):
    """Spray-stencil lettering: bold caps with bridges across the counters and stems, soft overspray dots."""
    from PIL import Image, ImageDraw, ImageFilter
    ss = 4; W, H = w * ss, h * ss
    img = Image.new("L", (W, H), 0); d = ImageDraw.Draw(img); f = _font("LiberationSans-Bold.ttf", H * 0.98)
    tw = sum(d.textlength(c, font=f) for c in text) + (len(text) - 1) * H * 0.06
    x = (W - tw) / 2; bridges = []
    bb = d.textbbox((0, 0), "H", font=f); y = (H - (bb[3] - bb[1])) / 2 - bb[1]
    for c in text:
        cw = d.textlength(c, font=f); d.text((x, y), c, font=f, fill=255)
        if c in "0468OQDBAPR9U":
            bridges.append((x + cw * 0.5, "v"))
        if c in "S":
            bridges += [(x + cw * 0.5, "v")]
        x += cw + H * 0.06
    for bx, kind in bridges:
        d.rectangle([bx - H * 0.035, 0, bx + H * 0.035, H], fill=0)
    m = np.asarray(img.filter(ImageFilter.GaussianBlur(ss * 0.6)).resize((w, h), Image.LANCZOS), float) / 255
    over = np.asarray(img.filter(ImageFilter.GaussianBlur(ss * 5)).resize((w, h), Image.LANCZOS), float) / 255
    dots = (rng.random((h, w)) < 0.05 * over) * 1.0
    voids = rng.random((h, w)) < 0.025
    return np.clip(np.maximum(m * (1 - voids * 0.8), dots), 0, 1)

def _ink_wear(a, rng, amount=0.06):
    tx = _tx(); h, w = a.shape
    nz = tx.noise(max(h, 8), max(w, 8), 0.6, seed=int(rng.integers(1e6)))[:h, :w]
    return np.clip(a * (1 - (nz > 2.2 - amount * 6)) * (1 - (rng.random(a.shape) < amount * 0.3)), 0, 1)

def _polar(w, h):
    Y, X = np.mgrid[0:h, 0:w]; X = (X + 0.5) / w * 2 - 1; Y = (Y + 0.5) / h * 2 - 1
    return np.hypot(X, Y), np.arctan2(Y, X)

def _angnoise(th, rng, k=12, amp=1.0):
    out = np.zeros_like(th)
    for f in range(1, k + 1):
        out += rng.normal(0, amp / f ** 0.9) * np.cos(f * th + rng.uniform(0, 6.28))
    return out

def _sprite_entry(w, h, rng):
    r, th = _polar(w, h)
    R0 = 0.30 * (1 + 0.06 * _angnoise(th, rng, 10))
    rgb = np.zeros((h, w, 3)); a = np.zeros((h, w))
    # fibre tufts poking into the hole (torn liner fibres, lighter)
    fib = (np.cos(th * rng.integers(17, 25) + 2 * _angnoise(th, rng, 6)) > 0.55) & (r > R0 - 0.07 * (1 + _angnoise(th, rng, 5)) ** 2)
    ring = (r > R0) & (r < R0 + 0.22 + 0.06 * _angnoise(th, rng, 8))
    wipe = ring & (rng.random((h, w)) > 0.04)
    torn = (r > R0 - 0.02) & (r < R0 + 0.05)
    a[wipe] = 1; rgb[wipe] = np.array([58, 57, 56]) / 255 * (0.8 + 0.35 * rng.random((wipe.sum(), 1)))
    lt = (fib | torn) & (r < R0 + 0.05)
    a[lt] = 1; rgb[lt] = np.array([206, 186, 152]) / 255 * (0.85 + 0.2 * rng.random((lt.sum(), 1)))
    # faint grey smudge speckles
    sm = (r > R0 + 0.12) & (r < 0.75) & (rng.random((h, w)) < 0.10 * np.clip(1 - (r - 0.4) / 0.35, 0, 1))
    a[sm] = 1; rgb[sm] = np.array([96, 92, 88]) / 255
    a[r > 0.95] = 0
    return rgb, a

def _sprite_exit(w, h, rng):
    r, th = _polar(w, h)
    R0 = 0.40 * (1 + 0.12 * _angnoise(th, rng, 8))
    rgb = np.zeros((h, w, 3)); a = np.zeros((h, w))
    petals = np.cos(th * rng.integers(4, 7) + _angnoise(th, rng, 4)) > 0.2
    lip = (r > R0 - np.where(petals, 0.14, 0.04)) & (r < R0 + 0.10 + 0.05 * _angnoise(th, rng, 6))
    a[lip] = 1; rgb[lip] = np.array([200, 178, 142]) / 255 * (0.8 + 0.3 * rng.random((lip.sum(), 1)))
    cl = 0.08 + 0.12 * np.abs(_angnoise(th, rng, 3))
    cracks = (np.abs(np.sin(th * rng.integers(3, 5) + 0.5 * _angnoise(th, rng, 6))) < 0.035) & (r > R0) & (r < R0 + cl)
    a[cracks] = 1; rgb[cracks] = np.array([132, 102, 72]) / 255
    a[r > 0.95] = 0
    return rgb, a

def tex_print(out):
    from PIL import Image
    tx = _tx(); rng = np.random.default_rng(1960)
    A = np.zeros((1024, 1024, 4))
    def put_el(name, rgb, a):
        px, py, pw, ph, _, _ = LAYOUT[name]
        rgb = np.broadcast_to(np.asarray(rgb, float), (ph, pw, 3)) if np.ndim(rgb) < 3 else rgb
        A[py:py + ph, px:px + pw, :3] = rgb; A[py:py + ph, px:px + pw, 3] = a
        # 2 px colour bleed into the gutter so bilinear filtering never drags in black
        A[max(py - 2, 0):py + ph + 2, max(px - 2, 0):px + pw + 2, :3] = np.pad(A[py:py + ph, px:px + pw, :3], ((min(2, py), 2), (min(2, px), 2), (0, 0)), mode="edge")[:A[max(py - 2, 0):py + ph + 2, max(px - 2, 0):px + pw + 2].shape[0], :A[max(py - 2, 0):py + ph + 2, max(px - 2, 0):px + pw + 2].shape[1]]
    ink = np.array(INK) / 255
    sz = lambda n: (LAYOUT[n][2], LAYOUT[n][3])
    w, h = sz("us"); put_el("us", ink, _stencil("U.S.", None, w, h, rng))
    w, h = sz("num"); put_el("num", ink, _stencil("17", None, w, h, rng))
    w, h = sz("nom1"); put_el("nom1", ink, _ink_wear(_text_mask(["TARGET, PRACTICE, SILHOUETTE, HEAD AND TORSO"], "LiberationSans-Bold.ttf", h * 0.72, w, h, squeeze=0.78, track=1.0, align="c"), rng, 0.04))
    w, h = sz("nom2"); put_el("nom2", ink, _ink_wear(_text_mask(["TYPE S-4      FSN 6920-071-4482      CONT. DA-33-019-QM-60417"], "LiberationSans-Bold.ttf", h * 0.66, w, h, squeeze=0.8, track=0.6, align="c"), rng, 0.04))
    w, h = sz("small"); put_el("small", ink, _ink_wear(_text_mask(["BELLWOOD PAPERBOARD CO.", "DAYTON, OHIO  -  MFD. 3-61", "LOT 61-117   200 LB. TEST"], "LiberationSans-Bold.ttf", h * 0.22, w, h, squeeze=0.86, track=0.4, align="r", lh=1.42), rng, 0.03))
    # back: rectangular box-maker's certificate
    w, h = sz("backstamp")
    m = _text_mask(["BOX MAKER'S CERTIFICATE", "SINGLE WALL  -  BURSTING TEST", "200 LBS. PER SQ. IN.", "SIZE LIMIT 75 UNITED INCHES", "BELLWOOD PAPERBOARD CO."], "LiberationSans-Bold.ttf", h * 0.068, w, h, squeeze=0.72, align="c", lh=1.75)
    bd = np.zeros((h, w)); t = max(2, int(h * 0.02))
    for k in (0, int(h * 0.05)):
        bd[k:k + t, k:w - k] = 1; bd[h - k - t:h - k, k:w - k] = 1; bd[k:h - k, k:k + t] = 1; bd[k:h - k, w - k - t:w - k] = 1
    put_el("backstamp", np.array([58, 48, 40]) / 255, _ink_wear(np.maximum(m, bd), rng, 0.14))
    # lumber mill grade stamp (navy ink), invented bureau
    w, h = sz("grade")
    m = np.maximum(_text_mask(["47", "CONST", "DOUG FIR", "S-DRY"], "LiberationSans-Bold.ttf", h * 0.15, w // 2, h, squeeze=0.9, align="c", lh=1.4), 0)
    m2 = _text_mask(["T.G.B.", "TRI-COUNTY", "GRADING"], "LiberationSans-Bold.ttf", h * 0.11, w - w // 2, h, squeeze=0.85, align="c", lh=1.6)
    mm = np.c_[m, m2]; bd = np.zeros((h, w)); t = max(2, int(h * 0.03))
    bd[:t] = 1; bd[-t:] = 1; bd[:, :t] = 1; bd[:, -t:] = 1; bd[:, w // 2 - t // 2:w // 2 + t // 2 + 1] = 1
    put_el("grade", np.array([36, 40, 66]) / 255, _ink_wear(np.maximum(mm, bd), rng, 0.2))
    # lane stencil, white paint
    w, h = sz("lane"); put_el("lane", np.array([30, 29, 27]) / 255, _ink_wear(_stencil("LANE 7", None, w, h, rng), rng, 0.25))
    w, h = sz("dash"); a = np.ones((h, w)); a[0] *= rng.random(w) > 0.4; a[-1] *= rng.random(w) > 0.4; put_el("dash", ink, a)
    for dg in "345":   # stencilled zone values
        w, h = sz("d" + dg); put_el("d" + dg, ink, _ink_wear(_stencil(dg, None, w, h, rng), rng, 0.05))
    w, h = sz("aim"); a = np.zeros((h, w)); t = max(2, int(round(LINE_W / LAYOUT["aim"][4] * w / 2)))
    a[h // 2 - t:h // 2 + t, 1:-1] = 1; a[1:-1, w // 2 - t:w // 2 + t] = 1
    a[h // 2 - 3 * t:h // 2 + 3 * t, w // 2 - 3 * t:w // 2 + 3 * t] = 0           # open centre, aim through it
    put_el("aim", ink, _ink_wear(a, rng, 0.03))
    for i in range(4):
        w, h = sz(f"entry{i}"); rgb, a = _sprite_entry(w, h, np.random.default_rng(100 + i)); put_el(f"entry{i}", rgb, a)
    for i in range(3):
        w, h = sz(f"exit{i}"); rgb, a = _sprite_exit(w, h, np.random.default_rng(200 + i)); put_el(f"exit{i}", rgb, a)
    # water tide stain: ragged tide line + a few interior blotches
    w, h = sz("tide"); r, th = _polar(w, h); R = 0.75 * (1 + 0.12 * _angnoise(th, rng, 9))
    nz = tx.noise(64, 64, 2.0, seed=5); nzu = np.asarray(Image.fromarray(((nz - nz.min()) / np.ptp(nz) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), float) / 255
    R2 = R * (1 + 0.05 * (nzu - 0.5))
    tide = (np.abs(r - R2) < 0.008 + 0.014 * nzu) & (rng.random((h, w)) > 0.25)
    blot = (r < R2 - 0.05) & (nzu > 0.8) & (rng.random((h, w)) > 0.5)
    a = (tide | blot) * 1.0; rgb = np.where(tide[..., None], np.array([138, 104, 70]) / 255, np.array([160, 124, 86]) / 255)
    put_el("tide", rgb, a)
    # mud spatter, densest along the bottom
    w, h = sz("mud"); a = np.zeros((h, w)); Y, X = np.mgrid[0:h, 0:w]
    for _ in range(420):
        yy = h - 1 - abs(rng.normal(0, h * 0.35)); xx = rng.uniform(0, w); rr = rng.uniform(0.6, 2.6) * (1.6 if rng.random() < .1 else 1)
        if yy < 0: continue
        a = np.maximum(a, (np.hypot(X - xx, (Y - yy) * 1.2) < rr) * 1.0)
    put_el("mud", np.array([84, 66, 48]) / 255, a)
    for k, nm in enumerate(("scuff0", "scuff1")):     # abraded liner: lighter fuzzy fibres in ragged patches
        w, h = sz(nm); Y, X = np.mgrid[0:h, 0:w]; ex = ((X + .5) / w * 2 - 1); ey = ((Y + .5) / h * 2 - 1)
        nz = tx.noise(256, 256, 1.6, seed=40 + k); nz = np.asarray(Image.fromarray(((nz - nz.min()) / np.ptp(nz) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), float) / 255
        fall = 1 - np.clip(ex ** 2 + (ey / 0.8) ** 2, 0, 1)
        a = ((nz * 0.8 + fall * 0.9 > 1.02) & (rng.random((h, w)) > 0.18)) * 1.0
        put_el(nm, np.array([186, 156, 116]) / 255 * (0.9 + 0.14 * rng.random((h, w, 1))), a)
    # C-flute cross-section, 1.5 periods (crest -> trough -> crest -> trough): pale medium sine and liner glue
    # lines, the open flute tunnels shading dark away from the paper walls
    w, h = sz("cell"); A_ = TH / 2 - TL                     # half core height, metres
    phx = (np.arange(w) + 0.5) / w * 1.5; vz = 1 - (np.arange(h) + 0.5) / h * 2
    X, Z = np.meshgrid(phx * PITCH, vz * A_)
    cs = np.linspace(-0.1, 1.6, 900); cx_, cz_ = cs * PITCH, A_ * np.cos(2 * math.pi * cs)
    dmed = np.full(X.shape, 1.0)
    for k in range(0, len(cs), 60):
        dmed = np.minimum(dmed, np.sqrt((X[..., None] - cx_[None, None, k:k + 60]) ** 2 + (Z[..., None] - cz_[None, None, k:k + 60]) ** 2).min(-1))
    dlin = A_ - np.abs(Z); dwall = np.minimum(dmed, dlin)
    paper = np.array([196, 160, 116]) / 255; cav = np.array([46, 33, 22]) / 255; wallc = np.array([128, 96, 64]) / 255
    f = np.exp(-np.clip(dwall - 0.00013, 0, None) / 0.00045)[..., None]
    rgb = cav * (1 - f) + wallc * f
    med = np.clip(1 - (dmed - 0.00011) / 0.00006, 0, 1)[..., None]       # 0.25 mm medium, soft-edged
    glue = np.clip(1 - (dlin - 0.00005) / 0.00005, 0, 1)[..., None] * 0.7
    rgb = rgb * (1 - np.maximum(med, glue)) + paper * np.maximum(med, glue)
    rgb *= (0.92 + 0.12 * rng.random((h, w)))[..., None]
    put_el("cell", np.clip(rgb, 0, 1), np.ones((h, w)))
    w, h = sz("flute"); t = np.linspace(0, 1, w)[None, :, None] ** 0.8
    put_el("flute", np.array([150, 118, 82]) / 255 * (1 - t) + np.array([30, 23, 17]) / 255 * t, np.ones((h, w)))
    w, h = sz("dimple"); r, th = _polar(w, h); e = np.hypot(((np.mgrid[0:h, 0:w][1] + .5) / w * 2 - 1) * 1.0, ((np.mgrid[0:h, 0:w][0] + .5) / h * 2 - 1))
    X = (np.mgrid[0:h, 0:w][1] + .5) / w * 2 - 1; Yd = (np.mgrid[0:h, 0:w][0] + .5) / h * 2 - 1
    slit = (np.abs(np.abs(X) - 0.69) < 0.045) & (np.abs(Yd) < 0.32)
    shade = (Yd > 0.28) & (Yd < 0.48) & (np.abs(X) < 0.62) & (rng.random((h, w)) > 0.35)
    put_el("dimple", np.array([92, 70, 48]) / 255, (slit | shade) * 1.0)
    w, h = sz("fringe"); Y = (np.mgrid[0:h, 0:w][0] + .5) / h
    edge = 0.35 + 0.25 * np.sin(np.arange(w) * 0.7 + rng.uniform(0, 6))[None] * rng.random((1, w))
    put_el("fringe", np.array([214, 194, 160]) / 255 * (0.85 + 0.2 * rng.random((h, w, 1))), ((Y < edge + 0.15 * rng.random((h, w))) & (rng.random((h, w)) > 0.2)) * 1.0)
    w, h = sz("hammer"); r, th = _polar(w, h)
    put_el("hammer", np.array([150, 108, 66]) / 255, ((np.abs(r - 0.7) < 0.08) & (np.abs(th + 1.2) < 0.9)) * 1.0)
    # dog-eared corner: crease lines and rubbed highlights, concentrated in the top-left corner of the sprite
    w, h = sz("corner"); Y, X = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    dcorner = np.hypot(X, Y); a = np.zeros((h, w)); rgb = np.zeros((h, w, 3))
    for k in range(5):
        c0 = rng.uniform(0.25, 0.75); ang = rng.uniform(0.6, 1.0)
        line = np.abs(X * math.cos(ang) + Y * math.sin(ang) - c0 * 0.9 + 0.02 * np.sin(Y * 40 + k)) < 0.006
        m = line & (dcorner < 0.95) & (rng.random((h, w)) > 0.15); a[m] = 1; rgb[m] = np.array([120, 92, 62]) / 255
    rub = (dcorner < 0.28 + 0.05 * rng.random((h, w))) & (rng.random((h, w)) > 0.45)
    a[rub] = 1; rgb[rub] = np.array([200, 174, 136]) / 255
    put_el("corner", rgb, a)
    img = Image.fromarray(np.clip(A * 255 + 0.5, 0, 255).astype(np.uint8), "RGBA")
    img.save(os.path.join(out, "T_Range_Print.png"), optimize=True)
    return ["T_Range_Print.png"]

# ------------------------------------------------------------------- red X texture set
def _px_substrate(F, out):
    """What the paint went over, sRGB 0..1 on the texture grid: kraft, the olive-drab silhouette, and the black
    print (zone contours, digits, aiming cross, stencils) sampled from the print atlas just written."""
    from PIL import Image, ImageDraw
    X, Y, dx, dy = F["X"], F["Y"], F["dx"], F["dy"]; ny, nx = X.shape; x0, x1, y0, y1 = PX_DOM
    ss = 2; W, H = nx * ss, int(round((y1 - y0) / dx)) * ss            # isotropic, supersampled canvas
    k = W / (x1 - x0); to = lambda p: [((x - x0) * k, (y1 - y) * k) for x, y in p]
    sil = Image.new("L", (W, H), 0); ImageDraw.Draw(sil).polygon(to(silhouette(0)), fill=255)
    ink = Image.new("L", (W, H), 0); d = ImageDraw.Draw(ink)
    for loop in (zone_poly(ZONE_HEAD, 8), zone_poly(ZONE_COM, 8), zone_mid(6)):
        pts = to(loop + loop[:1]); d.line(pts, fill=255, width=max(1, int(round(LINE_W * k))), joint="curve")
    rs = lambda im: np.asarray(im.resize((nx, ny), Image.BILINEAR), float) / 255
    sil, ink = rs(sil), rs(ink)
    atl = np.asarray(Image.open(os.path.join(out, "T_Range_Print.png")).convert("RGBA"), float)[..., 3] / 255
    for name, cx, cy, rot in [("us", -0.19, 0.835, D(0.6)), ("num", 0.236, 0.835, D(-0.8)), ("aim", AIM[0], AIM[1], 0.0)] + \
                             [("d" + dg, x, y, 0.0) for dg, x, y in ZONE_DIGITS]:
        px_, py_, pw, ph, ew, eh = LAYOUT[name]; c, s_ = math.cos(rot), math.sin(rot)
        lx = (X - cx) * c + (Y - cy) * s_; ly = -(X - cx) * s_ + (Y - cy) * c
        us, vs = lx / ew + 0.5, ly / eh + 0.5; m = (us > 0) & (us < 1) & (vs > 0) & (vs < 1)
        a_ = atl[np.clip((py_ + (1 - vs[m]) * ph).astype(int), 0, 1023), np.clip((px_ + us[m] * pw).astype(int), 0, 1023)]
        ink[m] = np.maximum(ink[m], _ss(0.4, 0.6, a_))                    # the print is alpha-tested at 0.5
    tx = _tx()
    col = tx.lerp(np.broadcast_to(tx.C(*KRAFT), X.shape + (3,)).copy(), tx.C(*OD), sil)
    return tx.lerp(col, tx.C(*INK), np.clip(ink, 0, 1))

def tex_paintx(out):
    """T_Range_PaintX_BC.png (RGBA, alpha-tested), _N.jpg, _ORM.jpg: the red X over PX_DOM."""
    from PIL import Image
    tx = _tx(); n = PX_RES
    F = paintx_fields(n, n); X, Y, dx, dy = F["X"], F["Y"], F["dx"], F["dy"]
    cov, T, soak, drip = F["cov"], F["T"], F["soak"], F["drip"]
    # keep every painted texel inside the decal outline (the mesh covers it at every LOD)
    from PIL import ImageDraw
    poly = _px_outline(False, 0); x0, x1, y0, y1 = PX_DOM
    im = Image.new("L", (n, n), 0); ImageDraw.Draw(im).polygon([((x - x0) / dx - 0.5, (y1 - y) / dy - 0.5) for x, y in poly], fill=255)
    inside = np.asarray(im, float) / 255
    sub = _px_substrate(F, out)
    mott = tx.noise(n, n, 2.2, seed=301); fine = tx.noise(n, n, 0.9, seed=302)
    # enamel film: hides the substrate as it thickens; thick paint (crossing, touchdown, drips) is deeper and smoother
    op = 1 - np.exp(-np.clip(T, 0, None) / 0.22)
    red = tx.lerp(np.broadcast_to(tx.C(162, 30, 21), X.shape + (3,)).copy(), tx.C(*PX_RED), _ss(0.5, 1.6, T))
    red = tx.lerp(red, tx.C(126, 13, 12), _ss(2.2, 5.0, T))
    red *= (1 + 0.035 * mott + 0.02 * fine - 0.07 * np.clip(T - 1, -1, 1.5))[..., None]
    paint = sub * (1 - op[..., None]) + red * op[..., None]
    # oil soaked into the liner just outside the paint: darker, warmer paper (the print under it darkens too)
    soakc = sub * np.array([0.64, 0.54, 0.48]) * (1 + 0.05 * fine)[..., None]
    rgb = soakc * (1 - cov[..., None]) + paint * cov[..., None]
    alpha = np.maximum(cov, soak) * inside
    rgb = np.where((_blur_fft(alpha, 3, 3) > 0.002)[..., None], rgb, sub * np.array([0.64, 0.54, 0.48]))   # flat fill under alpha 0 (compresses)
    # height (m): enamel film with bristle ridges, the flute washboard telegraphing through (levelled where thick),
    # fibre tooth in the soaked paper
    wb = np.sin(2 * math.pi * X / PITCH)
    h = T * PX_T0 * 1.8 * cov + 83e-6 * wb * (1 - 0.6 * _ss(0.6, 2.5, T) * cov) + 4e-6 * fine * (1 - cov)
    h = _blur_fft(h, 0.45, 0.45)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * dx); gy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) / (2 * dy)
    nrm = np.dstack([-gx, -gy, np.ones_like(h)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    nrm = np.where(alpha[..., None] > 0.001, nrm, np.array([0, 0, 1.0]))
    # roughness: semi-gloss enamel (matte where thin / dry-brushed, glossy where it pooled), soaked paper stays matte
    rough = np.clip(0.56 + 0.16 * (1 - _ss(0.15, 0.8, T)) - 0.14 * _ss(1.2, 3.5, T) + 0.03 * mott, 0.3, 0.9)
    rough = rough * cov + 0.86 * (1 - cov)
    orm = np.dstack([np.ones_like(rough), rough, np.zeros_like(rough)])
    return [tx.save(out, "T_Range_PaintX_BC.png", rgb, alpha=alpha), tx.save(out, "T_Range_PaintX_N.jpg", nrm * 0.5 + 0.5, q=90),
            tx.save(out, "T_Range_PaintX_ORM.jpg", orm, q=90, size=(n // 2, n // 2))]

def make_textures(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    return tex_kraft(out_dir) + tex_pine(out_dir) + tex_endgrain(out_dir) + tex_print(out_dir) + tex_paintx(out_dir)

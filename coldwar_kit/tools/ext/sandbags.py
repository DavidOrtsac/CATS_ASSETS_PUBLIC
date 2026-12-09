"""Sandbags for the 1962 US Army base and town (owner: sandbags worker). Woven jute burlap bags, period-correct (no
polypropylene): a 14 x 26 in bag filled with local sand/soil and laid lies about 0.50 x 0.29 x 0.13 m and weighs ~15 kg.
Two layers of cloth: one long edge is a fold, the other a sewn seam; the bottom end is sewn; the open neck end is either
folded under (laid in a wall) or gathered and tied with jute twine (loose bag).

Single bags (3 LODs, the last a 20-triangle hexagonal box)
  Sandbag_Filled          loose bag, neck gathered and tied with twine (the hero bag; layout variant "Tied")
  Sandbag_Filled_Laid     tamped, neck folded under: the standard wall bag (layout variant "Laid")
  Sandbag_Filled_Slumped  flatter, wider, bent bag of an old or bottom course (layout variant "Slumped")
  Sandbag_Empty           empty bag folded in half, tie cord loose
  Sandbag_Torn            laid bag split along the top, deflated, sand running out into a small pile (variant "Torn")
Stacks and walls (one merged mesh, one material = one draw call; 4 LODs, the last a battered prism whose texture
carries the bag pattern). Running bond, bottom course headers, headers and stretchers alternate; necks folded under
and turned toward the core, seams facing inward, tamped tops, front face battered 1:4, back 1:10, double-thickness base.
  Sandbag_Pile            loose pile of 10 bags as tipped off a truck (dropped onto each other)
  Sandbag_Wall_1m / _2m   1.16 m chest-high straight segments, base 0.92 m deep; tile end to end (SOCKET_End_L/R)
  Sandbag_Wall_Low        0.62 m knee/waist-high 2 m segment, base 0.66 m
  Sandbag_Wall_Corner     90 deg outside corner, legs 1 m from the corner on the wall centrelines, bonded courses
  Sandbag_Wall_FiringSlot 2 m chest-high segment with a splayed loophole (sill 0.87 m)
  Sandbag_Wall_Damaged    Wall_2m after a blast: crater, slumped and torn bags, sand spill, bags thrown down
  Sandbag_GunPit_Ring     circular MG emplacement, 2.5 m inside diameter, 0.88 m parapet, rear entrance gap;
                          SOCKET_MG_Base takes Mount_M151_Pedestal's SOCKET_Base (gun bore at 1.27 m)

DESTRUCTION LAYOUT: the root node of every stack/wall LOD file carries glTF extras
  {"sandbag_layout": {"format": [...], "transform": "...", "variants": [asset ids], "count": n,
                      "bags": [[v, x, y, z, yaw, pitch, roll, sx, sy, sz, tint], ...], "hidden": [row indices]}}
one row per bag (core bags with no triangle in that LOD's merged mesh included and listed in "hidden"): v = variant index, position = the bag's local origin (bottom centre of
the bag) in asset space, rotation = yaw about +Y then pitch about the bag's +Z then roll about its +X (degrees, applied
as R = Ry(yaw) Rz(pitch) Rx(roll)), scale = non-uniform scale in the bag's own frame (length x, height y, width z),
tint = the per-bag COLOR_0 brightness. The game draws the merged mesh, and on a hit swaps in instanced Sandbag_*
physics bodies at exactly those transforms.

Texturing: ONE shared set for every sandbag asset, 1024 x 1024 atlas (T_Sandbag_N, T_Sandbag_ORM shared by all
conditions; one T_Sandbag_<Cond>_BC per condition):
  x 0..640  bag cloth, half the circumference (seam line -> top -> fold line) x the length (sewn end at the top row,
            folded/tied neck in rows 900..1024); the underside mirrors the top. 4.4 threads per cm plain weave at
            17.9 px/cm, stitched side and end seams, end pleats, gathered neck, frayed cut edge.
  x 640..1024: wall impostor (front, 1.0 m x 4 courses; top, 1.0 x 0.5 m) baked from the real bag meshes, sand/soil,
            jute twine.
Conditions are material swaps over the SAME geometry and UVs: M_Sandbag_New / _Weathered / _Wet / _Rot share the
normal and ORM maps and differ in base colour map and factors (roughness, normal strength). Every GLB lists all four
via KHR_materials_variants (variant names New, Weathered, Wet, Rot); engines without it swap by material name.
Per-bag tint jitter in the merged meshes is COLOR_0 (RGB multiplier, 4 bytes per vertex); no baked AO.
Wall / ring bags are fat tamped pillows (squashed superellipse section, flat pressed base sunk ~4 cm into the course
below, rounded ends and plan corners, smooth normals; 120 tris at LOD0, 80 in the gun pit, 42 / 28 at LOD1). Each wall
has a dark, inset sand core (a few quads, COLOR_0 0.4) that only shows through joints between bags.
Merged meshes keep only triangles that are visible: each LOD is z-buffer rendered (5 mm pixels, 1.5 cm for LOD1) from 97
directions over the upper hemisphere with the core, skirt and sand as occluders; a triangle survives if it covers a
few pixels in any view. The kept shells are open underneath: render their shadows from front faces (or two-sided).
"""
import math, os
import numpy as np
from core import Mesh, merge, fix_winding, weld_normals, T, S, Rx, Ry, Rz, chain, D

TEX = 1024
BODY_W, BODY_H, NECK_Y = 640, 1024, 900          # cloth region (px): x across, y along; neck rows from NECK_Y
IMP_F = (640, 0, 384, 480)                       # wall impostor, front: x = up the wall (0.5 m), y = along (1.0 m)
IMP_T = (640, 480, 384, 192)                     # wall impostor, top: x = along (1.0 m), y = across (0.5 m)
SAND = (640, 672, 256, 256)                      # sand / soil, 0.30 m square
TWINE = (896, 672, 128, 256)                     # jute twine: x round the strand, y along
SPARE = (640, 928, 384, 96)                      # sand-caked inner cloth (torn edges, bag insides)
PXCM = 17.9                                      # cloth texels per cm
COURSE = 0.125                                   # laid course height (tamped)
P_STR, P_HDR = 0.5, 1.0 / 3.0                    # stretcher / header pitch along a wall
IMP_LEN, IMP_H = 1.0, 4 * COURSE                 # impostor repeat (1 m, 4 courses)
CONDS = ("New", "Weathered", "Wet", "Rot")
VARIANTS = {f: f"M_Sandbag_{f}" for f in CONDS}


def _mat(c, rough=1.0, nscale=1.0, tint=(1.0, 1.0, 1.0)):
    return dict(bc=f"T_Sandbag_{c}_BC.jpg", n="T_Sandbag_N.jpg", orm="T_Sandbag_ORM.jpg", mr="T_Sandbag_ORM.jpg",
                color=tint, tile=1.0, rough=rough, metal=1.0, nscale=nscale, variants=VARIANTS)

MATS = {"M_Sandbag_New": _mat("New", 1.0, 1.0),
        "M_Sandbag_Weathered": _mat("Weathered", 1.0, 0.85),
        "M_Sandbag_Wet": _mat("Wet", 0.62, 1.1),
        "M_Sandbag_Rot": _mat("Rot", 1.0, 0.75)}
MAT = "M_Sandbag_New"                            # what the GLBs reference by default


# =================================================================== noise
def _hash(ix, iy, seed=0):
    h = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ np.int64((seed * 83492791 + 1013904223) & 0x7fffffff)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / 16777216.0

def vnoise(x, y, seed=0):
    """Smooth 2D value noise in [-1, 1]."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ix = np.floor(x); iy = np.floor(y); fx = x - ix; fy = y - iy
    ux = fx * fx * (3 - 2 * fx); uy = fy * fy * (3 - 2 * fy)
    ix = ix.astype(np.int64); iy = iy.astype(np.int64)
    a = _hash(ix, iy, seed); b = _hash(ix + 1, iy, seed); c = _hash(ix, iy + 1, seed); d = _hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy) * 2 - 1

def fbm(x, y, octaves=4, seed=0, gain=0.5):
    s = 0.0; a = 1.0; n = 0.0; x = np.asarray(x, float); y = np.asarray(y, float)
    for o in range(octaves):
        s = s + a * vnoise(x, y, seed + o * 31); n += a; a *= gain; x = x * 2.03 + 17.3; y = y * 2.03 - 9.1
    return s / n

def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def _rng(seed): return np.random.default_rng(seed)


# =================================================================== the bag
# Bag frame: length along X (sewn end at -X, neck at +X), width Z (seam side -Z, fold side +Z), bottom on y = 0.
SHAPES = {
    "Laid":    dict(L=0.50, W=0.290, H=0.130, ear=0.20, nz=2.7, nzb=6.0, my=1.75, myb=3.4, lump=0.012, bend=0.008, twist=0.004,
                    neck="fold", seed=11, ye=0.042, yn=0.016, te=0.15, tn=0.11, tamp=0.006),
    "Slumped": dict(L=0.52, W=0.315, H=0.112, ear=0.22, nz=2.4, nzb=7.0, my=1.6, myb=3.6, lump=0.014, bend=0.026, twist=0.014,
                    neck="fold", seed=23, ye=0.036, yn=0.014, te=0.17, tn=0.12, tamp=0.008),
    "Tied":    dict(L=0.45, W=0.280, H=0.145, ear=0.18, nz=2.4, nzb=5.5, my=1.7, myb=2.3, lump=0.013, bend=0.012, twist=0.008,
                    neck="tied", seed=37, ye=0.048, yn=0.0, te=0.15, tn=0.0, tamp=0.0),
}
# Resolution per use: (around top half, around bottom half, rings along)
RES = {"hi": (8, 6, 10), "mid": (6, 4, 7), "lo": (4, 3, 5), "wall0": (6, 3, 7), "ring0": (6, 3, 7), "ring1": (4, 2, 5), "wall1": (4, 2, 5),
       "thi": (7, 5, 8), "tmid": (5, 3, 6)}
VAR_IDS = {"Tied": "Sandbag_Filled", "Laid": "Sandbag_Filled_Laid", "Slumped": "Sandbag_Filled_Slumped",
           "Torn": "Sandbag_Torn", "Empty": "Sandbag_Empty"}


def _px(x, y): return np.stack([np.asarray(x, float) / TEX, np.asarray(y, float) / TEX], -1)

def _env(t, sh):
    """Height envelope along the bag (0 at the sewn end and at a folded neck)."""
    ec = np.sqrt(np.clip(1 - (1 - np.clip(t / sh["te"], 0, 1)) ** 2, 0, 1))
    if sh["neck"] == "fold":
        en = np.clip(1 - (1 - np.clip((1 - t) / sh["tn"], 0, 1)) ** 2, 0, 1) ** 0.32
    else:   # tied: the body rounds into a shoulder toward the gathered neck
        en = 0.42 + 0.58 * np.sqrt(np.clip(1 - (1 - np.clip((1 - t) / 0.30, 0, 1)) ** 2, 0, 1))
    return ec * en, ec, en

def _dims(t, sh):
    """Half width, bottom / top half heights, centre-line height and envelope at length station t."""
    L, W, H = sh["L"], sh["W"], sh["H"]
    env, ec, en = _env(t, sh)
    barrel = np.sin(np.pi * np.clip(t, 0, 1))
    hw = W / 2 * (1 + sh["ear"] * (1 - ec) ** 2) * (0.96 + 0.06 * barrel)
    if sh["neck"] == "fold": hw = hw * (1 - 0.10 * (1 - en) ** 2)
    else: hw = hw * (0.55 + 0.45 * en)
    Hh = H * env * (0.90 + 0.10 * barrel)
    hb = sh.get("hb", 0.42)                     # share of the height below the widest line
    Hb, Ht = hb * Hh, (1 - hb) * Hh
    ye = sh["ye"] * (1 - t) + sh["yn"] * t
    if sh["neck"] == "tied": ye = sh["ye"]
    yc = ye * (1 - env) + hb * H * env
    return hw, Hb, Ht, yc, env

def _section(t, th, sh, top):
    """Point(s) of the bag surface at length station t (0..1) and angle th (0 = seam line, pi/2 top, pi fold, 3pi/2 bottom)."""
    L, W, H = sh["L"], sh["W"], sh["H"]
    x = -L / 2 + L * t
    hw, Hb, Ht, yc, env = _dims(t, sh)
    cz, sy = np.cos(th), np.sin(th)
    nz = sh["nz"] if top else sh["nzb"]; my = sh["my"] if top else sh["myb"]
    z = -hw * np.sign(cz) * np.abs(cz) ** (2 / nz)
    y = yc + (Ht if top else Hb) * np.sign(sy) * np.abs(sy) ** (2 / my)
    # seam / fold ridge on the edge line, tamping dent on the top
    ridge = np.where(np.abs(cz) > 0.995, 0.0035 * np.where(cz > 0, 1.0, 0.6), 0.0)
    z = z - np.sign(cz) * ridge
    if top: y = y - sh["tamp"] * np.exp(-((x / (L * 0.3)) ** 2 + (z / (W * 0.28)) ** 2)) * env
    return x, y, z, yc, env

def _lumps(x, y, z, yc, env, sh, top):
    """Lumpy fill: displacement away from the bag axis, from (x, around-arc) noise; bend and twist."""
    s = sh["seed"]
    ang = np.arctan2(y - yc, z)
    n = fbm(x / 0.16, ang * 0.16 / 0.16, 2, s) + 0.45 * vnoise(x / 0.06, ang * 0.16 / 0.06, s + 7)
    amp = sh["lump"] * env * (1.0 if top else 0.4)
    r = np.hypot(y - yc, z) + 1e-9
    y = y + amp * n * (y - yc) / r; z = z + amp * n * z / r
    tt = x / sh["L"]
    z = z + sh["bend"] * (1 - (2 * tt) ** 2)
    y = y + sh["twist"] * 2 * tt * z / (sh["W"] / 2) * 0.5
    return x, y, z

def _stations(nl, sh):
    k = np.arange(nl + 1) / nl
    return 0.5 - 0.5 * np.cos(np.pi * k)

def _grid_mesh(P, UV, quads_shape):
    nr, nc = quads_shape
    idx = np.arange(nr * nc).reshape(nr, nc)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); d = idx[1:, :-1].ravel()
    I = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    return Mesh(P.reshape(-1, 3), np.zeros((nr * nc, 3)), UV.reshape(-1, 2), I, MAT)

def _orient_out(m, centre_fn):
    """Flip the mesh if its triangles face inward (w.r.t. a centre point per triangle)."""
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    c = centre_fn(t.mean(1))
    if np.einsum("ij,ij->", fn, t.mean(1) - c) < 0: m.I = m.I[:, ::-1].copy()
    return m

def _u_of(th, sh, top):
    xm, ym, zm, _, _ = _section(np.full(len(th), 0.5), th, sh, top)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(ym), np.diff(zm)))]; return arc / arc[-1]

def _axis_centre(yc):
    return lambda q: np.c_[q[:, 0], np.full(len(q), yc), np.zeros(len(q))]

# Laid in a wall / ring: a fat, tamped pillow. Around: points on the closed section; along: stations s in (0, 1) of
# the half length (mirrored), closed at both ends by a rounded end (pole). Smooth normals over the whole bag.
_A0 = (0, 28, 58, 90, 122, 152, 180, 222, 270, 318)          # degrees around the section: denser over the top
_A1 = (0, 42, 90, 138, 180, 238, 302)
PILLOW = {"wall0": (_A0, (0.32, 0.70, 0.92)), "ring0": (_A0, (0.45, 0.88)),
          "wall1": (_A1, (0.0, 0.80)), "ring1": (_A1, (0.70,))}

def pillow_mesh(kind="Laid", res="wall0"):
    """Filled, tamped bag as laid in a wall: a squashed superellipse section (about 0.29 x 0.13, flat pressed base, soft
    bulging sides, a rounded top with a shallow tamping dent), plan corners and ends rounded, no flange. Bag frame:
    length X (sewn end -X, folded neck +X), width Z, bottom y = 0."""
    torn = kind == "Torn"                                            # split and half emptied: low, sagging along the top
    sh = SHAPES["Laid" if torn else kind]; L, W, H = sh["L"], sh["W"], sh["H"] * (0.70 if torn else 1.0)
    ang, sp = PILLOW[res]
    sp = np.array(sp); s = np.r_[-sp[::-1], sp] if sp[0] > 0 else np.r_[-sp[:0:-1], sp]   # stations, -s_max .. s_max
    th = np.radians(np.array(ang, float)); na = len(th)            # 0 = -Z side (seam), 90 top, 180 = +Z (fold), 270 bottom
    hb = 0.30                                                       # share of the height below the widest line
    def sec(sv, thv):
        a = np.abs(sv)
        fw = (1 - np.clip(a, 0, 1) ** 5) ** (1 / 5); fh = (1 - np.clip(a, 0, 1) ** 3.4) ** (1 / 3.4)
        fw = 0.30 + 0.70 * fw; fh = 0.38 + 0.62 * fh
        cz, sy = np.cos(thv), np.sin(thv)
        up = sy >= 0
        ez = np.where(up, 2 / 2.7, 2 / 4.6); ey = np.where(up, 2 / 2.8, 2 / 5.0)
        hw = W / 2 * fw * (0.97 + 0.03 * np.cos(np.pi * sv / 2))
        z = -hw * np.sign(cz) * np.abs(cz) ** ez
        yc = hb * H * fh
        y = yc + np.where(up, (1 - hb), hb) * H * fh * np.sign(sy) * np.abs(sy) ** ey
        x = L / 2 * sv * (1 - 0.06 * (np.abs(cz) ** 6) * np.clip((np.abs(sv) - 0.6) / 0.4, 0, 1))   # soft plan corners
        return x, y, z, yc, fw * fh
    S_, TH = np.meshgrid(s, th, indexing="ij")
    x, y, z, yc, env = sec(S_, TH)
    # tamping dent on top, lumpy fill (smooth, low amplitude), bend and twist
    up = np.sin(TH) > 0
    y = y - (0.022 if torn else 0.006) * np.exp(-((x / (L * (0.36 if torn else 0.3))) ** 2 + (z / (W * 0.3)) ** 2)) * up
    seed = sh["seed"] + 101
    n = fbm(x / 0.15, TH * 0.16 / 0.15, 2, seed) + 0.35 * vnoise(x / 0.07, TH * 0.16 / 0.07, seed + 7)
    amp = (0.011 if torn else 0.007) * env * np.where(up, 1.0, 0.35)
    r = np.hypot(y - yc, z) + 1e-9
    y = y + amp * n * (y - yc) / r; z = z + amp * n * z / r
    tt = x / L
    z = z + sh["bend"] * 0.6 * (1 - (2 * tt) ** 2); y = y + sh["twist"] * 0.5 * 2 * tt * z / (W / 2) * 0.5
    y = np.maximum(y, 0.0)
    # UVs: around = arc on the mid section (top half 0..1, bottom half mirrored back), along = stations
    xm, ym, zm, _, _ = sec(np.zeros(na + 1), np.r_[th, 2 * np.pi])
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(ym), np.diff(zm)))]
    half = arc[list(th).index(np.pi)]; ua = arc[:na]; ua = np.where(ua <= half, ua / half, 2 - ua / half)
    v0, vend = 70.0, NECK_Y - 60.0                                   # plain cloth only (no end seam / fold printed on the ends)
    vv = v0 + (s + 1) / 2 * (vend - v0)
    U, V = np.meshgrid(ua, vv, indexing="xy")
    P = np.stack([x, y, z], -1).reshape(-1, 3); UV = _px(2 + U * (BODY_W - 4), V).reshape(-1, 2)
    ns = len(s); idx = np.arange(ns * na).reshape(ns, na); nx = np.roll(idx, -1, axis=1)
    a, b, c, d = idx[:-1].ravel(), nx[:-1].ravel(), nx[1:].ravel(), idx[1:].ravel()
    I = [np.c_[a, b, c], np.c_[a, c, d]]
    # rounded ends: a pole a little beyond the last ring, low down (the flattened sewn / folded end)
    for e, row, vp in ((-1, 0, v0 - 30), (1, ns - 1, vend + 30)):
        rp = P[idx[row]]; pole = np.array([e * L / 2, rp[:, 1].mean() * 0.85, rp[:, 2].mean()])
        k = len(P); P = np.vstack([P, pole]); UV = np.vstack([UV, _px(BODY_W / 2, vp)])
        r0, r1 = idx[row], nx[row]
        I.append(np.c_[np.full(na, k), r1, r0] if e < 0 else np.c_[np.full(na, k), r0, r1])
    m = Mesh(P, np.zeros_like(P), UV, np.vstack(I), MAT)
    m = _orient_out(m, lambda q: np.c_[q[:, 0] * 0.5, np.full(len(q), H * 0.4), np.zeros(len(q))])
    m.N = np.zeros_like(m.P); weld_normals(m, eps=1e-6)
    return m

def bag_mesh(kind="Laid", res="hi", sh=None):
    """One filled bag (Laid / Slumped / Tied) in the bag frame, atlas UVs."""
    if res in PILLOW and sh is None and kind != "Tied": return pillow_mesh(kind, res)   # (also "Torn", deflated)
    sh = dict(SHAPES[kind] if sh is None else sh)
    nt, nb, nl = RES[res]
    ts = _stations(nl, sh)
    parts = []
    xs, ys, zs, _, _ = _section(ts, np.full(len(ts), np.pi / 2), sh, True)
    al = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]; v = al / al[-1]
    vend = NECK_Y if sh["neck"] == "tied" else NECK_Y + 40
    for top, na in ((True, nt), (False, nb)):
        th = np.linspace(0, np.pi, na + 1) if top else np.linspace(2 * np.pi, np.pi, na + 1)
        T_, TH = np.meshgrid(ts, th, indexing="ij")
        x, y, z, yc, env = _section(T_, TH, sh, top)
        x, y, z = _lumps(x, y, z, yc, env, sh, top)
        if not top: y = np.maximum(y, 0.0)
        U, V = np.meshgrid(_u_of(th, sh, top), v, indexing="xy")
        m = _grid_mesh(np.stack([x, y, z], -1), _px(2 + U * (BODY_W - 4), 2 + V * (vend - 2)), (len(ts), na + 1))
        parts.append(_orient_out(m, _axis_centre(sh["H"] * 0.42)))
    if sh["neck"] == "tied":
        parts += _tied_neck(sh, nt, nb, res)
    m = merge(parts)
    m.N = np.zeros_like(m.P); weld_normals(m, eps=1e-4)
    return m

def _pleat(th, x, pl, s):
    return 1 + pl * (0.6 * np.cos(3 * th + 1.3 + x * 31) + 0.4 * np.cos(5 * th + 0.4 + s))

def _tied_neck(sh, nt, nb, res):
    """Gathered neck: rings beyond the body end, pleated, tied with twine, frayed tuft that droops."""
    L, H = sh["L"], sh["H"]
    xb = L / 2
    env1, _, _ = _env(np.array([1.0]), sh)
    yc1 = 0.42 * H * env1[0] + sh["ye"] * (1 - env1[0])
    rings = [(xb + 0.026, 0.046, yc1 + 0.008, 0.10, 925), (xb + 0.052, 0.018, yc1 + 0.014, 0.06, 950),
             (xb + 0.078, 0.027, yc1 + 0.004, 0.11, 988), (xb + 0.102, 0.031, yc1 - 0.012, 0.13, 1021)]
    if res in ("lo", "wall1", "tmid"): rings = [rings[1], rings[3]]
    parts = []
    s = sh["seed"]
    for top, na in ((True, nt), (False, nb)):
        th = np.linspace(0, np.pi, na + 1) if top else np.linspace(2 * np.pi, np.pi, na + 1)
        x0, y0, z0, yc0, e0 = _section(np.ones(na + 1), th, sh, top)
        x0, y0, z0 = _lumps(x0, y0, z0, yc0, e0, sh, top)
        if not top: y0 = np.maximum(y0, 0.0)
        Ps = [np.c_[x0, y0, z0]]; Vs = [NECK_Y]
        for (xr, r, ycr, pl, vrow) in rings:
            pf = _pleat(th, xr, pl, s)
            sqy = 1.0 if r > 0.04 else 0.85
            fr = 0.006 * np.cos(5 * th + 1.0 + s) if vrow == 1021 else 0.0      # ragged cut end
            Ps.append(np.c_[np.full(na + 1, xr) + fr, np.maximum(ycr + r * np.sin(th) * pf * sqy, 0.004), -r * np.cos(th) * pf * 1.1])
            Vs.append(vrow)
        # true-scale weave: each ring gets a U span equal to its (slightly gathered) half circumference and V runs
        # by the real distance along the cloth, mirrored back into the body rows from the end seam (row NECK_Y), so
        # UV quads match the 3D quads (no shear, no stretch) and the weave converges on the tie like gathered cloth
        u = _u_of(th, sh, top)
        spans = np.r_[BODY_W - 4, [np.pi * rr[1] * 100 * PXCM * 1.3 for rr in rings]]
        U = BODY_W / 2 + (u[None, :] - 0.5) * spans[:, None]
        PP = np.stack(Ps, 0)
        arc = np.r_[np.zeros((1, na + 1)), np.cumsum(np.linalg.norm(np.diff(PP, axis=0), axis=2), 0)]
        V = NECK_Y - arc * 100 * PXCM
        m = _grid_mesh(np.stack(Ps, 0), _px(U, V), (len(Ps), na + 1))
        parts.append(_orient_out(m, _axis_centre(yc1 + 0.01)))
        # tuft mouth: fan to a recessed centre (the open, frayed end)
        last = Ps[-1]; c = np.array([rings[-1][0] - 0.020, rings[-1][2] + 0.002, 0.0])
        cp = np.vstack([c, last]); cu = np.vstack([_px(BODY_W / 2, V[-1].min() - 0.025 * 100 * PXCM), _px(U[-1], V[-1])])
        cm = Mesh(cp, np.zeros_like(cp), cu, [(0, 1 + i, 2 + i) for i in range(na)], MAT)
        parts.append(_orient_out(cm, lambda q: np.c_[q[:, 0] - 0.05, q[:, 1], q[:, 2]]))
    return parts

def twine_mesh(sh, res="hi"):
    """Jute twine wrapped round the gathered neck, knot on top and two short ends (hi only)."""
    if res not in ("hi", "thi", "mid", "tmid"): return None
    hi = res in ("hi", "thi")
    L, H = sh["L"], sh["H"]
    env1, _, _ = _env(np.array([1.0]), sh)
    yc = 0.42 * H * env1[0] + sh["ye"] * (1 - env1[0]) + 0.014
    xr = L / 2 + 0.052; r = 0.0215; rt = 0.0027
    a = np.linspace(-0.25 * np.pi, 2 * np.pi * 1.25, 11 if hi else 9)
    paths = [np.c_[xr - 0.004 + 0.008 * (a - a[0]) / (a[-1] - a[0]), yc + r * np.cos(a) * 1.0, r * np.sin(a) * 1.15]]
    if hi:
        k0 = np.array([xr, yc + r + 0.002, 0.0])
        paths.append(np.array([k0, k0 + (0.016, 0.002, 0.016), k0 + (0.028, -0.030, 0.036)]))
        paths.append(np.array([k0, k0 + (0.020, 0.000, -0.008), k0 + (0.040, -0.030, -0.014)]))
    parts = [_strand(p, rt, 3, v0=TWINE[1] + 6 + i * 80, vlen=70 if i else 240) for i, p in enumerate(paths)]
    if hi: parts.append(_ellip((xr + 0.002, yc + r + 0.0015, 0.0), (0.0065, 0.0045, 0.0075), 4, 2))
    return merge(parts)

def _strand(path, rad, sides, v0, vlen):
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    up = np.array([0.0, 1.0, 0.0]); P, UV = [], []
    a = np.cross(tg[0], up if abs(tg[0][1]) < 0.9 else np.array([1.0, 0, 0])); a /= np.linalg.norm(a)
    for i in range(n):
        a = a - tg[i] * (a @ tg[i]); a /= np.linalg.norm(a) + 1e-12; b = np.cross(tg[i], a)   # parallel transport
        for k in range(sides + 1):
            ang = 2 * np.pi * k / sides
            P.append(path[i] + rad * (a * math.cos(ang) + b * math.sin(ang)))
            UV.append((TWINE[0] + 4 + (TWINE[2] - 8) * k / sides, v0 + vlen * i / (n - 1)))
    m = _grid_mesh(np.array(P), _px(*np.array(UV).T), (n, sides + 1))
    m = _orient_out(m, lambda q: _nearest_on(path, q))
    m.N = np.zeros_like(m.P); weld_normals(m, 1e-6)
    return m

def _nearest_on(path, q):
    d = np.linalg.norm(q[:, None, :] - path[None, :, :], axis=2); return path[d.argmin(1)]

def _ellip(c, r, nu, nv, uv_reg=None):
    """Small ellipsoid (knots, pebbles)."""
    u = np.linspace(0, 2 * np.pi, nu + 1); v = np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
    U, V = np.meshgrid(u, v, indexing="xy")
    P = np.stack([c[0] + r[0] * np.cos(V) * np.cos(U), c[1] + r[1] * np.sin(V), c[2] + r[2] * np.cos(V) * np.sin(U)], -1)
    reg = uv_reg or TWINE
    UV = _px(reg[0] + 4 + U / (2 * np.pi) * (reg[2] - 8), reg[1] + 200 + (V / np.pi + 0.5) * 40)
    m = _grid_mesh(P, UV, (nv + 1, nu + 1))
    m = _orient_out(m, lambda q: np.tile(np.asarray(c, float), (len(q), 1)))
    m.N = np.zeros_like(m.P); weld_normals(m, 1e-7)
    return m

def bag_box(kind="Laid"):
    """LOD2: 20-triangle hexagonal box with the bag's footprint (hex section, tapered ends, end caps)."""
    sh = SHAPES[kind]; L, W, H = sh["L"], sh["W"], sh["H"]
    if sh["neck"] == "tied": L = L + 0.06
    hw = W / 2
    sec = np.array([(-hw, 0.45 * H), (-0.62 * hw, H), (0.62 * hw, H), (hw, 0.45 * H), (0.62 * hw, 0.0), (-0.62 * hw, 0.0)])
    us = np.array([0.0, 0.3, 0.7, 1.0, 0.7, 0.3])
    rings = []
    for xe, sc in ((-L / 2, 0.80), (L / 2, 0.80)):
        q = sec.copy(); q[:, 0] *= sc; q[:, 1] = q[:, 1] * sc + (1 - sc) * 0.3 * H * (q[:, 1] > 0)
        rings.append(np.c_[np.full(6, xe), q[:, 1], q[:, 0]])
    P, UV, I = [], [], []
    for k in range(6):   # side band: 6 quads
        k2 = (k + 1) % 6; base = len(P)
        for r_, vy in ((0, 60), (1, NECK_Y - 20)):
            P += [rings[r_][k], rings[r_][k2]]
            UV += [(2 + us[k] * (BODY_W - 4), vy), (2 + us[k2] * (BODY_W - 4), vy)]
        I += [(base, base + 1, base + 3), (base, base + 3, base + 2)]
    for r_, vy in ((0, 8), (1, NECK_Y + 30)):   # end caps: 4 triangles each
        base = len(P); P += list(rings[r_]); UV += [(2 + us[k] * (BODY_W - 4), vy) for k in range(6)]
        I += [(base, base + 1, base + 2), (base, base + 2, base + 3), (base, base + 3, base + 4), (base, base + 4, base + 5)]
    m = Mesh(np.array(P), np.zeros((len(P), 3)), _px(*np.array(UV).T), I, MAT)
    m = _orient_out(m, lambda q: np.tile((0.0, H * 0.45, 0.0), (len(q), 1)))
    # flat-ish shading: per-face normals averaged only where faces are nearly coplanar
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    m.N = np.zeros_like(m.P)
    for k in range(3): np.add.at(m.N, m.I[:, k], fn)
    m.N /= np.linalg.norm(m.N, axis=1, keepdims=True)
    weld_normals(m, 1e-5, keep_sharp=50)
    return m


# =================================================================== textures
SS = 2                                            # supersampling of the bake (2048 -> 1024)
PITCH = 1 / 4.4                                   # cm per thread (coarse 10 oz burlap, 4.4 threads / cm)

def C(*rgb): return np.array(rgb, float) / 255.0

PAL = {   # sRGB: top thread, under thread, see-through gap, stitch, dust, sand, extra
    "New":       dict(thr=C(142, 118, 86), und=C(128, 106, 76), gap=C(72, 60, 44), sti=C(156, 144, 120), dust=C(158, 144, 118),
                      sand=C(140, 118, 86), dusty=0.22, var=0.10),
    "Weathered": dict(thr=C(154, 140, 116), und=C(138, 124, 102), gap=C(82, 74, 62), sti=C(172, 166, 152), dust=C(178, 172, 158),
                      sand=C(150, 138, 116), dusty=0.22, var=0.10, green=C(128, 126, 100)),
    "Wet":       dict(thr=C(104, 82, 58), und=C(92, 72, 50), gap=C(44, 36, 27), sti=C(132, 118, 96), dust=C(80, 64, 48),
                      sand=C(84, 68, 52), dusty=0.0, var=0.12, mud=C(70, 56, 42)),
    "Rot":       dict(thr=C(128, 116, 94), und=C(112, 102, 82), gap=C(62, 56, 44), sti=C(160, 152, 134), dust=C(170, 160, 138),
                      sand=C(134, 118, 94), dusty=0.22, var=0.16, mold=C(52, 54, 44)),
}

def _down(a, f=SS):
    if f == 1: return a
    H, W = a.shape[:2]
    return a.reshape(H // f, f, W // f, f, *a.shape[2:]).mean((1, 3))

def _cloth_fields():
    """Weave structure of the cloth region at SS x resolution (shared by every condition)."""
    W, H = BODY_W * SS, BODY_H * SS
    y, x = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    fx, fy = x / (PXCM * SS), y / (PXCM * SS)         # cm in the cloth
    p = PITCH
    # irregular thread paths (burlap is loosely, unevenly woven)
    wx = 0.26 * p * fbm(fx / 1.6, fy / 5.0, 2, 1) + 0.10 * p * vnoise(fx / 0.5, fy / 1.3, 2)
    wy = 0.26 * p * fbm(fx / 5.0, fy / 1.6, 2, 3) + 0.10 * p * vnoise(fx / 1.3, fy / 0.5, 4)
    X = (fx + wx) / p; Y = (fy + wy) / p
    i = np.floor(X).astype(np.int64); j = np.floor(Y).astype(np.int64)
    ax = X - i - 0.5; ay = Y - j - 0.5
    # per-thread width, slubs (thick spots) along the thread, tone
    wi = 0.60 + 0.16 * _hash(i, 0, 7) + 0.16 * vnoise(i * 3.1, fy / 0.9, 8) + 0.10 * np.clip(vnoise(i * 5.3, fy / 0.35, 9) - 0.4, 0, 1)
    wj = 0.58 + 0.16 * _hash(j, 1, 7) + 0.16 * vnoise(fx / 0.9, j * 3.1, 10) + 0.10 * np.clip(vnoise(fx / 0.35, j * 5.3, 11) - 0.4, 0, 1)
    A = np.sqrt(np.clip(1 - (ax / (wi / 2)) ** 2, 0, 1)); B = np.sqrt(np.clip(1 - (ay / (wj / 2)) ** 2, 0, 1))
    ai = 0.85 + 0.3 * _hash(i, 2, 5); aj = 0.85 + 0.3 * _hash(j, 3, 5)
    mw = 0.5 + 0.5 * np.cos(np.pi * (Y - 0.5) + np.pi * i)
    mf = 0.5 + 0.5 * np.cos(np.pi * (X - 0.5) + np.pi * (j + 1))
    hw = A * ai * (0.30 + 0.70 * mw); hf = B * aj * (0.30 + 0.70 * mf)
    top = hw >= hf
    hthr = np.maximum(hw, hf)
    # hairy fibres along each thread
    fib_w = vnoise(fx / 0.05, fy / 0.32, 12); fib_f = vnoise(fx / 0.32, fy / 0.05, 13)
    fib = np.where(top, fib_w, fib_f)
    tone = np.where(top, 2 * _hash(i, 4, 3) - 1 + 0.5 * vnoise(i * 2.7, fy / 2.0, 14), 2 * _hash(j, 5, 3) - 1 + 0.5 * vnoise(fx / 2.0, j * 2.7, 15))
    cover = np.clip(hthr / 0.25, 0, 1)                # 0 in the open gaps
    h = 0.55 * hthr + 0.03 * fib * cover               # mm
    # ---- macro cloth features (mm), positions in cm
    xr, yr = fx, fy
    Wcm, Lcm = BODY_W / PXCM, NECK_Y / PXCM
    low = fbm(xr / 4.0, yr / 4.0, 3, 20)
    wrinkle = np.abs(fbm(xr / 3.0 + 0.3 * yr / 3, yr / 9.0, 3, 21)); wrinkle = sstep(0.12, 0.0, wrinkle) * (0.5 + 0.5 * fbm(xr / 6, yr / 6, 2, 22))
    crease = np.abs(fbm(xr / 2.2 + 0.5 * yr / 4, yr / 7.0 - 0.2 * xr / 5, 3, 28)); crease = sstep(0.10, 0.0, crease) * sstep(-0.3, 0.4, fbm(xr / 5, yr / 5, 2, 29))
    h = h + 0.35 * low - 0.8 * wrinkle - 1.2 * crease
    # end pleats (sewn end, rows near 0) radiating from the corners; neck pleats along the length
    endz = sstep(5.0, 0.0, yr)
    pl = np.sin(2 * np.pi * (xr / 2.1 + 0.4 * fbm(xr / 3, yr / 3, 2, 23)))
    h = h + 0.8 * endz * pl * (0.4 + 0.6 * sstep(0.0, 3.0, np.minimum(xr, Wcm - xr)))
    neck = sstep(Lcm - 1.5, Lcm + 1.5, yr)
    pln = np.sin(2 * np.pi * (xr / 1.5 + 0.6 * fbm(xr / 2, yr / 2, 2, 24)))
    h = h + 1.1 * neck * pln * sstep(Lcm + 3.2, Lcm + 1.8, yr)      # pleats fade out past the tie (rows > 950)
    # sewn end: double cloth (raised allowance) + stitch row at 1.1 cm; side seam along x = 0 likewise; fold line at x = W
    allow_e = sstep(1.5, 1.2, yr); allow_s = sstep(1.5, 1.2, xr) * (yr < Lcm + 2)
    h = h + 0.35 * np.maximum(allow_e, allow_s)
    def stitches(along, across, c0, period=0.55, length=0.42):
        ph = (along / period) % 1.0
        on = sstep(0.0, 0.06, ph) * sstep(length / period, length / period - 0.06, ph)
        prof = np.sqrt(np.clip(1 - ((across - c0) / 0.055) ** 2, 0, 1))
        return on * prof, sstep(0.12, 0.0, np.abs(across - c0))
    st_e, gr_e = stitches(xr + 0.07 * vnoise(xr, 1, 25), yr, 1.05 + 0.05 * vnoise(xr / 3, 0, 26))
    st_s, gr_s = stitches(yr, xr, 1.05 + 0.05 * vnoise(0, yr / 3, 27))
    st_s = st_s * (yr > 1.0) * (yr < Lcm + 1.0); gr_s = gr_s * (yr > 1.0) * (yr < Lcm + 1.0)
    stitch = np.maximum(st_e, st_s); groove = np.maximum(gr_e, gr_s) * (1 - stitch)
    h = h - 0.30 * groove + 0.55 * stitch
    fold = sstep(0.5, 0.0, Wcm - xr)
    h = h - 0.25 * fold
    # frayed cut end of the neck (last 1.2 cm): weft gone, warp ends loose and splayed
    fray = sstep(Lcm + 5.9, Lcm + 6.4, yr) * (yr < (BODY_H - 2) / PXCM)
    loose = np.abs(vnoise(fx / 0.06, fy / 0.9, 30)) < 0.18
    h = np.where(fray > 0.5, np.where(loose, 0.6 + 0.2 * fib, A * ai * 0.6), h)
    return dict(h=h, top=top, tone=tone, fib=fib, cover=cover, low=low, wrinkle=np.maximum(wrinkle, crease), stitch=stitch, groove=groove,
                endz=endz, neck=neck, fold=fold, fray=fray, loose=loose, fx=fx, fy=fy, allow=np.maximum(allow_e, allow_s))

def _cloth_bc(F, cond):
    pal = PAL["New" if cond == "Weathered" else cond]; fx, fy = F["fx"], F["fy"]     # Weathered = New, sun-bleached
    Wcm, Lcm = BODY_W / PXCM, NECK_Y / PXCM
    top, tone, fib, cover = F["top"], F["tone"], F["fib"], F["cover"]
    thr = np.where(top[..., None], pal["thr"], pal["und"])
    thr = thr * (1 + pal["var"] * tone[..., None] + 0.07 * fib[..., None])
    blot = fbm(fx / 7.0, fy / 7.0, 3, 40 + len(cond))
    thr = thr * (1 + 0.06 * blot[..., None])
    dark = (np.where(top, _hash(np.floor((fx + 0.0) / PITCH).astype(np.int64), 9, 1), _hash(np.floor(fy / PITCH).astype(np.int64), 10, 1)) > 0.93)
    thr = thr * np.where(dark, 0.78, 1.0)[..., None]
    thr = thr * (1 - 0.10 * F["wrinkle"][..., None])
    col = thr * cover[..., None] + pal["gap"] * (1 - cover[..., None])
    # at arm's length filled burlap reads as an even dusty tan: keep only ~1/3 of the weave contrast in the colour
    # (the weave lives in the normal map), keep the large-scale blotching
    flat = (0.62 * pal["thr"] + 0.28 * pal["und"] + 0.10 * pal["gap"]) * (1 + 0.07 * blot[..., None] + 0.03 * fbm(fx / 2.0, fy / 2.0, 2, 39)[..., None])
    col = flat + 0.34 * (col - flat)
    cav = np.clip(0.5 - F["h"] / 1.2, 0, 1) * (1 - cover * 0.6) + 0.6 * F["wrinkle"]
    dust = np.clip(pal["dusty"] * (0.6 * cav + 0.5 * F["groove"] + 0.4 * F["endz"] * 0.5) * (0.7 + 0.6 * sstep(-0.3, 0.6, fbm(fx / 3, fy / 3, 2, 41))), 0, 0.85)
    col = col * (1 - dust[..., None]) + pal["dust"] * dust[..., None]
    sti = pal["sti"] * (1 + 0.08 * fib[..., None])
    col = col * (1 - F["stitch"][..., None]) + sti * F["stitch"][..., None]
    col = col * (1 - 0.12 * F["groove"][..., None])
    if cond == "Weathered":
        # sun-bleached: New's hue, about 10% lighter and 40% less saturated (dusty grey-tan, still burlap); a faint
        # copper-naphthenate (rot-proofing) green survives only in blotches toward the seam side
        lum = (col * np.array([0.30, 0.59, 0.11])).sum(-1, keepdims=True)
        col = (lum + 0.60 * (col - lum)) * 1.13
        bleach = sstep(-0.2, 0.7, fbm(fx / 14, fy / 14, 2, 44)) * 0.05
        col = col * (1 + bleach[..., None])
        g = sstep(-0.1, 0.6, fbm(fx / 9.0, fy / 9.0, 3, 42)) * sstep(Wcm * 0.6, Wcm * 0.1, fx)
        col = col * (1 - g[..., None] * 0.08) + PAL["Weathered"]["green"] * g[..., None] * 0.08
        fuzz = np.clip(vnoise(fx / 0.05, fy / 0.05, 43) - 0.55, 0, 1) * 2.0 * cover
        col = col + 0.03 * fuzz[..., None]
    if cond == "Wet":
        side = sstep(4.5, 0.0, np.minimum(fx, Wcm - fx)) + 0.6 * sstep(6.0, 0.0, fy)
        spl = sstep(0.15, 0.55, fbm(fx / 0.9, fy / 0.9, 3, 45) * 0.5 + 0.5 * vnoise(fx / 0.3, fy / 0.3, 46) + 0.6 * side - 0.3)
        smear = sstep(-0.1, 0.5, fbm(fx / 5, fy / 5, 3, 47)) * 0.5
        mud = np.clip(np.maximum(spl, smear * 0.7), 0, 1)
        col = col * (1 - 0.85 * mud[..., None]) + pal["mud"] * (1 + 0.15 * vnoise(fx / 0.4, fy / 0.4, 48))[..., None] * 0.85 * mud[..., None]
        damp = 0.85 + 0.15 * sstep(-0.4, 0.6, fbm(fx / 6, fy / 6, 2, 49))
        col = col * damp[..., None]
    if cond == "Rot":
        fade = sstep(-0.3, 0.6, fbm(fx / 10, fy / 10, 3, 50)) * 0.25
        col = col * (1 - fade[..., None]) + C(168, 158, 138) * fade[..., None]
        spots = np.clip(sstep(0.35, 0.62, fbm(fx / 0.8, fy / 0.8, 3, 51) * 0.6 + 0.6 * sstep(0.2, 0.7, fbm(fx / 8, fy / 8, 2, 52))), 0, 1)
        col = col * (1 - 0.7 * spots[..., None]) + pal["mold"] * 0.7 * spots[..., None]
        rot = sstep(0.25, 0.6, fbm(fx / 3.5, fy / 3.5, 3, 53))           # fibre breakdown: open, thin, darker
        thin = rot * (1 - cover * 0.75)
        col = col * (1 - 0.6 * thin[..., None]) + pal["sand"] * 0.55 * 0.6 * thin[..., None]
        # split seams: stretches of the side and end seam opened up, sand showing
        sp_s = (vnoise(0, fy / 6.0, 54) > 0.25) * sstep(0.55, 0.15, fx) * (fy > 3) * (fy < Lcm - 2)
        sp_e = (vnoise(fx / 6.0, 0, 55) > 0.2) * sstep(0.55, 0.15, fy) * (fx > 3) * (fx < Wcm - 3)
        sp = np.clip(sp_s + sp_e, 0, 1)
        sandc = pal["sand"] * (1 + 0.15 * vnoise(fx / 0.08, fy / 0.08, 56))[..., None]
        col = col * (1 - sp[..., None]) + sandc * sp[..., None]
        edge = np.clip(sstep(0.85, 0.55, fx) * (1 - sstep(0.55, 0.15, fx)) * (sp_s > 0) + sstep(0.85, 0.55, fy) * (1 - sstep(0.55, 0.15, fy)) * (sp_e > 0), 0, 1)
        col = col * (1 - 0.5 * edge[..., None])
        holes = sstep(0.62, 0.70, vnoise(fx / 1.6, fy / 1.6, 57) * 0.7 + 0.3 * rot) * (1 - F["neck"])
        col = col * (1 - holes[..., None]) + sandc * 0.9 * holes[..., None]
    # frayed mouth: loose fibres light, gaps dark
    fr = F["fray"][..., None]
    frc = np.where(F["loose"][..., None], pal["thr"] * (1.0 + 0.1 * F["fib"][..., None]), pal["und"] * 0.75)
    col = col * (1 - fr) + frc * fr
    return np.clip(col, 0, 1)

def _cloth_orm(F):
    h = F["h"]
    k = 9
    pad = np.pad(h, k, mode="edge"); cs = pad.cumsum(0).cumsum(1)
    loc = (cs[2 * k:, 2 * k:] - cs[:-2 * k, 2 * k:] - cs[2 * k:, :-2 * k] + cs[:-2 * k, :-2 * k]) / (2 * k) ** 2
    loc = loc[:h.shape[0], :h.shape[1]]
    ao = np.clip(1 - 0.55 * np.clip(loc - h, 0, None) - 0.2 * F["groove"] - 0.15 * F["neck"] * (F["h"] < 0.1), 0.35, 1)
    rough = 0.90 + 0.05 * F["fib"] - 0.04 * F["cover"] + 0.03 * F["low"] - 0.06 * F["stitch"]
    return np.dstack([ao, np.clip(rough, 0.6, 1), np.zeros_like(h)])

def _normal_from_h(h, px_mm, strength=1.0):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 / px_mm * strength
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 / px_mm * strength
    n = np.dstack([-gx, gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n

def _sand_fields(W, H, cm_per_px, seed=60):
    y, x = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    fx, fy = x * cm_per_px, y * cm_per_px
    grain = vnoise(fx / 0.05, fy / 0.05, seed) * 0.6 + 0.4 * vnoise(fx / 0.11, fy / 0.11, seed + 1)
    peb = np.zeros_like(fx)
    rng = _rng(seed)
    for _ in range(int(W * H * cm_per_px ** 2 / 14)):
        cx, cy, r = rng.uniform(0, W * cm_per_px), rng.uniform(0, H * cm_per_px), rng.uniform(0.05, 0.22)
        d = np.hypot((fx - cx) / r, (fy - cy) / (r * rng.uniform(0.6, 1)))
        peb = np.maximum(peb, np.sqrt(np.clip(1 - d * d, 0, 1)) * rng.uniform(0.5, 1))
    low = fbm(fx / 4, fy / 4, 3, seed + 2)
    h = 0.12 * grain + 1.4 * peb + 0.8 * low
    return dict(h=h, grain=grain, peb=peb, low=low, fx=fx, fy=fy)

def _sand_bc(F, cond):
    pal = PAL[cond]
    c = pal["sand"] * (1 + 0.16 * F["grain"][..., None] + 0.07 * F["low"][..., None])
    dark = np.clip(vnoise(F["fx"] / 0.07, F["fy"] / 0.07, 70) - 0.55, 0, 1) * 1.6
    c = c * (1 - 0.35 * dark[..., None])
    pc = pal["sand"] * 0.82 * (1 + 0.20 * vnoise(F["fx"] / 0.3, F["fy"] / 0.3, 71))[..., None]
    if cond == "Wet": pc = pc * 0.6
    pm = (F["peb"] > 0.05)[..., None]
    c = np.where(pm, pc * (0.75 + 0.25 * F["peb"][..., None]), c)
    if cond == "Wet":
        pud = sstep(0.2, 0.5, fbm(F["fx"] / 5, F["fy"] / 5, 2, 72))
        c = c * (1 - 0.3 * pud[..., None])
    return np.clip(c, 0, 1)

def _twine_fields(W, H):
    y, x = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    u = x / W; v = y / H
    ply = (u * 2 + v * 34) % 1.0                      # two plies twisting along the strand
    prof = np.sin(np.pi * ply) ** 0.6
    fib = vnoise(u * 40, v * 300, 80)
    h = 0.5 * prof + 0.08 * fib
    return dict(h=h, prof=prof, fib=fib)

def _twine_bc(F, cond):
    pal = PAL[cond]
    c = (pal["thr"] * 0.92) * (0.72 + 0.32 * F["prof"][..., None] + 0.08 * F["fib"][..., None])
    return np.clip(c, 0, 1)

def _region(a, reg, val):
    x0, y0, w, h = (k * SS for k in reg); a[y0:y0 + h, x0:x0 + w] = val

def bake_atlas(out, conds=CONDS, size=None):
    """All sandbag textures: T_Sandbag_N / _ORM (shared) and T_Sandbag_<Cond>_BC."""
    from textures import save
    W = TEX * SS
    F = _cloth_fields()
    N = np.zeros((W, W, 3)); ORM = np.zeros((W, W, 3)); BC = {c: np.zeros((W, W, 3)) for c in conds}
    _region(N, (0, 0, BODY_W, BODY_H), _normal_from_h(F["h"], 10 / (PXCM * SS), 1.25))
    _region(ORM, (0, 0, BODY_W, BODY_H), _cloth_orm(F))
    for c in conds: _region(BC[c], (0, 0, BODY_W, BODY_H), _cloth_bc(F, c))
    # sand / soil
    cmpx = 30.0 / (SAND[2] * SS)
    SF = _sand_fields(SAND[2] * SS, SAND[3] * SS, cmpx)
    _region(N, SAND, _normal_from_h(SF["h"], cmpx * 10, 1.0))
    _region(ORM, SAND, np.dstack([np.clip(1 - 0.25 * SF["peb"] * 0 - 0.15 * np.clip(-SF["low"], 0, 1), 0, 1), 0.93 + 0.04 * SF["grain"], np.zeros_like(SF["h"])]))
    for c in conds: _region(BC[c], SAND, _sand_bc(SF, c))
    # twine
    TF = _twine_fields(TWINE[2] * SS, TWINE[3] * SS)
    _region(N, TWINE, _normal_from_h(TF["h"], 0.12, 1.0))
    _region(ORM, TWINE, np.dstack([0.75 + 0.25 * TF["prof"], 0.88 + 0.04 * TF["fib"], np.zeros_like(TF["h"])]))
    for c in conds: _region(BC[c], TWINE, _twine_bc(TF, c))
    # spare: inside of the cloth, caked with sand
    x0, y0, w, h = (k * SS for k in SPARE)
    cr = slice(400, 400 + h), slice(0, w if w <= BODY_W * SS else BODY_W * SS)
    hh = np.tile(F["h"][cr], (1, int(math.ceil(w / (BODY_W * SS)))))[:, :w]
    caked = sstep(-0.2, 0.4, fbm(np.arange(w)[None, :] / 60.0, np.arange(h)[:, None] / 60.0, 3, 90))
    N[y0:y0 + h, x0:x0 + w] = _normal_from_h(hh * (1 - 0.6 * caked), 10 / (PXCM * SS))
    ORM[y0:y0 + h, x0:x0 + w] = np.dstack([np.full((h, w), 0.8), np.full((h, w), 0.95), np.zeros((h, w))])
    for c in conds:
        cl = np.tile(_cloth_bc(F, c)[cr], (1, int(math.ceil(w / (BODY_W * SS))), 1))[:, :w] * 0.93
        ck = caked * 0.55
        BC[c][y0:y0 + h, x0:x0 + w] = cl * (1 - ck[..., None]) + PAL[c]["sand"] * 0.95 * ck[..., None]
        # last rows: the torn, frayed edge of a flap (cross threads gone, loose ends, shadow between them)
        yy = np.arange(h)[:, None] / h; xx = np.arange(w)[None, :] / SS
        # the last rows: thin, dark loose fibres over the cloth, getting sparser toward the torn edge
        edge = sstep(0.62 + 0.10 * vnoise(xx / 7.0, 0, 92), 0.95, yy)
        fib = np.abs(vnoise(xx / 0.35 + 3.0 * vnoise(xx / 3.0, yy * 2, 94), yy * 1.5, 93)) < 0.07
        dk = (fib * (0.35 + 0.5 * edge) + 0.18 * edge)[..., None]
        BC[c][y0:y0 + h, x0:x0 + w] = BC[c][y0:y0 + h, x0:x0 + w] * (1 - dk) + PAL[c]["gap"] * 0.7 * dk
    # wall impostor (front and top), baked from the bag meshes
    imp = _bake_impostor(BC, conds)
    for reg, (n_, orm_, bcs) in imp.items():
        _region(N, reg, n_); _region(ORM, reg, orm_)
        for c in conds: _region(BC[c], reg, bcs[c])
    Nd = _down(N); Nd /= np.linalg.norm(Nd, axis=2, keepdims=True)
    files = [save(out, "T_Sandbag_N.jpg", Nd * 0.5 + 0.5, q=75), save(out, "T_Sandbag_ORM.jpg", _down(ORM), q=88, size=(512, 512))]
    for c in conds:
        files.append(save(out, f"T_Sandbag_{c}_BC.jpg", _down(BC[c]), q=85, size=size))
    return files

def make_textures(out):
    return bake_atlas(out)


# =================================================================== layouts
class Bag:
    __slots__ = ("kind", "pos", "yaw", "pitch", "roll", "scale", "tint", "hidden", "lo")
    def __init__(self, kind, pos, yaw=0.0, pitch=0.0, roll=0.0, scale=(1, 1, 1), tint=1.0, lo=False):
        self.kind = kind; self.pos = np.asarray(pos, float); self.yaw, self.pitch, self.roll = yaw, pitch, roll
        self.scale = np.asarray(scale, float); self.tint = tint; self.hidden = False
        self.lo = lo            # outer-face bag of a big emplacement: one resolution step coarser
    def M(self):
        return chain(T(*self.pos), Ry(D(self.yaw)), Rz(D(self.pitch)), Rx(D(self.roll)), S(*self.scale))

_GEO = {}
def _geo(kind, res):
    key = (kind, res)
    if key not in _GEO:
        if res == "box": m = bag_box("Laid" if kind == "Torn" else kind)
        elif kind == "Torn" and res in PILLOW: m = pillow_mesh("Torn", res)     # in a wall: the deflated bag (no gash)
        elif kind == "Torn": m = torn_mesh({"hi": "mid"}.get(res, res), spill=False)
        elif kind == "Tied":
            r2 = {"hi": "thi", "mid": "tmid", "lo": "lo"}.get(res, res)
            m = bag_mesh(kind, r2); tw = twine_mesh(SHAPES[kind], "tmid" if r2 == "thi" else ("x" if r2 == "tmid" else r2))
            if tw is not None: m = merge([m, tw])
        else:
            m = bag_mesh(kind, res)
        _GEO[key] = m
    return _GEO[key]

def _inside_local(q, kind, shrink=0.92):
    """q (n,3) in the bag's unscaled frame -> bool inside the (shrunk) filled volume."""
    sh = SHAPES["Laid" if kind == "Torn" else kind]
    L, W, H = sh["L"], sh["W"], sh["H"]
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    t = np.clip((x + L / 2) / L, 0, 1)
    hw, Hb, Ht, yc, env = _dims(t, sh)
    if kind == "Torn": Ht = Ht * 0.6
    dy = y - yc; hh = np.where(dy > 0, Ht, Hb) + 1e-6
    up = dy > 0
    f = (np.abs(z) / (hw * shrink)) ** np.where(up, sh["nz"], sh["nzb"]) + (np.abs(dy) / (hh * shrink)) ** np.where(up, sh["my"], sh["myb"])
    return (np.abs(x) < L / 2 * 0.985) & (f < 1.0) & (env > 0.05)

VIS_MIN_PX = 3

def _view_dirs():
    out = [np.array([0.0, -1.0, 0.0])]
    for j, (el, naz) in enumerate(((3, 24), (12, 20), (24, 16), (38, 16), (55, 12), (74, 8))):
        for k in range(naz):
            az = 2 * math.pi * (k + 0.5 * (j % 2)) / naz
            out.append(-np.array([math.cos(D(el)) * math.cos(az), math.sin(D(el)), math.cos(D(el)) * math.sin(az)]))
    return out

def visible_tris(meshes, occ=(), px=0.005, dirs=None, min_px=VIS_MIN_PX):
    """Exact visibility of the actual triangles: orthographic z-buffer renders from 61 directions over the upper
    hemisphere (ground excluded); a triangle is kept when it wins at least one pixel facing the camera in any view.
    meshes / occ: world-space Mesh lists (occ only occlude). Returns one bool array per mesh."""
    P = np.vstack([m.P for m in list(meshes) + list(occ)]); offs = np.cumsum([0] + [len(m.P) for m in list(meshes) + list(occ)])
    I = np.vstack([m.I + o for m, o in zip(list(meshes) + list(occ), offs)])
    nmain = sum(len(m.I) for m in meshes)
    T = P[I]; fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    best = np.zeros(len(I), np.int64); rng = np.random.default_rng(7)
    for d in (dirs or _view_dirs()):
        d = d / np.linalg.norm(d)
        r = np.cross(d, [0, 1, 0] if abs(d[1]) < 0.99 else [1, 0, 0]); r /= np.linalg.norm(r); u = np.cross(r, d)
        X = T @ r / px + rng.uniform(0, 1); Y = T @ u / px + rng.uniform(0, 1); Z = T @ d
        x0 = np.floor(X.min(1)).astype(np.int64); x1 = np.floor(X.max(1)).astype(np.int64)
        y0 = np.floor(Y.min(1)).astype(np.int64); y1 = np.floor(Y.max(1)).astype(np.int64)
        gx0, gy0 = x0.min(), y0.min(); Wd = int(x1.max() - gx0 + 1)
        w = x1 - x0 + 1; h = y1 - y0 + 1; cnt = w * h
        tid = np.repeat(np.arange(len(I)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = x0[tid] + k % w[tid] + 0.5; cy = y0[tid] + k // w[tid] + 0.5
        ax, bx, cxx = X[tid, 0], X[tid, 1], X[tid, 2]; ay, by, cyy = Y[tid, 0], Y[tid, 1], Y[tid, 2]
        den = (by - cyy) * (ax - cxx) + (cxx - bx) * (ay - cyy)
        ok = np.abs(den) > 1e-12; den = np.where(ok, den, 1.0)
        w0 = ((by - cyy) * (cx - cxx) + (cxx - bx) * (cy - cyy)) / den
        w1 = ((cyy - ay) * (cx - cxx) + (ax - cxx) * (cy - cyy)) / den
        w2 = 1 - w0 - w1
        ins = ok & (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        tid, w0, w1, w2 = tid[ins], w0[ins], w1[ins], w2[ins]
        z = w0 * Z[tid, 0] + w1 * Z[tid, 1] + w2 * Z[tid, 2]
        above = (w0 * T[tid, 0, 1] + w1 * T[tid, 1, 1] + w2 * T[tid, 2, 1]) > -0.002     # the ground hides what is below it
        pix = ((cy[ins] - 0.5 - gy0) * Wd + (cx[ins] - 0.5 - gx0)).astype(np.int64)
        zb = np.full(pix.max() + 1, np.inf); np.minimum.at(zb, pix, z)
        win = z <= zb[pix] + 2e-4
        front = (fn[tid] @ d) < 0
        best = np.maximum(best, np.bincount(tid[win & front & above], minlength=len(I)))
    vis = best >= min_px; visible_tris.best = best[:nmain]
    out = []; o = 0
    for m in meshes: out.append(vis[o:o + len(m.I)]); o += len(m.I)
    return out

def cull_and_merge(bags, res, rays=True, occ=(), min_px=None, core=()):
    """World meshes of the bags at resolution res; triangles that cannot be seen from anywhere above ground (pressed
    against a neighbour, buried in the core, under the skirt) are dropped (visible_tris). Bags left with no triangle
    are flagged hidden (still in the layout)."""
    ms = [_geo(b.kind, res).xf(b.M()) for b in bags] + [c.copy() for c in core]
    far = res in ("wall1", "ring1", "mid")          # LOD1: seen from 15 m+, visibility judged at 1.5 cm pixels
    keep = (visible_tris(ms, occ, px=0.015 if far else 0.005, min_px=min_px or (2 if far else VIS_MIN_PX)) if (rays and len(bags) > 1)
            else [np.ones(len(m.I), bool) for m in ms])
    out = []
    for c, kp in zip(ms[len(bags):], keep[len(bags):]):     # the dark sand core: only what shows through the joints
        if kp.any(): sub = _subset(c, kp); sub.COL = np.tile((0.40, 0.38, 0.36), (len(sub.P), 1)); out.append(sub)
    for b, m, kp in zip(bags, ms, keep):
        b.hidden = False
        if not kp.any(): b.hidden = True; continue
        sub = _subset(m, kp) if not kp.all() else m
        sub.COL = np.tile(_tint_rgb(b.tint), (len(sub.P), 1))
        out.append(sub)
    return out

def _subset(m, keep):
    I = m.I[keep]; used = np.unique(I); remap = -np.ones(len(m.P), np.int64); remap[used] = np.arange(len(used))
    s = Mesh(m.P[used], m.N[used], m.UV[used], remap[I], m.mat)
    if getattr(m, "COL", None) is not None: s.COL = m.COL[used]
    return s

def _tint_rgb(t):
    """Per-bag tint (COLOR_0): brightness t, tiny warm/green swing derived from it."""
    w = (t * 7919.0) % 1.0 - 0.5
    return np.array([t * (1 + 0.025 * w), t, t * (1 - 0.03 * w)]).clip(0, 1)

def layout_extras(bags, name):
    kinds = []
    rows = []
    for b in bags:
        vid = VAR_IDS[b.kind]
        if vid not in kinds: kinds.append(vid)
        rows.append([kinds.index(vid)] + [round(float(v), 3) for v in b.pos] + [round(float(b.yaw), 1), round(float(b.pitch), 1), round(float(b.roll), 1)]
                    + [round(float(v), 3) for v in b.scale] + [round(float(b.tint), 2)])
    return {"sandbag_layout": {
        "format": ["variant", "x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg", "sx", "sy", "sz", "tint"],
        "transform": "asset space; M = T(x,y,z) * Ry(yaw) * Rz(pitch) * Rx(roll) * S(sx,sy,sz) applied to the variant asset (origin = bag bottom centre, length X, width Z)",
        "variants": kinds, "count": len(rows), "bags": rows,
        "hidden": [i for i, b in enumerate(bags) if getattr(b, "hidden", False)]}}


# ------------------------------------------------------------------ courses
def course_type(k): return "H" if k % 2 == 0 else "S"
def course_offset(k): return (k // 2) % 2 == 0

def batter(y, zf0, zb0, fb=0.25, bb=0.10):
    return zf0 - fb * y, -zb0 + bb * y

def row_fill(a, b, pitch):
    """Evenly fill [a, b] (bag length adjusted): [(centre, length)]."""
    n = max(1, int(round((b - a) / pitch))); Lb = (b - a) / n
    return [(a + Lb * (i + 0.5), Lb) for i in range(n)]

def row_grid(a, b, pitch, phase, left="sock", right="sock"):
    """Bags on the running-bond grid (centres = phase + i*pitch). A 'sock' end follows the tiling rule (centres in
    [a, b): half a bag overhangs the left socket, the right socket keeps the gap for the next segment); a 'clip' end
    is cut at the bound, a sliver under 45% of a bag is merged into its neighbour."""
    lo = a if left == "sock" else a - pitch
    i0 = int(math.ceil((lo - phase) / pitch - 1e-9)); iv = []
    while phase + i0 * pitch < (b if right == "sock" else b + pitch) - 1e-9:
        c = phase + i0 * pitch; s, e = c - pitch / 2, c + pitch / 2
        if left == "clip": s = max(s, a)
        if right == "clip": e = min(e, b)
        if e - s > 1e-3: iv.append([s, e])
        i0 += 1
    if right == "clip" and len(iv) > 1 and iv[-1][1] - iv[-1][0] < 0.45 * pitch: iv[-2][1] = iv[-1][1]; iv.pop()
    if left == "clip" and len(iv) > 1 and iv[0][1] - iv[0][0] < 0.45 * pitch: iv[1][0] = iv[0][0]; iv.pop(0)
    return [((s + e) / 2, e - s) for s, e in iv]

def straight_courses(x0, x1, ncourse, zf0, zb0, rng, fb=0.25, bb=0.10, anchor=None, rows=None, slump=0.25, only_k=None):
    """Bags of a straight battered wall along X (front +Z). anchor = End_L x of the tiling grid (None = evenly filled).
    rows(k, r, nr, xa, xb) -> [(a, b, left_mode, right_mode)] overrides a row's extent (slots, corners)."""
    bags = []
    for k in range(ncourse):
        if only_k is not None and k != only_k: continue
        y = k * COURSE
        zf, zb = batter(y + 0.5 * COURSE, zf0, zb0, fb, bb)
        Dk = zf - zb; typ = course_type(k)
        if typ == "H": nr = max(1, int(round(Dk / 0.47))); pitch = P_HDR
        else: nr = max(1, int(round(Dk / 0.30))); pitch = P_STR
        rw = Dk / nr
        ph = (anchor if anchor is not None else 0.0) + (pitch / 2 if not course_offset(k) else 0.0)
        for r in range(nr):
            zc = zf - rw * (r + 0.5)
            ivs = rows(k, r, nr, x0, x1) if rows is not None else [(x0, x1, "sock", "sock")]
            for (ia, ib, lm, rm) in ivs:
                cs = row_fill(ia, ib, pitch) if anchor is None else row_grid(ia, ib, pitch, ph, lm, rm)
                for (xc, ln) in cs:
                    bags.append(_wall_bag(typ, xc, ln, zc, rw, y, r, nr, rng, k, slump))
    return bags

def _wall_bag(typ, xc, ln, zc, rw, y, r, nr, rng, k, slump=0.25):
    kind = "Slumped" if rng.random() < (slump + (0.25 if k == 0 else 0.0)) else "Laid"
    sh = SHAPES[kind]
    jy = rng.uniform(-3, 3); jp = rng.uniform(-1.8, 1.8); jr = rng.uniform(-1.8, 1.8)
    ov = 0.012 if k == 0 else 0.042     # tamped: each bag sinks into the valleys of the course below (bottom course into grade)
    sy = rng.uniform(0.97, 1.03) * (COURSE + 0.006 + ov) / sh["H"]
    if typ == "H":   # across the wall, neck folded under toward the core (front rows -> back, back rows -> front)
        front = (r < nr / 2) if nr > 1 else (rng.random() < 0.5)
        yaw = (90.0 if front else -90.0) + jy
        sx = rw / sh["L"] * rng.uniform(1.0, 1.05); sz = ln / sh["W"] * rng.uniform(1.02, 1.08)
    else:            # along the wall, fold side out, seam toward the core
        if r == 0: yaw = 0.0
        elif r == nr - 1: yaw = 180.0
        else: yaw = 0.0 if rng.random() < 0.5 else 180.0
        yaw += jy
        sx = ln / sh["L"] * rng.uniform(1.0, 1.04); sz = rw / sh["W"] * rng.uniform(1.02, 1.08)
    pos = (xc + rng.uniform(-0.008, 0.008), y - ov + rng.uniform(-0.004, 0.003), zc + rng.uniform(-0.007, 0.007))
    return Bag(kind, pos, yaw, jp, jr, (sx, sy, sz), tint=float(rng.uniform(0.86, 1.0)))


# =================================================================== torn bag, empty bag, sand
SPLIT = (0.20, 0.80)       # torn: split along the top centre between these length stations

def _sand_uv(x, z, cell=0.30):
    """Mirror-tiled planar UV into the sand region (seamless as long as vertices sit on the 0.15 m grid lines)."""
    def tri(a): f = np.mod(a / cell, 2.0); return np.where(f > 1, 2 - f, f)
    return _px(SAND[0] + 3 + tri(np.asarray(x) + 7.5) * (SAND[2] - 6), SAND[1] + 3 + tri(np.asarray(z) + 7.5) * (SAND[3] - 6))

def heap(cx, cz, rx, rz, h, nr=3, ns=10, rot=0.0, sink=0.006, seed=0, lean=(0.0, 0.0), wob=0.18):
    """Sand heap on the ground: elliptical, rounded top, lumpy, edges sunk just below y = 0."""
    rng = _rng(seed); wob_a = wob
    ang = np.linspace(0, 2 * np.pi, ns, endpoint=False) + rng.uniform(-0.15, 0.15, ns)
    rad = np.r_[0.0, (np.arange(1, nr + 1) / nr) ** 0.85]
    P, UV = [], []
    for i, r in enumerate(rad):
        for j, a in enumerate(ang if i else [0.0]):
            wob = 1 + (wob_a * vnoise(math.cos(a) * 2 + seed, math.sin(a) * 2, seed) + (0.22 * (_hash(j, seed, 3) - 0.5) if i == nr else 0) if i else 0)
            lx, lz = r * math.cos(a) * rx * wob, r * math.sin(a) * rz * wob
            yy = h * (1 - r ** 2) ** 1.3 * (1 + 0.15 * vnoise(lx * 9 + seed, lz * 9, seed + 1)) - (sink if i == nr else 0) + lean[0] * lx + lean[1] * lz
            c, s = math.cos(rot), math.sin(rot)
            P.append((cx + c * lx + s * lz, max(yy, -sink) if i < nr else -sink, cz - s * lx + c * lz))
    P = np.array(P); I = []
    for j in range(ns): I.append((0, 1 + j, 1 + (j + 1) % ns))
    for i in range(1, nr):
        o0, o1 = 1 + (i - 1) * ns, 1 + i * ns
        for j in range(ns):
            j2 = (j + 1) % ns; I += [(o0 + j, o1 + j, o1 + j2), (o0 + j, o1 + j2, o0 + j2)]
    ext = 2.2 * max(rx, rz)
    luv = _px(SAND[0] + SAND[2] / 2 + (P[:, 0] - cx) / ext * (SAND[2] - 8), SAND[1] + SAND[3] / 2 + (P[:, 2] - cz) / ext * (SAND[3] - 8))
    m = Mesh(P, np.zeros_like(P), luv, I, MAT)
    m = _orient_up(m); m.N = np.zeros_like(m.P); weld_normals(m, 1e-6)
    return m

def mound(x0, x1, z0, z1, hfn, y0=0.0, step=0.15, sink=0.008):
    """Sand on a 0.15 m grid (mirror-tiled UVs, seamless): heights hfn(X, Z) above y0, the rim sunk below it."""
    xs = np.unique(np.r_[x0, np.arange(math.ceil(x0 / step) * step, x1, step), x1])
    zs = np.unique(np.r_[z0, np.arange(math.ceil(z0 / step) * step, z1, step), z1])
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Y = hfn(X, Z); Y[0, :] = Y[-1, :] = -sink; Y[:, 0] = Y[:, -1] = -sink
    Y = np.maximum(Y, -sink) + y0
    m = _grid_mesh(np.stack([X, Y, Z], -1), _sand_uv(X.ravel(), Z.ravel()).reshape(len(xs), len(zs), 2), (len(xs), len(zs)))
    m = _orient_up(m); m.N = np.zeros_like(m.P); weld_normals(m, 1e-6)
    return m

def _orient_up(m):
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flip = fn[:, 1] < 0; m.I[flip] = m.I[flip][:, ::-1]; return m

def torn_mesh(res="hi", spill=True):
    """Laid bag split open along the top, deflated, sand inside and running out over the fold side into a heap."""
    sh = dict(SHAPES["Laid"]); sh["H"] = 0.118; sh["tamp"] = 0.012; sh["seed"] = 51; sh["lump"] = 0.008
    nt, nb, nl = RES[res]
    ts = _stations(nl, sh)
    if res in ("hi", "mid"):   # denser stations along the tear so its edge can be ragged, not a polygon
        dense = np.linspace(SPLIT[0] + 0.01, SPLIT[1] - 0.01, 14 if res == "hi" else 8)
        ts = np.unique(np.r_[ts[(ts < SPLIT[0]) | (ts > SPLIT[1])], dense])
    xs, ys, zs, _, _ = _section(ts, np.full(len(ts), np.pi / 2), sh, True)
    al = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]; v = al / al[-1]
    vend = NECK_Y + 40
    split = sstep(SPLIT[0], SPLIT[0] + 0.12, ts) * sstep(SPLIT[1], SPLIT[1] - 0.12, ts)
    # ragged: each lip tears back by its own irregular amount (two noise scales and a per-station kick)
    rag = {h: 0.35 + 1.2 * np.clip(0.55 * vnoise(ts * 9.0 + k * 7.3, k * 3.1, 77) + 0.30 * vnoise(ts * 31.0, k * 5.7, 78)
                                    + 0.30 * _hash(np.arange(len(ts)), 79 + k, 3), 0, 1) for k, h in enumerate(("seam", "fold"))}
    # a few flaps per side, each a different size, between them only a narrow turned rim
    flap = {h: 0.15 + 0.85 * np.clip(np.sin(ts * np.pi * (5.0 + 2 * k) + 1.7 * k + 0.4), 0, 1) ** 1.5 * (0.6 + 0.4 * rag[h])
            for k, h in enumerate(("seam", "fold"))}
    gap = 0.085 * split ** 0.8
    parts = []; lips = []
    h2 = max(2, nt // 2)
    for half, th in (("seam", np.linspace(0, np.pi / 2, h2 + 1)), ("fold", np.linspace(np.pi / 2, np.pi, h2 + 1)), ("bot", np.linspace(2 * np.pi, np.pi, nb + 1))):
        top = half != "bot"
        T_, TH = np.meshgrid(ts, th, indexing="ij")
        x, y, z, yc, env = _section(T_, TH, sh, top)
        x, y, z = _lumps(x, y, z, yc, env, sh, top)
        if top:   # deflate toward the split, open the lips
            w = np.abs(np.cos(TH)) ** 0.7
            sag = 0.028 * split[:, None] * (1 - w)
            y = y - sag
            edge = 0 if half == "fold" else -1
            dz = gap[:, None] / 2 * rag[half][:, None] * (1 - w) ** 1.2
            z = z + (dz if half == "fold" else -dz)
            y[:, edge] += 0.004 * split * rag[half]          # torn edges lift and curl out
        else:
            y = np.maximum(y, 0.0)
        if top:
            uf = _u_of(np.linspace(0, np.pi, 2 * h2 + 1), sh, True); uu = uf[:h2 + 1] if half == "seam" else uf[h2:]
        else: uu = _u_of(th, sh, False)
        U, V = np.meshgrid(uu, v, indexing="xy")
        m = _grid_mesh(np.stack([x, y, z], -1), _px(2 + U * (BODY_W - 4), 2 + V * (vend - 2)), (len(ts), len(th)))
        parts.append(_orient_out(m, _axis_centre(sh["H"] * 0.42)))
        if top:   # lip band: the torn edge turned inward (inner cloth, sand-caked)
            ec = 0 if half == "fold" else -1
            sel = split > 0.02
            e = np.stack([x[:, ec], y[:, ec], z[:, ec]], -1)
            sg = 1 if half == "fold" else -1
            fl = split * flap[half]
            # flap: the torn edge lifts, then curls outward and down over the bag, showing the inside; a frayed tip
            jag = 0.007 * (_hash(np.arange(len(ts)), 83 + sg, 5) - 0.5) * split
            mid = e + np.c_[jag * 0.5, 0.026 * fl + 0.003 * split, sg * 0.016 * fl]
            tip = e + np.c_[jag, 0.020 * fl + 0.002 * split, sg * (0.052 * fl + 0.004 * split)]
            lp = np.stack([e, mid, tip], 1)
            along = np.c_[v, v, v] * 360
            luv = _px(SPARE[0] + 12 + along, np.stack([np.full(len(e), SPARE[1] + 10.0), np.full(len(e), SPARE[1] + 50.0), np.full(len(e), SPARE[1] + 88.0)], 1))
            lm = _grid_mesh(lp, luv, (len(e), 3))
            q = np.tile(np.repeat(sel[:-1] | sel[1:], 2), 2)
            lm.I = lm.I[q]
            lips.append(lm)
    for lm in lips:
        lm = _orient_out(lm, lambda q: np.c_[q[:, 0], q[:, 1] - 0.2, q[:, 2] * 0.0])
        parts.append(lm)
    body = merge(parts); body.N = np.zeros_like(body.P); weld_normals(body, eps=1e-4)
    out = [body]
    # sand surface inside the split (a low mound under the lips)
    x0, x1 = -sh["L"] / 2 + sh["L"] * SPLIT[0], -sh["L"] / 2 + sh["L"] * SPLIT[1]
    nxs = 5 if res in ("hi", "wall0", "ring0") else 3
    gx = np.linspace(x0 - 0.012, x1 + 0.012, nxs); gz = np.linspace(-0.072, 0.072, 3)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    tt = (X - x0) / (x1 - x0); Z = Z * (0.75 + 0.25 * np.sin(np.pi * tt))
    Y = 0.060 + 0.008 * np.sin(np.pi * tt) - 0.9 * Z ** 2 + 0.004 * vnoise(X * 30, Z * 30, 3)
    sm = _grid_mesh(np.stack([X, Y, Z], -1), _px(SAND[0] + 128 + X / 0.30 * 248, SAND[1] + 128 + Z / 0.30 * 248), (nxs, 3))
    sm = _orient_up(sm); sm.N = np.zeros_like(sm.P); weld_normals(sm, 1e-6); out.append(sm)
    # the inside of the bottom cloth under the opening (nothing to see through past the sand)
    fq = np.array([(x0 - 0.03, 0.035, -0.11), (x1 + 0.03, 0.035, -0.11), (x1 + 0.03, 0.035, 0.11), (x0 - 0.03, 0.035, 0.11)])
    fm = Mesh(fq, np.tile((0.0, 1.0, 0.0), (4, 1)), _px(SPARE[0] + np.array([20, 360, 360, 20.0]), SPARE[1] + np.array([10, 10, 40, 40.0])), [(0, 1, 2), (0, 2, 3)], MAT)
    out.append(_orient_up(fm))
    if spill and res in ("hi", "mid"):
        out.append(heap(0.0, 0.195, 0.17, 0.10, 0.040, nr=3 if res == "hi" else 2, ns=14 if res == "hi" else 8, seed=5, lean=(0.0, -0.12), wob=0.32))
    return merge(out)

def torn_lod2():
    b = bag_box("Laid").xf(S(1, 0.85, 1))
    hp = heap(0.01, 0.215, 0.20, 0.11, 0.05, nr=1, ns=5, seed=5)
    return merge([b, hp])

def empty_mesh(res="hi"):
    """Empty bag folded in half across (fold at -X), mouth at +X with the tie cord loose on top."""
    W2 = 0.178; Lh = 0.165; th_ = 0.006
    na, nl = (6, 7) if res == "hi" else (4, 4)
    xs = np.linspace(-Lh, Lh, nl + 1); zs = np.linspace(-W2, W2, na + 1)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    wr = 0.0035 * np.sin(X * 38 + 1.3 * np.sin(Z * 11)) + 0.003 * vnoise(X * 14, Z * 14, 61) + 0.004 * sstep(0.10, 0.17, X) * np.cos(Z * 30)
    lift = 0.010 * sstep(0.12, 0.18, np.abs(Z)) * sstep(0.08, 0.165, X)
    Y = 2 * th_ + wr + lift
    U = (Z + W2) / (2 * W2); V = (X + Lh) / (2 * Lh)
    top = _grid_mesh(np.stack([X, Y, Z], -1), _px(2 + U * (BODY_W - 4), 450 + V * (BODY_H - 6 - 450)), (nl + 1, na + 1))
    top = _orient_up(top)
    parts = [top]
    # fold edge: half round from the top sheet down to the ground at -X
    k = 3 if res == "hi" else 2
    ang = np.linspace(0, np.pi, k + 1)
    r = th_ + 0.002
    Pf = []
    for a in ang:
        Pf.append(np.c_[np.full(na + 1, -Lh - r * math.sin(a)), Y[0] * (0.5 + 0.5 * math.cos(a)) + 0.0 * a, zs])
    Pf = np.array(Pf)
    fm = _grid_mesh(Pf, _px(2 + np.tile(U[0], (k + 1, 1)) * (BODY_W - 4), np.linspace(450, 420, k + 1)[:, None] * np.ones((1, na + 1))), (k + 1, na + 1))
    parts.append(_orient_out(fm, lambda q: np.c_[np.full(len(q), -Lh + 0.02), np.full(len(q), th_), q[:, 2]]))
    # side and mouth edges down to the ground
    for (P_, uvy, cen) in ((np.c_[xs, Y[:, 0], zs[0] * np.ones(nl + 1)], None, (0, 0, 0)), (np.c_[xs, Y[:, -1], zs[-1] * np.ones(nl + 1)], None, (0, 0, 0)),
                           (np.c_[np.full(na + 1, Lh), Y[-1], zs], None, (0, 0, 0))):
        lo = P_.copy(); lo[:, 1] = 0.0
        ep = np.stack([P_, lo], 1)
        euv = _px(np.stack([2 + (P_[:, 2] + W2) / (2 * W2) * (BODY_W - 4)] * 2, 1), np.stack([450 + (P_[:, 0] + Lh) / (2 * Lh) * (BODY_H - 456), 440 - (P_[:, 0] + Lh) / (2 * Lh) * 400], 1))
        em = _grid_mesh(ep, euv, (len(P_), 2))
        parts.append(_orient_out(em, lambda q: np.c_[np.zeros(len(q)), np.full(len(q), th_), np.zeros(len(q))]))
    m = merge(parts); m.N = np.zeros_like(m.P); weld_normals(m, 1e-5, keep_sharp=60)
    out = [m]
    # tie cord: sewn at the mouth, lying loose in a lazy S on top
    if res == "hi":
        p1 = np.array([(Lh - 0.01, 0.017, -0.02), (Lh - 0.05, 0.016, -0.06), (Lh - 0.09, 0.016, -0.03), (Lh - 0.12, 0.016, 0.03), (Lh - 0.15, 0.017, 0.05)])
        p2 = np.array([(Lh - 0.01, 0.017, -0.012), (Lh + 0.03, 0.009, 0.01), (Lh + 0.06, 0.004, 0.05), (Lh + 0.08, 0.0035, 0.09)])
        out += [_strand(p1, 0.0024, 3, TWINE[1] + 10, 120), _strand(p2, 0.0024, 3, TWINE[1] + 140, 100)]
    else:
        out.append(_strand(np.array([(Lh - 0.01, 0.016, -0.02), (Lh - 0.08, 0.016, -0.04), (Lh - 0.15, 0.017, 0.04)]), 0.0024, 3, TWINE[1] + 10, 120))
    return merge(out)


# =================================================================== single-bag assets
def hull_pts(pts):
    """Convex hull mesh (UCX) from a small point cloud (brute-force facets, <= ~40 points)."""
    P = np.unique(np.round(np.asarray(pts, float), 6), axis=0); n = len(P); F = []
    c = P.mean(0)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nn = np.cross(P[j] - P[i], P[k] - P[i]); L = np.linalg.norm(nn)
                if L < 1e-10: continue
                nn /= L; d = (P - P[i]) @ nn
                if (d <= 1e-7).all(): F.append((i, j, k))
                elif (d >= -1e-7).all(): F.append((i, k, j))
    out = {}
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

def bag_hull_pts(kind, M=None, squash=1.0):
    sh = SHAPES["Laid" if kind == "Torn" else kind]; L, W, H = sh["L"], sh["W"], sh["H"] * squash
    if sh["neck"] == "tied": L = L + 0.04
    hw = W / 2; xo = 0.02 if sh["neck"] == "tied" else 0.0
    pts = []
    for (fx, fz, y) in ((0.42, 0.80, 0.0), (0.50, 1.0, 0.45 * H), (0.36, 0.66, H)):
        for sx in (-1, 1):
            for sz in (-1, 1): pts.append((sx * fx * L + xo, y, sz * fz * hw))
    pts = np.array(pts)
    if M is not None: pts = (np.c_[pts, np.ones(len(pts))] @ M.T)[:, :3]
    return pts

def b_filled(kind):
    def build(q):
        res = {"Tied": ("thi", "tmid", "box"), "Laid": ("hi", "mid", "box"), "Slumped": ("hi", "mid", "box")}[kind][q]
        ms = [bag_box(kind)] if res == "box" else [bag_mesh(kind, res)]
        if kind == "Tied" and res != "box":
            tw = twine_mesh(SHAPES["Tied"], res)
            if tw is not None: ms.append(tw)
        return ms, [hull_pts(bag_hull_pts(kind))]
    return build

def b_torn(q):
    ms = [torn_mesh(("hi", "mid")[q])] if q < 2 else [torn_lod2()]
    hulls = [hull_pts(bag_hull_pts("Laid", squash=0.9))]
    return ms, hulls

def b_empty(q):
    ms = [empty_mesh("hi" if q == 0 else "lo")] if q < 2 else [_empty_box()]
    return ms, [hull_pts([(x, y, z) for x in (-0.17, 0.165) for y in (0.0, 0.022) for z in (-0.178, 0.178)])]

def _empty_box():
    """12 triangles: a flat folded bag with bevelled edges (centre slightly domed)."""
    x0, x1, z0, z1 = -0.17, 0.165, -0.178, 0.178
    o = [(x0, 0.001, z0), (x1, 0.001, z0), (x1, 0.001, z1), (x0, 0.001, z1)]
    i_ = [(x0 + 0.02, 0.019, z0 + 0.02), (x1 - 0.02, 0.019, z0 + 0.02), (x1 - 0.02, 0.019, z1 - 0.02), (x0 + 0.02, 0.019, z1 - 0.02)]
    P = np.array(o + i_ + [((x0 + x1) / 2, 0.023, 0.0)])
    I = [(8, 4 + k, 4 + (k + 1) % 4) for k in range(4)]
    for k in range(4):
        k2 = (k + 1) % 4; I += [(k, k2, 4 + k2), (k, 4 + k2, 4 + k)]
    uv = _px(4 + (P[:, 0] - x0) / (x1 - x0) * 632, 450 + (P[:, 2] - z0) / (z1 - z0) * 560)
    m = Mesh(P, np.zeros_like(P), uv, I, MAT); m = _orient_up(m); weld_normals(m, 1e-6)
    return _orient_up(m)


# =================================================================== impostor bake (far-LOD wall texture)
def _raster(V2, Z, A, H, W):
    """Z-buffer rasteriser: V2 (n,3,2) pixel coords (x=col, y=row), Z (n,3) larger = nearer, A (n,3,k) attributes."""
    zb = np.full((H, W), -1e9); out = np.zeros((H, W, A.shape[2]))
    for t in range(len(V2)):
        p = V2[t]
        x0 = max(int(math.floor(p[:, 0].min())), 0); x1 = min(int(math.ceil(p[:, 0].max())), W - 1)
        y0 = max(int(math.floor(p[:, 1].min())), 0); y1 = min(int(math.ceil(p[:, 1].max())), H - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12: continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not ins.any(): continue
        z = w0 * Z[t, 0] + w1 * Z[t, 1] + w2 * Z[t, 2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        upd = ins & (z > sub)
        if not upd.any(): continue
        sub[upd] = z[upd]
        o = out[y0:y1 + 1, x0:x1 + 1]
        o[upd] = (w0[..., None] * A[t, 0] + w1[..., None] * A[t, 1] + w2[..., None] * A[t, 2])[upd]
    return zb, out

def _patch_bags():
    rng = _rng(4242)
    return straight_courses(-1.5, 2.5, 4, 0.46, 0.46, rng, fb=0.0, bb=0.0, anchor=0.0)

def _sample(img, uv):
    """Bilinear sample of an (H,W,3) atlas image at glTF UVs."""
    H, W = img.shape[:2]
    x = np.clip(uv[..., 0] * W - 0.5, 0, W - 1.001); y = np.clip(uv[..., 1] * H - 0.5, 0, H - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)

def _bake_impostor(BC, conds):
    """Front (x = up, y = along) and top (x = along, y = across) wall-pattern patches, rendered from the real bags."""
    res = {}
    bags = _patch_bags()
    tops = [b for b in straight_courses(-1.5, 2.5, 1, 0.25, 0.25, _rng(77), fb=0.0, bb=0.0, anchor=0.0)]
    for which, reg, bl in (("front", IMP_F, bags), ("top", IMP_T, tops)):
        W, H = reg[2] * SS, reg[3] * SS
        tris_P, tris_N, tris_UV, tris_T = [], [], [], []
        for b in bl:
            m = _geo(b.kind, "wall0").xf(b.M())
            tris_P.append(m.P[m.I]); tris_N.append(m.N[m.I]); tris_UV.append(m.UV[m.I]); tris_T.append(np.full((len(m.I), 3, 1), b.tint))
        P = np.concatenate(tris_P); Nn = np.concatenate(tris_N); UV = np.concatenate(tris_UV); TT = np.concatenate(tris_T)
        if which == "front":   # col = up (y / 0.5), row = along (x / 1.0); look down -Z
            V2 = np.stack([P[..., 1] / IMP_H * W, P[..., 0] / IMP_LEN * H], -1); Zd = P[..., 2]
            fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2]
        else:                  # col = along (x / 1.0), row = across (z: +0.25 front -> -0.25 back); look down -Y
            V2 = np.stack([P[..., 0] / IMP_LEN * W, (0.25 - P[..., 2]) / 0.5 * H], -1); Zd = P[..., 1]
            fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 1]
        keep = fn > 0
        A = np.concatenate([Nn, UV, TT], -1)[keep]
        V2, Zd = V2[keep], Zd[keep]
        # wrap copies so the patch repeats seamlessly along its length
        if which == "front": shifts = [np.array([0, -H]), np.array([0, 0]), np.array([0, H])]
        else: shifts = [np.array([-W, 0]), np.array([0, 0]), np.array([W, 0])]
        V2a = np.concatenate([V2 + s for s in shifts]); Za = np.concatenate([Zd] * 3); Aa = np.concatenate([A] * 3)
        zb, out = _raster(V2a, Za, Aa, H, W)
        cov = zb > -1e8
        n = out[..., 0:3]; n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
        n[~cov] = (0, 0, 1) if which == "front" else (0, 1, 0)
        if which == "front": nts = np.stack([n[..., 1], -n[..., 0], n[..., 2]], -1)
        else: nts = np.stack([n[..., 0], n[..., 2], n[..., 1]], -1)
        nts[..., 2] = np.maximum(nts[..., 2], 0.05); nts /= np.linalg.norm(nts, axis=2, keepdims=True)
        zf = np.where(cov, zb, zb[cov].min() - 0.03)
        k = 14 * SS // 2
        pad = np.pad(zf, k, mode="wrap"); cs = pad.cumsum(0).cumsum(1)
        loc = (cs[2 * k:, 2 * k:] - cs[:-2 * k, 2 * k:] - cs[2 * k:, :-2 * k] + cs[:-2 * k, :-2 * k]) / (2 * k) ** 2
        loc = loc[:H, :W]
        ao = np.clip(1 - 6.0 * np.clip(loc - zf, 0, None), 0.45, 1) * np.where(cov, 1.0, 0.5)
        uv = out[..., 3:5]; tint = out[..., 5]
        bcs = {}
        for c in conds:
            col = _sample(BC[c], uv) * (tint[..., None] * 0.97)
            col = np.where(cov[..., None], col, PAL[c]["gap"] * 0.9)
            bcs[c] = col * (0.78 + 0.22 * ao[..., None])
        orm = np.dstack([ao, np.full((H, W), 0.93), np.zeros((H, W))])
        res[reg] = (nts, orm, bcs)
    return res


# =================================================================== walls, ring, corner, slot, damaged, pile
ZF0, ZB0 = 0.46, 0.46          # chest-high wall base: front / back half-depth at grade
FB, BB = 0.25, 0.10            # batter: front 1:4, back 1:10
N_CHEST, N_LOW, N_RING = 9, 5, 7
LOW_ZF, LOW_ZB = 0.33, 0.33
RING_RI, RING_D0 = 1.25, 0.92  # gun pit: inner radius (vertical inner face), base depth
GAP_W = 0.80                   # entrance width
SLOT_W = (0.16, 0.22, 0.28)    # loophole width front / middle / back row
SLOT_K = 7                     # loophole course (sill at 7 x 0.125 = 0.875 m)

_LAY = {}
def layout(aid):
    if aid not in _LAY: _LAY[aid] = _LAYOUTS[aid]()
    return _LAY[aid]

def _lay_wall(L, nc=N_CHEST, zf0=ZF0, zb0=ZB0, seed=1):
    return straight_courses(-L / 2, L / 2, nc, zf0, zb0, _rng(seed), FB, BB, anchor=-L / 2)

def _lay_slot():
    def rows(k, r, nr, xa, xb):
        if k != SLOT_K: return [(xa, xb, "sock", "sock")]
        w = SLOT_W[0] if r == 0 else (SLOT_W[2] if r == nr - 1 else SLOT_W[1])
        return [(xa, -w / 2, "sock", "clip"), (w / 2, xb, "clip", "sock")]
    return straight_courses(-1.0, 1.0, N_CHEST, ZF0, ZB0, _rng(7), FB, BB, anchor=-1.0, rows=rows)

def _lay_corner():
    """Two 1 m legs bonded at a 90 deg outside corner: leg A along X (socket End_L at x = -1, front +Z), leg B along
    Z (socket End_R at z = -1, front +X). Even courses leg A runs through the corner, odd courses leg B."""
    rng = _rng(13); bags = []
    for k in range(N_CHEST):
        zf, zb = batter(k * COURSE + 0.5 * COURSE, ZF0, ZB0, FB, BB)
        a_owns = k % 2 == 0
        endA = zf if a_owns else zb
        endB = zf if not a_owns else zb                        # in world z; leg B local x' = -z
        bags += straight_courses(-1.0, endA, N_CHEST, ZF0, ZB0, rng, FB, BB, anchor=-1.0, only_k=k,
                                 rows=lambda k_, r, nr, xa, xb: [(xa, xb, "sock", "clip")])
        sub = straight_courses(-endB, 1.0, N_CHEST, ZF0, ZB0, rng, FB, BB, anchor=-1.0, only_k=k,
                               rows=lambda k_, r, nr, xa, xb: [(xa, xb, "clip", "sock")])
        for b in sub:   # leg B frame: Ry(+90): local +X -> world -Z, local +Z (front) -> world +X
            x_, y_, z_ = b.pos
            bags.append(Bag(b.kind, (z_, y_, -x_), b.yaw + 90.0, b.pitch, b.roll, b.scale, b.tint))
    return bags

def _lay_ring():
    rng = _rng(31); bags = []
    for k in range(N_RING):
        y = k * COURSE
        D_ = RING_D0 - FB * (y + 0.5 * COURSE)
        ro = RING_RI + D_; typ = course_type(k)
        nr = max(1, int(round(D_ / (0.47 if typ == "H" else 0.30)))); rw = D_ / nr
        for r in range(nr):
            rc = ro - rw * (r + 0.5)
            half_gap = math.asin(min(0.99, (GAP_W / 2) / rc)) + (0.5 * (0.29 if typ == "S" else 0.0)) / rc * 0
            a0, a1 = -math.pi / 2 + half_gap, 1.5 * math.pi - half_gap   # XZ angle from +X toward +Z; gap centred on -Z
            arc = (a1 - a0) * rc
            pitch = P_HDR if typ == "H" else P_STR
            if r == 0 and k < N_RING - 1: pitch *= 1.35   # outer face below the top course: fewer, longer sacks (lighter mesh)
            n = max(1, int(round(arc / pitch)) - (1 if (k // 2) % 2 else 0))
            ln = arc / n
            for i in range(n):
                a = a0 + (i + 0.5) * ln / rc
                b = _wall_bag(typ, 0.0, ln, 0.0, rw, y, r, nr, rng, k)
                yaw_t = 90.0 - math.degrees(a)          # local +Z (front) -> outward, local +X -> along the ring
                bags.append(Bag(b.kind, (rc * math.cos(a), b.pos[1], rc * math.sin(a)), b.yaw + yaw_t, b.pitch, b.roll, b.scale, b.tint))
    return bags

def _lay_pile():
    """10 bags tipped into a loose pile: dropped one by one onto a height field of the bags below."""
    rng = _rng(57); bags = []
    G = 0.02; n = 90; hf = np.zeros((n, n)); org = -0.9
    spots = [(-0.28, -0.20, 15), (0.26, -0.24, -20), (-0.30, 0.18, 170), (0.24, 0.20, 200), (0.0, -0.02, 92),
             (-0.10, -0.34, 5), (0.05, 0.36, 175), (-0.12, 0.0, 30), (0.16, 0.02, -35), (0.02, -0.06, 80)]
    kinds = ["Tied", "Tied", "Laid", "Tied", "Tied", "Slumped", "Tied", "Tied", "Laid", "Tied"]
    for (x, z, yaw), kind in zip(spots, kinds):
        yaw += rng.uniform(-8, 8); sh = SHAPES[kind]
        sc = np.array([rng.uniform(0.97, 1.03), rng.uniform(0.95, 1.05), rng.uniform(0.97, 1.04)])
        c, s = math.cos(D(yaw)), math.sin(D(yaw))
        L, W = sh["L"] * sc[0] * 0.9, sh["W"] * sc[2] * 0.8
        sup = {}
        for lx in (-L / 2, 0.0, L / 2):
            for lz in (-W / 2, W / 2):
                wx, wz = x + c * lx + s * lz, z - s * lx + c * lz
                i, j = int((wx - org) / G), int((wz - org) / G)
                sup[(lx, lz)] = hf[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].max()
        hl = max(sup[(-L / 2, -W / 2)], sup[(-L / 2, W / 2)]); hr = max(sup[(L / 2, -W / 2)], sup[(L / 2, W / 2)])
        hb = max(sup[(-L / 2, -W / 2)], sup[(0.0, -W / 2)], sup[(L / 2, -W / 2)]); hfz = max(sup[(-L / 2, W / 2)], sup[(0.0, W / 2)], sup[(L / 2, W / 2)])
        pitch = math.degrees(math.atan2(hr - hl, L)) * 0.8; roll = -math.degrees(math.atan2(hfz - hb, W)) * 0.8
        pitch = float(np.clip(pitch, -22, 22)); roll = float(np.clip(roll, -18, 18))
        sv = np.array(list(sup.values()))
        ymid = max(0.0, 0.5 * (sv.max() + sv.mean()) - 0.03) if sv.max() > 0 else 0.0
        if sv.max() <= 0: pitch = roll = 0.0
        b = Bag(kind, (x, ymid, z), yaw, pitch, roll, sc, float(rng.uniform(0.88, 1.0)))
        bags.append(b)
        # stamp its top onto the height field
        m = _geo(kind, "lo").xf(b.M())
        for p in m.P:
            i, j = int((p[0] - org) / G), int((p[2] - org) / G)
            if 0 <= i < n and 0 <= j < n: hf[i, j] = max(hf[i, j], p[1])
        hf = np.maximum(hf, _blur_max(hf))
    return bags

def _blur_max(h):
    out = h.copy()
    for ax in (0, 1):
        for s in (1, -1): out = np.maximum(out, np.roll(h, s, ax) - 0.01)
    return out

def _lay_damaged():
    """Wall_2m after a blast at the front, upper middle: crater, displaced / torn bags, bags thrown out."""
    bags = [Bag(b.kind, b.pos.copy(), b.yaw, b.pitch, b.roll, b.scale.copy(), b.tint) for b in _lay_wall(2.0)]
    rng = _rng(99)
    c = np.array([0.12, 1.12, 0.05]); R = np.array([0.62, 0.58, 1.6])
    out, removed = [], []
    for b in bags:
        d = np.linalg.norm((b.pos + (0, 0.06, 0) - c) / R)
        if d < 1.0: removed.append(b); continue
        if d < 1.45:   # rim: pushed out, slumped into the crater, some torn
            f = (1.45 - d) / 0.45
            away = (b.pos - c) * (1, 0, 0); away /= np.linalg.norm(away) + 1e-9
            b.pos = b.pos + away * 0.05 * f + np.array([0, -0.025 * f, rng.uniform(-0.03, 0.05) * f])
            b.pitch += float(np.sign(b.pos[0] - c[0]) * -rng.uniform(6, 18) * f) if abs(b.yaw) < 30 or abs(abs(b.yaw) - 180) < 30 else 0.0
            b.roll += float(rng.uniform(-10, 10) * f); b.yaw += float(rng.uniform(-14, 14) * f)
            b.scale = b.scale * np.array([1.0, 1 - 0.12 * f, 1.04])
            if rng.random() < 0.55 * f + 0.1: b.kind = "Torn"
        out.append(b)
    # thrown bags on the ground in front and behind, one on the crater floor
    for (x, z, yaw, kind, pitch, roll) in ((0.55, 0.92, 32, "Laid", 2, -2), (-0.35, 1.12, -18, "Torn", 0, 1), (0.20, -0.90, 75, "Slumped", -2, 2),
                                           (-0.62, 0.76, 105, "Laid", 3, 1)):
        out.append(Bag(kind, (x, 0.004, z), yaw, pitch, roll, (1.0, 0.95, 1.05), float(rng.uniform(0.86, 0.98))))
    return out

_LAYOUTS = {"Sandbag_Wall_1m": lambda: _lay_wall(1.0, seed=2), "Sandbag_Wall_2m": lambda: _lay_wall(2.0),
            "Sandbag_Wall_Low": lambda: _lay_wall(2.0, N_LOW, LOW_ZF, LOW_ZB, seed=3), "Sandbag_Wall_Corner": _lay_corner,
            "Sandbag_Wall_FiringSlot": _lay_slot, "Sandbag_GunPit_Ring": _lay_ring, "Sandbag_Pile": _lay_pile,
            "Sandbag_Wall_Damaged": _lay_damaged}


# =================================================================== far LODs: battered prisms carrying the impostor texture
def _imp_uv_front(a, y):
    """a = along-face coordinate (m, from the patch anchor), y = height -> atlas UV of the front impostor."""
    return np.atleast_2d(_px(IMP_F[0] + 2 + (np.asarray(y) / IMP_H) * (IMP_F[2] - 4), IMP_F[1] + 2 + (np.asarray(a) / IMP_LEN) * (IMP_F[3] - 4)))

def _imp_uv_top(a, f):
    """a = along (m from anchor, within one patch), f = 0 front edge .. 1 back edge."""
    return np.atleast_2d(_px(IMP_T[0] + 2 + (np.asarray(a) / IMP_LEN) * (IMP_T[2] - 4), IMP_T[1] + 2 + np.asarray(f) * (IMP_T[3] - 4)))

def _splits(a, b, step, anchor):
    k0 = math.floor((a - anchor) / step + 1e-9) + 1; out = [a]
    while anchor + k0 * step < b - 1e-6: out.append(anchor + k0 * step); k0 += 1
    out.append(b); return out

class _FB:
    """Face builder: quads with explicit UVs and a fixed normal per quad (flat shading of the impostor plane)."""
    def __init__(self): self.P, self.N, self.UV, self.I = [], [], [], []
    def quad(self, p, uv, n=None):
        p = np.asarray(p, float); b = len(self.P)
        if n is None:
            n = np.cross(p[1] - p[0], p[3] - p[0]); n = n / (np.linalg.norm(n) + 1e-12)
        self.P += list(p); self.UV += list(uv); self.N += [n] * 4
        self.I += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    def strip(self, rows, uvs, n):
        """rows: list of 2-point rows (bottom..top) along a quad strip, all with normal n."""
        for i in range(len(rows) - 1):
            self.quad([rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]], [uvs[i][0], uvs[i][1], uvs[i + 1][1], uvs[i + 1][0]], n)
    def mesh(self):
        m = Mesh(np.array(self.P), np.array(self.N), np.array(self.UV), np.array(self.I), MAT)
        return fix_winding(m)

def far_straight(courses, zf0, zb0, anchor, ridged, M=None, fb=FB, bb=BB, bulge=0.022, skip_ends=()):
    """courses: [(y0, y1, [(xa, xb), ...])] slabs of a straight battered wall along X (front +Z).
    Faces: front / back (impostor front patch), exposed tops and undersides, ends. Ridged: bulge at mid course."""
    fbd = _FB()
    def zf(y): return zf0 - fb * y
    def zb(y): return -zb0 + bb * y
    nf = np.array([0, 1, 4.0]) / math.hypot(1, 4); nb = np.array([0, 1, -10.0]) / math.hypot(1, 10)
    ext_of = [set(e) for (_, _, e) in courses]
    for ci, (y0, y1, exts) in enumerate(courses):
        ys = [y0, (y0 + y1) / 2, y1] if ridged else _splits(y0, y1, IMP_H, 0.0)
        for (xa, xb) in exts:
            xs = _splits(xa, xb, IMP_LEN, anchor)
            for side in ("f", "b"):
                for i in range(len(xs) - 1):
                    xl, xr = xs[i], xs[i + 1]
                    al = (xl - anchor) % IMP_LEN; ar = al + (xr - xl)
                    if ar > IMP_LEN + 1e-6: ar = IMP_LEN
                    for j in range(len(ys) - 1):
                        ya, yb_ = ys[j], ys[j + 1]
                        def zz(y, mid):
                            bul = bulge if (ridged and mid) else 0.0
                            return zf(y) + bul if side == "f" else zb(y) - bul
                        ma, mb = (ridged and j == 1), (ridged and j == 0)
                        pa = [(xl, ya, zz(ya, ma)), (xr, ya, zz(ya, ma)), (xr, yb_, zz(yb_, mb)), (xl, yb_, zz(yb_, mb))]
                        yl = ya - IMP_H * math.floor(ya / IMP_H + 1e-9); yh = yl + (yb_ - ya)
                        if side == "f":
                            uv = [_imp_uv_front(al, yl)[0], _imp_uv_front(ar, yl)[0], _imp_uv_front(ar, yh)[0], _imp_uv_front(al, yh)[0]]
                            fbd.quad(pa, uv, nf)
                        else:   # seen from behind: along runs -X
                            a2l = (anchor + IMP_LEN * 8 - xr) % IMP_LEN; a2r = a2l + (xr - xl)
                            uv = [_imp_uv_front(a2r, yl)[0], _imp_uv_front(a2l, yl)[0], _imp_uv_front(a2l, yh)[0], _imp_uv_front(a2r, yh)[0]]
                            fbd.quad(pa[::-1][1:] + pa[::-1][:1] if False else [pa[1], pa[0], pa[3], pa[2]], [uv[1], uv[0], uv[3], uv[2]], nb)
            # top (exposed where the course above does not cover) / underside (over an opening)
            above = courses[ci + 1][2] if ci + 1 < len(courses) else []
            below = courses[ci - 1][2] if ci > 0 else None
            for (ta, tb) in _uncovered(xa, xb, above):
                for i, (xl, xr) in enumerate(zip(_splits(ta, tb, IMP_LEN, anchor)[:-1], _splits(ta, tb, IMP_LEN, anchor)[1:])):
                    al = (xl - anchor) % IMP_LEN; ar = min(al + xr - xl, IMP_LEN)
                    zt, zbk = zf(y1), zb(y1)
                    fbd.quad([(xl, y1, zt), (xl, y1, zbk), (xr, y1, zbk), (xr, y1, zt)],
                             [_imp_uv_top(al, 0)[0], _imp_uv_top(al, 1)[0], _imp_uv_top(ar, 1)[0], _imp_uv_top(ar, 0)[0]], np.array([0, 1.0, 0]))
            if below is not None:
                for (ta, tb) in _uncovered(xa, xb, below):
                    al = (ta - anchor) % IMP_LEN; ar = min(al + tb - ta, IMP_LEN)
                    fbd.quad([(ta, y0, zf(y0)), (tb, y0, zf(y0)), (tb, y0, zb(y0)), (ta, y0, zb(y0))],
                             [_imp_uv_top(al, 0)[0], _imp_uv_top(ar, 0)[0], _imp_uv_top(ar, 1)[0], _imp_uv_top(al, 1)[0]], np.array([0, -1.0, 0]))
            # ends (cross-section of the course), facing -X at xa and +X at xb
            for xe, sg in ((xa, -1), (xb, 1)):
                if (xe, sg) in skip_ends: continue
                for j in range(len(ys) - 1):
                    ya, yb_ = ys[j], ys[j + 1]; yl = ya - IMP_H * math.floor(ya / IMP_H + 1e-9); yh = yl + yb_ - ya
                    ba = bulge if (ridged and j == 1) else 0.0; bb_ = bulge if (ridged and j == 0) else 0.0
                    q = [(xe, ya, zf(ya) + ba), (xe, ya, zb(ya) - ba), (xe, yb_, zb(yb_) - bb_), (xe, yb_, zf(yb_) + bb_)]
                    d0, d1 = q[0][2] - q[1][2], q[3][2] - q[2][2]
                    uv = [_imp_uv_front(0, yl)[0], _imp_uv_front(min(d0, 1), yl)[0], _imp_uv_front(min(d1, 1), yh)[0], _imp_uv_front(0, yh)[0]]
                    fbd.quad(q, uv, np.array([sg, 0, 0.0]))
    m = fbd.mesh()
    return m.xf(M) if M is not None else m

def _uncovered(a, b, exts):
    """Parts of [a, b] not covered by the intervals exts."""
    out = [(a, b)]
    for (c, d) in exts:
        nxt = []
        for (p, q) in out:
            if d <= p or c >= q: nxt.append((p, q)); continue
            if c > p: nxt.append((p, c))
            if d < q: nxt.append((d, q))
        out = nxt
    return [(p, q) for p, q in out if q - p > 0.01]

def courses_plain(nc, xa, xb, merge_all=True):
    if merge_all: return [(0.0, nc * COURSE + 0.006, [(xa, xb)])]
    return [(k * COURSE, (k + 1) * COURSE + (0.006 if k == nc - 1 else 0.0), [(xa, xb)]) for k in range(nc)]

def far_ring(nc, ridged, seg=None):
    """Gun-pit ring as a battered annulus (outer face 1:4, inner vertical) with the entrance gap on -Z."""
    fbd = _FB(); top = nc * COURSE + 0.006
    ys = [k * COURSE for k in range(nc)] + [top]
    def ro(y): return RING_RI + RING_D0 - FB * y
    ri = RING_RI
    def ang_rng(r):
        hg = math.asin(min(0.99, (GAP_W / 2) / r)); return -math.pi / 2 + hg, 1.5 * math.pi - hg
    nseg = seg or (40 if ridged else 24)
    for side in ("o", "i"):
        for k in range(len(ys) - 1):
            y0, y1 = ys[k], ys[k + 1]
            yv = [y0, (y0 + y1) / 2, y1] if ridged else [y0, y1]
            if not ridged and k > 0: continue
            if not ridged: yv = [0.0, IMP_H, 2 * IMP_H, top] if top > 2 * IMP_H + 0.05 else [0.0, IMP_H, top]
            for j in range(len(yv) - 1):
                ya, yb_ = yv[j], yv[j + 1]
                rr = (lambda y, mid: ro(y) + (0.022 if (ridged and mid) else 0)) if side == "o" else (lambda y, mid: ri - (0.022 if (ridged and mid) else 0))
                ra, rb = rr(ya, ridged and j == 1), rr(yb_, ridged and j == 0)
                a0, a1 = ang_rng(ri)
                if side == "o": a0, a1 = ang_rng((ra + rb) / 2 - 0.0)
                rm = (ra + rb) / 2
                # split the arc every <= 1/nseg of the circle and at 1 m arc patches
                L = (a1 - a0) * rm
                cuts = sorted(set(list(np.linspace(0, L, max(2, int(math.ceil((a1 - a0) / (2 * math.pi / nseg))) + 1))) + [i * IMP_LEN for i in range(1, int(L / IMP_LEN) + 1)]))
                yl = ya - IMP_H * math.floor(ya / IMP_H + 1e-9); yh = yl + yb_ - ya
                for c0, c1 in zip(cuts[:-1], cuts[1:]):
                    if c1 - c0 < 1e-4: continue
                    t0, t1 = a0 + c0 / rm, a0 + c1 / rm
                    al = c0 % IMP_LEN; ar = al + (c1 - c0)
                    if ar > IMP_LEN + 1e-6: ar = IMP_LEN
                    P = [(ra * math.cos(t0), ya, ra * math.sin(t0)), (ra * math.cos(t1), ya, ra * math.sin(t1)),
                         (rb * math.cos(t1), yb_, rb * math.sin(t1)), (rb * math.cos(t0), yb_, rb * math.sin(t0))]
                    tm = (t0 + t1) / 2
                    if side == "o":
                        n = np.array([4 * math.cos(tm), 1, 4 * math.sin(tm)]) / math.hypot(4, 1)
                        uv = [_imp_uv_front(ar, yl)[0], _imp_uv_front(al, yl)[0], _imp_uv_front(al, yh)[0], _imp_uv_front(ar, yh)[0]]
                    else:
                        n = np.array([-math.cos(tm), 0, -math.sin(tm)])
                        uv = [_imp_uv_front(al, yl)[0], _imp_uv_front(ar, yl)[0], _imp_uv_front(ar, yh)[0], _imp_uv_front(al, yh)[0]]
                    fbd.quad(P, uv, n)
    # top annulus and the two entrance ends
    a0, a1 = ang_rng(ri)
    n_t = nseg
    for i in range(n_t):
        t0 = a0 + (a1 - a0) * i / n_t; t1 = a0 + (a1 - a0) * (i + 1) / n_t
        r0_, r1_ = ri, ro(top)
        al = ((t0 - a0) * ri) % IMP_LEN; ar = min(al + (t1 - t0) * ri, IMP_LEN)
        fbd.quad([(r1_ * math.cos(t0), top, r1_ * math.sin(t0)), (r0_ * math.cos(t0), top, r0_ * math.sin(t0)),
                  (r0_ * math.cos(t1), top, r0_ * math.sin(t1)), (r1_ * math.cos(t1), top, r1_ * math.sin(t1))],
                 [_imp_uv_top(al, 0)[0], _imp_uv_top(al, 1)[0], _imp_uv_top(ar, 1)[0], _imp_uv_top(ar, 0)[0]], np.array([0, 1.0, 0]))
    for t, sg in ((a0, -1), (a1, 1)):
        for j in range(len(ys) - 1 if ridged else 1):
            ya, yb_ = (ys[j], ys[j + 1]) if ridged else (0.0, top)
            q = [(ri * math.cos(t), ya, ri * math.sin(t)), (ro(ya) * math.cos(t), ya, ro(ya) * math.sin(t)),
                 (ro(yb_) * math.cos(t), yb_, ro(yb_) * math.sin(t)), (ri * math.cos(t), yb_, ri * math.sin(t))]
            yl = ya - IMP_H * math.floor(ya / IMP_H + 1e-9); yh = min(yl + yb_ - ya, IMP_H)
            uv = [_imp_uv_front(0, yl)[0], _imp_uv_front(0.9, yl)[0], _imp_uv_front(0.9, yh)[0], _imp_uv_front(0, yh)[0]]
            n = np.array([-math.sin(t), 0, math.cos(t)]) * (-sg)
            fbd.quad(q, uv, n)
    return fbd.mesh()


# =================================================================== asset builders (walls, ring, pile)
def skirt(path_pts, normals, d=(-0.04, 0.05, 0.15), h=(0.032, 0.012, -0.006), step=0.15):
    """Spilled sand / soil along the foot of a face: path_pts (n,3) at grade on the face line, normals (n,3) outward.
    UVs: along the path mirror-tiled (seamless), across linear. In the Wet condition this reads as the mud line."""
    P = np.asarray(path_pts, float); Nn = np.asarray(normals, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    rows, uvs = [], []
    for i in range(len(P)):
        jt = 0.55 + 0.9 * float(np.clip(vnoise(s[i] * 4.0, 3.7, 81) * 0.7 + 0.3 * vnoise(s[i] * 11.0, 1.3, 82), 0, 1))   # ragged spill edge
        rows.append([P[i] + Nn[i] * (dd * (jt if k == len(d) - 1 else 0.8 + 0.2 * jt)) + np.array([0, hh * (0.7 + 0.5 * jt if k == 1 else 1.0), 0])
                     for k, (dd, hh) in enumerate(zip(d, h))])
        f = np.mod(s[i] / 0.30, 2.0); f = 2 - f if f > 1 else f
        uvs.append([(SAND[0] + 3 + f * (SAND[2] - 6), SAND[1] + 3 + k / (len(d) - 1) * (SAND[3] * 0.6)) for k in range(len(d))])
    m = _grid_mesh(np.array(rows), _px(*np.array(uvs).reshape(-1, 2).T).reshape(len(P), len(d), 2), (len(P), len(d)))
    m = _orient_up(m); m.N = np.zeros_like(m.P); weld_normals(m, 1e-6)
    return m

def _line(x0, x1, z, step=0.15, nz=1.0):
    xs = np.unique(np.r_[x0, np.arange(math.ceil(x0 / step - 1e-9) * step, x1, step), x1])
    return np.c_[xs, np.zeros(len(xs)), np.full(len(xs), z)], np.tile((0, 0, nz), (len(xs), 1))

def skirt_straight(x0, x1, zf0, zb0, step=0.15, M=None):
    a = skirt(*_line(x0, x1, zf0, step, 1.0)); b = skirt(*_line(x0, x1, -zb0, step, -1.0))
    m = merge([a, b]); return m.xf(M) if M is not None else m

def skirt_ring(step=0.15):
    out = []
    for r, sg in ((RING_RI + RING_D0, 1.0), (RING_RI, -1.0)):
        hg = math.asin((GAP_W / 2) / r); a0, a1 = -math.pi / 2 + hg, 1.5 * math.pi - hg
        n = max(4, int(math.ceil((a1 - a0) * r / step)))
        a = np.linspace(a0, a1, n + 1)
        P = np.c_[r * np.cos(a), np.zeros(n + 1), r * np.sin(a)]; Nn = np.c_[np.cos(a), np.zeros(n + 1), np.sin(a)] * sg
        out.append(skirt(P, Nn, d=(-0.04, 0.05, 0.13) if sg > 0 else (-0.03, 0.04, 0.10), h=(0.03, 0.011, -0.006)))
    return merge(out)

def prism_hull(x0, x1, y1, zf0, zb0, fb=FB, bb=BB, y0=0.0, M=None):
    pts = []
    for x in (x0, x1):
        for y in (y0, y1):
            pts += [(x, y, zf0 - fb * y), (x, y, -zb0 + bb * y)]
    pts = np.array(pts)
    if M is not None: pts = (np.c_[pts, np.ones(len(pts))] @ M.T)[:, :3]
    return hull_pts(pts)

def _quads_mesh(quads, ref):
    """Mesh from planar quads (4 corners each); each quad faces away from ref(centres) (an interior point per
    triangle); UVs: each quad stretched over a cloth patch; flat normals."""
    P, UV, I = [], [], []
    for q in quads:
        b = len(P); P += list(q); UV += [(60, 80), (580, 80), (580, 820), (60, 820)]; I += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    P = np.array(P, float); I = np.array(I)
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flip = np.einsum("ij,ij->i", fn, t.mean(1) - ref(t.mean(1))) < 0
    I[flip] = I[flip][:, ::-1]
    m = Mesh(P, np.zeros_like(P), _px(*np.array(UV, float).T), I, MAT)
    t = P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    m.N = np.zeros_like(P)
    for k in range(3): m.N[m.I[:, k]] = fn
    return m

def core_straight(x0, x1, y1, zf0, zb0, inset=0.09, fb=FB, bb=BB, M=None, end_in=0.32):
    """The wall's packed sand core, inset from the bag faces: never seen except through a joint between bags, where
    it shows dark (COLOR_0) instead of daylight. Also an occluder for the visibility culling."""
    def zf(y): return zf0 - fb * y - inset
    def zb(y): return -zb0 + bb * y + inset
    ea, eb = end_in if isinstance(end_in, tuple) else (end_in, end_in)
    y0 = -0.01; xa, xb = x0 + ea, x1 - eb
    q = [[(xa, y0, zf(y0)), (xb, y0, zf(y0)), (xb, y1, zf(y1)), (xa, y1, zf(y1))],          # front
         [(xb, y0, zb(y0)), (xa, y0, zb(y0)), (xa, y1, zb(y1)), (xb, y1, zb(y1))],          # back
         [(xa, y1, zf(y1)), (xb, y1, zf(y1)), (xb, y1, zb(y1)), (xa, y1, zb(y1))],          # top
         [(xa, y0, zb(y0)), (xa, y0, zf(y0)), (xa, y1, zf(y1)), (xa, y1, zb(y1))],          # end -X
         [(xb, y0, zf(y0)), (xb, y0, zb(y0)), (xb, y1, zb(y1)), (xb, y1, zf(y1))]]          # end +X
    m = _quads_mesh(q, lambda c: np.tile(((xa + xb) / 2, y1 / 2, (zf(y1 / 2) + zb(y1 / 2)) / 2), (len(c), 1)))
    return m.xf(M) if M is not None else m

def core_ring(y1, inset=0.09, seg=20):
    hg0 = math.asin((GAP_W / 2 + 0.25) / RING_RI); a0, a1 = -math.pi / 2 + hg0, 1.5 * math.pi - hg0
    ri = RING_RI + inset
    def ro(y): return RING_RI + RING_D0 - FB * y - inset
    y0 = -0.01; q = []
    def p(r, a, y): return (r * math.cos(a), y, r * math.sin(a))
    for i in range(seg):
        t0 = a0 + (a1 - a0) * i / seg; t1 = a0 + (a1 - a0) * (i + 1) / seg
        q.append([p(ro(y0), t1, y0), p(ro(y0), t0, y0), p(ro(y1), t0, y1), p(ro(y1), t1, y1)])     # outer
        q.append([p(ri, t0, y0), p(ri, t1, y0), p(ri, t1, y1), p(ri, t0, y1)])                     # inner
        q.append([p(ri, t0, y1), p(ri, t1, y1), p(ro(y1), t1, y1), p(ro(y1), t0, y1)])             # top
    for a, sg in ((a0, 1), (a1, -1)):                                                              # entrance ends
        e = [p(ri, a, y0), p(ro(y0), a, y0), p(ro(y1), a, y1), p(ri, a, y1)]
        q.append(e if sg < 0 else e[::-1])
    rm = RING_RI + RING_D0 / 2 - 0.1
    def ref(c):   # nearest point of the core's mid circle, pulled back along the arc for the entrance end faces
        a = np.clip(np.mod(np.arctan2(c[:, 2], c[:, 0]) - a0, 2 * np.pi), 0.05, (a1 - a0) - 0.05) + a0
        return np.c_[np.cos(a) * rm, np.full(len(c), y1 / 2), np.sin(a) * rm]
    return _quads_mesh(q, ref)

def _cm_sk(bags, res, sk, extra=()):
    """Bags culled with the skirt (and any sand) as occluders, then the skirt appended."""
    return cull_and_merge(bags, res, occ=[sk] + list(extra)) + [sk] + list(extra)

def _wall_lods(aid, L, nc, zf0, zb0, q):
    bags = layout(aid); top = nc * COURSE + 0.006
    if q < 2: ms = cull_and_merge(bags, ("wall0", "wall1")[q], core=[core_straight(-L / 2, L / 2, nc * COURSE - 0.10, zf0, zb0)], min_px=(4, None)[q])
    elif q == 2: ms = [far_straight(courses_plain(nc, -L / 2, L / 2, False), zf0, zb0, -L / 2, True)]
    else: ms = [far_straight(courses_plain(nc, -L / 2, L / 2, True), zf0, zb0, -L / 2, False)]
    return ms

def _with_layout(ms, aid):
    """Root-node extras (the destruction layout) ride on the first untagged mesh."""
    ms[0].extras = layout_extras(layout(aid), aid)
    return ms

def b_wall(aid, L, nc=N_CHEST, zf0=ZF0, zb0=ZB0):
    def build(q):
        ms = _with_layout(_wall_lods(aid, L, nc, zf0, zb0, q), aid)
        top = nc * COURSE + 0.006
        return ms, [prism_hull(-L / 2 + (L / 2) * i, -L / 2 + (L / 2) * (i + 1), top, zf0, zb0) for i in range(2 if L > 1.5 else 1)]
    return build

def b_slot(q):
    aid = "Sandbag_Wall_FiringSlot"; bags = layout(aid); top = N_CHEST * COURSE + 0.006
    ys, ye = SLOT_K * COURSE, (SLOT_K + 1) * COURSE
    if q < 2:
        ms = cull_and_merge(bags, "wall0" if q == 0 else "wall1", core=[core_straight(-1.0, 1.0, ys - 0.08, ZF0, ZB0)], min_px=(4, None)[q])
    else:
        w = SLOT_W[1]
        cs = [(0.0, ys, [(-1.0, 1.0)]), (ys, ye, [(-1.0, -w / 2), (w / 2, 1.0)]), (ye, top, [(-1.0, 1.0)])]
        if q == 2: cs = [(k * COURSE, (k + 1) * COURSE + (0.006 if k == N_CHEST - 1 else 0), [(-1.0, -w / 2), (w / 2, 1.0)] if k == SLOT_K else [(-1.0, 1.0)]) for k in range(N_CHEST)]
        ms = [far_straight(cs, ZF0, ZB0, -1.0, q == 2)]
    w = SLOT_W[2] / 2
    hulls = [prism_hull(-1.0, 1.0, ys, ZF0, ZB0), prism_hull(-1.0, -w, ye, ZF0, ZB0, y0=ys), prism_hull(w, 1.0, ye, ZF0, ZB0, y0=ys),
             prism_hull(-1.0, 1.0, top, ZF0, ZB0, y0=ye)]
    return _with_layout(ms, aid), hulls

MB = Ry(D(90))   # corner leg B frame

def b_corner(q):
    aid = "Sandbag_Wall_Corner"; bags = layout(aid); top = N_CHEST * COURSE + 0.006
    def zf(y): return ZF0 - FB * y
    def zb(y): return -ZB0 + BB * y
    if q < 2:
        ms = cull_and_merge(bags, "wall0" if q == 0 else "wall1",
                            core=[core_straight(-1.0, ZF0, top - 0.12, ZF0, ZB0, end_in=(0.32, 0.38)),
                                  core_straight(0.0, 1.0, top - 0.12, ZF0, ZB0, M=MB, end_in=(0.0, 0.32))], min_px=(4, None)[q])
    else:
        if q == 2:
            ca, cb = [], []
            for k in range(N_CHEST):
                y0, y1 = k * COURSE, (k + 1) * COURSE + (0.006 if k == N_CHEST - 1 else 0)
                ym = (y0 + y1) / 2
                if k % 2 == 0: ca.append((y0, y1, [(-1.0, zf(ym))])); cb.append((y0, y1, [(-zb(ym), 1.0)]))
                else: ca.append((y0, y1, [(-1.0, zb(ym))])); cb.append((y0, y1, [(-zf(ym), 1.0)]))
            ms = [far_straight(ca, ZF0, ZB0, -1.0, True), far_straight(cb, ZF0, ZB0, -1.0, True, M=MB)]
        else:
            ms = [far_straight([(0.0, top, [(-1.0, ZF0 - FB * top * 0.5)])], ZF0, ZB0, -1.0, False),
                  far_straight([(0.0, top, [(ZB0 - BB * top * 0.5, 1.0)])], ZF0, ZB0, -1.0, False, M=MB)]
    hulls = [prism_hull(-1.0, ZF0, top, ZF0, ZB0), prism_hull(ZB0 - 0.02, 1.0, top, ZF0, ZB0, M=MB)]
    return _with_layout(ms, aid), hulls

def b_ring(q):
    aid = "Sandbag_GunPit_Ring"; bags = layout(aid); top = N_RING * COURSE + 0.006
    if q < 2: ms = cull_and_merge(bags, ("ring0", "ring1")[q], core=[core_ring(top - 0.12)], min_px=(6, None)[q])
    elif q == 2: ms = [far_ring(N_RING, True, seg=16)]
    else: ms = [far_ring(N_RING, False)]
    hulls = []
    hg = math.asin((GAP_W / 2) / RING_RI); a0, a1 = -math.pi / 2 + hg, 1.5 * math.pi - hg
    n = 14
    for i in range(n):
        t0 = a0 + (a1 - a0) * i / n; t1 = a0 + (a1 - a0) * (i + 1) / n
        pts = []
        for t in (t0, t1):
            for (r, y) in ((RING_RI, 0.0), (RING_RI, top), (RING_RI + RING_D0, 0.0), (RING_RI + RING_D0 - FB * top, top)):
                k = 1.0 / math.cos((t1 - t0) / 2) if r > RING_RI else 1.0
                pts.append((r * k * math.cos(t), y, r * k * math.sin(t)))
        hulls.append(hull_pts(pts))
    return _with_layout(ms, aid), hulls

def b_pile(q):
    aid = "Sandbag_Pile"; bags = layout(aid)
    if q < 2: ms = cull_and_merge(bags, "hi" if q == 0 else "mid")
    else: ms = cull_and_merge(bags, "box", rays=False)
    P = np.vstack([(np.c_[_geo(b.kind, "box").P, np.ones(len(_geo(b.kind, "box").P))] @ b.M().T)[:, :3] for b in bags])
    lo = P[P[:, 1] < 0.2]; hi_ = P
    hulls = [hull_pts(_hull8(lo, 0.0, 0.16)), hull_pts(_hull8(P[P[:, 1] > 0.1], 0.10, P[:, 1].max()))]
    return _with_layout(ms, aid), hulls

def _hull8(P, y0, y1):
    """8-point box-ish hull (rotated to the points' principal axis in XZ) spanning y0..y1."""
    c = P[:, [0, 2]].mean(0); Q = P[:, [0, 2]] - c
    w, v = np.linalg.eigh(Q.T @ Q); ax = v[:, 1]; az = v[:, 0]
    a, b = Q @ ax, Q @ az
    pts = []
    for y in (y0, y1):
        for (sa, sb) in ((a.min(), b.min()), (a.max(), b.min()), (a.max(), b.max()), (a.min(), b.max())):
            p = c + ax * sa * 0.92 + az * sb * 0.92; pts.append((p[0], y, p[1]))
    return pts

DMG_C = np.array([0.12, 1.12, 0.05]); DMG_R = np.array([0.62, 0.58, 1.6])
def _dmg_gap(y):
    """x-interval of the crater at height y (None below it)."""
    t = (y - DMG_C[1]) / DMG_R[1]
    if t <= -1: return None
    w = DMG_R[0] * math.sqrt(max(0.0, 1 - min(t, 1) ** 2)) * 0.92 if t < 1 else DMG_R[0] * 0.92
    return (DMG_C[0] - w, DMG_C[0] + w)

def _dmg_sand(q):
    st = 0.15 if q == 0 else 0.3
    def hf_front(X, Z):
        return 0.13 * np.exp(-(((X - 0.12) / 0.45) ** 2 + ((Z - 0.62) / 0.22) ** 2)) + 0.05 * np.exp(-(((X + 0.25) / 0.3) ** 2 + ((Z - 0.80) / 0.15) ** 2))
    def hf_back(X, Z):
        return 0.07 * np.exp(-(((X - 0.15) / 0.35) ** 2 + ((Z + 0.60) / 0.14) ** 2))
    fl = _dmg_gap(0.56)
    def hf_floor(X, Z):
        return 0.07 * np.exp(-(((X - 0.12) / 0.30) ** 2 + ((Z + 0.0) / 0.25) ** 2)) + 0.012
    out = [mound(-0.55, 0.85, 0.42, 1.05, hf_front, step=st), mound(-0.35, 0.65, -0.78, -0.42, hf_back, step=st)]
    out.append(mound(-0.30, 0.55, -0.27, 0.27, hf_floor, y0=0.585, step=st, sink=0.02))
    return out

def b_damaged(q):
    aid = "Sandbag_Wall_Damaged"; bags = layout(aid); top = N_CHEST * COURSE + 0.006
    if q < 2:
        sk = skirt_straight(-1, 1, ZF0, ZB0, 0.15 if q == 0 else 0.3); sand = _dmg_sand(q)
        ms = cull_and_merge(bags, "wall0" if q == 0 else "wall1", occ=[sk] + sand, core=[core_straight(-1.0, 1.0, 0.45, ZF0, ZB0)],
                            min_px=(4, None)[q]) + [sk] + sand
    else:
        cs = []
        for k in range(N_CHEST):
            y0, y1 = k * COURSE, (k + 1) * COURSE + (0.006 if k == N_CHEST - 1 else 0)
            g = _dmg_gap(y0 + 0.08)
            cs.append((y0, y1, [(-1.0, 1.0)] if g is None else [(-1.0, g[0]), (g[1], 1.0)]))
        if q == 3:   # merge runs of identical extents
            mc = []
            for c in cs:
                if mc and mc[-1][2] == c[2]: mc[-1] = (mc[-1][0], c[1], c[2])
                else: mc.append(c)
            cs = mc
        ms = [far_straight(cs, ZF0, ZB0, -1.0, q == 2)]
        thrown = [b for b in bags if b.pos[1] < 0.01 and abs(b.pos[2]) > 0.6]
        ms += cull_and_merge(thrown, "box", rays=False)
        ms += _dmg_sand(1)[:2] if q == 2 else []
        if q == 2: ms.append(skirt_straight(-1, 1, ZF0, ZB0, 0.3))
    g = _dmg_gap(0.6)
    hulls = [prism_hull(-1.0, 1.0, 0.56, ZF0, ZB0), prism_hull(-1.0, g[0] + 0.05, top, ZF0, ZB0, y0=0.5), prism_hull(g[1] - 0.05, 1.0, top, ZF0, ZB0, y0=0.5)]
    for b in bags:
        if b.pos[1] < 0.01 and abs(b.pos[2]) > 0.6: hulls.append(hull_pts(bag_hull_pts(b.kind, b.M())))
    return _with_layout(ms, aid), hulls


# =================================================================== registry
CAT = "Fortification"
_LAY_NOTE = (" DESTRUCTIBLE: the root node extras hold sandbag_layout (one row per bag: variant, position, yaw/pitch/roll, "
             "scale, tint; core bags that are never visible included and listed in sandbag_layout.hidden) so the game can swap "
             "this merged mesh for instanced "
             "Sandbag_* physics bodies at exactly those transforms.")
_COND_NOTE = (" Material M_Sandbag_New by default; conditions are material swaps on the same mesh (KHR_materials_variants "
              "New / Weathered / Wet / Rot, or swap by name to M_Sandbag_Weathered / _Wet / _Rot).")
_WALL_NOTE = (" Running bond: headers and stretchers alternate (bottom course headers), necks folded under and turned to the "
              "core, seams inward, tamped tops, per-bag yaw / slump / tint jitter (COLOR_0). Front (+Z) battered 1:4, back "
              "1:10. LOD0 culls every bag face that cannot be seen; LOD2 is a ridged prism and LOD3 a plain battered prism "
              "carrying the baked bag pattern.")

DESC = {
    "Sandbag_Filled": "Loose filled burlap sandbag (14 x 26 in jute bag, ~15 kg of sand) with the neck gathered and tied with jute "
                      "twine: pillowed, lumpy fill, sewn end with corner ears, stitched side seam, frayed tuft. ~0.55 x 0.29 x 0.15 m, "
                      "origin bottom centre, length along X (neck +X), fold side +Z. Layout variant of the pile.",
    "Sandbag_Filled_Laid": "Filled burlap sandbag as laid in a wall: tamped flat top, neck folded under (+X end), sewn end -X, seam "
                           "side -Z, fold side +Z. 0.50 x 0.29 x 0.13 m, origin bottom centre. The standard wall-layout variant.",
    "Sandbag_Filled_Slumped": "Filled burlap sandbag, older / bottom-course shape: flatter (0.11 m), wider and slightly bent, neck "
                              "folded under. 0.52 x 0.32 x 0.11 m, origin bottom centre. Wall-layout variant.",
    "Sandbag_Empty": "Empty burlap sandbag folded in half across, sewn tie cord lying loose from the frayed mouth. 0.34 x 0.36 m, "
                     "origin bottom centre, fold at -X.",
    "Sandbag_Torn": "Laid sandbag split open along the top (shrapnel / bayonet), half deflated, the sand showing inside and running "
                    "out over the +Z side into a small heap. Same frame as Sandbag_Filled_Laid (bag + heap 0.50 x 0.12 x 0.49 m). "
                    "Wall-layout variant for blast damage.",
    "Sandbag_Pile": "Ten filled sandbags (mostly tied necks) tipped into a loose pile beside a position, each dropped onto the "
                    "bags below. About 1.1 x 0.45 x 1.1 m, origin at the pile's centre on the ground.",
    "Sandbag_Wall_1m": "Sandbag parapet segment, 1.0 m long, 1.13 m (chest) high, 0.92 m deep at the base, 0.55 m at the top. "
                       "Origin bottom centre of the footprint, wall along X, front (enemy side) +Z. Tiles end to end: "
                       "SOCKET_End_R of one = SOCKET_End_L of the next (bags of alternate courses overhang End_L by half a bag "
                       "and leave the matching gap at End_R).",
    "Sandbag_Wall_2m": "Sandbag parapet segment, 2.0 m long, 1.13 m (chest) high, 0.92 m deep at the base, 0.55 m at the top. "
                       "Origin bottom centre of the footprint, wall along X, front +Z. Tiles with Wall_1m / FiringSlot / Corner / "
                       "Damaged through SOCKET_End_L / End_R.",
    "Sandbag_Wall_Low": "Low sandbag wall, 2.0 m long, 0.63 m (knee / waist) high, 0.66 m deep at the base. Origin bottom centre, "
                        "front +Z, tiles end to end through SOCKET_End_L / End_R.",
    "Sandbag_Wall_Corner": "90 deg outside corner of the chest-high wall: leg A along X (End_L socket at x = -1.0, front +Z), leg B "
                           "along Z (End_R socket at z = -1.0, rotated +90 deg about Y so a following segment runs toward -Z with "
                           "its front +X). Courses bonded: leg A runs through the corner on even courses, leg B on odd. Origin on "
                           "the crossing of the two wall centrelines at grade.",
    "Sandbag_Wall_FiringSlot": "2.0 m chest-high segment with a loophole: one course high (sill 0.875 m, head 1.0 m), splayed "
                               "0.16 m wide at the front to 0.28 m at the back, bridged by a header course. Same frame and sockets "
                               "as Wall_2m; SOCKET_Loophole at the sill centre, looking +Z.",
    "Sandbag_Wall_Damaged": "Wall_2m after a blast at the front, upper middle: a crater down to ~0.55 m, bags round it pushed out, "
                            "slumped into the gap and torn, sand spilt on the crater floor and in heaps in front and behind, four "
                            "bags thrown down (up to 1.2 m in front). Same footprint, frame and sockets as Wall_2m, so it swaps in "
                            "for it after an explosion.",
    "Sandbag_GunPit_Ring": "Circular machine-gun emplacement: 2.5 m inside diameter, 0.88 m parapet (7 courses), 0.92 m thick at the "
                           "base, outer face battered, inner face vertical, 0.8 m entrance gap at the rear (-Z). Origin = pit centre "
                           "at grade, field of fire +Z. SOCKET_MG_Base takes Mount_M151_Pedestal's SOCKET_Base (M60 bore 1.27 m, "
                           "clears the parapet; gunner's feet land 0.56 m behind it); SOCKET_Entrance at the gap.",
}
for _k in ("Sandbag_Filled", "Sandbag_Filled_Laid", "Sandbag_Filled_Slumped", "Sandbag_Empty", "Sandbag_Torn"):
    DESC[_k] += " 3 LODs, the last a 20-triangle box." + _COND_NOTE
for _k in ("Sandbag_Wall_1m", "Sandbag_Wall_2m", "Sandbag_Wall_Low", "Sandbag_Wall_Corner", "Sandbag_Wall_FiringSlot",
           "Sandbag_Wall_Damaged", "Sandbag_GunPit_Ring"):
    DESC[_k] += _WALL_NOTE + _LAY_NOTE + _COND_NOTE
DESC["Sandbag_Pile"] += " LOD2: one box per bag." + _LAY_NOTE + _COND_NOTE

REG = {
    "Sandbag_Filled": (b_filled("Tied"), CAT, 3, "ground or on other bags; physics prop (~15 kg)", DESC["Sandbag_Filled"]),
    "Sandbag_Filled_Laid": (b_filled("Laid"), CAT, 3, "ground / wall course; physics prop (~15 kg)", DESC["Sandbag_Filled_Laid"]),
    "Sandbag_Filled_Slumped": (b_filled("Slumped"), CAT, 3, "ground / wall course; physics prop (~15 kg)", DESC["Sandbag_Filled_Slumped"]),
    "Sandbag_Empty": (b_empty, CAT, 3, "ground, bale or truck bed", DESC["Sandbag_Empty"]),
    "Sandbag_Torn": (b_torn, CAT, 3, "ground / wall course (blast debris)", DESC["Sandbag_Torn"]),
    "Sandbag_Pile": (b_pile, CAT, 3, "ground", DESC["Sandbag_Pile"]),
    "Sandbag_Wall_1m": (b_wall("Sandbag_Wall_1m", 1.0), CAT, 4, "ground; snaps by SOCKET_End_L / End_R", DESC["Sandbag_Wall_1m"]),
    "Sandbag_Wall_2m": (b_wall("Sandbag_Wall_2m", 2.0), CAT, 4, "ground; snaps by SOCKET_End_L / End_R", DESC["Sandbag_Wall_2m"]),
    "Sandbag_Wall_Low": (b_wall("Sandbag_Wall_Low", 2.0, N_LOW, LOW_ZF, LOW_ZB), CAT, 4, "ground; snaps by SOCKET_End_L / End_R", DESC["Sandbag_Wall_Low"]),
    "Sandbag_Wall_Corner": (b_corner, CAT, 4, "ground; snaps by SOCKET_End_L / End_R", DESC["Sandbag_Wall_Corner"]),
    "Sandbag_Wall_FiringSlot": (b_slot, CAT, 4, "ground; snaps by SOCKET_End_L / End_R", DESC["Sandbag_Wall_FiringSlot"]),
    "Sandbag_Wall_Damaged": (b_damaged, CAT, 4, "ground; replaces Sandbag_Wall_2m after a blast (same transform)", DESC["Sandbag_Wall_Damaged"]),
    "Sandbag_GunPit_Ring": (b_ring, CAT, 4, "ground (level pad), field of fire +Z", DESC["Sandbag_GunPit_Ring"]),
}

def _ends(L): return [dict(name="End_L", pos=(-L / 2, 0.0, 0.0)), dict(name="End_R", pos=(L / 2, 0.0, 0.0))]
SOCKETS = {
    "Sandbag_Wall_1m": _ends(1.0), "Sandbag_Wall_2m": _ends(2.0), "Sandbag_Wall_Low": _ends(2.0),
    "Sandbag_Wall_Damaged": _ends(2.0),
    "Sandbag_Wall_FiringSlot": _ends(2.0) + [dict(name="Loophole", pos=(0.0, SLOT_K * COURSE, 0.0))],
    "Sandbag_Wall_Corner": [dict(name="End_L", pos=(-1.0, 0.0, 0.0)), dict(name="End_R", pos=(0.0, 0.0, -1.0), euler_deg=(0, 90, 0))],
    "Sandbag_GunPit_Ring": [dict(name="MG_Base", pos=(0.0, 0.0, 0.50)), dict(name="Entrance", pos=(0.0, 0.0, -(RING_RI + RING_D0 / 2)))],
}
AO = {k: dict(off=True) for k in REG}

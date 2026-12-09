"""Louisiana understory and ground vegetation for the 1962 rural-Louisiana vegetation set (owner: understory worker).

Assets (category Vegetation, origin = base centre on the ground plane, +Y up, metres; sizes are LOD0 bounds W x H x D)
  Palmetto_Dwarf_A/_B           dwarf palmetto (Sabal minor), 1.6 x 1.6 x 1.6 / 1.5 x 1.3 x 1.2: 8 / 6 pleated costapalmate fans
                                (real ribbed V-folds, drooping segment ends, a few dry split tips) on long petioles,
                                2 / 1 dead fronds (brown, hanging)
  Fern_Clump_A                  cinnamon fern, 1.4 x 0.7 x 1.35: 13 arching pinnate-pinnatifid fronds round a crown + 3 erect
                                cinnamon fertile fronds; Fall = russet / tawny
  Fern_Clump_B                  bracken-like clump, 1.4 x 0.65 x 1.9: 11 triangular finely divided blades held horizontally on
                                stipes; Fall = rusty brown
  Grass_Clump_A                 wiregrass (Aristida stricta) tussock, 1.2 x 1.05 (with seed stalks) x 1.0: fine wiry curling
                                blades, grey-green; Fall = straw / tan
  Grass_Clump_B                 broomsedge (Andropogon virginicus), 1.2 x 1.4 x 1.2: green-tawny with upright culms and
                                feathery spathes; Fall = copper-orange
  Grass_Clump_C                 green pasture-edge clump (bahia / fescue-like), 1.2 x 0.8 x 1.1, seed heads; Fall = olive-tan
  Shrub_WaxMyrtle               southern wax myrtle (Morella cerifera), 3.4 x 3.6 x 3.2: 7 grey smooth stems, dense olive
                                leaf clusters with grey-blue waxy berries
  Shrub_Yaupon                  yaupon holly (Ilex vomitoria), 3.6 x 3.0 x 2.5: 5 stems, small glossy dark leaves, red berries
  Bramble_Blackberry            blackberry thicket, 2.4 x 1.4 x 1.35: arching / tip-rooting purple-red canes, trifoliate
                                leaves, fruit clusters; 3 crowns so it tiles into hedgerows along fences
  SpanishMoss_Hang_A/_B         Spanish moss (Tillandsia usneoides) hanks, 1.4 m / 0.6 m long. ORIGIN = top attach point;
                                hangs down -Y. Parent it under a branch or the fence wire (attach line spans +-0.16 / 0.1 m X)
  Cattail_Clump                 broadleaf cattail, 1.1 x 2.0 x 1.5: strap leaves + brown spikes
  Reeds_Clump                   common reed / giant cane-like reeds, 1.5 x 2.8 x 1.8: culms with leaf blades, buff plumes
                                Cattail and Reeds stand in 0-0.3 m of water: origin = pond/ditch bed, the lower 0.3 m is
                                darkened in COLOR_0 (wet band); extras water_depth_m [0, 0.3]
  GroundCover_LeafLitter_Patch  bottomland litter 2.8 x 2.4 m: water/laurel oak, sweetgum, red oak leaves, gumballs, twigs
  GroundCover_PineStraw_Patch   longleaf pine straw 2.8 x 2.0 m: 3-needle fascicles, fresh orange-tan and weathered grey-brown
                                Draped low poly (140 / 30 tris), rim tucked 2-3 cm under the terrain, no wind, no LOD2.
                                Irregular lobed, elongated outlines; the litter thins out over the outer ~40% into single
                                leaves / needles. Scatter: random yaw, non-uniform XZ scale 0.7-1.6, overlap 30-50% (offset
                                Y 0-8 mm per instance) for a continuous carpet.

Ground patches are alphaMode MASK (cutoff 0.5), not BLEND: they write depth and receive / cast proper shadows, need no sorting
across tens of thousands of overlapping instances (BLEND would sort, flicker and z-fight where patches overlap), and the
edge is a ragged scatter of individual leaves / needles which a hard cutoff renders crisply (alpha-to-coverage friendly
with MSAA). The softness comes from the thinning density, not from partial alpha.

Texture set (all ids share it; one draw-call material per batch):
  T_Understory_BC.png       2048 RGBA atlas: every leaf / frond / blade / card cell (alpha-trimmed, transparent texels
                            push-pull filled so mips have no dark fringe), wrapped stem strips (bark, cane, petiole, culm),
                            the two ground patches and the LOD2 impostor cells (side: imp_<id>, top: impt_<id> for low plants),
                            packed by a deterministic skyline packer (LAYOUT)
  T_Understory_Fall_BC.png  same layout, Fall colours of the seasonal cells and their impostors (other texels unused)
  T_Understory_N.jpg        1024 tangent-space normal from the painted height (veins, midribs, pleats, needles)
  T_Understory_ORM.jpg      512: R cavity occlusion, G roughness per cell, B metal 0
Materials: M_Understory_Foliage (evergreen: palmetto, shrubs, bramble, moss), M_Understory_Seasonal (+ _Fall, linked by
KHR_materials_variants Summer / Fall: grasses, ferns, cattail, reeds; viewers without the extension can swap the BC by
material name), M_Understory_Ground (patches). All MASK 0.45-0.5, double sided except the ground.

Geometry: cards and ribbons are trimmed to the painted alpha (k-DOP polygons / per-row envelope widths), so overdraw stays
low. Normals are bent toward an ellipsoid hull of the clump (no black backs, soft rounded shading) and clamped so they
never face away from the true face normal by more than ~73 degrees. COLOR_0 = baked base darkening (soil contact, slightly
blue) x interior darkening; no vertex AO bake from build.py (AO off).

Wind (_WIND RGBA8, every LOD, root extras wind {height, crown_radius, stiffness}):
  R  bend weight, ~ (height / H)^2 along stems / petioles / blades, 0 at the base
  G  phase per part (frond / blade / cane / strand), so neighbouring parts do not move in lockstep
  B  flutter: 0 on stems, rising to 1 at leaf tips and edges (fan segment ends, fern pinnae, blade tips, moss strand ends)
  A  hierarchy: 0 stem / trunk, 1/3 petiole / branch / cane, 2/3 seed head / spike, 1 foliage
  Spanish moss: R is measured DOWN from the attach point (0 at the top, 1 at the strand tips), B high everywhere, low
  stiffness: a strong pendulum sway plus flutter. LOD2 impostors keep R by height, B = 0.

LODs: LOD0 (<= 1.5k tris understory, <= 3k shrubs), LOD1 (~25-40%: fewer, larger parts), LOD2 cross-card: tall plants
8 tris (2 crossed double-layer quads), low plants 6 tris (2 crossed quads + a horizontal top card at 45% height so they do
not read as an X star from above), both baked orthographically from LOD0. Suggested switch distances in root extras
lod_distances_m / cull_m: small plants 15 / 40 m, cull 90 m; shrubs, palmettos, bramble, cattail, reeds 18 / 50 m, cull 150 m;
patches LOD1 from 15 m, cull 120 m.
"""
import math, os, json
import numpy as np
from core import Mesh, merge

# =================================================================== atlas layout
TEX = 2048                       # T_Understory_BC.png / _Fall_BC.png (RGBA), N 1024, ORM 512
PAD = 8
BC, BC_FALL = "T_Understory_BC.png", "T_Understory_Fall_BC.png"
NRM, ORM = "T_Understory_N.jpg", "T_Understory_ORM.jpg"

# cell name -> (w, h) px. Plant base at the bottom of a cell, tips at the top.
CELLS = {
    "litter": (608, 608), "straw": (608, 608),
    "palm": (512, 384), "palm_dead": (256, 192),
    "fern_cin": (160, 768), "fern_fert": (64, 448), "bracken": (448, 448),
    "wire": (256, 512), "wire_seed": (128, 512), "broom": (256, 512), "broom_seed": (128, 512),
    "past": (256, 512), "past_seed": (128, 512),
    "strap": (48, 768), "culm": (32, 512), "petiole": (32, 512), "bark": (64, 768), "cane": (32, 512),
    "wm1": (256, 256), "wm2": (256, 256), "yp1": (256, 256), "yp2": (256, 256), "bb1": (256, 256), "bb2": (256, 256),
    "moss_long": (160, 768), "moss_short": (160, 384), "cat_head": (64, 256), "plume": (128, 384),
}
# impostor cells (side, top) per asset; side cell maps x in [-W, W] x y in [y0, y1], top maps x,z in [-R, R]
IMP = {
    "Palmetto_Dwarf_A": ((256, 176), (144, 144)), "Palmetto_Dwarf_B": ((256, 176), (144, 144)),
    "Fern_Clump_A": ((224, 160), (128, 128)), "Fern_Clump_B": ((224, 144), (128, 128)),
    "Grass_Clump_A": ((192, 176), (96, 96)), "Grass_Clump_B": ((144, 224), (96, 96)), "Grass_Clump_C": ((224, 160), (96, 96)),
    "Shrub_WaxMyrtle": ((256, 256), None), "Shrub_Yaupon": ((256, 256), None),
    "Bramble_Blackberry": ((256, 160), (176, 176)),
    "SpanishMoss_Hang_A": ((96, 256), None), "SpanishMoss_Hang_B": ((128, 160), None),
    "Cattail_Clump": ((160, 256), None), "Reeds_Clump": ((144, 256), None),
}
for _a, (_s, _t) in IMP.items():
    CELLS["imp_" + _a] = _s
    if _t: CELLS["impt_" + _a] = _t
SEASONAL = {"wire", "wire_seed", "broom", "broom_seed", "past", "past_seed", "fern_cin", "fern_fert", "bracken",
            "strap", "culm", "cat_head", "plume"}
LOW = {"Palmetto_Dwarf_A", "Palmetto_Dwarf_B", "Fern_Clump_A", "Fern_Clump_B", "Grass_Clump_A", "Grass_Clump_B", "Grass_Clump_C", "Bramble_Blackberry"}
SEASONAL_ASSETS = {"Grass_Clump_A", "Grass_Clump_B", "Grass_Clump_C", "Fern_Clump_A", "Fern_Clump_B", "Cattail_Clump", "Reeds_Clump"}


def _pack(cells, W=TEX, pad=PAD):
    """Deterministic skyline bottom-left packing (tallest first). Returns {name: (x, y, w, h)} px, y down."""
    order = sorted(cells, key=lambda k: (-cells[k][1], -cells[k][0], k))
    sky = [(0, W, 0)]   # segments (x0, x1, top y)
    out = {}
    for k in order:
        w, h = cells[k][0] + pad, cells[k][1] + pad
        best = None
        xs = sorted({s[0] for s in sky} | {s[1] - w for s in sky if s[1] - w >= 0})
        for x in xs:
            if x < 0 or x + w > W: continue
            y = max(s[2] for s in sky if s[1] > x and s[0] < x + w)
            if best is None or (y + h, x) < (best[1] + h, best[0]): best = (x, y)
        if best is None or best[1] + h + pad > W: raise ValueError(f"atlas overflow at {k}")
        x, y = best; out[k] = (x + pad, y + pad, cells[k][0], cells[k][1])
        new = []
        for s0, s1, sy in sky:
            if s1 <= x or s0 >= x + w: new.append((s0, s1, sy)); continue
            if s0 < x: new.append((s0, x, sy))
            if s1 > x + w: new.append((x + w, s1, sy))
        new.append((x, x + w, y + h)); sky = sorted(new)
    return out

LAYOUT = _pack(CELLS)


def cuv(name, px, py):
    """Cell-local pixel coords (x right, y down) -> atlas UV (glTF: v down from the top)."""
    x, y, w, h = LAYOUT[name]
    return np.c_[(x + np.asarray(px, float)) / TEX, (y + np.asarray(py, float)) / TEX]


# =================================================================== noise / rng
def _hash(ix, iy, seed=0):
    h = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ np.int64((seed * 83492791 + 1013904223) & 0x7fffffff)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / 16777216.0

def vnoise(x, y, seed=0):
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

def R(seed): return np.random.default_rng(seed)

def _sid(s): return sum((i + 1) * ord(c) for i, c in enumerate(s)) % 9973

def mix(a, b, t): return tuple(float(x + (y - x) * t) for x, y in zip(a, b))

def jit(c, rng, s=0.06, hue=0.04):
    """Brightness and slight hue jitter of an RGB tuple."""
    k = 1 + rng.uniform(-s, s); hj = rng.uniform(-hue, hue)
    return tuple(float(np.clip(v * k * (1 + hj * d), 0, 1)) for v, d in zip(c, (1, 0, -1)))

def C(*rgb): return tuple(v / 255.0 for v in rgb)


# =================================================================== cell shapes
# Every cell is described by a list of shapes in cell pixels:
#   {"p": [(x, y), ...] polygon, "c": rgb or {"S": rgb, "F": rgb}, "h": height 0..1}
#   {"l": [(x, y), ...] polyline, "w": px width, "c": ..., "h": ...}
# The SAME list paints the summer and fall textures (palette swap only), and gives the alpha hull for card trimming.

def _spine(x0, y0, ang, length, curl, n, wob=0.0, rng=None):
    """Polyline from (x0, y0) going 'up' (-y) at angle ang (rad, + = right), turning by curl per unit length (rad/px)."""
    pts = [(x0, y0)]; a = ang; step = length / n
    for i in range(n):
        a += curl * step + (rng.normal(0, wob) if rng is not None and wob else 0.0)
        x, y = pts[-1]; pts.append((x + math.sin(a) * step, y - math.cos(a) * step))
    return np.array(pts)

def _offset(sp, w):
    """Left/right outline of a spine with per-point half widths w."""
    d = np.gradient(sp, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    n = np.c_[-d[:, 1], d[:, 0]]
    return sp + n * w[:, None], sp - n * w[:, None]

def blade(S, x0, y0, ang, length, w0, curl, cfun, n=10, h=0.55, wob=0.0, rng=None, tip=0.0, taper=0.8):
    """Tapered grass blade / strap as n gradient quads. cfun(t) -> colour spec at t (0 base .. 1 tip)."""
    sp = _spine(x0, y0, ang, length, curl, n, wob, rng)
    t = np.linspace(0, 1, n + 1)
    w = w0 / 2 * np.maximum((1 - t) ** taper, tip)
    L, Rr = _offset(sp, w)
    for i in range(n):
        S.append({"p": [tuple(L[i]), tuple(L[i + 1]), tuple(Rr[i + 1]), tuple(Rr[i])], "c": cfun((t[i] + t[i + 1]) / 2), "h": h})
    return sp

def leaf(S, bx, by, ang, L, W, col, shape="ellipse", serr=0, nseg=14, vein=None, lr=(1.07, 0.9), h=0.6, rng=None, petiole=0.0, pcol=None):
    """Simple leaf: two halves (lit / shaded), optional serrated margin and midrib. ang 0 = pointing up."""
    ca, sa = math.cos(ang), math.sin(ang)
    def P(u, v):   # u along the leaf (0..L), v across
        return (bx + sa * u + ca * v, by - ca * u + sa * v)
    if petiole > 0:
        S.append({"l": [P(-petiole, 0), P(0, 0)], "w": max(1.0, W * 0.07), "c": pcol or col, "h": h * 0.8})
    t = np.linspace(0, 1, nseg + 1)
    if shape == "ellipse": f = np.sin(np.pi * t) ** 0.75
    elif shape == "oblan": f = np.sin(np.pi * t ** 1.25) ** 0.8 * (0.35 + 0.65 * t ** 0.5) / 0.95
    elif shape == "ovate": f = np.sin(np.pi * t ** 0.8) ** 0.7
    elif shape == "lance": f = np.sin(np.pi * t ** 0.7) ** 0.9
    elif shape == "oblong": f = np.clip(np.sin(np.pi * np.clip(t * 1.8, 0, 1)) * (t < 0.5) + (t >= 0.5) * np.sqrt(np.clip(1 - ((t - 0.5) / 0.5) ** 2, 0, 1)), 0, 1)
    else: f = np.sin(np.pi * t)
    f = np.clip(f, 0, None)
    if serr:
        k = np.arange(nseg + 1); f = f * (1 - serr * (k % 2) * (t > 0.12) * (t < 0.93))
    hw = W / 2 * f
    left = [P(L * a, -b) for a, b in zip(t, hw)]; right = [P(L * a, b) for a, b in zip(t, hw)]
    cl = tuple(min(1, c * lr[0]) for c in col) if not isinstance(col, dict) else {k: tuple(min(1, c * lr[0]) for c in v) for k, v in col.items()}
    cr = tuple(c * lr[1] for c in col) if not isinstance(col, dict) else {k: tuple(c * lr[1] for c in v) for k, v in col.items()}
    S.append({"p": [P(0, 0)] + left[1:], "c": cl, "h": h})
    S.append({"p": [P(0, 0)] + right[1:], "c": cr, "h": h})
    if vein is not None:
        S.append({"l": [P(0, 0), P(L * 0.92, 0)], "w": max(0.8, W * 0.06), "c": vein, "h": h - 0.15})
    return [P(L * a, 0) for a in t]

def _cs(S, c, f=1.0):
    """Scale a colour spec."""
    if isinstance(c, dict): return {k: tuple(min(1, x * f) for x in v) for k, v in c.items()}
    return tuple(min(1, x * f) for x in c)

def season(s, f): return {"S": tuple(s), "F": tuple(f)}


# ------------------------------------------------------------------ palmetto fan
FAN = dict(cx=256, cy=334, R=240, span=100.0, nseg=24, nrib=12)

def fan_xy(r, th):
    """Fan polar (r px, theta deg from 'up', + right) -> cell px (palm cell)."""
    a = math.radians(th) if np.isscalar(th) else np.radians(th)
    return FAN["cx"] + r * np.sin(a), FAN["cy"] - r * np.cos(a)

def shapes_palm(dead=False, seed=11):
    rng = R(seed + (7 if dead else 0)); S = []
    cx, cy, Rr, span, ns = FAN["cx"], FAN["cy"], FAN["R"], FAN["span"], FAN["nseg"]
    sc = 0.5 if dead else 1.0          # dead cell is half resolution, same layout scaled
    def pt(r, th):
        x, y = fan_xy(r, th); return (x * sc, y * sc)
    dth = 2 * span / ns
    green = [C(64, 92, 62), C(72, 100, 66), C(56, 84, 58), C(78, 106, 70)]
    for i in range(ns):
        thc = -span + dth * (i + 0.5)
        rf = Rr * rng.uniform(0.42, 0.6) * (0.75 if dead else 1)
        rt = Rr * rng.uniform(0.86, 1.0) * (1 - 0.18 * abs(thc / span) ** 2)
        if dead and rng.random() < 0.25: rt *= rng.uniform(0.55, 0.8)        # broken segment
        notch = Rr * rng.uniform(0.05, 0.16) * (1.6 if dead else 1)
        segw = rf * math.radians(dth) * 0.5 * 0.96                          # half width (px) of the free segment
        rs = np.r_[np.linspace(0, rf, 4), np.linspace(rf, rt - notch, 6)[1:]]
        def hw(r):   # angular half width (deg)
            if r <= rf: return dth / 2 * 0.985
            k = (r - rf) / max(rt - notch - rf, 1)
            return math.degrees(segw * (1 - 0.35 * k) / max(r, 1))
        lft = [pt(r, thc - hw(r)) for r in rs]; rgt = [pt(r, thc + hw(r)) for r in rs]
        tipL = pt(rt, thc - hw(rt - notch) * 0.55); tipR = pt(rt * rng.uniform(0.96, 1.0), thc + hw(rt - notch) * 0.55)
        mid = pt(rt - notch, thc)
        if dead:
            base = mix(C(150, 118, 76), C(122, 96, 66), rng.random()); tipc = mix(C(168, 140, 98), C(110, 92, 72), rng.random())
        else:
            base = jit(green[i % 4], rng, 0.05, 0.03); tipc = jit(C(86, 108, 72), rng, 0.06)
            if rng.random() < 0.22: tipc = mix(tipc, C(150, 128, 82), rng.uniform(0.5, 0.9))      # dry split tip
        # lit and shaded halves of the induplicate segment (pleat), colour graded along r in 3 bands
        bands = [(0, 3), (3, 6), (6, len(rs) - 1)]
        for bi, (a, b) in enumerate(bands):
            t = (bi + 0.5) / 3
            c0 = mix(base, tipc, max(0, t - 0.2) ** 1.5)
            if bi == 0 and not dead: c0 = mix(c0, C(98, 112, 78), 0.35)
            S.append({"p": [(pt(rs[a], thc)), *lft[a:b + 1], (pt(rs[b], thc))], "c": _cs(S, c0, 1.10), "h": 0.75})
            S.append({"p": [(pt(rs[a], thc)), *rgt[a:b + 1], (pt(rs[b], thc))], "c": _cs(S, c0, 0.86), "h": 0.75})
        tc = mix(base, tipc, 0.8)
        S.append({"p": [lft[-1], tipL, mid], "c": _cs(S, tc, 1.08), "h": 0.75})
        S.append({"p": [rgt[-1], tipR, mid], "c": _cs(S, tc, 0.86), "h": 0.75})
        # midrib (valley fold) and its fine lateral veins
        S.append({"l": [pt(4, thc), pt(rt - notch, thc)], "w": 1.6 * sc, "c": _cs(S, base, 0.72 if not dead else 0.8), "h": 0.35})
        for vv in (-0.5, 0.5):
            S.append({"l": [pt(12, thc + vv * dth * 0.5), pt(rf * 0.98, thc + vv * dth * 0.5)], "w": 0.8 * sc, "c": _cs(S, base, 1.04), "h": 0.7})
        if i > 0:   # ridge between fused segments
            thb = -span + dth * i
            S.append({"l": [pt(6, thb), pt(rf * 0.95, thb)], "w": 1.2 * sc, "c": _cs(S, base, 1.25), "h": 0.95})
        if dead:    # grey weathered blotches
            for _ in range(2):
                r0 = rng.uniform(0.3, 0.9) * rt
                S.append({"p": [pt(r0, thc - dth * 0.3), pt(r0 + 20, thc - dth * 0.1), pt(r0 + 14, thc + dth * 0.3), pt(r0 - 6, thc + dth * 0.2)],
                          "c": C(118, 108, 92), "h": 0.7})
    # hastula (pale ligule at the blade centre)
    S.append({"p": [pt(0, 0), pt(26, -14), pt(34, 0), pt(26, 14)], "c": C(150, 150, 112) if not dead else C(120, 96, 66), "h": 0.9})
    return S


# ------------------------------------------------------------------ ferns
def shapes_fern_cin(seed=21):
    """Cinnamon fern sterile frond, rachis vertical at x=80; stipe 0..22%, cinnamon wool tufts at the pinna bases."""
    rng = R(seed); S = []; w, h = CELLS["fern_cin"]; cx = w / 2
    y0, y1 = h - 4, 6; L = y0 - y1; ts = 0.2
    S.append({"l": [(cx, y0), (cx, y1 + 10)], "w": 3.2, "c": season(C(96, 116, 58), C(150, 112, 52)), "h": 0.8})
    S.append({"l": [(cx, y0), (cx, y0 - L * ts)], "w": 4.2, "c": season(C(112, 100, 62), C(130, 96, 56)), "h": 0.8})
    npair = 24
    for k in range(npair):
        u = (k + 0.5) / npair; t = ts + (1 - ts) * u
        y = y0 - L * t
        env = math.sin(math.pi * min(1, 0.15 + 0.85 * u)) ** 0.75 * (0.55 + 0.45 * min(1, u * 3))
        pl = (cx - 6) * env * rng.uniform(0.92, 1.04)
        if pl < 6: continue
        for side in (-1, 1):
            yy = y + (side * 0.25 + rng.uniform(-0.1, 0.1)) * L / npair * 0.5
            ang = side * math.radians(rng.uniform(64, 76))
            base = season(jit(C(104, 142, 58), rng, 0.07), jit(C(196, 152, 66), rng, 0.08))
            tipc = season(jit(C(128, 160, 70), rng, 0.06), jit(C(206, 170, 88), rng, 0.08))
            nl = max(4, int(pl / 6))
            pw = max(5.0, pl * 0.3)
            ca, sa = math.cos(ang), math.sin(ang)
            for j in range(nl):    # pinnatifid lobes
                a0 = j / nl * pl; a1 = (j + 1) / nl * pl
                lw = pw / 2 * (1 - 0.75 * (j / nl) ** 1.3)
                for sd, f in ((-1, 1.08), (1, 0.9)):
                    p0 = (cx + sa * a0, yy - ca * a0); p1 = (cx + sa * a1, yy - ca * a1)
                    nx, ny = ca * sd, sa * sd
                    am = (a0 + a1) / 2
                    pm = (cx + sa * am + nx * lw, yy - ca * am + ny * lw)
                    c = base if j < nl * 0.6 else tipc
                    S.append({"p": [p0, (p0[0] + nx * lw * 0.55, p0[1] + ny * lw * 0.55), pm, (p1[0] + nx * lw * 0.45, p1[1] + ny * lw * 0.45), p1], "c": _cs(S, c, f), "h": 0.6})
            S.append({"l": [(cx, yy), (cx + sa * pl * 0.9, yy - ca * pl * 0.9)], "w": 1.0, "c": season(C(150, 170, 90), C(214, 180, 104)), "h": 0.75})
            S.append({"p": [(cx, yy - 3), (cx + side * 5, yy - 1), (cx + side * 4, yy + 3), (cx, yy + 2)], "c": C(150, 84, 40), "h": 0.9})   # wool tuft
    for k in range(10):   # cinnamon wool on the stipe base
        yy = y0 - rng.uniform(0, L * ts * 0.6); s = rng.choice((-1, 1))
        S.append({"p": [(cx, yy - 4), (cx + s * rng.uniform(4, 8), yy - 2), (cx + s * 3, yy + 3)], "c": C(146, 82, 40), "h": 0.85})
    return S

def shapes_fern_fert(seed=22):
    rng = R(seed); S = []; w, h = CELLS["fern_fert"]; cx = w / 2; y0 = h - 4; L = h - 12
    S.append({"l": [(cx, y0), (cx, y0 - L)], "w": 3.0, "c": season(C(120, 92, 54), C(110, 74, 40)), "h": 0.8})
    for k in range(34):
        t = 0.38 + 0.62 * k / 34; y = y0 - L * t
        ln = (w / 2 - 4) * math.sin(math.pi * min(1, 0.1 + (t - 0.38) / 0.62 * 0.9)) ** 0.6 * rng.uniform(0.7, 1.0)
        for side in (-1, 1):
            c = season(jit(C(138, 86, 50), rng, 0.1), jit(C(118, 80, 52), rng, 0.1))
            a = side * math.radians(rng.uniform(25, 45))
            ex, ey = cx + math.sin(a) * ln, y - math.cos(a) * ln
            S.append({"p": [(cx, y + 2), (cx + side * 3, y - 2), (ex + side * 2, ey), (ex, ey - 4), (cx, y - 5)], "c": c, "h": 0.7})
    return S

def bracken_env(t):
    """Bracken blade half-width (fraction of max) along the rachis, t 0 base .. 1 tip (broad triangle)."""
    return np.clip((1 - t) ** 0.9 * np.clip(t * 8 + 0.3, 0, 1), 0, 1)

def shapes_bracken(seed=23):
    """Bracken blade seen from above: broad triangle, pinnae angled forward, oblong round-tipped pinnules."""
    rng = R(seed); S = []; w, h = CELLS["bracken"]; cx = w / 2; y0 = h - 6; L = h - 14
    S.append({"l": [(cx, y0), (cx, y0 - L)], "w": 3.6, "c": season(C(116, 132, 62), C(150, 100, 50)), "h": 0.85})
    npin = 9
    for k in range(npin):
        t = 0.03 + 0.9 * k / npin; y = y0 - L * t
        pl = (w / 2 - 8) * bracken_env(t) / max(math.sin(math.radians(74 - 34 * t)), 0.5) * rng.uniform(0.94, 1.02)
        pl = min(pl, (w / 2 - 6) / max(math.sin(math.radians(74 - 34 * t)), 0.3))
        if pl < 8: continue
        for side in (-1, 1):
            ang = side * math.radians(74 - 34 * t + rng.uniform(-3, 3)); ca, sa = math.cos(ang), math.sin(ang)
            S.append({"l": [(cx, y), (cx + sa * pl * 0.95, y - ca * pl * 0.95)], "w": 1.8, "c": season(C(124, 142, 68), C(160, 108, 54)), "h": 0.8})
            npl = max(3, int(pl / 11))
            for j in range(npl):
                a = (j + 0.6) / npl * pl * 0.96
                ll = max(5.0, pl * 0.3 * (1 - 0.85 * (j / npl) ** 1.2) * (1.1 - 0.5 * t))
                px, py = cx + sa * a, y - ca * a
                for sd in (-1, 1):
                    b = ang + sd * math.radians(rng.uniform(58, 72))
                    base = season(jit(C(58, 94, 36), rng, 0.1, 0.05), jit(mix(C(124, 74, 42), C(158, 118, 64), rng.random() ** 2), rng, 0.12, 0.06))
                    leaf(S, px, py, b, ll, max(3.5, ll * 0.32), base, shape="lance" if ll < 12 else "oblong", serr=0.18 if ll > 12 else 0,
                         nseg=10 if ll > 12 else 6, lr=(1.1, 0.88), rng=rng, h=0.6)
    return S


# ------------------------------------------------------------------ grasses
GRASS = {   # palette (summer, fall) for live / dead / base / seed, width px, count, spread, curl
    "wire": dict(live=(C(118, 132, 84), C(170, 132, 86)), live2=(C(96, 118, 74), C(150, 116, 76)), dead=(C(170, 150, 108), C(150, 128, 98)),
                 base=(C(70, 62, 44), C(86, 66, 46)), tip=(C(166, 168, 124), C(196, 160, 112)), n=120, w=(1.7, 2.5), spread=0.6, curl=0.0016,
                 len=(0.45, 0.85), deadf=0.3),
    "broom": dict(live=(C(104, 128, 86), C(196, 116, 56)), live2=(C(118, 136, 92), C(178, 104, 52)), dead=(C(182, 146, 96), C(206, 150, 92)),
                  base=(C(96, 70, 58), C(110, 70, 44)), tip=(C(160, 162, 116), C(220, 160, 98)), n=70, w=(2.4, 3.4), spread=0.36, curl=0.0008,
                  len=(0.55, 0.97), deadf=0.38),
    "past": dict(live=(C(76, 118, 48), C(170, 150, 92)), live2=(C(92, 132, 56), C(150, 140, 86)), dead=(C(160, 146, 102), C(176, 150, 104)),
                 base=(C(58, 70, 36), C(96, 82, 52)), tip=(C(132, 156, 78), C(200, 180, 122)), n=48, w=(4.5, 6.5), spread=0.55, curl=0.0026,
                 len=(0.5, 0.9), deadf=0.14),
}

def shapes_grass(kind, seed=31):
    rng = R(seed + _sid(kind)); S = []; w, h = CELLS[kind]; P = GRASS[kind]
    cx = w / 2; y0 = h - 3
    items = []
    for i in range(P["n"]):
        dead = rng.random() < P["deadf"]
        x = cx + rng.normal(0, w * 0.035)
        ang = rng.normal(0, P["spread"] * 0.45)
        ln = h * rng.uniform(*P["len"]) * (1 - 0.35 * abs(ang))
        curl = P["curl"] * np.sign(ang + 1e-3) * min(1.0, abs(ang) / (0.5 * P["spread"]) + 0.15) * rng.uniform(0.5, 1.5) * (1.6 if dead else 1)
        items.append((dead, x, ang, ln, curl, rng.uniform(*P["w"]), rng.random()))
    items.sort(key=lambda z: -z[0])   # dead blades behind
    for dead, x, ang, ln, curl, bw, r in items:
        k = "dead" if dead else ("live" if r < 0.5 else "live2")
        mid = season(*[jit(c, rng, 0.08, 0.05) for c in P[k]]); base = season(*P["base"]); tip = season(*[jit(c, rng, 0.06) for c in P["tip"]])
        if dead: tip = season(jit(C(186, 170, 130), rng), jit(C(170, 150, 116), rng))
        def cf(t, mid=mid, base=base, tip=tip):
            out = {}
            for s in ("S", "F"):
                if t < 0.25: out[s] = mix(base[s], mid[s], t / 0.25)
                else: out[s] = mix(mid[s], tip[s], ((t - 0.25) / 0.75) ** 1.6)
            return out
        wob = 0.02 if kind == "wire" else 0.006
        blade(S, x, y0, ang, ln, bw, curl, cf, n=9, h=0.55 + 0.1 * r, wob=wob, rng=rng)
    return S

def shapes_grass_seed(kind, seed=41):
    """Flowering culms: wiregrass narrow panicles, broomsedge culms with sheaths and silky racemes, pasture 2-raceme heads."""
    rng = R(seed + _sid(kind)); S = []; w, h = CELLS[kind]; cx = w / 2; y0 = h - 3
    base = kind.split("_")[0]; P = GRASS[base]
    n = {"wire": 9, "broom": 8, "past": 6}[base]
    for i in range(n):
        x = cx + rng.normal(0, 5); ang = rng.normal(0, 0.12); ln = h * rng.uniform(0.7, 0.97)
        culm = season(jit(P["live"][0], rng, 0.08), jit(P["live"][1], rng, 0.08))
        sp = blade(S, x, y0, ang, ln, 2.2, rng.normal(0, 0.0004), lambda t, c=culm, b=season(*P["base"]): {s: mix(b[s], c[s], min(1, t * 3)) for s in ("S", "F")},
                   n=8, h=0.6, tip=0.55, taper=0.3)
        if base == "wire":       # narrow panicle along the top quarter
            for j in range(16):
                t = 0.72 + 0.27 * j / 16; px, py = sp[int(t * (len(sp) - 1))]
                s = rng.choice((-1, 1)); ll = rng.uniform(5, 11)
                S.append({"l": [(px, py), (px + s * ll * 0.35, py - ll)], "w": 1.3, "c": season(C(150, 138, 110), C(176, 150, 112)), "h": 0.6})
                S.append({"l": [(px + s * ll * 0.35, py - ll), (px + s * ll * 0.5, py - ll - 6)], "w": 0.9, "c": season(C(180, 170, 140), C(200, 180, 140)), "h": 0.6})
        elif base == "broom":    # sheathing spathes with silky white racemes on the upper half
            for j in range(9):
                t = 0.45 + 0.52 * j / 9; px, py = sp[int(t * (len(sp) - 1))]; s = rng.choice((-1, 1))
                ll = rng.uniform(14, 26); a = s * math.radians(rng.uniform(8, 22))
                S.append({"p": [(px, py), (px + math.sin(a) * ll + s * 2.5, py - math.cos(a) * ll), (px + math.sin(a) * ll, py - math.cos(a) * ll - 3), (px - s * 1.0, py - 3)],
                          "c": season(jit(C(84, 108, 64), rng), jit(C(206, 128, 62), rng)), "h": 0.6})
                fx, fy = px + math.sin(a) * ll * 0.8, py - math.cos(a) * ll * 0.8
                for q in range(5):   # silky hairs (white in fall, barely out in summer)
                    b = a + rng.normal(0, 0.5); l2 = rng.uniform(5, 11)
                    S.append({"l": [(fx, fy), (fx + math.sin(b) * l2, fy - math.cos(b) * l2)], "w": 1.1,
                              "c": season(C(96, 116, 74), C(236, 230, 214)), "h": 0.5})
        else:                    # bahia-like pair of racemes
            px, py = sp[-1]
            for s in (-1, 1):
                a = ang + s * 0.35; ll = rng.uniform(26, 40)
                blade(S, px, py, a, ll, 4.0, s * 0.004, lambda t: season(C(104, 104, 70), C(150, 126, 84)), n=4, h=0.6, tip=0.3, taper=0.5)
    return S


# ------------------------------------------------------------------ strips (wrapped on stems / straps)
def shapes_strip(kind, seed=51):
    rng = R(seed + _sid(kind)); S = []; w, h = CELLS[kind]
    if kind == "strap":      # cattail / reed leaf: parallel veins, pale sheath base, browning tip
        n = 24
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            c = mix(C(150, 150, 104), C(98, 124, 70), sstep(0.0, 0.14, t0))
            cf = mix(C(150, 128, 90), C(176, 150, 98), sstep(0.0, 0.14, t0))
            if t0 > 0.86: c = mix(c, C(160, 138, 92), (t0 - 0.86) / 0.14); cf = mix(cf, C(140, 110, 76), (t0 - 0.86) / 0.14)
            wt = w / 2 * (1 if t0 < 0.82 else max(0.08, (1 - t0) / 0.18)); wb = w / 2 * (1 if t1 < 0.82 else max(0.02, (1 - t1) / 0.18))
            ya, yb = h - t0 * h, h - t1 * h
            S.append({"p": [(w / 2 - wt, ya), (w / 2 - wb, yb), (w / 2, yb), (w / 2, ya)], "c": season(_cs(S, c, 1.06), _cs(S, cf, 1.05)), "h": 0.6})
            S.append({"p": [(w / 2, ya), (w / 2, yb), (w / 2 + wb, yb), (w / 2 + wt, ya)], "c": season(_cs(S, c, 0.9), _cs(S, cf, 0.9)), "h": 0.6})
        for k in range(7):
            x = w / 2 + (k - 3) * w / 8.5
            S.append({"l": [(x, h), (x + (w / 2 - x) * 0.85, h * 0.12)], "w": 0.8, "c": season(C(120, 140, 90), C(166, 140, 96)), "h": 0.75})
    elif kind in ("culm", "petiole", "cane", "bark"):
        pal = {"culm": (C(150, 146, 96), C(176, 152, 104)), "petiole": (C(92, 110, 70), C(92, 110, 70)),
               "cane": (C(110, 74, 66), C(110, 74, 66)), "bark": (C(128, 124, 114), C(128, 124, 114))}[kind]
        S.append({"p": [(0, 0), (w, 0), (w, h), (0, h)], "c": season(*pal), "h": 0.5})
    return S


# ------------------------------------------------------------------ shrub / bramble leaf clusters
def _twigs(rng, w, h, n_side, main_len, side_len, wob, spread=(0.4, 1.0)):
    """Main twig from the bottom centre plus side twigs; returns list of spines (px)."""
    cx = w / 2
    sp = _spine(cx + rng.normal(0, 6), h - 3, rng.normal(0, 0.12), h * main_len, rng.normal(0, 0.0015), 12, wob, rng)
    tw = [sp]
    for b in range(n_side):
        i = int(rng.uniform(0.12, 0.75) * (len(sp) - 1)); a = math.atan2(sp[-1][0] - sp[0][0], sp[0][1] - sp[-1][1]) + (1 if b % 2 else -1) * rng.uniform(*spread)
        tw.append(_spine(*sp[i], a, h * rng.uniform(*side_len) * (1 - 0.4 * i / len(sp)), rng.normal(0, 0.003), 7, wob, rng))
    return tw

def _along(tw, t):
    k = t * (len(tw) - 1); i = min(int(k), len(tw) - 2); f = k - i
    return tw[i] * (1 - f) + tw[i + 1] * f, tw[i + 1] - tw[i]

def shapes_cluster(kind, seed=61):
    rng = R(seed + {"wm1": 1, "wm2": 2, "yp1": 3, "yp2": 4, "bb1": 5, "bb2": 6}[kind]); S = []; w, h = CELLS[kind]
    if kind.startswith("wm"):    # wax myrtle: spiralled narrow oblanceolate leaves crowded toward the twig tips, waxy berries
        tw = _twigs(rng, w, h, 4 if kind == "wm1" else 3, 0.9, (0.35, 0.55), 0.02)
        for k, s in enumerate(tw): S.append({"l": [tuple(p) for p in s], "w": 3.2 if k == 0 else 2.2, "c": C(118, 110, 94), "h": 0.7})
        leaves = []
        for k, s in enumerate(tw):
            nl = 30 if k == 0 else 16
            for j in range(nl):
                t = 0.1 + 0.9 * (j / nl) ** 0.8; p, d = _along(s, t)
                a0 = math.atan2(d[0], -d[1])
                a = a0 + (1 if j % 2 else -1) * rng.uniform(0.35, 0.85) + rng.normal(0, 0.15)
                L = rng.uniform(40, 62) * (1 - 0.3 * t); W = L * rng.uniform(0.17, 0.25) * rng.uniform(0.6, 1)
                c = jit(C(80, 100, 44), rng, 0.1, 0.06) if rng.random() > 0.3 else jit(C(106, 118, 54), rng, 0.08)
                leaves.append((t + rng.normal(0, 0.2), p, a, L, W, c))
        for _, p, a, L, W, c in sorted(leaves, key=lambda z: z[0]):
            leaf(S, p[0], p[1], a, L, W, c, shape="oblan", vein=_cs(S, c, 1.22), serr=0.08 if rng.random() < 0.4 else 0, rng=rng)
        for _ in range(4 if kind == "wm1" else 2):   # grey-blue waxy berry clusters on the older wood
            s = tw[rng.integers(len(tw))]; p, _d = _along(s, rng.uniform(0.15, 0.45))
            for q in range(7):
                bx, by = p[0] + rng.normal(0, 4), p[1] + rng.normal(0, 4); r = rng.uniform(2.6, 3.6)
                S.append({"p": [(bx + r * math.cos(k * 0.785), by + r * math.sin(k * 0.785)) for k in range(8)], "c": jit(C(170, 178, 176), rng, 0.08), "h": 0.95})
    elif kind.startswith("yp"):  # yaupon: zigzag grey twiglets densely set with small crenate glossy leaves, red berries
        tw = _twigs(rng, w, h, 7, 0.92, (0.25, 0.5), 0.07, (0.5, 1.2))
        for k, s in enumerate(tw): S.append({"l": [tuple(p) for p in s], "w": 2.8 if k == 0 else 1.8, "c": C(146, 142, 132), "h": 0.7})
        leaves = []
        for k, s in enumerate(tw):
            nl = 26 if k == 0 else 14
            for j in range(nl):
                t = 0.08 + 0.92 * j / nl; p, d = _along(s, t)
                a = math.atan2(d[0], -d[1]) + (1 if j % 2 else -1) * rng.uniform(0.5, 1.2)
                L = rng.uniform(16, 26); W = L * rng.uniform(0.45, 0.62) * rng.uniform(0.6, 1)
                c = jit(C(46, 78, 38), rng, 0.13, 0.05) if rng.random() > 0.22 else jit(C(78, 108, 50), rng, 0.08)
                leaves.append((rng.random(), p, a, L, W, c))
        for _, p, a, L, W, c in sorted(leaves, key=lambda z: z[0]):
            leaf(S, p[0], p[1], a, L, W, c, shape="ellipse", serr=0.12, nseg=12, lr=(1.2, 0.84), vein=_cs(S, c, 1.3), rng=rng)
            if rng.random() < 0.4:   # glossy highlight
                S.append({"l": [(p[0] + math.sin(a) * L * 0.3, p[1] - math.cos(a) * L * 0.3), (p[0] + math.sin(a) * L * 0.62, p[1] - math.cos(a) * L * 0.62)],
                          "w": 1.3, "c": _cs(S, c, 1.8), "h": 0.75})
        for _ in range(8 if kind == "yp1" else 5):
            s = tw[rng.integers(len(tw))]; p, _d = _along(s, rng.uniform(0.1, 0.6))
            for q in range(rng.integers(2, 6)):
                bx, by = p[0] + rng.normal(0, 4), p[1] + rng.normal(0, 4); r = rng.uniform(2.8, 3.6)
                S.append({"p": [(bx + r * math.cos(k * 0.785), by + r * math.sin(k * 0.785)) for k in range(8)], "c": jit(C(198, 34, 28), rng, 0.1), "h": 1.0})
                S.append({"l": [(bx - r * 0.3, by - r * 0.4), (bx, by - r * 0.5)], "w": 1.0, "c": C(240, 150, 140), "h": 1.0})
    else:                        # blackberry: cane with 4-6 compound leaves (3-5 serrate leaflets), a fruit cluster
        sp = _spine(w / 2 + rng.normal(0, 10), h - 3, rng.normal(0, 0.25), h * 0.92, rng.normal(0, 0.003), 10)
        S.append({"l": [tuple(p) for p in sp], "w": 4.5, "c": C(122, 64, 60), "h": 0.75})
        for j in range(22):   # prickles
            p, _d = _along(sp, rng.uniform(0.03, 0.97)); s = rng.choice((-1, 1))
            S.append({"p": [(p[0] - 1.2, p[1]), (p[0] + s * 5.5, p[1] + 2.5), (p[0] + 1.2, p[1] + 2.4)], "c": C(156, 100, 72), "h": 0.8})
        nleaf = 5 if kind == "bb1" else 6
        for k in range(nleaf):
            t = 0.12 + 0.86 * k / nleaf; p, d = _along(sp, t)
            a = math.atan2(d[0], -d[1]) + (1 if k % 2 else -1) * rng.uniform(0.55, 1.1) + rng.normal(0, 0.12)
            pl = rng.uniform(14, 26); q = (p[0] + math.sin(a) * pl, p[1] - math.cos(a) * pl)
            S.append({"l": [tuple(p), q], "w": 2.2, "c": C(110, 80, 60), "h": 0.7})
            nlt = 5 if rng.random() < 0.5 else 3
            base = jit(C(58, 98, 42), rng, 0.1, 0.05)
            if rng.random() < 0.25: base = mix(base, C(124, 70, 50), 0.45)    # old reddened leaf
            sc = rng.uniform(0.85, 1.1)
            for m in range(nlt):
                off = (m - (nlt - 1) / 2) * (0.8 if nlt == 3 else 0.6)
                L = rng.uniform(42, 56) * sc * (1 - 0.2 * abs(off)); W = L * rng.uniform(0.55, 0.66)
                leaf(S, q[0], q[1], a + off, L, W, jit(base, rng, 0.05), shape="ovate", serr=0.1, nseg=18, vein=_cs(S, base, 1.35),
                     rng=rng, petiole=3 if m != (nlt - 1) // 2 else 7, pcol=C(110, 80, 60))
        for _ in range(2 if kind == "bb1" else 1):    # fruit cluster: red and black drupelets
            p, _d = _along(sp, rng.uniform(0.55, 0.95))
            for q in range(4):
                bx, by = p[0] + rng.normal(0, 7), p[1] + rng.normal(0, 7); r = rng.uniform(4.5, 6)
                c = C(36, 18, 30) if rng.random() < 0.55 else C(170, 30, 36)
                S.append({"p": [(bx + r * math.cos(k * 0.785), by + r * 1.2 * math.sin(k * 0.785)) for k in range(8)], "c": c, "h": 1.0})
                for d_ in range(5):
                    S.append({"l": [(bx + rng.normal(0, r * 0.4), by + rng.normal(0, r * 0.4))] * 2, "w": 1.5, "c": _cs(S, c, 1.8), "h": 1.0})
    return S


# ------------------------------------------------------------------ spanish moss, cattail head, reed plume
def moss_env(t, kind):
    """Half-width fraction of the moss strand mass at t (0 top attach .. 1 bottom)."""
    t = np.clip(t, 0, 1)
    if kind == "moss_long": return np.clip(0.35 + 0.65 * np.sin(np.pi * np.clip(t * 1.6, 0, 1)) ** 0.5 * (1 - t) ** 0.6, 0.05, 1)
    return np.clip(0.4 + 0.6 * np.sin(np.pi * np.clip(t * 1.3, 0, 1)) ** 0.6 * (1 - t) ** 0.4, 0.05, 1)

def shapes_moss(kind, seed=71):
    rng = R(seed + (1 if kind == "moss_long" else 2)); S = []; w, h = CELLS[kind]; cx = w / 2
    nst = 75 if kind == "moss_long" else 55
    for i in range(nst):
        x0 = cx + rng.normal(0, w * 0.16); y = (rng.uniform(0, 0.1) if rng.random() < 0.55 else rng.uniform(0.05, 0.6)) * h
        L = h * rng.uniform(0.15, 1.0) ** 1.2; amp = rng.uniform(2.0, 6.0); per = rng.uniform(4, 9); ph = rng.uniform(0, 6.28)
        drift = rng.normal(0, 0.08)
        n = int(L / 3); pts = []
        for k in range(n):
            yy = y + k * 3; t = yy / h
            xx = x0 + drift * (yy - y) + amp * math.sin(ph + k * 3 / per * 6.28) * (0.6 + t)
            env = moss_env(t, kind) * (w / 2 - 3)
            xx = cx + np.clip(xx - cx, -env, env)
            pts.append((xx, yy))
        if len(pts) < 3: continue
        dk = rng.random()
        c = jit(C(132, 140, 118), rng, 0.08, 0.03) if dk > 0.4 else jit(C(92, 98, 84), rng, 0.08)
        S.append({"l": pts, "w": rng.uniform(0.9, 1.4), "c": c, "h": 0.5 + 0.4 * dk})
        for b in range(int(L / 40)):   # short side branchlets
            k = rng.integers(len(pts)); px, py = pts[k]; s = rng.choice((-1, 1)); l2 = rng.uniform(6, 16)
            S.append({"l": [(px, py), (px + s * l2 * 0.4, py + l2 * 0.5), (px + s * l2 * 0.5, py + l2)], "w": 1.0, "c": _cs(S, c, 1.05), "h": 0.6})
    return S

def shapes_cathead(seed=81):
    rng = R(seed); S = []; w, h = CELLS["cat_head"]
    # rows 0..60: male spike (thin, straw), 64..256: female head (velvety brown cylinder), wrapped around the stalk
    S.append({"p": [(0, 0), (w, 0), (w, 64), (0, 64)], "c": season(C(150, 132, 92), C(138, 120, 86)), "h": 0.5})
    S.append({"p": [(0, 64), (w, 64), (w, 256), (0, 256)], "c": season(C(98, 62, 36), C(110, 82, 60)), "h": 0.5})
    for i in range(260):
        y = rng.uniform(66, 254); x = rng.uniform(0, w)
        S.append({"l": [(x, y), (x + rng.uniform(-3, 3), y + rng.uniform(3, 7))], "w": 2.0,
                  "c": season(jit(C(86, 54, 30), rng, 0.15), jit(C(140, 116, 92), rng, 0.15)), "h": 0.6})
    return S

def shapes_plume(seed=91):
    rng = R(seed); S = []; w, h = CELLS["plume"]; cx = w / 2
    sp = _spine(cx, h - 2, 0.05, h * 0.96, 0.0006, 10)
    S.append({"l": [tuple(p) for p in sp], "w": 2.0, "c": season(C(150, 130, 100), C(160, 140, 104)), "h": 0.7})
    for j in range(60):
        t = 0.05 + 0.92 * j / 60; p = sp[int(t * (len(sp) - 1))]; s = rng.choice((-1, 1))
        ln = (w / 2 - 6) * math.sin(math.pi * (0.2 + 0.8 * t)) ** 0.6 * rng.uniform(0.6, 1.0)
        a = s * rng.uniform(0.25, 0.7); b2 = _spine(p[0], p[1], a, ln, s * rng.uniform(0.002, 0.01), 4)
        S.append({"l": [tuple(q) for q in b2], "w": 1.0, "c": season(C(130, 110, 96), C(150, 130, 108)), "h": 0.6})
        for q in b2[1:]:
            for _ in range(3):
                x, y = q[0] + rng.normal(0, 2.5), q[1] + rng.normal(0, 2.5); r = rng.uniform(1.6, 2.8)
                c = season(jit(C(138, 108, 104), rng, 0.12, 0.08), jit(C(186, 168, 140), rng, 0.1))
                S.append({"p": [(x, y - r * 1.6), (x + r, y), (x, y + r * 1.6), (x - r, y)], "c": c, "h": 0.6})
    return S


# ------------------------------------------------------------------ ground patches
PATCH = {"litter": dict(size=2.9, seed=101, aspect=1.15), "straw": dict(size=3.0, seed=102, aspect=1.22)}

def patch_outline(kind, th):
    """Outer radius (m) of the patch's opaque litter at angle th: the mesh rim follows it, the texture feathers to it."""
    p = PATCH[kind]; th = np.asarray(th, float)
    def raw(t):   # elongated ellipse (long axis = X) x lobes (2, 3, 5, 8-fold) -> irregular kidney / lobed outline
        e = 1.0 / np.sqrt(np.cos(t) ** 2 + (p["aspect"] * np.sin(t)) ** 2)
        s_ = p["seed"]
        return e * (1 + 0.13 * np.sin(2 * t + s_) + 0.10 * np.sin(3 * t + 1.7 * s_) + 0.05 * np.sin(5 * t + 0.3 * s_) + 0.03 * np.sin(8 * t + 2.1))
    mx = raw(np.linspace(0, 2 * np.pi, 721)).max()
    return 0.48 * p["size"] * raw(th) / mx

def shapes_ground(kind):
    p = PATCH[kind]; rng = R(p["seed"]); S = []; w, h = CELLS[kind]; size = p["size"]; px = w / size
    def inside(x, y):   # px -> (radial fraction of the outline)
        dx, dy = (x - w / 2) / px, (y - h / 2) / px
        return math.hypot(dx, dy) / float(patch_outline(kind, math.atan2(dy, dx)))
    layers = 4
    if kind == "straw":     # longleaf pine straw: 3-needle fascicles 20-40 cm, fresh orange-brown on top, grey-brown below
        for L in range(layers):
            n = [1250, 1150, 1000, 800][L]; f = 0.66 + 0.34 * L / (layers - 1)
            for i in range(n):
                x, y = rng.uniform(0, w), rng.uniform(0, h); q = inside(x, y)
                if q > 1.0 or rng.random() < sstep(0.4, 1.0, q) ** 0.7: continue
                a = rng.uniform(0, math.pi * 2); ln = rng.uniform(0.18, 0.4) * px
                zone = float(fbm(x / 140.0, y / 140.0, 2, p["seed"] + 7))      # patch-scale fresh vs weathered zones
                if L < 1 or rng.random() < 0.28 + 0.35 * zone:                  # weathered: grey-brown to ash
                    c0 = jit(rng.choice([C(138, 118, 94), C(150, 132, 106), C(116, 98, 78), C(128, 106, 82)]), rng, 0.1, 0.04)
                else:                                                            # fresh: orange-tan, tan, pale straw, a little russet
                    c0 = jit(rng.choice([C(176, 124, 72), C(164, 132, 92), C(186, 148, 98), C(150, 102, 62), C(170, 138, 100)]), rng, 0.1, 0.05)
                c = _cs(S, c0, f)
                for k in range(3):   # fascicle: three needles from a dark sheath, slightly diverging
                    b = a + rng.normal(0, 0.06); cu = rng.normal(0, 0.0015)
                    sp = _spine(x, y, b, ln * rng.uniform(0.85, 1.0), cu, 5)
                    S.append({"l": [tuple(q_) for q_ in sp], "w": rng.uniform(0.9, 1.3), "c": _cs(S, c, rng.uniform(0.9, 1.08)), "h": 0.3 + 0.2 * L})
                S.append({"l": [(x, y), (x + math.sin(a) * 4, y - math.cos(a) * 4)], "w": 2.0, "c": C(70, 48, 30), "h": 0.3 + 0.2 * L})
        for i in range(6):   # a few cone scales / twig bits
            x, y = rng.uniform(w * 0.2, w * 0.8), rng.uniform(h * 0.2, h * 0.8)
            if inside(x, y) > 0.55: continue
            a = rng.uniform(0, 6.28); ln = rng.uniform(25, 60)
            S.append({"l": [(x, y), (x + math.sin(a) * ln, y - math.cos(a) * ln)], "w": 3.0, "c": C(92, 70, 52), "h": 0.9})
    else:                   # bottomland leaf litter: water/laurel oak, southern red oak (lobed), sweetgum stars, gumballs, twigs
        for L in range(layers):
            n = [430, 400, 350, 260][L]; f = 0.72 + 0.28 * L / (layers - 1)
            for i in range(n):
                x, y = rng.uniform(0, w), rng.uniform(0, h); q = inside(x, y)
                if q > 1.0 or rng.random() < sstep(0.4, 1.0, q) ** 0.7: continue
                a = rng.uniform(0, 6.28); kind_ = rng.random()
                if kind_ < 0.55:     # water / laurel oak: spatulate-elliptic, 6-10 cm
                    c = jit(rng.choice([C(150, 104, 60), C(124, 86, 52), C(164, 126, 80), C(104, 76, 50), C(126, 114, 96), C(172, 148, 104)]), rng, 0.1, 0.05)
                    Ll = rng.uniform(0.06, 0.1) * px
                    leaf(S, x, y, a, Ll, Ll * rng.uniform(0.3, 0.45), _cs(S, c, f), shape="oblan", vein=_cs(S, c, f * 0.8), h=0.2 + 0.2 * L, rng=rng)
                elif kind_ < 0.75:   # sweetgum star: 5 pointed lobes, russet / burgundy / yellow
                    c = jit(rng.choice([C(116, 70, 48), C(100, 66, 50), C(140, 108, 64), C(114, 84, 56), C(126, 94, 60)]), rng, 0.1, 0.05)
                    r0 = rng.uniform(0.05, 0.07) * px
                    S.append({"p": [(x + math.sin(a + k * 1.2566) * r0 * 0.42, y - math.cos(a + k * 1.2566) * r0 * 0.42) for k in range(5)],
                              "c": _cs(S, c, f * 0.97), "h": 0.2 + 0.2 * L})
                    for k in range(5):
                        b = a + k * 1.2566 + rng.normal(0, 0.08)
                        leaf(S, x, y, b, r0 * (0.8 if k in (2, 3) else 1.0), r0 * 0.72, _cs(S, c, f), shape="ovate", serr=0.05, lr=(1.04, 0.94), nseg=10, h=0.2 + 0.2 * L, rng=rng)
                    S.append({"l": [(x, y), (x + math.sin(a + 3.14) * r0 * 0.5, y - math.cos(a + 3.14) * r0 * 0.5)], "w": 1.2, "c": _cs(S, c, 0.7), "h": 0.3})
                else:                # southern red oak: lobed (3 bristle-tipped lobes, approximated by 3 lance lobes + body)
                    c = jit(rng.choice([C(128, 82, 50), C(96, 66, 44), C(150, 108, 66)]), rng, 0.1, 0.05)
                    Ll = rng.uniform(0.08, 0.13) * px
                    leaf(S, x, y, a, Ll, Ll * 0.3, _cs(S, c, f), shape="lance", h=0.2 + 0.2 * L, vein=_cs(S, c, f * 0.75), rng=rng)
                    for s in (-1, 1):
                        bx, by = x + math.sin(a) * Ll * 0.55, y - math.cos(a) * Ll * 0.55
                        leaf(S, bx, by, a + s * 1.0, Ll * 0.45, Ll * 0.16, _cs(S, c, f * 0.96), shape="lance", nseg=8, h=0.2 + 0.2 * L, rng=rng)
        for i in range(40):   # sweetgum gumballs and twigs (core only)
            x, y = rng.uniform(w * 0.15, w * 0.85), rng.uniform(h * 0.15, h * 0.85)
            if inside(x, y) > 0.55 or len([1 for s_ in S if s_.get("h") in (0.9, 1.0)]) >= 14: continue
            if rng.random() < 0.6:
                r = rng.uniform(5, 7)
                S.append({"p": [(x + r * math.cos(k * 0.52) * (1 + 0.2 * (k % 2)), y + r * math.sin(k * 0.52) * (1 + 0.2 * (k % 2))) for k in range(12)], "c": C(70, 52, 36), "h": 1.0})
            else:
                a = rng.uniform(0, 6.28); ln = rng.uniform(30, 80)
                S.append({"l": [(x, y), (x + math.sin(a) * ln, y - math.cos(a) * ln)], "w": 2.5, "c": C(84, 64, 46), "h": 0.9})
    return S


SHAPES = {
    "palm": lambda: shapes_palm(False), "palm_dead": lambda: shapes_palm(True),
    "fern_cin": shapes_fern_cin, "fern_fert": shapes_fern_fert, "bracken": shapes_bracken,
    "wire": lambda: shapes_grass("wire"), "broom": lambda: shapes_grass("broom"), "past": lambda: shapes_grass("past"),
    "wire_seed": lambda: shapes_grass_seed("wire_seed"), "broom_seed": lambda: shapes_grass_seed("broom_seed"), "past_seed": lambda: shapes_grass_seed("past_seed"),
    "strap": lambda: shapes_strip("strap"), "culm": lambda: shapes_strip("culm"), "petiole": lambda: shapes_strip("petiole"),
    "cane": lambda: shapes_strip("cane"), "bark": lambda: shapes_strip("bark"),
    "wm1": lambda: shapes_cluster("wm1"), "wm2": lambda: shapes_cluster("wm2"), "yp1": lambda: shapes_cluster("yp1"),
    "yp2": lambda: shapes_cluster("yp2"), "bb1": lambda: shapes_cluster("bb1"), "bb2": lambda: shapes_cluster("bb2"),
    "moss_long": lambda: shapes_moss("moss_long"), "moss_short": lambda: shapes_moss("moss_short"),
    "cat_head": shapes_cathead, "plume": shapes_plume,
    "litter": lambda: shapes_ground("litter"), "straw": lambda: shapes_ground("straw"),
}
_SHAPE_CACHE = {}
def shapes(name):
    if name not in _SHAPE_CACHE: _SHAPE_CACHE[name] = [s for s in SHAPES[name]() if s is not None]
    return _SHAPE_CACHE[name]


def kdop(name, k=8, margin=1.5, region=None):
    """Alpha-trimmed card outline: the k-DOP (k directions) around every shape point of a cell, clipped to the cell.
    Returns (k, 2) cell px, CCW in image space. region=(x0, y0, x1, y1) limits to shapes inside."""
    pts = np.array([p for s in shapes(name) for p in (s.get("p") or s.get("l"))], float)
    if region is not None:
        x0, y0, x1, y1 = region; pts = pts[(pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    w, h = CELLS[name]
    ang = np.arange(k) * 2 * np.pi / k
    dirs = np.c_[np.cos(ang), np.sin(ang)]
    d = (pts @ dirs.T).max(0) + margin
    out = []
    for i in range(k):
        j = (i + 1) % k
        A = np.array([dirs[i], dirs[j]]); b = np.array([d[i], d[j]])
        out.append(np.linalg.solve(A, b))
    out = np.array(out); out[:, 0] = np.clip(out[:, 0], 0, w); out[:, 1] = np.clip(out[:, 1], 0, h)
    return out


# =================================================================== painting
ROUGH = {"palm": 0.62, "palm_dead": 0.88, "yp1": 0.58, "yp2": 0.58, "wm1": 0.75, "wm2": 0.75, "bb1": 0.7, "bb2": 0.7,
         "moss_long": 0.92, "moss_short": 0.92, "litter": 0.9, "straw": 0.85, "bark": 0.88, "cane": 0.6, "petiole": 0.55,
         "strap": 0.65, "culm": 0.6, "cat_head": 0.95, "plume": 0.9}
NSTR = {"palm": 3.0, "palm_dead": 3.0, "litter": 5.0, "straw": 4.0, "bark": 3.0, "bracken": 2.0, "fern_cin": 2.0}

def _ss(name):
    w, h = CELLS[name]
    return 2 if w * h >= 512 * 384 else 3

def paint_cell(name, key="S"):
    """Rasterise a cell's shapes (supersampled, premultiplied box filter). Returns rgb (h,w,3), a (h,w), hgt (h,w) in 0..1."""
    from PIL import Image, ImageDraw
    w, h = CELLS[name]; ss = _ss(name); W, H = w * ss, h * ss
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0)); hg = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img); dh = ImageDraw.Draw(hg)
    for s in shapes(name):
        c = s["c"]
        if isinstance(c, dict): c = c[key]
        fill = tuple(int(np.clip(v, 0, 1) * 255 + 0.5) for v in c) + (255,); hv = int(np.clip(s["h"], 0, 1) * 255)
        if "p" in s:
            pts = [(x * ss, y * ss) for x, y in s["p"]]
            if len(pts) >= 3: d.polygon(pts, fill=fill); dh.polygon(pts, fill=hv)
        else:
            pts = [(x * ss, y * ss) for x, y in s["l"]]; wd = max(1, int(round(s["w"] * ss)))
            d.line(pts, fill=fill, width=wd, joint="curve"); dh.line(pts, fill=hv, width=wd)
    a = np.asarray(img, np.float64) / 255.0; hh = np.asarray(hg, np.float64) / 255.0
    A = a[..., 3]; pm = a[..., :3] * A[..., None]
    def box(x): return x.reshape(h, ss, w, ss, *x.shape[2:]).mean((1, 3))
    A1 = box(A); rgb = box(pm) / np.maximum(A1, 1e-6)[..., None]; hgt = box(hh * A) / np.maximum(A1, 1e-6)
    yy, xx = np.mgrid[0:h, 0:w]
    sid = _sid(name)
    if name in ("litter", "straw"):   # duff / soil base layer under the litter, feathered to the patch outline
        size = PATCH[name]["size"]; px = w / size
        dx, dy = (xx - w / 2) / px, (yy - h / 2) / px
        q = np.hypot(dx, dy) / patch_outline(name, np.arctan2(dy, dx))
        n1 = fbm(xx / 18.0, yy / 18.0, 4, sid); n2 = fbm(xx / 4.0, yy / 4.0, 2, sid + 5)
        base = np.dstack([0.29 + 0.04 * n1, 0.23 + 0.03 * n1, 0.165 + 0.02 * n1]) * (1 + 0.15 * n2[..., None])
        if name == "straw": base = base * np.array([1.42, 1.42, 1.4])
        ab = np.clip(1 - sstep(0.3, 0.62, q + 0.25 * n1), 0, 1)
        rgb = rgb * A1[..., None] + base * (1 - A1[..., None]) * 0.94
        hgt = hgt * A1 + 0.1 * (1 - A1)
        A1 = np.maximum(A1 * (1 - sstep(0.9, 1.0, q)), ab)
    if name in ("bark", "cane", "petiole", "culm"): rgb, hgt = _strip_fx(name, rgb, hgt, xx, yy, key)
    # mottling: low-frequency tone, fine speckle
    lf = fbm(xx / 40.0, yy / 40.0, 3, sid + 1); hf = vnoise(xx / 1.7, yy / 1.7, sid + 2)
    rgb = rgb * (1 + 0.07 * lf[..., None] + 0.035 * hf[..., None])
    return np.clip(rgb, 0, 1), np.clip(A1, 0, 1), hgt


def _strip_fx(name, rgb, hgt, xx, yy, key):
    """Procedural detail on the wrapped stem strips (u = around, v = along, base at the bottom)."""
    w, h = CELLS[name]; t = 1 - yy / h; sid = _sid(name)
    streak = fbm(xx / 3.0, yy / 40.0, 3, sid)
    if name == "bark":       # smooth grey shrub bark: fine vertical streaks, pale lichen blotches, lenticels, darker base
        lich = fbm(xx / 9.0, yy / 14.0, 4, sid + 3); lic = sstep(0.18, 0.4, lich)
        base = np.dstack([0.36 + 0.05 * streak, 0.35 + 0.05 * streak, 0.32 + 0.045 * streak])
        base = base * (1 - lic[..., None]) + np.array([0.56, 0.58, 0.51]) * lic[..., None]
        dk = sstep(0.18, 0.4, fbm(xx / 5.0, yy / 7.0, 3, sid + 9)); base = base * (1 - 0.25 * dk[..., None])
        lent = (vnoise(xx / 2.0, yy / 1.0, sid + 4) > 0.82); base[lent] *= 0.72
        base = base * (0.72 + 0.28 * sstep(0.0, 0.2, t))[..., None]
        return base, 0.5 + 0.25 * streak + 0.2 * lic
    if name == "cane":       # bramble cane: purple-red over green, whitish bloom, prickle bases
        g = sstep(0.3, 0.9, fbm(xx / 12.0, yy / 30.0, 3, sid))
        base = np.array([0.46, 0.25, 0.23]) * (1 - g[..., None]) + np.array([0.36, 0.40, 0.22]) * g[..., None]
        base = base * (1 + 0.08 * streak[..., None]) + 0.05 * sstep(0.3, 0.7, fbm(xx / 4.0, yy / 4.0, 2, sid + 2))[..., None]
        pr = vnoise(xx / 3.0, yy / 6.0, sid + 5) > 0.86; base[pr] = np.array([0.62, 0.42, 0.30])
        return base, 0.5 + 0.2 * streak + 0.3 * pr
    if name == "petiole":    # smooth palmetto petiole: green with paler lines, browner dry base
        lines = 0.5 + 0.5 * np.sin(xx / w * 2 * np.pi * 5 + 0.6 * streak)
        base = np.array([0.36, 0.43, 0.28]) * (0.92 + 0.12 * lines[..., None]) * (1 + 0.05 * streak[..., None])
        brown = sstep(0.12, 0.0, t)[..., None]
        base = base * (1 - brown) + np.array([0.42, 0.33, 0.22]) * brown
        return base, 0.5 + 0.2 * lines
    # culm: grass/reed stem, nodes every ~85 px, sheath sections lighter at the top
    seg = (yy % 86) / 86.0; node = (seg > 0.95)
    S_ = np.array([0.55, 0.56, 0.36]) if key == "S" else np.array([0.68, 0.58, 0.40])
    base = S_ * (0.88 + 0.18 * seg[..., None]) * (1 + 0.06 * streak[..., None])
    base[node] = base[node] * 0.55
    base = base * (0.7 + 0.3 * sstep(0.0, 0.12, t))[..., None]
    return base, 0.5 + 0.15 * streak - 0.3 * node


def _blur(x, r):
    """Separable box blur (3 passes ~ gaussian), wrap-free (edge clamp)."""
    if r < 1: return x
    for _ in range(3):
        for ax in (0, 1):
            pad = [(0, 0)] * x.ndim; pad[ax] = (r, r)
            xp = np.pad(x, pad, mode="edge"); cs = np.cumsum(xp, axis=ax, dtype=np.float64)
            cs = np.concatenate([np.zeros_like(np.take(cs, [0], axis=ax)), cs], axis=ax)
            n = x.shape[ax]
            x = (np.take(cs, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(cs, np.arange(0, n), axis=ax)) / (2 * r + 1)
    return x


def _fill_transparent(rgb, a, thr=0.02):
    """Push-pull: give fully transparent texels the colour of the nearest opaque ones (no dark mip fringes), blocky far away."""
    levels = [(rgb * a[..., None], a)]
    while min(levels[-1][1].shape) > 8:
        c, w = levels[-1]; h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        c = c[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, 3).sum((1, 3)); w = w[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).sum((1, 3))
        levels.append((c, w))
    fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for c, w in reversed(levels[:-1]):
        up = np.repeat(np.repeat(fill, 2, 0), 2, 1)
        up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), mode="edge")
        own = c / np.maximum(w, 1e-6)[..., None]
        k = np.clip(w / 0.5, 0, 1)[..., None]
        fill = own * k + up * (1 - k)
    out = rgb.copy(); m = a < thr; out[m] = fill[m]
    return out


def _save_png(path, rgb, a):
    from PIL import Image
    arr = np.dstack([np.clip(rgb, 0, 1), np.clip(a, 0, 1)])
    Image.fromarray((arr * 255 + 0.5).astype(np.uint8), "RGBA").save(path, optimize=True)


def paint_atlas(keys=("S", "F")):
    """Paint every cell. Returns dict key -> (rgb, a) atlases and the shared height / roughness maps."""
    out = {k: (np.zeros((TEX, TEX, 3)), np.zeros((TEX, TEX))) for k in keys}
    hgt = np.full((TEX, TEX), 0.5); rough = np.full((TEX, TEX), 0.8); nstr = np.ones((TEX, TEX))
    for name in CELLS:
        if name.startswith("imp"):    # impostor albedo already carries the baked COL darkening: no extra occlusion, flat normal
            x, y, w, h = LAYOUT[name]; hgt[y:y + h, x:x + w] = 1.0; continue
        x, y, w, h = LAYOUT[name]
        for k in keys:
            if k == "F" and name not in SEASONAL: continue
            rgb, a, hh = paint_cell(name, k)
            out[k][0][y:y + h, x:x + w] = rgb; out[k][1][y:y + h, x:x + w] = a
            if k == "S":
                hgt[y:y + h, x:x + w] = hh * a + 0.5 * (1 - a); rough[y:y + h, x:x + w] = ROUGH.get(name, 0.78)
                nstr[y:y + h, x:x + w] = NSTR.get(name, 1.5)
    return out, hgt, rough, nstr


def write_maps(out_dir, atl, hgt, rough, nstr):
    from PIL import Image
    files = []
    for k, fn in (("S", BC), ("F", BC_FALL)):
        if k not in atl: continue
        rgb, a = atl[k]
        _save_png(os.path.join(out_dir, fn), _fill_transparent(rgb, a), a); files.append(fn)
    # normal map (1024, OpenGL +Y up) from the painted height, per-cell strength
    hs = hgt.reshape(1024, 2, 1024, 2).mean((1, 3)); st = nstr.reshape(1024, 2, 1024, 2).mean((1, 3))
    hs = _blur(hs, 1)
    dx = (np.roll(hs, -1, 1) - np.roll(hs, 1, 1)) * 0.5 * st; dy = (np.roll(hs, -1, 0) - np.roll(hs, 1, 0)) * 0.5 * st
    n = np.dstack([-dx, dy, np.ones_like(hs)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray(((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8), "RGB").save(os.path.join(out_dir, NRM), quality=88, optimize=True, subsampling=0)
    files.append(NRM)
    # ORM 512: R occlusion from the height (lower layers / overlaps darker), G roughness, B metal 0
    h4 = hgt.reshape(512, 4, 512, 4).mean((1, 3)); r4 = rough.reshape(512, 4, 512, 4).mean((1, 3))
    occ = np.clip(0.55 + 0.6 * (h4 - _blur(h4, 3)) + 0.45 * h4, 0.45, 1.0)
    orm = np.dstack([occ, r4, np.zeros_like(occ)])
    Image.fromarray((orm * 255 + 0.5).astype(np.uint8), "RGB").save(os.path.join(out_dir, ORM), quality=90, optimize=True)
    files.append(ORM)
    return files


# =================================================================== geometry toolkit
UP = np.array([0.0, 1.0, 0.0])

def nrm(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def rot(axis, ang):
    """Rotation matrix (3x3) about a unit axis."""
    a = nrm(axis); c, s = math.cos(ang), math.sin(ang); x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])

def dir_from(yaw, tilt):
    """Unit vector tilted `tilt` rad from +Y toward azimuth `yaw` (0 = +X, pi/2 = +Z)."""
    return np.array([math.sin(tilt) * math.cos(yaw), math.cos(tilt), math.sin(tilt) * math.sin(yaw)])

def horiz_perp(d, yaw=0.0):
    """Horizontal unit vector perpendicular to d (falls back to the yaw direction)."""
    v = np.cross(UP, d)
    if np.linalg.norm(v) < 1e-4: v = np.array([-math.sin(yaw), 0, math.cos(yaw)])
    return nrm(v)

def arclen(P):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return L, L / max(L[-1], 1e-9)

_ENV = {}
def envelope(name, nb=24, margin=2.0):
    """Half-width (px) of a cell's painted content in nb bands from the bottom (t=0) to the top (t=1) of the cell,
    measured from the cell's centre line. Used to alpha-trim ribbons."""
    if (name, nb) in _ENV: return _ENV[(name, nb)]
    w, h = CELLS[name]; hw = np.zeros(nb + 1)
    pts = np.array([p for s_ in shapes(name) for p in (s_.get("p") or s_.get("l"))], float)
    wd = np.array([s_.get("w", 0) / 2 for s_ in shapes(name) for p in (s_.get("p") or s_.get("l"))], float)
    t = np.clip(1 - pts[:, 1] / h, 0, 1); a = np.abs(pts[:, 0] - w / 2) + wd
    b = np.clip(np.round(t * nb).astype(int), 0, nb)
    np.maximum.at(hw, b, a)
    for k in (np.maximum.accumulate, ):   # widen by the neighbours so straight edges between samples contain the shapes
        pass
    hw2 = hw.copy(); hw2[1:] = np.maximum(hw2[1:], hw[:-1]); hw2[:-1] = np.maximum(hw2[:-1], hw[1:])
    out = np.clip(hw2 + margin, 1.5, w / 2)
    _ENV[(name, nb)] = out
    return out

def env_at(name, t, nb=24):
    e = envelope(name, nb); return np.interp(np.clip(t, 0, 1), np.linspace(0, 1, nb + 1), e)


def part(P, UV, I, mat, wind, kb=0.7, tint=None, hull=True):
    """A piece of a plant: positions, atlas UVs, triangles, _WIND (n,4); kb = normal bend toward the hull (0 = own normals)."""
    m = Mesh(np.asarray(P, float), np.zeros((len(P), 3)), np.asarray(UV, float), np.asarray(I, np.int64), mat)
    m.WIND = np.clip(np.asarray(wind, float), 0, 1); m.kb = kb; m.tint = tint; m.orient = hull
    return m

def wind_arr(n, r, g, b, a):
    W = np.zeros((n, 4)); W[:, 0] = r; W[:, 1] = g; W[:, 2] = b; W[:, 3] = a; return W


def ribbon(cell, spine, side, width, v01=(0.0, 1.0), fold=0.0, fdir=None, mat=None, wind=None, kb=0.7, u_scale=None, tint=None):
    """Strip along `spine` (n,3). side (n,3) unit across, width (n,) full width (m). The cell's centre column maps to the
    spine, its height range v01 (0 = cell bottom, 1 = top) runs along the arc length, and u follows the width with
    u_scale m per px (default: the widest point fills the cell). fold > 0: a centre vertex pushed along fdir by
    fold * half width (V-shaped section). wind: callable(t (n,), across (n,)) -> (n,4)."""
    spine = np.asarray(spine, float); n = len(spine); _, t = arclen(spine)
    w_, h_ = CELLS[cell]
    if u_scale is None: u_scale = np.max(width) / (2 * env_at(cell, v01[0] + (v01[1] - v01[0]) * t).max())
    hw_px = width / 2 / u_scale
    vpx = h_ * (1 - (v01[0] + (v01[1] - v01[0]) * t))
    cols = [-1, 0, 1] if fold else [-1, 1]
    P, UV, A = [], [], []
    for i in range(n):
        for c in cols:
            off = side[i] * c * width[i] / 2
            if c == 0 and fold: off = (fdir[i] if fdir is not None else 0) * fold * width[i] / 2
            P.append(spine[i] + off); UV.append((w_ / 2 + c * hw_px[i], vpx[i])); A.append(abs(c))
    k = len(cols); I = []
    for i in range(n - 1):
        for j in range(k - 1):
            a0, a1, b0, b1 = i * k + j, i * k + j + 1, (i + 1) * k + j, (i + 1) * k + j + 1
            I += [(a0, a1, b1), (a0, b1, b0)]
    P = np.array(P); UV = np.array(UV); A = np.array(A, float)
    tt = np.repeat(t, k)
    W = wind(tt, A) if wind is not None else wind_arr(len(P), 0, 0, 0, 1)
    return part(P, cuv(cell, UV[:, 0], UV[:, 1]), I, mat, W, kb, tint)


def stalk(cell, path, radius, sides, mat, wind, v01=(0.0, 1.0), u01=(0.0, 1.0), cap=False, tint=None):
    """Tube along path (n,3) with per-point radius; u wraps across the cell (u01 of its width), v runs along (v01)."""
    from core import _frames
    path = np.asarray(path, float); n = len(path); _, tg, Ns, Bs = _frames(path); _, t = arclen(path)
    rad = np.broadcast_to(np.asarray(radius, float), (n,))
    w_, h_ = CELLS[cell]
    P, UV = [], []
    for i in range(n):
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            P.append(path[i] + (Ns[i] * math.cos(a) + Bs[i] * math.sin(a)) * rad[i])
            UV.append((w_ * (u01[0] + (u01[1] - u01[0]) * k / sides), h_ * (1 - (v01[0] + (v01[1] - v01[0]) * t[i]))))
    I = []; Wd = sides + 1
    for i in range(n - 1):
        for k in range(sides):
            a, b, c, d = i * Wd + k, i * Wd + k + 1, (i + 1) * Wd + k, (i + 1) * Wd + k + 1
            I += [(a, d, b), (a, c, d)]
    P = np.array(P); UV = np.array(UV); tt = np.repeat(t, Wd)
    if cap:   # flat end cap at the far end (centre vertex)
        c0 = len(P); P = np.vstack([P, path[-1:]]); UV = np.vstack([UV, [[w_ / 2, h_ * (1 - v01[1])]]]); tt = np.r_[tt, 1.0]
        for k in range(sides): I.append(((n - 1) * Wd + k, (n - 1) * Wd + k + 1, c0))
    m = part(P, cuv(cell, UV[:, 0], UV[:, 1]), I, mat, wind(tt), 0.0, tint, hull=False)
    # own smooth normals: radial from the path
    idx = np.minimum(np.arange(len(P)) // Wd, n - 1)
    m.N0 = nrm(P - path[idx]); m.N0[np.linalg.norm(P - path[idx], axis=1) < 1e-9] = tg[-1]
    return m


def card(cell, poly_px, anchor_px, origin, up, right, scale, mat, wind, kb=0.7, cup=0.0, tint=None):
    """Flat alpha-trimmed card: the cell polygon poly_px (k,2), with the cell pixel anchor_px placed at world origin;
    cell -y maps to `up`, +x to `right`, scale m per px. cup bends the card (m at the far edge) along its normal."""
    poly = np.asarray(poly_px, float); k = len(poly)
    a = np.asarray(anchor_px, float)
    dx = (poly[:, 0] - a[0]) * scale; dy = (a[1] - poly[:, 1]) * scale
    nn = nrm(np.cross(right, up))
    r2 = (dx ** 2 + 0.5 * dy ** 2); r2 = r2 / max(r2.max(), 1e-9)
    P = origin + np.outer(dx, right) + np.outer(dy, up) + np.outer(cup * r2, nn)
    I = [(0, i, i + 1) for i in range(1, k - 1)]
    tt = np.clip(np.hypot(dx, dy) / max(np.hypot(dx, dy).max(), 1e-9), 0, 1)
    return part(P, cuv(cell, poly[:, 0], poly[:, 1]), I, mat, wind(tt), kb, tint)


def finish(parts, hull_c, hull_r, colfn):
    """Orient cards to face out of the hull, bend their normals toward it (kb), bake COL = colfn(P) * tint."""
    hull_c = np.asarray(hull_c, float); hull_r = np.asarray(hull_r, float)
    for m in parts:
        t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        g = np.zeros_like(m.P)
        for k in range(3): np.add.at(g, m.I[:, k], fn)
        g = nrm(g)
        hn = nrm((m.P - hull_c) / hull_r ** 2)
        if getattr(m, "N0", None) is not None: g = m.N0
        elif m.orient:
            fc = t.mean(1); hf = nrm((fc - hull_c) / hull_r ** 2)
            if np.sum(np.einsum("ij,ij->i", fn, hf)) < 0: m.I = m.I[:, ::-1].copy(); g = -g
        n = nrm(m.kb * hn + (1 - m.kb) * g)
        d = np.einsum("ij,ij->i", n, g)
        n = nrm(n + np.maximum(0, 0.3 - d)[:, None] * g)
        m.N = n
        if getattr(m, "N0", None) is not None:
            from core import fix_winding
            fix_winding(m)
        col = colfn(m.P)
        if m.tint is not None: col = col * np.asarray(m.tint, float)
        m.COL = np.clip(col, 0.3, 1.0)
    return parts


def colfn_plant(H, hull_c, hull_r, base_dk=0.55, base_h=0.35, inner_dk=0.6, blue=0.06, ymin=None):
    """Baked darkening: towards the ground (base) and deep inside the hull, slightly bluer when dark."""
    hull_c = np.asarray(hull_c, float); hull_r = np.asarray(hull_r, float)
    def f(P):
        y = P[:, 1] - (ymin if ymin is not None else 0.0)
        fb = base_dk + (1 - base_dk) * sstep(-0.05, base_h, y)
        rho = np.linalg.norm((P - hull_c) / hull_r, axis=1)
        fi = inner_dk + (1 - inner_dk) * sstep(0.15, 1.0, rho)
        v = fb * fi
        bl = blue * (1 - v)
        return np.c_[v * (1 - bl), v * (1 - bl * 0.3), np.minimum(1, v * (1 + bl))]
    return f


def assemble(parts, extras):
    """Merge parts per material; attach root extras (wind etc.) to the first mesh."""
    by = {}
    for m in parts: by.setdefault(m.mat, []).append(m)
    out = [merge(v) for k, v in sorted(by.items())]
    out[0].extras = extras
    return out


# =================================================================== materials
MAT_F, MAT_S, MAT_SF, MAT_G = "M_Understory_Foliage", "M_Understory_Seasonal", "M_Understory_Seasonal_Fall", "M_Understory_Ground"
_FOL = dict(n=NRM, orm=ORM, mr=ORM, ao=ORM, ao_strength=0.6, tile=1.0, metal=1.0, rough=1.0, nscale=1.0, mask=0.45, double=True)
MATS = {
    MAT_F: dict(bc=BC, **_FOL),
    MAT_S: dict(bc=BC, variants={"Summer": MAT_S, "Fall": MAT_SF}, **_FOL),
    MAT_SF: dict(bc=BC_FALL, variants={"Summer": MAT_S, "Fall": MAT_SF}, **_FOL),
    MAT_G: dict(bc=BC, n=NRM, orm=ORM, mr=ORM, ao=ORM, ao_strength=0.8, tile=1.0, metal=1.0, rough=1.0, nscale=1.0, mask=0.5),
}


# =================================================================== plants
def _wind_fn(r0, r1, g, b0, b1, a, bexp=1.5, rexp=2.0):
    """_WIND along a part: R from r0 (attachment) to r1 (tip) ~ t^rexp, B flutter rising to the tip and edges."""
    def f(t, across=None):
        t = np.asarray(t, float); n = len(t)
        acr = np.zeros(n) if across is None else np.asarray(across, float)
        r = r0 + (r1 - r0) * t ** rexp
        b = np.clip(b0 + (b1 - b0) * t ** bexp + 0.25 * acr * t, 0, 1)
        return wind_arr(n, np.clip(r, 0, 1), g, b, a)
    return f


def _fan(rng, cell, H_, axis, lat, face, Rb, nrib, rings, mat, s0, s_tot, g, droop, pleat=0.07, costa=0.16, dead=False):
    """Pleated palmetto fan. H_ hastula (world), axis = fan centre direction, lat = lateral, face = blade normal.
    Ribs alternate up/down (the pleats); every wedge has its own vertices so the folds stay crisp."""
    span = FAN["span"]; sc = 0.5 if dead else 1.0
    th = np.linspace(-span, span, nrib + 1)
    rr = np.array(rings)
    P, UV, I, Wd = [], [], [], []
    def vert(r, tdeg, rib):
        a = math.radians(tdeg); x, y = r * math.sin(a), r * math.cos(a)
        z = (pleat * r * (1 if rib % 2 else -1) if 0 < rib < nrib else 0.0) + costa * r * abs(math.sin(a)) ** 1.2
        p = H_ + lat * x * Rb + axis * y * Rb + face * z * Rb
        p[1] -= droop * Rb * r ** 2 * (0.35 + 0.65 * abs(math.sin(a)))
        px, py = fan_xy(r * FAN["R"], tdeg)
        return p, (px * sc, py * sc)
    for k in range(nrib):
        base = len(P)
        p, uv = vert(0.0, (th[k] + th[k + 1]) / 2, -1); P.append(p); UV.append(uv); Wd.append(0.0)
        for r in rr[1:]:
            for j in (k, k + 1):
                p, uv = vert(r, th[j], j); P.append(p); UV.append(uv); Wd.append(r)
        I.append((base, base + 1, base + 2))
        for q in range(len(rr) - 2):
            a0, a1 = base + 1 + 2 * q, base + 2 + 2 * q; b0, b1 = a0 + 2, a1 + 2
            I += [(a0, b0, b1), (a0, b1, a1)]
    P = np.array(P); UV = np.array(UV); r_ = np.array(Wd)
    s = np.clip((s0 + r_ * Rb) / s_tot, 0, 1)
    W = wind_arr(len(P), s ** 2, g, np.clip(r_ ** 1.3, 0, 1), 1.0)
    return part(P, cuv(cell, UV[:, 0], UV[:, 1]), I, mat, W, 0.3)


PALM = {"A": dict(seed=101, n=8, dead=2, size=1.0), "B": dict(seed=202, n=6, dead=1, size=0.86)}

def build_palmetto(v, q):
    P_ = PALM[v]; rng = R(P_["seed"]); sz = P_["size"]; parts = []
    nrib = 12 if q == 0 else 6; rings = [0, 0.3, 0.64, 1.02] if q == 0 else [0, 0.5, 1.02]
    sides, psegs = (5, 5) if q == 0 else (3, 2)
    leaves = []
    yaw0 = rng.uniform(0, 2 * math.pi)
    for i in range(P_["n"] + P_["dead"]):
        dead = i >= P_["n"]
        yaw = yaw0 + 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / P_["n"] if not dead else rng.uniform(0, 2 * math.pi)
        if dead: tilt = rng.uniform(math.radians(55), math.radians(75))
        else: tilt = math.radians(rng.uniform(14, 48)) * (0.7 if i % 3 == 0 else 1.0)
        Lp = sz * rng.uniform(0.5, 0.85) * (0.7 if dead else 1.0); Rb = sz * rng.uniform(0.36, 0.52)
        leaves.append((dead, yaw, tilt, Lp, Rb))
    H = 0.0
    for dead, yaw, tilt, Lp, Rb in leaves:
        g = rng.random()
        base = np.array([0.035 * math.cos(yaw), -0.12, 0.035 * math.sin(yaw)])
        n = 6; path = [base]; d = dir_from(yaw, tilt * 0.45)
        for k in range(1, n):   # petiole: curving outward (or arching over for a dead frond)
            tk = k / (n - 1)
            tt = tilt * (0.45 + 0.55 * tk) + (math.radians(45) * tk ** 2 if dead else 0)
            d = dir_from(yaw + 0.08 * math.sin(3 * tk + g * 6), tt)
            path.append(path[-1] + d * (Lp + 0.12) / (n - 1))
        path = np.array(path)
        if q > 0: path = path[[0, 2, 5]] if psegs == 2 else path
        T = nrm(path[-1] - path[-2])
        lat = horiz_perp(T, yaw)
        # blade: tilted back at the hastula so the fan faces up and out; random roll about the fan axis
        back = math.radians(rng.uniform(2, 42)) if not dead else -math.radians(rng.uniform(40, 80))
        tT = math.acos(np.clip(T[1], -1, 1)); yT = math.atan2(T[2], T[0])
        axis = dir_from(yT, min(tT + back, math.radians(82))) if not dead else rot(lat, -back) @ T
        face = nrm(np.cross(lat, axis))
        if face[1] < 0: lat = -lat; face = -face
        roll = rng.normal(0, 0.35)
        Rr = rot(axis, roll); lat = Rr @ lat; face = Rr @ face
        s_tot = Lp + 0.12 + Rb
        parts.append(_fan(rng, "palm_dead" if dead else "palm", path[-1], axis, lat, face, Rb, nrib, rings, MAT_F, Lp + 0.12, s_tot, g,
                          droop=(rng.uniform(0.05, 0.16) if not dead else rng.uniform(0.35, 0.6)), dead=dead,
                          pleat=0.07 if not dead else 0.09, costa=0.16 if not dead else 0.05))
        rad = np.linspace(0.013, 0.008, len(path)) * sz
        wf = _wind_fn(0.0, ((Lp + 0.12) / s_tot) ** 2, g, 0.0, 0.0, 1 / 3)
        parts.append(stalk("petiole", path, rad, sides, MAT_F, wf, v01=(0, min(1, (Lp + 0.12) / 1.0))))
        H = max(H, parts[-2].P[:, 1].max())
    Rc = max(np.abs(np.r_[[p.P[:, [0, 2]] for p in parts][0].ravel()]).max(), 0.5)
    allp = np.vstack([p.P for p in parts]); Rc = np.abs(allp[:, [0, 2]]).max()
    hc, hr = (0, 0.3 * H, 0), (Rc, 0.8 * H, Rc)
    finish(parts, hc, hr, colfn_plant(H, hc, hr, base_dk=0.5, base_h=0.4, inner_dk=0.62))
    return parts, dict(wind=dict(height=round(H, 3), crown_radius=round(float(Rc), 3), stiffness=0.6))


def _arch(base, yaw, tilt0, bend, L, n, side_wob=0.0, rng=None, droop_pow=1.6):
    """Arching spine: starts `tilt0` from vertical toward yaw, tilts further by `bend` (rad) toward the tip."""
    pts = [np.asarray(base, float)]
    for k in range(n):
        t = (k + 0.5) / n
        d = dir_from(yaw + (rng.normal(0, side_wob) if rng is not None and side_wob else 0), tilt0 + bend * t ** droop_pow)
        pts.append(pts[-1] + d * L / n)
    return np.array(pts)


FERN = {"A": dict(seed=303, kind="cinnamon", n=13, fert=3, size=1.0), "B": dict(seed=404, kind="bracken", n=11, size=1.0)}

def build_fern(v, q):
    F = FERN[v]; rng = R(F["seed"]); parts = []; sz = F["size"]
    if F["kind"] == "cinnamon":
        nf = F["n"] if q == 0 else 9; segs = 8 if q == 0 else 4
        yaw0 = rng.uniform(0, 6.28)
        for i in range(nf):
            yaw = yaw0 + 2 * math.pi * (i + rng.uniform(-0.35, 0.35)) / nf
            L = sz * rng.uniform(0.62, 0.98); tilt0 = math.radians(rng.uniform(12, 32)); bend = math.radians(rng.uniform(40, 75))
            base = np.array([0.05 * math.cos(yaw), -0.1, 0.05 * math.sin(yaw)])
            sp = _arch(base, yaw, tilt0, bend, L, segs, 0.04, rng)
            _, t = arclen(sp)
            W = 0.27 * L                                    # cell width (160 px) in metres for this frond
            hw = env_at("fern_cin", t) / CELLS["fern_cin"][0] * W * 2
            out = dir_from(yaw, math.pi / 2)
            side = np.array([horiz_perp(sp[min(k + 1, len(sp) - 1)] - sp[max(k - 1, 0)], yaw) for k in range(len(sp))])
            roll = rng.normal(0, 0.3)
            side = np.array([rot(nrm(sp[min(k + 1, len(sp) - 1)] - sp[max(k - 1, 0)]), roll * t[k]) @ side[k] for k in range(len(sp))])
            fdir = nrm(np.cross(side, np.gradient(sp, axis=0)))
            fdir = np.where((fdir[:, 1:2] > 0), -fdir, fdir)     # pinnae angle up: the rachis sits in a shallow V
            g = rng.random()
            parts.append(ribbon("fern_cin", sp, side, hw, fold=0.22 if q == 0 else 0, fdir=fdir, mat=MAT_S,
                                wind=_wind_fn(0.0, 0.9, g, 0.0, 1.0, 1.0), kb=0.55, u_scale=W / CELLS["fern_cin"][0]))
        for i in range(F["fert"] if q == 0 else 2):    # fertile fronds: upright cinnamon spikes in the centre
            yaw = rng.uniform(0, 6.28); L = sz * rng.uniform(0.55, 0.75)
            sp = _arch((0.02 * math.cos(yaw), -0.1, 0.02 * math.sin(yaw)), yaw, math.radians(rng.uniform(3, 12)), math.radians(8), L, 5 if q == 0 else 2)
            W = L * CELLS["fern_fert"][0] / CELLS["fern_fert"][1]; _, t = arclen(sp)
            hw = env_at("fern_fert", t) / CELLS["fern_fert"][0] * W * 2
            g = rng.random()
            for a in ((0, math.pi / 2) if q == 0 else (0,)):
                side = np.tile(horiz_perp(UP, yaw + a) if False else np.array([math.cos(yaw + a), 0, math.sin(yaw + a)]), (len(sp), 1))
                parts.append(ribbon("fern_fert", sp, side, hw, mat=MAT_S, wind=_wind_fn(0.0, 0.6, g, 0.0, 0.4, 1.0), kb=0.5,
                                    u_scale=W / CELLS["fern_fert"][0]))
    else:   # bracken: upright stipes, broad triangular blades held almost level, pinnae drooping at the sides
        nf = F["n"] if q == 0 else 8; rows = 5 if q == 0 else 3
        for i in range(nf):
            ang = rng.uniform(0, 6.28); rr = 0.45 * math.sqrt(rng.random())
            base = np.array([rr * math.cos(ang), -0.1, rr * math.sin(ang)])
            hs = sz * rng.uniform(0.12, 0.38); yaw = rng.uniform(0, 6.28); g = rng.random()
            st = _arch(base, yaw, math.radians(rng.uniform(4, 14)), math.radians(rng.uniform(10, 30)), hs + 0.1, 3 if q == 0 else 1)
            Lb = sz * rng.uniform(0.45, 0.75); top = st[-1]
            d0 = nrm(st[-1] - st[-2]); hd = nrm(np.array([d0[0], 0, d0[2]]) + 1e-6)
            pitch = math.radians(rng.uniform(12, 38))
            sp = [top]
            for k in range(rows):
                t = (k + 0.5) / rows
                d = nrm(hd * math.cos(pitch - 1.15 * t ** 1.3) + UP * math.sin(pitch - 1.15 * t ** 1.3))
                sp.append(sp[-1] + d * Lb / rows)
            sp = np.array(sp); _, t = arclen(sp)
            W = Lb                                          # bracken cell is square: width == length
            hw = env_at("bracken", t) / CELLS["bracken"][0] * W * 2
            side = np.tile(horiz_perp(hd), (len(sp), 1))
            roll = rng.normal(0, 0.3); side = np.array([rot(hd, roll) @ s_ for s_ in side])
            down = nrm(np.cross(side, np.gradient(sp, axis=0))); down = np.where(down[:, 1:2] > 0, down, -down)
            sfrac = hs / (hs + Lb)
            parts.append(ribbon("bracken", sp, side, hw, fold=0.5, fdir=down, mat=MAT_S,
                                wind=_wind_fn(sfrac ** 2, 1.0, g, 0.1, 1.0, 1.0), kb=0.45, u_scale=W / CELLS["bracken"][0]))
            parts.append(stalk("culm", st, np.linspace(0.006, 0.004, len(st)), 3, MAT_S, _wind_fn(0.0, sfrac ** 2, g, 0, 0, 1 / 3),
                               v01=(0, min(1, (hs + 0.1) / 1.2))))
    allp = np.vstack([p.P for p in parts]); H = allp[:, 1].max(); Rc = np.abs(allp[:, [0, 2]]).max()
    hc, hr = (0, 0.1 * H, 0), (Rc, 1.1 * H, Rc)
    finish(parts, hc, hr, colfn_plant(H, hc, hr, base_dk=0.5, base_h=0.45 * H, inner_dk=0.65))
    return parts, dict(wind=dict(height=round(H, 3), crown_radius=round(float(Rc), 3), stiffness=0.35))


GRASS_A = {   # cell world heights, counts, clump radius, lean
    "A": dict(seed=505, cell="wire", seedcell="wire_seed", ch=0.6, sh=0.95, n=26, ns=4, R0=0.08, lean=40, bend=55, sizej=0.2, stiff=0.3),
    "B": dict(seed=606, cell="broom", seedcell="broom_seed", ch=0.95, sh=1.2, n=22, ns=5, R0=0.07, lean=22, bend=25, sizej=0.15, stiff=0.45),
    "C": dict(seed=707, cell="past", seedcell="past_seed", ch=0.62, sh=0.8, n=24, ns=3, R0=0.09, lean=38, bend=60, sizej=0.2, stiff=0.25),
}

def build_grass(v, q):
    G = GRASS_A[v]; rng = R(G["seed"]); parts = []
    n = G["n"] if q == 0 else max(8, G["n"] // 3); segs = 4 if q == 0 else 2; big = 1.0 if q == 0 else 1.2
    cw, chh = CELLS[G["cell"]]
    for i in range(n + (G["ns"] if q == 0 else max(1, G["ns"] // 2))):
        seedc = i >= n
        cell = G["seedcell"] if seedc else G["cell"]
        w_, h_ = CELLS[cell]
        Hc = (G["sh"] if seedc else G["ch"]) * rng.uniform(1 - G["sizej"], 1 + G["sizej"]) * (big if not seedc else 1)
        u = rng.random(); r = G["R0"] * math.sqrt(u); psi = rng.uniform(0, 6.28)
        base = np.array([r * math.cos(psi), -0.06, r * math.sin(psi)])
        lean = math.radians(G["lean"] * (0.25 + 0.75 * math.sqrt(u)) + rng.normal(0, 5)) * (0.3 if seedc else 1)
        bend = math.radians(G["bend"] * rng.uniform(0.6, 1.2)) * (0.3 if seedc else 1)
        sp = _arch(base, psi, lean, bend, Hc, segs)
        yaw_c = psi + math.pi / 2 + rng.normal(0, 0.6)     # card plane mostly tangential: no star from above
        side = np.tile(np.array([math.cos(yaw_c), 0, math.sin(yaw_c)]), (len(sp), 1))
        _, t = arclen(sp)
        W = Hc * w_ / h_                                    # card width keeps the texel aspect
        hw = env_at(cell, t) / w_ * W * 2
        g = rng.random()
        parts.append(ribbon(cell, sp, side, hw, mat=MAT_S, wind=_wind_fn(0.0, 1.0, g, 0.0, 1.0, 1.0, bexp=1.2), kb=0.6, u_scale=W / w_))
    allp = np.vstack([p.P for p in parts]); H = allp[:, 1].max(); Rc = np.abs(allp[:, [0, 2]]).max()
    hc, hr = (0, -0.1 * H, 0), (Rc, 1.3 * H, Rc)
    finish(parts, hc, hr, colfn_plant(H, hc, hr, base_dk=0.45, base_h=0.55 * H, inner_dk=0.7))
    return parts, dict(wind=dict(height=round(H, 3), crown_radius=round(float(Rc), 3), stiffness=G["stiff"]))


SHRUB = {
    "WaxMyrtle": dict(seed=808, H=3.3, Rc=1.55, stems=7, cells=("wm1", "wm2"), cards=330, csize=(0.48, 0.68), tilt=(6, 26), br=3,
                      stiff=0.55, r0=(0.03, 0.048)),
    "Yaupon": dict(seed=909, H=2.9, Rc=1.4, stems=5, cells=("yp1", "yp2"), cards=320, csize=(0.44, 0.62), tilt=(8, 34), br=4,
                   stiff=0.6, r0=(0.032, 0.05)),
}

def _limb_wind(m, H, g, a, extra=0.0):
    y = np.clip(m.P[:, 1] / H, 0, 1); m.WIND = wind_arr(len(m.P), np.clip(y ** 2 + extra, 0, 1), g, 0.0, a); return m

def build_shrub(v, q):
    S_ = SHRUB[v]; rng = R(S_["seed"]); H = S_["H"]; Rc = S_["Rc"]; parts = []; limbs = []
    ssides, ssegs, bsides, bsegs = (5, 5, 3, 3) if q == 0 else (4, 3, 3, 2)
    hc = np.array([0, 0.56 * H, 0]); hr = np.array([Rc, 0.5 * H, Rc])
    yaw0 = rng.uniform(0, 6.28)
    for i in range(S_["stems"]):
        psi = yaw0 + 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / S_["stems"]
        tilt = math.radians(rng.uniform(*S_["tilt"])); L = H * rng.uniform(0.72, 0.98) / math.cos(tilt) * (0.9 if i % 2 else 1)
        base = np.array([0.06 * math.cos(psi), -0.15, 0.06 * math.sin(psi)])
        sp = _arch(base, psi, tilt, math.radians(rng.uniform(-6, 14)), L, ssegs, 0.12, rng)
        r0 = rng.uniform(*S_["r0"]); g = rng.random()
        rad = r0 * (1 - 0.82 * arclen(sp)[1]) + 0.004
        rad[0] *= 1.25
        m = stalk("bark", sp, rad, ssides, MAT_F, lambda t: wind_arr(len(t), 0, 0, 0, 0), v01=(0, min(1, L / 3.2)))
        parts.append(_limb_wind(m, H, g, 0.0)); limbs.append((sp, g, 1.0, 0.35))
        for b in range(S_["br"] if q == 0 else 2):
            tb = rng.uniform(0.3, 0.85); k = tb * (len(sp) - 1); j = int(k); p0 = sp[j] + (sp[min(j + 1, len(sp) - 1)] - sp[j]) * (k - j)
            byaw = psi + rng.uniform(-1.4, 1.4); btilt = tilt + math.radians(rng.uniform(22, 55))
            bl = rng.uniform(0.45, 1.0) * (1 - 0.35 * tb) * H / 3.0
            bp = _arch(p0, byaw, btilt, math.radians(rng.uniform(-15, 20)), bl, bsegs, 0.15, rng)
            gb = (g + rng.uniform(0.1, 0.4)) % 1
            rb = np.linspace(max(0.006, r0 * (1 - 0.82 * tb) * 0.6), 0.004, len(bp))
            m = stalk("bark", bp, rb, bsides, MAT_F, lambda t: wind_arr(len(t), 0, 0, 0, 0), v01=(0.5, 0.5 + min(0.5, bl / 3.2)))
            parts.append(_limb_wind(m, H, gb, 1 / 3, 0.05)); limbs.append((bp, gb, 0.6, 0.0))
    # leaf-cluster cards along the outer parts of the limbs
    cand = []
    for sp, g, wgt, t0 in limbs:
        L, t = arclen(sp)
        for s in np.linspace(0, 1, 40):
            if s < t0: continue
            k = np.interp(s, t, np.arange(len(sp))); j = min(int(k), len(sp) - 2); p = sp[j] + (sp[j + 1] - sp[j]) * (k - j)
            rho = np.linalg.norm((p - hc) / hr)
            cand.append((p, nrm(sp[j + 1] - sp[j]), g, wgt * (0.08 + sstep(0.3, 0.9, rho))))
    wts = np.array([c[3] for c in cand]); wts /= wts.sum()
    ncard = S_["cards"] if q == 0 else 115; cs = (1.0 if q == 0 else 1.5)
    polys = {c: kdop(c, 8) for c in S_["cells"]}
    for idx in rng.choice(len(cand), ncard, p=wts):
        p, td, g, _ = cand[idx]
        hn = nrm((p - hc) / hr ** 2)
        up = nrm(td - 0.7 * np.dot(td, hn) * hn + 0.35 * hn + rng.normal(0, 0.25, 3))
        right = nrm(np.cross(up, hn + rng.normal(0, 0.3, 3)))
        cell = S_["cells"][rng.integers(2)]; w_, h_ = CELLS[cell]
        size = rng.uniform(*S_["csize"]) * cs
        tint = np.array([1.0, 1.0, 1.0]) * rng.uniform(0.88, 1.06) * np.array([1 + rng.normal(0, 0.03), 1, 1 - abs(rng.normal(0, 0.03))])
        yb = np.clip(p[1] / H, 0, 1) ** 2
        parts.append(card(cell, polys[cell], (w_ / 2, h_ - 3), p - up * 0.04, up, right, size / w_, MAT_F,
                          _wind_fn(yb, min(1, yb + 0.15), g, 0.15, 1.0, 1.0, bexp=1.0, rexp=1.0), kb=0.7, cup=rng.uniform(-0.04, 0.06), tint=tint))
    finish(parts, hc, hr, colfn_plant(H, hc, hr, base_dk=0.55, base_h=0.6, inner_dk=0.5))
    return parts, dict(wind=dict(height=H, crown_radius=Rc, stiffness=S_["stiff"]))


def build_bramble(q):
    rng = R(1111); parts = []; H = 0.0
    nc = 15 if q == 0 else 9; segs, sides = (7, 3) if q == 0 else (4, 3)
    crowns = [np.array([x + rng.normal(0, 0.06), -0.08, rng.normal(0, 0.08)]) for x in (-0.42, 0.0, 0.4)]
    canes = []
    for i in range(nc):
        c = crowns[i % 3]; upright = i in (2, 9)
        yaw = rng.uniform(0, 6.28) if not upright else 0.0
        if upright:   # first-year primocane, still standing
            L = rng.uniform(1.2, 1.45); sp = _arch(c, rng.uniform(0, 6.28), math.radians(rng.uniform(5, 15)), math.radians(30), L, segs)
        else:         # arching floricane: up to 0.9-1.35 m, tip back down to the ground 0.7-1.3 m out
            reach = rng.uniform(0.45, 0.85) * (1.2 if abs(math.cos(yaw)) > 0.6 else 0.85); top = rng.uniform(0.8, 1.3)
            d = np.array([math.cos(yaw), 0, math.sin(yaw) * 0.75])
            s_ = np.linspace(0, 1, segs + 1)
            sp = c + np.outer(reach * (s_ ** 0.8), d) + np.outer(top * np.sin(np.pi * np.clip(s_ * 0.92, 0, 1) ** 0.75) * (1 - 0.1 * s_), UP)
            sp[:, 1] += -0.02 * s_
            sp += np.outer(np.sin(s_ * 5 + i), rng.normal(0, 0.06, 3)) * np.array([1, 0.3, 1])
        g = rng.random()
        m = stalk("cane", sp, np.linspace(0.011, 0.005, len(sp)), sides, MAT_F, lambda t: wind_arr(len(t), 0, 0, 0, 0), v01=(0, 1))
        canes.append((sp, g)); parts.append(m)
        H = max(H, sp[:, 1].max())
    for m, (sp, g) in zip(parts, canes): _limb_wind(m, H, g, 1 / 3)
    hc = np.array([0, 0.25 * H, 0]); hr = np.array([1.3, 0.9 * H, 0.95])
    polys = {c: kdop(c, 6) for c in ("bb1", "bb2")}
    ncard = 175 if q == 0 else 62; cs = 1.0 if q == 0 else 1.45
    for k in range(ncard):
        sp, g = canes[rng.integers(len(canes))]
        s = 0.1 + 0.85 * rng.beta(1.6, 1.4); L, t = arclen(sp)
        kk = np.interp(s, t, np.arange(len(sp))); j = min(int(kk), len(sp) - 2); p = sp[j] + (sp[j + 1] - sp[j]) * (kk - j)
        td = nrm(sp[j + 1] - sp[j]); hn = nrm((p - hc) / hr ** 2)
        side = nrm(np.cross(td, UP) + 1e-6) * rng.choice((-1, 1))
        up = nrm(side * 0.6 + td * 0.4 + UP * 0.3 + rng.normal(0, 0.2, 3))
        face = nrm(UP * 0.8 + hn * 0.6 + rng.normal(0, 0.3, 3))
        right = nrm(np.cross(up, face))
        cell = ("bb1", "bb2")[rng.integers(2)]; w_, h_ = CELLS[cell]; size = rng.uniform(0.26, 0.38) * cs
        yb = np.clip(p[1] / H, 0, 1) ** 2
        tint = np.ones(3) * rng.uniform(0.88, 1.05)
        parts.append(card(cell, polys[cell], (w_ / 2, h_ - 3), p - up * 0.03, up, right, size / w_, MAT_F,
                          _wind_fn(yb, min(1, yb + 0.2), g, 0.1, 1.0, 1.0, rexp=1.0), kb=0.6, cup=rng.uniform(-0.03, 0.03), tint=tint))
    finish(parts, hc, hr, colfn_plant(H, hc, hr, base_dk=0.5, base_h=0.5, inner_dk=0.55))
    return parts, dict(wind=dict(height=round(H, 3), crown_radius=1.3, stiffness=0.4))


MOSS = {"A": dict(seed=1212, L=1.38, n=22, cell="moss_long", attach=0.16), "B": dict(seed=1313, L=0.6, n=16, cell="moss_short", attach=0.1)}

def build_moss(v, q):
    """Spanish moss festoon hanging from its top attach point (origin) down -Y. Ribbons cross at many yaws."""
    M = MOSS[v]; rng = R(M["seed"]); parts = []; L0 = M["L"]
    n = M["n"] if q == 0 else max(6, M["n"] // 2 - 1); segs = 6 if q == 0 else 3
    cw, ch = CELLS[M["cell"]]
    for i in range(n):
        x0 = rng.uniform(-M["attach"], M["attach"]); drop = abs(rng.normal(0, 0.06 * L0)) if i > 2 else 0.0
        top = np.array([x0, -abs(rng.normal(0, 0.02)) - drop, rng.normal(0, 0.03)])
        L = (L0 - drop) * rng.uniform(0.35, 1.0) ** 0.9
        if i == 0: L = L0
        yaw = math.pi * i / n + rng.normal(0, 0.2)
        side0 = np.array([math.cos(yaw), 0, math.sin(yaw)]); perp = np.array([-side0[2], 0, side0[0]])
        s_ = np.linspace(0, 1, segs + 1)
        sway = rng.normal(0, 0.05) * np.sin(s_ * math.pi * rng.uniform(0.8, 1.6) + rng.uniform(0, 3))
        sp = top + np.outer(-L * s_, UP) + np.outer(sway, perp) + np.outer(rng.normal(0, 0.03) * s_, side0)
        twist = rng.normal(0, 0.5)
        side = np.array([rot(UP, twist * t) @ side0 for t in s_])
        W = L * cw / ch * rng.uniform(0.6, 0.9)
        hw = env_at(M["cell"], 1 - s_) / cw * W * 2
        g = rng.random()
        wf = lambda t, a=None, g=g, L=L: wind_arr(len(t), np.clip((np.asarray(t) * L / L0) ** 1.3, 0, 1), g,
                                                  np.clip(0.2 + 0.8 * np.asarray(t) + (0 if a is None else 0.2 * np.asarray(a)), 0, 1), 1.0)
        parts.append(ribbon(M["cell"], sp, side, hw, v01=(1.0, 0.0), mat=MAT_F, wind=wf, kb=0.6, u_scale=W / cw))
    hc, hr = (0, -0.45 * L0, 0), (0.25, 0.6 * L0, 0.25)
    def col(P):
        d = np.clip(-P[:, 1] / L0, 0, 1); rho = np.linalg.norm((P - np.array(hc)) / np.array(hr), axis=1)
        v_ = (0.62 + 0.38 * sstep(0.1, 0.95, rho)) * (0.85 + 0.15 * d)
        return np.c_[v_ * 0.98, v_, np.minimum(1, v_ * 1.02)]
    finish(parts, hc, hr, col)
    return parts, dict(wind=dict(height=L0, crown_radius=0.3, stiffness=0.05), attach="origin = top attach point; hangs down -Y")


def build_cattail(q):
    """Broadleaf cattail: shoots of 5-7 distichous strap leaves (1.3-2.2 m) and brown seed heads. Origin on the
    substrate, designed for 0-0.3 m of standing water (wet band baked into COL up to 0.3 m)."""
    rng = R(1414); parts = []
    nsh = 5 if q == 0 else 4; nl = (6, 7) if q == 0 else (4, 5); segs = 6 if q == 0 else 3
    for s in range(nsh):
        a = rng.uniform(0, 6.28); rr = 0.22 * math.sqrt(rng.random()); base = np.array([rr * math.cos(a), -0.15, rr * math.sin(a)])
        fan = rng.uniform(0, math.pi)
        for k in range(rng.integers(*nl) if q == 0 else nl[0]):
            side_sign = 1 if k % 2 else -1
            yaw = fan + (0 if side_sign > 0 else math.pi) + rng.normal(0, 0.25)
            L = rng.uniform(1.25, 2.15) * (1 - 0.25 * (k == 0)); tilt = math.radians(rng.uniform(2, 11)) * (1 + 0.3 * k / 6)
            sp = _arch(base, yaw, tilt, math.radians(rng.uniform(18, 55)), L, segs, droop_pow=2.4)
            tw = rng.normal(0, 0.6); _, t = arclen(sp)
            fdir0 = np.array([math.cos(fan + math.pi / 2), 0, math.sin(fan + math.pi / 2)])
            side = []; fd = []
            for i in range(len(sp)):
                tg = nrm(sp[min(i + 1, len(sp) - 1)] - sp[max(i - 1, 0)])
                sd = nrm(np.cross(tg, np.cross(fdir0, tg))); sd = rot(tg, tw * t[i]) @ sd
                side.append(sd); fd.append(nrm(np.cross(sd, tg)))
            W = 0.022 * rng.uniform(0.85, 1.15); hw = np.full(len(sp), W) * np.clip((1 - t) / 0.14, 0.15, 1)
            g = rng.random()
            parts.append(ribbon("strap", sp, np.array(side), hw, fold=0.35 if q == 0 else 0, fdir=np.array(fd), mat=MAT_S,
                                wind=_wind_fn(0.0, 1.0, g, 0.0, 0.9, 1.0), kb=0.5, u_scale=0.022 / CELLS["strap"][0]))
    for k in range(5 if q == 0 else 3):    # flowering stalks with the brown "sausage" head and the thin male spike
        a = rng.uniform(0, 6.28); rr = 0.15 * math.sqrt(rng.random()); base = np.array([rr * math.cos(a), -0.15, rr * math.sin(a)])
        Hs = rng.uniform(1.25, 1.75); yaw = rng.uniform(0, 6.28); g = rng.random()
        sp = _arch(base, yaw, math.radians(rng.uniform(1, 6)), math.radians(4), Hs, 3 if q == 0 else 1)
        sfr = lambda t, g=g, Hs=Hs: wind_arr(len(t), (np.asarray(t) * 0.85) ** 2, g, 0, 1 / 3)
        parts.append(stalk("culm", sp, np.linspace(0.006, 0.0045, len(sp)), 3 if q == 0 else 3, MAT_S, sfr, v01=(0, 1)))
        d = nrm(sp[-1] - sp[-2]); hl = rng.uniform(0.15, 0.2); hrad = rng.uniform(0.012, 0.015)
        hp = np.array([sp[-1] + d * x for x in np.linspace(0, hl, 3 if q == 0 else 2)])
        prof = np.full(len(hp), hrad); prof[0] *= 0.75; prof[-1] *= 0.8
        hw_ = lambda t, g=g: wind_arr(len(t), 0.75, g, 0, 2 / 3)
        parts.append(stalk("cat_head", hp, prof, 6 if q == 0 else 4, MAT_S, hw_, v01=(0.0, 0.75), cap=True))
        spk = np.array([hp[-1], hp[-1] + d * rng.uniform(0.1, 0.16)])
        parts.append(stalk("cat_head", spk, np.array([0.004, 0.0015]), 3, MAT_S, hw_, v01=(0.76, 1.0)))
    allp = np.vstack([p.P for p in parts]); H = allp[:, 1].max(); Rc = np.abs(allp[:, [0, 2]]).max()
    hc, hr = (0, 0.2 * H, 0), (Rc + 0.1, 1.0 * H, Rc + 0.1)
    base = colfn_plant(H, hc, hr, base_dk=0.5, base_h=0.4, inner_dk=0.72)
    def col(P):   # wet band: darker, browner, up to the 0.3 m water line
        c = base(P); wet = 1 - sstep(0.12, 0.32, P[:, 1])
        return c * (1 - 0.3 * wet)[:, None] * np.array([1.0, 0.95, 0.85]) ** wet[:, None]
    finish(parts, hc, hr, col)
    return parts, dict(wind=dict(height=round(H, 3), crown_radius=round(float(Rc), 3), stiffness=0.4), water_depth_m=[0.0, 0.3])


def build_reeds(q):
    """Common reed / cane stand for ditches: tall culms with arching leaves and feathery plumes. Origin on the substrate,
    works in 0-0.3 m of water."""
    rng = R(1515); parts = []
    nc = 14 if q == 0 else 9; csegs = 4 if q == 0 else 2; nlv = 5 if q == 0 else 3
    for c in range(nc):
        a = rng.uniform(0, 6.28); rr = 0.32 * math.sqrt(rng.random()); base = np.array([rr * math.cos(a), -0.15, rr * math.sin(a)])
        Hc = rng.uniform(1.7, 2.6); yaw = a + rng.normal(0, 0.5); g = rng.random()
        sp = _arch(base, yaw, math.radians(rng.uniform(2, 9)), math.radians(rng.uniform(4, 14)), Hc, csegs)
        Htot = Hc
        cw = lambda t, g=g: wind_arr(len(t), np.asarray(t) ** 2, g, 0, 0)
        parts.append(stalk("culm", sp, np.linspace(0.0075, 0.004, len(sp)), 3, MAT_S, cw, v01=(0, 1)))
        L, t = arclen(sp)
        for k in range(nlv):
            tk = 0.22 + 0.68 * (k + rng.uniform(0, 0.6)) / nlv
            j = np.interp(tk, t, np.arange(len(sp))); i0 = min(int(j), len(sp) - 2); p = sp[i0] + (sp[i0 + 1] - sp[i0]) * (j - i0)
            ly = rng.uniform(0, 6.28); ll = rng.uniform(0.3, 0.48)
            lp = _arch(p, ly, math.radians(rng.uniform(35, 60)), math.radians(rng.uniform(50, 80)), ll, 3 if q == 0 else 2)
            side = np.tile(np.array([-math.sin(ly), 0, math.cos(ly)]), (len(lp), 1))
            _, lt = arclen(lp); hw = np.full(len(lp), 0.02) * np.clip((1 - lt) / 0.3, 0.1, 1)
            r0 = tk ** 2
            parts.append(ribbon("strap", lp, side, hw, mat=MAT_S, wind=_wind_fn(r0, min(1, r0 + 0.3), g, 0.2, 1.0, 1.0), kb=0.5,
                                u_scale=0.03 / CELLS["strap"][0]))
        d = nrm(sp[-1] - sp[-2]); pl = rng.uniform(0.25, 0.35)
        pp = _arch(sp[-1] - d * 0.05, yaw + rng.normal(0, 0.4), math.atan2(math.hypot(d[0], d[2]), d[1]) + 0.1, math.radians(35), pl, 2)
        W = pl * CELLS["plume"][0] / CELLS["plume"][1]; _, pt = arclen(pp); hw = env_at("plume", pt) / CELLS["plume"][0] * W * 2
        for a2 in ((0, math.pi / 2) if q == 0 else (0,)):
            sd = np.tile(np.array([math.cos(yaw + a2), 0, math.sin(yaw + a2)]), (len(pp), 1))
            parts.append(ribbon("plume", pp, sd, hw, mat=MAT_S, wind=_wind_fn(0.9, 1.0, g, 0.3, 1.0, 1.0), kb=0.5, u_scale=W / CELLS["plume"][0]))
    allp = np.vstack([p.P for p in parts]); H = allp[:, 1].max(); Rc = np.abs(allp[:, [0, 2]]).max()
    hc, hr = (0, 0.3 * H, 0), (Rc + 0.15, 0.9 * H, Rc + 0.15)
    base = colfn_plant(H, hc, hr, base_dk=0.5, base_h=0.45, inner_dk=0.75)
    def col(P):
        c = base(P); wet = 1 - sstep(0.12, 0.32, P[:, 1])
        return c * (1 - 0.3 * wet)[:, None] * np.array([1.0, 0.95, 0.85]) ** wet[:, None]
    finish(parts, hc, hr, col)
    return parts, dict(wind=dict(height=round(H, 3), crown_radius=round(float(Rc), 3), stiffness=0.35), water_depth_m=[0.0, 0.3])


def build_patch(kind, q):
    """Draped ground patch: polar grid following the litter outline, rim tucked 2 cm into the terrain."""
    p = PATCH[kind]; size = p["size"]; w_, h_ = CELLS[kind]
    nseg = 20 if q == 0 else 10; rings = [0.0, 0.36, 0.66, 0.88, 1.0] if q == 0 else [0.0, 0.6, 1.0]
    th = np.linspace(0, 2 * math.pi, nseg, endpoint=False)
    ro = patch_outline(kind, th) / math.cos(math.pi / nseg) * 1.05
    P = [(0.0, 0.0, 0.0)]
    for r in rings[1:]:
        for a, o in zip(th, ro): P.append((math.cos(a) * o * r, 0.0, math.sin(a) * o * r))
    P = np.array(P)
    rho = np.r_[0, np.repeat(rings[1:], nseg)]
    sid = p["seed"]
    P[:, 1] = 0.012 + 0.012 * fbm(P[:, 0] * 1.3, P[:, 2] * 1.3, 2, sid) * (1 - rho) - 0.032 * sstep(0.8, 1.0, rho)
    I = [(0, 1 + (k + 1) % nseg, 1 + k) for k in range(nseg)]
    for j in range(len(rings) - 2):
        for k in range(nseg):
            a, b = 1 + j * nseg + k, 1 + j * nseg + (k + 1) % nseg
            c, d = a + nseg, b + nseg
            I += [(a, b, d), (a, d, c)]
    UV = cuv(kind, np.clip(w_ / 2 + P[:, 0] / size * w_, 1, w_ - 1), np.clip(h_ / 2 + P[:, 2] / size * h_, 1, h_ - 1))
    m = Mesh(P, np.tile(UP, (len(P), 1)), UV, np.array(I), MAT_G)
    t = P[np.array(I)]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if fn[:, 1].sum() < 0: m.I = m.I[:, ::-1].copy()
    from core import weld_normals
    weld_normals(m); m.N = nrm(m.N * np.array([1, 2.5, 1]))    # keep the shading close to the terrain's
    m.COL = np.clip(np.c_[np.ones(len(P))] * (0.92 + 0.08 * (1 - rho))[:, None] * np.ones(3), 0, 1)
    m.extras = dict(ground_patch=dict(size_m=size, alpha="MASK (cutoff 0.5)", no_wind=True,
                    scatter="random yaw; non-uniform XZ scale 0.7-1.6 is fine; overlap 30-50% (offset Y 0-8 mm per instance) to build a continuous carpet"))
    return [m]


# =================================================================== registry, LOD2 cross-cards, impostor bake
BUILD = {
    "Palmetto_Dwarf_A": lambda q: build_palmetto("A", q), "Palmetto_Dwarf_B": lambda q: build_palmetto("B", q),
    "Fern_Clump_A": lambda q: build_fern("A", q), "Fern_Clump_B": lambda q: build_fern("B", q),
    "Grass_Clump_A": lambda q: build_grass("A", q), "Grass_Clump_B": lambda q: build_grass("B", q), "Grass_Clump_C": lambda q: build_grass("C", q),
    "Shrub_WaxMyrtle": lambda q: build_shrub("WaxMyrtle", q), "Shrub_Yaupon": lambda q: build_shrub("Yaupon", q),
    "Bramble_Blackberry": build_bramble,
    "SpanishMoss_Hang_A": lambda q: build_moss("A", q), "SpanishMoss_Hang_B": lambda q: build_moss("B", q),
    "Cattail_Clump": build_cattail, "Reeds_Clump": build_reeds,
}
_L0 = {}
def lod0(aid):
    if aid not in _L0: _L0[aid] = BUILD[aid](0)
    return _L0[aid]


def imp_frame(aid):
    """Side / top projection frames of the LOD0 mesh: W (half width), y0, y1, trapezoid (hb, ht), top height."""
    parts, _ = lod0(aid)
    P = np.vstack([p.P for p in parts])
    W = float(np.abs(P[:, [0, 2]]).max()) * 1.01; y0, y1 = float(P[:, 1].min()), float(P[:, 1].max())
    a = np.abs(P[:, 0]); t = (P[:, 1] - y0) / (y1 - y0)
    best = None
    for hb in np.linspace(0, W, 65):
        need_b = a[t < 0.02]
        if len(need_b) and need_b.max() > hb + 1e-9: continue
        sel = t >= 0.02
        ht = float(np.max((a[sel] - hb * (1 - t[sel])) / t[sel])) if sel.any() else 0.0
        ht = min(max(ht, 0.0), W)
        ok = np.all(hb * (1 - t) + ht * t >= a - 1e-6)
        if ok and (best is None or hb + ht < best[0] + best[1]): best = (hb, ht)
    if best is None: best = (W, W)
    return dict(W=W, y0=y0, y1=y1, hb=float(best[0]) * 1.02, ht=float(best[1]) * 1.02)


def _imp_px(aid, x, y):
    f = imp_frame(aid); cw, ch = CELLS["imp_" + aid]
    return (x + f["W"]) / (2 * f["W"]) * (cw - 4) + 2, (f["y1"] - y) / (f["y1"] - f["y0"]) * (ch - 4) + 2


TOP_H = 0.45   # height of the LOD2 top card, as a fraction of the plant height

def build_crosscard(aid):
    """LOD2 cross-card, same material as LOD0. Tall plants (shrubs, moss, cattail, reeds): two crossed vertical trapezoids,
    each doubled back to back (1 mm apart, opposite windings), so the side facing the camera always has outward-up 'dome'
    normals: 8 tris. Low plants (grass, fern, palmetto, bramble), which are often seen from above: two crossed single
    trapezoids with horizontal radial normals (a back face flips them to the mirrored horizontal, never to 'down') plus a
    horizontal top card with the top-view bake: 6 tris, no star from above."""
    f = imp_frame(aid); parts0, ex = lod0(aid); mat = parts0[0].mat
    if any(p.mat == MAT_S for p in parts0): mat = MAT_S
    hb, ht, y0, y1 = f["hb"], f["ht"], f["y0"], f["y1"]
    hang = aid.startswith("SpanishMoss"); low = aid in LOW
    out = []
    for k, (ax, fc) in enumerate(((np.array([1.0, 0, 0]), np.array([0, 0, 1.0])), (np.array([0, 0, 1.0]), np.array([-1.0, 0, 0])))):
        for side in ((1,) if low else (1, -1)):
            xs = np.array([-hb, hb, ht, -ht]); ys = np.array([y0, y0, y1, y1])
            P = np.outer(xs, ax) + np.outer(ys, UP) + (fc * side * 0.001 if not low else 0)
            px, py = _imp_px(aid, xs, ys)
            UV = cuv("imp_" + aid, px, py)
            I = np.array([(0, 1, 2), (0, 2, 3)])
            if side < 0: I = I[:, ::-1]
            rad = np.outer(np.sign(xs), ax)
            if low: n = nrm(rad + 0.03 * fc)
            else: n = nrm(0.55 * rad + (0.25 if hang else 0.55) * UP + 0.45 * fc * side)
            m = Mesh(P, n, UV, I, mat)
            hgt = ((ys - y0) / (y1 - y0)) if not hang else ((y1 - ys) / (y1 - y0))
            m.WIND = wind_arr(4, np.clip(hgt, 0, 1) ** 2, (0.37, 0.71)[k], 0.0, 1.0)
            m.COL = np.ones((4, 3))
            out.append(m)
    if low:   # top card
        Wt = f["W"]; yt = y0 + TOP_H * (y1 - y0)
        xs = np.array([-Wt, Wt, Wt, -Wt]); zs = np.array([-Wt, -Wt, Wt, Wt])
        P = np.c_[xs, np.full(4, yt), zs]
        cw, ch = CELLS["impt_" + aid]
        UV = cuv("impt_" + aid, (xs + Wt) / (2 * Wt) * (cw - 4) + 2, (zs + Wt) / (2 * Wt) * (ch - 4) + 2)
        I = np.array([(0, 2, 1), (0, 3, 2)])
        n = nrm(np.c_[xs, np.full(4, 2.2 * Wt), zs])
        m = Mesh(P, n, UV, I, mat); m.WIND = wind_arr(4, TOP_H ** 2, 0.53, 0.0, 1.0); m.COL = np.ones((4, 3))
        t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        if fn[:, 1].sum() < 0: m.I = m.I[:, ::-1].copy()
        out.append(m)
    return out


def _register(aid, q):
    if aid.startswith("GroundCover"):
        ms = build_patch("litter" if "Leaf" in aid else "straw", q)
        ms[0].extras.update(lod_distances_m=[0, 15], cull_m=120); return ms, []
    if q == 2:
        ms = build_crosscard(aid); ex = dict(lod0(aid)[1]); ex["lod"] = f"cross-card ({sum(len(m.I) for m in ms)} tris)"
        merged = assemble(ms, dict(ex, **lod_hint(aid))); return merged, []
    parts, ex = lod0(aid) if q == 0 else BUILD[aid](q)
    return assemble(parts, dict(ex, **lod_hint(aid))), []

BIG = {"Palmetto_Dwarf_A", "Palmetto_Dwarf_B", "Shrub_WaxMyrtle", "Shrub_Yaupon", "Bramble_Blackberry", "Cattail_Clump", "Reeds_Clump"}
def lod_hint(aid):
    return {"lod_distances_m": [0, 18, 50], "cull_m": 150} if aid in BIG else {"lod_distances_m": [0, 15, 40], "cull_m": 90}


def raster_impostor(aid, atl_rgb, atl_a, view, cw, ch, ss=3):
    """Orthographic bake of the LOD0 mesh: albedo (atlas texel x COL) and coverage. view 'side' looks along -Z, 'top' along -Y."""
    parts, _ = lod0(aid); f = imp_frame(aid); Wp, Hp = cw * ss, ch * ss
    zb = np.full((Hp, Wp), -1e9); rgb = np.zeros((Hp, Wp, 3)); cov = np.zeros((Hp, Wp))
    for m in parts:
        P, UV, I, COL = m.P, m.UV, m.I, m.COL
        if view == "side":
            px = ((P[:, 0] + f["W"]) / (2 * f["W"]) * (cw - 4) + 2) * ss; py = ((f["y1"] - P[:, 1]) / (f["y1"] - f["y0"]) * (ch - 4) + 2) * ss; z = P[:, 2]
        else:
            px = ((P[:, 0] + f["W"]) / (2 * f["W"]) * (cw - 4) + 2) * ss; py = ((P[:, 2] + f["W"]) / (2 * f["W"]) * (ch - 4) + 2) * ss; z = P[:, 1]
        for tri in I:
            x3, y3 = px[tri], py[tri]
            xa, xb = int(max(0, math.floor(x3.min()))), int(min(Wp - 1, math.ceil(x3.max()))); ya, yb = int(max(0, math.floor(y3.min()))), int(min(Hp - 1, math.ceil(y3.max())))
            if xb < xa or yb < ya: continue
            gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            d = (y3[1] - y3[2]) * (x3[0] - x3[2]) + (x3[2] - x3[1]) * (y3[0] - y3[2])
            if abs(d) < 1e-12: continue
            l0 = ((y3[1] - y3[2]) * (gx - x3[2]) + (x3[2] - x3[1]) * (gy - y3[2])) / d
            l1 = ((y3[2] - y3[0]) * (gx - x3[2]) + (x3[0] - x3[2]) * (gy - y3[2])) / d
            l2 = 1 - l0 - l1
            ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not ins.any(): continue
            zz = l0 * z[tri[0]] + l1 * z[tri[1]] + l2 * z[tri[2]]
            u = l0 * UV[tri[0], 0] + l1 * UV[tri[1], 0] + l2 * UV[tri[2], 0]; v = l0 * UV[tri[0], 1] + l1 * UV[tri[1], 1] + l2 * UV[tri[2], 1]
            tx = np.clip((u * TEX).astype(int), 0, TEX - 1); ty = np.clip((v * TEX).astype(int), 0, TEX - 1)
            al = atl_a[ty, tx]
            sl = (slice(ya, yb + 1), slice(xa, xb + 1))
            ok = ins & (al > 0.45) & (zz > zb[sl])
            if not ok.any(): continue
            c = (l0[..., None] * COL[tri[0]] + l1[..., None] * COL[tri[1]] + l2[..., None] * COL[tri[2]])
            zb[sl][ok] = zz[ok]; rgb[sl][ok] = (atl_rgb[ty, tx] * c)[ok]; cov[sl][ok] = 1.0
    A = cov.reshape(ch, ss, cw, ss).mean((1, 3))
    C_ = (rgb * cov[..., None]).reshape(ch, ss, cw, ss, 3).sum((1, 3)) / np.maximum(cov.reshape(ch, ss, cw, ss).sum((1, 3)), 1e-6)[..., None]
    A = np.clip(A * 1.35, 0, 1)    # keep thin blades / strands visible after mip-mapping
    return C_, A


def make_textures(out):
    atl, hgt, rough, nstr = paint_atlas()
    for aid in IMP:
        for key in (("S", "F") if aid in SEASONAL_ASSETS else ("S",)):
            rgb_src, a_src = atl[key] if key in atl else atl["S"]
            for view, cname in (("side", "imp_" + aid), ("top", "impt_" + aid)):
                if cname not in LAYOUT: continue
                x, y, w, h = LAYOUT[cname]
                c, a = raster_impostor(aid, rgb_src, a_src, view, w, h)
                # shading compensation, matched in the pop renders at the switch distance: the low-plant side cards carry
                # horizontal normals (LOD0 blades are bent up toward the sky), the tall doubled cards face the camera / sun
                gain = 1.12 if view == "top" else (1.22 if aid in LOW else 0.9)
                c = np.clip(c * gain, 0, 1)
                atl[key][0][y:y + h, x:x + w] = c; atl[key][1][y:y + h, x:x + w] = a
    return write_maps(out, atl, hgt, rough, nstr)


_W = " Shared T_Understory atlas, _WIND on every LOD, LOD2 cross-card baked from LOD0."
DESC = {
    "Palmetto_Dwarf_A": "Dwarf palmetto (Sabal minor), 1.6 m across, 1.6 m tall: 8 pleated fan leaves on long petioles, 2 dead drooping fronds. Origin base centre." + _W,
    "Palmetto_Dwarf_B": "Dwarf palmetto (Sabal minor), smaller 1.3 m clump: 6 pleated fans, 1 dead frond. Origin base centre." + _W,
    "Fern_Clump_A": "Cinnamon fern clump 1.4 m across, 0.7 m tall, arching fronds + cinnamon fertile fronds. Variants Summer / Fall (russet)." + _W,
    "Fern_Clump_B": "Bracken-like fern clump 1.4 x 1.9 m, 0.65 m tall, horizontal triangular blades. Variants Summer / Fall (rust)." + _W,
    "Grass_Clump_A": "Wiregrass (Aristida stricta) tussock 1.1 m across, 0.6 m blades + seed stalks to 1.05 m. Variants Summer / Fall (straw)." + _W,
    "Grass_Clump_B": "Broomsedge (Andropogon virginicus) clump, culms to 1.4 m, tawny. Variants Summer / Fall (copper-orange)." + _W,
    "Grass_Clump_C": "Green pasture-edge grass clump, 0.8 m with seed heads. Variants Summer / Fall (olive-tan)." + _W,
    "Shrub_WaxMyrtle": "Southern wax myrtle, multi-stem shrub 3.6 m tall, 3.4 m wide, olive leaf clusters, waxy berries. LOD0 2.7k." + _W,
    "Shrub_Yaupon": "Yaupon holly, multi-stem shrub 3.0 m tall, 3.6 m wide, small dark glossy leaves, red berries. LOD0 2.5k." + _W,
    "Bramble_Blackberry": "Blackberry bramble thicket 2.4 x 1.35 m, 1.4 m tall: arching tangled canes, berries. Tiles along fences." + _W,
    "SpanishMoss_Hang_A": "Spanish moss hank 1.4 m long. Origin = top attach point, hangs down -Y; parent under a branch or wire. Strong flutter." + _W,
    "SpanishMoss_Hang_B": "Spanish moss hank 0.6 m long. Origin = top attach point, hangs down -Y; parent under a branch or wire. Strong flutter." + _W,
    "Cattail_Clump": "Broadleaf cattail clump 2.0 m tall. Origin = pond/ditch bed; stands in 0-0.3 m water (wet band baked). Variants Summer / Fall." + _W,
    "Reeds_Clump": "Common reed clump 2.8 m tall with plumes. Origin = ditch bed; stands in 0-0.3 m water (wet band baked). Variants Summer / Fall." + _W,
    "GroundCover_LeafLitter_Patch": "Bottomland leaf-litter patch 2.8 x 2.4 m (oak, sweetgum, gumballs, twigs), draped 140 / 30 tris, MASK with a ragged thinning edge. No wind. Scatter with random yaw, non-uniform XZ scale, overlapping.",
    "GroundCover_PineStraw_Patch": "Longleaf pine-straw patch 2.8 x 2.0 m, draped 140 / 30 tris, MASK with a ragged thinning edge. No wind. Overlap to carpet the ground under pines.",
}
PLACE = {"SpanishMoss_Hang_A": "hang from a branch / fence wire (origin = attach point)", "SpanishMoss_Hang_B": "hang from a branch / fence wire (origin = attach point)",
         "Cattail_Clump": "water edge, bed 0-0.3 m under water", "Reeds_Clump": "water edge, bed 0-0.3 m under water"}
REG = {}
for _aid in list(BUILD) + ["GroundCover_LeafLitter_Patch", "GroundCover_PineStraw_Patch"]:
    REG[_aid] = (lambda q, a=_aid: _register(a, q), "Vegetation", 2 if _aid.startswith("GroundCover") else 3,
                 PLACE.get(_aid, "ground"), DESC[_aid])
AO = {k: dict(off=True) for k in REG}

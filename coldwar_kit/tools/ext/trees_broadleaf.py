"""Louisiana broadleaf trees and swamp props for the 1962 rural-Louisiana vegetation set (owner: broadleaf worker).

Assets (category Vegetation, origin = trunk base on the ground plane, +Y up, metres)
  Oak_Live_A            southern live oak, plantation-alley tree: short buttressed bole splitting low into sweeping limbs,
                        broad dome, Spanish moss curtains (hero, LOD0 <= 20k)
  Oak_Live_B            asymmetric, gnarly roadside live oak: leaning bole, long limbs that droop to the ground and curve back up
  Oak_Live_Young        young live oak 5-7 m, rounder crown, little moss (LOD0 ~5k)
  Cypress_Bald_A/_B     bald cypress 20-30 m: fluted buttress flaring below y=0 (stands in 0.3-0.6 m of water or on dry land),
                        straight tapering bole, conical (A) / flat-topped old (B) crown, feathery two-ranked sprays, light moss;
                        KHR_materials_variants Summer / Fall on the foliage
  Cypress_Bald_OldStump giant early-1900s logged cypress stump: flat weathered saw-cut top, springboard notches, hollow, a
                        sapling and ferns sprouting from the top (no wind, convex hull colliders)
  Cypress_Knees_Cluster 5-9 conical cypress knees 0.3-1.0 m (no wind, no split)
  Sweetgum_A/_B         sweetgum 18-25 m, pyramidal (A) / oval (B), star leaves and hanging gumballs; lean (LOD0 7-9k);
                        KHR_materials_variants Summer / Fall (red-purple-orange-yellow per cluster)

Materials: per species one bark material (opaque, tiling 1 m BC/N/ORM 1024) and one foliage material (alphaMode MASK,
double sided, 1024 PNG atlas holding leaf/needle sprays, Spanish moss strands, resurrection fern, gumballs, and the
end-grain cells used by the break caps and the stump top). LOD3 is an impostor (3 crossed quads + a low horizontal quad)
with its own material on a per-species baked atlas (albedo+alpha PNG, normal JPG), rendered in Python from LOD0
(orthographic, BC x COLOR_0, alpha tested), every variant (and season) in its own cells.

Vertex data: COLOR_0 = baked canopy occlusion (voxel sky visibility, darker / bluer inside, lighter at the shell) times
per-cluster tint jitter, crotch darkening on wood; _WIND RGBA8 = R bend weight, G per-branch phase, B flutter, A hierarchy.
Root extras: wind {height, crown_radius, stiffness}, destruction {cut_height, node}, impostor cells.
Destruction: node Trunk_Upper (pivot = trunk centre at the cut) holds everything above the cut; hidden break caps
BreakCap_Trunk_Stump (root) / BreakCap_Trunk_Upper (under Trunk_Upper) on LOD0-2. Colliders: UCX frusta up the bole
(+ the low limbs of the live oaks); hulls above the cut ride Trunk_Upper (moving hulls).
"""
import math, os
import numpy as np
from core import Mesh, merge, fix_winding

CAT = "Vegetation"
ATL = 1024                      # foliage atlas size (px)
SS = 2                          # supersampling of the painted atlases
_CACHE = {}

# =================================================================== noise
def _hash(ix, iy, seed=0):
    h = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ np.int64((seed * 83492791 + 1013904223) & 0x7fffffff)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / 16777216.0

def pnoise(x, y, px=1 << 20, py=1 << 20, seed=0):
    """Smooth value noise in [-1, 1], periodic with integer periods px, py (lattice units)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ix = np.floor(x); iy = np.floor(y); fx = x - ix; fy = y - iy
    ux = fx * fx * (3 - 2 * fx); uy = fy * fy * (3 - 2 * fy)
    ix = ix.astype(np.int64); iy = iy.astype(np.int64)
    x0, x1 = ix % px, (ix + 1) % px; y0, y1 = iy % py, (iy + 1) % py
    a = _hash(x0, y0, seed); b = _hash(x1, y0, seed); c = _hash(x0, y1, seed); d = _hash(x1, y1, seed)
    return (a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy) * 2 - 1

def pfbm(u, v, fx, fy, octaves=4, seed=0, gain=0.5):
    """Tileable fBm over u, v in [0, 1): base frequency fx, fy (integers), doubling per octave."""
    s = 0.0; a = 1.0; n = 0.0
    for o in range(octaves):
        s = s + a * pnoise(u * fx, v * fy, fx, fy, seed + o * 31); n += a; a *= gain; fx *= 2; fy *= 2
    return s / n

def fbm(x, y, octaves=4, seed=0):
    s = 0.0; a = 1.0; n = 0.0
    for o in range(octaves):
        s = s + a * pnoise(x, y, seed=seed + o * 31); n += a; a *= 0.5; x = np.asarray(x) * 2.03 + 17.3; y = np.asarray(y) * 2.03 - 9.1
    return s / n

def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def worley(u, v, nx, ny, seed=0, jitter=0.85):
    """Tileable cellular noise: F1, F2 distances (in cell units) and the nearest cell id; nx x ny cells over [0,1)^2."""
    x = u * nx; y = v * ny; ix = np.floor(x).astype(np.int64); iy = np.floor(y).astype(np.int64)
    F1 = np.full(x.shape, 9.0); F2 = np.full(x.shape, 9.0); ID = np.zeros(x.shape, np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx = ix + dx; cy = iy + dy; wx = cx % nx; wy = cy % ny
            px = cx + 0.5 + (_hash(wx, wy, seed) - 0.5) * jitter; py = cy + 0.5 + (_hash(wx, wy, seed + 7) - 0.5) * jitter
            d = np.hypot(x - px, y - py); cid = wx * 7919 + wy
            closer = d < F1
            F2 = np.where(closer, F1, np.minimum(F2, d)); ID = np.where(closer, cid, ID); F1 = np.where(closer, d, F1)
    return F1, F2, ID

def C(*rgb): return np.array(rgb, float) / 255.0

def lerp(a, b, t):
    """a, b colours (3,) or images (h,w,3); t scalar or (h,w) map."""
    t = np.asarray(t, float)
    if t.ndim == 2: t = t[..., None]
    return a + (b - a) * t

def normal_from_height(h, strength):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    n = np.dstack([-dx * strength, dy * strength, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)

def _save(out, name, rgb, alpha=None, q=86):
    from PIL import Image
    a = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    if alpha is not None:
        img = Image.fromarray(np.dstack([a, (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)]), "RGBA")
    else:
        img = Image.fromarray(a, "RGB")
    path = os.path.join(out, name)
    if name.endswith(".png"): img.save(path, optimize=True, compress_level=9)
    else: img.save(path, quality=q, optimize=True, subsampling=0 if name.endswith("_N.jpg") else 2)
    return name

def _down(a, f=SS):
    if f == 1: return a
    h, w = a.shape[:2]
    return a.reshape(h // f, f, w // f, f, *a.shape[2:]).mean((1, 3))

def srgb2lin(c): c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin2srgb(c): c = np.clip(np.asarray(c, float), 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# =================================================================== bark (tiling 1 m x 1 m, 1024 px)
BARK_PX = 1024

def _bark_uv(n=BARK_PX):
    v, u = np.mgrid[0:n, 0:n] / n
    return u, v

def _blocks(u, v, ncol, nrow, seed, warp=0.02, gap=(0.10, 0.07)):
    """Tileable bark blocks in wiggly vertical columns broken by tilted cross cracks.
    Returns plate mask (0 furrow .. 1 block top), a per-block random id field and the dome profile."""
    wu = u + warp * pfbm(u, v, 5, 3, 3, seed=seed) + 0.006 * pfbm(u, v, 30, 20, 2, seed=seed + 1)
    cx = wu * ncol; col = np.floor(cx).astype(np.int64); fx = cx - col; colw = col % ncol
    off = _hash(colw, 0, seed + 2); slope = (_hash(colw, 1, seed + 2) - 0.5) * 0.6
    nr = nrow + (np.floor(_hash(colw, 2, seed + 2) * 7).astype(np.int64) - 3)          # rows per column vary (integer: tiles)
    ry = v * nr + off * 4 + slope * fx + 0.08 * pfbm(u, v, 12, 6, 2, seed=seed + 3)
    row = np.floor(ry).astype(np.int64); fy = ry - row
    dx = np.minimum(fx, 1 - fx) + 0.05 * pfbm(u, v, 40, 25, 2, seed=seed + 4)
    dy = np.minimum(fy, 1 - fy) + 0.06 * pfbm(u, v, 30, 40, 2, seed=seed + 5)
    rid = _hash(colw * 131 + 7, row % nr, seed + 6)
    deep = 0.25 + 0.75 * (_hash(colw * 17 + 3, row % nr, seed + 8) > 0.45)           # many cross cracks stay shallow
    plate = sstep(gap[0] * 0.3, gap[0], dx) * (1 - deep * (1 - sstep(gap[1] * 0.3, gap[1], dy)))
    dome = np.sqrt(np.clip(np.minimum(dx / 0.5, 1) * np.minimum(dy / 0.5, 1), 0, 1))
    return plate, rid, dome

def bark_liveoak():
    """Dark grey-black bark, deeply furrowed into irregular blocky ridges: a noise-warped, vertically elongated Voronoi
    furrow network (big blocks) subdivided by a finer, shallower crack network (two scales, varied block sizes)."""
    u, v = _bark_uv()
    wu = u + 0.03 * pfbm(u, v, 3, 5, 4, seed=3) + 0.008 * pfbm(u, v, 12, 6, 2, seed=2); wv = v + 0.02 * pfbm(u, v, 3, 3, 3, seed=4)
    # braided vertical furrows: zero-crossings of two anisotropic noise fields, varied width
    wuB = u + 0.035 * pfbm(u, v, 3, 4, 3, seed=27)
    n1 = np.abs(pfbm(wu, v, 11, 1, 3, seed=29)); n2 = np.abs(pfbm(wuB + 0.41, v, 8, 1, 3, seed=31))
    wid = 0.7 + 0.6 * (0.5 + 0.5 * pfbm(u, v, 5, 3, 2, seed=33))
    furB = sstep(0.01, 0.3 * wid, np.minimum(n1, n2 * 1.15))
    eb = np.minimum(n1, n2); es = eb
    # short, roughly horizontal breaks across the ridges -> blocks of varied height
    hc = np.abs(pfbm(u + 0.02 * pfbm(u, v, 7, 5, 2, seed=35), v, 9, 9, 2, seed=37)) * 0.9
    mask = sstep(-0.35, 0.05, pfbm(u, v, 9, 6, 2, seed=39))
    plate = furB * (1 - mask * (1 - sstep(0.0, 0.22, hc)) * 0.85)
    rid = 0.5 + 0.5 * pfbm(u, v, 14, 7, 2, seed=41)
    rid = np.clip(rid + 0.35 * (_hash(np.floor(wu * 11).astype(np.int64), np.floor((v + 0.3 * pfbm(u, v, 11, 2, 1, seed=43)) * 6).astype(np.int64), 45) - 0.5), 0, 1)
    rough = pfbm(u, v, 64, 64, 3, seed=7); fine = pfbm(u, v, 200, 120, 2, seed=8)
    dome = np.sqrt(np.clip(eb / 0.5, 0, 1))
    fibre = pfbm(wu, v, 90, 12, 3, seed=23)
    h = plate * (0.55 + 0.2 * rid + 0.12 * dome) + (0.1 * rough + 0.12 * fibre) * plate + 0.02 * fine
    blot = pfbm(u, v, 6, 4, 3, seed=12)
    lichen = sstep(0.35, 0.8, pfbm(u, v, 6, 6, 4, seed=9)) * plate
    col = lerp(C(9, 9, 8), C(50, 48, 45), sstep(0.0, 0.5, plate))            # near-black furrows
    col = lerp(col, C(98, 96, 90), sstep(0.5, 0.9, h) * (0.55 + 0.45 * rid) * (0.65 + 0.35 * blot))   # lighter grey ridge tops
    col = lerp(col, C(96, 100, 86), lichen * 0.3)
    col = col * (0.85 + 0.25 * (0.5 + 0.5 * blot) + 0.1 * rough)[..., None]
    ao = 0.35 + 0.65 * sstep(0.0, 0.6, h)
    rgh = 0.9 + 0.07 * (1 - plate)
    return col, normal_from_height(h, 13.0), ao, rgh

def bark_cypress():
    """Fibrous, shreddy bald-cypress bark: long thin vertical strips and ridges separated by narrow grooves, fine
    stringy fibres, a few lifting shreds; grey-brown weathered surface over reddish-brown fresh fibre."""
    u, v = _bark_uv()
    wu = u + 0.03 * pfbm(u, v, 2, 3, 3, seed=31) + 0.006 * pfbm(u, v, 8, 3, 2, seed=36)
    wu2 = u + 0.035 * pfbm(u, v, 3, 6, 3, seed=46)
    s1 = np.abs(pfbm(wu, v, 20, 1, 3, seed=32)); s2 = np.abs(pfbm(wu2 + 0.37, v, 34, 1, 2, seed=38))
    g1 = 1 - sstep(0.0, 0.12, s1); g2 = (1 - sstep(0.0, 0.06, s2)) * sstep(-0.2, 0.3, pfbm(u, v, 6, 3, 2, seed=39))
    fb = pnoise(wu * 420, v * 6, 420, 6, 33) * 0.6 + pnoise(wu * 170, v * 3, 170, 3, 37) * 0.4
    fb2 = pnoise(wu * 900, v * 10, 900, 10, 41)
    sh = sstep(0.3, 0.42, pfbm(wu, v, 64, 4, 2, seed=34)) * (1 - g1)            # lifting shreds on the ridges
    sh_edge = np.clip(sh - np.roll(sh, 3, axis=1), 0, 1)                           # shadow line on one side of a shred
    band = _hash(np.floor((pfbm(wu, v, 14, 2, 2, seed=44) + 1) * 5).astype(np.int64), 3, 45)   # strip-to-strip tone
    h = 1 - 0.8 * g1 - 0.35 * g2 + 0.16 * fb + 0.07 * fb2 + 0.16 * sh + 0.1 * band
    grey = sstep(-0.1, 0.4, pfbm(u, v, 4, 2, 3, seed=35))
    col = lerp(C(104, 88, 72), C(122, 86, 64), sstep(0.1, 0.6, fb) * 0.4)         # grey-brown over reddish fibre
    col = lerp(col, C(132, 124, 112), grey * 0.75 * (1 - sh))                       # weathered grey patches
    col = lerp(col, C(132, 90, 64), sh * 0.45)                                      # fresh reddish shreds
    col = col * (0.8 + 0.26 * fb + 0.12 * fb2 + 0.18 * (band - 0.5))[..., None]
    col = lerp(col, C(34, 24, 18), np.maximum(g1, 0.6 * g2))
    col = col * (1 - 0.45 * sh_edge)[..., None]
    ao = 0.4 + 0.6 * sstep(0.1, 0.9, h)
    rgh = 0.92 - 0.05 * sh
    return col, normal_from_height(h, 9.0), ao, rgh

def bark_sweetgum():
    """Grey-brown bark with deep, interlacing furrows and long corky ridges."""
    u, v = _bark_uv()
    wu = u + 0.03 * pfbm(u, v, 3, 1, 3, seed=51)
    n1 = np.abs(pfbm(wu, v, 10, 1, 3, seed=52)); n2 = np.abs(pfbm(wu + 0.31, v + 0.2, 8, 1, 3, seed=53))
    body = sstep(0.02, 0.15, np.minimum(n1, n2 * 1.15))
    nick = sstep(0.8, 0.97, np.abs(pfbm(u, v, 24, 36, 2, seed=54))) * body
    cork = pfbm(u, v, 110, 70, 3, seed=55)
    h = body * (0.85 + 0.15 * cork) - 0.25 * nick
    col = lerp(C(38, 30, 24), C(108, 98, 86), body)
    col = lerp(col, C(128, 122, 112), sstep(0.75, 1.0, h) * 0.6)
    col = lerp(col, C(70, 58, 48), nick)
    col = col * (0.88 + 0.12 * cork)[..., None]
    ao = 0.45 + 0.55 * sstep(0.0, 0.8, h)
    rgh = 0.9 + 0.06 * (1 - body)
    return col, normal_from_height(h, 9.0), ao, rgh

def _bark_files(out, sp, fn):
    col, n, ao, rough = fn()
    orm = np.dstack([ao, rough, np.zeros_like(ao)])
    return [_save(out, f"T_{sp}_Bark_BC.jpg", col, q=86), _save(out, f"T_{sp}_Bark_N.jpg", n * 0.5 + 0.5, q=86),
            _save(out, f"T_{sp}_Bark_ORM.jpg", orm, q=82)]


# =================================================================== foliage atlas: layout (cheap, deterministic) + painter
# A layout is a list of cells; each cell holds primitives in atlas pixel space (1024 px) and the card polygon derived
# from their extents. The painter rasterises them at SS x into colour, alpha and a tangent-space normal map, and the
# same layout drives the card geometry (polygon cut to the alpha shape, attach point, metres per pixel).

class Cell:
    def __init__(self, kind, rect, mpp, attach="bottom"):
        self.kind, self.rect, self.mpp, self.attach = kind, rect, mpp, attach   # rect (x, y, w, h) px; metres per px
        self.prims = []; self.poly = None
    @property
    def anchor(self):
        x, y, w, h = self.rect
        return {"bottom": (x + w / 2, y + h - 3), "top": (x + w / 2, y + 3), "center": (x + w / 2, y + h / 2)}[self.attach]

def _kdop(pts, rect, nverts=6):
    """Convex 8-DOP around the points, reduced to nverts by dropping the cheapest edges (extending the neighbours),
    never leaving the cell rectangle. Returns (k,2) CCW in image space."""
    pts = np.asarray(pts, float); x, y, w, h = rect
    dirs = [(math.cos(a), math.sin(a)) for a in np.arange(8) * math.pi / 4]
    off = [float((pts @ np.array(d)).max()) for d in dirs]
    def inter(i, j):
        A = np.array([dirs[i], dirs[j]]); return np.linalg.solve(A, [off[i], off[j]])
    lines = list(range(8))
    def poly_of(ls): return np.array([inter(ls[k], ls[(k + 1) % len(ls)]) for k in range(len(ls))])
    def inside(P): return (P[:, 0] >= x - 1e-6).all() and (P[:, 0] <= x + w + 1e-6).all() and (P[:, 1] >= y - 1e-6).all() and (P[:, 1] <= y + h + 1e-6).all()
    def area(P): return 0.5 * abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    while len(lines) > nverts:
        best = None
        for k in range(len(lines)):
            ls = lines[:k] + lines[k + 1:]
            a0, a1 = dirs[ls[(k - 1) % len(ls)]], dirs[ls[k % len(ls)]]
            cr = a0[0] * a1[1] - a0[1] * a1[0]
            if cr <= 1e-6: continue                        # neighbours would not meet (>= 180 deg)
            P = poly_of(ls)
            if not inside(P): continue
            ar = area(P)
            if best is None or ar < best[0]: best = (ar, ls)
        if best is None: break
        lines = best[1]
    P = poly_of(lines)
    P[:, 0] = np.clip(P[:, 0], x, x + w); P[:, 1] = np.clip(P[:, 1], y, y + h)
    return P

# ---------------------------------------------------------------- 2D twig/spray generators (atlas px space)
def _twig(rng, p, ang, length, w0, w1, bend, n=6):
    """Polyline from p at angle ang (radians, image space: 0 = right, -pi/2 = up) bending gently."""
    pts = [np.array(p, float)]; a = ang
    for k in range(n):
        a += bend / n + rng.normal(0, 0.06)
        pts.append(pts[-1] + length / n * np.array([math.cos(a), math.sin(a)]))
    return {"t": "twig", "pts": np.array(pts), "w0": w0, "w1": w1, "cr": rng.random(3)}

def _along(tw, f):
    P = tw["pts"]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = f * L[-1]
    i = min(int(np.searchsorted(L, s, side="right")) - 1, len(P) - 2); t = (s - L[i]) / max(L[i + 1] - L[i], 1e-9)
    d = P[i + 1] - P[i]; return P[i] + d * t, math.atan2(d[1], d[0])

def _leaf(rng, p, ang, L, W, depth, shape="oval", **kw):
    return dict(t="leaf", p=np.array(p, float), a=ang, L=L, W=W, z=depth, shape=shape, cr=rng.random(6),
                tilt=rng.normal(0, 0.35, 2), fold=rng.uniform(0.15, 0.5), **kw)

def _pt_bounds(pr):
    if pr["t"] in ("twig", "strand"): return pr["pts"]
    if pr["t"] == "leaf":
        c, s = math.cos(pr["a"]), math.sin(pr["a"]); ax = np.array([c, s]); px = np.array([-s, c])
        if pr["shape"] == "star":
            return np.array([pr["p"] + ax * pr["L"] * 0.1 + 1.02 * pr["L"] * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)])
        return np.array([pr["p"], pr["p"] + ax * pr["L"], pr["p"] + ax * pr["L"] * 0.5 + px * pr["W"] / 2, pr["p"] + ax * pr["L"] * 0.5 - px * pr["W"] / 2])
    if pr["t"] == "ball": return pr["p"] + pr["r"] * 1.3 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    return np.zeros((0, 2))

def _clip_cell(prims, rect, m=4):
    """Drop primitives poking out of the cell (keeps cells from bleeding into each other)."""
    x, y, w, h = rect; keep = []
    for pr in prims:
        b = _pt_bounds(pr)
        if len(b) and (b[:, 0].min() < x + m or b[:, 0].max() > x + w - m or b[:, 1].min() < y + m or b[:, 1].max() > y + h - m):
            if pr["t"] == "twig":          # truncate at the first point outside the cell
                P = pr["pts"]; ok = (P[:, 0] > x + m) & (P[:, 0] < x + w - m) & (P[:, 1] > y + m) & (P[:, 1] < y + h - m)
                k = int(np.argmin(ok)) if not ok.all() else len(P)
                if k >= 2: pr["pts"] = P[:k]; keep.append(pr)
            continue
        keep.append(pr)
    return keep

def _shoots(rng, base, h, depth, n_kids, len0, ratio, spread, w0, bend=0.35):
    """Recursive 2D twig system filling an upward fan; returns (prims, shoots)."""
    prims, shoots = [], []
    def rec(p, a, L, d, w):
        tw = _twig(rng, p, a, L, w, w * 0.45, rng.normal(0, bend), 6 if d == 0 else 4)
        prims.append(tw); shoots.append(tw)
        if d >= depth: return
        nk = n_kids[d] + int(rng.integers(0, 2))
        for k in range(nk):
            f = 0.15 + 0.75 * (k + 0.3 + 0.5 * rng.random()) / nk
            q, aa = _along(tw, f); side = 1 if (k + d) % 2 else -1
            rec(q, aa + side * rng.uniform(*spread), L * ratio[d] * (1.15 - 0.45 * f), d + 1, w * 0.6)
    rec(np.array(base, float), -math.pi / 2 + rng.normal(0, 0.12), len0 * h, 0, w0)
    return prims, shoots

def spray_liveoak(rng, rect):
    """Live oak twig mass: forked twigs with dense, stiff, oblong 4-8 cm leaves crowded toward the shoot tips."""
    x, y, w, h = rect; mpp = 1.0 / w; px_cm = 0.01 / mpp
    base = (x + w / 2, y + h - 3)
    prims, shoots = _shoots(rng, base, h, 2, (6, 3), rng.uniform(0.78, 0.9), (0.55, 0.55), (0.45, 1.05), 3.2)
    leaves = []
    for tw in shoots:
        Lt = np.linalg.norm(np.diff(tw["pts"], axis=0), axis=1).sum()
        n = max(3, int(Lt / (2.6 * px_cm)))
        for j in range(n):
            f = 0.25 + 0.75 * (j + rng.random() * 0.5) / n
            p, a = _along(tw, f)
            for side in (-1, 1):
                if rng.random() < 0.25: continue
                L = rng.uniform(4.0, 8.0) * px_cm; fs = rng.uniform(0.35, 1.0)
                leaves.append(_leaf(rng, p, a + side * rng.uniform(0.45, 1.3), L * (0.6 + 0.4 * fs), L * rng.uniform(0.38, 0.5) * fs,
                                    rng.random(), "oval", under=rng.random() < 0.1, back=rng.random() < 0.22))
        p, a = _along(tw, 1.0)
        for j in range(4):
            L = rng.uniform(4.0, 7.0) * px_cm
            leaves.append(_leaf(rng, p, a + rng.normal(0, 0.7), L, L * 0.45, rng.random(), "oval", under=False, back=rng.random() < 0.3))
    leaves.sort(key=lambda q: q["z"])
    return _clip_cell(prims + leaves, rect)

def spray_cypress(rng, rect):
    """Bald cypress spray: an arching twig with a few side twigs, carrying alternate, well-spaced deciduous branchlets.
    Each branchlet is a soft fern-like plume 8-17 cm long with flat 1-2 cm needles in two ranks (lacy, see-through)."""
    x, y, w, h = rect; mpp = 0.6 / w; px_cm = 0.01 / mpp
    base = (x + w / 2 + rng.normal(0, 5), y + h - 3)
    prims, shoots = _shoots(rng, base, h, 1, (3,), rng.uniform(0.86, 0.94), (0.72,), (0.3, 0.55), 1.8, 0.3)   # flat elongated sheet
    lets = []
    for tw in shoots:
        Lt = np.linalg.norm(np.diff(tw["pts"], axis=0), axis=1).sum()
        gap = rng.uniform(1.7, 2.3) * px_cm; n = max(3, int(Lt / gap))
        for j in range(n):
            f = 0.1 + 0.9 * j / (n - 1)
            p, a = _along(tw, f); side = 1 if j % 2 else -1
            L = rng.uniform(9, 17) * px_cm * (1.0 - 0.45 * f)
            lets.append(dict(t="branchlet", p=p, a=a + side * rng.uniform(0.95, 1.35), L=L, nl=rng.uniform(1.2, 1.7) * px_cm, z=rng.random(),
                             cr=rng.random(6), fs=rng.uniform(0.6, 1.0), tilt=rng.normal(0, 0.35, 2)))
        p, a = _along(tw, 1.0)
        lets.append(dict(t="branchlet", p=p, a=a, L=rng.uniform(7, 11) * px_cm, nl=1.4 * px_cm, z=rng.random(), cr=rng.random(6),
                         fs=1.0, tilt=rng.normal(0, 0.3, 2)))
    lets.sort(key=lambda q: q["z"])
    out = []
    for b in lets:   # drop whole branchlets that leave the cell
        e = b["p"] + b["L"] * np.array([math.cos(b["a"]), math.sin(b["a"])])
        if x + 6 < e[0] < x + w - 6 and y + 6 < e[1] < y + h - 6: out.append(b)
    return _clip_cell(prims, rect) + out

def _star_ok(pr, rect, m=4):
    b = _pt_bounds(pr); x, y, w, h = rect
    return b[:, 0].min() > x + m and b[:, 0].max() < x + w - m and b[:, 1].min() > y + m and b[:, 1].max() < y + h - m

def spray_sweetgum(rng, rect):
    """Sweetgum shoot: alternate long-petioled star leaves (5 lobes, 10-18 cm), corky twigs."""
    x, y, w, h = rect; mpp = 1.1 / w; px_cm = 0.01 / mpp
    base = (x + w / 2, y + h - 3)
    prims, shoots = _shoots(rng, base, h, 2, (4, 2), rng.uniform(0.7, 0.82), (0.55, 0.5), (0.5, 1.0), 3.4, 0.3)
    leaves = []
    for tw in shoots:
        Lt = np.linalg.norm(np.diff(tw["pts"], axis=0), axis=1).sum()
        n = max(2, int(Lt / (4.5 * px_cm)))
        for j in range(n + 1):
            f = 0.2 + 0.8 * j / n
            p, a = _along(tw, f); side = 1 if j % 2 else -1
            pa = a + side * rng.uniform(0.4, 1.3) if j < n else a + rng.normal(0, 0.3)
            pl = rng.uniform(4, 8) * px_cm
            tip = p + pl * np.array([math.cos(pa), math.sin(pa)])
            L = rng.uniform(10, 17) * px_cm * 0.5     # star "radius"
            lf = _leaf(rng, tip, pa + rng.normal(0, 0.3), L, L, rng.random(), "star", fs=rng.uniform(0.55, 1.0),
                       under=rng.random() < 0.12, back=rng.random() < 0.25)
            lf["pet"] = (p, tip)
            if _star_ok(lf, rect): leaves.append(lf)
    leaves.sort(key=lambda q: q["z"])
    out = []
    for lf in leaves:
        p, tip = lf["pet"]
        out.append({"t": "twig", "pts": np.array([p, (p + tip) / 2 + rng.normal(0, 1.0, 2), tip]), "w0": 1.1, "w1": 0.8, "cr": rng.random(3), "pet": True})
        out.append(lf)
    return _clip_cell(prims, rect) + out

def gumballs(rng, rect):
    """Two to four spiky sweetgum fruits hanging on long stalks from a short twig at the top of the cell."""
    x, y, w, h = rect; mpp = 0.5 / h; px_cm = 0.01 / mpp; out = []
    top = np.array([x + w / 2, y + 4.0])
    out.append({"t": "twig", "pts": np.array([top + (-w * 0.3, 2), top + (0, 0), top + (w * 0.3, 3)]), "w0": 2.0, "w1": 1.4, "cr": rng.random(3)})
    n = int(rng.integers(2, 5))
    for k in range(n):
        sx = top[0] + (k - (n - 1) / 2) * w / (n + 0.5) + rng.normal(0, 2)
        L = rng.uniform(0.45, 0.8) * (h - 30)
        end = np.array([sx + rng.normal(0, 6), y + 6 + L])
        out.append({"t": "twig", "pts": np.array([[sx, y + 5], [(sx + end[0]) / 2 + rng.normal(0, 3), (y + 5 + end[1]) / 2], end]), "w0": 1.0, "w1": 0.8, "cr": rng.random(3)})
        out.append({"t": "ball", "p": end + (0, 1.4 * px_cm), "r": rng.uniform(1.3, 1.7) * px_cm, "cr": rng.random(4)})
    return out

def moss_strands(rng, rect, density=1.0, curl=1.0):
    """Spanish moss clump: thin curly grey-green strands gathered narrow at the top (where it hangs from the limb),
    spreading and thinning downward, ending in ragged tips of very different lengths."""
    x, y, w, h = rect; out = []; cx = x + w / 2
    n = int(110 * density * w / 128); nl = int(rng.integers(6, 10))
    locks = []                                   # strands hang in locks: each lock is a twisted rope of strands
    for j in range(nl):
        x0 = cx + rng.normal(0, w * 0.06); Lk = (h - 12) * (0.25 + 0.75 * rng.random() ** 1.3)
        sp = rng.normal(0, w * 0.17); amp = rng.uniform(1.5, 4.0) * curl; fr = rng.uniform(1.5, 4.0); ph = rng.random() * 6.28
        locks.append((x0, Lk, sp, amp, fr, ph, rng.uniform(2.5, 6.0)))
    for k in range(n):
        x0l, Lk, sp, amp, fr, ph, wl = locks[k % nl]
        y0 = y + 3 + h * 0.05 * rng.random() ** 2
        L = Lk * (0.35 + 0.65 * rng.random() ** 0.7)
        m = max(8, int(L / 6)); t = np.linspace(0, 1, m); tt = t * L / max(Lk, 1)
        rope = rng.random() < 0.7                 # most strands bundle into a rope (keeps alpha coverage in the mips)
        off = rng.normal(0, 1) * wl * (0.3 + tt) * (0.3 if rope else 1.0)
        xs = x0l + sp * tt ** 0.8 + amp * np.sin(2 * math.pi * fr * tt + ph) * tt ** 0.5 + off \
             + 1.2 * np.sin(2 * math.pi * rng.uniform(6, 12) * tt + rng.random() * 6.28) * tt + np.cumsum(rng.normal(0, 0.3, m))
        ys = y0 + L * t + rng.normal(0, 0.3, m)
        xs = np.clip(xs, x + 3, x + w - 3)
        out.append({"t": "strand", "pts": np.c_[xs, ys], "w0": rng.uniform(2.6, 3.6) if rope else rng.uniform(1.6, 2.4), "w1": rng.uniform(1.0, 1.5), "z": rng.random(), "cr": rng.random(4)})
    for k in range(0):        # (disabled) short wisps near the top
        x0 = cx + rng.normal(0, w * 0.1); y0 = y + 3 + rng.random() * h * 0.12; L = rng.uniform(0.05, 0.2) * h
        t = np.linspace(0, 1, 8); ang = rng.uniform(-1.2, 1.2)
        xs = x0 + np.sin(ang) * L * t + rng.normal(0, 0.8, 8); ys = y0 + np.cos(ang) * L * t * 0.6 + L * 0.4 * t
        out.append({"t": "strand", "pts": np.c_[np.clip(xs, x + 3, x + w - 3), ys], "w0": 2.0, "w1": 1.0, "z": rng.random(), "cr": rng.random(4)})
    out.sort(key=lambda q: q["z"])
    return out

def fern_patch(rng, rect):
    """Resurrection / swamp fern: small pinnate fronds rising from a line along the bottom of the cell."""
    x, y, w, h = rect; out = []
    for k in range(int(rng.integers(9, 14))):
        bx = x + w * rng.uniform(0.1, 0.9); base = np.array([bx, y + h - 4])
        ang = -math.pi / 2 + rng.normal(0, 0.55); L = h * rng.uniform(0.45, 0.85)
        tw = _twig(rng, base, ang, L, 1.2, 0.5, rng.normal(0, 0.5), 6); out.append(tw)
        n = int(L / 4.5)
        for j in range(n):
            f = 0.12 + 0.88 * j / max(n - 1, 1)
            p, a = _along(tw, f)
            for side in (-1, 1):
                pl = (1 - 0.75 * f) * rng.uniform(5, 8)
                out.append(_leaf(rng, p, a + side * 1.25, pl, pl * 0.45, rng.random(), "oval", under=False, back=rng.random() < 0.2, fern=True))
    return _clip_cell(out, rect)

ATLAS_DEF = {
    "LiveOak": dict(sprays=[(c * 256, r * 256, 256, 256) for r in range(2) for c in range(4)] + [(0, 512, 256, 256), (256, 512, 256, 256)],
                    fern=(512, 512, 256, 128), grain=(512, 640, 128, 128),
                    moss=[(768, 512, 128, 512), (896, 512, 128, 512)] + [(c * 128, 768, 128, 256) for c in range(6)]),
    "Cypress": dict(sprays=[(c * 256, r * 256, 256, 256) for r in range(2) for c in range(4)] + [(256, 640, 256, 256), (512, 512, 256, 256)],
                    fern=(0, 512, 256, 128), grain=(256, 512, 128, 128), stumptop=(0, 640, 256, 256),
                    moss=[(768, 512, 128, 512), (896, 512, 128, 512), (512, 768, 128, 256), (640, 768, 128, 256)]),
    "Sweetgum": dict(sprays=[(c * 256, r * 256, 256, 256) for r in range(3) for c in range(4)] + [(512, 768, 256, 256), (768, 768, 256, 256)],
                     balls=[(0, 768, 128, 256), (128, 768, 128, 256)], grain=(256, 768, 128, 128)),
}

def atlas_layout(sp):
    """Cells of a species atlas (cached; deterministic)."""
    key = ("layout", sp)
    if key in _CACHE: return _CACHE[key]
    D = ATLAS_DEF[sp]; rng = np.random.default_rng({"LiveOak": 101, "Cypress": 202, "Sweetgum": 303}[sp]); cells = []
    sprayfn = {"LiveOak": spray_liveoak, "Cypress": spray_cypress, "Sweetgum": spray_sweetgum}[sp]
    for r in D["sprays"]:
        c = Cell("spray", r, {"Sweetgum": 1.1, "Cypress": 0.6, "LiveOak": 1.0}[sp] / r[2], "bottom"); c.prims = sprayfn(rng, r); cells.append(c)
    for r in D.get("moss", []):
        c = Cell("moss", r, (1.5 if r[3] > 300 else 0.75) / r[3], "top")
        c.prims = moss_strands(rng, r, density=0.75 if sp == "Cypress" else 1.0); cells.append(c)
    if "fern" in D:
        c = Cell("fern", D["fern"], 0.6 / D["fern"][2], "bottom"); c.prims = fern_patch(rng, D["fern"]); cells.append(c)
    for r in D.get("balls", []):
        c = Cell("balls", r, 0.5 / r[3], "top"); c.prims = gumballs(rng, r); cells.append(c)
    for k in ("grain", "stumptop"):
        if k in D:
            c = Cell(k, D[k], 1.0 / D[k][2], "center"); cells.append(c)
    for c in cells:
        if c.kind in ("grain", "stumptop"):
            x, y, w, h = c.rect; c.poly = np.array([(x + 2, y + 2), (x + w - 2, y + 2), (x + w - 2, y + h - 2), (x + 2, y + h - 2)], float); continue
        pts = []
        for pr in c.prims:
            if pr["t"] == "branchlet":
                d = np.array([math.cos(pr["a"]), math.sin(pr["a"])]); q = np.array([-d[1], d[0]])
                pts += [pr["p"], pr["p"] + d * pr["L"], pr["p"] + d * pr["L"] * 0.5 + q * pr["nl"] * pr["fs"], pr["p"] + d * pr["L"] * 0.5 - q * pr["nl"] * pr["fs"]]
            else: pts += list(_pt_bounds(pr))
        pts.append(c.anchor)
        P = np.array(pts); x, y, w, h = c.rect
        P[:, 0] = np.clip(P[:, 0], x + 1, x + w - 1); P[:, 1] = np.clip(P[:, 1], y + 1, y + h - 1)
        c.poly = _kdop(P, c.rect, 6 if c.kind == "spray" else (5 if c.kind in ("moss", "balls") else 4))
    _CACHE[key] = cells
    return cells

# ---------------------------------------------------------------- painter
class Canvas:
    def __init__(self, n=ATL, ss=SS):
        self.ss = ss; S = n * ss
        self.col = np.zeros((S, S, 3), np.float32); self.a = np.zeros((S, S), np.float32)
        self.nrm = np.zeros((S, S, 3), np.float32); self.nrm[..., 2] = 1
    def box(self, pts, pad):
        S = self.col.shape[0]; P = np.asarray(pts, float) * self.ss
        x0 = int(max(0, math.floor(P[:, 0].min() - pad))); x1 = int(min(S, math.ceil(P[:, 0].max() + pad + 1)))
        y0 = int(max(0, math.floor(P[:, 1].min() - pad))); y1 = int(min(S, math.ceil(P[:, 1].max() + pad + 1)))
        if x1 <= x0 or y1 <= y0: return None
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return (slice(y0, y1), slice(x0, x1)), (X + 0.5) / self.ss, (Y + 0.5) / self.ss     # coordinates in 1024-px units
    def put(self, sl, cov, rgb, nrm):
        cov = np.clip(cov, 0, 1)[..., None]
        if not cov.any(): return
        self.col[sl] = self.col[sl] * (1 - cov) + rgb * cov
        self.nrm[sl] = self.nrm[sl] * (1 - cov) + nrm * cov
        self.a[sl] = self.a[sl] + cov[..., 0] * (1 - self.a[sl])

def _nimg(nx, nup, nz=None):
    """Tangent normal from image-plane components (x right, up = image top)."""
    nz = np.sqrt(np.clip(1 - nx ** 2 - nup ** 2, 0.05, 1)) if nz is None else nz
    n = np.stack([nx, nup, nz], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True)

def _polyline_dist(X, Y, P):
    """Distance to a polyline and the arc-length fraction of the nearest point."""
    d = np.full(X.shape, 1e9, np.float32); f = np.zeros(X.shape, np.float32); sgn = np.zeros(X.shape, np.float32)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; tot = max(L[-1], 1e-6)
    for i in range(len(P) - 1):
        a = P[i]; b = P[i + 1]; ab = b - a; l2 = max(float(ab @ ab), 1e-9)
        t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / l2, 0, 1)
        dx = X - (a[0] + t * ab[0]); dy = Y - (a[1] + t * ab[1]); dd = np.hypot(dx, dy)
        sel = dd < d; d = np.where(sel, dd, d); f = np.where(sel, (L[i] + t * math.sqrt(l2)) / tot, f)
        cr = (ab[0] * dy - ab[1] * dx) / math.sqrt(l2)
        sgn = np.where(sel, np.sign(cr), sgn)
    return d, f, sgn

def paint_stroke(cv, pr, colfn):
    w = max(pr["w0"], pr["w1"]); bx = cv.box(pr["pts"], w * cv.ss + 2)
    if bx is None: return
    sl, X, Y = bx
    d, f, sg = _polyline_dist(X, Y, pr["pts"])
    hw = 0.5 * (pr["w0"] + (pr["w1"] - pr["w0"]) * f)
    cov = np.clip((hw - d) * cv.ss + 0.5, 0, 1)
    if not cov.any(): return
    across = np.clip(d / np.maximum(hw, 1e-3), 0, 1) * sg          # -1..1 across the stroke
    rgb = colfn(pr, f, across)
    # round cross-section: tilt the normal across the stroke (direction perpendicular to the local tangent ~ approximated)
    P = pr["pts"]; dv = P[-1] - P[0]; dv = dv / (np.linalg.norm(dv) + 1e-9); perp = np.array([-dv[1], dv[0]])
    nx = across * 0.8 * perp[0]; nup = -across * 0.8 * perp[1]
    cv.put(sl, cov, rgb, _nimg(nx, nup))

def _leaf_frame(pr):
    c, s = math.cos(pr["a"]), math.sin(pr["a"]); return np.array([c, s]), np.array([-s, c])

def paint_leaf(cv, pr, colfn):
    ax, px = _leaf_frame(pr); L, W = pr["L"], pr["W"]
    if pr["shape"] == "star":
        cen = pr["p"] + ax * L * 0.1; ext = np.array([cen - L * 1.05, cen + L * 1.05])
    else:
        ext = np.array([pr["p"], pr["p"] + ax * L, pr["p"] + ax * L / 2 + px * W / 2, pr["p"] + ax * L / 2 - px * W / 2])
    bx = cv.box(ext, 3)
    if bx is None: return
    sl, X, Y = bx
    if pr["shape"] == "star":
        rx = X - cen[0]; ry = Y - cen[1]
        la = (rx * ax[0] + ry * ax[1]); lp = (rx * px[0] + ry * px[1]) / max(pr.get("fs", 1.0), 0.2)
        r = np.hypot(la, lp) / L; th = np.arctan2(lp, -la)       # th = 0 points away from the petiole (leaf tip)
        th = np.where(th > 0, math.pi - th, -math.pi - th)
        lobes = ((0.0, 1.0), (1.15, 0.9), (-1.15, 0.9), (2.15, 0.62), (-2.15, 0.62))
        prof = np.full(X.shape, 0.36, np.float32); near = np.zeros(X.shape, np.float32)
        for (t0, ln) in lobes:
            dth = np.abs(th - t0); pr_k = ln * np.clip(1 - dth / 0.66, 0, 1) ** 0.62
            near = np.maximum(near, np.clip(1 - dth / 0.09, 0, 1) * (r < ln))
            prof = np.maximum(prof, pr_k)
        sinus = np.abs(np.abs(th) - math.pi) < 0.35                 # cordate base notch
        prof = np.where(sinus, np.minimum(prof, 0.16 + 0.5 * np.abs(np.abs(th) - math.pi)), prof)
        cov = np.clip((prof - r) * L * cv.ss + 0.5, 0, 1)
        lx = np.clip(r / np.maximum(prof, 1e-3), 0, 1); ly = np.clip(th / 2.6, -1, 1)
        vein = near
    else:
        rx = X - pr["p"][0]; ry = Y - pr["p"][1]
        lx = (rx * ax[0] + ry * ax[1]) / L; lyp = (rx * px[0] + ry * px[1])
        xx = np.clip(lx, 0, 1)
        if pr.get("fern"): wp = np.sin(np.pi * xx) ** 0.6 * (1 - 0.2 * xx)
        else: wp = np.sin(np.pi * np.clip(xx * 0.96, 0, 1)) ** 0.7 * (1 - 0.18 * xx)
        hw = np.maximum(wp * W / 2, 1e-3)
        cov = np.clip((hw - np.abs(lyp)) * cv.ss + 0.5, 0, 1) * (lx > 0) * (lx < 1)
        ly = np.clip(lyp / hw, -1, 1)
        vein = np.clip(1 - np.abs(ly) / 0.09, 0, 1) * (lx < 0.92)
    if not cov.any(): return
    rgb = colfn(pr, lx, ly, vein)
    t = pr["tilt"]; fold = pr["fold"] * np.sign(ly) * (np.abs(ly) ** 0.8)
    nl_ax = t[0] * 0.6; nl_px = t[1] * 0.6 - fold * 0.7
    nx = nl_ax * ax[0] + nl_px * px[0]; nup = -(nl_ax * ax[1] + nl_px * px[1])
    cv.put(sl, cov, rgb, _nimg(np.clip(nx, -0.8, 0.8), np.clip(nup, -0.8, 0.8)))

def paint_branchlet(cv, pr, colfn):
    """Pinnate cypress shoot: rachis + two ranks of flat linear needles, analytic comb."""
    ax, px = _leaf_frame(pr); L, nl, fs = pr["L"], pr["nl"], pr["fs"]
    ext = np.array([pr["p"] - ax * 2, pr["p"] + ax * (L + 2), pr["p"] + px * nl * 1.2, pr["p"] - px * nl * 1.2, pr["p"] + ax * L + px * nl, pr["p"] + ax * L - px * nl])
    bx = cv.box(ext, 3)
    if bx is None: return
    sl, X, Y = bx
    rx = X - pr["p"][0]; ry = Y - pr["p"][1]
    s_ = rx * ax[0] + ry * ax[1]; t_ = (rx * px[0] + ry * px[1]) / max(fs, 0.25)
    f = np.clip(s_ / L, 0, 1)
    nlen = nl * (0.55 + 0.45 * np.sin(np.pi * np.clip(f * 0.9 + 0.1, 0, 1))) * (1 - 0.35 * f ** 3)
    ang = 1.15                                                    # needle angle from the rachis (forward-leaning)
    s0 = s_ - np.abs(t_) / math.tan(ang)
    sp = 2.4                                                      # needle spacing (px; ~0.7 cm, slightly exaggerated)
    k = np.round(s0 / sp + 0.5 * (t_ > 0)) - 0.5 * (t_ > 0)
    dn = np.abs(s0 - k * sp) * math.sin(ang)
    wn = 0.5                                                      # needle half width (px @1024)
    on_needle = (np.abs(t_) < nlen) & (s0 > -0.2) & (s0 < L * 0.97)
    cov_n = np.clip((wn - dn) * cv.ss + 0.5, 0, 1) * on_needle * np.clip((nlen - np.abs(t_)) * cv.ss + 0.5, 0, 1)
    cov_r = np.clip((0.55 - np.abs(t_) * fs) * cv.ss + 0.5, 0, 1) * (s_ > -0.5) * (s_ < L)
    # solid plume body under the comb: keeps alpha coverage through the mips (needle detail lives in the colour)
    cov_b = np.clip((nlen * 0.72 - np.abs(t_)) * cv.ss + 0.5, 0, 1) * (s0 > 0.5) * (s_ < L * 0.93) * 0.92
    cov = np.maximum(np.maximum(cov_n, cov_r), cov_b)
    if not cov.any(): return
    lyn = np.clip(t_ / np.maximum(nlen, 1e-3), -1, 1)
    rgb = colfn(pr, f, lyn, cov_r) * (0.8 + 0.2 * np.clip(np.maximum(cov_n, cov_r) / np.maximum(cov, 1e-6), 0, 1))[..., None]
    tl = pr["tilt"]; nl_ax = tl[0] * 0.5; nl_px = tl[1] * 0.5 + 0.25 * np.sign(t_) * np.abs(lyn)
    nx = nl_ax * ax[0] + nl_px * px[0]; nup = -(nl_ax * ax[1] + nl_px * px[1])
    cv.put(sl, cov, rgb, _nimg(np.clip(nx, -0.8, 0.8), np.clip(nup, -0.8, 0.8)))

def paint_ball(cv, pr, colfn):
    r = pr["r"]; bx = cv.box(np.array([pr["p"] - r * 1.4, pr["p"] + r * 1.4]), 2)
    if bx is None: return
    sl, X, Y = bx
    dx = (X - pr["p"][0]) / r; dy = (Y - pr["p"][1]) / r; rr = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    spikes = 1.0 + 0.32 * np.clip(np.cos(13 * th + pr["cr"][0] * 6), 0, 1) ** 6
    cov = np.clip((spikes - rr) * r * cv.ss + 0.5, 0, 1)
    rgb = colfn(pr, rr, th, None)
    z = np.sqrt(np.clip(1 - np.minimum(rr, 1) ** 2, 0.05, 1))
    cv.put(sl, cov, rgb, _nimg(dx * 0.85, -dy * 0.85, z))

def _boxblur(img, r):
    """Separable box blur (edge-clamped) of a (h,w[,c]) float array."""
    out = img.astype(np.float64)
    for ax in (0, 1):
        n = out.shape[ax]; pad = [(0, 0)] * out.ndim; pad[ax] = (r + 1, r)
        p = np.pad(out, pad, mode="edge"); cs = np.cumsum(p, axis=ax)
        hi = np.take(cs, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax); lo = np.take(cs, np.arange(0, n), axis=ax)
        out = (hi - lo) / (2 * r + 1)
    return out

def _dilate(col, a, iters=9):
    """Bleed leaf colour into transparent texels (no dark halos when filtered/mipped)."""
    m = (a > 0.02).astype(np.float64); out = col.astype(np.float64).copy(); filled = m > 0
    for k in range(iters):
        r = 2 ** min(k, 6)
        cb = _boxblur(out * filled[..., None], r); wb = _boxblur(filled.astype(np.float64), r)
        ok = (wb > 1e-4) & ~filled
        out[ok] = cb[ok] / wb[ok][:, None]; filled |= ok
    return out.astype(np.float32)

# ---------------------------------------------------------------- colour models (season aware)
def _jit(c, cr, s=0.10, hue=0.0, hue_to=None):
    c = np.asarray(c, float) * (1 + s * (cr[0] - 0.5) * 2)
    if hue_to is not None: c = c + (np.asarray(hue_to, float) - c) * hue * cr[1]
    return c

SWEETGUM_FALL = [   # per-cell dominant palettes (sRGB 0-255): deep red, burgundy-purple, orange, yellow, mixed
    [(196, 30, 30), (166, 20, 34), (220, 56, 28)], [(132, 32, 74), (160, 40, 64), (110, 28, 70)],
    [(240, 110, 24), (226, 84, 20), (250, 144, 34)], [(246, 196, 44), (236, 172, 32), (220, 200, 70)],
    [(206, 36, 28), (238, 104, 24), (250, 188, 46), (136, 32, 70)], [(244, 150, 30), (214, 54, 26), (186, 180, 46)],
    [(176, 24, 40), (132, 30, 74), (226, 66, 26)], [(248, 184, 40), (236, 120, 26), (210, 48, 30)],
]

def leaf_colour(sp, season, cell_i):
    """Returns colfn for leaves/branchlets/strands/balls of a species and season."""
    def twig(pr, f, across):
        base = {"LiveOak": C(70, 62, 52), "Cypress": C(112, 80, 56), "Sweetgum": C(98, 84, 62)}[sp]
        if pr.get("pet"): base = C(120, 110, 60) if season == "Summer" else C(130, 60, 30)
        c = base * (0.85 + 0.25 * pr["cr"][0]) * (1 - 0.25 * np.abs(across))[..., None]
        if sp == "Sweetgum" and not pr.get("pet"):     # corky wings: pale ridged edge
            c = lerp(c, C(150, 135, 110), np.clip(np.abs(across) - 0.6, 0, 1) * 1.5)
        return c
    def strand(pr, f, across):
        g = C(116, 122, 94) * (0.78 + 0.3 * pr["cr"][0]) * (0.7 + 0.3 * pr["z"])
        g = lerp(g, C(100, 108, 88), pr["cr"][1] * 0.5)
        g = g * (1 - 0.2 * np.abs(across))[..., None]
        return lerp(g, C(140, 148, 124), np.clip(f - 0.6, 0, 1) * 0.5)
    def leaf(pr, lx, ly, vein):
        cr = pr["cr"]; z = pr["z"]
        if pr.get("fern"):
            c = _jit(C(62, 88, 36), cr, 0.15, 0.4, C(96, 110, 40))
        elif sp == "LiveOak":
            if pr.get("under"): c = _jit(C(84, 106, 44), cr, 0.08)
            else: c = _jit(C(42, 94, 16), cr, 0.16, 0.5, C(66, 116, 18) if cr[2] < 0.5 else C(30, 80, 18))
            if pr.get("back"): c = lerp(c, C(120, 140, 40), 0.45)            # backlit: brighter, yellower
        elif sp == "Sweetgum":
            if season == "Summer":
                c = _jit(C(66, 112, 36), cr, 0.14, 0.5, C(108, 136, 38) if cr[2] < 0.6 else C(50, 96, 44))
                if pr.get("back"): c = lerp(c, C(146, 170, 48), 0.4)
            else:
                pal = SWEETGUM_FALL[cell_i % len(SWEETGUM_FALL)]
                c = _jit(C(*pal[int(cr[3] * len(pal)) % len(pal)]), cr, 0.14)
                if cr[4] < 0.18: c = lerp(c, C(96, 110, 36), 0.55)          # a few late-turning leaves
                if pr.get("back"): c = lerp(c, c * 1.3 + C(30, 20, 0), 0.5)
            if pr.get("under"): c = lerp(c, C(150, 150, 120), 0.3)
        else:
            c = _jit(C(54, 92, 34), cr, 0.14)
        lxc = np.clip(lx, 0, 1)
        shade = (0.86 + 0.14 * lxc) * (1 - 0.08 * np.sign(ly) * pr["fold"]) * (0.78 + 0.22 * z)
        col = c * shade[..., None]
        col = lerp(col, np.minimum(c * 1.45 + C(18, 18, 6), 1), vein * (0.45 if sp != "Sweetgum" else 0.35))
        if sp == "Sweetgum" and season == "Fall" and cr[5] < 0.35:           # some leaves still green-veined / blotched
            col = lerp(col, C(110, 104, 34), np.clip(1 - lxc * 1.6, 0, 1)[..., None] * 0.6 if np.ndim(lxc) else 0)
        return col
    def branchlet(pr, f, ly, rach):
        cr = pr["cr"]
        if season == "Summer": c = _jit(C(146, 172, 66), cr, 0.14, 0.5, C(112, 148, 54) if cr[2] < 0.5 else C(170, 184, 74))
        else:
            c = _jit(C(184, 104, 50), cr, 0.14, 0.55, C(156, 88, 46) if cr[2] < 0.5 else C(204, 134, 68))
            if cr[3] < 0.15: c = lerp(c, C(176, 146, 78), 0.5)
        col = c * (0.78 + 0.22 * pr["z"]) * (0.9 + 0.1 * np.abs(ly))[..., None]
        return lerp(col, np.minimum(c * 1.2, 1), rach * 0.5)
    def ball(pr, rr, th, _):
        c = C(96, 122, 50) if season == "Summer" else C(98, 68, 42)
        c = c * (0.85 + 0.25 * pr["cr"][1])
        return c * (1.05 - 0.4 * np.clip(rr, 0, 1) ** 2)[..., None] * (0.85 + 0.15 * np.clip(np.cos(13 * th), 0, 1))[..., None]
    return dict(twig=twig, strand=strand, leaf=leaf, branchlet=branchlet, ball=ball)

def paint_grain(cv, rect, kind, sp):
    """End grain: pale fresh wood with growth rings and radial checks, dark cambium and bark at the rim (break caps);
    'stumptop' = weathered grey saw-cut end grain of the logged cypress stump."""
    x, y, w, h = rect; S = cv.ss
    sl = (slice(y * S, (y + h) * S), slice(x * S, (x + w) * S))
    Y, X = np.mgrid[0:h * S, 0:w * S] / S
    dx = (X - w / 2) / (w / 2 - 2); dy = (Y - h / 2) / (h / 2 - 2); r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    rings = 0.5 + 0.5 * np.sin(r * (60 if kind == "grain" else 90) + 2.0 * fbm(dx * 3, dy * 3, 3, seed=5))
    checks = np.clip(1 - np.abs(np.sin(th * 7 + 1.5 * fbm(r * 4, th, 2, seed=6))) / 0.05, 0, 1) * (r > 0.15)
    if kind == "grain":
        wood = {"LiveOak": C(196, 160, 118), "Cypress": C(206, 160, 112), "Sweetgum": C(212, 186, 150)}[sp]
        heart = {"LiveOak": C(150, 108, 74), "Cypress": C(170, 112, 70), "Sweetgum": C(170, 140, 110)}[sp]
        col = lerp(heart, wood, sstep(0.2, 0.6, r)); col = col * (0.88 + 0.12 * rings)[..., None]
        splint = 0.5 + 0.5 * fbm(dx * 30, dy * 3, 3, seed=7)
        col = col * (0.85 + 0.2 * splint)[..., None] * (1 - 0.4 * checks * 0.5)[..., None]
        bark = {"LiveOak": C(40, 38, 36), "Cypress": C(110, 70, 48), "Sweetgum": C(90, 80, 68)}[sp]
        col = lerp(col, C(120, 80, 50), sstep(0.80, 0.84, r))
        col = lerp(col, bark, sstep(0.84, 0.88, r))
        hgt = 0.3 * splint - 0.6 * checks
    else:
        col = lerp(C(100, 97, 90), C(128, 124, 115), rings) * (0.8 + 0.2 * (0.5 + 0.5 * fbm(dx * 8, dy * 8, 3, seed=8)))[..., None]
        moss = sstep(0.2, 0.6, fbm(dx * 3, dy * 3, 4, seed=9)) * sstep(0.6, 0.85, r)
        col = lerp(col, C(84, 96, 60), moss * 0.7)
        deep = np.clip(1 - np.abs(np.sin(th * 5 + 2 * fbm(r * 3, th, 2, seed=10))) / 0.035, 0, 1) * (r > 0.3)
        col = col * (1 - 0.65 * np.maximum(checks * 0.6, deep))[..., None]
        col = lerp(col, C(40, 34, 28), sstep(0.42, 0.38, r))              # hollow heart (rotted out)
        hgt = 0.2 * rings - 0.8 * np.maximum(checks * 0.6, deep)
    n = normal_from_height(hgt * 6, 1.0)
    cv.col[sl] = col; cv.a[sl] = 1.0; cv.nrm[sl] = n

def paint_atlas(sp, season="Summer"):
    key = ("atlas", sp, season)
    if key in _CACHE: return _CACHE[key]
    cells = atlas_layout(sp); cv = Canvas()
    si = 0
    for c in cells:
        cf = leaf_colour(sp, season, si if c.kind == "spray" else 0)
        if c.kind == "spray": si += 1
        if c.kind in ("grain", "stumptop"): paint_grain(cv, c.rect, c.kind, sp); continue
        for pr in c.prims:
            t = pr["t"]
            if t == "twig": paint_stroke(cv, pr, cf["twig"])
            elif t == "strand": paint_stroke(cv, pr, cf["strand"])
            elif t == "leaf": paint_leaf(cv, pr, cf["leaf"])
            elif t == "branchlet": paint_branchlet(cv, pr, cf["branchlet"])
            elif t == "ball": paint_ball(cv, pr, cf["ball"])
    col = _down(cv.col); a = _down(cv.a); n = _down(cv.nrm)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    col = _dilate(col, a)
    _CACHE[key] = (col, a, n)
    return col, a, n


# =================================================================== skeleton
UP = np.array([0.0, 1.0, 0.0])

def _norm(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def resample(P, n):
    """n points uniformly spaced in arc length along polyline P."""
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(t, s, P[:, k]) for k in range(3)]].T

def catmull(ctrl, n=48):
    """Centripetal-ish Catmull-Rom through control points, resampled to n points by arc length."""
    C_ = np.asarray(ctrl, float); C_ = np.vstack([2 * C_[0] - C_[1], C_, 2 * C_[-1] - C_[-2]]); out = []
    for i in range(1, len(C_) - 2):
        p0, p1, p2, p3 = C_[i - 1], C_[i], C_[i + 1], C_[i + 2]
        for t in np.linspace(0, 1, 16, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(C_[-2])
    return resample(np.array(out), n)

def bezier(p0, d0, p3, d3, k0=0.35, k3=0.35, n=24):
    p0 = np.asarray(p0, float); p3 = np.asarray(p3, float); L = np.linalg.norm(p3 - p0)
    p1 = p0 + _norm(d0) * L * k0; p2 = p3 - _norm(d3) * L * k3
    t = np.linspace(0, 1, n)[:, None]
    B = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
    return resample(B, n)

def wiggle(P, amp, freq, rng, ends=(True, True)):
    """Sinuous displacement perpendicular to the path (smooth noise), fading at the pinned ends."""
    P = np.asarray(P, float).copy(); n = len(P); t = np.linspace(0, 1, n)
    env = np.ones(n)
    if ends[0]: env *= np.sin(np.clip(t, 0, 1) * math.pi / 2) ** 1.2
    if ends[1]: env *= np.sin(np.clip(1 - t, 0, 1) * math.pi / 2) ** 0.8
    sd = rng.integers(0, 1 << 30)
    nx = fbm(t * freq, np.full(n, 0.3), 3, seed=int(sd) % 10000); ny = fbm(t * freq, np.full(n, 5.7), 3, seed=int(sd + 7) % 10000)
    nz = fbm(t * freq, np.full(n, 9.1), 3, seed=int(sd + 13) % 10000)
    P += np.c_[nx, ny * 0.6, nz] * amp * env[:, None]
    return P

class Br:
    """A branch: polyline P (n,3), radius r (n,), hierarchy level, parent and attach arc length on it."""
    def __init__(self, P, r, lvl, parent=None, at=0.0, rng=None, wind_gain=0.3):
        self.P = np.asarray(P, float); self.r = np.asarray(r, float); self.lvl = lvl; self.parent = parent; self.at = at
        self.kids = []; self.phase = float(rng.random()) if rng is not None else 0.0
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]; self.L = float(self.s[-1])
        self.R0 = parent.wind(at) if parent is not None else 0.0; self.wg = wind_gain
        self.dead = False
        if parent is not None: parent.kids.append(self)
    def at_s(self, s):
        s = float(np.clip(s, 0, self.L)); i = min(int(np.searchsorted(self.s, s, side="right")) - 1, len(self.P) - 2)
        t = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        p = self.P[i] + (self.P[i + 1] - self.P[i]) * t; d = _norm(self.P[i + 1] - self.P[i]); r = self.r[i] + (self.r[i + 1] - self.r[i]) * t
        return p, d, r
    def wind(self, s):
        """Bend weight (raw, normalised per tree later): parent's value at the attach point + own quadratic rise."""
        f = np.clip(np.asarray(s, float) / max(self.L, 1e-6), 0, 1)
        return self.R0 + self.wg * f ** 2

def taper(n, r0, r1, p=1.0):
    t = np.linspace(0, 1, n); return r0 + (r1 - r0) * t ** p

def all_branches(root):
    out, st = [], [root]
    while st:
        b = st.pop(); out.append(b); st += b.kids[::-1]
    return out

# =================================================================== wood mesher
def _frames(P, seam_dir=None):
    T_ = np.gradient(P, axis=0); T_ = _norm(T_)
    ref = np.array([0.0, -1.0, 0.0]) if seam_dir is None else np.asarray(seam_dir, float)
    n0 = ref - T_[0] * (ref @ T_[0])
    if np.linalg.norm(n0) < 1e-3: n0 = np.cross(T_[0], [1.0, 0, 0])
    n0 = _norm(n0); Ns = [n0]
    for i in range(1, len(P)):
        v = np.cross(T_[i - 1], T_[i]); sv = np.linalg.norm(v); nn = Ns[-1]
        if sv > 1e-9:
            v /= sv; ang = math.acos(np.clip(T_[i - 1] @ T_[i], -1, 1))
            nn = nn * math.cos(ang) + np.cross(v, nn) * math.sin(ang) + v * (v @ nn) * (1 - math.cos(ang))
        nn = nn - T_[i] * (nn @ T_[i]); Ns.append(_norm(nn))
    Ns = np.array(Ns); return T_, Ns, np.cross(T_, Ns)

def ring_stations(br, spacing, smin, smax, extra=()):
    """Arc lengths of the rings: spacing ~ k * radius, clamped; forced stations (cut height) included."""
    s = [0.0]
    while s[-1] < br.L - 1e-6:
        _, _, r = br.at_s(s[-1]); s.append(min(br.L, s[-1] + float(np.clip(spacing * r, smin, smax))))
    if len(s) >= 3 and s[-1] - s[-2] < 0.35 * smin: s.pop(-2)
    for e in extra:
        if 0 < e < br.L:
            j = int(np.argmin(np.abs(np.array(s) - e)))
            if abs(s[j] - e) < 0.3 * smin and 0 < j < len(s) - 1: s[j] = e
            else: s.append(e)
    return np.array(sorted(set(np.round(s, 6))))

def tube(br, sides, st, tile=1.0, shape=None, tip=True, collar=0.0, rmul=None, arc_uv=False):
    """Sweep the branch at stations st with `sides` around. shape(theta, s, y) -> radius multiplier (flutes, buttress).
    Returns dict P, N, UV, I, S (vertex arc length), ring (vertex ring index), k (vertex index around)."""
    st = np.asarray(st, float); Q = np.array([br.at_s(x)[0] for x in st]); R = np.array([br.at_s(x)[2] for x in st])
    if collar > 0:   # branch collar: swells into the parent
        r0 = R[0]; R = R * (1 + collar * np.exp(-st / (1.2 * r0 + 1e-6)))
    if rmul is not None: R = R * rmul(st)
    T_, Nn, Bn = _frames(Q)
    th = np.linspace(0, 2 * math.pi, sides + 1)
    n = len(st); W = sides + 1
    ang = np.broadcast_to(th, (n, W)); ss = np.broadcast_to(st[:, None], (n, W))
    mul = np.ones((n, W)) if shape is None else shape(ang, ss, Q[:, 1][:, None] + 0 * ang)
    dirs = np.cos(ang)[..., None] * Nn[:, None, :] + np.sin(ang)[..., None] * Bn[:, None, :]
    P = Q[:, None, :] + dirs * (R[:, None] * mul)[..., None]
    # numeric normals over the grid (handles taper and flutes)
    dth = np.roll(P[:, :-1], -1, axis=1) - np.roll(P[:, :-1], 1, axis=1); dth = np.concatenate([dth, dth[:, :1]], axis=1)
    ds = np.gradient(P, axis=0)
    N = _norm(np.cross(dth, ds))
    flip = np.einsum("ijk,ijk->ij", N, dirs) < 0; N[flip] *= -1
    rref = float(np.interp(br.L * 0.3, st, R)); u_rep = max(1, int(round(2 * math.pi * rref / tile)))
    U = np.broadcast_to(th / (2 * math.pi) * u_rep, (n, W)); V = np.broadcast_to(st[:, None] / tile, (n, W))
    if arc_uv:   # flared/fluted trunks: U by true arc length per ring (bark strips fan out over the buttress; one seam line)
        seg = np.linalg.norm(np.diff(P, axis=1), axis=2); cl = np.c_[np.zeros(n), np.cumsum(seg, axis=1)]
        per = cl[:, -1]; jr = int(np.argmin(np.abs(Q[:, 1] - 1.0)))      # repeat count from the perimeter ~1 m up
        u_rep = max(1, int(round(float(np.sqrt(per[jr] * float(np.interp(br.L * 0.3, st, per)))) / tile)))
        U = cl / np.maximum(per[:, None], 1e-9) * u_rep
    vo = (br.phase * 7.31) % 1.0
    P = P.reshape(-1, 3); N = N.reshape(-1, 3); UV = np.c_[U.reshape(-1), V.reshape(-1) + vo]
    idx = np.arange(n * W).reshape(n, W)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, :-1].ravel(); d = idx[1:, 1:].ravel()
    I = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    S = np.repeat(st, W); ring = np.repeat(np.arange(n), W); kk = np.tile(np.arange(W), n)
    if tip:
        tp, td, _ = br.at_s(br.L); tp = tp + td * R[-1] * 1.2
        P = np.vstack([P, tp]); N = np.vstack([N, td]); UV = np.vstack([UV, [u_rep * 0.5, (br.L + R[-1]) / tile + vo]])
        t_i = len(P) - 1; last = idx[-1]
        I = np.r_[I, np.c_[last[:-1], last[1:], np.full(sides, t_i)]]
        S = np.r_[S, br.L]; ring = np.r_[ring, n]; kk = np.r_[kk, 0]
    m = {"P": P, "N": N, "UV": UV, "I": I, "S": S, "ring": ring, "k": kk, "Q": Q, "R": R, "T": T_, "Nn": Nn, "Bn": Bn, "st": st}
    _orient(m)
    return m

def _orient(m):
    t = m["P"][m["I"]]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); vn = m["N"][m["I"]].sum(1)
    bad = np.einsum("ij,ij->i", fn, vn) < 0; m["I"][bad] = m["I"][bad][:, ::-1]

# =================================================================== canopy field: density, hull normals, sky visibility
def _blur3(G, r):
    for ax in range(3):
        n = G.shape[ax]; pad = [(0, 0)] * 3; pad[ax] = (r + 1, r)
        p = np.pad(G, pad, mode="constant"); cs = np.cumsum(p, axis=ax)
        G = (np.take(cs, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(cs, np.arange(0, n), axis=ax)) / (2 * r + 1)
    return G

class Field:
    """Leaf-area density on a voxel grid (cards splatted by area), blurred. Gives hull normals (-grad) and sky visibility."""
    def __init__(self, pts, area, vox=0.7, blur=1, extra_lo=None, extra_hi=None):
        pts = np.asarray(pts, float)
        lo = pts.min(0) - 3 * vox; hi = pts.max(0) + 3 * vox
        if extra_lo is not None: lo = np.minimum(lo, extra_lo); hi = np.maximum(hi, extra_hi)
        self.lo, self.vox = lo, vox; self.shape = tuple(np.ceil((hi - lo) / vox).astype(int) + 1)
        G = np.zeros(self.shape)
        f = (pts - lo) / vox; i0 = np.floor(f).astype(int); fr = f - i0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2])
                    np.add.at(G, (np.clip(i0[:, 0] + dx, 0, self.shape[0] - 1), np.clip(i0[:, 1] + dy, 0, self.shape[1] - 1),
                                  np.clip(i0[:, 2] + dz, 0, self.shape[2] - 1)), w * area)
        G /= vox ** 3
        self.G = _blur3(G, blur) if blur else G
        self.Gs = _blur3(self.G, 2)              # smoother copy for hull normals
    def sample(self, P, smooth=False):
        G = self.Gs if smooth else self.G
        f = (np.asarray(P, float) - self.lo) / self.vox; i0 = np.floor(f).astype(int); fr = f - i0; out = np.zeros(len(f))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2])
                    ix = i0[:, 0] + dx; iy = i0[:, 1] + dy; iz = i0[:, 2] + dz
                    ok = (ix >= 0) & (iy >= 0) & (iz >= 0) & (ix < self.shape[0]) & (iy < self.shape[1]) & (iz < self.shape[2])
                    v = np.zeros(len(f)); v[ok] = G[ix[ok], iy[ok], iz[ok]]; out += w * v
        return out
    def hull_normal(self, P, fallback):
        h = self.vox * 1.0; g = np.zeros((len(P), 3))
        for k in range(3):
            e = np.zeros(3); e[k] = h
            g[:, k] = self.sample(P + e, True) - self.sample(P - e, True)
        n = -g; L = np.linalg.norm(n, axis=1)
        fb = _norm(fallback); weak = L < 1e-3 * max(self.Gs.max(), 1e-9)
        n = n / np.maximum(L, 1e-12)[:, None]; n[weak] = fb[weak]
        return _norm(0.75 * n + 0.25 * fb)
    def visibility(self, P, k_ext=0.5, reach=14.0, ndir=14, ground=True):
        """Mean transmittance to the sky over a cosine-weighted set of upper-hemisphere directions."""
        P = np.asarray(P, float); rng = np.random.default_rng(5); dirs = []
        gold = math.pi * (3 - math.sqrt(5))
        for i in range(ndir):
            z = 1 - (i + 0.5) / ndir                    # cos(elevation from zenith), uniform in z -> cosine-ish weighting via sqrt
            el = math.sqrt(z); rr = math.sqrt(max(0, 1 - el * el)); a = i * gold
            dirs.append((rr * math.cos(a), el, rr * math.sin(a)))
        dirs = np.array(dirs); step = self.vox * 0.8; nst = int(reach / step)
        vis = np.zeros(len(P))
        for d in dirs:
            acc = np.zeros(len(P))
            for k in range(1, nst + 1):
                acc += self.sample(P + d * (k * step + 0.2))
            vis += np.exp(-k_ext * acc * step)
        return vis / len(dirs)


# =================================================================== cards
def _rot(v, axis, ang):
    axis = _norm(axis); v = np.asarray(v, float)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * (axis @ v) * (1 - math.cos(ang))

def card_geo(cells, cards):
    """cards: list of dict(cell, p, u, n, scale, phase, R, lvl, tint, flutter). Returns P, card-normal, UV, I, per-vertex
    card index and flutter weight (0 at the anchor, 1 at the far edge)."""
    P, Nc, UV, I, cid, fl = [], [], [], [], [], []; off = 0
    for ci, cd in enumerate(cards):
        c = cells[cd["cell"]]; poly = c.poly; ax, ay = c.anchor; sc = c.mpp * cd["scale"]
        X = (poly[:, 0] - ax) * sc; Y = (ay - poly[:, 1]) * sc
        u = _norm(cd["u"]); n = _norm(cd["n"] - u * (cd["n"] @ u)); rt = np.cross(u, n)
        pts = cd["p"] + X[:, None] * rt + Y[:, None] * u
        k = len(poly)
        P.append(pts); Nc.append(np.tile(n, (k, 1))); UV.append(poly / ATL)
        d = np.hypot(X, Y); fl.append(np.clip(d / max(d.max(), 1e-6), 0, 1) * cd.get("flutter", 1.0))
        tri = np.array([(0, j, j + 1) for j in range(1, k - 1)]) + off
        g = np.cross(pts[tri[:, 1] - off] - pts[tri[:, 0] - off], pts[tri[:, 2] - off] - pts[tri[:, 0] - off])
        tri[(g @ n) < 0] = tri[(g @ n) < 0][:, ::-1]
        I.append(tri); cid.append(np.full(k, ci)); off += k
    if not P: return None
    return np.vstack(P), np.vstack(Nc), np.vstack(UV), np.vstack(I), np.concatenate(cid), np.concatenate(fl)

def thin(points, target, rng):
    """Greedy blue-noise subset of about `target` points (indices), spread evenly in space."""
    P = np.asarray(points, float); n = len(P)
    if target >= n: return np.arange(n)
    order = rng.permutation(n); ext = P.max(0) - P.min(0)
    lo, hi = 0.0, float(np.linalg.norm(ext))
    best = order[:target]
    for _ in range(18):
        d = 0.5 * (lo + hi); keep = []; grid = {}
        for i in order:
            key = tuple(np.floor(P[i] / max(d, 1e-6)).astype(int)); ok = True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                            if np.sum((P[i] - P[j]) ** 2) < d * d: ok = False; break
                        if not ok: break
                    if not ok: break
                if not ok: break
            if ok: keep.append(i); grid.setdefault(key, []).append(i)
        if len(keep) >= target: lo = d; best = keep
        else: hi = d
        if abs(len(keep) - target) <= max(2, target // 50) and len(keep) >= target: break
    return np.array(best[:max(target, 1)] if len(best) > target else best)

# =================================================================== helpers: meshes, wind, colour
WIND_A = {0: 0.0, 1: 1 / 3, 2: 2 / 3, 3: 2 / 3, 4: 2 / 3}

def mk(P, N, UV, I, mat, COL=None, WIND=None, node=None, pivot=None, extras=None):
    m = Mesh(P, N, UV, I, mat)
    if COL is not None: m.COL = np.clip(np.asarray(COL, float), 0, 1)
    if WIND is not None: m.WIND = np.clip(np.asarray(WIND, float), 0, 1)
    if node is not None: m.node = node; m.pivot = tuple(float(x) for x in pivot)
    if extras: m.extras = extras
    return m

def sub_mesh(d, tri_sel):
    """Extract triangles (bool mask) of a tube dict into compact arrays."""
    I = d["I"][tri_sel]; used = np.unique(I); remap = -np.ones(len(d["P"]), int); remap[used] = np.arange(len(used))
    return used, remap[I]

DARK_LEAF = np.array([0.45, 0.48, 0.45])      # canopy interior tint (COL multiplies base colour)
DARK_BARK = np.array([0.58, 0.6, 0.66])

def occl_col(vis, dark, gamma=0.8):
    v = np.clip(vis, 0, 1) ** gamma
    return dark[None, :] + (1 - dark)[None, :] * v[:, None]

# =================================================================== convex hulls (UCX)
def chull(P, eps=1e-7):
    """Incremental 3D convex hull -> Mesh 'UCX' with outward triangles."""
    P = np.unique(np.round(np.asarray(P, float), 4), axis=0)
    i0 = int(np.argmin(P[:, 0])); i1 = int(np.argmax(np.linalg.norm(P - P[i0], axis=1)))
    d = P[i1] - P[i0]; t = np.cross(P - P[i0], d); i2 = int(np.argmax(np.linalg.norm(t, axis=1)))
    n = np.cross(P[i1] - P[i0], P[i2] - P[i0]); i3 = int(np.argmax(np.abs((P - P[i0]) @ n)))
    F = [(i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)]
    inner = P[[i0, i1, i2, i3]].mean(0)
    def orient(f):
        a, b, c = P[list(f)]; nn = np.cross(b - a, c - a)
        return f if np.dot(nn, a - inner) > 0 else (f[0], f[2], f[1])
    F = [orient(f) for f in F]
    for p in np.random.default_rng(0).permutation(len(P)):
        if p in (i0, i1, i2, i3): continue
        x = P[p]; vis = []
        for f in F:
            a, b, c = P[list(f)]; nn = np.cross(b - a, c - a); nl = np.linalg.norm(nn)
            if nl > 0 and np.dot(nn / nl, x - a) > eps: vis.append(f)
        if not vis: continue
        es = {}
        for f in vis:
            for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])): es[e] = es.get(e, 0) + 1
        horizon = [e for e in es if (e[1], e[0]) not in es]
        vs = set(vis); F = [f for f in F if f not in vs] + [(e[0], e[1], p) for e in horizon]
    used = sorted({i for f in F for i in f}); rm = {o: k for k, o in enumerate(used)}
    Q = P[used]; I = np.array([[rm[i] for i in f] for f in F])
    m = Mesh(Q, Q - Q.mean(0), np.zeros((len(Q), 2)), I, "UCX"); fix_winding(m)
    return m

def frustum_pts(a, b, ra, rb, n=8):
    """Points of a frustum around segment a-b (rings perpendicular to it), circumscribing radii ra, rb."""
    a = np.asarray(a, float); b = np.asarray(b, float); t = _norm(b - a)
    e1 = _norm(np.cross(t, [0, 1, 0] if abs(t[1]) < 0.9 else [1, 0, 0])); e2 = np.cross(t, e1); k = 1 / math.cos(math.pi / n)
    out = []
    for c, r in ((a, ra), (b, rb)):
        for i in range(n):
            th = 2 * math.pi * i / n; out.append(c + (e1 * math.cos(th) + e2 * math.sin(th)) * r * k)
    return np.array(out)


# =================================================================== tree model: skeleton + anchors -> LOD meshes
SP_MATS = {"LiveOak": ("M_LiveOak_Bark", "M_LiveOak_Leaf"), "Cypress": ("M_Cypress_Bark", "M_Cypress_Leaf"),
           "Sweetgum": ("M_Sweetgum_Bark", "M_Sweetgum_Leaf")}

class Tree:
    """sp: species; trunk: root Br; anchors: list of dict(p, d, br, s); moss/ferns/balls: lists of dict;
    P: dict of species/variant parameters (see the species builders)."""
    def __init__(self, aid, sp, trunk, anchors, moss, ferns, balls, P):
        self.aid, self.sp, self.trunk, self.anchors, self.moss, self.ferns, self.balls, self.P = aid, sp, trunk, anchors, moss, ferns, balls, P
        self.branches = all_branches(trunk)
        self.cells = atlas_layout(sp)
        self.cell_ix = {k: [i for i, c in enumerate(self.cells) if c.kind == k] for k in ("spray", "moss", "fern", "balls", "grain", "stumptop")}
        self.H = max(float(b.P[:, 1].max()) for b in self.branches)
        A = np.array([a["p"] for a in anchors]) if anchors else np.zeros((1, 3))
        self.crown_c = A.mean(0)
        self.crown_r = float(np.percentile(np.hypot(A[:, 0] - trunk.P[0, 0], A[:, 2] - trunk.P[0, 2]), 95)) if anchors else 1.0
        rng = np.random.default_rng(P["seed"] + 991)
        self.Rmax = max(max(float(b.wind(b.L)) for b in self.branches), 1e-6) * 1.08
        # canopy field from the LOD0 card set (area-weighted anchors)
        s0 = P["card"]; nf0 = P["fan"][0]; ca = s0 * s0 * 0.62 * nf0
        lo = np.array([b.P.min(0) for b in self.branches]).min(0); hi = np.array([b.P.max(0) for b in self.branches]).max(0)
        self.field = Field(A, ca, vox=P.get("vox", 0.8), blur=1, extra_lo=lo - 2, extra_hi=hi + 2)
        self.hn = self.field.hull_normal(A, _norm(A - self.crown_c + (0, 0.3 * self.crown_r, 0)))
        self.arnd = rng.random((len(anchors), 8))
        od = sum(self.field.sample(A + self.hn * (0.5 * k)) for k in range(1, 7))   # leaf area between anchor and the open sky
        self.outer = 1 - (od - od.min()) / (np.ptp(od) + 1e-9)                       # 1 = outer shell
        # cut / split point on the trunk
        tP = trunk.P; ys = tP[:, 1]; cut_h = P["cut"]
        j = int(np.argmax(ys >= cut_h)); t = (cut_h - ys[j - 1]) / max(ys[j] - ys[j - 1], 1e-9)
        self.cut_s = float(trunk.s[j - 1] + t * (trunk.s[j] - trunk.s[j - 1]))
        self.pivot = trunk.at_s(self.cut_s)[0]

    # ---------------------------------------------------------------- wood
    def wood(self, q):
        L = self.P["lod"][q]; out = []
        for b in self.branches:
            if b.lvl > L["maxlvl"] or getattr(b, "lod_max", 9) < q: continue
            if b.lvl > 0 and b.r[0] < L.get("rmin", 0): continue
            sides = L["sides"][min(b.lvl, len(L["sides"]) - 1)]
            k, smin, smax = L["sp"][min(b.lvl, len(L["sp"]) - 1)]
            extra = ((self.cut_s,) + tuple(self.P.get("trunk_st", ())[q] if "trunk_st" in self.P else ())) if b.lvl == 0 else ()
            st = ring_stations(b, k, smin, smax, extra)
            shape = (lambda a, s, y, q=q: self.P["shape"](a, s, y, q)) if (b.lvl == 0 and "shape" in self.P) else None
            d = tube(b, sides, st, tile=1.0, shape=shape, tip=b.lvl > 0 or self.P.get("trunk_tip", False),
                     collar=(0.28 if q == 0 else 0.18) if b.lvl > 0 else 0.0, arc_uv=bool(self.P.get("arc_uv")) and b.lvl == 0)
            d["br"] = b; out.append(d)
        return out

    def _wood_attrs(self, d):
        b = d["br"]; n = len(d["P"])
        R = np.clip(b.wind(d["S"]) / self.Rmax, 0, 1)
        W = np.c_[R, np.full(n, b.phase), np.zeros(n), np.full(n, WIND_A.get(b.lvl, 2 / 3))]
        vis = self.field.visibility(d["P"] + d["N"] * 0.15, k_ext=self.P["kext"], ndir=10)
        col = occl_col(vis, DARK_BARK, 1.0)
        # crotch darkening around every child junction on this branch and at this branch's own base
        J = []
        for c in b.kids:
            p, _, r = c.at_s(min(c.L * 0.3, b.at_s(c.at)[2] * 1.1)); J.append((p, r))
        if b.parent is not None:
            p, _, r = b.at_s(min(b.L * 0.3, b.parent.at_s(b.at)[2] * 1.1)); J.append((p, r))
        if J:
            f = np.ones(n)
            for p, r in J:
                dd = np.linalg.norm(d["P"] - p, axis=1); f = np.minimum(f, 1 - 0.38 * np.exp(-(dd / (2.2 * r + 0.02)) ** 2))
            col = col * f[:, None]
        if self.P.get("limb_green") and b.lvl in (1, 2):   # resurrection fern / moss greening on the upper side of limbs
            up = np.clip((d["N"][:, 1] - 0.25) / 0.6, 0, 1) * (0.5 + 0.5 * fbm(d["P"][:, 0] * 0.7, d["P"][:, 2] * 0.7 + d["P"][:, 1], 2, seed=3))
            col = col * (1 - np.clip(up, 0, 1)[:, None] * np.array([0.18, 0.04, 0.24]))
        if self.P.get("stain") and b.lvl == 0:   # water / mud stain band around the base
            Pp = d["P"]; edge = self.P["stain"] + 0.1 * fbm(np.arctan2(Pp[:, 2], Pp[:, 0]) * 2.0, Pp[:, 1] * 0.2, 2, seed=9)
            f = sstep(-0.12, 0.06, Pp[:, 1] - edge)[:, None]
            col = col * (np.array([0.46, 0.43, 0.38]) * (1 - f) + f)
        return np.clip(col, 0.2, 1), W

    # ---------------------------------------------------------------- foliage
    def foliage_cards(self, q, n_cards=None):
        """Fanned spray cards at (a blue-noise subset of) the anchors. LOD0 keeps P['card'] size; lower LODs keep the
        LOD0 leaf area with fewer, larger cards."""
        P = self.P; A = self.anchors; n = len(A)
        if not n: return []
        rng = np.random.default_rng(P["seed"] + 17 * q)
        nf = P["fan"][q]
        if n_cards is None: n_cards = int(self.n0 * P["lod"][q]["cards"])
        elif q > 0 and n_cards > n * nf: nf = min(3, math.ceil(n_cards / n))
        na = max(1, min(n, n_cards // nf))
        Ap = np.array([a["p"] for a in A])
        if na >= n: idx = np.arange(n)
        else:   # keep the outer shell dense, thin the interior first
            keep = np.argsort(-(self.outer + 0.35 * rng.random(n)))[:min(n, int(na * 1.3))]
            idx = keep[thin(Ap[keep], na, rng)]
        s0 = P["card"]; sc = s0 if q == 0 else s0 * math.sqrt(self.n0 / max(len(idx) * nf, 1)) * 0.92
        sprays = self.cell_ix["spray"]; cards = []
        ent = [(A[i], self.arnd[i], self.hn[i], A[i]["p"]) for i in idx]
        if q == 0 and n_cards > n * nf:   # spare budget -> an extra layer of sprays just outside the outer shell
            w = self.outer ** 3; w = w / w.sum()
            for i in rng.choice(n, (n_cards - n * nf) // nf, p=w):
                hn = self.hn[i]; t = rng.normal(0, 0.35, 3); t -= hn * (t @ hn)
                ent.append((A[i], rng.random(8), hn, A[i]["p"] + hn * rng.uniform(0.25, 0.7) + t))
        for a, r8, hn, pa in ent:
            if P.get("flat"): hn = _norm(hn * (1 - P["flat"]) + UP * P["flat"])
            u0 = _norm(_norm(a["d"]) * 0.55 + hn * 0.45 + (r8[:3] - 0.5) * 0.5)
            n0 = hn - u0 * (hn @ u0)
            if np.linalg.norm(n0) < 1e-3: n0 = UP - u0 * u0[1]
            n0 = _norm(n0)
            spread = {1: [0.0], 2: [-0.75, 0.75], 3: [-1.0, 0.0, 1.0], 4: [-1.2, -0.4, 0.4, 1.2]}[nf]
            if P.get("fan_k"): spread = [x_ * P["fan_k"] for x_ in spread]
            scale = sc * (0.85 + 0.3 * r8[3])
            cell0 = sprays[int(r8[4] * len(sprays)) % len(sprays)]
            p = pa - u0 * (scale - s0) * 0.5 if q else pa
            br = a["br"]; Rw = float(np.clip(br.wind(a["s"]) / self.Rmax, 0, 1))
            for j, ang in enumerate(spread):
                nn = _rot(n0, u0, ang + (r8[5] - 0.5) * 0.4)
                if nn @ hn < 0: nn = -nn
                uu = _rot(u0, nn, (r8[6] - 0.5) * 0.6)
                cell = sprays[(sprays.index(cell0) + j * 3) % len(sprays)]
                cards.append(dict(cell=cell, p=p, u=uu, n=nn, scale=scale, phase=br.phase, R=Rw, kind="leaf", tint=r8[7]))
        return cards

    def moss_cards(self, q):
        if not self.moss: return []
        L = self.P["lod"][q]; frac = L.get("moss", 1.0); rng = np.random.default_rng(self.P["seed"] + 5 + q)
        M = self.moss
        idx = np.arange(len(M)) if frac >= 1 else thin(np.array([m["p"] for m in M]), max(1, int(len(M) * frac)), rng)
        mcells = self.cell_ix["moss"]; cards = []
        longc = [c for c in mcells if self.cells[c].rect[3] > 300]; shortc = [c for c in mcells if self.cells[c].rect[3] <= 300]
        grow = math.sqrt(len(M) / max(len(idx), 1)) if frac < 1 else 1.0
        for i in idx:
            m = M[i]; Lm = m["len"] * min(grow, 1.5); cl = longc if Lm > 0.85 else shortc
            cell = cl[m["k"] % len(cl)]; c = self.cells[cell]
            scale = Lm / (c.rect[3] * c.mpp); wscale = m["w"] / (c.rect[2] * c.mpp * scale)
            br = m["br"]; Rw = float(np.clip(br.wind(m["s"]) / self.Rmax, 0, 1))
            for j, yaw in enumerate((m["yaw"], m["yaw"] + 1.25 + 0.3 * (m["t"] - 0.5))):
                nn = np.array([math.cos(yaw), 0, math.sin(yaw)])
                cj = cl[(m["k"] + 3 * j) % len(cl)]; sj = scale * (1.0 if j == 0 else 0.7 + 0.25 * m["t"])
                cards.append(dict(cell=cj, p=m["p"], u=_norm(UP + nn * 0.06 * (j - 0.5)), n=nn, scale=sj, wscale=min(2.2, max(0.7, wscale)) * min(grow, 1.4),
                                  phase=br.phase, R=Rw, kind="moss", tint=m["t"]))
        return cards

    def fern_cards(self, q):
        if not self.ferns or q >= 2: return []
        fc = self.cell_ix["fern"]; cards = []
        for i, f in enumerate(self.ferns[:: (1 if q == 0 else 2)]):
            t = f["t"]; u = _norm(UP - t * t[1]); u = _rot(u, t, f["roll"])
            br = f["br"]; Rw = float(np.clip(br.wind(f["s"]) / self.Rmax, 0, 1))
            cards.append(dict(cell=fc[0], p=f["p"], u=u, n=np.cross(t, u), scale=f["scale"], phase=br.phase, R=Rw, kind="fern", tint=0.5, flutter=0.5))
        return cards

    def ball_cards(self, q):
        if not self.balls or q >= 2: return []
        bc = self.cell_ix["balls"]; cards = []
        for i, g in enumerate(self.balls[:: (1 if q == 0 else 2)]):
            br = g["br"]; Rw = float(np.clip(br.wind(g["s"]) / self.Rmax, 0, 1))
            for j, yaw in enumerate((g["yaw"], g["yaw"] + 1.4)):
                cards.append(dict(cell=bc[(i + j) % len(bc)], p=g["p"], u=UP, n=np.array([math.cos(yaw), 0, math.sin(yaw)]), scale=1.0,
                                  phase=br.phase, R=Rw, kind="ball", tint=0.5))
        return cards

    def card_mesh(self, cards):
        if not cards: return None
        for cd in cards:     # moss width scaling: squeeze the polygon horizontally by moving u/n frame scale (applied below)
            pass
        geo = card_geo(self.cells, cards)
        Pv, Nc, UV, I, cid, fl = geo
        ws = np.array([cd.get("wscale", 1.0) for cd in cards])[cid]
        if (ws != 1).any():   # horizontal squeeze of moss curtains around the anchor
            anc = np.array([cd["p"] for cd in cards])[cid]; uu = np.array([_norm(cd["u"]) for cd in cards])[cid]
            rel = Pv - anc; along = np.einsum("ij,ij->i", rel, uu)[:, None] * uu
            Pv = anc + along + (rel - along) * ws[:, None]
        kind = np.array([cd["kind"] for cd in cards])[cid]
        hull = self.field.hull_normal(Pv, Nc)
        N = _norm(0.7 * hull + 0.3 * Nc)
        mo = kind == "moss"
        if mo.any():   # moss: soft outward/up normal so curtains stay lit, never black
            out = Pv[mo] - self.trunk.P[0]; out[:, 1] = 0; out = _norm(out)
            cn = Nc[mo] * np.sign(np.einsum("ij,ij->i", Nc[mo], out))[:, None]
            N[mo] = _norm(0.35 * out + 0.08 * UP + 0.57 * cn)
            Nc[mo] = cn
        # keep shading normal on the front side of the card plane (winding check / no inverted backs)
        dp = np.einsum("ij,ij->i", N, Nc); bad = dp < 0.08
        N[bad] = _norm(N[bad] - Nc[bad] * (dp[bad] - 0.08)[:, None])
        vis = self.field.visibility(Pv + N * 0.2, k_ext=self.P["kext"], ndir=12)
        dark = np.where(mo[:, None], np.array([0.44, 0.46, 0.42]), DARK_LEAF)
        col = dark + (1 - dark) * (np.clip(vis, 0, 1) ** 0.85)[:, None]
        tint = np.array([cd["tint"] for cd in cards])[cid]
        jit = np.c_[0.94 + 0.06 * tint, 0.95 + 0.05 * (1 - np.abs(tint - 0.5) * 2), 0.92 + 0.08 * (1 - tint)]
        col = col * jit
        R = np.array([cd["R"] for cd in cards])[cid]; ph = np.array([cd["phase"] for cd in cards])[cid]
        W = np.c_[np.clip(R + 0.04 * fl, 0, 1), ph, fl, np.ones(len(Pv))]
        return Pv, N, UV, I, np.clip(col, 0.4, 1), W

    # ---------------------------------------------------------------- break caps
    def caps(self, d_trunk, q):
        st = d_trunk["st"]; rc = int(np.argmin(np.abs(st - self.cut_s)))
        W = int(d_trunk["k"].max()); ring = d_trunk["P"][(d_trunk["ring"] == rc) & (d_trunk["k"] < W)]
        c = d_trunk["Q"][rc]; T_ = d_trunk["T"][rc]; n = len(ring)
        rel = ring - c; rmax = float(np.linalg.norm(rel, axis=1).max())
        rng = np.random.default_rng(self.P["seed"] + 77)
        fr = (1.0, 0.985, 0.74, 0.48, 0.22) if q < 2 else (1.0, 0.985, 0.5)
        pts = []; jag = []
        for ri, f in enumerate(fr):
            for k in range(n):
                p = c + rel[k] * f * (0.985 if ri else 1.0)
                h = 0.0 if ri < 2 else (rng.uniform(-0.06, 0.16) * rmax * (1 - f) * 1.6 * (1 if (k + ri) % 2 else 0.35))
                pts.append(p + T_ * h); jag.append(h)
        pts.append(c + T_ * rng.uniform(0.12, 0.25) * rmax); pts = np.array(pts)
        I = []
        for ri in range(len(fr) - 1):
            for k in range(n):
                a = ri * n + k; b = ri * n + (k + 1) % n; cc = (ri + 1) * n + k; dd = (ri + 1) * n + (k + 1) % n
                I += [(a, b, dd), (a, dd, cc)]
        ce = len(pts) - 1; last = (len(fr) - 1) * n
        I += [(last + k, last + (k + 1) % n, ce) for k in range(n)]
        I = np.array(I)
        g = self.cells[self.cell_ix["grain"][0]]; gx, gy, gw, gh = g.rect
        e1 = _norm(rel[0]); e2 = np.cross(T_, e1)
        lr = pts - c; UVc = np.c_[(gx + gw / 2 + (lr @ e1) / rmax * (gw / 2 - 4)) / ATL, (gy + gh / 2 + (lr @ e2) / rmax * (gh / 2 - 4)) / ATL]
        out = []
        for side, sgn, node in (("Stump", 1, "BreakCap_Trunk_Stump"), ("Upper", -1, "BreakCap_Trunk_Upper")):
            Nv = np.tile(T_ * sgn, (len(pts), 1)); II = I.copy()
            gg = np.cross(pts[II[:, 1]] - pts[II[:, 0]], pts[II[:, 2]] - pts[II[:, 0]]) @ (T_ * sgn)
            II[gg < 0] = II[gg < 0][:, ::-1]
            # facet normals blended in so the splinters catch light
            fn = np.zeros_like(pts); tri = pts[II]; fnn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            for kk in range(3): np.add.at(fn, II[:, kk], fnn)
            Nv = _norm(0.5 * Nv + 0.5 * _norm(fn))
            Wd = np.c_[np.zeros(len(pts)), np.full(len(pts), self.trunk.phase), np.zeros(len(pts)), np.zeros(len(pts))]
            out.append(mk(pts, Nv, UVc, II, SP_MATS[self.sp][1], COL=np.ones((len(pts), 3)), WIND=Wd, node=node,
                          pivot=self.pivot if side == "Upper" else c,
                          extras={"hidden": True, "break_cap": "Trunk", "side": side}))
        return out

    # ---------------------------------------------------------------- hulls
    def hulls(self, d_trunk):
        st = d_trunk["st"]; rc = int(np.argmin(np.abs(st - self.cut_s))); H = []
        stump = d_trunk["P"][d_trunk["ring"] <= rc]
        H.append(chull(stump[:: max(1, len(stump) // 120)]))
        tb = self.trunk; top_s = self.P.get("bole_top", tb.L)
        segs = np.linspace(self.cut_s, min(top_s, tb.L), self.P.get("bole_hulls", 3) + 1)
        for a, b in zip(segs[:-1], segs[1:]):
            pa, _, ra = tb.at_s(a); pb, _, rb = tb.at_s(b)
            mul = self.P.get("hull_rmul", lambda y: 1.0)
            h = chull(frustum_pts(pa, pb, ra * mul(pa[1]) * 1.02, rb * mul(pb[1]) * 1.02)); h.node = "Trunk_Upper"; H.append(h)
        for b in self.branches:      # big low limbs (live oak)
            if b.lvl != 1 or not self.P.get("limb_hulls"): continue
            low = np.nonzero(b.P[:, 1] - b.r < self.P["limb_hulls"])[0]
            if not len(low): continue
            s_end = float(b.s[low.max()]); s0 = b.at_s(0)[2] * 1.2
            n = int(min(4, max(1, math.ceil((s_end - s0) / 3.5))))
            for a_, b_ in zip(np.linspace(s0, s_end, n + 1)[:-1], np.linspace(s0, s_end, n + 1)[1:]):
                pa, _, ra = b.at_s(a_); pb, _, rb = b.at_s(b_)
                mid = b.P[(b.s >= a_) & (b.s <= b_)]
                dev = 0.0
                if len(mid):
                    ab = _norm(pb - pa); rel = mid - pa; dev = float(np.linalg.norm(rel - np.outer(rel @ ab, ab), axis=1).max())
                h = chull(frustum_pts(pa, pb, ra + dev * 0.8, rb + dev * 0.8, 8)); h.node = "Trunk_Upper"; H.append(h)
        return H

    # ---------------------------------------------------------------- assembly
    def build(self, q):
        bark, leaf = SP_MATS[self.sp]; ms = []
        woods = self.wood(q); d_trunk = woods[0]
        rc = int(np.argmin(np.abs(d_trunk["st"] - self.cut_s)))
        extras = self.root_extras()
        for d in woods:
            col, W = self._wood_attrs(d)
            if d["br"] is self.trunk:
                tri_ring = d["ring"][d["I"]].max(1); stump = tri_ring <= rc
                for sel, node in ((stump, None), (~stump, "Trunk_Upper")):
                    used, I2 = sub_mesh(d, sel)
                    ms.append(mk(d["P"][used], d["N"][used], d["UV"][used], I2, bark, COL=col[used], WIND=W[used], node=node,
                                 pivot=self.pivot, extras=extras if node is None else None))
            else:
                ms.append(mk(d["P"], d["N"], d["UV"], d["I"], bark, COL=col, WIND=W, node="Trunk_Upper", pivot=self.pivot))
        ms += self.caps(d_trunk, q)
        other = self.moss_cards(q) + self.fern_cards(q) + self.ball_cards(q)
        if q == 0:   # spend what is left of the LOD0 budget on spray cards (hexagons, 4 tris each)
            used_t = sum(len(m.I) for m in ms) + sum(len(self.cells[c["cell"]].poly) - 2 for c in other)
            self.n0 = max(60, int((self.P["budget"] - used_t) // 4))
        elif not hasattr(self, "n0"): self.build(0)
        fc = self.foliage_cards(q, self.n0 if q == 0 else None)
        if q == 0: self.n0 = len(fc)
        cards = fc + other
        cm = self.card_mesh(cards)
        if cm is not None:
            Pv, N, UV, I, col, W = cm
            ms.append(mk(Pv, N, UV, I, leaf, COL=col, WIND=W, node="Trunk_Upper", pivot=self.pivot))
        for m in ms: fix_winding(m)
        return ms, (self.hulls(d_trunk) if q == 0 else [])

    def root_extras(self):
        P = self.P
        return {"wind": {"height": round(self.H, 2), "crown_radius": round(self.crown_r, 2), "stiffness": P["stiffness"]},
                "destruction": {"cut_height": P["cut"], "node": "Trunk_Upper", "pivot": [round(float(x), 4) for x in self.pivot],
                                "caps": ["BreakCap_Trunk_Stump", "BreakCap_Trunk_Upper"]},
                "lod_distances_m": [0, 25, 60, 150], "species": P["species_name"]}


# =================================================================== southern live oak
def _rad(th): return np.array([math.cos(th), 0.0, math.sin(th)])

def dome_env(v):
    """Crown envelope height over the ground for the live oak (a broad dome, optionally offset / elliptic)."""
    cx, cz = v["cc"]; Rx, Rz = v["Rc"]; rot = v.get("crot", 0.0); Hc = v["H"]; ye = v["y_edge"]; ex = v.get("dome_exp", 0.55)
    c, s = math.cos(rot), math.sin(rot)
    def env(x, z):
        dx, dz = x - cx, z - cz; u = (dx * c + dz * s) / Rx; w = (-dx * s + dz * c) / Rz; rn2 = u * u + w * w
        return ye + (Hc - ye) * max(0.0, 1 - rn2) ** ex - max(0.0, math.sqrt(rn2) - 1) * 3.0
    return env

def oak_shape(rt_flare=0.55, lobes=5, lobe_amp=0.24, a0=0.4):
    def shape(a, s, y, q):
        yy = y + 0.35
        fl = 1 + rt_flare * np.exp(-yy / 0.55)
        if q >= 2: return fl
        lob = 1 + lobe_amp * np.exp(-yy / 0.75) * (np.clip(np.cos(lobes * (a - a0) + 0.6 * np.sin(2 * a)), 0, 1) ** 2 - 0.25)
        irr = 1 + 0.035 * np.sin(3 * a + 1.7 * y) + 0.02 * np.sin(7 * a - y)
        return fl * lob * irr
    return shape

OAK_V = {
    "Oak_Live_A": dict(seed=11, H=15.5, cc=(0.0, 0.0), Rc=(15.0, 14.5), y_edge=3.2, split=2.7, rt=0.78, lean=(0.015, 0.0),
                       limbs=[("ascend", 0.0, 0.62), ("sweep", 1.05, 0.95), ("droop", 2.1, 1.02), ("ascend", 3.0, 0.55),
                              ("sweep", 3.75, 0.92), ("sweep", 4.6, 0.98), ("sweep", 5.45, 0.9)],
                       gnarl=0.8, moss=300, ferns=60, kext=0.42, name="southern live oak (Quercus virginiana), plantation-alley form"),
    "Oak_Live_B": dict(seed=23, H=13.6, cc=(3.2, 1.0), Rc=(15.5, 12.5), crot=0.25, y_edge=2.4, split=1.9, rt=0.84, lean=(0.075, 0.03),
                       limbs=[("droop", 0.15, 1.12), ("sweep", 0.9, 1.0), ("ascend", 1.7, 0.5), ("sweep", 2.6, 0.72),
                              ("sweep", 3.5, 0.85), ("ascend", 4.4, 0.55), ("sweep", 5.4, 1.05)],
                       gnarl=1.5, moss=280, ferns=55, kext=0.42, name="southern live oak (Quercus virginiana), asymmetric roadside form"),
    "Oak_Live_Young": dict(seed=31, H=6.3, cc=(0.0, 0.0), Rc=(3.6, 3.4), y_edge=1.7, split=1.25, rt=0.15, lean=(0.03, -0.02), dome_exp=0.5,
                           limbs=[("ascend", 0.3, 0.85), ("ascend", 1.9, 0.8), ("sweep", 3.4, 0.95), ("ascend", 4.9, 0.8)],
                           gnarl=0.6, moss=16, ferns=0, kext=0.5, young=True, name="young southern live oak (Quercus virginiana)"),
}

def oak_tree(aid):
    v = OAK_V[aid]; rng = np.random.default_rng(v["seed"]); young = v.get("young", False)
    H = v["H"]; env = dome_env(v); Rspread = max(v["Rc"]); g = v["gnarl"]
    # ---- trunk: short, thick, buttressed; splits low
    ht = v["split"]; rt = v["rt"]; lx, lz = v["lean"]
    top = np.array([lx * ht * 1.6, ht + 0.5 * rt, lz * ht * 1.6])
    ctrl = [(0, -0.35, 0), (lx * 0.3, 0.6, lz * 0.3), (top[0] * 0.55 + rng.normal(0, 0.05), ht * 0.6, top[2] * 0.55 + rng.normal(0, 0.05)), top]
    tP = catmull(ctrl, 18)
    trunk = Br(tP, taper(18, rt * 1.02, rt * 0.62, 2.2), 0, rng=rng, wind_gain=0.04)
    branches = []; anchors = []
    # ---- primary limbs
    for kind, th0, lf in v["limbs"]:
        th0 = th0 + rng.normal(0, 0.12)
        L = Rspread * lf * (0.62 if kind == "ascend" else 0.92) * (1.0 if not young else 1.0)
        s_att = trunk.L * rng.uniform(0.5, 0.72)
        base, _, rpar = trunk.at_s(s_att); yb = float(base[1])
        y0 = float(trunk.P[-1, 1]) - 0.15 * rt + rng.uniform(-0.25, 0.25) * rt; rho0 = rt * rng.uniform(0.3, 0.45)
        e0 = math.radians(rng.uniform(32, 45))
        r0 = rt * (0.5 if not young else 0.62) * (1.05 if kind != "ascend" else 0.92) * rng.uniform(0.92, 1.08)
        if kind == "ascend":
            yt = min(H * 0.8, y0 + L * 0.85)
            cy = [(0, y0), (0.12 * L, y0 + 0.28 * (yt - y0)), (0.45 * L, y0 + 0.72 * (yt - y0)), (0.78 * L, y0 + 0.93 * (yt - y0)), (L, yt)]
        elif kind == "sweep":
            peak = y0 + 0.17 * L * math.tan(e0) + 0.7; drop = min(rng.uniform(1.0, 2.3) * (L / 13), peak - 3.2)
            cy = [(0, y0), (0.1 * L, y0 + 0.1 * L * math.tan(e0) * 1.3), (0.3 * L, peak - 0.25), (0.52 * L, peak), (0.78 * L, peak - 0.55 * drop),
                  (0.95 * L, peak - drop), (L, peak - drop + 0.35)]
        else:   # droop: long uneven sag with a kink, rests on the ground at ONE point, then rises irregularly
            gr = 0.32 if not young else 0.1
            a1, a2, a3 = rng.uniform(-0.25, 0.25, 3); tc = rng.uniform(0.64, 0.74)
            cy = [(0, y0), (0.09 * L, y0 + 0.09 * L * math.tan(e0) * 1.4), (0.24 * L, y0 + 0.15 * L * math.tan(e0) + 0.3 + a1),
                  (0.38 * L, 0.7 * y0 + 2.2 + a2), (0.47 * L, 0.62 * y0 + 1.9 + 0.4 * a3),   # flattish kink before the fall
                  (0.58 * L, 1.05 + a1), (tc * L, gr), (min(0.95, tc + 0.07) * L, gr + 0.5 + 0.3 * a2),
                  (min(0.97, tc + 0.16) * L, 1.0 + rng.uniform(0.0, 0.6)), (L, rng.uniform(1.9, 2.8))]
        cy = [(0.0, yb)] + [(rho0 + rho * (1 - rho0 / L), yy) for rho, yy in cy]   # rise inside the bole, then fork out of its top
        tw = [th0 + 0.18 * g * fbm(np.array([k * 0.7 + th0 * 3]), np.array([0.5]), 2, seed=v["seed"])[0] for k in range(len(cy))]
        ctrl = [base + _rad(t_) * rho + UP * (yy - yb) for (rho, yy), t_ in zip(cy, tw)]
        P = catmull(ctrl, 60)
        P = wiggle(P, 0.32 * g * (L / 14) * (0.6 if young else 1.0), 4.0, rng, ends=(True, False))
        n = len(P); t = np.linspace(0, 1, n)
        rr = r0 * (1 - 0.84 * t ** 0.8) * (1 + 0.25 * np.exp(-t / 0.05)); rr = np.maximum(rr, 0.045 if not young else 0.018)
        if kind == "droop":   # make the sagging limb rest on the ground: lowest underside at y = -0.04
            low = P[:, 1] - rr; j = int(np.argmin(low[n // 3:])) + n // 3; dz = -0.04 - low[j]
            bump = np.exp(-((t - t[j]) / 0.09) ** 2); P[:, 1] += dz * bump
        limb = Br(P, rr, 1, trunk, s_att, rng, wind_gain=0.16); limb.kind = kind; branches.append(limb)
    # ---- secondaries: short, crooked, rising 25-60 deg off the limbs; tertiaries spread flat; anchors (+ virtual twigs) at the ends
    tb0 = trunk.P[0]; ysz = 0.55 if young else 1.0
    def add_anchor(p, d, br, s_):
        anchors.append(dict(p=p, d=d, br=br, s=s_))
        for k in range(v.get("virt", 2)):                 # twigs too fine to model: cards fan out around the tip
            off = _norm(rng.normal(0, 1, 3) + d * 0.8 + UP * 0.3) * rng.uniform(0.35, 0.8) * ysz
            q = p + off; q[1] = min(q[1], env(q[0], q[2]) + 0.4)
            anchors.append(dict(p=q, d=_norm(d + off), br=br, s=s_))
    for limb in [b for b in trunk.kids]:
        s = max(1.3 * limb.r[0] + 0.6, 0.12 * limb.L); side = 1 if rng.random() < 0.5 else -1
        while s < limb.L * 0.96:
            p, d, r = limb.at_s(s); side = -side
            lat = _norm(np.cross(d, UP)) * side
            hor = d.copy(); hor[1] = 0; hor = _norm(hor) if np.linalg.norm(hor) > 0.05 else _rad(rng.random() * 6.28)
            el = math.radians(rng.uniform(25, 62) if limb.kind != "ascend" else rng.uniform(40, 75))
            dirv = _norm(hor * math.cos(el) * 0.75 + lat * math.cos(el) * 0.65 + UP * math.sin(el))
            ln = rng.uniform(2.0, 4.6) * ysz * (1.25 if limb.kind == "ascend" else 1.0)
            if limb.kind == "droop" and p[1] < 2.0: ln *= 0.8
            room0 = env(p[0], p[2]) - 0.4 - p[1]
            ln = min(max(ln, room0 * rng.uniform(0.5, 0.9) / max(dirv[1], 0.3)), 7.5 * ysz)
            room = env(*(p + dirv * ln)[[0, 2]]) - 0.3 - p[1]
            if dirv[1] * ln > room: ln = max(0.9 * ysz, room / max(dirv[1], 0.2))
            tgt = p + dirv * ln + rng.normal(0, 0.25, 3) * ysz
            if ln > 0.7 * ysz:
                d3 = _norm(dirv + hor * 0.4 - UP * 0.25)
                P = bezier(p - d * r * 0.3, _norm(dirv + UP * 0.35), tgt, d3, 0.35, 0.3, 10)
                P = wiggle(P, 0.09 * ln * g, 2.2, rng)
                r0 = float(np.clip(0.035 + 0.03 * ln, 0.04, 0.5 * r)) * (0.7 if young else 1)
                sec = Br(P, np.maximum(taper(10, r0, 0.018, 0.85), 0.012), 2, limb, s, rng, wind_gain=0.3); branches.append(sec)
                nt = int(rng.integers(2, 4))
                for k in range(nt):
                    st = sec.L * rng.uniform(0.4, 0.92); q, dq, rq = sec.at_s(st)
                    perp = _norm(np.cross(dq, UP)) * (1 if k % 2 else -1)
                    dt = _norm(dq * 0.45 + perp * 0.9 + UP * rng.uniform(-0.15, 0.3)); lt = rng.uniform(0.9, 1.8) * ysz
                    e = q + dt * lt; e[1] = min(e[1], env(e[0], e[2]) + 0.2)
                    P3 = bezier(q, dq, e, dt, 0.3, 0.3, 6)
                    ter = Br(P3, taper(6, min(0.03, 0.55 * rq), 0.01, 1.0), 3, sec, st, rng, wind_gain=0.3); branches.append(ter)
                    for f in (0.6, 1.0):
                        pa, da, _ = ter.at_s(ter.L * f); add_anchor(pa, da, ter, ter.L * f)
                for f in (0.75, 1.0):
                    pa, da, _ = sec.at_s(sec.L * f); add_anchor(pa, da, sec, sec.L * f)
            s += rng.uniform(1.2, 2.0) * ysz
        for f in np.linspace(0.55 if limb.kind != "ascend" else 0.8, 1.0, 6):   # twigs straight off the outer limb
            pa, da, _ = limb.at_s(limb.L * f); add_anchor(pa + UP * 0.3, _norm(da + UP * 0.6), limb, limb.L * f)
    anchors = [a for a in anchors if a["p"][1] > 0.6]
    # ---- Spanish moss curtains under the near-horizontal limbs; resurrection fern on their upper sides
    moss, ferns = [], []
    cand = []
    for b in all_branches(trunk):
        if b.lvl not in (1, 2): continue
        for s in np.arange(0.6, b.L, 0.3 if b.lvl == 1 else 0.45):
            p, d, r = b.at_s(s)
            if abs(d[1]) < 0.5 and p[1] > 1.2 and math.hypot(p[0] - trunk.P[-1][0], p[2] - trunk.P[-1][2]) > 1.6 + 2 * r: cand.append((b, s, p, d, r))
    pick = rng.permutation(len(cand)); placed = []
    for i in pick:
        if len(moss) >= v["moss"]: break
        b, s, p, d, r = cand[i]
        if any(np.sum((p - q) ** 2) < 0.4 ** 2 for q in placed): continue
        placed.append(p)
        L = (0.4 + 1.25 * rng.random() ** 1.2) * (1.0 if b.lvl == 1 else 0.8) * (0.7 if young else 1.0)
        top = p - UP * r * 0.25
        L = min(L, top[1] - 0.2)
        if L < 0.28: continue
        moss.append(dict(p=top, br=b, s=s, len=L, w=rng.uniform(0.38, 0.62) * (0.65 + 0.45 * L / 1.5), yaw=rng.random() * 6.28, k=int(rng.integers(0, 8)), t=rng.random()))
    for b in trunk.kids:
        for s in np.arange(1.2, b.L * 0.8, 0.9):
            if len(ferns) >= v["ferns"] or rng.random() < 0.35: continue
            p, d, r = b.at_s(s)
            if abs(d[1]) > 0.6: continue
            ferns.append(dict(p=p + UP * r * 0.88, t=d, br=b, s=s, roll=rng.uniform(-0.7, 0.7), scale=rng.uniform(0.6, 1.0) * max(0.6, min(1.0, r / 0.25))))
    if young:
        lod = [dict(sides=[14, 8, 4, 3], sp=[(1.6, 0.15, 0.5), (2.4, 0.25, 0.8), (5, 0.4, 1.2), (20, 0.4, 1.0)], maxlvl=2, cards=1.0),
               dict(sides=[8, 5, 3], sp=[(3, 0.3, 1.0), (4, 0.4, 1.2), (8, 0.6, 2)], maxlvl=2, cards=0.4, moss=0.5),
               dict(sides=[5, 4, 3], sp=[(6, 0.6, 2), (8, 0.8, 3)], maxlvl=1, cards=0.1, moss=0.3)]
        fan = [2, 2, 2]
    else:
        lod = [dict(sides=[22, 10, 4, 3], sp=[(1.2, 0.3, 0.7), (2.0, 0.5, 1.2), (6, 0.9, 1.9), (20, 0.8, 2.0)], maxlvl=2, cards=1.0),
               dict(sides=[12, 7, 4], sp=[(2.2, 0.5, 1.3), (3.0, 0.9, 2.0), (8, 1.4, 3.0)], maxlvl=2, cards=0.29, moss=0.4, rmin=0.07),
               dict(sides=[6, 5, 3], sp=[(4, 1.0, 3.0), (5.5, 1.6, 4.0), (12, 2.5, 6.0)], maxlvl=2, rmin=0.16, cards=0.042, moss=0.06)]
        fan = [2, 2, 2]
    P = dict(seed=v["seed"], card=1.4 if not young else 0.9, fan=fan, lod=lod, kext=v["kext"], vox=0.8 if not young else 0.45,
             shape=oak_shape(0.55 if not young else 0.35, 5, 0.24 if not young else 0.1), cut=0.6 if not young else 0.45, trunk_tip=True,
             budget=19700 if not young else 4950, stiffness=0.85 if not young else 0.6, limb_green=not young, bole_top=trunk.L, bole_hulls=2 if not young else 1,
             limb_hulls=4.5 if not young else 0, species_name=v["name"],
             hull_rmul=lambda y: (1 + 0.55 * math.exp(-(y + 0.35) / 0.55)) * 1.12)
    return Tree(aid, "LiveOak", trunk, anchors, moss, ferns, [], P)


# =================================================================== excurrent trees: sweetgum, bald cypress
def cypress_shape(lobes=8, amp=0.42, h_fl=1.25, flare=1.9, seed=3, h_rid=2.6):
    """Fluted buttress flaring wide at the waterline and down past y=0: `lobes` vertical ridges of varied height with
    deep grooves between them, sharpening upward and fading into the round bole by ~h_rid m."""
    def shape(a, s, y, q):
        yy = np.maximum(y + 0.4, 0.0)
        fl = 1 + flare * np.exp(-yy / h_fl) + 0.25 * np.exp(-yy / 3.5)
        if q >= 2: return fl * (1 + 0.15 * np.exp(-yy / h_fl))
        warp = 0.35 * np.sin(3 * a + seed) + 0.2 * np.sin(5 * a + 2 * seed) + 0.12 * np.sin(2 * a + 0.8 * yy + seed)
        c = 0.5 + 0.5 * np.cos(lobes * a + warp * 2.2)
        rid = c ** (1.4 + 1.8 * np.clip(yy / h_rid, 0, 1))
        var = 0.55 + 0.9 * (0.5 + 0.5 * np.sin(2 * a + seed * 1.7)) * (0.6 + 0.4 * np.sin(3 * a + seed))
        fade = 1 - sstep(0.55 * h_rid, 1.3 * h_rid, yy)
        A = amp * var * fade * (0.6 + 0.4 * np.exp(-yy / h_fl)) * (1.0 if q == 0 else 0.45)
        return fl * (1 + A * (rid - 0.3)) * (1 + 0.03 * np.sin(11 * a + 3 * y))
    return shape

CYP_V = {
    "Cypress_Bald_A": dict(seed=61, H=23.0, rt=0.5, flare=2.2, lobes=8, h_rid=2.4, y0=4.2, Rmax=6.0, moss=55, card=1.5, budget=11600, virt=2,
                           name="bald cypress (Taxodium distichum), younger open conical crown"),
    "Cypress_Bald_B": dict(seed=67, H=28.0, rt=0.66, flare=2.5, lobes=9, h_rid=3.0, y0=7.0, Rmax=4.5, ttop=22.5, crown_limbs=8, crown_R=11.5,
                           crown_y=(20.5, 25.5), moss=75, card=1.55, budget=11900, virt=1, dead_spikes=3,
                           name="bald cypress (Taxodium distichum), old flat-topped crown"),
}

def cypress_tree(aid):
    """Bald cypress: straight, strongly tapering bole on a fluted buttress; horizontal-to-drooping branches carrying layered,
    drooping feathery sprays. A: younger, open conical crown. B: old flat-topped crown of a few big crooked spreading
    limbs from high on the bole, with dead spikes."""
    v = CYP_V[aid]; rng = np.random.default_rng(v["seed"]); H = v["H"]; rt = v["rt"]; old = bool(v.get("crown_limbs"))
    ttop = v.get("ttop", H - 0.5)
    lean = rng.normal(0, 0.01, 2)
    ctrl = [(0, -0.4, 0)] + [(lean[0] * y + rng.normal(0, 0.05), y, lean[1] * y + rng.normal(0, 0.05)) for y in np.linspace(1.5, ttop, 6)]
    tP = catmull(ctrl, 44); t = np.clip((tP[:, 1] + 0.4) / (ttop + 0.4), 0, 1)
    rr = rt * (1 - 0.86 * t ** 0.75) if not old else rt * (1 - 0.72 * t ** 0.8)
    trunk = Br(tP, np.maximum(rr, 0.045), 0, rng=rng, wind_gain=0.2)
    anchors, moss = [], []
    def add_anchor(p, d, br, s_, virt):
        dd = _norm(d * np.array([1, 0.2, 1]) - UP * 0.35)          # sprays hang outward and down from the twig ends
        anchors.append(dict(p=p, d=dd, br=br, s=s_))
        for k in range(virt):
            off = _norm(rng.normal(0, 1, 3) * np.array([1, 0.3, 1]) + d * 0.6) * rng.uniform(0.25, 0.55)
            anchors.append(dict(p=p + off - UP * 0.1, d=_norm(dd + off * 0.5), br=br, s=s_))
    def sprays_along(b, s0, s1, spacing, ln_rng, droop=0.25, virt=1):
        """Secondary twigs alternating along a branch, each ending in hanging sprays; anchors along the twig too."""
        s_ = s0 + rng.uniform(0, spacing); side = 1 if rng.random() < 0.5 else -1
        while s_ < s1:
            p, d, r = b.at_s(s_); side = -side
            lat = _norm(np.cross(d, UP)) * side
            hor = d.copy(); hor[1] = 0; hor = _norm(hor) if np.linalg.norm(hor) > 0.1 else lat
            dd = _norm(hor * 0.55 + lat * 0.85 + UP * rng.uniform(-0.05, 0.25))
            ln = rng.uniform(*ln_rng) * (1.0 - 0.35 * (s_ - s0) / max(s1 - s0, 1e-6))
            e = p + dd * ln - UP * droop * ln
            P = bezier(p, dd, e, _norm(dd - UP * droop), 0.35, 0.3, 6)
            sb = Br(P, taper(6, min(0.04, 0.55 * r), 0.008, 1.0), 2, b, s_, rng, wind_gain=0.35)
            for f in ((0.45, 1.0) if ln > 1.1 else (1.0,)):
                pa, da, _ = sb.at_s(sb.L * f); add_anchor(pa, da, sb, sb.L * f, virt)
            s_ += spacing * rng.uniform(0.75, 1.25)
    prims = []
    if not old:
        # ---- A: open cone of horizontal-to-drooping branches in loose tiers
        y = v["y0"]; az = rng.random() * 6.28
        while y < H - 1.2:
            f = (y - v["y0"]) / (H - v["y0"]); s_b = float(np.interp(y, tP[:, 1], trunk.s))
            R = (v["Rmax"] * (1 - f) ** 0.95 + 0.6) * rng.uniform(0.72, 1.08)
            el = math.radians(rng.uniform(-14, 6) + 18 * f); hor = _rad(az)
            p0, _, rp = trunk.at_s(s_b)
            tip = p0 + hor * R + UP * (R * math.tan(el) - 0.18 * R + rng.uniform(0, 0.12) * R)
            mid = p0 + hor * R * 0.5 + UP * (R * 0.5 * math.tan(el) + 0.06 * R)
            P = catmull([p0, mid, tip], 14); P = wiggle(P, 0.1 * R, 2.5, rng)
            r0 = float(np.clip(0.03 + 0.02 * R, 0.04, 0.5 * rp))
            b = Br(P, np.maximum(taper(14, r0, 0.015, 0.9), 0.012), 1, trunk, s_b, rng, wind_gain=0.4)
            b.dead = rng.random() < 0.18 * (1 - f) and y < 9; prims.append(b)
            if not b.dead: sprays_along(b, b.L * 0.2, b.L, rng.uniform(0.38, 0.55), (0.5, 1.5), 0.3, v["virt"])
            if not b.dead:
                pa, da, _ = b.at_s(b.L); add_anchor(pa, da, b, b.L, 2)
            az += 2.39996 + rng.normal(0, 0.35); y += rng.uniform(0.6, 1.15) * (1 - 0.35 * f)
        for f in np.linspace(0.9, 1.0, 4):   # top leader
            pa, da, _ = trunk.at_s(trunk.L * f); anchors.append(dict(p=pa, d=_norm(da + rng.normal(0, 0.4, 3)), br=trunk, s=trunk.L * f))
    else:
        # ---- B: a few old lower branches (some dead), then big crooked limbs forming a broad flat irregular crown
        y = v["y0"]; az = rng.random() * 6.28
        while y < ttop - 2.0:
            s_b = float(np.interp(y, tP[:, 1], trunk.s)); p0, _, rp = trunk.at_s(s_b); hor = _rad(az)
            R = v["Rmax"] * rng.uniform(0.5, 1.0); dead = rng.random() < (0.45 if y < 11 else 0.15)
            tip = p0 + hor * R + UP * rng.uniform(-0.8, 1.2)
            P = catmull([p0, p0 + hor * R * 0.5 + UP * 0.3, tip], 12); P = wiggle(P, 0.15 * R, 2.5, rng)
            b = Br(P, np.maximum(taper(12, min(0.12, 0.4 * rp), 0.015 if not dead else 0.03, 0.9), 0.012), 1, trunk, s_b, rng, wind_gain=0.35)
            b.dead = dead; prims.append(b)
            if not dead: sprays_along(b, b.L * 0.3, b.L, 0.8, (0.6, 1.4), 0.3, v["virt"])
            az += 2.39996 + rng.normal(0, 0.4); y += rng.uniform(1.4, 2.6)
        nl = v["crown_limbs"]; az0 = rng.random() * 6.28
        for k in range(nl):
            s_b = trunk.L * (0.6 + 0.37 * (k + rng.uniform(0, 1)) / nl); p0, _, rp = trunk.at_s(s_b)
            az = az0 + k * 6.28 / nl + rng.normal(0, 0.35); hor = _rad(az); lat = _rad(az + 1.57)
            Lh = v["crown_R"] * rng.uniform(0.55, 1.0); yt = min(p0[1] + rng.uniform(1.5, 4.0), v["crown_y"][1] + rng.uniform(-1, 0.5))
            k1 = rng.normal(0, 0.18 * Lh); k2 = rng.normal(0, 0.15 * Lh)      # crooked: sideways kinks
            c1 = p0 + hor * Lh * 0.25 + UP * (yt - p0[1]) * 0.55 + lat * k1 * 0.3
            c2 = p0 + hor * Lh * 0.55 + UP * (yt - p0[1]) * 0.9 + lat * k1
            c3 = p0 + hor * Lh * 0.78 + UP * (yt - p0[1]) * rng.uniform(0.9, 1.05) + lat * k2
            tip = p0 + hor * Lh + UP * (yt - p0[1] - rng.uniform(0.3, 1.2)) + lat * k2 * 1.2
            P = catmull([p0, c1, c2, c3, tip], 30); P = wiggle(P, 0.35, 3.0, rng)
            b = Br(P, np.maximum(taper(30, rp * rng.uniform(0.5, 0.68), 0.04, 0.75), 0.035), 1, trunk, s_b, rng, wind_gain=0.25)
            b.crown = True; prims.append(b)
            sprays_along(b, b.L * 0.3, b.L, rng.uniform(0.45, 0.65), (0.9, 2.4), 0.2, v["virt"])
            for f in np.linspace(0.55, 1.0, 5):   # sprays layered on top of the limb
                pa, da, _ = b.at_s(b.L * f); add_anchor(pa + UP * 0.25, da, b, b.L * f, 1)
        for k in range(v.get("dead_spikes", 0)):  # bare dead spikes poking out of the crown
            par = trunk if k == 0 else prims[-1 - k]
            s_b = par.L * (0.99 if k == 0 else rng.uniform(0.35, 0.6)); p0, d0, rp = par.at_s(s_b)
            ln = rng.uniform(2.5, 4.5); dv = _norm(UP + rng.normal(0, 0.25, 3) + (0 if k == 0 else d0 * 0.3))
            P = catmull([p0, p0 + dv * ln * 0.5 + rng.normal(0, 0.15, 3), p0 + dv * ln], 8)
            b = Br(P, taper(8, min(0.12, rp * 0.6), 0.02, 1.0), 1 if k == 0 else 2, par, s_b, rng, wind_gain=0.1); b.dead = True
    anchors = [a for a in anchors if a["p"][1] > 2.5]
    # ---- light Spanish moss on the horizontal living limbs
    cand = []
    for b in all_branches(trunk):
        if b.lvl != 1 or b.dead: continue
        for s_ in np.arange(0.5, b.L * 0.85, 0.35):
            p, d, r = b.at_s(s_)
            if abs(d[1]) < 0.55: cand.append((b, s_, p, d, r))
    placed = []
    for i in rng.permutation(len(cand)):
        if len(moss) >= v["moss"]: break
        b, s_, p, d, r = cand[i]
        if any(np.sum((p - q) ** 2) < 0.5 ** 2 for q in placed): continue
        placed.append(p)
        L = 0.35 + 0.9 * rng.random() ** 1.3
        moss.append(dict(p=p - UP * r * 0.25, br=b, s=s_, len=L, w=rng.uniform(0.3, 0.5) * (0.65 + 0.45 * L / 1.2), yaw=rng.random() * 6.28,
                         k=int(rng.integers(0, 8)), t=rng.random()))
    # ---- LOD tables
    st0 = list(np.linspace(-0.4, 3.4, 13)) + [4.4, 5.6, 7.0]
    lod = [dict(sides=[36, 5, 3], sp=[(6.0, 1.2, 2.6), (4, 0.7, 1.8), (20, 0.9, 2.2)], maxlvl=2, cards=1.0),
           dict(sides=[22, 4, 3], sp=[(8, 2.0, 4.0), (6, 1.2, 3.0)], maxlvl=1, cards=0.33, moss=0.4),
           dict(sides=[6, 3], sp=[(12, 4.0, 8.0), (10, 3.0, 8.0)], maxlvl=1, rmin=0.06, cards=0.055, moss=0.08)]
    tst = [st0, [-0.4, 0.1, 0.6, 1.2, 1.9, 2.8, 4.0], [0.6, 2.0]]
    shape = cypress_shape(v["lobes"], 0.5, 1.45, v["flare"], seed=v["seed"] % 7, h_rid=v["h_rid"])
    hm = lambda y: (1 + v["flare"] * math.exp(-max(y + 0.4, 0) / 1.45) + 0.25 * math.exp(-max(y + 0.4, 0) / 3.5)) * 1.3
    P = dict(seed=v["seed"], card=v["card"], fan=[2, 2, 2], lod=lod, kext=0.4, vox=0.7, shape=shape, cut=0.8, trunk_tip=True,
             trunk_st=tst, budget=v["budget"], stiffness=0.55, flat=0.4, bole_top=min(trunk.L, trunk.L * 0.6), bole_hulls=3,
             species_name=v["name"], hull_rmul=hm, stain=0.6, arc_uv=True, fan_k=0.85)
    return Tree(aid, "Cypress", trunk, anchors, moss, [], [], P)

EX_V = {
    "Sweetgum_A": dict(sp="Sweetgum", seed=41, H=19.5, rt=0.3, y0=3.4, dy=(0.55, 0.95), Rmax=4.6, form="cone", el=(38, 62),
                       sec=(2, 4), crook=0.35, gum=26, card=1.25, budget=8400, kext=0.5, flare=0.45, cut=0.5, virt=3,
                       name="sweetgum (Liquidambar styraciflua), young pyramidal form"),
    "Sweetgum_B": dict(sp="Sweetgum", seed=43, H=22.3, rt=0.43, y0=6.0, dy=(0.6, 1.05), Rmax=6.6, form="oval", yc=14.5, hy=10.0, el=(42, 68),
                       sec=(3, 5), crook=0.45, gum=34, card=1.35, budget=8800, kext=0.5, flare=0.5, cut=0.5,
                       name="sweetgum (Liquidambar styraciflua), mature oval form"),
    "Cypress_Bald_A": dict(sp="Cypress", seed=61, H=24.0, rt=0.52, y0=6.5, dy=(0.32, 0.55), Rmax=4.8, form="cone", el=(-8, 18),
                           sec=(2, 4), crook=0.3, moss=45, card=1.1, budget=11800, kext=0.45, flare=2.3, cut=0.8, flat=0.55, virt=3,
                           name="bald cypress (Taxodium distichum), conical crown"),
    "Cypress_Bald_B": dict(sp="Cypress", seed=67, H=28.0, rt=0.66, y0=9.0, dy=(0.8, 1.6), Rmax=3.2, form="cone", el=(-15, 12), trunk_top=19.5,
                           crown_limbs=6, crown_top=27.0, crown_R=7.5, sec=(1, 3), crook=0.6, moss=60, card=1.15, budget=11900, kext=0.45, virt=3,
                           flare=2.5, cut=0.8, flat=0.6, dead=0.3, name="bald cypress (Taxodium distichum), old flat-topped crown"),
}

def excurrent_tree(aid):
    v = EX_V[aid]; sp = v["sp"]; rng = np.random.default_rng(v["seed"]); cyp = sp == "Cypress"
    H = v["H"]; rt = v["rt"]; ttop = v.get("trunk_top", H - 0.6)
    lean = rng.normal(0, 0.012, 2)
    ctrl = [(0, -0.4, 0)] + [(lean[0] * y + rng.normal(0, 0.04 + 0.01 * y * (not cyp)), y, lean[1] * y + rng.normal(0, 0.04 + 0.01 * y * (not cyp)))
                             for y in np.linspace(1.5, ttop, 6)]
    tP = catmull(ctrl, 40)
    if cyp: rr = np.maximum(rt * (1 - 0.86 * np.clip((tP[:, 1] + 0.4) / (ttop + 0.4), 0, 1) ** 1.1), 0.05)
    else: rr = np.maximum(rt * (1 - 0.92 * np.clip((tP[:, 1] + 0.4) / (ttop + 0.4), 0, 1) ** 0.9), 0.03)
    if v.get("crown_limbs"): rr = np.maximum(rr, 0.32)        # old cypress: thick broken-off top under the crown limbs
    trunk = Br(tP, rr, 0, rng=rng, wind_gain=0.25 if not cyp else 0.2)
    def reach(y):
        if v["form"] == "cone": return max(0.5, v["Rmax"] * (H - y) / (H - v["y0"]))
        t = (y - v["yc"]) / v["hy"]; return max(0.6, v["Rmax"] * math.sqrt(max(0.0, 1 - t * t)))
    anchors, moss, balls = [], [], []
    def add_anchor(p, d, br, s_, virt=2, spread=0.6):
        anchors.append(dict(p=p, d=d, br=br, s=s_))
        for k in range(virt):
            off = _norm(rng.normal(0, 1, 3) * np.array([1, 0.45 if cyp else 0.8, 1]) + d * 0.8) * rng.uniform(0.3, spread)
            anchors.append(dict(p=p + off, d=_norm(d + off), br=br, s=s_))
    def grow_primary(base_s, el_deg, L, az, r0, lvl=1, dead=False):
        p0, d0, rp = trunk.at_s(base_s)
        hor = _rad(az); el = math.radians(el_deg)
        dirv = _norm(hor * math.cos(el) + UP * math.sin(el))
        tip = p0 + dirv * L
        if cyp: tip[1] += -0.15 * L + rng.uniform(0, 0.25) * L       # droop then upturned tips
        d3 = _norm(hor + UP * (0.25 if cyp else 0.55))
        P = bezier(p0, _norm(dirv + UP * (0.15 if cyp else 0.3)), tip, d3, 0.35, 0.35, 12 if L > 3 else 8)
        P = wiggle(P, v["crook"] * 0.12 * L, 2.5, rng)
        b = Br(P, np.maximum(taper(len(P), r0, 0.015, 0.9), 0.012), lvl, trunk, base_s, rng, wind_gain=0.35)
        b.dead = dead
        return b
    # ---- primaries along the bole
    y = v["y0"]; az = rng.random() * 6.28; prims = []
    while y < min(ttop, H - 0.8):
        s_b = float(np.interp(y, tP[:, 1], trunk.s)); f = (y - v["y0"]) / max(H - v["y0"], 1)
        R = reach(y) * rng.uniform(0.75, 1.08)
        el = v["el"][0] + (v["el"][1] - v["el"][0]) * f + rng.normal(0, 6)
        r_at = trunk.at_s(s_b)[2]
        r0 = float(np.clip(0.025 + 0.018 * R, 0.03, 0.55 * r_at))
        dead = rng.random() < v.get("dead", 0.0) * (1 - f)
        Lb = R / max(math.cos(math.radians(el)), 0.62)
        if y + Lb * math.sin(math.radians(el)) > H - 0.3: Lb = max(0.6, (H - 0.3 - y) / max(math.sin(math.radians(el)), 0.2))
        b = grow_primary(s_b, el, Lb, az, r0, dead=dead); prims.append(b)
        az += 2.39996 + rng.normal(0, 0.3); y += rng.uniform(*v["dy"])
    # ---- old cypress: big crooked limbs from the broken top forming the flat crown
    for k in range(v.get("crown_limbs", 0)):
        s_b = trunk.L * rng.uniform(0.8, 0.99); p0, _, rp = trunk.at_s(s_b)
        az = k * 6.28 / v["crown_limbs"] + rng.normal(0, 0.3); hor = _rad(az)
        Lh = v["crown_R"] * rng.uniform(0.6, 1.0); yt = v["crown_top"] - rng.uniform(0, 2.0)
        c1 = p0 + UP * (yt - p0[1]) * 0.35 + hor * Lh * 0.22; c2 = p0 + UP * (yt - p0[1]) * 0.8 + hor * Lh * 0.6
        tip = p0 + UP * (yt - p0[1] - 0.6) + hor * Lh
        P = catmull([p0, c1, c2, tip + rng.normal(0, 0.4, 3)], 30); P = wiggle(P, 0.7, 3.0, rng)
        b = Br(P, np.maximum(taper(30, rp * 0.62, 0.05, 0.8), 0.04), 1, trunk, s_b, rng, wind_gain=0.25); prims.append(b)
        b.crown = True
    # ---- secondaries + anchors
    for b in prims:
        if b.dead: continue
        crown = getattr(b, "crown", False)
        nsec = int(rng.integers(*v["sec"])) + (4 if crown else 0)
        for k in range(nsec):
            s_ = b.L * (rng.uniform(0.3, 0.92) if not crown else rng.uniform(0.35, 0.95)); p, d, r = b.at_s(s_)
            side = 1 if k % 2 else -1; lat = _norm(np.cross(d, UP)) * side
            dd = _norm(d * 0.5 + lat * 0.8 + UP * (0.05 if cyp else 0.35))
            ln = (b.L - s_) * rng.uniform(0.45, 0.8) + (rng.uniform(1.2, 2.6) if crown else 0.4)
            if ln < 0.5: continue
            e = p + dd * ln + (UP * rng.uniform(-0.2, 0.5) if crown else 0)
            P = bezier(p, d, e, dd, 0.3, 0.3, 6)
            sb = Br(P, taper(6, min(0.035 if not crown else 0.08, 0.6 * r), 0.01, 1.0), 2, b, s_, rng, wind_gain=0.3)
            for f in (0.5, 1.0): pa, da, _ = sb.at_s(sb.L * f); add_anchor(pa, da, sb, sb.L * f, v.get("virt", 2) + crown, 0.6 if not crown else 0.9)
        n_al = max(2, int(b.L / (0.6 if cyp else 1.2)))
        for f in np.linspace(0.25 if not crown else 0.5, 1.0, n_al):
            pa, da, _ = b.at_s(b.L * f); add_anchor(pa, da, b, b.L * f, v.get("virt", 2))
    # top leader foliage (young / conical crowns)
    if not v.get("crown_limbs"):
        for f in np.linspace(0.86, 1.0, 5):
            pa, da, _ = trunk.at_s(trunk.L * f); add_anchor(pa, _norm(da + rng.normal(0, 0.4, 3)), trunk, trunk.L * f, 2, 0.5)
    anchors = [a for a in anchors if a["p"][1] > 2.0]
    # ---- Spanish moss (cypress, lighter), gumballs (sweetgum)
    if v.get("moss"):
        cand = []
        for b in all_branches(trunk):
            if b.lvl != 1 or b.dead: continue
            for s_ in np.arange(0.4, b.L * 0.85, 0.35):
                p, d, r = b.at_s(s_)
                if abs(d[1]) < 0.5: cand.append((b, s_, p, d, r))
        for i in rng.permutation(len(cand))[: v["moss"]]:
            b, s_, p, d, r = cand[i]
            moss.append(dict(p=p - UP * r * 0.25, br=b, s=s_, len=0.3 + 0.8 * rng.random() ** 1.4, w=rng.uniform(0.2, 0.35), yaw=rng.random() * 6.28,
                             k=int(rng.integers(0, 8)), t=rng.random()))
    if v.get("gum"):
        for i in rng.permutation(len(anchors))[: v["gum"]]:
            a = anchors[i]; balls.append(dict(p=a["p"] - UP * 0.05, br=a["br"], s=a["s"], yaw=rng.random() * 6.28))
    # ---- LOD tables
    if cyp:
        st0 = list(np.linspace(-0.4, 3.2, 16)) + [4.2, 5.5]
        lod = [dict(sides=[32, 5, 3], sp=[(6.0, 1.2, 2.2), (4, 0.6, 1.6), (20, 0.8, 2.0)], maxlvl=2, cards=1.0),
               dict(sides=[16, 4, 3], sp=[(8, 2.0, 4.0), (6, 1.2, 3.0)], maxlvl=1, cards=0.33, moss=0.4),
               dict(sides=[6, 3], sp=[(12, 4.0, 8.0), (10, 3.0, 8.0)], maxlvl=1, rmin=0.07, cards=0.06, moss=0.1)]
        tst = [st0, [-0.4, 0.2, 0.9, 1.7, 2.6, 4.0], [0.6, 2.0]]
        shape = cypress_shape(8 if aid.endswith("A") else 9, 0.55, 1.45, v["flare"], seed=v["seed"] % 7)
        hm = lambda y: (1 + v["flare"] * math.exp(-max(y + 0.4, 0) / 1.45) + 0.25 * math.exp(-max(y + 0.4, 0) / 3.5)) * 1.4
        fan = [2, 2, 2]
    else:
        lod = [dict(sides=[14, 5, 3], sp=[(4.0, 0.5, 1.6), (3.0, 0.8, 2.0), (20, 0.8, 2.0)], maxlvl=2, cards=1.0),
               dict(sides=[8, 4, 3], sp=[(6, 1.0, 3.0), (6, 1.5, 4.0)], maxlvl=1, cards=0.33, moss=0.4),
               dict(sides=[6, 3], sp=[(10, 3.0, 6.0), (10, 3.0, 8.0)], maxlvl=1, rmin=0.05, cards=0.06)]
        tst = [[-0.4, -0.1, 0.3, 0.8, 1.5], [-0.4, 0.4, 1.2], [0.2]]
        def shape(a, s, y, q, fl=v["flare"]):
            yy = np.maximum(y + 0.4, 0.0); f = 1 + fl * np.exp(-yy / 0.5)
            if q >= 2: return f
            return f * (1 + 0.08 * np.exp(-yy / 0.6) * (np.clip(np.cos(4 * a + 0.5 * np.sin(2 * a)), 0, 1) ** 2 - 0.25)) * (1 + 0.02 * np.sin(5 * a + y))
        hm = lambda y: (1 + v["flare"] * math.exp(-max(y + 0.4, 0) / 0.5)) * 1.12
        fan = [2, 2, 2]
    P = dict(seed=v["seed"], card=v["card"], fan=fan, lod=lod, kext=v["kext"], vox=0.7, shape=shape, cut=v["cut"], trunk_tip=True,
             trunk_st=tst, budget=v["budget"], stiffness=0.55 if cyp else 0.6, flat=v.get("flat", 0.0), bole_top=min(trunk.L, trunk.L * 0.6),
             bole_hulls=3, species_name=v["name"], hull_rmul=hm)
    return Tree(aid, sp, trunk, anchors, moss, [], balls, P)


# =================================================================== registry, materials, textures
def _tree(aid):
    k = ("tree", aid)
    if k not in _CACHE: _CACHE[k] = BUILDERS[aid](aid)
    return _CACHE[k]

def b_tree(aid):
    def build(q):
        if q < 3: return _tree(aid).build(q)
        return impostor_lod(aid)
    return build

def _bark_mat(sp, nscale=1.0):
    return dict(bc=f"T_{sp}_Bark_BC.jpg", n=f"T_{sp}_Bark_N.jpg", orm=f"T_{sp}_Bark_ORM.jpg", ao=f"T_{sp}_Bark_ORM.jpg",
                tile=1.0, rough=1.0, metal=1.0, nscale=nscale)

def _leaf_mat(sp, season=None, rough=0.6, variants=None):
    bc = f"T_{sp}_Leaf_BC.png" if season in (None, "Summer") else f"T_{sp}_Leaf_{season}_BC.png"
    m = dict(bc=bc, n=f"T_{sp}_Leaf_N.jpg", tile=1.0, rough=rough, metal=0.0, mask=0.45, double=True)
    if variants: m["variants"] = variants
    return m

def _imp_mat(sp, xform=None, variants=None):
    m = dict(bc=f"T_{sp}_Imp_BC.png", n=f"T_{sp}_Imp_N.jpg", tile=1.0, rough=0.85, metal=0.0, mask=0.5, double=True)
    if xform: m["gltf_ext"] = {"KHR_texture_transform": xform}
    if variants: m["variants"] = variants
    return m

SEASONAL = ("Cypress", "Sweetgum")
MATS = {}
for _sp, _rough in (("LiveOak", 0.66), ("Cypress", 0.8), ("Sweetgum", 0.68)):
    MATS[f"M_{_sp}_Bark"] = _bark_mat(_sp)
    if _sp in SEASONAL:
        _v = {"Summer": f"M_{_sp}_Leaf", "Fall": f"M_{_sp}_Leaf_Fall"}
        MATS[f"M_{_sp}_Leaf"] = _leaf_mat(_sp, None, _rough, _v)
        MATS[f"M_{_sp}_Leaf_Fall"] = _leaf_mat(_sp, "Fall", _rough + 0.05)
        _vi = {"Summer": f"M_{_sp}_Impostor", "Fall": f"M_{_sp}_Impostor_Fall"}
        MATS[f"M_{_sp}_Impostor"] = _imp_mat(_sp, variants=_vi)
        MATS[f"M_{_sp}_Impostor_Fall"] = _imp_mat(_sp, xform={"offset": [0.0, 0.5], "scale": [1.0, 1.0]})
    else:
        MATS[f"M_{_sp}_Leaf"] = _leaf_mat(_sp, None, _rough)
        MATS[f"M_{_sp}_Impostor"] = _imp_mat(_sp)

def make_textures(out):
    files = []
    for sp, fn in (("LiveOak", bark_liveoak), ("Cypress", bark_cypress), ("Sweetgum", bark_sweetgum)):
        files += _bark_files(out, sp, fn)
        for season in (("Summer", "Fall") if sp in SEASONAL else ("Summer",)):
            col, a, n = paint_atlas(sp, season)
            nm = f"T_{sp}_Leaf_BC.png" if season == "Summer" else f"T_{sp}_Leaf_{season}_BC.png"
            files.append(_save_png_q(out, nm, col, a))
            if season == "Summer": files.append(_save(out, f"T_{sp}_Leaf_N.jpg", n * 0.5 + 0.5, q=84))
        files += bake_impostors(out, sp)
    return files

def _save_png_q(out, name, rgb, alpha):
    """RGBA PNG, palette-quantised (256 colours incl. alpha): ~1/6 the size of a truecolour atlas."""
    from PIL import Image
    a = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8); al = (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)
    img = Image.fromarray(np.dstack([a, al]), "RGBA").quantize(256, method=Image.Quantize.FASTOCTREE)
    img.save(os.path.join(out, name), optimize=True)
    return name

# ---------------------------------------------------------------- impostors (LOD3)
IMP_TREES = {"LiveOak": ["Oak_Live_A", "Oak_Live_B", "Oak_Live_Young"], "Cypress": ["Cypress_Bald_A", "Cypress_Bald_B"],
             "Sweetgum": ["Sweetgum_A", "Sweetgum_B"]}
IMP_CELL = 256                 # px per view cell; one row of 4 cells (3 side views + top) per tree
IMP_ANG = (0.0, math.pi / 3, 2 * math.pi / 3)
IMP_TOP = 0.72                 # horizontal quad height (fraction of crown height range)
IMP_TOP_QUAD = False
IMP_GAIN = {("LiveOak", "Summer"): 2.0, ("Cypress", "Summer"): 0.95, ("Cypress", "Fall"): 1.04,
            ("Sweetgum", "Summer"): 1.75, ("Sweetgum", "Fall"): 1.33}
IMP_DESAT = {("Sweetgum", "Summer"): 0.3}                                     # default 0.1               # linear albedo gain + slight desaturation: matches the lit LOD0-2 cards (sky sheen, bent normals)

def _imp_frame(aid):
    """Square ortho windows for each view, from the LOD0 geometry: returns dict(ymin, ymax, side=[(hx, S)], top=S)."""
    k = ("impframe", aid)
    if k in _CACHE: return _CACHE[k]
    ms, _ = _tree(aid).build(0)
    P = np.vstack([m.P for m in ms if not getattr(m, "extras", {}).get("hidden") and m.node != "BreakCap_Trunk_Upper"])
    ymin, ymax = max(float(P[:, 1].min()), -0.4), float(P[:, 1].max())
    side = []
    for a_ in IMP_ANG:
        r = np.array([math.cos(a_ + math.pi / 2), 0, math.sin(a_ + math.pi / 2)])
        hx = float(np.abs(P @ r).max()) * 1.01; side.append((hx, max(2 * hx, ymax - ymin) * 1.01))
    top = float(np.abs(P[:, [0, 2]]).max()) * 2.02
    _CACHE[k] = dict(ymin=ymin, ymax=ymax, side=side, top=top); return _CACHE[k]

def _imp_cell_px(sp, aid, view, season):
    i = IMP_TREES[sp].index(aid); y0 = i * IMP_CELL + (512 if season == "Fall" else 0)
    return view * IMP_CELL, y0

def impostor_lod(aid):
    """2-sided crossed quads (3 vertical, 60 deg apart) = 6 tris (+2 with the optional horizontal quad), baked atlas."""
    t = _tree(aid); sp = t.sp; F = _imp_frame(aid); ymin, ymax = F["ymin"], F["ymax"]
    Pv, Nv, UV, I = [], [], [], []
    for vi, a_ in enumerate(IMP_ANG):
        d = np.array([math.cos(a_), 0, math.sin(a_)]); r = np.array([math.cos(a_ + math.pi / 2), 0, math.sin(a_ + math.pi / 2)])
        hx, S = F["side"][vi]; cx, cy = _imp_cell_px(sp, aid, vi, "Summer")
        corners = [(-hx, ymin), (hx, ymin), (hx, ymax), (-hx, ymax)]
        o = len(Pv)
        for (x_, y_) in corners:
            Pv.append(r * x_ + UP * y_); Nv.append(d)
            UV.append(((cx + (x_ / S + 0.5) * IMP_CELL) / 1024, (cy + (1 - (y_ - ymin) / S) * IMP_CELL) / 1024))
        I += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    if IMP_TOP_QUAD:   # optional horizontal quad (off: it reads as a thin line when seen edge-on from the ground)
        S = F["top"]; yt = ymin + IMP_TOP * (ymax - ymin); cx, cy = _imp_cell_px(sp, aid, 3, "Summer"); o = len(Pv)
        for (x_, z_) in [(-S / 2, -S / 2), (S / 2, -S / 2), (S / 2, S / 2), (-S / 2, S / 2)]:
            Pv.append(np.array([x_, yt, z_])); Nv.append(UP)
            UV.append(((cx + (x_ / S + 0.5) * IMP_CELL) / 1024, (cy + (z_ / S + 0.5) * IMP_CELL) / 1024))
        I += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    Pv = np.array(Pv); Nv = np.array(Nv)
    R = np.clip(((Pv[:, 1] - ymin) / max(ymax - ymin, 1e-6)) ** 2 * 0.8, 0, 1)
    W = np.c_[R, np.zeros(len(Pv)), np.zeros(len(Pv)), np.zeros(len(Pv))]
    m = mk(Pv, Nv, np.array(UV), np.array(I), f"M_{sp}_Impostor", COL=np.ones((len(Pv), 3)), WIND=W)
    fix_winding(m); m.extras = t.root_extras()
    return [m], []

def _load_tex(out, name):
    from PIL import Image
    im = Image.open(os.path.join(out, name)).convert("RGBA"); return np.asarray(im, np.float32) / 255.0

def _raster_view(ms, texs, M, Wpx, cell_S, origin, flipv=True):
    """Orthographic software rasteriser. M: (3,3) rows = right, up, toward-camera. Returns albedo(lin), alpha, normal (view space)."""
    Hpx = Wpx; zb = np.full(Hpx * Wpx, np.inf); col = np.zeros((Hpx * Wpx, 3)); al = np.zeros(Hpx * Wpx); nr = np.zeros((Hpx * Wpx, 3))
    for m in ms:
        tex, alpha_test = texs[m.mat]
        Q = (m.P - origin) @ M.T                                  # x right, y up, z toward camera
        px = (Q[:, 0] / cell_S + 0.5) * Wpx; py = (0.5 - Q[:, 1] / cell_S) * Hpx
        dep = -Q[:, 2]
        Nn = m.N @ M.T; C_ = getattr(m, "COL", None); C_ = np.ones((len(m.P), 3)) if C_ is None else m.COL
        I = m.I; x0 = np.floor(np.min(px[I], 1)).astype(int); x1 = np.ceil(np.max(px[I], 1)).astype(int)
        y0 = np.floor(np.min(py[I], 1)).astype(int); y1 = np.ceil(np.max(py[I], 1)).astype(int)
        span = np.maximum(x1 - x0, y1 - y0) + 1
        for lo, hi in ((0, 6), (6, 16), (16, 48), (48, 160), (160, 4096)):
            sel = np.nonzero((span > lo) & (span <= hi))[0]
            if not len(sel): continue
            g = np.arange(hi); gx, gy = np.meshgrid(g, g); gx = gx.ravel(); gy = gy.ravel()
            step = max(1, 3_000_000 // (hi * hi))
            for c0 in range(0, len(sel), step):
                ts = sel[c0:c0 + step]; T = I[ts]
                fx = x0[ts][:, None] + gx[None] + 0.5; fy = y0[ts][:, None] + gy[None] + 0.5
                ax, ay, bx, by, cx_, cy_ = px[T[:, 0]], py[T[:, 0]], px[T[:, 1]], py[T[:, 1]], px[T[:, 2]], py[T[:, 2]]
                den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_); ok_t = np.abs(den) > 1e-12; den = np.where(ok_t, den, 1)
                w0 = ((by - cy_)[:, None] * (fx - cx_[:, None]) + (cx_ - bx)[:, None] * (fy - cy_[:, None])) / den[:, None]
                w1 = ((cy_ - ay)[:, None] * (fx - cx_[:, None]) + (ax - cx_)[:, None] * (fy - cy_[:, None])) / den[:, None]
                w2 = 1 - w0 - w1
                ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & ok_t[:, None] & (fx < Wpx) & (fy < Hpx) & (fx >= 0) & (fy >= 0)
                ti, gi = np.nonzero(ins)
                if not len(ti): continue
                W0, W1, W2 = w0[ti, gi], w1[ti, gi], w2[ti, gi]; TT = T[ti]
                bc = lambda A: A[TT[:, 0]] * W0[:, None] + A[TT[:, 1]] * W1[:, None] + A[TT[:, 2]] * W2[:, None]
                uv = bc(m.UV); z = dep[TT[:, 0]] * W0 + dep[TT[:, 1]] * W1 + dep[TT[:, 2]] * W2
                th_, tw_ = tex.shape[:2]
                tu = (np.mod(uv[:, 0], 1.0) * tw_).astype(int) % tw_; tv = (np.mod(uv[:, 1], 1.0) * th_).astype(int) % th_
                tx = tex[tv, tu]
                keep = tx[:, 3] >= 0.45 if alpha_test else np.ones(len(tx), bool)
                if not keep.any(): continue
                pix = (fy[ti, gi].astype(int) * Wpx + fx[ti, gi].astype(int))[keep]; z = z[keep]
                order = np.lexsort((z, pix)); pix, z = pix[order], z[order]
                first = np.r_[True, pix[1:] != pix[:-1]]; pix, z = pix[first], z[first]
                idx = np.nonzero(keep)[0][order][first]
                better = z < zb[pix]; pix, z, idx = pix[better], z[better], idx[better]
                zb[pix] = z
                col[pix] = srgb2lin(tx[idx, :3]) * bc(C_)[idx]
                nn = _norm(bc(Nn)[idx]); nn[nn[:, 2] < 0] *= -1; nr[pix] = nn; al[pix] = 1.0
    return col.reshape(Hpx, Wpx, 3), al.reshape(Hpx, Wpx), nr.reshape(Hpx, Wpx, 3)

def bake_impostors(out, sp):
    """Orthographic captures of every LOD0 variant of the species (3 side views + top), albedo x COLOR_0 (+alpha) and
    view-space normals, into one atlas shared by all variants: summer cells in the top half, fall cells (seasonal
    species) in the bottom half, reached through KHR_texture_transform offset [0, 0.5]."""
    SS = 2; R = IMP_CELL * SS
    A = np.zeros((1024, 1024, 3)); AL = np.zeros((1024, 1024)); NM = np.zeros((1024, 1024, 3)); NM[..., 2] = 1
    bark = _load_tex(out, f"T_{sp}_Bark_BC.jpg")
    for season in (("Summer", "Fall") if sp in SEASONAL else ("Summer",)):
        leaf = _load_tex(out, f"T_{sp}_Leaf_BC.png" if season == "Summer" else f"T_{sp}_Leaf_{season}_BC.png")
        texs = {f"M_{sp}_Bark": (bark, False), f"M_{sp}_Leaf": (leaf, True)}
        for aid in IMP_TREES[sp]:
            ms, _ = _tree(aid).build(0)
            ms = [m for m in ms if not (getattr(m, "extras", None) or {}).get("hidden")]
            F = _imp_frame(aid)
            views = []
            for vi, a_ in enumerate(IMP_ANG):
                d = np.array([math.cos(a_), 0, math.sin(a_)]); r = np.array([math.cos(a_ + math.pi / 2), 0, math.sin(a_ + math.pi / 2)])
                hx, S = F["side"][vi]
                views.append((vi, np.array([r, UP, d]), S, np.array([0, F["ymin"] + S / 2, 0]), True))
            if IMP_TOP_QUAD: views.append((3, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), F["top"], np.zeros(3), False))
            for vi, M, S, org, flip in views:
                c, a, n = _raster_view(ms, texs, M, R, S, org, flipv=True)
                # downsample 2x: premultiplied colour, fractional alpha boosted to keep coverage at distance
                cs = c.reshape(IMP_CELL, SS, IMP_CELL, SS, 3).sum((1, 3)); as_ = a.reshape(IMP_CELL, SS, IMP_CELL, SS).sum((1, 3))
                ns = n.reshape(IMP_CELL, SS, IMP_CELL, SS, 3).sum((1, 3))
                cc = cs / np.maximum(as_, 1e-6)[..., None]
                lum = (cc @ np.array([0.2126, 0.7152, 0.0722]))[..., None]; ds = IMP_DESAT.get((sp, season), 0.1); cc = (cc * (1 - ds) + lum * ds) * IMP_GAIN[(sp, season)]; aa = np.clip(as_ / (SS * SS) * 1.35, 0, 1)
                nn = ns / np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-6); nn[as_ == 0] = (0, 0, 1)
                x0, y0 = _imp_cell_px(sp, aid, vi, season)
                A[y0:y0 + IMP_CELL, x0:x0 + IMP_CELL] = lin2srgb(cc); AL[y0:y0 + IMP_CELL, x0:x0 + IMP_CELL] = aa
                NM[y0:y0 + IMP_CELL, x0:x0 + IMP_CELL] = nn
    A = _dilate(A, AL, iters=6)
    files = [_save_png_q(out, f"T_{sp}_Imp_BC.png", A, AL)]
    NM[..., 1] *= 1.0
    files.append(_save(out, f"T_{sp}_Imp_N.jpg", NM * 0.5 + 0.5, q=88))
    return files

# =================================================================== logged cypress stump, cypress knees (static props)
def _grid_mesh(P, U, V, mat, closed=True, COL=None):
    """Quad grid (n rings x W columns, last column duplicates the first) -> Mesh with numeric smooth normals."""
    n, W = P.shape[:2]
    dth = np.roll(P[:, :-1], -1, axis=1) - np.roll(P[:, :-1], 1, axis=1); dth = np.concatenate([dth, dth[:, :1]], axis=1)
    ds = np.gradient(P, axis=0); N = _norm(np.cross(dth, ds))
    c = P.reshape(-1, 3).mean(0); rad = (P - c) * np.array([1, 0, 1])
    flip = np.einsum("ijk,ijk->ij", N, rad) < 0; N[flip] *= -1          # outward
    idx = np.arange(n * W).reshape(n, W)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); cc = idx[1:, :-1].ravel(); d = idx[1:, 1:].ravel()
    I = np.r_[np.c_[a, b, d], np.c_[a, d, cc]]
    m = mk(P.reshape(-1, 3), N.reshape(-1, 3), np.c_[U.reshape(-1), V.reshape(-1)], I, mat,
           COL=None if COL is None else COL.reshape(-1, 3))
    return m

def _stump_r(th, y, seed=4, R0=1.0, flare=0.42, lobes=9):
    yy = np.maximum(y + 0.3, 0.0)
    fl = 1 + flare * np.exp(-yy / 0.9) + 0.12 * np.exp(-yy / 2.5)
    warp = 0.35 * np.sin(3 * th + seed) + 0.2 * np.sin(5 * th + 2 * seed)
    rid = (0.5 + 0.5 * np.cos(lobes * th + warp * 2.2)) ** (1.4 + 1.2 * np.clip(yy / 2.0, 0, 1))
    var = 0.55 + 0.9 * (0.5 + 0.5 * np.sin(2 * th + seed * 1.7))
    A = 0.24 * var * (1 - sstep(1.0, 2.6, yy))
    return R0 * fl * (1 + A * (rid - 0.3)) * (1 + 0.04 * np.sin(2 * th + 1.3) + 0.02 * np.sin(7 * th + 3 * y))

def stump_lod(q):
    """Giant early-1900s logged bald-cypress stump: fluted buttress flaring below y=0, ~2.2 m across the flat weathered
    saw-cut top at ~2.9 m, two springboard notches, rotted-out hollow heart, a cypress sapling and ferns on top."""
    rng = np.random.default_rng(77); Ht = 2.9; tilt = 0.07; phi = 0.8
    W = [40, 22, 10][q]; th = np.linspace(0, 2 * math.pi, W + 1)
    ys = [[-0.3, -0.15, 0.0, 0.15, 0.32, 0.55, 0.85, 1.2, 1.5, 1.62, 1.63, 1.78, 1.79, 2.05, 2.2, 2.32, 2.33, 2.48, 2.49, 2.7, 1.0],
          [-0.3, 0.0, 0.3, 0.7, 1.2, 1.8, 2.4, 1.0], [-0.3, 0.2, 0.9, 1.0]][q]
    ys = np.array(ys[:-1]); n = len(ys)
    TH, Y = np.meshgrid(th, ys)
    top = Ht + tilt * np.cos(th - phi)                      # slightly tilted saw cut
    Y = np.vstack([Y, top[None]]); TH = np.vstack([TH, th[None]])
    R = _stump_r(TH, Y)
    if q == 0:   # springboard notches: rectangular pockets chopped into the side (two columns wide)
        for (y0, y1, k0) in ((1.62, 1.79, 6), (2.32, 2.49, 27)):
            band = (Y > y0 - 1e-3) & (Y < y1 + 1e-3)
            cols = np.zeros(W + 1, bool); cols[k0:k0 + 3] = True
            if k0 == 0: cols[W] = True
            R[band & cols[None, :]] -= 0.2
    P = np.dstack([np.cos(TH) * R, Y, np.sin(TH) * R])
    u_rep = 8
    COLb = np.ones(P.shape) * np.array([0.9, 0.9, 0.92])
    COLb *= (0.55 + 0.45 * sstep(-0.05, 0.6, Y))[..., None]          # water / mud stain band
    wall = mk(*[None] * 4, "M_Cypress_Bark") if False else _grid_mesh(P, TH / (2 * math.pi) * u_rep, Y, "M_Cypress_Bark", COL=COLb)
    ms = [wall]
    # top annulus (weathered saw cut) in the atlas 'stumptop' cell, hollow heart
    cells = atlas_layout("Cypress"); st = [c for c in cells if c.kind == "stumptop"][0]; x0, y0_, w, h = st.rect
    Rt = R[-1]; Rmax = float(Rt.max()) * 1.02; rh = 0.34 * 1.08 * (1 + 0.08 * np.sin(3 * th + 1.0))
    ring_o = P[-1]; ring_i = np.c_[np.cos(th) * rh, top - 0.02, np.sin(th) * rh]
    def tuv(Q):
        return np.c_[(x0 + w / 2 + Q[:, 0] / Rmax * (w / 2 - 2)) / ATL, (y0_ + h / 2 + Q[:, 2] / Rmax * (h / 2 - 2)) / ATL]
    Pt = np.vstack([ring_o, ring_i]); k = W + 1
    It = np.array([(j, j + 1, k + j + 1) for j in range(W)] + [(j, k + j + 1, k + j) for j in range(W)])
    nrm = _norm(np.array([math.cos(phi) * tilt / 1.08, 1.0, math.sin(phi) * tilt / 1.08]))
    ms.append(mk(Pt, np.tile(nrm, (len(Pt), 1)), tuv(Pt), It, "M_Cypress_Leaf", COL=np.full((len(Pt), 3), 0.95)))
    # hollow: inner wall down 1.3 m, dark rotted wood, closed by a leaf-litter floor
    dep = np.array([0.0, 0.5, 1.3]) if q < 2 else np.array([0.0, 1.3])
    Ri = rh[None, :] * (1 - 0.15 * dep[:, None])
    Pi = np.dstack([np.cos(th)[None] * Ri, (top - 0.02)[None] - dep[:, None], np.sin(th)[None] * Ri])
    inner = _grid_mesh(Pi, np.broadcast_to(th / (2 * math.pi) * 3, Ri.shape), np.broadcast_to(-dep[:, None], Ri.shape), "M_Cypress_Bark",
                       COL=np.broadcast_to(np.array([0.32, 0.3, 0.28]) * (1 - 0.3 * dep / 1.3)[:, None, None], Pi.shape).copy())
    inner.N = -inner.N; fix_winding(inner); ms.append(inner)
    fl = Pi[-1]; cfl = np.array([0, float(fl[:, 1].mean()) - 0.05, 0])
    Pf = np.vstack([fl, cfl]); If = np.array([(j + 1, j, W + 1) for j in range(W)])
    ms.append(mk(Pf, np.tile(UP, (len(Pf), 1)), np.c_[Pf[:, 0], Pf[:, 2]], If, "M_Cypress_Bark", COL=np.full((len(Pf), 3), 0.28)))
    # sapling growing out of the hollow + swamp ferns on the rim
    cards = []
    sp_cells = [i for i, c in enumerate(cells) if c.kind == "spray"]; fern = [i for i, c in enumerate(cells) if c.kind == "fern"][0]
    base = np.array([0.12, float(cfl[1]), -0.05]); stem_top = base + np.array([0.25, 1.15 + Ht - cfl[1], 0.1])
    stem = Br(np.linspace(base, stem_top, 6), taper(6, 0.025, 0.008, 1.0), 2, rng=rng)
    if q < 2:
        d = tube(stem, 5 if q == 0 else 3, np.linspace(0, stem.L, 5 if q == 0 else 2), tip=True)
        ms.append(mk(d["P"], d["N"], d["UV"], d["I"], "M_Cypress_Bark", COL=np.full((len(d["P"]), 3), 0.8)))
    nsp = [9, 5, 2][q]
    for k in range(nsp):
        f = 0.35 + 0.65 * k / max(nsp - 1, 1); p_ = base + (stem_top - base) * f
        az = k * 2.4 + rng.normal(0, 0.3); dirh = _rad(az)
        cards.append(dict(cell=sp_cells[k % len(sp_cells)], p=p_, u=_norm(dirh * 0.9 + UP * 0.25), n=_norm(UP - dirh * 0.25),
                          scale=0.9 * (1.1 - 0.4 * f) * (1.5 if q == 2 else 1.0), kind="leaf", tint=rng.random()))
    nf = [10, 6, 0][q]
    for k in range(nf):
        az = k * 2 * math.pi / max(nf, 1) + rng.normal(0, 0.2); rr = float(_stump_r(np.array(az), np.array(Ht))) * 0.8
        p_ = np.array([math.cos(az) * rr, Ht + tilt * math.cos(az - phi) - 0.02, math.sin(az) * rr])
        t_ = _rad(az + math.pi / 2)
        cards.append(dict(cell=fern, p=p_, u=_norm(UP + _rad(az) * 0.4), n=t_, scale=rng.uniform(0.9, 1.3), kind="fern", tint=rng.random()))
    if cards:
        Pv, Nc, UV, I, cid, _ = card_geo(cells, cards)
        Nv = _norm(Nc * 0.5 + UP * 0.5)
        tint = np.array([c["tint"] for c in cards])[cid]
        COL = np.clip((0.82 + 0.18 * tint)[:, None] * np.ones(3), 0, 1)
        ms.append(mk(Pv, Nv, UV, I, "M_Cypress_Leaf", COL=COL))
    for m in ms: fix_winding(m)
    ms[0].extras = {"species": "bald cypress (Taxodium distichum), logged stump", "wind": None, "destruction": None}
    H = []
    if q == 0:
        P0 = P.reshape(-1, 3)
        H.append(chull(P0[P0[:, 1] <= 0.9][::2])); H.append(chull(P0[P0[:, 1] >= 0.8][::2]))
    return ms, H

KNEES = [(0.0, 0.0, 0.95, 0.2), (0.75, 0.35, 0.55, 0.15), (-0.55, 0.6, 0.72, 0.17), (0.35, -0.8, 0.42, 0.13), (-0.9, -0.45, 0.33, 0.12),
         (1.25, -0.3, 0.62, 0.16), (-0.2, 1.35, 0.48, 0.14)]

def knees_lod(q):
    """Cluster of 7 bald-cypress knees: conical woody root outgrowths 0.33-0.95 m tall with knobby rounded tops,
    flared bases continuing below y=0, irregular lobed cross-sections. No wind, no split."""
    rng = np.random.default_rng(91); W = [12, 8, 5][q]; nr = [9, 5, 3][q]
    th = np.linspace(0, 2 * math.pi, W + 1); ms = []; H = []
    for k, (x, z, hgt, rb) in enumerate(KNEES):
        ph = rng.random(3) * 6.28; lean = rng.normal(0, 0.07, 2)
        t = np.linspace(0, 1, nr)
        y = -0.15 + (hgt + 0.15) * (1 - (1 - t) ** 1.6)
        TH, Yg = np.meshgrid(th, y)
        f = (Yg + 0.15) / (hgt + 0.15)
        prof = rb * (1.0 + 0.9 * np.exp(-(Yg + 0.15) / 0.08)) * (1 - 0.55 * f ** 1.3)
        prof = prof * np.sqrt(np.clip(1 - ((f - 0.78) / 0.22).clip(0, 1) ** 2, 0, 1))      # knobby rounded top
        lob = 1 + 0.16 * np.sin(3 * TH + ph[0]) + 0.08 * np.sin(5 * TH + ph[1]) + 0.1 * np.sin(2 * TH + ph[2]) * f
        Rr = np.maximum(prof * lob, 0.004)
        P = np.dstack([x + np.cos(TH) * Rr + lean[0] * (Yg + 0.15) * 0.6, Yg, z + np.sin(TH) * Rr + lean[1] * (Yg + 0.15) * 0.6])
        COL = np.ones(P.shape) * (0.62 + 0.38 * sstep(-0.05, 0.35, Yg))[..., None] * np.array([1.0, 0.97, 0.94])
        m = _grid_mesh(P, TH / (2 * math.pi) * 2, Yg * 1.4 + k * 0.37, "M_Cypress_Bark", COL=COL)
        tip = P[-1].mean(0) + np.array([0, 0.02, 0]); n0 = len(m.P)
        m.P = np.vstack([m.P, tip]); m.N = np.vstack([m.N, UP]); m.UV = np.vstack([m.UV, [1.0, float(m.UV[:, 1].max())]])
        m.COL = np.vstack([m.COL, [1, 0.97, 0.94]])
        last = np.arange((nr - 1) * (W + 1), nr * (W + 1))
        m.I = np.r_[m.I, np.c_[last[:-1], last[1:], np.full(W, n0)]]
        fix_winding(m); ms.append(m)
        if q == 0: H.append(chull(P.reshape(-1, 3)))
    ms[0].extras = {"species": "bald cypress (Taxodium distichum) knees", "wind": None, "destruction": None}
    return ms, H

BUILDERS = {"Oak_Live_A": oak_tree, "Oak_Live_B": oak_tree, "Oak_Live_Young": oak_tree,
            "Sweetgum_A": excurrent_tree, "Sweetgum_B": excurrent_tree, "Cypress_Bald_A": cypress_tree, "Cypress_Bald_B": cypress_tree}
AO = {}
REG = {}
DESC = {
    "Oak_Live_A": "Southern live oak, plantation-alley form: 15.5 m tall, ~25 x 32 m spread (wider than tall). Short buttressed bole "
                  "(1.6 m DBH) splitting at ~2.7 m into seven huge limbs that sweep out nearly horizontally and sag unevenly; one "
                  "long limb kinks down to rest on the ground at a single point and rises again; broad dense dark evergreen dome, "
                  "Spanish moss curtains, resurrection fern on the limb tops.",
    "Oak_Live_B": "Southern live oak, asymmetric gnarly roadside form: 13.5 m tall, ~30 m spread, leaning bole splitting at 1.9 m, "
                  "long sinuous limbs reaching out over the road side, one sagging to touch the ground, the rest above head "
                  "height; crown pushed off-centre; heavy Spanish moss.",
    "Oak_Live_Young": "Young southern live oak, 6 m tall, ~7 m spread: short trunk forking at 1.25 m into four ascending limbs, "
                      "round dense crown, a few wisps of Spanish moss.",
}
DESC.update({
    "Cypress_Bald_A": "Bald cypress, younger open conical crown: 24 m tall, ~13 m spread. Buttressed base with 8 fluted ridges flaring "
                      "to ~3 m across at the waterline and continuing below y=0 (stands in 0.3-0.6 m of water or on dry ground; dark "
                      "water-stain band to ~0.6 m); straight, strongly tapering bole; airy tiers of horizontal-to-drooping branches "
                      "carrying layered, feathery two-ranked sprays; light Spanish moss.",
    "Cypress_Bald_B": "Bald cypress, old-growth form: 27 m tall, ~20 m spread; broad 9-ridged fluted buttress with stain band, tall clear "
                      "tapering bole, a few dead lower stubs, and a broad flat irregular crown of eight big crooked spreading limbs "
                      "with layered sprays and bare dead spikes; light Spanish moss.",
    "Sweetgum_A": "Sweetgum, young pyramidal form: 19 m tall, ~9 m spread; excurrent grey-brown furrowed bole, whorled ascending "
                  "branches, glossy star-shaped 5-lobed leaves and hanging spiky gumballs.",
    "Sweetgum_B": "Sweetgum, mature oval form: 24.5 m tall, ~14 m spread; clear bole to ~6 m, ascending limbs, oval crown, gumballs.",
})
_SEASON_NOTE = (" Foliage material M_{sp}_Leaf with KHR_materials_variants Summer / Fall (M_{sp}_Leaf_Fall swaps the base colour "
                "atlas; the impostor swaps M_{sp}_Impostor -> M_{sp}_Impostor_Fall cells).")
_COMMON_NOTE = (" Origin at the trunk base on the ground; roots/flare continue below y=0. 4 LODs (0-25 / 25-60 / 60-150 / 150+ m), "
                "LOD3 = impostor. COLOR_0 = baked canopy occlusion, _WIND = bend/phase/flutter/hierarchy. Destructible: node "
                "Trunk_Upper (pivot at the cut) + hidden break caps; UCX trunk hulls (moving hulls under Trunk_Upper).")
DESC["Cypress_Bald_OldStump"] = ("Giant logged bald-cypress stump from the early-1900s cutover: 2.9 m tall, ~2.3 m across the flat, "
    "weathered grey saw-cut top (slightly tilted), fluted buttress flaring to ~3.5 m and continuing below y=0 for standing water, "
    "two springboard notches chopped into the side, rotted-out hollow heart ~0.7 m across and 1.3 m deep, a young cypress "
    "sapling growing out of the hollow and swamp ferns on the rim. Static: no wind, no split; 2 convex UCX hulls. "
    "Materials M_Cypress_Bark + M_Cypress_Leaf (shared cypress atlas, Summer/Fall variants apply to the sapling).")
DESC["Cypress_Knees_Cluster"] = ("Cluster of 7 bald-cypress knees, 0.33-0.95 m tall, in a ~2.5 m patch: conical woody root "
    "outgrowths with knobby rounded tops, flared bases continuing below y=0, lobed cross-sections, darker water-stained "
    "lower part. Static: no wind, no split; one convex UCX hull per knee. Material M_Cypress_Bark.")
REG["Cypress_Bald_OldStump"] = (stump_lod, CAT, 3, "ground or shallow water (outdoor), swamp props", DESC["Cypress_Bald_OldStump"])
REG["Cypress_Knees_Cluster"] = (knees_lod, CAT, 3, "ground or shallow water (outdoor), around bald cypress", DESC["Cypress_Knees_Cluster"])
AO["Cypress_Bald_OldStump"] = dict(off=True); AO["Cypress_Knees_Cluster"] = dict(off=True)
for _k in ("Oak_Live_A", "Oak_Live_B", "Oak_Live_Young", "Cypress_Bald_A", "Cypress_Bald_B", "Sweetgum_A", "Sweetgum_B"):
    _sp = "Cypress" if _k.startswith("Cyp") else ("Sweetgum" if _k.startswith("Sweet") else None)
    REG[_k] = (b_tree(_k), CAT, 4, "ground (outdoor); instanced in forests",
               DESC[_k] + _COMMON_NOTE + (_SEASON_NOTE.format(sp=_sp) if _sp else ""))
    AO[_k] = dict(off=True)

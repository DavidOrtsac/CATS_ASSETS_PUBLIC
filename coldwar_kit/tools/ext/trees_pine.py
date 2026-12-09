"""Louisiana pines -- the bulk of the 1962 piney woods, pulpwood plantations and open longleaf flatwoods.

Assets (category Vegetation, real metres, origin at the trunk base on the ground, Y up, roots and flare 0.15-0.25 m
below y=0):
  Pine_Loblolly_A/_B/_C   mature loblolly (Pinus taeda), 25-28 m: long clear self-pruned bole, compact irregular crown
                          in the top third built from tufted branch ends; _B leans with a one-sided crown, _C has a
                          forked top.
  Pine_Loblolly_Young     plantation loblolly, ~8.5 m, conical crown carried low (row-planted stands).
  Pine_Longleaf_A/_B      mature longleaf (Pinus palustris), 28-30 m: few thick upswept limbs, big drooping foxtails.
  Pine_Longleaf_GrassStage stemless fountain of 30-45 cm needles, ~0.8 m (understory budget).
  Pine_Snag               dead standing pine, ~16 m: broken splintered top, grey bark falling off in patches over
                          silvery wood, stubs, woodpecker holes. Bark/wood only.
  Log_Pine_Fallen         ~9.5 m fallen pine, partly sunk, peeling bark, splintered end, stubs, moss on the ground side.

Construction
  * Skeleton: parallel-transport tubes for trunk, leaders, primaries, secondaries, dead stubs and surface roots.
    Trunk radius = DBH taper with a buttress flare and lobed base; bark UV tiles every 1.5 m with a slight helical
    shear, plus low-frequency vertex-colour mottling (greyer/darker low, redder/plated high) against repetition.
  * Foliage: alpha-tested cards cut to 6-8-vertex polygons around the painted alpha. Needle sprites are painted from
    small 3D needle scenes (fascicles of 3, curved, dark blue-green at the base to sun yellow-green at the tips) with a
    coverage-preserving halo: a soft darker fuzz written with alpha just under the 0.45 cutoff, invisible at full
    resolution, which keeps minified tufts full and fuzzy in box-filtered mips. Engines should still import the
    needle atlases with coverage-preserving mips (alpha rescaled per mip) and draw them with alpha-to-coverage.
    LOD0 loblolly clump = 3 crossed branch-end sprites + 1 splayed side shoot + crossed real-size tufts attached to
    the outer part of the supporting branch; primaries gather into 5-7 foliage masses (sky holes between them).
  * Colour: COL bakes canopy self-occlusion (voxel density field, sky visibility along 29 directions): dark
    blue-green inside, sun yellow-green on the outer top shell; bark darker low on the bole. Normals of cards are
    bent 90% crown-hull/clump + 10% card. Built-in AO bake is off (COL already carries it).
  * LODs: LOD0 (<25 m), LOD1 (~25% tris, clump sprites), LOD2 (<=1.5k, 6-sided trunk, primaries only + 2 crossed
    clump cards per clump), LOD3 impostor (3 crossed double-sided quads at 0/60/120 deg + a top quad, 8 tris) baked
    from LOD0 by a numpy rasteriser into one shared atlas per species group (loblolly group incl. young + snag,
    longleaf group); uniform metres-per-pixel across the atlas, so instances match in brightness and scale.
  * Wind (_WIND RGBA on every LOD incl. impostor): R bend = (height/H)^2 + branch accumulation along limbs, G = per
    branch phase, B = flutter (0 wood, rising to 1 at card edges), A = hierarchy 0 trunk / 1/3 primary / 2/3
    secondary / 1 foliage. Root extras "wind": {height, crown_radius, stiffness}. Logs carry R=B=0.
  * Destruction: trunk split at 0.4-0.65 m; node "Trunk_Upper" (pivot at the trunk centre on the cut) carries the
    bole, crown and its own UCX hulls; stump + roots stay on the root. Hidden caps BreakCap_Trunk_Stump /
    BreakCap_Trunk_Upper (pale splintered end grain with a bark rim) on LOD0-2. Logs/grass stage are not split.
  * Textures: T_PineLob_*, T_PineLong_*, T_PineDead_* (bark BC/N/ORM 1024 tiling, needle atlases 1024 PNG with
    alpha, impostor BC PNG + N, dead-wood atlas 512 PNG). make_textures() writes all of them.
"""
import math, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFile
ImageFile.MAXBLOCK = max(ImageFile.MAXBLOCK, 1 << 25)
from core import Mesh, merge, fix_winding, T, S, Rx, Ry, Rz, chain, D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEX_DIR = [os.path.join(ROOT, "textures")]      # where the builders read the needle atlases (make_textures may redirect it)
CAT = "Vegetation"


# =================================================================== small utilities
def _rng(seed): return np.random.default_rng(seed)

def _nrm(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def srgb2lin(c):
    c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)

def tnoise(h, w, beta=2.0, sx=1.0, sy=1.0, seed=0):
    """Tileable FFT noise, zero mean, unit std. sx / sy > 1 suppress variation along x / y (streaks)."""
    F = np.fft.fft2(_rng(seed).standard_normal((h, w)))
    ky = np.fft.fftfreq(h)[:, None] * h / max(h, w) * sy
    kx = np.fft.fftfreq(w)[None, :] * w / max(h, w) * sx
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    F /= k ** beta; F[0, 0] = 0
    r = np.real(np.fft.ifft2(F)); return (r - r.mean()) / (r.std() + 1e-12)

def blur(a, s):
    """Gaussian blur (wrap-around) of a 2D array via FFT."""
    h, w = a.shape
    ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.fftfreq(w)[None, :]
    G = np.exp(-2 * (math.pi * s) ** 2 * (kx ** 2 + ky ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * G))

def blur_clamp(a, s):
    """Gaussian blur without wrap (pads)."""
    p = int(3 * s) + 2
    b = np.pad(a, p, mode="edge") if a.ndim == 2 else np.pad(a, ((p, p), (p, p), (0, 0)), mode="edge")
    if b.ndim == 2: return blur(b, s)[p:-p, p:-p]
    return np.dstack([blur(b[..., k], s)[p:-p, p:-p] for k in range(b.shape[2])])

def voronoi(W, H, nx, ny, seed, wx=None, wy=None, jitter=0.9, ay=1.0):
    """Tileable Voronoi on a W x H pixel grid with nx x ny jittered sites (cells W/nx x H/ny px).
    wx, wy: optional per-pixel warp in pixels; ay < 1 squeezes vertical distances (plates elongated along y).
    Returns F1, F2 (px), cell id."""
    r = _rng(seed)
    jx = 0.5 + (r.random((ny, nx)) - 0.5) * jitter; jy = 0.5 + (r.random((ny, nx)) - 0.5) * jitter
    cw, ch = W / nx, H / ny
    y, x = np.mgrid[0:H, 0:W].astype(float)
    if wx is not None: x = x + wx
    if wy is not None: y = y + wy
    cx = np.floor(x / cw).astype(int); cy = np.floor(y / ch).astype(int)
    F1 = np.full((H, W), 1e9); F2 = np.full((H, W), 1e9); ID = np.zeros((H, W), int)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            gx = cx + dx; gy = cy + dy
            mx = np.mod(gx, nx); my = np.mod(gy, ny)
            px = (gx + jx[my, mx]) * cw; py = (gy + jy[my, mx]) * ch
            d = np.hypot(x - px, (y - py) * ay)
            idn = my * nx + mx
            closer = d < F1
            F2 = np.where(closer, F1, np.minimum(F2, d)); ID = np.where(closer, idn, ID); F1 = np.where(closer, d, F1)
    return F1, F2, ID

def normal_from_height(hgt, strength, wrap=True):
    if wrap:
        dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5; dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    else:
        dx = np.gradient(hgt, axis=1); dy = np.gradient(hgt, axis=0)
    n = np.dstack([-dx * strength, dy * strength, np.ones_like(hgt)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)

def save_img(out, name, rgb, alpha=None, q=86, size=None):
    a = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    if alpha is not None:
        img = Image.fromarray(np.dstack([a, (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)]), "RGBA")
    else:
        img = Image.fromarray(a, "RGB")
    if size: img = img.resize(size, Image.LANCZOS)
    path = os.path.join(out, name)
    if name.endswith(".png"): img.save(path, optimize=True)
    else: img.save(path, quality=q, optimize=True, subsampling=0 if name.endswith("_N.jpg") else 2)
    return name

def C8(*rgb): return np.array(rgb, float) / 255.0


# =================================================================== bark textures (1024 tiling, 1 m x 1 m)
BARK_M = 1.5          # metres covered by one bark tile (both directions)

def _flakes(W, H, seed, n=(34, 22), ay=0.7):
    """Small scale layer on a plate: per-flake random height step and a soft lip along the flake edge."""
    f1, f2, fid = voronoi(W, H, n[0], n[1], seed, tnoise(H, W, 2.0, seed=seed + 1) * 10, tnoise(H, W, 2.0, seed=seed + 2) * 10, 1.0, ay)
    rv = _rng(seed).random(fid.max() + 1)
    e = f2 - f1
    return rv[fid], sstep(0.0, 5.0, e), f1

def plate_field(W, H, nx, ny, seed, ay=0.5, warp=(16, 26), p_vert=0.45, p_horz=0.12, jitter=1.0):
    """Angular bark plates: a jittered Voronoi whose cells are randomly merged with their vertical (and sometimes
    horizontal) neighbours, so plates are flat, irregular polygons of very different sizes, longer than wide.
    Returns (edge distance in px to the nearest boundary with a DIFFERENT plate, plate id)."""
    r = _rng(seed)
    jx = 0.5 + (r.random((ny, nx)) - 0.5) * jitter; jy = 0.5 + (r.random((ny, nx)) - 0.5) * jitter
    parent = np.arange(nx * ny)
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for yy in range(ny):
        for xx in range(nx):
            i = yy * nx + xx
            for (dx, dy, p) in ((0, 1, p_vert), (1, 0, p_horz)):
                if r.random() < p:
                    j = ((yy + dy) % ny) * nx + (xx + dx) % nx
                    a_, b_ = find(i), find(j)
                    if a_ != b_: parent[max(a_, b_)] = min(a_, b_)
    grp = np.array([find(i) for i in range(nx * ny)])
    cw, ch = W / nx, H / ny
    y, x = np.mgrid[0:H, 0:W].astype(float)
    x = x + tnoise(H, W, 2.1, seed=seed + 1) * warp[0] + tnoise(H, W, 1.1, seed=seed + 3) * 2.5
    y = y + tnoise(H, W, 2.1, seed=seed + 2) * warp[1]
    cx = np.floor(x / cw).astype(int); cy = np.floor(y / ch).astype(int)
    offs = [(dx, dy) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]
    def sites(dx, dy):
        gx = cx + dx; gy = cy + dy; mx = np.mod(gx, nx); my = np.mod(gy, ny)
        px = (gx + jx[my, mx]) * cw; py = (gy + jy[my, mx]) * ch
        return np.hypot(x - px, (y - py) * ay), grp[my * nx + mx]
    F1 = np.full((H, W), 1e9); G1 = np.zeros((H, W), int)
    for dx, dy in offs:
        d, g = sites(dx, dy); c = d < F1; F1 = np.where(c, d, F1); G1 = np.where(c, g, G1)
    Fo = np.full((H, W), 1e9)
    for dx, dy in offs:
        d, g = sites(dx, dy); Fo = np.where(g != G1, np.minimum(Fo, d), Fo)
    return (Fo - F1) * 0.5, G1


def bark_plates(seed, nx, ny, ay, face, face2, under, grey, fissure, fw=(3.0, 6.5), terr=(7, 22), merge=(0.45, 0.12),
                weather=0.45, layers=2, warp=(16, 26), sat=1.0, val=1.0):
    """Flat angular plates separated by narrow dark fissures; flaky layered (terraced) plate edges where the outer
    scales peel back to a fresher under-layer. No bevelled / domed cells."""
    W = H = 1024; r = _rng(seed)
    edge, gid = plate_field(W, H, nx, ny, seed, ay, warp, p_vert=merge[0], p_horz=merge[1])
    n1 = tnoise(H, W, 2.2, seed=seed + 5); n2 = tnoise(H, W, 1.6, seed=seed + 6)
    nlo = tnoise(H, W, 2.8, seed=seed + 7)                               # broad zones of open / tight fissures
    w = fw[0] + (fw[1] - fw[0]) * np.clip(0.5 + 0.35 * n1 + 0.45 * nlo, 0, 1)
    fis = 1 - sstep(w * 0.55, w, edge)                                   # 1 in the fissure
    pr = r.random(gid.max() + 1)[gid]; pr2 = r.random(gid.max() + 1)[gid]
    tilt = (r.random(gid.max() + 1)[gid] - 0.5)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    # peeling layers: irregular, vertically stretched patches of the outer scale layer missing, more likely near the
    # plate edges (not concentric to the outline: no bevel); each lost layer exposes a fresher under-layer
    near = np.exp(-np.maximum(edge - w, 0) / (terr[1] * 1.2))
    lay = np.zeros_like(edge)
    for k in range(layers):
        pn = tnoise(H, W, 2.7, sx=1.0, sy=0.45, seed=seed + 20 + k) + 0.9 * (r.random(gid.max() + 1)[gid] - 0.5)
        pn = pn + 0.06 * tnoise(H, W, 1.5, seed=seed + 30 + k)
        lay += sstep(-0.04, 0.04, pn + 0.55 - 0.9 * near - 0.25 * k)
    lay /= layers                                                        # 0 lowest layer .. 1 intact outer face
    fib = tnoise(H, W, 1.3, sx=1.0, sy=14.0, seed=seed + 9)
    fr, fe, _ = _flakes(W, H, seed + 30, (26, 16), 0.6)
    face_h = 0.55 + 0.10 * pr + 0.012 * tilt * np.sin(xx / W * 6.283 * 3 + pr * 6) + 0.10 * lay + 0.002 * fr + 0.0015 * fib
    hgt = face_h * (1 - fis) + (0.06 + 0.03 * fib) * fis
    # colour: plate faces red-brown / orange-red with per-plate variation; under-layers fresher; weathered grey
    # patches on the outer layer; fissures dark grey-black
    t = pr[..., None]
    col = face * (1 - t) + face2 * t
    wz = sstep(0.3, 0.8, weather * (0.6 * (0.5 + 0.5 * tnoise(H, W, 1.8, seed=seed + 11)) + 0.7 * pr2 + 0.25 * fr))[..., None]
    col = col * (1 - wz * lay[..., None] * 0.75) + grey * wz * lay[..., None] * 0.75
    u = (1 - lay)[..., None]
    col = col * (1 - u * 0.55) + under * u * 0.55
    col = col * (0.97 + 0.03 * fe)[..., None]
    col *= (0.9 + 0.1 * (0.5 + 0.5 * tnoise(H, W, 1.0, seed=seed + 12)))[..., None]
    # step shadow just below each terrace line (layer thickness reads at 10 m)
    step = np.clip(np.abs(np.gradient(lay, axis=0)) + np.abs(np.gradient(lay, axis=1)), 0, 0.5) * 2
    col *= (1 - 0.35 * step)[..., None]
    # fissure floor: not a uniform black net -- dark grey-black in the deep wide cracks, dark brown-grey in the narrow ones
    deep = sstep(fw[0], fw[1], w)[..., None]
    fcol = (fissure * deep + (fissure * 0.45 + face * 0.35 + grey * 0.2) * (1 - deep)) * (0.8 + 0.4 * (0.5 + 0.5 * fib))[..., None]
    f3 = fis[..., None]
    col = col * (1 - f3) + fcol * f3
    # overall tone: greyish-brown boles with the warmth kept on the intact plate faces
    g = np.dot(col, [0.3, 0.59, 0.11])[..., None]
    keep = sat + (1 - sat) * 0.45 * (lay * (1 - fis))[..., None]          # faces keep a little more chroma
    col = (g + (col - g) * keep) * val
    ao = (1 - 0.7 * fis) * (0.82 + 0.18 * lay) * (0.9 + 0.1 * fe)
    rough = 0.82 + 0.12 * fis
    return col, hgt, ao, rough

def bark_loblolly(seed=101):
    """Loblolly: irregular flat red-brown plates (vertically elongated, very variable size), grey weathered outer
    scales, narrow dark grey-black fissures."""
    return bark_plates(seed, 11, 6, 0.45, face=C8(110, 78, 64), face2=C8(98, 82, 72), under=C8(138, 88, 64),
                       grey=C8(118, 114, 110), fissure=C8(34, 30, 28), fw=(2.5, 10.0), terr=(5, 14), merge=(0.42, 0.12),
                       weather=0.62, sat=0.70, val=0.94)

def bark_longleaf(seed=202):
    """Longleaf: large flat orange-brown plates, papery layered edges, thin dark fissures."""
    return bark_plates(seed, 8, 4, 0.5, face=C8(150, 94, 64), face2=C8(156, 108, 80), under=C8(186, 120, 82),
                       grey=C8(128, 114, 104), fissure=C8(40, 30, 26), fw=(2.5, 8.5), terr=(7, 20), merge=(0.38, 0.14), sat=0.62, val=0.92,
                       weather=0.35, layers=3)

def bark_dead(seed=303):
    """Snag / log: grey weathered bark plates falling off in patches over silvery checked bare wood."""
    W = H = 1024; r = _rng(seed)
    edge, ID = plate_field(W, H, 9, 5, seed, 0.45, p_vert=0.3, p_horz=0.1)
    plate = sstep(2.0, 5.0, edge)
    pid = r.random(ID.max() + 1)
    pn = 0.9 * tnoise(H, W, 2.9, sx=1.0, sy=1.8, seed=seed + 3) + (pid[ID] - 0.5) * 0.45
    bare = sstep(0.22, 0.34, pn)
    grain = tnoise(H, W, 1.0, sx=1.0, sy=40.0, seed=seed + 4)
    cn = tnoise(H, W, 1.4, sx=1, sy=40.0, seed=seed + 5)
    checks = sstep(0.93, 0.985, np.abs(cn) / np.abs(cn).max() * 1.0 + 0.0)            # few thin drying checks
    wood_h = 0.4 + 0.015 * grain - 0.25 * checks
    fr, fe, ff = _flakes(W, H, seed + 20)
    bark_h = (1 - plate) * 0.1 + plate * (0.72 + 0.03 * pid[ID] + 0.002 * fr)
    hgt = bark_h * (1 - bare) + wood_h * bare
    silver = C8(128, 122, 112); silver2 = C8(104, 97, 88); greyb = C8(100, 92, 84); dark = C8(40, 36, 33)
    g01 = (0.5 + 0.5 * grain)[..., None]
    wood = silver * g01 + silver2 * (1 - g01)
    wood = wood * (1 - 0.55 * checks)[..., None]
    wood = wood * (1 - 0.18 * sstep(0.3, 1.0, tnoise(H, W, 1.6, sx=1, sy=6, seed=seed + 6)))[..., None]
    t = pid[ID][..., None]
    bk = greyb * (0.85 + 0.3 * t) * (0.92 + 0.08 * tnoise(H, W, 1.0, seed=seed + 7))[..., None] * (0.95 + 0.05 * fe)[..., None]
    p3 = plate[..., None]; bk = dark * (1 - p3) + bk * p3
    b3 = bare[..., None]
    lipm = (sstep(0.0, 0.3, bare) * (1 - sstep(0.3, 0.7, bare)))[..., None]
    col = bk * (1 - b3) + wood * b3
    col = col * (1 - 0.45 * lipm) + C8(84, 58, 44) * 0.45 * lipm
    ao = (0.45 + 0.55 * plate) * (1 - bare) + (0.9 - 0.4 * checks) * bare
    rough = 0.85 * np.ones_like(hgt)
    return col, hgt, ao, rough

def write_bark(out, prefix, fn, nstr):
    col, hgt, ao, rough = fn()
    N = normal_from_height(blur(hgt, 0.8) * 1024, nstr)
    files = [save_img(out, f"{prefix}_BC.jpg", col, q=86),
             save_img(out, f"{prefix}_N.jpg", N * 0.5 + 0.5, q=74),
             save_img(out, f"{prefix}_ORM.jpg", np.dstack([ao, rough, np.zeros_like(ao)]), q=86, size=(512, 512))]
    return files


# =================================================================== needle sprites (procedural 3D needles -> painted atlas)
class NScene:
    """A small 3D model of needles, twigs, buds and cones (metres) that is painted into a sprite.
    Segments are drawn back to front (painter's algorithm) with per-segment shading."""
    def __init__(self):
        self.segs = []      # (p0, p1, rgb(lin), width_m or -px, kind)
        self.blobs = []     # (center, rgb, radius_m) ellipse discs (buds, cone scales)
    def line(self, P, rgbs, w, kind=0):
        for k in range(len(P) - 1):
            self.segs.append((P[k], P[k + 1], rgbs[min(k, len(rgbs) - 1)], w if np.ndim(w) == 0 else w[k], kind))
    def blob(self, c, rgb, r): self.blobs.append((np.asarray(c, float), np.asarray(rgb, float), r))


def _perp(a):
    a = _nrm(a); t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 0, 1.0])
    u = _nrm(np.cross(a, t)); v = np.cross(a, u); return u, v

def _rot_to(a, b):
    """3x3 rotation taking unit a onto unit b."""
    a = _nrm(a); b = _nrm(b); v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -0.9999:
        u, _ = _perp(a); return 2 * np.outer(u, u) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)

def _axis_rot(ax, ang):
    ax = _nrm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


SPEC_LOB = dict(nlen=(0.15, 0.23), per=3, nf=60, twig_len=0.10, spread=(0.55, 2.05), droop=0.0, curl=0.3, wpx=6.0, bundle_every=99,
                cols=[C8(128, 146, 60), C8(104, 130, 52), C8(80, 110, 46), C8(60, 92, 42), C8(70, 98, 56)],
                tip=C8(162, 170, 82), inner=C8(40, 62, 56), twig=C8(104, 82, 62), sheath=C8(92, 74, 58), bud=C8(150, 120, 90))
SPEC_LONG = dict(nlen=(0.26, 0.42), per=3, nf=95, twig_len=0.30, spread=(0.35, 1.45), droop=0.55, curl=0.15, wpx=4.6,
                 cols=[C8(112, 146, 62), C8(92, 132, 56), C8(76, 116, 50), C8(60, 100, 46), C8(84, 124, 70)],
                 tip=C8(150, 170, 88), inner=C8(44, 70, 58), twig=C8(120, 100, 82), sheath=C8(110, 92, 74), bud=C8(172, 160, 138))

def add_tuft(sc, base, axis, rng, sp, scale=1.0, nf=None, age=0.0, bud=True, twig=True):
    """One needle tuft (brush of fascicles) at the end of a twig. base: twig point where the tuft starts,
    axis: twig direction. sp: species spec. Needles leave the twig forward then splay outward (and droop for longleaf)."""
    axis = _nrm(axis); u, v = _perp(axis)
    tl = sp["twig_len"] * scale
    nf = nf or sp["nf"]
    if twig:
        P = [base + axis * tl * t for t in np.linspace(0.0, 1.0, 5)]
        sc.line(P, [sp["twig"] * (0.8 + 0.2 * k / 4) for k in range(4)], 0.010 * scale * (1.4 if sp is SPEC_LONG else 1.0), kind=1)
    for f in range(nf):
        t = 1 - rng.random() ** 1.6                       # dense toward the tip
        p0 = base + axis * tl * t
        ph = rng.random() * 2 * math.pi
        rad = math.cos(ph) * u + math.sin(ph) * v
        s0, s1 = sp["spread"]
        beta = s0 + (s1 - s0) * (1 - t) ** 0.8 * (0.6 + 0.4 * rng.random()) + rng.normal(0, 0.08)   # angle from the twig axis
        d0 = _nrm(axis * math.cos(beta) + rad * math.sin(beta))
        L = rng.uniform(*sp["nlen"]) * scale * (0.85 + 0.15 * t)
        cbase = sp["cols"][rng.integers(len(sp["cols"]))] * (0.9 + 0.2 * rng.random())
        young = t > 0.7 and rng.random() < 0.6
        for n in range(sp["per"]):
            dn = _nrm(d0 + rng.normal(0, 0.06, 3))
            pts = [p0]; d = dn.copy(); p = p0.copy(); nseg = 6
            for k in range(nseg):
                # outward curl (away from the axis) + gravity droop
                out = _nrm(d - axis * np.dot(d, axis) + 1e-6 * rad)
                d = _nrm(d + out * sp["curl"] / nseg + np.array([0, -1.0, 0]) * sp["droop"] * (k + 1) / nseg ** 1.5 * scale)
                p = p + d * L / nseg; pts.append(p)
            cols = []
            for k in range(nseg):
                tt = (k + 0.5) / nseg
                c = sp.get("inner", cbase * 0.6) * (1 - tt ** 0.7) + cbase * 1.05 * tt ** 0.7
                if young or t > 0.85: c = c * (1 - 0.45 * tt) + sp["tip"] * 0.45 * tt
                cols.append(c)
            w = [1.0, 1.0, 1.0, 0.95, 0.85, 0.7]
            sc.line(pts, cols, [x * -1 for x in w], kind=0)       # negative = width in sprite pixels (x wpx)
        sc.line([p0 - d0 * 0.004, p0 + d0 * 0.014 * scale], [sp["sheath"]], 0.0035 * scale, kind=2)
        if f % sp.get("bundle_every", 4) == 0:
            # needle bundle: a wide, darker, tapering stroke behind the fine needles. It keeps a spiky, radiating
            # silhouette alive in the minified mip levels (alpha-tested needles alone vanish there and leave blobs)
            q = [p0]; dd = d0.copy(); pp = p0.copy(); nb = 4
            Lb = L * rng.uniform(0.62, 0.85)
            for k in range(nb):
                out = _nrm(dd - axis * np.dot(dd, axis) + 1e-6 * rad)
                dd = _nrm(dd + out * sp["curl"] / nb + np.array([0, -1.0, 0]) * sp["droop"] * (k + 1) / nb ** 1.5 * scale)
                pp = pp + dd * Lb / nb; q.append(pp.copy())
            cb = cbase * 0.62
            sc.line(q, [cb * (0.8 + 0.1 * k) for k in range(nb)], [-sp.get("bundle_w", 3.4), -2.8, -2.1, -1.4], kind=3)
    if bud:
        tip = base + axis * tl
        for k in range(3):
            sc.blob(tip + axis * (0.006 + 0.008 * k) * scale * (2.0 if sp is SPEC_LONG else 1.0), sp["bud"] * (0.9 + 0.05 * k),
                    (0.007 - 0.0015 * k) * scale * (2.2 if sp is SPEC_LONG else 1.0))

def add_cone(sc, base, axis, rng, L=0.10, open_=0.6):
    """Loblolly cone: ovoid, 7-13 cm, brown scales with paler prickles (a column of blobs)."""
    axis = _nrm(axis)
    for k in range(9):
        t = k / 8
        r = L * 0.30 * math.sin(math.pi * (0.15 + 0.8 * t)) * (1 + 0.3 * open_)
        c = base + axis * L * t
        sc.blob(c, C8(120, 86, 56) * (0.75 + 0.35 * t), r)
        u, v = _perp(axis)
        for j in range(5):
            ph = j / 5 * 2 * math.pi + k * 0.6
            sc.blob(c + (math.cos(ph) * u + math.sin(ph) * v) * r * 0.75, C8(140, 102, 66) * (0.7 + 0.3 * rng.random()), r * 0.32)


def paint_scene(sc, R, size, ppm, anchor, wpx=4.2, ss=4, light=(0.3, 0.8, 0.5), fat=1.0, halo=0.0, hlevel=0.40, hdark=0.62):
    """Paint NScene sc with view rotation R (3x3, sprite x right, y up, z toward the viewer) into an RGBA float array
    (size = (w, h) final pixels). ppm = final pixels per metre, anchor = final pixel of the scene origin."""
    w, h = size; W, H = w * ss, h * ss
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(img)
    himg = Image.new("L", (W, H), 0); hdr = ImageDraw.Draw(himg)
    items = []
    L = _nrm(np.array(light, float))
    def proj(p):
        q = R @ p; return (anchor[0] + q[0] * ppm) * ss, (anchor[1] - q[1] * ppm) * ss, q[2]
    segs = sc.segs
    if segs:
        A = np.array([s[0] for s in segs]); B = np.array([s[1] for s in segs])
        QA = A @ R.T; QB = B @ R.T
        z = (QA[:, 2] + QB[:, 2]) * 0.5
        zmin, zmax = z.min(), z.max()
        for i, s in enumerate(segs):
            items.append((z[i] - (0.03 if s[4] == 3 else 0.0), 0, i))
    for i, b in enumerate(sc.blobs):
        items.append(((R @ b[0])[2], 1, i))
    zs = np.array([it[0] for it in items]); zmin, zmax = zs.min(), zs.max() + 1e-9
    items.sort(key=lambda it: it[0])
    for zz, typ, i in items:
        front = (zz - zmin) / (zmax - zmin)
        if typ == 0:
            p0, p1, rgb, wd, kind = segs[i]
            x0, y0, _ = proj(p0); x1, y1, _ = proj(p1)
            d = _nrm(R @ (p1 - p0))
            # needle as a thin cylinder lit from L: brightness from the component of L across it
            lam = math.sqrt(max(0.0, 1 - float(np.dot(d, L)) ** 2))
            sh = (0.74 + 0.26 * front) * (0.86 + 0.18 * lam)
            if kind == 1: sh = 0.75 + 0.3 * front
            c = np.clip(lin2srgb(srgb2lin(rgb) * sh), 0, 1)
            wp = (-wd * wpx * fat) if wd < 0 else max(1.0, wd * ppm * ss)
            dr.line([(x0, y0), (x1, y1)], fill=tuple(int(x * 255) for x in c) + (255,), width=max(1, int(round(wp))))
            if halo and kind == 0 and wd < 0:
                # spoke halo: a wider stroke that tapers to the needle tip (wide at the base, needle-thin at the tip)
                hk = 1.0 + halo * max(0.0, (-wd - 0.7) / 0.3)
                hdr.line([(x0, y0), (x1, y1)], fill=255, width=max(1, int(round(wp * hk))))
        else:
            c0, rgb, r = sc.blobs[i]
            x, y, _ = proj(c0); rr = max(1.0, r * ppm * ss)
            sh = 0.7 + 0.3 * front
            c = np.clip(lin2srgb(srgb2lin(rgb) * sh), 0, 1)
            dr.ellipse([x - rr, y - rr, x + rr, y + rr], fill=tuple(int(v * 255) for v in c) + (255,))
    a = np.asarray(img, float) / 255.0
    # premultiplied box downsample
    pm = a[..., :3] * a[..., 3:4]
    pm = pm.reshape(h, ss, w, ss, 3).mean((1, 3)); al = a[..., 3].reshape(h, ss, w, ss).mean((1, 3))
    rgb = pm / np.maximum(al, 1e-6)[..., None]
    out = np.dstack([rgb, al])
    if halo:
        # coverage-preserving spoke halo just UNDER the alpha cutoff: invisible at full resolution, but in the
        # box-filtered mips needles + halo average above the cutoff along each radiating needle group, so a
        # minified tuft stays a spiky starburst instead of thinning out or turning into a rounded leaf blob
        hc = np.asarray(himg, float).reshape(h, ss, w, ss).mean((1, 3)) / 255.0
        core = sstep(0.12, 0.45, blur_clamp(al, 3.0 * w / 256))             # dense tuft centres -> soft fuzz
        na = np.maximum(al, hlevel * np.maximum(sstep(0.25, 0.75, hc), core))
        pp = push_pull(out)
        add = np.clip((na - al) / hlevel, 0, 1)[..., None]
        fuzz = pp[..., :3] * hdark * np.array([0.82, 0.95, 1.0])            # shadowed blue-green interior
        out = np.dstack([rgb * (1 - add) + fuzz * add, na])
    return out


def push_pull(rgba, thr=0.02):
    """Fill RGB of transparent pixels from nearby opaque ones (no dark halos in mips / at the alpha cutoff)."""
    h, w = rgba.shape[:2]
    a = (rgba[..., 3] > thr).astype(float); c = rgba[..., :3] * a[..., None]
    levels = [(c, a)]
    while min(levels[-1][1].shape) > 2:
        c0, a0 = levels[-1]; hh, ww = a0.shape[0] // 2 * 2, a0.shape[1] // 2 * 2
        c1 = c0[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, 3).sum((1, 3)); a1 = a0[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2).sum((1, 3))
        levels.append((c1, a1))
    c_up, a_up = levels[-1]
    col = c_up / np.maximum(a_up, 1e-9)[..., None]
    for c0, a0 in reversed(levels[:-1]):
        hh, ww = a0.shape
        upc = np.repeat(np.repeat(col, 2, 0), 2, 1)
        upc = np.pad(upc, ((0, max(0, hh - upc.shape[0])), (0, max(0, ww - upc.shape[1])), (0, 0)), mode="edge")[:hh, :ww]
        own = c0 / np.maximum(a0, 1e-9)[..., None]
        col = np.where((a0 > 0)[..., None], own, upc)
    out = rgba.copy(); m = rgba[..., 3] <= thr
    out[..., :3][m] = col[m]
    return out


def halo_alpha(rgba, sigma=2.2, level=0.40, dark=0.55):
    """Coverage-preserving alpha for alpha-tested needles. Around the needles a soft halo is written with alpha just
    UNDER the material cutoff (invisible at full resolution, where only real needles pass the test). When the engine
    box-filters the mips, needle (1.0) and halo (~0.4) texels average above the cutoff inside a tuft, so a minified tuft
    stays a soft, fuzzy, dark-centred ball instead of thinning out (needles alone vanish) or collapsing to a hard blob.
    The halo texels carry the darkened surrounding needle colour (the shadowed tuft interior seen at distance)."""
    a = rgba[..., 3]
    cov = blur_clamp(a, sigma)
    halo = level * sstep(0.22, 0.5, cov)
    na = np.maximum(a, halo)
    pp = push_pull(rgba)
    add = np.clip(na - a, 0, 1)[..., None] / max(level, 1e-6)
    rgb = rgba[..., :3] * (1 - np.clip(add, 0, 1)) + pp[..., :3] * dark * np.clip(add, 0, 1)
    return np.dstack([rgb, na])


def core_fill(rgba, sigma, lo, hi, dark=0.72):
    """Close the gaps inside dense needle masses (tuft cores): alpha rises where the blurred coverage is high;
    the filled pixels take the (darkened) surrounding needle colour. Sparse outer needles stay separate."""
    a = rgba[..., 3]
    cov = blur_clamp(a, sigma)
    fill = sstep(lo, hi, cov)
    na = np.maximum(a, fill)
    pp = push_pull(rgba)
    add = np.clip(na - a, 0, 1)[..., None]
    rgb = rgba[..., :3] * (1 - add) + pp[..., :3] * dark * add
    return np.dstack([rgb, na])


# ------------------------------------------------------------------ polygon fit (card cut to the alpha shape)
def convex_hull2(P):
    P = sorted(set(map(tuple, np.round(np.asarray(P, float), 4))))
    if len(P) < 3: return np.array(P)
    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])

def _line_isect(p1, p2, p3, p4):
    d1 = p2 - p1; d2 = p4 - p3; den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12: return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + d1 * t

def enclosing_kgon(H, k):
    """Shrink a convex polygon (CCW) to k vertices by repeatedly removing the edge whose removal (extending its
    neighbours to meet) adds the least area. The result still contains the original polygon."""
    H = [np.asarray(p, float) for p in H]
    while len(H) > k:
        best = None
        n = len(H)
        for i in range(n):
            a, b, c, d = H[i - 1], H[i], H[(i + 1) % n], H[(i + 2) % n]   # remove edge b-c
            x = _line_isect(a, b, d, c)
            if x is None: continue
            # x must lie beyond b and c (outward): check it is on the far side of edge bc
            e = c - b; nrm_ = np.array([e[1], -e[0]])
            if np.dot(x - b, nrm_) < -1e-9: continue
            area = 0.5 * abs((b[0] - x[0]) * (c[1] - x[1]) - (b[1] - x[1]) * (c[0] - x[0]))
            if best is None or area < best[0]: best = (area, i, x)
        if best is None: break
        _, i, x = best
        j = (i + 1) % n
        H[i] = x; del H[j]
    return np.array(H)

def alpha_polygon(alpha, k=8, thr=0.25, pad=1.5):
    """Card outline: k-gon (pixel coords) enclosing every pixel with alpha > thr."""
    ys, xs = np.nonzero(alpha > thr)
    if len(xs) < 3:
        h, w = alpha.shape; return np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
    pts = np.concatenate([np.c_[xs - 0.5 - pad, ys - 0.5 - pad], np.c_[xs + 0.5 + pad, ys - 0.5 - pad],
                          np.c_[xs + 0.5 + pad, ys + 0.5 + pad], np.c_[xs - 0.5 - pad, ys + 0.5 + pad]])
    Hh = convex_hull2(pts)
    # convex_hull2 returns CCW in a y-up frame; our pixel frame is y-down, the edge test only needs consistency
    area = 0.5 * np.sum(Hh[:, 0] * np.roll(Hh[:, 1], -1) - np.roll(Hh[:, 0], -1) * Hh[:, 1])
    if area < 0: Hh = Hh[::-1]
    P = enclosing_kgon(Hh, k)
    h, w = alpha.shape
    P[:, 0] = np.clip(P[:, 0], 0, w); P[:, 1] = np.clip(P[:, 1], 0, h)
    return P


# ------------------------------------------------------------------ needle atlases (1024 x 1024 RGBA PNG)
def _R3(m): return np.asarray(m, float)[:3, :3]

# name: (rect x, y, w, h px, sprite width in metres, anchor (fraction of w, fraction of h), polygon vertex count)
LOB_SPRITES = {
    "tuftA": ((0, 0, 256, 256), 0.46, (0.50, 0.95), 6),
    "tuftB": ((256, 0, 256, 256), 0.46, (0.50, 0.95), 6),
    "tuft34": ((512, 0, 256, 256), 0.50, (0.50, 0.72), 6),
    "tuftEnd": ((768, 0, 256, 256), 0.50, (0.50, 0.50), 6),
    "brA": ((0, 256, 384, 512), 1.18, (0.50, 0.975), 6),
    "brB": ((384, 256, 384, 512), 1.18, (0.50, 0.975), 6),
    "tuftC": ((768, 256, 256, 256), 0.46, (0.50, 0.95), 6),
    "cones": ((768, 512, 256, 256), 0.50, (0.50, 0.93), 6),
    "clA": ((0, 768, 256, 256), 1.80, (0.50, 0.92), 6),
    "clB": ((256, 768, 256, 256), 1.80, (0.50, 0.92), 6),
    "clC": ((512, 768, 256, 256), 1.80, (0.50, 0.92), 6),
    "cap": ((768, 768, 256, 256), 1.0, (0.5, 0.5), 8),
}
LONG_SPRITES = {
    "foxA": ((0, 0, 384, 384), 1.12, (0.50, 0.70), 8),
    "foxB": ((384, 0, 384, 384), 1.12, (0.50, 0.70), 8),
    "foxEnd": ((768, 0, 256, 256), 1.00, (0.50, 0.50), 8),
    "lbA": ((0, 384, 512, 384), 1.70, (0.50, 0.97), 8),
    "lbB": ((512, 384, 512, 384), 1.70, (0.50, 0.97), 8),
    "foxC": ((768, 256, 256, 128), 1.00, (0.50, 0.90), 8),
    "clA": ((0, 768, 256, 256), 2.40, (0.50, 0.80), 8),
    "clB": ((256, 768, 256, 256), 2.40, (0.50, 0.80), 8),
    "grass": ((512, 768, 256, 256), 1.20, (0.50, 0.985), 8),
    "fount": ((768, 768, 128, 256), 0.60, (0.12, 0.985), 6),
    "cap": ((896, 768, 128, 128), 1.0, (0.5, 0.5), 8),
    "bud": ((896, 896, 128, 128), 1.10, (0.5, 0.5), 8),
}

def _tuft_scene(seed, sp, nf=None, cone=False, scale=1.0):
    r = _rng(seed); sc = NScene()
    add_tuft(sc, np.zeros(3), np.array([0, 1.0, 0]), r, sp, scale=scale, nf=nf)
    # a couple of older fascicles further down the twig
    for k in range(int(10 * scale)):
        p0 = np.array([0, -0.01 - 0.03 * r.random(), 0]); ph = r.random() * 6.283
        d = _nrm(np.array([math.cos(ph), 0.8 + 0.4 * r.random(), math.sin(ph)]))
        L = r.uniform(*sp["nlen"]) * 0.8 * scale
        sc.line([p0, p0 + d * L * 0.5, p0 + d * L + np.array([0, -0.02, 0])], [sp["cols"][3] * 0.9, sp["cols"][2]], [-1, -0.8])
    if cone: add_cone(sc, np.array([0.01, -0.03, 0.02]), np.array([0.5, -0.9, 0.3]), r, 0.10)
    return sc

def _branchlet_scene(seed, sp, n_tufts=5, cones=0, length=0.55, droop=False):
    """A twig system: main twig with side twigs, each ending in a tuft (multi-tuft branchlet)."""
    r = _rng(seed); sc = NScene()
    ends = []
    main = [np.zeros(3)]; d = _nrm(np.array([r.normal(0, 0.1), 1.0, r.normal(0, 0.1)])); p = np.zeros(3)
    for k in range(5):
        d = _nrm(d + r.normal(0, 0.08, 3)); p = p + d * length / 5; main.append(p.copy())
    sc.line(main, [sp["twig"] * (0.85 + 0.05 * k) for k in range(5)], [0.016, 0.014, 0.012, 0.011, 0.010], kind=1)
    ends.append((main[-1], d, 1.0))
    for j in range(n_tufts - 1):
        t = 0.3 + 0.6 * (j + 0.5) / (n_tufts - 1)
        i = int(t * 5); p0 = main[i] + (main[min(i + 1, 5)] - main[i]) * (t * 5 - i)
        ph = j * 2.4 + r.random() * 0.6
        side = _nrm(np.array([math.cos(ph), 0.0, math.sin(ph)]))
        dd = _nrm(side * (0.9 + 0.2 * r.random()) + np.array([0, 0.9 + 0.5 * r.random(), 0]))
        Ls = length * (0.32 + 0.25 * (1 - t)) * (0.8 + 0.4 * r.random())
        pts = [p0, p0 + dd * Ls * 0.5, p0 + _nrm(dd + np.array([0, 0.3, 0])) * Ls]
        sc.line(pts, [sp["twig"] * 0.9], [0.010, 0.008], kind=1)
        ends.append((pts[-1], _nrm(pts[-1] - pts[-2] + np.array([0, 0.01, 0])), 0.85 + 0.2 * r.random()))
    for (p, a, s) in ends:
        add_tuft(sc, p - a * 0.02, a, r, sp, scale=s, nf=int(sp["nf"] * (0.8 + 0.3 * r.random())))
    for c in range(cones):
        t = 0.35 + 0.3 * r.random(); i = int(t * 5)
        p0 = main[i]; ph = r.random() * 6.283
        add_cone(sc, p0 + np.array([math.cos(ph), 0, math.sin(ph)]) * 0.015, np.array([math.cos(ph) * 0.6, -0.8, math.sin(ph) * 0.6]), r, 0.10 + 0.02 * r.random())
    return sc

def _branch_end_scene(seed, sp, n_side=4, length=0.62, tscale=1.0, mid=False):
    """Dense branch end: a main shoot with alternate side shoots, every shoot ending in 2-3 upturned tufts
    (12-16 tufts in all), the way loblolly carries its foliage in tufted clusters at the branch ends."""
    r = _rng(seed); sc = NScene()
    main = [np.zeros(3)]; d = _nrm(np.array([r.normal(0, 0.08), 1.0, r.normal(0, 0.08)])); p = np.zeros(3)
    for k in range(6):
        d = _nrm(d + r.normal(0, 0.06, 3)); p = p + d * length / 6; main.append(p.copy())
    sc.line(main, [sp["twig"] * 0.8] * 6, [0.030, 0.027, 0.024, 0.021, 0.018, 0.016], kind=1)
    tips = [(main[-1], _nrm(d + np.array([0, 0.3, 0])), 1.05)]
    for (dx, dy) in ((0.6, 0.35), (-0.6, 0.35)):
        tips.append((main[-1] + np.array([dx * 0.05, -0.04, r.normal(0, 0.04)]), _nrm(np.array([dx, 1.0, r.normal(0, 0.4)])), 0.9))
    for j in range(n_side):
        t = 0.28 + 0.55 * j / max(1, n_side - 1)
        i = int(t * 6); p0 = main[i] + (main[min(i + 1, 6)] - main[i]) * (t * 6 - i)
        ph = j * 2.6 + r.random() * 0.7
        side = _nrm(np.array([math.cos(ph), 0.0, math.sin(ph) * 0.6]))
        dd = _nrm(side + np.array([0, 0.55 + 0.3 * r.random(), 0]))
        Ls = length * (0.55 + 0.3 * (1 - t)) * (0.85 + 0.3 * r.random())
        pts = [p0, p0 + dd * Ls * 0.5, p0 + _nrm(dd + np.array([0, 0.5, 0])) * Ls]
        sc.line(pts, [sp["twig"] * 0.85], [0.017, 0.013], kind=1)
        tips.append((pts[-1], _nrm(pts[-1] - pts[-2] + np.array([0, 0.05, 0])), 0.95 + 0.15 * r.random()))
        if not mid: continue
        midp = pts[1] + dd * 0.02
        sd = _nrm(np.cross(dd, np.array([0, 0, 1.0])) * (1 if j % 2 else -1) + np.array([0, 0.9, 0]))
        tips.append((midp, sd, 0.8 + 0.15 * r.random()))
    order = sorted(range(len(tips)), key=lambda k: tips[k][0][2])
    for k in order:
        pp, a, sz = tips[k]
        add_tuft(sc, pp - a * 0.015, a, r, sp, scale=sz * tscale, nf=int(sp["nf"] * (0.75 + 0.25 * r.random())), bud=k == 0)
    return sc

def _clump_scene(seed, sp, n_tufts=14, radius=0.6, height=0.55, fox=False):
    """LOD1 / LOD2 clump sprite: a rounded, fuzzy ball of the same tufts the LOD0 clump is made of -- tufts spread
    over the whole sphere (domed top, tufts on the flanks and underside pointing out and down), joined to the
    supporting shoot by short twigs. 'height' = height of the ball centre above the base."""
    r = _rng(seed); sc = NScene()
    base = np.zeros(3); ctr = np.array([0, height, 0])
    sc.line([base, ctr * 0.6 + np.array([0.02, 0, 0]), ctr], [sp["twig"] * 0.8], [0.04, 0.03], kind=1)
    golden = math.pi * (3 - math.sqrt(5))
    # lumpy, not a ball: a main lobe plus 2-3 smaller lobes on upturned side shoots
    lobes = [(ctr, radius)]
    for j in range(int(r.integers(2, 4))):
        ph = j * 2.3 + r.random()
        off = np.array([math.cos(ph) * radius * 0.6, radius * (r.uniform(-0.2, 0.4)), math.sin(ph) * radius * 0.5])
        lobes.append((ctr + off, radius * r.uniform(0.5, 0.7)))
        sc.line([ctr, ctr + off], [sp["twig"] * 0.8], 0.02, kind=1)
    for i in range(n_tufts):
        lc, lr = lobes[0] if i % 2 == 0 else lobes[1 + (i // 2) % (len(lobes) - 1)]
        zz = 1 - 2 * ((i * 0.618) % 1.0)
        rr = math.sqrt(max(0, 1 - zz ** 2)); ph = i * golden + r.random() * 0.6
        dirn = _nrm(np.array([rr * math.cos(ph), zz * 0.85 + 0.12, rr * math.sin(ph)]))
        p = lc + dirn * lr * (0.45 + 0.3 * r.random())
        sc.line([lc + (p - lc) * 0.15, p], [sp["twig"] * 0.8], 0.012, kind=1)
        ax = _nrm(dirn + np.array([0, 0.35, 0]))                 # tufts turn up a little, the bottom ones splay out
        add_tuft(sc, p, ax, r, sp, scale=0.95 + 0.25 * r.random(), nf=int(sp["nf"] * 0.8), bud=False)
    return sc

def _fox_scene(seed, sp, scale=1.0, cand=True):
    r = _rng(seed); sc = NScene()
    add_tuft(sc, np.zeros(3), np.array([0, 1.0, 0]), r, sp, scale=scale)
    return sc

def _grass_scene(seed, sp, n=150, height=0.85):
    """Longleaf grass stage: a fountain of 20-40 cm needles from a ground-level bud, no stem."""
    r = _rng(seed); sc = NScene()
    for i in range(n):
        ph = r.random() * 6.283; el = r.uniform(0.25, 1.45)        # elevation from horizontal
        d = _nrm(np.array([math.cos(ph) * math.cos(el), math.sin(el), math.sin(ph) * math.cos(el)]))
        L = r.uniform(0.35, 0.55) * height / 0.85 * (0.8 + 0.4 * math.sin(el))
        pts = [np.array([0, 0.03, 0])]; p = pts[0].copy(); dd = d.copy()
        for k in range(7):
            dd = _nrm(dd + np.array([0, -1, 0]) * 0.16 * (k + 1) / 7 * (1.4 - math.sin(el)))
            p = p + dd * L / 7; pts.append(p.copy())
        c = sp["cols"][r.integers(len(sp["cols"]))] * (0.9 + 0.2 * r.random())
        dead = r.random() < 0.08
        if dead: c = C8(150, 126, 84) * (0.8 + 0.3 * r.random())
        sc.line(pts, [c * (0.75 + 0.35 * k / 6) for k in range(7)], [-1.1] * 4 + [-1.0, -0.9, -0.7])
    for k in range(4): sc.blob(np.array([0, 0.05 + 0.025 * k, 0]), sp["bud"] * 0.95, 0.03 - 0.005 * k)
    return sc

def _fount_scene(seed, sp, n=40):
    """Half fountain: needles from a ground point arching out to +x and drooping (grass stage card)."""
    r = _rng(seed); sc = NScene()
    for i in range(n):
        el = r.uniform(0.35, 1.45); ph = r.normal(0, 0.25)
        d = _nrm(np.array([math.cos(el) * math.cos(ph), math.sin(el), math.cos(el) * math.sin(ph)]))
        L = r.uniform(0.30, 0.48) * (0.75 + 0.35 * math.sin(el))
        pts = [np.array([0, 0.0, 0])]; p = pts[0].copy(); dd = d.copy()
        for k in range(7):
            dd = _nrm(dd + np.array([0.25, -1, 0]) * 0.17 * (k + 1) / 7 * (1.4 - math.sin(el)))
            p = p + dd * L / 7; pts.append(p.copy())
        c = sp["cols"][r.integers(len(sp["cols"]))] * (0.9 + 0.2 * r.random())
        if r.random() < 0.07: c = C8(150, 126, 84)
        sc.line(pts, [c * (0.75 + 0.35 * k / 6) for k in range(7)], [-1.1] * 4 + [-1.0, -0.9, -0.7])
    return sc


def paint_cap(size, bark=C8(96, 56, 40), fresh=C8(226, 204, 156), heart=C8(206, 160, 104), seed=5, weathered=False):
    """Break-cap end grain: pale fresh wood with growth rings and radial checks, darker heart, bark ring at the rim.
    Splintered: jagged fibre ridges toward the rim. Alpha = disc."""
    h = w = size; y, x = np.mgrid[0:h, 0:w].astype(float)
    cx = cy = (size - 1) / 2; dx = (x - cx) / (size / 2); dy = (y - cy) / (size / 2)
    r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    rr = r * (1 + 0.025 * np.sin(th * 5 + 1) + 0.015 * np.sin(th * 11))
    ring = 0.5 + 0.5 * np.cos(rr * 2 * math.pi * 22 + 0.6 * np.sin(th * 3))
    late = ring ** 6
    wood = fresh * (1 - sstep(0.0, 0.55, 0.55 - rr)[..., None] * 0.35) + heart * sstep(0.0, 0.55, 0.55 - rr)[..., None] * 0.35
    wood = wood * (1 - 0.16 * late[..., None])
    rng = _rng(seed)
    checks = np.zeros_like(r)
    for k in range(7):
        a = rng.random() * 2 * math.pi; ln = 0.3 + 0.5 * rng.random()
        da = np.abs(np.angle(np.exp(1j * (th - a))))
        checks = np.maximum(checks, (1 - sstep(0.0, 0.02 + 0.02 * r, da * r)) * sstep(0.9 - ln, 0.95 - ln, rr) * (rr < 0.88))
    wood = wood * (1 - 0.6 * checks[..., None])
    fib = np.cos(th * 90 + 3 * np.sin(th * 7)) * 0.5 + 0.5
    splinter = sstep(0.45, 0.85, rr)
    wood = wood * (1 - 0.18 * (fib * splinter)[..., None])
    if weathered:
        g = np.dot(wood, [0.3, 0.59, 0.11])[..., None]
        wood = wood * 0.3 + g * np.array([0.82, 0.80, 0.76]) * 0.7
    bk = bark * (0.75 + 0.35 * (0.5 + 0.5 * np.cos(th * 37 + 4 * np.sin(th * 5))))[..., None]
    cam = sstep(0.86, 0.89, rr)[..., None]
    col = wood * (1 - cam) + bk * cam
    col = col * (1 - 0.25 * sstep(0.84, 0.87, rr) * (1 - sstep(0.88, 0.9, rr)))[..., None]   # cambium line
    alpha = 1 - sstep(0.97, 0.995, r)
    return np.dstack([col, alpha])


HALO = {k: 3.5 for k in ("clA", "clB", "clC", "tuftA", "tuftB", "tuft34", "tuftEnd", "tuftC", "cones", "brA", "brB", "foxA", "foxB", "foxEnd", "foxC", "lbA", "lbB")}

def paint_needle_atlas(species):
    """1024 x 1024 RGBA foliage atlas for 'lob' (loblolly) or 'long' (longleaf). Returns float RGBA (sRGB)."""
    A = np.zeros((1024, 1024, 4))
    def put(name, rgba):
        (x, y, w, h), *_ = SPR[name]; A[y:y + h, x:x + w] = rgba
    if species == "lob":
        SPR = LOB_SPRITES; sp = SPEC_LOB
        def side(seed, tilt, spin): return _R3(Rx(D(tilt)) @ Ry(D(spin)))
        jobs = [("tuftA", _tuft_scene(11, sp), side(11, 8, 20), 1.0),
                ("tuftB", _tuft_scene(12, sp, nf=60), side(12, -6, 110), 1.0),
                ("tuft34", _tuft_scene(13, sp), side(13, 48, 60), 1.0),
                ("tuftEnd", _tuft_scene(14, sp, nf=64), side(14, 84, 10), 1.0),
                ("brA", _branch_end_scene(21, sp, 4, 0.62, mid=True), side(21, 10, 0), 1.0),
                ("brB", _branch_end_scene(22, sp, 5, 0.66, mid=True), side(22, 18, 0), 1.0),
                ("tuftC", _tuft_scene(15, sp, nf=46), side(15, 25, 200), 1.0),
                ("cones", _tuft_scene(16, sp, nf=36, cone=True), side(16, 10, 80), 1.0),
                ("clA", _clump_scene(31, sp, 34, 0.50, 0.74), side(31, 8, 0), 0.95),
                ("clB", _clump_scene(32, sp, 32, 0.52, 0.72), side(32, 14, 90), 0.95),
                ("clC", _clump_scene(33, sp, 28, 0.48, 0.70), side(33, 4, 45), 0.9)]
        fills = {"tuftA": None, "tuftB": None, "tuft34": None, "tuftEnd": None,
                 "brA": None, "brB": None, "tuftC": None, "cones": None,
                 "clA": None, "clB": None, "clC": None}
        cap = paint_cap(256, bark=C8(98, 56, 40))
    else:
        SPR = LONG_SPRITES; sp = SPEC_LONG
        def side(seed, tilt, spin): return _R3(Rx(D(tilt)) @ Ry(D(spin)))
        jobs = [("foxA", _fox_scene(41, sp), side(41, 10, 15), 1.0),
                ("foxB", _fox_scene(42, sp, 1.05), side(42, -8, 120), 1.0),
                ("foxEnd", _fox_scene(43, sp, 0.95), side(43, 80, 0), 1.0),
                ("lbA", _branchlet_scene(51, sp, 3, 0, 0.55), side(51, 10, 40), 1.0),
                ("lbB", _branchlet_scene(52, sp, 4, 0, 0.6), side(52, 20, 160), 1.0),
                ("foxC", _fox_scene(44, sp, 0.8), side(44, 30, 60), 1.0),
                ("clA", _clump_scene(61, dict(sp, nf=80), 12, 0.75, 0.5), side(61, 12, 0), 1.25),
                ("clB", _clump_scene(62, dict(sp, nf=80), 11, 0.8, 0.45), side(62, 25, 90), 1.25),
                ("grass", _grass_scene(71, sp), side(71, 12, 0), 1.25),
                ("fount", _fount_scene(72, sp), side(72, 0, 0), 1.1),
                ("bud", _grass_scene(73, sp, 170), side(73, 88, 0), 1.25)]
        fills = {"foxA": None, "foxB": None, "foxEnd": None, "lbA": None,
                 "lbB": None, "foxC": None, "clA": (1.4, 0.4, 0.68), "clB": (1.4, 0.4, 0.68),
                 "grass": (1.5, 0.45, 0.75), "fount": (1.5, 0.6, 0.85), "bud": (1.5, 0.45, 0.75)}
        cap = paint_cap(128, bark=C8(150, 84, 48), seed=7)
    for name, sc, R, fat in jobs:
        (x, y, w, h), wm, anc, k = SPR[name]
        ppm = w / wm
        rgba = paint_scene(sc, R, (w, h), ppm, (anc[0] * w, anc[1] * h), wpx=sp["wpx"], fat=fat, halo=HALO.get(name, 0.0))
        if fills.get(name):
            s_, lo, hi = fills[name]
            rgba = core_fill(rgba, s_, lo, hi)
        if name in ("clA", "clB", "clC") and species == "lob":
            # domed, sunlit top and a darker, bluer underside (the clump's own shade)
            yy = np.linspace(0, 1, h)[:, None]
            g = 0.60 + 0.48 * sstep(0.75, 0.15, yy)
            rgba[..., :3] = rgba[..., :3] * g[..., None] * np.array([1.0, 1.0, 1.0]) + (1 - g[..., None]) * np.array([0.0, 0.02, 0.05])
        put(name, rgba)
    put("cap", cap)
    A = push_pull(A)
    return A, SPR


# =================================================================== geometry accumulation
class Acc:
    """Vertex/index accumulator for one (node, material). tag per vertex: 0 trunk, 1 branch, 2 dead wood, 3 foliage,
    4 cap / end grain, 5 hole (dark), 6 moss."""
    def __init__(self):
        self.P, self.N, self.UV, self.W, self.I, self.TAG, self.AUX = [], [], [], [], [], [], []
        self.n = 0
    def add(self, P, N, UV, I, W, tag, aux=None):
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P): return
        self.P.append(P); self.N.append(_nrm(np.asarray(N, float).reshape(-1, 3))); self.UV.append(np.asarray(UV, float).reshape(-1, 2))
        self.W.append(np.asarray(W, float).reshape(-1, 4)); self.I.append(np.asarray(I, np.int64).reshape(-1, 3) + self.n)
        self.TAG.append(np.full(len(P), tag, int))
        self.AUX.append(np.zeros((len(P), 3)) if aux is None else np.asarray(aux, float).reshape(-1, 3))
        self.n += len(P)
    def arrays(self):
        if not self.n: return None
        return (np.vstack(self.P), np.vstack(self.N), np.vstack(self.UV), np.vstack(self.W), np.vstack(self.I),
                np.concatenate(self.TAG), np.vstack(self.AUX))


def ring_frames(path):
    path = np.asarray(path, float); n = len(path)
    t = np.zeros_like(path)
    t[1:-1] = path[2:] - path[:-2]; t[0] = path[1] - path[0]; t[-1] = path[-1] - path[-2]
    t = _nrm(t)
    U = np.zeros_like(path); V = np.zeros_like(path)
    u0, _ = _perp(t[0]); U[0] = u0
    for i in range(n):
        u = U[i - 1] if i else u0
        u = _nrm(u - t[i] * np.dot(u, t[i])); U[i] = u; V[i] = np.cross(t[i], u)
    return t, U, V


def tube(path, radii, sides, uwrap=1.0, v0=0.0, u0=0.0, rmul=None, tip=False, base_cap=False, shear=0.0):
    """Bark tube along path. radii per ring; rmul(i, theta array) -> radius multiplier array (flare, lobes, bumps).
    Returns P, N, UV, I, ring index per vertex, s (arc length per ring)."""
    path = np.asarray(path, float); radii = np.asarray(radii, float); n = len(path)
    t, U, V = ring_frames(path)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    th = np.linspace(0, 2 * math.pi, sides + 1)
    P, N, UV, RI = [], [], [], []
    dr = np.gradient(radii, s) if n > 1 else np.zeros(n)
    for i in range(n):
        m = rmul(i, th) if rmul is not None else np.ones_like(th)
        m[-1] = m[0]
        d = np.cos(th)[:, None] * U[i] + np.sin(th)[:, None] * V[i]
        r = radii[i] * m
        P.append(path[i] + d * r[:, None])
        N.append(_nrm(d - t[i] * dr[i] * 0.8))
        UV.append(np.c_[u0 + th / (2 * math.pi) * uwrap + shear * (v0 + s[i] / BARK_M), np.full(sides + 1, v0 + s[i] / BARK_M)])
        RI.append(np.full(sides + 1, i))
    P = np.vstack(P); N = np.vstack(N); UV = np.vstack(UV); RI = np.concatenate(RI)
    I = []
    w = sides + 1
    for i in range(n - 1):
        for j in range(sides):
            a = i * w + j; b = a + 1; c = a + w + 1; d_ = a + w
            I += [(a, b, c), (a, c, d_)]
    I = np.array(I, np.int64).reshape(-1, 3)
    if tip:
        k = len(P); P = np.vstack([P, path[-1] + t[-1] * radii[-1] * 1.5]); N = np.vstack([N, t[-1]])
        UV = np.vstack([UV, [u0 + 0.5 * uwrap, v0 + (s[-1] + radii[-1]) / BARK_M]]); RI = np.concatenate([RI, [n - 1]])
        base = (n - 1) * w
        I = np.vstack([I, [(base + j, base + j + 1, k) for j in range(sides)]])
    if base_cap:
        k = len(P); P = np.vstack([P, path[0] - t[0] * 0.02]); N = np.vstack([N, -t[0]])
        UV = np.vstack([UV, [u0 + 0.5 * uwrap, v0]]); RI = np.concatenate([RI, [0]])
        I = np.vstack([I, [(j + 1, j, k) for j in range(sides)]])
    return P, N, UV, I, RI, s


def wind_rows(n, R, G, B, A):
    W = np.zeros((n, 4)); W[:, 0] = R; W[:, 1] = G; W[:, 2] = B; W[:, 3] = A; return np.clip(W, 0, 1)


# ------------------------------------------------------------------ sprite tables (rect, metres, anchor, polygon from the atlas alpha)
_SPRITE_CACHE = {}
def sprites(species):
    key = (species, TEX_DIR[0])
    if key in _SPRITE_CACHE: return _SPRITE_CACHE[key]
    SPR = LOB_SPRITES if species == "lob" else LONG_SPRITES
    fn = os.path.join(TEX_DIR[0], "T_PineLob_Needles_BC.png" if species == "lob" else "T_PineLong_Needles_BC.png")
    alpha = None
    if os.path.exists(fn):
        alpha = np.asarray(Image.open(fn).convert("RGBA"), float)[..., 3] / 255.0
    out = {}
    for name, ((x, y, w, h), wm, anc, k) in SPR.items():
        if alpha is not None and name != "cap": poly = alpha_polygon(alpha[y:y + h, x:x + w], k)
        elif name == "cap":
            poly = np.array([(w / 2 + 0.47 * w * math.cos(a), h / 2 + 0.47 * h * math.sin(a)) for a in np.linspace(0, 2 * math.pi, k, endpoint=False)])
        else: poly = np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
        out[name] = dict(rect=(x, y, w, h), ppm=w / wm, anchor=(anc[0] * w, anc[1] * h), poly=poly)
    _SPRITE_CACHE[key] = out
    return out


class Card:
    __slots__ = ("spr", "pos", "up", "nrm", "scale", "R", "G", "clump", "lvl")
    def __init__(self, spr, pos, up, nrm, scale, R, G, clump=None):
        self.spr, self.pos, self.up, self.nrm, self.scale, self.R, self.G, self.clump = spr, np.asarray(pos, float), _nrm(up), _nrm(nrm), scale, R, G, clump

def card_geom(c, SP, atlas=1024):
    """Polygon card cut to the sprite's alpha k-gon. Returns P, card normal, UV, I (fan), B flutter, local radius."""
    sp = SP[c.spr]; x0, y0, w, h = sp["rect"]; ax, ay = sp["anchor"]; ppm = sp["ppm"] / c.scale
    up = c.up; right = _nrm(np.cross(up, c.nrm))
    if np.linalg.norm(np.cross(up, c.nrm)) < 1e-6: right, _ = _perp(up)
    nrm = np.cross(right, up)
    poly = sp["poly"]
    X = (poly[:, 0] - ax) / ppm; Y = (ay - poly[:, 1]) / ppm
    P = c.pos + X[:, None] * right + Y[:, None] * up
    UV = np.c_[(x0 + poly[:, 0]) / atlas, (y0 + poly[:, 1]) / atlas]
    k = len(poly)
    area = 0.5 * np.sum(X * np.roll(Y, -1) - np.roll(X, -1) * Y)
    I = np.array([(0, i, i + 1) for i in range(1, k - 1)]) if area > 0 else np.array([(0, i + 1, i) for i in range(1, k - 1)])
    dist = np.hypot(X, Y); B = np.clip(dist / (dist.max() + 1e-9), 0, 1) ** 0.8
    return P, nrm, UV, I, B


# =================================================================== the tree model (skeleton + clumps), species parameters
class Branch:
    def __init__(self, path, radii, level, R, G, parent=None, dead=False, broken=False):
        self.path = np.asarray(path, float); self.radii = np.asarray(radii, float); self.level = level
        self.R = np.asarray(R, float); self.G = G; self.parent = parent; self.dead = dead; self.broken = broken
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1); self.s = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(self.s[-1])
    def at(self, t):
        """Point, tangent, radius, R at fraction t of the length."""
        sl = t * self.length; i = int(np.clip(np.searchsorted(self.s, sl) - 1, 0, len(self.s) - 2))
        f = (sl - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        p = self.path[i] * (1 - f) + self.path[i + 1] * f
        tg = _nrm(self.path[i + 1] - self.path[i])
        return p, tg, self.radii[i] * (1 - f) + self.radii[i + 1] * f, self.R[i] * (1 - f) + self.R[i + 1] * f


def grow_path(p0, d0, L, n, rng, up_bend=0.0, droop=0.0, wander=0.05, twist=0.0, tip_up=0.0):
    """Branch polyline: start p0, direction d0, length L, n segments. up_bend: phototropic curl toward +Y,
    droop: gravity sag (middle), tip_up: upturn of the outer third (pines), wander: random kinks."""
    pts = [np.asarray(p0, float)]; d = _nrm(d0); p = pts[0].copy()
    for k in range(n):
        t = (k + 0.5) / n
        d = _nrm(d + np.array([0, 1.0, 0]) * (up_bend / n + tip_up * sstep(0.55, 1.0, t) / n * 3)
                 + np.array([0, -1.0, 0]) * droop * math.sin(math.pi * t) / n * 2 + rng.normal(0, wander, 3))
        if twist: d = _axis_rot(np.array([0, 1.0, 0]), twist * rng.normal()) @ d
        p = p + d * L / n; pts.append(p.copy())
    return np.array(pts)


class TreeModel:
    """Skeleton (stems, branches), foliage clumps and derived fields of one variant."""
    pass


def _trunk_axis(H, y_bot, lean_deg, lean_az, sin_amp, rng, sweep=0.0, n=None):
    n = n or max(12, int((H - y_bot) / 0.25))
    ys = np.linspace(y_bot, H, n + 1)
    ph = rng.random(4) * 6.283
    la = math.tan(D(lean_deg)); ld = np.array([math.cos(lean_az), 0, math.sin(lean_az)])
    yy = np.maximum(ys, 0)
    off = (np.outer(la * yy + sweep * (yy / H) ** 2 * H * 0.02, ld)
           + np.outer(sin_amp * (np.sin(yy / H * 5.1 + ph[0]) - math.sin(ph[0])) * (0.3 + yy / H), [1, 0, 0])
           + np.outer(sin_amp * (np.sin(yy / H * 4.3 + ph[1]) - math.sin(ph[1])) * (0.3 + yy / H), [0, 0, 1]))
    return np.c_[off[:, 0], ys, off[:, 2]]


def _trunk_sampler(axis_pts):
    """Interpolate the trunk axis (monotonic in y) at heights ys."""
    def f(ys):
        ys = np.atleast_1d(np.asarray(ys, float))
        return np.c_[np.interp(ys, axis_pts[:, 1], axis_pts[:, 0]), ys, np.interp(ys, axis_pts[:, 1], axis_pts[:, 2])]
    return f


def make_model(kind, seed, **kw):
    """kind: 'lob' (mature loblolly), 'young', 'long' (mature longleaf), 'snag'."""
    rng = _rng(seed)
    M = TreeModel(); M.kind = kind; M.seed = seed
    sp_species = "long" if kind == "long" else "lob"
    M.species = sp_species
    H = kw["H"]; dbh = kw["dbh"]; M.H = H
    lean = kw.get("lean", 0.0); lean_az = kw.get("lean_az", rng.random() * 6.283)
    M.cut = kw.get("cut", 0.55)
    y_bot = -0.25 if kind != "young" else -0.18
    M.y_bot = y_bot
    axis = _trunk_axis(kw.get("H_trunk", H), y_bot, lean, lean_az, kw.get("sin_amp", 0.05), rng, kw.get("sweep", 0.0))
    M.axis = axis; M.axis_at = _trunk_sampler(axis)
    rD = dbh / 2; pexp = kw.get("taper", 0.62); Ht = kw.get("H_trunk", H)
    nl = int(rng.integers(4, 7)); lph = rng.random() * 6.283; lobe = kw.get("lobe", 0.22); flare = kw.get("flare", 0.5)
    def r_of(y):
        y = np.asarray(y, float)
        base = rD * np.clip((Ht - y) / (Ht - 1.3), 0, None) ** pexp
        base = np.maximum(base, kw.get("r_top", 0.012))
        return base * (1 + flare * np.exp(-(y - y_bot) / kw.get("flare_len", 0.45)))
    M.r_of = r_of
    bump_ph = rng.random(3) * 6.283
    def rmul_trunk(y, th):
        lb = lobe * math.exp(-max(y - y_bot, 0) / 0.38)
        m = 1 + lb * np.maximum(0, np.cos(nl * (th - lph) + 0.6 * np.sin(th * 2 + lph))) ** 3
        bump = kw.get("bump", 0.022)
        m *= 1 + bump * np.sin(th * 7 + y * 2.1 + bump_ph[0]) + bump * 0.7 * np.sin(th * 12 + y * 4.7 + bump_ph[1])
        return m
    M.rmul_trunk = rmul_trunk
    M.R_of = lambda y: np.clip((np.maximum(np.asarray(y, float), 0) / H) ** 2, 0, 1)
    M.crown_base = kw.get("crown_base", H * 0.7)
    M.stems = []       # extra level-0 stems (fork leaders)
    M.branches = []    # Branch list (level 1, 2; dead flag)
    M.clumps = []      # dict(pos, axis, size, R, G, kind)
    M.roots = []
    M.holes = []
    y_top_trunk = Ht
    # ---------------------------------------------------------------- fork (two leaders)
    if kw.get("fork"):
        yf = kw["fork"]; y_top_trunk = yf
        pf = M.axis_at(yf)[0]; rf = float(r_of(yf))
        az = rng.random() * 6.283
        for k, (ang, Lr) in enumerate(((19, 1.0), (-23, 0.82))):
            d0 = _nrm(np.array([math.sin(D(ang)) * math.cos(az), math.cos(D(ang)), math.sin(D(ang)) * math.sin(az)]))
            L = (H - yf) * Lr / math.cos(D(ang))
            path = grow_path(pf - np.array([0, 0.5, 0]), d0, L + 0.5, 10, rng, up_bend=0.35, wander=0.015)
            s = np.linspace(0, 1, len(path))
            radii = np.maximum(rf * 0.78 * (1 - s) ** 0.75, 0.01)
            M.stems.append(Branch(path, radii, 0, M.R_of(path[:, 1]), 0.0))
        M.trunk_top = yf + 0.15
    else:
        M.trunk_top = Ht if kind != "snag" else H
    def stem_point(y):
        """Attachment on the trunk or (above the fork) on a leader: position, tangent, radius, R."""
        if kw.get("fork") and y > kw["fork"] - 0.2 and M.stems:
            st = M.stems[int(rng.integers(len(M.stems)))]
            t = np.clip((y - st.path[0, 1]) / (st.path[-1, 1] - st.path[0, 1]), 0.05, 0.97)
            return st.at(t)
        p = M.axis_at(y)[0]; p2 = M.axis_at(y + 0.2)[0]
        return p, _nrm(p2 - p), float(r_of(y)), float(M.R_of(y))
    # ---------------------------------------------------------------- crown
    golden = math.pi * (3 - math.sqrt(5))
    if kind in ("lob", "young", "long"):
        ycb = kw["crown_base"]; ytop = H
        Rc = kw["crown_r"]
        if kind == "young":
            ys = []
            y = ycb
            while y < H - 0.35:
                ys.append(y); y += rng.uniform(0.45, 0.65)
            whorls = [(y, int(rng.integers(3, 6))) for y in ys]
        elif kind == "lob":
            n_p = int((H - ycb) / kw.get("spacing", 0.34))
            yy = np.sort(ycb + (H - 0.5 - ycb) * (np.arange(n_p) + rng.random(n_p) * 0.8) / n_p)
            whorls = [(y, 1) for y in yy]
        else:
            n_p = kw.get("limbs", 8)
            yy = np.sort(ycb + (H - 1.2 - ycb) * (np.arange(n_p) + rng.random(n_p) * 0.7) / n_p)
            whorls = [(y, 1) for y in yy]
        az = rng.random() * 6.283
        bias_dir = kw.get("crown_bias", None)
        # loblolly: branches gather into 5-7 foliage masses (sectors at staggered heights) -> clumpy crown, sky between
        nm_ = int(rng.integers(5, 8))
        m_az = az + np.arange(nm_) * 2.4 + rng.normal(0, 0.3, nm_)
        m_t = np.clip((np.arange(nm_) + 0.5) / nm_ + rng.normal(0, 0.05, nm_), 0.05, 0.95)
        for wi, (y, nw) in enumerate(whorls):
            t = (y - ycb) / (H - ycb)
            for k in range(nw):
                az += golden + rng.normal(0, 0.35) if nw == 1 else (2 * math.pi / nw + rng.normal(0, 0.3))
                if kind == "lob" and rng.random() < 0.6:
                    wm = np.exp(-((m_t - t) / 0.16) ** 2) + 1e-3
                    mi = int(rng.choice(nm_, p=wm / wm.sum()))
                    az = float(m_az[mi] + rng.normal(0, 0.6))
                p0, tg, rs, R0 = stem_point(y)
                if kind == "lob":
                    shape = max(0.3, math.sin(math.pi * (0.25 + 0.62 * t)) ** 0.7)
                    L = Rc * shape * rng.uniform(0.72, 1.18)
                    u = rng.random()
                    if u < 0.12: L *= 1.3
                    elif u < 0.24: L *= 0.55
                    elev = D(2 + 52 * t ** 1.1 + rng.normal(0, 8))
                    droop = 0.22 * (1 - t); tipup = 0.32; nseg = 6
                elif kind == "young":
                    L = (Rc * (1 - t) ** 0.85 + 0.25) * rng.uniform(0.8, 1.15)
                    elev = D(4 + 50 * t ** 1.3 + rng.normal(0, 6))
                    droop = 0.25 * (1 - t); tipup = 0.4; nseg = 5
                else:   # longleaf: few thick twisted upswept limbs
                    shape = max(0.3, math.sin(math.pi * (0.25 + 0.75 * t)) ** 0.6)
                    L = Rc * shape * rng.uniform(0.75, 1.2)
                    elev = D(28 + 30 * t + rng.normal(0, 9))
                    droop = 0.05; tipup = 0.25; nseg = 8
                if bias_dir is not None:     # one-sided crown (lean side)
                    L *= 1 + 0.3 * math.cos(az - bias_dir)
                d0 = np.array([math.cos(az) * math.cos(elev), math.sin(elev), math.sin(az) * math.cos(elev)])
                start = p0 + _nrm(d0 * np.array([1, 0, 1])) * rs * 0.25
                path = grow_path(start, d0, L, nseg, rng, up_bend=0.08, droop=droop, wander=0.07 if kind != "long" else 0.11,
                                 tip_up=tipup, twist=0.0)
                s = np.linspace(0, 1, len(path))
                rb = min((0.020 + 0.011 * L) * (1.5 if kind == "long" else 1.0), rs * 0.62)
                if kind == "young": rb = min(0.012 + 0.008 * L, rs * 0.6)
                radii = rb * (1 - 0.86 * s) ** 0.9 + 0.004
                Rb = np.clip(R0 + 0.32 * s ** 1.5 * min(1.0, L / 4.0) + 0.05 * s, 0, 1)
                G = rng.random()
                B1 = Branch(path, radii, 1, Rb, G); M.branches.append(B1)
                # secondaries
                if kind == "lob":
                    ns = int(np.clip(L / 0.9, 2, 5))
                    ts = np.sort(rng.uniform(0.45, 0.93, ns))
                elif kind == "young":
                    ns = int(np.clip(L / 0.7, 0, 3)); ts = np.sort(rng.uniform(0.35, 0.85, ns))
                else:
                    ns = int(rng.integers(2, 4)); ts = np.sort(rng.uniform(0.45, 0.9, ns))
                side = 1 if rng.random() < 0.5 else -1
                for ti in ts:
                    p, tg2, r2, R2 = B1.at(ti)
                    side = -side
                    ang = D(rng.uniform(38, 62)) * side
                    dd = _axis_rot(np.array([0, 1.0, 0]), ang) @ tg2
                    dd = _nrm(dd + np.array([0, 0.28 + 0.2 * rng.random(), 0]))
                    if kind == "lob": L2 = rng.uniform(0.4, 0.95) * min(1.0, 0.5 + L / 6.0)
                    elif kind == "young": L2 = rng.uniform(0.35, 0.7) * min(1.0, 0.5 + L / 3)
                    else: L2 = rng.uniform(0.7, 1.6)
                    pth = grow_path(p, dd, L2, 3 if kind != "long" else 4, rng, droop=0.05, tip_up=0.45, wander=0.05 if kind != "long" else 0.12)
                    s2 = np.linspace(0, 1, len(pth))
                    rr = min(r2 * 0.62, 0.035 if kind != "long" else 0.06) * (1 - 0.75 * s2) + 0.003
                    B2 = Branch(pth, rr, 2, np.clip(R2 + 0.18 * s2 * min(1, L2), 0, 1), G, parent=B1); M.branches.append(B2)
                    M.clumps.append(dict(pos=pth[-1], dir=_nrm(pth[-1] - pth[-2]), size=rng.uniform(1.1, 1.4) * kw.get("clump", 1.0),
                                         R=float(B2.R[-1]), G=G, br=B2, kind="end"))
                M.clumps.append(dict(pos=path[-1], dir=_nrm(path[-1] - path[-2]), size=rng.uniform(0.95, 1.2) * kw.get("clump", 1.0),
                                     R=float(Rb[-1]), G=G, br=B1, kind="end"))
                if kind == "young":      # tufts along the outer part of the branch (young trees are fuller)
                    for ti in np.arange(0.4, 0.95, rng.uniform(0.27, 0.33)):
                        p, tg2, r2, R2 = B1.at(ti)
                        M.clumps.append(dict(pos=p, dir=tg2, size=rng.uniform(0.55, 0.75), R=float(R2), G=G, br=B1, kind="along"))
                elif kind == "lob" and L > 1.8:
                    for ta in ((0.6,) if L < 3.0 else (0.42, 0.68)):
                        p, tg2, r2, R2 = B1.at(ta)
                        M.clumps.append(dict(pos=p + np.array([0, 0.05, 0]), dir=_nrm(tg2 + np.array([0, 0.6, 0])), size=rng.uniform(0.75, 0.95),
                                             R=float(R2), G=G, br=B1, kind="along"))
        # leader tip tufts
        tips = [st.path[-1] for st in M.stems] if M.stems else [M.axis_at(H - 0.02)[0]]
        for tp_ in tips:
            M.clumps.append(dict(pos=tp_, dir=np.array([0, 1.0, 0]), size=1.0 * kw.get("clump", 1.0), R=1.0, G=rng.random(), br=None, kind="top"))
        # dead branches and stubs below the crown
        n_stub = kw.get("stubs", 8)
        for k in range(n_stub):
            y = rng.uniform(kw.get("stub_lo", 2.5), ycb - 0.3)
            p0, tg, rs, R0 = stem_point(y); a = rng.random() * 6.283
            el = D(rng.uniform(-10, 25))
            d0 = np.array([math.cos(a) * math.cos(el), math.sin(el), math.sin(a) * math.cos(el)])
            L = rng.uniform(0.06, 0.32) if kind != "young" else rng.uniform(0.15, 0.5)
            path = np.array([p0 + d0 * rs * 0.3, p0 + d0 * (rs + L * 0.5), p0 + d0 * (rs + L)])
            rb = min(0.018 + 0.03 * rng.random(), rs * 0.45) if kind != "young" else 0.008
            M.branches.append(Branch(path, [rb * 1.25, rb, rb * 0.85], 1, [R0] * 3, 0.0, dead=True, broken=True))
        for k in range(kw.get("dead_limbs", 3)):
            y = rng.uniform(ycb - 1.6, ycb + 0.2) if kind != "young" else rng.uniform(0.5, ycb)
            p0, tg, rs, R0 = stem_point(y); a = rng.random() * 6.283
            el = D(rng.uniform(-8, 12))
            d0 = np.array([math.cos(a) * math.cos(el), math.sin(el), math.sin(a) * math.cos(el)])
            L = rng.uniform(1.0, 2.4) if kind != "young" else rng.uniform(0.5, 1.1)
            path = grow_path(p0 + d0 * rs * 0.3, d0, L, 4, rng, droop=0.15, wander=0.06)
            s = np.linspace(0, 1, len(path)); rb = min(0.03, rs * 0.5) if kind != "young" else 0.01
            Bd = Branch(path, rb * (1 - 0.7 * s) + 0.004, 1, np.clip(R0 + 0.2 * s, 0, 1), rng.random(), dead=True, broken=rng.random() < 0.5)
            M.branches.append(Bd)
            for j in range(int(rng.integers(1, 4))):
                p, tg2, r2, R2 = Bd.at(rng.uniform(0.3, 0.85)); aa = D(rng.uniform(35, 60)) * (1 if j % 2 else -1)
                dd = _nrm(_axis_rot(np.array([0, 1.0, 0]), aa) @ tg2 + np.array([0, 0.2, 0]))
                pth = grow_path(p, dd, rng.uniform(0.25, 0.6) * L / 1.5, 2, rng, wander=0.08)
                M.branches.append(Branch(pth, [r2 * 0.5, r2 * 0.35, 0.003], 2, [R2, R2 + 0.05, R2 + 0.1], Bd.G, parent=Bd, dead=True))
    # ---------------------------------------------------------------- snag: broken top, a few dead limbs, woodpecker holes
    if kind == "snag":
        for k in range(kw.get("stubs", 10)):
            y = rng.uniform(1.8, H - 0.8)
            p0, tg, rs, R0 = stem_point(y); a = rng.random() * 6.283; el = D(rng.uniform(-15, 30))
            d0 = np.array([math.cos(a) * math.cos(el), math.sin(el), math.sin(a) * math.cos(el)])
            L = rng.uniform(0.1, 0.5) if y < H * 0.6 else rng.uniform(0.3, 1.6)
            path = grow_path(p0 + d0 * rs * 0.3, d0, L + rs, 3, rng, wander=0.06)
            rb = min(0.02 + 0.03 * rng.random() * (y / H + 0.3), rs * 0.5)
            s = np.linspace(0, 1, len(path))
            M.branches.append(Branch(path, rb * (1 - 0.5 * s) + 0.004, 1, np.clip(R0 + 0.05 * s, 0, 1), rng.random(), dead=True, broken=True))
        for k in range(kw.get("holes", 5)):
            M.holes.append((rng.uniform(4.0, H - 1.2), rng.random() * 6.283, rng.uniform(0.035, 0.06)))
    # ---------------------------------------------------------------- surface roots (into the ground)
    for k in range(kw.get("roots", 5)):
        a = lph + (k + rng.uniform(-0.2, 0.2)) * 2 * math.pi / max(1, kw.get("roots", 5))
        d = np.array([math.cos(a), 0, math.sin(a)])
        r0 = float(r_of(0.1)) * 0.95
        L = rng.uniform(0.7, 1.3) * dbh / 0.5
        path = np.array([d * r0 * 0.4 + [0, 0.12, 0], d * (r0 + L * 0.35) + [0, 0.02, 0], d * (r0 + L * 0.7) + [0, -0.06, 0], d * (r0 + L) + [0, -0.22, 0]])
        rr = np.array([0.42, 0.26, 0.15, 0.06]) * rD
        M.roots.append(Branch(path, rr, 0, [0, 0, 0, 0], 0.0))
    # ---------------------------------------------------------------- crown hull (for bent normals)
    if M.clumps:
        C = np.array([c["pos"] for c in M.clumps])
        lo, hi = C.min(0) - 0.4, C.max(0) + 0.6
        M.crown_c = (lo + hi) / 2; M.crown_r = np.maximum((hi - lo) / 2, 0.5)
        M.crown_c[1] = lo[1] + (hi[1] - lo[1]) * 0.42
        M.crown_r[1] = max(hi[1] - M.crown_c[1], M.crown_c[1] - lo[1])
    else:
        M.crown_c = np.array([0, H * 0.7, 0]); M.crown_r = np.array([1.0, H * 0.3, 1.0])
    M.crown_radius = float(max(M.crown_r[0], M.crown_r[2]))
    return M


# =================================================================== foliage cards per clump and LOD
LOB_TUFTS = ("tuftA", "tuftB", "tuftC", "tuft34", "tuftA", "tuftB")

def _spin_normal(axis, rng, prefer=None):
    u, v = _perp(axis); a = rng.random() * 2 * math.pi
    n = math.cos(a) * u + math.sin(a) * v
    if prefer is not None:
        pp = prefer - axis * np.dot(prefer, axis)
        if np.linalg.norm(pp) > 1e-6 and rng.random() < 0.5: n = _nrm(_nrm(pp) * 0.6 + n * 0.4)
    return n

def clump_cards(M, ci, c, q):
    rng = _rng(M.seed * 1000 + ci * 7 + 1)      # same random stream for every LOD (stable look)
    up = np.array([0, 1.0, 0]); s = c["size"]; d = c["dir"]; base = c["pos"]; R, G = c["R"], c["G"]
    out = []
    if M.species == "lob":
        a = _nrm(d * (0.3 if c["kind"] == "along" else 0.55) + up * 0.85)
        if c["kind"] == "top": a = up
        out_dir = _nrm((base - M.crown_c) * np.array([1, 0.4, 1]) + 1e-6)
        mature = M.kind == "lob"
        ts = (1.0, 1.3) if mature else (0.95, 1.2)            # tuft card scale (sprite 0.46 m): real tuft size
        br_ = c.get("br")
        def tufts(n, rad, lift):
            # every tuft sits ON the supporting branch (outer part of its path, or right at the tip), pointing up/out
            for k in range(n):
                if br_ is not None and k > 0:
                    pb, tg_, rb_, _ = br_.at(rng.uniform(0.62, 0.97))
                    side_ = _spin_normal(tg_, rng, up)
                    o = pb + side_ * (rb_ + 0.02) + up * 0.03
                    ax = _nrm(tg_ * 0.45 + side_ * 0.35 + up * 0.75 + rng.normal(0, 0.12, 3))
                else:
                    o = base + a * 0.05 * s
                    ax = _nrm(a + rng.normal(0, 0.2, 3))
                if rng.random() < 0.18:
                    u_, _ = _perp(ax); out.append(Card("tuftEnd", o, _nrm(u_ + rng.normal(0, 0.3, 3)), ax, rng.uniform(*ts), R, G))
                else:
                    nm = "cones" if rng.random() < 0.05 else LOB_TUFTS[int(rng.integers(len(LOB_TUFTS)))]
                    nn = _spin_normal(ax, rng, out_dir); sc_ = rng.uniform(*ts)
                    out.append(Card(nm, o, ax, nn, sc_, R, G))
                    if q == 0 and mature:      # crossed partner card: the tuft has volume from every side
                        out.append(Card(LOB_TUFTS[int(rng.integers(len(LOB_TUFTS)))], o, ax, _nrm(np.cross(ax, nn)), sc_ * 0.95, R, G))
        if c["kind"] == "along":
            ax = _nrm(a + rng.normal(0, 0.2, 3)); n1 = _spin_normal(ax, rng, out_dir)
            if q < 2:
                out.append(Card(("brA", "brB")[ci % 2], base - d * 0.05, ax, n1, s * (0.9 if mature else 0.72), R, G))
            if q == 0 and mature:
                out.append(Card(("brB", "brA")[ci % 2], base - d * 0.05, _nrm(ax + rng.normal(0, 0.2, 3)), _nrm(np.cross(ax, n1)), s * 0.8, R, G))
            if q == 0: tufts(2 if mature else 1, 0.3, 0.35)
            return [setattr(cd, "clump", ci) or cd for cd in out]
        if mature:
            ax = _nrm(a + rng.normal(0, 0.18, 3)); n1 = _spin_normal(ax, rng, out_dir)
            cl = ("clA", "clB", "clC")[ci % 3]
            if q == 0:      # dark dense core + three crossed branchlets (60 deg apart) + real-size tufts on the twigs
                pass
                u_, v_ = _perp(ax); a0 = rng.random() * math.pi
                for k in range(3):
                    ang = a0 + k * math.pi / 3
                    nk = math.cos(ang) * u_ + math.sin(ang) * v_
                    axk = _nrm(ax + rng.normal(0, 0.16, 3) + nk * 0.0)
                    out.append(Card(("brA", "brB")[(ci + k) % 2], base - d * 0.12 * s - ax * 0.15 * s, axk, nk, s * rng.uniform(0.88, 1.02), R, G))
                # two lateral branch ends splayed outward (wider, flatter cluster as on real limbs)
                hz = _nrm(np.cross(d, up) + 1e-6)
                for sgn in ((1,) if ci % 2 else (-1,)):
                    axl = _nrm(ax * 0.7 + hz * sgn * 0.75 + d * 0.3)
                    out.append(Card(("brB", "brA")[ci % 2], base - d * 0.3 * s, axl, _spin_normal(axl, rng, up), s * rng.uniform(0.8, 0.95), R, G))
                tufts(int(round(2.4 * s + 0.6)), 0.3, 0.45)
            else:
                # volumetric clump: 2-3 crossed ball sprites around a near-vertical axis (cards stand >= 60 deg from
                # horizontal, never lie as flat sheets); the ball centre sits on the branch end
                axv = _nrm(up * 0.9 + d * np.array([1, 0, 1]) * 0.3 + rng.normal(0, 0.08, 3))
                u_, v_ = _perp(axv); a0 = rng.random() * math.pi
                ncard = 3 if (q == 1 or s > 1.18) else 2
                sz = s * (0.98 if q == 1 else 1.08)
                for k in range(ncard):
                    ang = a0 + k * math.pi / ncard
                    nk = math.cos(ang) * u_ + math.sin(ang) * v_
                    jit = d * rng.uniform(-0.25, 0.2) * sz + rng.normal(0, 0.08, 3) * sz
                    out.append(Card(("clA", "clB", "clC")[(ci + k) % 3], base - axv * 0.70 * sz + jit, axv, nk,
                                    sz * rng.uniform(0.95, 1.2), R, G))
        else:   # young plantation tree: finer, closer to the eye
            ax = _nrm(a + rng.normal(0, 0.2, 3)); n1 = _spin_normal(ax, rng, out_dir)
            if q < 2:
                out.append(Card(("brA", "brB")[ci % 2], base - d * 0.06 * s, ax, n1, s * 0.82, R, G))
                if q == 0: tufts(int(round(2.0 * s + 0.6)), 0.3, 0.35)
                else: out.append(Card("clC", base - a * 0.1 * s, ax, _nrm(np.cross(ax, n1)), s * 0.5, R, G))
            elif c["kind"] != "along":
                out.append(Card(("clA", "clB")[ci % 2], base - a * 0.2 * s, ax, n1, s * 0.74, R, G))
                out.append(Card(("clB", "clA")[ci % 2], base - a * 0.2 * s, ax, _nrm(np.cross(ax, n1)), s * 0.7, R, G))
    else:   # longleaf foxtails
        a = _nrm(d * 0.6 + up * 0.7)
        if c["kind"] == "top": a = up
        out_dir = _nrm((base - M.crown_c) * np.array([1, 0.3, 1]) + 1e-6)
        if q == 0:
            ax = _nrm(a + rng.normal(0, 0.15, 3))
            n1 = _spin_normal(ax, rng, out_dir)
            out.append(Card(("lbA", "lbB")[ci % 2], base - d * 0.35 * s, ax, n1, s * rng.uniform(0.85, 1.0), R, G))
            ax2 = _nrm(ax + rng.normal(0, 0.15, 3))
            out.append(Card(("lbB", "lbA")[ci % 2], base - d * 0.3 * s, ax2, _nrm(np.cross(ax2, n1)), s * rng.uniform(0.8, 0.95), R, G))
            br_ = c.get("br")
            for k in range(5):
                if br_ is not None:      # foxtails sit on the outer part of the supporting limb
                    pb, tg_, rb_, _ = br_.at(rng.uniform(0.7, 1.0))
                    o = pb + _spin_normal(tg_, rng, up) * (rb_ + 0.03)
                else:
                    o = base
                ax = _nrm(tg_ * 0.4 + up * 0.8 + rng.normal(0, 0.25, 3)) if br_ is not None else up
                out.append(Card(("foxA", "foxB", "foxC", "foxA", "foxB")[k], o, ax, _spin_normal(ax, rng, out_dir), rng.uniform(0.9, 1.15), R, G))
            u_, _ = _perp(a)
            out.append(Card("foxEnd", base + a * 0.32 * s, u_, a, rng.uniform(0.9, 1.1), R, G))
        elif q == 1:
            ax = _nrm(a + rng.normal(0, 0.15, 3)); n1 = _spin_normal(ax, rng, out_dir)
            out.append(Card(("lbA", "lbB")[ci % 2], base - d * 0.35 * s, ax, n1, s * 1.1, R, G))
            out.append(Card("foxA", base + a * 0.1 * s, ax, _nrm(np.cross(ax, n1)), s * 1.15, R, G))
        else:
            ax = _nrm(a * 0.7 + up * 0.3); n1 = _spin_normal(ax, rng, out_dir)
            out.append(Card("clA", base - a * 0.15 * s, ax, n1, s * 0.62, R, G))
            out.append(Card("clB", base - a * 0.15 * s, ax, _nrm(np.cross(ax, n1)), s * 0.6, R, G))
    for cd in out: cd.clump = ci
    return out


# =================================================================== canopy occlusion field (interior darkening)
def ao_field(M):
    """Voxel density of LOD0 foliage -> per-voxel sky visibility (0 deep inside .. 1 outside), cached on the model."""
    if getattr(M, "_ao", None) is not None: return M._ao
    SP = sprites(M.species)
    pts, wts = [], []
    for ci, c in enumerate(M.clumps):
        for cd in clump_cards(M, ci, c, 0):
            P, nrm, UV, I, B = card_geom(cd, SP)
            cen = P.mean(0); area = 0.5 * np.linalg.norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]), axis=1).sum()
            for k in range(len(P)):
                pts.append(cen * 0.6 + P[k] * 0.4); wts.append(area * 0.55 / len(P))
    if not pts:
        M._ao = None; return None
    pts = np.array(pts); wts = np.array(wts)
    cell = 0.4
    lo = pts.min(0) - 1.5; hi = pts.max(0) + 1.5
    shp = np.ceil((hi - lo) / cell).astype(int) + 1
    dens = np.zeros(shp)
    ix = np.clip(((pts - lo) / cell).astype(int), 0, shp - 1)
    np.add.at(dens, (ix[:, 0], ix[:, 1], ix[:, 2]), wts / cell ** 3)
    # smooth the density a little (3x3x3 box)
    d2 = dens.copy()
    for ax in range(3):
        d2 = (np.roll(d2, 1, ax) + d2 + np.roll(d2, -1, ax)) / 3
    dens = d2
    # directions: upper hemisphere (sky) weighted, a few sideways-down for bounce
    dirs, w = [], []
    for el, wt, na in ((80, 1.0, 1), (55, 1.0, 6), (30, 0.85, 8), (8, 0.55, 8), (-25, 0.25, 6)):
        for k in range(na):
            a = k / na * 2 * math.pi + el * 0.1
            dirs.append((math.cos(D(el)) * math.cos(a), math.sin(D(el)), math.cos(D(el)) * math.sin(a))); w.append(wt)
    dirs = np.array(dirs); w = np.array(w); w /= w.sum()
    g = np.stack(np.meshgrid(*[np.arange(n) for n in shp], indexing="ij"), -1).reshape(-1, 3)
    cpos = lo + (g + 0.5) * cell
    sigma = 1.15; step = cell * 0.9; nst = int(np.ceil(9.0 / step))
    vis = np.zeros(len(cpos))
    for di, dv in enumerate(dirs):
        acc = np.zeros(len(cpos))
        for k in range(1, nst + 1):
            q = cpos + dv * step * k
            iq = np.floor((q - lo) / cell).astype(int)
            ok = np.all((iq >= 0) & (iq < shp), 1)
            vals = np.zeros(len(cpos)); vals[ok] = dens[iq[ok, 0], iq[ok, 1], iq[ok, 2]]
            acc += vals * step
        vis += w[di] * np.exp(-sigma * acc)
    M._ao = (lo, cell, shp, vis.reshape(shp))
    return M._ao

def sample_ao(M, P):
    f = ao_field(M)
    if f is None: return np.ones(len(P))
    lo, cell, shp, V = f
    x = (P - lo) / cell - 0.5
    i0 = np.floor(x).astype(int); fr = x - i0
    out = np.zeros(len(P))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii = np.clip(i0 + (dx, dy, dz), 0, shp - 1)
                wgt = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2])
                out += wgt * V[ii[:, 0], ii[:, 1], ii[:, 2]]
    inside = np.all((x > -1) & (x < shp), 1)
    return np.where(inside, out, 1.0)


# =================================================================== hulls
def chull(P, eps=1e-7):
    """Incremental 3D convex hull -> Mesh with outward triangles."""
    P = np.unique(np.round(np.asarray(P, float), 5), axis=0)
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


# =================================================================== break caps
def cap_geom(center, t, U, V, ring_pts, sign, rect, rng, atlas=1024, splinter=0.09, nrings=4):
    """Splintered break surface closing a trunk ring. ring_pts (k+1, 3) = the trunk ring at the cut (last = first).
    sign +1: faces along t (stump top), -1: faces against t (underside of the falling part)."""
    ring = ring_pts[:-1]; k = len(ring)
    rel = ring - center
    th = np.arctan2(rel @ V, rel @ U)
    rr = np.linalg.norm(rel - np.outer(rel @ t, t), axis=1)
    rings = [(1.0, 0.0), (0.86, 0.35), (0.62, 1.0), (0.34, 0.8)][:nrings]
    P, UVv = [], []
    x0, y0, w, h = rect; cx, cy = x0 + w / 2, y0 + h / 2
    for ri, (f, amp) in enumerate(rings):
        for j in range(k):
            if ri == 0: p = ring[j]
            else:
                jag = amp * splinter * (rng.random() ** 0.7) * (1.0 if (j + ri) % 2 else 0.45)
                p = center + (math.cos(th[j]) * U + math.sin(th[j]) * V) * rr[j] * f + t * sign * jag
            P.append(p)
            UVv.append(((cx + math.cos(th[j]) * f * 0.47 * w) / atlas, (cy + math.sin(th[j]) * f * 0.47 * h) / atlas))
    P.append(center + t * sign * splinter * 0.4 * rng.random()); UVv.append((cx / atlas, cy / atlas))
    P = np.array(P); UVv = np.array(UVv)
    I = []
    for ri in range(len(rings) - 1):
        for j in range(k):
            a = ri * k + j; b = ri * k + (j + 1) % k; c = (ri + 1) * k + (j + 1) % k; d = (ri + 1) * k + j
            I += [(a, b, c), (a, c, d)]
    cidx = len(P) - 1; last = (len(rings) - 1) * k
    for j in range(k): I.append((last + j, last + (j + 1) % k, cidx))
    I = np.array(I)
    # orient: faces point along sign*t
    tri = P[I]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.sum(fn @ t) * sign < 0: I = I[:, ::-1]
    tri = P[I]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    N = np.zeros_like(P)
    for kk in range(3): np.add.at(N, I[:, kk], fn)
    N = _nrm(N + t * sign * np.linalg.norm(N, axis=1, keepdims=True) * 0.15)
    # folded splinter faces: wind them to agree with the smoothed shading normal (the cap material is double-sided)
    bad = np.einsum("ij,ij->i", fn, N[I].sum(1)) < 0
    I = np.where(bad[:, None], I[:, ::-1], I)
    return P, N, UVv, I


# =================================================================== LOD assembly
# suggested switch distances (m) per LOD; small plantation trees go to the impostor much earlier
LOD_DIST = {"lob": [0, 25, 60, 150], "long": [0, 25, 60, 150], "snag": [0, 25, 60, 150], "young": [0, 15, 40, 90]}
LODSPEC = {   # trunk sides, branch sides (primary, secondary), ring step scale
    0: dict(ts=12, ps=4, ss=3, ds=4, rs=5, ring=1.0),
    1: dict(ts=9, ps=4, ss=3, ds=3, rs=4, ring=2.0),
    2: dict(ts=6, ps=3, ss=0, ds=0, rs=0, ring=4.0),
}

def _trunk_rings(M, q):
    y0, cut, top = M.y_bot, M.cut, M.trunk_top
    st = LODSPEC[q]["ring"]
    ys = [y0]
    if q == 0: ys += [-0.12, 0.0, 0.12, 0.28]
    elif q == 1: ys += [0.0, 0.2]
    else: ys += [0.05]
    ys = [y for y in ys if y < cut - 0.03] + [cut]
    y = cut; ycb = getattr(M, "crown_base", top * 0.7)
    step0 = 1.1 * st if M.H > 12 else 0.6 * st
    if q == 0: ys += [cut + 0.3, cut + 0.7]
    y = ys[-1]
    while y < top - 0.05:
        dy = step0 if y < ycb - 1 else step0 * 0.6
        y = min(top, y + dy * (1 + 0.15 * math.sin(y * 3.7)))
        if top - y < dy * 0.4: y = top
        ys.append(y)
    ys = sorted(set(round(v, 4) for v in ys))
    return np.array(ys)


def build_lod(M, q):
    rng = _rng(M.seed * 31 + q)
    L = LODSPEC[q]
    acc = {}
    def A(node, mat):
        return acc.setdefault((node, mat), Acc())
    bark, fol = M.mats["bark"], M.mats.get("fol")
    capmat = M.mats.get("cap", fol)
    UPN = "Trunk_Upper"
    # ---------------------------------------------------------------- trunk (split at the cut)
    ys = _trunk_rings(M, q)
    sides = L["ts"] if M.H > 12 else max(5, L["ts"] - 4)
    nw = max(1, int(round(2 * math.pi * float(M.r_of(1.3)) * 1.1 / BARK_M)))
    path = M.axis_at(ys); radii = M.r_of(ys)
    if not M.stems and M.kind != "snag": radii[-1] = max(0.006, radii[-1] * 0.5)
    rm = lambda i, th, ys=ys: M.rmul_trunk(ys[i], th)
    ic = int(np.where(np.isclose(ys, M.cut))[0][0])
    caps_ring = None
    for part, (a_, b_) in (("stump", (0, ic + 1)), ("upper", (ic, len(ys)))):
        pth = path[a_:b_]; rad = radii[a_:b_]
        v0 = 0.0 if part == "stump" else float(np.sum(np.linalg.norm(np.diff(path[:ic + 1], axis=0), axis=1))) / 1.0
        P, N, UV, I, RI, s = tube(pth, rad, sides, uwrap=nw, v0=v0 / BARK_M, rmul=lambda i, th, o=a_: rm(i + o, th), shear=0.13,
                                  tip=(part == "upper" and not M.stems and M.kind != "snag"), base_cap=(part == "stump"))
        R = M.R_of(P[:, 1])
        W = wind_rows(len(P), R, 0.0, 0.0, 0.0)
        A(None if part == "stump" else UPN, bark).add(P, N, UV, I, W, 0)
        if part == "stump":
            tfr, U_, V_ = ring_frames(pth)
            caps_ring = (pth[-1], tfr[-1], U_[-1], V_[-1], P[(len(pth) - 1) * (sides + 1):(len(pth)) * (sides + 1)])
    M._lod_trunk = (ys, path, radii)
    # snag: jagged broken top (splinters around the top ring)
    if M.kind == "snag":
        tfr, U_, V_ = ring_frames(path)
        top_ring = None
        P_all = A(UPN, bark).P[-1]
        top_ring = P_all[(len(ys) - ic - 1) * (sides + 1):(len(ys) - ic) * (sides + 1)]
        Pc, Nc, UVc, Ic = cap_geom(path[-1], tfr[-1], U_[-1], V_[-1], top_ring, 1, M.wood_rect["weathered"], _rng(M.seed + 5),
                                   atlas=M.wood_atlas, splinter=0.38)
        A(UPN, capmat).add(Pc, Nc, UVc, Ic, wind_rows(len(Pc), M.R_of(Pc[:, 1]), 0, 0, 0), 4)
    # ---------------------------------------------------------------- leaders (fork)
    for st in M.stems:
        idx = np.unique(np.r_[np.arange(0, len(st.path), int(L["ring"])), len(st.path) - 1])
        P, N, UV, I, RI, s = tube(st.path[idx], st.radii[idx], max(5, sides - 3), uwrap=1, v0=rng.random(), tip=True)
        A(UPN, bark).add(P, N, UV, I, wind_rows(len(P), M.R_of(P[:, 1]), 0, 0, 0), 0)
    # ---------------------------------------------------------------- roots (stump)
    if L["rs"]:
        for rt in M.roots:
            P, N, UV, I, RI, s = tube(rt.path, rt.radii, L["rs"], uwrap=1, v0=rng.random())
            A(None, bark).add(P, N, UV, I, wind_rows(len(P), 0, 0, 0, 0), 0)
    # ---------------------------------------------------------------- branches
    for b in M.branches:
        if b.level == 1 and not b.dead: sd = L["ps"]
        elif b.dead: sd = L["ds"] if (q < 2 or b.length > 1.0) else 0
        else: sd = L["ss"]
        if not sd: continue
        if M.kind == "young": sd = min(sd, 4 if (b.level == 1 and not b.dead) else 3)
        if q == 1 and b.level == 2 and b.length < 0.8: continue
        if q >= 1 and b.dead and b.level == 2: continue
        if q == 2 and b.level == 1 and not b.dead and b.length < 1.3: continue
        if q == 2 and b.dead and b.length < 1.0: continue
        n = len(b.path)
        if q == 0 and M.kind == "young": idx = np.unique(np.r_[0, np.arange(1, n, 2), n - 1]) if b.level == 1 and not b.dead else np.array([0, n - 1])
        elif q == 0: idx = np.arange(n) if (b.level == 1 and n <= 6) or b.dead else (np.unique(np.r_[0, np.arange(1, n, 2), n - 1]) if b.level == 1 else np.unique([0, n // 2, n - 1]))
        elif q == 1: idx = np.unique(np.r_[0, np.arange(2, n, 3), n - 1]) if b.level == 1 else np.array([0, n - 1])
        else: idx = np.unique([0, n // 2, n - 1])
        pth = b.path[idx]; rad = b.radii[idx].copy()
        if q == 0 and len(pth) > 2:     # branch collar: swelling at the base, blends into the parent
            rad[0] *= 1.45; rad[1] *= 1.1 if b.level == 1 else 1.0
        P, N, UV, I, RI, s = tube(pth, rad, max(3, sd), uwrap=1, v0=rng.random(), u0=rng.random(), tip=(not b.broken and b.level == 1 and q == 0))
        Rv = b.R[idx][RI]
        A(UPN, bark).add(P, N, UV, I, wind_rows(len(P), Rv, b.G, 0.0, b.level / 3.0), 2 if b.dead else 1)
        if b.broken and q == 0 and b.level == 1:     # splintered stub end: small end-grain cap
            tfr, U_, V_ = ring_frames(pth)
            ring = P[(len(pth) - 1) * (max(3, sd) + 1):len(pth) * (max(3, sd) + 1)]
            Pc, Nc, UVc, Ic = cap_geom(pth[-1], tfr[-1], U_[-1], V_[-1], ring, 1, M.cap_rect_w, _rng(int(b.G * 1e6) + 3),
                                       atlas=M.cap_atlas, splinter=0.04)
            A(UPN, capmat if M.kind in ("snag",) else (fol if fol else bark)).add(
                Pc, Nc, UVc, Ic, wind_rows(len(Pc), b.R[-1], b.G, 0, b.level / 3.0), 4)
    # ---------------------------------------------------------------- woodpecker holes (snag)
    for (y, a, r) in M.holes if q < 2 else ():
        p, tg = M.axis_at(y)[0], np.array([0, 1.0, 0])
        rr = float(M.r_of(y))
        out = np.array([math.cos(a), 0, math.sin(a)]); tan_ = np.cross(tg, out)
        k = 8 if q == 0 else 6
        th = np.linspace(0, 2 * math.pi, k, endpoint=False)
        rim = np.array([p + out * (rr * 1.01) + (math.cos(t_) * tan_ + math.sin(t_) * tg * 1.25) * r for t_ in th])
        inner = np.array([p + out * (rr * 1.01 - 0.10) + (math.cos(t_) * tan_ + math.sin(t_) * tg * 1.25) * r * 0.85 for t_ in th])
        P = np.vstack([rim, inner, [p + out * (rr - 0.14)]])
        N = np.vstack([np.tile(out, (k, 1)), -_nrm(inner - (p + out * rr)) * 0 + np.tile(out, (k, 1)), [out]])
        I = [(j, (j + 1) % k, k + (j + 1) % k) for j in range(k)] + [(j, k + (j + 1) % k, k + j) for j in range(k)] + \
            [(k + j, k + (j + 1) % k, 2 * k) for j in range(k)]
        I = np.array(I)
        tri = P[I]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if np.sum(fn @ out) < 0: I = I[:, ::-1]
        UV = np.c_[(P @ tan_) / BARK_M, P[:, 1] / BARK_M]
        A(UPN, bark).add(P, N, UV, I, wind_rows(len(P), M.R_of(y), 0, 0, 0), 5)
    # ---------------------------------------------------------------- foliage
    if fol and M.clumps:
        SP = sprites(M.species)
        Pf, Nf, UVf, If, Wf, AUXf = [], [], [], [], [], []; n0 = 0
        for ci, c in enumerate(M.clumps):
            crnd = _rng(M.seed * 977 + ci).random()
            for cd in clump_cards(M, ci, c, q):
                P, cn, UV, I, B = card_geom(cd, SP)
                hn = _nrm((P - M.crown_c) / M.crown_r ** 2)
                ln = _nrm(P - (c["pos"] - c["dir"] * 0.3 * c["size"]))
                nh = _nrm(0.62 * hn + 0.38 * ln)
                cnf = np.where((nh @ cn)[:, None] < 0, -cn, cn)
                if np.dot(nh.mean(0), cn) < 0: I = I[:, ::-1]; cnf = np.tile(-cn, (len(P), 1))
                else: cnf = np.tile(cn, (len(P), 1))
                N = _nrm(0.9 * nh + 0.1 * cnf)
                W = wind_rows(len(P), np.clip(cd.R + 0.06 * B, 0, 1), cd.G, B, 1.0)
                Pf.append(P); Nf.append(N); UVf.append(UV); If.append(I + n0); Wf.append(W)
                AUXf.append(np.tile([crnd, 0, 0], (len(P), 1))); n0 += len(P)
        if Pf:
            A(UPN, fol).add(np.vstack(Pf), np.vstack(Nf), np.vstack(UVf), np.vstack(If), np.vstack(Wf), 3, np.vstack(AUXf))
    # ---------------------------------------------------------------- break caps
    caps = []
    if caps_ring is not None and capmat is not None:
        cen, tfr, U_, V_, ringP = caps_ring
        for side, sign, nd in (("Stump", 1, "BreakCap_Trunk_Stump"), ("Upper", -1, "BreakCap_Trunk_Upper")):
            Pc, Nc, UVc, Ic = cap_geom(cen, tfr, U_, V_, ringP, sign, M.cap_rect, _rng(M.seed + (1 if sign > 0 else 2)), atlas=M.cap_atlas,
                                       splinter=0.06 + 0.12 * float(M.r_of(M.cut)), nrings=(4, 3, 2)[q])
            A(nd, capmat).add(Pc, Nc, UVc, Ic, wind_rows(len(Pc), 0 if sign > 0 else M.R_of(M.cut), 0, 0, 0), 4)
    # ---------------------------------------------------------------- colours (COL) and meshes
    meshes = []
    root_extras = {"wind": {"height": round(M.H, 2), "crown_radius": round(M.crown_radius, 2), "stiffness": M.stiffness},
                   "destruction": {"node": UPN, "cut_height": round(M.cut, 3), "pivot": [round(float(x), 4) for x in caps_ring[0]],
                                   "caps": ["BreakCap_Trunk_Stump", "BreakCap_Trunk_Upper"]},
                   "lod_distances_m": LOD_DIST[M.kind]}
    for (node, mat), ac in acc.items():
        arr = ac.arrays()
        if arr is None: continue
        P, N, UV, W, I, TAG, AUX = arr
        COL = vertex_colours(M, P, N, TAG, AUX)
        m = Mesh(P, N, UV, I, mat); m.COL = COL; m.WIND = W
        if node is not None:
            m.node = node; m.pivot = tuple(float(x) for x in caps_ring[0])
            if node.startswith("BreakCap"):
                m.extras = {"hidden": True, "break_cap": "Trunk", "side": node.rsplit("_", 1)[1]}
        else:
            m.extras = root_extras
        meshes.append(m)
    hulls = trunk_hulls(M) if q == 0 else []
    return meshes, hulls


def vertex_colours(M, P, N, TAG, AUX):
    ao = sample_ao(M, P)
    col = np.ones((len(P), 3))
    y = P[:, 1]
    # bark: darker / greyer low on the bole, lighter and redder up high; a little canopy shade
    hb = sstep(1.0, max(6.0, M.H * 0.55), y)[:, None]
    low = np.array(M.col_low); high = np.array(M.col_high)
    bk = (low * (1 - hb) + high * hb) * (0.62 + 0.38 * ao)[:, None]
    # low-frequency mottling around and along the bole (lichen, weathering, sap): breaks up the tile repetition
    ax = M.axis_at(np.clip(y, M.y_bot, M.trunk_top)) if hasattr(M, "axis_at") else np.zeros_like(P)
    th = np.arctan2(P[:, 2] - ax[:, 2], P[:, 0] - ax[:, 0]); ph = M.seed * 0.37
    mot = (0.55 * np.sin(th * 2 + y * 0.61 + ph) + 0.35 * np.sin(th * 3 - y * 1.37 + 2 * ph) + 0.3 * np.sin(y * 0.29 + th + 3 * ph))
    bk = bk * (1 + 0.10 * mot)[:, None] * (1 + 0.06 * mot[:, None] * np.array([0.6, 0.0, -0.8]))
    br = np.array(M.col_branch) * (0.6 + 0.4 * ao)[:, None]
    dead = np.array([0.80, 0.80, 0.84]) * (0.65 + 0.35 * ao)[:, None]
    col = np.where((TAG == 0)[:, None], bk, col)
    col = np.where((TAG == 1)[:, None], br, col)
    col = np.where((TAG == 2)[:, None], dead, col)
    col = np.where((TAG == 4)[:, None], 1.0, col)
    col = np.where((TAG == 5)[:, None], 0.3, col)
    # foliage: darker and bluer deep inside, sun-yellow-green on the outer top shell, per-clump hue variation
    f = TAG == 3
    if f.any():
        a = np.clip(ao[f], 0, 1) ** 1.1
        top = np.clip(N[f, 1], 0, 1) * a
        dark = np.array(M.fol_dark); lite = np.array(M.fol_lite)
        c = dark * (1 - a[:, None]) + lite * a[:, None]
        c = c * (1 - 0.10 * top[:, None] * np.array([0, 0, 1.0])) * (1 + 0.0 * top[:, None])
        cr = AUX[f, 0][:, None]
        c = c * (1 + (cr - 0.5) * np.array(M.fol_var))
        col[f] = c
    return np.clip(col, 0.3, 1.0)


def trunk_hulls(M):
    """Stump hull at the root, 2-3 bole hulls under Trunk_Upper (moving hulls)."""
    H = []
    piv = tuple(float(x) for x in M.axis_at(M.cut)[0])
    def ring_pts(y, k=10):
        c = M.axis_at(y)[0]; r = float(M.r_of(y))
        th = np.linspace(0, 2 * math.pi, k, endpoint=False)
        m = M.rmul_trunk(y, th) if y < 0.6 else np.ones(k)
        return c + np.c_[np.cos(th) * r * m, np.zeros(k), np.sin(th) * r * m]
    st = np.vstack([ring_pts(y) for y in np.linspace(M.y_bot, M.cut, 4)])
    H.append(chull(st))
    top = min(M.trunk_top, getattr(M, "crown_base", M.H * 0.7) + 1.0)
    nseg = 3 if top - M.cut > 6 else 2
    edges = np.linspace(M.cut, top, nseg + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        pts = np.vstack([ring_pts(y, 8) for y in np.linspace(a, b, 4)])
        h = chull(pts); h.node = "Trunk_Upper"; h.pivot = piv; H.append(h)
    return H


# =================================================================== dead-wood atlas (snag / log): end grain, moss
WOOD_RECT = {"fresh": (0, 0, 256, 256), "weathered": (256, 0, 256, 256), "moss": (0, 256, 256, 256), "splinter": (256, 256, 256, 256)}

def paint_wood_atlas():
    A = np.zeros((512, 512, 4))
    A[0:256, 0:256] = paint_cap(256, bark=C8(92, 84, 76), fresh=C8(214, 192, 150), heart=C8(186, 150, 108), seed=9)
    A[0:256, 256:512] = paint_cap(256, bark=C8(88, 80, 72), fresh=C8(176, 170, 158), heart=C8(150, 140, 126), seed=10, weathered=True)
    # moss patch: soft cushion, ragged edge, yellow-green to dark green speckle
    h = w = 256; y, x = np.mgrid[0:h, 0:w].astype(float)
    r = np.hypot((x - 128) / 128, (y - 128) / 128)
    n1 = blur_clamp(_rng(3).standard_normal((h, w)), 2.0); n1 /= n1.std()
    n2 = blur_clamp(_rng(4).standard_normal((h, w)), 9.0); n2 /= n2.std()
    m = sstep(0.0, 0.25, 0.92 - r + 0.18 * n2 + 0.05 * n1)
    grain = blur_clamp(_rng(5).standard_normal((h, w)), 0.8); grain /= grain.std()
    mc = C8(96, 112, 46) * (1 + 0.18 * n2)[..., None] + C8(40, 58, 24) * (0.5 + 0.5 * np.tanh(grain))[..., None] * 0.6
    mc = mc * (0.75 + 0.25 * sstep(0.0, 0.6, m))[..., None]
    A[256:512, 0:256] = np.dstack([mc, (m > 0.02) * np.clip(m * 1.6, 0, 1)])
    # splinter / long grain (weathered and fresh)
    g = tnoise(256, 256, 1.0, sx=1, sy=30, seed=11)
    sp = C8(196, 182, 150) * (0.85 + 0.15 * g)[..., None]
    sp[:, :128] = (C8(160, 154, 142) * (0.85 + 0.15 * g)[..., None])[:, :128]
    A[256:512, 256:512] = np.dstack([sp, np.ones((256, 256))])
    return push_pull(A)


# =================================================================== variants
SPEC = {
    "Pine_Loblolly_A": dict(kind="lob", seed=11, H=25.0, dbh=0.70, crown_base=17.0, crown_r=5.3, spacing=0.38, stubs=9, dead_limbs=3,
                            cut=0.6, taper=0.55, flare=0.75, flare_len=0.6),
    "Pine_Loblolly_B": dict(kind="lob", seed=23, H=22.5, dbh=0.62, crown_base=14.6, crown_r=5.4, spacing=0.38, lean=4.5, lean_az=0.6,
                            crown_bias=0.6, sweep=1.0, stubs=8, dead_limbs=4, cut=0.55, taper=0.55, flare=0.75, flare_len=0.6),
    "Pine_Loblolly_C": dict(kind="lob", seed=37, H=27.0, dbh=0.72, crown_base=19.0, crown_r=5.1, spacing=0.41, fork=22.8, stubs=10,
                            dead_limbs=2, cut=0.65, taper=0.55, flare=0.75, flare_len=0.6),
    "Pine_Loblolly_Young": dict(kind="young", seed=41, H=7.6, dbh=0.15, crown_base=1.6, crown_r=1.9, cut=0.4, stubs=5, stub_lo=0.45,
                                dead_limbs=5, roots=4, flare=0.35, lobe=0.12, taper=0.95, r_top=0.008, bump=0.012, sin_amp=0.025),
    "Pine_Longleaf_A": dict(kind="long", seed=61, H=28.5, dbh=0.58, crown_base=20.6, crown_r=4.6, limbs=13, cut=0.6, stubs=7,
                            dead_limbs=1, clump=1.25),
    "Pine_Longleaf_B": dict(kind="long", seed=67, H=26.0, dbh=0.52, crown_base=18.8, crown_r=5.0, limbs=11, cut=0.55, stubs=6,
                            dead_limbs=2, clump=1.25, lean=2.0, lean_az=2.2),
    "Pine_Snag": dict(kind="snag", seed=81, H=15.5, H_trunk=24.0, dbh=0.46, cut=0.55, stubs=12, holes=5, roots=4, bump=0.03),
}
MAT_SET = {
    "lob": dict(bark="M_PineLob_Bark", fol="M_PineLob_Needles", imp="M_PineLob_Impostor"),
    "young": dict(bark="M_PineLob_Bark", fol="M_PineLob_Needles", imp="M_PineLob_Impostor"),
    "long": dict(bark="M_PineLong_Bark", fol="M_PineLong_Needles", imp="M_PineLong_Impostor"),
    "snag": dict(bark="M_PineDead_Bark", cap="M_PineDead_Wood", imp="M_PineLob_Impostor"),
}
_MODELS = {}
def model(aid):
    key = (aid, TEX_DIR[0])
    if key in _MODELS: return _MODELS[key]
    kw = dict(SPEC[aid]); kind = kw.pop("kind"); seed = kw.pop("seed")
    M = make_model(kind, seed, **kw)
    M.aid = aid; M.mats = MAT_SET[kind]
    if kind in ("lob", "young", "long"):
        SPR = LOB_SPRITES if M.species == "lob" else LONG_SPRITES
        M.cap_rect = SPR["cap"][0]; M.cap_rect_w = SPR["cap"][0]; M.cap_atlas = 1024
    else:
        M.cap_rect = WOOD_RECT["fresh"]; M.cap_rect_w = WOOD_RECT["weathered"]; M.cap_atlas = 512
        M.wood_rect = WOOD_RECT; M.wood_atlas = 512
    M.stiffness = {"lob": 0.8, "young": 0.6, "long": 0.85, "snag": 0.95}[kind]
    if kind == "young":
        M.col_low = (0.66, 0.64, 0.64); M.col_high = (0.98, 0.9, 0.84); M.col_branch = (0.62, 0.57, 0.54)
        M.fol_dark = (0.36, 0.41, 0.46); M.fol_lite = (0.92, 0.93, 0.74); M.fol_var = (0.16, 0.10, 0.14)
    elif kind == "long":
        M.col_low = (0.56, 0.57, 0.60); M.col_high = (0.96, 0.90, 0.84); M.col_branch = (0.80, 0.76, 0.74)
        M.fol_dark = (0.40, 0.47, 0.52); M.fol_lite = (0.90, 0.92, 0.74); M.fol_var = (0.16, 0.08, 0.12)
    elif kind == "snag":
        M.col_low = (0.80, 0.80, 0.82); M.col_high = (0.98, 0.98, 1.0); M.col_branch = (0.92, 0.92, 0.95)
        M.fol_dark = M.fol_lite = (1, 1, 1); M.fol_var = (0, 0, 0)
    else:
        M.col_low = (0.46, 0.48, 0.53); M.col_high = (0.98, 0.88, 0.80); M.col_branch = (0.56, 0.51, 0.49)
        M.fol_dark = (0.36, 0.41, 0.46); M.fol_lite = (0.92, 0.93, 0.74); M.fol_var = (0.16, 0.10, 0.14)
    _MODELS[key] = M
    return M


def _tree_builder(aid):
    def fn(q):
        M = model(aid)
        if q <= 2: return build_lod(M, q)
        return build_impostor(aid), []
    return fn




MATS = {}
for _sp, _pre in (("Lob", "T_PineLob"), ("Long", "T_PineLong"), ("Dead", "T_PineDead")):
    MATS[f"M_Pine{_sp}_Bark"] = dict(bc=f"{_pre}_Bark_BC.jpg", n=f"{_pre}_Bark_N.jpg", orm=f"{_pre}_Bark_ORM.jpg", mr=f"{_pre}_Bark_ORM.jpg",
                                     ao=f"{_pre}_Bark_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0)
for _sp, _pre in (("Lob", "T_PineLob"), ("Long", "T_PineLong")):
    # needles: low specular (KHR_materials_specular) so edge-on / backlit cards don't flare white under the sun
    MATS[f"M_Pine{_sp}_Needles"] = dict(bc=f"{_pre}_Needles_BC.png", color=(1.0, 1.0, 1.0), tile=1.0, rough=0.85, metal=0.0,
                                        mask=0.45, double=True, gltf_ext={"KHR_materials_specular": {"specularFactor": 0.3}})
    MATS[f"M_Pine{_sp}_Impostor"] = dict(bc=f"{_pre}_Imp_BC.png", n=f"{_pre}_Imp_N.jpg", color=(1.0, 1.0, 1.0), tile=1.0,
                                         rough=0.85, metal=0.0, mask=0.5, double=True,
                                         gltf_ext={"KHR_materials_specular": {"specularFactor": 0.3}})
MATS["M_PineDead_Wood"] = dict(bc="T_PineDead_Wood_BC.png", color=(1.0, 1.0, 1.0), tile=1.0, rough=0.85, metal=0.0, mask=0.5, double=True)

DESC = {
    "Pine_Loblolly_A": "Mature loblolly pine, about 27 m tall (DBH 70 cm): long straight self-pruned bole with a few dead stubs, "
                       "compact irregular crown of tufted 15-23 cm needles in the top third; red-brown plated bark, greyer low. "
                       "Trunk breaks at 0.6 m (Trunk_Upper). LOD0-2 + impostor; wind data.",
    "Pine_Loblolly_B": "Mature loblolly pine, about 26 m tall, leaning ~4.5 deg with a one-sided crown and a slight sweep in the bole. "
                       "Trunk breaks at 0.55 m (Trunk_Upper). LOD0-2 + impostor; wind data.",
    "Pine_Loblolly_C": "Mature loblolly pine, about 29 m tall with a forked top (two leaders from ~23 m); tufted crown in the top "
                       "third. Trunk breaks at 0.65 m (Trunk_Upper). LOD0-2 + impostor; wind data.",
    "Pine_Loblolly_Young": "Young plantation loblolly pine, about 8.5 m tall (DBH 15 cm): full conical crown carried low, made "
                           "for row-planted stands. Trunk breaks at 0.4 m (Trunk_Upper). LOD0-2 + impostor; wind data.",
    "Pine_Longleaf_A": "Mature longleaf pine, about 30 m tall: tall clear bole with thick orange-brown plated bark and a very "
                       "open crown of a few thick upswept limbs ending in big drooping 25-40 cm needle foxtails. Trunk breaks "
                       "at 0.6 m (Trunk_Upper). LOD0-2 + impostor; wind data.",
    "Pine_Longleaf_B": "Mature longleaf pine, about 28 m tall, slight lean, sparse irregular crown of foxtail-tipped limbs. "
                       "Trunk breaks at 0.55 m (Trunk_Upper). LOD0-2 + impostor; wind data.",
    "Pine_Snag": "Dead standing pine, about 16 m tall: snapped splintered top, grey bark falling off in patches over silvery "
                 "checked wood, broken stubs and woodpecker holes. Bark and wood only. Trunk breaks at 0.55 m "
                 "(Trunk_Upper). LOD0-2 + impostor.",
}
REG = {aid: (_tree_builder(aid), CAT, 4, "ground (terrain); instanced", DESC[aid]) for aid in SPEC}
PARENTS = {k: {"BreakCap_Trunk_Upper": "Trunk_Upper"} for k in REG}


# =================================================================== LOD3 impostor: 3 crossed double-sided quads + a top quad
IMP_GROUPS = {"lob": ["Pine_Loblolly_A", "Pine_Loblolly_B", "Pine_Loblolly_C", "Pine_Loblolly_Young", "Pine_Snag"],
              "long": ["Pine_Longleaf_A", "Pine_Longleaf_B"]}
IMP_YAWS = (0.0, 60.0, 120.0)
IMP_ATLAS = 1024
IMP_PAD = 3

def imp_group(aid):
    for g, ids in IMP_GROUPS.items():
        if aid in ids: return g

_LOD0 = {}
def lod0_meshes(aid):
    key = (aid, TEX_DIR[0])
    if key not in _LOD0: _LOD0[key] = build_lod(model(aid), 0)[0]
    return _LOD0[key]

def imp_frame(aid):
    """Half-width W (max horizontal distance of LOD0 from the trunk axis at the origin), top height, top-quad height."""
    P = np.vstack([m.P for m in lod0_meshes(aid) if not (m.node or "").startswith("BreakCap")])
    P = P[P[:, 1] > 0]
    W = float(np.max(np.hypot(P[:, 0], P[:, 2]))) * 1.01 + 0.05
    Ht = float(P[:, 1].max()) * 1.005 + 0.05
    M = model(aid)
    yq = float(M.crown_c[1]) if M.clumps else Ht * 0.92
    return W, Ht, yq

_LAYOUT = {}
def imp_layout(group):
    """Shelf-pack every variant's 3 side cells (2W x Ht) and top cell (2W x 2W) at one texel density."""
    key = (group, TEX_DIR[0])
    if key in _LAYOUT: return _LAYOUT[key]
    cells = []
    for aid in IMP_GROUPS[group]:
        W, Ht, yq = imp_frame(aid)
        for k in range(3): cells.append((aid, k, 2 * W, Ht))
        cells.append((aid, 3, 2 * W, 2 * W))
    order = sorted(range(len(cells)), key=lambda i: -cells[i][3])
    def pack(ppm):
        x = y = 0; shelf = 0; out = {}
        for i in order:
            aid, k, w, h = cells[i]
            pw, ph = int(math.ceil(w * ppm)) + 2 * IMP_PAD, int(math.ceil(h * ppm)) + 2 * IMP_PAD
            if x + pw > IMP_ATLAS: x = 0; y += shelf; shelf = 0
            if y + ph > IMP_ATLAS or pw > IMP_ATLAS: return None
            out[(aid, k)] = (x + IMP_PAD, y + IMP_PAD, pw - 2 * IMP_PAD, ph - 2 * IMP_PAD)
            x += pw; shelf = max(shelf, ph)
        return out
    lo, hi = 1.0, 200.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if pack(mid) is None: hi = mid
        else: lo = mid
    _LAYOUT[key] = (lo, pack(lo))
    return _LAYOUT[key]

def build_impostor(aid):
    g = imp_group(aid); ppm, cells = imp_layout(g)
    W, Ht, yq = imp_frame(aid)
    M = model(aid)
    P, N, UV, I = [], [], [], []
    for k, yaw in enumerate(IMP_YAWS):
        th = D(yaw); dv = np.array([math.sin(th), 0, math.cos(th)]); rv = np.array([math.cos(th), 0, -math.sin(th)])
        x0, y0, cw, ch = cells[(aid, k)]
        quad = [(-W, 0.0), (W, 0.0), (W, Ht), (-W, Ht)]
        n = len(P)
        for (x, y) in quad:
            P.append(rv * x + np.array([0, y, 0])); N.append(dv)
            UV.append(((x0 + (x + W) / (2 * W) * cw) / IMP_ATLAS, (y0 + (1 - y / Ht) * ch) / IMP_ATLAS))
        I += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    x0, y0, cw, ch = cells[(aid, 3)]
    n = len(P)
    for (x, z) in [(-W, W), (W, W), (W, -W), (-W, -W)]:
        P.append(np.array([x, yq, z])); N.append(np.array([0, 1.0, 0]))
        UV.append(((x0 + (x + W) / (2 * W) * cw) / IMP_ATLAS, (y0 + (z + W) / (2 * W) * ch) / IMP_ATLAS))
    I += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    P = np.array(P); N = np.array(N); UV = np.array(UV); I = np.array(I)
    m = Mesh(P, N, UV, I, M.mats["imp"] if "imp" in M.mats else MAT_SET["lob"]["imp"])
    fix_winding(m)
    m.WIND = wind_rows(len(P), M.R_of(P[:, 1]), 0.0, 0.0, 0.0)
    m.extras = {"wind": {"height": round(M.H, 2), "crown_radius": round(M.crown_radius, 2), "stiffness": M.stiffness},
                "impostor": {"quads_yaw_deg": list(IMP_YAWS), "half_width_m": round(W, 3), "height_m": round(Ht, 3),
                             "top_quad_y_m": round(yq, 3), "double_sided": True,
                             "note": "back faces show the mirrored front capture (the normal map mirrors with it)"},
                "lod_distances_m": LOD_DIST[M.kind]}
    return [m]


# ------------------------------------------------------------------ software rasterizer for the impostor bake
def _load_tex(name):
    im = Image.open(os.path.join(TEX_DIR[0], name)).convert("RGBA")
    return np.asarray(im, float) / 255.0

def _mips(T, n):
    out = [T]
    for _ in range(n):
        A = out[-1]; h, w = A.shape[0] // 2, A.shape[1] // 2
        pm = (A[:h * 2, :w * 2, :3] * A[:h * 2, :w * 2, 3:]).reshape(h, 2, w, 2, 3).mean((1, 3))
        al = A[:h * 2, :w * 2, 3].reshape(h, 2, w, 2).mean((1, 3))
        out.append(np.dstack([pm / np.maximum(al, 1e-6)[..., None], al]))
    return out

def _sample(T, uv, wrap):
    h, w = T.shape[:2]
    u = uv[:, 0] % 1.0 if wrap else np.clip(uv[:, 0], 0, 0.99999)
    v = uv[:, 1] % 1.0 if wrap else np.clip(uv[:, 1], 0, 0.99999)
    return T[(v * h).astype(int) % h, (u * w).astype(int) % w]

def raster_view(meshes, R, ox, oy, sx, sy, res, texs, mats):
    """Orthographic z-buffer render. R: 3x3 world->view (x right, y up, z toward camera). Pixel = ((x - ox) * sx, (oy - y) * sy).
    Returns albedo (lin), coverage, view normal, each (res[1], res[0], .)."""
    Wp, Hp = res
    zbuf = np.full(Wp * Hp, -1e9); tid = np.full(Wp * Hp, -1, np.int64); bary = np.zeros((Wp * Hp, 2))
    allT = []
    for mi, m in enumerate(meshes):
        Q = m.P @ R.T
        X = (Q[:, 0] - ox) * sx; Y = (oy - Q[:, 1]) * sy; Z = Q[:, 2]
        allT.append((mi, X, Y, Z))
    tri_base = []; base = 0
    for (mi, X, Y, Z), m in zip(allT, meshes):
        tri_base.append(base); base += len(m.I)
    for (mi, X, Y, Z), m, tb in zip(allT, meshes, tri_base):
        tex, wrap, cut = texs[mats[mi]]
        I = m.I; a, b, c = I[:, 0], I[:, 1], I[:, 2]
        xa, ya, xb, yb, xc, yc = X[a], Y[a], X[b], Y[b], X[c], Y[c]
        mnx = np.clip(np.floor(np.minimum(np.minimum(xa, xb), xc)), 0, Wp - 1).astype(int); mxx = np.clip(np.ceil(np.maximum(np.maximum(xa, xb), xc)), -1, Wp - 1).astype(int)
        mny = np.clip(np.floor(np.minimum(np.minimum(ya, yb), yc)), 0, Hp - 1).astype(int); mxy = np.clip(np.ceil(np.maximum(np.maximum(ya, yb), yc)), -1, Hp - 1).astype(int)
        nx = np.maximum(mxx - mnx + 1, 0); ny = np.maximum(mxy - mny + 1, 0); cnt = nx * ny
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        ok = (cnt > 0) & (np.abs(den) > 1e-12)
        sel = np.nonzero(ok)[0]
        cs = np.cumsum(cnt[sel]); start = 0
        while start < len(sel):
            end = int(np.searchsorted(cs, (cs[start - 1] if start else 0) + 2_500_000, side="right")); end = max(end, start + 1)
            ix_ = sel[start:end]; start = end
            c_ = cnt[ix_]; rep = np.repeat(ix_, c_)
            k = np.arange(len(rep)) - np.repeat(np.cumsum(c_) - c_, c_)
            px = mnx[rep] + k % nx[rep] + 0.5; py = mny[rep] + k // nx[rep] + 0.5
            l1 = ((yb[rep] - yc[rep]) * (px - xc[rep]) + (xc[rep] - xb[rep]) * (py - yc[rep])) / den[rep]
            l2 = ((yc[rep] - ya[rep]) * (px - xc[rep]) + (xa[rep] - xc[rep]) * (py - yc[rep])) / den[rep]
            l3 = 1 - l1 - l2
            ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            rep, px, py, l1, l2, l3 = rep[ins], px[ins], py[ins], l1[ins], l2[ins], l3[ins]
            if cut is not None:
                uv = m.UV[a[rep]] * l1[:, None] + m.UV[b[rep]] * l2[:, None] + m.UV[c[rep]] * l3[:, None]
                al = _sample(tex, uv, wrap)[:, 3]
                keep = al >= cut
                rep, px, py, l1, l2, l3 = rep[keep], px[keep], py[keep], l1[keep], l2[keep], l3[keep]
            z = Z[a[rep]] * l1 + Z[b[rep]] * l2 + Z[c[rep]] * l3
            pix = (py.astype(int)) * Wp + px.astype(int)
            o = np.lexsort((-z, pix)); pix, z, rep, l1, l2 = pix[o], z[o], rep[o], l1[o], l2[o]
            first = np.r_[True, pix[1:] != pix[:-1]]
            pix, z, rep, l1, l2 = pix[first], z[first], rep[first], l1[first], l2[first]
            win = z > zbuf[pix]
            pix = pix[win]; zbuf[pix] = z[win]; tid[pix] = rep[win] + tb; bary[pix] = np.c_[l1[win], l2[win]]
    alb = np.zeros((Wp * Hp, 3)); nrm = np.zeros((Wp * Hp, 3)); cov = tid >= 0
    for mi, m in enumerate(meshes):
        tb = tri_base[mi]; sel = np.nonzero((tid >= tb) & (tid < tb + len(m.I)))[0]
        if not len(sel): continue
        t = tid[sel] - tb; l1, l2 = bary[sel, 0], bary[sel, 1]; l3 = 1 - l1 - l2
        I = m.I[t]
        def interp(A): return A[I[:, 0]] * l1[:, None] + A[I[:, 1]] * l2[:, None] + A[I[:, 2]] * l3[:, None]
        tex, wrap, cut = texs[mats[mi]]
        uvs = interp(m.UV)
        rgb = srgb2lin(_sample(tex, uvs, wrap)[:, :3])
        col = interp(m.COL) if getattr(m, "COL", None) is not None else 1.0
        alb[sel] = rgb * col
        n = _nrm(interp(m.N)) @ R.T
        tri = (m.P[I[:, 1]] - m.P[I[:, 0]]); tri2 = (m.P[I[:, 2]] - m.P[I[:, 0]])
        fz = (np.cross(tri, tri2) @ R.T)[:, 2]
        n = np.where((fz < 0)[:, None], -n, n)        # back face seen: the renderer flips the normal
        nrm[sel] = n
    return alb.reshape(Hp, Wp, 3), cov.reshape(Hp, Wp).astype(float), nrm.reshape(Hp, Wp, 3)


def bake_impostors(out, group, ss=4):
    ppm, cells = imp_layout(group)
    BC = np.zeros((IMP_ATLAS, IMP_ATLAS, 3)); AL = np.zeros((IMP_ATLAS, IMP_ATLAS)); NM = np.zeros((IMP_ATLAS, IMP_ATLAS, 3)); NM[..., 2] = 1
    cache = {}
    def tex_for(mat):
        if mat in cache: return cache[mat]
        Md = MATS[mat]; T = _load_tex(Md["bc"])
        if Md.get("mask"):
            mp = _mips(T, 3); cache[mat] = (mp[2], False, Md["mask"])
        else:
            mp = _mips(T, 6); cache[mat] = (mp[5], True, None)
        return cache[mat]
    for aid in IMP_GROUPS[group]:
        W, Ht, yq = imp_frame(aid)
        ms = [m for m in lod0_meshes(aid) if not (m.node or "").startswith("BreakCap")]
        mats = [m.mat for m in ms]; texs = {mt: tex_for(mt) for mt in set(mats)}
        for k in range(4):
            x0, y0, cw, ch = cells[(aid, k)]
            if k < 3:
                th = D(IMP_YAWS[k]); dv = np.array([math.sin(th), 0, math.cos(th)]); rv = np.array([math.cos(th), 0, -math.sin(th)])
                R = np.array([rv, [0, 1.0, 0], dv]); ox, oy = -W, Ht
            else:
                R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]); ox, oy = -W, W
            res = (cw * ss, ch * ss)
            sx = res[0] / (2 * W); sy = res[1] / (Ht if k < 3 else 2 * W)
            alb, cov, nrm = raster_view(ms, R, ox, oy, sx, sy, res, texs, mats)
            # downsample ss x ss: coverage fraction, mean albedo / normal of covered samples
            def ds(A): return A.reshape(ch, ss, cw, ss, *A.shape[2:]).sum((1, 3))
            c = ds(cov); a = ds(alb * cov[..., None]) / np.maximum(c, 1e-6)[..., None]
            n = _nrm(ds(nrm * cov[..., None]) + 1e-9)
            cf = c / ss ** 2
            al = sstep(0.28, 0.62, blur_clamp(cf, 0.6))             # slightly fattened: survives mips without thinning out
            BC[y0:y0 + ch, x0:x0 + cw] = a; AL[y0:y0 + ch, x0:x0 + cw] = al
            NM[y0:y0 + ch, x0:x0 + cw] = np.where((cf > 0)[..., None], n, np.array([0, 0, 1.0]))
    rgba = push_pull(np.dstack([lin2srgb(BC), AL]))
    nm = push_pull(np.dstack([NM * 0.5 + 0.5, AL]))
    near = sstep(0.0, 0.02, blur_clamp(AL, 3.0))[..., None]          # bleed a few texels, flat beyond (smaller file)
    nm[..., :3] = nm[..., :3] * near + np.array([0.5, 0.5, 1.0]) * (1 - near)
    pre = "T_PineLob" if group == "lob" else "T_PineLong"
    return [save_img(out, f"{pre}_Imp_BC.png", rgba[..., :3], rgba[..., 3]), save_img(out, f"{pre}_Imp_N.jpg", nm[..., :3], q=88)]


def make_textures(out):
    TEX_DIR[0] = out
    for c in (_SPRITE_CACHE, _MODELS, _LOD0, _LAYOUT): c.clear()
    files = []
    files += write_bark(out, "T_PineLob_Bark", bark_loblolly, 2.0)
    files += write_bark(out, "T_PineLong_Bark", bark_longleaf, 2.0)
    files += write_bark(out, "T_PineDead_Bark", bark_dead, 2.0)
    for sp, nm in (("lob", "T_PineLob_Needles_BC.png"), ("long", "T_PineLong_Needles_BC.png")):
        A, _ = paint_needle_atlas(sp); files.append(save_img(out, nm, A[..., :3], A[..., 3]))
    A = paint_wood_atlas(); files.append(save_img(out, "T_PineDead_Wood_BC.png", A[..., :3], A[..., 3]))
    for c in (_SPRITE_CACHE, _MODELS, _LOD0, _LAYOUT): c.clear()
    for g in IMP_GROUPS: files += bake_impostors(out, g)
    return files


# =================================================================== Pine_Longleaf_GrassStage (understory tier)
GRASS_H = 0.85

def build_grass(q):
    """Fountain of long needles from a ground-level bud, no visible stem. LOD0 ~300 tris, LOD3 a 4-triangle cross card."""
    SP = sprites("long"); rng = _rng(907)
    mat = "M_PineLong_Needles"; cards = []
    up = np.array([0, 1.0, 0])
    if q == 3:
        (x, y, w, h) = SP["grass"]["rect"]; ax, ay = SP["grass"]["anchor"]; ppm = SP["grass"]["ppm"] / 0.78
        P, N, UV, I, Wn = [], [], [], [], []
        for k, a in enumerate((0.3, 0.3 + math.pi / 2)):
            r = np.array([math.cos(a), 0, math.sin(a)]); nrm = np.cross(r, up)
            n0 = len(P)
            for (px, py) in ((0, h), (w, h), (w, 0), (0, 0)):
                X = (px - ax) / ppm; Y = (ay - py) / ppm
                P.append(r * X + up * Y); N.append(_nrm(nrm * 0.3 + up * 0.5 + r * X * 0.8)); UV.append(((x + px) / 1024, (y + py) / 1024))
                Wn.append((min(1, max(Y, 0) / GRASS_H) ** 2 * 0.6, k * 0.5, min(1, max(Y, 0) / GRASS_H), 1.0))
            I += [(n0, n0 + 1, n0 + 2), (n0, n0 + 2, n0 + 3)]
        m = Mesh(np.array(P), np.array(N), np.array(UV), np.array(I), mat); fix_winding(m)
        m.WIND = np.clip(np.array(Wn), 0, 1); m.COL = np.tile([0.85, 0.88, 0.82], (len(P), 1))
        m.extras = {"wind": {"height": GRASS_H, "crown_radius": 0.55, "stiffness": 0.2}, "lod_distances_m": [0, 15, 35, 70]}
        return [m], []
    nf = (56, 18, 0)[q]; ng = (6, 3, 3)[q]
    for k in range(nf):
        a = k / max(nf, 1) * 2 * math.pi + rng.normal(0, 0.12)
        r = np.array([math.cos(a), 0, math.sin(a)])
        tilt = D(rng.uniform(-5, 25))
        upk = _nrm(up * math.cos(tilt) + r * math.sin(tilt))
        cards.append(Card("fount", r * rng.uniform(0.0, 0.03) + up * 0.01, upk, np.cross(r, upk), rng.uniform(0.85, 1.3) * (1.25 if q else 1.0), 0, rng.random()))
    for k in range(ng):
        a = k * math.pi / ng + rng.normal(0, 0.1)
        r = np.array([math.cos(a), 0, math.sin(a)])
        cards.append(Card("grass", up * 0.0, up, np.cross(r, up), rng.uniform(0.62, 0.72), 0, rng.random()))
    if q == 0:
        cards.append(Card("bud", up * 0.16, np.array([0, 0, -1.0]), up, 0.55, 0, 0.5))
        cards.append(Card("bud", up * 0.09, np.array([1.0, 0, 0]), up, 0.75, 0, 0.3))
    Pf, Nf, UVf, If, Wf, Cf = [], [], [], [], [], []; n0 = 0
    for cd in cards:
        P, cn, UV, I, B = card_geom(cd, SP)
        hn = _nrm(P - np.array([0, -0.15, 0]))
        if np.dot(hn.mean(0), cn) < 0: I = I[:, ::-1]; cn = -cn
        N = _nrm(0.7 * hn + 0.3 * cn)
        yy = np.clip(P[:, 1] / GRASS_H, 0, 1)
        W = wind_rows(len(P), yy ** 2 * 0.6, cd.G, np.maximum(B, yy), 1.0)
        ao = 0.5 + 0.5 * sstep(0.0, 0.7, yy + 0.4 * np.hypot(P[:, 0], P[:, 2]))
        C = np.array([0.36, 0.42, 0.44]) * (1 - ao[:, None]) + np.array([0.98, 1.0, 0.86]) * ao[:, None]
        Pf.append(P); Nf.append(N); UVf.append(UV); If.append(I + n0); Wf.append(W); Cf.append(C); n0 += len(P)
    m = Mesh(np.vstack(Pf), np.vstack(Nf), np.vstack(UVf), np.vstack(If), mat)
    m.WIND = np.vstack(Wf); m.COL = np.clip(np.vstack(Cf), 0.3, 1)
    m.extras = {"wind": {"height": GRASS_H, "crown_radius": 0.55, "stiffness": 0.2}, "lod_distances_m": [0, 15, 35, 70]}
    return [m], []


# =================================================================== Log_Pine_Fallen
LOG_L = 9.2

def _log_model():
    if "log" in _MODELS: return _MODELS["log"]
    rng = _rng(555)
    xs = np.linspace(-LOG_L / 2, LOG_L / 2, 24)
    t = (xs + LOG_L / 2) / LOG_L
    r = 0.22 * (1 - 0.32 * t) * (1 + 0.25 * np.exp(-t / 0.06))
    sink = 0.42                                   # fraction of the radius below ground
    y = r * (1 - 2 * sink) + 0.04 * np.sin(t * 3.0) - 0.02
    z = 0.12 * np.sin(t * 2.2 + 0.5) - 0.06
    path = np.c_[xs, y, z]
    stubs = []
    for k in range(6):
        tt = rng.uniform(0.15, 0.85); a = rng.uniform(-1.9, 1.9)      # around the top (0 = up)
        L = rng.uniform(0.12, 0.55)
        stubs.append((tt, a, L, rng.uniform(0.025, 0.05)))
    _MODELS["log"] = (path, r, stubs)
    return _MODELS["log"]

def build_log(q):
    path, r, stubs = _log_model(); rng = _rng(556 + q)
    bark, wood = "M_PineDead_Bark", "M_PineDead_Wood"
    acc = {}
    def A(mat): return acc.setdefault(mat, Acc())
    sides = (12, 8, 6, 5)[q]
    idx = {0: np.arange(len(path)), 1: np.arange(0, len(path), 2), 2: np.arange(0, len(path), 5), 3: np.array([0, len(path) - 1])}[q]
    idx = np.unique(np.r_[idx, len(path) - 1])
    pth, rad = path[idx], r[idx]
    ph = rng.random(2) * 6.28
    def rmul(i, th):
        return 1 + 0.04 * np.sin(th * 5 + pth[i, 0] * 1.3 + ph[0]) + 0.03 * np.sin(th * 9 + pth[i, 0] * 2.9 + ph[1])
    P, N, UV, I, RI, s = tube(pth, rad, sides, uwrap=1, v0=0.3, rmul=rmul if q < 2 else None)
    A(bark).add(P, N, UV, I, wind_rows(len(P), 0, 0, 0, 0), 2)
    ring = lambda k: P[k * (sides + 1):(k + 1) * (sides + 1)]
    tfr, U_, V_ = ring_frames(pth)
    if q < 3:
        # butt end: weathered end grain, broken end: long splinters
        Pc, Nc, UVc, Ic = cap_geom(pth[0], tfr[0], U_[0], V_[0], ring(0), -1, WOOD_RECT["weathered"], _rng(7), atlas=512, splinter=0.04,
                                   nrings=(4, 3, 2)[q])
        A(wood).add(Pc, Nc, UVc, Ic, wind_rows(len(Pc), 0, 0, 0, 0), 4)
        Pc, Nc, UVc, Ic = cap_geom(pth[-1], tfr[-1], U_[-1], V_[-1], ring(len(pth) - 1), 1, WOOD_RECT["weathered"], _rng(8), atlas=512,
                                   splinter=(0.55, 0.4, 0.25)[q], nrings=(4, 3, 2)[q])
        A(wood).add(Pc, Nc, UVc, Ic, wind_rows(len(Pc), 0, 0, 0, 0), 4)
    else:
        for k, sg in ((0, -1), (len(pth) - 1, 1)):
            c = pth[k]; rr = ring(k)[:-1]; n0 = len(rr)
            Pc = np.vstack([rr, c]); Ic = np.array([(j, (j + 1) % n0, n0) for j in range(n0)])
            m_ = Mesh(Pc, np.tile(tfr[k] * sg, (len(Pc), 1)), np.full((len(Pc), 2), 0.6), Ic, wood); fix_winding(m_)
            A(wood).add(m_.P, m_.N, np.tile([0.75, 0.25], (len(Pc), 1)), m_.I, wind_rows(len(Pc), 0, 0, 0, 0), 4)
    # stub branches (broken)
    if q < 2:
        for (tt, a, L, rb) in stubs:
            i = int(tt * (len(path) - 1)); c = path[i]; rr = r[i]
            d = _nrm(np.array([0.25, math.cos(a), math.sin(a)]))
            sp_ = np.array([c + d * rr * 0.5, c + d * (rr + L * 0.5), c + d * (rr + L)])
            Pb, Nb, UVb, Ib, RIb, sb = tube(sp_, np.array([rb * 1.4, rb, rb * 0.8]), (6, 4)[q], uwrap=1, v0=rng.random())
            A(bark).add(Pb, Nb, UVb, Ib, wind_rows(len(Pb), 0, 0, 0, 0), 2)
            if q == 0:
                tf2, U2, V2 = ring_frames(sp_)
                Pc, Nc, UVc, Ic = cap_geom(sp_[-1], tf2[-1], U2[-1], V2[-1], Pb[2 * 7:3 * 7], 1, WOOD_RECT["weathered"], _rng(int(L * 1e4)),
                                           atlas=512, splinter=0.05, nrings=2)
                A(wood).add(Pc, Nc, UVc, Ic, wind_rows(len(Pc), 0, 0, 0, 0), 4)
    # moss: shell patches on the ground side (decal-like, alpha-cut moss region of the wood atlas)
    if q < 2:
        x0, y0, w, h = WOOD_RECT["moss"]
        for k in range((5, 3)[q]):
            i0 = int(rng.integers(1, len(path) - 5)); i1 = i0 + 3
            th0 = rng.uniform(-0.4, 0.4) + (math.pi * 0.5 if k % 2 else -math.pi * 0.5)
            span = rng.uniform(0.9, 1.4)
            ths = np.linspace(th0 - span / 2, th0 + span / 2, 4)
            tf3, U3, V3 = ring_frames(path)
            Pm, UVm = [], []
            for a_i, ii in enumerate(range(i0, i1 + 1)):
                for b_i, th in enumerate(ths):
                    d = math.cos(th) * U3[ii] + math.sin(th) * V3[ii]
                    Pm.append(path[ii] + d * (r[ii] * 1.03 + 0.008)); UVm.append(((x0 + b_i / 3 * w) / 512, (y0 + a_i / 3 * h) / 512))
            Pm = np.array(Pm); UVm = np.array(UVm)
            Im = []
            for a_i in range(3):
                for b_i in range(3):
                    p0 = a_i * 4 + b_i; Im += [(p0, p0 + 1, p0 + 5), (p0, p0 + 5, p0 + 4)]
            Im = np.array(Im)
            cen = np.repeat(path[i0:i1 + 1], 4, axis=0)
            Nm = _nrm(Pm - cen)
            tri = Pm[Im]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            if np.sum(np.einsum("ij,ij->i", fn, Nm[Im[:, 0]])) < 0: Im = Im[:, ::-1]
            A(wood).add(Pm, Nm, UVm, Im, wind_rows(len(Pm), 0, 0, 0, 0), 6)
    meshes = []
    for mat, ac in acc.items():
        P, N, UV, W, I, TAG, AUX = ac.arrays()
        gy = np.clip((P[:, 1] + 0.05) / 0.3, 0, 1)            # contact with the ground: darker, mossy green
        side = np.clip(-N[:, 1], 0, 1)
        col = np.ones((len(P), 3)) * (0.62 + 0.38 * gy)[:, None]
        green = (1 - gy)[:, None] * 0.6 + side[:, None] * 0.2
        col = col * (1 - green * np.array([0.35, 0.12, 0.45]))
        col = np.where((TAG == 6)[:, None], np.array([0.70, 0.72, 0.62]), col)
        m = Mesh(P, N, UV, I, mat); m.COL = np.clip(col, 0.3, 1.0); m.WIND = W
        meshes.append(m)
    meshes[0].extras = {"wind": {"height": 0.0, "crown_radius": 0.0, "stiffness": 1.0}, "lod_distances_m": [0, 20, 45, 100]}
    hulls = []
    if q == 0:
        for a, b in ((0, 8), (8, 16), (16, len(path) - 1)):
            pts = []
            for k in range(a, b + 1):
                th = np.linspace(0, 2 * math.pi, 8, endpoint=False)
                tf_, U4, V4 = ring_frames(path)
                pts += list(path[k] + (np.cos(th)[:, None] * U4[k] + np.sin(th)[:, None] * V4[k]) * r[k])
            hulls.append(chull(np.array(pts)))
    return meshes, hulls


REG["Pine_Longleaf_GrassStage"] = (lambda q: build_grass(q), CAT, 4, "ground (terrain); instanced understory",
                                   "Longleaf pine seedling in the grass stage, about 0.8 m tall: a dense stemless fountain of "
                                   "30-45 cm needles around a white bud at ground level. Cards only; LOD0-2 + cross-card LOD3; wind data.")
REG["Log_Pine_Fallen"] = (lambda q: build_log(q), CAT, 4, "ground (terrain); partly sunk",
                          "Fallen pine log, about 9.5 m long and 45 cm across: partly sunk into the ground, peeling grey bark "
                          "over silvery wood, splintered broken end, short stub branches, moss on the ground side. "
                          "No wind, not breakable; 3 convex hulls along the log.")
AO = {k: dict(off=True) for k in REG}

"""Procedural, tileable PBR textures for the living room set (numpy + Pillow).
Base colors are sRGB JPEG, normal maps are OpenGL/glTF convention (+Y up) JPEG,
alpha textures are PNG. Grayscale 'tint' textures (weave, velvet, knit, leather, speckle) are
colored per material through baseColorFactor, so one texture serves many materials.
*_ORM maps pack R occlusion, G roughness multiplier, B metalness (glTF metallicRoughness).
Large surfaces avoid features at the tile period (high-passed albedo, per-piece layouts) so the
repeat does not read across a room. Wood grain runs along V; stone courses along U."""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFile
ImageFile.MAXBLOCK = 1 << 25

RNG = np.random.default_rng

def noise(h, w, beta=2.0, sx=1.0, sy=1.0, seed=0, band=None):
    """Tileable FFT noise, zero mean unit std. sx/sy > 1 suppress variation along x/y
    (sy large -> streaks running along y). band=(f0, bw) gives band-pass noise."""
    F = np.fft.fft2(RNG(seed).standard_normal((h, w)))
    ky = np.fft.fftfreq(h)[:, None] * h / max(h, w) * sy
    kx = np.fft.fftfreq(w)[None, :] * w / max(h, w) * sx
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    if band: F *= np.exp(-((k * max(h, w) - band[0]) / band[1]) ** 2)
    else: F /= k ** beta
    F[0, 0] = 0
    r = np.real(np.fft.ifft2(F)); return (r - r.mean()) / (r.std() + 1e-12)

def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def lerp(a, b, t): return a + (b - a) * t[..., None]

def C(*rgb): return np.array(rgb, float) / 255.0

def normal_map(hgt, strength):
    dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    n = np.dstack([-dx * strength, dy * strength, np.ones_like(hgt)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5

def save(out, name, arr, q=88, alpha=None, size=None):
    a = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    if alpha is not None:
        img = Image.fromarray(np.dstack([a, (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)]), "RGBA")
    else:
        img = Image.fromarray(a, "RGB")
    if size: img = img.resize(size, Image.LANCZOS)
    path = os.path.join(out, name)
    if name.endswith(".png"): img.save(path, optimize=True)
    else: img.save(path, quality=q, optimize=True, subsampling=0 if "_N" in name else 2)
    return name

# ---------------------------------------------------------------- wood
def wood_field(h, w, K, warp_amp, phase=None, seed=0):
    x = np.arange(w)[None, :] / w
    warp = noise(h, w, 3.0, sx=1.0, sy=3.0, seed=seed)
    ph = 0 if phase is None else phase
    ring = 0.5 + 0.5 * np.cos(2 * np.pi * (K * x + warp_amp * warp + ph))
    late = ring ** 6
    streak = noise(h, w, 1.2, sx=1.0, sy=24.0, seed=seed + 1)
    pores = np.clip(noise(h, w, 0.6, sx=1.0, sy=14.0, seed=seed + 2) - 2.2, 0, None)
    tone = noise(h, w, 3.2, sx=1.0, sy=2.0, seed=seed + 3)
    return late, streak, pores, tone

# ---------------------------------------------------------------- shared helpers (surfaces)
def worley(n, g, seed=0, jitter=0.9):
    """Tileable Worley noise on an n x n image with g x g cells: returns F1, F2 in cell units
    and the integer id of the nearest feature point."""
    rng = RNG(seed); pts = (rng.uniform(0.5 - jitter / 2, 0.5 + jitter / 2, (g, g, 2))).astype(np.float32)
    ids = rng.permutation(g * g).reshape(g, g)
    c = (np.arange(n, dtype=np.float32) + 0.5) * g / n
    Y, X = np.meshgrid(c, c, indexing="ij"); iy, ix = np.floor(Y).astype(int), np.floor(X).astype(int)
    f1 = np.full((n, n), 9.0, np.float32); f2 = np.full((n, n), 9.0, np.float32); fid = np.zeros((n, n), int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy, cx = iy + dy, ix + dx; wy, wx = cy % g, cx % g
            py = cy + pts[wy, wx, 0]; px = cx + pts[wy, wx, 1]
            d = np.sqrt((Y - py) ** 2 + (X - px) ** 2)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d)); fid = np.where(closer, ids[wy, wx], fid); f1 = np.where(closer, d, f1)
    return f1, f2, fid

def hp(a, k0, n=None):
    """High-pass a tileable field: remove wavelengths longer than 1/k0 of the tile (soft cut)."""
    h, w = a.shape; F = np.fft.fft2(a)
    ky = np.fft.fftfreq(h)[:, None] * h; kx = np.fft.fftfreq(w)[None, :] * w; k = np.sqrt(kx ** 2 + ky ** 2)
    F *= 1 - np.exp(-(k / k0) ** 2)
    r = np.real(np.fft.ifft2(F)); return r / (r.std() + 1e-12)

def blur_wrap(a, sigma):
    """Tileable gaussian blur (FFT)."""
    h, w = a.shape; ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.fftfreq(w)[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))))

def nmap(hgt_px, strength=1.0):
    """Normal map from a height field in PIXEL units (slope 1 = 45 degrees)."""
    return normal_map(hgt_px, strength)

def orm(occ, rough, metal):
    """Pack an ORM texture: R occlusion, G roughness multiplier, B metalness (glTF metallicRoughness)."""
    s = np.broadcast_shapes(np.shape(occ), np.shape(rough), np.shape(metal))
    return np.dstack([np.broadcast_to(occ, s), np.broadcast_to(rough, s), np.broadcast_to(metal, s)])

def scratch_field(n, count, seed, lmin, lmax, width=1, curved=0.0, along=None):
    """Tileable thin random scratches (0..1). along=angle in rad biases directions."""
    rng = RNG(seed); im = Image.new("L", (3 * n, 3 * n), 0); d = ImageDraw.Draw(im)
    for _ in range(count):
        x, y = rng.uniform(0, n, 2); L = rng.uniform(lmin, lmax)
        a = rng.uniform(0, np.pi) if along is None else along + rng.normal(0, 0.25)
        k = rng.normal(0, curved); v = int(rng.uniform(80, 255)); pts = []
        for t in np.linspace(-0.5, 0.5, 8):
            aa = a + k * t; pts.append((x + t * L * np.cos(aa), y + t * L * np.sin(aa)))
        for ox in (0, n, 2 * n):
            for oy in (0, n, 2 * n):
                d.line([(px + ox, py + oy) for px, py in pts], fill=v, width=width)
    a = np.asarray(im, np.float32)[n:2 * n, n:2 * n] / 255.0
    acc = np.zeros((n, n), np.float32)
    for ox in (0, n, 2 * n):
        for oy in (0, n, 2 * n):
            acc = np.maximum(acc, np.asarray(im, np.float32)[oy:oy + n, ox:ox + n] / 255.0)
    return acc

def board_grain(X, Y, kind, xc, d0, drift, per, ph, spacing, warp, wobble):
    """Ring number for wood boards. X across the board, Y along it (metres, local).
    kind 0 = flat-sawn: rings of a log cut off-centre (distance d0 from the pith) drift by
    `drift` (integer) rings per `per` metres along the board, giving nested cathedral arches
    that all point the same way and still tile along Y. kind 1 = rift/quarter: straight lines."""
    flat = np.sqrt((X - xc) ** 2 + (d0 + wobble) ** 2) / spacing + drift * (Y / per + ph)
    straight = ((X - xc) + 0.35 * wobble) / spacing + 0.3 * np.sin(2 * np.pi * (Y / per + ph))
    return np.where(kind == 0, flat, straight) + warp

def ring_hash(ri, seed):
    """Per-ring random 0..1 (growth years differ in width and contrast)."""
    v = np.sin(ri * 12.9898 + seed * 78.233) * 43758.5453
    return v - np.floor(v)

# ---------------------------------------------------------------- walnut (0.8 m tile, glued-up boards)
def tex_walnut(out, n=1024, T=0.8):
    """Glued-up American black walnut panel under satin lacquer: 6 boards across the tile, mostly
    rift/straight grain with two gently figured flat-sawn boards (wide, low cathedrals), low ring
    contrast, chocolate heartwood with grey-violet undertones and long darker streaks. Pores are
    fine elongated scratches along the grain (1 px wide, 5-25 mm long) at low contrast, not specks.
    Grain runs along V. Board joints are colour changes only (no groove)."""
    rng = RNG(11); px = T / n
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    widths = np.array([0.15, 0.12, 0.14, 0.13, 0.11, 0.15]); widths *= T / widths.sum()
    edges = np.r_[0, np.cumsum(widths)] / px
    bid = np.clip(np.searchsorted(edges, xx + 0.5, side="right") - 1, 0, len(widths) - 1)
    nb = len(widths)
    kind = np.array([1, 0, 1, 1, 0, 1])
    xc = np.array([rng.uniform(0.3, 0.7) * w for w in widths]); d0 = rng.uniform(0.09, 0.14, nb)
    amp = rng.integers(4, 8, nb) * np.sign(rng.uniform(-1, 1, nb))
    per = np.full(nb, T); ph = rng.uniform(0, 1, nb); sp = rng.uniform(0.003, 0.0045, nb)
    tone = np.array([0.02, -0.04, 0.0, 0.04, -0.02, 0.03]); hue = rng.normal(0, 1, nb)
    X = (xx + 0.5) * px - edges[bid] * px; Y = (yy + 0.5) * px
    warp = 0.9 * noise(n, n, 2.6, sx=1, sy=4, seed=12) + 0.4 * noise(n, n, 2.4, sx=1, sy=0.5, seed=18)
    wob = 0.004 * noise(n, n, 2.8, sx=1, sy=2, seed=13)
    r = board_grain(X, Y, kind[bid], xc[bid], d0[bid], amp[bid], per[bid], ph[bid], sp[bid], warp, wob)
    f = r - np.floor(r); hr = ring_hash(np.floor(r), 3)
    lw = 0.45 + 0.3 * hr
    late = ss(lw, lw + 0.35, f) * (1 - ss(0.9, 1.0, f)) * (0.4 + 0.7 * ring_hash(np.floor(r), 5))
    streak = noise(n, n, 1.2, sx=1, sy=50, seed=14)              # long colour streaks along the grain
    broad = noise(n, n, 3.0, sx=1, sy=8, seed=15)
    # pores: very elongated high-frequency field, thresholded -> thin dashes along V
    pn = noise(n, n, 0.0, sx=1, sy=90, seed=16)
    gate = ss(0.2, 1.0, noise(n, n, 1.0, sx=1, sy=6, seed=19))  # pores cluster in bands
    pores = np.clip((pn - 1.6) / 0.9, 0, 1) * (0.35 + 0.65 * gate)
    t = 0.50 + 0.18 * late + 0.08 * streak + 0.03 * broad - tone[bid] * 1.2
    t = np.clip(t, 0, 1)
    light, dark = C(124, 90, 68), C(56, 40, 34)
    col = lerp(light, dark, t)
    col *= (1 + 0.02 * hue[bid])[..., None]
    violet = np.clip(0.5 + 0.5 * noise(n, n, 2.0, sx=1, sy=10, seed=17), 0, 1) * ss(0.45, 0.8, t)
    col = lerp(col, col.mean(-1, keepdims=True) * np.array([1.0, 0.92, 0.96]), 0.35 * violet)   # grey-violet in dark streaks
    col *= (1 - 0.16 * pores)[..., None]
    hgt = (-0.06 * late - 0.25 * pores + 0.04 * broad)   # px units: lacquer hides most relief
    return [save(out, "T_Walnut_BC.jpg", col), save(out, "T_Walnut_N.jpg", nmap(hgt, 1.0), q=85)]

# ---------------------------------------------------------------- oak strip floor (2 m tile)
def _strip_layout(rng, cols, n, lmin, lmax, gap_min):
    """Random end joints per column (cyclic, px), keeping joints of neighbour columns apart."""
    J = []
    for c in range(cols):
        for _ in range(2000):
            k = rng.integers(2, 5); s0 = rng.uniform(0, n)
            L = rng.uniform(lmin, lmax, k); L = L / L.sum() * n
            if L.min() < lmin * 0.8 or L.max() > lmax * 1.15: continue
            j = np.sort((s0 + np.cumsum(L)) % n)
            ok = True
            for nb in ([J[-1]] if J else []) + ([J[0]] if c == cols - 1 else []):
                dd = np.abs(j[:, None] - nb[None, :]); dd = np.minimum(dd, n - dd)
                if dd.min() < gap_min: ok = False; break
            if ok: break
        J.append(j)
    return J

def tex_oak_floor(out, n=2048, T=2.0):
    """2 x 2 m tile of period (1950s-60s) 2 1/4-inch white-oak strip flooring (35 strips of 57 mm), random
    lengths 0.35-1.3 m with no H-joints, eased (micro-bevelled) edges, satin finish.
    Per-strip tone mixes a random draw with a 2 m macro field so neighbours correlate like
    real batches; no single strip is an outlier (keeps the 2 m repeat from reading)."""
    rng = RNG(21); cols = 35; pw = n / cols; mm = T * 1000 / n       # 35 strips = 57 mm (2 1/4 in) face
    yy, xx = np.mgrid[0:n, 0:n]
    ci = np.floor((xx + 0.5) / pw).astype(int); xin = (xx + 0.5) - ci * pw   # px across the strip
    J = _strip_layout(rng, cols, n, 0.35 * n / T, 1.3 * n / T, 0.15 * n / T)
    kmax = max(len(j) for j in J)
    Jarr = np.full((cols, kmax), 1e9); Kc = np.array([len(j) for j in J])
    for c, j in enumerate(J): Jarr[c, :len(j)] = j
    jc = Jarr[ci]                                                   # (n, n, kmax)
    cnt = (yy[..., None] >= jc).sum(-1)
    seg = cnt % Kc[ci]
    start = np.take_along_axis(jc, ((seg - 1) % Kc[ci])[..., None], -1)[..., 0]
    Yl = ((yy - start) % n) * mm / 1000.0                            # metres from strip start
    dj = np.abs(yy[..., None] - jc); dj = np.where(jc > 1e8, 1e9, np.minimum(dj, n - dj)).min(-1)
    del jc
    sid = ci * kmax + seg; ns = cols * kmax
    mac = noise(n // 32, n // 32, 3.0, seed=22)                       # 2 m macro field, averaged per strip
    macro_px = np.kron(mac, np.ones((32, 32)))
    macro = np.bincount(sid.ravel(), macro_px.ravel(), ns) / np.maximum(np.bincount(sid.ravel(), minlength=ns), 1)
    macro /= macro[np.bincount(sid.ravel(), minlength=ns) > 0].std()
    tone = np.clip(0.75 * rng.normal(0, 1, ns) + 0.35 * macro, -1.8, 1.8)
    warm = rng.normal(0, 1, ns)
    kind = (rng.uniform(0, 1, ns) < 0.35).astype(int)              # 35% rift / quartered
    fleck = (kind == 1) & (rng.uniform(0, 1, ns) < 0.5)
    X = xin * mm / 1000.0
    warp = 1.0 * noise(n, n, 2.4, sx=1, sy=3, seed=23) + 1.6 * noise(n, n, 2.3, sx=1, sy=0.4, seed=31)
    wob = 0.004 * noise(n, n, 2.8, sx=1, sy=2, seed=24)
    r = board_grain(X, Yl, kind[sid], rng.uniform(-0.03, 0.09, ns)[sid], rng.uniform(0.02, 0.07, ns)[sid],
                    (rng.integers(14, 40, ns) * np.sign(rng.uniform(-1, 1, ns)))[sid], np.full(ns, T)[sid], rng.uniform(0, 1, ns)[sid],
                    rng.uniform(0.003, 0.005, ns)[sid], warp, wob)
    f = r - np.floor(r); hr = ring_hash(np.floor(r), 7)
    early = np.exp(-((f - 0.1) / (0.06 + 0.06 * hr)) ** 2) * (0.35 + 0.8 * ring_hash(np.floor(r), 9))  # earlywood pore band
    late = ss(0.5, 0.9, f) * (0.5 + 0.5 * hr)
    pore_n = noise(n, n, 0.2, sx=1, sy=12, seed=25)
    pores = np.clip((pore_n - 1.3) / 1.2, 0, 1) * (0.35 + 1.0 * early)
    # medullary ray flecks on quartered strips: short lighter satin flakes across the grain
    fl = noise(n, n, 0.6, sx=8, sy=1, seed=26)
    flecks = np.clip((fl - 1.6) / 0.8, 0, 1) * fleck[sid]
    streak = noise(n, n, 1.4, sx=1, sy=30, seed=27)
    t = 0.46 + 0.26 * early + 0.08 * late + 0.06 * streak + 0.07 * tone[sid]
    light, dark = C(196, 158, 112), C(132, 98, 64)
    col = lerp(light, dark, np.clip(t, 0, 1))
    col *= (1 + 0.018 * warm[sid])[..., None] * np.array([1.0, 0.995, 0.985]) ** warm[sid][..., None]
    col = lerp(col, col * 1.07, flecks * 0.7)
    col *= (1 - 0.22 * pores)[..., None]
    # eased edges (1.6 mm) and hairline gaps
    de = np.minimum(xin, pw - xin)                                   # px from long edge
    dd = np.minimum(de, dj + 0.5)
    bev_w = 1.6 / mm
    bev = np.clip(1 - dd / bev_w, 0, 1)
    gap = np.clip(1 - dd / 0.9, 0, 1)
    col *= (1 - 0.16 * bev - 0.45 * gap)[..., None]
    hgt_mm = -0.7 * bev ** 2 - 0.6 * gap - 0.02 * pores - 0.01 * early + 0.004 * noise(n, n, 2.0, seed=28)
    nrm = nmap(hgt_mm / mm, 1.0)
    # ORM (1024): R cavity, G roughness multiplier (factor 0.5 -> 0.30 .. 0.50), B 0
    h2 = n // 2
    r_strip = 0.80 + 0.05 * rng.normal(0, 1, ns)[sid] - 0.08 * flecks
    wear = noise(n, n, 3.2, seed=29)                                # traffic dulling, low frequency
    scr = scratch_field(n, 900, 30, 20, 140, 1, curved=0.6)
    rough = np.clip(r_strip + 0.05 * wear + 0.10 * scr + 0.12 * bev + 0.2 * pores, 0.5, 1.0)
    occ = 1 - 0.45 * gap - 0.15 * bev
    O = orm(occ, rough, 0.0)
    O = np.asarray(Image.fromarray((np.clip(O, 0, 1) * 255).astype(np.uint8)).resize((h2, h2), Image.LANCZOS)) / 255.0
    return [save(out, "T_OakFloor_BC.jpg", col), save(out, "T_OakFloor_N.jpg", nrm, q=85), save(out, "T_OakFloor_ORM.jpg", O, q=90)]

# ---------------------------------------------------------------- stone / plaster
def _limestone(n, seed, T):
    """Honed limestone, tileable, no feature larger than ~10 cm so the repeat does not read:
    fine calcite grain, scattered shell fragments, tiny pits, faint bedding streaks along U."""
    px = T / n
    fine = noise(n, n, 0.3, seed=seed + 1)
    mott = hp(noise(n, n, 2.4, seed=seed), T / 0.25)                 # 2-25 cm mottling only
    bed = hp(noise(n, n, 1.6, sx=1, sy=0.12, seed=seed + 3), T / 0.3)    # thin streaks along U
    f1, f2, fid = worley(n, int(T / 0.012), seed + 4, 1.0)          # ~12 mm cells -> shell bits
    shell_on = (RNG(seed + 5).uniform(0, 1, fid.max() + 1) < 0.10)[fid]
    shell = shell_on * ss(0.32, 0.12, f1) * (0.6 + 0.4 * ss(0.0, 0.2, f2 - f1))
    pit_n = noise(n, n, 0.0, seed=seed + 6)
    pits = np.clip((pit_n - 3.2) / 0.6, 0, 1)
    grain = noise(n, n, 1.1, seed=seed + 7)
    t = 0.5 + 0.05 * mott + 0.025 * bed + 0.04 * fine + 0.045 * grain
    col = lerp(C(208, 194, 170), C(166, 150, 124), np.clip(t, 0, 1))
    col = lerp(col, col * np.array([1.07, 1.06, 1.03]), shell)
    dots = np.clip((noise(n, n, 0.4, seed=seed + 8) - 2.6) / 0.6, 0, 1)        # darker calcite/oolite specks 1-3 mm
    col *= (1 - 0.35 * pits - 0.12 * dots)[..., None]
    hgt = 0.06 * fine + 0.08 * shell - 0.9 * pits + 0.03 * mott     # px units, honed = flat
    return col, hgt, pits, shell

def tex_limestone(out, n=1024, T=1.2):
    col, hgt, pits, shell = _limestone(n, 31, T)
    col, hgt = col.transpose(1, 0, 2), hgt.T                               # bedding along V
    return [save(out, "T_Limestone_BC.jpg", col), save(out, "T_Limestone_N.jpg", nmap(hgt, 1.0), q=85)]

def tex_limestone_blocks(out, n=1024, T=1.8):
    """1.8 m tile of coursed ashlar: 6 courses of 0.3 m, random block lengths 0.35-0.8 m with
    joints staggered >= 12 cm from the course below, 5 mm recessed lime-mortar joints, per-block
    tone/hue, softened arrises with small chips. Covers the 1.7 m chimney breast face once across."""
    col, hgt, pits, shell = _limestone(n, 41, T)
    rng = RNG(42); px = T / n; mm = px * 1000
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    rows = 6; ch = n / rows
    row = np.minimum((yy // ch).astype(int), rows - 1)
    J = []
    for r in range(rows):
        for _ in range(4000):
            k = rng.integers(3, 5); L = rng.uniform(0.35, 0.8, k); L = L / L.sum() * T
            if L.min() < 0.33 or L.max() > 0.85: continue
            j = np.sort((rng.uniform(0, T) + np.cumsum(L)) % T) / px
            nbs = [J[-1]] if J else []
            if r == rows - 1: nbs.append(J[0])
            ok = all(np.min(np.minimum(np.abs(j[:, None] - b[None]), n - np.abs(j[:, None] - b[None]))) > 0.12 / px for b in nbs)
            if ok: break
        J.append(j)
    kmax = max(len(j) for j in J); Ja = np.full((rows, kmax), 1e9); Kr = np.array([len(j) for j in J])
    for r, j in enumerate(J): Ja[r, :len(j)] = j
    jr = Ja[row]
    cnt = (xx[..., None] >= jr).sum(-1); seg = cnt % Kr[row]
    dxj = np.abs(xx[..., None] - jr); dxj = np.where(jr > 1e8, 1e9, np.minimum(dxj, n - dxj)).min(-1)
    fy = yy - row * ch; dyj = np.minimum(fy + 0.5, ch - fy - 0.5)
    bid = row * kmax + seg; nbk = rows * kmax
    tone = rng.normal(0, 1, nbk); hue = rng.normal(0, 1, nbk)
    d = np.minimum(dxj, dyj) * mm                                        # mm to the nearest joint centre line
    jw = 2.5                                                             # half joint width (5 mm joint)
    chip_n = noise(n, n, 1.0, seed=43)
    edge = d - jw
    arris = ss(0.0, 3.0 + 2.5 * np.clip(chip_n, 0, None), edge)          # rounded / chipped arris 0..1
    joint = (edge <= 0).astype(float)
    col = col * (1 + 0.035 * tone[bid])[..., None] * (1 + 0.005 * hue[bid][..., None] * np.array([1, 0, -1.2]))
    mortar = C(200, 190, 172) * (1 + 0.04 * noise(n, n, 0.5, seed=44))[..., None]
    col = lerp(col, col * 0.9, (1 - arris) * (1 - joint))
    col = lerp(col, mortar * 0.88, joint)
    hgt_mm = hgt * mm - 3.0 * (1 - arris) - 1.2 * joint * (1 + 0.2 * noise(n, n, 0.3, seed=45))
    O = orm(1 - 0.4 * joint - 0.15 * (1 - arris), np.clip(0.94 + 0.06 * joint + 0.1 * pits, 0, 1), 0.0)
    return [save(out, "T_LimestoneBlocks_BC.jpg", col), save(out, "T_LimestoneBlocks_N.jpg", nmap(hgt_mm / mm, 1.0), q=85),
            save(out, "T_LimestoneBlocks_ORM.jpg", O, q=90, size=(512, 512))]

def tex_plaster(out, n=1024, T=1.0):
    """Skim-coat plaster under warm off-white matte paint. Everything below ~4 cycles per tile is
    removed so the 1 m repeat never shows as a blotch grid; life comes from roller stipple,
    faint trowel strokes (normal) and roller-lap sheen differences (ORM)."""
    stip = noise(n, n, 0.6, seed=53)                                   # roller stipple ~1 mm
    trow = hp(noise(n, n, 2.2, sx=1, sy=3, seed=52), 5)                # broad soft trowel strokes
    mid = hp(noise(n, n, 2.0, seed=51), 6)
    t = 0.5 + 0.010 * mid + 0.008 * trow + 0.012 * stip
    col = lerp(C(232, 226, 213), C(212, 204, 189), np.clip(t, 0, 1))
    hgt = 0.05 * stip + 0.9 * trow + 0.5 * mid                         # px units; trowel undulation is broad and shallow
    lap = hp(noise(n, n, 2.0, sx=0.25, sy=1, seed=54), 3)              # vertical roller laps (along V)
    rough = np.clip(0.94 + 0.03 * lap + 0.02 * stip, 0, 1)
    return [save(out, "T_Plaster_BC.jpg", col), save(out, "T_Plaster_N.jpg", nmap(hgt, 0.35), q=85),
            save(out, "T_Plaster_ORM.jpg", orm(1.0, rough, 0.0), q=90, size=(512, 512))]

# ---------------------------------------------------------------- textiles / leather (grayscale tints)
def tex_weave(out, n=1024, p=8):
    """Plain weave, 128 threads per tile, slubbed yarns (thickness varies along each thread),
    heathered fibres, slightly irregular thread spacing. Gray: tinted by baseColorFactor."""
    rng = RNG(61); yy, xx = np.mgrid[0:n, 0:n]
    wob_x = 0.8 * noise(n, n, 2.5, sx=1, sy=8, seed=63); wob_y = 0.8 * noise(n, n, 2.5, sx=8, sy=1, seed=64)
    X = xx + wob_x; Yv = yy + wob_y
    cx, cy = np.floor(X / p).astype(int) % (n // p), np.floor(Yv / p).astype(int) % (n // p)
    fx, fy = (X / p) % 1, (Yv / p) % 1
    warp_top = ((cx + cy) % 2) == 0
    slub_w = noise(n, n, 1.2, sx=12, sy=1, seed=65)                   # thickness along warp threads (vary along y)
    slub_f = noise(n, n, 1.2, sx=1, sy=12, seed=66)
    tw = np.sin(np.pi * np.clip((fx - 0.5) / (0.92 + 0.08 * slub_w) + 0.5, 0, 1))
    tf = np.sin(np.pi * np.clip((fy - 0.5) / (0.92 + 0.08 * slub_f) + 0.5, 0, 1))
    twx = 0.12 * np.sin(2 * np.pi * (yy / (p * 0.7)) + cx * 1.7); twy = 0.12 * np.sin(2 * np.pi * (xx / (p * 0.7)) + cy * 1.3)
    hgt = np.where(warp_top, tw * (0.8 + 0.2 * np.sin(np.pi * fy)) + twx + 0.12 * slub_w,
                   tf * (0.8 + 0.2 * np.sin(np.pi * fx)) + twy + 0.12 * slub_f)
    thr = np.where(warp_top, rng.normal(0, 1, n // p)[cx], rng.normal(0, 1, n // p)[cy])
    heather = noise(n, n, 0.4, seed=62); fuzz = noise(n, n, 0.0, seed=67)
    t = 0.80 + 0.014 * thr + 0.012 * heather + 0.008 * fuzz + 0.11 * (hgt - 0.6)
    col = np.dstack([t, t * 0.995, t * 0.985])
    return [save(out, "T_Weave_BC.jpg", col), save(out, "T_Weave_N.jpg", normal_map(hgt, 1.3), q=85)]

def tex_velvet(out, n=1024):
    """Cotton velvet pile (no visible weave): fibre-level noise, soft crush marks where the pile
    is laid in different directions (tone and normal), faint pile rows. Gray, tinted per material."""
    fib = noise(n, n, 0.0, seed=91)
    f1, f2, fid = worley(n, 7, 92, 1.0)
    ang = RNG(93).uniform(0, 2 * np.pi, fid.max() + 1)[fid]               # pile lay direction per patch
    crush = blur_wrap(np.cos(ang), 18) * 1.0
    crush2 = hp(noise(n, n, 2.4, sx=1, sy=2, seed=94), 4)
    lay = 0.6 * crush + 0.4 * crush2
    rows = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n)[:, None] / 4.0)
    t = 0.79 + 0.022 * lay + 0.02 * fib + 0.005 * rows
    col = np.dstack([t, t * 0.993, t * 0.98])
    hgt = 18 * lay + 0.25 * fib                                            # tilt of the pile, px units
    return [save(out, "T_Velvet_BC.jpg", col), save(out, "T_Velvet_N.jpg", normal_map(blur_wrap(hgt, 1.0), 0.06), q=85)]

def tex_knit(out, n=1024, cols=22, rows=26):
    """Chunky stockinette: 22 x 26 stitches per tile (18 x 15 mm at 0.4 m). Each stitch is two
    plump tilted loops (legs) that overlap the stitch below, each a two-ply twisted yarn;
    per-stitch size/position jitter, fuzzy halo. Gray, tinted per material."""
    rng = RNG(71); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    U = (xx + 0.5) / n * cols + 0.06 * noise(n, n, 3.0, seed=73); V = (yy + 0.5) / n * rows + 0.06 * noise(n, n, 3.0, seed=74)
    jit = rng.normal(0, 1, (rows, cols, 3))
    hgt = np.zeros((n, n), np.float32); ply = np.zeros((n, n), np.float32); tone = np.zeros((n, n), np.float32)
    for dv, du_ in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]:
        cv = np.floor(V).astype(int) + dv; cu = np.floor(U).astype(int) + du_
        fy = V - cv; fx = U - cu; j = jit[cv % rows, cu % cols]
        for off, sgn in ((0.28, 1), (0.72, -1)):
            cx = off + 0.03 * j[..., 0]; cy = 0.55 + 0.03 * j[..., 1]
            th = sgn * np.radians(21 + 3 * j[..., 2])
            du, dw = fx - cx, fy - cy
            a_ = du * np.cos(th) - dw * np.sin(th); b_ = du * np.sin(th) + dw * np.cos(th)
            r2 = (a_ / 0.215) ** 2 + (b_ / 0.70) ** 2
            h = np.sqrt(np.clip(1 - r2, 0, 1))
            p = 0.5 + 0.5 * np.cos(2 * np.pi * (b_ * 3.2 + a_ * 2.2 * sgn))
            take = h > hgt
            hgt = np.where(take, h, hgt); ply = np.where(take, p, ply); tone = np.where(take, j[..., 0], tone)
    hair = noise(n, n, 0.5, sx=1, sy=2, seed=75)
    H = hgt * (0.88 + 0.12 * ply) + 0.04 * hair
    t = 0.60 + 0.27 * hgt ** 0.7 + 0.04 * hgt * ply + 0.012 * tone + 0.015 * noise(n, n, 2.0, seed=72) + 0.012 * hair
    col = np.dstack([t, t * 0.985, t * 0.96])
    return [save(out, "T_Knit_BC.jpg", col), save(out, "T_Knit_N.jpg", normal_map(H, 12.0), q=85)]

def tex_leather(out, n=1024, T=0.3):
    """Semi-aniline upholstery leather: ~2 mm pebble grain (Worley cells), soft larger wrinkles,
    burnished highs (lighter, glossier), darker pores in the creases. Gray, tinted per material.
    ORM: pebble tops glossier than the valleys, broad wear patches."""
    f1, f2, fid = worley(n, int(T / 0.0022), 81, 0.9)
    crease = ss(0.30, 0.0, f2 - f1)                                       # valleys between pebbles
    dome = 1 - ss(0.0, 0.75, f1)
    wr = noise(n, n, 0, sx=1, sy=2.5, seed=84, band=(T / 0.05, T / 0.08))  # soft folds, mostly along U
    wrinkle = np.exp(-(wr / 0.6) ** 2) * ss(-0.5, 1.0, noise(n, n, 2.5, seed=85))
    mott = hp(noise(n, n, 2.5, seed=83), 3); fine = noise(n, n, 0.4, seed=82)
    hgt = 0.55 * dome - 0.5 * crease - 0.35 * blur_wrap(wrinkle, 2.0) + 0.05 * fine
    t = 0.84 + 0.035 * mott + 0.03 * dome - 0.05 * crease - 0.01 * wrinkle + 0.01 * fine
    col = np.dstack([t, t * 0.97, t * 0.94])
    rough = np.clip(0.95 - 0.22 * dome + 0.15 * crease + 0.05 * mott, 0.5, 1.0)
    return [save(out, "T_Leather_BC.jpg", col), save(out, "T_Leather_N.jpg", normal_map(hgt, 1.6), q=85),
            save(out, "T_Leather_ORM.jpg", orm(1 - 0.25 * crease, rough, 0.0), q=90)]

# ---------------------------------------------------------------- shared breakup maps for factor-only materials
def tex_metal_orm(out, n=1024, T=0.25):
    """Shared metal breakup (G = roughness multiplier ~0.55-1.0, B = 1): fine directional polish
    lines along U (turned/brushed), sparse partial fingerprints (oily, hazier), soft wipe smudges,
    hairline scratches. At T = 0.25 m one fingerprint is ~1.5 x 2 cm."""
    rng = RNG(141); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    brush = noise(n, n, 0.8, sx=60, sy=1, seed=142)                       # streaks along U (x)
    smudge = np.clip(hp(noise(n, n, 2.6, seed=143), 3) * 0.5 + 0.1, -0.2, 1.0)
    fp = np.zeros((n, n), np.float32)
    for _ in range(9):
        cx, cy = rng.uniform(0, n, 2); a = rng.uniform(0.006, 0.008) * n / T; b = a * rng.uniform(1.2, 1.45); th = rng.uniform(0, np.pi)
        R = int(b * 1.3) + 2
        ys, xs = np.mgrid[-R:R, -R:R].astype(np.float32)
        u = xs * np.cos(th) + ys * np.sin(th); v = -xs * np.sin(th) + ys * np.cos(th)
        r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        ridge = 0.5 + 0.5 * np.cos(2 * np.pi * r * rng.uniform(8, 10) + 0.6 * np.sin(u / a * 3))
        part = ss(-0.3, 0.6, (u * np.cos(rng.uniform(0, 6.3)) + v * np.sin(rng.uniform(0, 6.3))) / a + rng.uniform(-0.2, 0.8))
        m = ss(1.0, 0.55, r) * part * (0.5 + 0.5 * ridge)
        iy = (np.arange(-R, R) + int(cy)) % n; ix = (np.arange(-R, R) + int(cx)) % n
        fp[np.ix_(iy, ix)] = np.maximum(fp[np.ix_(iy, ix)], m)
    scr = scratch_field(n, 260, 144, 10, 90, 1, curved=0.3)
    g = 0.70 + 0.05 * brush + 0.10 * smudge + 0.28 * fp + 0.12 * scr
    return [save(out, "T_Metal_ORM.jpg", orm(1.0, np.clip(g, 0.45, 1.0), 1.0), q=90)]

def tex_satin_orm(out, n=1024):
    """Shared dielectric breakup (G = roughness multiplier ~0.6-1.0, B = 0): soft mottling,
    polished handling patches, faint wipe arcs, fine scratches. Used by paints, plastics,
    ceramics, the TV screen and wax at their own tile sizes."""
    mott = hp(noise(n, n, 2.4, seed=151), 3)
    handle = np.clip(hp(noise(n, n, 3.0, seed=152), 2), 0, None)           # polished where handled
    wipe = noise(n, n, 1.6, sx=1, sy=0.3, seed=153)
    scr = scratch_field(n, 380, 154, 8, 70, 1, curved=0.5)
    g = 0.80 + 0.05 * mott - 0.07 * handle + 0.03 * wipe + 0.12 * scr
    return [save(out, "T_Satin_ORM.jpg", orm(1.0, np.clip(g, 0.5, 1.0), 0.0), q=90)]

def tex_orange_peel(out, n=512):
    """Shared paint/glaze micro-relief normal map: orange peel (~1.5 mm at 0.12 m tile) plus a
    faint long-wave ripple. At a 0.5 m tile the same map reads as glaze waviness on ceramics."""
    peel = noise(n, n, 0, seed=161, band=(n / 6.0, n / 14.0))
    ripple = hp(noise(n, n, 2.5, seed=162), 3)
    hgt = 0.6 * peel + 1.5 * ripple
    return [save(out, "T_OrangePeel_N.jpg", normal_map(hgt, 0.5), q=88)]

def tex_speckle(out, n=512):
    """Shared grayscale stoneware/earth speckle (avg ~0.92): iron specks + soft glaze mottling.
    Tinted by baseColorFactor (color / 0.92)."""
    mott = hp(noise(n, n, 1.8, seed=171), 3)
    sp = noise(n, n, 0.7, seed=172); sp2 = noise(n, n, 0.0, seed=173)
    specks = np.clip((sp - 3.0) / 0.5, 0, 1) + 0.5 * np.clip((sp2 - 3.2) / 0.4, 0, 1)
    t = 0.93 + 0.02 * mott - 0.45 * specks
    col = np.dstack([t, t * 0.995, t * 0.985])
    return [save(out, "T_Speckle_BC.jpg", col)]

# ---------------------------------------------------------------- rug (unique UV, 2.74 x 3.66 m)
def tex_rug(out, n=2048):
    """Hand-tufted wool rug, muted mid-century palette (ochre field, cream border, rust/teal diamonds)."""
    W, Lm = 2.74, 3.66
    v, u = np.mgrid[0:n, 0:n]; X = (u + 0.5) / n * W; Y = (v + 0.5) / n * Lm
    dx = np.minimum(X, W - X); dy = np.minimum(Y, Lm - Y); d = np.minimum(dx, dy)
    s = np.where(dx < dy, Y, X)  # coordinate along the nearest edge
    BIND, OCH, CRM, RUST, TEAL, BRN = C(62, 42, 30), C(198, 150, 80), C(224, 210, 184), C(156, 78, 46), C(54, 98, 102), C(78, 52, 36)
    abrash = noise(n, n, 2.5, sx=1, sy=0.25, seed=91)
    col = np.zeros((n, n, 3)) + (OCH * (1 + 0.035 * abrash[..., None]))
    t = (d - 0.07) / 0.22; inb = (t >= 0) & (t <= 1)
    col[inb] = CRM
    per = 0.22; fs = (s / per) % 1.0
    dia = np.abs(fs - 0.5) * 2 + np.abs(t - 0.5) * 2
    col[inb & (dia < 0.82)] = RUST
    col[inb & (dia < 0.42)] = TEAL
    col[inb & (dia < 0.14)] = CRM
    for a, b in ((0.29, 0.305), (0.05, 0.065)):
        col[(d >= a) & (d < b)] = BRN
    col[d < 0.022] = BIND
    # field motif: sparse offset dashes in a half-drop grid
    fx = ((X - W / 2) / 0.34) % 1.0; fy = ((Y - Lm / 2) / 0.34 + 0.5 * (np.floor((X - W / 2) / 0.34) % 2)) % 1.0
    dash = (np.abs(fx - 0.5) < 0.18) & (np.abs(fy - 0.5) < 0.035) & (d > 0.42)
    col[dash] = col[dash] * 0.0 + RUST * 0.92
    pile = noise(n, n, 0.2, seed=92); tuft = noise(n, n, 1.0, seed=93); walk = hp(noise(n, n, 2.6, seed=94), 4)
    col *= (1 + 0.05 * pile + 0.03 * tuft + 0.02 * walk)[..., None]
    hgt = 0.6 * pile + 0.5 * tuft
    return [save(out, "T_Rug_BC.jpg", col, size=(1024, 1024)), save(out, "T_Rug_N.jpg", normal_map(hgt, 1.2), q=92, size=(1024, 1024))]


# ---------------------------------------------------------------- atlases
BOOK_COLORS = [(52, 96, 102), (160, 74, 42), (212, 160, 62), (226, 214, 188), (44, 58, 82), (112, 122, 76), (48, 46, 44), (120, 42, 44)]

def tex_books(out, n=1024):
    """8 columns x 128 px. Rows 0-511 spine, 512-767 cover, 768-1023 page edges."""
    img = np.zeros((n, n, 3)); cloth = noise(n, n, 0.6, seed=101); rng = RNG(102)
    for c, rgb in enumerate(BOOK_COLORS):
        x0 = c * 128; base = C(*rgb)
        img[:768, x0:x0 + 128] = base * (1 + 0.05 * cloth[:768, x0:x0 + 128, None])
        lum = base.mean(); ink = C(236, 220, 170) if lum < 0.55 else C(40, 36, 32)
        for yb in (40, 470):
            img[yb:yb + 10, x0 + 6:x0 + 122] = ink
        ty0 = 150 + rng.integers(0, 60); ty1 = ty0 + 140 + rng.integers(0, 80)
        for yl in range(ty0, ty1, 14):
            ln = rng.integers(30, 90)
            img[yl:yl + 6, x0 + 64 - ln // 2:x0 + 64 + ln // 2] = ink
        img[640:648, x0 + 20:x0 + 108] = ink
    pages = 0.88 + 0.06 * np.sin(np.arange(256)[:, None] * 2.3) * noise(256, n, 1.0, seed=103) * 0.5
    img[768:] = np.dstack([pages, pages * 0.97, pages * 0.9])
    return [save(out, "T_Books_BC.jpg", img)]

PAL = dict(crm=(238, 228, 206), rust=(182, 84, 44), och=(222, 165, 60), teal=(52, 98, 104), ink=(40, 38, 36), sage=(140, 156, 120), navy=(36, 52, 82), sand=(214, 190, 150))

def _print(i, s):
    im = Image.new("RGB", (s, s), PAL["crm"]); d = ImageDraw.Draw(im); P = PAL
    if i == 0:
        for k in range(5): d.rectangle([0, s * (0.62 + k * 0.08), s, s * (0.66 + k * 0.08)], fill=[P["teal"], P["sage"], P["sand"], P["teal"], P["ink"]][k])
        d.ellipse([s * .28, s * .2, s * .72, s * .64], fill=P["rust"])
    elif i == 1:
        for k, c in enumerate(["rust", "och", "sage", "teal", "crm"]):
            r = s * (0.42 - k * 0.08); d.pieslice([s / 2 - r, s * 0.75 - r, s / 2 + r, s * 0.75 + r], 180, 360, fill=P[c])
        d.rectangle([0, s * .75, s, s], fill=P["sand"])
    elif i == 2:
        cs = ["teal", "och", "rust", "ink"]
        for a in range(4):
            for b in range(4):
                x, y = s * (0.14 + a * 0.24), s * (0.14 + b * 0.24)
                d.ellipse([x - s * .09, y - s * .09, x + s * .09, y + s * .09], fill=P[cs[(a + b) % 4]])
    elif i == 3:
        d.rectangle([0, 0, s, s], fill=P["sand"])
        d.polygon([(0, s), (s * .38, s * .35), (s * .8, s)], fill=P["teal"])
        d.polygon([(s * .3, s), (s * .68, s * .48), (s, s * .85), (s, s)], fill=P["ink"])
        d.ellipse([s * .62, s * .12, s * .82, s * .32], fill=P["crm"])
    elif i == 4:
        d.rectangle([0, 0, s, s], fill=P["sage"])
        d.ellipse([s * .3, s * .1, s * .7, s * .9], fill=P["teal"])
        d.line([(s * .5, s * .95), (s * .5, s * .12)], fill=P["crm"], width=max(2, s // 90))
        for k in range(7):
            y = s * (0.22 + k * 0.1); d.line([(s * .5, y + s * .06), (s * .36, y)], fill=P["crm"], width=max(1, s // 160)); d.line([(s * .5, y + s * .06), (s * .64, y)], fill=P["crm"], width=max(1, s // 160))
    elif i == 5:
        for box, c in (([.08, .08, .55, .5], "rust"), ([.6, .08, .92, .35], "och"), ([.6, .4, .92, .92], "teal"), ([.08, .56, .55, .92], "ink"), ([.3, .3, .45, .7], "crm")):
            d.rectangle([s * box[0], s * box[1], s * box[2], s * box[3]], fill=P[c])
    elif i == 6:
        for k, c in enumerate(["teal", "crm", "rust", "crm", "och"]):
            r = s * (0.48 - k * 0.09); d.ellipse([s * .38 - r, s * .6 - r, s * .38 + r, s * .6 + r], fill=P[c])
    elif i == 7:
        for k, c in enumerate(["navy", "teal", "sage", "sand", "och", "rust"]):
            pts = [(x, s * (0.1 + k * 0.15) + s * 0.05 * math.sin(x / s * 2 * math.pi * 1.5 + k)) for x in np.linspace(0, s, 40)]
            d.polygon(pts + [(s, s), (0, s)], fill=P[c])
    else:
        d.rectangle([0, 0, s, s], fill=P["ink"])
        d.ellipse([s * .2, s * .2, s * .8, s * .8], fill=P["och"])
        d.rectangle([s * .1, s * .48, s * .9, s * .52], fill=P["crm"])
    return im

def tex_art(out, n=1024):
    """3x3 square prints, tile pitch n/3. Rendered at 2x and downsampled."""
    s2 = 2 * n; tile = s2 // 3; big = Image.new("RGB", (s2, s2), PAL["crm"])
    for i in range(9):
        big.paste(_print(i, tile - 8), ((i % 3) * tile + 4, (i // 3) * tile + 4))
    arr = np.asarray(big.resize((n, n), Image.LANCZOS)).astype(float) / 255
    arr *= (1 + 0.025 * noise(n, n, 0.5, seed=111))[..., None]
    return [save(out, "T_Art_BC.jpg", arr, q=90)]

def tex_leaf(out, w=512, h=1024):
    v, u = np.mgrid[0:h, 0:w]; U = (u + 0.5) / w; V = 1 - (v + 0.5) / h  # V=0 at stem
    mid = np.exp(-((U - 0.5) / 0.012) ** 2)
    lat = np.zeros_like(U)
    for k in range(9):
        v0 = 0.08 + k * 0.1
        for side in (-1, 1):
            t = np.clip((U - 0.5) * side, 0, None)
            vc = v0 + 0.55 * t ** 0.85
            lat = np.maximum(lat, np.exp(-((V - vc) / 0.008) ** 2) * (t > 0.01) * (t < 0.48))
    vein = np.maximum(mid, 0.8 * lat)
    tone = noise(h, w, 2.4, seed=121)
    col = lerp(C(40, 78, 30), C(64, 104, 40), np.clip(0.5 + 0.12 * tone + 0.25 * V, 0, 1))
    col = lerp(col, C(150, 170, 90), vein * 0.75)
    hgt = -0.9 * vein + 0.12 * tone
    return [save(out, "T_Leaf_BC.jpg", col), save(out, "T_Leaf_N.jpg", normal_map(hgt, 2.5), q=85)]

def tex_fire(out, w=256, h=512):
    v, u = np.mgrid[0:h, 0:w]; x = u / w; t = 1 - (v + 0.5) / h
    turb = noise(h, w, 2.0, sx=1, sy=0.5, seed=131); fine = noise(h, w, 1.0, seed=132)
    tongues = 0.5 + 0.5 * np.cos(2 * np.pi * (3 * x + 0.25 * turb))
    I = tongues ** 0.7 * (1 - t) ** 1.3 * 1.7 + 0.35 * turb * (1 - t) + 0.1 * fine - 0.38
    I = np.clip(I, 0, 1) * ss(0.0, 0.06, t)
    stops = [(0, C(90, 10, 0)), (0.3, C(240, 90, 20)), (0.6, C(255, 170, 60)), (0.85, C(255, 236, 190)), (1.0, C(255, 250, 235))]
    col = np.zeros((h, w, 3))
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        m = (I >= a) & (I <= b); f = ((I - a) / (b - a))[m]; col[m] = ca + (cb - ca) * f[:, None]
    alpha = ss(0.03, 0.3, I)
    em = noise(256, 256, 0, seed=133, band=(256 / 10, 256 / 26)); crack = 1 - ss(0.0, 0.5, np.abs(em))
    glow = crack * (0.6 + 0.4 * noise(256, 256, 2.0, seed=134).clip(-1, 1))
    ecol = lerp(C(26, 22, 20), C(255, 110, 30), np.clip(glow, 0, 1))
    return [save(out, "T_Fire_BC.png", col, alpha=alpha), save(out, "T_Embers_BC.jpg", ecol)]

def build_all(out):
    os.makedirs(out, exist_ok=True); files = []
    for f in (tex_walnut, tex_oak_floor, tex_limestone, tex_limestone_blocks, tex_plaster, tex_weave, tex_velvet, tex_knit,
              tex_leather, tex_metal_orm, tex_satin_orm, tex_orange_peel, tex_speckle, tex_rug, tex_books, tex_art, tex_leaf, tex_fire):
        files += f(out)
    return files

if __name__ == "__main__":
    import sys, time
    out = sys.argv[1] if len(sys.argv) > 1 else "../textures"
    t = time.time(); fs = build_all(out)
    import ext; fs += ext.make_textures(out)
    print(len(fs), "textures in", round(time.time() - t, 1), "s")

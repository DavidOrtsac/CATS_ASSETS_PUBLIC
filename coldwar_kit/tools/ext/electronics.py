"""Electronics and wall devices, early-1960s USA (owned by the electronics worker).

Overrides: Remote, RecordPlayer, LightSwitch, Outlet.
New:       TV_Table_21 (+ TV_Table_21_ScreenOn swap node), HiFi_TubeReceiver, Speaker_Bookshelf, Thermostat, HVAC_Register.
Removed:   TV_55, TV_55_ScreenOn, SmokeDetector (not period).

Shared label atlas T_Electronics_Labels_BC.png (1024^2 RGBA, alpha-masked) carries every printed or engraved
legend: control words, logos, the record centre label, the thermostat dial, the 16/33/45/78 ring, the strobe
dots, the TV channel skirt. Rect table LAB (pixels) is used by both the texture generator and the UVs.
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, outline_super, outline_circle, hull_box, hull_prism, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put, chaikin, sphere, vquad
from materials import lin, tint

REMOVE = ["TV_55", "TV_55_ScreenOn", "SmokeDetector"]

# =================================================================== materials
MATS = {
    "M_El_Labels":        dict(bc="T_Electronics_Labels_BC.png", rough=0.5, mask=0.5),
    "M_El_BakeliteIvory": dict(color=lin(226, 212, 178), rough=0.22),
    "M_El_BakeliteBrown": dict(color=lin(72, 40, 22), rough=0.24),
    "M_El_CRTOff":        dict(color=lin(56, 63, 58), bc="T_El_CRTOff_BC.jpg", rough=0.08),   # glossy charcoal glass, ~sRGB(48,54,50) avg
    "M_El_BrassBrushed":  dict(color=(0.80, 0.62, 0.36), metal=1.0, rough=0.40, mr="T_El_BrushedBrass_ORM.jpg",
                               orm="T_El_BrushedBrass_ORM.jpg", tile=0.15),                     # fine directional brush along U
    "M_El_CRTOn":         dict(color=(0.01, 0.01, 0.012), bc="T_El_CRTOn_BC.jpg", emit_tex="T_El_CRTOn_BC.jpg",
                               emit=(0.82, 0.9, 1.0), emit_strength=1.4, rough=0.05),
    "M_El_Vinyl":         dict(color=lin(14, 14, 15), n="T_Vinyl_N.jpg", mr="T_Vinyl_MR.jpg", rough=1.0, metal=0.0, nscale=1.0),
    "M_El_DeckEnamel":    dict(color=lin(168, 160, 144), rough=0.38),
    "M_El_GrilleCloth":   dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.035, rough=0.92, nscale=0.9, color=tint((150, 128, 96))),
    "M_El_Rubber":        dict(color=lin(24, 22, 20), rough=0.85),
    "M_El_DialLit":       dict(bc="T_El_Dial_BC.jpg", emit_tex="T_El_Dial_BC.jpg", emit=(1.0, 0.50, 0.15), emit_strength=0.9, rough=0.15),   # pilot-lamp amber
    "M_El_DialOff":       dict(bc="T_El_Dial_BC.jpg", rough=0.15),
    "M_El_WallSteel":     dict(color=lin(222, 214, 201), rough=0.5),   # register enamel matched to the plaster average
}

# =================================================================== label atlas
AT = 1024
LAB = {}
def _r(name, x, y, w, h): LAB[name] = (x, y, w, h)
WORDS = ["CHANNEL", "FINE TUNING", "VOLUME", "CONTRAST", "BRIGHTNESS", "ON - OFF", "CHANNEL UP", "CHANNEL DOWN", "MUTE",
         "SELECTOR", "TUNING", "BASS", "TREBLE", "PHONO", "TUNER", "TAPE", "STEREO 40", "ON · OFF", "PULL ON"]
for i, w_ in enumerate(WORDS): _r("w:" + w_, (i % 5) * 204, (i // 5) * 40, 204, 40)
_r("logo_tv", 0, 160, 256, 64)         # NORVANE script, dark (TV mask, remote)
_r("logo_audio", 256, 160, 256, 48)    # FENNWICK caps, dark
_r("logo_badge", 512, 160, 192, 40)    # FENNWICK on the speaker badge
_r("remote_sub", 704, 160, 192, 40)    # "Sonic-Tune"
_r("logo_tv_light", 512, 200, 256, 56)  # NORVANE script, cream (on brown)
_r("record", 0, 256, 256, 256)
_r("thermo", 256, 256, 256, 256)
_r("chan", 512, 256, 192, 192)         # channel skirt 2-13
_r("speed", 704, 256, 160, 160)        # 16/33/45/78 ring
_r("vents", 864, 256, 160, 160)        # dark slot pattern for backs
_r("strobe", 0, 520, 1024, 24)         # platter rim strobe dots
_r("startstop", 0, 552, 200, 32)

def atlas_uv(m, name, a_ax, a0, a1, b_ax, b0, b1):
    """Map positions linearly into an atlas rect: axis a_ax a0->a1 = left->right, b_ax b0->b1 = top->bottom."""
    x, y, w, h = LAB[name]; pad = 0.5
    u = (m.P[:, a_ax] - a0) / (a1 - a0); v = (m.P[:, b_ax] - b0) / (b1 - b0)
    m.UV = np.c_[(x + pad + u * (w - 2 * pad)) / AT, (y + pad + v * (h - 2 * pad)) / AT]
    return m

FONT_DIR = "/usr/share/fonts/opentype/inter/"
def _font(sz, w="SemiBold"):
    try: return ImageFont.truetype(FONT_DIR + f"Inter-{w}.otf", sz)
    except Exception:
        try: return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", sz)
        except Exception: return ImageFont.load_default()
def _script(sz):
    for f in ("/usr/share/fonts/truetype/crosextra/Caladea-BoldItalic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"):
        try: return ImageFont.truetype(f, sz)
        except Exception: pass
    return _font(sz)

def _ctext(d, cx, cy, s, f, fill, spacing=0):
    if spacing:
        ws = [f.getlength(c) for c in s]; tot = sum(ws) + spacing * (len(s) - 1); x = cx - tot / 2
        for c, wc in zip(s, ws):
            d.text((x, cy), c, font=f, fill=fill, anchor="lm"); x += wc + spacing
    else:
        d.text((cx, cy), s, font=f, fill=fill, anchor="mm")

INKD = (40, 28, 18, 255); CREAM = (236, 222, 190, 255)
def tex_labels(out):
    K = 2; img = Image.new("RGBA", (AT * K, AT * K), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    def R(name): x, y, w, h = LAB[name]; return x * K, y * K, w * K, h * K
    for w_ in WORDS:
        x, y, w, h = R("w:" + w_); fs = 52
        while fs > 24 and _font(fs, "SemiBold").getlength(w_) + 4 * (len(w_) - 1) > w * 0.94: fs -= 2
        _ctext(d, x + w / 2, y + h / 2, w_, _font(fs, "SemiBold"), INKD, spacing=4)
    x, y, w, h = R("logo_tv"); _ctext(d, x + w / 2, y + h / 2, "Norvane", _script(96), INKD)
    x, y, w, h = R("logo_tv_light"); _ctext(d, x + w / 2, y + h / 2, "Norvane", _script(88), CREAM)
    x, y, w, h = R("logo_audio"); _ctext(d, x + w / 2, y + h / 2, "FENNWICK", _font(58, "SemiBold"), INKD, spacing=12)
    x, y, w, h = R("logo_badge"); _ctext(d, x + w / 2, y + h / 2, "FENNWICK", _font(50, "Bold"), INKD, spacing=8)
    x, y, w, h = R("remote_sub"); _ctext(d, x + w / 2, y + h / 2, "Sonic-Tune", _script(56), INKD)
    # record centre label
    x, y, w, h = R("record"); cx, cy, rr = x + w / 2, y + h / 2, w / 2
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=(196, 92, 40, 255))
    d.ellipse([cx - rr * .93, cy - rr * .93, cx + rr * .93, cy + rr * .93], outline=(238, 226, 200, 255), width=3)
    d.chord([cx - rr * .93, cy - rr * .93, cx + rr * .93, cy + rr * .93], 202, 338, fill=(236, 224, 198, 255))
    _ctext(d, cx, cy - rr * 0.62, "FENNWICK", _font(30, "Bold"), (40, 30, 26, 255), spacing=4)
    _ctext(d, cx, cy - rr * 0.42, "HIGH FIDELITY", _font(13), (60, 46, 38, 255), spacing=3)
    _ctext(d, cx, cy + rr * 0.30, "QUIET HOURS", _font(30, "Bold"), (246, 236, 214, 255), spacing=2)
    _ctext(d, cx, cy + rr * 0.50, "The Marlow Quartet", _font(20, "Medium"), (246, 236, 214, 255))
    _ctext(d, cx - rr * 0.55, cy + 2, "SIDE 1", _font(16), (246, 236, 214, 255))
    _ctext(d, cx + rr * 0.55, cy + 2, "33⅓", _font(18), (246, 236, 214, 255))
    _ctext(d, cx, cy + rr * 0.74, "FR-1961  ·  STEREO", _font(13), (246, 236, 214, 200))
    d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(20, 16, 14, 255))
    # thermostat dial (late-50s: cream face, black numerals, script brand)
    x, y, w, h = R("thermo"); cx, cy, rr = x + w / 2, y + h / 2, w / 2
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=(234, 224, 200, 255))
    d.ellipse([cx - rr * .97, cy - rr * .97, cx + rr * .97, cy + rr * .97], outline=(176, 150, 104, 255), width=4)
    for t in range(50, 91):
        a = math.radians(135 + (t - 50) / 40 * 270); big = t % 10 == 0; mid = t % 5 == 0
        r0 = rr * (0.70 if big else 0.76 if mid else 0.79); r1 = rr * 0.86
        d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))], fill=(30, 26, 22, 255), width=4 if big else 2)
        if big:
            rt = rr * 0.56; _ctext(d, cx + rt * math.cos(a), cy + rt * math.sin(a), str(t), _script(34), (30, 26, 22, 255))
    _ctext(d, cx, cy + rr * 0.36, "Ambrel", _script(36), (150, 40, 30, 255))
    _ctext(d, cx, cy + rr * 0.58, "HEAT", _font(16), (90, 80, 70, 255), spacing=3)
    # channel skirt: numbers 2-13 around, cream on brown (read against a fixed index at the top)
    x, y, w, h = R("chan"); cx, cy, rr = x + w / 2, y + h / 2, w / 2
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=(72, 40, 22, 255))
    for i, ch in enumerate(range(2, 14)):
        a = math.radians(-90 + i * 30); rt = rr * 0.78
        _ctext(d, cx + rt * math.cos(a), cy + rt * math.sin(a), str(ch), _font(30, "Bold"), CREAM)
    # 16/33/45/78 ring (dark on enamel deck)
    x, y, w, h = R("speed"); cx, cy = x + w / 2, y + h / 2
    for ang, s in ((120, "16"), (160, "33"), (200, "45"), (240, "78"), (65, "OFF")):
        a = math.radians(ang); rt = w * 0.40
        _ctext(d, cx + rt * math.cos(a), cy + rt * math.sin(a), s, _font(26 if s != "OFF" else 20, "Bold"), INKD)
        r0, r1 = w * 0.25, w * 0.30
        d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))], fill=INKD, width=4)
    # vents: dark slots on transparent
    x, y, w, h = R("vents")
    for i in range(10):
        xx = x + w * (0.08 + i * 0.086); d.rounded_rectangle([xx, y + h * 0.08, xx + w * 0.045, y + h * 0.92], radius=6, fill=(18, 12, 8, 255))
    # strobe: three rows of bars for a 60 Hz lamp (120 flashes/s): 216 = 33 1/3, 160 = 45, 92 = 78 rpm
    x, y, w, h = R("strobe")
    for row, n in enumerate((216, 160, 92)):
        yy = y + h * (0.2 + row * 0.3)
        for k in range(n):
            xx = x + (k + 0.5) * w / n; s = w / n * 0.25
            d.rectangle([xx - s, yy - h * 0.09, xx + s, yy + h * 0.09], fill=(24, 22, 20, 255))
    x, y, w, h = R("startstop"); _ctext(d, x + w / 2, y + h / 2, "REJECT · OFF", _font(30, "Bold"), INKD, spacing=2)
    img = img.resize((AT, AT), Image.LANCZOS)
    a = np.asarray(img).astype(np.uint8).copy()
    rgb = a[..., :3].astype(float); al = a[..., 3:4].astype(float) / 255
    bl = np.asarray(Image.fromarray((rgb * al).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(float)
    bw = np.asarray(Image.fromarray((al[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(float)[..., None] / 255
    fill = np.where(bw > 1e-3, bl / np.maximum(bw, 1e-3), 0)
    a[..., :3] = np.where(al > 0.02, rgb, np.clip(fill, 0, 255)).astype(np.uint8)
    Image.fromarray(a, "RGBA").save(os.path.join(out, "T_Electronics_Labels_BC.png"), optimize=True)
    return ["T_Electronics_Labels_BC.png"]

# ---------------------------------------------------------------- CRT broadcast frame (screen on)
def tex_crt_on(out, w=640, h=480):
    """Invented 1960 station test card on a 4:3 raster: circle-and-wedge chart, grey steps, call sign,
    480-line scanlines, slight bloom and corner falloff; blue-white phosphor tint."""
    from textures import save, noise
    K = 2; W, H = w * K, h * K
    im = Image.new("L", (W, H), 92); d = ImageDraw.Draw(im)
    cx, cy = W / 2, H / 2
    for i in range(8):  # grey step bars top and bottom
        g = int(20 + i * 30); d.rectangle([W * (0.1 + i * 0.1), H * 0.04, W * (0.2 + i * 0.1), H * 0.13], fill=g)
        d.rectangle([W * (0.1 + i * 0.1), H * 0.87, W * (0.2 + i * 0.1), H * 0.96], fill=255 - g)
    R0 = H * 0.36
    d.ellipse([cx - R0, cy - R0, cx + R0, cy + R0], fill=150, outline=240, width=8)
    for k in range(24):  # radial resolution wedges
        a0 = k * 15; d.pieslice([cx - R0 * 0.92, cy - R0 * 0.92, cx + R0 * 0.92, cy + R0 * 0.92], a0, a0 + 7.5, fill=30 if k % 2 else 235)
    d.ellipse([cx - R0 * 0.55, cy - R0 * 0.55, cx + R0 * 0.55, cy + R0 * 0.55], fill=210, outline=20, width=6)
    for k in range(5):  # horizontal and vertical line wedges
        y0 = cy - R0 * 0.38 + k * R0 * 0.16; d.rectangle([cx - R0 * 0.42, y0, cx - R0 * 0.08, y0 + R0 * 0.05], fill=25)
        x0 = cx + R0 * 0.08 + k * R0 * 0.07; d.rectangle([x0, cy - R0 * 0.40, x0 + R0 * 0.03, cy + R0 * 0.02], fill=25)
    d.rectangle([cx - R0 * 0.48, cy + R0 * 0.12, cx + R0 * 0.48, cy + R0 * 0.36], fill=235)
    _ctext(d, cx, cy + R0 * 0.24, "CHANNEL  6", _font(46, "Bold"), 20)
    for x0 in (W * 0.06, W * 0.94):  # side arrows
        d.polygon([(x0, cy - 40), (x0 + (40 if x0 < cx else -40), cy), (x0, cy + 40)], fill=240)
    d.line([(cx, H * 0.15), (cx, H * 0.85)], fill=240, width=3); d.line([(W * 0.14, cy), (W * 0.86, cy)], fill=240, width=3)
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(float) / 255
    a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))).astype(float) / 255  # beam spot
    yy, xx = np.mgrid[0:h, 0:w]
    scan = 0.80 + 0.20 * np.cos(yy * math.pi)                     # 480-line raster: alternate dim lines
    v = np.clip(1 - 0.38 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) ** 1.4, 0, 1)
    a = np.clip(a * scan * v * (1 + 0.03 * noise(h, w, 0.4, seed=901)), 0, 1)
    rgb = np.dstack([a * 0.90, a * 0.95, a * 1.0]) ** 1.05
    return [save(out, "T_El_CRTOn_BC.jpg", rgb, q=90)]

# ---------------------------------------------------------------- unlit CRT face, brushed brass
def tex_crt_off(out, n=256):
    """Unlit CRT glass base colour: 1.0 in the middle falling to ~0.72 in the corners (0-1 screen UVs)."""
    from textures import save
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    r = np.clip((xx ** 2 + yy ** 2) / 2, 0, 1)
    v = 1 - 0.28 * r ** 1.3
    return [save(out, "T_El_CRTOff_BC.jpg", np.dstack([v, v, v]), q=92)]

def tex_brushed_brass(out, n=512, seed=611):
    """Tileable ORM for brushed brass: R = 1, B = 1, G = roughness breakup made only of fine streaks
    running along U (long in u, a pixel or two across in v), no spots. Periodic FFT filtering."""
    from textures import save
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
    def streaks(su, sv, amp):
        w = rng.standard_normal((n, n))
        F = np.fft.fft2(w) * np.exp(-0.5 * ((fx * 2 * np.pi * su) ** 2 + (fy * 2 * np.pi * sv) ** 2))
        a = np.real(np.fft.ifft2(F)); return amp * a / (a.std() + 1e-9)
    g = 0.86 + streaks(70, 0.5, 0.034) + streaks(18, 0.35, 0.022) + streaks(200, 2.0, 0.010)
    g = np.clip(g, 0.66, 1.0)
    return [save(out, "T_El_BrushedBrass_ORM.jpg", np.dstack([np.ones_like(g), g, np.ones_like(g)]), q=92)]

# ---------------------------------------------------------------- receiver dial glass
def tex_dial(out, w=1024, h=192):
    """Back-lit slide-rule dial: FM 88-108 and AM 54-160 scales on warm glass; bottom-right corner holds a
    plain orange patch used by the tube filaments (same emissive material)."""
    from textures import save
    K = 2; im = Image.new("RGB", (w * K, h * K), (222, 196, 140)); d = ImageDraw.Draw(im); W, H = w * K, h * K
    d.rectangle([W * 0.88, H * 0.70, W, H], fill=(255, 104, 18))     # filament patch (u 0.88-1, v 0.7-1)
    ink = (22, 12, 5); x0, x1 = W * 0.05, W * 0.83
    d.line([(x0, H * 0.34), (x1, H * 0.34)], fill=ink, width=5); d.line([(x0, H * 0.70), (x1, H * 0.70)], fill=ink, width=5)
    for f in range(88, 109):
        x = x0 + (f - 88) / 20 * (x1 - x0); big = f % 2 == 0
        d.line([(x, H * 0.34), (x, H * (0.24 if big else 0.29))], fill=ink, width=5)
        if big: _ctext(d, x, H * 0.14, str(f), _font(34, "SemiBold"), ink)
    for f in (54, 60, 70, 80, 90, 100, 120, 140, 160):
        x = x0 + (f - 54) / 106 * (x1 - x0)
        d.line([(x, H * 0.70), (x, H * 0.62)], fill=ink, width=5); _ctext(d, x, H * 0.82, str(f), _font(30, "SemiBold"), ink)
    _ctext(d, W * 0.035, H * 0.30, "FM", _font(28, "Bold"), ink); _ctext(d, W * 0.035, H * 0.66, "AM", _font(28, "Bold"), ink)
    _ctext(d, W * 0.44, H * 0.48, "F E N N W I C K   ·   S T E R E O   4 0", _font(28, "Bold"), (90, 50, 20))
    arr = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(float) / 255
    return [save(out, "T_El_Dial_BC.jpg", arr, q=90)]
REG = {}
REC_R = 0.1505
VINYL_TRACKS = [(0.0612, 0.0805), (0.0816, 0.0962), (0.0973, 0.1104), (0.1115, 0.1246), (0.1257, 0.1440)]
VINYL_LEADIN = (0.1440, 0.1478)

def tex_vinyl(out, n=1024, ss=2):
    """LP surface, planar 0-1 over the record (R = 150.5 mm). Rendered at 2x and filtered down.
    Normal: a fine, aperiodic radial groove ripple (0.05-0.3 mm) only inside the music bands; low
    frequencies are removed so no visible rings or terraces survive. Roughness carries the read:
    glossy dead wax, narrow glossy gaps between 5 tracks, satin music bands (each a touch different),
    smooth lead-in, satin edge bead."""
    from textures import save, noise
    N = n * ss; c = (np.arange(N) + 0.5) / N * 2 - 1
    r = np.sqrt(c[None, :] ** 2 + c[:, None] ** 2) * REC_R
    # 1D radial profiles on a fine grid (10 um bins) -> sampled by radius
    nb = 16384; rb = np.linspace(0, REC_R * 1.42, nb); dr = rb[1] - rb[0]
    def blur1(x, sig):
        k = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2); g = np.exp(-0.5 * (k / sig) ** 2); g /= g.sum()
        return np.convolve(np.pad(x, len(k), mode="edge"), g, "same")[len(k):-len(k)]
    def smoothstep_band(a, b, soft):
        return np.clip((rb - a) / soft + 0.5, 0, 1) * np.clip((b - rb) / soft + 0.5, 0, 1)
    music = np.zeros(nb); rough1 = np.full(nb, 0.12)          # dead wax / gaps glossy
    for i, (a, b) in enumerate(VINYL_TRACKS):
        m = smoothstep_band(a, b, 0.0004); music = np.maximum(music, m)
        rough1 = rough1 * (1 - m) + m * (0.31 + 0.025 * ((i * 7) % 3 - 1))
    li = smoothstep_band(*VINYL_LEADIN, 0.0004); rough1 = rough1 * (1 - li) + li * 0.20
    edge = np.clip((rb - 0.1478) / 0.0006, 0, 1); rough1 = rough1 * (1 - edge) + edge * 0.30
    rng = np.random.default_rng(613)
    fine = blur1(rng.standard_normal(nb), 4.0)                 # ~0.04 mm correlation
    fine -= blur1(fine, 25.0)                                  # drop anything coarser than ~0.5 mm
    fine /= fine.std() + 1e-12
    hprof = fine * music * 0.007 + fine * li * 0.003           # mm-scale relief (arbitrary units)
    ri = np.clip(r / dr, 0, nb - 1)
    h = np.interp(ri.ravel(), np.arange(nb), hprof).reshape(N, N)
    # analytic radial gradient -> normals (height varies only with r)
    dh = np.gradient(hprof, dr)                                # per metre
    g = np.interp(ri.ravel(), np.arange(nb), dh).reshape(N, N) * 0.0014
    rr = np.maximum(r, 1e-6); ux = c[None, :] * REC_R / rr; uy = c[:, None] * REC_R / rr
    nx, ny = -g * ux, g * uy                                   # image v points down: flip y for OpenGL
    nz = np.ones_like(nx); L = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    nrm = np.dstack([nx / L, ny / L, nz / L])
    nrm = nrm.reshape(n, ss, n, ss, 3).mean((1, 3)); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    rough = np.interp(ri.ravel(), np.arange(nb), rough1).reshape(N, N).reshape(n, ss, n, ss).mean((1, 3))
    rough += noise(n, n, 1.2, seed=611) * 0.012                # faint handling haze
    mr = np.dstack([np.ones_like(rough), np.clip(rough, 0.05, 1), np.zeros_like(rough)])
    return [save(out, "T_Vinyl_N.jpg", nrm * 0.5 + 0.5, q=92), save(out, "T_Vinyl_MR.jpg", mr, q=92, size=(512, 512))]

# =================================================================== geometry helpers
def _area2(P): P = np.asarray(P, float); return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
def _orient(p, q, r): return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
def _cross_seg(a, b, c, d):
    o1, o2, o3, o4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    return o1 * o2 < -1e-20 and o3 * o4 < -1e-20

def triangulate(outer, holes=()):
    """Ear-clip a simple polygon with holes (2D). Returns (verts Nx2, tris Mx3), tris CCW."""
    O = np.asarray(outer, float)
    if _area2(O) < 0: O = O[::-1]
    V = list(O); poly = list(range(len(O)))
    Hs = []
    for h in holes:
        H = np.asarray(h, float)
        if _area2(H) > 0: H = H[::-1]
        Hs.append(H)
    Hs.sort(key=lambda H: -H[:, 0].max())
    pending = [list(H) for H in Hs]
    for hi, H in enumerate(Hs):
        base = len(V); V += list(H); hid = list(range(base, base + len(H)))
        others = [np.asarray(p) for p in pending[hi + 1:]]
        edges = [(V[poly[i]], V[poly[(i + 1) % len(poly)]]) for i in range(len(poly))]
        edges += [(H[i], H[(i + 1) % len(H)]) for i in range(len(H))]
        for Q in others: edges += [(Q[i], Q[(i + 1) % len(Q)]) for i in range(len(Q))]
        cand = sorted(((np.sum((V[poly[ii]] - V[j]) ** 2), ii, jj) for ii in range(len(poly)) for jj, j in enumerate(hid)))
        for _, ii, jj in cand:
            a, b = V[poly[ii]], V[hid[jj]]
            if not any(_cross_seg(a, b, e0, e1) for e0, e1 in edges): break
        poly = poly[:ii + 1] + hid[jj:] + hid[:jj + 1] + poly[ii:]
    V = np.array(V); idx = list(poly); tris = []
    def inside(P, A, B, C):
        e = -1e-14
        return (_orient(A, B, P) > e) & (_orient(B, C, P) > e) & (_orient(C, A, P) > e)
    guard = 0
    while len(idx) > 3 and guard < 100000:
        guard += 1; n = len(idx); best = None
        for k in range(n):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % n]
            A, B, C = V[a], V[b], V[c]
            cr = _orient(A, B, C)
            if cr <= 1e-16: continue
            others = [m for m in idx if m not in (a, b, c)]
            Pm = V[others] if others else np.zeros((0, 2))
            if len(Pm):
                same = (np.abs(Pm - A).sum(1) < 1e-12) | (np.abs(Pm - B).sum(1) < 1e-12) | (np.abs(Pm - C).sum(1) < 1e-12)
                Pm = Pm[~same]
            if len(Pm):
                o1 = (B[0] - A[0]) * (Pm[:, 1] - A[1]) - (B[1] - A[1]) * (Pm[:, 0] - A[0])
                o2 = (C[0] - B[0]) * (Pm[:, 1] - B[1]) - (C[1] - B[1]) * (Pm[:, 0] - B[0])
                o3 = (A[0] - C[0]) * (Pm[:, 1] - C[1]) - (A[1] - C[1]) * (Pm[:, 0] - C[0])
                if np.any((o1 > -1e-14) & (o2 > -1e-14) & (o3 > -1e-14)): continue
            # prefer well-shaped ears
            q = cr / (np.sum((A - B) ** 2) + np.sum((B - C) ** 2) + np.sum((C - A) ** 2))
            if best is None or q > best[0]: best = (q, k, (a, b, c))
        if best is None:
            k = 0; a, b, c = idx[-1], idx[0], idx[1]; tris.append((a, b, c)); idx.pop(0); continue
        tris.append(best[2]); idx.pop(best[1])
    if len(idx) == 3: tris.append(tuple(idx))
    return V, np.array(tris, int)

def cap2d(outer, holes, y, ny, mat):
    """Flat cap in the x-z plane at height y, normal (0, ny, 0); outline points are (x, z)."""
    V, Tr = triangulate(outer, holes)
    P = np.c_[V[:, 0], np.full(len(V), y), V[:, 1]]
    m = Mesh(P, np.tile((0, ny, 0), (len(P), 1)), V.copy(), Tr, mat)
    return fix_winding(m)

def hole_walls(hole, y0, y1, mat, bottom=None):
    """Inward-facing walls of a (convex-ish) hole from y1 down to y0, plus an optional floor."""
    H = np.asarray(hole, float)
    if _area2(H) < 0: H = H[::-1]
    c = H.mean(0); P, N, I = [], [], []
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]; e = b - a; n = np.array([-e[1], e[0]]); n /= np.linalg.norm(n) + 1e-12
        if np.dot(n, c - (a + b) / 2) < 0: n = -n
        k = len(P)
        P += [(a[0], y1, a[1]), (b[0], y1, b[1]), (b[0], y0, b[1]), (a[0], y0, a[1])]; N += [(n[0], 0, n[1])] * 4
        I += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    ms = [fix_winding(Mesh(P, N, np.array(P)[:, [0, 2]], I, mat))]
    if bottom: ms.append(cap2d(H, (), y0, 1, bottom))
    return ms

def rr_ring(W, H, r, n):
    """Rounded-rect outline (x, z) with its outward 2D normals; 4*(n+1) points, CCW."""
    P, N = [], []
    for cx, cz, a0 in ((W / 2 - r, H / 2 - r, 0), (-W / 2 + r, H / 2 - r, 90), (-W / 2 + r, -H / 2 + r, 180), (W / 2 - r, -H / 2 + r, 270)):
        for k in range(n + 1):
            a = D(a0 + 90 * k / n); P.append((cx + r * math.cos(a), cz + r * math.sin(a))); N.append((math.cos(a), math.sin(a)))
    return np.array(P), np.array(N)

def rr_slab(W, H, r, prof, n, mat, sharp=40):
    """Like core.slab for a rounded rectangle, but every profile ring is a true offset curve
    (corner radius r+o, clamped), so large insets never fold. Returns (side mesh, last ring 2D)."""
    pe = _profile_normals(prof, sharp); P, N = [], []
    for (o, y, no, ny, s_) in pe:
        rr = max(r + o, 0.0002)
        ring, nn = rr_ring(W + 2 * o, H + 2 * o, rr, n); k = len(ring)
        for i in range(k + 1):
            ii = i % k; P.append((ring[ii, 0], y, ring[ii, 1])); N.append((nn[ii, 0] * no, ny, nn[ii, 1] * no))
    W1 = k + 1; I = []
    for j in range(len(pe) - 1):
        if pe[j][:2] == pe[j + 1][:2]: continue
        for i in range(k):
            a, b, c, d = j * W1 + i, j * W1 + i + 1, (j + 1) * W1 + i, (j + 1) * W1 + i + 1
            I += [(a, b, d), (a, d, c)]
    m = fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, mat)); box_uv(m)
    o = prof[-1][0]; last, _ = rr_ring(W + 2 * o, H + 2 * o, max(r + o, 0.0002), n)
    return m, last

def ring_of(sl, k):
    """Last outline ring of a slab side mesh built with caps=(False, False) from a k-point outline."""
    return sl.P[-(k + 1):-1][:, [0, 2]].copy()

def arc_pts(cx, cy, r, a0, a1, n):
    return [(cx + r * math.cos(D(a0 + (a1 - a0) * i / n)), cy + r * math.sin(D(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]

def wall_xf(yc):
    """Local build frame for wall devices: local x = world x, local y = out of the wall (+Z),
    local z = -(world y - yc). Returns the matrix placing local space on the wall."""
    return chain(T(0, yc, 0), Rx(D(90)))

def flip_dy(pts): return [(x, -y) for x, y in pts]  # (x, dy) world-relative -> (x, z_local)

def dome_screw(r, h, y, n, mat, slot_mat, slot_ang=90, slot_w=0.0007, q=0):
    """Oval-head screw lying in the local x-z plane, dome rising along +y from height y."""
    R = (r * r + h * h) / (2 * h)
    if q == 0:
        prof = [(0, y), (r, y), (r, y + 0.0002)] + [(r * s, y + 0.0002 + math.sqrt(R * R - (r * s) ** 2) - (R - h)) for s in (0.8, 0.55, 0.28, 0.0)]
    else:
        prof = [(0, y), (r, y), (r * 0.6, y + h * 0.8), (0, y + h)]
    ms = [lathe(prof, n, mat, sharp=50)]
    if q == 0:  # slot: thin strip following the dome
        L = r * 0.86; xs = np.linspace(-L, L, 7); P, I = [], []
        for x in xs:
            hy = y + 0.0002 + math.sqrt(max(R * R - x * x, 0)) - (R - h) + 0.00012
            P += [(x, hy, -slot_w / 2), (x, hy, slot_w / 2)]
        for i in range(len(xs) - 1):
            a = 2 * i; I += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
        s = fix_winding(Mesh(P, np.tile((0, 1, 0), (len(P), 1)), np.zeros((len(P), 2)), I, slot_mat))
        ms.append(put(s, Ry(D(slot_ang))))
    return ms

PLATE_W, PLATE_H = 0.0699, 0.1143   # standard 2-3/4 x 4-1/2 in
PLATE_PROF0 = [(0, 0.0005), (0, 0.0021), (-0.0007, 0.0036), (-0.0017, 0.0049), (-0.0031, 0.0056), (-0.0045, 0.0058)]
PLATE_PROF1 = [(0, 0.0005), (0, 0.0028), (-0.0025, 0.0053), (-0.0045, 0.0058)]
PLATE_FRONT = 0.0058

def wall_plate(holes, q, mat="M_PlasticWarmWhite"):
    """Wall plate in local frame (x, y = out of wall, z = -dy). holes in local (x, z).
    Returns meshes; plate back sits 0.5 mm proud of the wall."""
    prof = Lq(q, PLATE_PROF0, PLATE_PROF1)
    sl, inner = rr_slab(PLATE_W, PLATE_H, 0.0032, prof, Lq(q, 3, 2), mat)
    front = cap2d(inner, holes if q == 0 else [], PLATE_FRONT, 1, mat)
    ms = [sl, front]
    return ms


_OCT = [(1, .6), (.6, 1), (-.6, 1), (-1, .6), (-1, -.6), (-.6, -1), (.6, -1), (1, -.6)]
def bar_x(x0, x1, y, z, hy, hz, mat):
    """Cheap chamfered bar along X (8-sided section, half-height hy, half-depth hz) centred at (y, z)."""
    return tube([[x0, y, z], [x1, y, z]], 1.0, 8, mat, shape=[(a * hz, b * hy) for a, b in _OCT])
# =================================================================== wall devices
SWITCH_Y, OUTLET_Y = 1.20, 0.30

def light_switch(q):
    """Toggle switch on an ivory Bakelite plate (2-3/4 x 4-1/2 in), two screws, centre 1.20 m. Toggle is node 'Toggle'."""
    M = wall_xf(SWITCH_Y); W = "M_El_BakeliteIvory"; ms, tog = [], []
    hw, hh = 0.0052, 0.0119
    hole = outline_rrect(2 * hw, 2 * hh, 0.0011, Lq(q, 2, 1))
    ms += wall_plate([hole], q, W)
    if q == 0:
        ms += hole_walls(hole, 0.0026, PLATE_FRONT, W)
        # switch body face behind the opening, with the lever slot
        ms.append(cap2d(outline_rrect(2 * hw + .002, 2 * hh + .002, .001, 1), [outline_rrect(.0044, .0118, .0008, 1)], 0.0026, 1, W))
        ms += hole_walls(outline_rrect(.0044, .0118, .0008, 1), 0.0008, 0.0026, "M_PlasticBlack", bottom="M_PlasticBlack")
        for dz in (-0.04165, 0.04165):
            ms += [put(m, T(0, 0, dz)) for m in dome_screw(0.0033, 0.0011, PLATE_FRONT - 0.0003, 12, W, "M_PlasticBlack", slot_ang=90)]
    else:
        ms.append(put(grid(.0044, .0118, 1, 1, "M_PlasticBlack"), T(0, PLATE_FRONT + .0003, 0)))
        for dz in (-0.04165, 0.04165):
            ms.append(put(lathe([(0, 0), (.0033, 0), (.0022, .0008), (0, .0011)], 6, W), T(0, PLATE_FRONT - .0003, dz)))
    # toggle lever: tapered rounded bat, pivot 1 mm off the wall, default ON (pointing up, 30 deg)
    L = 0.0205
    lev = rbox(0.0062, L, 0.0040, Lq(q, 0.0014, 0.001), 1, W, div=(0, Lq(q, 1, 0), 0))
    t = lev.P[:, 1] / L; lev.P[:, 0] *= 0.86 + 0.24 * t; lev.P[:, 2] *= 1.05 - 0.2 * t
    weld_normals(lev)
    lev = put(lev, Rx(D(-30)))           # tilt: local +y (out of wall) leans toward local -z (= world up)
    piv_l = np.array([0, 0.0010, 0])
    tog.append(put(lev, T(*piv_l)))
    if q == 0:  # collar where the bat leaves the body
        tog.append(put(lathe([(0, 0), (.0038, 0), (.0038, .0018), (.0028, .0030), (0, .0030)], 10, W, sharp=50), T(*piv_l), Rx(D(-30))))
    out = [put(m, M) for m in ms]
    piv = tuple(np.round((M @ np.r_[piv_l, 1])[:3], 6))
    for m in tog:
        m = put(m, M); m.node = "Toggle"; m.pivot = piv; out.append(m)
    return out, []

def _receptacle_face_outline(r=0.0173, hy=0.0143, n=8):
    a = math.degrees(math.asin(hy / r))
    return arc_pts(0, 0, r, -a, a, n) + arc_pts(0, 0, r, 180 - a, 180 + a, n)

def _receptacle_holes():
    """Two-prong (NEMA 1-15, unpolarised, 1950s) openings in (x, dy) metres: two equal slots."""
    sw = 0.00095
    return [[(xc - sw, 0.0005 - 0.0036), (xc + sw, 0.0005 - 0.0036), (xc + sw, 0.0005 + 0.0036), (xc - sw, 0.0005 + 0.0036)] for xc in (-0.00635, 0.00635)]

def outlet(q):
    """Two-prong duplex receptacle (1950s), ivory Bakelite plate with one centre screw, centre 0.30 m."""
    M = wall_xf(OUTLET_Y); W = "M_El_BakeliteIvory"; ms = []
    face = _receptacle_face_outline(n=Lq(q, 8, 4))
    opening = _receptacle_face_outline(0.0176, 0.0146, Lq(q, 8, 4))
    zf = 0.0074
    holes = [flip_dy([(x, y + dy) for x, y in opening]) for dy in (0.01945, -0.01945)]
    ms += wall_plate(holes, q, W)
    for dy in (0.01945, -0.01945):
        fo = flip_dy([(x, y + dy) for x, y in face])
        if q == 0:
            ms += hole_walls(flip_dy([(x, y + dy) for x, y in opening]), 0.0030, PLATE_FRONT, W, bottom="M_PlasticBlack")
            fs = slab(fo, [(0, 0.0030), (0, zf - 0.0005), (-0.0005, zf)], W, caps=(False, False))
            inner = ring_of(fs, len(fo))
            hl = [flip_dy([(x, y + dy) for x, y in h]) for h in _receptacle_holes()]
            ms += [fs, cap2d(inner, hl, zf, 1, W)]
            for h in hl: ms += hole_walls(h, zf - 0.0022, zf, W, bottom="M_PlasticBlack")
        else:
            ms.append(slab(fo, [(0, 0.0045), (0, zf)], W, caps=(False, True)))
            for h in _receptacle_holes():
                hh = np.array(flip_dy([(x, y + dy) for x, y in h]))
                ms.append(cap2d(hh, (), zf + 0.0003, 1, "M_PlasticBlack"))
    if q == 0:
        ms += dome_screw(0.0033, 0.0011, PLATE_FRONT - 0.0003, 12, W, "M_PlasticBlack", slot_ang=90)
    else:
        ms.append(put(lathe([(0, 0), (.0033, 0), (.0022, .0008), (0, .0011)], 6, W), T(0, PLATE_FRONT - .0003, 0)))
    return [put(m, M) for m in ms], []


# =================================================================== 1960 ultrasonic remote ("clicker")
RM_W, RM_H, RM_L = 0.050, 0.034, 0.150

def remote(q):
    """Brown Bakelite brick with a brass top plate and four chrome bar keys that strike tuned rods inside
    (ultrasonic, no batteries, no window). Front end (+Z, aimed at the set) has a slotted sound port."""
    ms = []; W, H, L = RM_W, RM_H, RM_L
    body = rbox(W, H, L, Lq(q, 0.010, 0.010, 0.008), Lq(q, 4, 2, 1), "M_El_BakeliteBrown", div=(Lq(q, 1, 0, 0), 0, Lq(q, 3, 1, 0)))
    # slight wedge: front end 4 mm lower than the back
    t = (body.P[:, 2] + L / 2) / L; body.P[:, 1] *= 1 - 0.12 * t * (body.P[:, 1] / H)
    weld_normals(body); ms.append(body)
    ytop = lambda z: H * (1 - 0.12 * (z + L / 2) / L)
    # brass top plate (follows the wedge: built flat, then sheared)
    pw, pl = 0.040, 0.124
    pt = 0.0012
    ps, pr = rr_slab(pw, pl, 0.005, [(0, -0.0006), (0, pt - 0.0003), (-0.0003, pt)], Lq(q, 3, 2, 1), "M_Brass")
    plate = merge([ps, cap2d(pr, (), pt, 1, "M_Brass")])
    plate.P[:, 1] += ytop(plate.P[:, 2]) - 0.0004; box_uv(plate); ms.append(plate)
    yp = lambda z: ytop(z) - 0.0004 + pt
    bars = [(0.040, "CHANNEL UP"), (0.012, "CHANNEL DOWN"), (-0.016, "ON - OFF"), (-0.044, "MUTE")]
    for z, word in bars:
        b = rbox(0.033, 0.0075, 0.0135, Lq(q, 0.003, 0.0025, 0), Lq(q, 2, 1, 0), "M_Aluminium", div=(Lq(q, 1, 0, 0), 0, 0))
        b.P[:, 1] *= 1 + 0.35 * np.clip(1 - (b.P[:, 2] / 0.00675) ** 2, 0, 1) * (b.P[:, 1] / 0.0075)  # crowned top
        weld_normals(b)
        ms.append(put(b, T(0, yp(z) - 0.0035, z)))
        if q < 2:
            gap = cap2d(rr_ring(0.0352, 0.0157, 0.0035, 2)[0], (), 0, 1, "M_PlasticBlack")
            ms.append(put(gap, T(0, yp(z) + 0.0002, z)))
        if q == 0:
            wd = 0.030; hgt = wd * 40 / 204; zc = z - 0.0128
            wq = put(grid(wd, hgt, 1, 1, "M_El_Labels"), T(0, yp(zc) + 0.0003, zc))
            atlas_uv(wq, "w:" + word, 0, wd / 2, -wd / 2, 2, zc + hgt / 2, zc - hgt / 2); ms.append(wq)
    if q < 2:
        zc = -0.0565; lw, lh = 0.032, 0.008
        lg = put(grid(lw, lh, 1, 1, "M_El_Labels"), T(0, yp(zc) + 0.0003, zc)); atlas_uv(lg, "logo_tv", 0, lw / 2, -lw / 2, 2, zc + lh / 2, zc - lh / 2); ms.append(lg)
        zc = 0.0565; sw = 0.026; sh = sw * 40 / 192
        sb = put(grid(sw, sh, 1, 1, "M_El_Labels"), T(0, yp(zc) + 0.0003, zc)); atlas_uv(sb, "remote_sub", 0, sw / 2, -sw / 2, 2, zc + sh / 2, zc - sh / 2); ms.append(sb)
        # slotted sound port on the front end
        fv = put(vquad(0.030, 0.014, "M_El_Labels", (0, 0, 0)), T(0, H * 0.88 / 2, L / 2 + 0.0003))
        atlas_uv(fv, "vents", 1, H * 0.44 + 0.007, H * 0.44 - 0.007, 0, -0.015, 0.015); ms.append(fv)
    return ms, [hull_box(0, H / 2, 0, W, H, L)]

# =================================================================== 1960 table television
TV_W, TV_H, TV_DF, TV_DB = 0.640, 0.470, 0.215, 0.205     # cabinet width/height, front box depth, back hood depth
TV_FOOT = 0.012
TV_ZF = 0.210                                              # front face of the walnut frame
SCR_W, SCR_H, SCR_R = 0.440, 0.335, 0.045                  # visible CRT face (21-in, 4:3 rounded rect)
SCR_X, SCR_Y = -0.045, TV_FOOT + 0.255
MASK_Z = TV_ZF - 0.012                                     # brass mask plane (recessed in the walnut frame)
TV_COLX = 0.240                                            # control column centre
CH_Y = TV_FOOT + 0.372
CRT_BULGE = 0.014
TV_NICHE_OFFSET = (0.0, 0.625, 0.005)                      # origin in MediaBuiltin space (deck top, centred, 8 mm off the niche back)

def crt_face(mat, q):
    """Bulged CRT glass, rounded-rect outline, 0-1 UVs (u right, v down); node 'Screen'."""
    nu, nv = Lq(q, 16, 10, 4), Lq(q, 12, 8, 3)
    us = np.linspace(-SCR_W / 2, SCR_W / 2, nu + 1); vs = np.linspace(-SCR_H / 2, SCR_H / 2, nv + 1)
    X, Y = np.meshgrid(us, vs, indexing="ij")
    hw, hh, r = SCR_W / 2, SCR_H / 2, SCR_R
    qx = np.clip(X, -(hw - r), hw - r); qy = np.clip(Y, -(hh - r), hh - r); dx, dy = X - qx, Y - qy
    L = np.sqrt(dx * dx + dy * dy); s = np.where(L > r, r / np.maximum(L, 1e-12), 1.0); X, Y = qx + dx * s, qy + dy * s
    Z = CRT_BULGE * np.clip(1 - (X / (hw * 1.06)) ** 2, 0, 1) ** 0.8 * np.clip(1 - (Y / (hh * 1.06)) ** 2, 0, 1) ** 0.8
    zb = MASK_Z - 0.016
    P = np.c_[X.ravel() + SCR_X, Y.ravel() + SCR_Y, Z.ravel() + zb]
    UV = np.c_[X.ravel() / SCR_W + 0.5, 0.5 - Y.ravel() / SCR_H]
    idx = np.arange(len(P)).reshape(X.shape); I = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]; I += [(a, b, c), (a, c, d)]
    m = Mesh(P, np.tile((0, 0, 1), (len(P), 1)), UV, I, mat)
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); bad = fn[:, 2] < 0; m.I[bad] = m.I[bad][:, ::-1]
    weld_normals(m)
    m.node = "Screen"; m.pivot = (SCR_X, SCR_Y, zb)
    return m

def tv_xy_frame():  # local outline (x, z_l) -> world (x, y): local y -> world +z, local z -> world -y
    return chain(Rx(D(90)))

def knob(r, h, mat, q, cap=None, skirt=None):
    """Period TV knob built along +Y: fluted/knurled-look body with a rounded top (and optional metal insert)."""
    prof = [(0, 0), (r, 0), (r, h * 0.75), (r * 0.92, h * 0.95), (r * 0.7, h), (0, h)]
    if q == 2: prof = [(0, 0), (r, 0), (r, h), (0, h)]
    ms = [lathe(prof, Lq(q, 20, 12, 8), mat, sharp=40)]
    if cap and q < 2: ms.append(lathe([(r * 0.55, h + 0.0002), (r * 0.55, h + 0.0006), (0, h + 0.0006)], Lq(q, 16, 10), cap))
    return ms

def tv_table_21(q):
    ms = []; W, H = TV_W, TV_H; y0 = TV_FOOT; zf = TV_ZF; zb0 = zf - TV_DF
    # walnut wrap (top, sides, bottom) as one rounded sleeve, front edges radiused
    prof = Lq(q, [(-0.012, 0), (-0.004, 0.004), (0, 0.012), (0, TV_DF - 0.014), (-0.004, TV_DF - 0.004), (-0.014, TV_DF)],
              [(-0.012, 0), (0, 0.012), (0, TV_DF - 0.012), (-0.012, TV_DF)], [(0, 0), (0, TV_DF)])
    sl, ring = rr_slab(W, H, 0.022, prof, Lq(q, 4, 2, 1), "M_Walnut"); box_uv(sl, 0)
    M = chain(T(0, y0 + H / 2, zb0), Rx(D(90)))
    ms.append(put(sl, M))
    fw = 0.026                                              # frame border
    mw, mh = W - 2 * fw, H - 2 * fw
    op, _ = rr_ring(mw, mh, 0.010, Lq(q, 3, 2, 1))
    ms.append(put(cap2d(ring, [op], TV_DF, 1, "M_Walnut"), M))
    ms += [put(m, M) for m in hole_walls(op, TV_DF - 0.012, TV_DF, "M_Walnut")]
    ms.append(put(cap2d(ring, (), 0.0, -1, "M_Walnut"), M))
    # brass mask with the CRT opening (local frame: x, z_l = -(y - yc))
    yc = y0 + H / 2
    so, _ = rr_ring(SCR_W + 0.004, SCR_H + 0.004, SCR_R + 0.002, Lq(q, 5, 3, 2)); so = so + (SCR_X, -(SCR_Y - yc))
    Mm = chain(T(0, yc, 0), Rx(D(90)))
    if q < 2:
        ms.append(put(cap2d(op, [so], MASK_Z, 1, "M_El_BrassBrushed"), Mm))
        ms += [put(m, Mm) for m in hole_walls(so, MASK_Z - 0.017, MASK_Z, "M_El_BakeliteBrown")]
        # rolled lip around the picture opening
        path = np.c_[so[:, 0], np.full(len(so), MASK_Z + 0.001), so[:, 1]]; path = np.vstack([path, path[:1]])
        lip = tube(path, 0.0035, Lq(q, 8, 5), "M_El_BrassBrushed", caps=(False, False))
        ms.append(put(lip, Mm))
    else:
        ms.append(put(cap2d(op, [so], MASK_Z, 1, "M_El_BrassBrushed"), Mm))
        ms += [put(m, Mm) for m in hole_walls(so, MASK_Z - 0.017, MASK_Z, "M_El_BakeliteBrown")]
    ms.append(crt_face("M_El_CRTOff", q))
    ms.append(vquad(SCR_W + 0.008, SCR_H + 0.008, "M_El_BakeliteBrown", (SCR_X, SCR_Y, MASK_Z - 0.0172), uv01=False))  # tube funnel backing
    # control column: channel knob with fine-tuning ring, volume (pull on-off), contrast + brightness, speaker grille
    zk = MASK_Z
    Mk = lambda x, y: chain(T(x, y, zk), Rx(D(90)))
    fine = [(0.033, 0), (0.033, 0.006), (0.031, 0.008), (0.026, 0.008), (0.026, 0.0)]
    if q < 2:
        ms.append(put(lathe([(0, 0), (0.037, 0), (0.037, 0.006), (0.035, 0.008), (0.024, 0.008), (0, 0.008)], Lq(q, 28, 16), "M_El_BrassBrushed", sharp=40), Mk(TV_COLX, CH_Y)))
        if q == 0:
            for k in range(24):  # knurls on the fine-tuning ring
                a = 2 * math.pi * k / 24
                ms.append(put(box(0.0016, 0.005, 0.0012, "M_El_BrassBrushed", center=True), Mk(TV_COLX, CH_Y), Ry(a), T(0.0375, 0.0032, 0)))
    chk = knob(0.0165, 0.022, "M_El_BakeliteBrown", q)
    sk = lathe([(0.0315, 0.008), (0.0315, 0.0112), (0.0300, 0.0125), (0.0, 0.0125)], Lq(q, 32, 18, 8), "M_El_Labels", sharp=40)
    atlas_uv(sk, "chan", 0, -0.0315, 0.0315, 2, -0.0315, 0.0315)
    ch = [put(m, T(0, 0.0125, 0)) for m in chk] + [sk]
    if q < 2: ch.append(put(rbox(0.0055, 0.008, 0.032, 0.0018, 1, "M_El_BakeliteBrown", center=True), T(0, 0.0125 + 0.022 + 0.002, 0)))   # grip bar
    piv = (TV_COLX, CH_Y, zk)
    for m in ch:
        m = put(m, Mk(TV_COLX, CH_Y)); m.node = "ChannelKnob"; m.pivot = piv; ms.append(m)
    if q < 2:  # fixed index above the knob
        ms.append(put(lathe([(0, 0), (0.0022, 0), (0.0022, 0.0006), (0, 0.0006)], 6, "M_El_BakeliteBrown"), Mk(TV_COLX, CH_Y + 0.040)))
    for x, y, r, h, word in ((TV_COLX, TV_FOOT + 0.288, 0.0175, 0.020, "VOLUME"), (TV_COLX - 0.022, TV_FOOT + 0.232, 0.012, 0.016, "CONTRAST"),
                             (TV_COLX + 0.022, TV_FOOT + 0.232, 0.012, 0.016, "BRIGHTNESS")):
        ms += [put(m, Mk(x, y)) for m in knob(r, h, "M_El_BakeliteBrown", q, cap="M_El_BrassBrushed")]
    if q < 2:
        def word(wname, x, y, wd):
            hgt = wd * 40 / 204
            m = vquad(wd, hgt, "M_El_Labels", (x, y, zk + 0.0003)); atlas_uv(m, "w:" + wname, 0, x - wd / 2, x + wd / 2, 1, y + hgt / 2, y - hgt / 2); return m
        ms += [word("CHANNEL", TV_COLX, CH_Y + 0.052, 0.050), word("FINE TUNING", TV_COLX, CH_Y - 0.044, 0.056),
               word("VOLUME", TV_COLX, TV_FOOT + 0.262, 0.042), word("PULL ON", TV_COLX, TV_FOOT + 0.312, 0.036),
               word("CONTRAST", TV_COLX - 0.022, TV_FOOT + 0.212, 0.036), word("BRIGHTNESS", TV_COLX + 0.022, TV_FOOT + 0.212, 0.036)]
        lg = vquad(0.110, 0.0275, "M_El_Labels", (SCR_X, TV_FOOT + 0.060, zk + 0.0003)); atlas_uv(lg, "logo_tv", 0, SCR_X - 0.055, SCR_X + 0.055, 1, TV_FOOT + 0.07375, TV_FOOT + 0.04625)
        ms.append(lg)
    # speaker grille: horizontal brass bars over a brown cloth-backed opening
    gx0, gx1, gy0, gy1 = TV_COLX - 0.040, TV_COLX + 0.040, TV_FOOT + 0.045, TV_FOOT + 0.185
    ms.append(vquad(gx1 - gx0, gy1 - gy0, "M_El_BakeliteBrown", (TV_COLX, (gy0 + gy1) / 2, zk + 0.0004), uv01=False))
    if q < 2:
        nb = 14
        for i in range(nb):
            y = gy0 + (i + 0.5) * (gy1 - gy0) / nb
            ms.append(bar_x(gx0 - 0.003, gx1 + 0.003, y, zk + 0.002, 0.0021, 0.0015, "M_El_BrassBrushed"))
    # back hood (tapered, brown hardboard look) with vent slots
    hd = TV_DB; hw0, hh0, hw1, hh1 = W - 0.04, H - 0.04, 0.36, 0.30
    hood = rbox(1.0, 1.0, hd, Lq(q, 0.012, 0.01, 0), Lq(q, 2, 1, 0), "M_El_BakeliteBrown", center=True)
    hood.P[:, :2] = np.clip(hood.P[:, :2], -0.5, 0.5)
    t_ = (hd / 2 - hood.P[:, 2]) / hd   # 0 at front (z=+hd/2), 1 at back
    sx = hw0 + (hw1 - hw0) * t_; sy = hh0 + (hh1 - hh0) * t_
    hood.P[:, 0] *= sx; hood.P[:, 1] *= sy
    weld_normals(hood); fix_winding(hood); box_uv(hood)
    hood = put(hood, T(0, y0 + 0.02 + hh0 / 2, zb0 - hd / 2 + 0.001))
    ms.append(hood)
    if q < 2:
        vz = zb0 - hd + 0.0003
        v = put(vquad(0.20, 0.14, "M_El_Labels", (0, 0, 0)), T(0, y0 + 0.02 + hh0 / 2, vz - 0.0003), Ry(D(180)))
        atlas_uv(v, "vents", 0, -0.1, 0.1, 1, y0 + 0.02 + hh0 / 2 + 0.07, y0 + 0.02 + hh0 / 2 - 0.07); ms.append(v)
    # feet
    for sx_ in (-1, 1):
        for sz_ in (-1, 1):
            ms.append(put(lathe([(0, 0), (0.013, 0), (0.013, 0.004), (0.010, TV_FOOT + 0.001), (0, TV_FOOT + 0.001)], Lq(q, 12, 8, 6), "M_El_BakeliteBrown", sharp=40), T(sx_ * 0.26, 0, zb0 + sz_ * 0.08 + 0.10)))
    # rabbit ears: brown Bakelite base with a selector knob, two 3-section chrome telescoping rods
    ay = y0 + H; az = zb0 + 0.11
    base = [(0, 0), (0.055, 0), (0.055, 0.004), (0.05, 0.016), (0.035, 0.030), (0.012, 0.036), (0, 0.036)]
    ms.append(put(lathe(base if q < 2 else [(0, 0), (0.055, 0), (0.03, 0.034), (0, 0.036)], Lq(q, 24, 14, 8), "M_El_BakeliteBrown", sharp=40), T(0, ay, az), S(1.25, 1, 0.8)))
    if q < 2:
        ms.append(put(lathe([(0, 0), (0.009, 0), (0.009, 0.010), (0.007, 0.012), (0, 0.012)], 12, "M_El_BrassBrushed", sharp=40), T(0, ay + 0.018, az + 0.026), Rx(D(55))))
    for sx_ in (-1, 1):
        a = D(38); b = D(12)
        dirv = np.array([sx_ * math.sin(a), math.cos(a) * math.cos(b), -math.cos(a) * math.sin(b)])
        p0 = np.array([sx_ * 0.012, ay + 0.032, az])
        segs = [(0.0, 0.16, 0.0032), (0.16, 0.30, 0.0024), (0.30, 0.43, 0.0017)]
        for s0, s1, rr in segs:
            ms.append(tube([p0 + dirv * s0, p0 + dirv * s1], rr, Lq(q, 8, 6, 4), "M_Aluminium"))
            if q == 0: ms.append(tube([p0 + dirv * (s1 - 0.006), p0 + dirv * s1], rr + 0.0007, 8, "M_Aluminium"))
        if q < 2: ms.append(sphere(0.0042, Lq(q, 10, 6), Lq(q, 6, 4), "M_Aluminium", tuple(p0 + dirv * 0.433)))
    hulls = [hull_box(0, y0 + H / 2, zb0 + TV_DF / 2, W, H, TV_DF), hull_box(0, y0 + 0.02 + hh0 / 2, zb0 - hd / 2, hw0, hh0, hd),
             hull_box(0, y0 / 2, zb0 + 0.10, 0.56, y0, 0.20)]
    return ms, hulls

def tv_screen_on(q):
    return [crt_face("M_El_CRTOn", 0)], []
# =================================================================== record player (1960 component transcription turntable)
RP_PC = np.array([-0.04, 0.0, 0.0])           # platter centre (x, -, z)
RP_FOOT = 0.010                               # rubber pucks
RP_TOP = 0.088                                # walnut plinth top
RP_DECK = 0.091                               # enamelled deck plate top
PL_Y0, PL_Y1 = 0.094, 0.1185                  # heavy cast platter underside / rim top
MAT_Y = 0.1210                                # rubber mat top
REC_Y0, REC_Y1 = MAT_Y, MAT_Y + 0.0018        # record bottom / playing surface
ARM_P = np.array([0.150, REC_Y1 + 0.0217, -0.085])  # tonearm pivot (arm tube height)

def along(m, a, b):
    """Map a mesh built along +Y (from 0 to |b-a|) onto the segment a->b."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d); d /= L
    y = np.array([0, 1.0, 0]); v = np.cross(y, d); s = np.linalg.norm(v); c = np.dot(y, d)
    if s < 1e-9: R = np.eye(4) if c > 0 else Rx(math.pi)
    else:
        v /= s; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R3 = np.eye(3) + K * s + K @ K * (1 - c)
        R = np.eye(4); R[:3, :3] = R3
    return put(m, T(*a), R)

def band_uv(m, name, R, y0, y1):
    """Lathe band -> atlas rect: angle left->right, y1 (top) -> image top."""
    x, y, w, h = LAB[name]; u = m.UV[:, 0] / (2 * math.pi * R); v = (y1 - m.P[:, 1]) / (y1 - y0)
    m.UV = np.c_[(x + 0.5 + u * (w - 1)) / AT, (y + 0.5 + v * (h - 1)) / AT]; return m

def record_player(q):
    seg = Lq(q, 64, 40, 20); ms = []; pc = RP_PC; ya = ARM_P[1]
    W, Dp = 0.42, 0.34
    # walnut plinth on four rubber pucks
    ms.append(put(rbox(W, RP_TOP - RP_FOOT, Dp, Lq(q, 0.008, 0.008, 0.004), Lq(q, 3, 1, 1), "M_Walnut"), T(0, RP_FOOT, 0)))
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms.append(put(lathe([(0, 0.0), (0.016, 0.0), (0.0175, 0.003), (0.0175, RP_FOOT + 0.0005), (0, RP_FOOT + 0.0005)], Lq(q, 16, 10, 6), "M_PlasticBlack", sharp=50), T(sx * 0.165, 0, sz * 0.13)))
    # enamelled steel deck plate set into the walnut
    dk, dr = rr_slab(0.400, 0.320, 0.006, Lq(q, [(0, RP_TOP - 0.001), (0, RP_DECK - 0.0008), (-0.0008, RP_DECK)], [(0, RP_TOP - .001), (0, RP_DECK)]), Lq(q, 3, 2, 1), "M_El_DeckEnamel")
    ms += [dk, cap2d(dr, (), RP_DECK, 1, "M_El_DeckEnamel")]
    # dark well around the platter (idler-drive deck cut-out)
    if q < 2:
        ms.append(put(lathe([(0.1490, RP_DECK + 0.0003), (0.1550, RP_DECK + 0.0003)][::-1], seg, "M_PlasticBlack"), T(pc[0], 0, pc[2])))
    # heavy cast platter: deep rim carrying the strobe ring, rubber mat, record, label, spindle
    pr = 0.1500
    pl = [(0, PL_Y0), (pr - 0.006, PL_Y0), (pr - 0.0015, PL_Y0 + 0.0015), (pr, PL_Y0 + 0.004), (pr, PL_Y1 - 0.0012), (pr - 0.0009, PL_Y1), (pr - 0.004, PL_Y1), (0, PL_Y1)]
    if q == 2: pl = [(0, PL_Y0), (pr, PL_Y0), (pr, PL_Y1), (0, PL_Y1)]
    ms.append(put(lathe(pl, seg, "M_Aluminium", sharp=35), T(pc[0], 0, pc[2])))
    if q < 2:   # strobe dots printed round the rim
        sy0, sy1 = PL_Y0 + 0.006, PL_Y1 - 0.003
        sb = band_uv(lathe([(pr + 0.0003, sy0), (pr + 0.0003, sy1)], Lq(q, 128, 64), "M_El_Labels"), "strobe", pr + 0.0003, sy0, sy1)
        ms.append(put(sb, T(pc[0], 0, pc[2])))
    ms.append(put(lathe([(0, RP_DECK), (0.030, RP_DECK), (0.030, PL_Y0 + 0.0002), (0, PL_Y0 + 0.0002)], Lq(q, 20, 12, 8), "M_PlasticBlack"), T(pc[0], 0, pc[2])))
    mat = [(0, PL_Y1 - 0.0002), (0.1460, PL_Y1 - 0.0002), (0.1460, MAT_Y - 0.0004), (0.1452, MAT_Y), (0, MAT_Y)]
    ms.append(put(lathe(mat if q < 2 else [(0, PL_Y1), (0.146, PL_Y1), (0.146, MAT_Y), (0, MAT_Y)], seg, "M_PlasticBlack", sharp=40), T(pc[0], 0, pc[2])))
    R = REC_R; r0 = REC_Y0 + 0.0007
    rp = [(0.0036, r0), (R - 0.0007, r0), (R, r0 + 0.0005), (R, REC_Y1 - 0.0005), (R - 0.0007, REC_Y1), (0.0036, REC_Y1), (0.0036, r0)]
    if q == 2: rp = [(0, r0), (R, r0), (R, REC_Y1), (0, REC_Y1)]
    rec = lathe(rp[:-1] if q < 2 else rp, seg, "M_El_Vinyl", sharp=50)
    rec.UV = np.c_[rec.P[:, 0] / (2 * R) + 0.5, rec.P[:, 2] / (2 * R) + 0.5]
    ms.append(put(rec, T(pc[0], 0, pc[2])))
    lab = lathe([(0.0505, REC_Y1 + 0.0001), (0.0505, REC_Y1 + 0.0003), (0, REC_Y1 + 0.0003)], Lq(q, 40, 24, 12), "M_El_Labels")
    atlas_uv(lab, "record", 0, -0.0505, 0.0505, 2, -0.0505, 0.0505)
    ms.append(put(lab, T(pc[0], 0, pc[2])))
    ms.append(put(lathe([(0, PL_Y1), (0.0035, PL_Y1), (0.0035, REC_Y1 + 0.0125), (0.0026, REC_Y1 + 0.014), (0, REC_Y1 + 0.0145)], 10, "M_Aluminium", sharp=50), T(pc[0], 0, pc[2])))
    # ---- tonearm (at rest): turned pillar, straight tube, plug-in headshell, counterweight
    P = ARM_P
    a = D(-4); dirv = np.array([math.sin(a), 0, math.cos(a)]); J = P + 0.178 * dirv
    a2 = a + D(-22); hv = np.array([math.sin(a2), 0, math.cos(a2)])
    ms.append(put(lathe([(0, RP_DECK), (0.030, RP_DECK), (0.030, RP_DECK + 0.004), (0.0275, RP_DECK + 0.0065), (0.016, RP_DECK + 0.0085), (0.0135, RP_DECK + 0.011), (0.0135, ya - 0.009), (0, ya - 0.009)], Lq(q, 24, 14, 8), "M_Aluminium", sharp=50), T(P[0], 0, P[2])))
    ms.append(put(lathe([(0, ya - 0.009), (0.0125, ya - 0.009), (0.0125, ya + 0.006), (0.010, ya + 0.0095), (0, ya + 0.010)], Lq(q, 18, 12, 6), "M_Aluminium", sharp=50), T(P[0], 0, P[2])))
    if q < 2:   # black bearing cap
        ms.append(put(lathe([(0, ya + 0.0094), (0.0085, ya + 0.0094), (0.0075, ya + 0.0118), (0, ya + 0.0122)], 14, "M_PlasticBlack", sharp=50), T(P[0], 0, P[2])))
    back = P - 0.062 * dirv
    ms.append(tube([back, J], 0.0042, Lq(q, 12, 8, 5), "M_Aluminium"))
    cw = lathe([(0, 0), (0.0175, 0), (0.0180, 0.0012), (0.0180, 0.024), (0.0168, 0.0255), (0.009, 0.027), (0, 0.027)] if q < 2 else [(0, 0), (0.018, 0), (0.018, 0.027), (0, 0.027)], Lq(q, 20, 12, 8), "M_PlasticBlack", sharp=50)
    ms.append(along(cw, P - 0.034 * dirv, P - 0.061 * dirv))
    if q < 2:   # headshell bayonet collar (removable shell)
        ms.append(along(lathe([(0, 0), (0.0058, 0), (0.0058, 0.010), (0.0052, 0.012), (0, 0.012)], 10, "M_Aluminium", sharp=50), J - 0.004 * dirv, J + 0.008 * dirv))
        ms.append(along(lathe([(0, 0), (0.0061, 0), (0.0061, 0.002), (0, 0.002)], 10, "M_PlasticBlack"), J - 0.001 * dirv, J + 0.001 * dirv))
    H = J + 0.006 * dirv + 0.024 * hv
    ang = math.atan2(hv[0], hv[2])
    ms.append(put(rbox(0.019, 0.0028, 0.048, Lq(q, 0.0012, 0), Lq(q, 1, 0), "M_Aluminium", center=True), T(H[0], ya - 0.0006, H[2]), Ry(ang)))
    if q < 2:
        side = np.array([hv[2], 0, -hv[0]])
        f0 = H + 0.014 * hv + 0.0095 * side + np.array([0, -0.0008, 0])
        lift = [f0, f0 + 0.008 * side + np.array([0, 0.002, 0]), f0 + 0.016 * side + np.array([0, 0.006, 0])]
        ms.append(tube(chaikin(lift, 1), 0.0012, 6, "M_Aluminium"))
    cy = ya - 0.0019
    ms.append(put(rbox(0.0165, 0.017, 0.026, Lq(q, 0.0012, 0), Lq(q, 1, 0), "M_PlasticBlack", center=True), T(H[0], cy - 0.0085, H[2]), Ry(ang), T(0, 0, 0.004)))
    if q == 0:
        tip0 = H + 0.0165 * hv + np.array([0, -0.0145, 0]); tip1 = tip0 + 0.004 * hv + np.array([0, -0.0035, 0])
        ms.append(tube([tip0, tip1], 0.0004, 5, "M_Aluminium"))
        for sx in (-1, 1):
            pS = H + sx * 0.0066 * np.array([hv[2], 0, -hv[0]]) + 0.002 * hv
            ms.append(put(lathe([(0, 0), (0.0016, 0), (0.0012, 0.0008), (0, 0.0009)], 6, "M_Aluminium"), T(pS[0], ya + 0.0008, pS[2])))
    # arm rest post with clip
    rest = P + 0.150 * dirv
    ms.append(put(lathe([(0, RP_DECK), (0.0075, RP_DECK), (0.0050, RP_DECK + 0.004), (0.0045, ya - 0.0085), (0, ya - 0.0085)], Lq(q, 12, 8, 6), "M_Aluminium", sharp=50), T(rest[0], 0, rest[2])))
    ms.append(put(rbox(0.013, 0.006, 0.009, Lq(q, 0.0015, 0), Lq(q, 1, 0), "M_PlasticBlack", center=True), T(rest[0], ya - 0.0058, rest[2]), Ry(a)))
    # controls: 4-speed selector with pointer knob, reject/off lever, legends, nameplate
    kx, kz = -0.168, 0.128
    ms.append(put(lathe([(0, RP_DECK), (0.0145, RP_DECK), (0.0145, RP_DECK + 0.0025), (0.0125, RP_DECK + 0.0035), (0.0115, RP_DECK + 0.014), (0.0100, RP_DECK + 0.0155), (0, RP_DECK + 0.016)], Lq(q, 24, 12, 8), "M_PlasticBlack", sharp=50), T(kx, 0, kz)))
    th = D(160); phi = math.atan2(math.cos(th), math.sin(th))      # pointer at 33 on the printed ring
    ms.append(put(rbox(0.0035, 0.004, 0.022, Lq(q, 0.0012, 0), Lq(q, 1, 0), "M_PlasticBlack", center=True), T(kx, RP_DECK + 0.0175, kz), Ry(phi)))   # grip bar
    if q < 2:
        ms.append(put(box(0.0016, 0.0004, 0.0065, "M_Aluminium", center=True), T(kx + 0.0072 * math.cos(th), RP_DECK + 0.0197, kz + 0.0072 * math.sin(th)), Ry(phi)))
        sp = put(grid(0.060, 0.060, 1, 1, "M_El_Labels"), T(kx, RP_DECK + 0.0003, kz)); atlas_uv(sp, "speed", 0, kx - 0.030, kx + 0.030, 2, kz - 0.030, kz + 0.030); ms.append(sp)
    bx, bz = 0.168, 0.136
    ms.append(put(rbox(0.030, 0.004, 0.010, Lq(q, 0.0015, 0), Lq(q, 1, 0), "M_Aluminium", center=True), T(bx, RP_DECK + 0.002, bz)))   # escutcheon
    ms.append(put(rbox(0.007, 0.010, 0.016, Lq(q, 0.002, 0), Lq(q, 1, 0), "M_PlasticBlack", center=True), T(bx + 0.006, RP_DECK + 0.007, bz), Rz(D(-18))))  # lever
    if q < 2:
        st = put(grid(0.036, 0.00576, 1, 1, "M_El_Labels"), T(bx, RP_DECK + 0.0003, bz - 0.0115)); atlas_uv(st, "startstop", 0, bx - 0.018, bx + 0.018, 2, bz - 0.0115 - 0.00288, bz - 0.0115 + 0.00288); ms.append(st)
        lg = put(grid(0.080, 0.015, 1, 1, "M_El_Labels"), T(0.088, RP_DECK + 0.0003, 0.138)); atlas_uv(lg, "logo_audio", 0, 0.048, 0.128, 2, 0.138 - 0.0075, 0.138 + 0.0075); ms.append(lg)
    hulls = [hull_box(0, RP_TOP / 2, 0, W, RP_TOP, Dp), hull_box(pc[0], (RP_DECK + REC_Y1) / 2, pc[2], 0.30, REC_Y1 - RP_DECK, 0.30)]
    return ms, hulls

REG["RecordPlayer"] = (record_player, "Props", 3, "hi-fi credenza top",
    "1960 component transcription turntable, 420 x 340 x 158 mm, open (no dust cover): oiled walnut plinth on rubber pucks, "
    "cream hammer-enamel steel deck, heavy cast platter with 60 Hz strobe bars round the rim (33/45/78 rows) in a dark idler-drive well, "
    "ribbed rubber mat, LP with groove normal/roughness maps and centre label (FENNWICK 'Quiet Hours', stereo), spindle; straight "
    "tonearm at rest on a turned pillar with black counterweight and plug-in headshell (bayonet collar, finger lift, cartridge, stylus), "
    "arm-rest clip; 4-speed selector 16/33/45/78 with grip-bar knob, reject/off lever, printed legends and nameplate. "
    "Hull 0 = plinth, hull 1 = platter. Origin bottom centre, front +Z.")
# =================================================================== bookshelf speaker (1960 acoustic suspension)
SPK_W, SPK_H, SPK_D, SPK_T = 0.180, 0.300, 0.220, 0.015
SPK_FOOT = 0.002

def spk_xf(zback):  # local y -> world +z, local z -> world -y (outline in (x, -y))
    return chain(T(0, SPK_FOOT + SPK_H / 2, zback), Rx(D(90)))

def speaker(q):
    ms = []; W, H, Dp, t = SPK_W, SPK_H, SPK_D, SPK_T
    zf, zbk = Dp / 2, -Dp / 2; zbaf = zf - 0.024; n = Lq(q, 3, 2, 1)
    M = spk_xf(zbk)
    prof = Lq(q, [(-0.0025, 0), (-0.0008, 0.0006), (0, 0.0025), (0, Dp - 0.0025), (-0.0008, Dp - 0.0006), (-0.0025, Dp)],
              [(-0.0025, 0), (0, 0.0025), (0, Dp - 0.0025), (-0.0025, Dp)], [(0, 0), (0, Dp)])
    sl, ring = rr_slab(W, H, 0.004, prof, n, "M_Walnut"); box_uv(sl, 1)
    ms.append(put(sl, M))
    ow, oh = W - 2 * t, H - 2 * t
    if q < 2:
        op, _ = rr_ring(ow, oh, 0.002, n)
        front = cap2d(ring, [op], Dp, 1, "M_Walnut"); ms.append(put(front, M))
        ms += [put(m, M) for m in hole_walls(op, Dp - (zf - zbaf), Dp, "M_Walnut")]
        # baffle with the woofer cut-out
        wy, ty = 0.105, 0.236     # driver centres above the cabinet bottom
        wz = -(wy - H / 2)
        bf = cap2d(op, [outline_circle(0.0585, Lq(q, 32, 20))[::1] and [(x, z + wz) for x, z in outline_circle(0.0585, Lq(q, 32, 20))]], Dp - (zf - zbaf), 1, "M_El_Rubber")
        ms.append(put(bf, M))
        Md = lambda yy: chain(T(0, SPK_FOOT + yy, zbaf), Rx(D(90)))
        sg = Lq(q, 32, 20)
        fr = [(0.066, 0.0), (0.066, 0.0025), (0.0625, 0.0032), (0.0595, 0.0032), (0.0585, 0.0015)]
        sur = [(0.0585, 0.0015)] + arc_pts(0.0545, 0.0015, 0.004, 0, 180, Lq(q, 6, 3))[1:]
        cone = [(0.0505, 0.0015), (0.040, -0.004), (0.031, -0.0085), (0.024, -0.0115)]
        cap = [(0.024, -0.0115), (0.022, -0.0085), (0.016, -0.0055), (0.008, -0.0042), (0, -0.0038)]
        ms += [put(lathe(fr, sg, "M_PlasticBlack", sharp=40), Md(wy)), put(lathe(sur, sg, "M_El_Rubber", sharp=60), Md(wy)),
               put(lathe(cone, sg, "M_El_Rubber", sharp=60), Md(wy)), put(lathe(cap, Lq(q, 24, 14), "M_PlasticBlack", sharp=60), Md(wy))]
        if q == 0:  # four frame screws
            for k in range(4):
                a = D(45 + 90 * k)
                ms.append(put(lathe([(0, 0), (0.0022, 0), (0.0016, 0.0012), (0, 0.0014)], 6, "M_PlasticBlack"), Md(wy), T(0.0628 * math.cos(a), 0.0030, 0.0628 * math.sin(a))))
        tw = [(0.032, 0.0), (0.032, 0.002), (0.029, 0.0042), (0.017, 0.0042), (0.0145, 0.0022), (0.0138, 0.0022)]
        dome = [(0.0138, 0.0022), (0.012, 0.0055), (0.008, 0.0078), (0, 0.0088)]
        ms += [put(lathe(tw, sg, "M_PlasticBlack", sharp=40), Md(ty)), put(lathe(dome, Lq(q, 20, 12), "M_El_Rubber", sharp=60), Md(ty))]
        # back: sealed walnut back (acoustic suspension, no port), terminal plate with brass binding posts
        ms.append(put(cap2d(ring, (), 0.0, -1, "M_Walnut"), M))
        cup, cr = rr_slab(0.052, 0.072, 0.006, [(0, 0), (0, 0.002), (-0.001, 0.003)], n, "M_PlasticBlack")
        Mc = chain(T(0, SPK_FOOT + 0.085, zbk), Rx(D(-90)))
        ms += [put(cup, Mc), put(cap2d(cr, (), 0.003, 1, "M_PlasticBlack"), Mc)]
        for dx in (-0.012, 0.012):
            post = [(0, 0), (0.0055, 0), (0.0055, 0.006), (0.0045, 0.0065), (0.0045, 0.013), (0.0052, 0.0135), (0.0052, 0.017), (0.004, 0.018), (0, 0.018)]
            ms.append(put(lathe(post if q == 0 else [(0, 0), (0.0055, 0), (0.0055, 0.018), (0, 0.018)], Lq(q, 12, 8), "M_Brass", sharp=40), T(dx, SPK_FOOT + 0.085, zbk - 0.003), Rx(D(-90))))
    else:
        ms.append(put(cap2d(ring, (), Dp, 1, "M_Walnut"), M)); ms.append(put(cap2d(ring, (), 0.0, -1, "M_Walnut"), M))
    # removable grille (node "Grille")
    gw, gh, gd = ow - 0.002, oh - 0.002, 0.010
    if q == 2:
        gq = vquad(gw, gh, "M_El_GrilleCloth", (0, SPK_FOOT + H / 2, zf + 0.0003), uv01=False); box_uv(gq)
        g = [gq]
    else: g = [put(rbox(gw, gh, gd, Lq(q, 0.003, 0.003, 0), Lq(q, 2, 1, 0), "M_El_GrilleCloth", div=(Lq(q, 2, 0, 0), Lq(q, 3, 0, 0), 0), center=True), T(0, SPK_FOOT + H / 2, zf - 0.002 - gd / 2 + (0.0003 if q == 2 else 0)))]
    if q < 2:
        by = SPK_FOOT + t + 0.026; bz = zf - 0.002
        g.append(put(rbox(0.044, 0.010, 0.0014, 0.0006, 1, "M_Brass", center=True), T(0, by, bz + 0.0007)))
        lg = vquad(0.036, 0.0075, "M_El_Labels", (0, by, bz + 0.0014 + 0.0003)); atlas_uv(lg, "logo_badge", 0, -0.018, 0.018, 1, by + 0.00375, by - 0.00375); g.append(lg)
    for m in g: m.node = "Grille"; m.pivot = (0.0, SPK_FOOT + H / 2, zf - 0.002 - gd)
    ms += g
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms.append(put(lathe([(0, 0), (0.008, 0), (0.008, SPK_FOOT + 0.0005), (0, SPK_FOOT + 0.0005)], Lq(q, 10, 6, 4), "M_El_Rubber"), T(sx * 0.068, 0, sz * 0.085)))
    return ms, [hull_box(0, SPK_FOOT + H / 2, 0, W, H, Dp)]

REG["Speaker_Bookshelf"] = (speaker, "Electronics", 3, "hi-fi credenza top (pair)",
    "1960 acoustic-suspension bookshelf speaker 180 x 302 x 220 mm, sealed box (no port): oiled walnut sleeve with rounded edges, "
    "recessed black baffle with 5.25-in paper-cone woofer (frame, roll surround, cone, dust cap, screws) and 1-in tweeter, "
    "removable wheat grille-cloth panel with small brass FENNWICK badge as node 'Grille' (pivot at its back centre: translate +Z / "
    "hide to remove), brass binding posts on the back, felt-rubber pads. Use two instances. Origin bottom centre, front +Z.")


# =================================================================== 1960 tube stereo receiver
RX_W, RX_H, RX_D, RX_FOOT = 0.400, 0.130, 0.330, 0.008
RX_ZF = 0.158                                    # brass faceplate front (cheeks and top reach 0.165)
RX_DIAL = (0.0, 0.088, 0.300, 0.034)              # dial window centre x, y, width, height
RX_DECK = 0.046                                   # chassis deck top (tubes stand on it)

def rx_knob(q, r, h, skirt_r):
    """Black Bakelite knob with a brass skirt and brass index line, built along +Y (rotate to face +Z)."""
    ms = []
    prof = [(0, 0), (r, 0), (r, h * 0.70), (r * 0.94, h * 0.92), (r * 0.80, h), (0, h)]
    if q == 2: prof = [(0, 0), (r, 0), (r, h), (0, h)]
    ms.append(lathe(prof, Lq(q, 18, 12, 8), "M_PlasticBlack", sharp=40))
    sk = [(0, 0), (skirt_r, 0), (skirt_r, 0.0012), (r, 0.0030), (0, 0.0030)]
    ms.append(lathe(sk if q < 2 else [(0, 0), (skirt_r, 0), (skirt_r, 0.002), (0, 0.002)], Lq(q, 20, 14, 8), "M_El_BrassBrushed", sharp=40))
    if q < 2:
        ms.append(put(box(0.0012, 0.0005, r * 0.75, "M_El_BrassBrushed", center=True), T(0, h + 0.0002, -r * 0.42)))   # index line, at 12 o'clock
    return ms

def hifi_receiver(q):
    ms = []; W, H, Dp, F = RX_W, RX_H, RX_D, RX_FOOT
    zf, zb = Dp / 2, -Dp / 2; ch = 0.020                       # walnut cheek thickness
    xi = W / 2 - ch                                            # inner face of the cheeks
    ytop = H - 0.016                                           # underside of the walnut top
    # walnut case: two end cheeks and a solid top over the front half; the rear half is a slotted steel cover
    for sx in (-1, 1):
        ms.append(put(rbox(ch, H - F, Dp, Lq(q, 0.006, 0.006, 0.003), Lq(q, 2, 1, 1), "M_Walnut", grain=2), T(sx * (W / 2 - ch / 2), F, 0)))
    zs = 0.030                                                 # walnut top runs from the front back to zs
    tw = 2 * xi + 0.002
    ms.append(put(rbox(tw, 0.016, zf - zs, Lq(q, 0.004, 0.004, 0), Lq(q, 2, 1, 0), "M_Walnut", grain=0), T(0, ytop, (zf + zs) / 2)))
    ns = Lq(q, 9, 9, 0)
    if ns:
        pitch = (zs - 0.004 - (zb + 0.012)) / ns
        for i in range(ns):
            zc = zs - 0.004 - pitch * (i + 0.5)
            ms.append(bar_x(-tw / 2, tw / 2, H - 0.0016, zc, 0.0009, pitch * 0.22, "M_PlasticBlack"))
        ms.append(put(rbox(tw, 0.012, 0.012, Lq(q, 0.002, 0), Lq(q, 1, 0), "M_PlasticBlack"), T(0, H - 0.012, zb + 0.006)))   # rear rail
        for sx in (-1, 1):   # slot side rails
            ms.append(put(box(0.006, 0.004, zs - zb, "M_PlasticBlack", center=True), T(sx * (xi - 0.003), H - 0.003, (zs + zb) / 2)))
    else:
        ms.append(put(box(tw, 0.002, zs - zb, "M_PlasticBlack"), T(0, H - 0.002, (zs + zb) / 2)))
    # bottom plate, back panel, feet
    ms.append(put(box(2 * xi, 0.004, Dp - 0.004, "M_PlasticBlack"), T(0, F, -0.002)))
    ms.append(put(box(2 * xi, H - F - 0.004, 0.003, "M_PlasticBlack"), T(0, F + 0.002, zb + 0.0015)))
    if q < 2:
        bv = put(vquad(0.16, 0.05, "M_El_Labels", (0, 0, 0)), T(-0.08, 0.075, zb - 0.0003), Ry(D(180)))
        atlas_uv(bv, "vents", 0, -0.0, -0.16, 1, 0.1, 0.05); ms.append(bv)
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms.append(put(lathe([(0, 0), (0.011, 0), (0.012, 0.002), (0.012, F + 0.0005), (0, F + 0.0005)], Lq(q, 10, 8, 6), "M_PlasticBlack", sharp=50), T(sx * (W / 2 - 0.030), 0, sz * (Dp / 2 - 0.030))))
    # brass faceplate (recessed 7 mm behind the walnut)
    fp_h = ytop - F - 0.002
    ms.append(put(rbox(2 * xi, fp_h, 0.004, Lq(q, 0.0012, 0), Lq(q, 1, 0), "M_El_BrassBrushed", grain=1), T(0, F + 0.002, zf - 0.007 - 0.002)))
    if q < 2:   # dark reveal between faceplate and walnut top
        ms.append(put(box(2 * xi, 0.0035, 0.004, "M_PlasticBlack"), T(0, ytop - 0.0035, zf - 0.009)))
    # ---- dial: black bezel, lit glass (node "DialLamp"), pointer
    dx, dy, dw, dh = RX_DIAL; Mf = chain(T(0, 0, RX_ZF), Rx(D(90)))   # local y = out of the faceplate, local z = -y
    op, _ = rr_ring(dw, dh, 0.003, Lq(q, 2, 1, 1))
    op = [(x + dx, z - dy) for x, z in op]
    bz_, br = rr_slab(dw + 0.010, dh + 0.010, 0.005, Lq(q, [(0, 0), (0, 0.0016), (-0.0008, 0.0024)], [(0, 0), (0, 0.0024)]), Lq(q, 2, 1, 1), "M_PlasticBlack")
    ms.append(put(bz_, Mf, T(dx, 0, -dy)))
    ms.append(put(cap2d([(x + dx, z - dy) for x, z in br], [op], 0.0024, 1, "M_PlasticBlack"), Mf))
    if q < 2: ms += [put(m, Mf) for m in hole_walls(op, 0.0, 0.0024, "M_PlasticBlack")]
    lamp = []
    gl = vquad(dw, dh, "M_El_DialLit", (dx, dy, RX_ZF + (0.0004 if q < 2 else 0.0026)))
    gl.UV = np.c_[(gl.P[:, 0] - (dx - dw / 2)) / dw * 0.86, (dy + dh / 2 - gl.P[:, 1]) / dh]
    lamp.append(gl)
    if q < 2:   # pointer at FM 98 (scale 0.05..0.83 of the texture width over u 0..0.86)
        px = dx - dw / 2 + (0.05 + (98 - 88) / 20 * 0.78) / 0.86 * dw
        ms.append(put(box(0.0014, dh * 0.92, 0.0012, "M_PlasticBlack", center=True), T(px, dy, RX_ZF + 0.0014)))
    # ---- knobs and legends
    ky = 0.040
    knobs = [(-0.150, "SELECTOR", 0.0135), (-0.075, "BASS", 0.0115), (0.0, "TREBLE", 0.0115), (0.075, "VOLUME", 0.0135), (0.150, "TUNING", 0.0155)]
    for kx, word, r in knobs:
        ms += [put(m, T(kx, ky, RX_ZF), Rx(D(90))) for m in rx_knob(q, r, 0.020, r + 0.0045)]
        if q < 2:
            wd = 0.036; hh = wd * 40 / 204
            wq = vquad(wd, hh, "M_El_Labels", (kx, ky - r - 0.0095, RX_ZF + 0.0003))
            atlas_uv(wq, "w:" + word, 0, kx - wd / 2, kx + wd / 2, 1, ky - r - 0.0095 + hh / 2, ky - r - 0.0095 - hh / 2); ms.append(wq)
    if q < 2:
        sx_ = knobs[0][0]
        for a, word in ((165, "PHONO"), (90, "TUNER"), (15, "TAPE")):
            wd = 0.024; hh = wd * 40 / 204; cx = sx_ + 0.0255 * math.cos(D(a)); cy = ky + 0.0215 * math.sin(D(a))
            wq = vquad(wd, hh, "M_El_Labels", (cx, cy, RX_ZF + 0.0003))
            atlas_uv(wq, "w:" + word, 0, cx - wd / 2, cx + wd / 2, 1, cy + hh / 2, cy - hh / 2); ms.append(wq)
        wd = 0.030; hh = wd * 40 / 204; cy = ky + 0.0225
        wq = vquad(wd, hh, "M_El_Labels", (0.075, cy, RX_ZF + 0.0003))
        atlas_uv(wq, "w:PULL ON", 0, 0.075 - wd / 2, 0.075 + wd / 2, 1, cy + hh / 2, cy - hh / 2); ms.append(wq)
    # ---- chassis seen through the top slots: deck, tubes with glowing filaments, transformers, filter can
    if q < 2:
        cz0, cz1 = zb + 0.006, zf - 0.020
        ms.append(put(box(2 * xi - 0.004, 0.003, cz1 - cz0, "M_PlasticBlack"), T(0, RX_DECK - 0.003, (cz0 + cz1) / 2)))
        tubes = [(x, -0.125, 0.0115, 0.060) for x in (-0.115, -0.070, 0.035, 0.080)]                        # output pairs
        tubes += [(x, -0.060, 0.0095, 0.046) for x in (-0.125, -0.090, -0.055, -0.020, 0.015, 0.050)]      # preamp / tuner
        tubes += [(0.125, -0.045, 0.0140, 0.064)]                                                            # rectifier
        for (x, z, r, h) in tubes:
            seg = Lq(q, 12, 8)
            env = [(0, RX_DECK + 0.004), (r, RX_DECK + 0.004), (r, RX_DECK + h * 0.82), (r * 0.80, RX_DECK + h * 0.95), (r * 0.30, RX_DECK + h), (0.0011, RX_DECK + h + 0.003), (0, RX_DECK + h + 0.003)]
            ms.append(put(lathe(env, seg, "M_Glass", sharp=35), T(x, 0, z)))
            ms.append(put(lathe([(0, RX_DECK), (r + 0.002, RX_DECK), (r + 0.002, RX_DECK + 0.005), (0, RX_DECK + 0.005)], Lq(q, 10, 6), "M_PlasticBlack"), T(x, 0, z)))
            if q == 0:  # anode plates and mica
                ms.append(put(box(r * 1.15, h * 0.45, r * 0.75, "M_PlasticBlack", center=True), T(x, RX_DECK + 0.006 + h * 0.36, z)))
                ms.append(put(box(r * 1.55, 0.0006, r * 1.3, "M_PlasticBlack", center=True), T(x, RX_DECK + 0.006 + h * 0.585, z)))
            # heater glow: a thin orange core showing above the plate structure
            fil = lathe([(0, 0), (r * 0.16, 0), (r * 0.16, h * 0.16), (0, h * 0.16)], 6, "M_El_DialLit")
            fil.UV = np.tile((0.94, 0.85), (len(fil.P), 1))
            lamp.append(put(fil, T(x, RX_DECK + 0.006 + h * 0.585, z)))
        # power transformer, two output transformers, filter capacitor can
        ms.append(put(rbox(0.060, 0.052, 0.058, 0.003, 1, "M_PlasticBlack"), T(0.140, RX_DECK, -0.115)))
        for x in (-0.150, 0.0):
            ms.append(put(rbox(0.042, 0.042, 0.040, 0.0025, 1, "M_PlasticBlack"), T(x + (0.002 if x == 0 else 0), RX_DECK, -0.125)))
        ms.append(put(lathe([(0, RX_DECK), (0.014, RX_DECK), (0.014, RX_DECK + 0.050), (0.0125, RX_DECK + 0.052), (0, RX_DECK + 0.052)], 14, "M_El_BrassBrushed", sharp=40), T(0.095, 0, -0.065)))
    lx, ly, lz = dx, dy, RX_ZF
    for m in lamp: m.node = "DialLamp"; m.pivot = (lx, ly, lz)
    ms += lamp
    return ms, [hull_box(0, H / 2, 0, W, H, Dp)]

REG["HiFi_TubeReceiver"] = (hifi_receiver, "Electronics", 3, "hi-fi credenza top",
    "1960 FENNWICK 'Stereo 40' tube AM/FM receiver, 400 x 130 x 330 mm: oiled walnut end cheeks and top, brass faceplate, "
    "slide-rule AM/FM dial glass lit warm from behind, black dial pointer at FM 98, five black Bakelite knobs with brass skirts "
    "(selector PHONO/TUNER/TAPE, bass, treble, volume with pull-on switch, tuning), engraved legends; the rear half of the top is a "
    "slotted black steel cover through which the chassis shows: 11 glass tubes with glowing filaments, power and output "
    "transformers, can capacitor. Node 'DialLamp' = dial glass + filaments (material M_El_DialLit; swap to M_El_DialOff when the "
    "set is off; parent of the 4 lm 2300 K amber point light). Origin bottom centre, front +Z.")
# =================================================================== thermostat, HVAC register
THERMO_Y, HVAC_Y = 1.50, 2.30

def thermostat(q):
    """Late-1950s round dial thermostat, 86 mm, centre 1.50 m: ivory body, brass bezel and pointer, cream dial with
    script numerals. Built along +Y then laid on the wall."""
    M = wall_xf(THERMO_Y); sg = Lq(q, 40, 24); ms = []
    body = [(0, 0.0005), (0.0430, 0.0005), (0.0430, 0.0040), (0.0428, 0.0120), (0.0420, 0.0200), (0.0404, 0.0262), (0.0380, 0.0305), (0.0350, 0.0332), (0.0328, 0.0340), (0.0322, 0.0336)]
    if q: body = [(0, 0.0005), (0.043, 0.0005), (0.043, 0.010), (0.0415, 0.022), (0.037, 0.031), (0.0325, 0.034), (0.0322, 0.0336)]
    ms.append(lathe(body, sg, "M_PlasticWarmWhite", sharp=40))
    ms.append(lathe([(0.0322, 0.0336), (0.0322, 0.0345), (0.0313, 0.0352), (0.0306, 0.0349), (0.0306, 0.0334)], sg, "M_Brass", sharp=50))
    face = lathe([(0.0307, 0.0334), (0, 0.0334)], sg, "M_El_Labels"); atlas_uv(face, "thermo", 0, -0.0307, 0.0307, 2, -0.0307, 0.0307)
    ms.append(face)
    # pointer (current temperature, at 70) and hub
    ms.append(put(box(0.0011, 0.0004, 0.0215, "M_Brass", center=True), T(0, 0.0338, -0.0085)))
    ms.append(lathe([(0, 0.0334), (0.0032, 0.0334), (0.0032, 0.0346), (0.0022, 0.0352), (0, 0.0353)], Lq(q, 16, 8), "M_Brass", sharp=50))
    if q == 0:
        ms.append(lathe([(0.0310, 0.0346), (0.0250, 0.0372), (0.0150, 0.0386), (0, 0.0390)], sg, "M_Glass", sharp=60))
    return [put(m, M) for m in ms], []

def hvac_register(q):
    """12 x 8 in stamped-steel wall supply register (10 x 6 duct), fixed louvers, enamelled to match the wall,
    damper lever tab poking through a slot in the bottom border; centre 2.30 m."""
    M = wall_xf(HVAC_Y); W, H, b = 0.305, 0.203, 0.019; ow, oh = W - 2 * b, H - 2 * b
    ms = []; P0 = "M_El_WallSteel"
    prof = Lq(q, [(0, 0.0005), (0, 0.0028), (-0.0012, 0.0055), (-0.0035, 0.0068), (-0.0060, 0.0072)], [(0, 0.0005), (-0.004, 0.0068), (-0.006, 0.0072)])
    sl, ring = rr_slab(W, H, 0.004, prof, Lq(q, 3, 1), P0)
    op, _ = rr_ring(ow, oh, 0.0025, Lq(q, 2, 1))
    ms += [sl, cap2d(ring, [op], 0.0072, 1, P0)]
    ms += hole_walls(op, 0.0005, 0.0072, P0)
    ms += hole_walls(op, -0.05, 0.0005, "M_PaintBlack", bottom="M_PaintBlack")
    # louvers: 12 blades tilted 18 deg up, pinned into the side walls
    n = 12; pitch = oh / n
    for i in range(n):
        zc = -oh / 2 + pitch * (i + 0.5)
        bl = rbox(ow, 0.0012, 0.0165, Lq(q, 0.0005, 0), Lq(q, 1, 0), P0, center=True)
        ms.append(put(bl, T(0, -0.0015, zc), Rx(D(18))))
    # damper: dark blades behind the louvers, operating lever tab through a slot in the bottom border
    if q < 2:
        ms.append(put(box(ow - 0.01, 0.0015, oh * 0.45, "M_PaintBlack", center=True), T(0, -0.032, -oh * 0.18), Rx(D(55))))
        ms.append(put(box(ow - 0.01, 0.0015, oh * 0.45, "M_PaintBlack", center=True), T(0, -0.032, oh * 0.22), Rx(D(-55))))
    lz = oh / 2 + b / 2                                   # slot centred in the bottom border
    ms.append(put(rbox(0.026, 0.0004, 0.0042, Lq(q, 0.0018, 0), Lq(q, 2, 0), "M_PaintBlack", center=True), T(0.060, 0.0074, lz)))
    tab = rbox(0.0075, 0.0016, 0.013, Lq(q, 0.0007, 0), Lq(q, 1, 0), P0, center=True)
    ms.append(put(tab, T(0.064, 0.0105, lz - 0.0035), Rx(D(-58))))     # lever set to "open" (right end of the slot)
    if q < 2:
        ms.append(put(rbox(0.0110, 0.0035, 0.0045, Lq(q, 0.0012, 0), Lq(q, 1, 0), P0, center=True), T(0.064, 0.0150, lz - 0.0098)))   # rolled thumb grip
    if q == 0:
        for x in (-W / 2 + b / 2 + 0.0005, W / 2 - b / 2 - 0.0005):
            ms += [put(m, T(x, 0, 0)) for m in dome_screw(0.0034, 0.0012, 0.0069, 10, P0, "M_PaintBlack", slot_ang=90)]
    return [put(m, M) for m in ms], []


# =================================================================== registry, lights, textures
REG["LightSwitch"] = (light_switch, "Kit", 2, "shell",
    "1950s toggle switch on an ivory Bakelite plate, 70 x 114 mm with rolled edge, back 0.5 mm proud of the wall, two slotted "
    "oval-head screws, ivory bat toggle through a recessed opening. Wall item: origin on the wall plane at floor level, plate centre "
    "1.20 m. Node 'Toggle' (pivot on the switch axis, 1 mm off the wall): default ON (bat up, 30 deg); rotate +60 deg about local X "
    "to switch OFF.")
REG["Outlet"] = (outlet, "Kit", 2, "shell",
    "1950s two-prong duplex receptacle (non-polarised, no ground holes) behind an ivory Bakelite plate 70 x 114 mm, 0.5 mm proud: "
    "raised ivory faces through the plate openings, two equal dark slots each, one centre screw. Wall item: origin on the wall plane "
    "at floor level, centre 0.30 m.")
REG["Remote"] = (remote, "Props", 3, "coffee",
    "1960 ultrasonic TV remote ('Sonic-Tune' for the Norvane set), 50 x 34 x 150 mm: brown Bakelite brick, slightly wedged, brass top "
    "plate with four chrome bar keys (CHANNEL UP, CHANNEL DOWN, ON - OFF, MUTE) and engraved words, Norvane script logo, slotted "
    "sound port on the front end (no batteries, no IR window). Origin bottom centre, sound-port end +Z.")
REG["TV_Table_21"] = (tv_table_21, "Electronics", 3, "media builtin niche",
    "1960 Norvane 21-inch black-and-white table TV, 640 x 482 (+ rabbit ears to 1.01 m) x 415 mm: oiled walnut cabinet with rounded "
    "front edges, brass mask round a bulged grey-green CRT face, side column with VHF channel selector 2-13 (node 'ChannelKnob', pivot "
    "on its shaft: rotate about Z by 30 deg per channel) inside a knurled fine-tuning ring, ON-OFF/volume, contrast and brightness "
    "knobs with brass caps, engraved legends, brass-bar speaker grille, tapered back hood with vent slots, Bakelite feet, Bakelite "
    "rabbit-ear base with selector and two telescoping rods. Node 'Screen' (M_El_CRTOff, 0-1 UVs): swap to M_El_CRTOn or show "
    "TV_Table_21_ScreenOn for the on state. Placement: MediaBuiltin TV niche, origin at (0, 0.625, 0.005) in MediaBuiltin space "
    "(on the base-cabinet top, centred; 13 mm clear of the back, 10 mm behind the door line, 90 mm under the first shelf). "
    "Origin bottom centre, front +Z.")
REG["TV_Table_21_ScreenOn"] = (tv_screen_on, "Electronics", 1, "media builtin niche",
    "Screen-on swap for TV_Table_21: only the 'Screen' node (same transform and UVs) with M_El_CRTOn: invented 1960 test card "
    "('CHANNEL 6') on a 480-line raster, blue-white phosphor, emissive 1.4. Hide TV_Table_21's Screen and show this one, or assign "
    "M_El_CRTOn to it. Carries the 80 lm cool screen-glow light (parent Screen; flicker it in-engine).")
REG["Thermostat"] = (thermostat, "Kit", 2, "shell",
    "Late-1950s round dial thermostat, 86 mm dia x 39 mm: ivory rotating cover with grip ribs, brass bezel, cream 50-90 F dial with "
    "script numerals and 'Ambrel' script brand (label atlas), brass pointer and hub under a clear dome. Wall item: origin on the wall "
    "plane at floor level, centre 1.50 m.")
REG["HVAC_Register"] = (hvac_register, "Kit", 2, "shell",
    "Stamped-steel wall supply register, 305 x 203 mm face (10 x 6 in duct), enamelled to match the plaster (M_El_WallSteel), rolled "
    "border 0.5 mm proud of the wall, 12 fixed louvers tilted 18 deg up, dark damper blades behind, damper lever tab with rolled thumb "
    "grip through a slot in the bottom border, dark duct sleeve 50 mm deep, two painted screws. Wall item: origin on the wall plane at "
    "floor level, centre 2.30 m (high sidewall supply); slide along the wall as needed.")

# light anchors (asset space; parented to the named node)
_crt_z = MASK_Z - 0.016 + CRT_BULGE
LIGHTS = {
    "TV_Table_21_ScreenOn": [dict(type="point", pos=(SCR_X, SCR_Y, _crt_z + 0.25), color=(0.74, 0.84, 1.0), lumens=80, range_m=3.0,
                                  node="Screen", name="TV_CRT_Glow", flicker=dict(hz=(0.3, 4.0), depth=0.25))],
    # two 6.3 V pilot bulbs behind the dial glass: only a few lumens escape, at incandescent pilot-lamp amber
    "HiFi_TubeReceiver": [dict(type="point", pos=(RX_DIAL[0], RX_DIAL[1], RX_ZF + 0.04), kelvin=2300, lumens=4, range_m=0.9,
                               node="DialLamp", name="Receiver_DialLamp")],
}

def make_textures(out):
    os.makedirs(out, exist_ok=True)
    return tex_labels(out) + tex_vinyl(out) + tex_crt_on(out) + tex_dial(out) + tex_crt_off(out) + tex_brushed_brass(out)

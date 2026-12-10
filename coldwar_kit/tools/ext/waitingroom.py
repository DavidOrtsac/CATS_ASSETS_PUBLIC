"""Guest waiting room, early-1960s rural Louisiana (owner: waiting-room worker).

New ids: HiFi_Credenza, SmokingStand, CoatTree, WallClock_Starburst.

Interactive parts (Mesh.node / Mesh.pivot, asset space):
  HiFi_Credenza        Door_Cane        pivot = knife-hinge pin axis (4.5 mm in from the front hinge-side corner); rotate about Y,
                                        negative = open (up to -100 deg)
                       Door_SlideFront  pivot = closed front-face centre; translate +X up to 0.33 m
                       Door_SlideBack   pivot = closed front-face centre; translate -X up to 0.33 m
                       Records          LP jackets standing in the record bay (hide to empty it)
  SmokingStand         Spinner          push-button tray plate + knob; rotate about Y
                       Butts            stubbed-out cigarette butts and ash (child of Spinner; hide to clean)
  CoatTree             Fedora           felt fedora hung on the front upper hook (hide to remove)
  WallClock_Starburst  HourHand, MinuteHand, SecondHand   pivot = dial centre; rotate about Z
                                        (negative = clockwise seen from the front); shipped at 10:09:36

Textures (generated here, invented brands and titles only):
  T_WR_Cane_BC.png / T_WR_Cane_N.jpg   tileable six-way (octagon) pre-woven cane webbing, alpha = strands, 16 mm repeat
  T_WR_Records_BC.jpg                  LP atlas 1024^2: 32 typeset spines (rows 0-511) and 8 jacket faces (256 px cells below)
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, outline_circle, hull_box, hull_prism, T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put, chaikin, sphere, torus_ring
from materials import lin, tint, METAL, SATIN, PEEL, SPECK

# ====================================================================== materials
MATS = {
    # pre-woven natural cane webbing (door panel): alpha-tested strands, honey colour, glossy skin
    "M_WR_Cane":        dict(bc="T_WR_Cane_BC.png", n="T_WR_Cane_N.jpg", tile=0.016, rough=0.42, nscale=1.0, mask=0.5, double=True),
    # tempered hardboard cabinet back, dark stain
    "M_WR_Hardboard":   dict(color=lin(62, 44, 32), rough=0.72, tile=0.3, **SATIN),
    # LP jackets (spines + covers atlas, unique UVs)
    "M_WR_Records":     dict(bc="T_WR_Records_BC.jpg", rough=0.62),
    # bright chrome plate (smoking stand): high polish, fingerprints from the shared metal ORM
    "M_WR_Chrome":      dict(color=(0.60, 0.60, 0.59), metal=1.0, rough=0.10, tile=0.25, **METAL),
    # glossy black baked enamel (weighted base, drip pan)
    "M_WR_EnamelBlack": dict(color=lin(22, 21, 20), rough=0.22, tile=0.15, n=PEEL, nscale=0.35, **SATIN),
    # cigarette paper, cork-pattern tipping, char and ash
    "M_WR_CigPaper":    dict(color=lin(232, 228, 216), rough=0.82),
    "M_WR_CigTip":      dict(bc=SPECK, color=tint((200, 140, 78), 0.85), rough=0.7, tile=0.02),
    "M_WR_Char":        dict(color=lin(34, 30, 27), rough=0.95),
    "M_WR_Ash":         dict(bc=SPECK, color=tint((138, 134, 128), 0.85), rough=1.0, tile=0.006),
    # bentwood: steam-bent beech stained dark walnut, shellac-type gloss
    "M_WR_BentBeech":   dict(bc="T_Walnut_BC.jpg", n="T_Walnut_N.jpg", tile=0.45, rough=0.38, nscale=0.6, color=(0.78, 0.66, 0.58),
                             gltf_ext={"KHR_materials_clearcoat": {"clearcoatFactor": 0.4, "clearcoatRoughnessFactor": 0.3}}),
    # fur felt (fedora): fuzzy velvet greyscale tinted acorn brown, fibre sheen
    "M_WR_Felt":        dict(bc="T_Velvet_BC.jpg", n="T_Velvet_N.jpg", tile=0.06, rough=0.9, nscale=0.5, color=tint((104, 84, 64), 0.6),
                             gltf_ext={"KHR_materials_sheen": {"sheenColorFactor": list(lin(120, 104, 88)), "sheenRoughnessFactor": 0.55}}),
    # grosgrain hat band: fine rib (weave texture at a tiny tile), dark brown, satin sheen
    "M_WR_Grosgrain":   dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.012, rough=0.6, nscale=0.9, color=tint((44, 32, 26), 0.6),
                             gltf_ext={"KHR_materials_sheen": {"sheenColorFactor": list(lin(84, 70, 60)), "sheenRoughnessFactor": 0.35}}),
}

# ====================================================================== small helpers
def tag(ms, node, pivot):
    for m in ms: m.node, m.pivot = node, tuple(float(v) for v in pivot)
    return ms

def bx(x0, x1, y0, y1, z0, z1, mat, r=0.0, seg=0, grain=0):
    """Rounded box from extents (r = edge radius, seg 0 = hard)."""
    return put(rbox(x1 - x0, y1 - y0, z1 - z0, r, seg if r > 0 else 0, mat, grain=grain), T((x0 + x1) / 2, y0, (z0 + z1) / 2))

def quad(p0, p1, p2, p3, mat, n):
    P = np.array([p0, p1, p2, p3], float); n = np.asarray(n, float); n = n / np.linalg.norm(n)
    return fix_winding(Mesh(P, np.tile(n, (4, 1)), np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], mat))

def _a2(a, b, c): return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def earclip(poly):
    """Triangulate a simple 2D polygon (any winding). Returns CCW index triples."""
    P = [tuple(map(float, p)) for p in poly]; n = len(P)
    area = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []
    while len(idx) > 3:
        m = len(idx); hit = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if _a2(a, b, c) <= 1e-14: continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2): continue
                p = P[j]
                if _a2(a, b, p) >= -1e-14 and _a2(b, c, p) >= -1e-14 and _a2(c, a, p) >= -1e-14: ok = False; break
            if ok: tris.append((i0, i1, i2)); idx.pop(k); hit = True; break
        if not hit: tris.append((idx[-1], idx[0], idx[1])); idx.pop(0)
    tris.append(tuple(idx)); return tris

def plate_xy(poly, z0, z1, mat, grain=1):
    """Flat plate: simple (x, y) polygon extruded along Z from z0 to z1, hard edges, metric box UVs."""
    O = np.asarray(poly, float); n = len(O)
    if np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]) < 0: O = O[::-1]
    tri = earclip(O); parts = []
    for z, nz in ((z1, 1), (z0, -1)):
        P = np.c_[O, np.full(n, z)]
        parts.append(fix_winding(Mesh(P, np.tile((0, 0, nz), (n, 1)), np.zeros((n, 2)), tri, mat)))
    for i in range(n):
        a, b = O[i], O[(i + 1) % n]; e = b - a; nn = np.array((e[1], -e[0], 0.0))
        if np.linalg.norm(nn) < 1e-12: continue
        parts.append(quad((a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1), mat, nn))
    m = merge(parts); box_uv(m, grain); return m

def holed_board(x0, x1, y0, y1, z0, z1, holes, mat, grain=1, returns=True):
    """Board (x0..x1, y0..y1, z0..z1) with rectangular through-openings on a shared grid (no T-junctions).
    holes: [(xa, xb, ya, yb)]. returns=False leaves the openings' side walls off (the caller lines them)."""
    xs = sorted(set([x0, x1] + [h[0] for h in holes] + [h[1] for h in holes]))
    ys = sorted(set([y0, y1] + [h[2] for h in holes] + [h[3] for h in holes]))
    inh = lambda xa, xb, ya, yb: any(xa >= h[0] - 1e-9 and xb <= h[1] + 1e-9 and ya >= h[2] - 1e-9 and yb <= h[3] + 1e-9 for h in holes)
    ms = []
    for z, nz in ((z1, 1), (z0, -1)):
        P, I, idx = [], [], {}
        for i, x in enumerate(xs):
            for j, y in enumerate(ys): idx[i, j] = len(P); P.append((x, y, z))
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                if inh(xs[i], xs[i + 1], ys[j], ys[j + 1]): continue
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]; I += [(a, b, c), (a, c, d)]
        ms.append(fix_winding(Mesh(P, np.tile((0, 0, nz), (len(P), 1)), np.zeros((len(P), 2)), I, mat)))
    ms += [quad((x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (x0, y0, z0), mat, (-1, 0, 0)),
           quad((x1, y0, z1), (x1, y1, z1), (x1, y1, z0), (x1, y0, z0), mat, (1, 0, 0)),
           quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), mat, (0, 1, 0)),
           quad((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0), mat, (0, -1, 0))]
    if returns:
        for xa, xb, ya, yb in holes:
            ms += [quad((xa, ya, z1), (xa, yb, z1), (xa, yb, z0), (xa, ya, z0), mat, (1, 0, 0)),
                   quad((xb, ya, z1), (xb, yb, z1), (xb, yb, z0), (xb, ya, z0), mat, (-1, 0, 0)),
                   quad((xa, ya, z1), (xb, ya, z1), (xb, ya, z0), (xa, ya, z0), mat, (0, 1, 0)),
                   quad((xa, yb, z1), (xb, yb, z1), (xb, yb, z0), (xa, yb, z0), mat, (0, -1, 0))]
    m = merge(ms); box_uv(m, grain); return m

def along(m, a, b):
    """Place a mesh built along +Y (0..L) onto the segment a -> b (rotation only, no scale)."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; d /= np.linalg.norm(d)
    y = np.array((0, 1.0, 0)); v = np.cross(y, d); s = np.linalg.norm(v); c = float(y @ d); M = np.eye(4)
    if s > 1e-9:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        M[:3, :3] = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    elif c < 0: M[:3, :3] = np.diag([1, -1, -1])
    M[:3, 3] = a
    return m.xf(M)

def hull_pts(P, c=None):
    """Convex hull of a small point set as a UCX mesh (gift-wrapping on all face triples; n <= ~40)."""
    P = np.asarray(P, float); n = len(P); c = P.mean(0) if c is None else np.asarray(c, float); F = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nn = np.cross(P[j] - P[i], P[k] - P[i]); L = np.linalg.norm(nn)
                if L < 1e-10: continue
                nn /= L; d = (P - P[i]) @ nn
                if (d <= 1e-7).all(): F.append((i, j, k))
                elif (d >= -1e-7).all(): F.append((i, k, j))
    m = Mesh(P, P - c, np.zeros((n, 2)), F, "UCX"); return fix_winding(m)

def flat_knob(mat, q, r=.0095, h=.0215):
    """Turned mushroom knob on a short neck, built along +Y (rotate onto the door face)."""
    return lathe([(0, 0), (r * .63, 0), (r * .47, h * .19), (r * .47, h * .51), (r * .9, h * .65), (r, h * .79), (r * .9, h * .91), (r * .53, h * .99), (0, h)],
                 Lq(q, 16, 10, 6), mat, sharp=50)

# ====================================================================== textures
FONT_DIRS = ["/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/crosextra",
             "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/freefont"]

def _font(name, size):
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p): return ImageFont.truetype(p, int(size))
    return ImageFont.load_default()

def tex_cane(out, n=512):
    """Six-way (octagon) pre-woven cane, one repeat per tile: a vertical pair, a horizontal pair and two
    diagonal strands through the midpoints between pair crossings (octagonal holes, small square holes at the knots). Strands are flat glossy cane with a skin ridge; layering
    alternates over/under along each strand. Alpha = strand coverage (octagonal holes)."""
    from textures import save, noise, ss
    y, x = (np.mgrid[0:n, 0:n] + .5) / n                         # tile units 0..1
    def dist_line(u, period=1.0):                                 # distance to the nearest line u = k*period
        return np.abs((u + period / 2) % period - period / 2)
    w_pair, gap, w_diag = .07, .085, .08                       # strand widths / pair spacing (tile units)
    fam = []
    cx, cy = .25, .25                                             # pair crossing
    for off in (-gap, gap):                                       # vertical pair (strands along y)
        d = dist_line(x - cx - off); fam.append((d, w_pair, y, 0))
    for off in (-gap, gap):                                       # horizontal pair (along x)
        d = dist_line(y - cy - off); fam.append((d, w_pair, x, 1))
    s2 = math.sqrt(2)
    dd = dist_line((x - cx) - (y - cy) - .5) / s2; fam.append((dd, w_diag, (x + y) / s2, 2))   # diagonals through the pair midpoints
    da = dist_line((x - cx) + (y - cy) - .5) / s2; fam.append((da, w_diag, (x - y) / s2, 3))
    grain = noise(n, n, 1.0, sx=1, sy=18, seed=301); grain2 = noise(n, n, 1.0, sx=18, sy=1, seed=302)
    H = np.full((n, n), -9.0); col = np.zeros((n, n, 3)); cov = np.zeros((n, n)); ridge_top = np.zeros((n, n))
    base = np.array((206, 172, 118)) / 255
    for i, (d, w, along_, kind) in enumerate(fam):
        c = 1 - ss(w / 2 - .006, w / 2 + .004, d)                # coverage with a soft edge
        prof = np.sqrt(np.clip(1 - (d / (w / 2)) ** 2, 0, 1))    # rounded strand section
        # over/under: each strand alternates every half repeat along its length; diagonals ride highest at the crossings
        wav = np.cos(2 * np.pi * along_ * (2 if kind < 2 else 1.414) + (0 if kind in (0, 2) else np.pi))
        lay = (.0 if kind < 2 else .25) + .35 * wav + (.15 if kind == 1 else 0)
        h = np.where(c > .02, lay + .35 * prof, -9)
        top = h > H
        g = grain if kind in (0, 2) else grain2
        tone = base * (.92 + .05 * g)[..., None] * (.74 + .26 * prof)[..., None]
        tone = tone + (.10 * prof ** 8)[..., None]                 # glossy skin highlight down the middle
        col = np.where(top[..., None], tone, col); ridge_top = np.where(top, prof, ridge_top)
        H = np.where(top, h, H); cov = np.maximum(cov, c)
    # occlusion where a strand dives under another: darken pixels whose height is low relative to neighbours
    Hc = np.where(H < -5, -.6, H)
    from textures import blur_wrap
    occ = np.clip(blur_wrap(Hc, 4) - Hc, 0, 1)
    col = col * (1 - .9 * occ)[..., None]
    col = np.clip(col, 0, 1)
    hgt = np.where(H < -5, -.6, H) + .05 * grain
    from textures import normal_map
    return [save(out, "T_WR_Cane_BC.png", col, alpha=ss(.35, .6, cov)), save(out, "T_WR_Cane_N.jpg", normal_map(blur_wrap(hgt, 1.2) * 30, 1.0), q=90)]

# ---------------------------------------------------------------- LP atlas
REC_ATLAS = 1024
SPINE_ROWS, SPINE_H = 32, 16                       # spine strips: rows 0..511, u 0..1000 printed, 1000..1024 plain
LP_LABELS = ["CORVANE", "LARKHAVEN", "ORLEAUX", "VANTRESS", "QUILLON", "BELMARSH"]
LP_TITLES = [
    ("Blue Hours at Marlow's", "The Ellery Quartet"), ("Moonlight on the Atchafalaya", "The Merrivale Strings"),
    ("Cha-Cha at the Starlight Room", "Lew Hartigan Orchestra"), ("Percussion in Stereo", "The Vantress Percussion Ensemble"),
    ("Fais Do-Do Tonight", "The Pontchatoula Ramblers"), ("Marian Vauclin Sings", "Marian Vauclin"),
    ("Evening at Grand Coteau", "Teddy Arnaudet Trio"), ("Dixieland Holiday", "The Levee Street Six"),
    ("Strings for Starry Nights", "The Merrivale Strings"), ("Waltzes of the Old South", "Lew Hartigan Orchestra"),
    ("Organ Moods", "Dale Ancelet at the Console"), ("Hymns at Twilight", "The Bayou Chapel Choir"),
    ("Two-Steps & Fiddle Tunes", "The Pontchatoula Ramblers"), ("Piano by Candlelight", "Teddy Arnaudet"),
    ("Latin Fire", "Ramon Esteves Orchestra"), ("Songs for Sweethearts", "Marian Vauclin"),
    ("Brass in Hi-Fi", "The Vantress Brass"), ("Riverboat Ragtime", "The Levee Street Six"),
    ("Mood Indigo Nights", "The Ellery Quartet"), ("Holiday in Havana", "Ramon Esteves Orchestra"),
    ("Country Gospel Favorites", "The Bayou Chapel Choir"), ("Swing Easy", "Lew Hartigan Orchestra"),
    ("Accordion Jamboree", "Pete LaBove"), ("Lullabies for Grown-Ups", "Marian Vauclin"),
    ("Sounds of the Space Age", "The Vantress Percussion Ensemble"), ("Bourbon Street After Dark", "The Levee Street Six"),
    ("Music for a Rainy Sunday", "The Merrivale Strings"), ("Polkas & Schottisches", "Pete LaBove"),
    ("The Ellery Quartet Plays Ballads", "The Ellery Quartet"), ("Sacred Songs", "The Bayou Chapel Choir"),
    ("Moonlight Serenade in Stereo", "Dale Ancelet"), ("Fiddles on the Bayou", "The Pontchatoula Ramblers"),
]
SPINE_COLS = [(232, 222, 196), (26, 26, 28), (176, 52, 38), (40, 92, 104), (214, 162, 48), (238, 232, 218), (204, 94, 38),
              (98, 104, 58), (30, 48, 88), (124, 36, 52), (212, 196, 160), (56, 120, 96)]

def _spine_rect(i): return (0, i * SPINE_H, REC_ATLAS, SPINE_H)
def _cover_rect(j): return ((j % 4) * 256, 512 + (j // 4) * 256, 256, 256)

def tex_records(out):
    K = 2; N = REC_ATLAS * K
    img = Image.new("RGB", (N, N), (200, 190, 170)); d = ImageDraw.Draw(img)
    rng = np.random.default_rng(77)
    fb = lambda s: _font("Inter-Bold.otf", s); fs = lambda s: _font("Inter-SemiBold.otf", s); fr = lambda s: _font("Inter-Medium.otf", s)
    fser = lambda s: _font("DejaVuSerif-Bold.ttf", s); fit = lambda s: _font("Caladea-BoldItalic.ttf", s)
    for i in range(SPINE_ROWS):
        bg = SPINE_COLS[i % len(SPINE_COLS)]; ink = (24, 20, 18) if sum(bg) > 380 else (236, 228, 210)
        y0 = i * SPINE_H * K; h = SPINE_H * K
        d.rectangle([0, y0, N, y0 + h], fill=bg)
        acc = SPINE_COLS[(i * 5 + 3) % len(SPINE_COLS)]
        if i % 3 == 0: d.rectangle([0, y0, 90 * K, y0 + h], fill=acc)               # label colour block at the head
        t, a = LP_TITLES[i]; lab = LP_LABELS[i % len(LP_LABELS)]
        cy = y0 + h // 2 + 1
        d.text((8 * K, cy), lab, font=fb(9 * K), fill=ink if i % 3 else ((24, 20, 18) if sum(acc) > 380 else (236, 228, 210)), anchor="lm")
        d.text((104 * K, cy), t.upper() if i % 2 else t, font=(fb if i % 2 else fs)(10 * K), fill=ink, anchor="lm")
        x = 104 * K + d.textlength(t.upper() if i % 2 else t, font=(fb if i % 2 else fs)(10 * K)) + 18 * K
        d.text((x, cy), a, font=fr(9 * K), fill=ink, anchor="lm")
        d.text((990 * K, cy), f"{lab[:2]} {1000 + 37 * i}", font=fr(8 * K), fill=ink, anchor="rm")
        # shelf wear: lighter scuffs toward the bottom end and the edges
        for _ in range(6):
            xx = rng.uniform(0, 1000) * K; ww = rng.uniform(4, 26) * K
            ya = y0 + (0 if rng.random() < .5 else h - 2 * K)
            d.rectangle([xx, ya, xx + ww, ya + 2 * K], fill=tuple(int(c * .82 + 40) for c in bg))
    # ---- covers (6 fronts, 2 backs) ----------------------------------------------------------
    def cell(j):
        x, y, w, hh = _cover_rect(j); return x * K, y * K, w * K, hh * K
    # 0 Blue Hours at Marlow's: deep blue, piano-key bars, white script
    x, y, w, h = cell(0); d.rectangle([x, y, x + w, y + h], fill=(30, 56, 104))
    for k in range(9): d.rectangle([x + 40 * K + k * 20 * K, y + 120 * K, x + 52 * K + k * 20 * K, y + 210 * K], fill=(238, 232, 214) if k % 3 else (18, 18, 22))
    d.text((x + 24 * K, y + 40 * K), "Blue Hours", font=fit(30 * K), fill=(238, 232, 214), anchor="lm")
    d.text((x + 24 * K, y + 70 * K), "at Marlow's", font=fit(22 * K), fill=(238, 232, 214), anchor="lm")
    d.text((x + 24 * K, y + 98 * K), "THE ELLERY QUARTET", font=fb(11 * K), fill=(214, 162, 48), anchor="lm")
    d.text((x + 232 * K, y + 236 * K), "CORVANE", font=fb(9 * K), fill=(238, 232, 214), anchor="rm")
    # 1 Moonlight on the Atchafalaya: night sky, moon, cypress silhouettes
    x, y, w, h = cell(1); d.rectangle([x, y, x + w, y + h], fill=(20, 30, 54))
    d.ellipse([x + 168 * K, y + 74 * K, x + 228 * K, y + 134 * K], fill=(236, 220, 170))
    for k, (cxx, top) in enumerate(((40, 120), (78, 96), (120, 132), (180, 110), (220, 140))):
        d.polygon([(x + (cxx - 18) * K, y + 200 * K), (x + cxx * K, y + top * K), (x + (cxx + 18) * K, y + 200 * K)], fill=(10, 14, 20))
        d.rectangle([x + (cxx - 3) * K, y + 190 * K, x + (cxx + 3) * K, y + 214 * K], fill=(10, 14, 20))
    d.rectangle([x, y + 206 * K, x + w, y + h], fill=(28, 44, 70))
    for k in range(6): d.line([x + (60 + 30 * k) * K, y + (214 + 5 * (k % 3)) * K, x + (90 + 30 * k) * K, y + (214 + 5 * (k % 3)) * K], fill=(150, 140, 110), width=2 * K)
    d.text((x + 20 * K, y + 26 * K), "MOONLIGHT ON THE", font=fb(12 * K), fill=(236, 220, 170), anchor="lm")
    d.text((x + 20 * K, y + 50 * K), "Atchafalaya", font=fit(25 * K), fill=(236, 220, 170), anchor="lm")
    d.text((x + 20 * K, y + 242 * K), "THE MERRIVALE STRINGS", font=fs(10 * K), fill=(200, 190, 160), anchor="lm")
    # 2 Cha-Cha: hot orange, magenta discs, big condensed type
    x, y, w, h = cell(2); d.rectangle([x, y, x + w, y + h], fill=(226, 104, 36))
    for (cxx, cyy, rr, cc) in ((70, 150, 52, (196, 40, 88)), (160, 120, 38, (250, 214, 80)), (190, 200, 30, (40, 28, 30)), (110, 210, 22, (250, 238, 220))):
        d.ellipse([x + (cxx - rr) * K, y + (cyy - rr) * K, x + (cxx + rr) * K, y + (cyy + rr) * K], fill=cc)
    d.text((x + 18 * K, y + 34 * K), "CHA-CHA", font=fb(40 * K), fill=(250, 238, 220), anchor="lm")
    d.text((x + 20 * K, y + 66 * K), "at the Starlight Room", font=fit(18 * K), fill=(40, 28, 30), anchor="lm")
    d.text((x + 236 * K, y + 244 * K), "LEW HARTIGAN ORCH.", font=fb(9 * K), fill=(250, 238, 220), anchor="rm")
    # 3 Percussion in Stereo: black, colour dot grid (op-art)
    x, y, w, h = cell(3); d.rectangle([x, y, x + w, y + h], fill=(18, 18, 20))
    pal = [(214, 52, 40), (240, 196, 50), (40, 120, 190), (238, 234, 222), (60, 160, 100)]
    for gx in range(7):
        for gy in range(5):
            rr = 6 + 10 * abs(math.sin(gx * 1.3 + gy * .7)); cxx, cyy = 34 + gx * 31, 110 + gy * 26
            d.ellipse([x + (cxx - rr) * K, y + (cyy - rr) * K, x + (cxx + rr) * K, y + (cyy + rr) * K], fill=pal[(gx + 2 * gy) % 5])
    d.text((x + 20 * K, y + 36 * K), "PERCUSSION", font=fb(30 * K), fill=(238, 234, 222), anchor="lm")
    d.text((x + 20 * K, y + 68 * K), "IN STEREO", font=fb(18 * K), fill=(240, 196, 50), anchor="lm")
    d.text((x + 236 * K, y + 20 * K), "VANTRESS", font=fb(9 * K), fill=(238, 234, 222), anchor="rm")
    # 4 Fais Do-Do Tonight: cream, red fiddle + accordion shapes
    x, y, w, h = cell(4); d.rectangle([x, y, x + w, y + h], fill=(232, 220, 190))
    d.ellipse([x + 40 * K, y + 110 * K, x + 100 * K, y + 160 * K], fill=(176, 52, 38)); d.ellipse([x + 46 * K, y + 150 * K, x + 110 * K, y + 214 * K], fill=(176, 52, 38))
    d.line([x + 76 * K, y + 112 * K, x + 120 * K, y + 40 * K], fill=(40, 28, 24), width=6 * K)
    for k in range(7): d.rectangle([x + (140 + 12 * k) * K, y + 120 * K, x + (148 + 12 * k) * K, y + 200 * K], fill=(40, 92, 104) if k % 2 else (176, 52, 38))
    d.text((x + 128 * K, y + 40 * K), "Fais Do-Do", font=fit(26 * K), fill=(40, 28, 24), anchor="lm")
    d.text((x + 130 * K, y + 70 * K), "TONIGHT!", font=fb(16 * K), fill=(176, 52, 38), anchor="lm")
    d.text((x + 20 * K, y + 240 * K), "THE PONTCHATOULA RAMBLERS", font=fb(10 * K), fill=(40, 28, 24), anchor="lm")
    # 5 Marian Vauclin Sings: teal, big serif name, white circle portrait frame
    x, y, w, h = cell(5); d.rectangle([x, y, x + w, y + h], fill=(44, 104, 112))
    d.ellipse([x + 60 * K, y + 70 * K, x + 196 * K, y + 206 * K], fill=(236, 226, 206))
    d.ellipse([x + 100 * K, y + 92 * K, x + 156 * K, y + 156 * K], fill=(64, 46, 40)); d.pieslice([x + 84 * K, y + 140 * K, x + 172 * K, y + 240 * K], 180, 360, fill=(64, 46, 40))
    d.ellipse([x + 60 * K, y + 70 * K, x + 196 * K, y + 206 * K], outline=(236, 226, 206), width=4 * K)
    d.rectangle([x, y + 200 * K, x + w, y + h], fill=(44, 104, 112))
    d.text((x + 128 * K, y + 34 * K), "Marian Vauclin", font=fser(22 * K), fill=(236, 226, 206), anchor="mm")
    d.text((x + 128 * K, y + 226 * K), "S I N G S", font=fb(14 * K), fill=(236, 226, 206), anchor="mm")
    # 6, 7 backs: cream board, two columns of liner notes, label logo, catalogue number
    for j in (6, 7):
        x, y, w, h = cell(j); d.rectangle([x, y, x + w, y + h], fill=(234, 226, 206) if j == 6 else (226, 222, 210))
        d.text((x + 128 * K, y + 18 * K), LP_TITLES[j][0].upper(), font=fb(11 * K), fill=(30, 26, 22), anchor="mm")
        for col_ in range(2):
            for ln in range(22):
                lw = rng.uniform(70, 104) if ln % 7 != 6 else rng.uniform(20, 60)
                d.rectangle([x + (16 + col_ * 120) * K, y + (36 + ln * 8.6) * K, x + (16 + col_ * 120 + lw) * K, y + (39.5 + ln * 8.6) * K], fill=(120, 112, 100))
        d.text((x + 16 * K, y + 240 * K), LP_LABELS[j % 6] + "  HIGH FIDELITY", font=fb(8 * K), fill=(30, 26, 22), anchor="lm")
        d.text((x + 240 * K, y + 240 * K), f"{LP_LABELS[j % 6][:2]} {1200 + j}", font=fr(8 * K), fill=(30, 26, 22), anchor="rm")
    # ageing: ring wear on fronts, edge wear, slight yellowing
    arr = np.asarray(img.resize((REC_ATLAS, REC_ATLAS), Image.LANCZOS)).astype(float) / 255
    for j in range(6):
        x, y, w, h = _cover_rect(j); yy, xx = np.mgrid[0:h, 0:w]
        rr = np.hypot(xx - w / 2, yy - h / 2) / (w / 2)
        ring = np.exp(-((rr - .92) / .03) ** 2) * .10 + np.exp(-((rr - .2) / .02) ** 2) * .04
        edge = np.clip(1 - np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / 4, 0, 1) * .25
        blk = arr[y:y + h, x:x + w]
        arr[y:y + h, x:x + w] = blk * (1 - ring - edge)[..., None] + (ring + edge)[..., None] * np.array((.86, .82, .74))
    arr = arr * np.array((1.0, .985, .95)) + .015
    from textures import save
    return [save(out, "T_WR_Records_BC.jpg", np.clip(arr, 0, 1), q=90)]

def make_textures(out):
    os.makedirs(out, exist_ok=True)
    return tex_cane(out) + tex_records(out)

# ====================================================================== HiFi_Credenza
# Case and top (asset space). Top surface y = CR_TOP; flat (eased-edge-free) top extents CR_TOP_FLAT.
CR_W, CR_D, CR_TOP, CR_TT = 1.60, 0.46, 0.62, 0.025
CR_EASE = 0.0036                                   # top arris round-over width
CR_TOP_FLAT = (-(CR_W / 2 - CR_EASE), CR_W / 2 - CR_EASE, -(CR_D / 2 - CR_EASE), CR_D / 2 - CR_EASE)
CR_ZF, CR_ZB = 0.215, -0.225                       # case front / back planes (top overhangs 15 mm front, 5 mm back)
CR_XO, CR_ST = 0.79, 0.020                         # case side outer x, side thickness
CR_XI = CR_XO - CR_ST                              # 0.77 inner face of the sides
CR_Y0, CR_YB = 0.200, 0.220                        # case underside, top of the bottom panel
CR_YT = CR_TOP - CR_TT                             # 0.595 underside of the top
CR_PT = 0.018                                      # partition thickness
CR_BAY = 0.400                                     # end-bay width (cane door bay left, record bay right)
CR_P1 = -CR_XI + CR_BAY + CR_PT / 2                # partition centres
CR_P2 = -CR_P1
CR_REV = 0.0025                                    # door reveal
CR_DT = 0.018                                      # door thickness
CR_DIV = (0.470, 0.570, 0.670)                     # record dividers (x centres), 12 mm
CR_DIV_T = 0.012

def knife_hinge(xh, y_gap0, y_gap1, inward, top, q, zf, br="M_Brass"):
    """Offset knife (pivot) hinge for an inset door: brass blades in the top/bottom reveal (one on the door,
    one on the carcass) and the pin on the door's front hinge corner (= the door node's pivot)."""
    L = .028; x1 = xh + inward * L; zc = zf - .0095; dz = .015
    door_y, carc_y = ((y_gap0 + .0002, y_gap0 + .0011), (y_gap1 - .0011, y_gap1 - .0002)) if top else \
                     ((y_gap1 - .0011, y_gap1 - .0002), (y_gap0 + .0002, y_gap0 + .0011))
    def blade(ya, yb, x0, x1_): return put(rbox(abs(x1_ - x0), yb - ya, dz, .0004, 1, br), T((x0 + x1_) / 2, ya, zc))
    pin = put(lathe([(0, 0), (.0016, 0), (.0016, y_gap1 - y_gap0), (0, y_gap1 - y_gap0)], Lq(q, 8, 6), br), T(xh + inward * .0045, y_gap0, zf - .0045))
    return [blade(*door_y, xh + inward * .0005, x1), pin], [blade(*carc_y, xh - inward * .010, xh + inward * .018)]

def recessed_pull(xc, yc, zf, dt, q, w=.024, h=.084, depth=.0095):
    """Recessed rectangular brass finger cup with a 3 mm flange, set into the door's front face.
    Returns (door_front_hole, brass_parts)."""
    xa, xb, ya, yb = xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2; br = "M_Brass"; ms = []
    zb = zf - depth
    # cup: four walls + bottom (open to the front), radiused via a dished back
    ms.append(quad((xa, ya, zb), (xb, ya, zb), (xb, yb, zb), (xa, yb, zb), br, (0, 0, 1)))
    ms += [quad((xa, ya, zf), (xa, yb, zf), (xa, yb, zb), (xa, ya, zb), br, (1, 0, 0)),
           quad((xb, ya, zf), (xb, yb, zf), (xb, yb, zb), (xb, ya, zb), br, (-1, 0, 0)),
           quad((xa, ya, zf), (xb, ya, zf), (xb, ya, zb), (xa, ya, zb), br, (0, 1, 0)),
           quad((xa, yb, zf), (xb, yb, zf), (xb, yb, zb), (xa, yb, zb), br, (0, -1, 0))]
    if q < 2:   # finger lip: a rounded bar across the cup at the pulling edge, and the flange frame
        f = .003
        fl = holed_board(xa - f, xb + f, ya - f, yb + f, zf, zf + .0008, [(xa, xb, ya, yb)], br, returns=False)
        ms.append(fl)
    for m in ms: box_uv(m, 1)
    return (xa, xb, ya, yb), ms

def lp_jacket(t, design, spine, side_out=+1, q=0):
    """12-inch LP in its jacket: 0.314 square, t thick, standing on its bottom fold with the spine facing +Z.
    Local frame: x across the thickness (0..t), y up (0..0.314), z depth (-0.157..0.157). Atlas UVs."""
    Sz = .314; A = REC_ATLAS
    def r_uv(rect, pad=1.0):
        x, y, w, h = rect; return x + pad, y + pad, w - 2 * pad, h - 2 * pad
    cx, cy, cw, ch = r_uv(_cover_rect(design)); bxr, byr, bw, bh = r_uv(_cover_rect(6 + (design % 2)))
    sx_, sy_, sw, sh = _spine_rect(spine); sy_ += 2; sh -= 4; sw = 1000
    plain = (1006 / A, (sy_ + sh / 2) / A)
    hz = Sz / 2; P, UV, I, N = [], [], [], []
    def face(pts, uvs, n):
        b = len(P); P.extend(pts); UV.extend(uvs); N.extend([n] * 4); I.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])
    # front cover (+X): spine (+Z) on the viewer's left; image top at y top
    fu = lambda z: (cx + (hz - z) / Sz * cw) / A; fv = lambda y: (cy + (Sz - y) / Sz * ch) / A
    face([(t, 0, -hz), (t, 0, hz), (t, Sz, hz), (t, Sz, -hz)], [(fu(-hz), fv(0)), (fu(hz), fv(0)), (fu(hz), fv(Sz)), (fu(-hz), fv(Sz))], (1, 0, 0))
    bu = lambda z: (bxr + (z + hz) / Sz * bw) / A; bv = lambda y: (byr + (Sz - y) / Sz * bh) / A
    face([(0, 0, -hz), (0, Sz, -hz), (0, Sz, hz), (0, 0, hz)], [(bu(-hz), bv(0)), (bu(-hz), bv(Sz)), (bu(hz), bv(Sz)), (bu(hz), bv(0))], (-1, 0, 0))
    # spine (+Z): u from the top (reads top to bottom), glyph tops toward the front cover (+X)
    su = lambda y: (sx_ + 4 + (Sz - y) / Sz * (sw - 8)) / A; sv = lambda x: (sy_ + (t - x) / t * sh) / A
    face([(0, 0, hz), (0, Sz, hz), (t, Sz, hz), (t, 0, hz)], [(su(0), sv(0)), (su(Sz), sv(0)), (su(Sz), sv(t)), (su(0), sv(t))], (0, 0, 1))
    for pts, n in ((((0, 0, -hz), (t, 0, -hz), (t, Sz, -hz), (0, Sz, -hz)), (0, 0, -1)),
                   (((0, Sz, -hz), (t, Sz, -hz), (t, Sz, hz), (0, Sz, hz)), (0, 1, 0)),
                   (((0, 0, -hz), (0, 0, hz), (t, 0, hz), (t, 0, -hz)), (0, -1, 0))):
        face(list(pts), [plain] * 4, n)
    m = Mesh(P, N, UV, I, "M_WR_Records"); return fix_winding(m)

def record_slot(x0, x1, n, lean_deg, seed, z0, y0, q, lean_left=True):
    """n jackets standing in a slot between x0 and x1, all leaning lean_deg toward one divider."""
    rng = np.random.default_rng(seed); out = []; a = D(lean_deg); Sz = .314
    ts = rng.uniform(.0030, .0037, n)
    x = x0 + Sz * math.sin(a) + .0004 if lean_left else x1 - Sz * math.sin(a) - .0004
    for i in range(n):
        t = ts[i]; des = int(rng.integers(0, 6)); sp = int(rng.integers(0, SPINE_ROWS)); dz = rng.uniform(-.006, .006)
        m = lp_jacket(t, des, sp, q=q)
        if lean_left:   # rotate about the bottom-left edge (x = 0) so the top leans toward -X
            m = put(m, T(x, y0, z0 + Sz / 2 + dz), Rz(a)); x += t / math.cos(a) + .00015
        else:
            m = put(m, T(x - t, y0, z0 + Sz / 2 + dz), T(t, 0, 0), Rz(-a), T(-t, 0, 0)); x -= t / math.cos(a) + .00015
        out.append(m)
    return out

def credenza_leg(a, b, r0, r1, q, ferrule=.036):
    """Turned, tapered walnut leg into a turned mounting block; brass ferrule with a rolled lip and glide."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); t = (b - a) / L
    seg = Lq(q, 16, 10, 6); ms = []
    rf = r0 + (r1 - r0) * (1 - ferrule / L); f = b - t * ferrule
    sh = [a + t * k * (L - ferrule) / 4 for k in range(5)]
    rr = [r0 + (rf - r0) * (k / 4) ** 1.15 for k in range(5)]
    ms.append(tube(sh if q < 2 else [a, f], rr if q < 2 else [r0, rf], seg, "M_Walnut", caps=(True, False)))
    if q < 2:
        fl = [f - t * .003, f + t * .0015, f + t * .004, b - t * .005, b - t * .0015, b]
        rr = [rf * 1.0, rf * 1.10, rf * 1.08, r1 * 1.07, r1 * 1.03, r1 * .86]
        ms.append(tube(fl, rr, seg, "M_Brass", caps=(False, True)))
    else:
        ms.append(tube([f, b], [rf * 1.06, r1 * 1.06], seg, "M_Brass"))
    return ms

def hifi_credenza(q):
    sg = Lq(q, 2, 1, 0); r = Lq(q, .0025, .002, 0); wn = "M_Walnut"; ms = []; hulls = []
    # ---- top: eased arris, underside bevel (shadow line above the case)
    y0 = CR_YT
    prof = Lq(q, [(-.016, y0), (-.0035, y0 + .0035), (0, y0 + .0085), (0, CR_TOP - .0042), (-.0011, CR_TOP - .0013), (-CR_EASE, CR_TOP)],
              [(-.016, y0), (0, y0 + .008), (0, CR_TOP - .003), (-CR_EASE, CR_TOP)], [(0, y0), (0, CR_TOP)])
    top = slab(outline_rrect(CR_W, CR_D, .008, Lq(q, 4, 2, 1)), prof, wn, grain=0)
    ms.append(top); hulls.append(hull_box(0, y0 + CR_TT / 2, 0, CR_W, CR_TT, CR_D))
    # ---- case: sides, bottom, partitions, hardboard back with a cord notch, shelves
    for sx in (-1, 1):
        ms.append(bx(sx * CR_XI, sx * CR_XO, CR_Y0, CR_YT, CR_ZB, CR_ZF, wn, r, sg, 1) if sx > 0 else bx(-CR_XO, -CR_XI, CR_Y0, CR_YT, CR_ZB, CR_ZF, wn, r, sg, 1))
    ms.append(bx(-CR_XI, CR_XI, CR_Y0, CR_YB, CR_ZB + .006, CR_ZF, wn, Lq(q, .0015, 0), Lq(q, 1, 0), 0))
    for px in (CR_P1, CR_P2):
        ms.append(bx(px - CR_PT / 2, px + CR_PT / 2, CR_YB, CR_YT, CR_ZB + .006, CR_ZF, wn, Lq(q, .0015, 0), Lq(q, 1, 0), 1))
    notch = (-.30, -.16, CR_YT - .045, CR_YT - .010)                        # cord pass-through behind the receiver/turntable
    if q < 2:
        ms.append(holed_board(-CR_XI, CR_XI, CR_YB, CR_YT, CR_ZB, CR_ZB + .0055, [notch, (-notch[1], -notch[0], notch[2], notch[3])], "M_WR_Hardboard"))
    else:
        ms.append(bx(-CR_XI, CR_XI, CR_YB, CR_YT, CR_ZB, CR_ZB + .0055, "M_WR_Hardboard"))
    ysh = .405
    ms.append(bx(-CR_XI, CR_P1 - CR_PT / 2, ysh, ysh + .018, CR_ZB + .0055, CR_ZF - .03, wn, Lq(q, .0012, 0), Lq(q, 1, 0), 0))   # shelf behind the cane door
    ms.append(bx(CR_P1 + CR_PT / 2, CR_P2 - CR_PT / 2, ysh, ysh + .018, CR_ZB + .0055, CR_ZF - .052, wn, Lq(q, .0012, 0), Lq(q, 1, 0), 0))   # centre shelf
    if q < 2:   # shelf pins (brass) under the shelves at the sides
        for (xa, xb) in ((-CR_XI, CR_P1 - CR_PT / 2), (CR_P1 + CR_PT / 2, CR_P2 - CR_PT / 2)):
            for xx, sgn in ((xa, 1), (xb, -1)):
                for zz in (CR_ZB + .05, CR_ZF - .08):
                    ms.append(put(lathe([(0, 0), (.0025, 0), (.0025, .009), (0, .009)], 6, "M_Brass"), T(xx, ysh - .0025, zz), Rz(D(-90 * sgn))))
    hulls += [hull_box(-CR_XO + CR_ST / 2, (CR_Y0 + CR_YT) / 2, (CR_ZB + CR_ZF) / 2, CR_ST, CR_YT - CR_Y0, CR_ZF - CR_ZB),
              hull_box(CR_XO - CR_ST / 2, (CR_Y0 + CR_YT) / 2, (CR_ZB + CR_ZF) / 2, CR_ST, CR_YT - CR_Y0, CR_ZF - CR_ZB),
              hull_box(0, (CR_Y0 + CR_YB) / 2, (CR_ZB + CR_ZF) / 2, 2 * CR_XI, CR_YB - CR_Y0, CR_ZF - CR_ZB),
              hull_box(0, (CR_YB + CR_YT) / 2, CR_ZB + .003, 2 * CR_XI, CR_YT - CR_YB, .006),
              hull_box(-CR_XI + CR_BAY / 2, ysh + .009, (CR_ZB + CR_ZF - .03) / 2, CR_BAY, .018, CR_ZF - .03 - CR_ZB),
              hull_box(0, ysh + .009, (CR_ZB + CR_ZF - .052) / 2, CR_P2 - CR_P1 - CR_PT, .018, CR_ZF - .052 - CR_ZB)]
    for px in (CR_P1, CR_P2):
        hulls.append(hull_box(px, (CR_YB + CR_YT) / 2, (CR_ZB + CR_ZF) / 2, CR_PT, CR_YT - CR_YB, CR_ZF - CR_ZB))
    # ---- record bay dividers: radiused front-top corner, set 20 mm back from the front
    for xc in CR_DIV:
        zf_, zb_, yt_, R = CR_ZF - .020, CR_ZB + .0075, CR_YB + .300, .085
        pts = [(zb_, CR_YB), (zf_, CR_YB), (zf_, yt_ - R)]
        for k in range(1, Lq(q, 8, 4, 2) + 1):
            an = D(90 * k / Lq(q, 8, 4, 2)); pts.append((zf_ - R + R * math.cos(an), yt_ - R + R * math.sin(an)))
        pts.append((zb_, yt_))
        dv = plate_xy([(z_, y_) for z_, y_ in pts], -CR_DIV_T / 2, CR_DIV_T / 2, wn, grain=1)
        dv = put(dv, T(xc, 0, 0), Ry(D(-90)))                        # plate x -> asset z, plate z (thickness) -> asset x
        ms.append(dv)
        hulls.append(hull_box(xc, (CR_YB + yt_) / 2, (zb_ + zf_) / 2, CR_DIV_T, yt_ - CR_YB, zf_ - zb_))
    # ---- legs on a recessed walnut apron frame
    ay0, ay1, ax, az, at = .150, CR_Y0, .700, .170, .020
    ms += [bx(-ax, ax, ay0, ay1, az - at, az, wn, r, sg, 0), bx(-ax, ax, ay0, ay1, -az, -az + at, wn, r, sg, 0),
           bx(-ax, -ax + at, ay0, ay1, -az + at, az - at, wn, r, sg, 2), bx(ax - at, ax, ay0, ay1, -az + at, az - at, wn, r, sg, 2)]
    hulls.append(hull_box(0, (ay0 + ay1) / 2, 0, 2 * ax, ay1 - ay0, 2 * az))
    for sx in (-1, 1):
        for sz in (-1, 1):
            top_ = (sx * (ax - .028), ay0 + .004, sz * (az - .028)); foot = (sx * (ax - .002), 0, sz * (az - .004))
            if q < 2:   # turned mounting block under the apron corner
                ms.append(put(lathe([(0, 0), (.026, 0), (.026, -.006), (.024, -.010), (.021, -.014), (0, -.014)][::-1], Lq(q, 16, 10), wn, sharp=40), T(top_[0], ay0, top_[2])))
            ms += credenza_leg((top_[0], ay0 - .012, top_[2]), foot, .0185, .0115, q)
            hulls.append(hull_box((top_[0] + foot[0]) / 2, ay0 / 2, (top_[2] + foot[2]) / 2, .045, ay0, .045))
    # ---- cane door (left bay): walnut frame, cane panel in a rabbet behind a bead, brass knife hinges, knob
    dx0, dx1 = -CR_XI + CR_REV, CR_P1 - CR_PT / 2 - CR_REV
    dy0, dy1 = CR_YB + CR_REV, CR_YT - CR_REV
    dz0, dz1 = CR_ZF - CR_DT, CR_ZF
    st, rl = .040, .044
    opening = (dx0 + st, dx1 - st, dy0 + rl, dy1 - rl)
    door = []
    fr = holed_board(dx0, dx1, dy0, dy1, dz0 + .007, dz1, [opening], wn, grain=1)
    door.append(fr)
    rear = holed_board(dx0, dx1, dy0, dy1, dz0, dz0 + .007, [(opening[0] - .008, opening[1] + .008, opening[2] - .008, opening[3] + .008)], wn, grain=1)
    door.append(rear)
    cane = put(grid(opening[1] - opening[0] + .014, opening[3] - opening[2] + .014, 1, 1, "M_WR_Cane"), T((opening[0] + opening[1]) / 2, (opening[2] + opening[3]) / 2, dz0 + .0075), Rx(D(90)))
    cane.UV = np.c_[cane.P[:, 0] - opening[0], cane.P[:, 1] - opening[2]]
    door.append(cane)
    if q < 2:   # walnut spline bead holding the cane, just behind the frame's opening
        bd = .006
        o0, o1, o2, o3 = opening
        door += [bx(o0 - .004, o1 + .004, o2 - .004, o2 + bd - .004, dz0 + .0028, dz0 + .0074, wn, .0015, 1, 0),
                 bx(o0 - .004, o1 + .004, o3 - bd + .004, o3 + .004, dz0 + .0028, dz0 + .0074, wn, .0015, 1, 0),
                 bx(o0 - .004, o0 + bd - .004, o2 + bd - .004, o3 - bd + .004, dz0 + .0028, dz0 + .0074, wn, .0015, 1, 1),
                 bx(o1 - bd + .004, o1 + .004, o2 + bd - .004, o3 - bd + .004, dz0 + .0028, dz0 + .0074, wn, .0015, 1, 1)]
    kx = dx1 - st / 2; ky = .425
    door.append(put(flat_knob("M_Brass", q), T(kx, ky, dz1), Rx(D(90))))
    if q < 2:
        door.append(put(lathe([(0, 0), (.0105, 0), (.0102, .0006), (.0085, .0011), (0, .0011)], Lq(q, 16, 10), "M_Brass"), T(kx, ky, dz1), Rx(D(90))))   # rosette
    piv = (dx0 + .0045, (dy0 + dy1) / 2, CR_ZF - .0045)          # knife-hinge pin axis
    if q < 2:
        for top, (g0, g1) in ((True, (dy1, CR_YT)), (False, (CR_YB, dy0))):
            dp, cp = knife_hinge(dx0, g0, g1, 1, top, q, CR_ZF); door += dp; ms += cp
    ms += tag(door, "Door_Cane", piv)
    h = hull_box((dx0 + dx1) / 2, (dy0 + dy1) / 2, (dz0 + dz1) / 2, dx1 - dx0, dy1 - dy0, CR_DT); h.node, h.pivot = "Door_Cane", piv; hulls.append(h)
    # ---- sliding doors (centre bay): front door left half, back door right half, recessed brass cups
    cx0, cx1 = CR_P1 + CR_PT / 2, CR_P2 - CR_PT / 2
    ov = .014; mid = (cx0 + cx1) / 2; sy0, sy1 = CR_YB + .0035, CR_YT - .0035
    specs = [("Door_SlideFront", cx0 + CR_REV, mid + ov, CR_ZF - CR_DT, CR_ZF, cx0 + CR_REV + .040),
             ("Door_SlideBack", mid - ov, cx1 - CR_REV, CR_ZF - 2 * CR_DT - .003, CR_ZF - CR_DT - .003, cx1 - CR_REV - .040)]
    for node, xa, xb, za, zb, pxc in specs:
        part = []
        pull_hole = (pxc - .012, pxc + .012, .385 - .042, .385 + .042)
        if q < 2:
            part.append(holed_board(xa, xb, sy0, sy1, za + .008, zb, [pull_hole], wn, grain=1, returns=False))
            part.append(holed_board(xa, xb, sy0, sy1, za, za + .008, [], wn, grain=1))
            _, cup = recessed_pull(pxc, .385, zb, CR_DT, q); part += cup
        else:
            part.append(bx(xa, xb, sy0, sy1, za, zb, wn, 0, 0, 1))
            part.append(quad((pull_hole[0], pull_hole[2], zb + .0005), (pull_hole[1], pull_hole[2], zb + .0005), (pull_hole[1], pull_hole[3], zb + .0005), (pull_hole[0], pull_hole[3], zb + .0005), "M_Brass", (0, 0, 1)))
        pv = ((xa + xb) / 2, (sy0 + sy1) / 2, zb)
        ms += tag(part, node, pv)
        h = hull_box((xa + xb) / 2, (sy0 + sy1) / 2, (za + zb) / 2, xb - xa, sy1 - sy0, zb - za); h.node, h.pivot = node, pv; hulls.append(h)
    if q < 2:   # door tracks: dark grooves in the bottom and under the top, walnut guide strips between them
        for zz in (CR_ZF - CR_DT - .0015,):
            ms.append(bx(cx0, cx1, CR_YB, CR_YB + .0035, zz - .0012, zz + .0012, wn, 0, 0, 0))
            ms.append(bx(cx0, cx1, CR_YT - .0035, CR_YT, zz - .0012, zz + .0012, wn, 0, 0, 0))
    # ---- records in the right bay (node Records)
    if q < 2:
        slots = [(CR_P2 + CR_PT / 2, CR_DIV[0] - CR_DIV_T / 2, 15, 6.0, 11, True), (CR_DIV[0] + CR_DIV_T / 2, CR_DIV[1] - CR_DIV_T / 2, 22, 1.5, 12, True),
                 (CR_DIV[1] + CR_DIV_T / 2, CR_DIV[2] - CR_DIV_T / 2, 8, 10.0, 13, False), (CR_DIV[2] + CR_DIV_T / 2, CR_XI, 19, 3.5, 14, True)]
        recs = []
        for xa, xb, n, lean, sd, left in slots:
            recs += record_slot(xa, xb, n, lean, sd, CR_ZB + .040, CR_YB, q, left)
        ms += tag(recs, "Records", ((CR_P2 + CR_XI) / 2, CR_YB, 0.0))
    else:   # one block per slot, spines from the atlas
        blocks = []
        for xa, xb, fill in ((CR_P2 + CR_PT / 2, CR_DIV[0] - CR_DIV_T / 2, .055), (CR_DIV[0] + CR_DIV_T / 2, CR_DIV[1] - CR_DIV_T / 2, .085),
                             (CR_DIV[1] + CR_DIV_T / 2, CR_DIV[2] - CR_DIV_T / 2, .03), (CR_DIV[2] + CR_DIV_T / 2, CR_XI, .068)):
            b = bx(xa, xa + fill, CR_YB, CR_YB + .310, CR_ZB + .040, CR_ZB + .354, "M_WR_Records")
            fu = (b.P[:, 1] - CR_YB) / .31 * 0.97 + .01; fv = (b.P[:, 0] - xa) / fill * .48 + .01
            b.UV = np.c_[fu, fv]; blocks.append(b)
        ms += tag(blocks, "Records", ((CR_P2 + CR_XI) / 2, CR_YB, 0.0))
    return ms, hulls

# ====================================================================== SmokingStand
SS_BASE_R = .130
SS_PLATE_Y = .5843                                 # spinner plate top
SS_RIM_Y = .6055                                   # bowl rim top
SS_RESTS = (90.0, 210.0, 330.0)                    # cigarette rest notches (deg, 0 = +Z, CCW seen from above)

def lathe_notched(pts, seg, mat, y_top, notches, depth, half_deg, band=.010, sharp=50):
    """lathe() whose rim (vertices within `band` below y_top) dips into U-shaped notches at the given
    angles (degrees about +Y, 0 = +Z): cigarette rests."""
    m = lathe(pts, seg, mat, sharp=sharp)
    a = np.degrees(np.arctan2(m.P[:, 0], m.P[:, 2]))
    dip = np.zeros(len(m.P))
    for c in notches:
        da = np.abs((a - c + 180) % 360 - 180) / half_deg
        dip = np.maximum(dip, np.where(da < 1, np.sqrt(np.clip(1 - da ** 2, 0, 1)), 0))
    w = np.clip((m.P[:, 1] - (y_top - band)) / band, 0, 1) ** 1.5
    m.P[:, 1] -= depth * dip * w
    weld_normals(m, keep_sharp=sharp); return m

def ash_clump(rng, s, q, mat="M_WR_Ash"):
    """Irregular flattened clump of cigarette ash (noise-displaced sphere), sitting on y = 0."""
    m = sphere(1.0, Lq(q, 10, 7, 5), Lq(q, 6, 4, 3), mat)
    d = m.P / (np.linalg.norm(m.P, axis=1, keepdims=True) + 1e-9); f = np.ones(len(m.P))
    for _ in range(4):
        k = rng.normal(0, 1, 3); k *= rng.uniform(2, 4) / np.linalg.norm(k); f += rng.uniform(.08, .2) * np.sin(d @ k + rng.uniform(0, 6.3))
    m.P = d * f[:, None]; weld_normals(m)
    m.P *= (s, s * rng.uniform(.25, .4), s * rng.uniform(.55, .9)); m.P[:, 1] -= m.P[:, 1].min() + s * .03
    return m

def cig_butt(q, filt=.020, paper=.016, crush=.009, bend=18.0, filtered=True, r=.0039, seed=0):
    """Stubbed-out cigarette lying along +X on y = 0: cork-pattern tipping with the white acetate end, paper
    whose last 9 mm were ground out: flattened, splayed, crumpled and kinked, scorched tan into charred black
    (vertex tint), a sunken charred tobacco end and a crumb of ash. Local frame, bottom on y = 0."""
    rng = np.random.default_rng(seed); n = Lq(q, 10, 7, 4); L = filt + paper; ms = []
    if filtered:
        ms.append(tube([(0, r, 0), (filt, r, 0)], r, n, "M_WR_CigTip", caps=(False, False)))
        ms.append(put(lathe([(0, 0), (r * .95, 0), (r * .95, .0003), (0, .0007)], n, "M_WR_CigPaper"), T(0, r, 0), Rz(D(90))))   # acetate end
    x0 = filt if filtered else 0.0; xc = L - crush
    xs = np.r_[np.linspace(x0, xc, 3), np.linspace(xc, L, Lq(q, 7, 4, 2) + 1)[1:]]
    pm = tube([(x, r, 0) for x in xs], r * .985, n, "M_WR_CigPaper", caps=(not filtered, False))
    if not filtered: pm.mat = "M_WR_CigPaper"
    ns1 = n + 1; nside = len(xs) * ns1
    x = pm.P[:, 0].copy(); f = np.clip((x - xc) / crush, 0, 1)
    P = pm.P.copy()
    P[:, 1] = P[:, 1] * (1 - .52 * f ** .9)                               # pressed flat onto the tray
    P[:, 2] = P[:, 2] * (1 + .38 * f ** .9)                               # and splayed sideways
    crum = rng.normal(0, 1, len(P)) * .00045 * f ** .7; P[:, 1] = np.maximum(P[:, 1] + crum * (P[:, 1] > .002), 0)
    P[:, 2] += rng.normal(0, 1, len(P)) * .0004 * f
    bk = D(bend) * f; dx = P[:, 0] - xc                                     # progressive kink in plan
    P[:, 0] = np.where(f > 0, xc + dx * np.cos(bk) - P[:, 2] * np.sin(bk) * 0, P[:, 0])
    P[:, 2] = np.where(f > 0, P[:, 2] + dx * np.sin(bk), P[:, 2])
    pm.P = P; weld_normals(pm)
    t = np.clip((x - (L - .0065)) / .0065, 0, 1)                           # scorch then char at the end
    tan_, char = np.array((.62, .48, .33)), np.array((.075, .066, .06))
    col = np.ones((len(P), 3)); col = col + (tan_ - col) * (np.clip(t / .55, 0, 1) ** 1.5)[:, None]
    col = col + (char - col) * np.clip((t - .45) / .45, 0, 1)[:, None]
    pm.COL = col; ms.append(pm)
    # sunken charred end: fan from the last ring to a centre pushed 1.5 mm back inside
    ring = pm.P[(len(xs) - 1) * ns1:len(xs) * ns1 - 1]; c = ring.mean(0); tg = ring.mean(0) - pm.P[(len(xs) - 2) * ns1:(len(xs) - 1) * ns1 - 1].mean(0)
    tg /= np.linalg.norm(tg) + 1e-12; c = c - tg * .0015
    cp = np.vstack([c, ring]); ci = [(0, 1 + k, 1 + (k + 1) % len(ring)) for k in range(len(ring))]
    cm = Mesh(cp, np.tile(tg, (len(cp), 1)), np.zeros((len(cp), 2)), ci, "M_WR_Char"); fix_winding(cm); ms.append(cm)
    if q < 2:
        e = ring.mean(0) + tg * .0012; e[1] = 0
        am = ash_clump(rng, .0042, q); am.P += e; ms.append(am)
    return ms

def smoking_stand(q):
    """1950s-60s floor smoking stand 0.62 m: weighted cast base in black enamel with a chrome trim band, chrome column
    with collars, chrome ash receptacle and dished bowl with three cigarette rests, push-button spinner tray (node
    Spinner) with a black Bakelite knob, two stubbed-out butts and ash (node Butts, child of Spinner)."""
    seg = Lq(q, 48, 28, 14); cr = "M_WR_Chrome"; ms = []; n3 = Lq(q, 4, 3, 2)
    base = (Prof(0, 0).line(.118, 0).line(.1255, .0015).line(.129, .0055).line(SS_BASE_R, .0095).line(.1288, .0135)
            .bez((.112, .022), (.07, .036), (.034, .0432), n3 * 2).line(.024, .0448).line(0, .0452).pts())
    ms.append(lathe(base, seg, "M_WR_EnamelBlack", sharp=40))
    if q < 2: ms.append(torus_ring(SS_BASE_R - .0008, .0034, .0098, seg, cr, Lq(q, 8, 6)))          # chrome trim band round the edge
    ms.append(lathe(Prof(0, .043).line(.027, .043).line(.0272, .047).bez((.026, .052), (.016, .056), (.0125, .061), n3).line(.0098, .066).line(0, .066).pts(), seg, cr, sharp=40))
    ms.append(tube([(0, .06, 0), (0, .514, 0)], .0095, Lq(q, 16, 12, 8), cr, caps=(False, False)))
    for yc in ((.300, .318) if q < 2 else ()):   # pair of thin rings at mid height
        ms.append(lathe([(0, yc - .0035), (.0118, yc - .0035), (.0124, yc - .0015), (.0124, yc + .0015), (.0118, yc + .0035), (0, yc + .0035)], Lq(q, 16, 12), cr, sharp=40))
    ms.append(lathe(Prof(0, .505).line(.0115, .505).bez((.014, .512), (.024, .516), (.032, .5185), n3).line(0, .5185).pts(), seg, cr, sharp=40))
    rec = Prof(0, .517).line(.034, .517).bez((.054, .518), (.068, .522), (.0725, .531), n3).line(.0742, .537).line(.0742, .566).line(.0725, .5705).line(0, .5705).pts()
    ms.append(lathe(rec, seg, cr, sharp=40))
    # dished bowl with rolled rim; walk: underside out -> outer wall up -> rim -> inner wall down -> inner floor ring
    bowl = (Prof(.0626, .5705).line(.074, .5705).bez((.084, .573), (.0935, .584), (.0957, .5985), n3 * 2)
            .arc(.0922, SS_RIM_Y - .0035, .0035, 0, 180, Lq(q, 6, 4, 2)).bez((.0875, .598), (.078, .5895), (.068, .5852), n3 * 2)
            .line(.0626, SS_PLATE_Y - .0002).line(.0626, .5705).pts())
    ms.append(lathe_notched(bowl, seg, cr, SS_RIM_Y, SS_RESTS, .0062, 7.5, band=.010))
    ms.append(lathe([(0, .5755), (.0628, .5755), (.0628, .5765), (0, .5765)], Lq(q, 24, 16, 8), "M_PaintBlack"))   # ash chamber seen through the gap
    # spinner tray: slightly dished plate, three low sweep ribs, chrome stem, Bakelite push knob
    sp = []
    sp.append(lathe([(0, SS_PLATE_Y - .0022), (.0617, SS_PLATE_Y - .0022), (.0617, SS_PLATE_Y - .0006), (.0605, SS_PLATE_Y), (.03, SS_PLATE_Y - .0004), (0, SS_PLATE_Y - .0003)],
                    Lq(q, 40, 24, 12), cr, sharp=40))
    if q < 2:
        for k in range(3):
            a = D(30 + 120 * k)
            sp.append(put(rbox(.0035, .0026, .036, .0009, 1, cr, center=True), T(.040 * math.sin(a), SS_PLATE_Y + .0009, .040 * math.cos(a)), Ry(a)))
        sp.append(put(lathe([(.0042, 0), (.0098, 0), (.0101, .0005), (.0096, .0011), (.0042, .0011)], Lq(q, 20, 12), cr, sharp=50), T(0, SS_PLATE_Y - .0003, 0)))   # stem washer
    sp.append(lathe([(0, SS_PLATE_Y - .0004), (.0042, SS_PLATE_Y - .0004), (.0042, .6045), (0, .6045)], Lq(q, 12, 8, 6), cr))
    kn = Prof(0, .6035).line(.0062, .6035).bez((.0105, .6045), (.0136, .6075), (.0138, .6115), Lq(q, 4, 3, 2)).line(.0136, .6162) \
        .bez((.0133, .6195), (.0105, .6218), (.006, .6224), Lq(q, 4, 2, 1)).line(0, .6226).pts()
    sp.append(lathe(kn, Lq(q, 24, 14, 8), "M_PlasticBlack", sharp=40))
    if q < 2:   # knurl flutes on the knob skirt
        for k in range(Lq(q, 16, 10)):
            a = D(360 * k / Lq(q, 16, 10))
            sp.append(put(box(.0016, .0042, .0012, "M_PlasticBlack", center=True), T(.0137 * math.sin(a), .6138, .0137 * math.cos(a)), Ry(a)))
    ms += tag(sp, "Spinner", (0, SS_PLATE_Y, 0))
    # butts and ash on the tray (node Butts, parented to Spinner)
    bt = []
    for (x, z, yaw, kw) in ((.024, .022, 200, dict(filt=.020, paper=.014, crush=.009, bend=22, seed=1)),
                            (-.006, -.033, -16, dict(filt=.020, paper=.010, crush=.008, bend=-16, seed=2)),
                            (-.035, .010, 118, dict(filt=0.0, paper=.024, crush=.010, bend=25, filtered=False, seed=3))):
        bt += [put(m, T(x, SS_PLATE_Y, z), Ry(D(yaw))) for m in cig_butt(q, **kw)]
    if q < 2:
        rng = np.random.default_rng(7)
        for k in range(Lq(q, 7, 3)):
            rr_ = rng.uniform(.022, .050); a = rng.uniform(0, 2 * math.pi)
            am = ash_clump(rng, rng.uniform(.0025, .0055), q); am = put(am, T(rr_ * math.sin(a), SS_PLATE_Y - .0002, rr_ * math.cos(a)), Ry(a)); bt.append(am)
    ms += tag(bt, "Butts", (0, SS_PLATE_Y, 0))
    hulls = [hull_prism(0, 0, SS_BASE_R, .03, 0, .046, 12), hull_box(0, .29, 0, .022, .48, .022), hull_prism(0, 0, .074, .0957, .517, SS_RIM_Y, 12)]
    return ms, hulls

PARENTS = {"SmokingStand": {"Butts": "Spinner"}}

# ====================================================================== CoatTree (bentwood) + fedora
CT_LEG_AZ = (180.0, 60.0, 300.0)                   # azimuth (deg, 0 = +Z, positive toward +X)
CT_UP_AZ = (0.0, 120.0, 240.0)                     # upper (hat) hooks; the fedora hangs on the 0 deg (front) one
CT_LO_AZ = CT_LEG_AZ                               # lower (coat) hooks, over the legs
CT_UP_Y, CT_LO_Y = 1.535, 1.350
CT_UP_SC, CT_LO_SC = 1.22, .80
CT_RING_Y = .300

def ct_pole_r(y):
    return float(np.interp(y, (.45, 1.62, 1.70), (.0205, .0175, .0168)))

def ct_dir(az): a = D(az); return np.array((math.sin(a), 0.0, math.cos(a)))

def thin_path(P, R, turn_deg, max_len=.08):
    """Drop points on straight runs of a smoothed path: keep a point once the direction turned more than turn_deg
    (or the run grew past max_len) since the last kept one; radii follow."""
    P = np.asarray(P, float); keep = [0]
    for i in range(1, len(P) - 1):
        a = P[i] - P[keep[-1]]; b = P[i + 1] - P[i]; la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if la < 1e-9 or lb < 1e-9: continue
        if math.degrees(math.acos(np.clip(a @ b / la / lb, -1, 1))) > turn_deg or la > max_len: keep.append(i)
    keep.append(len(P) - 1); return P[keep], np.asarray(R)[keep]

def ct_leg_path(q):
    lr = .0135
    ctrl = [(ct_pole_r(.98) + .006, .985), (ct_pole_r(.90) + lr, .90), (ct_pole_r(.75) + lr, .75), (ct_pole_r(.62) + lr, .615), (.042, .53),
            (.085, .435), (.125, .335), (.175, .215), (.225, .115), (.262, .046), (.288, .0135), (.318, .0125), (.342, .017), (.356, .028), (.360, .039)]
    P = chaikin(ctrl, Lq(q, 3, 2, 1))
    R = np.interp(np.arange(len(P)) / (len(P) - 1), (0, .07, .25, .8, .93, 1), (.006, .0122, lr, lr, .0125, .0112))
    return thin_path(P, R, Lq(q, 4.5, 8, 14), Lq(q, .09, .15, .3))

def ct_hook_path(q, y0, sc):
    hr = .0105 * (1 if sc > .9 else .92)
    ctrl = [(ct_pole_r(y0) + .005, y0 - .075), (ct_pole_r(y0) + hr, y0 - .03), (ct_pole_r(y0) + hr, y0 + .01), (.040 * sc, y0 + .052 * sc), (.085 * sc, y0 + .074 * sc),
            (.128 * sc, y0 + .098 * sc), (.154 * sc, y0 + .133 * sc), (.154 * sc, y0 + .168 * sc), (.137 * sc, y0 + .186 * sc), (.116 * sc, y0 + .180 * sc), (.107 * sc, y0 + .162 * sc)]
    P = chaikin(ctrl, Lq(q, 3, 2, 1))
    R = np.interp(np.arange(len(P)) / (len(P) - 1), (0, .12, .3, 1), (.0045, hr, hr, hr * .82))
    return thin_path(P, R, Lq(q, 5, 9, 15), Lq(q, .05, .1, .2))

def radial(P2, az):
    d = ct_dir(az); return np.array([d * p[0] + np.array((0, p[1], 0)) for p in P2])

def dome_screw(pos, nrm, q, r=.0042):
    m = lathe([(0, 0), (r, 0), (r * .92, r * .25), (r * .6, r * .45), (0, r * .52)], Lq(q, 10, 6), "M_Brass", sharp=50)
    return along(put(m, T(0, 0, 0)), pos - nrm * .0008, pos + nrm)

def fedora_parts(q):
    """Fur-felt fedora, hat-local frame: brim plane y = 0 at the band, crown up +Y, front +Z. Teardrop crease and
    front pinches, snap brim (down at the front, up at the back), grosgrain band with a flat bow on the left,
    leather sweatband inside, bound brim edge."""
    ax, az = .081, .098; Hf, Hb = .104, .116; nt = Lq(q, 64, 36, 18)
    th = np.linspace(0, 2 * math.pi, nt + 1)
    prof = [(1.0, 0.0), (.995, .12), (.982, .30), (.962, .50), (.935, .68), (.912, .80), (.893, .88), (.868, .935), (.836, .972), (.80, .995),
            (.70, 1.015), (.55, 1.025), (.38, 1.03), (.20, 1.03), (.0, 1.025)]
    if q == 1: prof = prof[::2] + [prof[-1]] if len(prof) % 2 == 0 else prof[::2]
    if q == 2: prof = [(1.0, 0), (.96, .5), (.9, .85), (.78, 1.0), (.4, 1.03), (0, 1.025)]
    rows = []
    for rho, h in prof:
        zs = rho if rho >= .8 else .64 + (.8 - .64) * rho / .8
        x = ax * rho * np.sin(th); z = az * zs * np.cos(th)
        H = Hf + (Hb - Hf) * (1 - np.cos(th)) / 2; y = h * H
        # front pinches (dents either side of the front, upper crown)
        g = np.exp(-((np.abs(((th + math.pi) % (2 * math.pi)) - math.pi) - D(42)) / D(20)) ** 2) * (np.cos(th) > 0)
        x = x * (1 - .20 * g * np.clip((h - .35) / .6, 0, 1) ** 1.2)
        # teardrop crease along the crown top, deeper and wider toward the back
        zn = z / az; wid = .020 + .014 * np.clip((1 - zn) / 2, 0, 1)
        L_ = np.clip((zn + .85) / .35, 0, 1) * np.clip((.98 - zn) / .5, 0, 1)
        dep = .030 * (.6 + .4 * np.clip((1 - zn) / 1.6, 0, 1))
        y = y - dep * np.exp(-(x / wid) ** 2) * L_ * np.clip((h - .78) / .2, 0, 1) ** 1.3
        rows.append(np.c_[x, y, z])
    K = nt + 1; P = np.vstack(rows); I = []
    for r_ in range(len(rows) - 1):
        for k in range(nt):
            a = r_ * K + k; b = a + 1; c = a + K; d = c + 1; I += [(a, c, d), (a, d, b)]
    crown = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M_WR_Felt"); crown.N[:] = (0, 1, 0); weld_normals(crown)
    cen = np.array((0, .05, 0)); 
    if np.einsum("ij,ij->i", crown.N, crown.P - cen).mean() < 0: crown.I = crown.I[:, ::-1].copy(); weld_normals(crown)
    t = .0026
    inner = crown.copy(); inner.P = crown.P - crown.N * t; inner.P[:K, 1] = -.0024; inner = inner.flip()
    # brim
    nb = Lq(q, 7, 4, 2); ts = np.linspace(0, 1, nb + 1); bw_x, bw_z = .060, .064
    def snap(th_): return .011 - .016 * np.cos(th_) - .011 * np.clip(np.cos(th_), 0, 1) ** 2 + .004 * np.sin(th_) ** 2
    def brim_rows(dy, rho0):
        out = []
        for tt in ts:
            x = (ax * rho0 + bw_x * tt) * np.sin(th); z = (az * rho0 + bw_z * tt) * np.cos(th)
            y = snap(th) * tt ** 1.7 + dy
            out.append(np.c_[x, y, z])
        return out
    def sheet(rows_, mat, up):
        P = np.vstack(rows_); I = []
        for r_ in range(len(rows_) - 1):
            for k in range(nt):
                a = r_ * K + k; b = a + 1; c = a + K; d = c + 1; I += [(a, c, d), (a, d, b)]
        m = Mesh(P, np.tile((0, 1 if up else -1, 0), (len(P), 1)), np.zeros((len(P), 2)), I, mat)
        I2 = m.I; tt_ = P[I2]; fn = np.cross(tt_[:, 1] - tt_[:, 0], tt_[:, 2] - tt_[:, 0])
        if (fn[:, 1].mean() < 0) == up: m.I = m.I[:, ::-1].copy()
        weld_normals(m); return m
    top = sheet(brim_rows(0.0, 1.0), "M_WR_Felt", True)
    bot = sheet(brim_rows(-.0024, 1.0 - t / ax), "M_WR_Felt", False)
    e0 = brim_rows(0.0, 1.0)[-1]; e1 = brim_rows(-.0024, 1.0 - t / ax)[-1]
    edge = Mesh(np.vstack([e0, e1]), np.zeros((2 * K, 3)), np.zeros((2 * K, 2)), [(k, k + 1, K + k + 1) for k in range(nt)] + [(k, K + k + 1, K + k) for k in range(nt)], "M_WR_Grosgrain")
    edge.N[:] = np.vstack([e0, e1]) * (1, 0, 1); edge.N /= np.linalg.norm(edge.N, axis=1, keepdims=True); fix_winding(edge)
    ms = [crown, inner, top, bot, edge]
    # grosgrain band (1.1 mm proud) over the lower crown, flat bow on the left side
    if q < 2:
        hb = .034; nrow = 4; band_rows = []; top_rows = []
        for j in range(nrow + 1):
            yy = .0004 + hb * j / nrow; idx = np.argmin([abs(p[1] - yy / Hf) for p in prof[:6]])
            rho = np.interp(yy, [p[1] * (Hf + Hb) / 2 for p in prof[:6]], [p[0] for p in prof[:6]])
            x = (ax * rho + .0011) * np.sin(th); z = (az * rho + .0011) * np.cos(th)
            band_rows.append(np.c_[x, np.full(K, yy), z])
        bm = sheet(band_rows, "M_WR_Grosgrain", True)
        bm.N = np.c_[band_rows[0][:, 0], np.zeros(K), band_rows[0][:, 2]].repeat(1, 0)
        Nn = np.vstack([np.c_[r_[:, 0] / ax ** 2, np.zeros(K), r_[:, 2] / az ** 2] for r_ in band_rows]); bm.N = Nn / np.linalg.norm(Nn, axis=1, keepdims=True)
        fix_winding(bm); ms.append(bm)
        rt = band_rows[-1]; rho_t = np.interp(hb + .0004, [p[1] * (Hf + Hb) / 2 for p in prof[:6]], [p[0] for p in prof[:6]])
        inn = np.c_[ax * rho_t * np.sin(th) * .995, np.full(K, hb + .0004), az * rho_t * np.cos(th) * .995]
        lid = Mesh(np.vstack([inn, rt]), np.tile((0, 1, 0), (2 * K, 1)), np.zeros((2 * K, 2)), [(k, K + k, K + k + 1) for k in range(nt)] + [(k, K + k + 1, k + 1) for k in range(nt)], "M_WR_Grosgrain")
        ms.append(fix_winding(lid))
        # bow: two folded loops and a knot, flat against the band at the left (-X)
        rho_b = np.interp(.017, [p[1] * (Hf + Hb) / 2 for p in prof[:6]], [p[0] for p in prof[:6]])
        bxp = -(ax * rho_b + .0011)
        for (dz, w, h, th_) in ((-.013, .022, .026, .0016), (.006, .018, .022, .0016)):
            ms.append(put(rbox(th_, h, w, .0007, 1, "M_WR_Grosgrain", center=True), T(bxp - th_ / 2 - .0002, .017, dz)))
        ms.append(put(rbox(.0032, .0300, .0075, .0012, 1, "M_WR_Grosgrain", center=True), T(bxp - .0018, .017, -.003)))
        for k in range(2):   # trailing tails below the knot
            ms.append(put(rbox(.0012, .012, .006, .0005, 1, "M_WR_Grosgrain", center=True), T(bxp - .0016, .006 - .001 * k, -.006 + .008 * k), Rx(D(12 - 24 * k))))
        # leather sweatband inside
        sw = []
        for j in range(3):
            yy = -.0022 + .036 * j / 2
            rho = np.interp(max(yy, 0), [p[1] * (Hf + Hb) / 2 for p in prof[:6]], [p[0] for p in prof[:6]])
            sw.append(np.c_[(ax * rho - t - .0012) * np.sin(th), np.full(K, yy), (az * rho - t - .0012) * np.cos(th)])
        sm = sheet(sw, "M_LeatherCognac", True); Nn = -np.vstack([np.c_[r_[:, 0], np.zeros(K), r_[:, 2]] for r_ in sw]); sm.N = Nn / np.linalg.norm(Nn, axis=1, keepdims=True)
        fix_winding(sm); ms.append(sm)
    for m in ms:
        if m.mat != "M_WR_Felt" or True: box_uv(m, 1)
    return ms

def fedora_xf():
    """Hat placement on the front upper hook: the hook's scroll sits inside the crown, the crown's inner top under
    the crease rests on the scroll's highest point; the hat turns so its front faces +X."""
    hp, _ = ct_hook_path(0, CT_UP_Y, CT_UP_SC); Pw = radial(hp, CT_UP_AZ[0])
    top = Pw[np.argmax(Pw[:, 1])]
    # inner felt under the crease (hat-local y 0.0845 at the crown centre) sits on the top of the scroll (hook radius 10.5 mm);
    # hangs 6 deg off plumb with the brim 1 cm clear of the pole (checked against the pole and every hook)
    return top, chain(T(top[0], top[1] + .0105 + .0004, top[2]), Rx(D(-6)), Ry(D(90)), T(0, -.0845, 0))

def coat_tree(q):
    """Bentwood coat tree 1.80 m: turned tapering pole with acorn-ball finial and drop end, three S-bent legs screwed to
    the pole, umbrella ring screwed inside the legs, enamelled drip pan, three large scroll hooks (hats) and three
    smaller (coats) with turned button ends. Node Fedora: felt fedora hung on the front upper hook."""
    wd = "M_WR_BentBeech"; ms = []; hulls = []; seg = Lq(q, 20, 12, 8)
    pole = (Prof(0, .368).line(.006, .369).bez((.018, .374), (.026, .392), (.0255, .410), Lq(q, 4, 3, 1)).bez((.025, .425), (.0215, .435), (.0205, .45), Lq(q, 3, 2, 1))
            .line(ct_pole_r(1.0), 1.0).line(.0175, 1.62).line(.0205, 1.624).line(.0212, 1.630).line(.0205, 1.636).line(.0172, 1.640).line(.0168, 1.700)
            .bez((.0168, 1.708), (.011, 1.712), (.0108, 1.722), Lq(q, 3, 2, 1)).line(.0118, 1.748)
            .arc(0, 1.7725, .0265, -64, 90, Lq(q, 8, 5, 3)).pts())
    ms.append(lathe(pole, seg, wd, sharp=40)); box_uv(ms[-1], 1)
    hulls.append(hull_box(0, 1.08, 0, .046, 1.44, .046))
    lp, lr = ct_leg_path(q)
    for az in CT_LEG_AZ:
        P = radial(lp, az); ms.append(tube(P, lr, Lq(q, 10, 8, 5), wd, caps=(True, True)))
        if q < 2:
            d = ct_dir(az)
            for yy in (.70, .84):
                pos = d * (ct_pole_r(yy) + 2 * .0135) + (0, yy, 0); ms.append(dome_screw(pos, d, q))
        a0 = radial([(ct_pole_r(.95), .96), (ct_pole_r(.6) + .027, .6)], az); a1 = radial([(.10, .40), (.20, .17)], az); a2 = radial([(.24, .07), (.36, .0)], az)
        for (u, v) in ((a0[0], a0[1]), (a0[1], a1[0]), (a1[0], a1[1]), (a1[1], a2[0]), (a2[0], a2[1])):
            pts = [u + o for o in ((-.014, -.014, -.014), (.014, -.014, -.014), (-.014, .014, -.014), (.014, .014, -.014),
                                   (-.014, -.014, .014), (.014, -.014, .014), (-.014, .014, .014), (.014, .014, .014))] + \
                  [v + o for o in ((-.014, -.014, -.014), (.014, -.014, -.014), (-.014, .014, -.014), (.014, .014, -.014),
                                   (-.014, -.014, .014), (.014, -.014, .014), (-.014, .014, .014), (.014, .014, .014))]
            pts = np.array(pts); pts[:, 1] = np.maximum(pts[:, 1], 0)
            hulls.append(hull_pts(pts))
    # umbrella ring screwed to the inside of the legs
    rho_l = float(np.interp(CT_RING_Y, lp[::-1, 1], lp[::-1, 0])); rr = .0095
    Rr = rho_l - .0135 - rr + .0006
    ms.append(torus_ring(Rr, rr, CT_RING_Y, Lq(q, 48, 28, 14), wd, Lq(q, 8, 6, 4)))
    hulls.append(hull_prism(0, 0, Rr + rr, Rr + rr, CT_RING_Y - rr, CT_RING_Y + rr, 12))
    if q < 2:
        for az in CT_LEG_AZ:
            d = ct_dir(az); ms.append(dome_screw(d * (Rr - rr) + (0, CT_RING_Y, 0), -d, q, .0036))
    # drip pan on the floor under the ring
    pan = Prof(0, 0).line(.122, 0).line(.1265, .003).line(.1285, .030).line(.1325, .0335).line(.1335, .0355).line(.1305, .0362).line(.1255, .0335) \
        .line(.1235, .0045).line(.119, .0025).line(0, .0025).pts()
    ms.append(lathe(pan, Lq(q, 40, 24, 12), "M_WR_EnamelBlack", sharp=40))
    hulls.append(hull_prism(0, 0, .133, .133, 0, .036, 12))
    # hooks
    for az, y0, sc in [(a, CT_UP_Y, CT_UP_SC) for a in CT_UP_AZ] + [(a, CT_LO_Y, CT_LO_SC) for a in CT_LO_AZ]:
        hp, hr = ct_hook_path(q, y0, sc); P = radial(hp, az)
        ms.append(tube(P, hr, Lq(q, 10, 8, 5), wd, caps=(True, False)))
        end = P[-1]; dlast = P[-1] - P[-2]; dlast /= np.linalg.norm(dlast)
        btn = lathe([(0, 0), (.0085, 0), (.0118, .004), (.0122, .0075), (.0105, .0108), (.006, .0128), (0, .0132)], Lq(q, 14, 10, 6), wd, sharp=50)
        ms.append(along(btn, end - dlast * .004, end + dlast))
        if q < 2:
            d = ct_dir(az); yy = y0 - .03; ms.append(dome_screw(d * (ct_pole_r(yy) + 2 * hr[len(hr) // 4]) + (0, yy, 0), d, q))
        S_ = np.vstack([P[::max(1, len(P) // 7)], P[-1:]]); off = np.array([(dx, dy, dz) for dx in (-.012, .012) for dy in (-.012, .012) for dz in (-.012, .012)])
        hulls.append(hull_pts((S_[:, None, :] + off[None]).reshape(-1, 3)))
    # fedora on the front upper hook
    top, M = fedora_xf()
    hat = [m.xf(M) for m in fedora_parts(q)]
    ms += tag(hat, "Fedora", tuple(top))
    hp = np.vstack([m.P for m in hat]); c = hp.mean(0)
    h = hull_box(c[0], c[1], c[2], *(hp.max(0) - hp.min(0))); h.node, h.pivot = "Fedora", tuple(top); hulls.append(h)
    return ms, hulls

# ====================================================================== WallClock_Starburst
CK_FACE_Z = .0566                                  # walnut dial face plane
CK_TIME = (10, 9, 36)

def clock_hand(poly, z0, z1, mat, hub_r, hub_z0, hub_z1, q, extra=()):
    ms = [plate_xy(poly, z0, z1, mat, grain=1)]
    ms.append(put(lathe([(0, hub_z0), (hub_r, hub_z0), (hub_r, hub_z1 - .0003), (hub_r * .8, hub_z1), (0, hub_z1)], Lq(q, 16, 10, 6), mat, sharp=50), Rx(D(90))))
    for (cx, cy, rr) in extra:
        ms.append(put(lathe([(0, z0), (rr, z0), (rr, z1), (0, z1)], Lq(q, 16, 10, 6), mat), T(cx, cy, 0), Rx(D(90))))
    return ms

def ck_z(m):   # lathe along +Y -> along +Z
    return put(m, Rx(D(90)))

def wall_clock(q):
    """1960 starburst wall clock, 0.60 m: walnut dial disc with eased edge and inlaid brass ring, twelve brass index
    bars (double at 12), brass hands (nodes HourHand / MinuteHand / SecondHand, pivot at the dial centre), two brass
    hub plates carrying 48 brass rays in two planes (12 long, 12 medium, 24 short) with ball tips, black
    movement can on the back. Origin at the centre of the back plane (wall), face +Z."""
    ms = []; br = "M_Brass"; seg = Lq(q, 40, 24, 12)
    ms.append(ck_z(lathe([(0, 0), (.044, 0), (.0465, .0012), (.0475, .003), (.0475, .022), (.046, .0238), (0, .0238)], Lq(q, 28, 16, 10), "M_BlackSteel", sharp=40)))
    ms.append(ck_z(lathe([(0, .0236), (.1035, .0236), (.1045, .0246), (.1045, .0284), (.1030, .0294), (0, .0294)], seg, br, sharp=40)))      # back hub plate
    ms.append(ck_z(lathe([(0, .0292), (.050, .0292), (.050, .0312), (0, .0312)], Lq(q, 24, 12, 8), br)))                                     # spacer
    ms.append(ck_z(lathe([(0, .0310), (.0965, .0310), (.0975, .0318), (.0975, .0344), (.0962, .0352), (0, .0352)], seg, br, sharp=40)))      # front hub plate
    # rays
    rs = Lq(q, 8, 6, 4); bs = Lq(q, (12, 8), (8, 6), (6, 4))
    rays = [(30.0 * k, .100, .286, .0022, .0088, .0265) for k in range(12)] + \
           [(15.0 + 30 * k, .094, .232, .0019, .0068, .0331) for k in range(12)] + \
           [(7.5 + 15 * k, .101, .180, .0015, .0050, .0265) for k in range(24)]
    for a, r0, r1, rr, rb, z in rays:
        c, s_ = math.sin(D(a)), math.cos(D(a))
        p0 = np.array((r0 * c, r0 * s_, z)); p1 = np.array(((r1 - rb * .6) * c, (r1 - rb * .6) * s_, z))
        ms.append(tube([p0, p1], [rr, rr * .9], rs, br, caps=(False, False)))
        nb_ = bs if rb > .008 else (max(bs[0] - 2, 6), max(bs[1] - 2, 4))
        ms.append(sphere(rb, nb_[0], nb_[1], br, ((r1) * c, (r1) * s_, z)))
        if q < 1:   # turned collar where the rod meets the ball
            ms.append(along(lathe([(0, 0), (rr * 1.5, 0), (rr * 1.7, rb * .25), (rr * 1.2, rb * .45), (0, rb * .45)], rs, br), p1 - (p1 - p0) / np.linalg.norm(p1 - p0) * rb * .35, p1 + (p1 - p0)))
    # walnut dial disc with eased front edge, inlaid brass ring, index bars
    disc = ck_z(lathe([(0, .0350), (.0862, .0350), (.0888, .0364), (.0898, .0420), (.0895, .0496), (.0876, .0540), (.0836, .0561), (.0780, CK_FACE_Z), (0, CK_FACE_Z)],
                      Lq(q, 48, 28, 14), "M_Walnut", sharp=40))
    box_uv(disc, 0); ms.append(disc)
    if q < 2: ms.append(ck_z(torus_ring(.0806, .0009, CK_FACE_Z - .0004, Lq(q, 48, 28), br, 4)))
    for k in range(12):
        a = D(30 * k); c, s_ = math.sin(a), math.cos(a)
        L, W = (.017, .0042) if k % 3 == 0 else (.013, .0030)
        offs = (-.0036, .0036) if k == 0 else (0.0,)
        for o in offs:
            m = put(rbox(W, L, .0011, Lq(q, .0004, 0), Lq(q, 1, 0), br, center=True), T(0, 0, CK_FACE_Z + .00055))
            ms.append(put(m, Rz(-a), T(o, .0695, 0)))
    # hands (pointing +Y at 12 before the time rotation)
    hh, mm, ss_ = CK_TIME
    ang = {"HourHand": (hh % 12 + mm / 60 + ss_ / 3600) * 30, "MinuteHand": (mm + ss_ / 60) * 6, "SecondHand": ss_ * 6}
    hour = [(.0017, -.013), (.0024, 0), (.0029, .022), (.0060, .0355), (.0015, .0495), (0, .052), (-.0015, .0495), (-.0060, .0355), (-.0029, .022), (-.0024, 0), (-.0017, -.013)]
    minute = [(.0015, -.017), (.0021, 0), (.0018, .052), (.0036, .064), (0, .0805), (-.0036, .064), (-.0018, .052), (-.0021, 0), (-.0015, -.017)]
    second = [(.0007, -.021), (.0007, 0), (.00045, .083), (0, .0855), (-.00045, .083), (-.0007, 0), (-.0007, -.021)]
    z = CK_FACE_Z; pv = (0, 0, z)
    hands = {"HourHand": clock_hand(hour, z + .0016, z + .0024, br, .0046, z, z + .0026, q),
             "MinuteHand": clock_hand(minute, z + .0033, z + .0040, br, .0034, z + .0026, z + .0042, q)
                           + [ck_z(lathe([(0, z + .0042), (.0040, z + .0042), (.0040, z + .0050), (.0030, z + .0060), (0, z + .0062)], Lq(q, 16, 10, 6), br, sharp=50))],
             "SecondHand": clock_hand(second, z + .0066, z + .0071, br, .0021, z + .0062, z + .0080, q, extra=((0, -.0175, .0042),))}
    for nm, parts in hands.items():
        ms += tag([put(m, Rz(-D(ang[nm]))) for m in parts], nm, pv)
    h = hull_prism(0, 0, .2975, .2975, 0, .062, 16).xf(Rx(D(90)))
    return ms, [h]

# ====================================================================== registry
REG = {
    "HiFi_Credenza": (hifi_credenza, "Furniture", 3, "waiting room",
        "Low walnut hi-fi/record credenza, Danish-modern American, 1960: 1.60 x 0.46 x 0.62 m. 25 mm top with eased arris and "
        "underside bevel (flat top surface at y = 0.620, usable x -0.796..0.796, z -0.226..0.226) for a turntable and receiver side "
        "by side; case on a recessed walnut apron with four splayed, turned, tapered legs in brass ferrules. Left bay: woven-cane "
        "door in a walnut frame on brass knife hinges, brass knob, shelf behind. Centre bay: two bypass sliding doors with recessed "
        "brass finger cups, shelf behind. Right bay: open record compartment with three radiused walnut dividers holding 64 LP "
        "jackets (invented labels). Tempered hardboard back with two cord notches. Nodes: Door_Cane (pivot on the knife-hinge pin "
        "axis, 4.5 mm in from the front hinge-side corner; rotate about Y, negative opens, up to -100 deg), Door_SlideFront (translate +X up to 0.33), Door_SlideBack "
        "(translate -X up to 0.33), Records (hide to empty the bay). Origin bottom centre, front +Z."),
    "SmokingStand": (smoking_stand, "Furniture", 3, "waiting room",
        "1950s-60s floor smoking stand, 0.26 dia x 0.62 m: weighted cast base in black baked enamel with a chrome trim band, chrome "
        "column with collars and a pair of rings at mid height, chrome ash receptacle under a dished bowl with a rolled rim and three "
        "cigarette rests, push-button spinner tray with sweep ribs and a black Bakelite knurled knob. Nodes: Spinner (pivot at the tray "
        "centre; rotate about Y), Butts (two filter butts and one plain, crushed, with ash; child of Spinner; hide for a clean tray). "
        "Origin bottom centre."),
    "CoatTree": (coat_tree, "Furniture", 3, "waiting room",
        "Bentwood coat tree, 1.80 m, dark-stained beech: turned tapering pole with collar, ball finial and drop end, three S-bent legs "
        "screwed to the pole (feet on a 0.72 m circle), umbrella ring screwed inside the legs at 0.30 m, black enamelled drip pan on the "
        "floor, three large scroll hooks (hats, 1.56-1.75 m) over three smaller ones (coats, 1.36-1.50 m), turned button ends, brass "
        "dome screws. Node Fedora: acorn-brown fur-felt fedora (teardrop crease, front pinches, snap brim, grosgrain band with bow, "
        "leather sweatband) hung on the front upper hook; hide to remove. Origin bottom centre, front +Z."),
    "WallClock_Starburst": (wall_clock, "Decor", 3, "waiting room wall",
        "1960 starburst wall clock, 0.60 m dia x 0.066 m: walnut dial disc with eased edge, inlaid brass ring and brass index bars, "
        "two brass hub plates carrying 48 brass rays in two planes (12 long, 12 medium, 24 short) with turned collars and ball tips, "
        "black movement can behind. Nodes HourHand, MinuteHand, SecondHand: pivot at the dial centre (0, 0, 0.0566), rotate "
        "about Z, negative = clockwise seen from the front; shipped at 10:09:36. Wall item: origin at the centre of the back plane "
        "(back on the wall at z = 0), face +Z; hang the origin at the chosen height."),
}

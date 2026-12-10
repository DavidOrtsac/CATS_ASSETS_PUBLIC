"""Tabletop props (owner: tabletop worker).
Books (real hardcover construction + typeset book atlas), magazine, record sleeve, candle with a
toggleable flame node, mugs, bowl, bud vase with a dried branch, picture frames (mitred moulding,
rabbet, bevelled mat, glass, backs), gallery wall, walnut tray, cork/walnut coasters.

Textures (all generated here, invented titles/brands only):
  T_TT_Books_BC.jpg  2048x2048  book atlas: 16 typeset spines, 12 covers, 16 backs, page edges, endpaper, headband.
                                2048 is deliberate: spine type must read with the camera 25 cm away.
  T_TT_Print_BC.jpg  2048x1024  record sleeve front/back/spine + magazine covers and page edges.
  T_TT_Glaze_BC.jpg / _N.jpg   512 tintable glaze; V encodes glaze thickness (0 thin/breaking .. 1 pooled).
  T_TT_Cork_BC.jpg / _N.jpg    512 tileable cork.
  T_TT_CandleFX_BC.png         128x128 candle atlas: flame core / glow (alpha), wick char, ember (also emissive).
  T_TT_FrameBack_BC.jpg         64x64 swatches: mat board, hardboard, steel, brass (frame internals in one material).
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, outline_super, outline_circle, hull_box, hull_prism, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put, chaikin, sphere, vquad, art_uv, ATLAS_T
from materials import lin, tint

FONT_DIRS = ["/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/crosextra",
             "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/freefont"]

def F(name, size):
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p): return ImageFont.truetype(p, int(size))
    return ImageFont.load_default()

# =================================================================== texture helpers
def _tx():
    import textures as tx
    return tx

def rgb(c): return tuple(int(v) for v in c)

def text_w(d, s, f, track=0):
    if not s: return 0
    return d.textlength(s, font=f) + track * (len(s) - 1)

def draw_text(d, xy, s, f, fill, track=0, anchor="l"):
    """Tracked text. anchor l/c/r on x; y = top of the em box."""
    x, y = xy; w = text_w(d, s, f, track)
    if anchor == "c": x -= w / 2
    elif anchor == "r": x -= w
    if not track:
        d.text((x, y), s, font=f, fill=fill); return w
    for ch in s:
        d.text((x, y), ch, font=f, fill=fill); x += d.textlength(ch, font=f) + track
    return w

def fit_font(d, s, name, size, maxw, track=0):
    f = F(name, size)
    while text_w(d, s, f, track) > maxw and size > 6:
        size *= 0.94; f = F(name, size)
    return f

# =================================================================== book designs
# kind: 'cloth' (stamped binding) or 'jacket' (printed dust jacket)
P_ = dict(crm=(238, 228, 206), paper=(244, 238, 224), rust=(176, 78, 42), och=(214, 156, 52), teal=(40, 96, 102), ink=(34, 32, 30),
          sage=(132, 150, 112), navy=(30, 44, 72), sand=(212, 190, 150), red=(196, 52, 40), gold=(206, 168, 92), plum=(70, 38, 56),
          olive=(96, 100, 58), green=(44, 72, 52), maroon=(108, 34, 38), slate=(84, 102, 118), mustard=(204, 152, 44), black=(26, 25, 24), orange=(222, 112, 46))
BOOKS = [
    # featured titles (user-specified), slots 0-5 all have full covers
    dict(title="Nineteen Eighty-Paw", author="Purrcival Thorne", pub="Tabby", kind="jacket", bg="crm", fg="ink", acc="red", font="InterDisplay-Black.otf", afont="Inter-Medium.otf"),
    dict(title="Of Mice and More Mice", author="Tom Whiskerton", pub="Mews", kind="jacket", bg="sage", fg="ink", acc="crm", font="Caladea-Bold.ttf", afont="Caladea-Italic.ttf", lines=("Of Mice and", "More Mice"), min_t=.032),
    dict(title="How To Arm Your Cat", author="Clawdia Mittens", pub="Tabby", kind="jacket", bg="och", fg="ink", acc="rust", font="Inter-Bold.otf", afont="Inter-Regular.otf"),
    dict(title="Lord of the Mice", author="Felix Ashcombe", pub="Mews", kind="jacket", bg="navy", fg="crm", acc="och", font="Caladea-Bold.ttf", afont="Caladea-Italic.ttf"),
    dict(title="Frankenstein's Cat", author="Agatha Mewling", pub="Halcyon", kind="jacket", bg="green", fg="crm", acc="och", font="InterDisplay-ExtraBold.otf", afont="Inter-Medium.otf"),
    dict(title="How to Win Friends And Clout", author="Dr. Kit Pounceby", pub="Northgate", kind="jacket", bg="orange", fg="ink", acc="crm", font="InterDisplay-Bold.otf", afont="Inter-Medium.otf", lines=("How to Win Friends", "And Clout"), min_t=.032),
    dict(title="Small Hours", author="Thomas Avery", pub="Larkspur", kind="cloth", bg="teal", fg="gold", acc="ink", font="Caladea-Bold.ttf", afont="Caladea-Regular.ttf"),
    dict(title="Seven Studies in Colour", author="Hal Becker", pub="Meridian", kind="jacket", bg="mustard", fg="ink", acc="crm", font="InterDisplay-ExtraBold.otf", afont="Inter-Medium.otf"),
    dict(title="Weather of the Heart", author="Anna Lisle", pub="Kestrel", kind="cloth", bg="mustard", fg="ink", acc="black", font="LiberationSerif-Bold.ttf", afont="LiberationSerif-Italic.ttf", label=True),
    dict(title="Harbour Songs", author="Ed Mercer", pub="Northgate", kind="jacket", bg="teal", fg="crm", acc="sand", font="InterDisplay-Bold.otf", afont="Inter-Regular.otf"),
    dict(title="The Architecture of Ease", author="V. A. Okafor", pub="Meridian", kind="jacket", bg="crm", fg="olive", acc="rust", font="DejaVuSerif-Bold.ttf", afont="DejaVuSerif.ttf"),
    dict(title="On Slow Travel", author="Margaret Quill", pub="Halcyon", kind="cloth", bg="slate", fg="gold", acc="ink", font="FreeSerifBold.ttf", afont="FreeSerifItalic.ttf"),
    dict(title="The Long Table", author="Sam Ortega", pub="Larkspur", kind="cloth", bg="olive", fg="gold", acc="ink", font="LiberationSerif-Bold.ttf", afont="LiberationSerif-Italic.ttf", label=True),
    dict(title="Midnight Atlas", author="Lena Brandt", pub="Northgate", kind="jacket", bg="plum", fg="crm", acc="och", font="InterDisplay-SemiBold.otf", afont="Inter-Light.otf"),
    dict(title="Notes from the Coast", author="Ivor Pryce", pub="Kestrel", kind="cloth", bg="maroon", fg="gold", acc="ink", font="Caladea-Bold.ttf", afont="Caladea-Italic.ttf"),
    dict(title="Ceramics: A Primer", author="Hanna Lund", pub="Meridian", kind="jacket", bg="paper", fg="ink", acc="och", font="Inter-SemiBold.otf", afont="Inter-Regular.otf"),
]
NB = len(BOOKS)
BA = 2048                     # book atlas size
SP_W, SP_H = 96, 1024         # spine tile (x = i*96, y 0..1023)
CV_W, CV_H = 341, 512         # cover tiles: 6 per row, rows at y 1024 / 1536 (designs 0..11)
BK_W, BK_H = 128, 192         # back tiles: 4x4 at x 1536, y 0
PG = (1536, 768, 512, 192)    # page edges
EP = (1536, 960, 256, 64)     # endpaper
HB = (1792, 960, 256, 64)     # headband stripes

def spine_rect(i): return (i * SP_W, 0, SP_W, SP_H)
def cover_rect(i):
    if i >= 12: return back_rect(i)
    return ((i % 6) * CV_W, 1024 + (i // 6) * CV_H, CV_W - 1, CV_H)
def back_rect(i): return (1536 + (i % 4) * BK_W, (i // 4) * BK_H, BK_W, BK_H)

def pub_mark(d, cx, cy, s, pub, col, bg):
    """Invented publisher devices, s = size in px."""
    c = rgb(col); b = rgb(bg)
    if pub == "Larkspur":     # lark in a circle
        d.ellipse([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], outline=c, width=max(1, int(s / 14)))
        d.polygon([(cx - s * .28, cy + s * .05), (cx + s * .05, cy - s * .2), (cx + s * .3, cy - s * .12), (cx + s * .02, cy + s * .02), (cx + s * .12, cy + s * .25)], fill=c)
    elif pub == "Halcyon":    # H in a rounded square
        d.rounded_rectangle([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], s * .18, fill=c)
        f = F("InterDisplay-Black.otf", s * .7); draw_text(d, (cx, cy - s * .45), "H", f, b, anchor="c")
    elif pub == "Meridian":   # half sun over a line
        d.pieslice([cx - s * .4, cy - s * .35, cx + s * .4, cy + s * .45], 180, 360, fill=c)
        d.rectangle([cx - s * .5, cy + s * .14, cx + s * .5, cy + s * .2], fill=c)
    elif pub == "Kestrel":    # K & L monogram
        f = F("Caladea-Bold.ttf", s * .62); draw_text(d, (cx, cy - s * .42), "K&L", f, c, anchor="c")
    elif pub == "Tabby":      # cat head
        d.ellipse([cx - s * .36, cy - s * .22, cx + s * .36, cy + s * .42], fill=c)
        for sx in (-1, 1): d.polygon([(cx + sx * s * .34, cy + s * .02), (cx + sx * s * .36, cy - s * .48), (cx + sx * s * .08, cy - s * .2)], fill=c)
        for sx in (-1, 1): d.ellipse([cx + sx * s * .15 - s * .05, cy + s * .02, cx + sx * s * .15 + s * .05, cy + s * .12], fill=b)
    elif pub == "Mews":       # paw print
        d.ellipse([cx - s * .26, cy - s * .02, cx + s * .26, cy + s * .4], fill=c)
        for k, (ox, oy) in enumerate(((-.36, -.12), (-.13, -.34), (.13, -.34), (.36, -.12))):
            d.ellipse([cx + ox * s - s * .11, cy + oy * s - s * .13, cx + ox * s + s * .11, cy + oy * s + s * .13], fill=c)
    else:                     # Northgate: gate arch
        d.rectangle([cx - s * .4, cy - s * .1, cx - s * .25, cy + s * .45], fill=c); d.rectangle([cx + s * .25, cy - s * .1, cx + s * .4, cy + s * .45], fill=c)
        d.pieslice([cx - s * .4, cy - s * .5, cx + s * .4, cy + s * .3], 180, 360, fill=c)
        d.pieslice([cx - s * .25, cy - s * .35, cx + s * .25, cy + s * .15], 180, 360, fill=b)
        d.rectangle([cx - s * .25, cy - s * .1, cx + s * .25, cy + s * .45], fill=b)

PUBNAME = dict(Tabby="TABBY & SONS", Mews="MEWS & CO.", Larkspur="LARKSPUR", Halcyon="HALCYON HOUSE", Meridian="MERIDIAN", Kestrel="KESTREL & LOWE", Northgate="NORTHGATE")

def draw_spine(i, k=2):
    """Spine art for design i at k x final resolution; returned upright (w=96k, h=1024k)."""
    b = BOOKS[i]; L, W = SP_H * k, SP_W * k
    bg, fg, ac = P_[b["bg"]], P_[b["fg"]], P_[b["acc"]]
    hz = Image.new("RGB", (L, W), bg); d = ImageDraw.Draw(hz)   # horizontal: x = top->bottom of book
    m = 70 * k                                                  # keep clear of head/tail turn-ins
    pub_zone = 150 * k
    if b["kind"] == "cloth":
        for x in (34 * k, L - 34 * k):
            d.rectangle([x - 2 * k, 10 * k, x + 2 * k, W - 10 * k], fill=fg); d.rectangle([x + 6 * k * (1 if x < L / 2 else -1) - 1 * k, 10 * k, x + 6 * k * (1 if x < L / 2 else -1) + 1 * k, W - 10 * k], fill=fg)
        x0, x1 = m + 20 * k, L - pub_zone
        if b.get("label"):
            d.rectangle([x0 - 10 * k, 14 * k, x1 - 40 * k, W - 14 * k], fill=ac)
            d.rectangle([x0 - 6 * k, 18 * k, x1 - 44 * k, W - 18 * k], outline=fg, width=k)
        ft = fit_font(d, b["title"].upper(), b["font"], W * .36, (x1 - x0) * .62, track=3 * k)
        tc = P_["gold"] if b.get("label") else fg
        tw = draw_text(d, (x0 + 10 * k, W * .5 - ft.size * .62), b["title"].upper(), ft, tc, track=3 * k)
        fa = fit_font(d, b["author"].split()[-1].upper(), b["afont"], W * .26, (x1 - x0) * .3)
        draw_text(d, (x1 - 60 * k, W * .5 - fa.size * .6), b["author"].split()[-1].upper(), fa, fg, anchor="r")
        d.ellipse([x0 + tw + 30 * k, W * .5 - 3 * k, x0 + tw + 36 * k, W * .5 + 3 * k], fill=tc)
    else:
        x0, x1 = m, L - pub_zone
        if i in (0, 9, 4):   # colour band at the head
            d.rectangle([0, 0, 120 * k, W], fill=ac)
            x0 = 150 * k
        if "lines" in b:     # long featured titles: two lines across the spine, never truncated
            l1, l2 = b["lines"]
            ft = fit_font(d, max(l1, l2, key=len), b["font"], W * .34, (x1 - x0) * .72)   # lines kept off the rounded shoulders
            tw = max(draw_text(d, (x0, W * .31 - ft.size * .62), l1, ft, fg), draw_text(d, (x0, W * .69 - ft.size * .62), l2, ft, fg))
        else:
            ft = fit_font(d, b["title"], b["font"], W * .46 if i < 6 else W * .42, (x1 - x0) * .7)
            tw = draw_text(d, (x0, W * .5 - ft.size * .6), b["title"], ft, fg)
        fa = fit_font(d, b["author"], b["afont"], W * .26, (x1 - x0 - tw) * .85)
        col_a = ac if i not in (2, 15, 5) else fg
        draw_text(d, (x1 - 30 * k, W * .5 - fa.size * .62), b["author"], fa, col_a, anchor="r")
        if i == 5: d.rectangle([x1 - 10 * k, 0, x1 + 4 * k, W], fill=ac)
    up = hz.transpose(Image.ROTATE_270)            # text reads top -> bottom, letter tops toward +X (front)
    d2 = ImageDraw.Draw(up)
    pm_y = L - pub_zone / 2 - 10 * k
    pub_mark(d2, W / 2, pm_y - 14 * k, 34 * k, b["pub"], fg if b["kind"] == "cloth" else (ac if i not in (2, 15, 5) else fg), bg)
    fp = fit_font(d2, PUBNAME[b["pub"]], "Inter-SemiBold.otf", 11 * k, W * .84, track=k)
    draw_text(d2, (W / 2, pm_y + 14 * k), PUBNAME[b["pub"]], fp, fg, track=k, anchor="c")
    return up

def _wrap(d, s, f, maxw):
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if text_w(d, t, f) <= maxw or not cur: cur = t
        else: lines.append(cur); cur = w
    lines.append(cur); return lines

def mouse(d, cx, cy, s, col, face=1):
    """Side-view mouse silhouette, s = body length in px, face = +1 right / -1 left."""
    c = col if isinstance(col, tuple) else rgb(col)
    d.ellipse([cx - s * .4, cy - s * .22, cx + s * .3, cy + s * .2], fill=c)
    d.polygon([(cx + face * s * .2, cy - s * .16), (cx + face * s * .55, cy + s * .08), (cx + face * s * .2, cy + s * .16)], fill=c)
    d.ellipse([cx + face * s * .18 - s * .1, cy - s * .3, cx + face * s * .18 + s * .1, cy - s * .1], fill=c)
    tail = [(cx - face * s * (.38 + .5 * t), cy + s * (.1 - .18 * math.sin(t * math.pi))) for t in np.linspace(0, 1, 8)]
    d.line(tail, fill=c, width=max(1, int(s * .04)))

def cat(d, cx, cy, s, col):
    """Seated cat silhouette, s = height in px, (cx, cy) = centre of the body."""
    d.ellipse([cx - s * .28, cy - s * .2, cx + s * .28, cy + s * .42], fill=col)
    d.ellipse([cx - s * .18, cy - s * .48, cx + s * .18, cy - s * .14], fill=col)
    for sx in (-1, 1): d.polygon([(cx + sx * s * .17, cy - s * .36), (cx + sx * s * .17, cy - s * .58), (cx + sx * s * .05, cy - s * .46)], fill=col)
    d.arc([cx + s * .1, cy + s * .05, cx + s * .55, cy + s * .45], 270, 90, fill=col, width=max(2, int(s * .06)))

def draw_cover(i, k=2):
    b = BOOKS[i]; W, H = (CV_W - 1) * k, CV_H * k
    bg, fg, ac = P_[b["bg"]], P_[b["fg"]], P_[b["acc"]]
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im); mx = 30 * k
    def title_block(y, size, col, maxw=W - 2 * mx, center=False, upper=False):
        t = b["title"].upper() if upper else b["title"]
        f = F(b["font"], size * k)
        lines = _wrap(d, t, f, maxw)
        while len(lines) > 3: size *= .9; f = F(b["font"], size * k); lines = _wrap(d, t, f, maxw)
        for ln in lines:
            draw_text(d, (W / 2 if center else mx, y), ln, f, col, anchor="c" if center else "l"); y += f.size * 1.08
        return y
    def author(y, size, col, center=False):
        f = F(b["afont"], size * k); draw_text(d, (W / 2 if center else mx, y), b["author"], f, col, anchor="c" if center else "l", track=k)
    ink, crm = rgb(P_["ink"]), rgb(P_["crm"])
    if i == 0:   # Nineteen Eighty-Paw: red masthead block, one huge watching cat eye
        d.rectangle([0, 0, W, H * .34], fill=rgb(ac))
        f = F(b["font"], 46 * k); y = 34 * k
        for ln in ("NINETEEN", "EIGHTY-PAW"): draw_text(d, (mx, y), ln, fit_font(d, ln, b["font"], 46 * k, W - 2 * mx), crm); y += 50 * k
        draw_text(d, (mx, H * .34 - 30 * k), "A NOVEL", F("Inter-SemiBold.otf", 12 * k), crm, track=3 * k)
        cx, cy, rx, ry = W / 2, H * .62, W * .38, H * .13
        d.ellipse([cx - rx - 12 * k, cy - rx - 12 * k, cx + rx + 12 * k, cy + rx + 12 * k], fill=ink)
        d.chord([cx - rx, cy - ry * 2.2, cx + rx, cy + ry * 2.2], 0, 360, fill=rgb(P_["och"]))
        d.ellipse([cx - 14 * k, cy - ry * 1.9, cx + 14 * k, cy + ry * 1.9], fill=ink)
        d.ellipse([cx + 26 * k, cy - 40 * k, cx + 40 * k, cy - 26 * k], fill=crm)
        for j in range(12):   # surveillance grid lines behind
            y = H * (.4 + j * .046)
            if abs(y - cy) > rx + 16 * k: d.line([(mx, y), (W - mx, y)], fill=rgb(np.array(P_["ink"]) * .9 + np.array(bg) * .1), width=k)
        author(H * .91, 17, ink, center=True)
    elif i == 1:  # Of Mice and More Mice: mice multiplying row by row
        f = F(b["font"], 38 * k); y = 38 * k
        for ln in ("Of Mice and", "More Mice"): draw_text(d, (mx, y), ln, f, ink); y += 42 * k
        author(y + 6 * k, 16, ink)
        y = H * .4; sz = 120 * k
        for row in range(4):
            n = 2 ** row; step = (W - 2 * mx) / n
            for j in range(n):
                mouse(d, mx + step * (j + .5), y + sz * .5, min(sz, step * .9), crm if (row + j) % 2 == 0 else ink, -1 if row % 2 else 1)
            y += sz * .62; sz *= .62
    elif i == 2:  # How To Arm Your Cat: practical-manual cover with a labelled diagram
        d.rectangle([mx * .6, mx * .6, W - mx * .6, H - mx * .6], outline=ink, width=2 * k)
        draw_text(d, (W / 2, 40 * k), "A PRACTICAL MANUAL", F("Inter-SemiBold.otf", 12 * k), ink, track=3 * k, anchor="c")
        f = F(b["font"], 34 * k); y = 64 * k
        for ln in ("How To Arm", "Your Cat"): draw_text(d, (W / 2, y), ln, f, ink, anchor="c"); y += 38 * k
        cat(d, W * .46, H * .66, 150 * k, ink)
        d.ellipse([W * .62, H * .7, W * .62 + 36 * k, H * .7 + 44 * k], fill=rgb(ac), outline=ink, width=2 * k)   # tiny shield
        fl = F("Inter-Medium.otf", 11 * k)
        for (tx_, ty_, px_, py_, lab) in ((.74, .45, .5, .5, "FIG. 1  EARS, ALERT"), (.74, .58, .62, .72, "FIG. 2  SHIELD"), (.08, .86, .3, .82, "FIG. 3  TAIL")):
            d.line([(W * px_, H * py_), (W * tx_ - (0 if tx_ > .5 else -4 * k), H * ty_ + 6 * k)], fill=ink, width=k)
            draw_text(d, (W * tx_, H * ty_), lab, fl, ink, anchor="l" if tx_ < .5 else "c")
        author(H * .91, 15, ink, center=True)
    elif i == 3:  # Lord of the Mice: gold ring, crowned mouse
        f = F(b["font"], 36 * k); y = 40 * k
        for ln in ("Lord", "of the Mice"): draw_text(d, (W / 2, y), ln, f, crm, anchor="c"); y += 42 * k
        cx, cy, r = W / 2, H * .6, W * .33
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=rgb(ac), width=10 * k)
        d.ellipse([cx - r + 16 * k, cy - r + 16 * k, cx + r - 16 * k, cy + r - 16 * k], outline=rgb(np.array(ac) * .7 + np.array(bg) * .3), width=k)
        mouse(d, cx, cy + 20 * k, 120 * k, crm, 1)
        cr = [(cx - 30 * k, cy - 34 * k), (cx - 30 * k, cy - 64 * k), (cx - 15 * k, cy - 48 * k), (cx, cy - 72 * k), (cx + 15 * k, cy - 48 * k), (cx + 30 * k, cy - 64 * k), (cx + 30 * k, cy - 34 * k)]
        d.polygon(cr, fill=rgb(ac))
        author(H * .9, 17, rgb(ac), center=True)
    elif i == 4:  # Frankenstein's Cat: stitched cat head, neck bolts, lightning
        f = F(b["font"], 38 * k); y = 36 * k
        for ln in ("FRANKENSTEIN'S", "CAT"): draw_text(d, (mx, y), ln, fit_font(d, ln, b["font"], 40 * k, W - 2 * mx), crm); y += 44 * k
        cx, cy, r = W * .5, H * .64, W * .27
        gray = rgb(P_["sage"])
        for sx in (-1, 1): d.polygon([(cx + sx * r * .95, cy - r * .2), (cx + sx * r * .9, cy - r * 1.35), (cx + sx * r * .25, cy - r * .85)], fill=gray)
        d.ellipse([cx - r, cy - r, cx + r, cy + r * .85], fill=gray)
        for sx in (-1, 1): d.rectangle([cx + sx * r - 12 * k, cy + r * .2, cx + sx * r + 12 * k, cy + r * .2 + 16 * k], fill=ink)
        d.line([(cx - r * .7, cy - r * .45), (cx + r * .3, cy - r * .6)], fill=ink, width=2 * k)
        for j in range(6):
            x = cx - r * .62 + j * r * .17; y0 = cy - r * .47 - j * r * .025
            d.line([(x, y0 - 8 * k), (x, y0 + 8 * k)], fill=ink, width=2 * k)
        for sx in (-1, 1): d.ellipse([cx + sx * r * .4 - 14 * k, cy - 4 * k, cx + sx * r * .4 + 14 * k, cy + 22 * k], fill=rgb(ac))
        d.polygon([(cx - 6 * k, cy + 34 * k), (cx + 6 * k, cy + 34 * k), (cx, cy + 42 * k)], fill=ink)
        zz = [(W * .86, H * .36), (W * .76, H * .48), (W * .84, H * .49), (W * .72, H * .62), (W * .8, H * .5), (W * .72, H * .49)]
        d.polygon(zz, fill=rgb(ac))
        author(H * .9, 16, crm)
    elif i == 5:  # How to Win Friends And Clout: self-help typographic panel + beaming cat
        d.rectangle([mx * .6, H * .08, W - mx * .6, H * .62], fill=crm)
        f = F(b["font"], 34 * k); y = H * .1
        for ln in ("How to Win", "Friends"): draw_text(d, (mx, y), ln, f, ink); y += 38 * k
        f2 = F("InterDisplay-Black.otf", 58 * k); draw_text(d, (mx, y + 4 * k), "And Clout", fit_font(d, "And Clout", "InterDisplay-Black.otf", 58 * k, W - 2.2 * mx), rgb(P_["rust"]))
        draw_text(d, (mx, H * .52), "The Feline Guide to Getting Ahead", F("Caladea-Italic.ttf", 14 * k), ink)
        cx, cy, r = W * .5, H * .79, W * .16
        for sx in (-1, 1): d.polygon([(cx + sx * r * .95, cy - r * .1), (cx + sx * r * .85, cy - r * 1.3), (cx + sx * r * .2, cy - r * .85)], fill=ink)
        d.ellipse([cx - r, cy - r, cx + r, cy + r * .9], fill=ink)
        for sx in (-1, 1): d.arc([cx + sx * r * .38 - 12 * k, cy - 14 * k, cx + sx * r * .38 + 12 * k, cy + 8 * k], 200, 340, fill=crm, width=3 * k)
        d.arc([cx - 22 * k, cy + 4 * k, cx + 22 * k, cy + 34 * k], 20, 160, fill=crm, width=3 * k)
        author(H * .93, 15, ink, center=True)
    elif i == 6:  # teal cloth, small gold title block + rule
        f = F(b["font"], 34 * k); draw_text(d, (W / 2, H * .3), b["title"].upper(), f, fg, anchor="c", track=4 * k)
        d.rectangle([W * .35, H * .3 + 50 * k, W * .65, H * .3 + 52 * k], fill=rgb(fg))
        f2 = F(b["afont"], 16 * k); draw_text(d, (W / 2, H * .3 + 64 * k), b["author"], f2, fg, anchor="c", track=k)
        pub_mark(d, W / 2, H * .82, 36 * k, b["pub"], fg, bg)
    elif i == 7:  # big numeral + colour swatches
        f = F("InterDisplay-Black.otf", 300 * k); draw_text(d, (W * .5, H * .16), "7", f, rgb(P_["crm"]), anchor="c")
        for j, c in enumerate(["rust", "teal", "ink", "crm", "sage", "navy", "orange"]):
            d.rectangle([mx + j * (W - 2 * mx) / 7, H * .8, mx + (j + 1) * (W - 2 * mx) / 7 - 3 * k, H * .86], fill=P_[c])
        f = F(b["font"], 26 * k); draw_text(d, (mx, 36 * k), b["title"].upper(), fit_font(d, b["title"].upper(), b["font"], 26 * k, W - 2 * mx), fg)
        author(H * .89, 15, fg)
    elif i == 8:  # mustard cloth, black label
        d.rectangle([W * .18, H * .2, W * .82, H * .42], fill=rgb(ac)); d.rectangle([W * .2, H * .2 + 4 * k, W * .8, H * .42 - 4 * k], outline=rgb(P_["gold"]), width=k)
        f = fit_font(d, b["title"].upper(), b["font"], 22 * k, W * .56)
        lines = _wrap(d, b["title"].upper(), f, W * .5); y = H * .31 - len(lines) * f.size * .55
        for ln in lines: draw_text(d, (W / 2, y), ln, f, rgb(P_["gold"]), anchor="c"); y += f.size * 1.1
    elif i == 9:  # waves
        for j in range(9):
            y0 = H * (.48 + j * .055)
            pts = [(x, y0 + 7 * k * math.sin(x / W * 2 * math.pi * 2 + j * .8)) for x in np.linspace(0, W, 60)]
            d.line(pts, fill=rgb(P_["sand"] if j % 2 else P_["crm"]), width=3 * k)
        title_block(46 * k, 42, fg); author(H * .36, 17, ac)
    elif i == 10:  # leaf + arches
        for j in range(3):
            x = W * (.22 + j * .28); d.pieslice([x - W * .12, H * .55, x + W * .12, H * .55 + W * .24], 180, 360, fill=P_[["rust", "och", "olive"][j]])
            d.rectangle([x - W * .12, H * .55 + W * .12, x + W * .12, H * .88], fill=P_[["rust", "och", "olive"][j]])
        title_block(44 * k, 30, fg); author(H * .4, 15, ac)
    elif i == 11:  # slate cloth, blind stamp border
        d.rectangle([mx * .7, mx * .7, W - mx * .7, H - mx * .7], outline=rgb(np.array(bg) * .8), width=3 * k)
        pub_mark(d, W / 2, H * .5, 70 * k, b["pub"], np.array(bg) * .78, bg)
    out = np.asarray(im).astype(float)
    return out

def draw_back(i, k=1):
    b = BOOKS[i]; W, H = BK_W * k, BK_H * k; bg, fg = P_[b["bg"]], P_[b["fg"]]
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    if b["kind"] == "jacket":   # blurb + review quotes in small type
        f = F("Inter-Regular.otf", 6 * k); y = 18 * k; rng = np.random.default_rng(i)
        f2 = F(b["afont"], 9 * k); draw_text(d, (W / 2, y), b["author"], f2, fg, anchor="c"); y += 18 * k
        words = "a quiet and luminous book about rooms light and the people who keep them warm through the long seasons of the year".split()
        for ln in range(14):
            s = " ".join(rng.choice(words, 9)); s = s[:30]
            draw_text(d, (12 * k, y), s, f, fg); y += 8 * k
            if ln == 6: y += 6 * k
        pub_mark(d, W / 2, H - 20 * k, 14 * k, b["pub"], fg, bg)
    return np.asarray(im).astype(float)

def tex_books(out):
    tx = _tx(); n = BA
    img = np.zeros((n, n, 3))
    for i in range(NB):
        x, y, w, h = spine_rect(i); sp = draw_spine(i).resize((w, h), Image.LANCZOS); img[y:y + h, x:x + w] = np.asarray(sp)
        x, y, w, h = back_rect(i); img[y:y + h, x:x + w] = draw_back(i)
        if i < 12:
            x, y, w, h = cover_rect(i); cv = Image.fromarray(draw_cover(i).astype(np.uint8)).resize((w, h), Image.LANCZOS)
            img[y:y + h, x:x + w] = np.asarray(cv)
    img /= 255.0
    # cloth weave on cloth bindings, fine paper tooth on jackets, sun-fade toward the head of spines, edge rub
    weave = 0.5 * tx.noise(n, n, 0.0, seed=401, band=(n / 3, n / 10)) + 0.5 * tx.noise(n, n, 1.0, seed=402)
    paper = tx.noise(n, n, 0.8, seed=403); blot = tx.noise(n, n, 2.6, seed=404)
    for i in range(NB):
        for (x, y, w, h), part in ((spine_rect(i), "s"), (cover_rect(i), "c"), (back_rect(i), "b")):
            if part == "c" and i >= 12: continue
            sl = (slice(y, y + h), slice(x, x + w))
            amp = 0.07 if BOOKS[i]["kind"] == "cloth" else 0.025
            img[sl] *= (1 + amp * (weave[sl] if BOOKS[i]["kind"] == "cloth" else paper[sl]) + 0.03 * blot[sl])[..., None]
            yy, xx = np.mgrid[0:h, 0:w]
            if part == "s":
                fade = np.exp(-yy / (0.08 * h)) * 0.10 + 0.04          # head of the spine faded by light
                edge = np.exp(-np.minimum(xx, w - 1 - xx) / 3.0) * 0.10
                img[sl] = img[sl] * (1 - edge[..., None] * 0.6) + (fade + edge * 0.5)[..., None] * np.array([0.75, 0.72, 0.66]) * 0.5
            else:
                dist = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]).astype(float)
                rub = np.exp(-dist / 2.5) * (0.5 + 0.5 * np.clip(blot[sl] + .5, 0, 1)) * 0.18
                img[sl] = img[sl] * (1 - rub[..., None]) + rub[..., None] * np.array([0.62, 0.58, 0.52])
    # page edges: many fine page lines along x (U), slight waviness, darker toward the outside (dust, handling)
    x, y, w, h = PG; v = np.arange(h)[:, None]; u = np.arange(w)[None, :]
    rr = np.random.default_rng(405)
    row = rr.standard_normal(h); row = np.convolve(row, [0.25, 0.5, 0.25], "same")      # one value per page row
    drift = tx.noise(h, w, 1.0, sx=1.0, sy=1.0 / 40, seed=406)                           # pages vary slowly along U
    gaps = (rr.uniform(0, 1, h) < 0.08).astype(float)                                     # occasional darker gap between signatures
    lines = row[:, None] * 0.7 + 0.5 * drift - 1.6 * gaps[:, None] * np.clip(0.6 + 0.4 * drift, 0, 1)
    tone = 0.885 + 0.035 * lines + 0.015 * tx.noise(h, w, 2.5, seed=407)
    shade = 1 - 0.12 * np.exp(-np.minimum(v, h - 1 - v) / 6.0)
    pg = tone * shade
    img[y:y + h, x:x + w] = np.dstack([pg * 0.99, pg * 0.95, pg * 0.86])
    # endpaper: warm marbled cream
    x, y, w, h = EP; m = tx.noise(h, w, 2.2, seed=408)
    img[y:y + h, x:x + w] = (np.array(P_["crm"]) / 255) * (0.97 + 0.03 * m[..., None])
    # headband: woven two-colour stripes (red / cream), stripes run along U
    x, y, w, h = HB; uu = np.arange(w)[None, :]
    stripe = (np.sin(uu / 2.2) > 0).astype(float) * np.ones((h, 1))
    img[y:y + h, x:x + w] = np.where(stripe[..., None] > 0, np.array([0.70, 0.16, 0.14]), np.array([0.92, 0.88, 0.78]))
    return [tx.save(out, "T_TT_Books_BC.jpg", img, q=86)]

# =================================================================== print atlas (record sleeve + magazine)
PA_W, PA_H = 2048, 1024
RF = (0, 0, 768, 768)           # record front
RB = (768, 512, 512, 512)       # record back
MF = (1280, 0, 512, 672)        # magazine front
MB = (829, 0, 390, 512)         # magazine back
RS = (0, 768, 768, 32)          # record spine
RI = (0, 800, 768, 32)          # sleeve interior / opening edge (dark card)
MP = (1280, 672, 768, 352)      # magazine page edges (fore edge)
MC = (0, 864, 768, 64)          # bare grey card (sleeve edges)

def draw_record_front(k=2):
    s = RF[2] * k; im = Image.new("RGB", (s, s), (232, 222, 200)); d = ImageDraw.Draw(im); P = P_
    d.rectangle([0, 0, s, s * .62], fill=rgb(P["navy"]))
    for j, c in enumerate(["och", "rust", "teal", "crm"]):
        r = s * (.28 - j * .06); cx, cy = s * (.32 + j * .1), s * .36
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb(P[c]))
    for j in range(5):
        x = s * (.62 + j * .07); d.rectangle([x, s * .08, x + s * .035, s * .55], fill=rgb(P["crm"] if j % 2 else P["och"]))
    f = F("InterDisplay-Black.otf", 70 * k); draw_text(d, (s * .06, s * .66), "THE ELLERY QUARTET", fit_font(d, "THE ELLERY QUARTET", "InterDisplay-Black.otf", 70 * k, s * .88), rgb(P["ink"]))
    f2 = F("Caladea-Italic.ttf", 44 * k); draw_text(d, (s * .06, s * .77), "Blue Hours at Marlow's", f2, rgb(P["rust"]))
    f3 = F("Inter-SemiBold.otf", 18 * k)
    draw_text(d, (s * .06, s * .9), "HALCYON RECORDS", f3, rgb(P["ink"]), track=3 * k)
    d.rounded_rectangle([s * .74, s * .885, s * .94, s * .94], 6 * k, fill=rgb(P["ink"]))
    draw_text(d, (s * .84, s * .893), "STEREO", F("Inter-Bold.otf", 18 * k), rgb(P["crm"]), track=2 * k, anchor="c")
    return im

def draw_record_back(k=2):
    s = RB[2] * k; im = Image.new("RGB", (s, s), (236, 228, 210)); d = ImageDraw.Draw(im)
    f = F("InterDisplay-Black.otf", 30 * k); draw_text(d, (s * .07, s * .06), "THE ELLERY QUARTET", f, rgb(P_["navy"]))
    f2 = F("Inter-Medium.otf", 13 * k); fi = F("Caladea-Italic.ttf", 15 * k)
    tracks = ["Marlow's at Midnight", "Coastline", "Blue Hours", "The Long Table", "Ninth Street Waltz", "Lantern", "Small Hours", "Harbour Lights"]
    for j, t in enumerate(tracks):
        x = s * (.07 if j < 4 else .52); y = s * (.17 + (j % 4) * .055)
        draw_text(d, (x, y), f"{'AB'[j // 4]}{j % 4 + 1}  {t}", f2, rgb(P_["ink"]))
    rng = np.random.default_rng(7); y = s * .42
    for col in (.07, .52):
        y = s * .42
        for ln in range(14):
            w = s * rng.uniform(.3, .4); d.rectangle([s * col, y, s * col + w, y + 5 * k], fill=(160, 152, 140)); y += 13 * k
    draw_text(d, (s * .07, s * .9), "HALCYON RECORDS  ·  HR-1162  ·  Recorded in one evening, no overdubs.", F("Inter-Regular.otf", 11 * k), rgb(P_["ink"]))
    return im

def draw_mag_front(k=2):
    W, H = MF[2] * k, MF[3] * k; im = Image.new("RGB", (W, H), (240, 234, 220)); d = ImageDraw.Draw(im); P = P_
    # cover photo stand-in: illustrated room (window, sofa, lamp, plant)
    y0 = H * .2; d.rectangle([0, y0, W, H], fill=rgb(P["sand"]))
    d.rectangle([W * .08, y0 + H * .05, W * .5, y0 + H * .4], fill=(170, 196, 200)); d.rectangle([W * .285, y0 + H * .05, W * .3, y0 + H * .4], fill=(240, 234, 220))
    d.rectangle([0, H * .74, W, H], fill=rgb(P["och"]))
    d.rounded_rectangle([W * .12, H * .6, W * .76, H * .76], 14 * k, fill=rgb(P["teal"]))
    d.rounded_rectangle([W * .14, H * .53, W * .74, H * .64], 14 * k, fill=rgb((50, 108, 114)))
    for x in (.16, .7): d.line([(W * x, H * .76), (W * (x + (.02 if x > .5 else -.02)), H * .82)], fill=rgb(P["ink"]), width=4 * k)
    d.line([(W * .86, H * .82), (W * .86, H * .48)], fill=rgb(P["ink"]), width=3 * k)
    d.polygon([(W * .78, H * .48), (W * .94, H * .48), (W * .9, H * .4), (W * .82, H * .4)], fill=rgb(P["crm"]))
    d.ellipse([W * .52, H * .3, W * .7, H * .5], fill=rgb(P["sage"])); d.rectangle([W * .58, H * .5, W * .64, H * .6], fill=rgb(P["rust"]))
    # masthead
    f = fit_font(d, "FORM & HEARTH", "InterDisplay-Black.otf", 96 * k, W * .9)
    draw_text(d, (W / 2, H * .025), "FORM & HEARTH", f, rgb(P["rust"]), anchor="c")
    draw_text(d, (W * .05, H * .165), "THE MAGAZINE OF MODERN LIVING", F("Inter-SemiBold.otf", 12 * k), rgb(P["ink"]), track=2 * k)
    draw_text(d, (W * .95, H * .165), "OCTOBER 1962  ·  50¢", F("Inter-SemiBold.otf", 12 * k), rgb(P["ink"]), anchor="r", track=k)
    for j, (t, sz) in enumerate((("The Open-Plan House", 24), ("Teak in the Kitchen", 18), ("12 Chairs Worth Keeping", 18))):
        draw_text(d, (W * .06, H * (.235 + j * .045) + (0 if j == 0 else 6 * k)), t, F("Caladea-Bold.ttf" if j == 0 else "Inter-Bold.otf", sz * k), rgb(P["ink"]))
    return im

def draw_mag_back(k=2):
    W, H = MB[2] * k, MB[3] * k; im = Image.new("RGB", (W, H), rgb(P_["teal"])); d = ImageDraw.Draw(im)
    d.rounded_rectangle([W * .15, H * .2, W * .85, H * .55], 18 * k, fill=rgb(P_["crm"]))
    d.ellipse([W * .22, H * .27, W * .46, H * .48], fill=rgb(P_["ink"])); d.ellipse([W * .28, H * .32, W * .4, H * .43], fill=rgb(P_["och"]))
    for j in range(5): d.rectangle([W * .52, H * (.28 + j * .04), W * .78, H * (.28 + j * .04) + 3 * k], fill=rgb(P_["ink"]))
    draw_text(d, (W / 2, H * .64), "NORLAND", F("InterDisplay-Black.otf", 54 * k), rgb(P_["crm"]), anchor="c", track=4 * k)
    draw_text(d, (W / 2, H * .76), "Hear the whole room.", F("Caladea-Italic.ttf", 22 * k), rgb(P_["crm"]), anchor="c")
    return im

def tex_print(out):
    tx = _tx(); img = np.zeros((PA_H, PA_W, 3)) + 0.85
    def paste(rect, pim):
        x, y, w, h = rect; img[y:y + h, x:x + w] = np.asarray(pim.resize((w, h), Image.LANCZOS)) / 255.0
    paste(RF, draw_record_front()); paste(RB, draw_record_back()); paste(MF, draw_mag_front()); paste(MB, draw_mag_back())
    # record front: ring wear (the disc pressing through), soft corner/edge wear, slight yellowing
    x, y, w, h = RF; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2)
    nz = tx.noise(h, w, 1.2, seed=501); nz2 = tx.noise(h, w, 2.4, seed=502)
    ring = np.exp(-((r - 0.955) / 0.018) ** 2) * np.clip(0.55 + 0.6 * nz, 0, 1) + np.exp(-((r - 0.25) / 0.02) ** 2) * 0.35 * np.clip(0.4 + nz, 0, 1)
    edge = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]).astype(float)
    rub = np.exp(-edge / 3.0) * 0.6 + np.clip(nz2 - 1.4, 0, 1) * 0.15
    sl = (slice(y, y + h), slice(x, x + w))
    img[sl] = img[sl] * (1 - 0.22 * ring[..., None]) + 0.22 * ring[..., None] * np.array([0.86, 0.84, 0.8])
    img[sl] = img[sl] * (1 - rub[..., None] * 0.5) + rub[..., None] * 0.5 * np.array([0.8, 0.76, 0.68])
    img[sl] *= (1 + 0.03 * nz2)[..., None]
    # spine strip (printed title on the sleeve spine), interior, bare card
    x, y, w, h = RS; sp = Image.new("RGB", (w * 2, h * 2), rgb(P_["crm"])); d = ImageDraw.Draw(sp)
    draw_text(d, (40, 12), "THE ELLERY QUARTET  ·  BLUE HOURS AT MARLOW'S  ·  HALCYON HR-1162", F("Inter-Bold.otf", 30), rgb(P_["ink"]), track=2)
    paste(RS, sp)
    x, y, w, h = RI; img[y:y + h, x:x + w] = np.array([0.16, 0.15, 0.14]) * (1 + 0.1 * tx.noise(h, w, 1.0, seed=503))[..., None]
    x, y, w, h = MC; img[y:y + h, x:x + w] = np.array([0.72, 0.68, 0.6]) * (1 + 0.06 * tx.noise(h, w, 1.0, seed=504))[..., None]
    # magazine page edges: printed pages give a speckled, faintly coloured fore-edge
    x, y, w, h = MP
    st = tx.noise(h, w, 0.3, sx=1.0, sy=1 / 80, seed=505); band = tx.noise(h, w, 1.5, sx=1.0, sy=1 / 30, seed=506)
    base = 0.9 + 0.04 * st
    colr = np.dstack([base + 0.03 * band, base - 0.01 * np.abs(band), base - 0.05 * np.abs(band)])
    img[y:y + h, x:x + w] = colr
    # magazine covers: gloss paper, slight handling wear
    for rect in (MF, MB):
        x, y, w, h = rect; yy, xx = np.mgrid[0:h, 0:w]
        edge = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]).astype(float)
        sl = (slice(y, y + h), slice(x, x + w)); rub = np.exp(-edge / 2.0) * 0.25
        img[sl] = img[sl] * (1 - rub[..., None]) + rub[..., None] * 0.92
    return [tx.save(out, "T_TT_Print_BC.jpg", img, q=86)]

# =================================================================== small tileables
def tex_glaze(out, n=512):
    """Grayscale tint texture. U: around the pot (tileable), V: glaze thickness 0 (thin, breaking over
    edges: lighter, shows clay) -> 0.5 normal -> 1 (pooled: darker, glassier, drips)."""
    tx = _tx(); v = (np.arange(n)[:, None] + 0.5) / n
    # features are authored ~7x wider in U than in V: on the pots V spans little distance, so they read round
    nz = tx.noise(n, n, 2.4, sx=7.0, sy=1.0, seed=601); fine = tx.noise(n, n, 0.9, sx=7.0, sy=1.0, seed=602)
    broad = tx.noise(n, n, 3.0, sx=1.0, sy=1.0, seed=603)
    speck = np.clip(tx.noise(n, n, 0.0, sx=7.0, sy=1.0, seed=604) - 2.7, 0, 1)
    thick = np.clip(v + 0.06 * nz + 0.05 * broad, 0, 1)
    val = 0.95 - 0.30 * tx.ss(0.5, 1.0, thick) + 0.16 * (1 - tx.ss(0.0, 0.35, thick)) + 0.025 * fine + 0.02 * broad
    val = np.clip(val, 0, 1) * (1 - 0.45 * speck)
    col = np.dstack([val, val * 0.985, val * 0.965])
    hgt = 0.5 * nz + 0.2 * fine - 1.5 * speck
    return [tx.save(out, "T_TT_Glaze_BC.jpg", col), tx.save(out, "T_TT_Glaze_N.jpg", tx.normal_map(hgt, 0.8), q=84)]

def tex_cork(out, n=512):
    tx = _tx(); rng = np.random.default_rng(611)
    g = np.zeros((n, n)); yy, xx = np.mgrid[0:n, 0:n]
    for _ in range(2600):   # granules
        cx, cy, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(2, 7)
        x0, x1, y0, y1 = int(cx - r - 1), int(cx + r + 2), int(cy - r - 1), int(cy + r + 2)
        ys, xs = np.mgrid[y0:y1, x0:x1]; dd = np.hypot(xs - cx, ys - cy) / r
        val = np.clip(1 - dd, 0, 1) ** 0.5 * rng.uniform(-1, 1)
        g[ys % n, xs % n] += val
    g = (g - g.mean()) / (g.std() + 1e-9)
    pores = np.clip(tx.noise(n, n, 0.2, seed=612) - 2.0, 0, 1)
    t = np.clip(0.5 + 0.22 * g + 0.1 * tx.noise(n, n, 2.0, seed=613), 0, 1)
    col = tx.lerp(tx.C(120, 78, 44), tx.C(196, 150, 104), t) * (1 - 0.45 * pores)[..., None]
    return [tx.save(out, "T_TT_Cork_BC.jpg", col), tx.save(out, "T_TT_Cork_N.jpg", tx.normal_map(0.8 * g - 2.5 * pores, 1.2), q=84)]

FX_U = dict(core=24 / 128, glow=72 / 128, wick=104 / 128, ember=120 / 128)

def tex_candle_fx(out, w=128, h=128):
    """Candle atlas (one texture, two materials): columns = flame core | glow envelope (alpha) | wick char | ember.
    V = 0 top of image = flame tip."""
    tx = _tx(); v = (np.arange(h)[:, None] + 0.5) / h; t = (1 - v) * np.ones((1, w))
    stops = [(0.0, (60, 90, 230)), (0.12, (120, 110, 200)), (0.22, (255, 170, 60)), (0.45, (255, 226, 150)), (0.7, (255, 196, 90)), (1.0, (255, 120, 40))]
    col = np.zeros((h, w, 3))
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        m = (t >= a) & (t <= b); f = ((t - a) / (b - a))[m]
        col[m] = (np.array(ca) + (np.array(cb) - np.array(ca)) * f[:, None]) / 255
    alpha = (tx.ss(0.0, 0.18, t) * 0.55 + 0.45 * tx.ss(0.15, 0.3, t)) * (1 - tx.ss(0.8, 1.0, t) * 0.7)
    col[:, 48:96] *= np.array([1.0, 0.75, 0.45]); alpha[:, 48:96] *= 0.32
    col[:, 96:112] = np.array([10, 8, 7]) / 255; alpha[:, 96:112] = 1
    col[:, 112:] = np.array([255, 112, 30]) / 255; alpha[:, 112:] = 1
    return [tx.save(out, "T_TT_CandleFX_BC.png", col, alpha=alpha)]

FB_UV = dict(mat=(.25, .25), board=(.75, .25), steel=(.25, .75), brass=(.75, .75))

def tex_frame_back(out, n=64):
    """Frame-back atlas, four flat swatches sampled at their centres: mat board | hardboard | steel | brass."""
    tx = _tx(); img = np.zeros((n, n, 3)); hN = n // 2
    for (x, y), c in (((0, 0), (242, 238, 228)), ((1, 0), (110, 80, 56)), ((0, 1), (44, 44, 46)), ((1, 1), (196, 156, 84))):
        img[y * hN:(y + 1) * hN, x * hN:(x + 1) * hN] = np.array(c) / 255
    return [tx.save(out, "T_TT_FrameBack_BC.jpg", img, q=95)]

def fb(m, part):
    m.mat = "M_TT_FrameBack"; m.UV = np.tile(FB_UV[part], (len(m.P), 1)); return m

def make_textures(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    return tex_books(out_dir) + tex_print(out_dir) + tex_glaze(out_dir) + tex_cork(out_dir) + tex_candle_fx(out_dir) + tex_frame_back(out_dir)

# =================================================================== geometry helpers
def earclip(P):
    """Triangulate a simple polygon (n,2), any winding. Returns index triples."""
    P = np.asarray(P, float); n = len(P)
    area = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []
    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1; m = len(idx); best = None
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cross(a, b, c) <= 1e-14: continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2): continue
                p = P[j]
                if cross(a, b, p) >= -1e-14 and cross(b, c, p) >= -1e-14 and cross(c, a, p) >= -1e-14:
                    if np.allclose(p, a) or np.allclose(p, b) or np.allclose(p, c): continue
                    ok = False; break
            if ok:
                # prefer fat ears
                q = cross(a, b, c) / (np.dot(b - a, b - a) + np.dot(c - b, c - b) + np.dot(a - c, a - c))
                if best is None or q > best[0]: best = (q, k)
        if best is None:  # degenerate: fall back to fan
            k = 1
        else: k = best[1]
        m = len(idx); tris.append((idx[k - 1], idx[k], idx[(k + 1) % m])); idx.pop(k)
    if len(idx) == 3: tris.append(tuple(idx))
    return tris

def _yf(f, x, z):
    return f(x, z) if callable(f) else np.full(np.shape(x), float(f))

def extrude_section(pts, regs, y0, y1, mat, uvf, sharp=35.0, caps=(True, True), cap_uvf=None):
    """Extrude a closed (x,z) section along +Y from y0 to y1 (scalars or f(x,z) for mitred/slanted ends).
    regs[i] labels segment i (pts[i] -> pts[i+1]); uvf(reg, P) -> UV.  Normals are smooth inside a region
    and across region borders flatter than `sharp` degrees; harder corners are split."""
    pts = np.asarray(pts, float); n = len(pts); regs = list(regs)
    area = np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1].copy(); regs = [regs[(n - 2 - j) % n] for j in range(n)]
    tg = np.roll(pts, -1, 0) - pts; L = np.linalg.norm(tg, axis=1); keep = L > 1e-9
    tg /= np.maximum(L, 1e-12)[:, None]
    sn = np.c_[tg[:, 1], -tg[:, 0]]                       # outward (right of a CCW walk)
    cs = math.cos(D(sharp))
    P, N, UV, I = [], [], [], []
    for i in range(n):
        if not keep[i]: continue
        j = (i + 1) % n; ip = (i - 1) % n
        while not keep[ip] and ip != i: ip = (ip - 1) % n
        jn = j
        while not keep[jn] and jn != i: jn = (jn + 1) % n
        def vn(a, b):
            if np.dot(sn[a], sn[b]) >= cs:
                v = sn[a] + sn[b]; return v / (np.linalg.norm(v) + 1e-12)
            return sn[b if b == i else a]
        n0 = vn(ip, i); n1 = vn(i, jn)
        (xa, za), (xb, zb) = pts[i], pts[j]
        ya0, yb0 = _yf(y0, xa, za), _yf(y0, xb, zb); ya1, yb1 = _yf(y1, xa, za), _yf(y1, xb, zb)
        q = np.array([(xa, ya0, za), (xb, yb0, zb), (xb, yb1, zb), (xa, ya1, za)])
        nn = np.array([(n0[0], 0, n0[1]), (n1[0], 0, n1[1]), (n1[0], 0, n1[1]), (n0[0], 0, n0[1])])
        b = len(P) * 4
        P.append(q); N.append(nn); UV.append(uvf(regs[i], q)); I += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    side = Mesh(np.vstack(P), np.vstack(N), np.vstack(UV), I, mat); fix_winding(side)
    parts = [side]
    tri = earclip(pts) if any(caps) else []
    for which, (yv, on) in enumerate(((y0, caps[0]), (y1, caps[1]))):
        if not on: continue
        cp = np.c_[pts[:, 0], _yf(yv, pts[:, 0], pts[:, 1]), pts[:, 1]]
        t = cp[np.array(tri)]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0); fn /= np.linalg.norm(fn) + 1e-12
        if (fn[1] > 0) != (which == 1): fn = -fn
        cuv = cap_uvf(cp, which) if cap_uvf else uvf("cap%d" % which, cp)
        parts.append(fix_winding(Mesh(cp, np.tile(fn, (n, 1)), cuv, tri, mat)))
    return merge(parts)

def rect_uv(rect, a, b, W=BA, H=None, pad=1.5):
    """Map tile-relative (a right, b down) in [0,1] into an atlas rect (x,y,w,h in px)."""
    H = H or W; x, y, w, h = rect
    a = np.clip(a, 0, 1); b = np.clip(b, 0, 1)
    return np.c_[(x + pad + a * (w - 2 * pad)) / W, (y + pad + b * (h - 2 * pad)) / H]

def tag(ms, node, pivot):
    for m in ms: m.node, m.pivot = node, tuple(float(v) for v in pivot)
    return ms

# =================================================================== books
BOOK = {"A": (.025, .23, .15), "B": (.035, .25, .17), "C": (.02, .20, .13), "D": (.03, .28, .21)}

def book_mesh(t, h, d, dz, q=0):
    """Hardcover in book space: thickness along X (front cover +X), spine apex at z=0 facing +Z,
    fore-edge at z=-d, sitting on y=0. Boards overhang the page block 3 mm on head, tail and fore-edge,
    hinge groove, rounded spine with hollow back, concave fore-edge, headbands. q: 0 full, 1 simple, 2 box."""
    X = t / 2; zf = -d; bt = .0024 if t < .028 else .0028; ov = .003
    cv, bk, sp = cover_rect(dz), back_rect(dz), spine_rect(dz)
    if q >= 2:
        pts = [(X, zf), (X, 0), (-X, 0), (-X, zf)]; regs = ["front", "spine", "back", "fore"]; sb = 1e-6; zs = 0
    else:
        sb = .1 * t + .0012; zs = -sb; na = Lq(q, 9, 5)
        def board(sign):
            out = [(sign * X, zf)]
            if q == 0:
                gw, gd = .0032, .0007; gz = zs - .0006 - gw / 2
                out += [(sign * X, gz - gw / 2)] + [(sign * (X - gd * math.sin(math.pi * k / 4)), gz - gw / 2 + gw * k / 4) for k in range(1, 4)] + [(sign * X, gz + gw / 2)]
            return out
        fr = board(1); bkp = board(-1)[::-1]
        arc = [(X * math.sin(D(p)), zs + sb * math.cos(D(p))) for p in np.linspace(90, -90, na + 1)]
        Xi = X - bt; sbi = sb - .8 * bt
        arc_in = [(Xi * math.sin(D(p)), zs + sbi * math.cos(D(p))) for p in np.linspace(-90, 90, na + 1)]
        pts = fr + arc + bkp + [(-Xi, zf)] + arc_in + [(Xi, zf)]
        regs = ["front"] * len(fr) + ["spine"] * len(arc[:-1]) + ["back"] * len(bkp) + ["edge"] + ["inner"] * (len(arc_in) + 1) + ["edge"]
        # fix: the last front segment leads into the arc start (same point) -> drop duplicate
        pts2, regs2 = [], []
        for p, r in zip(pts, regs):
            if pts2 and np.allclose(p, pts2[-1]): regs2[-1] = r; continue
            pts2.append(p); regs2.append(r)
        pts, regs = pts2, regs2
    def uvf(reg, P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]; b = 1 - y / h
        if reg == "front": return rect_uv(cv, (zs - z) / (d + zs), b)
        if reg == "back": return rect_uv(bk, (z - zf) / (d + zs), b)
        if reg == "spine": return rect_uv(sp, np.arcsin(np.clip(x / X, -1, 1)) / math.pi + .5, b)
        if reg == "edge": return rect_uv(cv, np.full_like(x, .995), b)
        if reg == "inner": return rect_uv(EP, -z / d, b)
        if reg == "fore": return rect_uv(PG, y / h, (x + X) / t)
        return rect_uv(cv, -z / d, np.full_like(x, .004))
    def cap_uv(P, which):
        if q >= 2: return rect_uv(PG, -P[:, 2] / d, (P[:, 0] + X) / t)
        bb = .03 + .03 * (P[:, 0] + X) / t
        return rect_uv(cv, .05 + .9 * (zs - P[:, 2]) / (d + zs), bb if which else 1 - bb)
    ms = [extrude_section(pts, regs, 0, h, "M_TT_Books", uvf, sharp=40, cap_uvf=cap_uv)]
    if q >= 2: return merge(ms)
    # page block
    xp = X - bt - .0002; nf = Lq(q, 5, 1); conc = Lq(q, .0012, 0)
    zb = zs - .0018; sbp = sb - .8 * bt
    fore = [(x, zf + ov + conc * (1 - (x / xp) ** 2)) for x in np.linspace(-xp, xp, nf + 1)]
    parc = [(xp * math.sin(D(p)), zb + sbp * math.cos(D(p))) for p in np.linspace(90, -90, na + 1)]
    ppts = fore + parc
    pregs = ["fore"] * nf + ["pside"] + ["pspine"] * na + ["pside"]
    def puv(reg, P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        if reg == "fore": return rect_uv(PG, y / h, (x + X) / t)
        return rect_uv(PG, (-z) / d, (x + X) / t)
    def pcap(P, which): return rect_uv(PG, -P[:, 2] / d, (P[:, 0] + xp) / (2 * xp))
    ms.append(extrude_section(ppts, pregs, ov, h - ov, "M_TT_Books", puv, sharp=50, cap_uvf=pcap))
    if q == 0:  # headbands sit on the page block at the spine, head and tail
        r = .0011
        for yb in (h - ov + r * .5, ov - r * .5):
            path = [(xp * .97 * math.sin(D(p)), yb, zb + sbp * math.cos(D(p)) - r * .6) for p in np.linspace(80, -80, 5)]
            hb = tube(path, r, 4, "M_TT_Books", caps=(False, False))
            hb.UV = rect_uv(HB, (hb.P[:, 0] + X) / t, (np.arctan2(hb.P[:, 1] - yb, hb.P[:, 2]) / math.pi * .5 + .5))
            ms.append(hb)
    return merge(ms)

def book_single(key, dz):
    def build(q):
        t, h, d = BOOK[key]
        return [book_mesh(t, h, d, dz, q)], [hull_box(0, h / 2, -d / 2, t, h, d)]
    return build

ROW_H = {"A": .212, "B": .236, "C": .196, "D": .246}     # row heights per size class (singles keep BOOK)

def book_row(length, seed, lean):
    """Same arrangement and footprint as the original row (same RNG stream for sizes/gaps)."""
    def build(q):
        rng = np.random.default_rng(seed); drng = np.random.default_rng(seed + 100); x = -length / 2; ms = []; keys = list(BOOK); recent = []
        def pick(t):
            while True:   # long two-line titles only go on thick books; no repeats within 6 neighbours
                dz = int(drng.integers(0, NB))
                if dz not in recent and t >= BOOKS[dz].get("min_t", 0) and dz != lean: recent.append(dz); del recent[:-6]; return dz
        while True:
            key = keys[rng.integers(0, 4)]; t, h, d = BOOK[key]; s = rng.uniform(.94, 1.06)
            # widths follow the original stream (row width unchanged); heights are shelf-safe novels and
            # trade hardcovers, 0.19-0.255 m (MediaBuiltin clear gap 0.275 m minus finger room)
            hr = float(np.clip(ROW_H[key] * (1 + (s - 1) * .7), .19, .255))
            t, h, d = t * s, hr, d * hr / h
            if x + t > length / 2 - .06: break
            rng.integers(0, 8)
            ms.append(put(book_mesh(t, h, d, pick(t), q), T(x + t / 2, 0, 0))); x += t + rng.uniform(0, .002)
        t, h, d = BOOK["B"]; a = D(14); px = x + t * math.cos(a) + h * math.sin(a)
        rng.integers(0, 8)
        ms.append(put(book_mesh(t, h, d, lean, q), T(px, 0, 0), Rz(a), T(-t / 2, 0, 0)))   # featured title, leaning
        return ms, [hull_box(0, .1275, -.095, length, .255, .19)]
    return build

def book_stack(q):
    rng = np.random.default_rng(3); y = 0; ms = []
    for key, dz in (("D", 9), ("B", 4), ("A", 2)):
        t, h, d = BOOK[key]
        ms.append(put(book_mesh(t, h, d, dz, q), T(0, y + t / 2, 0), Ry(D(rng.normal(0, 8))), Rz(D(90)), T(0, -h / 2, d / 2))); y += t
    return ms, [hull_box(0, y / 2, 0, .29, y, .22)]


# =================================================================== ceramics (glaze thickness in V)
def glazed(pts, g, seg, mat, reps=3):
    """Lathe a profile; UV u wraps around (reps repeats of the glaze texture), v = glaze thickness g
    taken from the nearest profile point (0 thin/breaking .. 1 pooled)."""
    m = lathe(pts, seg, mat, sharp=50)
    pr = np.asarray(pts, float); r = np.hypot(m.P[:, 0], m.P[:, 2])
    dd = (r[:, None] - pr[None, :, 0]) ** 2 + (m.P[:, 1:2] - pr[None, :, 1]) ** 2
    R = max(pr[:, 0].max(), 1e-3)
    m.UV = np.c_[m.UV[:, 0] / (2 * math.pi * R) * reps, np.clip(np.asarray(g, float)[dd.argmin(1)], .03, .97)]
    return m

def seg_pts(a, b, n):
    return [tuple(np.array(a) + (np.array(b) - np.array(a)) * k / n) for k in range(1, n + 1)]

def bez_pts(p0, c1, c2, e, n):
    p0, c1, c2, e = map(np.array, (p0, c1, c2, e))
    return [tuple((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * e) for t in np.linspace(0, 1, n + 1)[1:]]

def arc_pts(cr, cy, rad, a0, a1, n):
    return [(cr + rad * math.cos(D(a0 + (a1 - a0) * k / n)), cy + rad * math.sin(D(a0 + (a1 - a0) * k / n))) for k in range(1, n + 1)]

class PB:
    """Profile builder that carries a glaze value per point."""
    def __init__(self, p, g): self.p = [tuple(p)]; self.g = [g]
    def add(self, pts, g0, g1=None):
        g1 = g0 if g1 is None else g1; n = len(pts)
        for k, p in enumerate(pts): self.p.append(tuple(p)); self.g.append(g0 + (g1 - g0) * (k + 1) / n)
        return self
    def last(self): return self.p[-1]

def mug(coffee):
    def build(q):
        seg = Lq(q, 44, 24, 12); n = Lq(q, 1, 1, 0)
        # bisque foot: recessed base, foot ring; glaze line at y = 6 mm
        ft = PB((0, .0032), .0).add([(.030, .0032), (.0315, .0016)], 0).add(arc_pts(.0335, .0016, .0016, 180, 270, Lq(q, 3, 2, 1)), 0) \
            .add([(.0372, 0), (.0392, .0012), (.0402, .0045), (.0405, .0058)], 0)
        foot = glazed(ft.p, ft.g, seg, "M_TT_Stoneware", 3)
        gb = PB(ft.last(), .92)
        gb.add([(.0412, .0068), (.0418, .0098)], .95, .7)                              # thick glaze bead where the dip stopped
        gb.add(bez_pts(gb.last(), (.0424, .03), (.0428, .06), (.0430, .084), Lq(q, 6, 3, 2)), .62, .5)
        gb.add([(.0436, .0915)], .3)                                                    # slight flare to the lip
        gb.add(arc_pts(.0416, .0915, .0021, 0, 180, Lq(q, 5, 3, 1)), .08, .12)         # rounded rim, glaze breaks thin
        gb.add([(.0394, .086)], .35)
        gb.add(bez_pts(gb.last(), (.0391, .06), (.0388, .03), (.0384, .016), Lq(q, 5, 3, 1)), .5, .6)
        gb.add(bez_pts(gb.last(), (.0382, .011), (.035, .0095), (.03, .0095), Lq(q, 3, 2, 1)), .9, 1.0)   # pooled inside corner
        gb.add([(0, .0095)], .85)
        body = glazed(gb.p, gb.g, seg, "M_TT_GlazeCream", 3)
        ms = [foot, body]
        # handle: D-shaped loop, thicker where it is pulled from the wall, oval section
        a = np.linspace(D(-72), D(78), Lq(q, 14, 8, 5))
        path = np.c_[.0405 + .028 * np.cos(a) ** 1.3 * np.sign(np.cos(a)) * .95, .05 + .031 * np.sin(a), np.zeros_like(a)]
        path[0, 0] = path[-1, 0] = .0395
        rad = .0062 + .0022 * (np.abs(np.sin(a)) ** 4)
        hm = tube(path, rad, Lq(q, 10, 7, 4), "M_TT_GlazeCream", shape=[(math.cos(t), .62 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, Lq(q, 10, 7, 4) + 1)[:-1]])
        hm.UV = np.c_[np.linspace(0, 1, len(hm.P)) * 0 + hm.P[:, 1] * 8, np.full(len(hm.P), .5)]
        ms.append(hm)
        if coffee:   # surface with a meniscus climbing the wall and a faint crema ring
            yc = .068; rw = .03905
            ms.append(lathe([(.0352, yc + .0001), (0, yc)], seg, "M_Coffee"))          # walk inward: faces up
            cr = [(rw, yc + .0018), (.0386, yc + .0010), (.0379, yc + .0005), (.0368, yc + .0002), (.0352, yc + .0001)]
            ms.append(lathe(cr if q == 0 else [cr[0], cr[2], cr[4]] if q == 1 else [cr[0], cr[4]], seg, "M_TT_Crema", sharp=80))
        return ms, [hull_prism(0, 0, .043, .044, 0, .094, 8)]
    return build

def bowl(q):
    seg = Lq(q, 60, 32, 14)
    ft = PB((0, .0035), 0).add([(.044, .0035), (.0455, .002)], 0).add(arc_pts(.0475, .002, .002, 180, 270, Lq(q, 3, 2, 1)), 0) \
        .add([(.054, 0), (.0565, .0016), (.058, .006), (.059, .0085)], 0)
    foot = glazed(ft.p, ft.g, seg, "M_TT_Stoneware", 4)
    gb = PB(ft.last(), .95).add([(.062, .0095), (.066, .0105)], .95, .72)
    gb.add(bez_pts(gb.last(), (.095, .014), (.116, .034), (.1195, .066), Lq(q, 8, 4, 2)), .55, .45)
    gb.add(arc_pts(.1168, .066, .0027, 0, 180, Lq(q, 6, 3, 1)), .05, .1)                     # 5.4 mm rounded rim, glaze breaks
    gb.add(bez_pts(gb.last(), (.112, .034), (.092, .0155), (.055, .0125), Lq(q, 8, 4, 2)), .4, .85)
    gb.add([(.025, .0118), (0, .0116)], 1.0, .98)                                            # pooled well
    body = glazed(gb.p, gb.g, seg, "M_TT_GlazeOchre", 5)
    return [foot, body], [hull_prism(0, 0, .06, .12, 0, .07, 12)]

def bud_vase(q):
    seg = Lq(q, 40, 22, 10)
    ft = PB((0, .003), 0).add([(.022, .003), (.0232, .0016)], 0).add(arc_pts(.025, .0016, .0016, 180, 270, Lq(q, 3, 2, 1)), 0) \
        .add([(.029, 0), (.0312, .0014), (.0322, .005)], 0)
    foot = glazed(ft.p, ft.g, seg, "M_TT_Stoneware", 2)
    gb = PB(ft.last(), .95).add([(.0335, .0065), (.0352, .009)], .92, .75)
    gb.add(bez_pts(gb.last(), (.052, .03), (.057, .088), (.037, .13), Lq(q, 9, 5, 3)), .6, .5)
    gb.add(bez_pts(gb.last(), (.017, .158), (.0115, .186), (.0145, .196), Lq(q, 7, 4, 2)), .45, .3)
    gb.add([(.0148, .1985)], .12).add(arc_pts(.0128, .1985, .002, 0, 180, Lq(q, 5, 3, 1)), .06, .1)   # 4 mm lip
    gb.add([(.0105, .193), (.0092, .18)], .3, .55).add([(.009, .165), (0, .164)], .8, 1.0)
    body = glazed(gb.p, gb.g, seg, "M_TT_GlazeTeal", 2)
    ms = [foot, body]
    # dried branch (its own node so it can be hidden / swapped): forked, tapering, a few dried buds
    rng = np.random.default_rng(31); stems = []
    def branch(p0, d0, L, r0, depth):
        pts = [np.array(p0, float)]; d = np.array(d0, float); d /= np.linalg.norm(d); n = Lq(q, 6, 4, 3)
        for k in range(n):
            d = d + rng.normal(0, .12, 3) * np.array([1, .3, 1]); d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * L / n)
        rr = np.linspace(r0, r0 * .45, len(pts))
        stems.append(tube(pts, rr, Lq(q, 6, 5, 3), "M_Bark", caps=(False, True)))
        if q < 2:
            stems.append(sphere(r0 * .9, 6, 4, "M_TT_Bud", tuple(pts[-1])))
        if depth > 0:
            for k in (2, 4) if depth > 1 else (3,):
                if k >= len(pts) - 1: continue
                side = np.cross(d, (0, 1, 0)); side /= np.linalg.norm(side) + 1e-9
                nd = d * .6 + side * rng.choice([-1, 1]) * rng.uniform(.5, .8) + np.array([0, .25, 0])
                branch(pts[k], nd, L * rng.uniform(.38, .5), rr[k] * .7, depth - 1)
    branch((0, .155, 0), (.12, 1, .05), .27, .0028, Lq(q, 2, 1, 0))
    for m in stems: m.UV = m.P[:, [0, 1]] * 4
    ms += tag(stems, "Stems", (0, .2, 0))
    return ms, [hull_prism(0, 0, .05, .02, 0, .2, 10)]

# =================================================================== candle
def candle(q):
    seg = Lq(q, 36, 20, 10)
    # brass holder (kept): dished base, stem, cup
    hold = [(0, 0), (.045, 0), (.0452, .002), (.044, .005), (.03, .009), (.021, .013), (.02, .046), (.022, .049), (.034, .05), (.0348, .053), (.034, .056), (.031, .0565), (0, .0565)]
    ms = [lathe(hold, seg, "M_Brass", sharp=45)]
    # pillar: 6 cm dia; burnt down a few mm: thin raised rim around a 5 mm deep melt pool
    yt = .17; yp = .1635
    side = [(0, .0565), (.0298, .0565), (.03, .058), (.03, yt - .004), (.0299, yt - .0012), (.0293, yt), (.0284, yt - .0006), (.0279, yt - .0025)]
    wax = lathe(side, seg, "M_Wax", sharp=50)
    pool = lathe([(.0279, yt - .0025), (.0272, yp + .0006), (.025, yp), (0, yp)], seg, "M_TT_WaxPool", sharp=60)
    # irregular rim height (it never burns down evenly)
    for m in (wax, pool):
        th = np.arctan2(m.P[:, 0], m.P[:, 2]); top = m.P[:, 1] > yt - .0045
        w = np.clip((m.P[:, 1] - (yt - .0045)) / .0045, 0, 1) * (np.hypot(m.P[:, 0], m.P[:, 2]) > .026)
        m.P[:, 1] += (top * w) * (.0018 * np.sin(3 * th + 1) + .0009 * np.sin(7 * th + 2) - .0012)
    wax.UV = np.c_[wax.UV[:, 0], wax.UV[:, 1]]
    ms += [wax, pool]
    # drips over the rim, flattened against the pillar
    if q < 2:
        for th0, L in ((D(30), .028), (D(150), .045), (D(255), .018))[:Lq(q, 3, 2)]:
            ys = np.linspace(yt - .001, yt - L, Lq(q, 8, 4))
            rr = .0302 + .0007 * np.sin(np.linspace(0, math.pi, len(ys)))
            path = [(r * math.sin(th0), y, r * math.cos(th0)) for r, y in zip(rr, ys)]
            path = [(.0288 * math.sin(th0), yt + .0004, .0288 * math.cos(th0))] + path
            rad = np.r_[.0022, np.linspace(.0033, .0026, len(ys) - 1), .0012]
            dm = tube(path, rad, Lq(q, 7, 5), "M_Wax", shape=[(math.cos(t), .55 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, Lq(q, 7, 5) + 1)[:-1]], caps=(False, True))
            bl = sphere(.003, 8, 5, "M_Wax", (rr[-1] * math.sin(th0), ys[-1] + .0008, rr[-1] * math.cos(th0)))
            for m in (dm, bl):   # flatten the drip against the pillar (wax runs as a low bead, not a rope)
                r = np.hypot(m.P[:, 0], m.P[:, 2]); f = np.where(r > .0295, .0295 + (r - .0295) * .3, r) / np.maximum(r, 1e-9)
                m.P[:, 0] *= f; m.P[:, 2] *= f; weld_normals(m)
            ms += [dm, bl]
    # wick: charred, curling at the tip
    wp = chaikin([(0, yp - .002, 0), (0, yp + .004, 0), (.0005, yp + .009, 0), (.0022, yp + .0125, 0)], 2)
    ms.append(tube(wp, np.linspace(.00075, .0005, len(wp)), Lq(q, 5, 4, 3), "M_TT_CandleWick"))
    ms[-1].UV = np.tile((FX_U["wick"], .5), (len(ms[-1].P), 1))
    # flame (node "Flame"): glowing ember on the wick tip, bright core, soft outer envelope (unlit)
    fy = yp + .0105
    core = lathe([(0, fy - .001)] + [(.0032 * math.sin(math.pi * t) ** .8 * (1 - t) ** .35, fy - .001 + .021 * t) for t in np.linspace(.08, .92, Lq(q, 7, 4, 3))] + [(0, fy + .02)], Lq(q, 12, 8, 6), "M_TT_CandleFlame", sharp=89)
    env = lathe([(0, fy - .0035)] + [(.0058 * math.sin(math.pi * t) ** .7 * (1 - t) ** .45, fy - .0035 + .033 * t) for t in np.linspace(.06, .94, Lq(q, 8, 5, 3))] + [(0, fy + .0295)], Lq(q, 14, 8, 6), "M_TT_CandleFlame", sharp=89)
    for m, y0, hh, u in ((core, fy - .001, .021, FX_U["core"]), (env, fy - .0035, .033, FX_U["glow"])):
        m.UV = np.c_[np.full(len(m.P), u), np.clip(1 - (m.P[:, 1] - y0) / hh, .01, .99)]
    fl = [core, env]
    if q < 2:
        em = sphere(.0009, 6, 4, "M_TT_CandleWick", (.0022, yp + .0125, 0)); em.UV = np.tile((FX_U["ember"], .5), (len(em.P), 1)); fl.append(em)
    ms += tag(fl, "Flame", (0, fy, 0))
    return ms, [hull_prism(0, 0, .045, .045, 0, .056, 10), hull_prism(0, 0, .03, .03, .056, .17, 10)]

CANDLE_FLAME_Y = .1635 + .0105
LIGHTS = {"Candle": [dict(type="point", name="CandleFlame", pos=(0, CANDLE_FLAME_Y + .012, 0), color=(1.0, 0.58, 0.24), lumens=12, range_m=3.0, node="Flame")]}

# =================================================================== paper goods
def loft(S, regs, uvs, mat, caps=True, cap_uv=None):
    """S: (nv, k, 3) closed cross-sections stacked along a path; regs: k labels (segment i -> i+1);
    uvs: (nv, k, 2) per point.  Smooth normals inside each region, hard edges between regions.
    caps: ear-clipped end sections (projected on their best-fit plane)."""
    S = np.asarray(S, float); nv, k, _ = S.shape; parts = []
    runs = []; start = 0
    for i in range(1, k + 1):
        if i == k or regs[i] != regs[start]: runs.append((start, i)); start = i
    for a, b in runs:
        cols = [(j % k) for j in range(a, b + 1)]
        G = S[:, cols]; U = uvs(regs[a], G) if callable(uvs) else np.asarray(uvs)[:, cols]
        m_, n_ = G.shape[:2]; idx = np.arange(m_ * n_).reshape(m_, n_)
        I = np.r_[np.c_[idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()], np.c_[idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()]]
        P = G.reshape(-1, 3); t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        N = np.zeros_like(P)
        for c in range(3): np.add.at(N, I[:, c], fn)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        parts.append(Mesh(P, N, U.reshape(-1, 2), I, mat))
    if caps:
        for e, sgn in ((0, -1), (nv - 1, 1)):
            C = S[e]; c0 = C.mean(0); u_, s_, vt = np.linalg.svd(C - c0); nrm = vt[2]
            ax = vt[0], vt[1]; P2 = np.c_[(C - c0) @ ax[0], (C - c0) @ ax[1]]
            tri = earclip(P2)
            along = S[min(e + 1, nv - 1)] - S[max(e - 1, 0)]
            if np.dot(nrm, along.mean(0)) * sgn < 0: nrm = -nrm
            parts.append(Mesh(C, np.tile(nrm, (k, 1)), cap_uv(C, e) if cap_uv else np.zeros((k, 2)), tri, mat))
    # orientation: the generated quads may face inwards -> flip by checking against the centroid
    cen = S.reshape(-1, 3).mean(0); out = []
    for m in parts:
        if np.mean(np.einsum("ij,ij->i", m.N, m.P - cen)) < 0 and len(out) < len(runs): m.N = -m.N
        out.append(fix_winding(m))
    return merge(out)

def magazine(q):
    """Saddle-stitched magazine 21 x 27.5 cm, 4 mm: folded spine with two staples, pages fanning
    slightly at the fore-edge, the front cover's fore-edge corner curling up."""
    W, Hh, th = .21, .275, .004; nv = Lq(q, 14, 6); nu = Lq(q, 10, 4); ns = Lq(q, 6, 3)
    S = []
    for v in np.linspace(0, 1, nv + 1):
        z = -Hh / 2 + v * Hh                    # v = 0 at the head (far edge, top of the cover image)
        def curl(u): return .0075 * tx_ss(.45, 1.0, u) ** 2 * v ** 2.2 + .0012 * tx_ss(.6, 1, u) * math.sin(math.pi * v)
        def thick(u): return th * (1 + .3 * tx_ss(.55, 1.0, u))
        us = np.linspace(0, 1, nu + 1)
        bot = [(-W / 2 + u * W, curl(u) * .8, z) for u in us[::-1]]          # fore-edge -> spine
        r = th / 2
        spine = [(-W / 2 - r * math.sin(a), r - r * math.cos(a), z) for a in np.linspace(0, math.pi, ns + 1)][1:-1]
        top = [(-W / 2 + u * W, curl(u) * .8 + thick(u) + curl(u) * .25, z) for u in us]
        fore = [(W / 2 + .0006 * math.sin(math.pi * f), top[-1][1] * (1 - f) + bot[0][1] * f, z) for f in np.linspace(0, 1, 5)][1:-1]
        S.append(bot + spine + top + fore)
    nb = nu + 1; nsp = len(spine); nf = len(fore)
    regs = ["back"] * (nb - 1) + ["spine"] * (nsp + 1) + ["front"] * (nb - 1) + ["fore"] * (nf + 1)
    S = np.array(S)
    def uvs(reg, G):
        x, y, z = G[..., 0], G[..., 1], G[..., 2]; a = np.clip((x + W / 2) / W, 0, 1); b = (z + Hh / 2) / Hh
        if reg == "front": f = rect_uv(MF, a.ravel(), b.ravel(), PA_W, PA_H)
        elif reg == "back": f = rect_uv(MB, 1 - a.ravel(), b.ravel(), PA_W, PA_H)
        elif reg == "spine": f = rect_uv(MF, np.full(a.size, .004), b.ravel(), PA_W, PA_H)
        else:
            lo, hi = y.min(1, keepdims=True), y.max(1, keepdims=True)
            f = rect_uv(MP, b.ravel(), ((y - lo) / (hi - lo + 1e-9)).ravel(), PA_W, PA_H)
        return f.reshape(G.shape[:2] + (2,))
    def cap_uv(C, e): return rect_uv(MP, (C[:, 0] + W / 2) / W, np.clip(C[:, 1] / .009, 0, 1), PA_W, PA_H)
    m = loft(S, regs, uvs, "M_TT_Print", caps=True, cap_uv=cap_uv)
    ms = [m]
    if q == 0:   # staples (crowns on the spine fold)
        for zz in (-.07, .07):
            ms.append(put(rbox(.0006, .0007, .012, .0002, 1, "M_Aluminium", center=True), T(-W / 2 - th / 2 - .0001, th / 2, zz)))
    return ms, [hull_box(0, .004, 0, .21, .008, .275)]

def tx_ss(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0), 1); return t * t * (3 - 2 * t)

def record_sleeve(q):
    """12-inch jacket 31.4 cm square, 3.5 mm with the record inside: printed spine on the left (-X),
    open edge on the right (+X) showing the two card layers and the dark gap; ring wear in the art."""
    Wd, Tk, ct = .314, .0035, .0006; X = Wd / 2
    # section (x, -y) extruded along +Y (becomes +Z after Rx(90)): walk with y as thickness up
    sec = [(X, 0), (-X + .0012, 0), (-X, .0007), (-X, Tk - .0007), (-X + .0012, Tk), (X, Tk),
           (X, Tk - ct), (X - .005, Tk - ct - .0002), (X - .005, ct + .0002), (X, ct)]
    regs = ["back", "spine", "spine", "spine", "front", "edge", "gap", "gap", "gap", "edge"]
    pts = list(sec)
    def uvf(reg, P):
        x, e, y = P[:, 0], P[:, 1], P[:, 2]; b = 1 - e / Wd          # e = extrusion; becomes z = Wd/2 - e
        if reg == "front": return rect_uv(RF, (x + X) / Wd, b, PA_W, PA_H)
        if reg == "back": return rect_uv(RB, (X - x) / Wd, b, PA_W, PA_H)
        if reg == "spine": return rect_uv(RS, b, 1 - np.clip(y / Tk, 0, 1), PA_W, PA_H)
        if reg == "gap": return rect_uv(RI, b, (x - X + .005) / .005, PA_W, PA_H)
        return rect_uv(MC, b, y / Tk, PA_W, PA_H)
    def cap_uv(P, which): return rect_uv(MC, (P[:, 0] + X) / Wd, P[:, 2] / Tk, PA_W, PA_H)
    m = extrude_section(pts, regs, 0, Wd, "M_TT_Sleeve", uvf, sharp=30, cap_uvf=cap_uv)
    m = put(m, T(0, 0, Wd / 2), Rx(D(-90)))     # section z -> +Y (thickness), extrusion +Y -> -Z
    return [m], [hull_box(0, Tk / 2, 0, Wd, Tk, Wd)]

# =================================================================== frames
def _mitred_bars(L_w, L_h, prof, regs, mat, uvf_bar, sharp=40):
    """Four mitred bars from a moulding section prof [(s inward from the outer edge, z)], outer size
    L_w x L_h centred at the origin, back at z = 0. Returns meshes (grain along each bar)."""
    out = []
    for k, (L, other) in enumerate(((L_w, L_h), (L_h, L_w), (L_w, L_h), (L_h, L_w))):
        bar = extrude_section(prof, regs, lambda s_, z_: -L / 2 + s_, lambda s_, z_: L / 2 - s_, mat, uvf_bar, sharp=sharp, caps=(True, True),
                              cap_uvf=lambda P, w: P[:, [1, 2]])
        # local (s, e, z) -> top bar: x = e, y = other/2 - s; then rotate about Z by k*90
        M = np.array([[0, 1, 0, 0], [-1, 0, 0, other / 2], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        b = bar.xf(chain(Rz(D(90 * k)), M))
        box_uv(b, grain=0 if k % 2 == 0 else 1)
        out.append(b)
    return out

def mat_board(ow, oh, aw, ah, mt):
    """One-piece mat: front ring around a window aw x ah with 45-degree bevels (white core) down to z = -mt."""
    O = [(-ow / 2, -oh / 2), (ow / 2, -oh / 2), (ow / 2, oh / 2), (-ow / 2, oh / 2)]
    A = [(-aw / 2, -ah / 2), (aw / 2, -ah / 2), (aw / 2, ah / 2), (-aw / 2, ah / 2)]
    B = [(x - np.sign(x) * mt, y - np.sign(y) * mt) for x, y in A]     # window narrows toward the back: bevel faces out
    P, N, I = [], [], []
    def quad(p4, n):
        b = len(P); P.extend(p4); N.extend([n] * 4); I.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])
    for i in range(4):
        j = (i + 1) % 4
        quad([(*O[i], 0), (*O[j], 0), (*A[j], 0), (*A[i], 0)], (0, 0, 1))
        c = np.array([(A[i][0] + A[j][0]) / 2, (A[i][1] + A[j][1]) / 2]); nn = -c / (np.linalg.norm(c) + 1e-9)
        ax = np.argmax(np.abs(c)); n2 = np.zeros(2); n2[ax] = -np.sign(c[ax])
        quad([(*A[i], 0), (*A[j], 0), (*B[j], -mt), (*B[i], -mt)], tuple(np.r_[n2 * .7071, .7071]))
        quad([(*O[i], -mt), (*O[j], -mt), (*O[j], 0), (*O[i], 0)], tuple(np.r_[-n2 * 1.0, 0]))
    m = Mesh(P, N, np.zeros((len(P), 2)), I, "M_MatBoard")
    return fb(fix_winding(m), "mat")

def frame(w, h, cx, cy, fmat, tile, mb, q, face=.025, depth=.03, back="hanger"):
    """Picture frame: mitred moulding with a rounded face, sight-edge bevel, lip and rear rabbet;
    glass behind the lip, 4-ply mat with a 45-degree bevel, print, recessed hardboard back.
    Back at z = 0 (wall plane), front at z = depth."""
    lip = min(.005, depth * .3); rb = min(.007, face * .4)        # lip depth, rabbet width
    if q == 0:
        prof = [(0, 0), (0, depth - .003), (.0009, depth - .0009), (.003, depth), (face * .55, depth - .0008), (face - .0035, depth - .0012),
                (face, depth - lip * .55), (face, depth - lip), (face - rb, depth - lip), (face - rb, 0)]
    elif q == 1:
        prof = [(0, 0), (0, depth - .002), (.002, depth), (face - .003, depth - .001), (face, depth - lip), (face - rb, depth - lip), (face - rb, 0)]
    else:
        prof = [(0, 0), (0, depth), (face, depth), (face, 0)]
    ms = [put(m, T(cx, cy, 0)) for m in _mitred_bars(w, h, prof, ["m"] * len(prof), fmat, lambda r, P: P[:, [1, 2]])]
    iw, ih = w - 2 * face, h - 2 * face                                 # sight opening
    ow, oh = w - 2 * (face - rb) - .002, h - 2 * (face - rb) - .002    # rabbet opening (mat, glass, back size)
    zg = depth - lip - .0002
    if q < 2: ms.append(vquad(ow, oh, "M_Glass", (cx, cy, zg), uv01=False))
    mt = .0014; zm = zg - .002                                           # mat front just behind the glass
    aw, ah = iw - 2 * mb, ih - 2 * mb                                    # mat window (front)
    if q < 2:
        ms.append(put(mat_board(ow, oh, aw, ah, mt), T(cx, cy, zm)))
    else:
        ms.append(fb(vquad(iw, ih, "M_MatBoard", (cx, cy, depth - .006), uv01=False), "mat"))
    art_z = (zm - mt - .0003) if q < 2 else depth - .0055
    from assets import art_plane
    ms.append(art_plane(aw + (.004 if q < 2 else 0), ah + (.004 if q < 2 else 0), tile, (cx, cy, art_z)))
    if q < 2:   # hardboard back, recessed 1.5 mm into the rabbet, with fixing points
        ms.append(fb(put(box(ow, oh, .0025, "M_TT_Hardboard", center=True), T(cx, cy, .0015 + .00125)), "board"))
        if q == 0:
            for (px, py) in ((0, oh / 2 - .002), (0, -oh / 2 + .002), (ow / 2 - .002, 0), (-ow / 2 + .002, 0)):   # flexi points
                ms.append(fb(put(box(.003 if px == 0 else .012, .012 if px == 0 else .003, .0008, "M_BlackSteel", center=True), T(cx + px, cy + py, .0012)), "steel"))
        if back == "hanger":   # sawtooth hanger, between the backing board and the wall plane
            ms.append(fb(put(rbox(.045, .008, .0009, .0003, 1, "M_BlackSteel", center=True), T(cx, cy + oh / 2 - .03, .00095)), "steel"))
            if q == 0:
                for k in range(9):
                    x = cx - .018 + k * .0045
                    ms.append(fb(put(box(.0028, .0028, .0009, "M_BlackSteel", center=True), T(x, cy + oh / 2 - .0262, .00095), Rz(D(45))), "steel"))
    return ms

def gallery_wall(q):
    cy = 1.45; ms = []
    for (w, h, x, y, fm, tile, mb) in ((.6, .8, 0, 0, "M_Walnut", 7, .06), (.4, .5, -.56, .15, "M_PaintBlack", 0, .04), (.4, .3, -.56, -.30, "M_Walnut", 3, .035),
                                       (.45, .35, .585, .225, "M_PaintBlack", 1, .04), (.45, .45, .585, -.25, "M_Walnut", 2, .04)):
        ms += frame(w, h, x, cy + y, fm, tile, mb, q)
    return ms, [hull_box(0, cy - .0375, .015, 1.62, .875, .03)]

def picture_frame_tabletop(q):
    ms = frame(.13, .18, 0, .09, "M_Walnut", 6, .012, q, face=.015, depth=.014, back="stand")
    tilt = chain(T(0, .003, 0), Rx(D(-12)))
    ms = [m.xf(tilt) for m in ms]
    # easel stand: hinged at the upper back, foot on the table 9 cm behind
    hinge = (tilt @ np.array([0, .135, .0005, 1]))[:3]
    lo = min(m.P[:, 1].min() for m in ms)
    foot = np.array([0, lo, hinge[2] - .078])
    dv = foot - hinge; L = np.linalg.norm(dv); al = math.atan2(-dv[2], -dv[1])
    b = box(.032, L, .004, "M_TT_Hardboard", center=True); b.P[:, 0] *= 1 - .3 * (.5 - b.P[:, 1] / L); fb(b, "board")
    ms.append(put(b, T(*hinge), Rx(al), T(0, -L / 2, -.0025)))
    if q < 2:
        ms.append(fb(put(tube([(-.012, 0, 0), (.012, 0, 0)], .0016, 8, "M_Brass"), T(*(hinge + np.array([0, 0, -.0012])))), "brass"))
    lo = min(m.P[:, 1].min() for m in ms); ms = [put(m, T(0, -lo, 0)) for m in ms]
    return ms, [hull_box(0, .09, -.02, .13, .18, .1)]

# =================================================================== tray + coasters
def tray_walnut(q):
    """Mid-century walnut serving tray 46 x 30 x 4 cm: 8 mm rounded walls, filleted floor, cork liner,
    brass loop handles on the short ends."""
    W, Dp, H = .46, .30, .04; n = Lq(q, 6, 3, 1)
    if q < 2:
        prof = [(-.002, 0), (0, .002), (0, H - .005), (-.0012, H - .0012), (-.004, H), (-.0068, H - .0012), (-.008, H - .005), (-.008, .0125),
                (-.0092, .0098), (-.011, .009)]
        if q == 1: prof = [(-.002, 0), (0, .002), (0, H - .003), (-.004, H), (-.008, H - .003), (-.008, .011), (-.011, .009)]
    else:
        prof = [(0, 0), (0, H), (-.008, H), (-.008, .009)]
    ms = [slab(outline_rrect(W, Dp, .035, n), prof, "M_Walnut", grain=0)]
    cork = slab(outline_rrect(W - .024, Dp - .024, .023, n), [(0, .009), (0, .0115)] if q < 2 else [(0, .0091), (0, .0105)], "M_TT_Cork")
    ms.append(cork)
    for sx in (-1, 1):
        if q < 2:
            path = chaikin([(sx * (W / 2 - .002), .026, -.055), (sx * (W / 2 + .022), .026, -.045), (sx * (W / 2 + .026), .026, 0),
                            (sx * (W / 2 + .022), .026, .045), (sx * (W / 2 - .002), .026, .055)], Lq(q, 3, 2))
            ms.append(tube(path, .0042, Lq(q, 10, 6), "M_Brass"))
            for z in (-.055, .055):
                ms.append(put(lathe([(0, 0), (.0075, 0), (.0075, .0015), (.006, .0028), (0, .0028)], Lq(q, 16, 8), "M_Brass", sharp=50), T(sx * W / 2, .026, z), Rz(D(-90 * sx))))
        else:
            ms.append(put(box(.006, .008, .11, "M_Brass", center=True), T(sx * (W / 2 + .02), .026, 0)))
    hulls = [hull_box(0, .0055, 0, W, .011, Dp), hull_box(0, H / 2, Dp / 2 - .004, W, H, .008), hull_box(0, H / 2, -Dp / 2 + .004, W, H, .008),
             hull_box(W / 2 - .004, H / 2, 0, .008, H, Dp), hull_box(-W / 2 + .004, H / 2, 0, .008, H, Dp)]
    return ms, hulls

def coaster(q, cork_top=True, seg=None):
    seg = seg or Lq(q, 36, 20, 10)
    if q < 2:
        prof = [(0, 0), (.0485, 0), (.0499, .0012), (.05, .0052), (.0493, .0067), (.0478, .007), (.0462, .0068), (.0455, .0058), (0, .0058)]
    else:
        prof = [(0, 0), (.05, 0), (.05, .007), (0, .007)]
    w = lathe(prof, seg, "M_Walnut", sharp=50); box_uv(w, 0); ms = [w]
    if cork_top and q < 2:
        ms.append(lathe([(.0453, .0058), (.0453, .0064), (.0446, .00655), (0, .00655)], seg, "M_TT_Cork", sharp=50)); box_uv(ms[-1], 0)
    return ms

def coasters_set(q):
    """Four walnut coasters with cork inlays stacked, plus one loose beside the stack. 10 cm dia, 7 mm."""
    rng = np.random.default_rng(5); ms = []
    for i in range(4):
        top = i == 3
        c = coaster(q, cork_top=top, seg=None if top else Lq(q, 28, 16, 8))
        ms += [put(m, T(rng.normal(0, .0012), i * .007, rng.normal(0, .0012)), Ry(rng.uniform(0, 6.28))) for m in c]
    ms += [put(m, T(.112, 0, .035), Ry(1.1)) for m in coaster(q)]
    return ms, [hull_prism(0, 0, .051, .051, 0, .028, 12), hull_prism(.112, .035, .05, .05, 0, .007, 12)]

MATS = {
    "M_TT_Books":      dict(bc="T_TT_Books_BC.jpg", rough=0.74),
    "M_TT_Print":      dict(bc="T_TT_Print_BC.jpg", rough=0.32),                 # coated magazine stock
    "M_TT_Sleeve":     dict(bc="T_TT_Print_BC.jpg", rough=0.72),                 # matte record jacket board
    "M_TT_GlazeCream": dict(bc="T_TT_Glaze_BC.jpg", n="T_TT_Glaze_N.jpg", nscale=0.35, rough=0.2, color=tint((236, 228, 212), 0.9)),
    "M_TT_GlazeOchre": dict(bc="T_TT_Glaze_BC.jpg", n="T_TT_Glaze_N.jpg", nscale=0.35, rough=0.18, color=tint((210, 148, 56), 0.9)),
    "M_TT_GlazeTeal":  dict(bc="T_TT_Glaze_BC.jpg", n="T_TT_Glaze_N.jpg", nscale=0.35, rough=0.18, color=tint((54, 104, 108), 0.9)),
    "M_TT_Stoneware":  dict(color=lin(176, 158, 134), rough=0.86),               # unglazed foot rings
    "M_TT_Crema":      dict(color=lin(104, 66, 38), rough=0.3),
    "M_TT_WaxPool":    dict(color=lin(214, 192, 152), rough=0.08),
    "M_TT_CandleWick": dict(bc="T_TT_CandleFX_BC.png", emit_tex="T_TT_CandleFX_BC.png", emit=(1, 1, 1), emit_strength=4.0, rough=0.9),   # charred wick + ember
    "M_TT_CandleFlame": dict(bc="T_TT_CandleFX_BC.png", unlit=True, blend=True, double=True),                                          # core + glow envelope
    "M_TT_Bud":        dict(color=lin(150, 118, 80), rough=0.85),
    "M_TT_FrameBack":  dict(bc="T_TT_FrameBack_BC.jpg", rough=0.85),   # mat board, hardboard back, steel fixings, hinge (flat swatches)
    "M_TT_Cork":       dict(bc="T_TT_Cork_BC.jpg", n="T_TT_Cork_N.jpg", tile=0.12, rough=0.9, nscale=0.8),
}
REG = {
    "Book_A": (book_single("A", 0), "Books", 3, "shelves", "Hardcover 2.5 x 15 x 23 cm in a cream/red dust jacket: 'Nineteen Eighty-Paw' by Purrcival Thorne. 2.4 mm boards overhang the page block 3 mm on head, tail and fore-edge; hinge grooves, rounded spine with hollow back, concave fore-edge, headbands. Spine faces +Z, origin at the spine foot."),
    "Book_B": (book_single("B", 5), "Books", 3, "shelves", "Hardcover 3.5 x 17 x 25 cm, orange jacket: 'How to Win Friends And Clout' by Dr. Kit Pounceby (two-line spine). Same construction as Book_A."),
    "Book_C": (book_single("C", 3), "Books", 3, "shelves", "Hardcover 2 x 13 x 20 cm, navy jacket: 'Lord of the Mice' by Felix Ashcombe. Same construction as Book_A."),
    "Book_D": (book_single("D", 1), "Books", 3, "shelves", "Hardcover 3 x 21 x 28 cm, sage jacket: 'Of Mice and More Mice' by Tom Whiskerton (two-line spine). Same construction as Book_A."),
    "BookRow_60": (book_row(.6, 11, 4), "Books", 3, "builtin shelves", "Row of hardcovers (same book meshes and atlas as Book_*), 0.6 m wide, books 0.19-0.255 m tall (fits the MediaBuiltin 0.275 m shelf gap with finger room); the leaning end book is 'Frankenstein's Cat'. 16 typeset spine designs, featured titles mixed in. Origin at bottom of the spine line; spines face +Z."),
    "BookRow_75": (book_row(.75, 12, 5), "Books", 3, "builtin shelves", "Row of hardcovers, 0.75 m wide, books 0.19-0.255 m tall; the leaning end book is 'How to Win Friends And Clout'. Same construction and atlas as BookRow_60."),
    "Magazine": (magazine, "Props", 1, "coffee", "Saddle-stitched interiors magazine 'Form & Hearth', 21 x 27.5 cm, 4 mm: folded spine with two staples, pages fanning at the fore-edge, front corner curling up. Cover and back ad from the print atlas."),
    "RecordSleeve": (record_sleeve, "Props", 1, "hi-fi credenza top", "12-inch record jacket with the disc inside, 31.4 cm square, 3.5 mm: printed spine, open edge showing both card layers, ring and edge wear in the art ('The Ellery Quartet - Blue Hours at Marlow's')."),
    "Candle": (candle, "Props", 3, "console", "Ivory pillar candle (6 x 11.5 cm, burnt down unevenly: melt pool with a raised rim, three drips, charred curled wick) in the brass holder. Node 'Flame' (pivot at the flame base) holds the unlit flame and wick ember: hide it to snuff. Light anchor: warm point light, 12 lm, parented to Flame."),
    "Mug_Coffee": (mug(True), "Props", 3, "coffee", "Stoneware mug, 8.6 cm dia x 9.4 cm, speckled oatmeal glaze stopping above an unglazed foot ring, glaze bead and pooling, flared rounded lip, pulled handle. Coffee with meniscus and crema ring."),
    "Mug_Empty": (mug(False), "Props", 3, "coffee", "Same mug, empty (glaze pools in the well)."),
    "Bowl": (bowl, "Props", 3, "console", "Ochre glazed stoneware bowl, 24 cm x 7 cm: unglazed foot ring, 5 mm rounded rim where the glaze breaks thin, glaze pooling in the well."),
    "BudVase": (bud_vase, "Props", 3, "builtin shelf", "Teal glazed bud vase, 9.6 x 20 cm: foot ring, 4 mm lip with visible wall, glaze variation. Node 'Stems': a dried, forked branch with buds rising to about 40 cm (hide it where a shelf is too low)."),
    "PictureFrame_Tabletop": (picture_frame_tabletop, "Decor", 3, "builtin shelf", "Walnut easel frame, 13 x 18 cm: mitred moulding with rabbet, glass, bevelled mat, print, hardboard back and hinged easel stand."),
    "GalleryWall": (gallery_wall, "Decor", 3, "gallery", "Five framed mid-century prints (walnut and black mitred mouldings with rounded faces, sight-edge bevel and rear rabbet; glass, 4-ply bevelled mats, hardboard backs with sawtooth hangers). Wall item; group centred at 1.45 m. Prints come from the swappable art atlas."),
    "Tray_Walnut": (tray_walnut, "Props", 3, "coffee", "Mid-century walnut serving tray 46 x 30 x 4 cm: rounded 8 mm walls, filleted floor, cork liner, brass loop handles. Five-hull collider (floor + walls) so props can sit inside."),
    "Coasters_Set": (coasters_set, "Props", 3, "coffee", "Four walnut coasters with cork inlays stacked, plus one loose beside them. Each 10 cm dia x 7 mm."),
    "BookStack_3": (book_stack, "Books", 3, "coffee", "Three hardcovers lying flat, slightly fanned, front covers up; 'How To Arm Your Cat' on top, 'Frankenstein's Cat' and 'Harbour Songs' below."),
}

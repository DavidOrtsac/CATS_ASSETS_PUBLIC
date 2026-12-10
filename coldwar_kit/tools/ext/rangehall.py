"""Indoor range hall surfaces (owner: room assembly). Materials and textures only: the hall itself is
built by tools/room.py as the room-only asset Room_RangeHall, off the living room's hallway.

A 1962 private indoor pistol / small-bore range: painted concrete-block walls (institutional green
wainscot below, cream above), a steel-troweled sealed concrete floor, a 12 in fiberboard acoustic
tile ceiling, a dark steel escalator bullet trap, porcelain-enamel RLM shades and a milk-glass hall light.

Materials
  M_RangeHall_Block        painted CMU, cream (upper wall)        T_RangeHall_Block_*   1.626 m tile
  M_RangeHall_BlockLower   the same block, institutional green    (4 blocks x 8 courses, running bond)
  M_RangeHall_Concrete     sealed troweled slab                   T_RangeHall_Concrete_* 2.0 m tile
  M_RangeHall_Acoustic     12 in fissured fiberboard ceiling tile T_RangeHall_Acoustic_* 1.219 m tile
  M_RangeHall_Backstop     bullet-trap plate, dark blued steel    T_Metal_ORM (kit)
  M_RangeHall_TrapBar      trap lane battens and toe angle, worn steel
  M_RangeHall_Throat       back wall seen through the trap throat (unlit deceleration chamber)
  M_RangeHall_Enamel       RLM shade, green porcelain enamel
  M_RangeHall_EnamelIn     RLM shade inside, white enamel
  M_RangeHall_MilkGlass / M_RangeHall_MilkGlassLit   hall ceiling globe, off / lit
  M_RangeHall_LinePaint    firing-line stripe on the slab
  M_RangeHall_Galv         galvanized 1/2 in EMT, couplings, connectors, straps, pendant stems
  M_RangeHall_CastAl       cast-aluminium socket housings, ball-aligner canopies, flood back caps
  M_RangeHall_BoxEnamel    black-enamel octagon boxes, covers and the header pull box
  M_RangeHall_Nickel       hall globe cap nut and finial
"""
import os
import numpy as np
from PIL import Image

IN = 0.0254

def _tex():
    import textures as TX
    return TX

MATS = {
    "M_RangeHall_Block": dict(bc="T_RangeHall_Block_BC.jpg", n="T_RangeHall_Block_N.jpg", orm="T_RangeHall_Block_ORM.jpg",
                              mr="T_RangeHall_Block_ORM.jpg", ao="T_RangeHall_Block_ORM.jpg", color=[0.80, 0.76, 0.66],
                              tile=16 * IN * 4, rough=0.72, metal=0.0, nscale=1.0),
    "M_RangeHall_BlockLower": dict(bc="T_RangeHall_Block_BC.jpg", n="T_RangeHall_Block_N.jpg", orm="T_RangeHall_Block_ORM.jpg",
                                   mr="T_RangeHall_Block_ORM.jpg", ao="T_RangeHall_Block_ORM.jpg", color=[0.20, 0.30, 0.22],
                                   tile=16 * IN * 4, rough=0.55, metal=0.0, nscale=1.0),
    "M_RangeHall_Concrete": dict(bc="T_RangeHall_Concrete_BC.jpg", n="T_RangeHall_Concrete_N.jpg", orm="T_RangeHall_Concrete_ORM.jpg",
                                 mr="T_RangeHall_Concrete_ORM.jpg", ao="T_RangeHall_Concrete_ORM.jpg", tile=2.0, rough=0.62, metal=0.0, nscale=0.8),
    "M_RangeHall_Acoustic": dict(bc="T_RangeHall_Acoustic_BC.jpg", n="T_RangeHall_Acoustic_N.jpg", tile=4 * 12 * IN, rough=0.96, metal=0.0, nscale=1.0),
    "M_RangeHall_Backstop": dict(color=[0.085, 0.088, 0.092], metal=0.35, rough=0.50, tile=0.25, mr="T_Metal_ORM.jpg", orm="T_Metal_ORM.jpg"),
    "M_RangeHall_TrapBar": dict(color=[0.20, 0.20, 0.20], metal=0.45, rough=0.42, tile=0.25, mr="T_Metal_ORM.jpg", orm="T_Metal_ORM.jpg"),
    "M_RangeHall_Throat": dict(color=[0.008, 0.008, 0.008], metal=0.0, rough=0.95),
    "M_RangeHall_Enamel": dict(color=[0.075, 0.16, 0.10], rough=0.22, metal=0.0, tile=0.25, mr="T_Satin_ORM.jpg", orm="T_Satin_ORM.jpg"),
    "M_RangeHall_EnamelIn": dict(color=[0.86, 0.85, 0.81], rough=0.18, metal=0.0, tile=0.25, mr="T_Satin_ORM.jpg", orm="T_Satin_ORM.jpg"),
    "M_RangeHall_MilkGlass": dict(color=[0.82, 0.81, 0.78], rough=0.35, metal=0.0),
    "M_RangeHall_MilkGlassLit": dict(color=[1, 1, 1], emit=[1.0, 0.86, 0.66], emit_strength=3.0, rough=0.35),
    "M_RangeHall_LinePaint": dict(color=[0.48, 0.05, 0.03], rough=0.5, metal=0.0, tile=0.15, n="T_OrangePeel_N.jpg", nscale=0.3),
    # lighting installation: conduit, fittings, boxes, fixture castings
    "M_RangeHall_Galv": dict(color=[0.62, 0.63, 0.63], metal=0.5, rough=0.55, tile=0.25, mr="T_Metal_ORM.jpg", orm="T_Metal_ORM.jpg"),
    "M_RangeHall_CastAl": dict(color=[0.64, 0.64, 0.62], metal=0.6, rough=0.6, tile=0.10, mr="T_Metal_ORM.jpg", orm="T_Metal_ORM.jpg"),
    "M_RangeHall_BoxEnamel": dict(color=[0.045, 0.045, 0.045], rough=0.38, metal=0.0, tile=0.25, mr="T_Satin_ORM.jpg", orm="T_Satin_ORM.jpg"),
    "M_RangeHall_Nickel": dict(color=[0.72, 0.71, 0.68], metal=1.0, rough=0.28, tile=0.05, mr="T_Metal_ORM.jpg", orm="T_Metal_ORM.jpg"),
}


def tex_block(out, n=1024):
    """Painted 8 x 16 in concrete block, running bond, 3/8 in concave tooled joints. Tile = 4 blocks across x
    8 courses (1.626 m square). Two coats of latex block filler + enamel: the pores read as pinholes and soft
    pits, block faces are slightly crowned and vary a little in plane, the joints are shadowed. Greyscale-ish
    warm white, tinted by the material colour (cream above, green wainscot below)."""
    TX = _tex(); T = 16 * IN * 4; px = T / n
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    ch = n / 8; cw = n / 4
    row = np.minimum((yy // ch).astype(int), 7)
    xs = (xx + (row % 2) * cw / 2) % n
    col_i = (xs // cw).astype(int)
    fx = xs - col_i * cw; fy = yy - row * ch
    jw = (3 / 8 * IN) / px / 2                                    # half joint width, px
    dj = np.minimum(np.minimum(fx, cw - fx), np.minimum(fy, ch - fy))
    joint = TX.ss(jw + 0.6, jw - 0.6, dj)                          # 1 in the joint
    rng = TX.RNG(71); bid = row * 4 + col_i
    tone = rng.normal(0, 1, 32)[bid]; tilt_x = rng.normal(0, 1, 32)[bid]; tilt_y = rng.normal(0, 1, 32)[bid]
    pores = TX.noise(n, n, 0.2, seed=72); pits = np.clip(pores - 2.0, 0, None)
    agg = TX.hp(TX.noise(n, n, 1.0, seed=73), 20)
    roll = TX.noise(n, n, 0.6, seed=74)
    crown = np.clip(dj - jw, 0, None) / (cw / 2)
    face = 1.5 * np.sqrt(np.clip(crown, 0, 1)) + 0.4 * tilt_x * (fx / cw - .5) + 0.3 * tilt_y * (fy / ch - .5)
    hgt = face * (1 - joint) - 2.2 * joint + 0.35 * agg - 1.6 * pits + 0.08 * roll
    base = 0.86 + 0.012 * tone + 0.01 * TX.hp(TX.noise(n, n, 2.0, seed=75), 4) + 0.006 * roll
    shade = base * (1 - 0.10 * joint) * (1 - 0.22 * np.clip(pits, 0, 1))
    col = np.dstack([shade, shade * 0.995, shade * 0.975])
    occ = 1 - 0.30 * joint - 0.25 * np.clip(pits, 0, 1)
    rough = np.clip(0.9 + 0.08 * joint + 0.05 * pits, 0, 1)
    return [TX.save(out, "T_RangeHall_Block_BC.jpg", col), TX.save(out, "T_RangeHall_Block_N.jpg", TX.nmap(hgt, 0.9), q=85),
            TX.save(out, "T_RangeHall_Block_ORM.jpg", TX.orm(occ, rough, 0.0), q=90, size=(512, 512))]


def tex_concrete(out, n=1024):
    """Steel-troweled slab, clear-sealed, a few years of use: burnished trowel swirls (sheen in ORM),
    cement mottling, fine aggregate pops, hairline shrinkage cracks, foot-traffic scuffs, faint rust and
    oil spots. 2 m tile, low-frequency removed so the repeat does not show as a grid."""
    TX = _tex(); rng = TX.RNG(81)
    mott = TX.hp(TX.noise(n, n, 2.4, seed=82), 3); mid = TX.hp(TX.noise(n, n, 1.6, seed=83), 10)
    fine = TX.noise(n, n, 0.4, seed=84)
    swirl = np.zeros((n, n), np.float32); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    for _ in range(140):                                             # power-trowel arcs (burnish)
        cx, cy = rng.uniform(0, n, 2); r = rng.uniform(40, 130); w = rng.uniform(4, 10)
        dx = (xx - cx + n / 2) % n - n / 2; dy = (yy - cy + n / 2) % n - n / 2
        d = np.abs(np.sqrt(dx * dx + dy * dy) - r)
        a = np.arctan2(dy, dx); a0 = rng.uniform(-np.pi, np.pi); span = rng.uniform(.6, 1.6)
        on = np.abs((a - a0 + np.pi) % (2 * np.pi) - np.pi) < span
        swirl += np.where(on, np.exp(-(d / w) ** 2), 0) * rng.uniform(.3, 1)
    swirl = TX.blur_wrap(swirl, 1.5); swirl /= swirl.max() + 1e-6
    cracks = TX.scratch_field(n, 7, 85, 120, 420, width=1, curved=0.35)
    scuff = TX.scratch_field(n, 260, 86, 6, 40, width=2, curved=0.1)
    agg = np.clip(TX.noise(n, n, 0.0, seed=87) - 2.6, 0, None)
    stain = np.clip(TX.hp(TX.noise(n, n, 2.0, seed=88), 8) - 1.8, 0, None)
    v = 0.56 + 0.018 * mott + 0.014 * mid + 0.012 * fine - 0.04 * swirl + 0.04 * agg - 0.05 * stain - 0.04 * scuff
    col = np.dstack([v * 1.0, v * 0.985, v * 0.955])
    col = col * (1 - 0.35 * cracks[..., None]) + np.dstack([0.01 * stain, 0.003 * stain, -0.006 * stain])
    hgt = 0.25 * fine + 0.4 * mid - 1.5 * cracks + 0.5 * agg
    rough = np.clip(0.85 - 0.30 * swirl + 0.08 * scuff + 0.05 * mott, 0.3, 1)
    occ = 1 - 0.4 * cracks
    return [TX.save(out, "T_RangeHall_Concrete_BC.jpg", col), TX.save(out, "T_RangeHall_Concrete_N.jpg", TX.nmap(hgt, 0.6), q=85),
            TX.save(out, "T_RangeHall_Concrete_ORM.jpg", TX.orm(occ, rough, 0.0), q=90, size=(512, 512))]


def tex_acoustic(out, n=1024):
    """12 x 12 in mineral-fiberboard acoustic tile, factory-painted off-white: random fissures and
    punched pinholes, bevelled edges on a 1/16 in shadow joint. Tile = 4 x 4 tiles (1.219 m)."""
    TX = _tex(); rng = TX.RNG(91); c = n / 4
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    fx = xx % c; fy = yy % c; de = np.minimum(np.minimum(fx, c - fx), np.minimum(fy, c - fy))
    bevel = TX.ss(0, 6, de); joint = (de < 1.2).astype(float)
    fis = np.clip(TX.noise(n, n, 0.9, sx=1, sy=1, seed=92) - 1.3, 0, None)
    worm = TX.scratch_field(n, 900, 93, 4, 18, width=2, curved=0.6)
    holes = np.zeros((n, n), np.float32)
    im = Image.new("L", (n, n), 0); from PIL import ImageDraw; d = ImageDraw.Draw(im)
    for _ in range(1500):
        x, y = rng.uniform(0, n, 2); r = rng.uniform(1.0, 2.0)
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    holes = np.asarray(im, np.float32) / 255
    tile_id = (yy // c).astype(int) * 4 + (xx // c).astype(int); tone = rng.normal(0, 1, 16)[tile_id]
    v = (0.84 + 0.01 * tone) * (1 - 0.22 * np.clip(fis, 0, 1)) * (1 - 0.22 * worm) * (1 - 0.35 * holes)
    v = v * (0.75 + 0.25 * bevel) * (1 - 0.5 * joint)
    col = np.dstack([v, v * 0.99, v * 0.96])
    hgt = 2.0 * bevel - 1.2 * np.clip(fis, 0, 1) - 1.5 * worm - 2.0 * holes
    return [TX.save(out, "T_RangeHall_Acoustic_BC.jpg", col), TX.save(out, "T_RangeHall_Acoustic_N.jpg", TX.nmap(hgt, 0.7), q=85)]


def make_textures(out):
    return tex_block(out) + tex_concrete(out) + tex_acoustic(out)

"""Every asset in the living room, built procedurally at three levels of detail.
Each builder takes q (0 = LOD0 hero, 1 = LOD1, 2 = LOD2) and returns (meshes, hulls).
Dimensions follow the room design sheet (metres)."""
import math
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, outline_super, outline_circle, hull_box, hull_prism, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)

def Lq(q, *v): return v[min(q, len(v) - 1)]
def put(m, *Ms): return m.xf(chain(*Ms))
OCT = [(1, .6), (.6, 1), (-.6, 1), (-1, .6), (-1, -.6), (-.6, -1), (.6, -1), (1, -.6)]

def chaikin(pts, it=2):
    P = np.asarray(pts, float)
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]): Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1]); P = np.array(Q)
    return P

def sphere(r, seg, rings, mat, c=(0, 0, 0)):
    p = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    p[0] = (0, -r); p[-1] = (0, r)
    return put(lathe(p, seg, mat, sharp=89), T(*c))

def torus_ring(R, r, y, seg, mat, n=6):
    p = [(R + r * math.cos(2 * math.pi * k / n - math.pi / 2), y + r * math.sin(2 * math.pi * k / n - math.pi / 2)) for k in range(n + 1)]
    return lathe(p, seg, mat, sharp=89)

def _cap_uv(m, a, b, shape, seg):
    """Planar metric UVs for a 2-point tube's end caps (tube() leaves them at 0,0)."""
    ns = len(shape) if shape is not None else seg; side = 2 * (ns + 1)
    d = (b - a) / (np.linalg.norm(b - a) + 1e-12); ref = np.array((1.0, 0, 0)) if abs(d[0]) < 0.9 else np.array((0, 0, 1.0))
    e1 = np.cross(d, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    m.UV[side:] = np.c_[m.P[side:] @ e1, m.P[side:] @ e2]; return m

def leg(a, b, r0, r1, seg, mat="M_Walnut", ferrule=0.0, shape=None):
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a)
    if not ferrule:
        return [_cap_uv(tube([a, b], [r0, r1], seg, mat, shape=shape), a, b, shape, seg)]
    f = b + (a - b) * (ferrule / L); rf = r0 + (r1 - r0) * (1 - ferrule / L)
    return [_cap_uv(tube([a, f], [r0, rf], seg, mat, shape=shape), a, f, shape, seg),
            _cap_uv(tube([f, b], [rf * 1.06, r1 * 1.06], seg, "M_Brass", shape=shape), f, b, shape, seg)]

def vquad(w, h, mat, c=(0, 0, 0), uv01=True):
    """Vertical quad facing +Z, centred at c."""
    return put(grid(w, h, 1, 1, mat, uv01=uv01), T(*c), Rx(D(90)))

def prism_x(poly, L, mat, sharp=40, fan_center=None):
    """Extrude a CCW (z, y) polygon along +X from 0 to L."""
    pts = list(poly) + [poly[0]]
    prof = _profile_normals(pts, sharp)
    P, N, I = [], [], []
    for (z, y, nz, ny, s) in prof:
        P += [(0, y, z), (L, y, z)]; N += [(0, ny, nz), (0, ny, nz)]
    for i in range(len(prof) - 1):
        if prof[i][:2] == prof[i + 1][:2]: continue
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        I += [(a, c, d), (a, d, b)]
    side = fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, mat))
    cz, cy = fan_center if fan_center else np.mean(poly, 0)
    caps = []
    for x, nx in ((0, -1), (L, 1)):
        cp = [(x, cy, cz)] + [(x, y, z) for z, y in poly]
        ci = [(0, 1 + i, 1 + (i + 1) % len(poly)) for i in range(len(poly))]
        caps.append(fix_winding(Mesh(cp, np.tile((nx, 0, 0), (len(cp), 1)), np.zeros((len(cp), 2)), ci, mat)))
    m = merge([side] + caps); box_uv(m, 0); return m

def world_uv(meshes, grain=1):
    """Metric box UVs in the shared frame of the meshes. grain=1: on vertical faces U runs
    horizontally and V up the wall (coursed stone, plaster); top faces get U=x, V=z."""
    for m in meshes: box_uv(m, grain)
    return meshes

# =================================================================== FURNITURE
def coffee_table(q):
    W, Dp, H, th = 1.3, 0.65, 0.40, 0.035; y0 = H - th
    prof = Lq(q, [(-0.03, y0 + .001), (-0.002, y0 + .005), (0, y0 + .012), (0, H - .008), (-.0012, H - .0028), (-.004, H)],
              [(-0.03, y0 + .001), (0, y0 + .011), (0, H - .006), (-.004, H)], [(0, y0), (0, H)])
    ms = [slab(outline_super(W, Dp, 4.0, Lq(q, 64, 40, 20)), prof, "M_Walnut", grain=0)]
    hulls = [hull_box(0, y0 + th / 2, 0, W, th, Dp)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += leg((sx * .47, y0 + .005, sz * .19), (sx * .52, 0, sz * .225), .021, .013, Lq(q, 12, 8, 5), ferrule=Lq(q, .035, .035, 0))
            hulls.append(hull_box(sx * .495, y0 / 2, sz * .207, .05, y0, .05))
    return ms, hulls

def side_table(q):
    R, H, th = 0.25, 0.58, 0.025; y0 = H - th; n = Lq(q, 48, 32, 16)
    ms = [slab(outline_circle(R, n), Lq(q, [(-0.02, y0), (0, y0 + .006), (0, H - .005), (-.003, H)], [(0, y0), (0, H - .004), (-.003, H)], [(0, y0), (0, H)]), "M_Walnut"),
          slab(outline_circle(0.205, n), [(-.002, .2), (0, .203), (0, .215), (-.002, .218)] if q < 2 else [(0, .2), (0, .218)], "M_Walnut")]
    for k in range(3):
        a = D(90 + 120 * k); c, s = math.cos(a), math.sin(a)
        ms += leg((.15 * c, y0 + .004, .15 * s), (.215 * c, 0, .215 * s), .018, .011, Lq(q, 10, 7, 5), ferrule=Lq(q, .03, .03, 0))
    return ms, [hull_prism(0, 0, .235, .25, 0, H, 12)]

def console_table(q):
    W, Dp, H = 1.8, 0.35, 0.72; sg = Lq(q, 2, 1, 0); r = Lq(q, .004, .003, 0)
    wb = lambda w, h, d, x, y, z, g=0, mat="M_Walnut", rr=None: put(rbox(w, h, d, r if rr is None else rr, sg, mat, grain=g), T(x, y, z))
    ms = [wb(W, .03, Dp, 0, H - .03, 0),
          wb(W - .1, .07, .02, 0, H - .1, Dp / 2 - .035), wb(W - .1, .07, .02, 0, H - .1, -(Dp / 2 - .035)),
          wb(.02, .07, Dp - .1, W / 2 - .05, H - .1, 0, 2), wb(.02, .07, Dp - .1, -(W / 2 - .05), H - .1, 0, 2),
          wb(W - .12, .018, Dp - .08, 0, .16, 0)]
    for x in (-.42, .42):
        ms.append(wb(.5, .058, .012, x, H - .096, Dp / 2 - .025 + .006))
        if q < 2: ms.append(sphere(.011, Lq(q, 12, 8), Lq(q, 6, 4), "M_Brass", (x, H - .067, Dp / 2 + .0)))
    hulls = [hull_box(0, H - .015, 0, W, .03, Dp), hull_box(0, .169, 0, W - .12, .018, Dp - .08)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += leg((sx * (W / 2 - .05), H - .03, sz * (Dp / 2 - .035)), (sx * (W / 2 - .035), 0, sz * (Dp / 2 - .028)), .02, .013, 8, shape=OCT if q < 2 else None)
            hulls.append(hull_box(sx * (W / 2 - .043), (H - .03) / 2, sz * (Dp / 2 - .03), .045, H - .03, .045))
    return ms, hulls

def sofa(q):
    sg, cw = Lq(q, 2, 1, 1), 1.88 / 3
    ms = [put(rbox(1.9, .19, .9, .02, sg, "M_WoolTeal", div=(Lq(q, 4, 2, 0), 0, Lq(q, 2, 1, 0))), T(0, .12, 0))]
    for sx in (-1, 1):
        ms.append(put(rbox(.16, .48, .9, .035, Lq(q, 3, 2, 1), "M_WoolTeal", div=(0, Lq(q, 2, 1, 0), Lq(q, 3, 1, 0))), T(sx * 1.02, .12, 0)))
        for sz in (-1, 1):
            ms += leg((sx * 1.0, .125, sz * .36), (sx * 1.03, 0, sz * .39), .02, .013, Lq(q, 10, 7, 5), ferrule=Lq(q, .025, .025, 0))
    ms.append(put(rbox(1.88, .36, .16, .03, sg, "M_WoolTeal", div=(Lq(q, 4, 2, 0), Lq(q, 1, 0, 0), 0)), T(0, .31, -.37)))
    a = D(-12)
    for i in (-1, 0, 1):
        ms.append(put(rbox(.62, .12, .74, .035, Lq(q, 2, 2, 1), "M_WoolTeal", div=(Lq(q, 4, 2, 0), 0, Lq(q, 5, 2, 0)), bulge=Lq(q, .012, .012, 0)), T(i * cw, .31, .08)))
        ms.append(put(rbox(.62, .38, .17, .05, Lq(q, 2, 2, 1), "M_WoolTeal", div=(Lq(q, 4, 2, 0), Lq(q, 4, 2, 0), 0), bulge=Lq(q, .02, .02, 0), bulge_axis=2, center=True),
                      T(i * cw, .62, -.246), Rx(a)))
    hulls = [hull_box(0, .215, 0, 1.88, .43, .9), hull_box(0, .555, -.30, 1.88, .49, .30)] + [hull_box(sx * 1.02, .30, 0, .16, .60, .9) for sx in (-1, 1)]
    return ms, hulls

def lounge_chair(q):
    seg = Lq(q, 10, 8, 6); ms = []
    for sx in (-1, 1):
        x = sx * .39
        path = chaikin([(x, 0, .37), (x, .56, .335), (x, .615, .30), (x, .62, -.16), (x, .55, -.22), (x, 0, -.38)], Lq(q, 3, 2, 1))
        rad = .013 + .008 * np.clip(path[:, 1] / .6, 0, 1)
        ms.append(tube(path, rad, seg, "M_Walnut", shape=OCT if q < 2 else None))
        ms.append(put(rbox(.075, .022, .5, .008, Lq(q, 2, 1, 0), "M_Walnut", grain=2), T(x, .62, .05)))
        ms.append(tube([(sx * .33, .30, -.27), (sx * .33, .85, -.42)], [.017, .014], seg, "M_Walnut"))
    ms.append(tube([(-.39, .31, .30), (.39, .31, .30)], .016, seg, "M_Walnut"))
    ms.append(tube([(-.39, .29, -.285), (.39, .29, -.285)], .016, seg, "M_Walnut"))
    ms.append(tube([(-.34, .84, -.415), (.34, .84, -.415)], .015, seg, "M_Walnut"))
    ms.append(put(rbox(.74, .11, .6, .035, Lq(q, 2, 2, 1), "M_LeatherCognac", div=(Lq(q, 4, 2, 0), 0, Lq(q, 4, 2, 0)), bulge=Lq(q, .01, .01, 0), center=True),
                  T(0, .35, .02), Rx(D(-4))))
    ms.append(put(rbox(.64, .5, .1, .04, Lq(q, 2, 2, 1), "M_LeatherCognac", div=(Lq(q, 4, 2, 0), Lq(q, 4, 2, 0), 0), bulge=Lq(q, .015, .015, 0), bulge_axis=2, center=True),
                  T(0, .62, -.30), Rx(D(-16))))
    hulls = [hull_box(0, .22, 0, .76, .44, .78), hull_box(0, .62, -.36, .70, .46, .14)] + [hull_box(sx * .39, .315, 0, .05, .63, .76) for sx in (-1, 1)]
    return ms, hulls

def media_builtin(q):
    sg = Lq(q, 2, 1, 0); r = Lq(q, .003, .003, 0)
    wb = lambda w, h, d, x, y, z, g=0, mat="M_Walnut": put(rbox(w, h, d, r, sg, mat, grain=g), T(x, y, z))
    ms = [wb(.025, 2.2, .45, -.8125, 0, 0, 1), wb(.025, 2.2, .45, .8125, 0, 0, 1), wb(1.6, .025, .45, 0, 2.175, 0),
          put(box(1.6, .08, .40, "M_PaintBlack"), T(0, 0, -.025)), wb(1.6, .02, .45, 0, .08, 0), wb(1.6, .025, .45, 0, .6, 0),
          wb(1.6, .025, .42, 0, 1.575, -.015), wb(1.6, .025, .42, 0, 1.875, -.015), wb(1.6, 2.095, .012, 0, .08, -.219, 1)]
    for i in range(4):
        x = -.6 + .4 * i
        ms.append(wb(.395, .495, .02, x, .102, .215, 1))
        ms.append(put(rbox(.14, .012, .016, Lq(q, .004, .003, 0), Lq(q, 2, 1, 0), "M_Brass"), T(x, .549, .233)))
    hulls = [hull_box(0, .3125, 0, 1.65, .625, .45), hull_box(-.8125, 1.1, 0, .025, 2.2, .45), hull_box(.8125, 1.1, 0, .025, 2.2, .45),
             hull_box(0, 1.5875, -.015, 1.6, .025, .42), hull_box(0, 1.8875, -.015, 1.6, .025, .42), hull_box(0, 2.1875, 0, 1.6, .025, .45),
             hull_box(0, 1.1, -.219, 1.6, 2.2, .012)]
    return ms, hulls

def hearth_bench(q):
    ms = [put(rbox(2.4, .30, .45, .006, Lq(q, 2, 1, 0), "M_Limestone"), T(0, .08, 0)), put(box(2.3, .08, .37, "M_PaintBlack"), T(0, 0, -.04))]
    return ms, [hull_box(0, .19, 0, 2.4, .38, .45)]

def fireplace_breast(q):
    H = 2.42; st = "M_LimestoneBlocks"
    stone = [put(box(.4, H, .30, st), T(-.65, 0, 0)), put(box(.4, H, .30, st), T(.65, 0, 0)),
             put(box(.9, H - .67, .30, st), T(0, .67, 0)), put(box(.9, .17, .30, st), T(0, 0, 0))]
    world_uv(stone)
    pb = "M_PaintBlack"
    liner = [put(box(.9, .5, .01, pb), T(0, .17, -.105)), put(box(.006, .5, .25, pb), T(-.447, .17, .025)), put(box(.006, .5, .25, pb), T(.447, .17, .025)),
             put(box(.9, .006, .25, pb), T(0, .664, .025)), put(box(.9, .006, .25, pb), T(0, .17, .025))]
    fr = Lq(q, .003, .003, 0); fs = Lq(q, 1, 1, 0)
    frame = [put(rbox(.96, .03, .012, fr, fs, "M_BlackSteel"), T(0, .665, .156)), put(rbox(.96, .03, .012, fr, fs, "M_BlackSteel"), T(0, .14, .156)),
             put(rbox(.03, .555, .012, fr, fs, "M_BlackSteel"), T(-.465, .14, .156)), put(rbox(.03, .555, .012, fr, fs, "M_BlackSteel"), T(.465, .14, .156))]
    glass = [vquad(.9, .5, "M_Glass", (0, .42, .14), uv01=False)]
    return stone + liner + frame + glass, [hull_box(0, H / 2, 0, 1.7, H, .30)]

def fireplace_fire(q):
    ms = [put(rbox(.84, .03, .2, .008, 1, "M_Embers", div=(2, 0, 1)), T(0, 0, 0))]
    em = ms[0]; em.UV = np.c_[em.P[:, 0] / .84 + .5, em.P[:, 2] / .2 + .5]
    ms.append(vquad(.82, .36, "M_Fire", (0, .195, 0)))
    for a in (-25, 25):
        ms.append(put(vquad(.6, .3, "M_Fire", (0, 0, 0)), T(a / 250, .165, .01), Ry(D(a))))
    return ms, []

def tv55(q):
    ms = [put(rbox(1.232, .71, .025, Lq(q, .004, .003, 0), Lq(q, 2, 1, 0), "M_PlasticBlack"), T(0, .695, .02)),
          put(box(.4, .3, .02, "M_BlackSteel"), T(0, .9, .01)), vquad(1.21, .69, "M_TVScreen", (0, 1.05, .0452))]
    return ms, [hull_box(0, 1.05, .0225, 1.232, .71, .045)]

def rug(q):
    W, L = 2.74, 3.66
    prof = Lq(q, [(-.004, 0), (0, .002), (0, .009), (-.004, .012)], [(0, 0), (0, .012)])
    m = slab(outline_rrect(W, L, .015, Lq(q, 3, 2, 1)), prof, "M_Rug")
    m.UV = np.c_[m.P[:, 0] / W + .5, m.P[:, 2] / L + .5]
    return [m], [hull_box(0, .006, 0, W, .012, L)]

# =================================================================== LIGHTING
def reading_lamp(q):
    seg = Lq(q, 24, 16, 8)
    base = Prof(0, 0).line(.135, 0).arc(.135, .01, .01, -90, 90, Lq(q, 4, 2, 1)).line(.03, .02).line(.016, .04).line(0, .04).pts()
    ms = [lathe(base, seg, "M_BlackSteel"), tube([(0, .03, 0), (0, 1.35, 0)], .011, Lq(q, 10, 8, 6), "M_BlackSteel"),
          sphere(.018, Lq(q, 12, 8, 6), Lq(q, 6, 4, 3), "M_Brass", (0, 1.35, 0))]
    arm = chaikin([(0, 1.35, 0), (0, 1.56, .04), (0, 1.60, .24), (0, 1.48, .26)], Lq(q, 3, 2, 1))
    ms.append(tube(arm, .0075, Lq(q, 8, 6, 4), "M_Brass"))
    sc = (0, 0, .26)
    ms.append(put(lathe([(.016, 1.43), (.016, 1.48)], Lq(q, 12, 8, 6), "M_Brass"), T(*sc)))
    ms.append(sphere(.03, Lq(q, 12, 8, 6), Lq(q, 8, 5, 3), "M_BulbOn", (0, 1.40, .26)))
    ms.append(put(lathe([(.17, 1.33), (.17, 1.55)], Lq(q, 32, 20, 12), "M_LinenShade"), T(*sc)))
    if q < 2:
        for y in (1.33, 1.55): ms.append(put(torus_ring(.17, .003, y, Lq(q, 32, 20), "M_Brass", 4), T(*sc)))
        for k in range(3):
            a = D(90 + 120 * k); ms.append(tube([(0, 1.48, .26), (.168 * math.cos(a), 1.55, .26 + .168 * math.sin(a))], .0022, 4, "M_Brass"))
    return ms, [hull_prism(0, 0, .145, .145, 0, .03), hull_box(0, .7, 0, .03, 1.4, .03), hull_prism(0, .26, .17, .17, 1.33, 1.6)]

def table_lamp(mat):
    def build(q):
        seg = Lq(q, 28, 16, 10); n = Lq(q, 8, 5, 3)
        body = Prof(0, 0).line(.055, 0).bez((.09, .02), (.128, .09), (.122, .17), n).bez((.116, .25), (.045, .27), (.032, .31), n).line(.038, .322).line(0, .326).pts()
        ms = [lathe(body, seg, mat), tube([(0, .32, 0), (0, .40, 0)], .012, Lq(q, 10, 8, 6), "M_Brass"),
              lathe([(.017, .40), (.017, .45), (0, .45)], Lq(q, 12, 8, 6), "M_Brass"),
              sphere(.028, Lq(q, 12, 8, 6), Lq(q, 8, 5, 3), "M_BulbOn", (0, .47, 0)),
              lathe([(.19, .36), (.15, .60)], Lq(q, 32, 20, 12), "M_LinenShade")]
        if q < 2:
            ms += [torus_ring(.19, .003, .36, Lq(q, 32, 20), "M_Brass", 4), torus_ring(.15, .003, .60, Lq(q, 32, 20), "M_Brass", 4)]
            for k in range(3):
                a = D(90 + 120 * k); ms.append(tube([(0, .45, 0), (.148 * math.cos(a), .60, .148 * math.sin(a))], .0022, 4, "M_Brass"))
        return ms, [hull_prism(0, 0, .125, .125, 0, .33), hull_prism(0, 0, .19, .15, .36, .60)]
    return build

def sputnik(q):
    seg = Lq(q, 10, 8, 6)
    ms = [lathe([(0, -.02), (.06, -.02), (.06, -.012), (.05, 0), (0, 0)], Lq(q, 24, 16, 10), "M_Brass"),
          tube([(0, -.02, 0), (0, -.40, 0)], .006, seg, "M_Brass"), sphere(.05, Lq(q, 16, 12, 8), Lq(q, 10, 7, 5), "M_Brass", (0, -.42, 0))]
    gold = math.pi * (3 - math.sqrt(5)); dirs = []
    for k in range(16):
        y = 1 - 2 * (k + .5) / 16; r = math.sqrt(1 - y * y); a = gold * k
        if y < .8: dirs.append(np.array((r * math.cos(a), y, r * math.sin(a))))
    hub = np.array((0, -.42, 0))
    for d in dirs[:12]:
        p0, p1 = hub + d * .045, hub + d * .30
        ms.append(tube([p0, p1], .0045, Lq(q, 6, 5, 4), "M_Brass"))
        ms.append(tube([p1, hub + d * .325], .012, Lq(q, 10, 8, 5), "M_Brass"))
        ms.append(sphere(.022, Lq(q, 10, 8, 5), Lq(q, 6, 5, 3), "M_BulbOn", tuple(hub + d * .345)))
    return ms, [hull_box(0, -.42, 0, .74, .74, .74)]

# =================================================================== DECOR
def fiddle_leaf(q):
    rng = np.random.default_rng(7); seg = Lq(q, 24, 16, 10)
    pot = Prof(0, 0).line(.16, 0).bez((.175, .12), (.2, .3), (.205, .4), Lq(q, 6, 4, 2)).line(.19, .4).line(.186, .36).pts()
    ms = [lathe(pot, seg, "M_CeramicMatteWhite"), lathe([(.186, .36), (0, .36)], seg, "M_Soil")]
    trunk = chaikin([(0, .34, 0), (.02, .8, .01), (-.01, 1.2, .03), (.02, 1.5, 0)], 2)
    br = [chaikin([(0, .95, 0), (.12, 1.12, .04), (.25, 1.35, .08)], 2), chaikin([(0, 1.1, 0), (-.1, 1.25, -.05), (-.22, 1.45, -.1)], 2)]
    ms.append(tube(trunk, np.linspace(.022, .01, len(trunk)), Lq(q, 8, 6, 4), "M_Bark"))
    for b in br: ms.append(tube(b, np.linspace(.011, .006, len(b)), Lq(q, 6, 5, 4), "M_Bark"))
    nu, nv = Lq(q, 4, 2, 1), Lq(q, 6, 4, 2)
    vs = np.linspace(0, 1, 200); sh = vs ** .55 * (1 - vs ** 3.2) ** .6; sh /= sh.max()
    def leaf(Lg, Wd):
        P, UV = [], []
        for i in range(nv + 1):
            v = i / nv; hw = max(Wd / 2 * np.interp(v, vs, sh), .003)
            for j in range(nu + 1):
                u = j / nu; x = (u - .5) * 2 * hw * (1 + .04 * math.sin(v * 18) * abs(u - .5) * 2)
                z = .12 * hw * ((u - .5) * 2) ** 2 - .18 * Lg * v ** 2
                P.append((x, v * Lg, z)); UV.append((u, 1 - v))
        I = []
        for i in range(nv):
            for j in range(nu):
                a, b, c, d = i * (nu + 1) + j, i * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j, (i + 1) * (nu + 1) + j + 1
                I += [(a, b, d), (a, d, c)]
        m = Mesh(P, np.tile((0, 0, 1), (len(P), 1)), UV, I, "M_Leaf"); weld_normals(m)
        if m.N[:, 2].mean() < 0: m.N = -m.N
        return m
    stems = [trunk[len(trunk) // 3:]] + [b[len(b) // 3:] for b in br]
    count = Lq(q, 48, 48, 30); k = 0; leaves = []
    for si, st in enumerate(stems):
        nst = count // 2 if si == 0 else count // 4
        for t in np.linspace(0.05, 1, nst):
            p = st[min(int(t * (len(st) - 1)), len(st) - 1)]
            Lg = rng.uniform(.22, .32) * (1.25 if q == 2 else 1); yaw = k * 2.39996 + rng.normal(0, .2); pitch = D(rng.uniform(35, 70) - 15 * t)
            leaves.append(put(leaf(Lg, Lg * .62), T(*p), Ry(yaw), Rx(pitch), Rz(rng.normal(0, .15)))); k += 1
    ms += leaves
    return ms, [hull_prism(0, 0, .17, .205, 0, .4), hull_box(0, .9, 0, .06, 1.1, .06)]

ATLAS_T = 682 / 2048; ATLAS_I = 674 / 2048; ATLAS_O = 4 / 2048
def art_uv(tile, aspect):
    c, r = tile % 3, tile // 3; u0, v0, s = c * ATLAS_T + ATLAS_O, r * ATLAS_T + ATLAS_O, ATLAS_I
    if aspect < 1: du, dv = s * aspect, s
    else: du, dv = s, s / aspect
    return u0 + (s - du) / 2, v0 + (s - dv) / 2, du, dv

def art_plane(w, h, tile, c, mat="M_Art"):
    m = vquad(w, h, mat, c); u0, v0, du, dv = art_uv(tile, w / h)
    m.UV = np.c_[u0 + m.UV[:, 0] * du, v0 + m.UV[:, 1] * dv]; return m

def picture_frame(w, h, cx, cy, fmat, tile, mat_border, q, face=.025, depth=.03):
    r = Lq(q, .002, .002, 0); sg = Lq(q, 1, 1, 0); z = depth / 2
    bar = lambda bw, bh, x, y: put(rbox(bw, bh, depth, r, sg, fmat, grain=0 if bw > bh else 1, center=True), T(cx + x, cy + y, z))
    ms = [bar(w, face, 0, h / 2 - face / 2), bar(w, face, 0, -h / 2 + face / 2), bar(face, h - 2 * face, -w / 2 + face / 2, 0), bar(face, h - 2 * face, w / 2 - face / 2, 0)]
    iw, ih = w - 2 * face, h - 2 * face
    ms.append(vquad(iw, ih, "M_MatBoard", (cx, cy, depth - .012), uv01=False))
    ms.append(art_plane(iw - 2 * mat_border, ih - 2 * mat_border, tile, (cx, cy, depth - .011)))
    return ms

def gallery_wall(q):
    cy = 1.45; ms = []
    for (w, h, x, y, fm, tile, mb) in ((.6, .8, 0, 0, "M_Walnut", 7, .06), (.4, .5, -.56, .15, "M_PaintBlack", 0, .04), (.4, .3, -.56, -.30, "M_Walnut", 3, .035),
                                       (.45, .35, .585, .225, "M_PaintBlack", 1, .04), (.45, .45, .585, -.25, "M_Walnut", 2, .04)):
        ms += picture_frame(w, h, x, cy + y, fm, tile, mb, q)
    return ms, [hull_box(0, cy - .0375, .015, 1.62, .875, .03)]

def picture_frame_tabletop(q):
    ms = picture_frame(.13, .18, 0, .09, "M_Walnut", 6, .012, q, face=.015, depth=.014)
    ms.append(put(box(.03, .16, .004, "M_Walnut"), T(0, 0, -.004), Rx(D(-22))))
    ms = [put(m, T(0, .003, 0), Rx(D(-12))) for m in ms]
    lo = min(m.P[:, 1].min() for m in ms); ms = [put(m, T(0, -lo, 0)) for m in ms]
    return ms, [hull_box(0, .09, 0, .13, .18, .06)]

# books ------------------------------------------------------------
BOOK = {"A": (.025, .23, .15), "B": (.035, .25, .17), "C": (.02, .20, .13), "D": (.03, .28, .21)}
def book_mesh(t, h, d, col):
    m = box(t, h, d, "M_Books"); uv = np.zeros((len(m.P), 2)); cu = col / 8
    for i, (p, n) in enumerate(zip(m.P, m.N)):
        x, y, z = p; fx, fy, fz = x / t + .5, y / h, z / d + .5
        if n[2] > .5: uv[i] = (cu + (.06 + .88 * fx) / 8, .5 * (1 - fy))
        elif abs(n[0]) > .5: uv[i] = (cu + (.05 + .9 * fz) / 8, .5 + .25 * (1 - fy))
        elif abs(n[1]) > .5: uv[i] = (.02 + .1 * fz, .77 + .21 * fx)
        else: uv[i] = (.05 + .9 * fy, .77 + .21 * fx)
    m.UV = uv; return m

def book_single(key, col):
    def build(q):
        t, h, d = BOOK[key]; return [put(book_mesh(t, h, d, col), T(0, 0, -d / 2))], [hull_box(0, h / 2, -d / 2, t, h, d)]
    return build

def book_row(length, seed):
    def build(q):
        rng = np.random.default_rng(seed); x = -length / 2; ms = []; keys = list(BOOK)
        while True:
            t, h, d = BOOK[keys[rng.integers(0, 4)]]; s = rng.uniform(.94, 1.06); t, h, d = t * s, h * s, d * s
            if x + t > length / 2 - .06: break
            ms.append(put(book_mesh(t, h, d, int(rng.integers(0, 8))), T(x + t / 2, 0, -d / 2))); x += t + rng.uniform(0, .002)
        t, h, d = BOOK["B"]; a = D(14); px = x + t * math.cos(a) + h * math.sin(a)
        ms.append(put(book_mesh(t, h, d, int(rng.integers(0, 8))), T(px, 0, -d / 2), Rz(a), T(-t / 2, 0, 0)))
        return ms, [hull_box(0, .14, -.105, length, .28, .21)]
    return build

def book_stack(q):
    rng = np.random.default_rng(3); y = 0; ms = []
    for key, col in (("D", 4), ("B", 1), ("A", 6)):
        t, h, d = BOOK[key]
        ms.append(put(book_mesh(t, h, d, col), T(0, y + t / 2, 0), Ry(D(rng.normal(0, 8))), Rz(D(90)), T(0, -h / 2, 0))); y += t
    return ms, [hull_box(0, y / 2, 0, .29, y, .22)]

# =================================================================== SOFT GOODS
def pillow(w, h, mat):
    """Sewn cushion: two puffed panels meeting at a knife-edge seam, concave pinched edges,
    dog-eared corners. Upright, front faces +Z, origin bottom centre."""
    T0 = .34 * min(w, h) / 2
    def build(q):
        n = Lq(q, 18, 10, 6)
        g = np.linspace(-1, 1, n + 1); u, v = np.meshgrid(g, g, indexing="ij"); u = u.ravel(); v = v.ravel()
        x = w / 2 * u * (1 - .07 * (1 - v * v)); y = h / 2 * v * (1 - .07 * (1 - u * u))
        f = np.clip(1 - u * u, 0, 1) ** .6 * np.clip(1 - v * v, 0, 1) ** .6
        z = T0 * f * (1 + .04 * np.sin(u * 5.1 + v * 3.7))
        y = y + h / 2 - .012 * (u * u) * (1 + v) * .5  # slight sag under its own weight
        P = np.c_[x, y, z]; UV = np.c_[x, y]
        I = []
        for i in range(n):
            for j in range(n):
                a = i * (n + 1) + j; b = a + 1; c = a + n + 1; d = c + 1
                I += [(a, c, d), (a, d, b)]
        I = np.array(I, np.int32)
        front = Mesh(P, np.tile((0, 0, 1.0), (len(P), 1)), UV, I, mat)
        t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        if fn[:, 2].sum() < 0: front.I = I[:, ::-1].copy()
        back = front.xf(S(1, 1, -1))
        m = weld_normals(merge([front, back]))
        m.P[:, 1] -= m.P[:, 1].min()
        return [m], [hull_box(0, h / 2, 0, w, h, 2 * T0)]
    return build

def throw_folded(q):
    ms = []
    for i in range(3):
        ms.append(put(rbox(.5, .022, .35, .01, Lq(q, 2, 1, 1), "M_KnitOat", div=(Lq(q, 4, 2, 0), 0, Lq(q, 3, 2, 0)), bulge=Lq(q, .004, .004, 0)),
                      T(i * .004, i * .021, -i * .003), Ry(D(i * 1.5))))
    return ms, [hull_box(0, .035, 0, .5, .07, .35)]

def throw_draped(q):
    """Authored in Sofa_3Seat space: place with the sofa's transform."""
    xs = chaikin([(.78, .445), (.90, .462), (.932, .52), (.948, .605), (.975, .642), (1.02, .652), (1.068, .642), (1.104, .60), (1.116, .45), (1.122, .24)], 2)
    nu = Lq(q, 28, 16, 8); nv = Lq(q, 18, 10, 5)
    sL = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xs, axis=0), axis=1))]
    ss_ = np.linspace(0, sL[-1], nu + 1); px = np.interp(ss_, sL, xs[:, 0]); py = np.interp(ss_, sL, xs[:, 1])
    tx = np.gradient(px); ty = np.gradient(py); nn = np.c_[ty, -tx]; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    hang = np.clip(np.abs(ss_ - ss_[np.argmax(py)]) / .3, 0, 1)
    P, UV, I = [], [], []
    for i in range(nu + 1):
        for j in range(nv + 1):
            z = -.08 + .52 * j / nv; amp = .004 + .014 * hang[i]
            off = amp * math.sin(z * 26 + i * .2)
            P.append((px[i] + nn[i, 0] * off, py[i] + nn[i, 1] * off, z)); UV.append((ss_[i], z))
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = i * (nv + 1) + j, i * (nv + 1) + j + 1, (i + 1) * (nv + 1) + j, (i + 1) * (nv + 1) + j + 1
            I += [(a, b, d), (a, d, c)]
    m = Mesh(P, np.zeros((len(P), 3)), UV, I, "M_KnitOat"); m.N[:] = (0, 1, 0); weld_normals(m)
    out = np.c_[m.P[:, 0] - 1.02, m.P[:, 1] - .45, np.zeros(len(m.P))]
    if np.einsum("ij,ij->i", m.N, out).mean() < 0: m = m.flip()
    return [m], []

# =================================================================== SMALL PROPS
def mug(coffee):
    def build(q):
        seg = Lq(q, 24, 16, 10)
        body = Prof(0, 0).line(.036, 0).line(.041, .006).line(.043, .092).arc(.0405, .092, .0025, 0, 180, Lq(q, 4, 2, 1)).line(.038, .012).line(0, .012).pts()
        ms = [lathe(body, seg, "M_CeramicWhite")]
        h = [(.040 + .026 * math.cos(a), .052 + .03 * math.sin(a), 0) for a in np.linspace(D(-80), D(80), Lq(q, 10, 6, 4))]
        ms.append(tube(h, .007, Lq(q, 8, 6, 4), "M_CeramicWhite", shape=[(math.cos(t), .6 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]))
        if coffee: ms.append(lathe([(.0379, .068), (0, .068)], seg, "M_Coffee"))
        return ms, [hull_prism(0, 0, .043, .043, 0, .095, 8)]
    return build

def bud_vase(q):
    n = Lq(q, 6, 4, 2)
    p = Prof(0, 0).line(.03, 0).bez((.05, .03), (.056, .09), (.036, .13), n).bez((.016, .16), (.011, .19), (.016, .2), n).line(.011, .2).line(.009, .17).line(0, .17).pts()
    return [lathe(p, Lq(q, 24, 14, 8), "M_CeramicTeal")], [hull_prism(0, 0, .05, .02, 0, .2, 8)]

def bowl(q):
    n = Lq(q, 6, 4, 2)
    p = Prof(0, 0).line(.05, 0).bez((.09, .004), (.118, .03), (.12, .068), n).arc(.1165, .068, .0035, 0, 180, Lq(q, 3, 2, 1)).bez((.11, .03), (.08, .01), (.045, .008), n).line(0, .008).pts()
    return [lathe(p, Lq(q, 32, 18, 10), "M_CeramicOchre")], [hull_prism(0, 0, .06, .12, 0, .072, 10)]

def candle(q):
    seg = Lq(q, 20, 12, 8)
    hold = [(0, 0), (.045, 0), (.045, .006), (.02, .012), (.02, .05), (.034, .05), (.034, .056), (0, .056)]
    wax = [(.03, .056), (.03, .17), (.026, .168), (0, .165)]
    ms = [lathe(hold, seg, "M_Brass"), lathe(wax, seg, "M_Wax"), tube([(0, .165, 0), (.001, .18, 0)], .0012, 4, "M_PlasticBlack")]
    return ms, [hull_prism(0, 0, .045, .03, 0, .17, 8)]

def record_player(q):
    seg = Lq(q, 40, 24, 12)
    ms = [put(rbox(.42, .09, .34, .012, Lq(q, 2, 1, 0), "M_Walnut"), T(0, .012, 0))]
    for sx in (-1, 1):
        for sz in (-1, 1): ms.append(put(lathe([(0, 0), (.018, 0), (.018, .012), (0, .012)], 10, "M_PlasticBlack"), T(sx * .17, 0, sz * .13)))
    pc = (-.04, 0, 0)
    ms += [put(lathe([(0, .102), (.15, .102), (.15, .115), (0, .115)], seg, "M_Aluminium"), T(*pc)),
           put(lathe([(.1505, .115), (.1505, .117), (0, .117)], seg, "M_Vinyl"), T(*pc))]
    lab = put(lathe([(.05, .1172), (0, .1172)], Lq(q, 24, 16, 8), "M_Art"), T(*pc))
    u0, v0, du, dv = art_uv(8, 1); lab.UV = np.c_[u0 + (lab.P[:, 0] + .04 + .05) / .1 * du, v0 + (lab.P[:, 2] + .05) / .1 * dv]
    ms += [lab, put(lathe([(.003, .117), (.003, .132), (0, .132)], 8, "M_Aluminium"), T(*pc)),
           lathe([(.02, .102), (.02, .135), (0, .135)], 12, "M_Aluminium")]
    ms[-1] = put(ms[-1], T(.15, 0, -.11))
    arm = chaikin([(.15, .135, -.11), (.10, .136, .05), (.05, .13, .10)], 2)
    ms += [tube(arm, .004, 6, "M_Aluminium"), put(rbox(.02, .006, .035, .002, 1, "M_PlasticBlack", center=True), T(.045, .127, .112), Ry(D(-35))),
           tube([(.153, .135, -.125), (.158, .135, -.16)], .012, 10, "M_BlackSteel")]
    return ms, [hull_box(0, .066, 0, .42, .132, .34)]

def record_sleeve(q):
    m = box(.315, .004, .315, "M_Art"); u0, v0, du, dv = art_uv(5, 1)
    m.UV = np.c_[u0 + (m.P[:, 0] / .315 + .5) * du, v0 + (m.P[:, 2] / .315 + .5) * dv]
    return [m], [hull_box(0, .002, 0, .315, .004, .315)]

def remote(q):
    ms = [put(rbox(.05, .018, .17, .008, Lq(q, 2, 1, 0), "M_PlasticBlack"), T(0, 0, 0))]
    if q < 2:
        for i in range(3):
            for j in range(2): ms.append(put(rbox(.011, .003, .011, .002, 1, "M_PlasticWarmWhite"), T(-.012 + .024 * j, .0175, .03 - .025 * i)))
        ms.append(put(rbox(.016, .003, .016, .004, 1, "M_PlasticWarmWhite"), T(0, .0175, .06)))
    return ms, [hull_box(0, .009, 0, .05, .018, .17)]

def magazine(q):
    ms = [box(.21, .006, .28, "M_Paper")]
    c = put(grid(.208, .278, 1, 1, "M_Art", uv01=True), T(0, .0061, 0)); u0, v0, du, dv = art_uv(4, .21 / .28)
    c.UV = np.c_[u0 + c.UV[:, 0] * du, v0 + c.UV[:, 1] * dv]; ms.append(c)
    return ms, [hull_box(0, .003, 0, .21, .006, .28)]

# =================================================================== ROOM SHELL KIT
WALL_H, WALL_T = 2.8, 0.15
def wall_piece(W, opening=None):
    def build(q):
        def b(x0, x1, y0, y1):
            return put(box(x1 - x0, y1 - y0, WALL_T, "M_Plaster"), T((x0 + x1) / 2, y0, -WALL_T / 2))
        if opening is None: ms = [b(0, W, 0, WALL_H)]
        else:
            x0, x1, y0, y1 = opening; ms = [b(0, x0, 0, WALL_H), b(x1, W, 0, WALL_H), b(x0, x1, y1, WALL_H)]
            if y0 > 0: ms.append(b(x0, x1, 0, y0))
        world_uv(ms)
        hulls = [hull_box((m.P[:, 0].min() + m.P[:, 0].max()) / 2, (m.P[:, 1].min() + m.P[:, 1].max()) / 2, -WALL_T / 2,
                          m.P[:, 0].max() - m.P[:, 0].min(), m.P[:, 1].max() - m.P[:, 1].min(), WALL_T) for m in ms]
        return ms, hulls
    return build

def casing(x0, x1, y0, y1, z, face_sign, w=.07, t=.015, sill=False):
    zc = z + face_sign * t / 2; tp = "M_TrimPaint"; ms = []
    ms.append(put(box(x1 - x0 + 2 * w, w, t, tp, center=True), T((x0 + x1) / 2, y1 + w / 2, zc)))
    lo = y0 if sill else 0
    for x in (x0 - w / 2, x1 + w / 2): ms.append(put(box(w, y1 - lo, t, tp, center=True), T(x, (y1 + lo) / 2, zc)))
    return ms

def jambs(x0, x1, y0, y1, t=.02, bottom=False):
    tp = "M_TrimPaint"
    ms = [put(box(x1 - x0, t, WALL_T, tp), T((x0 + x1) / 2, y1 - t, -WALL_T / 2)),
          put(box(t, y1 - y0, WALL_T, tp), T(x0 + t / 2, y0, -WALL_T / 2)), put(box(t, y1 - y0, WALL_T, tp), T(x1 - t / 2, y0, -WALL_T / 2))]
    if bottom: ms.append(put(box(x1 - x0, t, WALL_T, tp), T((x0 + x1) / 2, y0, -WALL_T / 2)))
    return ms

def window_unit(x0, x1, y0=.6, y1=2.2, mullion=True):
    def build(q):
        ms = jambs(x0, x1, y0, y1) + casing(x0, x1, y0, y1, 0, 1, sill=True)
        ms.append(put(rbox(x1 - x0 + .2, .025, .07, .004, 1, "M_TrimPaint"), T((x0 + x1) / 2, y0 - .005, .005)))
        ms.append(put(box(x1 - x0, .06, .015, "M_TrimPaint", center=True), T((x0 + x1) / 2, y0 - .04, .0075)))
        zf = -.10; fb = "M_PaintBlack"; f = .045
        ms += [put(box(x1 - x0 - .04, f, .05, fb, center=True), T((x0 + x1) / 2, y1 - .02 - f / 2, zf)),
               put(box(x1 - x0 - .04, f, .05, fb, center=True), T((x0 + x1) / 2, y0 + .02 + f / 2, zf)),
               put(box(f, y1 - y0 - .04, .05, fb, center=True), T(x0 + .02 + f / 2, (y0 + y1) / 2, zf)),
               put(box(f, y1 - y0 - .04, .05, fb, center=True), T(x1 - .02 - f / 2, (y0 + y1) / 2, zf))]
        if mullion: ms.append(put(box(.035, y1 - y0 - .04, .05, fb, center=True), T((x0 + x1) / 2, (y0 + y1) / 2, zf)))
        ms.append(vquad(x1 - x0 - .06, y1 - y0 - .06, "M_Glass", ((x0 + x1) / 2, (y0 + y1) / 2, zf), uv01=False))
        return ms, [hull_box((x0 + x1) / 2, (y0 + y1) / 2, -WALL_T / 2, x1 - x0, y1 - y0, WALL_T)]
    return build

def door_frame(x0, x1, y1):
    def build(q):
        ms = jambs(x0, x1, 0, y1) + casing(x0, x1, 0, y1, 0, 1) + casing(x0, x1, 0, y1, -WALL_T, -1)
        return ms, [hull_box(x0 + .01, y1 / 2, -WALL_T / 2, .02, y1, WALL_T), hull_box(x1 - .01, y1 / 2, -WALL_T / 2, .02, y1, WALL_T)]
    return build

def door_leaf(q):
    """Origin on the hinge axis at the floor; leaf extends toward -X; closed leaf sits in -Z."""
    W, H, t = 1.04, 2.17, .04
    ms = [put(rbox(W, H, t, Lq(q, .003, .003, 0), Lq(q, 2, 1, 0), "M_Walnut", grain=1), T(-W / 2 - .003, .008, -t / 2))]
    for y in (.25, 1.05, 1.9): ms.append(put(box(.006, .1, .03, "M_Brass"), T(0, y, -t / 2)))
    for zs in (1, -1):
        zf = 0 if zs > 0 else -t
        ms.append(put(lathe([(0, 0), (.028, 0), (.028, .008), (0, .01)], Lq(q, 16, 10, 8), "M_Brass"), T(-W + .06, 1.0, zf), Rx(D(90 * zs))))
        ms.append(tube(chaikin([(-W + .06, 1.0, zf + zs * .006), (-W + .06, 1.0, zf + zs * .05), (-W + .19, 1.0, zf + zs * .055)], 2), .008, Lq(q, 8, 6, 4), "M_Brass"))
    return ms, [hull_box(-W / 2 - .003, .008 + H / 2, -t / 2, W, H, t)]

def baseboard(q):
    poly = [(0, 0), (.018, 0), (.018, .12), (.012, .135), (.004, .14), (0, .14)]
    return [prism_x(poly, 1.0, "M_TrimPaint")], [hull_box(.5, .07, .009, 1.0, .14, .018)]

def crown(q):
    arc = [(.08 + .074 * math.cos(a), -.08 + .074 * math.sin(a)) for a in np.linspace(math.pi, math.pi / 2, 8)]
    poly = [(0, -.08), (.006, -.08)] + arc[1:-1] + [(.08, -.006), (.08, 0), (0, 0)]
    return [prism_x(poly, 1.0, "M_TrimPaint", sharp=30, fan_center=(.003, -.003))], []

def floor_tile(q):
    m = put(grid(2, 2, 1, 1, "M_OakFloor"), T(1, 0, 1)); m.UV = m.P[:, [0, 2]].copy()
    return [m], [hull_box(1, -.05, 1, 2, .1, 2)]

def ceiling_tile(q):
    m = put(grid(2, 2, 1, 1, "M_Plaster"), T(1, 0, 1), Rx(D(180)))
    m.UV = m.P[:, [0, 2]].copy(); return [m], []

def light_switch(q):
    ms = [put(rbox(.07, .115, .007, .003, Lq(q, 1, 1, 0), "M_PlasticWarmWhite"), T(0, 1.1425, .0035)),
          put(rbox(.026, .046, .008, .003, Lq(q, 1, 1, 0), "M_PlasticWarmWhite"), T(0, 1.177, .009))]
    return ms, []

def outlet(q):
    ms = [put(rbox(.07, .115, .007, .003, Lq(q, 1, 1, 0), "M_PlasticWarmWhite"), T(0, .2425, .0035))]
    for y in (.275, .325): ms.append(put(lathe([(0, 0), (.017, 0), (.017, .002), (0, .002)], 12, "M_PlasticWarmWhite"), T(0, y, .007), Rx(D(90))))
    return ms, []

# =================================================================== REGISTRY
# id: (builder, category, lods, room placement, description)
REG = {
    "Sofa_3Seat": (sofa, "Furniture", 3, "sofa", "Three-seat mid-century sofa: slate-teal wool, loose seat and back cushions, tapered walnut legs with brass ferrules. 2.2 x 0.9 x 0.8 m, seat 0.43, arm 0.60."),
    "LoungeChair": (lounge_chair, "Furniture", 3, "chairA, chairB", "Walnut-frame lounge chair with cognac leather seat and back cushions. 0.85 cube, seat 0.43, arm 0.63. Used twice (instanced)."),
    "CoffeeTable": (coffee_table, "Furniture", 3, "coffee", "Squircle walnut coffee table, 35 mm top with underside chamfer, four splayed tapered legs with brass ferrules. 1.3 x 0.65 x 0.40 m."),
    "SideTable": (side_table, "Furniture", 3, "side", "Round walnut side table, three splayed legs, lower shelf. 0.5 m dia, 0.58 m tall."),
    "ConsoleTable": (console_table, "Furniture", 3, "console", "Walnut sofa console: two drawer fronts with brass knobs, lower shelf, tapered octagonal legs. 1.8 x 0.35 x 0.72 m."),
    "MediaBuiltin": (media_builtin, "Furniture", 3, "builtin", "Walnut media built-in: four-door base cabinet with brass pulls, TV niche, two open shelves, warm LED strips. 1.65 x 0.45 x 2.2 m."),
    "HearthBench": (hearth_bench, "Architecture", 3, "hearth", "Floating honed-limestone hearth bench on a recessed black plinth. 2.4 x 0.45 x 0.38 m; 2 sit points."),
    "FireplaceBreast": (fireplace_breast, "Architecture", 3, "fire", "Coursed limestone chimney breast with a 0.9 x 0.5 m linear firebox, black liner, steel trim and glass. 1.7 x 0.30 x 2.42 m; sits on the hearth (y = 0.38)."),
    "FireplaceFire": (fireplace_fire, "FX", 1, "fire", "Ember bed plus three crossed unlit flame cards. Origin = firebox floor centre. Swap for a particle system in-engine."),
    "TV_55": (tv55, "Electronics", 3, "tv", "55-inch TV with wall bracket. Wall item: origin on the mount plane at floor level, screen centre at 1.05 m. Screen is its own material (render target)."),
    "Rug_9x12": (rug, "Textiles", 2, "rug", "Ochre wool rug with cream diamond border and rust dash field, 9 x 12 ft (2.74 x 3.66 m), bound edge. Unique 0-1 UVs."),
    "Pillow_Square_Mustard": (pillow(.5, .5, "M_VelvetMustard"), "Textiles", 3, "sofa", "Square throw pillow, mustard velvet, 50 x 50 cm."),
    "Pillow_Square_Rust": (pillow(.5, .5, "M_WoolRust"), "Textiles", 3, "sofa", "Square throw pillow, rust wool, 50 x 50 cm."),
    "Pillow_Lumbar_Oat": (pillow(.6, .35, "M_LinenOat"), "Textiles", 3, "chairA", "Lumbar pillow, oat linen, 60 x 35 cm."),
    "Throw_Folded": (throw_folded, "Textiles", 3, "chairB / hearth", "Folded chunky-knit throw, oat. 50 x 35 cm."),
    "Throw_Draped_SofaArm": (throw_draped, "Textiles", 3, "sofa", "Knit throw draped over the sofa's east arm. Authored in Sofa_3Seat space: give it the sofa's transform."),
    "ReadingFloorLamp": (reading_lamp, "Lighting", 3, "read", "Black-steel floor lamp with brass crook arm and linen drum shade. 1.6 m tall. Light: spot, 2700 K, 800 lm at the bulb."),
    "TableLamp_Ochre": (table_lamp("M_CeramicOchre"), "Lighting", 3, "lamps", "Gourd ceramic table lamp, ochre glaze, linen shade, brass neck. 0.6 m tall. Light: 2700 K, 450 lm."),
    "TableLamp_Teal": (table_lamp("M_CeramicTeal"), "Lighting", 3, "lamps", "Same lamp in teal glaze."),
    "SputnikPendant": (sputnik, "Lighting", 3, "pendant", "Brass 12-arm sputnik pendant with globe bulbs. Ceiling item: origin at the ceiling, hangs 0.77 m. Light: 2700 K, 1,600 lm."),
    "FiddleLeafFig": (fiddle_leaf, "Decor", 3, "plant", "Fiddle-leaf fig in a matte white planter, opaque two-sided leaf geometry (no alpha overdraw). 1.8 m tall."),
    "GalleryWall": (gallery_wall, "Decor", 3, "gallery", "Five framed mid-century prints (walnut and black frames, white mats). Wall item; group centred at 1.45 m. Prints come from the swappable art atlas."),
    "PictureFrame_Tabletop": (picture_frame_tabletop, "Decor", 3, "builtin shelf", "Small walnut easel frame, 13 x 18 cm."),
    "Book_A": (book_single("A", 0), "Books", 1, "shelves", "Single book 23 cm, teal."), "Book_B": (book_single("B", 1), "Books", 1, "shelves", "Single book 25 cm, rust."),
    "Book_C": (book_single("C", 2), "Books", 1, "shelves", "Single book 20 cm, mustard."), "Book_D": (book_single("D", 4), "Books", 1, "shelves", "Single book 28 cm, navy."),
    "BookRow_60": (book_row(.6, 11), "Books", 1, "builtin shelves", "Merged row of books, 0.6 m, last book leaning. Origin at bottom of the spine line; spines face +Z."),
    "BookRow_75": (book_row(.75, 12), "Books", 1, "builtin shelves", "Merged row of books, 0.75 m."),
    "BookStack_3": (book_stack, "Books", 1, "coffee", "Three books lying flat, slightly fanned."),
    "Mug_Coffee": (mug(True), "Props", 3, "coffee", "Stoneware mug, half full (storytelling slot)."), "Mug_Empty": (mug(False), "Props", 3, "coffee", "Same mug, empty."),
    "BudVase": (bud_vase, "Props", 3, "builtin shelf", "Teal glazed bud vase, 20 cm."), "Bowl": (bowl, "Props", 3, "console", "Ochre glazed bowl, 24 cm."),
    "Candle": (candle, "Props", 3, "console", "Pillar candle in a brass holder."),
    "RecordPlayer": (record_player, "Props", 3, "builtin", "Walnut turntable with aluminium platter, record and tonearm."),
    "RecordSleeve": (record_sleeve, "Props", 1, "builtin", "12-inch record sleeve, art from the atlas."),
    "Remote": (remote, "Props", 3, "coffee", "TV remote."), "Magazine": (magazine, "Props", 1, "coffee", "Magazine, cover from the art atlas."),
    "Wall_200": (wall_piece(2.0), "Kit", 1, "shell", "Plaster wall 2.0 x 2.8 x 0.15 m. Origin bottom-left on the room face; wall runs +X, thickness -Z."),
    "Wall_100": (wall_piece(1.0), "Kit", 1, "shell", "Plaster wall 1.0 m."), "Wall_050": (wall_piece(.5), "Kit", 1, "shell", "Plaster wall 0.5 m."),
    "Wall_Window_250": (wall_piece(2.5, (.15, 2.35, .6, 2.2)), "Kit", 1, "shell", "2.5 m wall with a 2.2 x 1.6 m window opening, sill 0.6."),
    "Wall_Window_200": (wall_piece(2.0, (.1, 1.9, .6, 2.2)), "Kit", 1, "shell", "2.0 m wall with a 1.8 x 1.6 m window opening, sill 0.6."),
    "Wall_Door_150": (wall_piece(1.5, (.2, 1.3, 0, 2.2)), "Kit", 1, "shell", "1.5 m wall with a 1.1 x 2.2 m door opening."),
    "Wall_Opening_150": (wall_piece(1.5, (.2, 1.3, 0, 2.3)), "Kit", 1, "shell", "1.5 m wall with a 1.1 x 2.3 m cased opening."),
    "Window_220": (window_unit(.15, 2.35), "Kit", 1, "shell", "Window for Wall_Window_250 (same origin): slim black frame, mullion, glass, painted casing and stool."),
    "Window_180": (window_unit(.1, 1.9), "Kit", 1, "shell", "Window for Wall_Window_200 (same origin)."),
    "DoorFrame_110": (door_frame(.2, 1.3, 2.2), "Kit", 1, "shell", "Jambs and casings for Wall_Door_150 (same origin)."),
    "Door_110_Leaf": (door_leaf, "Kit", 3, "shell", "Walnut slab door with brass levers and hinges. Origin on the hinge axis at the floor; rotate about Y to open."),
    "OpeningCasing_110": (door_frame(.2, 1.3, 2.3), "Kit", 1, "shell", "Jambs and casings for Wall_Opening_150."),
    "Baseboard_100": (baseboard, "Kit", 1, "shell", "14 cm painted baseboard, 1 m length; scale X to fit."),
    "Crown_100": (crown, "Kit", 1, "shell", "8 cm cove crown, 1 m; origin at the wall/ceiling corner."),
    "Floor_Oak_200": (floor_tile, "Kit", 1, "shell", "2 x 2 m white-oak plank floor tile (texture tiles exactly every 2 m)."),
    "Ceiling_200": (ceiling_tile, "Kit", 1, "shell", "2 x 2 m plaster ceiling tile, faces down."),
    "LightSwitch": (light_switch, "Kit", 1, "shell", "Rocker switch plate, centre 1.2 m. Wall item."),
    "Outlet": (outlet, "Kit", 1, "shell", "Duplex outlet plate, centre 0.3 m. Wall item."),
}

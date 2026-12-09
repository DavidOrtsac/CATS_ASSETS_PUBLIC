"""Architecture + casework (owner: architecture worker).

Room-shell kit (walls with finished openings, sliding windows, door frame + leaf, trim family,
floor/ceiling tiles) and the casework furniture (media built-in, console, coffee and side tables).

Every placement-relevant number of the previous builders is preserved: wall lengths/heights/
thickness/origins, opening sizes and positions, window/door outer extents, the leaf's hinge-axis
origin, and the outer dimensions/origins of the furniture.

Interactive parts are tagged as separate nodes (Mesh.node / Mesh.pivot, asset space):
  Window_180/220   Sash_L   pivot = closed position of the sliding (interior) sash; slides +X
  Door_110_Leaf    Knob     pivot = knob spindle axis (both knobs); rotate about Z
  MediaBuiltin     Door_1..Door_4  pivot = hinge axis (front hinge-edge corner); rotate about Y
  ConsoleTable     Drawer_1, Drawer_2  pivot = closed position (front face centre); translate +Z
"""
import math
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, outline_super, outline_circle, hull_box, hull_prism, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put, sphere, chaikin, WALL_H, WALL_T, OCT
from materials import lin

# ------------------------------------------------------------------ materials (new names only)
MATS = {
    # clear (mill-finish) anodized aluminium for the 1960 sliders: satin silver, slightly warm
    "M_ArchAluClear": dict(color=(0.80, 0.78, 0.74), metal=1.0, rough=0.42),
    # vinyl glazing gaskets / wool pile weatherstrip: dark grey
    "M_ArchRubber": dict(color=lin(46, 45, 44), metal=0.0, rough=0.85),
}

# ================================================================== geometry helpers
def _a2(a, b, c): return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def earclip(poly):
    """Triangulate a simple 2D polygon (any winding). Returns index triples, CCW in 2D."""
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
                if j in (i0, i1, i2) or P[j] in (a, b, c): continue
                p = P[j]
                if _a2(a, b, p) >= -1e-14 and _a2(b, c, p) >= -1e-14 and _a2(c, a, p) >= -1e-14: ok = False; break
            if ok: tris.append((i0, i1, i2)); idx.pop(k); hit = True; break
        if not hit: tris.append((idx[-1], idx[0], idx[1])); idx.pop(0)
    tris.append(tuple(idx)); return tris

def _ccw(sec):
    s = np.asarray(sec, float); a = np.sum(s[:, 0] * np.roll(s[:, 1], -1) - np.roll(s[:, 0], -1) * s[:, 1])
    return s if a > 0 else s[::-1]

def planar(pts, nrm, mat):
    """Planar polygon (3D points, simple), facing nrm."""
    P = np.asarray(pts, float); n = np.asarray(nrm, float); n = n / np.linalg.norm(n)
    u = np.cross(n, (0, 1, 0) if abs(n[1]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(n, u)
    q = np.c_[(P - P[0]) @ u, (P - P[0]) @ v]
    m = Mesh(P, np.tile(n, (len(P), 1)), q, earclip(q), mat); return fix_winding(m)

def quad(a, b, c, d, mat):
    a, b, c, d = map(np.asarray, (a, b, c, d)); n = np.cross(b - a, c - a); n = n / np.linalg.norm(n)
    return planar([a, b, c, d], n, mat)

def extrude_x(sec, xs, mat, caps=(True, True), sharp=40):
    """Extrude a (z, y) section along +X through the stations xs (extra stations avoid T-junctions)."""
    sec = _ccw(sec); prof = _profile_normals(list(map(tuple, sec)) + [tuple(sec[0])], sharp)
    P, N, I = [], [], []; W = len(prof)
    for x in xs:
        for (z, y, nz, ny, s) in prof: P.append((x, y, z)); N.append((0, ny, nz))
    for k in range(len(xs) - 1):
        for i in range(W - 1):
            if prof[i][:2] == prof[i + 1][:2]: continue
            a, b, c, d = k * W + i, k * W + i + 1, (k + 1) * W + i, (k + 1) * W + i + 1
            I += [(a, c, d), (a, d, b)]
    parts = [fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, mat))]
    for x, nx, on in ((xs[0], -1, caps[0]), (xs[-1], 1, caps[1])):
        if on: parts.append(planar([(x, y, z) for z, y in sec], (nx, 0, 0), mat))
    m = merge(parts); box_uv(m, 0); return m

def sweep(sec, path, vdir, mat, closed=False, side=1, caps=False, sharp=40, sec_closed=True):
    """Sweep a 2D section (u, v) along a 3D polyline with mitred corners.
    u runs along side*cross(vdir, t) (left of travel for side=1), v along vdir.
    Mitre planes bisect each corner; open ends are cut square (optionally capped)."""
    sec = _ccw(sec); pts = list(map(tuple, sec)) + ([tuple(sec[0])] if sec_closed else [])
    prof = _profile_normals(pts, sharp); vdir = np.asarray(vdir, float)
    path = [np.asarray(p, float) for p in path]; ns = len(path) if closed else len(path) - 1
    segs = []
    for i in range(ns):
        a, b = path[i], path[(i + 1) % len(path)]; t = (b - a) / np.linalg.norm(b - a)
        segs.append((a, b, t, side * np.cross(vdir, t)))
    out = []; acc = 0.0
    for i, (a, b, t, sd) in enumerate(segs):
        tp = segs[i - 1][2] if (closed or i > 0) else None
        tn = segs[(i + 1) % ns][2] if (closed or i < ns - 1) else None
        m0 = t if tp is None else (tp + t) / np.linalg.norm(tp + t)
        m1 = t if tn is None else (t + tn) / np.linalg.norm(t + tn)
        P, N, UV = [], [], []
        for (u, v, nu, nv, s) in prof:
            base = u * sd + v * vdir
            p0 = a + base - np.dot(m0, base) / np.dot(m0, t) * t
            p1 = b + base - np.dot(m1, base) / np.dot(m1, t) * t
            nn = nu * sd + nv * vdir
            P += [p0, p1]; N += [nn, nn]; UV += [(acc + np.dot(p0 - a, t), s), (acc + np.dot(p1 - a, t), s)]
        I = []
        for j in range(len(prof) - 1):
            if prof[j][:2] == prof[j + 1][:2]: continue
            q0, q1, q2, q3 = 2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 3
            I += [(q0, q2, q3), (q0, q3, q1)]
        out.append(fix_winding(Mesh(P, N, UV, I, mat)))
        if caps and not closed:
            if i == 0: out.append(planar([a + u * sd + v * vdir for u, v in sec], -t, mat))
            if i == ns - 1: out.append(planar([b + u * sd + v * vdir for u, v in sec], t, mat))
        acc += np.linalg.norm(b - a)
    return merge(out)

def arcpts(cx, cy, r, a0, a1, n):
    return [(cx + r * math.cos(D(a0 + (a1 - a0) * k / n)), cy + r * math.sin(D(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]

def tag(ms, node, pivot):
    for m in ms:
        if m is not None: m.node = node; m.pivot = tuple(float(v) for v in pivot)
    return ms

def screw(c, nrm, r=.0028, seg=8, mat="M_Brass"):
    """Domed screw head, axis along nrm (unit axis vector), centred on the surface point c."""
    m = lathe([(0, 0), (r, 0), (r * .85, r * .35), (0, r * .55)], seg, mat, sharp=60)
    n = np.asarray(nrm, float)
    if abs(n[1]) > .9: R = np.eye(4) if n[1] > 0 else Rx(D(180))
    elif abs(n[0]) > .9: R = Rz(D(-90 if n[0] > 0 else 90))
    else: R = Rx(D(90 if n[2] > 0 else -90))
    return put(m, T(*c), R)

# ================================================================== trim family
# One casing profile family for door, opening and window: eased inner edge, flat field, 4 mm step
# up to a 20 mm thick back band with a rounded outer edge.  Baseboard (18 mm band) dies into it.
def casing_sec(w, tf=.015, tb=.020, band=.016):
    """Ranch ('clamshell') casing, the post-war American standard: 10 mm eased inner edge, field
    rising in a gentle convex curve to a 20 mm rounded back band (baseboard dies into it)."""
    f0 = .010; fw = w - band
    field = [(.003 + (fw - .003) * k / 6, f0 + (tf + .0015 - f0) * math.sin(k / 6 * math.pi / 2)) for k in range(7)]
    return ([(0, 0), (0, f0 - .003)] + arcpts(.003, f0 - .003, .003, 180, 90, 3)[1:] + field[1:] +
            [(fw + .0012, tb - .0006), (fw + .003, tb), (w - .005, tb)] + arcpts(w - .005, tb - .005, .005, 90, 0, 3)[1:] + [(w, 0)])

def casing_run(x0, x1, ytop, ybot, z, facing, w, tp="M_TrimPaint"):
    """Two legs + head with true mitres. x0/x1 = inner edges of the legs, ytop = inner edge of
    the head, legs run down to ybot. facing +1: room face at wall plane z, proud toward +Z."""
    path = [(x0, ybot, z), (x0, ytop, z), (x1, ytop, z), (x1, ybot, z)]
    return sweep(casing_sec(w), path, (0, 0, facing), tp, side=facing, sec_closed=False)

# ================================================================== walls
def wall_piece(W, opening=None):
    """Single clean shell per wall: front/back faces gridded on the opening lines (no T-junctions),
    finished plaster returns and top; open ends so pieces butt edge to edge without a seam.
    UVs are metric planar in local space (U = local x, V = y on the faces), so do NOT scale X:
    use the fixed lengths and offset U by the instance's distance along the wall for continuity."""
    def build(q):
        H, t = WALL_H, WALL_T; mat = "M_Plaster"
        xs = [0, W] if opening is None else sorted(set([0, opening[0], opening[1], W]))
        ys = [0, H] if opening is None else sorted(set([0, opening[2], opening[3], H]))
        def hole(xa, xb, ya, yb):
            return opening is not None and xa >= opening[0] - 1e-9 and xb <= opening[1] + 1e-9 and ya >= opening[2] - 1e-9 and yb <= opening[3] + 1e-9
        ms = []
        for z, nz in ((0, 1), (-t, -1)):
            P, I = [], []
            idx = {}
            for i, x in enumerate(xs):
                for j, y in enumerate(ys): idx[i, j] = len(P); P.append((x, y, z))
            for i in range(len(xs) - 1):
                for j in range(len(ys) - 1):
                    if hole(xs[i], xs[i + 1], ys[j], ys[j + 1]): continue
                    a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                    I += [(a, b, c), (a, c, d)]
            P = np.array(P, float); m = Mesh(P, np.tile((0, 0, nz), (len(P), 1)), np.c_[P[:, 0] * nz, P[:, 1]], I, mat)
            ms.append(fix_winding(m))
        ms.append(quad((0, H, 0), (W, H, 0), (W, H, -t), (0, H, -t), mat))   # top
        # no end caps: pieces butt edge to edge (caps z-fought the neighbour's face and left a dark
        # line at every joint); room corners and openings are closed by the neighbour / the trim kit
        if opening is not None:   # returns (reveals) around the opening, facing into the opening
            x0, x1, y0, y1 = opening
            ms.append(planar([(x0, y0, 0), (x0, y1, 0), (x0, y1, -t), (x0, y0, -t)], (1, 0, 0), mat))
            ms.append(planar([(x1, y0, 0), (x1, y1, 0), (x1, y1, -t), (x1, y0, -t)], (-1, 0, 0), mat))
            ms.append(planar([(x0, y1, 0), (x1, y1, 0), (x1, y1, -t), (x0, y1, -t)], (0, -1, 0), mat))
            if y0 > 0: ms.append(planar([(x0, y0, 0), (x1, y0, 0), (x1, y0, -t), (x0, y0, -t)], (0, 1, 0), mat))
        m = merge(ms); box_uv(m, 1)
        # keep the front/back faces' planar metric mapping continuous across the openings
        if opening is None: boxes = [(0, W, 0, H)]
        else:
            x0, x1, y0, y1 = opening; boxes = [(0, x0, 0, H), (x1, W, 0, H), (x0, x1, y1, H)] + ([(x0, x1, 0, y0)] if y0 > 0 else [])
        hulls = [hull_box((a + b) / 2, (c + d) / 2, -t / 2, b - a, d - c, t) for a, b, c, d in boxes if b - a > 1e-6 and d - c > 1e-6]
        return [m], hulls
    return build

# ================================================================== windows (XO horizontal slider)
# Depth stack inside the 150 mm wall (room face z = 0, exterior face z = -0.15):
#   jamb liners 20 mm full depth | main frame z -0.135..-0.065 (channel with interior/exterior lips
#   and a centre track fin) | interior sliding sash z -0.0985..-0.0725 | exterior fixed sash
#   z -0.1275..-0.1015 | stool board under the frame, nosing z 0..0.04 | casing z 0..0.02.
FR_Z0, FR_Z1 = -.135, -.065

def frame_sec():
    """Main frame (u inward from the frame's outer edge, v = z)."""
    return [(0, -.065), (.0225, -.065), (.024, -.0665), (.024, -.071), (.010, -.071), (.010, -.099), (.020, -.099),
            (.020, -.101), (.010, -.101), (.010, -.129), (.024, -.129), (.024, -.1335), (.0225, -.135), (0, -.135)]

def sash_sec(zf):
    """Sash stile/rail with integral glazing bead (u inward from the sash's outer edge)."""
    zb = zf - .026; zg = zf - .013
    return [(0, zf), (.046, zf), (.048, zf - .002), (.048, zf - .005), (.0555, zg + .0025), (.0555, zg + .0005),
            (.0555, zg - .0005), (.0555, zg - .0025), (.048, zb + .005), (.048, zb + .002), (.046, zb), (0, zb)]

def rect_path(x0, y0, x1, y1, z): return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]

def sash(x0, y0, x1, y1, zf, q):
    fr = "M_ArchAluClear"; zg = zf - .013
    ms = [sweep(sash_sec(zf), rect_path(x0, y0, x1, y1, 0), (0, 0, 1), fr, closed=True)]
    # glazing gasket: 2.5 mm black line around the glass, both faces
    for zz in (zg + .0005, zg - .0025):
        ms.append(sweep([(.053, zz), (.058, zz), (.058, zz + .002), (.053, zz + .002)], rect_path(x0, y0, x1, y1, 0), (0, 0, 1), "M_ArchRubber", closed=True))
    gi = .054
    ms.append(quad((x0 + gi, y0 + gi, zg), (x1 - gi, y0 + gi, zg), (x1 - gi, y1 - gi, zg), (x0 + gi, y1 - gi, zg), "M_Glass"))
    return ms

def window_unit(x0, x1, y0=.6, y1=2.2):
    """Interior trim + XO slider for an opening x0..x1, y0..y1 (same origin as the wall piece)."""
    def build(q):
        tp, fr, br = "M_TrimPaint", "M_ArchAluClear", "M_Aluminium"; ms = []
        jt = .02; st = .025; ys = y0 + .02          # jamb liner, stool thickness, stool top
        # jamb liners (full wall depth) and head liner
        for xa in (x0, x1 - jt):
            ms.append(put(box(jt, y1 - y0, WALL_T, tp), T(xa + jt / 2, y0, -WALL_T / 2)))
        ms.append(put(box(x1 - x0 - 2 * jt, jt, WALL_T, tp), T((x0 + x1) / 2, y1 - jt, -WALL_T / 2)))
        # stool: board between the liners under the frame + bullnosed front with horns (shared stations)
        xa, xb = x0 + jt, x1 - jt; hx0, hx1 = x0 - .10, x1 + .10
        nose = [(0, ys - st), (.037, ys - st), (.040, ys - st + .003)] + arcpts(.031, ys - .009, .009, 0, 90, 4)[:] + [(0, ys)]
        ms.append(extrude_x(nose, [hx0, xa, xb, hx1], tp))
        ms.append(extrude_x([(-WALL_T, y0), (0, y0), (0, ys), (-WALL_T, ys)], [xa, xb], tp, caps=(False, False)))   # sits on the rough sill
        # apron under the stool: casing profile, returned (capped) ends
        yt = ys - st
        ms.append(extrude_x([(v, yt - u) for u, v in casing_sec(.065)], [x0 - .07, x1 + .07], tp))
        # casing (legs land on the stool)
        ms.append(casing_run(x0 + jt - .004, x1 - jt + .004, y1 - jt + .004, ys, 0, 1, .086))
        # main frame + weatherstrip line at the interior lip
        fx0, fy0, fx1, fy1 = x0 + jt, ys, x1 - jt, y1 - jt
        ms.append(sweep(frame_sec(), rect_path(fx0, fy0, fx1, fy1, 0), (0, 0, 1), fr, closed=True))
        ms.append(sweep([(.018, -.0724), (.0272, -.0724), (.0272, -.0711), (.018, -.0711)], rect_path(fx0, fy0, fx1, fy1, 0), (0, 0, 1), "M_ArchRubber", closed=True))
        xc = (fx0 + fx1) / 2; sy0, sy1 = fy0 + .013, fy1 - .013
        # exterior fixed sash (right), interior sliding sash (left, node Sash_L)
        ms += sash(xc - .024, sy0, fx1 - .013, sy1, -.1015, q)
        sl = sash(fx0 + .013, sy0, xc + .024, sy1, -.0725, q)
        # pile weatherstrip between the meeting stiles
        for dx in (-.018, .018): sl.append(put(box(.006, sy1 - sy0 - .01, .0028, "M_ArchRubber", center=True), T(xc + dx, (sy0 + sy1) / 2, -.1)))
        # hardware: cam lock on the meeting stile, bar pull on the lock-side stile of the slider
        yc = (sy0 + sy1) / 2; zf = -.0725
        sl.append(put(rbox(.022, .064, .006, .002, 2, br), T(xc, yc - .032, zf + .003)))
        sl.append(put(rbox(.014, .05, .005, .002, 1, br, center=True), T(xc + .002, yc + .006, zf + .0085), Rz(D(-8))))
        sl.append(put(lathe([(0, 0), (.0055, 0), (.0055, .004), (.003, .0055), (0, .0058)], 12, br), T(xc, yc + .006, zf + .006), Rx(D(90))))
        for yy in (yc - .029, yc + .025): sl.append(screw((xc, yy, zf + .006), (0, 0, 1), .0018, 6, br))
        px = fx0 + .013 + .03
        sl.append(tube(chaikin([(px, yc - .09, zf), (px, yc - .09, zf + .022), (px, yc - .07, zf + .028), (px, yc + .07, zf + .028), (px, yc + .09, zf + .022), (px, yc + .09, zf)], 2), .0045, 10, br))
        for yy in (yc - .09, yc + .09): sl.append(put(lathe([(0, 0), (.008, 0), (.007, .003), (0, .0035)], 12, br), T(px, yy, zf), Rx(D(90))))
        tag(sl, "Sash_L", ((fx0 + .013 + xc + .024) / 2, sy0, -.0855))
        ms += sl
        return ms, [hull_box((x0 + x1) / 2, (y0 + y1) / 2, -WALL_T / 2, x1 - x0, y1 - y0, WALL_T)]
    return build

# ================================================================== door frame + leaf
# Wall_Door_150 opening x .2..1.3, head 2.2.  Side jambs 27 mm, head jamb 20 mm (clears the 2.178 m
# leaf top by 2 mm).  Hinges on the x1 jamb: Door_110_Leaf origin goes at (x1 - 0.027, 0, 0) =
# (1.273, 0, 0) in Wall_Door_150 space, which leaves 3 mm at the hinge edge and 3 mm at the latch.
JS, JH = .027, .020
HINGE_Y = (.338, 1.144, 1.949)      # centres: 7" from the top, 11" from the bottom, middle centred
HINGE_H, LATCH_Y, LEVER_X = .102, 1.0, -.98

def stop_sec(): return [(0, -.0415), (.0105, -.0415), (.012, -.043), (.012, -.0745), (.0055, -.0815), (0, -.0815)]

def door_frame(x0, x1, y1, door=True):
    def build(q):
        tp = "M_TrimPaint"; js = JS if door else JH; ms = []
        for xa in (x0, x1 - js): ms.append(put(box(js, y1, WALL_T, tp), T(xa + js / 2, 0, -WALL_T / 2)))
        ms.append(put(box(x1 - x0 - 2 * js, JH, WALL_T, tp), T((x0 + x1) / 2, y1 - JH, -WALL_T / 2)))
        xl, xr, yh = x0 + js, x1 - js, y1 - JH
        w = .07 + js - .004
        ms.append(casing_run(xl - .004, xr + .004, yh + .004, 0, 0, 1, w))
        ms.append(casing_run(xl - .004, xr + .004, yh + .004, 0, -WALL_T, -1, w))
        if door:
            ms.append(sweep(stop_sec(), [(xl, 0, 0), (xl, yh, 0), (xr, yh, 0), (xr, 0, 0)], (0, 0, 1), tp, side=-1))
            br = "M_Brass"
            for y in HINGE_Y:   # jamb leaves of the butt hinges, mortised flush (0.3 mm proud)
                ms.append(put(box(.0006, HINGE_H, .030, br, center=True), T(xr, y, -.021)))
                for k, yy in enumerate((y - .032, y, y + .032)):
                    ms.append(screw((xr - .0003, yy, -.023 + .006 * (k % 2)), (-1, 0, 0), .0032, 8, br))
            # strike plate with dark latch pocket
            ms.append(put(rbox(.0008, .070, .030, .0, 0, br, center=True), T(xl, LATCH_Y, -.020)))
            ms.append(put(box(.0006, .024, .012, "M_ArchRubber", center=True), T(xl + .0005, LATCH_Y, -.022)))
            for yy in (LATCH_Y - .027, LATCH_Y + .027): ms.append(screw((xl + .0004, yy, -.020), (1, 0, 0), .0032, 8, br))
        hulls = [hull_box(x0 + js / 2, y1 / 2, -WALL_T / 2, js, y1, WALL_T), hull_box(x1 - js / 2, y1 / 2, -WALL_T / 2, js, y1, WALL_T)]
        return ms, hulls
    return build

def hinge_barrel(y, q, mat="M_Brass"):
    """Five-knuckle butt-hinge barrel with ball tips, axis on the leaf origin (rotationally symmetric,
    so it can ride with the leaf)."""
    r = .0062; y0, y1 = y - HINGE_H / 2, y + HINGE_H / 2
    p = [(0, y0 - .007), (.0032, y0 - .0062), (.0046, y0 - .0035), (.0040, y0 - .0012), (r, y0)]
    if q == 0:
        for k in range(1, 5):
            yk = y0 + HINGE_H * k / 5; p += [(r, yk - .0005), (r - .0009, yk), (r, yk + .0005)]
    p += [(r, y1), (.0040, y1 + .0012), (.0046, y1 + .0035), (.0032, y1 + .0062), (0, y1 + .007)]
    return lathe(p, Lq(q, 10, 8), mat, sharp=50)

def knob(xl, y, zf, sgn, q, mat="M_Brass"):
    """Period round knob (2-1/8 in, satin brass) on a round rose; knob + shank are node Knob.
    sgn +1 room face (z = 0), -1 back face."""
    R = chain(T(xl, y, zf), Rx(D(90 * sgn)))
    rose = put(lathe([(0, 0), (.0265, 0), (.0265, .002), (.025, .0045), (.020, .007), (.011, .0085), (0, .0085)], Lq(q, 36, 16, 8), mat, sharp=50), R)
    kp = [(0, .006), (.0085, .006), (.0085, .022), (.010, .026), (.016, .031), (.0225, .036), (.0262, .042), (.0272, .048),
          (.0265, .054), (.0235, .0595), (.017, .0635), (.009, .0655), (0, .066)]
    k = put(lathe(kp, Lq(q, 36, 14, 8), mat, sharp=60), R)
    return [rose] + tag([k], "Knob", (xl, y, -.020))

def door_leaf(q):
    """Origin on the hinge axis at the floor; leaf extends toward -X; closed leaf sits in -Z.
    Flush walnut door: bookmatched veneer faces (mirrored about the centre line), solid edge bands,
    1.5 mm eased edges, 3 brass butt hinges, latch with faceplate and bevelled bolt, round knobs on roses."""
    W, H, t = 1.04, 2.17, .04; xc = -W / 2 - .003; br = "M_Brass"
    body = put(rbox(W, H, t, Lq(q, .0015, .0015, 0), Lq(q, 1, 1, 0), "M_Walnut", div=(1, 0, 0), grain=1), T(xc, .008, -t / 2))
    f = np.abs(body.N[:, 2]) > .9          # bookmatch the faces; edges keep their lengthwise grain
    body.UV[f, 0] = np.abs(body.P[f, 0] - xc) + np.where(body.N[f, 2] > 0, .0, .37)
    body.UV[f, 1] = body.P[f, 1]
    ms = [body]
    if q < 2:
        for y in HINGE_Y:
            ms.append(hinge_barrel(y, q))
            ms.append(put(box(.0006, HINGE_H, .030, br, center=True), T(-.003, y, -.021)))
            if q == 0:
                for k, yy in enumerate((y - .032, y, y + .032)):
                    ms.append(screw((-.0027, yy, -.023 + .006 * ((k + 1) % 2)), (1, 0, 0), .0032, 6, br))
        # latch: faceplate + bevelled bolt (bevel leads on the closing side, -Z)
        xe = -W - .003
        ms.append(put(rbox(.0008, .057, .025, .0, 0, br, center=True), T(xe, LATCH_Y, -t / 2)))
        bolt = [(-.012, 0), (-.028, 0), (-.0185, -.0095), (-.012, -.0095)]   # (z, depth into the strike)
        ms.append(sweep([(zz, -.0004 + dd) for zz, dd in bolt], [(xe, LATCH_Y - .011, 0), (xe, LATCH_Y + .011, 0)], (1, 0, 0), br, caps=True))
        for yy in (LATCH_Y - .022, LATCH_Y + .022): ms.append(screw((xe - .0004, yy, -t / 2), (-1, 0, 0), .0024, 6, br))
    for sgn in (1, -1): ms += knob(LEVER_X, LATCH_Y, 0 if sgn > 0 else -t, sgn, q)
    return ms, [hull_box(xc, .008 + H / 2, -t / 2, W, H, t)]

# ================================================================== trims, floor, ceiling
def baseboard(q):
    """140 mm painted base: 15 mm flat field, 3 mm step to an 18 mm top band, rounded top edge.
    Square-cut ends (capped).  Inside corners: butt/cope; outside corners: mitre in the layout
    (scale X to fit; the profile is constant along X so a 45-degree cut is a plane clip)."""
    sec = [(0, 0), (.015, 0), (.015, .121), (.0165, .1215), (.018, .123)] + arcpts(.014, .136, .004, 0, 90, 3) + [(0, .14)]
    return [extrude_x(sec, [0, 1.0], "M_TrimPaint")], [hull_box(.5, .07, .009, 1.0, .14, .018)]

def crown(q):
    """80 mm cove crown with stepped fillets top and bottom; origin at the wall/ceiling corner."""
    cove = arcpts(.074, -.074, math.hypot(.062, .006), math.degrees(math.atan2(.006, -.062)), math.degrees(math.atan2(.062, -.006)), 8)
    sec = [(0, 0), (0, -.08), (.0065, -.08), (.0065, -.0745), (.0095, -.0715), (.012, -.0705)] + cove[1:] + [(.0705, -.012), (.0715, -.0095), (.0745, -.0065), (.08, -.0065), (.08, 0)]
    return [extrude_x(sec, [0, 1.0], "M_TrimPaint")], []

def floor_tile(q):
    """2 x 2 m tile, origin at a corner.  UV = local metres (x, z) / 2 m texture tile, so tiles laid
    on the 2 m grid continue the plank pattern seamlessly; the 10 cm slab collider stops tunnelling."""
    m = put(grid(2, 2, 1, 1, "M_OakFloor"), T(1, 0, 1)); m.UV = m.P[:, [0, 2]].copy()
    return [m], [hull_box(1, -.05, 1, 2, .1, 2)]

def ceiling_tile(q):
    m = put(grid(2, 2, 1, 1, "M_Plaster"), T(1, 0, 1), Rx(D(180)))
    m.UV = m.P[:, [0, 2]].copy(); return [m], []

# ================================================================== casework helpers
def holed_panel(x0, x1, y0, y1, zb, zf, holes, mat, grain=0):
    """Board (x0..x1, y0..y1, zb..zf) with rectangular through-openings, built on a shared grid so the
    faces have no T-junctions; openings get finished returns. holes: [(xa, xb, ya, yb)]."""
    xs = sorted(set([x0, x1] + [h[0] for h in holes] + [h[1] for h in holes]))
    ys = sorted(set([y0, y1] + [h[2] for h in holes] + [h[3] for h in holes]))
    inh = lambda xa, xb, ya, yb: any(xa >= h[0] - 1e-9 and xb <= h[1] + 1e-9 and ya >= h[2] - 1e-9 and yb <= h[3] + 1e-9 for h in holes)
    ms = []
    for z, nz in ((zf, 1), (zb, -1)):
        P, I, idx = [], [], {}
        for i, x in enumerate(xs):
            for j, y in enumerate(ys): idx[i, j] = len(P); P.append((x, y, z))
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                if inh(xs[i], xs[i + 1], ys[j], ys[j + 1]): continue
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]; I += [(a, b, c), (a, c, d)]
        ms.append(fix_winding(Mesh(P, np.tile((0, 0, nz), (len(P), 1)), np.zeros((len(P), 2)), I, mat)))
    def side(pts, n): ms.append(planar(pts, n, mat))
    side([(x0, y0, zf), (x0, y1, zf), (x0, y1, zb), (x0, y0, zb)], (-1, 0, 0)); side([(x1, y0, zf), (x1, y1, zf), (x1, y1, zb), (x1, y0, zb)], (1, 0, 0))
    side([(x0, y1, zf), (x1, y1, zf), (x1, y1, zb), (x0, y1, zb)], (0, 1, 0)); side([(x0, y0, zf), (x1, y0, zf), (x1, y0, zb), (x0, y0, zb)], (0, -1, 0))
    for xa, xb, ya, yb in holes:
        side([(xa, ya, zf), (xa, yb, zf), (xa, yb, zb), (xa, ya, zb)], (1, 0, 0)); side([(xb, ya, zf), (xb, yb, zf), (xb, yb, zb), (xb, ya, zb)], (-1, 0, 0))
        side([(xa, ya, zf), (xb, ya, zf), (xb, ya, zb), (xa, ya, zb)], (0, 1, 0)); side([(xa, yb, zf), (xb, yb, zf), (xb, yb, zb), (xa, yb, zb)], (0, -1, 0))
    m = merge(ms); box_uv(m, grain); return m

def bar_pull(x, ya, yb, zf, q, mat="M_Brass", r=.0045, proud=.026, vertical=True):
    """Bar pull on two round standoffs with escutcheon washers (vertical along Y, or along X)."""
    def P(s, d): return (x, s, zf + d) if vertical else (s, x, zf + d)
    path = chaikin([P(ya, 0), P(ya, proud - .004), P(ya + .02 * np.sign(yb - ya), proud), P(yb - .02 * np.sign(yb - ya), proud), P(yb, proud - .004), P(yb, 0)], Lq(q, 2, 1, 0))
    ms = [tube(path, r, Lq(q, 8, 6, 4), mat, caps=(False, False))]
    if q < 2:
        for s in (ya, yb): ms.append(put(lathe([(0, 0), (r * 1.7, 0), (r * 1.5, .0025), (0, .003)], Lq(q, 12, 8), mat), T(*P(s, 0)), Rx(D(90))))
    return ms

def knife_hinge(xh, y_gap0, y_gap1, inward, top, q, br="M_Brass"):
    """Offset knife (pivot) hinge for an inset door, as on period credenzas: a brass blade mortised into
    the door's top or bottom edge and a matching blade in the carcass, stacked in the 3 mm gap, with
    the pivot pin on the front hinge corner (= the door node's pivot).  inward = +1/-1 (door side of
    the pivot along X).  Returns (door_parts, carcass_parts)."""
    L = .030; x0 = xh; x1 = xh + inward * L; zc = .2172; dz = .0166
    door_y, carc_y = ((y_gap0 + .0002, y_gap0 + .0017), (y_gap1 - .0018, y_gap1 + .0002)) if top else \
                     ((y_gap1 - .0017, y_gap1 - .0002), (y_gap0 - .0002, y_gap0 + .0018))
    def blade(ya, yb): return put(rbox(L, yb - ya, dz, .0006, 1, br), T((x0 + x1) / 2, ya, zc))
    pin = put(lathe([(0, 0), (.0015, 0), (.0015, y_gap1 - y_gap0 + .0004), (0, y_gap1 - y_gap0 + .0004)], Lq(q, 8, 6), br), T(xh, y_gap0 - .0002, .225))
    return [blade(*door_y), pin], [blade(*carc_y)]

def cabinet_light(x, y, z, q, br="M_Brass"):
    """Small brass dome cabinet light (1960 'bullet' type) with a 25 W candelabra lamp, hung from a
    canopy under a shelf.  y = underside of the shelf."""
    seg = Lq(q, 24, 8)
    can = lathe([(0, 0), (.020, 0), (.020, -.003), (.017, -.0055), (0, -.0055)][::-1], Lq(q, 16, 8), br, sharp=50)
    stem = lathe([(0, -.005), (.004, -.005), (.004, -.016), (0, -.016)][::-1], 8, br)
    shade = lathe([(0, -.014), (.012, -.014), (.019, -.022), (.026, -.036), (.029, -.046), (.0275, -.047), (.024, -.037), (.0175, -.025), (.010, -.018), (0, -.018)][::-1], seg, br, sharp=50)
    bulb = sphere(.0115, Lq(q, 12, 8), 5, "M_BulbOn", (0, -.034, 0))
    return [put(m, T(x, y, z)) for m in (can, stem, shade, bulb)]

def cord_hole(x, y, z, q):
    """Brass-ringed 30 mm cord hole in the niche back (TV and phono cords drop into the cabinet)."""
    ring = lathe([(.012, 0), (.019, 0), (.019, .0006), (.017, .0018), (.0125, .0018), (.012, .0008)], Lq(q, 16, 10), "M_Brass", sharp=50)
    hole = lathe([(0, 0), (.0122, 0), (.0122, .0004), (0, .0004)], Lq(q, 16, 10), "M_PaintBlack")
    return [put(m, T(x, y, z), Rx(D(90))) for m in (ring, hole)]

# ================================================================== media built-in
MB_DOOR_W = (1.6 - 5 * .003) / 4

def media_builtin(q):
    """Walnut built-in, 1.65 x 0.45 x 2.2 m (1960). Base: four inset doors (3 mm reveals, brass offset
    knife hinges, vertical brass bar pulls at the meeting edges), centre divider, shelf each side.
    Open TV niche (deck clear for a 21-inch console/table CRT up to 0.45 m deep) with a V-grooved
    walnut back and a brass-ringed cord hole; brass dome cabinet lights under the shelves and top."""
    sg = Lq(q, 2, 1, 0); r = Lq(q, .003, .003, 0); wn = "M_Walnut"
    wb = lambda w, h, d, x, y, z, g=0, mat=wn: put(rbox(w, h, d, r, sg, mat, grain=g), T(x, y, z))
    ms = [wb(.025, 2.2, .45, -.8125, 0, 0, 1), wb(.025, 2.2, .45, .8125, 0, 0, 1), wb(1.6, .025, .45, 0, 2.175, 0),
          put(box(1.6, .08, .40, "M_PaintBlack"), T(0, 0, -.025)), wb(1.6, .02, .45, 0, .08, 0), wb(1.6, .025, .45, 0, .6, 0),
          wb(1.6, .025, .42, 0, 1.575, -.015), wb(1.6, .025, .42, 0, 1.875, -.015)]
    # back panel: plain behind the cabinet, V-grooved boards (100 mm) across the open niche
    ms.append(put(box(1.6, 2.095, .010, wn, grain=1), T(0, .08, -.220)))
    if q < 2:
        P = []; zf, zg = -.213, -.2152; yb, yt = .625, 2.175; n = 16; xs = np.linspace(-.8, .8, n + 1)
        for i in range(n):
            a = xs[i] + (0 if i == 0 else .002); b = xs[i + 1] - (0 if i == n - 1 else .002)
            P.append(quad((a, yb, zf), (b, yb, zf), (b, yt, zf), (a, yt, zf), wn))
            if i < n - 1:
                g = xs[i + 1]
                P.append(quad((b, yb, zf), (g, yb, zg), (g, yt, zg), (b, yt, zf), wn))
                P.append(quad((g, yb, zg), (g + .002, yb, zf), (g + .002, yt, zf), (g, yt, zg), wn))
        bk = merge(P); box_uv(bk, 1); ms.append(bk)
    else:
        ms.append(put(box(1.6, 1.55, .002, wn, grain=1), T(0, .625, -.214)))
    # base interior: divider and adjustable shelves (seen through the reveals and with doors open)
    ms.append(wb(.018, .50, .413, 0, .10, -.0065, 1))
    if q < 2:
        for sx in (-1, 1): ms.append(wb(.785, .018, .39, sx * .4035, .33, -.018))
    # doors: inset, 20 mm, grain continuous across the four doors
    hulls = []; y0d, y1d = .103, .597
    for i in range(4):
        xl = -.8 + .003 + i * (MB_DOOR_W + .003); xr = xl + MB_DOOR_W
        hinge_left = i in (0, 2); xh = xl if hinge_left else xr; xlatch = xr if hinge_left else xl
        d = put(rbox(MB_DOOR_W, y1d - y0d, .02, Lq(q, .002, .0015, 0), Lq(q, 2, 1, 0), wn, grain=1), T((xl + xr) / 2, y0d, .215))
        box_uv(d, 1); parts = [d]
        px = xlatch - (.032 if hinge_left else -.032)
        parts += bar_pull(px, .42, .54, .225, q, proud=.021)
        if q < 2:   # brass offset knife hinges in the top and bottom gaps, pin on the pivot axis
            inward = 1 if hinge_left else -1
            for top, (g0, g1) in ((True, (y1d, .600)), (False, (.100, y0d))):
                dp, cp = knife_hinge(xh, g0, g1, inward, top, q); parts += dp; ms += cp
        node = f"Door_{i + 1}"; pv = (xh, (y0d + y1d) / 2, .225)
        ms += tag(parts, node, pv)
        h = hull_box((xl + xr) / 2, (y0d + y1d) / 2, .215, MB_DOOR_W, y1d - y0d, .02); h.node, h.pivot = node, pv; hulls.append(h)
    if q < 2:
        ms += cord_hole(.65, .665, -.213, q)
        for y in (1.575, 1.875, 2.175): ms += cabinet_light(0, y, .10, q)
    hulls = [hull_box(0, .3125, -.01, 1.65, .625, .43), hull_box(-.8125, 1.1, 0, .025, 2.2, .45), hull_box(.8125, 1.1, 0, .025, 2.2, .45),
             hull_box(0, 1.5875, -.015, 1.6, .025, .42), hull_box(0, 1.8875, -.015, 1.6, .025, .42), hull_box(0, 2.1875, 0, 1.6, .025, .45),
             hull_box(0, 1.1, -.219, 1.6, 2.2, .012)] + hulls
    return ms, hulls

# brass dome cabinet lights: 25 W candelabra incandescent (~200 lm), 2700 K, aimed down
LIGHTS = {"MediaBuiltin": [dict(type="spot", name=f"Lamp_{n}", pos=(0.0, y - .034, .10), dir=(0, -1, 0), inner_deg=25, outer_deg=55,
                                color=(1.0, 0.72, 0.42), lumens=200, range_m=1.6)
                           for n, y in (("Niche", 1.575), ("Shelf1", 1.875), ("Shelf2", 2.175))]}

# ================================================================== console table
def console_table(q):
    """Walnut sofa console 1.8 x 0.35 x 0.72 m: apron with two flush drawer openings (2 mm reveals),
    drawers with dovetail-free box construction (sides, back, ply bottom) on hardwood runners, brass
    mushroom knobs, lower shelf, tapered octagonal legs."""
    W, Dp, H = 1.8, 0.35, 0.72; sg = Lq(q, 2, 1, 0); r = Lq(q, .004, .003, 0); wn = "M_Walnut"
    wb = lambda w, h, d, x, y, z, g=0, mat=wn, rr=None: put(rbox(w, h, d, r if rr is None else rr, sg, mat, grain=g), T(x, y, z))
    holes = [(-.67, -.17, .628, .682), (.17, .67, .628, .682)]
    ms = [wb(W, .03, Dp, 0, H - .03, 0),
          holed_panel(-(W / 2 - .05), W / 2 - .05, H - .1, H - .03, .13, .15, holes, wn),
          wb(W - .1, .07, .02, 0, H - .1, -(Dp / 2 - .035)),
          wb(.02, .07, Dp - .1, W / 2 - .05, H - .1, 0, 2), wb(.02, .07, Dp - .1, -(W / 2 - .05), H - .1, 0, 2),
          wb(W - .12, .018, Dp - .08, 0, .16, 0)]
    hulls = [hull_box(0, H - .015, 0, W, .03, Dp), hull_box(0, .169, 0, W - .12, .018, Dp - .08)]
    for k, xc in enumerate((-.42, .42)):
        # runners (fixed) under each drawer side, front apron to back apron
        if q < 2:
            for sx in (-1, 1): ms.append(put(box(.014, .004, .26, wn, grain=2), T(xc + sx * .236, .628, 0)))
        ys0, ys1 = .630, .680; pv = (xc, (ys0 + ys1) / 2, .15)
        dr = [put(rbox(.496, ys1 - ys0, .02, Lq(q, .0015, .001, 0), Lq(q, 1, 1, 0), wn), T(xc, ys0, .14))]
        box_uv(dr[0], 0)
        if q < 2:
            for sx in (-1, 1): dr.append(wb(.010, .040, .235, xc + sx * .236, .632, .0125, 2, rr=.001))
            dr.append(wb(.462, .036, .010, xc, .632, -.100, 0, rr=.001))
            dr.append(put(box(.462, .005, .226, "M_Walnut", grain=2), T(xc, .6325, .013)))
        knob = put(lathe([(0, 0), (.006, 0), (.0045, .004), (.0045, .011), (.0085, .014), (.0095, .017), (.0085, .0195), (.005, .0212), (0, .0215)],
                         Lq(q, 16, 10, 6), "M_Brass", sharp=50), T(xc, pv[1], .15), Rx(D(90)))
        dr.append(knob)
        node = f"Drawer_{k + 1}"; ms += tag(dr, node, pv)
        h = hull_box(xc, pv[1], .14, .496, .05, .02); h.node, h.pivot = node, pv; hulls.append(h)
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += leg_mt((sx * (W / 2 - .05), H - .03, sz * (Dp / 2 - .035)), (sx * (W / 2 - .035), 0, sz * (Dp / 2 - .028)), .02, .013, 8, shape=OCT if q < 2 else None)
            hulls.append(hull_box(sx * (W / 2 - .043), (H - .03) / 2, sz * (Dp / 2 - .03), .045, H - .03, .045))
    return ms, hulls

def leg_mt(a, b, r0, r1, seg, shape=None):
    from assets import leg
    return leg(a, b, r0, r1, seg, shape=shape)


def slab_t(outline, prof, mat="M_Walnut", sharp=40, grain=0):
    """core.slab with the edge band mapped along the perimeter (grain follows the edge, no
    box-projection seams on rounded edges).  Faces keep the planar top/bottom projection."""
    m = slab(outline, prof, mat, sharp, grain)
    O = np.asarray(outline, float)
    if np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]) < 0: O = O[::-1]
    k = len(O); W = k + 1; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([O, O[:1]]), axis=0), axis=1))]
    nside = len(_profile_normals([(o, y) for o, y in prof], sharp)) * W
    idx = np.arange(nside); i = idx % W
    m.UV[:nside, 0] = m.P[:nside, 1]; m.UV[:nside, 1] = L[i]   # V (grain) along the perimeter
    return m

# ================================================================== coffee + side tables
def tapered_leg(a, b, r0, r1, q, ferrule=.035, boss=None):
    """Turned tapered walnut leg: mounting boss under the top, eased foot, brass ferrule with a
    rolled lip and a dark glide."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); t = (b - a) / L
    seg = Lq(q, 14, 9, 6); ms = []
    rf = r0 + (r1 - r0) * (1 - ferrule / L); f = b - t * ferrule
    ms.append(tube([a, f], [r0, rf], seg, "M_Walnut", caps=(True, False)))
    if q < 2:
        fl = [f - t * .002, f + t * .003, b - t * .004, b - t * .0012, b]
        rr = [rf * 1.02, rf * 1.10, r1 * 1.08, r1 * 1.02, r1 * .9]
        ms.append(tube(fl, rr, seg, "M_Brass", caps=(False, True)))
    elif ferrule:
        ms.append(tube([f, b], [rf * 1.06, r1 * 1.06], seg, "M_Brass"))
    if boss and q < 2:   # turned mounting block the leg is socketed into
        rb, hb = boss
        bp = [a - t * .006, a + t * hb * .55, a + t * hb * .8, a + t * hb]
        ms.append(tube(bp, [rb, rb * .97, rb * .9, r0 * 1.08], seg + 2, "M_Walnut", caps=(False, True)))
    return ms

def coffee_table(q):
    """Squircle walnut coffee table 1.3 x 0.65 x 0.40 m: 35 mm top with a knife-edge underside bevel
    and eased top arris, four splayed turned legs socketed into turned mounting blocks, brass ferrules."""
    W, Dp, H, th = 1.3, 0.65, 0.40, 0.035; y0 = H - th
    prof = Lq(q, [(-0.03, y0 + .001), (-0.002, y0 + .005), (0, y0 + .012), (0, H - .006), (-.0008, H - .0024), (-.0024, H - .0006), (-.005, H)],
              [(-0.03, y0 + .001), (0, y0 + .011), (0, H - .006), (-.004, H)], [(0, y0), (0, H)])
    ms = [slab_t(outline_super(W, Dp, 4.0, Lq(q, 72, 40, 20)), prof, "M_Walnut", grain=0)]
    hulls = [hull_box(0, y0 + th / 2, 0, W, th, Dp)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += tapered_leg((sx * .47, y0 + .002, sz * .19), (sx * .52, 0, sz * .225), .021, .013, q, .035, boss=(.030, .022))
            hulls.append(hull_box(sx * .495, y0 / 2, sz * .207, .05, y0, .05))
    return ms, hulls

def side_table(q):
    """Round walnut side table 0.5 m dia x 0.58 m: 25 mm top with underside bevel, three splayed turned
    legs in mounting blocks, lower shelf with a bevelled edge notched round the legs, brass ferrules."""
    R, H, th = 0.25, 0.58, 0.025; y0 = H - th; n = Lq(q, 56, 32, 16)
    ms = [slab_t(outline_circle(R, n), Lq(q, [(-0.02, y0), (-.001, y0 + .005), (0, y0 + .007), (0, H - .005), (-.0012, H - .0012), (-.004, H)],
                                     [(-0.02, y0), (0, y0 + .006), (0, H - .004), (-.003, H)], [(0, y0), (0, H)]), "M_Walnut"),
          slab_t(outline_circle(0.205, n), [(-.006, .2), (-.001, .2035), (0, .206), (0, .215), (-.0015, .218)] if q < 2 else [(0, .2), (0, .218)], "M_Walnut")]
    for k in range(3):
        a = D(90 + 120 * k); c, s = math.cos(a), math.sin(a)
        ms += tapered_leg((.15 * c, y0 + .002, .15 * s), (.215 * c, 0, .215 * s), .018, .011, q, .03, boss=(.026, .02))
    return ms, [hull_prism(0, 0, .235, .25, 0, H, 12)]

# ================================================================== registry
REG = {
    "Wall_200": (wall_piece(2.0), "Kit", 1, "shell", "Plaster wall 2.0 x 2.8 x 0.15 m, single clean shell (no internal faces or T-junctions), open ends so pieces butt seamlessly edge to edge. Metric planar UVs (U = local x): place at fixed lengths (fillers Wall_010/025/050/100), do not scale X; offset U by the instance position along the wall for continuous plaster. Origin bottom-left on the room face; wall runs +X, thickness -Z."),
    "Wall_100": (wall_piece(1.0), "Kit", 1, "shell", "Plaster wall 1.0 x 2.8 x 0.15 m. Same conventions as Wall_200."),
    "Wall_050": (wall_piece(.5), "Kit", 1, "shell", "Plaster wall 0.5 x 2.8 x 0.15 m. Same conventions as Wall_200."),
    "Wall_025": (wall_piece(.25), "Kit", 1, "shell", "Plaster filler wall 0.25 x 2.8 x 0.15 m. Same conventions as Wall_200."),
    "Wall_010": (wall_piece(.1), "Kit", 1, "shell", "Plaster filler wall 0.10 x 2.8 x 0.15 m. Same conventions as Wall_200."),
    "Wall_Window_250": (wall_piece(2.5, (.15, 2.35, .6, 2.2)), "Kit", 1, "shell", "2.5 m wall with a 2.2 x 1.6 m window opening (x 0.15-2.35, sill 0.6, head 2.2), plaster returns. Pair with Window_220 (same origin)."),
    "Wall_Window_200": (wall_piece(2.0, (.1, 1.9, .6, 2.2)), "Kit", 1, "shell", "2.0 m wall with a 1.8 x 1.6 m window opening (x 0.1-1.9, sill 0.6, head 2.2), plaster returns. Pair with Window_180 (same origin)."),
    "Wall_Door_150": (wall_piece(1.5, (.2, 1.3, 0, 2.2)), "Kit", 1, "shell", "1.5 m wall with a 1.1 x 2.2 m door opening (x 0.2-1.3). Pair with DoorFrame_110 (same origin) and Door_110_Leaf."),
    "Wall_Opening_150": (wall_piece(1.5, (.2, 1.3, 0, 2.3)), "Kit", 1, "shell", "1.5 m wall with a 1.1 x 2.3 m cased opening (x 0.2-1.3). Pair with OpeningCasing_110 (same origin)."),
    "Window_220": (window_unit(.15, 2.35), "Kit", 1, "shell", "XO horizontal slider for Wall_Window_250 (same origin): clear mill-finish anodized aluminium (1960) stepped main frame with weatherstrip line, two glazed sashes with glazing beads and gaskets, pile-sealed meeting stiles, aluminium cam lock and bar pull, 20 mm jamb liners, bullnosed stool with horns, returned apron and ranch casing. Node Sash_L (interior, left) slides +X up to 1.0 m; pivot = its closed position."),
    "Window_180": (window_unit(.1, 1.9), "Kit", 1, "shell", "Same XO slider for Wall_Window_200 (same origin). Node Sash_L slides +X up to 0.8 m."),
    "DoorFrame_110": (door_frame(.2, 1.3, 2.2), "Kit", 1, "shell", "Door frame for Wall_Door_150 (same origin): 27 mm side jambs, 20 mm head, 12 x 40 mm mitred stop, stepped casings both faces (mitred), three brass jamb hinge leaves on the x = 1.273 jamb aligned with Door_110_Leaf, strike plate with latch pocket at 1.0 m. Place the leaf origin at (1.273, 0, 0)."),
    "Door_110_Leaf": (door_leaf, "Kit", 3, "shell", "Flush walnut door 1.04 x 2.17 x 0.04 m: bookmatched veneer faces, solid edge bands, eased edges, three 4-inch brass butt hinges (barrels on the hinge axis), latch faceplate + bevelled bolt, round 2-1/8 in satin-brass knobs on roses, period 1960 (node Knob, pivot on the spindle). Origin on the hinge axis at the floor; leaf extends -X, closed leaf sits in -Z; rotate about +Y (positive = swing into the room). In Wall_Door_150 space the origin goes at (1.273, 0, 0)."),
    "OpeningCasing_110": (door_frame(.2, 1.3, 2.3, door=False), "Kit", 1, "shell", "20 mm jamb liners and mitred stepped casings (both faces) for Wall_Opening_150 (same origin)."),
    "Baseboard_100": (baseboard, "Kit", 1, "shell", "140 mm painted baseboard, 1 m: 15 mm field with a stepped 18 mm rounded top band (dies into the 20 mm casing band). Scale X to fit; mitre outside corners in the layout (constant profile)."),
    "Crown_100": (crown, "Kit", 1, "shell", "80 mm cove crown with stepped fillets, 1 m; origin at the wall/ceiling corner, hangs -Y, projects +Z."),
    "Floor_Oak_200": (floor_tile, "Kit", 1, "shell", "2 x 2 m white-oak plank floor tile, origin at a corner; metric UVs (texture repeats exactly every 2 m) so tiles on the 2 m grid are seamless. 10 cm slab collider."),
    "Ceiling_200": (ceiling_tile, "Kit", 1, "shell", "2 x 2 m plaster ceiling tile, faces down, metric UVs."),
    "MediaBuiltin": (media_builtin, "Furniture", 3, "builtin", "Walnut media built-in 1.65 x 0.45 x 2.2 m. Period 1960. Base: four 20 mm inset doors with 3 mm reveals, brass offset knife hinges (pin on the pivot axis), vertical brass bar pulls at the meeting edges, centre divider, shelf each side. Open TV niche: deck top at 0.625 kept clear for a 21-inch CRT up to 0.45 m deep, V-grooved walnut back with a brass-ringed cord hole low right. Shelves with tops at 1.60 and 1.90; three brass dome cabinet lights (25 W incandescent) under the shelves and top. Nodes Door_1..Door_4, pivot on each hinge edge (front corner): Door_1/Door_3 open with negative Y rotation, Door_2/Door_4 positive."),
    "ConsoleTable": (console_table, "Furniture", 3, "console", "Walnut sofa console 1.8 x 0.35 x 0.72 m: two flush drawers in the apron (2 mm reveals) with full drawer boxes on hardwood runners and brass mushroom knobs, lower shelf, tapered octagonal legs. Nodes Drawer_1/Drawer_2, pivot = closed front-face centre; translate +Z up to 0.2 m."),
    "CoffeeTable": (coffee_table, "Furniture", 3, "coffee", "Squircle walnut coffee table 1.3 x 0.65 x 0.40 m: 35 mm top with knife-edge underside bevel and eased arris, four splayed turned legs socketed in turned mounting blocks, brass ferrules with rolled lips."),
    "SideTable": (side_table, "Furniture", 3, "side", "Round walnut side table 0.5 m dia, 0.58 m tall: bevelled 25 mm top, three splayed turned legs in mounting blocks, bevelled lower shelf, brass ferrules."),
}

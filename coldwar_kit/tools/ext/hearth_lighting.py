"""Lighting + hearth (owner: lighting-and-hearth worker).

Lamps get cords, plugs, harps, sockets with switches, real bulbs, liners, seams, diffusers and felt pads;
the bulb is its own node ("Bulb") and every emitter exports a light anchor (LIGHTS).
The fireplace gets a splayed firebrick firebox with soot falloff, throat, damper and steel lintel; the fire
now burns on a cast-iron grate with split logs. New hearth props: screen, tool set, firewood holder.

Shared fire origin: FireplaceFire and Fireplace_Grate_Logs are authored around the same origin, the firebox
floor centre = FireplaceBreast space (0, 0.17, 0.0). Place both at  breast_transform * T(0, 0.17, 0).

Lit-state contract (lamps):
  node "Bulb"  bulb glass, shipped ON (M_BulbOn). Off: swap to M_LampBulbOff. Disable shadow casting on it.
  M_LinenShadeLit  shade + liner + diffuser, shipped ON (emissive weave = light through linen).
                   Off: swap the slot to M_LinenShade (same textures, no emission).
  node "Cord"  cord, plug (and foot switch): hide it if your level dresses cords with splines.
"""
import math
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, hull_box, hull_prism, T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put, chaikin, sphere, torus_ring, vquad, world_uv
from materials import tint, lin

# ====================================================================== materials
MATS = {
    # lit variant of the existing M_LinenShade: emission textured by the weave so the cloth structure glows through
    "M_LinenShadeLit": dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.12, rough=0.9, nscale=0.5, color=tint((236, 226, 204)),
                            double=True, emit_tex="T_Weave_BC.jpg", emit=(1.0, 0.64, 0.34), emit_strength=1.3),
    "M_LampBulbOff":    dict(color=lin(238, 234, 226), rough=0.3),                 # frosted glass, off state (swap target)
    # period zip cord (SPT-1 rubber, brown) and its molded plug / Bakelite switch share one material
    "M_LampCord":       dict(color=lin(84, 58, 40), rough=0.42),
    "M_LampFelt":       dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.03, rough=0.97, nscale=1.2, color=tint((58, 62, 46))),
    "M_CastIron":       dict(color=(0.032, 0.03, 0.028), metal=0.55, rough=0.78),
    "M_Firebrick":      dict(bc="T_Firebrick_BC.jpg", n="T_Firebrick_N.jpg", rough=0.93, nscale=1.0),
    "M_Firewood":       dict(bc="T_Firewood_BC.jpg", n="T_Firewood_N.jpg", rough=0.86, nscale=1.0),
    "M_HearthFlame":    dict(bc="T_HearthFlame_BC.png", unlit=True, blend=True, double=True),
    "M_FireScreenMesh": dict(bc="T_FireScreenMesh_BC.png", tile=0.04, metal=0.35, rough=0.55, color=(0.6, 0.6, 0.6), blend=True, double=True),
}

def _kelvin(k):
    """Tanner Helland blackbody approximation -> linear RGB (max channel 1)."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(max(v, 0), 255) / 255 for v in (r, g, b)]
    c = [v ** 2.2 for v in c]; m = max(c)
    return tuple(round(v / m, 4) for v in c)

# ====================================================================== small helpers
def tag(ms, node, pivot):
    for m in ms:
        m.node = node; m.pivot = tuple(float(v) for v in pivot)
    return ms

def align_y(d):
    """Rotation matrix taking +Y onto unit vector d."""
    d = np.asarray(d, float); d = d / np.linalg.norm(d); y = np.array([0, 1.0, 0])
    v = np.cross(y, d); s = np.linalg.norm(v); c = float(np.dot(y, d))
    M = np.eye(4)
    if s < 1e-9:
        if c < 0: M[:3, :3] = np.diag([1, -1, -1])
        return M
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    M[:3, :3] = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    return M

def simplify_path(P, turn_deg=5.0, max_len=0.10):
    """Drop points on straight runs: keep a point when the path turned more than turn_deg since the last kept one."""
    P = np.asarray(P, float); keep = [0]
    for i in range(1, len(P) - 1):
        a = P[i] - P[keep[-1]]; b = P[i + 1] - P[i]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if la < 1e-9 or lb < 1e-9: continue
        ang = math.degrees(math.acos(np.clip(np.dot(a, b) / la / lb, -1, 1)))
        if ang > turn_deg or la > max_len: keep.append(i)
    keep.append(len(P) - 1)
    return P[keep]

def poly(P3, UV, tris, mat, n=None):
    P3 = np.asarray(P3, float)
    if n is None:
        a, b, c = P3[tris[0][0]], P3[tris[0][1]], P3[tris[0][2]]
        n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
    m = Mesh(P3, np.tile(n, (len(P3), 1)), np.asarray(UV, float), tris, mat)
    return fix_winding(m)

def quad(P3, UV, mat, n):
    return poly(P3, UV, [(0, 1, 2), (0, 2, 3)], mat, np.asarray(n, float) / np.linalg.norm(n))

def box_at(x0, x1, y0, y1, z0, z1, mat):
    return put(box(x1 - x0, y1 - y0, z1 - z0, mat), T((x0 + x1) / 2, y0, (z0 + z1) / 2))

def hull_extrude(poly_xz, y0, y1):
    """Convex prism hull from a convex (x,z) polygon."""
    n = len(poly_xz)
    P = np.array([(x, y0, z) for x, z in poly_xz] + [(x, y1, z) for x, z in poly_xz])
    c = P.mean(0); I = []
    for i in range(n):
        j = (i + 1) % n; I += [(i, j, n + j), (i, n + j, n + i)]
    for i in range(1, n - 1): I += [(0, i + 1, i), (n, n + i, n + i + 1)]
    return fix_winding(Mesh(P, P - c, np.zeros((len(P), 2)), I, "UCX"))

# ---------------------------------------------------------------- cords, plugs, switches
CORD_R = 0.0015   # half-thickness of 18 AWG SPT-1 rubber zip cord (3.0 x 6.0 mm, two conductors side by side)

def zip_section(n):
    """Figure-8 cross-section (CCW), unit = CORD_R: two touching round conductors with a shallow web."""
    k = max(2, n // 2); pts = []
    for cx, a0, a1 in ((1.0, -110, 110), (-1.0, 70, 290)):
        for j in range(k + 1): a = D(a0 + (a1 - a0) * j / k); pts.append((cx + math.cos(a), math.sin(a) * .98))
    return pts

def cord_mesh(ctrl, q):
    pts = simplify_path(chaikin(ctrl, 4), Lq(q, 3.0, 8.0), Lq(q, .09, .2))
    return tube(pts, CORD_R, mat="M_LampCord", caps=(False, False), shape=zip_section(Lq(q, 6, 4)))

def plug_mesh(end, tangent, q):
    """Period molded rubber two-prong plug (non-polarised, equal blades, no ground pin) lying on the floor at the
    cord end, prongs pointing along tangent (xz)."""
    yaw = math.atan2(tangent[0], tangent[2])
    ms = [put(rbox(.025, .013, .027, .0045, 1, "M_LampCord"), T(0, 0, .027)),
          tube([(0, CORD_R, -.002), (0, .0045, .008), (0, .0065, .015)], [CORD_R * 1.6, .0042, .0058], Lq(q, 8, 6), "M_LampCord")]
    for x in (-.0064, .0064):
        ms.append(put(box(.0013, .0063, .0165, "M_Brass"), T(x, .0065 - .00315, .0405 + .008)))
    return [put(m, T(*end), Ry(yaw)) for m in ms]

def body_radius(profile, y):
    P = np.array(profile)
    for (r0, y0), (r1, y1) in zip(P[:-1], P[1:]):
        if (y0 - y) * (y1 - y) <= 0 and abs(y1 - y0) > 1e-9: return r0 + (r1 - r0) * (y - y0) / (y1 - y0)
    return P[:, 0].max()

def table_cord_ctrl(r_exit, y_exit, H, E, side):
    """Cord control points: out of the base at the back, across the table top, over the back edge (distance E
    behind the lamp, table height H), down to the floor and ~1 m along it toward -Z."""
    r = CORD_R; fy = -H + r; xs = side
    ctrl = [(0, y_exit, -(r_exit - .008)), (0, y_exit, -(r_exit + .006)), (0, y_exit - .006, -(r_exit + .018)),
            (.003 * xs, r + .002, -(r_exit + .036)), (.008 * xs, r, -(r_exit + .06)), (.012 * xs, r, -(E - .035)), (.012 * xs, r, -(E - .012))]
    for a in (0, 25, 50, 75, 90):                                     # wrap the table edge
        ctrl.append((.012 * xs, r * math.cos(D(a)), -E - r * math.sin(D(a))))
    ctrl += [(.012 * xs, -.03, -E - r - .002), (.013 * xs, -.18, -E - .008), (.015 * xs, -H * .55, -E - .02),
             (.02 * xs, -H + .10, -E - .04), (.03 * xs, -H + .025, -E - .085), (.04 * xs, fy, -E - .15),
             (.08 * xs, fy, -E - .35), (.05 * xs, fy, -E - .58), (-.01 * xs, fy, -E - .80), (.02 * xs, fy, -E - .98), (.05 * xs, fy, -E - 1.06)]
    return ctrl

# ---------------------------------------------------------------- socket + bulb (upright local frame, socket cap bottom at y=0)
BULB_C = .132          # bulb glass centre above the socket bottom
def socket_bulb(q):
    """Brass socket (cap, shell, lip) with turn knob, E26 base and frosted A19 glass.
    Returns (hardware, glass) in an upright frame; glass goes in node Bulb."""
    sock = (Prof(0, 0).line(.0165, 0).line(.0185, .003).line(.0185, .02).line(.0176, .023).line(.0176, .058)
            .line(.0168, .061).line(.0132, .063).line(.0125, .06).pts())
    hw = [lathe(sock, Lq(q, 18, 12, 8), "M_Brass", sharp=50)]
    if q < 2:
        hw.append(tube([(.017, .011, 0), (.027, .011, 0)], .0022, 6, "M_Brass"))
        hw.append(put(rbox(.009, .013, .0045, .0015, Lq(q, 1, 0), "M_Brass"), T(.0305, .0045, 0)))     # thumb key
    hw.append(lathe([(0, .06), (.0122, .06), (.0128, .064), (.0122, .068), (.0128, .072), (.0122, .076), (.0126, .080), (0, .081)], Lq(q, 12, 8, 6), "M_Brass"))
    n = Lq(q, 6, 4, 2)
    glass = Prof(0, .0785).line(.0122, .0785).bez((.015, .097), (.0295, .11), (.0298, .14), n).arc(0, .14, .0298, 0, 90, n).pts()
    return hw, [lathe(glass, Lq(q, 18, 12, 8), "M_BulbOn", sharp=60)]

# ====================================================================== TABLE LAMP
def table_lamp(glaze, H_tab, E_edge, side=1):
    """Gourd ceramic lamp on a felt pad. Brass neck, harp + finial, brass socket with turn knob, frosted A19
    bulb (node Bulb), linen shade with liner, rolled edges, back seam, fabric top diffuser on the spider.
    Cord exits at the back of the foot and is authored for a table of height H_tab whose back edge is E_edge
    behind the lamp centre."""
    def build(q):
        seg = Lq(q, 28, 18, 12); n = Lq(q, 7, 5, 3); ms = []
        y0 = .002 if q < 2 else 0.0
        body = (Prof(0, y0).line(.050, y0).line(.055, y0 + .003).line(.057, y0 + .012)
                .bez((.085, .03), (.126, .09), (.122, .17), n).bez((.117, .25), (.046, .27), (.032, .31), n)
                .line(.036, .318).line(.034, .326).line(0, .326).pts())
        ms.append(lathe(body, seg, glaze, sharp=50))
        if q < 2: ms.append(lathe([(0, 0), (.051, 0), (.051, .002), (0, .002)], Lq(q, 24, 16), "M_LampFelt"))   # felt pad
        # brass neck cap, nipple, saddle
        ms.append(lathe(Prof(0, .325).line(.031, .325).line(.033, .328).bez((.03, .335), (.02, .337), (.012, .338), 3).line(0, .338).pts(), Lq(q, 24, 16, 8), "M_Brass"))
        ms.append(tube([(0, .337, 0), (0, .398, 0)], .0085, Lq(q, 10, 8, 6), "M_Brass", caps=(False, True)))
        # socket with turn knob, E26 base, frosted A19 (node Bulb)
        hw, gl = socket_bulb(q)
        ms += [put(m, T(0, .398, 0)) for m in hw]
        ms += tag([put(m, T(0, .398, 0)) for m in gl], "Bulb", (0, .398 + BULB_C, 0))
        # harp (saddle + wire inverted U) + finial
        ys, yt = .405, .612
        if q < 2:
            ms.append(put(rbox(.074, .004, .012, .0015, Lq(q, 1, 0), "M_Brass"), T(0, .399, 0)))
            for sx in (-1, 1):
                ms.append(tube([(sx * .033, .396, 0), (sx * .033, .414, 0)], .0045, 8, "M_Brass"))
            hp = chaikin([(-.033, .41, 0), (-.05, .46, 0), (-.057, .53, 0), (-.05, .585, 0), (-.022, .608, 0), (0, yt - .002, 0),
                          (.022, .608, 0), (.05, .585, 0), (.057, .53, 0), (.05, .46, 0), (.033, .41, 0)], 3)
            ms.append(tube(simplify_path(hp, Lq(q, 6, 14)), .0024, Lq(q, 6, 5), "M_Brass"))
            ms.append(tube([(0, yt - .004, 0), (0, yt + .012, 0)], .003, 6, "M_Brass"))
            ms.append(lathe([(0, yt + .0035), (.007, yt + .0035), (.0075, yt + .006), (.004, yt + .009), (.0045, yt + .012), (0, yt + .012)], Lq(q, 12, 8), "M_Brass"))
        ms.append(sphere(.0125, Lq(q, 12, 8, 6), Lq(q, 8, 6, 4), "M_Brass", (0, yt + .024, 0)))
        if q >= 2: ms.append(tube([(0, .46, 0), (0, yt + .012, 0)], .003, 4, "M_Brass"))
        # spider washer + 3 spokes to the top ring
        ms.append(lathe([(0, yt), (.012, yt), (.012, yt + .0035), (0, yt + .0035)], Lq(q, 12, 8, 6), "M_Brass"))
        if q < 2:
            for k in range(3):
                a = D(90 + 120 * k)
                ms.append(tube([(.01 * math.cos(a), yt + .0018, .01 * math.sin(a)), (.1475 * math.cos(a), yt + .0018, .1475 * math.sin(a))], .0018, 4, "M_Brass"))
        # shade: linen outer, liner, rolled top/bottom bindings, seam at the back, fabric diffuser on the spider
        sh = "M_LinenShadeLit"; yb = .372; sseg = Lq(q, 40, 26, 14)
        ms.append(lathe([(.19, yb), (.15, yt)], sseg, sh))
        if q < 2:
            ms.append(lathe([(.1485, yt), (.1885, yb)], sseg, sh))
            ms.append(torus_ring(.1493, .0026, yt, sseg, sh, 3))
            ms.append(torus_ring(.1893, .0026, yb, sseg, sh, 3))
            ms.append(lathe([(.1906, yb + .004), (.1506, yt - .004)], 2, sh, arc=(178.6, 181.4)))      # seam overlap, back (-Z)
        ms += [lathe([(0, yt - .0028), (.1478, yt - .0028)], sseg, sh), lathe([(.1478, yt - .0006), (0, yt - .0006)], sseg, sh)]   # diffuser faces
        # cord out of the back of the foot -> table -> over the edge -> floor -> plug   (node Cord)
        if q < 2:
            ye = .022; re = body_radius(body, ye)
            ctrl = table_cord_ctrl(re, ye, H_tab, E_edge, side)
            cm = [cord_mesh(ctrl, q), put(lathe([(0, 0), (.0058, 0), (.0062, .003), (.0052, .007), (0, .007)], 10, "M_Brass", sharp=50), T(0, ye, -re + .002), Rx(D(-90)))]
            end = np.array(ctrl[-1]); tg = end - np.array(ctrl[-2]); tg[1] = 0
            cm += plug_mesh(end - (0, CORD_R, 0), tg / np.linalg.norm(tg), q)
            ms += tag(cm, "Cord", (0, ye, -re))
        return ms, [hull_prism(0, 0, .122, .122, 0, .33), hull_prism(0, 0, .19, .15, yb, yt)]
    return build

# ====================================================================== READING FLOOR LAMP
def reading_lamp(q):
    """Weighted black-steel base on a felt ring, two-piece stem with brass couplers, brass knuckle and crook arm,
    downward brass socket with turn knob, hanging A19 (node Bulb), linen drum with liner, bindings, back seam and a
    fabric top diffuser (annulus round the socket); cord from the back of the base with an inline foot switch."""
    seg = Lq(q, 32, 20, 10); ms = []
    base = (Prof(0, .0015).line(.131, .0015).arc(.131, .0075, .006, -90, 0, Lq(q, 3, 2, 1)).line(.137, .012)
            .arc(.131, .012, .006, 0, 90, Lq(q, 3, 2, 1)).bez((.09, .021), (.04, .026), (.022, .028), Lq(q, 4, 2, 1))
            .line(.02, .03).line(.018, .045).line(0, .045).pts())
    ms.append(lathe(base, seg, "M_BlackSteel", sharp=50))
    if q < 2: ms.append(lathe([(0, 0), (.12, 0), (.12, .0015), (0, .0015)], Lq(q, 24, 16), "M_LampFelt"))
    ms.append(tube([(0, .04, 0), (0, 1.338, 0)], .011, Lq(q, 12, 8, 6), "M_BlackSteel", caps=(False, False)))
    for y in ((.70,) if q < 2 else ()):
        ms.append(lathe([(0, y - .007), (.0125, y - .007), (.013, y - .005), (.013, y + .005), (.0125, y + .007), (0, y + .007)], Lq(q, 12, 8), "M_Brass"))
    ms.append(lathe([(0, 1.334), (.0125, 1.334), (.013, 1.338), (0, 1.338)], Lq(q, 12, 8, 6), "M_Brass"))
    ms.append(sphere(.018, Lq(q, 14, 10, 6), Lq(q, 8, 6, 4), "M_Brass", (0, 1.354, 0)))
    zc = .26; ysk = 1.532
    arm = chaikin([(0, 1.36, 0), (0, 1.50, 0), (0, 1.585, .05), (0, 1.612, .16), (0, 1.595, .245), (0, 1.565, zc), (0, ysk + .004, zc)], Lq(q, 3, 2, 1))
    ms.append(tube(simplify_path(arm, Lq(q, 5, 9, 14)), .0075, Lq(q, 10, 6, 4), "M_Brass"))
    # socket hangs from the arm, opening down: upright socket+bulb mirrored in Y about the socket cap
    hw, gl = socket_bulb(q); Mf = chain(T(0, ysk, zc), S(1, -1, 1))
    ms += [m.xf(Mf) for m in hw]
    ms += tag([m.xf(Mf) for m in gl], "Bulb", (0, ysk - BULB_C, zc))
    # shade 0.34 dia drum, 1.33-1.55
    sh = "M_LinenShadeLit"; ys0, ys1, R = 1.31, 1.53, .17; sseg = Lq(q, 48, 28, 14)
    ms.append(put(lathe([(R, ys0), (R, ys1)], sseg, sh), T(0, 0, zc)))
    if q < 2:
        ms.append(put(lathe([(R - .0015, ys1), (R - .0015, ys0)], sseg, sh), T(0, 0, zc)))
        for y in (ys0, ys1): ms.append(put(torus_ring(R - .0007, .0026, y, sseg, sh, 3), T(0, 0, zc)))
        ms.append(put(lathe([(R + .0006, ys0 + .004), (R + .0006, ys1 - .004)], 2, sh, arc=(178.7, 181.3)), T(0, 0, zc)))
        # uno ring round the socket + 3 spokes up to the top ring
        ms.append(put(torus_ring(.0212, .0026, ys1 - .0015, Lq(q, 16, 10), "M_Brass", 4), T(0, 0, zc)))
        for k in range(3):
            a = D(90 + 120 * k)
            ms.append(tube([(.022 * math.cos(a), ys1 - .0015, zc + .022 * math.sin(a)), ((R - .003) * math.cos(a), ys1 - .0015, zc + (R - .003) * math.sin(a))], .0018, 4, "M_Brass"))
    # fabric top diffuser (annulus, hole for socket)
    ms += [put(lathe([(.03, ys1 - .0058), (R - .002, ys1 - .0058)], sseg, sh), T(0, 0, zc)), put(lathe([(R - .002, ys1 - .0036), (.03, ys1 - .0036)], sseg, sh), T(0, 0, zc))]
    # cord: out of the back rim of the base, inline foot switch, ~1.2 m to the plug  (node Cord)
    if q < 2:
        r = CORD_R; ye = .011
        ctrl = [(0, ye, -.124), (0, ye, -.141), (0, .006, -.152), (0, r, -.17), (.01, r, -.24), (.035, r, -.33),
                (.045, r, -.40), (.045, .006, -.445), (.045, .008, -.48), (.045, .008, -.52), (.045, .006, -.555), (.045, r, -.60),
                (.03, r, -.72), (-.02, r, -.90), (.01, r, -1.08), (.05, r, -1.22), (.07, r, -1.30)]
        cm = [cord_mesh(ctrl, q), put(lathe([(0, 0), (.0058, 0), (.0062, .003), (.0052, .007), (0, .007)], 10, "M_Brass", sharp=50), T(0, ye, -.1335), Rx(D(-90)))]
        # round Bakelite foot-tap switch with a push cap
        cm.append(put(lathe(Prof(0, 0).line(.031, 0).arc(.031, .004, .004, -90, 0, 2).line(.035, .006).bez((.032, .016), (.02, .02), (.014, .021), Lq(q, 4, 2)).line(0, .021).pts(),
                            Lq(q, 20, 12), "M_LampCord", sharp=50), T(.045, 0, -.50)))
        cm.append(put(lathe([(0, .019), (.012, .019), (.0125, .024), (.010, .0265), (0, .0268)], Lq(q, 14, 10), "M_LampCord", sharp=50), T(.045, 0, -.50)))
        end = np.array(ctrl[-1]); tg = end - np.array(ctrl[-2]); tg[1] = 0
        cm += plug_mesh(end - (0, CORD_R, 0), tg / np.linalg.norm(tg), q)
        ms += tag(cm, "Cord", (0, ye, -.134))
    return ms, [hull_prism(0, 0, .137, .137, 0, .045), hull_box(0, .69, 0, .03, 1.30, .03), hull_prism(0, zc, R, R, ys0, 1.615)]

# ====================================================================== SPUTNIK PENDANT
SPUT_HUB = np.array((0, -.42, 0))
def sputnik_dirs():
    gold = math.pi * (3 - math.sqrt(5)); dirs = []
    for k in range(16):
        y = 1 - 2 * (k + .5) / 16; r = math.sqrt(1 - y * y); a = gold * k
        if y < .8: dirs.append(np.array((r * math.cos(a), y, r * math.sin(a))))
    return dirs[:12]

def sputnik(q):
    """Ceiling item, origin at the ceiling. Domed canopy with hex locking nut, 13 mm stem with a mid coupler,
    collar into a 100 mm hub with bottom finial; 12 arms with root collars, socket cups with rolled lips,
    E12 bases and 48 mm frosted globes (node Bulb)."""
    ms = []; hub = SPUT_HUB
    can = Prof(0, -.031).line(.012, -.031).bez((.03, -.031), (.058, -.024), (.064, -.008), Lq(q, 5, 3, 2)).line(.066, -.002).line(.066, 0).line(0, 0).pts()
    ms.append(lathe(can, Lq(q, 32, 20, 12), "M_Brass", sharp=40))
    ms.append(lathe([(0, -.043), (.011, -.043), (.011, -.031), (0, -.031)], 6, "M_Brass", sharp=40))         # hex locking nut
    if q < 2: ms.append(sphere(.0085, Lq(q, 10, 8), Lq(q, 6, 4), "M_Brass", (0, -.047, 0)))                  # swivel ball
    ms.append(tube([(0, -.047, 0), (0, hub[1] + .05, 0)], .0065, Lq(q, 10, 8, 6), "M_Brass", caps=(False, False)))
    if q < 2:
        ms.append(lathe([(0, -.235), (.0085, -.235), (.009, -.233), (.009, -.221), (.0085, -.219), (0, -.219)], Lq(q, 12, 8), "M_Brass"))   # coupler
        ms.append(lathe([(0, hub[1] + .046), (.0125, hub[1] + .046), (.0105, hub[1] + .058), (0, hub[1] + .058)], Lq(q, 14, 10), "M_Brass"))  # collar
    ms.append(sphere(.05, Lq(q, 18, 14, 8), Lq(q, 12, 8, 5), "M_Brass", tuple(hub)))
    ms.append(sphere(.011, Lq(q, 10, 8, 5), Lq(q, 6, 4, 3), "M_Brass", tuple(hub + (0, -.058, 0))))               # bottom finial
    cup = Prof(.0045, 0).line(.0085, 0).line(.0112, .005).line(.0112, .026).line(.0128, .0272).line(.0098, .029).pts()
    glass = Prof(0, .032).line(.0048, .032).bez((.0085, .036), (.024, .040), (.024, .058), Lq(q, 3, 2, 2)).arc(0, .058, .024, 0, 90, Lq(q, 4, 3, 2)).pts()
    bulbs = []
    for d in sputnik_dirs():
        M = chain(T(*(hub + d * .275)), align_y(d))
        ms.append(tube([hub + d * .046, hub + d * .278], .0045, Lq(q, 8, 6, 4), "M_Brass", caps=(False, False)))
        if q < 1: ms.append(lathe([(0, .046), (.0078, .046), (.0068, .054), (0, .054)], 8, "M_Brass").xf(chain(T(*hub), align_y(d))))
        if q < 2:
            ms.append(lathe(cup, Lq(q, 10, 8), "M_Brass", sharp=45).xf(M))
            if q < 1: ms.append(lathe([(0, .028), (.006, .028), (.0056, .032), (0, .033)], 8, "M_Brass").xf(M))
            bulbs.append(lathe(glass, Lq(q, 10, 8), "M_BulbOn", sharp=60).xf(M))
        else:
            ms.append(tube([hub + d * .275, hub + d * .304], .0112, 5, "M_Brass"))
            bulbs.append(sphere(.024, 6, 4, "M_BulbOn", tuple(hub + d * .334)))
    ms += tag(bulbs, "Bulb", tuple(hub))
    return ms, [hull_box(0, hub[1], 0, .72, .66, .72), hull_prism(0, 0, .066, .066, -.045, 0, 12)]

# ====================================================================== FIREPLACE BREAST
# Firebox (breast space): opening 0.9 x 0.5 (x +-0.45, y 0.17-0.67, front face z 0.15). Rumford-style splayed
# cheeks to a 0.62 m back at z -0.12, back wall vertical to 0.45 then sloping forward to the throat at z -0.02,
# throat slot between the back and the lintel wall (z 0.07) closed by a cast-iron damper at y 0.76.
OX, FY0, FY1, ZF, ZB, XB, YS, ZT, YT, ZL, YD, YSC = .45, .17, .67, .15, -.12, .31, .45, -.02, .74, .07, .76, .95
A_FB = 1.4            # firebrick atlas: 1024 px = 1.4 m (0.73 px/mm)
LC = math.hypot(OX - XB, ZF - ZB); SL = math.hypot(ZT - ZB, YT - YS)
FIRE_ORIGIN = (0.0, FY0, 0.0)   # FireplaceFire + Fireplace_Grate_Logs origin in FireplaceBreast space
def cheek_x(z): return XB + (OX - XB) * (z - ZB) / (ZF - ZB)

def firebox(q):
    """Firebrick surfaces with unique atlas UVs (layout shared with tex_firebrick)."""
    ms = []; A = A_FB; fb = "M_Firebrick"
    uvb = lambda x, h: ((.7 + x) / A, (.95 - h) / A)
    h1 = YS - FY0
    ms.append(quad([(-XB, FY0, ZB), (XB, FY0, ZB), (XB, YS, ZB), (-XB, YS, ZB)], [uvb(-XB, 0), uvb(XB, 0), uvb(XB, h1), uvb(-XB, h1)], fb, (0, 0, 1)))
    xt = cheek_x(ZT); ns = np.array((0, -(ZT - ZB), YT - YS)); ns /= np.linalg.norm(ns)
    ms.append(quad([(-XB, YS, ZB), (XB, YS, ZB), (xt, YT, ZT), (-xt, YT, ZT)], [uvb(-XB, h1), uvb(XB, h1), uvb(xt, h1 + SL), uvb(-xt, h1 + SL)], fb, ns))
    ms.append(quad([(-xt, YT, ZT), (xt, YT, ZT), (xt, YD, ZT), (-xt, YD, ZT)], [uvb(-xt, h1 + SL), uvb(xt, h1 + SL), uvb(xt, h1 + SL + YD - YT), uvb(-xt, h1 + SL + YD - YT)], fb, (0, 0, 1)))
    # cheeks
    Q = [(ZB, FY0), (ZF, FY0), (ZF, FY1), (ZL, FY1), (ZL, YD), (ZT, YD), (ZT, YT), (ZB, YS)]
    tris = [(0, 1, 2), (0, 2, 3), (0, 3, 7), (7, 3, 6), (3, 4, 5), (3, 5, 6)]
    for s in (-1, 1):
        P3 = [(s * cheek_x(z), y, z) for z, y in Q]
        sc = [(z - ZB) / (ZF - ZB) * LC for z, y in Q]
        UV = [((.32 - c) / A if s < 0 else (1.08 + c) / A, (.95 - (y - FY0)) / A) for c, (z, y) in zip(sc, Q)]
        n = np.array((-s * (ZF - ZB), 0, OX - XB)); ms.append(poly(P3, UV, tris, fb, n / np.linalg.norm(n)))
    # floor
    xb = cheek_x(ZB); uvf = lambda x, z: ((.7 + x) / A, (.95 + z - ZB) / A)
    ms.append(quad([(-xb, FY0, ZB), (xb, FY0, ZB), (OX, FY0, ZF), (-OX, FY0, ZF)], [uvf(-xb, ZB), uvf(xb, ZB), uvf(OX, ZF), uvf(-OX, ZF)], fb, (0, 1, 0)))
    if q < 2:   # lintel wall inner face above the opening, sooted
        xl = cheek_x(ZL); uvl = lambda x, y: ((.7 + x) / A, (.05 + YD - y) / A)
        ms.append(quad([(-xl, FY1, ZL), (xl, FY1, ZL), (xl, YD, ZL), (-xl, YD, ZL)], [uvl(-xl, FY1), uvl(xl, FY1), uvl(xl, YD), uvl(-xl, YD)], fb, (0, 0, -1)))
    return ms

def stone_shell(H, st, W=.85, D0=-.15, D1=.15):
    """Breast as one welded outer shell (no internal faces, no coincident box seams that the vertex-AO bake
    and lightmap charts used to pick up as vertical lines): front face with the firebox opening cut out,
    ends, top and back (bottom sits on the hearth, omitted). Metric box UVs, courses continue round corners."""
    xs = [-W, -OX, OX, W]; ys = [0, FY0, FY1, H]
    P = np.array([(x, y, D1) for y in ys for x in xs]); I = []
    for j in range(3):
        for i in range(3):
            if i == 1 and j == 1: continue
            a = j * 4 + i; I += [(a, a + 1, a + 5), (a, a + 5, a + 4)]
    parts = [fix_winding(Mesh(P, np.tile((0, 0, 1), (len(P), 1)), np.zeros((len(P), 2)), I, st))]
    parts.append(quad([(W, 0, D1), (W, 0, D0), (W, H, D0), (W, H, D1)], np.zeros((4, 2)), st, (1, 0, 0)))
    parts.append(quad([(-W, 0, D0), (-W, 0, D1), (-W, H, D1), (-W, H, D0)], np.zeros((4, 2)), st, (-1, 0, 0)))
    parts.append(quad([(-W, H, D1), (W, H, D1), (W, H, D0), (-W, H, D0)], np.zeros((4, 2)), st, (0, 1, 0)))
    parts.append(quad([(W, 0, D0), (-W, 0, D0), (-W, H, D0), (W, H, D0)], np.zeros((4, 2)), st, (0, 0, -1)))
    m = merge(parts); m.mat = st; box_uv(m, 0); return m

def fireplace_breast(q):
    """Coursed limestone chimney breast 1.7 x 0.30 x 2.42 m with an open 0.9 x 0.5 m firebox: splayed firebrick
    cheeks, sloped back, sooted throat, cast-iron damper with lip, black-steel surround and angle lintel."""
    H = 2.42; st = "M_LimestoneBlocks"
    stone = [stone_shell(H, st)]
    if q >= 2: ms_extra = [quad([(-OX, YD, ZB), (OX, YD, ZB), (OX, YD, ZL), (-OX, YD, ZL)], np.zeros((4, 2)), "M_PaintBlack", (0, -1, 0))]
    else: ms_extra = []
    ms = stone + firebox(q) + ms_extra
    if q < 2:
        ci = "M_CastIron"; xt, xl = cheek_x(ZT), cheek_x(ZL)
        ms.append(box_at(-xl + .004, xl - .004, YD - .018, YD + .004, ZL - .012, ZL, ci))                 # damper front lip
        ms.append(box_at(-xt, xt, YD - .004, YD + .004, ZT, ZT + .014, ci))                              # back flange
        for s in (-1, 1): ms.append(box_at(s * xt - .008 if s > 0 else -xt, s * xt + .0 if s > 0 else -xt + .008, YD - .004, YD + .004, ZT, ZL, ci))
        if q < 1:
            plate = put(box(2 * xt - .02, .005, .066, ci), T(0, 0, .033))
            ms.append(put(plate, T(0, YD + .004, ZT + .012), Rx(D(-62))))                               # damper plate, open
        sm = box_at(-.43, .43, YD - .006, YSC, ZT - .012, ZL + .012, "M_PaintBlack").flip()              # smoke chamber (inside faces)
        ms.append(sm)
    fr = Lq(q, .003, .003, 0); fs = Lq(q, 1, 1, 0); bs = "M_BlackSteel"
    ms += [put(rbox(.96, .03, .012, fr, fs, bs), T(0, .665, .156)), put(rbox(.96, .03, .012, fr, fs, bs), T(0, .14, .156)),
           put(rbox(.03, .555, .012, fr, fs, bs), T(-.465, .14, .156)), put(rbox(.03, .555, .012, fr, fs, bs), T(.465, .14, .156))]
    ms.append(box_at(-.465, .465, FY1 - .006, FY1, ZL, .156, bs))                                         # angle lintel, horizontal leg
    hulls = [hull_box(-.65, H / 2, 0, .4, H, .3), hull_box(.65, H / 2, 0, .4, H, .3), hull_box(0, FY0 / 2, 0, .9, FY0, .3),
             hull_box(0, (FY1 + H) / 2, 0, .9, H - FY1, .3), hull_box(0, (FY0 + FY1) / 2, (ZB - .15) / 2, .9, FY1 - FY0, ZB + .15),
             hull_extrude([(XB, ZB), (OX, ZB), (OX, ZF)], FY0, FY1), hull_extrude([(-OX, ZB), (-XB, ZB), (-OX, ZF)], FY0, FY1)]
    return ms, hulls

# ====================================================================== LOGS
EG_RHO = .075                       # end-grain disc radius in the firewood atlas
def log_mesh(L, R, theta, q, seed, char=False, endv=(0, 1), u0=None):
    """Split firewood piece along +X, pith at the origin, bark arc facing +Y (before placement).
    theta = wedge angle in degrees (90 quarter, 180 half round). Firewood atlas UVs:
    bark v .00-.42 | split .42-.64 | char .64-.84 | end-grain discs .84-1 (5 variants)."""
    rng = np.random.default_rng(seed); u0 = rng.uniform(0, 1) if u0 is None else u0
    nb = Lq(q, 9, 5, 3); nl = Lq(q, 6, 3, 1)
    th = D(theta); angs = np.linspace(-th / 2, th / 2, nb)
    rj = 1 + rng.normal(0, .025, nb); rj[[0, -1]] = 1
    bark2 = np.c_[R * rj * np.sin(angs), R * rj * np.cos(angs)]            # (z, y)
    apex = np.array((0.0, 0.0)) if theta < 179 else np.array((0.0, rng.uniform(-.004, .004)))
    def mid(a, b): return a + (b - a) * .5 + rng.normal(0, .004, 2) if q == 0 else None
    sA = [bark2[-1], mid(bark2[-1], apex), apex]; sB = [apex, mid(apex, bark2[0]), bark2[0]]
    sA = [p for p in sA if p is not None]; sB = [p for p in sB if p is not None]
    xs = np.linspace(-L / 2, L / 2, nl + 1)
    sc = 1 + rng.normal(0, .03, nl + 1) - .03 * (xs / L); bow = rng.normal(0, .004, 2)
    def ring(sec, i):
        f = 1 - (2 * xs[i] / L) ** 2
        return np.array([(xs[i] + rng.normal(0, .0) , p[1] * sc[i] + bow[1] * f, p[0] * sc[i] + bow[0] * f) for p in sec])
    rng_state = rng.bit_generator.state
    def strip(sec, kind):
        rng.bit_generator.state = rng_state
        rings = [ring(sec, i) for i in range(nl + 1)]
        n = len(sec); P = np.vstack(rings); I = []
        for i in range(nl):
            for k in range(n - 1):
                a, b, c, d = i * n + k, i * n + k + 1, (i + 1) * n + k, (i + 1) * n + k + 1
                I += [(a, c, d), (a, d, b)]
        sec = np.asarray(sec)
        if kind == "bark":
            Nn = np.c_[np.zeros(len(P)), P[:, 1], P[:, 2]]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sec, axis=0), axis=1))]
            v = .02 + np.tile(s, nl + 1) / .22 * .38
        else:
            e = sec[-1] - sec[0]; nn = np.array((e[1], -e[0])); c = sec.mean(0)
            if np.dot(nn, c) < 0: nn = -nn        # away from the log centre (bark side is +y)
            nn = -nn if np.dot(nn, c - (bark2.mean(0))) > 0 else nn
            Nn = np.tile((0, nn[1], nn[0]), (len(P), 1))
            d = np.linalg.norm(np.vstack([sec] * (nl + 1)), axis=1)
            v = (.66 if char else .44) + d / .10 * (.16 if char else .18)
        UV = np.c_[u0 + (P[:, 0] + L / 2) / .5, v]
        m = fix_winding(Mesh(P, Nn, UV, I, "M_Firewood"))
        return weld_normals(m) if kind == "bark" else m
    parts = [strip(list(bark2), "bark"), strip(sA, "split"), strip(sB, "split")]
    # outward normal sanity for split faces: point away from the section centroid
    cen = np.r_[bark2, [apex]].mean(0)
    for m in parts[1:]:
        c2 = m.P[:, [2, 1]].mean(0) - cen; n2 = m.N[0, [2, 1]]
        if np.dot(c2, n2) < 0: m.N = -m.N; fix_winding(m)
    sec = list(bark2) + sA[1:-1] + [apex] + sB[1:-1]
    for end, sgn in ((0, -1), (nl, 1)):
        rng.bit_generator.state = rng_state
        rr = [ring(sec, i) for i in range(nl + 1)][end]
        c = rr.mean(0); P = np.vstack([c, rr]); k = len(rr)
        I = [(0, 1 + j, 1 + (j + 1) % k) for j in range(k)]
        var = endv[0] if sgn < 0 else endv[1]; cu, cv = .1 + .2 * var, .92
        rel = np.r_[[np.r_[c[2], c[1]]], np.c_[rr[:, 2], rr[:, 1]]] / (R * 1.0) * EG_RHO * .92
        UV = np.c_[cu + rel[:, 0], cv - rel[:, 1]]
        parts.append(fix_winding(Mesh(P, np.tile((sgn, 0, 0), (len(P), 1)), UV, I, "M_Firewood")))
    return parts

def height_below(pts, meshes):
    """Max y of the support triangles directly under each point (x,z); -inf where none."""
    T3 = np.vstack([m.P[m.I] for m in meshes]); out = np.full(len(pts), -np.inf)
    a, b, c = T3[:, 0], T3[:, 1], T3[:, 2]
    for i, p in enumerate(pts):
        v0 = c[:, [0, 2]] - a[:, [0, 2]]; v1 = b[:, [0, 2]] - a[:, [0, 2]]; v2 = p[[0, 2]] - a[:, [0, 2]]
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01; ok = np.abs(den) > 1e-14
        u = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, den, 1), -1); v = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, den, 1), -1)
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        if hit.any(): out[i] = (a[hit, 1] + u[hit] * (c[hit, 1] - a[hit, 1]) + v[hit] * (b[hit, 1] - a[hit, 1])).max()
    return out

def height_above(pts, meshes):
    """Min y of the triangles directly over each point (x,z); +inf where none."""
    neg = [Mesh(m.P * (1, -1, 1), m.N, m.UV, m.I, m.mat) for m in meshes]
    return -height_below(pts, neg)

def place_log(parts, M, support=None, floor=None):
    """Transform log parts by M, then drop them straight down onto support meshes (or onto y = floor).
    Contact is tested both ways (log vertices over support faces, support vertices under log faces)."""
    ps = [m.xf(M) for m in parts]; P = np.vstack([m.P for m in ps])
    if support:
        h = height_below(P, support); ok = np.isfinite(h)
        dy = (P[ok, 1] - h[ok]).min() if ok.any() else 0.0
        SP = np.vstack([m.P for m in support]); lo, hi = P.min(0), P.max(0)
        SP = SP[(SP[:, 0] > lo[0]) & (SP[:, 0] < hi[0]) & (SP[:, 2] > lo[2]) & (SP[:, 2] < hi[2])]
        if len(SP):
            ha = height_above(SP, ps); ok2 = np.isfinite(ha)
            if ok2.any(): dy = min(dy, (ha[ok2] - SP[ok2, 1]).min())
    else:
        dy = P[:, 1].min() - floor
    return [put(m, T(0, -dy, 0)) for m in ps]

def ember_shell(parts, off=.0008):
    out = []
    for m in parts:
        t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        sel = fn[:, 1] < -.3
        if not sel.any(): continue
        P = t[sel].reshape(-1, 3) + np.repeat(fn[sel], 3, 0) * off
        out.append(Mesh(P, np.repeat(fn[sel], 3, 0), P[:, [0, 2]] / .25, np.arange(len(P)).reshape(-1, 3), "M_Embers"))
    return out

# ====================================================================== GRATE + LOGS + FIRE
SQ = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
def grate(q):
    ci = "M_CastIron"; ms = []; sq = SQ if q < 2 else None; sgm = Lq(q, 3, 2, 1)
    for x in np.linspace(-.18, .18, 6 if q < 2 else 4):
        path = chaikin([(x, .075, .105), (x, .075, -.055), (x, .084, -.088), (x, .12, -.103), (x, .20, -.106)], sgm)
        ms.append(tube(simplify_path(path, 6), .006, 4, ci, shape=sq))
    ms.append(tube([(-.235, .063, .095), (.235, .063, .095)], .0065, 4, ci, shape=sq))
    ms.append(tube([(-.205, .063, -.05), (.205, .063, -.05)], .0065, 4, ci, shape=sq))
    ms.append(tube([(-.19, .194, -.106), (.19, .194, -.106)], .0055, Lq(q, 8, 6, 4), ci))
    if q < 2: ms.append(tube([(-.19, .135, -.102), (.19, .135, -.102)], .0045, 6, ci))
    for s in (-1, 1):
        ms.append(tube([(s * .235, 0, .095), (s * .235, .15, .095)], .008, 4, ci, shape=sq))
        ms.append(sphere(.015, Lq(q, 10, 8, 6), Lq(q, 6, 5, 3), ci, (s * .235, .163, .095)))
        ms.append(tube([(s * .205, 0, -.05), (s * .205, .063, -.05)], .007, 4, ci, shape=sq))
        if q < 2:
            for z in (.095, -.05): ms.append(box_at(s * (.235 if z > 0 else .205) - .014, s * (.235 if z > 0 else .205) + .014, 0, .006, z - .016, z + .016, ci))
    return ms

GRATE_TOP = .081
LOGS_ON_GRATE = [  # (L, R, theta, seed, roll_deg, yaw_deg, x, z, char, ends)
    (.40, .066, 170, 11, 8, 3, -.01, .045, False, (2, 3)),
    (.42, .078, 100, 12, -175, -4, .005, -.05, True, (3, 4)),
    (.40, .07, 120, 13, 30, 9, .0, -.005, False, (4, 2)),
    (.30, .045, 90, 14, 140, -32, .07, .01, True, (2, 4)),
]

_DROP = {}
def drop_cached(key, parts0, M, **kw):
    """Resting height solved once on the LOD0 pieces and reused by every LOD (logs stay put across LODs)."""
    if key not in _DROP:
        lg = place_log(parts0, M, **kw); _DROP[key] = lg[0].P[0, 1] - parts0[0].xf(M).P[0, 1]
    return _DROP[key]

def logs_on_grate(q):
    placed = []; logs = []
    for i, (L, R, th, seed, roll, yaw, x, z, ch, ends) in enumerate(LOGS_ON_GRATE):
        p0 = log_mesh(L, R, th, 0, seed, ch, ends)
        M = chain(T(x, 2.0, z), Ry(D(yaw)), Rx(D(roll)))
        dy = drop_cached(("grate", i), p0, M, **(dict(floor=GRATE_TOP) if i < 2 else dict(support=list(placed))))
        placed += [put(m.xf(M), T(0, dy, 0)) for m in p0]
        logs.append([put(m.xf(M), T(0, dy, 0)) for m in log_mesh(L, R, th, q, seed, ch, ends)])
    return logs

def ember_bed(q, rx=.23, rz=.115):
    """Elliptical heap of embers and ash with a ragged rim (polar mesh)."""
    na, nr = Lq(q, 28, 16, 10), Lq(q, 5, 3, 2); rng = np.random.default_rng(6)
    rim = 1 + .12 * np.sin(np.arange(na) * 2 * np.pi / na * 3 + 1) + rng.normal(0, .05, na) * (q < 2)
    P = [(0, .03, 0)]
    for i in range(1, nr + 1):
        t = i / nr
        for k in range(na):
            a = 2 * np.pi * k / na; r = t * rim[k]
            hgt = .001 + .029 * max(0, 1 - r * r) ** .7 + (rng.normal(0, .003) if q == 0 and i < nr else 0)
            P.append((rx * r * math.cos(a), hgt, rz * r * math.sin(a) - .005))
    P = np.array(P); I = [(0, 1 + k, 1 + (k + 1) % na) for k in range(na)]
    for i in range(nr - 1):
        for k in range(na):
            a, b = 1 + i * na + k, 1 + i * na + (k + 1) % na; c, d = a + na, b + na
            I += [(a, c, d), (a, d, b)]
    m = Mesh(P, np.tile((0, 1, 0), (len(P), 1)), P[:, [0, 2]] / .25, I, "M_Embers")
    fix_winding(m); return weld_normals(m)

def grate_logs(q):
    """Cast-iron basket grate (0.47 x 0.2 m, square bars, ball finials) with four split logs, charred ends and
    split faces, and a glowing ember bed + glowing log undersides in node "Embers" (hide it for a cold hearth).
    Origin = firebox floor centre, shared with FireplaceFire."""
    ms = grate(q); logs = logs_on_grate(q)
    for lg in logs: ms += lg
    emb = []
    if q < 2:
        for lg in logs[:3]: emb += ember_shell(lg)
    emb.append(ember_bed(q)); rng = np.random.default_rng(5)
    if q < 2:
        for k in range(Lq(q, 10, 5)):
            r = rng.uniform(.008, .016); x, z = rng.uniform(-.2, .2), rng.uniform(-.1, .1)
            ff = max(0, 1 - (x / .23) ** 2) * max(0, 1 - ((z + .005) / .11) ** 2)
            c = sphere(r, 5, 3, "M_Embers", (0, 0, 0))
            c.P *= rng.uniform(.7, 1.3, 3) * (1, .55, 1); c = put(c, T(x, .001 + ff ** .6 * .026 + r * .3, z), Ry(rng.uniform(0, 6.28)))
            c.UV = c.P[:, [0, 2]] / .25; emb.append(c)
    ms += tag(emb, "Embers", (0, 0, 0))
    return ms, [hull_box(0, .10, 0, .50, .20, .24)]

def fireplace_fire(q):
    """Unlit, alpha-blended flame cards seated in the gaps of the logs on Fireplace_Grate_Logs (same origin).
    Light anchor: flickering point light just above the logs."""
    cards = [  # (w, h, x, y_bottom, z, yaw, u-mirror)
        (.46, .34, 0, .135, -.035, 0, False), (.36, .30, -.03, .15, .0, 30, True), (.34, .28, .04, .15, .005, -28, False),
        (.26, .2, -.07, .16, .05, 8, True), (.22, .18, .09, .185, -.06, -10, False)]
    ms = []
    for w, h, x, yb, z, yaw, mir in cards:
        m = put(vquad(w, h, "M_HearthFlame", (0, h / 2, 0)), T(x, yb, z), Ry(D(yaw)))
        if mir: m.UV[:, 0] = 1 - m.UV[:, 0]
        ms.append(m)
    return ms, []

# ====================================================================== HEARTH PROPS
def fire_screen(q):
    """Flat black-steel fire screen 1.0 x 0.78 m: 12 mm square-tube frame, woven wire mesh (alpha), two bent
    flat-bar feet (0.13 deep, fits the 0.15 m hearth ledge in front of the breast), brass bow handle."""
    bs = "M_BlackSteel"; r = Lq(q, .002, .0015, 0); sg = Lq(q, 1, 1, 0); W, H = 1.0, .78; t = .012; yb = .025
    ms = [put(rbox(W, t, t, r, sg, bs), T(0, H - t, 0)), put(rbox(W, t, t, r, sg, bs), T(0, yb, 0)),
          put(rbox(t, H - yb, t, r, sg, bs), T(-(W - t) / 2, yb, 0)), put(rbox(t, H - yb, t, r, sg, bs), T((W - t) / 2, yb, 0))]
    if q < 2: ms.append(put(rbox(W - 2 * t, .008, .006, r, sg, bs), T(0, .40, 0)))                       # mid stiffener
    ms.append(vquad(W - 2 * t + .002, H - yb - 2 * t + .002, "M_FireScreenMesh", (0, yb + t + (H - yb - 2 * t) / 2, 0), uv01=False))
    for s in (-1, 1):
        x = s * .40
        foot = chaikin([(x, .004, -.065), (x, .004, -.04), (x, .012, -.012), (x, yb, 0), (x, .012, .012), (x, .004, .04), (x, .004, .065)], Lq(q, 2, 1, 0))
        ms.append(tube(foot, .004, Lq(q, 6, 4, 4), bs))
    hp = chaikin([(-.07, H, 0), (-.07, H + .03, 0), (-.04, H + .045, 0), (.04, H + .045, 0), (.07, H + .03, 0), (.07, H, 0)], Lq(q, 2, 1, 0))
    ms.append(tube(hp, .005, Lq(q, 8, 6, 4), "M_Brass"))
    return ms, [hull_box(0, (H + .045) / 2, 0, W, H + .045, .13)]

def tool_set(q):
    """Fireplace tool set 0.73 m: domed base, post with brass finial, hanging ring; poker with spur, shovel,
    brush (tampico bristles in a brass ferrule) and tongs, each with a turned brass handle and hook."""
    bs = "M_BlackSteel"; br = "M_Brass"; seg = Lq(q, 28, 18, 8); ms = []
    base = Prof(0, 0).line(.108, 0).arc(.108, .004, .004, -90, 0, 2).line(.112, .008).bez((.08, .016), (.03, .026), (.012, .03), Lq(q, 4, 3, 2)).line(0, .03).pts()
    ms.append(lathe(base, seg, bs, sharp=50))
    ms.append(tube([(0, .029, 0), (0, .70, 0)], .0065, Lq(q, 10, 8, 6), bs, caps=(False, False)))
    ms.append(sphere(.017, Lq(q, 14, 10, 6), Lq(q, 8, 6, 4), br, (0, .714, 0)))
    yr = .627
    ms.append(torus_ring(.05, .0042, yr, Lq(q, 28, 18, 10), bs, Lq(q, 6, 4, 3)))
    for k in range(4 if q < 2 else 0):
        a = D(45 + 90 * k); ms.append(tube([(0, yr, 0), (.047 * math.cos(a), yr, .047 * math.sin(a))], .003, 4, bs))
    def tool(kind):
        t = []; R0 = .062
        if q < 2: t.append(tube([(R0, .60, 0), (R0, .62, 0), (.059, .631, 0), (.05, .6355, 0), (.041, .631, 0), (.0385, .623, 0)], .003, Lq(q, 6, 4), bs))
        else: t.append(tube([(R0, .60, 0), (R0, .63, 0), (.042, .63, 0)], .003, 3, bs))
        t.append(lathe(Prof(0, .515).line(.006, .515).bez((.012, .53), (.012, .585), (.008, .60), Lq(q, 4, 2, 1)).line(.0045, .605).line(0, .605).pts(), Lq(q, 12, 8, 6), br).xf(T(R0, 0, 0)))
        if kind == "poker":
            t.append(tube([(R0, .52, 0), (R0, .075, 0)], .0045, Lq(q, 6, 5, 4), bs, caps=(False, False)))
            t.append(lathe([(0, .045), (.0045, .075), (0, .075)], 6, bs).xf(T(R0, 0, 0)))
            if q < 2: t.append(tube([(R0, .115, 0), (R0 + .02, .095, 0), (R0 + .03, .085, 0)], [.004, .0032, .002], 5, bs))
        elif kind == "shovel":
            t.append(tube([(R0, .52, 0), (R0, .165, 0)], .0045, Lq(q, 6, 5, 4), bs, caps=(False, False)))
            t.append(put(rbox(.004, .12, .095, .001, Lq(q, 1, 0, 0), bs), T(R0 + .008, .045, 0)))
            for s in (-1, 1): t.append(put(rbox(.016, .11, .003, .001, Lq(q, 1, 0, 0), bs), T(R0 + .0, .05, s * .046)))
            t.append(put(rbox(.016, .003, .095, .001, Lq(q, 1, 0, 0), bs), T(R0 + .0, .045, 0)))
            t.append(tube([(R0, .166, 0), (R0 + .008, .16, 0)], .004, 5, bs))
        elif kind == "brush":
            t.append(tube([(R0, .52, 0), (R0, .17, 0)], .0045, Lq(q, 6, 5, 4), bs, caps=(False, False)))
            t.append(lathe([(0, .148), (.0125, .148), (.0125, .175), (.006, .178), (0, .178)], Lq(q, 12, 8, 6), br).xf(T(R0, 0, 0)))
            br_ = Prof(0, .05).line(.026, .05).line(.03, .056).line(.031, .062).line(.0135, .148).line(0, .148).pts()
            bm = lathe(br_, Lq(q, 14, 8, 6), "M_LampFelt", sharp=30)
            if q < 2:                                                      # ragged bristle tips
                lo = bm.P[:, 1] < .0575; rr = np.random.default_rng(7).uniform(-.006, .004, len(bm.P)); bm.P[lo, 1] += rr[lo]
            t.append(bm.xf(T(R0, 0, 0)))
        else:  # tongs: two legs, rivet, curved jaws
            for s in (-1, 1):
                t.append(tube(chaikin([(R0, .52, s * .002), (R0, .44, s * .006), (R0, .12, s * .012), (R0, .06, s * .008), (R0, .045, s * .004)], Lq(q, 1, 1, 0)), .0038, Lq(q, 6, 4, 3), bs))
                t.append(put(rbox(.012, .03, .004, .001, Lq(q, 1, 0, 0), bs), T(R0, .032, s * .006)))
            t.append(tube([(R0, .44, -.009), (R0, .44, .009)], .0045, 6, br))
        return t
    for k, kind in enumerate(("poker", "shovel", "brush", "tongs")):
        a = 45 + 90 * k
        ms += [m.xf(Ry(D(a))) for m in tool(kind)]
    return ms, [hull_prism(0, 0, .112, .112, 0, .03), hull_box(0, .38, 0, .17, .70, .17)]

def firewood_holder(q):
    """Black flat-bar log holder 0.38 x 0.46 x 0.40 m (two U ends, two cradle rails, felt-less feet)
    with nine split logs stacked end-out (fresh end grain toward +Z)."""
    bs = "M_PaintBlack"; ms = []; fb = [(1, .2), (-1, .2), (-1, -.2), (1, -.2)] if q < 2 else None
    for zz in (-.17, .17):
        u = chaikin([(-.17, .34, zz), (-.17, .06, zz), (-.15, .035, zz), (.15, .035, zz), (.17, .06, zz), (.17, .34, zz)], Lq(q, 2, 1, 1))
        ms.append(tube(simplify_path(u, 8), .012, 4, bs, shape=fb))
        for s in (-1, 1):
            ms.append(sphere(.011, Lq(q, 8, 6, 4), Lq(q, 5, 4, 3), "M_Brass", (s * .17, .348, zz)))
            ms.append(put(rbox(.03, .035, .025, .004, Lq(q, 1, 0, 0), bs), T(s * .13, 0, zz)))
    rails = [tube([(s * .10, .043, -.19), (s * .10, .043, .19)], .007, Lq(q, 8, 6, 4), bs) for s in (-1, 1)]
    ms += rails
    spec = [(-.105, .055), (.0, .06), (.105, .052), (-.055, .05), (.05, .058), (-.1, .045), (.0, .05), (.09, .046), (-.03, .045)]
    cradle = put(grid(.36, .40, 1, 1, "M_PaintBlack"), T(0, .05, 0))       # invisible support plane on the rails
    rng = np.random.default_rng(31); placed = list(rails) + [cradle]
    for i, (x, R) in enumerate(spec):
        L = rng.uniform(.39, .44); th = rng.choice([90, 110, 140, 180]); ends = (int(rng.integers(0, 2)), int(rng.integers(0, 2)))
        p0 = log_mesh(L, R, th, 0, 100 + i, False, ends)
        M = chain(T(x, 1.0, rng.uniform(-.015, .015)), Ry(D(90 + rng.uniform(-3, 3))), Rx(D(rng.uniform(-180, 180))))
        dy = drop_cached(("holder", i), p0, M, support=list(placed))
        placed += [put(m.xf(M), T(0, dy, 0)) for m in p0]
        ms += [put(m.xf(M), T(0, dy, 0)) for m in log_mesh(L, R, th, q, 100 + i, False, ends)]
    return ms, [hull_box(0, .18, 0, .38, .36, .46)]

# ====================================================================== HEARTH BENCH
def hearth_bench(q):
    """2.4 x 0.45 m honed limestone slab, 300 mm thick, eased 6 mm top arris, 2 mm bottom chamfer, 4 mm vertical
    arrises; floats on a recessed black plinth (40 mm back from the front, 50 mm in from the ends)."""
    y0, y1 = .08, .38
    if q == 0:
        prof = [(-.002, y0), (0, y0 + .002), (0, y1 - .006)] + [(-.006 + .006 * math.cos(D(a)), y1 - .006 + .006 * math.sin(D(a))) for a in (30, 60, 90)]
        m = slab(outline_rrect(2.4, .45, .004, 2), prof, "M_Limestone", sharp=50)
    elif q == 1:
        m = slab(outline_rrect(2.4, .45, .003, 1), [(-.002, y0), (0, y0 + .002), (0, y1 - .004), (-.004, y1)], "M_Limestone", sharp=50)
    else:
        m = put(box(2.4, .30, .45, "M_Limestone"), T(0, y0, 0))
    return [m, put(box(2.3, .08, .37, "M_PaintBlack"), T(0, 0, -.04))], [hull_box(0, .19, 0, 2.4, .38, .45)]

_LAMP_STATE = (" Lit state: node Bulb (frosted A19, M_BulbOn; off = M_LampBulbOff), shade/liner/diffuser ship lit in M_LinenShadeLit"
               " (off = M_LinenShade). Node Cord = brown rubber zip cord + molded two-prong plug (hide if cords are dressed by splines).")
REG = {
    "TableLamp_Ochre": (table_lamp("M_CeramicOchre", .72, .175), "Lighting", 3, "lamps",
        "Gourd ceramic table lamp, ochre glaze, on a felt pad: brass neck, harp with saddle and ball finial, brass 3-way turn-knob socket,"
        " frosted A19, 0.38 m linen shade with liner, rolled edges, back seam and fabric top diffuser. 0.65 m tall. Cord leaves the foot at the"
        " back and is authored for the 0.72 m sofa console (drops over the back edge 0.175 m behind the lamp, ~1 m on the floor toward -Z)."
        " Light: point 450 lm 2700 K at the bulb." + _LAMP_STATE),
    "TableLamp_Teal": (table_lamp("M_CeramicTeal", .58, .25, -1), "Lighting", 3, "lamps",
        "Same lamp in teal glaze; cord authored for the 0.58 m round side table (drops over the edge 0.25 m behind the lamp)."
        " Light: point 450 lm 2700 K." + _LAMP_STATE),
    "ReadingFloorLamp": (reading_lamp, "Lighting", 3, "read",
        "Black-enamel and brass crook floor lamp, 1.61 m: weighted base on a felt ring, two-piece stem with brass coupler, brass knuckle and"
        " crook arm, downward 3-way socket with turn knob, hanging frosted A19, 0.34 m linen drum (1.31-1.53 m) with liner, bindings, seam"
        " and annular top diffuser. Cord from the back of the base with a round Bakelite foot-tap switch, ~1.3 m to a two-prong plug."
        " Light: spot down 800 lm 2700 K (inner 35, outer 60 deg)." + _LAMP_STATE),
    "SputnikPendant": (sputnik, "Lighting", 3, "pendant",
        "Brass 12-arm sputnik pendant. Ceiling item: origin at the ceiling, hangs 0.67 m (hub centre 0.42 m down). Domed canopy, hex locking"
        " nut and swivel, 13 mm stem with coupler, 100 mm hub with collar and bottom finial, arms with root collars, socket cups, E12 bases and"
        " 48 mm frosted globes (node Bulb, pivot = hub). Light: one shadowed point at the hub, 1600 lm 2700 K, source radius 0.3 m."),
    "FireplaceBreast": (fireplace_breast, "Architecture", 3, "fire",
        "Coursed limestone chimney breast 1.7 x 0.30 x 2.42 m, sits on the hearth (y = 0.38). Open 0.9 x 0.5 m firebox (opening y 0.17-0.67)"
        " with Rumford-style splayed firebrick cheeks, sloped firebrick back, soot rising to the throat, ash-dusted floor, cast-iron damper with"
        " front lip (open plate), sooted smoke chamber, black-steel surround with angle-iron lintel. FireplaceFire + Fireplace_Grate_Logs go at"
        " breast-space (0, 0.17, 0)."),
    "FireplaceFire": (fireplace_fire, "FX", 1, "fire",
        "Five unlit alpha-blended flame cards (M_HearthFlame, soft-edged tongues) seated in the gaps of the logs of Fireplace_Grate_Logs."
        " Origin = firebox floor centre = FireplaceBreast space (0, 0.17, 0), same as the grate. Light: flickering point 1200 lm 1900 K"
        " 0.24 m above the floor. Swap for particles in-engine if you prefer."),
    "HearthBench": (hearth_bench, "Architecture", 3, "hearth",
        "Floating honed-limestone hearth slab 2.4 x 0.45 x 0.30 m on a recessed black plinth (top at 0.38): 6 mm eased top arris, 2 mm bottom"
        " chamfer, 4 mm vertical arrises. 2 sit points."),
    "Fireplace_Grate_Logs": (grate_logs, "Props", 3, "fire",
        "Cast-iron basket grate (0.47 x 0.21 m, 12 mm square bars, ball-finial front posts) holding four split oak logs (0.30-0.42 m) with"
        " charred end grain and charred split faces. Node Embers (pivot 0,0,0): glowing ember heap, coals and glowing log undersides"
        " (M_Embers) - hide it for a cold hearth. Origin = firebox floor centre, shared with FireplaceFire."),
    "Fireplace_Screen": (fire_screen, "Props", 3, "hearth",
        "Flat black-iron fire screen 1.0 x 0.78 m: square-tube frame, mid stiffener, woven wire mesh (alpha-blended, 2.5 mm pitch), bent"
        " flat-bar feet 0.13 m deep (fits the hearth ledge in front of the breast), brass bow handle. Do not let the mesh cast shadows."),
    "Fireplace_ToolSet": (tool_set, "Props", 3, "hearth",
        "Black-iron and brass fireplace tool set, 0.73 m: domed base, post with brass ball finial, hanging ring; poker with spur, shovel,"
        " brush and tongs, each with a turned brass handle and hook."),
    "Firewood_Basket": (firewood_holder, "Props", 3, "hearth",
        "Black flat-bar log holder 0.36 x 0.45 x 0.36 m with brass ball tops, holding nine split logs end-out (fresh end grain toward +Z)."),
}


# ====================================================================== TEXTURES
def make_textures(out):
    from textures import noise, ss, lerp, C, normal_map, save
    import os
    os.makedirs(out, exist_ok=True)
    return [*tex_firebrick(out, noise, ss, lerp, C, normal_map, save), *tex_firewood(out, noise, ss, lerp, C, normal_map, save),
            tex_screen_mesh(out, ss, C, save), tex_flame(out, noise, ss, C, save)]

def _bricks(s, t, bw=.234, bh=.118, jw=.0022, seed=0):
    row = np.floor(t / bh); off = (row % 2) * bw / 2
    col = np.floor((s + off) / bw); fs = s + off - col * bw; ft = t - row * bh
    dj = np.minimum(np.minimum(fs, bw - fs), np.minimum(ft, bh - ft))
    bid = (row.astype(np.int64) * 7919 + col.astype(np.int64) * 104729 + seed) % 100003
    return dj, bid, fs / bw, ft / bh

def tex_firebrick(out, noise, ss, lerp, C, normal_map, save, N=1024):
    """Unique-UV atlas for the FireplaceBreast firebox (layout = firebox()). 230 x 114 mm firebrick faces in
    running bond, thin refractory joints, soot rising toward the throat and the back, ash on the floor."""
    A = A_FB; rows, cols = np.mgrid[0:N, 0:N]
    um = (cols + .5) * A / N; vm = (rows + .5) * A / N
    S_ = np.zeros((N, N)); T_ = np.zeros((N, N)); Y = np.full((N, N), YD); Z = np.full((N, N), ZT); kind = np.zeros((N, N), int)
    back = (um > .325) & (um < 1.075) & (vm > .34) & (vm <= .955)
    h = .95 - vm; h1 = YS - FY0
    S_[back] = um[back] - .7; T_[back] = h[back]
    yb = np.where(h < h1, FY0 + h, YS + (h - h1) / SL * (YT - YS)); zb = np.where(h < h1, ZB, ZB + (h - h1) / SL * (ZT - ZB))
    Y[back] = np.minimum(yb[back], YD); Z[back] = zb[back]; kind[back] = 1
    for side, m in ((-1, (um <= .325) & (vm > .34) & (vm <= .955)), (1, (um >= 1.075) & (vm > .34) & (vm <= .955))):
        sc = (.32 - um) if side < 0 else (um - 1.08)
        S_[m] = sc[m]; T_[m] = h[m]; Y[m] = FY0 + h[m]; Z[m] = ZB + sc[m] / LC * (ZF - ZB); kind[m] = 2
    fl = (vm > .955) & (um > .15) & (um < 1.25)
    S_[fl] = um[fl] - .7; T_[fl] = vm[fl] - .95; Y[fl] = FY0; Z[fl] = ZB + T_[fl]; kind[fl] = 3
    fw = vm < .24
    S_[fw] = um[fw] - .7; T_[fw] = .24 - vm[fw]; Y[fw] = YD - (vm[fw] - .05); Z[fw] = ZL; kind[fw] = 4
    dj, bid, fu, fv = _bricks(S_ + 3.0, T_ + (kind == 3) * .05)
    rng = np.random.default_rng(71); tone = rng.normal(0, 1, 100003)[bid]; hue = rng.uniform(0, 1, 100003)[bid]
    joint = 1 - ss(.0009, .0024, dj)
    mott = noise(N, N, 2.2, seed=72); fine = noise(N, N, 0.4, seed=73); streak = noise(N, N, 1.6, sx=1, sy=7, seed=74)
    spots = np.clip(noise(N, N, 0.0, seed=75) - 2.6, 0, 1)
    brick = lerp(C(140, 102, 74), C(120, 86, 60), np.clip(.3 + hue * .35 + .25 * mott, 0, 1))
    brick = brick * (1 + .025 * tone + .035 * mott + .02 * fine)[..., None]
    brick = lerp(brick, C(92, 62, 42), np.clip(spots * 2, 0, 1))
    edge = ss(.0024, .006, dj)          # slightly darker, rounder arrises
    brick = brick * (.93 + .07 * edge)[..., None]
    col = lerp(brick, C(146, 136, 124), joint)
    # soot: rises toward the throat, heavier at the back, streaky; lintel wall nearly black
    dz = np.clip((Z - ZB) / (ZF - ZB), 0, 1)
    soot = ss(.24, .62, Y) * (1 - .3 * dz) + .34 * (1 - dz) * ss(.17, .40, Y) + .3 * (1 - dz) + .22 + .18 * streak * ss(.2, .55, Y) + .06 * mott
    soot = np.where(kind == 4, .9 + .06 * mott, soot)
    clean = np.exp(-(S_ / .16) ** 2) * np.exp(-((Y - .30) / .07) ** 2) * (kind == 1)       # burnt-clean hot spot
    col = lerp(col, C(150, 128, 104), clean * .15)
    soot = np.clip(soot - .3 * clean, 0, 1)
    # floor: ash and charcoal
    ash = np.clip(.55 + .35 * noise(N, N, 2.4, seed=76) + .06 * fine, 0, 1)
    under = np.exp(-(S_ / .2) ** 2) * np.exp(-((Z - .0) / .11) ** 2)
    flo = kind == 3
    col[flo] = lerp(col[flo], C(96, 90, 85), (ash * .8)[flo])
    soot = np.where(flo, np.clip(.42 + .45 * under + .3 * (1 - dz) + .1 * fine, 0, 1), soot)
    col = lerp(col, C(62, 46, 35), ss(.12, .5, soot) * .6)
    col = lerp(col, C(22, 18, 16), ss(.36, .92, soot))
    col[kind == 0] = C(18, 16, 14)
    hgt = (1 - joint) * .9 + .12 * fine + .05 * mott - .25 * spots - .3 * (1 - edge) * (1 - joint)
    hgt = np.where(flo, hgt * .6 + .15 * ash, hgt)
    return [save(out, "T_Firebrick_BC.jpg", col), save(out, "T_Firebrick_N.jpg", normal_map(hgt, 2.4), q=85)]

def tex_firewood(out, noise, ss, lerp, C, normal_map, save, N=1024):
    """Firewood atlas: bark (furrows along u = log length), split wood, alligator char, 5 end-grain discs
    (0-1 fresh, 2-3 charred rim, 4 burnt)."""
    rows, cols = np.mgrid[0:N, 0:N]; v = (rows + .5) / N; u = (cols + .5) / N
    col = np.zeros((N, N, 3)); hgt = np.zeros((N, N))
    # bark
    rid = noise(N, N, 1.9, sx=14, sy=1, seed=81); fine = noise(N, N, .6, sx=4, sy=1, seed=82); blot = noise(N, N, 2.6, seed=83)
    fur = noise(N, N, 0, sx=18, sy=1, seed=84, band=(N / 14, N / 30))                     # long furrows along the log
    crk = ss(.2, 1.4, fur) + .5 * (1 - ss(0, .18, np.abs(noise(N, N, 0, sx=5, sy=1, seed=97, band=(N / 30, N / 60)))))
    hb = .35 * rid + .15 * fine - 1.1 * crk
    cb = lerp(C(40, 31, 25), C(112, 94, 76), ss(-1.4, 1.2, hb)) * (1 + .07 * blot)[..., None]
    cb = lerp(cb, C(120, 124, 96), ss(1.3, 2.2, noise(N, N, 2.0, seed=85)) * .45)
    # split wood
    gr = noise(N, N, 1.0, sx=28, sy=1, seed=86); gf = noise(N, N, .3, sx=12, sy=1, seed=87)
    tr = np.clip((v - .44) / .18, 0, 1)
    cs = lerp(C(166, 128, 88), C(132, 96, 62), np.clip(.5 + .22 * gr + .1 * gf, 0, 1))
    cs = lerp(cs, C(150, 104, 66), (1 - ss(.15, .55, tr)) * .55)
    hs = .35 * gr + .25 * gf + .4 * np.clip(noise(N, N, 1.2, sx=14, sy=1, seed=88), 0, None)
    # char
    # alligator char: jittered-grid Voronoi cells, elongated along the grain (u), warped
    cw, ch = 26.0, 15.0; wx = cols + 7 * noise(N, N, 2.2, seed=89); wy = rows + 5 * noise(N, N, 2.2, seed=98)
    gi, gj = np.floor(wx / cw).astype(int), np.floor(wy / ch).astype(int)
    jr = np.random.default_rng(90).uniform(.1, .9, (2, 80, 120)); tone_c = np.random.default_rng(99).normal(0, 1, (80, 120))
    d1 = np.full((N, N), 1e9); d2 = np.full((N, N), 1e9); cid = np.zeros((N, N), int)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = (gi + di) % 80, (gj + dj) % 120
            px = (gi + di + jr[0, ii, jj]) * cw; py = (gj + dj + jr[1, ii, jj]) * ch
            d = np.hypot((wx - px) / 1.0, (wy - py) * 1.3)
            nd2 = np.where(d < d1, d1, np.minimum(d2, d)); cid = np.where(d < d1, ii * 120 + jj, cid)
            d1, d2 = np.minimum(d1, d), nd2
    edge = d2 - d1; cr = 1 - ss(.5, 3.0, edge)
    d1 = d2 = edge
    ct = tone_c.reshape(-1)[cid]
    cc = lerp(C(40, 38, 36) * (1 + .12 * ct)[..., None], C(8, 7, 7), cr)
    cc = lerp(cc, C(150, 146, 140), ss(1.4, 2.2, noise(N, N, 1.8, seed=91)) * .7)
    hc = -1.0 * cr + .5 * ss(0, 9, edge) + .1 * noise(N, N, 1.0, seed=92)
    rb, rs, rc = v < .42, (v >= .42) & (v < .64), (v >= .64) & (v < .84)
    col[rb], hgt[rb] = cb[rb], hb[rb]; col[rs], hgt[rs] = cs[rs], hs[rs]; col[rc], hgt[rc] = cc[rc], hc[rc]
    # end grain discs
    re = v >= .84; col[re] = C(70, 58, 48); hgt[re] = 0
    rho = EG_RHO * N
    warp = noise(N, N, 2.5, seed=93)
    for k in range(5):
        cx, cy = (.1 + .2 * k) * N, .92 * N
        dx, dy = cols - cx, rows - cy; nr = np.hypot(dx, dy) / rho; an = np.arctan2(dy, dx)
        m = re & (np.abs(dx) < .1 * N)
        rp = nr * (13 + 2 * k) + .35 * warp
        late = (.5 + .5 * np.cos(2 * np.pi * rp)) ** 6
        wood = lerp(C(158, 126, 90), C(118, 86, 58), late * .8)
        wood = wood * .8 + C(132, 124, 112) * .2
        wood = lerp(wood, C(150, 108, 70), (1 - ss(.15, .6, nr)) * .45)
        if k == 1: wood = wood * .65 + C(150, 140, 126) * .35          # weathered grey end
        rk = np.random.default_rng(94 + k)
        chk = np.zeros_like(nr)
        for a in rk.uniform(-np.pi, np.pi, 3):
            da = np.angle(np.exp(1j * (an - a)))
            chk = np.maximum(chk, np.exp(-(da * nr * rho / 1.3) ** 2) * ss(.85, .2, nr) * ss(.0, .12, nr))
        wood = lerp(wood, C(60, 44, 32), chk)
        bark = ss(.86, .92, nr)
        c = lerp(wood, C(64, 52, 42), bark)
        hh = -.3 * late - 1.2 * chk + .4 * bark * noise(N, N, .8, seed=95 + k)
        if k >= 2:
            chr_ = np.clip(ss(.62 if k < 4 else .05, .97 if k < 4 else .55, nr) + .25 * warp, 0, 1)
            c = lerp(c, lerp(C(36, 33, 31), C(10, 9, 9), cr), chr_)
            c = lerp(c, C(160, 156, 150), ss(1.5, 2.3, noise(N, N, 1.5, seed=96 + k)) * chr_ * .8)
            hh = hh * (1 - chr_) + hc * chr_
        col[m] = c[m]; hgt[m] = hh[m]
    return [save(out, "T_Firewood_BC.jpg", col), save(out, "T_Firewood_N.jpg", normal_map(hgt, 2.0), q=85)]

def tex_screen_mesh(out, ss, C, save, N=256, p=16, w=1.7):
    """Woven steel wire mesh, 2.5 mm pitch at the material's 40 mm tile; alpha = wire coverage."""
    y, x = np.mgrid[0:N, 0:N] + .5
    dv = np.abs(((x + p / 2) % p) - p / 2); dh = np.abs(((y + p / 2) % p) - p / 2)
    av = ss(w + .8, w - .8, dv); ah = ss(w + .8, w - .8, dh)
    over = ((np.floor(x / p) + np.floor(y / p)) % 2) > 0
    sv = 1 - np.clip(dv / w, 0, 1) ** 2; sh = 1 - np.clip(dh / w, 0, 1) ** 2
    lum = np.where((av > .01) & ((ah < .01) | over), .55 + .5 * sv, .55 + .5 * sh)
    lum = np.where((av > .01) & (ah > .01), np.where(over, .6 + .5 * sv, .6 + .5 * sh), lum)
    col = C(44, 44, 46)[None, None, :] * lum[..., None]
    return save(out, "T_FireScreenMesh_BC.png", col, alpha=np.maximum(av, ah))

# ====================================================================== LIGHTS (asset space)
K2700, K1900 = _kelvin(2700), _kelvin(1900)
_TL = [dict(type="point", name="TableLampBulb", pos=(0, .398 + BULB_C, 0), color=K2700, kelvin=2700, lumens=450, range_m=5.0,
            node="Bulb", shadows=False, source_radius_m=.03)]
LIGHTS = {
    "TableLamp_Ochre": _TL, "TableLamp_Teal": [dict(L) for L in _TL],
    # down spot: the shade's lower rim cuts off at ~62 deg from the bulb, so outer 60 / inner 35
    "ReadingFloorLamp": [dict(type="spot", name="ReadingLampSpot", pos=(0, 1.532 - BULB_C, .26), dir=(0, -1, 0), inner_deg=35, outer_deg=60,
                              color=K2700, kelvin=2700, lumens=800, range_m=7.0, node="Bulb", shadows=True, source_radius_m=.03)],
    # one shadowed point at the hub instead of 12: source radius ~ the bulb ring so the shadow penumbra matches
    "SputnikPendant": [dict(type="point", name="SputnikHub", pos=tuple(float(v) for v in SPUT_HUB), color=K2700, kelvin=2700, lumens=1600,
                            range_m=9.0, node="Bulb", shadows=True, source_radius_m=.30, shadow_near_m=.40)],
    # The fire as two lights. FireFlicker is the room light: it keeps the 1200 lm rating (95.5 cd, the same candela the
    # old point gave every direction out of the opening). It sits on the front plane of the logs at flame height, as a
    # wide spot facing out of the opening (outer 80 deg), so it does not hit the firebox at 0.1-0.25 m.
    # At room night exposure 0.085, any brick albedo clips at that range, even soot at 0.02.
    # FireGlow lights the firebox itself: a small unshadowed point among the flames, about 1/13 of the rating.
    # It gives the brick a falloff from about 250 lux at the back wall to about 40 lux at the front of the cheeks.
    # Both lights flicker together.
    "FireplaceFire": [dict(type="spot", name="FireFlicker", pos=(0, .36, .11), dir=(0, -.196, .981), inner_deg=45, outer_deg=80,
                           color=K1900, kelvin=1900, lumens=1200, range_m=6.0, shadows=True, source_radius_m=.18,
                           flicker=dict(amp=.22, hz=(4.0, 9.0), pos_jitter_m=.02)),
                      dict(type="point", name="FireGlow", pos=(0, .33, .03), color=K1900, kelvin=1900, lumens=90, range_m=1.2,
                           shadows=False, source_radius_m=.15, flicker=dict(amp=.22, hz=(4.0, 9.0), pos_jitter_m=.02))],
}

AO = {"TableLamp_Ochre": dict(floor=False), "TableLamp_Teal": dict(floor=False)}

def tex_flame(out, noise, ss, C, save, w=256, h=512):
    """Flame-card sheet: 5 tongues of different heights under a soft horizontal envelope (no hard card edges),
    warped by turbulence; hot white-yellow core at the base, orange to deep red tips. Alpha from intensity."""
    v, u = np.mgrid[0:h, 0:w]; x = (u + .5) / w; t = 1 - (v + .5) / h
    turb = noise(h, w, 2.2, sx=1, sy=.5, seed=141); fine = noise(h, w, 1.1, seed=142)
    xw = x + .045 * turb * (.3 + t)
    I = np.zeros((h, w))
    for xc, ht, wd in ((.18, .55, .09), (.36, .85, .12), (.52, 1.0, .13), (.68, .75, .11), (.84, .5, .08)):
        tt = np.clip(t / ht, 0, 1.0); width = wd * (1 - tt) ** .8 + 1e-3
        I = np.maximum(I, np.exp(-((xw - xc) / width) ** 2) * (1 - ss(.55, 1.0, tt)))
    env = ss(0, .14, x) * ss(1, .86, x)
    I = (I * (1.05 + .25 * fine) + .5 * ss(.25, .0, t)) * env * ss(0, .14, t)
    I = np.clip(I + .08 * turb * I, 0, 1)
    stops = [(0, C(80, 8, 0)), (.3, C(225, 70, 12)), (.6, C(255, 150, 40)), (.85, C(255, 222, 150)), (1.0, C(255, 246, 225))]
    col = np.zeros((h, w, 3))
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        m = (I >= a) & (I <= b); f = ((I - a) / (b - a))[m]; col[m] = ca + (cb - ca) * f[:, None]
    return save(out, "T_HearthFlame_BC.png", col, alpha=ss(.04, .4, I))

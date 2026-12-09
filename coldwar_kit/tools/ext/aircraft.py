"""The Prototype: 1962 experimental single-engine tandem-seat attack helicopter (owner: airframe worker).

Shape reference: early Bell AH-1G Cobra (rounded canopy, single T53, 2-blade teetering main rotor, tail rotor on the
port side of the fin), built as a hand-built test article: OD with replaced panels, bare-aluminium and primer
patches, Day-Glo test panels, photo-calibration targets and a long nose air-data boom.

Frame (shared with the ordnance worker): metres, +Y up, nose +Z, aircraft LEFT (port) = +X. Origin on the ground plane
(skid bottoms y = 0), on the centreline, at the main-rotor mast axis (z = 0).

Assets
  Prototype_Gunship          4 LODs: exterior + first-person cockpit (LOD0), simplified cockpit (LOD1), tub (LOD2),
                             no cockpit and an opaque canopy (LOD3). Nodes, sockets, lights, convex hulls.
  Prototype_RotorBlur_Main   translucent motion-blur disc for the main rotor (attach at SOCKET_RotorBlurMain)
  Prototype_RotorBlur_Tail   the same for the tail rotor (attach at SOCKET_RotorBlurTail)

Texturing (as the M14 module): every opaque part is box-projected into its own atlas islands; make_textures()
rasterises the LOD0 parts into the atlas and shades every texel from its 3D position, normal and curvature, so
paint fade, panel lines, rivet rows, soot, oil, scuffs and stencils are continuous across island seams.
  T_Proto_Ext_BC/N/ORM     exterior atlas      T_Proto_Int_BC/N/ORM   cockpit atlas
  T_Proto_Panel_BC/N       instrument faces, consoles and placards (dial/legend art per cell)
  T_Proto_Canopy_BC.png    acrylic tint, edge haze and scratches (RGBA)
  T_Proto_Canopy_ORM.png   canopy roughness (G): polished 0.02, scratches, wiper arcs, edge haze
  T_Proto_Lens_BC.png      nav / beacon / search-light lens colours (RGBA)
  T_Proto_Blur_BC.png      radial-streak blur disc (RGBA)
All names, makers, serials and placards are invented except UNITED STATES ARMY and the national insignia.
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, chaikin

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =================================================================== frame numbers (published in SOCKETS / REG)
Z_TIP, Y_TIP = 4.47, 1.22          # nose tip (fuselage, without the air-data boom)
Z_END = -8.22                      # tail boom end (fin trailing edge reaches further aft)
Z_CF, Z_WS, Z_GD, Z_CA, Z_PD, Z_CR = 3.92, 3.30, 2.185, 2.155, 0.93, 0.88   # canopy: front, windscreen bow, gunner door aft,
                                                                            # centre arch aft, pilot door aft, rear
HUB_Y = 3.98                       # main-rotor hub centre (hub top 4.09)
R_MAIN, C_MAIN = 6.705, 0.69
TR_HUB = np.array((0.375, 2.86, -8.19))
R_TAIL, C_TAIL = 1.295, 0.21
WING_Y = 1.42                      # stub-wing chord plane
HP_X = (1.40, 0.85)                # outboard / inboard hardpoints from the centreline
HP_Z = -0.03                       # lug midpoint z
RACK_Y0 = 1.16                     # bottom face of the bomb racks (store lug tops)
SKID_X, SKID_R = 1.065, 0.0445
SKID_Y = 0.0505                    # skid-tube centreline (tube bottom 6 mm above the wear shoes)
XT_F, XT_A = 1.36, -0.56           # forward / aft cross tubes
GHW_Z = XT_A - 0.35
TURRET = np.array((0.0, 0.80, 3.65))   # top of the turret ring = recess floor

# =================================================================== small geometry helpers
def stv(tab, z, it=2):
    c = chaikin(np.asarray(tab, float), it)
    return np.interp(z, c[:, 0], c[:, 1])

def sgnpow(c, p): return np.sign(c) * np.abs(c) ** p

def _earclip(Q):
    Q = np.asarray(Q, float); idx = list(range(len(Q))); tris = []
    def cr(a, b, c): return (Q[b, 0] - Q[a, 0]) * (Q[c, 1] - Q[a, 1]) - (Q[b, 1] - Q[a, 1]) * (Q[c, 0] - Q[a, 0])
    guard = 0
    while len(idx) > 3 and guard < 20000:
        guard += 1; done = False
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(a, b, c) <= 1e-12: continue
            ok = True
            for p in idx:
                if p in (a, b, c): continue
                if cr(a, b, p) >= -1e-12 and cr(b, c, p) >= -1e-12 and cr(c, a, p) >= -1e-12: ok = False; break
            if ok:
                tris.append((a, b, c)); idx.pop(k); done = True; break
        if not done:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3: tris.append(tuple(idx))
    return tris

def bevel_prof(w0, w1, b, n=2):
    if b <= 0 or n == 0: return [(0.0, w0), (0.0, w1)]
    p = [(-b + b * math.sin(t), w0 + b - b * math.cos(t)) for t in np.linspace(0, math.pi / 2, n + 1)]
    p += [(-b + b * math.cos(t), w1 - b + b * math.sin(t)) for t in np.linspace(0, math.pi / 2, n + 1)]
    return p

def pslab(poly, prof, sharp=35, csharp=40):
    """Extrude a simple polygon (u, v) along +w with an edge profile [(offset_out, w)]. Output (u, v, w)."""
    O = np.asarray(poly, float)
    if np.allclose(O[0], O[-1]): O = O[:-1]
    if 0.5 * np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]) < 0: O = O[::-1]
    n = len(O)
    e = np.roll(O, -1, 0) - O; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True) + 1e-12
    prev = np.roll(en, 1, 0)
    vn = en + prev; vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    sc = 1 / np.clip(np.einsum("ij,ij->i", vn, en), 0.3, 1)
    off = vn * sc[:, None]
    sharpv = np.einsum("ij,ij->i", en, prev) < math.cos(D(sharp))
    ent = []
    for i in range(n):
        if sharpv[i]: ent += [(i, prev[i]), (i, en[i])]
        else: ent.append((i, vn[i]))
    pe = _profile_normals(prof, csharp); m = len(ent)
    P, N = [], []
    for (o, w, no, nw, s) in pe:
        for (i, n2) in ent:
            p = O[i] + off[i] * o
            P.append((p[0], p[1], w)); N.append((n2[0] * no, n2[1] * no, nw))
    I = []
    for j in range(len(pe) - 1):
        if abs(pe[j][0] - pe[j + 1][0]) < 1e-12 and abs(pe[j][1] - pe[j + 1][1]) < 1e-12: continue
        for k in range(m):
            k2 = (k + 1) % m
            if ent[k][0] == ent[k2][0]: continue
            a, b, c, d = j * m + k, j * m + k2, (j + 1) * m + k, (j + 1) * m + k2
            I += [(a, b, d), (a, d, c)]
    parts = [fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M"))]
    for idx, nz in ((0, -1.0), (-1, 1.0)):
        o, w = prof[idx]; ring = O + off * o
        tr = _earclip(ring)
        cp = np.c_[ring, np.full(len(ring), w)]
        parts.append(fix_winding(Mesh(cp, np.tile((0, 0, nz), (len(cp), 1)), np.zeros((len(cp), 2)), tr, "M")))
    return merge(parts)

_MX = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])   # (u,v,w) = (z,y,x)
_MY = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])   # (u,v,w) = (z,x,y)
def ex_x(poly_zy, x0, x1, b=0.0, nb=2): return pslab(poly_zy, bevel_prof(x0, x1, b, nb)).xf(_MX)
def ex_y(poly_zx, y0, y1, b=0.0, nb=2): return pslab(poly_zx, bevel_prof(y0, y1, b, nb)).xf(_MY)
def ex_z(poly_xy, z0, z1, b=0.0, nb=2): return pslab(poly_xy, bevel_prof(z0, z1, b, nb))

def bx(x0, x1, y0, y1, z0, z1, r=0.0, seg=2):
    m = rbox(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0), r, seg if r > 0 else 0, "M", center=True)
    return m.xf(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))

def loft(rings, caps=(True, True), closed=True, smooth=True):
    """Skin rings (list of (k,3) arrays with matching vertex order). Smooth normals, fan caps."""
    R = np.asarray(rings, float); nr, k, _ = R.shape
    P = R.reshape(-1, 3); I = []
    kk = k if closed else k - 1
    for j in range(nr - 1):
        for i in range(kk):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + i, (j + 1) * k + (i + 1) % k
            I += [(a, b, d), (a, d, c)]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
    weld_normals(m)
    cen = np.repeat(R.mean(1), k, axis=0)
    if np.einsum("ij,ij->", m.N, P - cen) < 0: m = m.flip()
    parts = [m]
    if closed:
        for j, sgn in ((0, -1), (nr - 1, 1)):
            if not caps[0 if j == 0 else 1]: continue
            ring = R[j]; c = ring.mean(0); ax = R[min(j + 1, nr - 1)].mean(0) - R[max(j - 1, 0)].mean(0)
            ax /= np.linalg.norm(ax) + 1e-12
            cp = np.vstack([c, ring]); ci = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)]
            parts.append(fix_winding(Mesh(cp, np.tile(ax * sgn, (len(cp), 1)), np.zeros((len(cp), 2)), ci, "M")))
    return merge(parts)

def grid_mesh(G, flip=False):
    """Quad grid (nr, k, 3) -> mesh with smooth normals (no wrap)."""
    nr, k, _ = G.shape; P = G.reshape(-1, 3); I = []
    for j in range(nr - 1):
        for i in range(k - 1):
            a, b, c, d = j * k + i, j * k + i + 1, (j + 1) * k + i, (j + 1) * k + i + 1
            I += [(a, b, d), (a, d, c)]
    I = np.array(I)
    if flip: I = I[:, ::-1]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    acc = np.zeros_like(P)
    for c in range(3): np.add.at(acc, I[:, c], fn)
    m.N = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
    return m

def sweep(path, outs, sec, closed_path=False, caps=True):
    """Sweep a closed 2D section [(a, b)] along path with explicit 'out' vectors: a along out, b along
    side = tangent x out. Smooth normals (weld)."""
    path = np.asarray(path, float); outs = np.asarray(outs, float); n = len(path)
    tg = np.gradient(path, axis=0)
    if closed_path:
        tg = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    o = outs - tg * np.einsum("ij,ij->i", outs, tg)[:, None]; o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12
    sd = np.cross(tg, o)
    sec = np.asarray(sec, float)
    rings = path[:, None, :] + o[:, None, :] * sec[None, :, 0:1] + sd[:, None, :] * sec[None, :, 1:2]
    if closed_path: rings = np.concatenate([rings, rings[:1]], 0)
    k = len(sec); R = rings; nr = len(R); P = R.reshape(-1, 3); I = []
    for j in range(nr - 1):
        for i in range(k):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + i, (j + 1) * k + (i + 1) % k
            I += [(a, b, d), (a, d, c)]
    I = np.array(I)
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    cen = np.repeat(R.mean(1), k, axis=0)
    if np.einsum("ij,ij->", fn, P[I[:, 0]] - cen[I[:, 0]]) < 0: I = I[:, ::-1]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); acc = np.zeros_like(P)
    for c in range(3): np.add.at(acc, I[:, c], fn)
    m.N = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
    weld_normals(m, 1e-6, keep_sharp=50)
    parts = [m]
    if caps and not closed_path:
        for j, sgn in ((0, -1), (nr - 1, 1)):
            ring = R[j]; cp = np.vstack([ring.mean(0), ring])
            parts.append(fix_winding(Mesh(cp, np.tile(tg[min(j, n - 1)] * sgn, (len(cp), 1)), np.zeros((len(cp), 2)),
                                          [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], "M")))
    return merge(parts)

def rrect(w, h, r, n):
    """Rounded rectangle section (CCW), w along a, h along b."""
    pts = []
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6)
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        if n == 0 or r <= 0:
            pts.append((cx + (r if a0 in (0, 270) else -r), cy + (r if a0 in (0, 90) else -r)))
        else:
            for k in range(n + 1):
                a = D(a0 + 90 * k / n); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts

def circ(r, n, a0=0.0): return [(r * math.cos(2 * math.pi * k / n + a0), r * math.sin(2 * math.pi * k / n + a0)) for k in range(n)]

def lat(prof, seg, axis="y", c=(0, 0, 0), sharp=40, arc=(0, 360)):
    """Lathe a (r, h) profile about an axis through c. axis y: h along +Y; z: h along +Z; x: h along +X."""
    m = lathe(prof, seg, "M", sharp, arc=arc)
    if axis == "z": m = m.xf(Rx(D(90)))
    elif axis == "x": m = m.xf(Rz(D(-90)))
    elif axis == "-z": m = m.xf(Rx(D(-90)))
    elif axis == "-x": m = m.xf(Rz(D(90)))
    return m.xf(T(*c))

def cyl(a, b, r, seg, caps=True, r1=None):
    """Cylinder (or cone) between points a and b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rr = r if r1 is None else [r, r1]
    m = tube([a, b], rr, seg, "M", caps=(caps, caps))
    return m

def orient(m, fwd, up=(0, 1, 0), at=(0, 0, 0)):
    """Rotate a mesh authored along +Z (up +Y) to point along fwd, then move to at."""
    z = np.asarray(fwd, float); z /= np.linalg.norm(z)
    y = np.asarray(up, float); y = y - z * np.dot(y, z); y /= np.linalg.norm(y); x = np.cross(y, z)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z; M[:3, 3] = at
    return m.xf(M)

def mirror_x(m):
    return m.xf(S(-1, 1, 1))

def airfoil(chord, t, n, camber=0.0):
    """Closed symmetric (NACA 00xx) airfoil, (x along chord from LE 0 -> TE chord, y thickness), CCW from TE."""
    beta = np.linspace(0, math.pi, n // 2 + 1)
    xc = (1 - np.cos(beta)) / 2
    yt = 5 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4)
    yc = camber * 4 * xc * (1 - xc)
    up = np.c_[xc[::-1], (yc + yt)[::-1]]          # TE -> LE on the upper surface
    lo = np.c_[xc[1:-1], (yc - yt)[1:-1]]           # LE -> TE on the lower surface (no TE duplicate)
    pts = np.vstack([up, lo]) * chord
    return pts

# =================================================================== fuselage definition (side/plan tables)
# z ascending. YB bottom, YS shoulder/sill line, W half width at YS, HU height of the upper arch above YS.
TB_YB = [(-8.22, 1.44), (-7.6, 1.32), (-6.5, 1.18), (-5.0, 1.03), (-3.6, 0.84), (-2.6, 0.66), (-1.8, 0.53), (-1.1, 0.47),
         (2.45, 0.47), (2.8, 0.52), (3.08, 0.67), (3.28, 0.785), (3.38, 0.80), (3.97, 0.80), (4.1, 0.835), (4.24, 0.90),
         (4.36, 1.0), (4.44, 1.11), (4.47, 1.21)]
TB_YS = [(-8.22, 1.53), (-7.6, 1.51), (-6.0, 1.49), (-4.0, 1.52), (-3.1, 1.62), (-2.6, 1.86), (-2.0, 1.95), (-0.5, 1.98),
         (0.3, 1.98), (0.88, 1.965), (1.3, 1.935), (1.9, 1.85), (2.2, 1.73), (2.7, 1.635), (3.3, 1.585), (3.92, 1.555),
         (4.1, 1.48), (4.3, 1.36), (4.42, 1.27), (4.47, 1.22)]
TB_W = [(-8.22, 0.085), (-7.6, 0.115), (-6.0, 0.15), (-4.0, 0.20), (-3.1, 0.245), (-2.7, 0.33), (-2.3, 0.43), (-1.0, 0.45),
        (-0.2, 0.455), (0.5, 0.455), (0.88, 0.455), (3.3, 0.455), (3.7, 0.447), (3.92, 0.43), (4.1, 0.37), (4.25, 0.295),
        (4.37, 0.20), (4.44, 0.115), (4.47, 0.0)]
TB_HU = [(-8.22, 0.08), (-7.6, 0.10), (-4.0, 0.13), (-3.1, 0.15), (-2.8, 0.22), (-2.6, 0.42), (-2.45, 0.66), (-2.3, 0.82),
         (-2.0, 0.90), (-1.7, 0.95), (-1.5, 1.06), (-1.35, 1.2), (0.25, 1.21), (0.45, 1.12), (0.6, 0.97), (0.75, 0.76),
         (0.88, 0.62), (1.1, 0.64), (1.5, 0.645), (1.8, 0.66), (2.05, 0.75), (2.20, 0.72), (2.75, 0.745), (3.05, 0.71),
         (3.3, 0.60), (3.55, 0.45), (3.75, 0.25), (3.92, 0.075), (4.0, 0.06), (4.2, 0.05), (4.4, 0.03), (4.47, 0.0)]
TB_EL = [(-8.22, 2.2), (-3.0, 2.4), (-2.0, 3.0), (0.0, 3.2), (2.8, 3.3), (3.3, 4.6), (3.98, 4.6), (4.2, 3.2), (4.47, 2.2)]
TB_EU = [(-8.22, 2.0), (-3.0, 2.2), (-2.5, 2.9), (0.0, 3.0), (0.6, 2.6), (0.88, 2.35), (3.9, 2.3), (4.1, 2.0), (4.47, 2.0)]
TB_BW = [(-8.22, 0.50), (-3.5, 0.52), (-2.0, 0.78), (-1.0, 0.84), (2.8, 0.86), (3.3, 1.0), (3.98, 1.0), (4.47, 1.0)]

def fus_params(z, raw=False):
    z = np.asarray(z, float)
    p = dict(yb=stv(TB_YB, z), ys=stv(TB_YS, z), w=stv(TB_W, z), hu=stv(TB_HU, z),
             el=stv(TB_EL, z), eu=stv(TB_EU, z), bw=stv(TB_BW, z))
    if raw: return p
    # nose ogive: ahead of the windscreen the widest line moves down to mid-height and both halves become plain
    # ellipses, so the nose is a smooth rounded taper (side/plan outlines unchanged).
    t = np.clip((z - 3.92) / 0.30, 0, 1); t = t * t * (3 - 2 * t)
    top = p["ys"] + p["hu"]; mid = 0.5 * (top + p["yb"]) + 0.03
    ys = p["ys"] + (mid - p["ys"]) * t
    p.update(ys=ys, hu=top - ys, el=p["el"] + (2.05 - p["el"]) * t, eu=p["eu"] + (2.05 - p["eu"]) * t)
    return p

def _resample(pts, n, endpoint=True):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
    if cs[-1] < 1e-9: return np.repeat(pts[:1], n, 0)
    t = np.linspace(0, cs[-1], n) if endpoint else np.linspace(0, cs[-1], n + 2)[1:-1]
    return np.c_[np.interp(t, cs, pts[:, 0]), np.interp(t, cs, pts[:, 1])]

def fus_section(z, nl, nu, inset=0.0):
    """(nl + nu) points (x, y): lower part from the left sill (+X) under the belly to the right sill (nl points,
    both sills included), then the upper arch from the right sill over the top (nu interior points)."""
    p = fus_params(z)
    W = max(float(p["w"]), 1e-4); Dp = max(float(p["ys"] - p["yb"]), 1e-4); HU = max(float(p["hu"]), 1e-5)
    el, eu, bw = float(p["el"]), float(p["eu"]), float(p["bw"]); ys = float(p["ys"])
    ph = np.linspace(0, math.pi, 600)
    c, s = np.cos(ph), np.sin(ph)
    d = np.abs(s) ** (2 / el)
    lo = np.c_[W * sgnpow(c, 2 / el) * (1 - (1 - bw) * d ** 2), ys - Dp * d]
    ph = np.linspace(math.pi, 2 * math.pi, 600)
    c, s = np.cos(ph), np.sin(ph)
    up = np.c_[W * sgnpow(c, 2 / eu), ys + HU * np.abs(s) ** (2 / eu)]
    if inset:
        allp = np.vstack([lo, up[1:-1]])
        e = np.roll(allp, -1, 0) - np.roll(allp, 1, 0); nrm = np.c_[e[:, 1], -e[:, 0]]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        cen = allp.mean(0)
        if np.mean(np.einsum("ij,ij->i", nrm, allp - cen)) < 0: nrm = -nrm
        allp = allp - nrm * inset
        lo, up = allp[:len(lo)], np.vstack([lo[-1:] * 0 + allp[len(lo) - 1], allp[len(lo):], allp[:1]])
    L = _resample(lo, nl, True)
    U = _resample(up, nu, False)
    return np.vstack([L, U])

def fus_stations(q):
    sp = Lq(q, (0.04, 0.09, 0.17), (0.07, 0.13, 0.30), (0.14, 0.32, 0.8), (0.25, 0.6, 1.4))
    zs = list(np.arange(3.92, Z_TIP - 0.05, sp[0])) + list(np.arange(-2.9, 3.92, sp[1])) + list(np.arange(Z_END, -2.9, sp[2]))
    nose = [4.30, 4.36, 4.40, 4.43, 4.45, 4.462] if q < 2 else [4.36, 4.43, 4.46]
    zs += [Z_CF, Z_WS, Z_GD, Z_CA, Z_PD, Z_CR, Z_END, -2.6, -2.75] + nose
    if q < 3: zs += [Z_CF + 0.012, Z_CR - 0.012, Z_WS + .01, Z_WS - .01, Z_GD + .01, Z_CA - .01, Z_PD + .01, Z_PD - .01]
    zs = np.unique(np.round(np.clip(zs, Z_END, Z_TIP - 0.008), 4))
    keep = [zs[0]]
    for v in zs[1:]:
        if v - keep[-1] > 0.004: keep.append(v)
    return np.array(keep)

def fuselage(q, open_cockpit=True):
    """Returns dict of meshes: body, glass_ws, glass_g, glass_p, glass_fixed (centre/rear strips), rings info."""
    nl, nu = Lq(q, (37, 27), (23, 17), (13, 11), (9, 7))
    zs = fus_stations(q)
    rings = np.array([np.c_[fus_section(z, nl, nu), np.full(nl + nu, z)] for z in zs])
    nr, k, _ = rings.shape
    # nose cap point and tail cap point
    tip = np.array((0.0, Y_TIP, Z_TIP)); tail = np.r_[0.0, float(stv(TB_YS, Z_END)) - 0.04, Z_END - 0.03]
    P = np.vstack([rings.reshape(-1, 3), tip, tail]); itip, itail = len(P) - 2, len(P) - 1
    upper = np.zeros(k, bool); upper[nl - 1:] = True          # quad i (i -> i+1) is in the upper arch if i >= nl-1
    quads = {"body": [], "ws": [], "g": [], "p": [], "fx": []}
    for j in range(nr - 1):
        zc = 0.5 * (zs[j] + zs[j + 1])
        for i in range(k):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + i, (j + 1) * k + (i + 1) % k
            key = "body"
            if upper[i] and Z_CR < zc < Z_CF:
                if zc > Z_WS: key = "ws"
                elif zc > Z_GD: key = "g"
                elif zc > Z_CA: key = "fx"
                elif zc > Z_PD: key = "p"
                else: key = "fx"
                if not open_cockpit: key = "canopy"
            quads.setdefault(key, []).append((a, b, d)); quads[key].append((a, d, c))
    for i in range(k):   # tail cap (ring 0) and nose cap (last ring)
        quads["body"].append((itail, (i + 1) % k, i))
        quads["body"].append((itip, (nr - 1) * k + i, (nr - 1) * k + (i + 1) % k))
    out = {}
    for key, I in quads.items():
        if not I: continue
        I = np.array(I)
        m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
        u, inv = np.unique(I.reshape(-1), return_inverse=True)
        m = Mesh(P[u], np.zeros((len(u), 3)), np.zeros((len(u), 2)), inv.reshape(-1, 3), "M")
        out[key] = m
    # smooth normals over the whole skin (shared by body + glass so the canopy flows into the skin)
    allI = np.vstack([np.array(v) for v in quads.values() if v])
    t = P[allI]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); acc = np.zeros_like(P)
    for c in range(3): np.add.at(acc, allI[:, c], fn)
    Nall = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
    cen = np.r_[0, 1.6, -1.0]
    for key, I in quads.items():
        if not I: continue
        I = np.array(I); u = np.unique(I.reshape(-1))
        out[key].N = Nall[u]
    # orientation: make normals point away from the local section centre
    for key, m in out.items():
        rc = np.c_[np.zeros(len(m.P)), stv(TB_YS, m.P[:, 2]) - 0.1, m.P[:, 2]]
        if np.einsum("ij,ij->", m.N, m.P - rc) < 0: m.N = -m.N
        fix_winding(m)
    out["_rings"] = (zs, rings, nl, nu)
    return out


def ftop(z): return stv(TB_YS, z) + stv(TB_HU, z)

def split_z(m, cuts, axis=2):
    """Split a mesh into pieces by triangle-centroid coordinate (normals kept, so no shading seam)."""
    cz = m.P[m.I].mean(1)[:, axis]; edges = [-1e9] + list(cuts) + [1e9]; out = []
    for a, b in zip(edges[:-1], edges[1:]):
        I = m.I[(cz >= a) & (cz < b)]
        if not len(I): out.append(None); continue
        u, inv = np.unique(I.reshape(-1), return_inverse=True)
        out.append(Mesh(m.P[u], m.N[u], m.UV[u], inv.reshape(-1, 3), m.mat))
    return out

def surf_x(z, y, side=1):
    """x of the fuselage skin at (z, y) on the given side (searched on the section)."""
    sec = fus_section(z, 81, 61)
    pts = sec[sec[:, 0] * side > 0]
    i = np.argmin(np.abs(pts[:, 1] - y))
    return float(pts[i, 0])

def surf_normal(z, y, side=1):
    sec = fus_section(z, 161, 121)
    k = np.argmin(np.abs(sec[:, 1] - y) + 10 * (sec[:, 0] * side <= 0))
    e = sec[(k + 1) % len(sec)] - sec[k - 1]; n = np.array((e[1], -e[0], 0.0)); n /= np.linalg.norm(n)
    if n[0] * side < 0: n = -n
    return n


# =================================================================== parts
class It:
    """One part: mesh in the asset frame + its texturing/hierarchy data. share = matrix that maps this instance into the
    canonical instance's frame (instances share atlas islands)."""
    __slots__ = ("m", "part", "mat", "node", "cls", "dens", "share")
    def __init__(s, m, part, mat="ext", node=None, cls="skin", dens=1.0, share=None):
        s.m, s.part, s.mat, s.node, s.cls, s.dens, s.share = m, part, mat, node, cls, dens, share

MIRROR = S(-1, 1, 1)

CANOPY_T = 0.006
def _sheet(m, q, t=CANOPY_T):
    """Acrylic transparency as a real sheet: the outer skin (normals out) plus an inner skin offset t along -N with
    flipped winding (normals in), so the inside face reflects the cockpit and the outside the sky. LOD2 keeps the
    outer skin only (seen from outside at that range); the edges are under the frames."""
    if q >= 2: return m
    inner = Mesh(m.P - m.N * t, -m.N, m.UV.copy(), m.I[:, ::-1].copy(), m.mat)
    return merge([m, inner])

def ext_fuselage(q, add):
    f = fuselage(q, open_cockpit=q <= 2)
    cuts = (-5.6, -2.9, 0.88, 3.3)
    names = ("fus_boom2", "fus_boom1", "fus_mid", "fus_cockpit", "fus_nose")
    for sub, nm in zip(split_z(f["body"], cuts), names):
        if sub is not None: add(sub, nm, cls="skin", dens={4: 0.7, 5: 0.7})
    if q <= 2:
        add(_sheet(merge([f[k] for k in ("ws", "fx") if k in f]), q), "canopy_ws", "glass")
        add(_sheet(f["g"], q), "canopy_g", "glass", node="Canopy_Gunner")
        add(_sheet(f["p"], q), "canopy_p", "glass", node="Canopy_Pilot")
    else:
        add(f["canopy"], "canopy_opq", "opq")
    return f

def canopy_frames(q, add, f):
    zs, rings, nl, nu = f["_rings"]
    if q >= 3: return
    def arch_at(z, lift=0.0):
        sec = fus_section(z, nl, Lq(q, 41, 19, 13))
        up = np.vstack([sec[nl - 1:nl], sec[nl:], sec[:1]])     # right sill -> over the top -> left sill
        e = np.roll(up, -1, 0) - np.roll(up, 1, 0); e[0] = up[1] - up[0]; e[-1] = up[-1] - up[-2]
        n = np.c_[e[:, 1], -e[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True)
        if np.mean(n[:, 1]) < 0: n = -n
        P = np.c_[up + n * lift, np.full(len(up), z)]
        return P, np.c_[n, np.zeros(len(n))]
    nb = Lq(q, 1, 1, 0)
    def frame_arch(z, width, part, node=None, h=0.012, n=None):
        P, O = arch_at(z) if n is None else arch_at(z)
        if n is not None:
            P = np.c_[_resample(P[:, :2], n), np.full(n, z)]; O = np.c_[_resample(O[:, :2], n), np.zeros(n)]
            O /= np.linalg.norm(O, axis=1, keepdims=True)
        sec = rrect(h + 0.004, width, 0.004, nb)
        sec = [(a + h / 2 - 0.003, b) for a, b in sec]
        add(sweep(P, O, sec), part, cls="frame", node=node)
    # thin frames (3-4 cm): windscreen base, windscreen bow, ONE centre arch between the stations, rear arch.
    # The door edge frames are thin flanges that tuck under the fixed arches when the doors are closed.
    frame_arch(Z_CF - 0.012, 0.032, "cf_base", h=0.010)
    frame_arch(Z_WS, 0.032, "cf_bow", h=0.010)
    frame_arch(0.5 * (Z_GD + Z_CA), 0.036, "cf_centre", h=0.011)
    frame_arch(Z_CR + 0.0275, 0.04, "cf_rear", h=0.010)
    nd_ = Lq(q, 17, 9, 7)
    frame_arch(Z_WS - 0.002, 0.008, "cf_gdoor", node="Canopy_Gunner", h=0.004, n=nd_)
    frame_arch(Z_GD + 0.002, 0.008, "cf_gdoor", node="Canopy_Gunner", h=0.004, n=nd_)
    frame_arch(Z_CA - 0.002, 0.008, "cf_pdoor", node="Canopy_Pilot", h=0.004, n=nd_)
    frame_arch(Z_PD + 0.004, 0.008, "cf_pdoor", node="Canopy_Pilot", h=0.004, n=nd_)
    # spine: a thin longitudinal frame along the canopy top joining the bows (greenhouse, not separate hoops)
    for (za, zb, node, part) in ((Z_CR + 0.02, Z_PD, None, "cf_spine"), (Z_PD, Z_CA, "Canopy_Pilot", "cf_pdoor"),
                                 (Z_CA, Z_GD, None, "cf_spine"), (Z_GD, Z_WS, "Canopy_Gunner", "cf_gdoor"), (Z_WS, Z_CF - 0.03, None, "cf_spine")):
        zz = np.linspace(za, zb, max(2, int(Lq(q, 14, 6, 3) * (zb - za) / 1.2) + 2))
        P = np.array([(0.0, float(ftop(z)), z) for z in zz])
        add(sweep(P, [(0, 1.0, 0)] * len(P), [(-0.002, -0.011), (0.008, -0.011), (0.008, 0.011), (-0.002, 0.011)]), part, cls="frame", node=node)
    # sill rails (fixed) and door bottom rails
    nz = Lq(q, 40, 20, 8)
    for side in (1, -1):
        zz = np.linspace(Z_CR, Z_CF, nz)
        P, O = [], []
        for z in zz:
            sec = fus_section(z, nl, nu)
            pt = sec[0] if side > 0 else sec[nl - 1]
            P.append((pt[0], pt[1], z)); O.append((side, 0.0, 0.0))
        P = np.array(P)
        ang_ = [(-0.004, -0.026), (0.006, -0.026), (0.006, 0.006), (0.022, 0.006), (0.022, 0.013), (-0.004, 0.013)]   # extruded angle
        add(sweep(P, O, [(a_, side * b_) for a_, b_ in ang_][::side]), "cf_sill", cls="frame")
        for (za, zb, node, part) in ((Z_GD + 0.01, Z_WS - 0.02, "Canopy_Gunner", "cf_gdoor"), (Z_PD + 0.01, Z_CA - 0.01, "Canopy_Pilot", "cf_pdoor")):
            zz2 = np.linspace(za, zb, Lq(q, 16, 8, 3))
            PP = []
            for z in zz2:
                sec = fus_section(z, nl, nu)
                pt = sec[0] if side > 0 else sec[nl - 1]
                PP.append((pt[0] + side * 0.004, pt[1] + 0.03, z))
            add(sweep(np.array(PP), [(side, 0.2, 0)] * len(PP), rrect(0.014, 0.03, 0.0015, min(nb, 1))), part, cls="frame", node=node)
    if q <= 1:
        # canopy latches / handles on the doors (latch side) and hinge knuckles on the hinge side
        for (zc, side, node) in ((0.5 * (Z_WS + Z_GD), -1, "Canopy_Gunner"), (0.5 * (Z_CA + Z_PD), 1, "Canopy_Pilot")):
            sec = fus_section(zc, nl, nu); pt = sec[0] if side > 0 else sec[nl - 1]
            hx = pt[0] + side * 0.03; hy = pt[1] + 0.09
            path = [(hx - side * 0.0, hy - 0.03, zc + 0.09), (hx + side * 0.02, hy - 0.01, zc + 0.07), (hx + side * 0.025, hy, zc),
                    (hx + side * 0.02, hy - 0.01, zc - 0.07), (hx, hy - 0.03, zc - 0.09)]
            hp_ = chaikin(path, Lq(q, 2, 1))
            add(sweep(hp_, [(side, 0, 0)] * len(hp_), rrect(0.005, 0.020, 0.001, 0)), "c_handle", cls="steel", node=node)
            # hinge knuckles on the opposite sill
            sec2 = fus_section(zc, nl, nu); ph = sec2[0] if side < 0 else sec2[nl - 1]
            for dz in (-0.35, 0.0, 0.35):
                add(cyl((ph[0], ph[1] + 0.028, zc + dz - 0.05), (ph[0], ph[1] + 0.028, zc + dz + 0.05), 0.011, Lq(q, 10, 6)),
                    "c_hinge", cls="frame", node=node)

def wings(q, add):
    n = Lq(q, 36, 22, 12, 8)
    for side in (1, -1):
        rings = []
        xs = [0.36, 0.50, 0.75, 1.0, 1.25, 1.45, 1.58] + ([1.61, 1.628, 1.638] if q < 2 else [1.62])
        for x in xs:
            f = np.clip((x - 0.36) / (1.58 - 0.36), 0, 1)
            ch = 0.95 - 0.15 * f; t = 0.15 - 0.03 * f; zle = 0.43 - 0.07 * f
            if x > 1.58:
                k = (x - 1.58) / 0.064; sc = math.sqrt(max(1 - k * k, 0.02))
                t *= sc; zle -= 0.03 * (1 - sc); ch -= 0.06 * (1 - sc)
            af = airfoil(ch, t, n)
            rings.append(np.c_[np.full(len(af), side * x), WING_Y + af[:, 1], zle - af[:, 0]])
        add(loft(rings), "wing_L" if side > 0 else "wing_R", cls="skin")
        if q <= 1:
            for (za_, zb_) in ((0.06, 0.20), (-0.36, -0.26)):
                for yy_, h_ in ((1, 0.074), (-1, 0.062)):
                    y0_ = WING_Y + yy_ * h_
                    add(bx(min(side * 0.34, side * 0.50), max(side * 0.34, side * 0.50), y0_ - 0.006, y0_ + 0.012 if yy_ > 0 else y0_ + 0.006,
                           za_, zb_, Lq(q, 0.002, 0), Lq(q, 1, 0)) if yy_ > 0 else
                        bx(min(side * 0.34, side * 0.50), max(side * 0.34, side * 0.50), y0_ - 0.012, y0_ + 0.006, za_, zb_, Lq(q, 0.002, 0), Lq(q, 1, 0)),
                        "wing_fit", cls="od")
                if q == 0:
                    for xb_ in (0.38, 0.46):
                        for zb2 in (za_ + 0.035, zb_ - 0.035):
                            add(_hexbolt((side * xb_, WING_Y + 0.086, zb2), (0, 1, 0), 0.015, 0.011), "wing_bolt", cls="steel")
        # wing-tip nav light: housing + lens (red port / green starboard)
        if q <= 2:
            add(lat([(0.0, 0.0), (0.03, 0.0), (0.03, 0.02), (0.0, 0.022)], Lq(q, 14, 8, 6), "x" if side > 0 else "-x",
                    (side * 1.625, WING_Y, 0.18)), "navlight_base", cls="od")
            lens = lat([(0.0, 0.0), (0.026, 0.0)] + [(0.026 * math.cos(a), 0.026 * math.sin(a)) for a in np.linspace(0.3, 1.5708, 4)],
                       Lq(q, 14, 8, 6), "x" if side > 0 else "-x", (side * 1.645, WING_Y, 0.18))
            add(lens, "lens_red" if side > 0 else "lens_green", "lens")
            if q <= 1: add(sphere_m(0.008, 6, 4, (side * 1.652, WING_Y, 0.18)), "bulb", cls="chrome")

def sphere_m(r, seg, rings, c=(0, 0, 0)):
    p = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    p[0] = (0, -r); p[-1] = (0, r)
    return lathe(p, seg, "M", sharp=89).xf(T(*c))

def racks(q, add):
    """Per hardpoint: a streamlined pylon fairing under the wing, a bomb rack at its foot (14 in lugs) and two pairs of
    sway-brace screw pads, fore and aft of the lugs, angled down onto the store. No other struts."""
    if q >= 3: return
    nb = Lq(q, 2, 1, 0)
    for xh in (HP_X[0], HP_X[1], -HP_X[1], -HP_X[0]):
        y0 = RACK_Y0; zc = HP_Z; ms = []
        # pylon fairing: NACA section in plan (z, x), tapering slightly toward the rack, buried in the wing at the top
        na = Lq(q, 20, 12, 8)
        rings = []
        for yy, ch, tk in ((y0 + 0.06, 0.60, 0.085), (y0 + 0.11, 0.64, 0.095), (WING_Y - 0.005, 0.68, 0.10)):
            af = airfoil(ch, tk / ch, na)
            rings.append(np.c_[af[:, 1], np.full(len(af), yy), zc + 0.36 - (0.68 - ch) * 0.35 - af[:, 0]])
        ms.append(loft(rings))
        # bomb rack body with rounded ends, sitting under the pylon
        L = 0.70
        prof = [(zc + L / 2 - 0.05, y0), (zc + L / 2, y0 + 0.025), (zc + L / 2, y0 + 0.045), (zc + L / 2 - 0.03, y0 + 0.07),
                (zc - L / 2 + 0.03, y0 + 0.07), (zc - L / 2, y0 + 0.045), (zc - L / 2, y0 + 0.025), (zc - L / 2 + 0.05, y0)]
        ms.append(ex_x(prof, -0.055, 0.055, Lq(q, 0.008, 0.006, 0), 1))
        if q <= 1:
            for zl in (zc + 0.178, zc - 0.178):    # suspension hooks (lug engagement)
                ms.append(bx(-0.010, 0.010, y0 - 0.014, y0 + 0.002, zl - 0.024, zl + 0.024))
        for zb in ((zc + 0.262, zc - 0.262) if q <= 1 else ()):
            for sd in (-1, 1):
                # stout sway-brace arm out of the rack side, screw angled down-outboard, swivel pad on the store tangent
                if q == 0: ms.append(bx(sd * 0.050, sd * 0.092, y0 + 0.004, y0 + 0.046, zb - 0.026, zb + 0.026))
                a_ = np.array((sd * 0.084, y0 + 0.010, zb)); b_ = np.array((sd * 0.106, y0 - 0.018, zb))
                ms.append(cyl(a_, b_, 0.014, Lq(q, 8, 4, 4)))
                if q == 0: ms.append(lat([(0.0, 0.0), (0.020, 0.0), (0.020, 0.012), (0.0, 0.012)], 6, "y", (sd * 0.084, y0 + 0.046, zb)))  # lock nut
                pad = bx(-0.030, 0.030, -0.009, 0.009, -0.030, 0.030)
                ms.append(pad.xf(chain(T(sd * 0.112, y0 - 0.026, zb), Rz(sd * D(40)))))
        if q == 0:
            ms.append(cyl((0.0, y0 + 0.01, zc), (0.0, y0 - 0.008, zc), 0.016, 8))     # ejector / arming plug
            for zz in (zc + 0.08, zc - 0.08):                                         # pylon attach bolts
                ms.append(cyl((-0.048, y0 + 0.13, zz), (0.048, y0 + 0.13, zz), 0.008, 6))
        m = merge(ms).xf(T(xh, 0, 0))
        add(m, "rack", cls="od", share=None if xh == HP_X[0] else T(HP_X[0] - xh, 0, 0))

FIN_LE = [(1.45, -6.05), (1.62, -6.42), (1.85, -6.85), (2.4, -7.48), (3.22, -8.34)]
FIN_TE = [(1.45, -8.34), (1.62, -8.42), (3.22, -9.12)]
FIN_T = [(1.45, 0.27), (1.65, 0.22), (2.2, 0.16), (3.22, 0.10)]

def fin(q, add):
    n = Lq(q, 40, 24, 12, 8)
    ys = list(np.linspace(1.45, 3.22, Lq(q, 12, 7, 4, 3))) + ([3.245, 3.262, 3.27] if q < 2 else [3.255])
    rings = []
    for y in ys:
        yy = min(y, 3.22)
        le = float(stv(FIN_LE, yy)); te = float(stv(FIN_TE, yy)); th = float(stv(FIN_T, yy))
        ch = le - te; t = th / ch
        if y > 3.22:
            k = (y - 3.22) / 0.052; sc = math.sqrt(max(1 - k * k, 0.03)); t *= sc
            le -= 0.05 * (1 - sc); ch -= 0.08 * (1 - sc)
        af = airfoil(ch, t, n, camber=0.012)
        rings.append(np.c_[af[:, 1], np.full(len(af), y), le - af[:, 0]])
    add(loft(rings), "fin", cls="skin")
    # tail skid (bent tube) and its pad
    if q <= 2:
        path = chaikin([(0, 1.36, -7.25), (0, 1.22, -7.5), (0, 1.06, -7.82), (0, 1.0, -8.0), (0, 0.99, -8.08)], Lq(q, 2, 1, 0))
        add(tube(path, 0.022, Lq(q, 10, 8, 6), "M"), "tailskid", cls="od")
    # tail position light (white) at the root of the fin trailing edge
    if q <= 2:
        add(lat([(0.0, 0.0), (0.022, 0.0), (0.022, 0.03), (0.0, 0.03)], Lq(q, 12, 8, 6), "-z", (0, 1.60, -8.36)), "taillight_base", cls="od")
        add(lat([(0.0, 0.0), (0.02, 0.0)] + [(0.02 * math.cos(a), 0.02 * math.sin(a)) for a in np.linspace(0.3, 1.5708, 4)],
                Lq(q, 12, 8, 6), "-z", (0, 1.60, -8.39)), "lens_white", "lens")

def tail_drive(q, add):
    """Drive-shaft cover along the boom top and up the fin leading edge, 42 and 90 degree gearboxes."""
    zb = np.linspace(-2.62, -6.2, Lq(q, 18, 12, 6, 3))
    path = [(0.0, float(ftop(z)) - 0.006, z) for z in zb]
    fy = np.linspace(1.80, 2.70, Lq(q, 10, 6, 3, 2))
    path += [(0.0, y, float(stv(FIN_LE, y)) + 0.035) for y in fy]
    path = chaikin(path, Lq(q, 1, 1, 0, 0))
    tg = np.gradient(path, axis=0); outs = np.c_[np.zeros(len(tg)), -tg[:, 2], tg[:, 1]]
    outs /= np.linalg.norm(outs, axis=1, keepdims=True)
    na = Lq(q, 10, 6, 3, 2)
    sec = [(-0.02, -0.07), (-0.02, 0.07)] + [(0.065 * math.sin(a), 0.07 * math.cos(a)) for a in np.linspace(0, math.pi, na + 2)[1:-1]]
    sec = [(-0.02, 0.07)] + [(0.065 * math.sin(a), 0.07 * math.cos(a)) for a in np.linspace(0, math.pi, na + 2)[1:-1]] + [(-0.02, -0.07)]
    add(sweep(path, outs, sec[::-1]), "shaftcover", cls="skin")
    if q <= 2:
        # 42 degree gearbox at the fin root, 90 degree gearbox at the tail-rotor hub
        add(lat([(0.0, -0.11), (0.08, -0.11), (0.10, -0.06), (0.10, 0.06), (0.08, 0.11), (0.0, 0.11)], Lq(q, 16, 10, 6), "z",
                (0, float(ftop(-6.3)) + 0.03, -6.3)), "gearbox42", cls="od")
        g = lat([(0.0, -0.16), (0.075, -0.16), (0.105, -0.12), (0.115, 0.0), (0.105, 0.10), (0.06, 0.15), (0.0, 0.155)], Lq(q, 18, 10, 6), "x",
                (0.04, TR_HUB[1], TR_HUB[2]))
        add(g, "gearbox90", cls="od")
        if q <= 1:
            add(lat([(0.0, 0.0), (0.03, 0.0), (0.03, 0.04), (0.014, 0.05), (0.0, 0.05)], 10, "y", (0.04, TR_HUB[1] + 0.105, TR_HUB[2] + 0.02)),
                "gb_filler", cls="steel")
            for k in range(6):
                a = 2 * math.pi * k / 6
                add(cyl((0.16, TR_HUB[1] + 0.09 * math.cos(a), TR_HUB[2] + 0.09 * math.sin(a)),
                        (0.175, TR_HUB[1] + 0.09 * math.cos(a), TR_HUB[2] + 0.09 * math.sin(a)), 0.009, 6), "gb_bolts", cls="steel")

def tail_rotor(q, add):
    if q >= 3:
        hub = T(*TR_HUB)
        for s in (1, -1):
            add(bx(-0.012, 0.012, -0.1, 0.1, 0.1, R_TAIL).xf(chain(hub, Rx(0 if s > 0 else math.pi))), "tr_blade", node="TailRotor", cls="blade_t")
        return
    H = TR_HUB; seg = Lq(q, 14, 10, 6)
    add(cyl((0.18, H[1], H[2]), (H[0] + 0.02, H[1], H[2]), 0.032, seg), "tr_shaft", node="TailRotor", cls="steel")
    add(bx(H[0] - 0.03, H[0] + 0.03, H[1] - 0.05, H[1] + 0.05, H[2] - 0.17, H[2] + 0.17, Lq(q, 0.012, 0.01, 0), Lq(q, 2, 1, 0)), "tr_yoke",
        node="TailRotor", cls="hub")
    add(lat([(0.0, 0.0), (0.045, 0.0), (0.045, 0.03), (0.03, 0.06), (0.0, 0.065)], seg, "x", (H[0] + 0.03, H[1], H[2])), "tr_nut",
        node="TailRotor", cls="steel")
    nb = Lq(q, 24, 12, 8)
    for s in (1, -1):
        M = chain(T(*H), Rx(0 if s > 0 else math.pi))
        grip = lat([(0.0, 0.14), (0.04, 0.14), (0.045, 0.17), (0.045, 0.25), (0.03, 0.28), (0.0, 0.28)], seg, "z")
        ms = [grip]
        rings = []
        rs = [0.27, 0.32, 0.45, 0.8, 1.15, 1.25, 1.285] if q < 2 else [0.27, 1.25, 1.29]
        for r in rs:
            ch = C_TAIL if r > 0.32 else 0.16
            af = airfoil(ch, 0.11 if r > 0.32 else 0.2, nb)
            if r > 1.25: af = af * [1, 0.6]
            rings.append(np.c_[af[:, 1], 0.25 * ch - af[:, 0], np.full(len(af), r)])
        ms.append(loft(rings))
        if q <= 1:   # pitch horn + link
            ms.append(bx(0.03, 0.05, 0.03, 0.09, 0.17, 0.2, 0.004, 1))
            ms.append(cyl((0.05, 0.08, 0.185), (0.11, 0.05, 0.06), 0.008, 6))
        m = merge(ms).xf(M)
        add(m, "tr_blade", node="TailRotor", cls="blade_t", share=None if s > 0 else chain(T(*H), Rx(-math.pi), T(*(-H))))
    if q <= 1:  # pitch-change crosshead outboard of the hub
        add(lat([(0.0, 0.0), (0.05, 0.0), (0.05, 0.02), (0.02, 0.03), (0.0, 0.03)], seg, "x", (H[0] + 0.1, H[1], H[2])),
            "tr_xhead", node="TailRotor", cls="steel")
        add(cyl((H[0] + 0.05, H[1], H[2]), (H[0] + 0.1, H[1], H[2]), 0.012, 8), "tr_xhead", node="TailRotor", cls="steel")

def elevator(q, add):
    n = Lq(q, 30, 20, 10, 6)
    xs = [-1.05, -1.04, -1.02] + list(np.linspace(-1.0, 1.0, Lq(q, 5, 3, 2, 2))) + [1.02, 1.04, 1.05] if q < 2 else [-1.05, 0.0, 1.05]
    rings = []
    for x in xs:
        ax_ = abs(x); f = min(ax_ / 1.0, 1.0)
        ch = 0.64 - 0.12 * f; t = 0.13
        le = -5.08 - 0.06 * f
        if ax_ > 1.0:
            k = (ax_ - 1.0) / 0.052; sc = math.sqrt(max(1 - k * k, 0.03)); t *= sc
        af = airfoil(ch, t, n, camber=-0.035)
        rings.append(np.c_[np.full(len(af), x), 1.40 + af[:, 1], le - af[:, 0]])
    add(loft(rings), "elevator", node="Elevator", cls="skin")
    if q <= 1:  # boom-side fairing plates where the elevator passes through
        for s in (1, -1):
            x = surf_x(-5.3, 1.40, s) + s * 0.004
            add(lat([(0.0, 0.0), (0.09, 0.0), (0.09, 0.008), (0.0, 0.01)], 16, "x" if s > 0 else "-x", (x - s * 0.006, 1.40, -5.3)),
                "elev_plate", node="Elevator", cls="od")

SHOES = ((-1.05, 0.45), (0.62, 2.36))   # replaceable steel wear shoes under the skid contact zones (z ranges)
TIE_Z = 0.80                              # tie-down ring on each skid

def _hexbolt(c, axis, r, h, seg=6):
    """Plain hex head / nut: a 6-sided prism from c along axis."""
    c = np.asarray(c, float); a = np.asarray(axis, float); a /= np.linalg.norm(a)
    return cyl(c, c + a * h, r, seg)

def skids(q, add):
    """Bell-pattern skid gear: round aluminium skid tubes and cross tubes (they are round), plus the hardware that
    carries the loads: bolted steel wear shoes, cast saddle clamps (through-bolts, castellated nuts, cotter pins),
    forged belly fittings with strap caps over rubber pads, toe and aft end caps, bolted boarding steps on formed
    brackets, a tie-down ring per skid. Countersunk shoe bolts, scrapes, mud and dents are in the texture."""
    seg = Lq(q, 12, 8, 6, 6)
    SY = SKID_Y
    Ri, Ro = SKID_R + 0.0005, SY        # wear shoe: inner face on the tube, outer face on the ground (y = 0)
    shoe_sec = [(Ro * math.cos(D(t_)), Ro * math.sin(D(t_))) for t_ in np.linspace(-38, 38, Lq(q, 5, 4, 3, 3))]
    shoe_sec += [(Ri * math.cos(D(t_)), Ri * math.sin(D(t_))) for t_ in np.linspace(38, -38, Lq(q, 5, 4, 3, 3))]
    for side in (1, -1):
        x = side * SKID_X
        R = 0.32
        path = [(x, SY, -1.14), (x, SY, 0.0), (x, SY, 1.5), (x, SY, 2.40)]
        for a in np.linspace(0, D(72), Lq(q, 9, 6, 3, 2))[1:]:
            path.append((x, SY + R * (1 - math.cos(a)), 2.40 + R * math.sin(a)))
        a = D(72); path.append((x, SY + R * (1 - math.cos(a)) + 0.06 * math.sin(a), 2.40 + R * math.sin(a) + 0.06 * math.cos(a)))
        # straight run as one tube; the upturned bend as its own arc-length segments (separate UV islands at 2x texel
        # density, so the scrape follows the bend instead of smearing across planar projections)
        # one continuous sweep (shared rings, no gaps), its triangles split at z 2.40 and at thirds of the bend angle
        full = tube(path, SKID_R, seg, "M", caps=(True, False))
        cen = full.P[full.I].mean(1)
        bang = np.degrees(np.arctan2(np.clip(cen[:, 2] - 2.40, 0, None), (SY + R) - cen[:, 1])) * (cen[:, 2] > 2.40)
        grp = np.where(cen[:, 2] <= 2.40, -1, np.minimum((bang / 26.0).astype(int), 2 if q <= 1 else 0))
        def _subm(mm_, sel_):
            u_, inv_ = np.unique(mm_.I[sel_].reshape(-1), return_inverse=True)
            return Mesh(mm_.P[u_], mm_.N[u_], mm_.UV[u_], inv_.reshape(-1, 3), mm_.mat)
        ms = [_subm(full, grp == -1)]
        for g_ in sorted(set(grp.tolist()) - {-1}):
            add(_subm(full, grp == g_), "skid_toe", cls="tube", share=None if side > 0 else MIRROR, dens=2.0)
        if q <= 2:
            # toe: welded plug, a shallow dome on the tube end with a fillet weld bead round the joint
            e0, e1 = np.array(path[-2]), np.array(path[-1]); dv = (e1 - e0) / np.linalg.norm(e1 - e0)
            dome = [(SKID_R + 0.0004, -0.004)] + [(SKID_R * math.cos(D(t_)), 0.016 * math.sin(D(t_))) for t_ in np.linspace(0, 90, Lq(q, 6, 4, 3))]
            add(orient(lat(dome, seg, "z", sharp=60), dv, (1, 0, 0), e1), "skid_toe", cls="tube", share=None if side > 0 else MIRROR, dens=2.0)
            if q <= 1:
                bead = [(SKID_R + 0.0032 * math.cos(D(t_)) * 0.8, 0.0032 * math.sin(D(t_))) for t_ in np.linspace(-90, 90, Lq(q, 4, 3))]
                add(orient(lat(bead, seg, "z", sharp=80), dv, (1, 0, 0), e1 - dv * 0.0005), "skid_weld", cls="steel",
                    share=None if side > 0 else MIRROR)
            # aft end: plug cap
            ms.append(lat([(0.0, 0.0), (0.041, 0.0), (0.041, 0.012), (0.03, 0.02), (0.0, 0.02)], seg, "-z", (x, SY, -1.14)))
        if q <= 1:   # wear shoes: own part at higher texel density so the countersunk bolts and scrapes read
            add(merge([sweep([(x, SY, z0), (x, SY, z1)], [(0, -1, 0)] * 2, shoe_sec) for (z0, z1) in SHOES]), "skid_shoe", cls="tube",
                share=None if side > 0 else MIRROR, dens=2.5)
            # tie-down: welded lug on the outboard top quarter, steel ring through it hanging outboard
            ms.append(bx(x - 0.005, x + 0.005, SY + 0.036, SY + 0.066, TIE_Z - 0.022, TIE_Z + 0.022, 0.0, 0)
                      .xf(chain(T(x, SY, TIE_Z), Rz(D(-35 * side)), T(-x, -SY, -TIE_Z))))
            if q == 0:
                rc = np.array((x + side * 0.050, SY + 0.050, TIE_Z))
                ring = [rc + 0.021 * np.array((math.cos(t_), math.sin(t_) * 0.94, 0.30 * math.sin(t_))) for t_ in np.linspace(0, 2 * math.pi, 9)]
                ms.append(tube(ring, 0.0045, 4, "M", caps=(False, False)))
        mm = merge(ms)
        add(mm, "skid", cls="tube", share=None if side > 0 else MIRROR, dens=1.0)
        for zc in (XT_F, XT_A):
            # cast saddle: sleeve on the skid, socket up round the cross-tube leg, split clamp ears through-bolted
            add(lat([(0.0, -0.08), (0.054, -0.08), (0.056, -0.06), (0.056, 0.06), (0.054, 0.08), (0.0, 0.08)] if q < 2 else
                    [(0.0, -0.08), (0.055, -0.08), (0.055, 0.08), (0.0, 0.08)], seg, "z", (x, SY, zc)), "saddle", cls="od")
            if q <= 1:
                add(lat([(0.049, SY + 0.03), (0.060, SY + 0.03), (0.060, SY + 0.085), (0.053, SY + 0.115), (0.049, SY + 0.115)],
                        Lq(q, 10, 8), "y", (x, 0, zc), sharp=30), "saddle", cls="od")
                add(bx(x - 0.085, x + 0.085, SY - 0.011, SY + 0.011, zc - 0.065, zc + 0.065, Lq(q, 0.002, 0), Lq(q, 1, 0)), "saddle", cls="od")
                if q == 0:
                    for (dx_, dz_) in ((0.068, 0.040), (-0.068, -0.040), (0.068, -0.040), (-0.068, 0.040)):
                        bp = np.array((x + dx_, SY, zc + dz_))
                        add(_hexbolt(bp + (0, 0.011, 0), (0, 1, 0), 0.0105, 0.008), "saddle_bolt", cls="steel")      # head
                        add(_hexbolt(bp - (0, 0.011, 0), (0, -1, 0), 0.0105, 0.010), "saddle_bolt", cls="steel")     # castellated nut
                        if dx_ * side > 0:   # cotter pin through the visible (outboard) tails
                            add(bx(bp[0] - 0.007, bp[0] + 0.007, SY - 0.026, SY - 0.0235, bp[2] - 0.0012, bp[2] + 0.0012), "saddle_pin", cls="steel")
        # ground-handling (jack) fitting on the tube: lug + side boss
        if q <= 2:
            add(bx(x - 0.03, x + 0.03, SY + 0.03, SY + 0.07, GHW_Z - 0.05, GHW_Z + 0.05, Lq(q, 0.002, 0, 0), Lq(q, 1, 0, 0)), "ghw_fit", cls="steel")
            add(cyl((x, SY + 0.0, GHW_Z), (x + side * 0.075, SY, GHW_Z), 0.024, Lq(q, 12, 8, 6)), "ghw_fit", cls="steel")
            add(cyl((x + side * 0.06, SY, GHW_Z), (x + side * 0.085, SY, GHW_Z), 0.03, Lq(q, 12, 8, 6)), "ghw_fit", cls="steel")
    # cross tubes: sprung arched bows from the belly fittings out and down to the saddles
    for zc in (XT_F, XT_A):
        for side in (1, -1):
            half = [(0.12, 0.555), (0.32, 0.565), (0.55, 0.575), (0.78, 0.556), (0.95, 0.49), (1.045, 0.37), (1.07, 0.24), (1.066, 0.12),
                    (1.065, SKID_Y + 0.03)]
            path = chaikin([(side * a, b, zc) for a, b in half], Lq(q, 1, 0, 0, 0))
            add(tube(path, 0.048, Lq(q, 10, 8, 6, 6), "M", caps=(False, True)), "xtube", cls="tube", dens=0.6)
            if q <= 2:
                # forged belly fitting: block bolted to the keel, strap cap under the tube over a rubber pad, two cap bolts
                # where the tube leaves the belly skin: block half buried in the keel, strap round the exposed underside
                xs_ = surf_x(zc, 0.60, side) + side * 0.012; yt = float(np.interp(abs(xs_), [a for a, b in half], [b for a, b in half]))
                add(bx(xs_ - 0.042, xs_ + 0.042, yt, yt + 0.10, zc - 0.072, zc + 0.072, Lq(q, 0.003, 0, 0), Lq(q, 1, 0, 0)), "xt_fitting", cls="od")
                if q <= 1:
                    add(lat([(0.0490, -0.026), (0.0505, -0.026), (0.0505, 0.026), (0.0490, 0.026)], 6, "x", (xs_, yt, zc), sharp=30, arc=(180, 360)),
                        "xt_pad", cls="rubber")
                    add(lat([(0.0505, -0.021), (0.0565, -0.021), (0.0565, 0.021), (0.0505, 0.021)], 6, "x", (xs_, yt, zc), sharp=30, arc=(180, 360)),
                        "xt_strap", cls="od")
                    for sz_ in (1, -1):
                        add(bx(xs_ - 0.021, xs_ + 0.021, yt - 0.002, yt + 0.006, zc + sz_ * 0.050, zc + sz_ * 0.074), "xt_strap", cls="od")
                        if q == 0:
                            add(_hexbolt((xs_, yt - 0.002, zc + sz_ * 0.062), (0, -1, 0), 0.0085, 0.007), "xt_bolt", cls="steel")
    # boarding steps: flat tread plate on two formed brackets, clamped round the forward cross-tube legs
    if q <= 2:
        for side in (1, -1):
            if q <= 1:
                add(lat([(0.0470, 0.302), (0.0540, 0.302), (0.0540, 0.336), (0.0470, 0.336)], 8, "y", (side * 1.0556, 0, XT_F), sharp=30),
                    "step", cls="od")
                for dz_ in (-0.05, 0.05):
                    br = [(side * 1.215, 0.290, XT_F + dz_), (side * 1.128, 0.290, XT_F + dz_), (side * 1.113, 0.302, XT_F + dz_), (side * 1.113, 0.336, XT_F + dz_)]
                    add(sweep(br, [(0, 0, 1)] * len(br), [(-0.003, -0.010), (0.003, -0.010), (0.003, 0.010), (-0.003, 0.010)]), "step", cls="od")
                if q == 0:
                    for dz_ in (-0.05, 0.05): add(_hexbolt((side * 1.115, 0.319, XT_F + dz_), (side, 0, 0), 0.0075, 0.006), "step", cls="steel")
            add(bx(side * 1.112 if side > 0 else -1.225, 1.225 if side > 0 else -1.112, 0.2965, 0.3045, XT_F - 0.085, XT_F + 0.085,
                   Lq(q, 0.002, 0, 0), Lq(q, 1, 0, 0)), "step", cls="tread")

def main_rotor(q, add):
    H = np.array((0.0, HUB_Y, 0.0)); nd = "MainRotor"
    seg = Lq(q, 24, 14, 8, 6)
    # static: mast fairing collar at the cowl, mast boot, stationary swashplate with 3 servo-rod lugs, anti-drive link
    yc = float(ftop(0.0))
    if q <= 2:
        add(lat([(0.0, -0.03), (0.30, -0.03), (0.30, 0.0), (0.27, 0.045), (0.215, 0.075), (0.15, 0.085), (0.0, 0.085)], seg, "y", (0, yc - 0.01, 0)),
            "mastcollar", cls="od")
        add(lat([(0.0, 0.0), (0.15, 0.0), (0.14, 0.03), (0.105, 0.06), (0.095, 0.09), (0.088, 0.12), (0.0, 0.12)], seg, "y", (0, yc + 0.07, 0)),
            "mastboot", cls="rubber")
        add(lat([(0.0, 0.0), (0.21, 0.0), (0.235, 0.015), (0.235, 0.04), (0.20, 0.05), (0.0, 0.05)], seg, "y", (0, 3.37, 0)), "swash_lo", cls="steel")
        if q <= 1:
            add(lat([(0.0, -0.05), (0.105, -0.05), (0.105, 0.05), (0.0, 0.05)], Lq(q, 16, 10), "y", (0, 3.41, 0)), "swash_ball", cls="steel")  # uniball sleeve
            for a in (D(45), D(165), D(285)):
                c_, s_ = math.cos(a), math.sin(a)
                lug = bx(-0.02, 0.02, -0.035, 0.0, -0.045, 0.0).xf(chain(T(0.235 * c_, 3.39, 0.235 * s_), Ry(-a + math.pi / 2)))
                add(lug, "swash_lo", cls="steel")
                add(cyl((0.25 * c_, 3.36, 0.25 * s_), (0.25 * c_, yc + 0.04, 0.25 * s_), 0.014, 8), "ctl_rod", cls="steel")
                add(cyl((0.25 * c_, yc + 0.06, 0.25 * s_), (0.25 * c_, yc + 0.02, 0.25 * s_), 0.022, 8), "ctl_rod", cls="rubber")   # rod boot
            # stationary anti-drive link: swashplate lug -> bracket on the collar
            add(cyl((-0.235, 3.38, 0.0), (-0.29, yc + 0.07, 0.0), 0.012, 6), "ctl_rod", cls="steel")
            add(bx(-0.31, -0.27, yc + 0.03, yc + 0.08, -0.025, 0.025), "ctl_rod", cls="steel")
    # rotating: mast, upper swashplate with pitch-link clevises, pitch links, two-arm drive scissors, hub
    add(cyl((0, 3.05, 0), (0, 3.995, 0), 0.075 if q < 3 else 0.08, seg), "mast", node=nd, cls="steel")
    if q <= 2:
        add(lat([(0.11, 0.0), (0.25, 0.0), (0.26, 0.012), (0.26, 0.035), (0.24, 0.045), (0.11, 0.045)], seg, "y", (0, 3.425, 0)),
            "swash_up", node=nd, cls="steel")
        for s in (1, -1):   # pitch links swashplate rim -> pitch horns (horns lead the blades)
            a = np.array((s * 0.165, 3.47, s * 0.20)); b = np.array((s * 0.165, 3.90, s * 0.32))
            add(cyl(a, b, 0.017, Lq(q, 8, 6, 4)), "pitchlink", node=nd, cls="steel")
            if q == 0:
                add(cyl(a + (0, 0.035, 0.007 * s), a + (0, 0.12, 0.024 * s), 0.025, 6), "pitchlink", node=nd, cls="steel")   # hex turnbuckle barrel
                for e in (a, b):    # rod ends: forged eye across the link with the spherical bearing
                    add(cyl(e + (-0.019, 0, 0), e + (0.019, 0, 0), 0.032, 10), "pitchlink", node=nd, cls="steel")
                    if q == 0: add(cyl(e + (-0.027, 0, 0), e + (0.027, 0, 0), 0.011, 6), "pitchlink", node=nd, cls="steel")
                add(bx(s * 0.165 - 0.025, s * 0.165 + 0.025, 3.43, 3.475, s * 0.20 - 0.03, s * 0.20 + 0.03), "swash_up", node=nd, cls="steel")  # clevis
                # rotating scissors: mast collar -> upper arm -> knee -> lower arm -> swashplate lug
                col = np.array((0.0, 3.64, 0.0)); kn = np.array((s * 0.20, 3.575, -s * 0.10)); lo = np.array((s * 0.235, 3.47, -s * 0.12))
                if s > 0: add(lat([(0.074, -0.03), (0.105, -0.03), (0.105, 0.03), (0.074, 0.03)], 16, "y", col), "scissors", node=nd, cls="steel")
                add(cyl((s * 0.09, 3.64, -s * 0.045), kn, 0.016, 6), "scissors", node=nd, cls="steel")
                add(cyl(kn, lo, 0.013, 6), "scissors", node=nd, cls="steel")
                add(cyl(kn + (-0.02, 0, 0), kn + (0.02, 0, 0), 0.02, 8), "scissors", node=nd, cls="steel")
    # hub: dog-bone yoke on the trunnion (teeters about X), pillow blocks, mast nut
    r_ = Lq(q, 0.003, 0.003, 0, 0); sg = Lq(q, 1, 1, 0, 0)      # forgings: crisp small chamfers
    yoke = [(-0.66, 0.075), (-0.45, 0.075), (-0.30, 0.095), (-0.16, 0.13), (0.16, 0.13), (0.30, 0.095), (0.45, 0.075), (0.66, 0.075),
            (0.66, -0.075), (0.45, -0.075), (0.30, -0.095), (0.16, -0.13), (-0.16, -0.13), (-0.30, -0.095), (-0.45, -0.075), (-0.66, -0.075)]
    if q >= 2: yoke = [(-0.66, 0.09), (0.66, 0.09), (0.66, -0.09), (-0.66, -0.09)]
    add(ex_y(yoke, HUB_Y - 0.035, HUB_Y + 0.035, r_, sg), "yoke", node=nd + "_Teeter", cls="hub")
    if q <= 2:
        add(bx(-0.10, 0.10, HUB_Y - 0.07, HUB_Y + 0.06, -0.12, 0.12, r_, sg), "trunnion", node=nd, cls="hub")
        for s in (1, -1):
            add(cyl((s * 0.10, HUB_Y, 0), (s * 0.17, HUB_Y, 0), 0.06, Lq(q, 16, 10, 6)), "pillow", node=nd + "_Teeter", cls="hub")
            add(cyl((s * 0.17, HUB_Y, 0), (s * 0.185, HUB_Y, 0), 0.035, Lq(q, 12, 8, 6)), "pillow", node=nd + "_Teeter", cls="steel")
        add(lat([(0.0, 0.0), (0.098, 0.0), (0.098, 0.052), (0.090, 0.060), (0.0, 0.060)], 6, "y", (0, HUB_Y + 0.0, 0), sharp=30),
            "mastnut", node=nd, cls="steel")                                                                   # big hex mast nut
        add(lat([(0.0, 0.0), (0.06, 0.0), (0.06, 0.02), (0.045, 0.034), (0.0, 0.038)], Lq(q, 12, 8, 6), "y", (0, HUB_Y + 0.060, 0)),
            "mastnut", node=nd, cls="steel")
    nb = Lq(q, 22, 14, 8, 4)
    for s in (1, -1):
        M = Ry(0 if s > 0 else math.pi)
        ms = []
        if q <= 2:
            # grip: round housing on the yoke spindle + root clamp with two retention bolts and pitch horn
            ms.append(lat([(0.0, 0.40), (0.085, 0.40), (0.095, 0.43), (0.095, 0.58), (0.075, 0.62), (0.0, 0.62)], Lq(q, 20, 12, 6), "z", (0, HUB_Y, 0)))
            ms.append(bx(-0.10, 0.10, HUB_Y - 0.055, HUB_Y + 0.055, 0.58, 0.88, Lq(q, 0.003, 0.003, 0), sg))
            if q <= 1:
                for zz in (0.66, 0.80):
                    ms.append(cyl((0.0, HUB_Y - 0.07, zz), (0.0, HUB_Y + 0.07, zz), 0.022, 10))
                    ms.append(lat([(0.0, 0.0), (0.034, 0.0), (0.034, 0.014), (0.0, 0.016)], 6, "y", (0, HUB_Y + 0.055, zz)))
            # pitch horn: arm from the grip forward to the link clevis (leading side), with the link stud
            ms.append(ex_y([(0.50, 0.05), (0.43, 0.095), (0.34, 0.185), (0.30, 0.185), (0.30, 0.145), (0.40, 0.05)],
                           HUB_Y - 0.045, HUB_Y - 0.015, Lq(q, 0.005, 0, 0), 1 if q == 0 else 0))
            if q <= 1:
                ms.append(cyl((0.165, HUB_Y - 0.015, 0.32), (0.165, 3.90, 0.32), 0.011, 6))
                # grip lugs clamping the blade root (upper and lower) and the drag brace
                for yy in (1, -1):
                    ms.append(ex_y([(0.60, -0.075), (0.60, 0.075), (0.70, 0.075), (0.84, 0.05), (0.84, -0.05), (0.70, -0.075)],
                                   HUB_Y + yy * 0.048 - 0.009, HUB_Y + yy * 0.048 + 0.009, 0.004 if q == 0 else 0, 1 if q == 0 else 0))
                ms.append(cyl((-0.07, HUB_Y, 0.52), (-0.06, HUB_Y, 0.86), 0.013, 6))
        rings = []
        rs = ([0.80, 0.95, 1.25, 1.40, 2.4, 3.6, 4.8, 5.8, 6.40, 6.45, 6.62, 6.69] if q == 0 else
              [0.80, 0.95, 1.25, 1.45, 3.5, 5.5, 6.45, 6.69] if q == 1 else [0.80, 1.3, 4.0, 6.69])
        for r in rs:
            f = np.clip((r - 1.25) / 0.2, 0, 1)
            ch = 0.34 + (C_MAIN - 0.34) * f if r < 1.45 else C_MAIN
            t = 0.20 - 0.105 * np.clip((r - 0.8) / 0.6, 0, 1)
            if r < 0.95: ch = 0.34; t = 0.28
            tw = D(-6.0) * (r - 1.5) / 5.2 if r > 1.5 else 0.0
            af = airfoil(ch, t, nb) if q < 3 else np.array([(0.0, 0.0), (0.5, 0.03), (1.0, 0.0), (0.5, -0.03)]) * [ch, 1]
            if r > 6.62:
                af = af * [1, 0.75]
            xl = 0.25 * ch - af[:, 0]; yl = af[:, 1]
            c_, s_ = math.cos(tw), math.sin(tw)
            x2 = xl * c_ - yl * s_; y2 = xl * s_ + yl * c_
            droop = -0.0034 * max(r - 0.9, 0) ** 2
            rings.append(np.c_[x2, HUB_Y + y2 + droop, np.full(len(af), r)])
        tipr = R_MAIN
        rings.append(np.c_[rings[-1][:, 0] * 0.96, (rings[-1][:, 1] - HUB_Y) * 0.5 + HUB_Y - 0.0034 * (tipr - 0.9) ** 2, np.full(len(rings[-1]), tipr)])
        ms.append(loft(rings))
        if q <= 1:
            # root doublers: bonded plates over the root, narrower than the chord, ending in a taper
            dr = []
            for r, ks, kc in ((0.84, 1.10, 0.86), (1.08, 1.09, 0.80), (1.36, 1.05, 0.55)):
                ch = 0.34 + (C_MAIN - 0.34) * float(np.clip((r - 1.25) / 0.2, 0, 1)) if r >= 0.95 else 0.34
                t = 0.20 - 0.105 * float(np.clip((r - 0.8) / 0.6, 0, 1))
                af = airfoil(ch, t, Lq(q, 16, 10))
                xl = (0.25 * ch - af[:, 0]) * kc + 0.03 * ch * (1 - kc); yl = af[:, 1] * ks
                dr.append(np.c_[xl, HUB_Y + yl - 0.0034 * max(r - 0.9, 0) ** 2, np.full(len(af), r)])
            ms.append(loft(dr))
            if q == 0:   # grip bolts heads/nuts on the lower lug as well
                for zz in (0.66, 0.80):
                    ms.append(lat([(0.0, 0.0), (0.034, 0.0), (0.034, -0.014), (0.0, -0.016)], 6, "y", (0, HUB_Y - 0.055, zz)))
        m = merge(ms).xf(M)
        add(m, "blade", node=nd + "_Teeter", cls="blade", share=None if s > 0 else Ry(math.pi), dens=0.42)

def engine(q, add):
    seg = Lq(q, 28, 16, 10, 6)
    # exhaust duct: aft and up, sooty inside
    ax_ = np.array((0.0, math.sin(D(14)), -math.cos(D(14))))
    c0 = np.array((0.0, 2.33, -2.36))
    outer = lat([(0.205, -0.05), (0.215, 0.0), (0.215, 0.30), (0.205, 0.34), (0.19, 0.345), (0.185, 0.30), (0.185, -0.05)],
                seg, "z", sharp=50)
    add(orient(outer, ax_, (0, 1, 0), c0), "exhaust", cls="exhaust")
    if q <= 2:
        inner = lat([(0.186, 0.29), (0.186, -0.05), (0.0, -0.05)], seg, "z", sharp=50)
        add(orient(inner, ax_, (0, 1, 0), c0), "exhaust_in", cls="soot")
    if q <= 1:  # turbine tail cone visible inside
        add(orient(lat([(0.0, -0.04), (0.09, -0.04), (0.05, 0.08), (0.0, 0.1)], Lq(q, 16, 10), "z"), ax_, (0, 1, 0), c0), "exhaust_in", cls="soot")
    # side intakes: raised lip frame + recessed screen, both sides
    zc, yc, hz, hy = -0.72, 2.56, 0.36, 0.24
    for side in (1, -1):
        if q >= 3: break
        loop = []
        n_ = Lq(q, 4, 3, 2)
        for cx, cy, a0 in ((hz - 0.08, hy - 0.08, 0), (-hz + 0.08, hy - 0.08, 90), (-hz + 0.08, -hy + 0.08, 180), (hz - 0.08, -hy + 0.08, 270)):
            for k in range(n_ + 1):
                a = D(a0 + 90 * k / n_); loop.append((cx + 0.08 * math.cos(a), cy + 0.08 * math.sin(a)))
        P = []; O = []
        for (dz, dy) in loop:
            z = zc + dz; y = yc + dy
            x = surf_x(z, y, side); nn = surf_normal(z, y, side)
            P.append((x, y, z)); O.append(nn)
        P = np.array(P); O = np.array(O)
        sec = rrect(0.03, 0.035, 0.008, Lq(q, 2, 1, 0))
        sec = [(a + 0.008, b) for a, b in sec]
        add(sweep(P, O, sec, closed_path=True), "intake_lip", cls="od")
        # screen: a flat panel just inside the lip (normal outward), mesh weave from the atlas
        sc = np.array(loop) * 0.93
        P2 = np.array([(surf_x(zc + dz, yc + dy, side) - side * 0.012, yc + dy, zc + dz) for dz, dy in sc])
        cen = np.array((surf_x(zc, yc, side) - side * 0.02, yc, zc))
        cp = np.vstack([cen, P2]); ci = [(0, 1 + i, 1 + (i + 1) % len(P2)) for i in range(len(P2))]
        add(fix_winding(Mesh(cp, np.tile((side, 0, 0), (len(cp), 1)), np.zeros((len(cp), 2)), ci, "M")), "intake_screen", cls="screen")
    # oil-cooler grille on the cowl top, aft of the doghouse: frame + louvres
    if q <= 2:
        zg, yg = -1.95, float(ftop(-1.95))
        add(bx(-0.20, 0.20, yg - 0.03, yg + 0.025, zg - 0.30, zg + 0.30, Lq(q, 0.01, 0.006, 0), Lq(q, 2, 1, 0)), "grille_frame", cls="od")
        nlv = Lq(q, 9, 5, 0)
        for k in range(nlv):
            z = zg - 0.24 + 0.48 * k / max(nlv - 1, 1)
            add(bx(-0.17, 0.17, -0.004, 0.004, -0.03, 0.03).xf(chain(T(0, yg + 0.024, z), Rx(D(35)))), "grille_louvre", cls="od")
        add(bx(-0.18, 0.18, yg + 0.004, yg + 0.012, zg - 0.28, zg + 0.28), "grille_floor", cls="soot")

def nose(q, add):
    seg = Lq(q, 16, 10, 6, 5)
    tip = np.array((0.0, Y_TIP, Z_TIP))
    if q <= 2:
        add(lat([(0.0, -0.06), (0.065, -0.06), (0.05, 0.0), (0.036, 0.04), (0.032, 0.06), (0.0, 0.06)], seg, "z", tip + (0, 0, -0.02)),
            "boom_base", cls="steel")
    # air-data boom: tapered tube with a pitot head, alpha and beta vanes near the tip
    zb0, zb1 = Z_TIP + 0.03, 5.85
    add(cyl((0, Y_TIP, zb0), (0, Y_TIP, zb1), 0.031, seg, r1=0.017), "boom", cls="chrome")
    if q <= 2:
        add(lat([(0.0, 0.0), (0.017, 0.0), (0.012, 0.18), (0.009, 0.24), (0.0, 0.25)] if q < 2 else [(0.0, 0.0), (0.017, 0.0), (0.0, 0.25)],
                seg, "z", (0, Y_TIP, zb1)), "pitot", cls="chrome")
        zv = 5.50
        add(lat([(0.0, -0.05), (0.03, -0.04), (0.03, 0.04), (0.0, 0.05)], seg, "z", (0, Y_TIP, zv)), "vane_hub", cls="chrome")
        add(cyl((0.025, Y_TIP, zv), (0.075, Y_TIP, zv), 0.005, 6), "vane", cls="black")       # alpha vane shaft (+X), plate horizontal
        add(ex_y([(zv + 0.01, 0.06), (zv - 0.09, 0.06), (zv - 0.11, 0.095), (zv - 0.02, 0.095)], Y_TIP - 0.002, Y_TIP + 0.002), "vane", cls="black")
        add(cyl((0, Y_TIP + 0.025, zv - 0.01), (0, Y_TIP + 0.075, zv - 0.01), 0.005, 6), "vane", cls="black")   # beta vane, plate vertical
        add(ex_x([(zv, Y_TIP + 0.06), (zv - 0.10, Y_TIP + 0.06), (zv - 0.12, Y_TIP + 0.095), (zv - 0.01, Y_TIP + 0.095)], -0.002, 0.002), "vane", cls="black")
        # REMOVE BEFORE FLIGHT pitot cover + streamer
        add(lat([(0.0, -0.01), (0.022, -0.01), (0.024, 0.20), (0.0, 0.205)], seg, "z", (0, Y_TIP, zb1 + 0.06)), "rbf_cover", cls="red")
        if q <= 1:
            st = [(0.0, Y_TIP - 0.02, zb1 + 0.17)]
            for k in range(1, 9):
                t = k / 8; st.append((0.01 * math.sin(4 * t), Y_TIP - 0.02 - 0.42 * t, zb1 + 0.17 - 0.06 * t * t))
            st = np.array(st)
            outs = np.tile((1.0, 0, 0), (len(st), 1))
            add(sweep(st, outs, [(-0.0015, -0.024), (0.0015, -0.024), (0.0015, 0.024), (-0.0015, 0.024)]), "rbf_streamer", cls="red")
    # chin turret recess: collar ring around the 0.62 m recess floor
    tc = TURRET
    if q <= 2:
        add(lat([(0.31, 0.0), (0.355, 0.0), (0.37, 0.02), (0.36, 0.045), (0.31, 0.045)], Lq(q, 48, 28, 14), "-y", tc + (0, 0.002, 0)),
            "turret_collar", cls="od")
        add(lat([(0.0, 0.0), (0.311, 0.0), (0.311, 0.004), (0.0, 0.004)], Lq(q, 48, 28, 14), "-y", tc + (0, 0.004, 0)), "turret_floor", cls="dark")

def search_light(q, add):
    """Retractable search/landing light in the belly aft of the turret (node SearchLight, hinge at the forward edge)."""
    if q >= 3: return
    zc, yb = 2.95, float(stv(TB_YB, 2.95)); nd = "SearchLight"
    add(lat([(0.13, 0.0), (0.16, 0.0), (0.16, 0.012), (0.13, 0.012)], Lq(q, 32, 16, 10), "-y", (0, yb + 0.006, zc)), "sl_well", cls="od")
    add(lat([(0.0, -0.10), (0.11, -0.10), (0.125, -0.04), (0.125, 0.0), (0.0, 0.0)], Lq(q, 24, 14, 8), "-y", (0, yb + 0.004, zc)),
        "sl_housing", node=nd, cls="steel")
    add(lat([(0.0, 0.0), (0.112, 0.0)] + [(0.112 * math.cos(a), 0.02 * math.sin(a)) for a in np.linspace(0.4, 1.5708, 3)],
            Lq(q, 24, 14, 8), "-y", (0, yb + 0.0, zc)), "lens_search", "lens", node=nd)
    add(lat([(0.112, -0.002), (0.127, -0.002), (0.127, 0.006), (0.112, 0.006)], Lq(q, 24, 14, 8), "-y", (0, yb, zc)), "sl_bezel", node=nd, cls="chrome")
    if q <= 1:
        add(cyl((-0.06, yb + 0.02, zc + 0.14), (0.06, yb + 0.02, zc + 0.14), 0.014, 8), "sl_hinge", node=nd, cls="steel")

def beacon(q, add):
    if q >= 3: return
    zc = -1.15; yb = float(ftop(zc)); nd = "Beacon"
    add(lat([(0.0, 0.0), (0.085, 0.0), (0.085, 0.03), (0.075, 0.045), (0.0, 0.045)], Lq(q, 24, 14, 8), "y", (0, yb - 0.01, zc)), "beacon_base", cls="black")
    add(lat([(0.0, 0.0), (0.068, 0.0), (0.068, 0.07)] + [(0.068 * math.cos(a), 0.07 + 0.04 * math.sin(a)) for a in np.linspace(0.3, 1.5708, 4)],
            Lq(q, 24, 14, 8), "y", (0, yb + 0.035, zc)), "lens_beacon", "lens")
    if q <= 2:  # rotating reflector + lamp inside the dome
        add(lat([(0.0, 0.0), (0.012, 0.0), (0.012, 0.05), (0.0, 0.05)], 8, "y", (0, yb + 0.04, zc)), "beacon_rot", node=nd, cls="chrome")
        refl = lat([(0.0, 0.0), (0.045, 0.0), (0.045, 0.055), (0.0, 0.055)], 10, "y", arc=(-60, 60))
        add(refl.xf(T(0, yb + 0.045, zc - 0.012)), "beacon_rot", node=nd, cls="chrome")
        if q <= 1: add(sphere_m(0.014, 8, 5, (0, yb + 0.075, zc)), "bulb", node=nd, cls="chrome")

def antennas(q, add):
    if q >= 3: return
    # VHF whip on the tail boom top, raked aft
    zb = -4.3; yb = float(ftop(zb)) + 0.06
    add(lat([(0.0, 0.0), (0.035, 0.0), (0.03, 0.03), (0.012, 0.05), (0.0, 0.05)], Lq(q, 12, 8, 6), "y", (0.09, yb - 0.065, zb)), "whip_base", cls="black")
    add(cyl((0.09, yb - 0.02, zb), (0.09, yb + 0.92, zb - 0.38), 0.006, Lq(q, 6, 5, 4), r1=0.003), "whip", cls="black")
    # UHF blade antenna on the doghouse aft of the beacon, and a belly blade
    for (zc, yc, up, nm) in ((-1.45, float(ftop(-1.45)), 1, "blade_ant"), (-1.9, float(stv(TB_YB, -1.9)), -1, "blade_ant")):
        poly = [(zc + 0.10, 0.0), (zc - 0.10, 0.0), (zc - 0.16, 0.20), (zc - 0.10, 0.22)]
        m = ex_x([(a, yc + up * (b - 0.01)) for a, b in poly], -0.007, 0.007, Lq(q, 0.003, 0, 0), 1)
        add(m, nm, cls="black")

def details(q, add):
    """Fuel filler, kick steps, grab handles, mast-area stencil plates."""
    if q >= 2: return
    # fuel filler (left side, aft of the wing)
    zf, yf = -0.95, 1.55
    x = surf_x(zf, yf, 1)
    add(lat([(0.0, 0.0), (0.065, 0.0), (0.065, 0.006), (0.0, 0.006)], 20, "x", (x - 0.003, yf, zf)), "filler_ring", cls="steel")
    add(lat([(0.0, 0.0), (0.048, 0.0), (0.048, 0.012), (0.04, 0.018), (0.0, 0.018)], 20, "x", (x + 0.001, yf, zf)), "filler_cap", cls="steel")
    add(bx(x + 0.016, x + 0.026, yf - 0.006, yf + 0.006, zf - 0.035, zf + 0.035, 0.003, 1), "filler_cap", cls="steel")
    # kick steps (spring flaps) up both sides, below each door, and grab handles at the sills
    for side, zk in ((1, 1.35), (-1, 2.75), (1, 2.75), (-1, 1.35)):
        for yk in (0.85, 1.25):
            xs = surf_x(zk, yk, side); nn = surf_normal(zk, yk, side)
            flap = bx(-0.003, 0.004, -0.045, 0.045, -0.06, 0.06)
            add(orient(flap, (0, 0, 1), (0, 1, 0), (xs, yk, zk)), "kickstep", cls="tread")
            add(orient(bx(-0.0015, 0.0005, -0.05, 0.05, -0.065, 0.065), (0, 0, 1), (0, 1, 0), (xs, yk, zk)), "kickstep_rim", cls="dark")
    for side, zh in ((1, 1.10), (-1, 2.45), (1, 2.45), (-1, 1.10)):
        y0 = float(stv(TB_YS, zh)) - 0.10; xs = surf_x(zh, y0, side)
        path = [(xs - side * 0.01, y0, zh + 0.11), (xs + side * 0.035, y0, zh + 0.09), (xs + side * 0.045, y0, zh),
                (xs + side * 0.035, y0, zh - 0.09), (xs - side * 0.01, y0, zh - 0.11)]
        hp_ = chaikin(path, Lq(q, 1, 0))
        add(sweep(hp_, [(side, 0, 0)] * len(hp_), rrect(0.006, 0.024, 0.001, 0)), "grabhandle", cls="steel")    # stamped flat-bar handle
    # lift/hoist ring plate by the mast and jack pads under the belly
    for zj in (1.9, -1.4):
        add(bx(-0.06, 0.06, float(stv(TB_YB, zj)) - 0.012, float(stv(TB_YB, zj)) + 0.01, zj - 0.06, zj + 0.06, 0.004, 1), "jackpad", cls="steel")

def build_exterior(q, add):
    f = ext_fuselage(q, add)
    canopy_frames(q, add, f)
    wings(q, add); racks(q, add); fin(q, add); tail_drive(q, add); tail_rotor(q, add); elevator(q, add)
    skids(q, add); main_rotor(q, add); engine(q, add); nose(q, add); search_light(q, add); beacon(q, add)
    antennas(q, add); details(q, add); test_exterior(q, add)

def _fin_x(y, z):
    """Outer (+x) surface of the fin at height y, station z."""
    le = float(stv(FIN_LE, y)); te = float(stv(FIN_TE, y)); th = float(stv(FIN_T, y)); ch = le - te
    af = airfoil(ch, th / ch, 80, camber=0.012); xs_, zs_ = af[:, 1], le - af[:, 0]
    m_ = xs_ > 0; o = np.argsort(zs_[m_])
    return float(np.interp(z, zs_[m_][o], xs_[m_][o]))

def test_exterior(q, add):
    """Flight-test additions outside: instrumentation conduit along the boom and up the fin to an accelerometer on the
    90-degree gearbox, and a camera pod on the cabin roof looking up at the rotor head."""
    if q >= 2: return
    pts = [(float(surf_x(z, float(ftop(z)) - 0.11, 1)) + 0.011, float(ftop(z)) - 0.11, z) for z in np.linspace(-2.80, -6.15, Lq(q, 9, 4))]
    for y in np.linspace(1.78, 2.74, Lq(q, 5, 3)):
        z = float(stv(FIN_LE, y)) - 0.12; pts.append((_fin_x(y, z) + 0.011, y, z))
    pts.append((0.105, 2.93, -8.12))
    path = chaikin(np.array(pts), Lq(q, 1, 0))
    add(tube(path, 0.0095, Lq(q, 6, 4), "M"), "tc_conduit", cls="od")
    if q == 0:
        for p_ in path[2:-3:4]:
            add(bx(p_[0] - 0.013, p_[0] + 0.006, p_[1] - 0.016, p_[1] + 0.016, p_[2] - 0.011, p_[2] + 0.011), "tc_clamp", cls="steel")
    add(bx(0.075, 0.135, 2.955, 2.99, -8.15, -8.10, Lq(q, 0.002, 0), Lq(q, 1, 0)), "tc_sensor", cls="steel")              # accelerometer block
    if q == 0: add(cyl((0.105, 2.93, -8.12), (0.105, 2.958, -8.12), 0.011, 8), "tc_sensor", cls="steel")
    # camera pod on the roof aft of the canopy, aimed at the rotor head
    zc = 0.62; base = np.array((0.17, float(ftop(zc)), zc))
    pc = base + (0, 0.085, 0); aim = np.array((0.0, HUB_Y - 0.05, 0.0)) - pc; aim /= np.linalg.norm(aim)
    pod = lat([(0.0, -0.13), (0.035, -0.12), (0.055, -0.07), (0.058, 0.04), (0.055, 0.075), (0.0, 0.075)], Lq(q, 14, 8), "z", sharp=50)
    add(orient(pod, aim, (0, 0, -1), pc), "tc_campod", cls="od")
    add(orient(disc_uv(np.zeros(3), np.array((1.0, 0, 0)), np.array((0, 1.0, 0)), 0.04, (2016, 2016, 2032, 2032), 12), aim, (0, 0, -1), pc + aim * 0.0755),
        "tc_camwin", "panel")
    add(bx(base[0] - 0.02, base[0] + 0.02, base[1] - 0.03, base[1] + 0.05, zc - 0.07, zc + 0.07, Lq(q, 0.002, 0), Lq(q, 1, 0)), "tc_campylon", cls="od")

# =================================================================== cockpit
FLOOR = [(Z_CR - 0.01, 1.08), (2.275, 1.08), (2.285, 0.70), (2.95, 0.70), (3.22, 0.86), (Z_CF + 0.01, 0.86)]
H_GUN = np.array((0.0, 1.06, 2.60))        # gunner H-point (seat reference point)
H_PIL = np.array((0.0, 1.45, 1.24))        # pilot H-point (raised 0.39 m)
EYE_GUN = np.array((0.0, 1.82, 2.71))
EYE_PIL = np.array((0.0, 2.21, 1.37))
PANEL_P = dict(c=np.array((0.0, 1.76, 2.03)), tilt=D(14), w=0.64, h=0.36)     # pilot main panel (centre, tilt back)
PANEL_G = dict(c=np.array((0.0, 1.42, 3.46)), tilt=D(22), w=0.50, h=0.22)     # gunner panel
PATLAS = 2048

def floor_y(z): return float(np.interp(z, [a for a, b in FLOOR], [b for a, b in FLOOR]))

def lower_dense(z, inset):
    p = fus_params(z)
    W = float(p["w"]); Dp = float(p["ys"] - p["yb"]); el, bw, ys = float(p["el"]), float(p["bw"]), float(p["ys"])
    ph = np.linspace(0, math.pi, 500); c, s_ = np.cos(ph), np.sin(ph); d = np.abs(s_) ** (2 / el)
    lo = np.c_[W * sgnpow(c, 2 / el) * (1 - (1 - bw) * d ** 2), ys - Dp * d]
    e = np.gradient(lo, axis=0); n = np.c_[e[:, 1], -e[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.mean(n[:, 1]) > 0: n = -n            # point outward (down at the belly)
    return lo - n * inset

def inner_u(z, nw, nf, inset=0.03):
    """Inner cockpit liner at station z: left wall (sill -> floor), floor, right wall (floor -> sill)."""
    lo = lower_dense(z, inset); fy = max(floor_y(z), float(lower_dense(z, inset)[:, 1].min()) + 0.003)
    ok = lo[:, 1] >= fy
    k0 = np.argmax(~ok)                # first index below the floor on the left
    k1 = len(lo) - np.argmax(~ok[::-1]) - 1
    def cross(i, j):
        a, b = lo[i], lo[j]; t = (fy - a[1]) / (b[1] - a[1] + 1e-12); return a + (b - a) * t
    L = np.vstack([lo[:k0], cross(k0 - 1, k0)]); R = np.vstack([cross(k1, k1 + 1), lo[k1 + 1:]])
    Fl = np.c_[np.linspace(L[-1, 0], R[0, 0], nf + 2)[1:-1], np.full(nf, fy)]
    return np.vstack([_resample(L, nw), Fl, _resample(R, nw)])

def cockpit_zs(q):
    zs = list(np.linspace(Z_CR, Z_CF, Lq(q, 46, 22, 8))) + [2.275, 2.285, 2.95, 3.22, Z_CR, Z_CF]
    zs = np.unique(np.round(zs, 4)); keep = [zs[0]]
    for v in zs[1:]:
        if v - keep[-1] > 0.006: keep.append(v)
    return np.array(keep)

def tub(q, add):
    nw, nf = Lq(q, 14, 8, 4), Lq(q, 6, 3, 2)
    zs = cockpit_zs(q)
    rings = np.array([np.c_[inner_u(z, nw, nf), np.full(2 * nw + nf, z)] for z in zs])
    m = grid_mesh(rings)
    # normals must point into the cockpit (toward the centreline / up)
    c = np.c_[np.zeros(len(m.P)), m.P[:, 1] + 0.3, m.P[:, 2]]
    if np.einsum("ij,ij->", m.N, c - m.P) < 0: m = m.flip()
    fix_winding(m)
    parts = split_z(m, (2.28,))
    add(parts[0], "tub_pilot", "int", cls="int"); add(parts[1], "tub_gunner", "int", cls="int")
    # sill caps: outer sill vertex -> inner wall top
    nl, nu = 37, 27
    for side in (1, -1):
        G = []
        for z in zs:
            sec = fus_section(z, nl, nu); o = sec[0] if side > 0 else sec[nl - 1]
            iu = inner_u(z, nw, nf); i_ = iu[0] if side > 0 else iu[-1]
            G.append([(o[0], o[1], z), (i_[0], i_[1], z)])
        G = np.array(G); mm = grid_mesh(G)
        if np.mean(mm.N[:, 1]) < 0: mm = mm.flip()
        add(fix_winding(mm), "sillcap", "int", cls="int")
    # front bulkhead (behind the gunner panel) and rear bulkhead (behind the pilot seat, up to the canopy arch)
    for z, sgn, part in ((Z_CF - 0.004, -1, "bh_front"), (Z_CR + 0.004, 1, "bh_rear")):
        iu = inner_u(z, nw * 2, nf * 2)
        if part == "bh_rear":
            sec = fus_section(z, nl, 41, inset=0.0)
            up = sec[nl:]                                       # arch: right sill -> left sill (interior points)
            up = up[::-1] if up[0, 0] > up[-1, 0] else up
            # walk: left sill (iu[0]) down U to right sill (iu[-1]) then over the arch back to the left
            arch = up[np.argsort(-up[:, 0] * 0 + np.arange(len(up)))]
            arch = up if up[0, 0] < 0 else up[::-1]
            arch = arch * [0.985, 1] + [0, -0.012]
            poly = np.vstack([iu, arch])
        else:
            poly = iu
        tr = _earclip(poly if 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) > 0 else poly[::-1])
        pp = poly if 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) > 0 else poly[::-1]
        P = np.c_[pp, np.full(len(pp), z)]
        add(fix_winding(Mesh(P, np.tile((0, 0, sgn), (len(P), 1)), np.zeros((len(P), 2)), tr, "M")), part, "int", cls="int")
    # pilot's forward bulkhead (pedal bulkhead) between the floors, and the floor riser lip
    z = 2.30; iu = inner_u(z, 30, 4)
    sel = iu[(iu[:, 1] > 1.07) & (iu[:, 1] < 1.52)]
    xw = np.abs(sel[:, 0]).max() if len(sel) else 0.4
    add(bx(-xw, xw, 1.07, 1.50, z - 0.008, z + 0.008), "bh_pedal", "int", cls="int")
    # kick plates (tread) on the floors and the riser
    if q <= 1:
        add(bx(-0.30, 0.30, 0.701, 0.705, 2.36, 2.62, 0.001, 1), "kick_g", "int", cls="kick")
        add(bx(-0.26, 0.26, 0.861, 0.865, 3.32, 3.84, 0.001, 1), "kick_gf", "int", cls="kick")
        add(bx(-0.30, 0.30, 1.081, 1.085, 1.62, 2.24, 0.001, 1), "kick_p", "int", cls="kick")
        add(bx(-0.32, 0.32, 0.72, 1.06, 2.268, 2.272, 0.001, 1), "kick_riser", "int", cls="kick")
    # padded coaming roll along the inner edge of both sill rails
    if q <= 1:
        for side in (1, -1):
            P = []
            for z in np.linspace(Z_CR + 0.01, Z_CF - 0.01, Lq(q, 16, 12)):
                iu = inner_u(z, nw, nf); i_ = iu[0] if side > 0 else iu[-1]
                P.append((i_[0] - side * 0.010, i_[1] - 0.006, z))
            sec = [(a_ + 0.004, b_) for a_, b_ in rrect(0.026, 0.026, 0.008, Lq(q, 1, 0))]       # flat on the sill, padded toward the crew
            add(sweep(np.array(P), [(-side, 0.35, 0)] * len(P), sec), "coaming_sill", "int", cls="vinyl")

# consoles / boxes on the walls: (side, z0, z1, ytop) - wall frames stop on top of them
WALL_BLOCKS = [(1, 2.50, 3.10, 1.16), (-1, 2.50, 3.10, 1.16), (1, 1.02, 1.80, 1.44), (-1, 1.02, 1.80, 1.67)]
FRAMES_P = (1.08, 1.36, 1.64, 1.92)
FRAMES_G = (2.46, 2.74, 3.02, 3.30, 3.58, 3.82)

def _wall(z, side, n=40):
    iu = inner_u(z, n, 4)
    return iu[:n] if side > 0 else iu[-n:][::-1]          # sill -> floor

def _wall_x(z, y, side):
    w = _wall(z, side, 60)
    return float(np.interp(y, w[::-1, 1], w[::-1, 0]))

def cockpit_structure(q, add):
    """Visible airframe inside the tub: frame flanges with lightening holes (holes are in the texture), stringers, wiring
    bundles with P-clamps, plus stowage (map case, kneeboard, data-card holder)."""
    if q >= 1: return
    for z in FRAMES_P + FRAMES_G:
        for side in (1, -1):
            w = _wall(z, side, Lq(q, 40, 20))
            ybot = floor_y(z) + 0.03
            for (sd, z0, z1, yt) in WALL_BLOCKS:
                if sd == side and z0 - 0.02 < z < z1 + 0.02: ybot = max(ybot, yt + 0.004)
            w = w[(w[:, 1] >= ybot) & (w[:, 1] <= w[0, 1] - 0.025)]
            if len(w) < 3: continue
            w = _resample(w, Lq(q, 5, 5))
            P = np.c_[w, np.full(len(w), z)]
            t2 = np.gradient(w, axis=0); nrm = np.c_[t2[:, 1], -t2[:, 0]]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            if np.mean(nrm[:, 0] * -side) < 0: nrm = -nrm
            O = np.c_[nrm, np.zeros(len(nrm))]
            sgn = 1 if (z * 7.3) % 2 < 1 else -1               # channels face either way, as the stampings were fitted
            C = [(-0.002, -0.015), (0.025, -0.015), (0.025, 0.006), (0.0235, 0.006), (0.0235, -0.0135), (0.0005, -0.0135), (0.0005, 0.015), (-0.002, 0.015)]
            add(sweep(P, O, [(a_, sgn * b_) for a_, b_ in C][::sgn]), "int_frame", "int", cls="frame")
    if q == 0:
        # stringers (Z-section read as a flat flange) between the frames
        for side in (1, -1):
            for (z0, z1, ys) in ((Z_CR + 0.01, 2.27, (1.56, 1.78)), (2.29, Z_CF - 0.02, (1.29, 1.47))):
                for yy in ys:
                    zz = np.linspace(z0, z1, 8)
                    P = np.array([(_wall_x(z, yy, side), yy, z) for z in zz])
                    add(sweep(P, [(-side, 0, 0)] * len(P), [(-0.003, -0.014), (0.006, -0.009), (0.006, 0.009), (-0.003, 0.014)]),
                        "int_stringer", "int", cls="frame")
        # wiring: one flat laced bundle per side and station, strapped to each frame's inner flange, sagging between
        # frames, with one branch dropping to the console
        FL = [(0.0045 * math.cos(t_), 0.016 * math.sin(t_)) for t_ in np.linspace(0, 2 * math.pi, 7)[:-1]]
        nflag = [0]
        for side in (1, -1):
            for (z0, z1, yb_, drop) in ((Z_CR + 0.03, 2.25, 1.86, 1.36), (2.31, Z_CF - 0.04, 1.54, 2.74)):
                if side == 1 and drop < 2.0: drop = 1.56      # pilot left: branch drops aft of the stopwatch, clear of the clipboard
                fr_ = [f_ for f_ in FRAMES_P + FRAMES_G if z0 + 0.03 < f_ < z1 - 0.03]
                knots = sorted(set([z0] + fr_ + [z1])); zz = []
                for za, zb in zip(knots[:-1], knots[1:]): zz += list(np.linspace(za, zb, 3)[:-1])
                zz = np.array(zz + [z1])
                yfix = [min(yb_, float(stv(TB_YS, z)) - 0.10) for z in zz]
                fz = np.array(fr_ if fr_ else [z0])
                sag = [0.012 * min(1.0, float(np.min(np.abs(z - fz))) / 0.14) ** 1.3 * (1 if (z0 < z < z1) else 0) for z in zz]
                ys_ = [yy - sg_ for yy, sg_ in zip(yfix, sag)]
                P = np.array([(_wall_x(z, yy, side) - side * 0.030, yy, z) for z, yy in zip(zz, ys_)])
                add(sweep(P, [(-side, 0, 0)] * len(P), FL), "wiring", "int", cls="wire")
                for zc_ in fr_:
                    yy = float(np.interp(zc_, zz, ys_)); xw = _wall_x(zc_, yy, side)
                    # flat strap clamp riveted to the frame flange
                    add(bx(min(xw - side * 0.024, xw - side * 0.040), max(xw - side * 0.024, xw - side * 0.040), yy - 0.019, yy + 0.019,
                           zc_ - 0.009, zc_ + 0.009), "pclamp", "int", cls="clamp")
                yy = float(np.interp(drop, zz, ys_)); ytp = 1.44 if drop < 2.28 else 1.16
                path = np.array([(_wall_x(drop, y_, side) - side * 0.030, y_, drop + 0.024) for y_ in np.linspace(yy, ytp + 0.045, 5)])
                add(sweep(path, [(-side, 0, 0)] * len(path), [(a_ * 0.8, b_ * 0.6) for a_, b_ in FL]), "wiring", "int", cls="wire")
                # cannon plug and backshell where the branch meets the console
                pe = path[-1]
                add(cyl(pe + (0, -0.030, 0), pe + (0, -0.004, 0), 0.014, 10), "wiring_plug", "int", cls="cannon")
                add(cyl(pe + (0, -0.004, 0), pe + (0, 0.012, 0), 0.0115, 8, r1=0.008), "wiring_plug", "int", cls="cannon")
                # flight-test cables laid on the production loom later: thinner, coloured, taped at irregular
                # intervals, hanging between the ties, a few masking-tape flags
                if (side, z0 < 2.28) in ((1, True), (-1, True), (-1, False)):
                    rng_ = np.random.default_rng(int(z0 * 100) + side)
                    zt = [z0 + 0.03]
                    while zt[-1] < z1 - 0.20: zt.append(zt[-1] + float(rng_.uniform(0.14, 0.34)))
                    zt[-1] = min(zt[-1], z1 - 0.03)
                    for ci_, (cls_, dx_, dy_, rr_) in enumerate((("wire_w", 0.009, 0.010, 0.0024), ("wire_y", 0.011, -0.004, 0.0022), ("wire_k", 0.008, -0.013, 0.0030))):
                        pts_ = [(_wall_x(z_, float(np.interp(z_, zz, ys_)), side) - side * (0.030 + dx_), float(np.interp(z_, zz, ys_)) + dy_, z_) for z_ in zt]
                        add(_cable(_droop(pts_, 0.07 + 0.03 * ci_), rr_, 4), "wiring_t", "int", cls=cls_)
                    for k_, z_ in enumerate(zt[1:-1]):
                        yy_ = float(np.interp(z_, zz, ys_)); xw_ = _wall_x(z_, yy_, side) - side * 0.036
                        add(bx(xw_ - 0.009, xw_ + 0.009, yy_ - 0.021, yy_ + 0.020, z_ - 0.006, z_ + 0.006), "wiring_tie", "int", cls="tape_k")
                        if k_ % 3 == 1:
                            fx_ = chain(T(xw_, yy_ - 0.022, z_), Rx(D(rng_.uniform(-12, 12))), T(-xw_, -(yy_ - 0.022), -z_))
                            add(bx(xw_ - side * 0.0095 - 0.0006, xw_ - side * 0.0095 + 0.0006, yy_ - 0.050, yy_ - 0.022, z_ - 0.014, z_ + 0.014)
                                .xf(fx_), "wiring_flag", "int", cls="tape")
                            # written face (panel atlas), 0.3 mm proud of the tape on the cockpit side
                            add(quad_uv(np.array((xw_ - side * 0.0104, yy_ - 0.036, z_)), np.array((0, 0, float(side))), np.array((0, 1.0, 0)),
                                        FLAG[0], FLAG[1], REGION["flag%d" % (nflag[0] % 5)]).xf(fx_), "wiring_flagtext", "panel")
                            nflag[0] += 1
        # map case on the aft end of the pilot's left console, kneeboard in a wall pocket on the gunner's left wall,
        # data-card holder on the pilot's right wall beside the panel
        add(bx(0.28, 0.40, 1.44, 1.60, 1.04, 1.06), "mapcase", "int", cls="int")
        add(bx(0.28, 0.40, 1.44, 1.56, 1.22, 1.24), "mapcase", "int", cls="int")
        add(bx(0.28, 0.30, 1.44, 1.56, 1.06, 1.22), "mapcase", "int", cls="int")
        add(bx(0.38, 0.40, 1.44, 1.58, 1.06, 1.22), "mapcase", "int", cls="int")
        add(bx(0.30, 0.38, 1.440, 1.445, 1.06, 1.22), "mapcase", "int", cls="int")
        add(bx(0.31, 0.37, 1.445, 1.60, 1.09, 1.105).xf(chain(T(0.34, 1.52, 1.10), Rx(D(-6)), T(-0.34, -1.52, -1.10))), "maps", "int", cls="paper")
        add(bx(0.30, 0.375, 1.445, 1.575, 1.14, 1.155).xf(chain(T(0.34, 1.52, 1.15), Rx(D(5)), T(-0.34, -1.52, -1.15))), "maps", "int", cls="paper")
        xk = _wall_x(2.64, 1.36, 1)
        kb = bx(-0.006, 0.0, -0.12, 0.12, -0.08, 0.08)
        add(kb.xf(chain(T(xk - 0.010, 1.36, 2.64), Rz(D(-8)))), "kneeboard", "int", cls="board")
        add(quad_uv(np.array((-0.0003, -0.0025, 0.0)), np.array((0, 0, 1.0)), np.array((0, 1.0, 0)), KNEECARD[0], KNEECARD[1], REGION["kneecard"])
            .xf(chain(T(xk - 0.0165, 1.355, 2.64), Rz(D(-8)))), "kneeboard_card", "panel")
        add(bx(-0.012, 0.0, 0.085, 0.112, -0.03, 0.03).xf(chain(T(xk - 0.012, 1.36, 2.64), Rz(D(-8)))), "kneeboard", "int", cls="clamp")
        add(bx(-0.004, 0.003, -0.13, -0.02, -0.09, 0.09).xf(chain(T(xk - 0.020, 1.36, 2.64), Rz(D(-8)))), "kneepocket", "int", cls="canvas")
        # data-card holder low on the wall, under the loom and its test cables
        xd = _wall_x(1.78, 1.59, -1)                 # between frames 1.64 and 1.92, clear of both flanges
        add(bx(xd + 0.002, xd + 0.008, 1.51, 1.67, 1.72, 1.84), "datacard", "int", cls="clamp")
        add(quad_uv(np.array((xd + 0.0083, 1.59, 1.78)), np.array((0, 0, -1.0)), np.array((0, 1.0, 0)), DATACARD[0], DATACARD[1], REGION["datacard"]),
            "datacard_card", "panel")

# glareshield shrouds: lip (crew edge) centre line y0 + dy*(x/hw)^2, z0 + dz*(x/hw)^2; the bake reads these for the stitching
GLARE = {"p": dict(hw=0.37, y0=PANEL_P["c"][1] + 0.19, z0=PANEL_P["c"][2] - 0.03, dy=-0.03, dz=0.05, depth=0.25, rise=0.03, r=0.017),
         "g": dict(hw=0.29, y0=PANEL_G["c"][1] + 0.112, z0=PANEL_G["c"][2] - 0.040, dy=-0.025, dz=0.04, depth=0.18, rise=0.025, r=0.016)}

def glareshield(q, add, k):
    """Shaped shroud over the panel: crowned top falling away toward the windscreen and toward the sides, swept-back
    crew edge in plan, padded and stitched vinyl roll along that edge."""
    g = GLARE[k]; hw, r = g["hw"], g["r"]
    xs = np.linspace(-hw, hw, Lq(q, 15, 7))
    rings = []
    for x in xs:
        t = (x / hw) ** 2
        ye, ze = g["y0"] + g["dy"] * t, g["z0"] + g["dz"] * t
        crown = g["rise"] * (1 - 0.7 * t)
        dep = g["depth"] * (1 - 0.25 * t)
        sec = [(ze + 0.3 * r, ye - 0.8 * r), (ze + 0.5 * r, ye + 0.9 * r), (ze + 0.30 * dep, ye + crown + 0.4 * r),
               (ze + 0.65 * dep, ye + 0.75 * crown), (ze + dep, ye - 0.01), (ze + dep - 0.01, ye - 0.03), (ze + 0.5 * dep, ye - 0.02 - 0.2 * crown)]
        rings.append(np.array([(x, yy, zz) for zz, yy in sec]))
    add(loft(rings, smooth=False), "glare_" + k, "int", cls="glare")
    lip = np.array([(x, g["y0"] + g["dy"] * (x / hw) ** 2, g["z0"] + g["dz"] * (x / hw) ** 2) for x in np.linspace(-hw, hw, Lq(q, 21, 9))])
    add(sweep(lip, [(0, 0.25, -1)] * len(lip), rrect(2 * r + 0.004, 2 * r - 0.002, 0.008, 1)), "glare_" + k + "_lip", "int", cls="vinyl")

def panel_frame(c, tilt, flip=False):
    """Panel frame: right (pilot's right = -X), up (tilted back), normal toward the crew (-Z, up)."""
    r = np.array((-1.0, 0, 0)); u = np.array((0, math.cos(tilt), math.sin(tilt))); n = np.cross(r, u)
    return r, u, n

def to_world(c, r, u, n, pu, pv, pn=0.0): return c + r * pu + u * pv + n * pn

def quad_uv(c, r, u, w, h, cell, nu=1, nv=1):
    """Flat quad facing n = r x u, centred at c, UVs into the panel atlas cell (x0, y0, x1, y1) px."""
    n = np.cross(r, u); P, UV = [], []
    for j in range(nv + 1):
        for i in range(nu + 1):
            a, b = i / nu - 0.5, j / nv - 0.5
            P.append(c + r * a * w + u * b * h)
            UV.append(((cell[0] + (a + 0.5) * (cell[2] - cell[0])) / PATLAS, (cell[1] + (0.5 - b) * (cell[3] - cell[1])) / PATLAS))
    I = []
    for j in range(nv):
        for i in range(nu):
            k = j * (nu + 1) + i; I += [(k, k + 1, k + nu + 2), (k, k + nu + 2, k + nu + 1)]
    return fix_winding(Mesh(P, np.tile(n, (len(P), 1)), UV, I, "M"))

def disc_uv(c, r, u, rad, cell, seg):
    n = np.cross(r, u); P = [c]; UV = [((cell[0] + cell[2]) / 2 / PATLAS, (cell[1] + cell[3]) / 2 / PATLAS)]
    for k in range(seg):
        a = 2 * math.pi * k / seg; x, y = math.cos(a), math.sin(a)
        P.append(c + (r * x + u * y) * rad)
        UV.append(((cell[0] + (0.5 + 0.5 * x) * (cell[2] - cell[0])) / PATLAS, (cell[1] + (0.5 - 0.5 * y) * (cell[3] - cell[1])) / PATLAS))
    I = [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)]
    return fix_winding(Mesh(P, np.tile(n, (len(P), 1)), UV, I, "M"))

WHITE_UV = ((PATLAS - 6) / PATLAS, (PATLAS - 6) / PATLAS)
def needle_mesh(c, r, u, length, width, ang, tail=0.25):
    """Flat needle in the panel plane, pointing at angle ang (0 = up, clockwise positive)."""
    n = np.cross(r, u)
    d = u * math.cos(ang) + r * math.sin(ang); s = np.cross(n, d)
    pts = [c + d * length, c + s * width * 0.5 + d * length * 0.15, c + s * width * 0.6, c - d * length * tail + s * width * 0.5,
           c - d * length * tail - s * width * 0.5, c - s * width * 0.6, c - s * width * 0.5 + d * length * 0.15]
    P = np.array(pts) + n * 0.0
    I = [(0, 1, 6), (1, 2, 6), (2, 5, 6), (2, 3, 5), (3, 4, 5)]
    m = fix_winding(Mesh(P, np.tile(n, (len(P), 1)), np.tile(WHITE_UV, (len(P), 1)), I, "M"))
    hub = disc_uv(c + n * 0.0005, r, u, width * 0.9, (PATLAS - 10, PATLAS - 10, PATLAS - 2, PATLAS - 2), 10)
    return merge([m, hub])

# instrument definitions: name -> (cell index, diameter m); cells are 256 px in the panel atlas (row-major, 8 per row)
GAUGES_P = [  # (name, pu, pv, dia)
    ("airspeed", -0.215, 0.105, 0.082), ("attitude", -0.105, 0.105, 0.082), ("altimeter", 0.005, 0.105, 0.082), ("tach", 0.115, 0.105, 0.082),
    ("vsi", -0.215, -0.002, 0.082), ("turn", -0.105, -0.002, 0.082), ("n1", 0.005, -0.002, 0.082), ("torque", 0.115, -0.002, 0.082),
    ("egt", -0.245, -0.088, 0.057), ("fuel", -0.174, -0.088, 0.057), ("engoil", -0.103, -0.088, 0.057), ("xmsnoil", -0.032, -0.088, 0.057),
    ("clock", 0.039, -0.088, 0.057), ("ammeter", 0.110, -0.088, 0.057)]
NOCAT = (0.075, -0.147, 0.029)      # "no cats" prohibition placard on the pilot panel: (pu, pv, radius)
GAUGES_G = [("airspeed_g", -0.16, 0.0, 0.07), ("altimeter_g", -0.07, 0.0, 0.07), ("tach_g", 0.02, 0.0, 0.07)]
CELL = {nm: i for i, nm in enumerate(["airspeed", "attitude", "altimeter", "tach", "vsi", "turn", "n1", "torque", "egt", "fuel", "engoil",
                                       "xmsnoil", "clock", "ammeter", "airspeed_g", "altimeter_g", "tach_g", "compass"])}
EXTRA_CELLS = {"t_strain": (1280, 512, 1408, 640), "t_vib": (1408, 512, 1536, 640), "t_amps": (1536, 512, 1664, 640),
               "t_flap": (1664, 512, 1792, 640), "stopwatch": (1792, 512, 1920, 640)}
def cell_px(nm):
    if nm in EXTRA_CELLS: return EXTRA_CELLS[nm]
    i = CELL[nm]; return (i % 8 * 256, i // 8 * 256, i % 8 * 256 + 256, i // 8 * 256 + 256)
# rectangular art regions in the panel atlas (px)
REGION = {"panel_p": (0, 1024, 1024, 1600), "panel_g": (1024, 1024, 1536, 1280), "caution": (512, 512, 864, 1024),
          "console_pl": (0, 1600, 1024, 1760), "console_pr": (0, 1760, 1024, 1920), "console_gl": (1024, 1280, 1536, 1408),
          "console_gr": (1024, 1408, 1536, 1536), "breakers": (1024, 1600, 1536, 1768), "placards": (1536, 1152, 2048, 1536),
          "sightpanel": (1536, 1536, 2048, 1664), "dataplate": (1536, 1664, 2048, 1920),
          "nocat": (1024, 512, 1280, 768), "testpanel": (1280, 640, 1792, 768), "testbox": (1280, 768, 1536, 973),
          "clipcard": (1024, 768, 1210, 1024), "kneecard": (1536, 768, 1760, 1096), "datacard": (864, 512, 1024, 736),
          "recplate": (864, 736, 1024, 816), **{"flag%d" % k: (k * 64, 1920, k * 64 + 64, 1984) for k in range(5)}}
# printed cards and plates that carry text (m): the art is laid out against these sizes with >= 4 mm margins
CLIPCARD = (0.142, 0.195); CLIPCARD_BANDS = (0.10, 0.105)    # blank bands under the clip/top bungee and the lower bungee
KNEECARD = (0.14, 0.205, 0.015, 0.120)                        # w, h, printed window from the top (clamp edge .. pocket lip)
DATACARD = (0.10, 0.14); RECPLATE = (0.10, 0.05); FLAG = (0.028, 0.028)
PLACARD_REAR = (0.15, 0.1125)
FLAG_TEXT = [["T7"], ["SG-2"], ["ACC", "4"], ["TC 3"], ["V-12"]]
# needle zero angles / sample deflections (radians, 0 = 12 o'clock, clockwise) at rest
NEEDLES = {"airspeed": [("Needle_Airspeed", -2.36)], "altimeter": [("Needle_Altimeter", 0.0)], "tach": [("Needle_EngineTach", -2.36), ("Needle_RotorTach", -2.30)],
           "torque": [("Needle_Torque", -2.36)], "fuel": [("Needle_Fuel", 1.2)]}
STATIC_NEEDLES = {"vsi": [-1.57], "turn": [0.0], "n1": [-2.36], "egt": [-2.36], "engoil": [-1.9, 1.9], "xmsnoil": [-1.9, 1.9],
                  "clock": [0.5, 2.6], "ammeter": [-1.4], "airspeed_g": [-2.36], "altimeter_g": [0.0], "tach_g": [-2.36]}
PIVOTS = {}

def instrument_panel(q, add, P, gauges, region, part, cockpit_lod):
    c, tilt, w, h = P["c"], P["tilt"], P["w"], P["h"]
    r, u, n = panel_frame(c, tilt)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = r, u, n; M[:3, 3] = c
    # panel plate (shock-mounted sub panel) and its face art
    add(rbox(w, h, 0.012, 0.004 if q == 0 else 0, 1 if q == 0 else 0, "M", center=True).xf(chain(M, T(0, 0, -0.006))), part + "_plate", "int", cls="int")
    add(quad_uv(c + n * 0.0006, r, u, w - 0.004, h - 0.004, REGION[region]), part + "_face", "panel")
    if region == "panel_p":
        pc = to_world(c, r, u, n, NOCAT[0], NOCAT[1])
        add(disc_uv(pc + n * 0.0018, r, u, NOCAT[2], REGION["nocat"], Lq(q, 40, 24, 12)), "nocat_sign", "panel")
        if q <= 1: add(cyl(pc + n * 0.0004, pc + n * 0.0018, NOCAT[2], Lq(q, 40, 24), caps=False), "panel_nocat_rim", "int", cls="metal")
    for (nm, pu, pv, dia) in gauges:
        gc = to_world(c, r, u, n, pu, pv)
        seg = Lq(q, 24, 16, 8)
        add(disc_uv(gc + n * 0.0008, r, u, dia / 2, cell_px(nm), seg), "dial_" + nm, "panel")
        if q == 0:
            # bezel ring (black), proud of the face
            bez = lathe([(dia / 2 + 0.006, 0.0), (dia / 2 + 0.007, 0.006), (dia / 2 + 0.002, 0.010), (dia / 2 - 0.001, 0.010)],
                        12, "M", sharp=50)
            bm = M.copy(); bm[:3, 3] = gc
            add(bez.xf(chain(bm, Rx(D(-90)))).xf(np.eye(4)), "bezel_" + part, "int", cls="bezel")
            add(disc_uv(gc + n * 0.0085, r, u, dia / 2 + 0.001, cell_px(nm), Lq(q, 20, 12)), "gauge_glass", "gglass")
            if q == 0:
                add(cyl(gc + n * 0.002 + (r * 0.5 + u * -0.5) * dia * 0.80, gc + n * 0.012 + (r * 0.5 + u * -0.5) * dia * 0.80, 0.006, 8),
                    "bezel_" + part, "int", cls="knob") if nm in ("altimeter", "clock", "attitude", "altimeter_g") else None
        for (node, ang) in NEEDLES.get(nm, []):
            if q <= 1:
                nmsh = needle_mesh(gc + n * 0.004, r, u, dia * 0.40, dia * 0.06 if "Rotor" not in node else dia * 0.045, ang)
                add(nmsh, "needle", "panel", node=node); PIVOTS[node] = tuple(float(v) for v in (gc + n * 0.004))
        if q == 0:
            for ang in STATIC_NEEDLES.get(nm, []):
                add(needle_mesh(gc + n * 0.0035, r, u, dia * (0.38 if len(STATIC_NEEDLES[nm]) == 1 else 0.33), dia * 0.05, ang), "needle_s", "panel")
    return r, u, n, M

def seat(q, add, H, part, harness=True):
    """Armoured crew seat: shell with side plates, cushions, headrest, 5-point harness lying on the seat."""
    x0, y_c, zh = H
    zb, zf = zh - 0.15, zh + 0.33
    nb = Lq(q, 1, 0, 0); rr = Lq(q, 0.003, 0, 0)          # slab armour: hard edges with small chamfers
    fy = floor_y(zh)
    ms = []
    ms.append(bx(-0.215, 0.215, y_c - 0.19, y_c - 0.13, zb - 0.02, zf, rr, nb))                 # pan
    back = bx(-0.215, 0.215, -0.02, 0.70, -0.035, 0.0, rr, nb)
    BM = chain(T(0, y_c - 0.16, zb - 0.02), Rx(D(-13)))
    ms.append(back.xf(BM))
    for s in (1, -1):    # side armour plates
        prof = [(zf, y_c - 0.19), (zf - 0.02, y_c - 0.04), (zb + 0.08, y_c - 0.02), (zb - 0.02, y_c + 0.30), (zb - 0.13, y_c + 0.36),
                (zb - 0.16, y_c - 0.16), (zb - 0.04, y_c - 0.19)]
        ms.append(ex_x(prof, s * 0.215 - 0.016, s * 0.215 + 0.016, Lq(q, 0.003, 0, 0), 1))
    ms.append(bx(-0.17, 0.17, fy, y_c - 0.19, zb + 0.02, zb + 0.06))                                 # seat bucket support
    ms.append(bx(-0.17, 0.17, fy, y_c - 0.19, zf - 0.08, zf - 0.04))
    if q <= 1:
        for s in (1, -1):
            ms.append(bx(s * 0.15 - 0.022, s * 0.15 + 0.022, fy, fy + 0.035, zb - 0.1, zf))   # floor rails
            for zz in (zb + 0.04, zf - 0.06):                                              # heavy L brackets rail -> side plate
                ms.append(bx(s * 0.150, s * 0.199, fy + 0.035, fy + 0.050, zz - 0.035, zz + 0.035))
                ms.append(bx(s * 0.184, s * 0.199, fy + 0.035, min(fy + 0.16, y_c - 0.19), zz - 0.035, zz + 0.035))
    add(merge(ms), part + "_shell", "int", cls="seat")
    # cushions
    cush = rbox(0.40, 0.075, zf - zb - 0.03, Lq(q, 0.03, 0.025, 0), Lq(q, 2, 1, 0), "M", div=(Lq(q, 1, 1, 0), 0, Lq(q, 1, 1, 0)),
                bulge=Lq(q, 0.008, 0.006, 0))
    add(cush.xf(T(0, y_c - 0.135, (zb + zf) / 2 - 0.005)), part + "_cushion", "int", cls="cushion")
    bc = rbox(0.38, 0.52, 0.075, Lq(q, 0.03, 0.025, 0), Lq(q, 2, 1, 0), "M", div=(Lq(q, 1, 1, 0), Lq(q, 2, 1, 0), 0), bulge=Lq(q, 0.008, 0.006, 0),
              bulge_axis=2, center=True)
    add(bc.xf(chain(BM, T(0, 0.34, 0.035))), part + "_cushion", "int", cls="cushion")
    if q <= 1:   # back armour plate proud of the shell, bolted
        ap = [bx(-0.205, 0.205, 0.04, 0.63, -0.075, -0.035, Lq(q, 0.002, 0), 1 if q == 0 else 0).xf(BM)]
        if q == 0:   # hex bolts with washers, one replaced with a mismatched round head
            for i_, (bx_, by_) in enumerate(((-0.175, 0.08), (0.172, 0.085), (-0.176, 0.59), (0.175, 0.59), (0.004, 0.595))):
                prof = ([(0.0, 0.0), (0.016, 0.0), (0.016, 0.003), (0.012, 0.003), (0.012, 0.011), (0.0, 0.011)] if i_ != 1 else
                        [(0.0, 0.0), (0.014, 0.0), (0.012, 0.006), (0.0, 0.008)])
                ap.append(lat(prof, 6 if i_ != 1 else 8, "-z", (0, 0, 0), sharp=30).xf(chain(BM, T(bx_, by_, -0.075), Rz(D(17 * i_)))))
        add(merge(ap), part + "_armour", "int", cls="seat")
    hr = rbox(0.24, 0.13, 0.07, Lq(q, 0.025, 0.02, 0), Lq(q, 2, 1, 0), "M", center=True)
    add(hr.xf(chain(BM, T(0, 0.64, 0.035))), part + "_head", "int", cls="cushion")
    if harness and q <= 1:
        # shoulder straps down the back cushion, lap belts across the cushion, buckle
        st = []
        for s in (1, -1):
            pts = [chain(BM, T(s * 0.07, 0.69, 0.03))[:3, 3], chain(BM, T(s * 0.075, 0.40, 0.078))[:3, 3], chain(BM, T(s * 0.07, 0.12, 0.082))[:3, 3],
                   np.array((s * 0.065, y_c - 0.085, zb + 0.10)), np.array((s * 0.03, y_c - 0.088, zb + 0.20))]
            path = chaikin(pts, 1)
            outs = np.gradient(path, axis=0); outs = np.cross(outs, (1.0, 0, 0)); outs *= -np.sign(outs[:, 1:2] + 1e-9) * 0 + 1
            outs = np.c_[np.zeros(len(path)), -np.gradient(path, axis=0)[:, 2], np.gradient(path, axis=0)[:, 1]]
            st.append(sweep(path, outs, [(-0.002, -0.022), (0.002, -0.022), (0.002, 0.022), (-0.002, 0.022)]))
            lap = chaikin([(s * 0.20, y_c - 0.10, zb + 0.06), (s * 0.19, y_c - 0.087, zb + 0.14), (s * 0.06, y_c - 0.087, zb + 0.20)], 1)
            st.append(sweep(lap, [(0, 1, 0)] * len(lap), [(-0.002, -0.024), (0.002, -0.024), (0.002, 0.024), (-0.002, 0.024)]))
        crotch = chaikin([(0.0, y_c - 0.16, zf - 0.12), (0.0, y_c - 0.088, zf - 0.16), (0.0, y_c - 0.087, zb + 0.22)], 1)
        st.append(sweep(crotch, [(0, 1, 0)] * len(crotch), [(-0.002, -0.022), (0.002, -0.022), (0.002, 0.022), (-0.002, 0.022)]))
        add(merge(st), part + "_harness", "int", cls="harness")
        add(bx(-0.045, 0.045, y_c - 0.09, y_c - 0.076, zb + 0.17, zb + 0.24, 0.004, 1), part + "_buckle", "int", cls="buckle")
    return BM

def stick_grip(q, h=0.13, r0=0.017):
    """Cyclic grip: tapered lathe with a rounded top, trigger and buttons are added by the caller."""
    prof = [(0.0, 0.0), (r0, 0.0), (r0 + 0.003, 0.03), (r0 + 0.004, 0.08), (r0 + 0.006, 0.11), (r0 + 0.004, h - 0.01), (0.012, h), (0.0, h + 0.003)]
    return lathe(prof, Lq(q, 16, 8, 6), "M", sharp=60)

def cyclic(q, add, base, node, side_arm=False):
    seg = Lq(q, 12, 8, 6)
    ms_s, ms_g = [], []
    if side_arm:
        ms_s.append(lat([(0.0, 0.0), (0.05, 0.0), (0.05, 0.02), (0.03, 0.04), (0.0, 0.04)], seg, "y", base))   # boot
        top = base + (0.0, 0.10, 0.02)
        ms_s.append(cyl(base, top, 0.012, seg))
        g = stick_grip(q, 0.11, 0.016).xf(chain(T(*top), Rx(D(12))))
        ms_g.append(g)
    else:
        ms_s.append(lat([(0.0, 0.0), (0.07, 0.0), (0.06, 0.03), (0.035, 0.07), (0.02, 0.09), (0.0, 0.09)], seg, "y", base))  # boot
        knee = base + (0.0, 0.30, -0.06); top = base + (0.0, 0.52, -0.07)
        ms_s.append(tube(chaikin([base, base + (0, 0.15, -0.01), knee, top], 1), 0.012, seg, "M"))
        ms_g.append(stick_grip(q).xf(chain(T(*top), Rx(D(-8)))))
    if q <= 1:  # trigger and trim/radio buttons
        g0 = ms_g[0].P.mean(0)
        ms_g.append(bx(-0.006, 0.006, -0.02, 0.012, 0.0, 0.016, Lq(q, 0.003, 0), Lq(q, 1, 0)).xf(T(g0[0], g0[1] + 0.01, g0[2] + 0.017)))
        top = ms_g[0].P[np.argmax(ms_g[0].P[:, 1])]
        ms_g.append(cyl(top + (0.0, -0.008, -0.004), top + (0.0, 0.004, -0.004), 0.005, 6))
        ms_g.append(cyl(top + (0.009, -0.02, 0.0), top + (0.016, -0.02, 0.0), 0.004, 6))
    if q == 0 and not side_arm:
        # flight-test event-marker button taped to the grip, its white lead spiralled down the stick into the boot
        g0 = ms_g[0].P.mean(0)
        add(bx(0.016, 0.030, -0.011, 0.011, -0.010, 0.010, 0.002, 1).xf(T(g0[0], g0[1] + 0.02, g0[2])), "cyclic_evt", "int", node=node, cls="knob")
        add(cyl((g0[0] + 0.030, g0[1] + 0.02, g0[2]), (g0[0] + 0.036, g0[1] + 0.02, g0[2]), 0.006, 8), "cyclic_evt", "int", node=node, cls="redcap")
        add(lat([(0.0225, -0.012), (0.0240, -0.012), (0.0240, 0.012), (0.0225, 0.012)], 10, "y", (g0[0], g0[1] + 0.02, g0[2])),
            "cyclic_evttape", "int", node=node, cls="tape_k")
        S_ = chaikin([base + (0, 0.09, 0), base + (0, 0.15, -0.01), knee, top], 2)
        L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S_, axis=0), axis=1))]
        ss = np.linspace(0, L_[-1], 44); C_ = np.c_[[np.interp(ss, L_, S_[:, i]) for i in range(3)]].T
        tg = np.gradient(C_, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        e1 = np.cross(tg, (1.0, 0, 0)); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(tg, e1)
        th = ss / L_[-1] * 2 * math.pi * 5.5
        H_ = C_ + 0.0145 * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        H_ = np.vstack([H_[::-1], (g0[0] + 0.026, g0[1] - 0.01, g0[2] + 0.004)])
        add(tube(H_, 0.0016, 4, "M"), "cyclic_evtwire", "int", node=node, cls="wire_w")
    add(merge(ms_s), "cyclic_stick", "int", node=node, cls="stick")
    add(merge(ms_g), "cyclic_grip", "int", node=node, cls="grip")
    PIVOTS[node] = tuple(float(v) for v in base)

def collective(q, add, pivot, length, node, side, twist=True):
    seg = Lq(q, 12, 8, 6)
    d = np.array((0.0, math.sin(D(10)), math.cos(D(10))))
    end = pivot + d * length
    ms = [lat([(0.0, -0.035), (0.04, -0.035), (0.04, 0.035), (0.0, 0.035)], seg, "x", pivot)]   # pivot housing
    ms.append(cyl(pivot, end, 0.014, seg))
    add(merge(ms), "coll_lever", "int", node=node, cls="stick")
    g = [cyl(end, end + d * 0.13, 0.019, seg)]
    if twist and q <= 1:
        # twist-grip throttle with ribbed rubber, and the switch box on the end
        g.append(lat([(0.0, 0.0), (0.022, 0.0)] + ([(0.022 + 0.0015 * (k % 2), 0.012 * k) for k in range(1, 11)] if q == 0 else [(0.023, 0.12)]) + [(0.0, 0.12)], seg, "z").xf(
            np.eye(4)).xf(np.eye(4)))
        g[-1] = orient(g[-1], d, (0, 1, 0), end + d * 0.005)
        box = bx(-0.03, 0.03, -0.025, 0.035, 0.0, 0.07, Lq(q, 0.006, 0), Lq(q, 1, 0))
        g.append(orient(box, d, (0, 1, 0), end + d * 0.13))
        for k in range(3):
            g.append(orient(cyl((-0.012 + 0.012 * k, 0.035, 0.035), (-0.012 + 0.012 * k, 0.045, 0.035), 0.004, 6), d, (0, 1, 0), end + d * 0.13))
    add(merge(g), "coll_grip", "int", node=node, cls="grip")
    PIVOTS[node] = tuple(float(v) for v in pivot)

def pedals(q, add, zc, yf, node, part):
    ms = []
    for s in (1, -1):
        x = s * 0.15
        tr_ = bx(x - 0.042, x + 0.042, yf + 0.07, yf + 0.235, zc + 0.010, zc + 0.016, Lq(q, 0.003, 0, 0), Lq(q, 1, 0, 0)).xf(
            chain(T(x, yf + 0.06, zc), Rx(D(-22)), T(-x, -(yf + 0.06), -zc)))
        add(tr_, part + "_tread", "int", node=node, cls="rubber")
        ms.append(bx(x - 0.045, x + 0.045, yf + 0.06, yf + 0.25, zc - 0.01, zc + 0.01, Lq(q, 0.004, 0, 0), Lq(q, 1, 0, 0)).xf(
            chain(T(x, yf + 0.06, zc), Rx(D(-22)), T(-x, -(yf + 0.06), -zc))))
        ms.append(cyl((x, yf + 0.06, zc + 0.03), (x, yf + 0.02, zc + 0.18), 0.012, Lq(q, 8, 6, 4)))
        if q <= 1:
            ms.append(bx(x - 0.05, x + 0.05, yf + 0.22, yf + 0.27, zc - 0.03, zc + 0.03, Lq(q, 0.006, 0), Lq(q, 1, 0)).xf(
                chain(T(x, yf + 0.06, zc), Rx(D(-22)), T(-x, -(yf + 0.06), -zc))))     # toe brakes / heel stops
    ms.append(cyl((-0.22, yf + 0.03, zc + 0.18), (0.22, yf + 0.03, zc + 0.18), 0.015, Lq(q, 10, 6, 4)))   # rudder bar shaft
    add(merge(ms), part, "int", node=node, cls="paint")
    PIVOTS[node] = (0.0, yf + 0.03, zc + 0.18)

_SWPOS = {}
def switches(q, add, c, r, u, n, layout, part):
    """Toggle switches / knobs / breakers on a panel plane: layout = [(kind, pu, pv)]."""
    for kind, pu, pv in layout:
        p_ = to_world(c, r, u, n, pu, pv); _SWPOS[tuple(np.round(p_, 4))] = p_
    if q > 0: return
    ms_b, ms_s, ms_k, ms_r = [], [], [], []
    for kind, pu, pv in layout:
        p = to_world(c, r, u, n, pu, pv)
        M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = r, u, n; M[:3, 3] = p
        if kind == "tog":
            ms_b.append(lathe([(0.0, 0.0), (0.006, 0.0), (0.006, 0.004), (0.004, 0.006), (0.0, 0.006)], 8, "M").xf(chain(M, Rx(D(90)))))
            bat = lathe([(0.0, 0.0), (0.0022, 0.0), (0.0018, 0.016), (0.0026, 0.019), (0.0, 0.02)], 6, "M").xf(chain(M, Rx(D(90)), Rx(D(-25))))
            ms_s.append(bat)
        elif kind == "guard":   # red guarded switch
            ms_r.append(bx(-0.008, 0.008, -0.012, 0.012, 0.0, 0.016, 0.002, 1).xf(M))
            ms_s.append(lathe([(0.0, 0.0), (0.0022, 0.0), (0.0018, 0.012), (0.0, 0.013)], 6, "M").xf(chain(M, Rx(D(90)))))
        elif kind == "knob":
            ms_k.append(lathe([(0.0, 0.0), (0.011, 0.0), (0.011, 0.012), (0.009, 0.016), (0.0, 0.016)], 12, "M").xf(chain(M, Rx(D(90)))))
            ms_k.append(bx(-0.0015, 0.0015, 0.0, 0.011, 0.016, 0.0175).xf(M))
        elif kind == "knob_s":
            ms_k.append(lathe([(0.0, 0.0), (0.007, 0.0), (0.007, 0.010), (0.0, 0.012)], 10, "M").xf(chain(M, Rx(D(90)))))
        elif kind == "cb":   # circuit breaker: hex collar + white-banded button
            ms_b.append(lathe([(0.0065, 0.0), (0.0065, 0.004), (0.0, 0.004)], 6, "M").xf(chain(M, Rx(D(90)))))
            ms_k.append(lathe([(0.0042, 0.004), (0.0042, 0.011), (0.0, 0.013)], 6, "M").xf(chain(M, Rx(D(90)))))
        elif kind == "lamp":  # press-to-test indicator lamp
            ms_b.append(lathe([(0.0, 0.0), (0.008, 0.0), (0.008, 0.008), (0.0, 0.008)], 10, "M").xf(chain(M, Rx(D(90)))))
            ms_r.append(lathe([(0.0, 0.0), (0.0062, 0.0), (0.0062, 0.004), (0.0, 0.006)], 10, "M").xf(chain(M, Rx(D(90)), T(0, 0.008, 0))))
    for lst, cls_ in ((ms_b, "metal"), (ms_s, "switch"), (ms_k, "knob"), (ms_r, "redcap")):
        if lst: add(merge(lst), part + "_" + cls_, "int", cls=cls_)

def console(q, side, x_in, yt, z0, z1, nz=6):
    """Side console that fills the space between an inboard face (x_in) and the curved cockpit wall, floor to yt."""
    rings = []
    nwp = Lq(q, 8, 4, 3)
    for z in np.linspace(z0, z1, nz):
        iu = inner_u(z, 40, 4); fy = floor_y(z)
        wall = iu[:40] if side > 0 else iu[-40:][::-1]                 # sill -> floor
        wall = wall[(wall[:, 1] <= yt) & (wall[:, 1] >= fy - 1e-6)]
        top = np.array((np.interp(yt, wall[::-1, 1], wall[::-1, 0]), yt))
        bot = np.array((wall[-1, 0], fy))
        w = _resample(np.vstack([top, wall, bot]), nwp)
        poly = np.vstack([[(x_in, fy), (x_in, yt)], w])
        rings.append(np.c_[poly, np.full(len(poly), z)])
    m = loft(rings)
    return m

def _cable(path, r=0.0025, seg=4):
    return tube(np.asarray(path, float), r, seg, "M")

def _droop(pts, sag):
    """Densify a tie-point polyline and let each span hang by sag * span length."""
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a))
        for t in np.linspace(0, 1, 4)[:-1]: out.append(a + (b - a) * t - np.array((0, sag * L * math.sin(math.pi * t), 0)))
    out.append(np.asarray(pts[-1], float)); return np.array(out)

def test_kit(q, add):
    """Flight-test instrumentation, bolted on later and wired by hand: gauge cluster on the glareshield, cine camera
    aimed at it, oscillograph recorder strapped beside the pilot seat, toggle box on the left console, clipboard and
    stopwatch on the left wall."""
    P_ = PANEL_P; r, u, n = panel_frame(P_["c"], P_["tilt"])
    g = GLARE["p"]; xc = 0.25; t_ = (xc / g["hw"]) ** 2
    ye, ze = g["y0"] + g["dy"] * t_, g["z0"] + g["dz"] * t_; dep = g["depth"] * (1 - 0.25 * t_)
    topy = ye + g["rise"] * (1 - 0.7 * t_) + 0.4 * g["r"]; topz = ze + 0.30 * dep
    C = np.array((xc, topy + 0.016 + 0.03, topz + 0.01))
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = r, u, n; M[:3, 3] = C
    add(bx(-0.10, 0.10, -0.03, 0.03, -0.065, 0.0, 0.0015, 1 if q == 0 else 0).xf(M), "tk_box", "int", cls="alu")
    add(bx(xc - 0.06, xc + 0.06, topy - 0.006, topy + 0.001, topz + 0.005, topz + 0.035), "tk_bracket", "int", cls="alu")      # angle foot
    add(bx(xc - 0.06, xc + 0.06, topy, topy + 0.020, topz + 0.031, topz + 0.035), "tk_bracket", "int", cls="alu")             # angle web
    add(quad_uv(C + n * 0.0006, r, u, 0.196, 0.056, REGION["testpanel"]), "tk_face", "panel")
    for i_, nm in enumerate(("t_strain", "t_vib", "t_amps", "t_flap")):
        gc = C + r * (-0.0705 + 0.047 * i_) + u * 0.005
        add(disc_uv(gc + n * 0.0012, r, u, 0.017, cell_px(nm), Lq(q, 20, 12)), "tk_dial", "panel")
        if q == 0:
            bm = M.copy(); bm[:3, 3] = gc
            add(lathe([(0.016, 0.0), (0.0205, 0.0), (0.0205, 0.005), (0.017, 0.007)], 12, "M", sharp=50).xf(chain(bm, Rx(D(-90)))),
                "tk_bezel", "int", cls="bezel")
            add(disc_uv(gc + n * 0.0062, r, u, 0.0175, cell_px(nm), 12), "gauge_glass", "gglass")
            add(needle_mesh(gc + n * 0.002, r, u, 0.013, 0.0022, (-1.2, 0.4, -0.5, 0.1)[i_]), "needle_s", "panel")
    if q == 0:
        # wiring tail out of the back of the box, down behind the glareshield to the panel harness
        b0 = C - n * 0.065 + u * 0.01
        add(_cable([b0, b0 - n * 0.02 + u * 0.01, (xc + 0.02, topy - 0.02, topz + 0.13), (xc + 0.05, P_["c"][1] - 0.02, P_["c"][2] + 0.12),
                    (xc + 0.06, P_["c"][1] - 0.18, P_["c"][2] + 0.10)], 0.0045, 6), "wiring_t", "int", cls="wire_k")
        add(_cable([b0 + r * 0.03, b0 + r * 0.03 - n * 0.03 + u * 0.02, (xc - 0.02, topy - 0.01, topz + 0.15), (xc - 0.04, P_["c"][1] - 0.1, P_["c"][2] + 0.13)],
                   0.0025, 4), "wiring_t", "int", cls="wire_y")
    if q == 0:
        # 16 mm cine camera on a post off the right sill, aimed at the test cluster and the main panel
        cc = np.array((-0.33, 2.03, 1.56)); aim = np.array((0.10, 1.90, 2.06)) - cc; aim /= np.linalg.norm(aim)
        upv = np.array((0, 1.0, 0)) - aim * aim[1]; upv /= np.linalg.norm(upv)
        cam = [bx(-0.034, 0.034, -0.045, 0.045, -0.07, 0.065, 0.002, 1 if q == 0 else 0),
               cyl((0, 0.0, 0.065), (0, 0.0, 0.105), 0.017, Lq(q, 12, 8)),
               cyl((-0.026, 0.078, 0.028), (0.026, 0.078, 0.028), 0.036, Lq(q, 14, 8)), cyl((-0.026, 0.078, -0.035), (0.026, 0.078, -0.035), 0.036, Lq(q, 14, 8))]
        add(orient(merge(cam), aim, upv, cc), "tk_cam", "int", cls="camera")
        add(orient(disc_uv(np.zeros(3), np.array((1.0, 0, 0)), np.array((0, 1.0, 0)), 0.013, (2016, 2016, 2032, 2032), 10), aim, upv, cc + aim * 0.1055),
            "tk_camlens", "panel")
        sp_ = np.array((-0.405, 1.92, 1.56)); cb_ = cc - upv * 0.045
        add(orient(bx(-0.012, 0.012, -0.009, 0.009, 0.0, float(np.linalg.norm(cb_ - sp_))), cb_ - sp_, (1, 0, 0), sp_), "tk_cammount", "int", cls="alu")
        add(bx(-0.43, -0.385, 1.895, 1.935, 1.53, 1.59, 0.002, 1 if q == 0 else 0), "tk_cammount", "int", cls="alu")                  # sill clamp
        if q == 0:
            add(_cable(_droop([cc - aim * 0.07 + upv * 0.01, (-0.38, 1.99, 1.50), (-0.40, 1.88, 1.45)], 0.06), 0.003, 4), "wiring_t", "int", cls="wire_k")
    # oscillograph / data recorder strapped down on the floor beside the pilot seat back, cable bundle up to the loom
    xw = _wall_x(0.96, 1.2, -1) + 0.008
    add(bx(xw, -0.256, 1.084, 1.305, 0.895, 1.02, 0.003, 1 if q == 0 else 0), "rec_box", "int", cls="rec")
    add(bx(xw - 0.004, -0.252, 1.305, 1.322, 0.891, 1.024, 0.002, 1 if q == 0 else 0), "rec_box", "int", cls="rec")                   # lid flange
    # riveted nameplate on the front face (faces the pilot's panel side, readable from the cockpit)
    add(quad_uv(np.array(((xw - 0.256) / 2, 1.215, 1.0203)), np.array((1.0, 0, 0)), np.array((0, 1.0, 0)), RECPLATE[0], RECPLATE[1], REGION["recplate"]),
        "rec_plate", "panel")
    if q == 0:
        for zz in (0.925, 0.99):    # tie-down straps over the lid, down to floor rings
            add(merge([bx(xw - 0.006, -0.250, 1.322, 1.326, zz - 0.012, zz + 0.012), bx(-0.254, -0.250, 1.084, 1.322, zz - 0.012, zz + 0.012)]),
                "rec_strap", "int", cls="harness")
            add(bx(-0.256, -0.248, 1.084, 1.10, zz - 0.016, zz + 0.016), "rec_strap", "int", cls="buckle")
        for i_, zz in enumerate((0.925, 0.96, 0.995)):   # cannon plugs with backshells on the lid
            px_ = -0.33 + 0.03 * (i_ - 1)
            add(cyl((px_, 1.322, zz), (px_, 1.350, zz), 0.014, 10), "rec_plug", "int", cls="cannon")
            add(cyl((px_, 1.350, zz), (px_, 1.375, zz), 0.012, 8, r1=0.008), "rec_plug", "int", cls="cannon")
            add(_cable([(px_, 1.372, zz), (px_ - 0.01, 1.40, zz + 0.01), (xw + 0.03, 1.46, 0.975), (xw + 0.02, 1.60, 0.98), (xw + 0.018, 1.75, 0.985),
                        (_wall_x(0.99, 1.83, -1) + 0.03, 1.83, 0.99)], (0.006, 0.0045, 0.005)[i_], 5),
                "wiring_rec", "int", cls=("wire_k", "wire_k", "wire_w")[i_])
    # hand-built toggle box screwed to the aft end of the left console, lead down to a floor grommet
    tb = np.array((0.325, 1.44 + 0.022, 1.345))
    add(bx(tb[0] - 0.05, tb[0] + 0.05, 1.44, tb[1] + 0.022, tb[2] - 0.04, tb[2] + 0.04, 0.0015, 1 if q == 0 else 0), "tk_tbox", "int", cls="alu")
    ttop = tb + (0, 0.0225, 0); rT, uT, nT = np.array((-1.0, 0, 0)), np.array((0, 0, 1.0)), np.array((0, 1.0, 0))
    add(quad_uv(ttop, rT, uT, 0.096, 0.077, REGION["testbox"]), "tk_tboxface", "panel")
    switches(q, add, ttop, rT, uT, nT, [("tog", -0.033, 0.010), ("tog", -0.011, 0.010), ("tog", 0.011, 0.010), ("guard", 0.033, 0.010),
                                        ("lamp", 0.033, -0.024)], "sw_tb")
    if q == 0:
        for (dx_, dz_, rr_, k_) in ((-0.044, -0.034, 0.0042, 6), (0.044, -0.034, 0.0035, 8), (-0.044, 0.034, 0.0035, 8), (0.043, 0.033, 0.0048, 6)):
            add(lat([(0.0, 0.0), (rr_, 0.0), (rr_ * 0.8, 0.0018), (0.0, 0.0022)], k_, "y", tb + (dx_, 0.0225, dz_)), "tk_screw", "int", cls="metal")
        add(_cable([tb + (-0.05, 0.0, 0.02), tb + (-0.065, -0.01, 0.025), (0.262, 1.40, 1.37), (0.262, 1.20, 1.38), (0.258, 1.084, 1.39)], 0.003, 4),
            "wiring_t", "int", cls="wire_y")
        add(lat([(0.004, 0.0), (0.011, 0.0), (0.011, 0.004), (0.004, 0.004)], 10, "y", (0.258, 1.081, 1.39)), "wiring_grom", "int", cls="rubber")
        # clipboard bungeed to the frame on the left wall, test card on it; stopwatch on a lanyard from the clip
        xb = _wall_x(1.36, 1.66, 1) - 0.027
        add(bx(xb - 0.004, xb, 1.545, 1.775, 1.28, 1.44).xf(chain(T(xb, 1.66, 1.36), Rx(D(1.5)), T(-xb, -1.66, -1.36))), "clipboard", "int", cls="board")
        add(bx(xb - 0.011, xb - 0.003, 1.752, 1.782, 1.325, 1.395, 0.002, 1), "clipboard_clip", "int", cls="metal")
        add(quad_uv(np.array((xb - 0.0045, 1.655, 1.36)), np.array((0, 0, 1.0)), np.array((0, 1.0, 0)), 0.142, 0.195, REGION["clipcard"]), "clip_card", "panel")
        for yb_ in (1.570, 1.741):          # across the card's blank bottom and top bands
            add(_cable([(xb + 0.004, yb_, 1.272), (xb - 0.007, yb_ + 0.002, 1.285), (xb - 0.0075, yb_ - 0.004, 1.36), (xb - 0.007, yb_ + 0.001, 1.435),
                        (xb + 0.004, yb_ + 0.003, 1.448)], 0.004, 5), "clipboard_bungee", "int", cls="bungee")
        sw_ = np.array((_wall_x(1.48, 1.60, 1) - 0.019, 1.60, 1.48))
        add(lat([(0.0, -0.007), (0.026, -0.007), (0.027, -0.004), (0.027, 0.004), (0.025, 0.007), (0.0, 0.007)], 16, "x", sw_), "stopwatch", "int", cls="metal")
        add(cyl(sw_ + (0, 0.026, 0), sw_ + (0, 0.036, 0), 0.0045, 8), "stopwatch", "int", cls="metal")
        add(disc_uv(sw_ + (-0.0072, 0, 0), np.array((0, 0, 1.0)), np.array((0, 1.0, 0)), 0.023, cell_px("stopwatch"), 16), "stopwatch_dial", "panel")
        # lanyard hooked over the stringer flange straight above, clear of the card
        add(_cable(_droop([sw_ + (0, 0.036, 0), (_wall_x(1.49, 1.785, 1) - 0.012, 1.785, 1.49)], 0.03), 0.002, 4), "stopwatch_lan", "int", cls="harness")

def build_cockpit(q, add):
    if q >= 3: return
    PIVOTS.clear()
    tub(q, add)
    cockpit_structure(q, add)
    if q == 2:
        # tub silhouette only: seats as blocks, panels as plates
        for H, nm in ((H_GUN, "seat_g_shell"), (H_PIL, "seat_p_shell")):
            add(bx(-0.21, 0.21, floor_y(H[2]), H[1] - 0.06, H[2] - 0.17, H[2] + 0.33), nm, "int", cls="seat")
            add(bx(-0.21, 0.21, H[1] - 0.1, H[1] + 0.62, H[2] - 0.22, H[2] - 0.12), nm, "int", cls="seat")
        for P, rg in ((PANEL_P, "panel_p"), (PANEL_G, "panel_g")):
            r, u, n = panel_frame(P["c"], P["tilt"])
            add(quad_uv(P["c"], r, u, P["w"], P["h"], REGION[rg]), rg + "_face", "panel")
        return
    # ---------------- gunner station
    seat(q, add, H_GUN, "seat_g")
    rG, uG, nG, MG = instrument_panel(q, add, PANEL_G, GAUGES_G, "panel_g", "panel_g", q)
    # glareshield over the gunner panel
    glareshield(q, add, "g")
    switches(q, add, PANEL_G["c"], rG, uG, nG, [("guard", 0.13, 0.05), ("guard", 0.17, 0.05), ("tog", 0.13, -0.05), ("tog", 0.16, -0.05),
                                                 ("tog", 0.19, -0.05), ("lamp", 0.21, 0.05), ("knob_s", 0.10, -0.05)], "sw_g")
    # gunner consoles: right = side-arm cyclic + armament, left = collective
    for side, rg, ln in ((-1, "console_gr", "cons_gr"), (1, "console_gl", "cons_gl")):
        x0, x1 = (0.25, 0.39) if side > 0 else (-0.39, -0.25)
        yt = 1.16; z0, z1 = 2.50, 3.10
        add(console(q, side, side * 0.25, yt, z0, z1), ln, "int", cls="int")
        add(quad_uv(np.array(((x0 + x1) / 2, yt + 0.0006, (z0 + z1) / 2)), np.array((0.0, 0, 1.0)), np.array((1.0, 0, 0)),
                    z1 - z0 - 0.01, x1 - x0 - 0.01, REGION[rg]), ln + "_face", "panel")
        cz = (z0 + z1) / 2; cx = (x0 + x1) / 2
        r_ = np.array((0.0, 0, 1.0)); u_ = np.array((1.0, 0, 0)); n_ = np.array((0, 1.0, 0))
        if side < 0:
            switches(q, add, np.array((cx, yt, cz)), r_, u_, n_, [("tog", -0.25, 0.03), ("tog", -0.22, 0.03), ("tog", -0.19, 0.03), ("guard", -0.25, -0.03),
                                                                  ("knob", 0.22, 0.0), ("knob_s", 0.27, 0.03), ("lamp", 0.27, -0.03)], "sw_gr")
            cyclic(q, add, np.array((cx, yt + 0.002, cz - 0.02)), "Cyclic_Gunner", side_arm=True)
        else:
            switches(q, add, np.array((cx, yt, cz)), r_, u_, n_, [("tog", 0.25, 0.03), ("tog", 0.28, 0.03), ("knob_s", 0.26, -0.035)], "sw_gl")
            collective(q, add, np.array((0.29, 1.19, 2.47)), 0.34, "Collective_Gunner", 1, twist=False)
    pedals(q, add, 3.66, 0.86, "Pedals_Gunner", "pedals_g")
    # flexible sight on its swing arm (node Sight_Gunner, pivot at the arm root under the glareshield)
    sp = np.array((0.0, PANEL_G["c"][1] + 0.07, PANEL_G["c"][2] - 0.10))
    arm_end = np.array((0.0, 1.67, 3.20))
    sg_ = Lq(q, 16, 10)
    ad_ = arm_end + (0, 0.05, 0) - sp; al_ = float(np.linalg.norm(ad_))
    arm = [lat([(0.0, -0.06), (0.036, -0.06), (0.038, -0.055), (0.038, 0.055), (0.036, 0.06), (0.0, 0.06)], Lq(q, 12, 8), "x", sp),
           orient(bx(-0.022, 0.022, -0.017, 0.017, 0.0, al_, Lq(q, 0.002, 0), Lq(q, 1, 0)), ad_, (1, 0, 0), sp),
           lat([(0.0, 0.0), (0.026, 0.0), (0.026, 0.03), (0.0, 0.03)], Lq(q, 12, 8), "y", arm_end + (0, 0.045, 0))]    # swivel
    add(merge(arm), "sight_arm", "int", node="Sight_Gunner", cls="metal")
    # optics: cylindrical telescope body along +Z with a stepped objective hood, electronics box on top, eyepiece with
    # a rubber eyecup at the rear, objective window in front
    body = lat([(0.0, -0.10), (0.040, -0.10), (0.046, -0.085), (0.046, 0.05), (0.052, 0.06), (0.052, 0.10), (0.047, 0.11), (0.0, 0.11)],
               sg_, "z", arm_end)
    box = bx(-0.034, 0.034, 0.030, 0.075, -0.07, 0.05, Lq(q, 0.008, 0.006), Lq(q, 2, 1))
    add(merge([body, box.xf(T(*arm_end))]), "sight_head", "int", node="Sight_Gunner", cls="sight")
    add(lat([(0.016, 0.0), (0.024, 0.0), (0.026, 0.02), (0.032, 0.045), (0.034, 0.055), (0.028, 0.056), (0.022, 0.03), (0.016, 0.02)],
            sg_, "-z", arm_end + (0, 0.0, -0.10)), "sight_eyecup", "int", node="Sight_Gunner", cls="rubber")
    hc = []
    for s_ in (1, -1):   # hand-control grips: cross arm, pistol grip with trigger and guard, thumb switch on top
        g0 = arm_end + (s_ * 0.052, -0.015, -0.02); g1 = arm_end + (s_ * 0.118, -0.015, -0.02)
        hc.append(cyl(g0, g1, 0.011, 8))
        grip = lat([(0.0, 0.0), (0.016, 0.0), (0.019, 0.02), (0.020, 0.07), (0.018, 0.10), (0.012, 0.11), (0.0, 0.112)], Lq(q, 12, 8), "y")
        hc.append(grip.xf(chain(T(*(g1 + (0, -0.125, 0.012))), Rx(D(12)))))
    add(merge(hc), "sight_grips", "int", node="Sight_Gunner", cls="grip")
    if q == 0:
        tr = []
        for s_ in (1, -1):
            g1 = arm_end + (s_ * 0.118, -0.015, -0.02)
            tr.append(bx(-0.005, 0.005, -0.03, 0.0, 0.0, 0.012).xf(chain(T(*(g1 + (0, -0.04, 0.03))), Rx(D(-15)))))       # trigger
            tr.append(tube(np.array([g1 + (0, -0.02, 0.022), g1 + (0, -0.03, 0.052), g1 + (0, -0.07, 0.05), g1 + (0, -0.085, 0.026)]),
                           0.0035, 6, "M"))                                                                                 # guard
            tr.append(cyl(g1 + (0, -0.012, 0.004), g1 + (0, -0.002, 0.004), 0.006, 8))                                        # thumb switch
        add(merge(tr), "sight_trig", "int", node="Sight_Gunner", cls="metal")
        add(disc_uv(arm_end + (0, 0.0, 0.1105), np.array((1.0, 0, 0)), np.array((0, 1.0, 0)), 0.045, (2016, 2016, 2032, 2032), 16),
            "sight_glass", "panel", node="Sight_Gunner")
        add(disc_uv(arm_end + (0, 0.0, -0.1005), np.array((-1.0, 0, 0)), np.array((0, 1.0, 0)), 0.016, (2016, 2016, 2032, 2032), 12),
            "sight_glass", "panel", node="Sight_Gunner")
    PIVOTS["Sight_Gunner"] = tuple(float(v) for v in sp)
    # ---------------- pilot station
    if q <= 1: test_kit(q, add)
    seat(q, add, H_PIL, "seat_p")
    rP, uP, nP, MP = instrument_panel(q, add, PANEL_P, GAUGES_P, "panel_p", "panel_p", q)
    glareshield(q, add, "p")
    # caution/warning lamp panel (right column of the main panel)
    cc = to_world(PANEL_P["c"], rP, uP, nP, 0.245, 0.06)
    add(rbox(0.12, 0.17, 0.012, 0.003 if q == 0 else 0, 1 if q == 0 else 0, "M", center=True).xf(chain(T(*cc), Rx(PANEL_P["tilt"]), T(0, 0, 0.003))),
        "caution_box", "int", cls="bezel")
    add(quad_uv(cc + nP * 0.0035, rP, uP, 0.11, 0.16, REGION["caution"]), "caution_face", "panel")
    switches(q, add, PANEL_P["c"], rP, uP, nP, [("tog", 0.21, -0.105), ("tog", 0.24, -0.105), ("tog", 0.27, -0.105), ("guard", 0.27, -0.15),
                                                ("knob_s", 0.21, -0.15), ("knob_s", -0.29, 0.13), ("lamp", 0.24, -0.15)], "sw_p")
    # reflex gunsight above the glareshield (combiner glass on a bracket)
    gsb = np.array((0.0, PANEL_P["c"][1] + 0.222, PANEL_P["c"][2] + 0.03))
    # reflex sight: mounting saddle, lamp housing (cylinder fore-aft), reticle head with the combiner glass in a frame,
    # dimmer rheostat and filter lever
    add(bx(-0.045, 0.045, gsb[1], gsb[1] + 0.025, gsb[2] - 0.07, gsb[2] + 0.07, Lq(q, 0.005, 0), Lq(q, 1, 0)), "gunsight", "int", cls="sight")
    add(lat([(0.0, -0.08), (0.028, -0.08), (0.032, -0.07), (0.032, 0.05), (0.036, 0.055), (0.036, 0.075), (0.0, 0.075)], Lq(q, 16, 8), "z",
            gsb + (0, 0.058, 0)), "gunsight", "int", cls="sight")
    add(bx(-0.04, 0.04, gsb[1] + 0.06, gsb[1] + 0.105, gsb[2] - 0.055, gsb[2] + 0.0, Lq(q, 0.006, 0), Lq(q, 1, 0)), "gunsight", "int", cls="sight")
    add(cyl(gsb + (0.032, 0.05, 0.02), gsb + (0.05, 0.05, 0.02), 0.011, 10), "gunsight_k", "int", cls="knob")
    add(cyl(gsb + (-0.032, 0.05, -0.03), gsb + (-0.048, 0.05, -0.03), 0.008, 8), "gunsight_k", "int", cls="knob")
    ca = D(-40); cu = np.array((0, math.cos(ca), math.sin(ca))); cc_ = gsb + (0, 0.15, -0.035)
    comb = quad_uv(cc_, np.array((-1.0, 0, 0)), cu, 0.075, 0.07, (0, 0, 1, 1))
    add(comb, "combiner", "glass")
    fr = []
    for s_ in (1, -1):   # frame posts and top rail holding the combiner
        fr.append(cyl(gsb + (s_ * 0.040, 0.10, -0.03), cc_ + cu * 0.037 + (s_ * 0.040, 0, 0), 0.0045, 6))
    fr.append(cyl(cc_ + cu * 0.037 + (0.040, 0, 0), cc_ + cu * 0.037 + (-0.040, 0, 0), 0.0045, 6))
    fr.append(cyl(cc_ - cu * 0.036 + (0.040, 0, 0), cc_ - cu * 0.036 + (-0.040, 0, 0), 0.004, 6))
    add(merge(fr), "gunsight_f", "int", cls="sight")
    # standby compass on the right of the glareshield
    cp = np.array((-0.22, PANEL_P["c"][1] + 0.207, PANEL_P["c"][2] + 0.02))
    add(bx(cp[0] - 0.035, cp[0] + 0.035, cp[1], cp[1] + 0.06, cp[2] - 0.035, cp[2] + 0.035, Lq(q, 0.008, 0.005), Lq(q, 2, 1)), "compass", "int", cls="bezel")
    add(quad_uv(cp + (0, 0.032, -0.0356), np.array((-1.0, 0, 0)), np.array((0, 1.0, 0)), 0.05, 0.04, cell_px("compass")), "compass_card", "panel")
    # side consoles
    for side, rg, ln in ((1, "console_pl", "cons_pl"), (-1, "console_pr", "cons_pr")):
        x0, x1 = (0.27, 0.40) if side > 0 else (-0.40, -0.27)
        yt = 1.44; z0, z1 = 1.02, 1.80
        add(console(q, side, side * 0.27, yt, z0, z1), ln, "int", cls="int")
        r_ = np.array((0.0, 0, 1.0)) if side > 0 else np.array((0.0, 0, 1.0)); u_ = np.array((1.0, 0, 0)); n_ = np.cross(r_, u_)
        add(quad_uv(np.array(((x0 + x1) / 2, yt + 0.0006, (z0 + z1) / 2)), r_, u_, z1 - z0 - 0.01, x1 - x0 - 0.01, REGION[rg]), ln + "_face", "panel")
        cz = (z0 + z1) / 2; cx = (x0 + x1) / 2
        lay = ([("knob", -0.28, 0.0), ("knob", -0.20, 0.0), ("knob_s", -0.12, 0.03), ("knob_s", -0.12, -0.03), ("tog", 0.0, 0.03), ("tog", 0.03, 0.03),
                ("tog", 0.06, 0.03), ("knob", 0.20, 0.0), ("knob", 0.28, 0.0)] if side < 0 else
               [("tog", 0.12, 0.035), ("tog", 0.15, 0.035), ("tog", 0.18, 0.035), ("guard", 0.24, 0.035), ("guard", 0.28, 0.035), ("tog", 0.12, -0.035),
                ("knob_s", 0.20, -0.035), ("lamp", 0.27, -0.035)])
        switches(q, add, np.array((cx, yt, cz)), r_, u_, n_, lay, "sw_c" + ("l" if side > 0 else "r"))
    # circuit-breaker panel on the right cockpit wall above the console
    bp_c = np.array((-0.395, 1.56, 1.40))
    add(bx(-0.42, -0.385, 1.46, 1.66, 1.10, 1.70, Lq(q, 0.004, 0), 1), "cb_box", "int", cls="int")
    rb = np.array((0.0, 0, -1.0)); ub = np.array((0.0, 1.0, 0)); nb_ = np.cross(rb, ub)
    add(quad_uv(bp_c + (0.0106, 0, 0), rb, ub, 0.58, 0.19, REGION["breakers"]), "cb_face", "panel")
    lay = [("cb", -0.26 + 0.042 * i, 0.05 - 0.06 * j) for j in range(3) for i in range(13)]
    switches(q, add, bp_c + (0.0106, 0, 0), rb, ub, nb_, lay, "sw_cb")
    # pilot controls
    cyclic(q, add, np.array((0.0, 1.083, 1.66)), "Cyclic_Pilot")
    collective(q, add, np.array((0.315, 1.30, 1.08)), 0.42, "Collective_Pilot", 1, twist=True)
    pedals(q, add, 2.12, 1.08, "Pedals_Pilot", "pedals_p")
    # cockpit flood lights (red lens) under the glareshields and a utility light on the left rail
    for (c_, part) in ((np.array((0.24, PANEL_P["c"][1] + 0.155, PANEL_P["c"][2] - 0.065)), "flood_p"),
                       (np.array((-0.24, PANEL_P["c"][1] + 0.155, PANEL_P["c"][2] - 0.065)), "flood_p"),
                       (np.array((0.12, PANEL_G["c"][1] + 0.08, PANEL_G["c"][2] - 0.06)), "flood_g")):
        add(lat([(0.0, 0.0), (0.022, 0.0), (0.022, 0.015), (0.0, 0.015)], Lq(q, 12, 8), "-y", c_ + (0, 0.015, 0)), part, "int", cls="bezel")
        add(lat([(0.0, 0.0), (0.017, 0.0), (0.0, 0.003)], Lq(q, 12, 8), "-y", c_ + (0, 0.0, 0)), "lens_flood", "lens")
    if q == 0:
        # data plate and placards on the walls
        # data plate on the left wall above the console, between the stringers and frames 1.64 / 1.92 (was hidden in the console)
        add(quad_uv(np.array((_wall_x(1.78, 1.665, 1) - 0.004, 1.665, 1.78)), np.array((0.0, math.sin(D(1.5)), math.cos(D(1.5)))),
                    np.array((0, math.cos(D(1.5)), -math.sin(D(1.5)))), 0.12, 0.06, REGION["dataplate"]),
            "dataplate", "panel")
        add(quad_uv(np.array((0.33, 1.66, 0.8853)), np.array((math.cos(D(-1.2)), math.sin(D(-1.2)), 0)), np.array((-math.sin(D(-1.2)), math.cos(D(-1.2)), 0)),
                    PLACARD_REAR[0], PLACARD_REAR[1], REGION["placards"]), "placard_rear", "panel")
        # fire extinguisher in its bracket on the rear bulkhead
        add(lat([(0.0, 0.0), (0.045, 0.0), (0.045, 0.30), (0.03, 0.34), (0.012, 0.35), (0.0, 0.35)], 14, "y", (0.24, 1.13, 0.95)), "extinguisher", "int", cls="redcap")
        add(cyl((0.24, 1.48, 0.95), (0.24, 1.52, 0.95), 0.012, 8), "extinguisher_v", "int", cls="metal")
        for yy in (1.20, 1.38):
            add(bx(0.19, 0.29, yy, yy + 0.02, 0.89, 0.91), "ext_bracket", "int", cls="metal")

# =================================================================== parts list, atlas UVs
ATLAS = {"ext": (4096, 2048), "inta": (4096, 4096), "intb": (4096, 4096), "intc": (4096, 4096)}
INT_MATS = ("inta", "intb", "intc")
MATNAME = {"ext": "M_Proto_Exterior", "inta": "M_Proto_InteriorA", "intb": "M_Proto_InteriorB", "intc": "M_Proto_InteriorC", "glass": "M_Proto_Canopy", "lens": "M_Proto_Lens",
           "panel": "M_Proto_Panel", "opq": "M_Proto_CanopyOpaque", "gglass": "M_Proto_GaugeGlass"}
_CACHE = {}

INT_A = ("tk_", "cons_", "panel_", "caution", "cb_box", "compass", "gunsight", "sight_", "cyclic_", "coll_", "pedals_", "glare_", "coaming_",
         "flood_", "bezel_", "sw_")
INT_C = ("seat_", "int_frame", "int_stringer", "wiring", "pclamp", "int_rail")
def _int_mat(part): return "inta" if part.startswith(INT_A) else "intc" if part.startswith(INT_C) else "intb"

def _int_dens(part):
    """Texel-density weights for the interior atlases, per projection key (axis*4 + sign*2 + inner): faces nobody sees
    (against the wall, under a face plate, under a seat, behind a panel) get few texels."""
    lo = 0.12
    if part.startswith("cons_"):
        vis = (0, 1) if part.endswith("l") else (2, 3)
        d = {k: lo for k in range(12)}; d.update({k: 0.55 for k in vis}); d.update({8: 0.3, 9: 0.3, 10: 0.3, 11: 0.3}); return d
    if part.endswith("_plate") or part.startswith("caution"): return {8: 0.2, 9: 0.2, 10: 0.2, 11: 0.2}
    if part in ("cb_box",): return 0.4
    if part.startswith("bezel_"): return {10: 0.15, 11: 0.15}
    if part.startswith(("pedals_g", "pedals_p")) and not part.endswith("_tread"): return 0.6
    if part.startswith(("coll_lever", "cyclic_stick")): return 0.7
    if part.startswith(("seat_p_shell", "seat_g_shell")): return {4: 0.2, 5: 0.2, 6: 0.7, 7: 0.7, 0: 0.6, 1: 0.6, 2: 0.6, 3: 0.6, 8: 0.6, 9: 0.6, 10: 0.6, 11: 0.6}
    if part.startswith(("seat_", "glare_", "gunsight", "sight_")): return {4: 0.3, 5: 0.3}
    if part == "bh_front": return 0.25
    if part == "bh_rear": return 0.5
    if part in ("int_rail",): return 0.5
    if part in ("wiring", "int_stringer", "pclamp"): return 0.7
    return 1.0

def build_parts(q):
    L = []
    def add(m, part, mat="ext", node=None, cls="skin", dens=1.0, share=None):
        if m is None or not len(m.I): return m
        if mat == "int":
            mat = _int_mat(part)
            if dens == 1.0: dens = _int_dens(part)
        L.append(It(m, part, mat, node, cls, dens, share)); return m
    build_exterior(q, add)
    build_cockpit(q, add)
    return L

def lod0():
    if "lod0" not in _CACHE: _CACHE["lod0"] = build_parts(0)
    return _CACHE["lod0"]

def _tri_keys(P, I, cen, major):
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    ax = np.abs(fn).argmax(1); sg = (fn[np.arange(len(fn)), ax] > 0).astype(int)
    d = t.mean(1) - cen
    ext_ = np.sort(P.max(0) - P.min(0))
    if ext_[1] < 0.5 * ext_[2]: d[:, major] = 0     # elongated parts: inner/outer about the long axis; arches/rings: about the centre
    dl = np.linalg.norm(d, axis=1)
    inner = ((np.einsum("ij,ij->i", fn, d) < -0.35 * dl) & (dl > 0.0006)).astype(int)
    return ax * 4 + sg * 2 + inner

def _proj(P, key):
    ax = key // 4
    if ax == 0: return np.c_[P[:, 2], -P[:, 1]]
    if ax == 1: return np.c_[P[:, 2], P[:, 0]]
    return np.c_[P[:, 0], -P[:, 1]]

def _split(P, N, I, keys):
    out = {}
    for k in np.unique(keys):
        II = I[keys == k]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
        out[int(k)] = (u, inv.reshape(-1, 3))
    return out

def _pack(rects, W, H, dens, pad):
    sz = [(max(2, int(math.ceil(w * dens * dm))) + 2 * pad, max(2, int(math.ceil(h * dens * dm))) + 2 * pad) for w, h, dm in rects]
    order = sorted(range(len(sz)), key=lambda i: (-sz[i][1], -sz[i][0]))
    pos = [None] * len(sz); x = y = rowh = 0
    for i in order:
        w, h = sz[i]
        if w > W: return None
        if x + w > W: x = 0; y += rowh; rowh = 0
        if y + h > H: return None
        pos[i] = (x, y, w, h); x += w; rowh = max(rowh, h)
    return pos

def _canon_P(it):
    if it.share is None: return it.m.P
    return (np.c_[it.m.P, np.ones(len(it.m.P))] @ np.asarray(it.share).T)[:, :3]

_CHUNK = {}
def _chunks(uvc, area, depth=0, lohi=None):
    """Recursively split a projection group (triangle centroids uvc, projected areas) into chunks whose bounding
    boxes are not much larger than their content. Returns a list of index arrays."""
    idx = np.arange(len(uvc))
    if lohi is not None: return _chunk_box(uvc, area, lohi[0], lohi[1], idx, depth)
    return _chunk_rec(uvc, area, idx, depth)

def _chunk_box(uvc, area, lo, hi, idx, depth):
    """Box-aware split (interior atlases): true triangle extents, tries both axes, keeps the split that shrinks the boxes."""
    def box(ii): e = hi[ii].max(0) - lo[ii].min(0); return max(e[0], 1e-4) * max(e[1], 1e-4)
    b0 = box(idx); cont = area[idx].sum()
    if len(idx) < 2 or depth >= 14 or b0 < 1.3 * cont + _CHUNK.get("slack", 0.0002): return [idx]
    best = None
    for ax in (0, 1):
        c = uvc[idx, ax]; med = np.median(c)
        l, r = idx[c <= med], idx[c > med]
        if not len(l) or not len(r):
            o = np.argsort(c); h_ = len(idx) // 2; l, r = idx[o[:h_]], idx[o[h_:]]
        if not len(l) or not len(r): continue
        sc = box(l) + box(r)
        if best is None or sc < best[0]: best = (sc, l, r)
    if best is None or best[0] > 0.92 * b0: return [idx]
    return _chunk_box(uvc, area, lo, hi, best[1], depth + 1) + _chunk_box(uvc, area, lo, hi, best[2], depth + 1)

def _chunk_rec(uvc, area, idx, depth):
    c = uvc[idx]; a, b = c.min(0), c.max(0); ext = b - a
    box = max(ext[0], 1e-4) * max(ext[1], 1e-4); cont = area[idx].sum()
    sl = _CHUNK.get("slack", 0.004)
    if len(idx) < _CHUNK.get("min", 24) or depth >= _CHUNK.get("depth", 7) or box < 1.45 * cont + sl: return [idx]
    ax = int(np.argmax(ext)); med = np.median(c[:, ax])
    l, r = idx[c[:, ax] <= med], idx[c[:, ax] > med]
    if not len(l) or not len(r): return [idx]
    return _chunk_rec(uvc, area, l, depth + 1) + _chunk_rec(uvc, area, r, depth + 1)

def _tri_proj(P, I, key):
    t = _proj(P[I.reshape(-1)], key).reshape(-1, 3, 2)
    cen = t.mean(1)
    ar = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    _CHUNK["lohi"] = (t.min(1), t.max(1))
    return cen, ar

def layout():
    if "layout" in _CACHE: return _CACHE["layout"]
    items = lod0()
    lay = {"canon": {}, "isl": {}, "dens": {}, "chunks": {}, "trimap": {}}
    for mat, (W, H) in ATLAS.items():
        canon = [it for it in items if it.mat == mat and it.share is None]
        _CHUNK.clear()
        if mat != "ext": _CHUNK.update(slack=0.0002, min=2, depth=12)
        groups = []
        lst = []
        for k, it in enumerate(canon):
            P = it.m.P; lo, hi = P.min(0), P.max(0); cen = (lo + hi) / 2; major = int(np.argmax(hi - lo))
            lst.append(dict(part=it.part, cen=cen, major=major, dens=it.dens, item=it, k=k))
            keys = _tri_keys(P, it.m.I, cen, major)
            tmap = np.zeros(len(keys), np.int64)
            lay["trimap"][(mat, k)] = (keys.copy(), tmap)
            for key in np.unique(keys):
                I = it.m.I[keys == key]
                uvc, ar = _tri_proj(P, I, key)
                # layers stacked along the projection axis (side plates over a seat-pan edge...) would share texels:
                # split the group into depth clusters wherever sorted triangle depths jump by more than 8 mm
                dep = P[I][:, :, key // 4]; dmid = dep.mean(1)
                o = np.argsort(dmid); lo_, hi_ = dep.min(1)[o], dep.max(1)[o]
                run = np.maximum.accumulate(hi_)
                cut = np.nonzero(lo_[1:] - run[:-1] > 0.008)[0]
                lab = np.zeros(len(o), np.int64); lab[o] = np.searchsorted(cut, np.arange(len(o)), side="left")
                chs = []
                for L_ in np.unique(lab):
                    sub = np.nonzero(lab == L_)[0]
                    lh = _CHUNK["lohi"]
                    chs += [sub[c_] for c_ in _chunks(uvc[sub], ar[sub], lohi=None if mat == "ext" else (lh[0][sub], lh[1][sub]))]
                boxes = []
                kidx = np.nonzero(keys == key)[0]
                for ci, tix in enumerate(chs):
                    tmap[kidx[tix]] = ci
                    vv = np.unique(I[tix].reshape(-1))
                    uv = _proj(P[vv], key); a, b = uv.min(0), uv.max(0)
                    boxes.append((a, b, float(P[vv, key // 4].min()), float(P[vv, key // 4].max())))
                    dm = it.dens.get(int(key), 1.0) if isinstance(it.dens, dict) else it.dens
                    groups.append((k, int(key), ci, a[0], a[1], b[0] - a[0], b[1] - a[1], dm))
                lay["chunks"][(mat, k, int(key))] = boxes
        lay["canon"][mat] = lst
        pad = 3; lo_d, hi_d = 20.0, 3000.0
        rects = [(g[5], g[6], g[7]) for g in groups]
        for _ in range(26):
            d = (lo_d + hi_d) / 2
            if _pack(rects, W, H, d, pad) is None: hi_d = d
            else: lo_d = d
        d = lo_d; pos = _pack(rects, W, H, d, pad)
        lay["dens"][mat] = d
        for g, p_ in zip(groups, pos):
            lay["isl"][(mat, g[0], g[1], g[2])] = dict(x=p_[0], y=p_[1], w=p_[2], h=p_[3], u0=g[3], v0=g[4], d=d * g[7], pad=pad, W=W, H=H)
    _CACHE["layout"] = lay
    return lay

def _canon_for(lay, it, Pc):
    lst = [c for c in lay["canon"][it.mat] if c["part"] == it.part]
    if not lst: raise KeyError(f"part {it.part} ({it.mat}) not in the LOD0 layout")
    c0 = (Pc.min(0) + Pc.max(0)) / 2
    return min(lst, key=lambda c: np.linalg.norm(c["cen"] - c0))

def _key_for(lay, mat, k, key):
    for kk in (key, key ^ 1, (key // 4) * 4, (key // 4) * 4 + 2, (key // 4) * 4 + 1, (key // 4) * 4 + 3):
        if (mat, k, kk) in lay["chunks"]: return kk
    cand = [kk for (m_, k_, kk) in lay["chunks"] if m_ == mat and k_ == k]
    return cand[0]

def uv_mesh(it, px=False):
    lay = layout(); Pc = _canon_P(it)
    c = _canon_for(lay, it, Pc)
    keys = _tri_keys(Pc, it.m.I, c["cen"], c["major"])
    ck = np.zeros(len(keys), np.int64)
    k0, tm = lay["trimap"][(it.mat, c["k"])]
    if len(k0) == len(keys) and (k0 == keys).all() and np.allclose(_canon_P(it)[it.m.I].mean(1), c["item"].m.P[c["item"].m.I].mean(1), atol=1e-6):
        return _uv_from(it, lay, c, keys * 256 + tm, Pc, px)
    for key in np.unique(keys):
        sel = np.nonzero(keys == key)[0]
        kk = _key_for(lay, it.mat, c["k"], int(key))
        boxes = lay["chunks"][(it.mat, c["k"], kk)]
        if len(boxes) == 1: ci = np.zeros(len(sel), np.int64)
        else:
            t3 = _proj(Pc[it.m.I[sel].reshape(-1)], (kk // 4) * 4).reshape(-1, 3, 2)
            A = np.array([b[0] for b in boxes]); B = np.array([b[1] for b in boxes])
            D0 = np.array([b[2] for b in boxes]); D1 = np.array([b[3] for b in boxes])
            dz = Pc[it.m.I[sel]][:, :, kk // 4]
            dd = (np.maximum(np.maximum(A[None, None] - t3[:, :, None], t3[:, :, None] - B[None, None]), 0).sum(3)
                  + np.maximum(np.maximum(D0[None, None] - dz[:, :, None], dz[:, :, None] - D1[None, None]), 0)).max(1)
            ci = dd.argmin(1)
        ck[sel] = kk * 256 + ci
    return _uv_from(it, lay, c, ck, Pc, px)

def _uv_from(it, lay, c, ck, Pc, px):
    out = []
    for cc in np.unique(ck):
        II = it.m.I[ck == cc]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
        kk, ci = int(cc) // 256, int(cc) % 256
        I = lay["isl"][(it.mat, c["k"], kk, ci)]
        uv = _proj(Pc[u], (kk // 4) * 4)
        x = (uv[:, 0] - I["u0"]) * I["d"] + I["x"] + I["pad"]
        y = (uv[:, 1] - I["v0"]) * I["d"] + I["y"] + I["pad"]
        x = np.clip(x, I["x"] + 1, I["x"] + I["w"] - 1); y = np.clip(y, I["y"] + 1, I["y"] + I["h"] - 1)
        sm = Mesh(it.m.P[u], it.m.N[u], np.c_[x, y] if px else np.c_[x / I["W"], y / I["H"]], inv.reshape(-1, 3), it.m.mat)
        sm.isl = (I["x"], I["y"]); sm.Pc = Pc[u]
        out.append(sm)
    m = merge(out)
    if px: m.groups = out
    return m

def glass_uv(m):
    u = (m.P[:, 2] - Z_CR) / (Z_CF - Z_CR); v = 1 - (m.P[:, 1] - 1.45) / 1.30
    m.UV = np.c_[np.clip(u, 0.002, 0.998), np.clip(v, 0.002, 0.998)]
    return m

LENS_UV = {"lens_red": (0, 0), "lens_green": (1, 0), "lens_white": (2, 0), "lens_beacon": (3, 0), "lens_search": (0, 1), "lens_flood": (1, 1)}
def lens_uv(m, part):
    i, j = LENS_UV.get(part, (2, 0))
    m.UV = np.tile(((i + 0.5) / 4, (j + 0.5) / 4), (len(m.P), 1)); return m


# =================================================================== nodes, sockets, lights
def node_pivots():
    nl, nu = 37, 27
    zg = 0.5 * (Z_WS + Z_GD); zp = 0.5 * (Z_CA + Z_PD)
    sg = fus_section(zg, nl, nu)[0]; sp = fus_section(zp, nl, nu)[nl - 1]
    yb = float(stv(TB_YB, 2.95))
    pv = {"MainRotor": (0.0, HUB_Y, 0.0), "MainRotor_Teeter": (0.0, HUB_Y, 0.0), "TailRotor": tuple(TR_HUB), "Elevator": (0.0, 1.40, -5.27),
          "Canopy_Gunner": (float(sg[0]), float(sg[1]) + 0.028, zg), "Canopy_Pilot": (float(sp[0]), float(sp[1]) + 0.028, zp),
          "SearchLight": (0.0, yb + 0.02, 2.95 + 0.14), "Beacon": (0.0, float(ftop(-1.15)), -1.15)}
    pv.update(PIVOTS); pv.update(break_pivots())
    return pv

def hinge_axes():
    nl, nu = 37, 27
    out = {}
    for nm, za, zb, idx in (("Canopy_Gunner", Z_GD, Z_WS, 0), ("Canopy_Pilot", Z_PD, Z_CA, nl - 1)):
        a = fus_section(za, nl, nu)[idx]; b = fus_section(zb, nl, nu)[idx]
        d = np.array((b[0] - a[0], b[1] - a[1], zb - za)); out[nm] = tuple(np.round(d / np.linalg.norm(d), 4))
    return out

STATIC_GROUPS = ("Cockpit_Gunner", "Cockpit_Pilot", "Cockpit_PilotSide", "Airframe_Fittings")
def static_group(it):
    """Static (never animated) grouping nodes, pivot at the asset origin: each glTF mesh gets its own lightmap, so the many small
    cockpit and fitting parts are split off the root to keep every lightmap chart count packable."""
    if it.mat in ("inta", "intb", "intc", "panel", "gglass"):
        c = it.m.P.mean(0)
        if c[2] > 2.28: return "Cockpit_Gunner"
        return "Cockpit_PilotSide" if abs(c[0]) > 0.24 else "Cockpit_Pilot"
    if it.mat == "ext" and it.cls not in ("skin", "od", "frame", "tube", "blade", "blade_t"): return "Airframe_Fittings"
    return None

def _facet_bad(m):
    """Thin sharp edges (airfoil trailing edges at low LOD): faces whose smooth vertex normals oppose the face get their own
    vertices with the face normal, so shading and winding agree."""
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ar = np.linalg.norm(fn, axis=1)
    bad = (np.einsum("ij,ij->i", fn, m.N[m.I].sum(1)) < 0) & (ar > 1e-12)
    if not bad.any(): return m
    bi = np.nonzero(bad)[0]; src = m.I[bi].reshape(-1); n0 = len(m.P)
    fnn = np.repeat(fn[bi] / ar[bi, None], 3, axis=0)
    m.P = np.vstack([m.P, m.P[src]]); m.N = np.vstack([m.N, fnn]); m.UV = np.vstack([m.UV, m.UV[src]])
    m.I = m.I.copy(); m.I[bi] = (n0 + np.arange(len(src))).reshape(-1, 3)
    return m

def gunship_meshes(q):
    items = build_parts(q)
    piv = node_pivots()
    out = []
    for it in items:
        if it.mat in ("ext",) + INT_MATS: m = uv_mesh(it)
        elif it.mat == "glass": m = glass_uv(it.m.copy())
        elif it.mat == "lens": m = lens_uv(it.m.copy(), it.part)
        elif it.mat == "opq": m = it.m.copy(); m.UV = np.zeros((len(m.P), 2))
        elif it.mat == "gglass":     # faint dust/haze from the canopy map, each glass on its own patch
            m = it.m.copy(); c0 = m.P.mean(0); k_ = abs(hash(tuple(np.round(c0, 3)))) % 97
            m.UV = np.c_[(m.P[:, 0] - c0[0]) * 2.0 + 0.1 + 0.008 * k_, (m.P[:, 1] - c0[1]) * 2.0 + 0.3 + 0.004 * k_]
        else: m = it.m.copy()
        m.mat = MATNAME[it.mat]; m = _facet_bad(m)
        if it.part in GRILLE_PARTS: m = seat_grille(m)
        nd = it.node or break_node(it) or static_group(it)
        m.node = nd; m.pivot = piv.get(nd, (0.0, 0.0, 0.0)) if nd else None
        out.append(m)
    for m in grille_flange(q): m.node = "EngineCowl"; m.pivot = piv["EngineCowl"]; out.append(m)
    return out + break_caps(q)


# =================================================================== breakable parts (crash system)
# The game's crash code throws off the tail boom, both stub wings, the exhaust stack and the oil-cooler grille panel. Each is
# its own node with the pivot on the joint it breaks from; the intact aircraft is the same geometry, only re-grouped.
# Every joint gets two closed break caps (torn skin, bent stringers, exposed frame, scorched interior): BreakCap_<Part>_Body
# stays on the airframe, BreakCap_<Part>_Part rides the part. Caps are HIDDEN BY DEFAULT (any node named BreakCap_*; the node
# also carries extras {"hidden": true}); the game shows both caps of a joint when that part detaches. Caps sit inside the skin
# of the intact aircraft (inside the boom, the wing, the exhaust wall, the grille box or the fuselage), so even a viewer that
# ignores the convention draws the intact aircraft unchanged. They reuse texels of the existing atlases (skin paint next to the
# joint, soot, bare aluminium, zinc-chromate primer): no new texture.
Z_JOINT = -2.9                       # tail-boom joint: the fus_mid | fus_boom1 station, present in every LOD
EXH_C0 = np.array((0.0, 2.33, -2.36)); EXH_AX = np.array((0.0, math.sin(D(14)), -math.cos(D(14))))   # as in engine()
EXH_S0 = -0.05                       # exhaust stack root (mounting flange) along its axis
COWL_Z = -1.95                       # oil-cooler grille panel centre (engine())
WING_PIV_Z = -0.045                  # root-chord midpoint (zle 0.425, chord 0.94 at the root rib)
BREAK_PARTS = ("TailBoom", "StubWing_L", "StubWing_R", "Exhaust", "EngineCowl")
TAIL_PARTS = {"fus_boom1", "fus_boom2", "fin", "tailskid", "taillight_base", "lens_white", "shaftcover", "gearbox42", "gearbox90",
              "gb_filler", "gb_bolts", "tc_conduit", "tc_clamp", "tc_sensor", "whip_base", "whip"}
WING_PARTS = {"wing_fit", "wing_bolt", "navlight_base", "rack"}

def break_node(it):
    """Node of a part that comes off in a crash (None: stays on the airframe)."""
    p = it.part
    if p in TAIL_PARTS: return "TailBoom"
    if p in ("wing_L", "lens_red"): return "StubWing_L"
    if p in ("wing_R", "lens_green"): return "StubWing_R"
    x = float(it.m.P[:, 0].mean())
    if p in WING_PARTS or (p == "bulb" and abs(x) > 1.5): return "StubWing_L" if x > 0 else "StubWing_R"
    if p == "exhaust": return "Exhaust"
    if p == "exhaust_in":     # soot liner of the stack (the turbine tail cone stays on the engine)
        d = it.m.P - EXH_C0; r = np.linalg.norm(d - np.outer(d @ EXH_AX, EXH_AX), axis=1)
        return "Exhaust" if r.max() > 0.15 else None
    if p in ("grille_frame", "grille_louvre", "grille_floor"): return "EngineCowl"
    return None

def _skin_x(z, y, side):
    """x of the fuselage skin (lower half, below the sill) at station z, height y."""
    nl = 201; s = fus_section(z, nl, 151)[:nl]; p = s[s[:, 0] * side > 1e-6]
    o = np.argsort(p[:, 1]); return float(np.interp(y, p[o, 1], p[o, 0]))

def _skin_ytop(x, z):
    """y of the fuselage skin (upper arch) at station z, lateral x."""
    nl = 201; u = fus_section(z, nl, 151)[nl - 1:]; o = np.argsort(u[:, 0])
    return float(np.interp(x, u[o, 0], u[o, 1]))

def break_pivots():
    yc = 0.5 * (float(stv(TB_YB, Z_JOINT)) + float(ftop(Z_JOINT)))
    xr = abs(_skin_x(WING_PIV_Z, WING_Y, 1))
    pv = {"TailBoom": (0.0, yc, Z_JOINT), "StubWing_L": (xr, WING_Y, WING_PIV_Z), "StubWing_R": (-xr, WING_Y, WING_PIV_Z),
          "Exhaust": tuple(EXH_C0 + EXH_AX * EXH_S0), "EngineCowl": (0.0, float(ftop(COWL_Z)), COWL_Z)}
    pv = {k: tuple(round(float(c), 4) for c in v) for k, v in pv.items()}
    for k in BREAK_PARTS: pv[f"BreakCap_{k}_Body"] = pv[k]; pv[f"BreakCap_{k}_Part"] = pv[k]
    return pv

# ------------------------------------------------------------------ cap geometry helpers
def _jag(n, lo, hi, seed):
    """Jagged tear lengths: mostly short, a few long tongues, alternate teeth knocked back."""
    r = np.random.default_rng(seed)
    h = lo + (hi - lo) * r.random(n) ** 1.7
    h[::2] = lo + (h[::2] - lo) * (0.25 + 0.45 * r.random(len(h[::2])))
    return h

def _smooth_normals(m):
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); acc = np.zeros_like(m.P)
    for c in range(3): np.add.at(acc, m.I[:, c], fn)
    m.N = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12); return m

def _oriented(m, ref):
    """Wind every triangle so its face normal agrees with ref (per vertex, or one vector), then smooth normals."""
    ref = np.asarray(ref, float)
    m.N = np.tile(ref, (len(m.P), 1)) if ref.ndim == 1 else ref.copy()
    fix_winding(m); return _smooth_normals(m)

def _strip(A, B, ref, closed=True):
    """Quad strip between matching polylines A, B (n,3); faces wound toward ref."""
    A = np.asarray(A, float); B = np.asarray(B, float); n = len(A); I = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n; I += [(i, j, n + j), (i, n + j, n + i)]
    P = np.vstack([A, B]); ref = np.asarray(ref, float)
    return _oriented(Mesh(P, np.zeros_like(P), np.zeros((2 * n, 2)), I, "M"), ref if ref.ndim == 1 else np.vstack([ref, ref]))

def _fan(loop, centre, ref, mid=None):
    """Disc filling a closed loop: optional middle ring (crumple), then a fan to the centre."""
    loop = np.asarray(loop, float); n = len(loop); rings = [loop] + ([np.asarray(mid, float)] if mid is not None else [])
    P = np.vstack(rings + [np.asarray(centre, float)[None]]); c = len(P) - 1; I = []
    for k in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n; a, b = k * n, (k + 1) * n; I += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
    o = (len(rings) - 1) * n
    for i in range(n): I.append((o + i, o + (i + 1) % n, c))
    return _oriented(Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M"), ref)

def _loop_normals(L, axis):
    """Outward in-plane normals of a closed loop lying across `axis` (0 x, 2 z): perpendicular to the edge and the axis."""
    e = np.roll(L, -1, 0) - np.roll(L, 1, 0); a = np.zeros(3); a[axis] = 1.0
    n = np.cross(e, a); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.einsum("ij,ij->", n, L - L.mean(0)) < 0: n = -n
    return n

def _lip(B, T, O, th, edge=True, inner=True):
    """Torn skin: outer face B->T (normals O), inner face th inside (normals -O), torn edge strip along T."""
    out = {"outer": _strip(B, T, O)}
    if inner: out["inner"] = _strip(B - O * th, T - O * th, -O)
    if edge:
        d = T - B; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        out["edge"] = _strip(T, T - O * th, d)
    return out

def _bar(a, b, up, w, h):
    """Closed rectangular bar a -> b (w across, h along `up`)."""
    a = np.asarray(a, float); b = np.asarray(b, float); t = b - a; t /= np.linalg.norm(t)
    u = np.asarray(up, float); u = u - t * (u @ t); u /= np.linalg.norm(u); v = np.cross(t, u)
    sec = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    ring = lambda c: np.array([c + v * p + u * q for p, q in sec])
    A, Bq = ring(a), ring(b); cen = 0.5 * (a + b)
    m = merge([_strip(A, Bq, A - cen), _poly(A, -t), _poly(Bq, t)])
    m.N = m.P - cen; fix_winding(m)
    t_ = m.P[m.I]; fn = np.cross(t_[:, 1] - t_[:, 0], t_[:, 2] - t_[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    P2 = m.P[m.I].reshape(-1, 3); N2 = np.repeat(fn, 3, 0)                 # flat shaded (hard edges)
    return Mesh(P2, N2, np.zeros((len(P2), 2)), np.arange(len(P2)).reshape(-1, 3), "M")

# ------------------------------------------------------------------ cap texturing (existing atlas texels only)
ZC_RECT = (96, 876, 560, 934)        # T_Proto_IntB: zinc-chromate band of the gunner tub wall (pixels)
GREY_RECT = (100, 640, 560, 760)     # T_Proto_IntB: interior grey of the same wall, above the band
SOOT_LEN = 60.0                      # px: soot ramp (heavy soot -> clean paint) across the exhaust stain on the deck skin

def _probe_px(cls, part=None, mat=None):
    """Atlas pixel well inside an island of an existing LOD0 part class (centre of its largest UV triangle)."""
    best = None
    for it in lod0():
        if it.cls != cls or (part and it.part != part) or (mat and it.mat != mat) or it.share is not None: continue
        u = uv_mesh(it, px=True); t = u.UV[u.I]; e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        ar = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]); k = int(ar.argmax())
        if best is None or ar[k] > best[0]: best = (ar[k], it.mat, t[k].mean(0))
    return best[1], best[2]

def _soot_centre():
    """Pixel of the heaviest exhaust soot on the deck (bake_ext 'near' stain), found through the skin's own mapping."""
    zs = np.linspace(-2.9, -2.2, 141); ys = np.array([float(ftop(z)) for z in zs])
    i = int(np.hypot(ys - 2.42, zs + 2.70).argmin()); z0, y0 = float(zs[i]), float(ys[i])
    sl = (float(ftop(z0 + 1e-3)) - float(ftop(z0 - 1e-3))) / 2e-3
    n = np.array((0.0, 1.0, -sl)); n /= np.linalg.norm(n); t1 = np.array((1.0, 0, 0)); t2 = np.cross(n, t1)
    P = np.array([np.array((0.0, y0, z0)) + 0.004 * (a * t1 + b * t2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    q = Mesh(P, np.tile(n, (4, 1)), np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], "M")
    return uv_mesh(It(q, "fus_mid")).UV.mean(0) * ATLAS["ext"]

def _swatches():
    if "swatch" in _CACHE: return _CACHE["swatch"]
    lay = layout(); W, H = ATLAS["ext"]
    def isl(part, key, mat="ext"):
        k = next(c["k"] for c in lay["canon"][mat] if c["part"] == part)
        I = lay["isl"][(mat, k, key, 0)]; p = I["pad"] + 3
        return (I["x"] + p, I["y"] + p, I["x"] + I["w"] - p, I["y"] + I["h"] - p)
    # bare-aluminium replacement door (starboard, z -1.25..-0.55, y 0.80..1.25): its texels via the skin's own mapping
    z0, y0 = -0.90, 1.025; x0 = _skin_x(z0, y0, -1)
    q = Mesh(np.array([(x0, y0 - .01, z0 - .01), (x0, y0 - .01, z0 + .01), (x0, y0 + .01, z0 + .01), (x0, y0 + .01, z0 - .01)]),
             np.tile((-1.0, 0, 0), (4, 1)), np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], "M")
    c = uv_mesh(It(q, "fus_mid")).UV.mean(0) * (W, H)
    sw = {"soot": ("ext", isl("grille_floor", 4)), "alu": ("ext", (int(c[0]) - 52, int(c[1]) - 28, int(c[0]) + 52, int(c[1]) + 28)),
          "zc": ("intb", ZC_RECT), "grey": ("intb", GREY_RECT)}
    for nm, cls, part, mat in (("steel", "steel", None, "ext"), ("wire_w", "wire_w", "wiring_t", None), ("wire_y", "wire_y", "wiring_t", None),
                               ("wire_k", "wire_k", "wiring_t", None), ("cannon", "cannon", "wiring_plug", None)):
        mt, p = _probe_px(cls, part, mat); r = 1.5
        sw[nm] = (mt, (p[0] - r, p[1] - r, p[0] + r, p[1] + r))
    sw["_ramp"] = _soot_centre()
    _CACHE["swatch"] = sw
    return sw

def _planar01(P):
    lo = P.min(0); e = np.maximum(P.max(0) - lo, 1e-6); ax = np.argsort(e)[::-1]
    return (P[:, ax[0]] - lo[ax[0]]) / e[ax[0]], (P[:, ax[1]] - lo[ax[1]]) / e[ax[1]]

def _fit_uv(m, name):
    """Map a mesh into a swatch rectangle (planar projection on its two longest extents)."""
    mat, (x0, y0, x1, y1) = _swatches()[name]; W, H = ATLAS[mat]
    a, b = _planar01(m.P)
    m.UV = np.c_[(x0 + a * (x1 - x0)) / W, (y0 + b * (y1 - y0)) / H]; m.mat = MATNAME[mat]
    return m

def _ramp_uv(m, t):
    """Soot ramp: per-vertex soot amount t (0 clean paint .. 1 heavy soot) along the exhaust stain on the deck skin, with a
    little planar spread so no triangle is degenerate in UV (tangent frames stay valid)."""
    cx, cy = _swatches()["_ramp"]; W, H = ATLAS["ext"]
    t = np.clip(np.broadcast_to(np.asarray(t, float), (len(m.P),)), 0, 1); a, b = _planar01(m.P)
    m.UV = np.c_[(cx + (1 - t) * SOOT_LEN + 4 * a) / W, (cy + 8 + 14 * b) / H]; m.mat = MATNAME["ext"]
    return m

def _skin_uv(m, part):
    """Paint of the neighbouring skin: map like `part` (its own atlas islands)."""
    u = uv_mesh(It(m, part, "ext")); u.mat = MATNAME["ext"]; return u

def _tex(m, tx):
    """tx: ('soot', t) soot ramp | 'skin:<part>' neighbouring paint | a swatch name."""
    if isinstance(tx, tuple): return _ramp_uv(m, tx[1])
    if tx.startswith("skin:"): return _skin_uv(m, tx[5:])
    return _fit_uv(m, tx)

def _cap_meshes(spec, node):
    """spec: list of (mesh, texture) -> textured meshes of a hidden cap node."""
    out = []
    for m, tx in spec:
        if m is None or not len(m.I): continue
        u = _tex(m, tx)
        u.node = node; u.extras = {"hidden": True, "break_cap": node.split("_", 1)[1].rsplit("_", 1)[0], "side": node.rsplit("_", 1)[1]}
        out.append(u)
    return out

# ------------------------------------------------------------------ more cap geometry helpers
def _poly(loop, ref):
    """Convex polygon as a fan from its first vertex (n-2 triangles, no centre vertex)."""
    loop = np.asarray(loop, float); n = len(loop)
    return _oriented(Mesh(loop, np.zeros_like(loop), np.zeros((n, 2)), [(0, i, i + 1) for i in range(1, n - 1)], "M"), ref)

def _tb(path, r, seg, caps=True):
    return tube(np.asarray(path, float), r, seg, "M", caps=(caps, caps))

def _fray(p, d, r, n, ln, seed, spread=0.55):
    """Frayed end: n thin strands splaying out of p along d."""
    g = np.random.default_rng(seed); p = np.asarray(p, float); d = np.asarray(d, float); d = d / np.linalg.norm(d); out = []
    for _ in range(n):
        v = d + spread * g.standard_normal(3); v /= np.linalg.norm(v)
        out.append(_tb([p - d * 0.002, p + v * ln * (0.45 + 0.55 * g.random())], r, 3, caps=False))
    return merge(out)

def _petals(n, lo, hi, seed, w=(3, 5)):
    """Tear lengths round a closed ring as tongues (petals) with notches between them; also the petal index per point."""
    g = np.random.default_rng(seed); h = np.full(n, lo); pid = np.zeros(n, int); i = 0; k = 0; off = int(g.integers(0, n))
    while i < n:
        wk = int(g.integers(w[0], w[1] + 1)); pk = lo + (hi - lo) * (0.3 + 0.7 * g.random() ** 0.8)
        u = (np.arange(wk) + 0.5) / wk
        prof = lo + (pk - lo) * (1 - np.abs(2 * u - 1) ** 1.4) * (0.75 + 0.25 * g.random(wk))
        for j in range(wk):
            if i + j < n: ix = (i + j + off) % n; h[ix] = prof[j]; pid[ix] = k
        i += wk; k += 1
    return h, pid, k

def _torn(rows, O, th, soot, inner="zc", edge="alu", inner_rows=None):
    """Torn skin from rows of points (base .. tip) with outward normals O (per row): painted outer face sooted along the rows
    (soot: per row, scalar or per point), the last strip a bare-aluminium band where the paint flaked off at the tear; primer
    inner face th inside; torn edge strip along the tip."""
    spec = []; R = len(rows); n = len(rows[0])
    for r in range(R - 1):
        m = _strip(rows[r], rows[r + 1], O[r])
        if r == R - 2: spec.append((m, "alu")); continue
        sa = np.broadcast_to(np.asarray(soot[r], float), (n,)); sb = np.broadcast_to(np.asarray(soot[r + 1], float), (n,))
        spec.append((m, ("soot", np.r_[sa, sb])))
    ir = inner_rows if inner_rows is not None else range(R)
    ir = list(ir)
    if inner:
        for a, b in zip(ir[:-1], ir[1:]):
            spec.append((_strip(rows[a] - O[a] * th, rows[b] - O[b] * th, -O[a]), inner))
    if edge:
        dd = rows[-1] - rows[-2]; dd /= np.linalg.norm(dd, axis=1, keepdims=True) + 1e-12
        spec.append((_strip(rows[-1], rows[-1] - O[-1] * th, dd), edge))
    return spec

def _holed(poly, c, r, nh, a0=0.1):
    """Planar convex polygon (constant z) with a round hole at c: boundary (with extra points on its edges) and hole loops
    matched by angle."""
    P2 = np.asarray(poly, float)[:, :2]; c2 = np.asarray(c, float)[:2]; z = float(poly[0][2])
    pts = [(math.atan2(p[1] - c2[1], p[0] - c2[0]), p) for p in P2]
    for a in np.linspace(-math.pi, math.pi, nh, endpoint=False) + a0:
        dv = np.array((math.cos(a), math.sin(a))); best = None
        for k in range(len(P2)):
            p0, p1 = P2[k], P2[(k + 1) % len(P2)]; e = p1 - p0
            M = np.array([[dv[0], -e[0]], [dv[1], -e[1]]])
            if abs(np.linalg.det(M)) < 1e-12: continue
            tt, uu = np.linalg.solve(M, p0 - c2)
            if tt > 0 and -1e-9 <= uu <= 1 + 1e-9 and (best is None or tt < best): best = tt
        pts.append((math.atan2(dv[1], dv[0]), c2 + dv * best))
    pts.sort(key=lambda t: t[0])
    A = np.array([(p[0], p[1], z) for _, p in pts])
    B = np.array([(c2[0] + r * math.cos(a), c2[1] + r * math.sin(a), z) for a, _ in pts])
    return A, B

def _boom_ring(z, ins, nl, nu):
    return np.c_[fus_section(z, nl, nu, ins), np.full(nl + nu, z)]

def _wing_ring(x, n):
    f = np.clip((x - 0.36) / (1.58 - 0.36), 0, 1)
    ch = 0.95 - 0.15 * f; t = 0.15 - 0.03 * f; zle = 0.43 - 0.07 * f
    af = airfoil(ch, t, n); return np.c_[WING_Y + af[:, 1], zle - af[:, 0]], (zle, ch)

def _wing_loop(x, n):
    """(y, z) loop of the stub-wing loft at span station x (linear between the 0.36 and 0.50 rings, like the loft)."""
    a, _ = _wing_ring(0.36, n); b, _ = _wing_ring(0.50, n); t = np.clip((x - 0.36) / 0.14, 0, 1)
    return a + (b - a) * t

def _wing_offset(L, off):
    """Offset a (y, z) airfoil loop: off > 0 outward (normal offset), off < 0 inward (thickness shrink, ends pulled in)."""
    if off > 0:
        e = np.roll(L, -1, 0) - np.roll(L, 1, 0); nn = np.c_[e[:, 1], -e[:, 0]]; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        if np.einsum("ij,ij->", nn, L - L.mean(0)) < 0: nn = -nn
        return L + nn * off
    d = -off; y = L[:, 0] - WING_Y; z = L[:, 1]; zle, zte = z.max(), z.min()
    y2 = np.where(np.abs(y) > 2.5 * d, y - np.sign(y) * d, y * 0.45)
    z2 = np.clip(z, zte + 3.0 * d, zle - 1.2 * d)
    return np.c_[WING_Y + y2, z2]

def _sub_loop(L, k):
    """Every k-th point of a closed loop, keeping the leading and trailing edges."""
    idx = sorted(set(list(range(0, len(L), k)) + [int(np.argmax(L[:, 1])), int(np.argmin(L[:, 1]))]))
    return L[idx]


def _exh_frame():
    e1 = np.array((1.0, 0, 0)); e2 = np.cross(EXH_AX, e1); e2 = -e2 / np.linalg.norm(e2)
    return e1, e2

def _exh_pt(th, r, s):
    e1, e2 = _exh_frame()
    th = np.asarray(th, float); s = np.broadcast_to(np.asarray(s, float), th.shape)
    return EXH_C0 + EXH_AX * s[..., None] + r * (np.cos(th)[..., None] * e1 + np.sin(th)[..., None] * e2)

def _exh_cross(th, r=0.20):
    """Axial station where the stack wall at angle th leaves the fuselage skin (0.345 if it never does)."""
    ss = np.linspace(-0.05, 0.345, 80); out = []
    for t in th:
        p = _exh_pt(np.full(len(ss), t), r, ss)
        above = np.array([p_[1] > _skin_ytop(p_[0], p_[2]) for p_ in p])
        out.append(ss[np.argmax(above)] if above.any() else 0.345)
    return np.array(out)


# ------------------------------------------------------------------ the caps
SHAFT_R = 0.019                      # tail-rotor drive shaft (runs on the deck / boom top under the shaft cover)

def _shaft_pt(z, h):
    """Point on the shaft-cover centreline: h above the deck skin at station z (the cover sweeps ftop - 0.006 .. +0.059)."""
    return np.array((0.0, float(ftop(z)) + h, z))

def _sheared_tube(a, b, r, seg, jag, seed, wall=0.0025, depth=0.02):
    """Thin-walled tube a -> b with a ragged sheared end at b: outer wall, bright torn rim, inner wall going dark."""
    g = np.random.default_rng(seed); a = np.asarray(a, float); b = np.asarray(b, float); t = b - a; L = np.linalg.norm(t); t /= L
    e1 = np.cross(t, (1.0, 0, 0)) if abs(t[0]) < 0.9 else np.cross(t, (0, 1.0, 0)); e1 /= np.linalg.norm(e1); e2 = np.cross(t, e1)
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False); rad = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    j = -jag * g.random(seg) ** 1.5
    A = a + r * rad; Bo = b + r * rad + np.outer(j, t); Bi = b + (r - wall) * rad + np.outer(j, t)
    Ci = b + (r - wall) * rad - t * depth
    return [(_strip(A, Bo, rad), "steel"), (_strip(Bo, Bi, np.tile(t, (seg, 1))), "alu"),
            (_strip(Bi, Ci, -rad), ("soot", 0.55)), (_poly(Ci, t), ("soot", 0.9))]

def _conduit_at(z):
    """Centre of the test-instrumentation conduit (test_exterior, LOD0 path) at boom station z."""
    pts = [(float(surf_x(z_, float(ftop(z_)) - 0.11, 1)) + 0.011, float(ftop(z_)) - 0.11, z_) for z_ in np.linspace(-2.80, -6.15, 9)]
    P = chaikin(np.array(pts), 1); o = np.argsort(P[:, 2])
    return np.array((float(np.interp(z, P[o, 2], P[o, 0])), float(np.interp(z, P[o, 2], P[o, 1])), z))

def _cap_boom(q, side):
    """Tail-boom joint (station Z_JOINT). 'Body' sits on the fuselage and reaches aft into the boom; 'Part' rides the boom and
    reaches forward into the fuselage. Everything follows the host section inset (fus_section), so it stays inside the skin.
    LOD0: torn skin petals (fuselage edge crumpled in, boom edge peeled out along the widening fuselage) with soot fading in from
    the tear and bare metal at the torn edge, primer inside; zinc-chromate bulkhead with a flanged central opening and four
    flanged lightening holes, a darker bay behind it; bent stringers past the tear; two snapped control cables with frayed ends;
    a cut wire bundle; the tail-rotor drive shaft (Body: stub on the deck with its coupling; Part: sheared section hanging out of
    the shaft cover) and the torn test-instrumentation conduit."""
    body = side == "Body"; s = -1.0 if body else 1.0; own = -s; seed = 11 if body else 23
    g = np.random.default_rng(seed + 100); spec = []
    if q == 1:       # closure only (LOD1 triangle budget): an 8-gon inside the skin, set back from the joint
        return [(_poly(_boom_ring(Z_JOINT + own * 0.02, 0.012, 4, 4), (0, 0, s)), ("soot", 0.6))]
    if q == 2:
        nl, nu = 7, 6; n = nl + nu; d = 0.010
        h, _, _ = _petals(n, 0.01, 0.035, seed, (2, 3))
        B = _boom_ring(Z_JOINT + own * 0.006, d, nl, nu)
        T = np.array([_boom_ring(Z_JOINT + s * h[i], d, nl, nu)[i] for i in range(n)])
        spec.append((_strip(B, T, _loop_normals(B, 2)), ("soot", np.r_[np.full(n, 0.15), np.full(n, 0.85)])))
        spec.append((_poly(_boom_ring(Z_JOINT + own * 0.03, d + 0.002, nl, nu), (0, 0, s)), "zc"))
        return spec
    nl, nu = 17, 13; n = nl + nu; d = 0.004; th = 0.0015
    R = lambda z, ins: _boom_ring(z, ins, nl, nu)
    # ---- torn skin petals
    h, pid, npk = _petals(n, 0.012, 0.085, seed)
    bnd = g.random(npk)
    curl = (0.004 + 0.032 * bnd ** 1.5) if body else np.where(bnd < 0.55, 0.0, 0.008 + 0.05 * (bnd - 0.55))
    us = (0.0, 0.5, 0.82, 1.0); rows = []
    for u in us:
        rows.append(np.array([R(Z_JOINT + (own * 0.006 if u == 0 else s * h[i] * u), d + curl[pid[i]] * u * u)[i] for i in range(n)]))
    O = [_loop_normals(r_, 2) for r_ in rows]
    pv = g.random(npk)[pid]
    soot = (0.08 + 0.12 * pv, 0.45 + 0.2 * pv, 0.85 + 0.12 * pv, 1.0)
    spec += _torn(rows, O, th, soot, inner_rows=(0, 3))
    # ---- bulkhead: liner from the web to the tear, web with a flanged central opening and lightening holes, dark bay behind
    zw = Z_JOINT + own * 0.03; W0 = R(zw, d + th)
    spec.append((_strip(W0, rows[0] - O[0] * th, -_loop_normals(W0, 2)), "zc"))
    c = W0.mean(0); Ir = c + (W0 - c) * 0.5; Ir[:, 2] = zw
    cells = (1, 8, 16, 23); covered = {i + k for i in cells for k in (0, 1)}
    P = np.vstack([W0, Ir]); tri = []
    for i in range(n):
        if i in covered: continue
        j = (i + 1) % n; tri += [(i, j, n + j), (i, n + j, n + i)]
    spec.append((_oriented(Mesh(P, np.zeros_like(P), np.zeros((2 * n, 2)), tri, "M"), (0, 0, s)), "zc"))
    for i0 in cells:
        poly = np.array([W0[i0], W0[i0 + 1], W0[i0 + 2], Ir[i0 + 2], Ir[i0 + 1], Ir[i0]])
        hc = poly.mean(0); rh = 0.30 * min(np.linalg.norm(W0[i0 + 1] - Ir[i0 + 1]), np.linalg.norm(W0[i0] - W0[i0 + 2]))
        A, Bh = _holed(poly, hc, rh, 8)
        spec.append((_strip(A, Bh, (0, 0, s)), "zc"))
        spec.append((_strip(Bh, Bh + (0, 0, own * 0.01), hc - Bh), "zc"))
    spec.append((_strip(Ir, Ir + (0, 0, own * 0.014), c - Ir), "zc"))
    zb = zw + own * 0.025; Lb = R(zb, d + 0.006)
    spec.append((_poly(Lb, (0, 0, s)), ("soot", 0.55 + 0.4 * g.random(n))))
    # ---- bent stringers past the tear
    for k_, i in enumerate(np.linspace(0, n, 9)[:-1].astype(int) + 1):
        ln = h[i] + 0.02 + 0.045 * g.random(); bend = 0.006 + 0.03 * g.random()
        p0 = R(zw + own * 0.002, d + 0.008)[i]; p1 = R(Z_JOINT + s * 0.01, d + 0.008)[i]
        p2 = R(Z_JOINT + s * ln, d + 0.008 + bend)[i]
        spec.append((_tb([p0, p1, p2], 0.0055, 4, caps=False), "zc" if k_ % 3 else "alu"))
    # ---- snapped control cables (frayed) and a cut wire bundle through the central opening
    cy = float(c[1])
    for k_, xc in enumerate((-0.05, 0.045)):
        L_ = 0.07 + 0.07 * g.random(); jx = (g.random() - 0.5) * 0.03
        path = [(xc, cy - 0.20, zb), (xc, cy - 0.205, Z_JOINT), (xc + jx * 0.5, cy - 0.215, Z_JOINT + s * L_ * 0.6),
                (xc + jx, cy - 0.235 - 0.02 * g.random(), Z_JOINT + s * L_)]
        spec.append((_tb(path, 0.0028, 5, caps=False), "steel"))
        spec.append((_fray(path[-1], np.subtract(path[-1], path[-2]), 0.0008, 4, 0.025, seed + k_), "steel"))
    for k_, (tx, dx) in enumerate((("wire_w", 0.0), ("wire_y", 0.008), ("wire_k", 0.016), ("wire_w", 0.024))):
        L_ = 0.05 + 0.09 * g.random(); xw = 0.06 + dx
        path = [(xw, cy + 0.15, zb), (xw, cy + 0.148, Z_JOINT + own * 0.01), (xw + 0.004, cy + 0.12, Z_JOINT + s * L_ * 0.5),
                (xw + 0.01 * (g.random() - 0.3), cy + 0.06 - 0.03 * g.random(), Z_JOINT + s * L_)]
        spec.append((_tb(path, 0.0032, 4, caps=False), tx))
    # ---- drive shaft and the test-instrumentation conduit
    if body:
        a = _shaft_pt(-2.625, -0.03); b = _shaft_pt(-2.76, 0.026)        # rises out of the deck fairing under the cover
        spec += _sheared_tube(a, b, SHAFT_R, 10, 0.012, seed + 7)
        t_ = (b - a) / np.linalg.norm(b - a); fc = a + t_ * 0.055
        spec.append((cyl(fc - t_ * 0.006, fc + t_ * 0.006, 0.027, 10), "steel"))     # coupling flange
        c0 = _conduit_at(-2.806); c1 = _conduit_at(-2.83); xs_ = float(surf_x(-2.806, c0[1], 1))
        p0 = np.array((xs_ - 0.012, c0[1], -2.806)); p1 = c1                # conduit pulled out of its skin gland, frayed
        spec.append((_tb([p0, p1], 0.0068, 6), "skin:tc_conduit"))
        spec.append((_fray(p1, c1 - c0, 0.0011, 4, 0.014, seed + 9, spread=0.2), "wire_y"))
    else:
        p0 = _shaft_pt(-2.84, 0.026); p1 = _shaft_pt(-2.73, 0.022); p2 = _shaft_pt(-2.685, -0.04)
        spec.append((_tb([p0, p1], SHAFT_R, 10, caps=False), "steel"))
        spec += _sheared_tube(p1, p2, SHAFT_R, 10, 0.014, seed + 7)
        for k_, (tx, dy) in enumerate((("wire_w", 0.003), ("wire_y", -0.002), ("wire_k", 0.0))):     # conduit wires torn out
            p0 = _conduit_at(-2.812 - 0.004 * k_) + (0, dy, 0)
            p1 = np.array((float(surf_x(-2.805, p0[1], 1)) - 0.035, p0[1] - 0.02 - 0.01 * k_, -2.802))
            spec.append((_tb([p0, p1], 0.0024, 4), tx))
    return spec

def _wing_ys(Lw, z):
    """Upper and lower y of a (y, z) airfoil loop at chord station z."""
    up = Lw[Lw[:, 0] > WING_Y]; lo = Lw[Lw[:, 0] <= WING_Y]
    ou, ol = np.argsort(up[:, 1]), np.argsort(lo[:, 1])
    return float(np.interp(z, up[ou, 1], up[ou, 0])), float(np.interp(z, lo[ol, 1], lo[ol, 0]))

def _wing_st(Lw, frac):
    zle, zte = Lw[:, 1].max(), Lw[:, 1].min(); z = zle - frac * (zle - zte); yt, yb = _wing_ys(Lw, z)
    return float(z), 0.5 * (yt + yb), yt - yb

def _cap_wing(q, sd, side):
    """Stub-wing root. 'Body' (stays on the fuselage, inside the wing root): torn root skin, zinc-chromate root frame with its
    doubler, the forged front and rear attach fittings with clevis lugs (one bolt sheared), the armament-harness receptacle with
    a frayed cable stub. 'Part' (rides the wing, inside the fuselage): upper and lower skin petals peeled open round the root
    rib, front and rear spar stubs with root lugs (one bolt sheared), the harness torn out at the root, dangling with its
    cannon plug."""
    body = side == "Body"; seed = (31 if body else 47) + (sd > 0); g = np.random.default_rng(seed + 100)
    X = lambda x: sd * x; spec = []
    if q == 1:       # closure only (LOD1 triangle budget): a quad inside the root
        L = _wing_offset(_wing_loop(0.44 if body else 0.36, 24), -0.008 if body else 0.004)
        idx = [int(np.argmax(L[:, 1])), int(np.argmax(L[:, 0])), int(np.argmin(L[:, 1])), int(np.argmin(L[:, 0]))]
        L = L[idx]
        x = np.array([abs(_skin_x(z, y, sd)) + 0.003 for y, z in L]) if body else np.full(4, 0.3575)
        return [(_poly(np.c_[X(x), L], (sd if body else -sd, 0, 0)), "zc")]
    n = Lq(q, 30, 22, 12)
    if body:
        d = 0.004; L = _sub_loop(_wing_offset(_wing_loop(0.44, n), -d), 2)
        xs = np.array([abs(_skin_x(z, y, sd)) for y, z in L])
    else:
        L = _sub_loop(_wing_offset(_wing_loop(0.40, n), 0.003), 2)
        xs = np.array([abs(_skin_x(z, y, sd)) for y, z in L])
    m = len(L)
    if q == 2:
        h, _, _ = _petals(m, 0.008, 0.03, seed, (2, 3))
        B = np.c_[X(xs - 0.008 if body else xs - 0.004), L]; T = np.c_[X(xs + h if body else np.maximum(xs - 0.004 - h, 0.37)), L]
        spec.append((_strip(B, T, _loop_normals(B, 0)), ("soot", np.r_[np.full(m, 0.15), np.full(m, 0.85)])))
        if body: spec.append((_poly(_sub_loop(np.c_[X(xs + 0.003), _wing_offset(L, -0.002)], 1), (sd, 0, 0)), "zc"))
        else: spec.append((_poly(np.c_[np.full(m, X(0.3575)), L], (-sd, 0, 0)), "zc"))
        return spec
    # ---- torn skin petals
    h, pid, npk = _petals(m, 0.008 if body else 0.01, 0.05 if body else 0.065, seed, (2, 4))
    pe = g.random(npk)[pid]; up = L[:, 0] > WING_Y
    rows = []
    for u in (0.0, 0.62, 1.0):
        yz = L.copy()
        if body:
            xr = xs - 0.008 if u == 0 else xs + h * u
            yz[:, 0] = WING_Y + (yz[:, 0] - WING_Y) * (1 - 0.45 * pe * u * u)            # crumpled in toward the chord plane
        else:
            xr = xs - 0.004 if u == 0 else np.maximum(xs - 0.004 - h * u, 0.37)
            yz[:, 0] += np.where(up, 1, -1) * np.where(pe > 0.35, 0.03 * (pe - 0.35), 0.0) * u * u   # upper peeled up, lower down
        rows.append(np.c_[X(xr), yz])
    O = [_loop_normals(r_, 0) for r_ in rows]
    spec += _torn(rows, O, 0.0012, (0.1 + 0.12 * pe, 0.6 + 0.3 * pe, 1.0), inner_rows=(0, 2))
    Lw = _wing_loop(0.44 if body else 0.40, n)
    if body:
        # ---- root frame (zinc chromate) with a doubler ring, attach fittings, harness receptacle
        Lp = _wing_offset(L, -0.0025); xp = xs + 0.003
        F = np.c_[X(xp), Lp]; cF = F.mean(0)
        Fi = cF + (F - cF) * np.array((1.0, 0.72, 0.86)); Fi[:, 0] = X(xp + 0.003)
        spec.append((_strip(F, Fi, (sd, 0, 0)), "zc"))
        spec.append((_fan(Fi, cF + (X(0.003) * 1.0, 0, 0), (sd, 0, 0)), "zc"))
        for frac, sheared in ((0.25, True), (0.62, False)):
            z, yc, tk = _wing_st(Lw, frac); x0 = abs(_skin_x(z, yc, sd))
            spec.append((_bar((X(x0 - 0.004), yc, z), (X(x0 + 0.02), yc, z), (0, 1, 0), 0.06, 0.6 * tk), "alu"))
            for dy in (-0.021, 0.021):
                spec.append((_bar((X(x0 + 0.018), yc + dy, z), (X(x0 + 0.052), yc + dy, z), (0, 1, 0), 0.042, 0.009), "alu"))
            spec.append((cyl((X(x0 + 0.038), yc - 0.031, z), (X(x0 + 0.038), yc + (0.008 if sheared else 0.031), z), 0.0075, 6), "steel"))
        z, yc, tk = _wing_st(Lw, 0.44); yh = yc - 0.006; x0 = abs(_skin_x(z, yh, sd))
        spec.append((cyl((X(x0 - 0.004), yh, z), (X(x0 + 0.022), yh, z), 0.016, 10), "cannon"))
        cab = np.array([(X(x0 + 0.02), yh, z), (X(x0 + 0.034), yh - 0.004, z + 0.003), (X(x0 + 0.047), yh - 0.012, z + 0.006)])
        spec.append((_tb(cab, 0.0085, 6), "wire_k"))
        spec.append((_fray(cab[-1], cab[-1] - cab[-2], 0.0012, 3, 0.022, seed + 5), "wire_w"))
        spec.append((_fray(cab[-1], cab[-1] - cab[-2], 0.0012, 2, 0.018, seed + 6), "wire_y"))
    else:
        # ---- root rib, spar stubs with root lugs, harness torn out and dangling
        Le = _sub_loop(_wing_offset(_wing_loop(0.36, n), 0.004), 2)
        spec.append((_fan(np.c_[np.full(len(Le), X(0.3575)), Le], np.r_[X(0.3545), Le.mean(0)], (-sd, 0, 0)), "zc"))
        for frac, sheared in ((0.25, False), (0.62, True)):
            z, yc, tk = _wing_st(Lw, frac); xe = 0.335 - 0.02 * g.random(); tl = (g.random() - 0.5) * 0.02
            spec.append((_bar((X(0.40), yc, z), (X(xe), yc + tl, z + 0.5 * tl), (0, 1, 0), 0.008, 0.7 * tk), "alu"))
            for dy in (-0.02, 0.02):
                spec.append((_bar((X(xe + 0.012), yc + tl + dy, z), (X(xe - 0.03), yc + tl + dy, z), (0, 1, 0), 0.04, 0.009), "alu"))
            spec.append((cyl((X(xe - 0.016), yc + tl - 0.03, z), (X(xe - 0.016), yc + tl + (0.008 if sheared else 0.03), z), 0.0075, 6), "steel"))
        z, yc, tk = _wing_st(Lw, 0.44); yh = yc - 0.006
        cab = np.array([(X(0.43), yh, z), (X(0.352), yh - 0.004, z + 0.004), (X(0.328), yh - 0.04, z + 0.012),
                        (X(0.318), yh - 0.10, z + 0.02), (X(0.316), yh - 0.15, z + 0.016)])
        spec.append((_tb(cab, 0.0092, 6), "wire_k"))
        tdir = cab[-1] - cab[-2]; tdir /= np.linalg.norm(tdir)
        spec.append((cyl(cab[-1] - tdir * 0.004, cab[-1] + tdir * 0.022, 0.0125, 8, r1=0.0145), "cannon"))     # backshell
        spec.append((cyl(cab[-1] + tdir * 0.022, cab[-1] + tdir * 0.05, 0.0165, 10), "cannon"))                 # torn-off plug
    return spec

def _cap_exhaust(q, side):
    """LOD1: none (triangle budget). 'Body': ragged stub of the stack wall standing out of the deck (inside the wall annulus 0.186-0.215 of the intact stack).
    'Part': ragged extension of the stack root below the flange (inside the fuselage), closing the open wall annulus."""
    n = Lq(q, 24, 10, 10); th = np.linspace(0, 2 * math.pi, n, endpoint=False); seed = 61 if side == "Body" else 67
    spec = []
    if side == "Body":
        ro, ri = 0.2085, 0.1915
        sc = _exh_cross(th); h = _jag(n, 0.008, Lq(q, 0.045, 0.035, 0.02), seed)
        s0 = np.maximum(sc - 0.025, -0.045); s1 = np.minimum(sc + h, 0.29)
        B = _exh_pt(th, ro, s0); T = _exh_pt(th, ro, s1); O = (B - EXH_C0) - np.outer((B - EXH_C0) @ EXH_AX, EXH_AX)
        O /= np.linalg.norm(O, axis=1, keepdims=True)
        lip = _lip(B, T, O, ro - ri, edge=q == 0, inner=q == 0)
    else:
        ro, ri = 0.205, 0.1855
        h = _jag(n, 0.006, Lq(q, 0.032, 0.025, 0.015), seed)
        B = _exh_pt(th, ro, np.full(n, EXH_S0)); T = _exh_pt(th, ro, EXH_S0 - h)
        O = (B - EXH_C0) - np.outer((B - EXH_C0) @ EXH_AX, EXH_AX); O /= np.linalg.norm(O, axis=1, keepdims=True)
        lip = _lip(B, T, O, ro - ri, edge=True, inner=q == 0)
    spec.append((lip["outer"], "skin:exhaust"))
    if "inner" in lip: spec.append((lip["inner"], ("soot", 0.92)))
    if "edge" in lip: spec.append((lip["edge"], "skin:exhaust"))          # heat-blued bare metal at the torn ring
    return spec


# ------------------------------------------------------------------ oil-cooler grille: seated on the deck, its caps
GRILLE_PARTS = ("grille_frame", "grille_louvre", "grille_floor")
GRILLE_W, GRILLE_D = 0.20, 0.30      # half width / half length of the grille box (engine())

def _grille_frame():
    """Grille-local frame: origin on the deck skin at the panel centre, tilted to the deck slope (chord over the box length)."""
    if "gframe" not in _CACHE:
        zg = COWL_Z; yg = float(ftop(zg)); a = math.atan((float(ftop(zg + GRILLE_D)) - float(ftop(zg - GRILLE_D))) / (2 * GRILLE_D))
        _CACHE["gframe"] = (zg, yg, a)
    return _CACHE["gframe"]

def _gl2w(xl, yl, zl):
    zg, yg, a = _grille_frame(); c, s = math.cos(a), math.sin(a)
    return np.array((xl, yg + yl * c + zl * s, zg - yl * s + zl * c))

def _arch(z):
    """Upper arch of the fuselage section at station z, sorted by x (cached)."""
    k = round(float(z), 4); C = _CACHE.setdefault("arch", {})
    if k not in C:
        nl = 201; u = fus_section(k, nl, 151)[nl - 1:]; o = np.argsort(u[:, 0]); C[k] = (u[o, 0], u[o, 1])
    return C[k]

def _deck_y(x, z):
    z0 = math.floor(z * 1e4) / 1e4; z1 = z0 + 1e-4; f = (z - z0) / 1e-4
    a0, a1 = _arch(z0), _arch(z1)
    return (1 - f) * float(np.interp(x, *a0)) + f * float(np.interp(x, *a1))

def _deck(xl, zl, h=0.0):
    """World point on the deck skin under grille-local (xl, zl), h above the skin."""
    zg, yg, a = _grille_frame(); c, s = math.cos(a), math.sin(a); yl = 0.0
    for _ in range(4):
        p = _gl2w(xl, yl, zl); yl = (_deck_y(xl, p[2]) - yg - zl * s) / c
    p = _gl2w(xl, yl, zl); p[1] = _deck_y(xl, p[2]) + h
    return p

def seat_grille(m):
    """engine() builds the grille box level on the sloped deck (rear ~8 cm proud, front buried): tilt it onto the deck about its
    centre on the skin and deepen its buried bottom so the side walls reach the cambered deck everywhere. Applied after UV
    mapping, so the atlas layout is unchanged."""
    zg, yg, a = _grille_frame(); c, s = math.cos(a), math.sin(a); m = m.copy(); m.P = seat_pts(m.P)
    N = m.N; m.N = np.c_[N[:, 0], N[:, 1] * c + N[:, 2] * s, -N[:, 1] * s + N[:, 2] * c]
    return m

def seat_pts(P):
    zg, yg, a = _grille_frame(); c, s = math.cos(a), math.sin(a)
    L = np.asarray(P, float) - (0.0, yg, zg); L[:, 1] = np.where(L[:, 1] < 0, L[:, 1] * 1.7, L[:, 1])
    return np.c_[L[:, 0], yg + L[:, 1] * c + L[:, 2] * s, zg - L[:, 1] * s + L[:, 2] * c]

def _rect_loop(w, d, nx, nz):
    """Closed CCW (seen from above) loop round a w x d half-size rectangle in grille-local (x, z), with outward normals."""
    P, N = [], []
    for (x0, z0, x1, z1, nn, k) in ((w, -d, w, d, (1, 0), nz), (w, d, -w, d, (0, 1), nx), (-w, d, -w, -d, (-1, 0), nz), (-w, -d, w, -d, (0, -1), nx)):
        for t in np.linspace(0, 1, k + 1)[:-1]:
            P.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t)); N.append(nn)
    P = np.array(P, float); N = np.array(N, float)
    cor = (np.abs(np.abs(P[:, 0]) - w) < 1e-9) & (np.abs(np.abs(P[:, 1]) - d) < 1e-9)
    N[cor] = np.sign(P[cor]) / math.sqrt(2)
    return P, N

def grille_flange(q):
    """Base flange of the seated grille panel: a 24 mm rim lying on the cambered deck all round the box (none at LOD1, budget)."""
    if q == 1 or q >= 3: return []
    nx, nz = Lq(q, 4, 1, 1), Lq(q, 6, 1, 1)
    P, N = _rect_loop(GRILLE_W - 0.0015, GRILLE_D - 0.0015, nx, nz)
    In = np.array([_deck(x, z, 0.005) for x, z in P])
    Q = P + N * 0.024; Out = np.array([_deck(x, z, 0.003) for x, z in Q]); Bot = np.array([_deck(x, z, -0.002) for x, z in Q])
    up = np.tile((0.0, 1.0, 0.0), (len(P), 1))
    ms = [_strip(In, Out, up)]
    if q == 0:
        o3 = np.array([_gl2w(nx_, 0, nz_) - _gl2w(0, 0, 0) for nx_, nz_ in N])
        ms.append(_strip(Out, Bot, o3))
    return [_skin_uv(m, "grille_frame") for m in ms]

def _cap_cowl(q, side):
    """Oil-cooler grille panel (seated on the deck). 'Body' (deck, inside the panel box and under its flange): scorched paint
    fading out to the flange line, a torn opening with its skin bent up round it (bare-metal edges, primer inside), a glimpse of
    the engine-bay top through it (dark bay, a frame and two pipes), the deck mounting rails with torn fastener holes and the
    ripped-off flange tabs still bolted to them. 'Part' (under the panel): flange strips torn off and bent down, bolt shanks
    sticking out of the flange. LOD1: none (budget); LOD2: the scorched patch only."""
    body = side == "Body"; g = np.random.default_rng(71 if body else 73); spec = []
    if q == 1: return spec
    hc = np.array((0.0, -0.02))
    if body:
        K = Lq(q, 16, 8, 8); ang = np.linspace(-math.pi, math.pi, K, endpoint=False) + 0.05
        dirs = np.c_[np.cos(ang), np.sin(ang)]
        jag = 0.72 + 0.28 * g.random(K)
        r0 = hc + dirs * np.c_[0.10 * jag, 0.15 * jag]
        def to_rect(dv):   # ray from hc to the flange outline (box + 22 mm)
            tx = (GRILLE_W + 0.022 - np.sign(dv[0]) * hc[0]) / max(abs(dv[0]), 1e-9)
            tz = (GRILLE_D + 0.022 - np.sign(dv[1]) * hc[1]) / max(abs(dv[1]), 1e-9)
            return hc + dv * min(tx, tz)
        r2 = np.array([to_rect(dv) for dv in dirs]); r1 = r0 + (r2 - r0) * (0.35 + 0.15 * g.random((K, 1)))
        R0 = np.array([_deck(x, z, 0.0016) for x, z in r0]); R1 = np.array([_deck(x, z, 0.0012) for x, z in r1])
        R2 = np.array([_deck(x, z, 0.0012) for x, z in r2]); up = np.tile((0.0, 1.0, 0.0), (K, 1))
        if q == 2:
            spec.append((_fan(R1, _deck(*hc, 0.0014), (0, 1, 0)), ("soot", 0.85)))
            return spec
        spec.append((_strip(R0, R1, up), ("soot", np.r_[np.full(K, 1.0), np.full(K, 0.55)])))
        spec.append((_strip(R1, R2, up), ("soot", np.r_[np.full(K, 0.55), np.full(K, 0.0)])))
        # torn opening: skin bent up and in round it
        pk = g.random(K); inn = 0.006 + 0.014 * pk; hh = 0.007 + 0.012 * pk
        rm = r0 - dirs * (inn * 0.45)[:, None]; rt = r0 - dirs * inn[:, None]
        Rm = np.array([_deck(x, z, 0.0016 + 0.55 * h_) for (x, z), h_ in zip(rm, hh)])
        Rt = np.array([_deck(x, z, 0.0016 + h_) for (x, z), h_ in zip(rt, hh)])
        o_ = lambda Pp: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))((Pp - _deck(*hc)) * (1, 0, 1) + (0, 0.35, 0))
        rows = [R0, Rm, Rt]; O = [o_(r_) for r_ in rows]
        spec += _torn(rows, O, 0.0012, (0.95, 1.0, 1.0))
        # the bay under it: dark floor, a frame across, two pipes
        spec.append((_fan(R0 - (0, 0.0006, 0), _deck(*hc, 0.001), (0, 1, 0)), "grey"))
        zf = hc[1] - 0.05
        spec.append((_bar(_deck(-0.085, zf, 0.004), _deck(0.0, zf, 0.005), (0, 1, 0), 0.018, 0.010), "zc"))
        spec.append((_bar(_deck(0.0, zf, 0.005), _deck(0.085, zf, 0.004), (0, 1, 0), 0.018, 0.010), "zc"))
        for xp_, rp, tx in ((-0.035, 0.011, "steel"), (0.042, 0.008, "alu")):
            spec.append((cyl(_deck(xp_, hc[1] - 0.10, 0.003), _deck(xp_, hc[1] + 0.085, 0.003), rp, 8), tx))
        # mounting rails inside the box walls, torn fastener holes, ripped flange tabs
        wr, dr = GRILLE_W - 0.017, GRILLE_D - 0.017
        segs = [((wr, -dr), (wr, dr)), ((-wr, -dr), (-wr, dr)), ((-wr, dr), (0, dr)), ((0, dr), (wr, dr)), ((-wr, -dr), (0, -dr)), ((0, -dr), (wr, -dr))]
        for a_, b_ in segs:
            spec.append((_bar(_deck(*a_, 0.004), _deck(*b_, 0.004), (0, 1, 0), 0.016, 0.009), "zc"))
        holes = [(wr, -0.2), (wr, 0.0), (wr, 0.2), (-wr, -0.1), (-wr, 0.1), (-0.1, dr), (0.1, dr), (0.0, -dr)]
        for k_, (x_, z_) in enumerate(holes):
            c3 = _deck(x_, z_, 0.0094); rr = 0.0032 + 0.0015 * g.random()
            ring = np.array([c3 + rr * np.array((math.cos(t), 0, math.sin(t))) for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)])
            spec.append((_poly(ring, (0, 1, 0)), ("soot", 1.0)))
            if k_ % 2 == 0:      # a ripped-off flange tab still under the fastener, bent up
                c4 = _deck(x_, z_, 0.009); dv = np.array((-np.sign(x_) if abs(x_) > 0.15 else 0.0, 0.0, -np.sign(z_) if abs(x_) <= 0.15 else 0.0))
                tip = c4 + dv * (0.008 + 0.008 * g.random()) + (0, 0.008 + 0.005 * g.random(), 0)
                spec.append((_bar(c4, tip, (0, 1, 0), 0.018, 0.0016), "alu"))
    else:
        if q == 2: return spec
        # flange strips torn off and bent down under the panel, bolt shanks out of the flange
        for k_, (x_, z_) in enumerate(((GRILLE_W - 0.02, -0.18), (GRILLE_W - 0.02, 0.12), (-GRILLE_W + 0.02, -0.05),
                                       (-GRILLE_W + 0.02, 0.2), (0.08, GRILLE_D - 0.02), (-0.1, -GRILLE_D + 0.02))):
            a3 = _gl2w(x_, -0.050, z_); dv = np.array((np.sign(x_) * 0.4 if abs(x_) > 0.15 else 0.0, -1.0, np.sign(z_) * 0.4 if abs(x_) <= 0.15 else 0.0))
            b3 = a3 + dv / np.linalg.norm(dv) * (0.025 + 0.02 * g.random())
            spec.append((_bar(a3, b3, (1, 0, 0) if abs(x_) <= 0.15 else (0, 0, 1), 0.03, 0.0018), "alu"))
        for x_, z_ in ((GRILLE_W + 0.012, -0.2), (GRILLE_W + 0.012, 0.05), (-GRILLE_W - 0.012, -0.05), (-GRILLE_W - 0.012, 0.2),
                       (0.0, GRILLE_D + 0.012), (0.1, -GRILLE_D - 0.012)):
            top = _deck(x_, z_, -0.0025); spec.append((cyl(top, top - (0, 0.022, 0), 0.004, 6), "steel"))
    return spec

def break_caps(q):
    """Hidden break caps for LOD q (LOD3: none; LOD1: boom and wing closures only, triangle budget; LOD2 simple; LOD0 full)."""
    if q >= 3: return []
    piv = break_pivots(); out = []
    for part, fn in (("TailBoom", lambda sd: _cap_boom(q, sd)), ("StubWing_L", lambda sd: _cap_wing(q, 1, sd)),
                     ("StubWing_R", lambda sd: _cap_wing(q, -1, sd)), ("Exhaust", lambda sd: _cap_exhaust(q, sd) if q != 1 else []),
                     ("EngineCowl", lambda sd: _cap_cowl(q, sd))):
        for sd in ("Body", "Part"):
            nd = f"BreakCap_{part}_{sd}"
            for m in _cap_meshes(fn(sd), nd): m.pivot = piv[nd]; out.append(m)
    return out

BREAK_PARENTS = {"TailRotor": "TailBoom", "Elevator": "TailBoom",
                 **{f"BreakCap_{k}_Part": k for k in BREAK_PARTS}}


# =================================================================== texture baking helpers (metres)
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_N = "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
FONT_STENCIL = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
if not os.path.exists(FONT): FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not os.path.exists(FONT_N): FONT_N = FONT
if not os.path.exists(FONT_R): FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761 + 1013904223)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)

def vnoise(P, f, seed=0, aniso=(1.0, 1.0, 1.0)):
    X = P * (f * np.asarray(aniso, float)); i = np.floor(X).astype(np.int64); t = X - i; t = t * t * (3 - 2 * t)
    acc = np.zeros(len(P))
    for dx in (0, 1):
        wx = t[:, 0] if dx else 1 - t[:, 0]
        for dy in (0, 1):
            wy = t[:, 1] if dy else 1 - t[:, 1]
            for dz in (0, 1):
                wz = t[:, 2] if dz else 1 - t[:, 2]
                acc += wx * wy * wz * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return acc * 2 - 1

def fbm(P, f, octaves=4, seed=0, aniso=(1.0, 1.0, 1.0), gain=0.5):
    acc = np.zeros(len(P)); amp = 1.0; tot = 0.0
    for o in range(octaves):
        acc += amp * vnoise(P, f * 2 ** o, seed + 17 * o, aniso); tot += amp; amp *= gain
    return acc / tot

def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def _raster(items, W, H):
    """Rasterise canonical parts (UVs in px) into the atlas: position, normal, part id, island id per texel."""
    FP = np.zeros((H, W, 3), np.float32); FN = np.zeros((H, W, 3), np.float32); FG = np.zeros((H, W, 3), np.float32)
    PID = np.full((H, W), -1, np.int32); ISL = np.full((H, W), -1, np.int32); Q = np.full((H, W), -9.0, np.float32)
    isl_ids = {}
    for pid, it in enumerate(items):
        m = uv_mesh(it, px=True)
        for sm in m.groups:
            iid = isl_ids.setdefault((pid, sm.isl), len(isl_ids))
            UV, PP, NN = sm.UV, sm.P, sm.N
            T3 = UV[sm.I]
            x0s = np.maximum(np.floor(T3[:, :, 0].min(1) - 1).astype(int), 0); x1s = np.minimum(np.ceil(T3[:, :, 0].max(1) + 1).astype(int), W)
            y0s = np.maximum(np.floor(T3[:, :, 1].min(1) - 1).astype(int), 0); y1s = np.minimum(np.ceil(T3[:, :, 1].max(1) + 1).astype(int), H)
            for ti, tri in enumerate(sm.I):
                x0, x1, y0, y1 = x0s[ti], x1s[ti], y0s[ti], y1s[ti]
                if x1 <= x0 or y1 <= y0: continue
                uv = T3[ti]
                v0 = uv[1] - uv[0]; v1 = uv[2] - uv[0]; den = v0[0] * v1[1] - v1[0] * v0[1]
                if abs(den) < 1e-9: continue
                X, Y = np.meshgrid(np.arange(x0, x1) + 0.5 - uv[0, 0], np.arange(y0, y1) + 0.5 - uv[0, 1])
                b1 = (X * v1[1] - v1[0] * Y) / den; b2 = (v0[0] * Y - X * v0[1]) / den; b0 = 1 - b1 - b2
                g0 = np.linalg.norm(v1 - v0) / abs(den); g1 = np.linalg.norm(v1) / abs(den); g2 = np.linalg.norm(v0) / abs(den)
                qd = np.minimum(np.minimum(b0 / g0, b1 / g1), b2 / g2)
                sub = Q[y0:y1, x0:x1]; win = (qd > -0.75) & (qd > sub)
                if not win.any(): continue
                bb = np.clip(np.dstack([b0, b1, b2]), 0, 1); bb /= bb.sum(2, keepdims=True)
                p = bb @ PP[tri]; n = bb @ NN[tri]
                clash = win & (qd > 0.5) & (sub > 0.5) & (np.linalg.norm(FP[y0:y1, x0:x1] - p, axis=2) > 0.01)
                if clash.any(): _CACHE.setdefault("clash", {}).setdefault(it.part, 0); _CACHE["clash"][it.part] += int(clash.sum())
                tp = PP[tri]; g = np.cross(tp[1] - tp[0], tp[2] - tp[0]); g = g / (np.linalg.norm(g) + 1e-12)
                if np.dot(g, NN[tri].sum(0)) < 0: g = -g
                FP[y0:y1, x0:x1][win] = p[win]; FN[y0:y1, x0:x1][win] = n[win]; FG[y0:y1, x0:x1][win] = g
                PID[y0:y1, x0:x1][win] = pid; ISL[y0:y1, x0:x1][win] = iid; sub[win] = qd[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    _CACHE["FG"] = FG
    return FP, FN, PID, ISL

def _curv(FP, FN, ISL):
    acc = np.zeros(ISL.shape, np.float32); cnt = np.zeros(ISL.shape, np.float32)
    for ax in (0, 1):
        for sh in (1, -1):
            In = np.roll(ISL, -sh, ax); ok = (ISL >= 0) & (In == ISL)
            dP = np.roll(FP, -sh, ax) - FP; dN = np.roll(FN, -sh, ax) - FN
            k = (dN * dP).sum(2) / np.maximum((dP * dP).sum(2), 1e-10)
            acc += np.where(ok, k, 0); cnt += ok
    k = acc / np.maximum(cnt, 1)
    for _ in range(2):
        s_ = k.copy(); c = np.ones_like(k)
        for ax in (0, 1):
            for sh in (1, -1):
                ok = (np.roll(ISL, -sh, ax) == ISL) & (ISL >= 0)
                s_ += np.where(ok, np.roll(k, -sh, ax), 0); c += ok
        k = s_ / c
    return k

def _dilate(img, valid, iters=8):
    img = img.copy(); v = valid.copy()
    for _ in range(iters):
        acc = np.zeros_like(img); c = np.zeros(v.shape, np.float32)
        for ax in (0, 1):
            for sh in (1, -1):
                vs = np.roll(v, sh, ax); acc += np.where(vs[..., None], np.roll(img, sh, ax), 0); c += vs
        new = (~v) & (c > 0)
        img[new] = acc[new] / c[new][:, None]; v = v | new
    if (~v).any(): img[~v] = img[v].mean(0)
    return img

def _nmap_from_height(Hmm, valid, ISL, px_mm):
    h = _dilate(Hmm[..., None], valid, 4)[..., 0]
    gx = np.zeros_like(h); gy = np.zeros_like(h)
    for ax, g in ((1, gx), (0, gy)):
        hp, hm = np.roll(h, -1, ax), np.roll(h, 1, ax)
        ip, im = np.roll(ISL, -1, ax), np.roll(ISL, 1, ax)
        okp, okm = ip == ISL, im == ISL
        d = np.where(okp & okm, (hp - hm) * 0.5, np.where(okp, hp - h, np.where(okm, h - hm, 0)))
        g[:] = d / px_mm
    n = np.dstack([-gx, gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5

def _text_img(lines, size_px, track=0, font=FONT, align="c"):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(font, size_px)
    adv = lambda ch: (f.getbbox(ch)[2] if ch != " " else f.getbbox("n")[2]) + track
    ws = [sum(adv(ch) for ch in l) for l in lines]          # the same per-glyph advance the drawing loop uses (no overrun)
    W = max(ws) + size_px // 2; Hh = int(len(lines) * size_px * 1.3 + size_px * 0.3)
    im = Image.new("L", (W, Hh), 0); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = (W - ws[i]) / 2 if align == "c" else size_px * 0.25; y = size_px * 0.15 + i * size_px * 1.3
        for ch in l:
            d.text((x, y), ch, fill=255, font=f); x += (f.getbbox(ch)[2] if ch != " " else f.getbbox("n")[2]) + track
    return np.asarray(im, np.float32) / 255.0

def _sample(img, u, v):
    Hh, Ww = img.shape[:2]; x = u * Ww - 0.5; y = v * Hh - 0.5
    ok = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    x0 = np.clip(np.floor(x).astype(int), 0, Ww - 1); y0 = np.clip(np.floor(y).astype(int), 0, Hh - 1)
    x1 = np.clip(x0 + 1, 0, Ww - 1); y1 = np.clip(y0 + 1, 0, Hh - 1); fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
    if img.ndim == 3: fx, fy, ok = fx[:, None], fy[:, None], ok[:, None]
    r = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(ok, r, 0)

def _stamp(P, N, img, c, au, av, su, sv, nax, nmin=0.4):
    """Project an image onto texels: centre c, image right = au, image down = av, size su x sv (m), only where N.nax > nmin."""
    d = P - np.asarray(c, float)
    u = d @ np.asarray(au, float) / su + 0.5; v = d @ np.asarray(av, float) / sv + 0.5
    m = _sample(img, u, v)
    w = (N @ np.asarray(nax, float) > nmin)
    return m * (w[:, None] if m.ndim == 2 else w)

def _text_stamp(P, N, lines, c, au, av, height, nax, font=FONT, track=0, nmin=0.4, fit=None, tag=None):
    """Stencil text onto texels. fit=(w, h) m: the panel / label the text sits on (centred on c); the ink is cropped
    and scaled down if needed so it keeps >= 4 mm from every side of it, and the clearance is logged in _AUDIT."""
    img = _text_img(lines, 96, track, font)
    if fit is not None:
        ys_, xs_ = np.nonzero(img > 0.05)
        img = img[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
    sv = height * img.shape[0] / 96 / 1.0; su = sv * img.shape[1] / img.shape[0]
    if fit is not None:
        k = min(1.0, (fit[0] - 0.008) / su, (fit[1] - 0.008) / sv); su *= k; sv *= k
        _AUDIT.append((tag or lines[0], min(fit[0] - su, fit[1] - sv) / 2 * 1000.0))
    return _stamp(P, N, img, c, au, av, su, sv, nax, nmin)

def _insignia(px=512):
    """US national insignia (star and bar), full colour: RGB + alpha."""
    from PIL import Image, ImageDraw
    W, H = px * 2, px
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    blue, white, red = (20, 30, 78, 255), (236, 234, 226, 255), (170, 28, 30, 255)
    cx, cy, R = W / 2, H / 2, H * 0.48
    bw, bh = R * 2.0, R * 0.5      # bar: total width 2R beyond the disc each side (1 R), height 0.5 R
    d.rectangle([cx - 2 * R, cy - bh / 2 - R * 0.06, cx + 2 * R, cy + bh / 2 + R * 0.06], fill=blue)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=blue)
    d.rectangle([cx - 2 * R + R * 0.06, cy - bh / 2, cx + 2 * R - R * 0.06, cy + bh / 2], fill=white)
    d.rectangle([cx - 2 * R + R * 0.06, cy - bh / 6, cx + 2 * R - R * 0.06, cy + bh / 6], fill=red)
    d.ellipse([cx - R * 0.94, cy - R * 0.94, cx + R * 0.94, cy + R * 0.94], fill=blue)
    pts = []
    for k in range(10):
        r = R * 0.94 if k % 2 == 0 else R * 0.94 * 0.382
        a = -math.pi / 2 + k * math.pi / 5; pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    d.polygon(pts, fill=white)
    a = np.asarray(im, np.float32) / 255.0
    return a

def _photo_target(px=256):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (px, px), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = px / 2; r = px * 0.48
    d.ellipse([c - r, c - r, c + r, c + r], fill=(235, 233, 225, 255))
    d.pieslice([c - r, c - r, c + r, c + r], 0, 90, fill=(18, 18, 18, 255)); d.pieslice([c - r, c - r, c + r, c + r], 180, 270, fill=(18, 18, 18, 255))
    d.ellipse([c - r, c - r, c + r, c + r], outline=(18, 18, 18, 255), width=max(2, px // 40))
    return np.asarray(im, np.float32) / 255.0

def _img_scatter(valid, n, rad_px, seed, weight=None):
    rng = np.random.default_rng(seed); H_, W_ = valid.shape
    ys, xs = np.nonzero(valid)
    if weight is not None:
        w = weight[ys, xs].astype(np.float64) + 1e-6; w /= w.sum(); pick = rng.choice(len(ys), n, p=w)
    else: pick = rng.integers(0, len(ys), n)
    out = np.zeros(valid.shape, np.float32)
    for k in pick:
        r = rad_px * rng.uniform(0.4, 1.0); R = int(r * 2.5) + 1; cy, cx = ys[k], xs[k]
        y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, H_), max(cx - R, 0), min(cx + R + 1, W_)
        yy, xx = np.mgrid[y0:y1, x0:x1]; e = rng.uniform(0.6, 1.0)
        g = np.exp(-(((xx - cx) * e) ** 2 + ((yy - cy) / e) ** 2) / (2 * (r * 0.55) ** 2)) * rng.uniform(0.4, 1.0)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], g)
    return out

def srgb(*c): return np.array(c, float) / 255.0


# =================================================================== exterior paint scheme (3D definitions)
FRAMES_Z = [4.18, 3.36, 0.86, 0.22, -0.30, -1.40, -2.52, -2.95, -3.9, -4.95, -6.0, -6.9, -7.75]
DOORS = [  # (side, z0, z1, y0, y1, kind)  kind: n normal, r replaced (unfaded OD), b bare aluminium, p primer-edged
    (1, 3.45, 3.86, 0.93, 1.30, "n"), (1, 0.98, 1.72, 0.80, 1.22, "r"), (1, -1.25, -0.55, 0.80, 1.25, "n"),
    (1, -0.20, 0.42, 2.08, 2.72, "n"), (1, -2.30, -1.18, 2.06, 2.72, "r"), (1, -3.70, -3.20, 1.08, 1.44, "n"),
    (-1, 3.45, 3.86, 0.93, 1.30, "p"), (-1, 2.25, 2.95, 0.80, 1.25, "n"), (-1, -1.25, -0.55, 0.80, 1.25, "b"),
    (-1, -0.20, 0.42, 2.08, 2.72, "n"), (-1, -2.30, -1.18, 2.06, 2.72, "r"), (-1, -2.95, -2.50, 0.86, 1.20, "b")]
TARGETS = [(1, 3.98, 1.10, 0.075), (-1, 3.98, 1.10, 0.075), (1, -5.86, 1.36, 0.08), (-1, -5.86, 1.36, 0.08)]
FIN_TARGET = (-7.75, 1.98, 0.09)
SERIAL = "62-4371"
MAKER = "ARGENT ROTORCRAFT CORP."

def _rect_dist(z, y, z0, z1, y0, y1, r=0.03):
    """Signed distance to a rounded rectangle in (z, y) (negative inside)."""
    cz, cy = (z0 + z1) / 2, (y0 + y1) / 2; hz, hy = (z1 - z0) / 2 - r, (y1 - y0) / 2 - r
    qz = np.abs(z - cz) - hz; qy = np.abs(y - cy) - hy
    return np.hypot(np.maximum(qz, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qz, qy), 0) - r

def _line(d, w): return np.clip(1 - np.abs(d) / w, 0, 1)

def bake_ext(out):
    W, H = ATLAS["ext"]
    items = [it for it in lod0() if it.mat == "ext" and it.share is None]
    FP, FN, PID, ISL = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP, FN, ISL)
    dens = layout()["dens"]["ext"]; px_m = 1.0 / dens
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P); k = K[idx]
    pid = PID[idx]
    part = np.array([it.part for it in items])[pid]; cls = np.array([it.cls for it in items])[pid]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    fus = np.char.startswith(part, "fus_")
    skinlike = np.isin(cls, ["skin", "od", "frame", "tube"])
    low = fbm(P, 1 / 1.6, 3, 11); mid = fbm(P, 1 / 0.25, 3, 12); fine = fbm(P, 1 / 0.03, 2, 13)
    # ---------------- base OD with chalky fade (sun on top surfaces), darker unfaded replaced panels
    OD = srgb(72, 70, 52); CHALK = srgb(116, 112, 98); UNF = srgb(58, 57, 42)
    sun = np.clip(ny, 0, 1) ** 1.2
    fade = np.clip(0.14 + 0.40 * sun + 0.10 * low + 0.03 * mid, 0, 1)
    bc = OD * (1 - fade[:, None]) + CHALK * fade[:, None]
    rough = 0.80 + 0.06 * low + 0.04 * fine
    metal = np.zeros(n); occ = np.ones(n); hgt = 0.004 * fine + 0.006 * mid
    # panel lines, rivet rows, access doors with Dzus fasteners
    wl = max(0.0013, 0.45 * px_m)
    groove = np.zeros(n); rivet = np.zeros(n)
    side_face = np.abs(nx) > 0.25
    onf = fus | (part == "shaftcover")
    for zf in FRAMES_Z:
        d = z - zf; g = _line(d, wl) * onf; groove = np.maximum(groove, g)
        s_ = y + np.abs(x)
        for off in (-0.014, 0.014):
            sj = s_ + 0.006 * np.sin(s_ * 23.0 + zf * 7) + 0.004 * np.sin(s_ * 61.0 + off * 300)       # hand-drilled, uneven pitch
            dz = d - off; ds = (np.mod(sj / 0.032, 1.0) - 0.5) * 0.032
            rivet = np.maximum(rivet, np.exp(-(dz ** 2 + ds ** 2) / (2 * 0.0022 ** 2)) * onf)
    ysill = stv(TB_YS, z)
    for (yl, z0, z1) in ((0.80, -2.9, 3.36), (1.30, -2.9, 0.86)):
        d = y - yl; g = _line(d, wl) * fus * side_face * (z > z0) * (z < z1); groove = np.maximum(groove, g)
        ds = (np.mod(z / 0.028, 1.0) - 0.5) * 0.028
        for off in (-0.014, 0.014):
            rivet = np.maximum(rivet, np.exp(-((d - off) ** 2 + ds ** 2) / (2 * 0.0022 ** 2)) * fus * side_face * (z > z0) * (z < z1))
    d = y - (ysill + 0.005); g = _line(d, wl) * fus * (z > -2.6) * (z < 0.86) * side_face; groove = np.maximum(groove, g)   # cowl lower edge
    d = y - (stv(TB_YS, z) - 0.10); g = _line(d, wl) * fus * (z < -2.95) * side_face; groove = np.maximum(groove, g)       # boom upper seam
    door_kind = np.full(n, "", dtype=object); door_in = np.zeros(n); door_edge = np.zeros(n); fast = np.zeros(n)
    for (sd, z0, z1, y0, y1, kind) in DOORS:
        on = fus & (x * sd > 0.05) & (np.abs(nx) > 0.2)
        dd = _rect_dist(z, y, z0, z1, y0, y1)
        g = _line(dd, wl) * on; groove = np.maximum(groove, g)
        inside = (dd < 0) & on
        door_kind[inside] = kind; door_in = np.maximum(door_in, inside)
        door_edge = np.maximum(door_edge, sstep(0.03, 0.0, -dd) * inside)
        # Dzus fasteners every 7 cm, 2 cm inside the edge
        per = 0.07
        t = np.where(np.abs(np.abs(z - (z0 + z1) / 2) - ((z1 - z0) / 2 - 0.02)) < np.abs(np.abs(y - (y0 + y1) / 2) - ((y1 - y0) / 2 - 0.02)), y, z)
        dd2 = dd + 0.02; ds = (np.mod(t / per, 1.0) - 0.5) * per
        f_ = np.exp(-(dd2 ** 2 + ds ** 2) / (2 * 0.0045 ** 2)) * on * (np.abs(dd2) < 0.012)
        fast = np.maximum(fast, f_)
    # wings, fin, elevator: spars and ribs (rivet lines only on top/bottom skins)
    wingp = np.isin(part, ["wing_L", "wing_R"])
    for xr in np.arange(0.55, 1.6, 0.30):
        d = np.abs(x) - xr; ds = (np.mod(z / 0.03, 1.0) - 0.5) * 0.03
        rivet = np.maximum(rivet, np.exp(-(d ** 2 + ds ** 2) / (2 * 0.002 ** 2)) * wingp)
    for zs_ in (0.20, -0.25):
        d = z - zs_; ds = (np.mod(x / 0.03, 1.0) - 0.5) * 0.03
        rivet = np.maximum(rivet, np.exp(-(d ** 2 + ds ** 2) / (2 * 0.002 ** 2)) * wingp)
    finp = part == "fin"
    for yr in np.arange(1.75, 3.2, 0.30):
        d = y - yr; ds = (np.mod(z / 0.03, 1.0) - 0.5) * 0.03
        rivet = np.maximum(rivet, np.exp(-(d ** 2 + ds ** 2) / (2 * 0.002 ** 2)) * finp)
        groove = np.maximum(groove, 0.5 * _line(d, wl) * finp)
    scuff_pre = (np.isin(part, ["wing_L", "wing_R"]) & (ny > 0.5) & (np.abs(x) < 0.98) & (z > -0.32) & (z < 0.28)).astype(float)
    # ---------------- special paint: anti-glare, Day-Glo, replaced / bare / primer panels
    paint = np.zeros(n, dtype=int)   # 0 OD, 1 antiglare, 2 dayglo, 3 bare alu, 4 unfaded OD, 5 primer
    nose = part == "fus_nose"
    paint[nose & (z > 4.18)] = 2
    paint[nose & (z > 3.90) & (z <= 4.18) & (ny > 0.25)] = 1
    paint[(fus | (part == "shaftcover")) & (z < -6.05) & (z > -6.45)] = 2
    paint[finp & (y > 2.98)] = 2
    paint[wingp & (np.abs(x) > 1.32)] = 2
    paint[door_kind == "r"] = 4
    paint[door_kind == "b"] = 3
    paint[(door_kind == "p") & (door_edge > 0.3)] = 5
    paint[(door_kind == "b") & (door_edge > 0.55)] = 5
    paint[~skinlike] = -1
    DG = srgb(255, 82, 40); DGF = srgb(242, 120, 86)
    dgf = np.clip(0.25 + 0.5 * sun + 0.25 * low, 0, 1)
    sel = paint == 2; bc[sel] = DG * (1 - dgf[sel, None] * 0.75) + DGF * dgf[sel, None] * 0.75; rough[sel] = 0.70 + 0.05 * low[sel]
    dgd = np.clip(0.18 + 0.25 * sstep(0.3, 0.8, fbm(P[sel], 1 / 0.15, 3, 23) * 0.5 + 0.5) + 0.2 * sstep(0.2, -0.6, ny[sel]), 0, 0.6)
    bc[sel] = bc[sel] * (1 - dgd[:, None]) + srgb(120, 92, 70) * dgd[:, None]
    hgt[sel] += 0.025
    sel = paint == 1; bc[sel] = srgb(30, 31, 28) * (1 + 0.08 * low[sel, None]); rough[sel] = 0.92
    sel = paint == 4; f2 = 0.15 + 0.2 * sun[sel]; bc[sel] = UNF * (1 - f2[:, None]) + OD * f2[:, None]; rough[sel] = 0.7
    sel = paint == 3; bc[sel] = srgb(138, 140, 141) * (1 + 0.06 * mid[sel, None] + 0.03 * fine[sel, None]); rough[sel] = 0.50 + 0.10 * low[sel]; metal[sel] = 0.9
    sel = paint == 5; bc[sel] = srgb(128, 124, 80) * (1 + 0.06 * mid[sel, None]); rough[sel] = 0.7
    # fresh OD touch-ups (satin, greener) and zinc-chromate showing along a few fastener rows
    dseam = np.min(np.abs(z[:, None] - np.array(FRAMES_Z)[None]), axis=1)
    seam = np.maximum(sstep(0.07, 0.02, dseam) * onf, sstep(0.0, 0.4, door_edge))
    tu = sstep(0.60, 0.64, fbm(P, 1 / 0.12, 3, 21) * 0.5 + 0.5) * seam * (paint == 0) * skinlike
    tu *= 0.0     # no blotchy touch-ups: replaced panels are whole rectangles (DOORS kind r)
    zc_ = sstep(0.55, 0.8, fbm(P, 1 / 0.5, 2, 22) * 0.5 + 0.5) * np.clip(fast * 3, 0, 1) * (paint == 0)
    bc = bc * (1 - 0.8 * zc_[:, None]) + srgb(124, 120, 78) * 0.8 * zc_[:, None]
    # ---------------- field repair doublers: brush-painted OD over a riveted patch, mismatched fasteners at uneven pitch
    for (sd, za, zb, ya, yb, ang) in ((1, -4.62, -4.30, 1.12, 1.30, 0.03), (-1, -1.95, -1.72, 0.92, 1.06, -0.02)):
        on = fus & (x * sd > 0.05) & side_face
        zz_ = (z - (za + zb) / 2) * math.cos(ang) - (y - (ya + yb) / 2) * math.sin(ang)
        yy_ = (z - (za + zb) / 2) * math.sin(ang) + (y - (ya + yb) / 2) * math.cos(ang)
        dd = np.maximum(np.abs(zz_) - (zb - za) / 2, np.abs(yy_) - (yb - ya) / 2)
        ins = sstep(0.001, -0.001, dd) * on
        bc = bc * (1 - 0.85 * ins[:, None]) + (UNF * (1 + 0.10 * fbm(np.c_[x, y * 6, z * 30], 1 / 0.05, 2, 24)[:, None])) * 0.85 * ins[:, None]
        rough = rough * (1 - ins) + 0.62 * ins; hgt += 0.05 * ins
        groove = np.maximum(groove, 0.6 * _line(dd, wl) * on)
        tq = np.where(np.abs(np.abs(zz_) - ((zb - za) / 2 - 0.012)) < np.abs(np.abs(yy_) - ((yb - ya) / 2 - 0.012)), yy_, zz_)
        pt = tq + 0.007 * np.sin(tq * 37.0) + 0.005 * np.sin(tq * 91.0)
        ds = (np.mod(pt / 0.026, 1.0) - 0.5) * 0.026; dd2 = dd + 0.012
        big = np.mod(np.floor(pt / 0.026), 3) == 0                                  # every third one a screw, the rest rivets
        rr_ = np.where(big, 0.0034, 0.0021)
        f_ = np.exp(-(dd2 ** 2 + ds ** 2) / (2 * rr_ ** 2)) * on * (np.abs(dd2) < 0.008)
        hgt += 0.10 * f_; bc = bc * (1 - 0.25 * (f_ * big)[:, None]) + srgb(120, 118, 110) * 0.25 * (f_ * big)[:, None]
        metal = np.maximum(metal, 0.5 * f_ * big)
    # ---------------- unused openings taped over with aluminium speed tape (edges lifting a little, dirt caught at the edge)
    for (sd, zc, yc, hw_, hh_, ang) in ((1, 0.30, 1.12, 0.036, 0.026, 0.07), (-1, -3.40, 1.30, 0.026, 0.026, -0.05), (1, -1.30, 2.20, 0.032, 0.020, 0.035)):
        on = (fus | (part == "shaftcover")) & (x * sd > 0.05) & side_face
        zz_ = (z - zc) * math.cos(ang) - (y - yc) * math.sin(ang); yy_ = (z - zc) * math.sin(ang) + (y - yc) * math.cos(ang)
        dd = np.maximum(np.abs(zz_) - hw_, np.abs(yy_) - hh_)
        tp = sstep(0.0008, -0.0008, dd + 0.0015 * fbm(P, 1 / 0.004, 1, 25)) * on
        hole = sstep(0.0, -0.004, np.hypot(zz_, yy_) - min(hw_, hh_) * 0.6) * tp
        col = srgb(150, 150, 144) * (1 + 0.06 * fine[:, None]) * (1 - 0.18 * hole[:, None])
        bc = bc * (1 - tp[:, None]) + col * tp[:, None]; rough = rough * (1 - tp) + (0.42 + 0.1 * hole) * tp; metal = np.maximum(metal, 0.7 * tp)
        hgt += 0.03 * tp - 0.06 * hole + 0.02 * fbm(P, 1 / 0.006, 1, 26) * tp
        rim_ = sstep(0.003, 0.0, np.abs(dd)) * on; bc = bc * (1 - 0.3 * rim_[:, None])
    # ---------------- photo-calibration targets (nose sides, boom, fin)
    tgt = _photo_target()
    for (sd, zc, yc, r) in TARGETS:
        st = _stamp(P, N, tgt, (sd * 0.5, yc, zc), (0, 0, -sd), (0, -1, 0), 2 * r, 2 * r, (sd, 0, 0), 0.3)
        a = st[:, 3] * (fus | (part == "shaftcover")); bc = bc * (1 - a[:, None]) + st[:, :3] * a[:, None]; rough = rough * (1 - a) + 0.6 * a
        hgt += 0.02 * a
    for sd in (1, -1):
        st = _stamp(P, N, tgt, (0, FIN_TARGET[1], FIN_TARGET[0]), (0, 0, -sd), (0, -1, 0), 2 * FIN_TARGET[2], 2 * FIN_TARGET[2], (sd, 0, 0), 0.5)
        a = st[:, 3] * finp; bc = bc * (1 - a[:, None]) + st[:, :3] * a[:, None]; rough = rough * (1 - a) + 0.6 * a
    # ---------------- markings
    WHITE = srgb(226, 223, 210); BLACK = srgb(22, 22, 20); RED = srgb(176, 30, 26)
    mark = np.zeros(len(P))
    def paint_mask(m_, col, rgh=0.72, h=0.015):
        nonlocal bc, rough, hgt, mark
        m_ = np.clip(m_, 0, 1); mark = np.maximum(mark, m_); bc = bc * (1 - m_[:, None]) + np.asarray(col) * m_[:, None]; rough = rough * (1 - m_) + rgh * m_; hgt = hgt + h * m_
    ins = _insignia()
    for sd in (1, -1):
        st = _stamp(P, N, ins, (0, 1.32, -3.42), (0, 0, -sd), (0, -1, 0), 0.74, 0.37, (sd, 0, 0), 0.3)
        a = st[:, 3] * fus; bc = bc * (1 - a[:, None]) + st[:, :3] * a[:, None]; rough = rough * (1 - a) + 0.7 * a; hgt += 0.015 * a
        paint_mask(_text_stamp(P, N, ["UNITED STATES ARMY"], (0, 1.27, -4.48), (0, 0, -sd), (0, -1, 0), 0.085, (sd, 0, 0), FONT, 4) * fus, WHITE)
        paint_mask(_text_stamp(P, N, [SERIAL], (0, 2.60, -8.33), (0, 0, -sd), (0, -1, 0), 0.115, (sd, 0, 0), FONT, 2) * finp, WHITE)
        xh = _text_stamp(P, N, ["XH-"], (0, 2.43, -8.12 - 0.0 * sd), (0, 0, -sd), (0, -1, 0), 0.075, (sd, 0, 0), FONT, 2) * finp
        paint_mask(xh, WHITE)
        # the classified designation, crudely painted over with a black brush block
        blk = sstep(0.04, 0.0, np.abs(y - 2.432) - 0.032 - 0.006 * fbm(P, 1 / 0.04, 2, 31)) * \
              sstep(0.03, 0.0, np.abs(z - (-8.36 if sd > 0 else -8.36)) - 0.13 - 0.012 * fbm(P, 1 / 0.05, 2, 32)) * finp * (x * sd > 0)
        paint_mask(blk, BLACK, 0.55, 0.03)
        paint_mask(_text_stamp(P, N, ["DANGER  ROTOR"], (0, 1.43, -7.05), (0, 0, -sd), (0, -1, 0), 0.05, (sd, 0, 0), FONT, 2) * fus, RED)
        for zj in (1.9, -1.4):
            paint_mask(_text_stamp(P, N, ["JACK POINT"], (0, 0.62, zj), (0, 0, -sd), (0, -1, 0), 0.040, (sd, 0, 0), FONT, 1, nmin=0.15) * fus, WHITE)
        paint_mask(_text_stamp(P, N, ["LIFT", "POINT"], (0, 2.50, 0.59), (0, 0, -sd), (0, -1, 0), 0.052, (sd, 0, 0), FONT, 1) * fus, WHITE)
        paint_mask(_text_stamp(P, N, ["NO STEP"], (sd * 1.15, 1.5, -0.08), (-1, 0, 0), (0, 0, -1), 0.07, (0, 1, 0), FONT, 2) * wingp, WHITE)   # 50 mm caps
        paint_mask(_text_stamp(P, N, ["NO STEP"], (sd * 0.6, 1.45, -5.45), (-1, 0, 0), (0, 0, -1), 0.03, (0, 1, 0), FONT, 2) * (part == "elevator"), WHITE)
        # walkway outline on the wing roots
        wr = wingp & (ny > 0.5) & (np.abs(x) < 1.0)
        dd = _rect_dist(z, np.abs(x), -0.22, 0.18, 0.50, 0.84, 0.004)
        paint_mask(sstep(0.0135, 0.0115, np.abs(dd + 0.0125)) * wr, BLACK, 0.8)          # 25 mm stencilled border
        paint_mask(_text_stamp(P, N, ["WALKWAY"], (sd * 0.67, 1.5, 0.12), (-1, 0, 0), (0, 0, -1), 0.035, (0, 1, 0), FONT, 2) * wr, BLACK)
    paint_mask(_text_stamp(P, N, ["JP-4  FUEL"], (0, 1.465, -0.95), (0, 0, -1), (0, -1, 0), 0.026, (1, 0, 0), FONT, 1) * fus, WHITE)
    paint_mask(_text_stamp(P, N, ["GROUND HERE  >"], (0, 1.64, -0.98), (0, 0, -1), (0, -1, 0), 0.018, (1, 0, 0), FONT, 1) * fus, WHITE)
    # exterior data plate (left side below the pilot door)
    dp = sstep(0.003, 0.0, _rect_dist(z, y, 0.50, 0.62, 1.62, 1.69, 0.004)) * fus * (x > 0.1) * (nx > 0.3)
    bc = bc * (1 - dp[:, None]) + srgb(170, 168, 160) * dp[:, None]; metal = np.maximum(metal, dp); rough = rough * (1 - dp) + 0.4 * dp; hgt += 0.15 * dp
    dtx = _text_stamp(P, N, ["ARGENT ROTORCRAFT", "XH-    TEST ARTICLE 2", "SERIAL " + SERIAL], (0, 1.655, 0.56), (0, 0, -1), (0, -1, 0), 0.0135, (1, 0, 0), FONT_N, 0, fit=(0.12, 0.07), tag="ext data plate") * dp
    bc *= (1 - 0.6 * dtx)[:, None]
    # ---------------- wear: edge chips (primer, then metal), soot, oil, dirt, scuffs
    # wear where hands, boots and tools touch: sharp edges, door/canopy rims, fastener heads, walkways, kick-step and
    # sill areas, stub-wing and fin leading edges. Mask = proximity x low-frequency breakup; primer first, bare alu at the worst.
    brk = fbm(P, 1 / 0.06, 3, 41) * 0.5 + 0.5; brk2 = fbm(P, 1 / 0.015, 2, 47) * 0.5 + 0.5
    sill = fus & (np.abs(y - (stv(TB_YS, z) - 0.02)) < 0.05) & (z > Z_CR) & (z < Z_CF) & side_face
    le = (wingp & (nz > 0.75)) | (finp & (nz > 0.75)) | ((part == "elevator") & (nz > 0.8))
    expo = np.clip(np.maximum.reduce([sstep(60.0, 200.0, k) * skinlike, 0.8 * sstep(0.25, 0.9, door_edge) * (door_kind != "r"), 1.2 * fast,
                                      0.5 * sill, 0.45 * le, 0.5 * scuff_pre]), 0, 1.2)
    w_ = expo * (0.45 + 0.75 * brk) * (0.75 + 0.5 * brk2) * (1 - 0.8 * sstep(0.05, 0.4, mark))   # stencils stay legible
    chip = sstep(0.68, 0.74, w_) * skinlike
    chip2 = sstep(0.86, 0.92, w_) * skinlike
    rim = np.clip(sstep(0.58, 0.68, w_) - chip, 0, 1) * skinlike
    bc = bc * (1 - 0.35 * rim[:, None])
    bc = bc * (1 - chip[:, None]) + srgb(112, 110, 82) * chip[:, None]; rough = rough * (1 - 0.1 * chip)
    bc = bc * (1 - chip2[:, None]) + srgb(128, 130, 130) * chip2[:, None]; metal = np.maximum(metal, chip2 * 0.85); rough = rough * (1 - 0.35 * chip2)
    hgt -= 0.03 * chip + 0.02 * rim
    # exhaust soot / heat stain along the boom top
    zt = np.clip(-2.55 - z, 0, None)
    ytop = ftop(z)
    plume = np.exp(-zt / 2.6) * sstep(-2.35, -2.75, z) * np.exp(-((y - ytop) / (0.12 + 0.05 * zt)) ** 2) * \
            np.exp(-(x / (0.16 + 0.05 * zt)) ** 2) * (0.75 + 0.35 * fbm(P, 1 / 0.3, 3, 42, aniso=(1, 1, 0.25)))
    plume = np.clip(plume, 0, 1) * np.isin(cls, ["skin", "od"])
    near = np.exp(-np.linalg.norm(P - np.array((0.0, 2.42, -2.70)), axis=1) / 0.25) * np.isin(cls, ["skin", "od"])
    soot = np.clip(plume * 0.95 + near * 0.8, 0, 0.95)
    bc = bc * (1 - soot[:, None]) + srgb(26, 24, 22) * soot[:, None]; rough = rough * (1 - 0.3 * soot) + 0.92 * 0.3 * soot
    heat = near * 0.6
    bc = bc * (1 - heat[:, None] * 0.3) + srgb(105, 72, 40) * heat[:, None] * 0.3
    # oil streaks running down and aft below the transmission cowl and from the engine deck
    sz = z + 0.35 * (2.0 - y)
    streak = sstep(0.35, 0.8, fbm(np.c_[sz * 9, y * 0.7, x * 9], 1.0, 3, 43) * 0.5 + 0.5)
    src = sstep(0.8, 0.5, np.abs(z + 0.15) - 0.0) * np.exp(-np.clip(2.0 - y, 0, None) / 0.55) * (y < 2.02) * fus * side_face
    src2 = sstep(0.6, 0.3, np.abs(z + 1.9)) * np.exp(-np.clip(2.0 - y, 0, None) / 0.4) * (y < 2.0) * fus * side_face
    oil = np.clip((src + 0.7 * src2) * streak, 0, 0.42)
    bc = bc * (1 - 0.35 * oil[:, None]) + srgb(34, 28, 18) * 0.35 * oil[:, None]; rough = rough * (1 - 0.4 * oil)
    # belly grime, rain streaks, dust on horizontal surfaces
    belly = np.clip(sstep(-0.1, -0.8, ny) * 0.7 + sstep(1.05, 0.45, y - 0.35 * np.clip(z + 3.0, 0, None) * 0) * 0.45 * side_face, 0, 1) * skinlike * (0.6 + 0.4 * low)
    belly *= 0.7 + 0.5 * sstep(0.3, 0.8, fbm(np.c_[x * 3, y * 9, z * 3], 1 / 0.3, 3, 46) * 0.5 + 0.5)
    bc = bc * (1 - 0.5 * belly[:, None]) + srgb(46, 40, 30) * 0.5 * belly[:, None]; rough = rough + 0.05 * belly
    rain = sstep(0.55, 0.85, fbm(np.c_[x * 40, y * 0.8, z * 40], 1.0, 2, 44) * 0.5 + 0.5) * side_face * skinlike * 0.06
    bc = bc * (1 + rain[:, None] * 0.6)
    # boot scuffs: wing walkways, steps, sills and kick steps
    walk = (wingp & (ny > 0.5) & (np.abs(x) < 0.98) & (z > -0.32) & (z < 0.28))
    scuff = np.clip(walk * (0.35 + 0.65 * sstep(0.45, 0.8, fbm(P, 1 / 0.08, 3, 45) * 0.5 + 0.5)), 0, 1)
    bc = bc * (1 - 0.45 * scuff[:, None]) + srgb(118, 112, 96) * 0.45 * scuff[:, None]; rough = rough * (1 - 0.15 * scuff)
    # ---------------- per-class materials for non-skin parts
    def cset(mask, col, r_, m_, var=0.05):
        bc[mask] = np.asarray(col) * (1 + var * mid[mask, None] + 0.5 * var * fine[mask, None]); rough[mask] = r_; metal[mask] = m_
    sel = cls == "steel"; cset(sel, srgb(128, 128, 122), 0.45, 0.85, 0.03)
    gr = sstep(0.45, 0.75, fbm(P, 1 / 0.08, 3, 51) * 0.5 + 0.5) * sel
    bc = bc * (1 - 0.3 * gr[:, None]) + srgb(46, 42, 36) * 0.3 * gr[:, None]; rough = np.where(sel, rough - 0.08 * gr, rough)
    sel = cls == "chrome"; cset(sel, srgb(205, 205, 200), 0.16, 1.0, 0.02)
    sel = cls == "hub"; cset(sel, srgb(72, 74, 74), 0.55, 0.3)
    gr = sstep(0.62, 0.85, fbm(P, 1 / 0.015, 3, 52) * 0.5 + 0.5) * sel * 0.5        # small grease spots, not a pattern
    bc = bc * (1 - 0.5 * gr[:, None]) + srgb(34, 30, 24) * 0.5 * gr[:, None]
    sel = np.isin(cls, ["rubber"]); cset(sel, srgb(26, 26, 25), 0.88, 0.0)
    sel = cls == "black"; cset(sel, srgb(24, 24, 23), 0.7, 0.0)
    sel = cls == "dark"; cset(sel, srgb(10, 10, 10), 0.9, 0.0)
    sel = cls == "soot"; cset(sel, srgb(18, 17, 16), 0.95, 0.0)
    sel = cls == "tread"; cset(sel, srgb(52, 52, 50), 0.95, 0.0, 0.15); hgt[sel] += 0.08 * (fbm(P[sel], 1 / 0.002, 1, 53) > 0.3)
    sel = cls == "exhaust"
    if sel.any():
        ang = np.arctan2(y[sel] - 2.4, x[sel]); tint = 0.5 + 0.5 * np.sin(ang * 2 + 3 * fbm(P[sel], 1 / 0.1, 2, 54))
        col = srgb(112, 98, 80) * (1 - tint[:, None]) + srgb(82, 80, 88) * tint[:, None]
        bc[sel] = col * (1 + 0.1 * mid[sel, None]); rough[sel] = 0.5; metal[sel] = 0.85
        lip = sstep(-2.62, -2.70, z[sel]); bc[sel] = bc[sel] * (1 - 0.6 * lip[:, None])
    sel = cls == "screen"
    if sel.any():
        u_ = z[sel] / 0.006; v_ = y[sel] / 0.006
        wire = np.maximum(sstep(0.3, 0.0, np.abs(np.mod(u_, 1) - 0.5) - 0.2), sstep(0.3, 0.0, np.abs(np.mod(v_, 1) - 0.5) - 0.2))
        bc[sel] = srgb(14, 14, 13) * (1 - wire[:, None]) + srgb(92, 92, 86) * wire[:, None]; rough[sel] = 0.6; metal[sel] = 0.6 * wire
        hgt[sel] += 0.25 * wire
    sel = cls == "red"
    if sel.any():
        bc[sel] = srgb(186, 30, 28) * (1 + 0.06 * fine[sel, None]); rough[sel] = 0.88; metal[sel] = 0
        for sd in (1, -1):
            t_ = _text_stamp(P, N, ["REMOVE BEFORE FLIGHT"], (0, Y_TIP - 0.24, 5.95), (0, -1, 0), (0, 0, sd), 0.020, (sd, 0, 0), FONT, 1, nmin=0.3, fit=(0.40, 0.048), tag="RBF streamer")
            t_ = t_ * (part == "rbf_streamer")
            bc = bc * (1 - t_[:, None]) + WHITE * t_[:, None]
    sel = cls == "blade"
    if sel.any():
        r_ = np.hypot(x[sel], z[sel])
        bc[sel] = srgb(52, 54, 55) * (1 + 0.05 * mid[sel, None] + 0.04 * low[sel, None]); rough[sel] = 0.66; metal[sel] = 0.0
        tip = (r_ > 6.40) & (r_ < 6.66)
        bc[np.nonzero(sel)[0][tip]] = srgb(232, 184, 34) * (1 + 0.04 * mid[sel][tip, None])
        # leading-edge erosion strip: the forward 12% of the chord (LE faces +X on the +Z blade)
        cx = np.where(z[sel] > 0, x[sel], -x[sel])
        le = (cx > 0.25 * C_MAIN - 0.10) & (r_ > 1.5)
        ii = np.nonzero(sel)[0][le]
        bc[ii] = srgb(160, 162, 160) * (1 + 0.04 * fine[ii, None]); metal[ii] = 1.0; rough[ii] = 0.32 + 0.1 * sstep(0.5, 0.9, fbm(P[ii], 1 / 0.05, 2, 55) * 0.5 + 0.5)
        hgt[ii] += 0.04
    sel = cls == "blade_t"
    if sel.any():
        r_ = np.hypot(y[sel] - TR_HUB[1], z[sel] - TR_HUB[2])
        bc[sel] = srgb(56, 58, 59); rough[sel] = 0.55; metal[sel] = 0.1
        band = ((r_ > 1.02) & (r_ < 1.10)) | (r_ > 1.18); band_w = (r_ >= 1.10) & (r_ <= 1.18)
        ii = np.nonzero(sel)[0]
        bc[ii[band]] = srgb(190, 32, 28); bc[ii[band_w]] = WHITE
    sel = cls == "frame"
    if sel.any():
        rc = np.c_[x, y - (stv(TB_YS, z) - 0.15)]
        G = _CACHE["FG"][idx].astype(np.float64)
        inner = ~(((rc[:, 0] * G[:, 0] + rc[:, 1] * G[:, 1]) > 0.55 * np.linalg.norm(rc, axis=1)) & (np.abs(G[:, 2]) < 0.45))
        ii = np.nonzero(sel & inner)[0]
        bc[ii] = srgb(60, 62, 64) * (1 + 0.05 * mid[ii, None]); rough[ii] = 0.7
    sel = cls == "tube"
    if sel.any():
        # ---- skid gear wear. Skid tubes: paint scraped to bare aluminium over the bottom ~80 deg and round the toe, scuffed
        # inside faces, steel wear shoes scratched bright along the run with countersunk bolts, dried mud and grass stain low
        # down, grime packed round the saddles, two dents. Skid texels are shared by both sides (|x|).
        ax_ = np.abs(x); sk = (part == "skid") | (part == "skid_shoe") | (part == "skid_toe")
        rr_ = np.hypot(ax_ - SKID_X, y - SKID_Y)
        cos_b = np.where(z <= 2.40, -(y - SKID_Y) / (rr_ + 1e-9), 0.0)
        ra = np.hypot(y - (SKID_Y + 0.32), z - 2.40); dout = ra - 0.32; dxt = ax_ - SKID_X
        cos_b = np.where(z > 2.40, dout / (np.hypot(dout, dxt) + 1e-9), cos_b)
        # straightened tube frame: arc length s along the centreline and the bend unrolled onto the straight run, so the
        # noise, scrape boundary and scratches carry round the upturn exactly as on the straight run (no smeared sock)
        ang = np.arctan2(np.clip(z - 2.40, 0, None), (SKID_Y + 0.32) - y)
        s_ = np.where(z > 2.40, 2.40 + 0.32 * np.clip(ang, 0, None), z)
        yS = np.where(z > 2.40, SKID_Y - dout, y)
        PS = np.c_[ax_, yS, s_]
        th = np.arctan2(dxt, -(yS - SKID_Y))                                           # angle round the tube, 0 = bottom
        onTube = sk & (rr_ < SKID_R + 0.004) | sk & (z > 2.40) & (np.abs(dout) < SKID_R + 0.006)
        endc = sk & (z < -1.138)                                                       # aft plug face: painted, grimy
        onTube &= ~endc
        nz_ = fbm(PS, 1 / 0.03, 2, 140); nz2 = fbm(PS * [1, 1, 0.15], 1 / 0.01, 2, 141)
        # ---- skid-tube paint: one uniform worn OD (no mottle), chalked by the sun on the top, fine dust, and scrapes
        # that all run along the tube axis (ground, brush and boots slide along the skid, not across it). Everything is
        # evaluated in the straightened tube frame (s along the run, th round the tube), so it carries round the toe.
        up_ = np.clip(-cos_b, 0, 1)                                                   # 1 on the top of the tube
        nza = fbm(PS * [1, 1, 0.08], 1 / 0.03, 2, 150)                              # slow variation along the run
        tone = srgb(74, 72, 53) * (1 + 0.02 * nza[:, None])
        fd_ = 0.10 + 0.20 * up_ ** 1.5
        col = tone * (1 - fd_[:, None]) + srgb(112, 109, 92) * fd_[:, None]
        sp = fbm(PS, 1 / 0.011, 2, 151) * 0.5 + 0.5                                 # fine dust (~2 texels), low contrast
        dust = np.clip((0.08 + 0.14 * up_ + 0.10 * sstep(0.2, 0.8, cos_b)) * (0.5 + 0.5 * sp), 0, 1)
        col = col * (1 - dust[:, None]) + srgb(132, 122, 98) * dust[:, None]
        bc[onTube] = col[onTube]; rough[onTube] = (0.80 + 0.08 * dust)[onTube]; metal[onTube] = 0.0
        hgt[onTube] = (0.004 * sp)[onTube]
        # directional scrapes: thin lines at fixed angles round the tube, each present over broken lengths of the run,
        # denser low down and on the outboard flank; light ones cut to primer, deep ones to bare aluminium
        nb = 44; ab = (th + math.pi) / (2 * math.pi) * nb; bi = np.floor(ab)
        hsh = lambda k_: np.mod(np.sin(bi * 12.9898 + k_ * 78.233) * 43758.5453, 1.0)
        lc = 0.2 + 0.6 * hsh(1); dl = np.abs((ab - bi) - lc) * (2 * math.pi * SKID_R / nb)
        lw = 0.5 * px_m * (0.8 + 0.8 * hsh(2))
        seg = fbm(np.c_[bi * 0.71, hsh(3) * 5, s_], 1 / 0.22, 2, 152) * 0.5 + 0.5
        dens_ = 0.18 + 0.42 * sstep(-0.3, 0.6, cos_b) + 0.15 * sstep(0.0, 0.03, dxt)
        bw_ = sstep(2.28, 2.50, s_)                                                    # bend: scrapes only near the strip
        dens_ = dens_ * (1 - bw_) + (0.10 + 0.40 * sstep(0.80, 0.95, cos_b)) * bw_
        line = sstep(lw + 0.6 * px_m, lw * 0.4, dl) * sstep(1 - dens_, 1 - dens_ + 0.06, seg) * onTube
        deep = hsh(4) > 0.72
        scol = np.where(deep[:, None], srgb(150, 150, 144), srgb(128, 124, 82))
        line *= 0.55 + 0.35 * sstep(0.0, 0.25, seg - (1 - dens_))
        bc = bc * (1 - line[:, None]) + scol * line[:, None]
        rough = rough - 0.25 * line * deep; metal = np.maximum(metal, 0.8 * line * deep); hgt -= 0.025 * line
        # paint scraped to bare aluminium over the bottom ~80 deg and round the toe (boundary wanders slowly along the run)
        bend = sstep(2.28, 2.50, s_)                                                   # upturn: only a narrow strip on the
        thb = 0.72 + 0.22 * bend; the = 0.65 + 0.25 * bend                             # underside / leading edge goes bare
        bare = onTube & (cos_b > thb + 0.05 * nza * (1 - 0.6 * bend) + 0.015 * nz2)    # (blended in over the start of the bend)
        edge_ = onTube & ~bare & (cos_b > the + 0.05 * nza * (1 - 0.6 * bend))        # chipped margin, primer showing
        scr_ = np.abs(np.sin(th * 70 + 4 * fbm(PS * [1, 1, 0.08], 1 / 0.05, 1, 142))) ** 30 * (fbm(PS * [1, 1, 0.1], 1 / 0.02, 1, 143) > -0.2)
        fn_ = fbm(PS, 1 / 0.004, 1, 146)
        bc[bare] = srgb(150, 150, 144) * (1 + 0.05 * fn_[bare, None] - 0.15 * scr_[bare, None]); metal[bare] = 0.9; rough[bare] = 0.38 + 0.12 * scr_[bare]
        hgt[bare] -= 0.03 + 0.03 * scr_[bare]
        bc[edge_] = srgb(128, 124, 80) * (1 + 0.04 * fn_[edge_, None]); rough[edge_] = 0.7
        flat = onTube & (z > 2.40) & (s_ < 2.48) & (cos_b > 0.975)                   # abrasion flat under the toe: dull bright
        bc[flat] = srgb(160, 160, 154) * (1 + 0.05 * fn_[flat, None]); rough[flat] = 0.42; metal[flat] = 0.9
        rough[bare & (z > 2.40)] = np.maximum(rough[bare & (z > 2.40)], 0.48)            # scuffed, not polished
        ec = endc & ~(rr_ > SKID_R - 0.002)
        bc[ec] = bc[ec] * 0.75; rough[ec] = 0.8
        # boots by the boarding step: a few dark rubber smears, also drawn along the run
        near_step = np.exp(-((s_ - XT_F) / 0.30) ** 2)
        boot = sstep(0.70, 0.80, fbm(PS * [1, 1, 0.06], 1 / 0.02, 2, 147) * 0.5 + 0.5) * onTube * (up_ > 0.3) * near_step
        bc = bc * (1 - 0.45 * boot[:, None]) + srgb(34, 32, 30) * 0.45 * boot[:, None]; rough = rough * (1 - boot) + 0.88 * boot
        # wear shoes: steel, bright scratches along the run, countersunk bolts every 0.20 m on the bottom line
        shoe = sk & (y < 0.0125) & (np.abs(dxt) < 0.032) & np.any([(z > a_ - 0.01) & (z < b_ + 0.01) for a_, b_ in SHOES], axis=0)
        bc[shoe] = srgb(112, 112, 108) * (1 + 0.08 * fine[shoe, None] - 0.2 * scr_[shoe, None] + 0.15 * (nz2[shoe, None] > 0.3)); metal[shoe] = 0.85
        rough[shoe] = 0.35 + 0.2 * scr_[shoe]
        for a_, b_ in SHOES:
            for zb in np.arange(a_ + 0.08, b_ - 0.05, 0.20):
                db = np.hypot(dxt, z - zb)
                cs = shoe & (db < 0.009)
                hgt[cs] -= 0.18 * np.clip(1 - db[cs] / 0.009, 0, 1)                    # countersink
                sl = cs & (np.abs(dxt) < 0.0012) & (db < 0.006); hgt[sl] -= 0.12; bc[sl] *= 0.5
                bc[cs] *= 0.85
        # dents (one outboard low on the aft run, one inboard under the forward cross tube)
        for zd, sgn_, rad_ in ((0.32, 1, 0.035), (1.62, -1, 0.025)):
            dd = np.hypot((z - zd) / rad_, (dxt - sgn_ * 0.030) / rad_ * 1.4, )
            dm = onTube & (dd < 1.0) & (y < SKID_Y + 0.01)
            hgt[dm] -= 0.35 * (1 - dd[dm] ** 2) ** 2
        # grime packed round the saddles
        for zc in (XT_F, XT_A):
            gs = (sk | (part == "saddle") | (part == "xtube")) & (np.abs(z - zc) < 0.22) & (y < 0.25) & (np.abs(ax_ - SKID_X) < 0.10)
            w_ = sstep(0.22, 0.06, np.abs(z - zc)) * gs * np.where(onTube, 0.55, 0.6 + 0.4 * (nz_ * 0.5 + 0.5))   # smooth on the tube
            bc = bc * (1 - 0.45 * w_[:, None]) + srgb(40, 36, 28) * 0.45 * w_[:, None]; rough = rough * (1 - w_) + 0.85 * w_
        # dried mud low down (cracked, pale) and grass stain streaks on the lower sides
        Pm = np.where(sk[:, None], PS, P); ym = np.where(sk, yS, y)
        mud = sstep(0.10, 0.0, ym) * (sk | (part == "saddle") | (cls == "tube")) * sstep(0.45, 0.75, fbm(Pm, 1 / 0.05, 3, 56) * 0.5 + 0.5)
        mud *= ~shoe & ~flat & ~bare & ~onTube                                         # skid tubes: plain worn paint (see above)
        bc = bc * (1 - 0.7 * mud[:, None]) + srgb(118, 102, 78) * 0.7 * mud[:, None] * (1 + 0.1 * nz2[:, None]); rough = rough * (1 - mud) + 0.95 * mud
        metal *= (1 - mud); hgt += 0.06 * mud * (np.abs(nz2) > 0.35)
    # ---------------- height detail: grooves, rivets, fasteners
    hgt += -0.35 * groove * skinlike + 0.025 * rivet * skinlike - 0.18 * fast * skinlike
    dfr = np.min(np.abs(z[:, None] - np.array(FRAMES_Z)[None]), axis=1)
    hgt += 0.05 * fbm(P, 1 / 0.22, 2, 62) * sstep(0.02, 0.12, dfr) * onf * side_face           # oil-canning between frames
    slot = fast * (np.abs(fbm(P, 1 / 0.004, 1, 61)) < 0.3)
    bc *= (1 - 0.35 * groove * skinlike)[:, None]; occ -= 0.3 * groove * skinlike
    bc *= (1 - 0.12 * fast * skinlike)[:, None]
    occ = np.clip(occ - 0.25 * sstep(-20, -80, k), 0.3, 1)
    def img(vals, ch):
        a = np.zeros((H, W, ch), np.float32); a[idx] = vals.reshape(n, ch); return a
    from textures import save
    BC = _dilate(img(np.clip(bc, 0, 1), 3), valid)
    ORM = _dilate(img(np.c_[np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], 3), valid)
    NM = _dilate(_nmap_from_height(img(hgt, 1)[..., 0], valid, ISL, px_m * 1000), valid)
    _audit_report("ext")
    return [save(out, "T_Proto_Ext_BC.jpg", BC, q=88), save(out, "T_Proto_Ext_N.jpg", NM, q=84), save(out, "T_Proto_Ext_ORM.jpg", ORM, q=84)]


# =================================================================== interior bake
def _cockpit_ao():
    """Voxel AO baker over the cockpit volume (interior parts, panel faces and the surrounding skin/frames), cached."""
    if "ao_ck" in _CACHE: return _CACHE["ao_ck"]
    import bake
    lo_, hi_ = np.array((-0.75, 0.40, 0.55)), np.array((0.75, 2.95, 4.15))
    meshes = []
    for it in lod0():
        if it.mat in ("glass", "lens", "gglass", "opq"): continue
        c = it.m.P[it.m.I].mean(1)
        keep = np.all((c > lo_) & (c < hi_), axis=1)
        if keep.any(): meshes.append((it.m.P, it.m.I[keep]))
    old = bake.MAXDIM; bake.MAXDIM = 520
    try: b = bake.AOBaker(meshes, (), radius=0.16, strength=1.0, floor=0.18, ndir=24)
    finally: bake.MAXDIM = old
    _CACHE["ao_ck"] = b
    return b

def _texel_ao(FP, FN, valid, ISL, step=3):
    """AO at every step-th texel, bilinear-upsampled within islands."""
    H, W = valid.shape
    ys, xs = np.mgrid[1:H:step, 1:W:step]; gh, gw = ys.shape
    sel = valid[ys, xs]
    low = np.full((gh, gw), np.nan, np.float32)
    pts = FP[ys[sel], xs[sel]].astype(np.float64); nrm = FN[ys[sel], xs[sel]].astype(np.float64)
    low[sel] = _cockpit_ao().ao(pts, nrm).astype(np.float32)
    il = np.where(sel, ISL[ys, xs], -2)
    vy, vx = np.nonzero(valid)
    fy = np.clip((vy - 1) / step, 0, gh - 1); fx = np.clip((vx - 1) / step, 0, gw - 1)
    i0 = np.floor(fy).astype(np.int64); j0 = np.floor(fx).astype(np.int64); wy = fy - i0; wx = fx - j0
    num = np.zeros(len(vy), np.float32); den = np.zeros(len(vy), np.float32); isl = ISL[vy, vx]
    for di in (0, 1):
        for dj in (0, 1):
            ii = np.minimum(i0 + di, gh - 1); jj = np.minimum(j0 + dj, gw - 1)
            w = (wy if di else 1 - wy) * (wx if dj else 1 - wx) + 1e-4
            ok = (il[ii, jj] == isl) & ~np.isnan(low[ii, jj])
            num += np.where(ok, w * np.nan_to_num(low[ii, jj]), 0); den += np.where(ok, w, 0)
    out = np.full(valid.shape, np.nan, np.float32)
    out[vy, vx] = np.where(den > 0, num / np.maximum(den, 1e-6), np.nan)
    # texels without a same-island sample: grow from neighbours
    miss = valid & np.isnan(out)
    for _ in range(6):
        if not miss.any(): break
        acc = np.zeros_like(out); c = np.zeros_like(out)
        for ax in (0, 1):
            for sh in (1, -1):
                v = np.roll(out, sh, ax); ok = ~np.isnan(v) & (np.roll(ISL, sh, ax) == ISL)
                acc += np.where(ok, v, 0); c += ok
        fill = miss & (c > 0); out[fill] = acc[fill] / c[fill]; miss = valid & np.isnan(out)
    out[miss] = 0.8
    return out

def _local_uv(P, N):
    """Two in-surface coordinates from the dominant normal axis (for weaves, ribs and treads)."""
    ax = np.abs(N).argmax(1)
    u = np.where(ax == 0, P[:, 2], P[:, 0]); v = np.where(ax == 1, P[:, 2], P[:, 1])
    return u, v

def _rivets(a, b, per, r):
    """Gaussian rivet heads on a row: a = distance across the row, b = coordinate along it."""
    bj = b + 0.16 * per * np.sin(b * 6.2832 / (per * 3.7) + 1.3) + 0.10 * per * np.sin(b * 6.2832 / (per * 1.9) + 0.7)   # hand-set, uneven
    s_ = (np.mod(bj / per, 1.0) - 0.5) * per
    return np.exp(-(a ** 2 + s_ ** 2) / (2 * r ** 2))

INT_FILES = {"inta": "IntA", "intb": "IntB", "intc": "IntC"}

def bake_int(out, mat="intb"):
    """Cockpit material pass (1960s Army): instrument-black crinkle panels and consoles, dark-grey walls with
    zinc-chromate structure, worn aluminium tread floors, armoured seats with OD canvas cushions. AO in the ORM."""
    W, H = ATLAS[mat]
    items = [it for it in lod0() if it.mat == mat and it.share is None]
    FP, FN, PID, ISL = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP, FN, ISL)
    AOm = _texel_ao(FP, FN, valid, ISL)
    px_m = 1.0 / layout()["dens"][mat]
    idx = np.nonzero(valid); n = len(idx[0])
    P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); k = K[idx]; ao = AOm[idx].astype(np.float64)
    FG = _CACHE["FG"][idx]
    del FP, FN, K, AOm
    pid = PID[idx]
    part = np.array([it.part for it in items])[pid]; cls = np.array([it.cls for it in items])[pid]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    low = fbm(P, 1 / 0.5, 2, 71); mid = fbm(P, 1 / 0.07, 2, 72)
    bc = np.zeros((n, 3)); rough = np.full(n, 0.8); metal = np.zeros(n); hgt = np.zeros(n)
    occ = np.clip(ao, 0.18, 1.0)
    cav = 1 - ao                                    # cavity / corner proximity
    ek = sstep(150.0, 600.0, k)                     # convex edges
    brk = fbm(P, 1 / 0.025, 3, 75) * 0.5 + 0.5
    BLACK = srgb(24, 24, 24); GREYW = srgb(44, 46, 47); ZC = srgb(56, 60, 45); ALU = srgb(108, 110, 110)
    fyv = np.interp(z, [a for a, b in FLOOR], [b for a, b in FLOOR])
    lowz_all = sstep(0.12, 0.09, y - fyv + 0.008 * fbm(P, 1 / 0.04, 2, 93))

    def crinkle(sel, amp=0.035, f=1 / 0.0016):
        c = fbm(P[sel], f, 2, 91); hgt[sel] += amp * np.abs(c)

    def edge_wear(sel, base_col, to_col, th=(0.55, 0.68), extra=None, m_=0.0):
        e = ek[sel] if extra is None else np.maximum(ek[sel], extra)
        w_ = e * (0.45 + 0.8 * brk[sel])
        ch = sstep(th[0], th[1], w_); rim = np.clip(sstep(th[0] - 0.1, th[0], w_) - ch, 0, 1)
        bc[sel] = bc[sel] * (1 - 0.25 * rim[:, None])
        bc[sel] = bc[sel] * (1 - ch[:, None]) + np.asarray(to_col) * ch[:, None]
        rough[sel] = rough[sel] - 0.2 * ch; metal[sel] = np.maximum(metal[sel], m_ * ch); hgt[sel] -= 0.02 * ch

    # ---------------- instrument black (panel plates, consoles, glareshields, boxes)
    sel = (cls == "glare") | ((cls == "int") & (mat == "inta"))
    if sel.any():
        bc[sel] = BLACK * (1 + 0.10 * low[sel, None] + 0.05 * mid[sel, None]); rough[sel] = 0.80 + 0.04 * low[sel]
        crinkle(sel)
        # Dzus fasteners along the console inboard top edge and the glareshield edges
        con = sel & np.char.startswith(part, "cons_")
        if con.any():
            yt = np.where(z[con] > 2.3, 1.16, 1.44)
            d_ = np.hypot(y[con] - (yt - 0.018), (np.mod(z[con] / 0.12, 1) - 0.5) * 0.12)
            dz_ = sstep(0.0055, 0.0045, d_); slot = dz_ * (np.abs((y[con] - (yt - 0.018))) < 0.0008)
            bc[con] = bc[con] * (1 - dz_[:, None]) + srgb(58, 58, 56) * dz_[:, None]
            hgt[con] += 0.25 * dz_ * (1 - (d_ / 0.0055) ** 2) - 0.2 * slot; metal[con] = np.maximum(metal[con], 0.6 * dz_)
        edge_wear(sel, BLACK, srgb(70, 71, 70), (0.6, 0.72))
        polish = sel & (cls == "glare") & (y > 0) ; rough[polish] -= 0.08 * sstep(0.3, 0.8, low[polish] * 0.5 + 0.5)
    # ---------------- padded vinyl coaming, stitched
    sel = cls == "vinyl"
    if sel.any():
        sill_ = part[sel] == "coaming_sill"
        ang = np.where(sill_, np.arctan2(ny[sel], -np.sign(x[sel]) * nx[sel]), np.arctan2(ny[sel], -nz[sel]))
        along = np.where(sill_, z[sel], x[sel])
        bc[sel] = srgb(20, 20, 19) * (1 + 0.08 * mid[sel, None]); rough[sel] = 0.52 + 0.08 * low[sel]
        wr = fbm(np.c_[along * 30, ang * 0.2, ang * 0.2], 1.0, 2, 92); hgt[sel] += 0.06 * wr
        # compression creases across the roll, scuffed shine where arms rest on the sills
        cr_ = sstep(0.55, 0.9, fbm(np.c_[along * 14, ang * 0.05, along * 3], 1.0, 2, 89) * 0.5 + 0.5); hgt[sel] -= 0.05 * cr_
        rough[sel] -= 0.12 * sill_ * sstep(0.2, 0.7, low[sel] * 0.5 + 0.5)
        for a0 in (-1.1, 1.3):
            dl = np.abs(ang - a0) * 0.018
            seam = sstep(0.0012, 0.0004, dl); hgt[sel] -= 0.12 * seam
            st = sstep(0.0025, 0.0016, np.abs(ang - a0 - 0.13) * 0.018) * (np.mod(along / 0.006, 1) < 0.55)
            bc[sel] = bc[sel] * (1 - 0.6 * st[:, None]) + srgb(52, 50, 46) * 0.6 * st[:, None]; hgt[sel] += 0.04 * st
    # ---------------- walls, bulkheads, sills (intb) : dark grey over zinc chromate lower tub
    sel = (cls == "int") & (mat != "inta")
    if sel.any():
        lowz = lowz_all[sel]
        bc[sel] = GREYW * (1 - lowz[:, None]) + ZC * lowz[:, None]
        bc[sel] *= (1 + 0.05 * low[sel, None] + 0.03 * mid[sel, None]); rough[sel] = 0.78 + 0.05 * low[sel]
        wall = sel & (np.abs(nx) > 0.35)
        # rivet rows along the frame flanges and the stringers, lap seams at the stringers
        riv = np.zeros(n)
        for zf in FRAMES_P + FRAMES_G:
            for off in (-0.019, 0.019):
                riv = np.maximum(riv, _rivets(z - zf - off, y, 0.025, 0.0018) * wall)
        for (z0, z1, ys_) in ((Z_CR, 2.27, (1.56, 1.78)), (2.29, Z_CF, (1.29, 1.47))):
            inz = wall & (z > z0) & (z < z1)
            for yy in ys_:
                riv = np.maximum(riv, _rivets(y - yy, z, 0.025, 0.0018) * inz)
                hgt += 0.08 * sstep(0.0, 0.002, y - yy - 0.012) * sstep(0.006, 0.002, y - yy - 0.012) * inz
        hgt += 0.22 * riv; bc *= (1 + 0.10 * riv)[:, None]
        # skin lap joints along the stringers (upper sheet over the lower), sealant bead where the wall meets the floor
        for (z0, z1, ys_) in ((Z_CR, 2.27, (1.56, 1.78)), (2.29, Z_CF, (1.29, 1.47))):
            inz = wall & (z > z0) & (z < z1)
            for yy in ys_:
                dl = y - (yy + 0.016)
                hgt += 0.10 * sstep(-0.0006, 0.0006, dl) * inz; bc *= (1 - 0.35 * sstep(0.0012, 0.0, np.abs(dl)) * inz)[:, None]
        sb = sel & (y - fyv < 0.016) & (y - fyv > -0.004)
        if sb.any():
            bb = sstep(0.016, 0.004, y[sb] - fyv[sb])
            bc[sb] = bc[sb] * (1 - 0.7 * bb[:, None]) + srgb(66, 60, 50) * 0.7 * bb[:, None]; rough[sb] -= 0.2 * bb; hgt[sb] += 0.2 * bb
        # grommeted cable pass-through holes
        for (sd, zg, yg) in ((1, 1.15, 1.35), (-1, 1.45, 1.70), (1, 2.60, 1.25), (-1, 3.40, 1.30), (-1, 2.50, 1.38)):
            gm = wall & (x * sd > 0) & (np.abs(z - zg) < 0.03) & (np.abs(y - yg) < 0.03)
            if gm.any():
                d_ = np.hypot(z[gm] - zg, y[gm] - yg); hole = sstep(0.0095, 0.0085, d_); ring = sstep(0.0145, 0.0130, d_) * (1 - hole)
                bc[gm] = bc[gm] * (1 - hole - ring)[:, None] + srgb(8, 8, 8) * hole[:, None] + srgb(24, 24, 23) * ring[:, None]
                hgt[gm] += 0.25 * ring * (1 - np.abs(d_ - 0.012) / 0.003) - 0.5 * hole; occ[gm] *= (1 - 0.7 * hole); rough[gm] = np.where(ring > 0.5, 0.7, rough[gm])
        # one access panel left off: the opening shows the zinc-chromate structure and a loom behind, empty nutplates
        sd, za, zb, ya, yb = -1, 1.95, 2.15, 1.585, 1.755
        m_ = wall & (x * sd > 0) & (z > za - 0.012) & (z < zb + 0.012) & (y > ya - 0.012) & (y < yb + 0.012)
        if m_.any():
            de = np.minimum(np.minimum(z[m_] - za, zb - z[m_]), np.minimum(y[m_] - ya, yb - y[m_]))
            inside = sstep(-0.0004, 0.0004, de); ring_ = sstep(-0.010, -0.009, de) * (1 - inside)
            st_ = sstep(0.008, 0.006, np.abs(z[m_] - 2.05)) + sstep(0.006, 0.004, np.abs(y[m_] - 1.67))
            lm = sstep(0.011, 0.008, np.abs(y[m_] - 1.62 - 0.01 * np.sin(z[m_] * 30)))
            tie = sstep(0.0015, 0.0008, np.abs(np.mod(z[m_], 0.04) - 0.02)) * lm
            rec = srgb(30, 32, 26) * (1 - np.clip(st_, 0, 1)[:, None]) + srgb(62, 66, 46) * np.clip(st_, 0, 1)[:, None]
            rec = rec * (1 - lm[:, None]) + srgb(20, 20, 20) * lm[:, None]; rec = rec * (1 - tie[:, None]) + srgb(110, 100, 80) * tie[:, None]
            deep = sstep(0.0, 0.03, de)
            bc[m_] = bc[m_] * (1 - inside[:, None]) + rec * inside[:, None] * (0.55 + 0.45 * deep)[:, None]
            bc[m_] = bc[m_] * (1 - 0.5 * ring_[:, None]) + srgb(120, 122, 120) * 0.5 * ring_[:, None]
            occ[m_] *= (1 - 0.55 * inside * (1 - 0.5 * deep)); rough[m_] = rough[m_] * (1 - inside) + 0.85 * inside; hgt[m_] -= 0.5 * inside
            u_, v_ = z[m_] - za + 0.009, y[m_] - ya + 0.009; Wz, Wy = zb - za + 0.018 - 0.018, yb - ya
            gz = u_ - np.round(u_ / 0.05) * 0.05; gy = v_ - np.round(v_ / 0.05) * 0.05
            nut = sstep(0.0022, 0.0016, np.minimum(np.hypot(gz, np.minimum(np.abs(de + 0.006), 1)), np.hypot(gy, np.minimum(np.abs(de + 0.006), 1)))) * (1 - inside)
            bc[m_] = bc[m_] * (1 - nut[:, None]) + srgb(12, 12, 12) * nut[:, None]; hgt[m_] -= 0.2 * nut
        # screwed access panels (side, z0, z1, y0, y1): groove outline, screws round the edge, slightly fresher paint
        for sd, za, zb, ya, yb in ((1, 1.68, 1.88, 1.585, 1.755), (1, 2.78, 2.98, 1.318, 1.442), (-1, 3.06, 3.26, 1.318, 1.442)):
            m_ = wall & (x * sd > 0) & (z > za - 0.01) & (z < zb + 0.01) & (y > ya - 0.01) & (y < yb + 0.01)
            if not m_.any(): continue
            dz_ = np.minimum(z[m_] - za, zb - z[m_]); dy_ = np.minimum(y[m_] - ya, yb - y[m_])
            de = np.minimum(dz_, dy_)                                   # distance in from the panel edge (<0 outside)
            inside = sstep(-0.0004, 0.0004, de)
            groove = sstep(0.0014, 0.0005, np.abs(de))
            bc[m_] = bc[m_] * (1 + 0.06 * inside[:, None]) * (1 - 0.55 * groove[:, None])
            hgt[m_] += -0.25 * groove + 0.03 * inside; occ[m_] *= (1 - 0.35 * groove)
            # screws about 5 cm apart, 9 mm in from the edge, corners included
            u_, v_ = z[m_] - za - 0.009, y[m_] - ya - 0.009; Wz, Wy = zb - za - 0.018, yb - ya - 0.018
            pz = Wz / max(1, round(Wz / 0.05)); py = Wy / max(1, round(Wy / 0.05))
            gz = u_ - np.clip(np.round(u_ / pz), 0, round(Wz / pz)) * pz; gy = v_ - np.clip(np.round(v_ / py), 0, round(Wy / py)) * py
            d_ = np.minimum(np.hypot(gz, np.minimum(np.abs(v_), np.abs(v_ - Wy))), np.hypot(gy, np.minimum(np.abs(u_), np.abs(u_ - Wz))))
            scr = sstep(0.0030, 0.0022, d_) * inside
            slot = scr * (np.minimum(np.abs(gz), np.abs(gy)) < 0.0004)
            bc[m_] = bc[m_] * (1 - scr[:, None]) + srgb(84, 86, 86) * scr[:, None]
            hgt[m_] += 0.2 * scr * (1 - (d_ / 0.003) ** 2) - 0.1 * slot; metal[m_] = np.maximum(metal[m_], 0.6 * scr)
            # finger smudges and a scuffed lower edge from repeated removal
            sm_ = sstep(0.6, 0.85, fbm(P[m_], 1 / 0.02, 2, 88) * 0.5 + 0.5) * inside
            rough[m_] -= 0.10 * sm_
        # boot scuffs low on the walls, hand polish on the sills
        sc = sel & (y - fyv < 0.28) & (np.abs(nx) > 0.3)
        if sc.any():
            s_ = sstep(0.55, 0.85, fbm(np.c_[x[sc], y[sc] * 6, z[sc] * 0.6], 1 / 0.05, 3, 94) * 0.5 + 0.5)
            bc[sc] = bc[sc] * (1 - 0.35 * s_[:, None]) + srgb(40, 38, 34) * 0.35 * s_[:, None]
            s2 = sstep(0.7, 0.9, fbm(np.c_[x[sc], y[sc] * 8, z[sc] * 0.5], 1 / 0.03, 2, 95) * 0.5 + 0.5)
            bc[sc] = bc[sc] * (1 - 0.3 * s2[:, None]) + srgb(104, 104, 100) * 0.3 * s2[:, None]
        sl = sel & ((part == "sillcap") | (part == "int_rail"))
        rough[sl] -= 0.25 * sstep(0.3, 0.7, low[sl] * 0.5 + 0.5 + 0.3)
        edge_wear(sel & ~np.isin(part, ["int_rail", "sillcap"]), GREYW, ALU, (0.58, 0.7), m_=0.7)
    # ---------------- structure: formed channel frames and hat stringers riveted flush to the skin
    sel = cls == "frame"
    if sel.any():
        lz = lowz_all[sel]
        bc[sel] = (srgb(52, 54, 55) * (1 - lz[:, None]) + ZC * lz[:, None]) * (1 + 0.06 * low[sel, None] + 0.04 * mid[sel, None]); rough[sel] = 0.74
        # formed channel: rivet row down the inner flange, faint bend lines at the flange edges, handling shine
        fr = sel & (part == "int_frame") & (np.abs(nx) > 0.35)
        if fr.any():
            stz = np.array(FRAMES_P + FRAMES_G); zf = stz[np.argmin(np.abs(z[fr, None] - stz[None]), axis=1)]
            rv = _rivets(z[fr] - zf, y[fr], 0.032, 0.0019)
            bend = sstep(0.0115, 0.0135, np.abs(z[fr] - zf))
            hgt[fr] += 0.22 * rv - 0.05 * bend; bc[fr] *= (1 + 0.10 * rv - 0.10 * bend)[:, None]
        # lightening holes with flanged rims, stamped down the channel web
        web = sel & (part == "int_frame") & (np.abs(nz) > 0.6)
        if web.any():
            ii = np.nonzero(web)[0]; stz = np.array(FRAMES_P + FRAMES_G)
            zf = stz[np.argmin(np.abs(z[ii, None] - stz[None]), axis=1)]; wx_ = np.zeros(len(ii))
            for zs_ in stz:
                for sd in (1, -1):
                    m_ = (zf == zs_) & (x[ii] * sd > 0)
                    if m_.any():
                        w = _wall(zs_, sd, 80); wx_[m_] = np.interp(y[ii][m_], w[::-1, 1], w[::-1, 0])
            dep = np.abs(wx_) - np.abs(x[ii])
            d_ = np.hypot(dep - 0.0125, (np.mod(y[ii] / 0.075, 1) - 0.5) * 0.075)
            hole = sstep(0.0068, 0.0060, d_); lip = sstep(0.0085, 0.0068, d_) * (1 - hole)
            bc[ii] = bc[ii] * (1 - hole[:, None]) + srgb(14, 14, 13) * hole[:, None]
            hgt[ii] += 0.15 * lip - 0.3 * hole; occ[ii] *= (1 - 0.65 * hole); rough[ii] += 0.1 * hole
        edge_wear(sel, ZC, ALU, (0.7, 0.8), m_=0.6)
    # ---------------- floor tread plate: worn aluminium, never white
    sel = cls == "kick"
    if sel.any():
        u_, v_ = x[sel], np.where(np.abs(ny[sel]) > 0.5, z[sel], y[sel])
        a = (u_ + v_) / 0.030; b = (u_ - v_) / 0.030
        fa = np.mod(a, 1) - 0.5; fb = np.mod(b, 1) - 0.5; alt = np.mod(np.floor(a) + np.floor(b), 2) == 0
        d_ = np.where(alt, np.hypot(fa * 3.2, fb * 1.1), np.hypot(fa * 1.1, fb * 3.2))
        dia = sstep(0.60, 0.42, d_)
        walk = sstep(0.32, 0.10, np.abs(x[sel])) * (0.6 + 0.4 * (fbm(P[sel], 1 / 0.15, 2, 96) * 0.5 + 0.5))
        grime = np.clip((1 - dia) * (0.35 + 0.65 * sstep(0.3, 0.8, fbm(P[sel], 1 / 0.05, 3, 76) * 0.5 + 0.5)) + 0.8 * cav[sel], 0, 1)
        bc[sel] = srgb(92, 94, 94)[None] * (1 + 0.06 * mid[sel, None])
        bc[sel] = bc[sel] * (1 - 0.55 * grime[:, None]) + srgb(52, 46, 36) * 0.55 * grime[:, None]
        pol = dia * walk
        bc[sel] = bc[sel] * (1 - 0.25 * pol[:, None]) + srgb(122, 124, 124) * 0.25 * pol[:, None]
        metal[sel] = 0.55 * (1 - grime) + 0.2; rough[sel] = 0.66 + 0.18 * grime - 0.30 * pol; hgt[sel] += 0.5 * dia
        dust = sstep(0.3, 0.7, fbm(P[sel], 1 / 0.2, 2, 97) * 0.5 + 0.5) * (1 - walk) * 0.35
        bc[sel] = bc[sel] * (1 - dust[:, None]) + srgb(104, 98, 86) * dust[:, None]; rough[sel] += 0.2 * dust; metal[sel] *= (1 - dust)
    # ---------------- armoured seat shells: dark grey with chipped edges and bolt heads
    sel = cls == "seat"
    if sel.any():
        bc[sel] = srgb(52, 54, 55) * (1 + 0.06 * low[sel, None] + 0.05 * mid[sel, None]); rough[sel] = 0.66 + 0.06 * low[sel]
        hgt[sel] += 0.02 * fbm(P[sel], 1 / 0.004, 1, 98)
        edge_wear(sel, None, srgb(112, 114, 113), (0.48, 0.6), m_=0.8)
        sc = sel & (ny > 0.5)
        if sc.any():
            s_ = sstep(0.5, 0.85, fbm(P[sc], 1 / 0.04, 3, 99) * 0.5 + 0.5)
            bc[sc] = bc[sc] * (1 - 0.3 * s_[:, None]) + srgb(90, 92, 92) * 0.3 * s_[:, None]; rough[sc] -= 0.15 * s_
    # ---------------- OD canvas/nylon cushions and stowage pocket: weave, seams, compression creases
    sel = (cls == "cushion") | (cls == "canvas")
    if sel.any():
        u_, v_ = _local_uv(P[sel], N[sel])
        wv = np.sin(u_ / 0.0009) * np.sin(v_ / 0.0009)
        cr = fbm(np.c_[x[sel] * 2.5, y[sel] * 0.6, z[sel] * 0.6], 1 / 0.05, 3, 100)
        bc[sel] = srgb(68, 64, 46) * (1 + 0.07 * low[sel, None] + 0.05 * mid[sel, None] + 0.05 * wv[:, None] - 0.10 * np.abs(cr)[:, None])
        rough[sel] = 0.9; hgt[sel] += 0.05 * wv - 0.25 * np.abs(cr)
        seam = sstep(250.0, 700.0, k[sel])
        st = seam * (np.mod((u_ + v_) / 0.006, 1) < 0.5)
        bc[sel] = bc[sel] * (1 - 0.3 * seam[:, None]) ; hgt[sel] -= 0.1 * seam - 0.05 * st
        worn = sstep(0.55, 0.85, fbm(P[sel], 1 / 0.1, 2, 77) * 0.5 + 0.5) * (ny[sel] > 0.3)
        bc[sel] = bc[sel] * (1 - 0.25 * worn[:, None]) + srgb(62, 60, 46) * 0.25 * worn[:, None]; rough[sel] -= 0.1 * worn
    # ---------------- harness: OD webbing, metal fittings
    sel = cls == "harness"
    if sel.any():
        u_, v_ = _local_uv(P[sel], N[sel])
        rib = np.sin((u_ + v_) / 0.0007)
        bc[sel] = srgb(80, 74, 54) * (1 + 0.05 * mid[sel, None] + 0.05 * rib[:, None]); rough[sel] = 0.88; hgt[sel] += 0.06 * rib
        ed = sstep(300.0, 900.0, k[sel]); bc[sel] *= (1 - 0.2 * ed)[:, None]
    sel = cls == "buckle"; bc[sel] = srgb(128, 130, 130); metal[sel] = 0.9; rough[sel] = 0.42
    # ---------------- controls
    sel = cls == "grip"
    if sel.any():
        st = np.abs(fbm(P[sel], 1 / 0.0012, 1, 101))
        bc[sel] = srgb(22, 22, 21) * (1 + 0.08 * mid[sel, None]); rough[sel] = 0.78 - 0.2 * st; hgt[sel] += 0.12 * st
        pol = sstep(0.45, 0.85, fbm(P[sel], 1 / 0.03, 2, 78) * 0.5 + 0.5); rough[sel] -= 0.18 * pol; bc[sel] *= (1 + 0.15 * pol)[:, None]
    sel = (cls == "stick") | (cls == "paint") | (cls == "sight")
    if sel.any():
        bc[sel] = np.where((cls[sel] == "sight")[:, None], srgb(36, 37, 38), srgb(28, 28, 28)) * (1 + 0.06 * mid[sel, None])
        rough[sel] = 0.62 + 0.05 * low[sel]
        scr = sstep(0.82, 0.92, fbm(np.c_[x[sel] * 0.4, y[sel] * 9, z[sel] * 0.4], 1 / 0.01, 2, 102) * 0.5 + 0.5)
        bc[sel] = bc[sel] * (1 - 0.5 * scr[:, None]) + srgb(96, 96, 94) * 0.5 * scr[:, None]
        hand = (cls[sel] == "stick") & (np.char.startswith(part[sel], "coll_"))
        edge_wear(sel, None, srgb(104, 105, 104), (0.42, 0.56), extra=0.9 * hand * (fbm(P[sel], 1 / 0.02, 2, 103) * 0.5 + 0.5), m_=0.85)
    sel = cls == "rubber"
    if sel.any():
        bc[sel] = srgb(23, 23, 22) * (1 + 0.06 * mid[sel, None]); rough[sel] = 0.9
        tr = sel & np.char.endswith(part, "_tread")
        if tr.any():
            rib = sstep(0.25, 0.1, np.abs(np.mod(y[tr] / 0.007, 1) - 0.5)); hgt[tr] += 0.35 * rib
            wr = sstep(0.4, 0.8, fbm(P[tr], 1 / 0.03, 2, 104) * 0.5 + 0.5); rough[tr] -= 0.15 * wr * rib
            bc[tr] = bc[tr] * (1 - 0.3 * ((1 - rib) * wr)[:, None]) + srgb(70, 62, 50) * 0.3 * ((1 - rib) * wr)[:, None]
    sel = cls == "knob"; bc[sel] = srgb(18, 18, 18) * (1 + 0.05 * mid[sel, None]); rough[sel] = 0.45
    sel = cls == "switch"; bc[sel] = srgb(124, 124, 122); metal[sel] = 1.0; rough[sel] = 0.36
    sel = (cls == "metal") | (cls == "clamp")
    bc[sel] = srgb(104, 106, 106) * (1 + 0.05 * mid[sel, None]); metal[sel] = 0.85; rough[sel] = 0.48
    sel = cls == "redcap"; bc[sel] = srgb(140, 28, 24) * (1 + 0.05 * mid[sel, None]); rough[sel] = 0.5
    sel = cls == "bezel"
    if sel.any():
        bc[sel] = srgb(22, 22, 22) * (1 + 0.05 * mid[sel, None]); rough[sel] = 0.6
        edge_wear(sel, None, srgb(64, 64, 62), (0.5, 0.62))
    # ---------------- wiring bundles: cream/grey wires, waxed lacing cord ties
    sel = cls == "wire"
    if sel.any():
        st = fbm(P[sel], 1 / 0.004, 2, 105, aniso=(1, 1, 0.04))
        col = np.where((st > 0.6)[:, None], srgb(92, 90, 82), np.where((st < -0.05)[:, None], srgb(26, 26, 26), srgb(44, 44, 43)))
        bc[sel] = col * (1 + 0.04 * mid[sel, None]); rough[sel] = 0.6; hgt[sel] += 0.08 * st
        tie = sstep(0.0018, 0.0010, np.abs(np.mod(z[sel] + y[sel], 0.065) - 0.0325))           # discrete lacing ties
        bc[sel] = bc[sel] * (1 - tie[:, None]) + srgb(112, 102, 80) * tie[:, None]; hgt[sel] += 0.25 * tie; rough[sel] += 0.2 * tie
    # ---------------- paper, boards
    sel = cls == "paper"
    if sel.any():
        bc[sel] = srgb(172, 166, 146) * (1 + 0.04 * mid[sel, None]); rough[sel] = 0.92
    sel = cls == "board"; bc[sel] = srgb(58, 50, 40) * (1 + 0.06 * mid[sel, None]); rough[sel] = 0.7
    pp = cls == "paper"
    if pp.any():
        mp_ = pp & (part == "maps")
        bc[mp_] = bc[mp_] * 0.85 + srgb(120, 130, 100) * 0.15 * sstep(0.3, 0.6, fbm(P[mp_], 1 / 0.02, 2, 106) * 0.5 + 0.5)[:, None]
    # extinguisher label band
    sel = part == "extinguisher"
    if sel.any():
        band = sel & (y > 1.21) & (y < 1.33) & (nx < -0.3)
        bc[band] = srgb(196, 192, 176)
        t_ = _text_stamp(P, N, ["FIRE", "EXTINGUISHER", "CB  2.5 LB"], (0.20, 1.27, 0.95), (0, 0, 1), (0, -1, 0), 0.028, (-1, 0, 0), FONT, 0, nmin=0.2,
                         fit=(0.070, 0.12), tag="extinguisher label") * band
        bc *= (1 - 0.85 * t_)[:, None]
    # ---------------- flight-test kit: bare aluminium boxes, camera, recorder, cannon plugs, test wires, tapes, bungee
    sel = cls == "alu"
    if sel.any():
        u_, v_ = _local_uv(P[sel], N[sel])
        st = fbm(np.c_[u_ * 400, v_ * 4, u_ * 0], 1.0, 2, 120)
        bc[sel] = srgb(132, 134, 133) * (1 + 0.05 * st[:, None] + 0.05 * mid[sel, None]); rough[sel] = 0.42 + 0.08 * low[sel]; metal[sel] = 0.85
        sm = sstep(0.55, 0.85, fbm(P[sel], 1 / 0.02, 2, 121) * 0.5 + 0.5); rough[sel] -= 0.12 * sm; bc[sel] *= (1 - 0.08 * sm)[:, None]
        e_ = ek[sel]; bc[sel] *= (1 + 0.12 * e_)[:, None]; hgt[sel] += 0.02 * st
    sel = cls == "camera"
    if sel.any():
        bc[sel] = srgb(26, 26, 25) * (1 + 0.08 * low[sel, None]); rough[sel] = 0.75; crinkle(sel)
        edge_wear(sel, None, srgb(120, 120, 116), (0.5, 0.62), m_=0.8)
    sel = cls == "rec"
    if sel.any():
        bc[sel] = srgb(56, 60, 56) * (1 + 0.06 * low[sel, None] + 0.04 * mid[sel, None]); rough[sel] = 0.62
        edge_wear(sel, None, srgb(118, 120, 118), (0.5, 0.62), m_=0.8)
    sel = cls == "cannon"
    if sel.any():
        bc[sel] = srgb(98, 94, 66) * (1 + 0.06 * mid[sel, None]); metal[sel] = 0.7; rough[sel] = 0.45
        kn = sstep(0.3, 0.6, np.abs(np.sin(np.arctan2(x[sel] - x[sel].mean(), z[sel] - z[sel].mean()) * 9)))
        hgt[sel] += 0.1 * kn * (np.abs(ny[sel]) < 0.4)
    for c_, col, rr_ in (("wire_w", srgb(188, 184, 170), 0.5), ("wire_y", srgb(176, 146, 46), 0.5), ("wire_k", srgb(22, 22, 22), 0.45)):
        sel = cls == c_
        if sel.any():
            bc[sel] = np.asarray(col) * (1 + 0.05 * mid[sel, None]); rough[sel] = rr_
            gr_ = sstep(0.4, 0.8, fbm(P[sel], 1 / 0.05, 2, 122) * 0.5 + 0.5) * (c_ != "wire_k")
            bc[sel] = bc[sel] * (1 - 0.3 * gr_[:, None]) + srgb(90, 84, 70) * 0.3 * gr_[:, None]
    sel = cls == "tape"
    if sel.any():
        bc[sel] = srgb(200, 190, 154) * (1 + 0.05 * mid[sel, None]); rough[sel] = 0.85
        dirt = sstep(0.4, 0.8, fbm(P[sel], 1 / 0.01, 2, 124) * 0.5 + 0.5); bc[sel] *= (1 - 0.15 * dirt)[:, None]
    sel = cls == "tape_k"
    if sel.any():
        bc[sel] = srgb(28, 28, 27); rough[sel] = 0.9; hgt[sel] += 0.03 * fbm(P[sel], 1 / 0.001, 1, 125)
    sel = cls == "bungee"
    if sel.any():
        wv = np.sin((x[sel] + y[sel] + z[sel]) / 0.0011) * np.sin((x[sel] - z[sel]) / 0.0013)
        bc[sel] = srgb(30, 30, 30) * (1 + 0.1 * wv[:, None]); fl = sstep(0.8, 0.95, fbm(P[sel], 1 / 0.002, 1, 126) * 0.5 + 0.5)
        bc[sel] = bc[sel] * (1 - fl[:, None]) + srgb(150, 140, 110) * fl[:, None]; rough[sel] = 0.85
    # ---------------- global: dust settles in corners and on upward faces, grime in recesses
    up = np.clip(ny, 0, 1)
    dust = np.clip(cav * 1.6, 0, 1) * (0.35 + 0.65 * up) * (0.6 + 0.4 * (low * 0.5 + 0.5)) * (cls != "glare")
    dust *= ~np.isin(cls, ["paper", "knob", "switch"])
    bc = bc * (1 - 0.30 * dust[:, None]) + srgb(98, 92, 80) * 0.30 * dust[:, None]; rough = rough + 0.12 * dust; metal *= (1 - 0.6 * dust)
    bc *= (0.80 + 0.20 * ao)[:, None]
    def img(vals, ch):
        a = np.zeros((H, W, ch), np.float32); a[idx] = vals.reshape(n, ch); return a
    from textures import save
    tag = INT_FILES[mat]
    BC = _dilate(img(np.clip(bc, 0, 1), 3), valid)
    ORM = _dilate(img(np.c_[np.clip(occ, 0, 1), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], 3), valid)
    NM = _dilate(_nmap_from_height(img(hgt, 1)[..., 0], valid, ISL, px_m * 1000), valid)
    from PIL import Image
    ORMh = np.asarray(Image.fromarray((ORM * 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BILINEAR), np.float32) / 255.0
    _audit_report(tag)
    return [save(out, f"T_Proto_{tag}_BC.jpg", BC, q=86), save(out, f"T_Proto_{tag}_N.jpg", NM, q=82),
            save(out, f"T_Proto_{tag}_ORM.jpg", ORMh, q=84)]


# =================================================================== instrument / console art (PIL, drawn at 2x then reduced)
SS = 4                    # panel art is drawn at 4x the 2048 layout grid and stored at 4096 (2x supersampled)
KS = SS // 2
_SCREWS = []
DIAL_W = (232, 230, 216); DIAL_G = (40, 176, 70); DIAL_Y = (236, 196, 40); DIAL_R = (214, 40, 30)
INSTR_MAKER = "KESTREL INSTR. CO."

def _font(sz, f=FONT):
    from PIL import ImageFont
    return ImageFont.truetype(f, max(6, int(sz)))

_CLIP = None     # (cx, cy, r) px: dial legends must keep their ink inside this circle (inside the tick ring)
_AUDIT = []      # (tag, margin_mm) for every printed line that sits on a card, placard, plate or tape

def _audit_report(name):
    """Print the text-fit audit: every logged line with its clearance to the edge of its card / label (mm)."""
    if not _AUDIT: return
    bad = [(t, m) for t, m in _AUDIT if m < 3.95]
    print(f"TEXTFIT {name}: {len(_AUDIT)} lines, min clearance {min(m for _, m in _AUDIT):.1f} mm, {len(bad)} under 4 mm")
    for t, m in bad: print(f"  TEXTFIT FAIL {t!r}: {m:.2f} mm")
    _AUDIT.clear()

def _ctext(d, xy, s, sz, fill=DIAL_W, f=FONT, anchor="mm", maxw=None, box=None, pxm=None, tag=None, margin=0.004):
    """Draw one line. Shrinks the font (never grows it) until the ink is at most maxw wide, stays inside the dial
    clip circle, and keeps >= margin (m, at pxm px per metre) from every side of box (x0, y0, x1, y1). Lines on a box
    are logged in _AUDIT with their real clearance in mm."""
    m = margin * pxm if (box is not None and pxm) else 0.0
    for _ in range(80):
        fnt = _font(sz, f); bb = fnt.getbbox(s, anchor=anchor)
        x0, y0, x1, y1 = xy[0] + bb[0], xy[1] + bb[1], xy[0] + bb[2], xy[1] + bb[3]
        ok = (maxw is None or x1 - x0 <= maxw)
        if box is not None and (x0 < box[0] + m or x1 > box[2] - m or y0 < box[1] + m or y1 > box[3] - m): ok = False
        if _CLIP is not None and box is None:
            cx, cy, r = _CLIP
            if max(math.hypot(px - cx, py - cy) for px in (x0, x1) for py in (y0, y1)) > r: ok = False
        if ok or sz <= 6: break
        sz *= 0.96
    d.text(xy, s, fill=fill, font=fnt, anchor=anchor)
    if box is not None and pxm and s.strip():
        _AUDIT.append((tag or s, min(x0 - box[0], box[2] - x1, y0 - box[1], box[3] - y1) / pxm * 1000.0))
    return sz

def _text_block(d, box, lines, sz, pxm, fill=(30, 30, 30), f=FONT_N, lead=1.30, align="c", margin=0.004, tag="", bold0=False, pad=0.0005):
    """Lay lines out top-down inside box (px) with >= margin (m) on every side: one common size that fits the height,
    then each line shrinks on its own if it is too wide. Returns the (x, y, size) used for each line."""
    x0, y0, x1, y1 = box; m = (margin + pad) * pxm
    n = max(1, len(lines)); ih = (y1 - y0) - 2 * m
    pitch = ih / n; sz = min(sz, pitch / lead); out = []
    for i, l in enumerate(lines):
        yc = y0 + m + pitch * (i + 0.5)
        ff = FONT if (bold0 and i == 0) else f
        if align == "c": xy, an = ((x0 + x1) / 2, yc), "mm"
        else: xy, an = (x0 + m, yc), "lm"
        s_ = _ctext(d, xy, l, sz, fill=fill, f=ff, anchor=an, maxw=(x1 - x0) - 2 * m, box=box, pxm=pxm, tag=f"{tag}:{l}", margin=margin) if l else sz
        out.append((xy[0], yc, s_))
    return out

def _polar(cx, cy, r, a): return (cx + r * math.sin(a), cy - r * math.cos(a))

def _arc_band(d, cx, cy, r0, r1, a0, a1, col):
    """Coloured arc band between radii r0..r1 from angle a0 to a1 (rad, clockwise from 12 o'clock)."""
    n = max(4, int(abs(a1 - a0) * 40)); aa = np.linspace(a0, a1, n)
    pts = [_polar(cx, cy, r1, a) for a in aa] + [_polar(cx, cy, r0, a) for a in aa[::-1]]
    d.polygon(pts, fill=col)

def _scale(d, cx, cy, R, v0, v1, a0, a1, major, minor, labels, lsz, r_lab=0.62, fmt=str, bands=(), redline=None, tick_in=0.80, lfont=FONT):
    global _CLIP
    clip_, _CLIP = _CLIP, None
    try: _scale_art(d, cx, cy, R, v0, v1, a0, a1, major, minor, labels, lsz, r_lab, fmt, bands, redline, tick_in, lfont)
    finally: _CLIP = clip_

def _scale_art(d, cx, cy, R, v0, v1, a0, a1, major, minor, labels, lsz, r_lab, fmt, bands, redline, tick_in, lfont):
    A = lambda v: a0 + (a1 - a0) * (v - v0) / (v1 - v0)
    for (b0, b1, col) in bands: _arc_band(d, cx, cy, R * 0.86, R * 0.93, A(b0), A(b1), col)
    v = v0
    while v <= v1 + 1e-9:
        a = A(v); big = abs((v - v0) / major - round((v - v0) / major)) < 1e-6
        r_in = R * (tick_in if big else (tick_in + 0.06))
        d.line([_polar(cx, cy, r_in, a), _polar(cx, cy, R * 0.93, a)], fill=DIAL_W, width=int(R * (0.035 if big else 0.018)))
        v += minor
    for lv in labels: _ctext(d, _polar(cx, cy, R * r_lab, A(lv)), fmt(lv), lsz, f=lfont)
    if redline is not None:
        a = A(redline); d.line([_polar(cx, cy, R * 0.72, a), _polar(cx, cy, R * 0.95, a)], fill=DIAL_R, width=int(R * 0.05))

def _dial(kind, S):
    """Dial face art; every legend keeps its ink inside the tick ring (0.80 R), at least 4 mm inside the bezel."""
    global _CLIP
    _CLIP = (S / 2, S / 2, S * 0.47 * 0.80)
    try: return _dial_art(kind, S)
    finally: _CLIP = None

def _dial_art(kind, S):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (S, S), (16, 16, 16)); d = ImageDraw.Draw(im); c = S / 2; R = S * 0.47
    sz = S * 0.085; ssz = S * 0.055; tsz = S * 0.045
    a0, a1 = -2.36, 2.36
    if kind in ("airspeed", "airspeed_g"):
        _scale(d, c, c, R, 0, 160, a0, a1, 10, 5, range(20, 161, 20), sz, bands=[(20, 130, DIAL_G)], redline=150)
        _ctext(d, (c, c - R * 0.28), "AIRSPEED", tsz); _ctext(d, (c, c + R * 0.30), "KNOTS", ssz)
    elif kind in ("altimeter", "altimeter_g"):
        _scale(d, c, c, R, 0, 1000, 0, 2 * math.pi * 0.998, 100, 20, range(0, 1000, 100), sz * 1.15, fmt=lambda v: str(v // 100))
        _ctext(d, (c, c - R * 0.30), "ALT", tsz); _ctext(d, (c, c + R * 0.22), "100 FEET", tsz * 0.8)
        d.rectangle([c + R * 0.18, c - R * 0.09, c + R * 0.50, c + R * 0.09], fill=(6, 6, 6), outline=(90, 90, 86), width=2)
        _ctext(d, (c + R * 0.34, c), "2992", tsz * 0.95, f=FONT_N)
        _ctext(d, (c - R * 0.34, c + R * 0.02), "IN.HG", tsz * 0.6)
    elif kind == "attitude":
        sky, gnd = (128, 132, 134), (26, 26, 26)
        d.rectangle([0, 0, S, c + R * 0.05], fill=sky); d.rectangle([0, c + R * 0.05, S, S], fill=gnd)
        d.line([(0, c + R * 0.05), (S, c + R * 0.05)], fill=DIAL_W, width=int(S * 0.012))
        for k, pv in enumerate((-0.40, -0.25, 0.25, 0.40)):
            w_ = R * (0.32 if abs(pv) > 0.3 else 0.22); yy = c + R * 0.05 - pv * R
            d.line([(c - w_, yy), (c + w_, yy)], fill=(20, 20, 20) if pv > 0 else DIAL_W, width=int(S * 0.008))
        for a in (-60, -30, -20, -10, 0, 10, 20, 30, 60):
            r_in = R * (0.78 if a % 30 == 0 else 0.84)
            d.line([_polar(c, c, r_in, math.radians(a)), _polar(c, c, R * 0.94, math.radians(a))], fill=DIAL_W, width=int(S * 0.014))
        d.polygon([_polar(c, c, R * 0.92, 0), _polar(c, c, R * 0.80, -0.08), _polar(c, c, R * 0.80, 0.08)], fill=DIAL_W)
        o = (240, 140, 30)    # fixed miniature aircraft
        d.line([(c - R * 0.55, c), (c - R * 0.18, c), (c - R * 0.08, c + R * 0.08), (c, c), (c + R * 0.08, c + R * 0.08), (c + R * 0.18, c), (c + R * 0.55, c)],
               fill=o, width=int(S * 0.022), joint="curve")
        d.ellipse([c - S * 0.014, c - S * 0.014, c + S * 0.014, c + S * 0.014], fill=o)
        _ctext(d, (c, c + R * 0.62), "PULL TO CAGE", tsz * 0.7)
    elif kind in ("tach", "tach_g"):
        _scale(d, c, c, R, 0, 120, a0, a1, 10, 2, range(0, 121, 20), sz, bands=[(97, 100, DIAL_G)], redline=103)
        _scale(d, c, c, R * 0.62, 0, 400, a0, a1, 100, 25, (100, 200, 300), ssz, r_lab=0.62, tick_in=0.84, bands=[(294, 324, DIAL_G)])
        _ctext(d, (c, c - R * 0.12), "ROTOR", tsz * 0.8); _ctext(d, (c, c + R * 0.10), "ENGINE", tsz * 0.8)
        _ctext(d, (c, c + R * 0.70), "RPM %", tsz * 0.85)
    elif kind == "vsi":
        A = lambda v: -math.pi / 2 + v * math.radians(28)
        for v in np.arange(-6, 6.01, 0.5):
            big = abs(v - round(v)) < 1e-6
            d.line([_polar(c, c, R * (0.78 if big else 0.85), A(v)), _polar(c, c, R * 0.93, A(v))], fill=DIAL_W, width=int(R * (0.035 if big else 0.018)))
        for v in (0, 1, 2, 3, 4, 5, 6): _ctext(d, _polar(c, c, R * 0.62, A(v)), str(v), sz)
        for v in (1, 2, 3, 4, 5): _ctext(d, _polar(c, c, R * 0.62, A(-v)), str(v), sz)
        _ctext(d, (c + R * 0.05, c - R * 0.30), "UP", tsz); _ctext(d, (c + R * 0.05, c + R * 0.30), "DOWN", tsz)
        _ctext(d, (c + R * 0.22, c - R * 0.05), "VERTICAL SPEED", tsz * 0.55); _ctext(d, (c + R * 0.22, c + R * 0.08), "1000 FT/MIN", tsz * 0.55)
    elif kind == "turn":
        for a in (0.0, -0.42, 0.42):
            w_ = 0.07
            d.polygon([_polar(c, c, R * 0.93, a - w_), _polar(c, c, R * 0.93, a + w_), _polar(c, c, R * 0.72, a + w_ * 0.6), _polar(c, c, R * 0.72, a - w_ * 0.6)],
                      fill=DIAL_W if a == 0 else (16, 16, 16), outline=DIAL_W, width=3)
        _ctext(d, (c - R * 0.55, c - R * 0.15), "L", sz); _ctext(d, (c + R * 0.55, c - R * 0.15), "R", sz)
        _ctext(d, (c, c + R * 0.18), "2 MIN TURN", tsz * 0.8)
        tb = [c - R * 0.55, c + R * 0.42, c + R * 0.55, c + R * 0.66]
        d.rounded_rectangle(tb, radius=R * 0.12, fill=(200, 196, 170), outline=DIAL_W, width=2)
        d.line([(c - R * 0.12, tb[1]), (c - R * 0.12, tb[3])], fill=(16, 16, 16), width=3); d.line([(c + R * 0.12, tb[1]), (c + R * 0.12, tb[3])], fill=(16, 16, 16), width=3)
        d.ellipse([c - R * 0.10, c + R * 0.44, c + R * 0.10, c + R * 0.64], fill=(10, 10, 10))
    elif kind == "n1":
        _scale(d, c, c, R, 0, 110, a0, a1, 10, 2, range(0, 111, 20), sz, bands=[(60, 100, DIAL_G)], redline=101)
        _ctext(d, (c, c - R * 0.28), "GAS PROD", tsz * 0.85); _ctext(d, (c, c + R * 0.30), "% RPM", ssz)
    elif kind == "torque":
        _scale(d, c, c, R, 0, 60, a0, a1, 10, 2, range(0, 61, 10), sz, bands=[(0, 46, DIAL_G), (46, 50, DIAL_Y)], redline=50)
        _ctext(d, (c, c - R * 0.28), "TORQUE", tsz); _ctext(d, (c, c + R * 0.30), "PSI", ssz)
    elif kind == "egt":
        _scale(d, c, c, R, 0, 10, a0, a1, 1, 0.5, range(0, 11, 2), sz * 1.2, bands=[(4, 6.1, DIAL_G)], redline=6.25)
        _ctext(d, (c, c - R * 0.28), "EXH TEMP", tsz * 1.1); _ctext(d, (c, c + R * 0.32), "°C x100", ssz * 1.2)
    elif kind == "fuel":
        _scale(d, c, c, R, 0, 12, a0, a1, 2, 1, range(0, 13, 2), sz * 1.2, bands=[(0, 1.5, DIAL_Y)])
        _ctext(d, (c, c - R * 0.28), "FUEL", tsz * 1.2); _ctext(d, (c, c + R * 0.32), "LBS x100", ssz * 1.1)
    elif kind in ("engoil", "xmsnoil"):
        _scale(d, c, c, R, 0, 100, math.radians(-150), math.radians(-30), 25, 12.5, (0, 50, 100), ssz * 1.3, bands=[(25, 90, DIAL_G)], redline=95)
        _scale(d, c, c, R, 0, 150, math.radians(150), math.radians(30), 50, 25, (0, 50, 150), ssz * 1.3, bands=[(30, 110, DIAL_G)], redline=120)
        _ctext(d, (c, c + R * 0.62), "ENG OIL" if kind == "engoil" else "XMSN OIL", tsz * 1.2)
        _ctext(d, (c - R * 0.40, c + R * 0.05), "PSI", ssz * 1.2); _ctext(d, (c + R * 0.40, c + R * 0.05), "°C", ssz * 1.2)
    elif kind == "clock":
        for m_ in range(60):
            a = m_ / 60 * 2 * math.pi; big = m_ % 5 == 0
            d.line([_polar(c, c, R * (0.80 if big else 0.87), a), _polar(c, c, R * 0.93, a)], fill=DIAL_W, width=int(R * (0.04 if big else 0.015)))
        for h in range(1, 13): _ctext(d, _polar(c, c, R * 0.64, h / 12 * 2 * math.pi), str(h), sz * 1.25)
        _ctext(d, (c, c + R * 0.30), "8 DAY", tsz * 0.9)
    elif kind == "ammeter":
        _scale(d, c, c, R, 0, 1.0, a0, a1, 0.2, 0.05, (0, 0.2, 0.4, 0.6, 0.8, 1.0), sz * 1.1, fmt=lambda v: f"{v:.1f}".replace("0.", ".") if v < 1 else "1.0",
               redline=1.0)
        _ctext(d, (c, c - R * 0.28), "LOADMETER", tsz * 0.9); _ctext(d, (c, c + R * 0.32), "DC GEN", ssz * 1.1)
    elif kind == "t_strain":
        _scale(d, c, c, R, -10, 10, a0, a1, 5, 1, (-10, -5, 0, 5, 10), sz * 1.25, redline=8.5)
        _ctext(d, (c, c - R * 0.30), "STRAIN", tsz * 1.6); _ctext(d, (c, c + R * 0.12), "ue x100", ssz * 1.4)
    elif kind == "t_vib":
        _scale(d, c, c, R, 0, 2.0, a0, a1, 0.5, 0.1, (0, 0.5, 1.0, 1.5, 2.0), sz * 1.2, fmt=lambda v: f"{v:.1f}", bands=[(0, 0.8, DIAL_G)], redline=1.5)
        _ctext(d, (c, c - R * 0.30), "VIB", tsz * 1.8); _ctext(d, (c, c + R * 0.12), "G  1/REV", ssz * 1.4)
    elif kind == "t_amps":
        _scale(d, c, c, R, 0, 150, a0, a1, 50, 10, (0, 50, 100, 150), sz * 1.25, redline=120)
        _ctext(d, (c, c - R * 0.30), "TURRET", tsz * 1.5); _ctext(d, (c, c + R * 0.12), "AMPS", ssz * 1.6)
    elif kind == "t_flap":
        _scale(d, c, c, R, -12, 12, a0, a1, 4, 2, (-12, -8, -4, 0, 4, 8, 12), sz * 1.0)
        _ctext(d, (c, c - R * 0.30), "FLAP", tsz * 1.8); _ctext(d, (c, c + R * 0.12), "DEG", ssz * 1.6)
    elif kind == "stopwatch":
        d.ellipse([c - R, c - R, c + R, c + R], fill=(214, 208, 190))
        for m_ in range(60):
            a = m_ / 60 * 2 * math.pi; big = m_ % 5 == 0
            d.line([_polar(c, c, R * (0.78 if big else 0.86), a), _polar(c, c, R * 0.95, a)], fill=(20, 20, 20), width=int(R * (0.04 if big else 0.015)))
        for v in range(5, 61, 5): _ctext(d, _polar(c, c, R * 0.62, v / 60 * 2 * math.pi), str(v), sz * 1.0, fill=(20, 20, 20))
        d.line([(c, c), _polar(c, c, R * 0.85, 1.1)], fill=(180, 30, 26), width=int(R * 0.03))
    # flight-test grease pencil on the glass: limit ticks and a scrawled target band
    gp = {"torque": [(50 / 60, DIAL_R), (32 / 60, DIAL_Y)], "n1": [(1.0, DIAL_R)], "egt": [(6.1 / 10, DIAL_R)], "tach": [(0.86, DIAL_R), (0.80, DIAL_Y)],
          "t_vib": [(0.6, DIAL_R)], "t_strain": [(0.88, DIAL_R), (0.12, DIAL_R)], "airspeed": [(140 / 160, DIAL_R)]}
    for (f_, col) in gp.get(kind, ()):
        a = a0 + (a1 - a0) * f_; wcol = tuple(int(0.75 * v + 0.25 * 120) for v in col)
        for k_ in range(3):
            j = (k_ - 1) * 0.012
            d.line([_polar(c, c, R * 0.70, a + j), _polar(c, c, R * 1.0, a + j * 0.6)], fill=wcol, width=max(2, int(R * 0.035)))
    if kind not in ("attitude", "clock", "engoil", "xmsnoil", "stopwatch") and not kind.startswith("t_"):
        _ctext(d, (c, c + R * 0.50), INSTR_MAKER, S * 0.026, fill=(150, 148, 140))
    return im

def _compass_card(S):
    from PIL import Image, ImageDraw
    Wc = int(S * 1.25); im = Image.new("RGB", (Wc, S), (12, 12, 12)); d = ImageDraw.Draw(im)
    win = [Wc * 0.08, S * 0.22, Wc * 0.92, S * 0.70]
    d.rectangle(win, fill=(30, 30, 28))
    hdg = 342.0; ppd = Wc * 0.84 / 70
    for deg in range(int(hdg - 40), int(hdg + 41)):
        x = Wc / 2 + (deg - hdg) * ppd
        if not (win[0] < x < win[2]): continue
        dd = deg % 360
        if dd % 5 == 0:
            d.line([(x, win[1]), (x, win[1] + S * (0.10 if dd % 10 == 0 else 0.06))], fill=DIAL_W, width=3)
        if dd % 30 == 0:
            lab = {0: "N", 90: "E", 180: "S", 270: "W"}.get(dd, str(dd // 10))
            _ctext(d, (x, win[1] + S * 0.25), lab, S * 0.17)
    d.line([(Wc / 2, win[1] - S * 0.06), (Wc / 2, win[3] + S * 0.04)], fill=(235, 140, 30), width=5)
    _ctext(d, (Wc / 2, S * 0.85), "STBY COMPASS", S * 0.07, fill=(150, 148, 140))
    return im.resize((S, S))

def _rotated_text(s, sz, fill=DIAL_W, f=FONT, angle=-90):
    from PIL import Image, ImageDraw
    fnt = _font(sz, f); bb = fnt.getbbox(s)
    im = Image.new("RGBA", (bb[2] + 8, int(sz * 1.35) + 4), (0, 0, 0, 0)); ImageDraw.Draw(im).text((4, 2), s, font=fnt, fill=fill)
    return im.rotate(angle, expand=True)

def _region_mapper(rg, w, h):
    x0, y0, x1, y1 = [v * SS for v in REGION[rg]]
    return lambda pu, pv: (x0 + (pu / w + 0.5) * (x1 - x0), y0 + (0.5 - pv / h) * (y1 - y0))

def _screw(d, x, y, r, col=(70, 70, 68)):
    _SCREWS.append((x, y, r))
    d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(14, 14, 14), width=1)
    d.line([(x - r * 0.7, y - r * 0.2), (x + r * 0.7, y + r * 0.2)], fill=(16, 16, 16), width=max(1, int(r * 0.35)))

def bake_panel(out):
    from PIL import Image, ImageDraw
    _SCREWS.clear()
    S2 = PATLAS * SS; PANEL_BG = (24, 24, 24)
    im = Image.new("RGB", (S2, S2), PANEL_BG); d = ImageDraw.Draw(im)
    # dial cells
    for nm in list(CELL) + list(EXTRA_CELLS):
        x0, y0, x1, y1 = [v * SS for v in cell_px(nm)]
        im.paste(_compass_card(x1 - x0) if nm == "compass" else _dial(nm, x1 - x0), (x0, y0))
    rng = np.random.default_rng(5)
    _test_art(im, d)
    def face(rg, gauges, w, h, labels, placards=()):
        x0, y0, x1, y1 = [v * SS for v in REGION[rg]]
        g = (np.asarray(Image.effect_noise((x1 - x0, y1 - y0), 6)).astype(np.float32) - 128) * 0.15
        base = np.clip(np.array(PANEL_BG, np.float32)[None, None] + g[..., None], 0, 255).astype(np.uint8)
        im.paste(Image.fromarray(base), (x0, y0))
        mp = _region_mapper(rg, w, h); pxm = (x1 - x0) / w
        for (nm, pu, pv, dia) in gauges:
            cx, cy = mp(pu, pv); rr = (dia / 2 + 0.007) * pxm
            for a in (0.785, 2.356, 3.927, 5.498):
                _screw(d, cx + rr * 1.05 * math.cos(a), cy + rr * 1.05 * math.sin(a), 0.0028 * pxm)
        for (s, pu, pv, sz) in labels:
            cx, cy = mp(pu, pv); _ctext(d, (cx, cy), s, sz * pxm, fill=(214, 212, 200))
        for (lines, pu, pv, sz, col, bg) in placards:
            # placard cut to the text plus 5 mm all round (ink keeps >= 4 mm from the cut edge)
            cx, cy = mp(pu, pv); fnt = _font(sz * pxm)
            wmax = max(fnt.getbbox(l, anchor="mm")[2] - fnt.getbbox(l, anchor="mm")[0] for l in lines)
            pitch = sz * pxm * 1.25; hh = pitch * (len(lines) - 1) + sz * pxm * 0.80; pad = 0.005 * pxm
            bx_ = [cx - wmax / 2 - pad, cy - hh / 2 - pad, cx + wmax / 2 + pad, cy + hh / 2 + pad]
            d.rectangle(bx_, fill=bg, outline=(10, 10, 10), width=2 * KS)
            for i, l in enumerate(lines):
                _ctext(d, (cx, cy - hh / 2 + sz * pxm * 0.40 + pitch * i), l, sz * pxm, fill=col, box=bx_, pxm=pxm, tag=rg + " placard")
        # edge screws
        for t in np.linspace(0.04, 0.96, 9):
            for (xx, yy) in ((x0 + t * (x1 - x0), y0 + 0.012 * pxm), (x0 + t * (x1 - x0), y1 - 0.012 * pxm)):
                _screw(d, xx, yy, 0.0026 * pxm)
    wp, hp = PANEL_P["w"] - 0.004, PANEL_P["h"] - 0.004
    face("panel_p", GAUGES_P, wp, hp,
         [("GEN", 0.21, -0.085, 0.007), ("BATT", 0.24, -0.085, 0.007), ("INV", 0.27, -0.085, 0.007), ("ON", 0.24, -0.123, 0.005),
          ("GOV EMER", 0.275, -0.172, 0.0055), ("PNL LT", 0.21, -0.172, 0.0055), ("MASTER CAUT", 0.24, -0.128 - 0.044, 0.0045),
          ("INST LT", -0.29, 0.155, 0.0055)],
         [(["EXPERIMENTAL AIRCRAFT", "TEST FLIGHT ONLY"], -0.12, -0.155, 0.0068, (20, 20, 20), (206, 168, 44))])
    mp = _region_mapper("panel_p", wp, hp); pxm = (REGION["panel_p"][2] - REGION["panel_p"][0]) * SS / wp
    _tape(im, mp(-0.242, -0.150), 0.092 * pxm, 0.018 * pxm, -1.5, ["MAX TQ 50 / N1 100%"], (176, 52, 40), pxm=pxm)
    wg, hg = PANEL_G["w"] - 0.004, PANEL_G["h"] - 0.004
    face("panel_g", GAUGES_G, wg, hg,
         [("MASTER ARM", 0.15, 0.085, 0.0075), ("TURRET", 0.13, 0.027, 0.0058), ("RKT", 0.17, 0.027, 0.0058),
          ("STOW", 0.13, -0.07, 0.0058), ("SLEW", 0.16, -0.07, 0.0058), ("ELEV", 0.19, -0.07, 0.0058), ("ARMED", 0.21, 0.027, 0.0052),
          ("SIGHT", 0.10, -0.07, 0.0058)],
         [(["GUNNER", "NO FLIGHT CONTROL ACTION", "WITHOUT PILOT CONSENT"], -0.07, -0.072, 0.0062, (20, 20, 20), (206, 168, 44))])
    # caution panel: 2 x 8 lamp capsules, dim amber glass when off
    x0, y0, x1, y1 = [v * SS for v in REGION["caution"]]
    d.rectangle([x0, y0, x1, y1], fill=(18, 18, 18))
    leg = ["ENG OIL", "PRESS", "XMSN OIL", "PRESS", "XMSN OIL", "HOT", "FUEL", "LOW", "FUEL", "FILTER", "GOV", "EMER", "DC GEN", "OUT", "INVERTER", "OUT",
           "ENG", "CHIP", "XMSN", "CHIP", "FUEL", "PUMP", "HYD", "PRESS", "ENG", "ICING", "LOW", "RPM", "ENGINE", "FIRE", "MASTER", "CAUTION"]
    cw, ch = (x1 - x0) / 2, (y1 - y0 - 40 * SS) / 8
    _ctext(d, ((x0 + x1) / 2, y0 + 20 * SS), "CAUTION", 15 * SS, fill=(214, 212, 200))
    for k in range(16):
        i, j = k % 2, k // 2
        bx0, by0 = x0 + i * cw + 8 * SS, y0 + 40 * SS + j * ch + 5 * SS
        red = leg[2 * k + 1] in ("FIRE", "CAUTION")
        d.rectangle([bx0, by0, bx0 + cw - 16 * SS, by0 + ch - 10 * SS], fill=(84, 26, 20) if red else (92, 70, 26), outline=(6, 6, 6), width=3 * KS)
        cxx = bx0 + (cw - 16 * SS) / 2; hc = ch - 10 * SS; cap_ = [bx0, by0, bx0 + cw - 16 * SS, by0 + hc]; pxc = (x1 - x0) / 0.11
        for j_, yo in ((0, -0.0021), (1, 0.0021)):
            _ctext(d, (cxx, by0 + hc / 2 + yo * pxc), leg[2 * k + j_], 10.5 * SS, fill=(26, 18, 10), box=cap_, pxm=pxc, tag="caution capsule", margin=0.0040)
    # consoles: reader faces +Z, so legends are rotated a quarter turn (image right = forward)
    def console_art(rg, wq, hq, items, panels):
        x0, y0, x1, y1 = [v * SS for v in REGION[rg]]
        g = (np.asarray(Image.effect_noise((x1 - x0, y1 - y0), 6)).astype(np.float32) - 128) * 0.15
        im.paste(Image.fromarray(np.clip(np.array(PANEL_BG, np.float32)[None, None] + g[..., None], 0, 255).astype(np.uint8)), (x0, y0))
        mp = _region_mapper(rg, wq, hq); pxm = (x1 - x0) / wq
        for (pu0, pu1, title) in panels:
            a_ = mp(pu0, hq / 2 - 0.004); b_ = mp(pu1, -hq / 2 + 0.004)
            d.rectangle([a_[0], a_[1], b_[0], b_[1]], outline=(120, 120, 114), width=2 * SS)
            for (xx, yy) in ((a_[0] + 0.006 * pxm, a_[1] + 0.006 * pxm), (b_[0] - 0.006 * pxm, a_[1] + 0.006 * pxm),
                             (a_[0] + 0.006 * pxm, b_[1] - 0.006 * pxm), (b_[0] - 0.006 * pxm, b_[1] - 0.006 * pxm)):
                _screw(d, xx, yy, 0.0026 * pxm)
            t = _rotated_text(title, 0.0065 * pxm); cx_, cy_ = mp(pu0 + 0.012, 0.0)
            im.paste(t, (int(cx_ - t.width / 2), int(cy_ - t.height / 2)), t)
        for (s, pu, pv, sz) in items:
            if s.startswith("#"):   # frequency window
                cx_, cy_ = mp(pu, pv); hw = 0.016 * pxm; hh = 0.007 * pxm
                d.rectangle([cx_ - hh, cy_ - hw, cx_ + hh, cy_ + hw], fill=(6, 6, 6), outline=(90, 90, 86), width=2 * KS)
                t = _rotated_text(s[1:], 0.0075 * pxm, fill=(226, 222, 200), f=FONT_N); im.paste(t, (int(cx_ - t.width / 2), int(cy_ - t.height / 2)), t)
                continue
            t = _rotated_text(s, sz * pxm); cx_, cy_ = mp(pu - 0.019, pv)
            im.paste(t, (int(cx_ - t.width / 2), int(cy_ - t.height / 2)), t)
    console_art("console_pl", 0.77, 0.11, [("FUEL", 0.12, 0.035, 0.0045), ("START", 0.15, 0.035, 0.0045), ("IGN", 0.18, 0.035, 0.0045),
                ("FUEL VLV", 0.24, 0.035, 0.0040), ("GOV", 0.28, 0.035, 0.0045), ("DE-ICE", 0.12, -0.035, 0.0040), ("IDLE", 0.20, -0.035, 0.0045),
                ("FIRE", 0.27, -0.035, 0.0045), ("NAV", -0.25, 0.03, 0.0045), ("BCN", -0.21, 0.03, 0.0045), ("SRCH", -0.17, 0.03, 0.0045),
                ("FLOOD DIM - BRT", -0.21, -0.025, 0.0042)],
                [(0.08, 0.33, "ENGINE"), (-0.36, -0.07, "LIGHTS")])
    console_art("console_pr", 0.77, 0.12, [("#121.50", -0.28, -0.035, 0), ("VOL", -0.20, -0.035, 0.005), ("#243.0", -0.12, 0.0, 0), ("SQL", 0.0, 0.0, 0.005),
                ("PWR", 0.03, 0.0, 0.005), ("ICS", 0.06, 0.0, 0.005), ("#03", 0.20, -0.035, 0), ("CHAN", 0.28, -0.035, 0.005)],
                [(-0.36, -0.07, "VHF COMM"), (-0.07, 0.11, "UHF  /  ICS"), (0.13, 0.36, "FM  LIAISON")])
    console_art("console_gr", 0.59, 0.13, [("TUR", -0.25, 0.013, 0.005), ("RKT", -0.22, 0.013, 0.005), ("PAIRS", -0.19, 0.013, 0.005), ("JETT", -0.25, -0.048, 0.005),
                ("QTY", 0.22, -0.025, 0.005), ("SIGHT", 0.27, 0.013, 0.005), ("ARMED", 0.27, -0.048, 0.005)],
                [(-0.29, -0.15, "ARMAMENT"), (0.16, 0.29, "SIGHT")])
    console_art("console_gl", 0.59, 0.13, [("ICS", 0.25, 0.013, 0.005), ("RADIO", 0.28, 0.013, 0.005), ("VOL", 0.26, -0.055, 0.005)], [(0.20, 0.29, "INTERPHONE")])
    # circuit breakers: label under each button
    names = ["GEN FLD", "BATT RLY", "INV", "START", "IGN", "FUEL PMP", "FUEL QTY", "GOV", "ENG INST", "XMSN INST", "CAUT LT", "FIRE DET", "ANTI-ICE",
             "NAV LT", "BCN", "SRCH LT", "SRCH CTL", "FLOOD", "INST LT", "PNL LT", "PITOT HT", "TURN", "ATT", "COMPASS", "CLOCK", "VHF",
             "UHF", "FM", "ICS", "TURRET", "TUR CTL", "SIGHT", "RKT ARM", "RKT FIRE", "JETT", "CAM", "TEST INST", "TEST REC", "SPARE"]
    amps = [35, 50, 10, 5, 5, 10, 5, 5, 5, 5, 5, 5, 15, 5, 5, 15, 5, 5, 5, 5, 10, 5, 5, 5, 5, 5, 5, 5, 5, 25, 5, 5, 5, 10, 5, 5, 5, 5, 5]
    mp = _region_mapper("breakers", 0.58, 0.19); x0, y0, x1, y1 = [v * SS for v in REGION["breakers"]]; pxm = (x1 - x0) / 0.58
    for k in range(39):
        i, j = k % 13, k // 13
        cx_, cy_ = mp(-0.26 + 0.042 * i, 0.05 - 0.06 * j)
        _ctext(d, (cx_, cy_ - 0.0115 * pxm), str(amps[k]), 0.0055 * pxm, fill=(214, 212, 200))
        _ctext(d, (cx_, cy_ + 0.013 * pxm), names[k], 0.0042 * pxm, fill=(214, 212, 200), f=FONT_N, maxw=0.034 * pxm)
    _ctext(d, mp(0.0, 0.085), "CIRCUIT BREAKERS  -  PULL TO OPEN", 0.006 * pxm, fill=(214, 212, 200))
    # rear bulkhead placard and the cockpit data plate: every line laid out with >= 4 mm to the plate edge
    x0, y0, x1, y1 = [v * SS for v in REGION["placards"]]; pxm = (x1 - x0) / PLACARD_REAR[0]
    d.rectangle([x0, y0, x1, y1], fill=(206, 168, 44))
    d.rectangle([x0 + 0.0018 * pxm, y0 + 0.0018 * pxm, x1 - 0.0018 * pxm, y1 - 0.0018 * pxm], outline=(20, 20, 20), width=max(2, int(0.0007 * pxm)))
    lines = ["WARNING", "THIS AIRCRAFT IS AN EXPERIMENTAL", "TEST ARTICLE AND HAS NOT BEEN", "CERTIFIED FOR TACTICAL USE.", "",
             "MAX GROSS WEIGHT  6600 LB", "CREW 2  -  NO PASSENGERS", "INSTRUMENTATION RACK AFT OF", "THIS BULKHEAD  -  DO NOT STEP"]
    _text_block(d, (x0, y0, x1, y1), lines, 0.007 * pxm, pxm, fill=(20, 20, 20), f=FONT_N, bold0=True, tag="rear placard", margin=0.0045)
    x0, y0, x1, y1 = [v * SS for v in REGION["dataplate"]]; pxm = (x1 - x0) / 0.12
    g = (np.asarray(Image.effect_noise((x1 - x0, y1 - y0), 12)).astype(np.float32) - 128) * 0.25
    brushed = np.clip(170 + g + 6 * np.sin(np.arange(x1 - x0)[None, :] * 0.9), 0, 255).astype(np.uint8)
    im.paste(Image.fromarray(np.dstack([brushed] * 3)), (x0, y0))
    d.rectangle([x0 + 0.0008 * pxm, y0 + 0.0008 * pxm, x1 - 0.0008 * pxm, y1 - 0.0008 * pxm], outline=(40, 40, 40), width=max(2, int(0.0004 * pxm)))
    pl = [MAKER, "WICHITA FALLS, TEXAS", "MODEL  XH-         TEST ARTICLE NO. 2", "SERIAL  " + SERIAL + "        MFD  AUG 1962",
          "CONTRACT  DA-44-177-TC-1029", "ENGINE  ONE  T53-L-9  (BAILED)", "INSPECTED  R.M.   /   ACCEPTED  ---"]
    # screws sit in the corners, so the text block is held 6.5 mm in from the left and right edges
    lay = _text_block(d, (x0 + 0.0025 * pxm, y0, x1 - 0.0025 * pxm, y1), pl, 0.0042 * pxm, pxm, fill=(30, 30, 30), f=FONT_N, bold0=True, tag="data plate")
    xc_, yc_, s3 = lay[2]; fN = _font(s3, FONT_N); l3 = pl[2]; wl3 = fN.getlength(l3); xs = xc_ - wl3 / 2 + fN.getlength("MODEL  XH-")
    d.rectangle([xs + 0.0003 * pxm, yc_ - s3 * 0.42, xs + fN.getlength("        ") - 0.0003 * pxm, yc_ + s3 * 0.42], fill=(10, 10, 10))   # designation blocked out
    for (xx, yy) in ((x0 + 0.0026 * pxm, y0 + 0.0026 * pxm), (x1 - 0.0026 * pxm, y0 + 0.0026 * pxm), (x0 + 0.0026 * pxm, y1 - 0.0026 * pxm), (x1 - 0.0026 * pxm, y1 - 0.0026 * pxm)):
        _screw(d, xx, yy, 0.0011 * pxm, (120, 120, 116))
    # sight eyepiece glass and the needle-white patch
    d.ellipse([2016 * SS, 2016 * SS, 2032 * SS, 2032 * SS], fill=(28, 40, 48))
    d.rectangle([(PATLAS - 12) * SS, (PATLAS - 12) * SS, S2, S2], fill=(236, 234, 226))
    _audit_report("panel")
    from textures import save
    OUTP = PATLAS * 2; f_ = SS / 2.0
    arr = np.asarray(im.resize((OUTP, OUTP), Image.LANCZOS), np.float32) / 255.0
    del im, d
    bc, hgt, rough, metal, occ = _panel_maps(arr, OUTP, f_)
    x0, y0, x1, y1 = [int(v * OUTP / PATLAS) for v in REGION["nocat"]]
    nb, nh, nr, nm_, no = _nocat_maps(x1 - x0)
    bc[y0:y1, x0:x1] = nb; hgt[y0:y1, x0:x1] = nh; rough[y0:y1, x0:x1] = nr; metal[y0:y1, x0:x1] = nm_; occ[y0:y1, x0:x1] = no
    return [save(out, "T_Proto_Panel_BC.jpg", bc, q=88), save(out, "T_Proto_Panel_N.jpg", _panel_nmap(hgt, OUTP), q=84),
            save(out, "T_Proto_Panel_ORM.jpg", np.dstack([occ, rough, metal]), q=86, size=(PATLAS, PATLAS))]

def _nocat_maps(S):
    """'No cats' prohibition placard (riveted painted aluminium disc), in service for a while: red ring and slash a little
    faded, white yellowed and grimy toward the rim, fine scuffs, two small chips at the rim to bare metal, a greasy
    thumbprint. Returns BC, height, roughness, metal, occlusion at S x S (the disc fills the cell)."""
    from PIL import Image, ImageDraw
    U = S * 2; im = Image.new("RGB", (U, U), (200, 30, 35)); d = ImageDraw.Draw(im)
    P_ = lambda x, y: (U / 2 + x * U / 2, U / 2 + y * U / 2)          # x right, y down, unit = sign radius
    RED, WHITE, CAT = (198, 32, 36), (236, 234, 226), (22, 22, 21)
    d.ellipse([*P_(-0.80, -0.80), *P_(0.80, 0.80)], fill=WHITE)
    # house-cat head: round wide head with full cheeks, short wide-set ears with rounded tips, soft cheek tufts,
    # two whisker gaps per side
    d.ellipse([*P_(-0.47, -0.27), *P_(0.47, 0.45)], fill=CAT)                                                     # head
    for sx in (1, -1):
        d.ellipse([*P_(sx * 0.17 - 0.30, 0.02), *P_(sx * 0.17 + 0.30, 0.44)], fill=CAT)                       # full cheeks
        d.polygon([P_(sx * 0.08, -0.20), P_(sx * 0.24, -0.43), P_(sx * 0.285, -0.47), P_(sx * 0.33, -0.465), P_(sx * 0.355, -0.43),
                   P_(sx * 0.45, -0.06)], fill=CAT)                                                               # short ear, rounded tip
        d.polygon([P_(sx * 0.44, 0.17), P_(sx * 0.53, 0.27), P_(sx * 0.42, 0.31)], fill=CAT)                     # soft cheek tuft
    for sx in (1, -1):
        for (y0w, y1w) in ((0.24, 0.20), (0.31, 0.33)):
            d.line([P_(sx * 0.20, y0w), P_(sx * 0.62, y1w)], fill=WHITE, width=max(2, int(U * 0.011)))
    # slash over the cat, top-left to bottom-right, then the ring over the slash ends
    hw = 0.105 / math.sqrt(2)
    d.polygon([P_(-0.80 + hw, -0.80 - hw), P_(0.80 + hw, 0.80 - hw), P_(0.80 - hw, 0.80 + hw), P_(-0.80 - hw, -0.80 + hw)], fill=RED)
    ring = Image.new("L", (U, U), 0); dr = ImageDraw.Draw(ring)
    dr.ellipse([*P_(-1.0, -1.0), *P_(1.0, 1.0)], fill=255); dr.ellipse([*P_(-0.78, -0.78), *P_(0.78, 0.78)], fill=0)
    im.paste(Image.new("RGB", (U, U), RED), (0, 0), ring)
    scuff = Image.new("L", (U, U), 0); ds = ImageDraw.Draw(scuff); rng = np.random.default_rng(31)
    for _ in range(70):
        a, rr_, ln, th = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0.0, 0.95)), rng.uniform(0.03, 0.16), rng.uniform(-0.5, 0.5)
        cx, cy = rr_ * math.cos(a), rr_ * math.sin(a)
        ds.line([P_(cx, cy), P_(cx + ln * math.cos(th), cy + ln * math.sin(th))], fill=int(rng.uniform(60, 200)), width=max(1, U // 900))
    im = im.rotate(-2.0, resample=Image.BICUBIC, fillcolor=RED)            # fitted a couple of degrees off true
    arr = np.asarray(im.resize((S, S), Image.LANCZOS), np.float32) / 255.0
    scf = np.asarray(scuff.resize((S, S), Image.LANCZOS), np.float32) / 255.0
    yy, xx = (np.mgrid[0:S, 0:S].astype(np.float32) + 0.5) / S * 2 - 1
    rad = np.hypot(xx, yy); ang = np.arctan2(yy, xx)
    lum = arr.mean(2); red = (arr[..., 0] - arr[..., 2]) > 0.3; white = lum > 0.75
    n1 = _noise2((S, S), max(4, S // 24), 41); n2 = _noise2((S, S), max(2, S // 90), 42); n3 = _noise2((S, S), max(2, S // 10), 43)
    # sun-faded red, yellowed white grimier toward the rim, cat black slightly greyed
    arr = np.where(red[..., None], arr * (1 - 0.22) + np.array((0.86, 0.46, 0.42)) * 0.22 + 0.02 * n1[..., None], arr)
    edge = np.clip((rad - 0.35) / 0.45, 0, 1) ** 1.5
    yel = np.clip(0.18 + 0.45 * edge + 0.10 * n1, 0, 1)
    grime = np.clip(edge * (0.25 + 0.35 * (n2 * 0.5 + 0.5)) + 0.08 * n3, 0, 1)
    wcol = arr * (1 - 0.35 * yel[..., None]) + np.array((0.84, 0.78, 0.60)) * 0.35 * yel[..., None]
    wcol = wcol * (1 - 0.30 * grime[..., None]) + np.array((0.45, 0.41, 0.33)) * 0.30 * grime[..., None]
    arr = np.where(white[..., None], wcol, arr)
    blk = lum < 0.2; arr = np.where(blk[..., None], arr + 0.035, arr)
    # rim grime in the joint with the panel, all colours
    rg = np.clip((rad - 0.93) / 0.07, 0, 1); arr = arr * (1 - 0.35 * rg[..., None])
    # fine scuffs: lighter where the paint is burnished, a touch darker on the white
    arr = np.where(white[..., None], arr * (1 - 0.10 * scf[..., None]), arr + 0.10 * scf[..., None] * (1 - arr))
    hgt = -0.02 * scf + 0.004 * n2
    rough = 0.65 + 0.04 * n1 - 0.10 * scf
    metal = np.zeros((S, S), np.float32); occ = np.ones((S, S), np.float32)
    # two small chips at the rim down to bare aluminium, darker paint edge around them
    for a0, rr_, sz in ((2.35, 0.96, 0.055), (-0.55, 0.97, 0.035), (1.05, 0.985, 0.022)):
        cx, cy = rr_ * math.cos(a0), rr_ * math.sin(a0)
        dd = np.hypot((xx - cx) * (1 + 0.6 * math.cos(a0) ** 2), (yy - cy) * (1 + 0.6 * math.sin(a0) ** 2)) / sz + 0.35 * n2
        ch = np.clip((1.0 - dd) / 0.12, 0, 1); rim_ = np.clip((1.25 - dd) / 0.12, 0, 1) - ch
        arr = arr * (1 - ch[..., None]) + np.array((0.62, 0.63, 0.62)) * (0.9 + 0.1 * n2[..., None]) * ch[..., None]
        arr *= (1 - 0.25 * rim_[..., None]); hgt -= 0.05 * ch; rough = rough * (1 - ch) + 0.38 * ch; metal = np.maximum(metal, 0.85 * ch)
    # four painted rivets on the ring, paint worn off the crowns
    for a0 in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
        cx, cy = 0.89 * math.cos(a0), 0.89 * math.sin(a0); dd = np.hypot(xx - cx, yy - cy) / 0.045
        dome = np.clip(1 - dd * dd, 0, 1); crown = np.clip((0.45 - dd) / 0.2, 0, 1) * (0.5 + 0.5 * (n2 > -0.2))
        hgt += 0.09 * dome; occ *= np.where((dd > 1) & (dd < 1.35), 0.75, 1)
        arr = arr * (1 - 0.7 * crown[..., None]) + np.array((0.60, 0.60, 0.58)) * 0.7 * crown[..., None]
        metal = np.maximum(metal, 0.8 * crown); rough = rough * (1 - crown) + 0.4 * crown
    # greasy thumbprint on the white, lower left: concentric ridges, glossier, faintly darker
    fx, fy = (xx + 0.40) * math.cos(0.5) + (yy - 0.30) * math.sin(0.5), -(xx + 0.40) * math.sin(0.5) + (yy - 0.30) * math.cos(0.5)
    fr = np.hypot(fx / 0.15, fy / 0.20); fm = np.clip((1 - fr) / 0.35, 0, 1) * (0.55 + 0.45 * np.sin(fr * 0.20 * S / 9.0 * 2 * math.pi) ** 2)
    rough -= 0.24 * fm; arr *= (1 - 0.05 * fm[..., None])
    hgt -= 0.04 * np.clip((rad - 0.985) / 0.015, 0, 1)
    occ *= 1 - 0.25 * np.clip((rad - 0.95) / 0.05, 0, 1)
    return np.clip(arr, 0, 1), hgt.astype(np.float32), np.clip(rough, 0.3, 0.9), metal, occ

def _tape(im, cxy, w, h, ang, lines, ink=(30, 30, 30), pxm=None):
    """Strip of cream masking tape with torn ends and grease-pencil / marker writing, pasted rotated by ang degrees.
    The writing keeps >= 4 mm from the long edges and from the deepest point of the torn ends (pxm px per metre)."""
    from PIL import Image, ImageDraw
    W_, H_ = int(w), int(h); t = Image.new("RGBA", (W_, H_), (0, 0, 0, 0)); dt = ImageDraw.Draw(t)
    rng = np.random.default_rng(int(cxy[0]) % 997)
    poly = [(0, 0)] + [(W_ * k / 8, rng.uniform(0, H_ * 0.06)) for k in range(1, 8)] + [(W_, 0)]
    poly += [(W_ - rng.uniform(0, H_ * 0.15), H_ * k / 5) for k in range(1, 5)] + [(W_, H_)]
    poly += [(W_ * k / 8, H_ - rng.uniform(0, H_ * 0.06)) for k in range(7, 0, -1)] + [(0, H_)] + [(rng.uniform(0, H_ * 0.15), H_ * k / 5) for k in range(4, 0, -1)]
    dt.polygon(poly, fill=(206, 196, 160, 255))
    a = np.asarray(t).astype(np.float32); g = _noise2((H_, W_), max(2, H_ // 3), 7)
    a[..., :3] *= (1 + 0.05 * g[..., None]); yy = np.abs(np.arange(H_)[:, None] / H_ - 0.5) * 2
    a[..., :3] *= (1 - 0.18 * yy ** 3)[..., None]
    t = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); dt = ImageDraw.Draw(t)
    tear = H_ * 0.15
    _text_block(dt, (tear, 0, W_ - tear, H_), lines, H_ * 0.9, pxm, fill=ink + (235,), f=FONT_N, lead=1.0, tag="tape")
    t = t.rotate(ang, resample=Image.BICUBIC, expand=True)
    im.paste(t, (int(cxy[0] - t.size[0] / 2), int(cxy[1] - t.size[1] / 2)), t)

def _test_art(im, d):
    """Face art for the bolt-on flight-test kit: cluster plate, toggle box, clipboard test card."""
    from PIL import Image, ImageDraw
    # cluster plate: brushed aluminium, black embossed label tape under each gauge, four screws
    x0, y0, x1, y1 = [v * SS for v in REGION["testpanel"]]; W_, H_ = x1 - x0, y1 - y0
    g = (np.asarray(Image.effect_noise((W_, H_), 10)).astype(np.float32) - 128) * 0.2
    br = np.clip(150 + g + 5 * np.sin(np.arange(W_)[None, :] * 0.7 + g * 0.05), 0, 255).astype(np.uint8)
    im.paste(Image.fromarray(np.dstack([br, br, (br * 0.98).astype(np.uint8)])), (x0, y0))
    pxm = W_ / 0.196
    for i_, lab in enumerate(("STRAIN", "VIB", "TUR AMP", "FLAP")):
        cx = x0 + (0.5 + (-0.0705 + 0.047 * i_) / 0.196) * W_; cy = y0 + (0.5 - 0.005 / 0.056) * H_
        d.ellipse([cx - 0.0185 * pxm, cy - 0.0185 * pxm, cx + 0.0185 * pxm, cy + 0.0185 * pxm], fill=(20, 20, 20))
        # embossed label tape cut to the text plus 4.5 mm all round, between the dial and the plate edge
        ly = y0 + (0.5 + 0.0205 / 0.056) * H_
        fnt = _font(0.0034 * pxm); bb = fnt.getbbox(lab, anchor="mm"); pad = 0.0045 * pxm
        lb = [cx + bb[0] - pad, ly + bb[1] - pad, cx + bb[2] + pad, ly + bb[3] + pad]
        d.rectangle(lb, fill=(16, 16, 18))
        _ctext(d, (cx, ly), lab, 0.0034 * pxm, fill=(222, 222, 214), box=lb, pxm=pxm, tag="cluster label")
    for (sx, sy) in ((0.006, 0.006), (0.190, 0.006), (0.006, 0.050), (0.191, 0.049)):
        _screw(d, x0 + sx * pxm, y0 + sy * pxm, 0.0022 * pxm, (112, 112, 108))
    # toggle box lid: grey primer, hand-lettered white paint-pen labels, masking-tape title
    x0, y0, x1, y1 = [v * SS for v in REGION["testbox"]]; W_, H_ = x1 - x0, y1 - y0; pxm = W_ / 0.096
    g = (np.asarray(Image.effect_noise((W_, H_), 14)).astype(np.float32) - 128) * 0.12
    im.paste(Image.fromarray(np.clip(np.dstack([92 + g, 94 + g, 92 + g]), 0, 255).astype(np.uint8)), (x0, y0))
    P_ = lambda pu, pv: (x0 + (0.5 + pu / 0.096) * W_, y0 + (0.5 - pv / 0.077) * H_)
    lid = (x0, y0, x1, y1)
    for (lab, pu) in (("EVENT", -0.033), ("CINE", -0.011), ("OSC", 0.011), ("CAL", 0.033)):
        _ctext(d, P_(pu, -0.004), lab, 0.0048 * pxm, fill=(228, 226, 214), f=FONT_N, maxw=0.019 * pxm, box=lid, pxm=pxm, tag="toggle lid")
        _ctext(d, P_(pu, 0.024), "ON", 0.0036 * pxm, fill=(228, 226, 214), f=FONT_N, box=lid, pxm=pxm, tag="toggle lid")
    _ctext(d, P_(0.033 - 0.0145, -0.024), "REC", 0.004 * pxm, fill=(228, 226, 214), f=FONT_N, box=lid, pxm=pxm, tag="toggle lid")
    _tape(im, P_(-0.018, -0.0265), 0.054 * pxm, 0.0135 * pxm, 2.5, ["TEST INST - R.M."], (40, 40, 40), pxm=pxm)
    # clipboard test card: typed card, ruled table, pencil entries; nothing printed in the bands under the clip and
    # the two bungee cords (top 10 %, bottom 11 %), >= 4 mm clear of every edge
    x0, y0, x1, y1 = [v * SS for v in REGION["clipcard"]]; W_, H_ = x1 - x0, y1 - y0
    g = (np.asarray(Image.effect_noise((W_, H_), 8)).astype(np.float32) - 128) * 0.06
    im.paste(Image.fromarray(np.clip(np.dstack([214 + g, 206 + g, 184 + g]), 0, 255).astype(np.uint8)), (x0, y0))
    pxm = W_ / CLIPCARD[0]
    yt, yb = y0 + H_ * CLIPCARD_BANDS[0], y1 - H_ * CLIPCARD_BANDS[1]
    _test_card(d, (x0, yt, x1, yb), pxm, ["FLT TEST CARD  7", "ROTOR VIB SURVEY"],
               ["PT", "KIAS", "RPM", "VIB"], [("1", "60", "324", ".42"), ("2", "80", "324", ".51"), ("3", "100", "322", ".58"),
                                             ("4", "120", "320", ".71"), ("5", "140", "318", "")],
               ["OSC ON 3 SEC EACH PT", "EVENT AT STAB'D"], "clip card", pencil=(3, 0.72))
    # kneeboard card (gunner): only the window between the kneeboard clamp and the pocket lip is printed
    x0, y0, x1, y1 = [v * SS for v in REGION["kneecard"]]; W_, H_ = x1 - x0, y1 - y0
    g = (np.asarray(Image.effect_noise((W_, H_), 8)).astype(np.float32) - 128) * 0.06
    im.paste(Image.fromarray(np.clip(np.dstack([206 + g, 200 + g, 180 + g]), 0, 255).astype(np.uint8)), (x0, y0))
    pxm = W_ / KNEECARD[0]
    _test_card(d, (x0, y0 + KNEECARD[2] * pxm, x1, y0 + KNEECARD[3] * pxm), pxm, ["TEST CARD  12-B"],
               ["PT", "KIAS", "TQ", "ROTOR"], [("1", "60", "32", "324"), ("2", "80", "38", "324"), ("3", "100", "45", "322"),
                                             ("4", "120", "54", "320"), ("5", "140", "63", "318")],
               ["REC ON AT EACH PT"], "kneeboard card", pencil=(2, 0.30))
    # pilot's before-takeoff data card in its holder: item left, value right, dot leaders between
    x0, y0, x1, y1 = [v * SS for v in REGION["datacard"]]; W_, H_ = x1 - x0, y1 - y0
    g = (np.asarray(Image.effect_noise((W_, H_), 8)).astype(np.float32) - 128) * 0.06
    im.paste(Image.fromarray(np.clip(np.dstack([200 + g, 194 + g, 172 + g]), 0, 255).astype(np.uint8)), (x0, y0))
    pxm = W_ / DATACARD[0]; m = 0.0045 * pxm
    rows = [("CYCLIC TRIM", "SET"), ("FUEL VALVE", "ON"), ("GOV", "AUTO"), ("CAUTION LTS", "OUT"), ("RPM", "324"), ("INST", "CHECK")]
    out = _text_block(d, (x0, y0, x1, y0 + 0.16 * H_), ["BEFORE TAKEOFF"], 0.0075 * pxm, pxm, fill=(30, 30, 32), f=FONT, tag="data card")
    d.line([(x0 + m, y0 + 0.16 * H_), (x1 - m, y0 + 0.16 * H_)], fill=(60, 60, 62), width=max(2, int(0.0004 * pxm)))
    rb = (x0, y0 + 0.15 * H_, x1, y1); n_ = len(rows); pitch = (rb[3] - rb[1] - 2 * m) / n_
    for i, (a_, b_) in enumerate(rows):
        yc = rb[1] + m + pitch * (i + 0.5); sz_ = min(0.0052 * pxm, pitch / 1.3)
        _ctext(d, (x0 + m, yc), f"{i + 1}. {a_}", sz_, fill=(30, 30, 32), f=FONT_N, anchor="lm", box=(x0, y0, x1, y1), pxm=pxm, tag="data card")
        _ctext(d, (x1 - m, yc), b_, sz_, fill=(30, 30, 32), f=FONT_N, anchor="rm", box=(x0, y0, x1, y1), pxm=pxm, tag="data card")
        fa = _font(sz_, FONT_N); la = fa.getlength(f"{i + 1}. {a_}"); lb_ = fa.getlength(b_)
        xx = x0 + m + la + 0.002 * pxm
        while xx < x1 - m - lb_ - 0.002 * pxm:
            d.ellipse([xx - 0.0004 * pxm, yc + 0.0012 * pxm, xx + 0.0004 * pxm, yc + 0.002 * pxm], fill=(60, 60, 62)); xx += 0.0016 * pxm
    # oscillograph nameplate: satin aluminium, black fill, four screws
    x0, y0, x1, y1 = [v * SS for v in REGION["recplate"]]; W_, H_ = x1 - x0, y1 - y0; pxm = W_ / RECPLATE[0]
    g = (np.asarray(Image.effect_noise((W_, H_), 10)).astype(np.float32) - 128) * 0.2
    br = np.clip(160 + g + 5 * np.sin(np.arange(W_)[None, :] * 0.8), 0, 255).astype(np.uint8)
    im.paste(Image.fromarray(np.dstack([br, br, br])), (x0, y0))
    d.rectangle([x0 + 0.0012 * pxm, y0 + 0.0012 * pxm, x1 - 0.0012 * pxm, y1 - 0.0012 * pxm], outline=(40, 40, 40), width=max(2, int(0.0006 * pxm)))
    for (sx, sy) in ((0.0035, 0.0035), (RECPLATE[0] - 0.0035, 0.0035), (0.0035, RECPLATE[1] - 0.0035), (RECPLATE[0] - 0.0035, RECPLATE[1] - 0.0035)):
        _screw(d, x0 + sx * pxm, y0 + sy * pxm, 0.0018 * pxm, (112, 112, 108))
    _text_block(d, (x0 + 0.004 * pxm, y0, x1 - 0.004 * pxm, y1), ["OSCILLOGRAPH", "CEC TYPE 5-124", "DO NOT OPEN IN FLT"], 0.0075 * pxm, pxm,
                fill=(26, 26, 26), f=FONT_N, bold0=True, tag="recorder plate")
    # masking-tape flags on the test cables: marker-pen channel tags
    for k_, lab in enumerate(FLAG_TEXT):
        x0, y0, x1, y1 = [v * SS for v in REGION["flag%d" % k_]]; W_, H_ = x1 - x0, y1 - y0; pxm = W_ / FLAG[0]
        g = (np.asarray(Image.effect_noise((W_, H_), 6)).astype(np.float32) - 128) * 0.08
        im.paste(Image.fromarray(np.clip(np.dstack([204 + g, 194 + g, 158 + g]), 0, 255).astype(np.uint8)), (x0, y0))
        _text_block(d, (x0, y0, x1, y1), lab, 0.008 * pxm, pxm, fill=(34, 34, 44), f=FONT_N, lead=1.15, tag="flag")

def _test_card(d, box, pxm, head, cols, rows, notes, tag, pencil=None):
    """Typed test card inside box (px): centred heading, ruled table with fixed columns, notes; >= 4 mm margins."""
    x0, y0, x1, y1 = box; m = 0.0045 * pxm; ink = (40, 40, 46)
    n = len(head) + 1 + len(rows) + 1 + len(notes); pitch = (y1 - y0 - 2 * m) / n; sz = min(0.0072 * pxm, pitch / 1.35)
    y = y0 + m + pitch * 0.5
    for i, l in enumerate(head):
        _ctext(d, ((x0 + x1) / 2, y), l, sz * (1.08 if i == 0 else 1.0), fill=ink, f=FONT if i == 0 else FONT_N, box=box, pxm=pxm, tag=tag); y += pitch
    tx0, tx1 = x0 + m + 0.002 * pxm, x1 - m - 0.002 * pxm; cw = (tx1 - tx0) / len(cols)
    ty0 = y - pitch * 0.5 + pitch * 0.15
    for r_, cells in enumerate([cols] + list(rows)):
        yc = ty0 + pitch * (r_ + 0.5)
        for c_, txt in enumerate(cells):
            if txt: _ctext(d, (tx0 + cw * (c_ + 0.5), yc), txt, sz, fill=ink if r_ else (24, 24, 28), f=FONT if r_ == 0 else FONT_N,
                           maxw=cw - 0.002 * pxm, box=box, pxm=pxm, tag=tag)
    tb = ty0 + pitch * (len(rows) + 1); lw = max(1, int(0.00025 * pxm))
    for r_ in range(len(rows) + 2): d.line([(tx0, ty0 + pitch * r_), (tx1, ty0 + pitch * r_)], fill=(120, 116, 104), width=lw)
    for c_ in range(len(cols) + 1): d.line([(tx0 + cw * c_, ty0), (tx0 + cw * c_, tb)], fill=(120, 116, 104), width=lw)
    y = tb + pitch * 0.85
    for l in notes:
        _ctext(d, ((x0 + x1) / 2, y), l, sz, fill=ink, f=FONT_N, box=box, pxm=pxm, tag=tag); y += pitch
    if pencil:   # pencil tick against a row and a grease-pencil underline
        r_, fx = pencil; yc = ty0 + pitch * (r_ + 0.5)
        d.line([(tx1 - cw * 0.20, yc + pitch * 0.05), (tx1 - cw * 0.12, yc + pitch * 0.28), (tx1 - cw * 0.02, yc - pitch * 0.30)], fill=(70, 70, 90), width=max(2, int(0.0005 * pxm)))
        d.line([(x0 + (x1 - x0) * fx - cw * 0.6, tb + pitch * 0.85 + pitch * 0.42), (x0 + (x1 - x0) * fx + cw * 0.6, tb + pitch * 0.85 + pitch * 0.40)],
               fill=(150, 60, 50), width=max(2, int(0.0006 * pxm)))

def _noise2(shape, cell, seed):
    from PIL import Image
    rng = np.random.default_rng(seed); h, w = shape
    g = rng.random((max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return np.asarray(Image.fromarray(g).resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC), np.float32)[cell:cell + h, cell:cell + w] * 2 - 1

def _panel_nmap(hgt, S):
    px_mm = 0.636 / (PATLAS * 2 * (1024 / PATLAS)) * 1000      # panel_p scale, mm per px
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5 / px_mm; gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5 / px_mm
    n = np.dstack([-gx, gy, np.ones_like(hgt)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5

def _panel_maps(arr, S, f_):
    """Normal/ORM detail for the instrument art: black crinkle finish, engraved (paint-filled) legends, screw and Dzus heads,
    edge wear to dull grey along the plate edges and around the knobs; matte dial faces, glossy caution lenses, metal plate."""
    sc = S / PATLAS
    lum = arr.mean(2)
    black = np.zeros((S, S), bool); dials = np.zeros((S, S), bool); kind = np.zeros((S, S), np.int8)
    def R(rg): x0, y0, x1, y1 = [int(v * sc) for v in REGION[rg]]; return slice(y0, y1), slice(x0, x1)
    for rg in ("panel_p", "panel_g", "console_pl", "console_pr", "console_gl", "console_gr", "breakers", "caution"):
        black[R(rg)] = True
    for nm in list(CELL) + list(EXTRA_CELLS):
        x0, y0, x1, y1 = [int(v * sc) for v in cell_px(nm)]; dials[y0:y1, x0:x1] = True
    rough = np.full((S, S), 0.6, np.float32); metal = np.zeros((S, S), np.float32); occ = np.ones((S, S), np.float32)
    hgt = np.zeros((S, S), np.float32)
    cr = np.abs(_noise2((S, S), 3, 1)) * 0.6 + np.abs(_noise2((S, S), 7, 2)) * 0.4
    hgt += np.where(black & ~dials, 0.05 * cr, 0)
    letter = black & ~dials & (lum > 0.40)
    hgt -= 0.07 * letter
    rough[black] = 0.80 + 0.05 * cr[black]; rough[letter] = 0.72
    rough[dials] = 0.62
    cl = R("caution"); cm = np.zeros((S, S), bool); cm[cl] = True
    lamp = cm & ((arr[..., 0] - arr[..., 2]) > 0.12); rough[lamp] = 0.18; hgt[lamp] += 0.15
    dp = R("dataplate"); rough[dp] = 0.38; metal[dp] = 0.9
    pl = R("placards"); rough[pl] = 0.55
    yy, xx = np.mgrid[0:S, 0:S]
    for (x, y, r) in _SCREWS:
        x, y, r = x / f_, y / f_, r / f_
        if r < 0.8: continue
        x0, x1, y0, y1 = int(x - r - 2), int(x + r + 3), int(y - r - 2), int(y + r + 3)
        if x0 < 0 or y0 < 0 or x1 > S or y1 > S: continue
        dx, dy = xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y; d = np.hypot(dx, dy) / r
        dome = np.clip(1 - d * d, 0, 1); slot = (np.abs(dx * 0.2 - dy) < 0.25 * r) & (d < 0.85)
        hgt[y0:y1, x0:x1] += 0.25 * dome - 0.2 * slot; metal[y0:y1, x0:x1] = np.maximum(metal[y0:y1, x0:x1], 0.6 * (d < 1))
        rough[y0:y1, x0:x1] = np.where(d < 1, 0.48, rough[y0:y1, x0:x1])
        occ[y0:y1, x0:x1] *= np.where((d > 1) & (d < 1.5), 0.8, 1)
    # wear: plate edges and knob surrounds go to dull grey, glossier
    wear = np.zeros((S, S), np.float32)
    brk = np.abs(_noise2((S, S), 9, 3)) * 0.7 + np.abs(_noise2((S, S), 3, 4)) * 0.3
    for rg in ("panel_p", "panel_g", "console_pl", "console_pr", "console_gl", "console_gr", "breakers"):
        x0, y0, x1, y1 = [int(v * sc) for v in REGION[rg]]
        sy, sx = slice(y0, y1), slice(x0, x1)
        de = np.minimum(np.minimum(xx[sy, sx] - x0, x1 - 1 - xx[sy, sx]), np.minimum(yy[sy, sx] - y0, y1 - 1 - yy[sy, sx])).astype(np.float32)
        wear[sy, sx] = np.maximum(wear[sy, sx], np.clip(1 - de / 14.0, 0, 1))
    for (u, v, rr) in _knob_px(S):
        x0, x1, y0, y1 = max(int(u - 3 * rr), 0), min(int(u + 3 * rr), S), max(int(v - 3 * rr), 0), min(int(v + 3 * rr), S)
        d = np.hypot(xx[y0:y1, x0:x1] - u, yy[y0:y1, x0:x1] - v) / rr
        ang = np.arctan2(yy[y0:y1, x0:x1] - v, xx[y0:y1, x0:x1] - u)
        side_ = 0.55 + 0.45 * np.cos(ang - 1.0)                        # thumbs come from one side
        wear[y0:y1, x0:x1] = np.maximum(wear[y0:y1, x0:x1], 0.85 * np.clip(1.15 - d / 2.2, 0, 1) * (d > 0.9) * side_)
    w_ = np.clip(wear * (0.35 + 0.9 * brk) - 0.35, 0, 1) * 2.2
    w_ = np.clip(w_, 0, 1) * black * ~letter * ~dials
    arr = arr * (1 - 0.8 * w_[..., None]) + np.array((0.27, 0.27, 0.26), np.float32) * 0.8 * w_[..., None]
    rough -= 0.22 * w_; hgt -= 0.03 * w_
    return arr, hgt, rough, metal, occ

def _knob_px(S):
    """Panel-atlas pixel positions of the switches/knobs mounted on the face plates (from the recorded layouts)."""
    out = []
    faces = [it for it in lod0() if it.mat == "panel" and it.part.endswith("_face")]
    for p in _SWPOS.values():
        for it in faces:
            P_, UV = it.m.P, it.m.UV
            if len(P_) != 4: continue
            e1, e2 = P_[1] - P_[0], P_[2] - P_[0]
            nn = np.cross(e1, e2); nn /= np.linalg.norm(nn)
            if abs(np.dot(p - P_[0], nn)) > 0.01: continue
            A = np.c_[e1, e2]; ab = np.linalg.lstsq(A, p - P_[0], rcond=None)[0]
            if not (-0.01 <= ab[0] <= 1.01 and -0.01 <= ab[1] <= 1.01): continue
            uv = UV[0] + ab[0] * (UV[1] - UV[0]) + ab[1] * (UV[2] - UV[0])
            scl = np.linalg.norm((UV[1] - UV[0]) * S) / np.linalg.norm(e1)
            out.append((uv[0] * S, uv[1] * S, 0.0085 * scl)); break
    return out


# =================================================================== small textures: canopy, lenses, rotor blur
def bake_small(out):
    from PIL import Image, ImageDraw
    from textures import save
    rng = np.random.default_rng(9)
    # canopy acrylic: slight blue-grey tint; BLEND alpha 0.08-0.12 rising in the edge haze (sills, rear and front ends); polishing
    # arcs, a few hard scratches and the wiper sweep on the windshield. Roughness map (G): 0.02 polished, scratches / arcs / haze rougher
    Wc, Hc = 1024, 512
    u = (np.arange(Wc) + 0.5) / Wc; v = (np.arange(Hc) + 0.5) / Hc; U, V = np.meshgrid(u, v)
    P2 = np.c_[U.ravel() * 6, V.ravel() * 3, np.zeros(U.size)]
    # (the windshield faces forward, so it occupies the last few % of U: only a thin band there, the view ahead stays clear)
    haze = (0.55 * sstep(0.70, 0.97, V) + 0.30 * sstep(0.04, 0.0, U) + 0.15 * sstep(0.990, 1.0, U)).ravel()
    haze = np.clip(haze * (0.7 + 0.3 * (fbm(P2, 2.0, 3, 91) * 0.5 + 0.5)), 0, 1)
    sc = Image.new("L", (Wc * 2, Hc * 2), 0); d = ImageDraw.Draw(sc)
    for _ in range(260):
        cx, cy = rng.uniform(0, Wc * 2), rng.uniform(0, Hc * 2); r = rng.uniform(40, 600); a0 = rng.uniform(0, 360); da = rng.uniform(3, 25)
        d.arc([cx - r, cy - r, cx + r, cy + r], a0, a0 + da, fill=int(rng.uniform(60, 200)), width=1)
    for _ in range(60):
        x0, y0 = rng.uniform(0, Wc * 2), rng.uniform(0, Hc * 2); L = rng.uniform(10, 90); a = rng.uniform(0, math.pi)
        d.line([(x0, y0), (x0 + L * math.cos(a), y0 + L * math.sin(a))], fill=int(rng.uniform(120, 255)), width=1)
    scr = np.asarray(sc.resize((Wc, Hc), Image.LANCZOS), np.float32).ravel() / 255.0
    # wiper sweep: fine concentric arcs on the windshield band, centred below its lower edge
    wp = Image.new("L", (Wc * 2, Hc * 2), 0); dw = ImageDraw.Draw(wp)
    u0 = (Z_WS - Z_CR) / (Z_CF - Z_CR); cxw, cyw = (0.5 * (u0 + 1.0)) * Wc * 2, Hc * 2 * 1.05
    for k in range(70):
        r = Hc * 2 * rng.uniform(0.25, 0.85); a0 = rng.uniform(205, 235); da = rng.uniform(60, 105)
        dw.arc([cxw - r, cyw - r, cxw + r, cyw + r], a0, a0 + da, fill=int(rng.uniform(40, 120)), width=1)
    wip = np.asarray(wp.resize((Wc, Hc), Image.LANCZOS), np.float32).ravel() / 255.0 * sstep(u0 - 0.02, u0 + 0.02, U.ravel())
    alpha = np.clip(0.09 + 0.16 * haze + 0.10 * scr + 0.02 * wip, 0, 0.40)
    col = np.tile(np.array((0.80, 0.86, 0.90)), (U.size, 1))
    col = col * (1 - 0.35 * haze[:, None]) + np.array((0.86, 0.84, 0.76)) * 0.35 * haze[:, None]
    col = col * (1 - scr[:, None]) + np.array((0.95, 0.95, 0.95)) * scr[:, None]
    rgh = np.clip(0.02 + 0.30 * scr + 0.06 * wip + 0.16 * haze, 0.02, 0.45)
    names = [save(out, "T_Proto_Canopy_BC.png", col.reshape(Hc, Wc, 3), alpha=alpha.reshape(Hc, Wc)),
             save(out, "T_Proto_Canopy_ORM.png", np.dstack([np.ones((Hc, Wc)), rgh.reshape(Hc, Wc), np.zeros((Hc, Wc))]))]
    # lens colours, 4 x 4 cells of 16 px (see LENS_UV)
    L = np.zeros((64, 64, 3)); A = np.zeros((64, 64))
    cells = {(0, 0): ((0.85, 0.06, 0.04), 0.78), (1, 0): ((0.06, 0.72, 0.30), 0.78), (2, 0): ((0.96, 0.95, 0.90), 0.45),
             (3, 0): ((0.80, 0.05, 0.04), 0.72), (0, 1): ((0.93, 0.95, 0.96), 0.30), (1, 1): ((0.70, 0.06, 0.05), 0.80)}
    for (i, j), (c, a) in cells.items():
        L[j * 16:(j + 1) * 16, i * 16:(i + 1) * 16] = c; A[j * 16:(j + 1) * 16, i * 16:(i + 1) * 16] = a
    names.append(save(out, "T_Proto_Lens_BC.png", L, alpha=A))
    # rotor blur discs: planar (x, z) maps, centre = hub; two blade ghosts trailing against the rotation, concentric streaks
    for fn, Rm, chord, Sz, bands, rot in (("T_Proto_Blur_BC.png", R_MAIN, C_MAIN, 1024, [(6.40, 6.66, (0.91, 0.72, 0.13), 0.40)], 1),
                                          ("T_Proto_BlurTail_BC.png", R_TAIL, C_TAIL, 512,
                                           [(1.02, 1.10, (0.75, 0.13, 0.11), 0.42), (1.10, 1.18, (0.89, 0.88, 0.82), 0.42), (1.18, 1.295, (0.75, 0.13, 0.11), 0.42)], -1)):
        g = (np.arange(Sz) + 0.5) / Sz * 2 - 1; X, Y = np.meshgrid(g, g); r = np.hypot(X, Y) * Rm; th = np.arctan2(Y, X)
        sol = np.clip(2 * chord / (2 * math.pi * np.maximum(r, 0.05)), 0, 1)
        lag = np.mod(rot * th, math.pi)                   # angle behind each blade (two blades)
        ghost = 0.45 + 0.55 * np.exp(-lag / 0.5)
        streak = 0.78 + 0.22 * np.sin(r / Rm * 140 + 3 * np.sin(r / Rm * 31)) * np.sin(r / Rm * 57)
        a = np.clip(1.6 * sol, 0.05, 0.42) * ghost * streak
        a *= sstep(Rm * 0.06, Rm * 0.10, r) * sstep(Rm * 1.0, Rm * 0.985, r)
        col = np.dstack([np.full_like(r, 0.24), np.full_like(r, 0.25), np.full_like(r, 0.25)])
        for (r0, r1, c, aa) in bands:
            m = sstep(r0 - 0.01, r0 + 0.01, r) * sstep(r1 + 0.01, r1 - 0.01, r)
            col = col * (1 - m[..., None]) + np.array(c) * m[..., None]; a = a * (1 - m) + aa * ghost * m * sstep(Rm * 1.0, Rm * 0.985, r)
        names.append(save(out, fn, col, alpha=a))
    return names

def make_textures(out):
    os.makedirs(out, exist_ok=True)
    return bake_small(out) + bake_panel(out) + sum((bake_int(out, m) for m in INT_MATS), []) + bake_ext(out)


# =================================================================== rotor blur discs
def blur_disc(q, Rm, r0, axis, cone_deg=0.0):
    nr, ns = Lq(q, (7, 72), (3, 32))
    rs = np.linspace(r0, Rm, nr + 1); P, UV = [], []
    for r in rs:
        for k in range(ns):
            a = 2 * math.pi * k / ns; x, z = r * math.cos(a), r * math.sin(a); y = r * math.tan(D(cone_deg))
            P.append((x, y, z)); UV.append((0.5 + x / (2 * Rm), 0.5 + z / (2 * Rm)))
    I = []
    for i in range(nr):
        for k in range(ns):
            a, b = i * ns + k, i * ns + (k + 1) % ns; c, d_ = a + ns, b + ns
            I += [(a, c, b), (b, c, d_)]
    P = np.array(P); N = np.tile((0, 1.0, 0), (len(P), 1))
    m = Mesh(P, N, np.array(UV), np.array(I), "M"); fix_winding(m)
    if axis == "x":   # tail disc: plane YZ, face normal +X (outboard, port)
        m = m.xf(Rz(D(-90)))
    return m

def rotorblur_main(q):
    m = blur_disc(q, R_MAIN, 0.40, "y", 2.5); m.mat = "M_Proto_RotorBlur"
    return [m], []

def rotorblur_tail(q):
    m = blur_disc(q, R_TAIL, 0.12, "x"); m.mat = "M_Proto_RotorBlurTail"
    return [m], []


# =================================================================== colliders (convex hulls)
def chull(P, eps=1e-7):
    """Incremental 3D convex hull: returns Mesh (outward triangles) of the point set."""
    P = np.unique(np.round(np.asarray(P, float), 5), axis=0)
    c0 = P.mean(0)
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

def _fus_pts(z0, z1, nz=6, nl=13, nu=11):
    pts = []
    for z in np.linspace(z0, z1, nz):
        s = fus_section(z, nl, nu); pts += [(x, y, z) for x, y in s]
    return np.array(pts)

def _hull_items(names):
    pts = [it.m.P for it in _hull_src() if it.part in names]
    return np.vstack(pts)

def _hull_src():
    if "hsrc" not in _CACHE: _CACHE["hsrc"] = build_parts(2)
    return _CACHE["hsrc"]

def _sub(P, step):
    return P[::max(1, len(P) // step)] if len(P) > step else P

def _on(h, node):
    """Tag a hull with the breakable / moving node it rides (written under that node's holder)."""
    if h is not None: h.node = node
    return h

def gunship_hulls():
    """Convex hulls. None spans a break joint: the boom hulls end at the Z_JOINT station, wings/racks/exhaust/grille have their
    own, and each breakable part's hulls carry .node (moving_hulls) so they leave with it."""
    H = []
    for (z0, z1) in ((3.30, Z_TIP - 0.002), (0.88, 3.30), (-1.35, 0.88), (Z_JOINT, -1.35), (-5.6, Z_JOINT), (Z_END + 0.001, -5.6)):
        H.append(_on(chull(_fus_pts(z0, z1)), "TailBoom" if z1 <= Z_JOINT else None))
    src = _hull_src()
    def pts(pred): return np.vstack([it.m.P for it in src if pred(it)])
    H.append(_on(chull(_sub(pts(lambda it: it.part == "fin"), 300)), "TailBoom"))
    H.append(_on(chull(_sub(pts(lambda it: it.part == "tailskid"), 200)), "TailBoom") if any(it.part == "tailskid" for it in src) else None)
    H.append(_on(chull(_sub(pts(lambda it: it.part == "elevator"), 300)), "Elevator"))
    for nm, nd in (("wing_L", "StubWing_L"), ("wing_R", "StubWing_R")):
        H.append(_on(chull(_sub(pts(lambda it, nm=nm: it.part == nm), 300)), nd))
    for xh in (HP_X[0], HP_X[1], -HP_X[1], -HP_X[0]):
        H.append(_on(chull(_sub(pts(lambda it, xh=xh: it.part == "rack" and abs(it.m.P[:, 0].mean() - xh) < 0.2), 200)),
                     "StubWing_L" if xh > 0 else "StubWing_R"))
    # skids: straight tube and upturned toe per side; cross tubes in three pieces each
    for side in (1, -1):
        x = side * SKID_X
        sk = pts(lambda it, x=x: it.part in ("skid", "skid_shoe", "skid_toe") and abs(it.m.P[:, 0].mean() - x) < 0.2)
        H.append(chull(_sub(sk[sk[:, 2] <= 2.42], 300))); H.append(chull(_sub(sk[sk[:, 2] >= 2.38], 300)))
    for zc in (XT_F, XT_A):
        xt = pts(lambda it, zc=zc: it.part == "xtube" and abs(it.m.P[:, 2].mean() - zc) < 0.2)
        for (a, b) in ((0.80, 1.2), (-0.82, 0.82), (-1.2, -0.80)):
            seg = xt[(xt[:, 0] >= a) & (xt[:, 0] <= b)]
            H.append(chull(_sub(seg, 300)))
    # mast / hub (blades excluded), tail-rotor gearbox, chin turret volume (ring 0.62 under the recess)
    mh = pts(lambda it: it.part in ("mast", "yoke", "mastnut", "swash_up", "swash_lo", "mastboot", "trunnion"))
    H.append(chull(_sub(mh, 300)))
    gb = pts(lambda it: it.part in ("gearbox90",))
    H.append(_on(chull(_sub(gb, 200)), "TailBoom"))
    from core import hull_prism
    H.append(hull_prism(0.0, TURRET[2], 0.31, 0.31, TURRET[1] - 0.42, TURRET[1], 12))
    H.append(_on(chull(_sub(pts(lambda it: it.part == "exhaust"), 200)), "Exhaust"))
    H.append(_on(chull(_sub(seat_pts(pts(lambda it: it.part in ("grille_frame", "grille_louvre"))), 200)), "EngineCowl"))
    return [h for h in H if h is not None]


# =================================================================== sockets, lights, materials, registry
def _sock(name, p, fwd=(0, 0, 1), up=(0, 1, 0), parent=None):
    from gltf_writer import _quat_from_matrix
    z = np.asarray(fwd, float); z /= np.linalg.norm(z)
    y = np.asarray(up, float); y = y - z * np.dot(y, z); y /= np.linalg.norm(y)
    x = np.cross(y, z); R = np.c_[x, y, z]
    d = dict(name=name, pos=tuple(round(float(v), 5) for v in p), rot=tuple(float(v) for v in _quat_from_matrix(R)))
    if parent: d["parent"] = parent
    return d

PROBE = (0.0, 2.04, 2.04)                 # cockpit reflection-probe centre: between the stations, eye height, over the pilot glareshield
PROBE_EXT = (0.55, 0.60, 1.60)            # influence box half-extents (x, y, z) m
def _sockets():
    xf = surf_x(-0.95, 1.55, 1)
    zg = 0.5 * (Z_WS + Z_GD); zp = 0.5 * (Z_CA + Z_PD)
    S = [_sock("Turret", TURRET),
         _sock("HP_LO", (HP_X[0], RACK_Y0, HP_Z), parent="StubWing_L"), _sock("HP_LI", (HP_X[1], RACK_Y0, HP_Z), parent="StubWing_L"),
         _sock("HP_RI", (-HP_X[1], RACK_Y0, HP_Z), parent="StubWing_R"), _sock("HP_RO", (-HP_X[0], RACK_Y0, HP_Z), parent="StubWing_R"),
         _sock("GHW_L", (SKID_X, SKID_Y, GHW_Z)), _sock("GHW_R", (-SKID_X, SKID_Y, GHW_Z)),
         _sock("Seat_Gunner", H_GUN), _sock("Seat_Pilot", H_PIL),
         _sock("Eye_Gunner", EYE_GUN), _sock("Eye_Pilot", EYE_PIL),
         _sock("Cat_Pilot", (0.0, H_PIL[1] - 0.09, H_PIL[2] + 0.06)),
         _sock("ReflectionProbe", PROBE),
         # enter points on the ground beside each door (the side opposite its hinge), +Z facing the cockpit
         _sock("Door_Gunner", (-1.30, 0.0, zg), fwd=(1, 0, 0)), _sock("Door_Pilot", (1.30, 0.0, zp), fwd=(-1, 0, 0)),
         _sock("Refuel", (xf + 0.02, 1.55, -0.95), fwd=(1, 0, 0)),
         _sock("RotorBlurMain", (0.0, HUB_Y, 0.0), parent="MainRotor"), _sock("RotorBlurTail", TR_HUB, parent="TailRotor")]
    return S

def _lights():
    K = lambda c: c
    flood_p = (0.0, PANEL_P["c"][1] + 0.15, PANEL_P["c"][2] - 0.08); flood_g = (0.12, PANEL_G["c"][1] + 0.07, PANEL_G["c"][2] - 0.07)
    yb_s = float(stv(TB_YB, 2.95)); yb_b = float(ftop(-1.15))
    return [dict(type="point", name="Nav_Red_Port", pos=(1.665, WING_Y, 0.18), color=(1.0, 0.10, 0.05), lumens=40, range_m=8.0, node="StubWing_L"),
            dict(type="point", name="Nav_Green_Stbd", pos=(-1.665, WING_Y, 0.18), color=(0.10, 1.0, 0.35), lumens=40, range_m=8.0, node="StubWing_R"),
            dict(type="point", name="Tail_White", pos=(0.0, 1.60, -8.42), color=(1.0, 0.86, 0.68), kelvin=2800, lumens=40, range_m=8.0, node="TailBoom"),
            dict(type="spot", name="AntiCollision_Beacon", pos=(0.0, yb_b + 0.075, -1.15), dir=(0, 0, 1), inner_deg=8, outer_deg=22,
                 color=(1.0, 0.08, 0.04), lumens=400, range_m=40.0, node="Beacon"),
            dict(type="spot", name="Search_Landing", pos=(0.0, yb_s - 0.03, 2.95), dir=(0, -0.94, 0.34), inner_deg=6, outer_deg=16,
                 color=(1.0, 0.80, 0.58), kelvin=3000, lumens=6000, range_m=150.0, node="SearchLight", shadows=True),
            dict(type="point", name="Cockpit_Flood_Pilot", pos=flood_p, color=(1.0, 0.42, 0.36), lumens=12, range_m=1.4),
            dict(type="point", name="Cockpit_Flood_Gunner", pos=flood_g, color=(1.0, 0.42, 0.36), lumens=10, range_m=1.2),
            dict(type="point", name="Instrument_Light_Pilot", pos=tuple(PANEL_P["c"] + (0, 0.05, -0.12)), color=(1.0, 0.62, 0.52), lumens=4, range_m=0.6),
            dict(type="point", name="Instrument_Light_Gunner", pos=tuple(PANEL_G["c"] + (0, 0.04, -0.10)), color=(1.0, 0.62, 0.52), lumens=3, range_m=0.5)]

MATS = {
    "M_Proto_Exterior": dict(bc="T_Proto_Ext_BC.jpg", n="T_Proto_Ext_N.jpg", orm="T_Proto_Ext_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Proto_InteriorA": dict(bc="T_Proto_IntA_BC.jpg", n="T_Proto_IntA_N.jpg", orm="T_Proto_IntA_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Proto_InteriorB": dict(bc="T_Proto_IntB_BC.jpg", n="T_Proto_IntB_N.jpg", orm="T_Proto_IntB_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Proto_InteriorC": dict(bc="T_Proto_IntC_BC.jpg", n="T_Proto_IntC_N.jpg", orm="T_Proto_IntC_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_Proto_Panel": dict(bc="T_Proto_Panel_BC.jpg", n="T_Proto_Panel_N.jpg", orm="T_Proto_Panel_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    # acrylic: two-surface 6 mm sheets (single-sided faces), full transmission with IOR 1.49 for renderers that do it,
    # alpha-blended 8-12 % (hazier at the edges) for those that don't; roughness map: 0.02 polished, scratches, wiper arcs, edge haze
    "M_Proto_Canopy": dict(bc="T_Proto_Canopy_BC.png", mr="T_Proto_Canopy_ORM.png", color=(1.0, 1.0, 1.0), tile=1.0, rough=1.0, metal=0.0,
                           blend=True, gltf_ext={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                                 "KHR_materials_ior": {"ior": 1.49}}),
    "M_Proto_Lens": dict(bc="T_Proto_Lens_BC.png", tile=1.0, rough=0.08, metal=0.0, blend=True),
    "M_Proto_GaugeGlass": dict(bc="T_Proto_Canopy_BC.png", color=(0.75, 0.78, 0.78), alpha=1.0, tile=1.0, rough=0.03, metal=0.0, blend=True),
    "M_Proto_CanopyOpaque": dict(color=(0.035, 0.04, 0.042), rough=0.12, metal=0.0),
    "M_Proto_RotorBlur": dict(bc="T_Proto_Blur_BC.png", tile=1.0, rough=0.6, metal=0.0, blend=True, double=True),
    "M_Proto_RotorBlurTail": dict(bc="T_Proto_BlurTail_BC.png", tile=1.0, rough=0.6, metal=0.0, blend=True, double=True),
}

def prototype_gunship(q):
    return gunship_meshes(q), (gunship_hulls() if q == 0 else [])

def _desc():
    ha = hinge_axes(); pv = node_pivots(); bp = break_pivots()
    f = lambda v: "(" + ", ".join(f"{x:.3f}" for x in v) + ")"
    return ("1962 experimental single-engine tandem-seat attack helicopter (Cobra-type gunship test article, invented maker Argent Rotorcraft, "
            "fin serial 62-4371, XH- designation painted out). OD matte with chalky fade, unfaded replaced panels, bare-aluminium and primer-edged "
            "access doors, Day-Glo nose/boom band/fin tip/wing tips, quartered photo targets, US Army markings and stencils. "
            "Frame: metres, +Y up, nose +Z, port/left = +X; origin on the ground under the mast (skid bottoms y = 0). Fuselage 13.6 m incl. fin, "
            "0.91 m wide; main rotor 13.41 m (2 blades, hub top y 4.09), tail rotor 2.59 m on the port side; skid track 2.13 m; stub-wing span 3.28 m. "
            "Skid gear: round skid and cross tubes with bolted steel wear shoes, cast saddle clamps (4 through-bolts, castellated nuts, cotter "
            "pins), forged belly fittings with strap caps over rubber pads, domed toe caps and aft plugs, tie-down rings, boarding steps on "
            "formed brackets. "
            f"Nodes (pivot): MainRotor {f(pv['MainRotor'])} spin about +Y, child MainRotor_Teeter (yoke, pillow blocks, both blades) teeters about X at the same pivot; TailRotor {f(pv['TailRotor'])} spin about +X; Elevator {f(pv['Elevator'])} pitch about X; "
            f"Canopy_Gunner hinge on the left sill, axis {f(ha['Canopy_Gunner'])}; Canopy_Pilot hinge on the right sill, axis {f(ha['Canopy_Pilot'])}; "
            "SearchLight (retracts about X at its forward hinge); Beacon (rotating reflector, spin +Y); Cyclic_Pilot, Collective_Pilot (twist grip), "
            "Pedals_Pilot, Cyclic_Gunner (side arm), Collective_Gunner, Pedals_Gunner, Sight_Gunner (swing arm); needles Needle_Airspeed, Needle_Altimeter, "
            "Needle_EngineTach, Needle_RotorTach, Needle_Torque, Needle_Fuel rotate about their dial normals (pivot = dial centre). "
            f"Breakable parts for the crash system (pivot on the joint each breaks from; same geometry as the intact aircraft, only regrouped): "
            f"TailBoom {f(bp['TailBoom'])} (joint station z {Z_JOINT:.2f}, centreline; boom skin aft of the joint, fin, tail skid, tail light, "
            "drive-shaft cover, 42 and 90 degree gearboxes, instrumentation conduit, clamps and accelerometer, VHF whip, boom markings and "
            "stencils), with TailRotor and Elevator re-parented under it; "
            f"StubWing_L {f(bp['StubWing_L'])} and StubWing_R {f(bp['StubWing_R'])} (root rib at the fuselage skin, root-chord midpoint; wing, "
            "root fittings and bolts, both pylons and racks, wing-tip nav light and lens, Day-Glo tip and walkway stencil; SOCKET_HP_LO/LI ride "
            "StubWing_L, HP_RI/RO ride StubWing_R, so stores fall with the wing); "
            f"Exhaust {f(bp['Exhaust'])} (stack and soot liner, pivot at the mounting flange on the stack axis; the turbine tail cone stays); "
            f"EngineCowl {f(bp['EngineCowl'])} (bolt-on oil-cooler grille panel on the cowl top, seated on the sloped deck with a 24 mm "
            "base flange, pivot at its centre on the skin; not in LOD3). "
            "Break caps: each joint has BreakCap_<Part>_Body (child of the root, stays on the airframe) and BreakCap_<Part>_Part (child of the "
            "part node, leaves with it), pivot = the joint pivot. Tail boom: torn skin petals (fuselage edge crumpled in, boom edge peeled "
            "out) with soot fading in from the tear and bare metal at the torn edge, primer inside, zinc-chromate bulkhead with a flanged "
            "central opening and lightening holes, bent stringers, two snapped frayed control cables, a cut white/yellow/black wire bundle, "
            "the tail-rotor drive shaft (stub and coupling on the deck; sheared section hanging out of the shaft cover) and the torn "
            "instrumentation conduit. Wing roots: torn skin, zinc-chromate root frame and rib, front and rear spar stubs and forged attach "
            "fittings with clevis lugs and sheared bolts, armament harness torn out at its cannon plug (receptacle and frayed stub on the "
            "fuselage, cable and plug dangling from the wing). Exhaust: ragged stack wall with heat-blued torn ring. Grille: scorched deck "
            "fading out to the flange line, torn opening with a glimpse of the engine bay (frame, two pipes), mounting rails with torn "
            "fastener holes and ripped flange tabs; torn flange strips and bolt shanks under the panel. All textured from existing atlas "
            "texels (soot ramp across the deck exhaust stain, bare aluminium, steel, zinc chromate, interior grey, cockpit wiring and "
            "cannon-plug texels; no new texture). HIDDEN BY DEFAULT: every node named BreakCap_* (also tagged with glTF node extras "
            "hidden=true, break_cap=<Part>, side=Body|Part) is hidden at load; when a part detaches, show both of its caps. Caps sit inside "
            "the intact skin (boom, fuselage, shaft cover, conduit, wing root, exhaust wall, grille box and flange), so a viewer that "
            "ignores the convention still draws the intact aircraft unchanged. LOD0 full caps; LOD1 one closure polygon per boom and wing "
            "cap only (triangle budget; no exhaust or grille caps); LOD2 torn lip and closure plate (boom, wings, exhaust) and the "
            "scorched deck patch; LOD3 the same part nodes without caps. "
            "Sockets SOCKET_* identity rotation unless noted: Turret (top centre of the 0.60 ring in the 0.62 recess), HP_LO/LI/RI/RO (rack bottom, lug "
            "midpoint, lugs 0.356 m apart; parented to StubWing_L / StubWing_R), GHW_L/R (skid-tube centreline at the jack fitting), Seat_/Eye_ Gunner/Pilot (+Z forward), Cat_Pilot "
            "(pilot cushion), Door_Gunner/Door_Pilot (ground enter points, +Z toward the cockpit), Refuel (+Z out of the filler cap), RotorBlurMain/"
            "RotorBlurTail (hub centres, parented to MainRotor / TailRotor; attach Prototype_RotorBlur_Main/_Tail), ReflectionProbe (cockpit "
            f"reflection-probe centre {f(PROBE)} between the stations at eye height; box influence half-extents {f(PROBE_EXT)} m; use its cube "
            "map as the canopy envMap). Transparencies are 6 mm two-surface acrylic sheets (outer skin normals out, inner skin normals in; "
            "M_Proto_Canopy: KHR_materials_transmission 1.0, KHR_materials_ior 1.49, roughness map 0.02 with scratches, wiper arcs and edge haze, "
            "blue-grey tint, BLEND alpha 0.08-0.12 rising at the hazy edges). Lights in _lights.glb: red/green wing-tip nav (nodes StubWing_L / StubWing_R), white tail (node TailBoom), red beacon spot (node "
            "Beacon), search/landing spot (node SearchLight), dim red-white cockpit flood and instrument lights, all incandescent. "
            "Teetering Bell-type hub: dog-bone yoke, grips with blade bolts and root doublers, pitch horns and links to a rotating/stationary "
            "swashplate, drive scissors, mast collar fairing. Stub-wing hardpoints: streamlined pylon, rack with 14 in hooks, sway-brace pads. "
            "LOD0 full first-person cockpit (instrument-black crinkle panels and consoles with engraved legends, dark-grey walls with frames, "
            "stringers, wiring bundles and P-clamps, zinc-chromate lower tub, worn tread-plate floors, armoured seats with OD cushions and webbing, "
            "padded coaming, reflex sight, gunner's sight with hand grips, map case, kneeboard, data card, glazed gauges; AO baked in the ORM maps), "
            "LOD1 simplified cockpit, LOD2 tub, LOD3 opaque canopy. Colliders: 30 convex hulls for fuselage, canopy, "
            "boom, fin, elevator, wings, racks, skids, cross tubes, mast/hub, tail gearbox, exhaust stack, grille panel and chin-turret volume; "
            "no hull spans a break joint; the hulls of each breakable part sit under a holder node of the same name (moving_hulls: TailBoom 5, "
            "Elevator 1 (under TailBoom), StubWing_L 3, StubWing_R 3, Exhaust 1, EngineCowl 1) so they leave with the part; rotor blades are "
            "excluded, stores bring their own colliders.")

SOCKETS = {"Prototype_Gunship": _sockets()}
PARENTS = {"Prototype_Gunship": {"MainRotor_Teeter": "MainRotor", **BREAK_PARENTS}}
LIGHTS = {"Prototype_Gunship": _lights()}
AO = {"Prototype_Gunship": dict(off=True),   # 6 cm AO voxels self-shadow 2-3 cm canopy frames and cockpit parts; occlusion is in the ORM maps
      "Prototype_RotorBlur_Main": dict(off=True), "Prototype_RotorBlur_Tail": dict(off=True)}

REG = {
    "Prototype_Gunship": (prototype_gunship, "Vehicles", 4, "ground (skids on the floor plane) or in flight", _desc()),
    "Prototype_RotorBlur_Main": (rotorblur_main, "Vehicles", 2, "attach at SOCKET_RotorBlurMain of Prototype_Gunship",
                                 "Translucent motion-blur disc for the gunship main rotor at speed: 13.41 m diameter, 2.5 deg coning, radial-streak "
                                 "alpha with two trailing blade ghosts and the yellow tip band. Disc in the XZ plane, normal +Y, origin at the hub "
                                 "centre; hide MainRotor blades when shown. No collider."),
    "Prototype_RotorBlur_Tail": (rotorblur_tail, "Vehicles", 2, "attach at SOCKET_RotorBlurTail of Prototype_Gunship",
                                 "Translucent motion-blur disc for the gunship tail rotor: 2.59 m diameter, red/white tip bands, disc in the YZ plane "
                                 "with normal +X (outboard, port), origin at the hub centre. No collider."),
}

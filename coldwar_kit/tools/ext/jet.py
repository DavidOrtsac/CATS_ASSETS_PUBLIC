"""F-4B Phantom II, US Navy, late 1962 (the F4H-1 until September 1962): airframe (owner: airframe worker).

Assets
  F4B_Phantom   4 LODs: exterior with a low-poly open-cockpit shell (tub, two ejection-seat silhouettes, coaming,
                glareshield, plain dark panel faces), opaque canopy at LOD3. Nodes, sockets, lights, convex hulls,
                break caps for the crash system.

Frame (shared with the stores worker): metres, +Y up, nose +Z, aircraft LEFT (port) = +X. Origin on the ground plane
(tyre bottoms y = 0, gear down, static weight), on the centreline, at the main-gear axle station (z = 0).

Proportions are calibrated to the F-4B with the 32 in radar nose: length 17.76 m, span 11.71 m (folded 8.41 m), height
4.96 m to the fin tip, 48 deg leading-edge sweep (plan view), nozzles exiting 4 m ahead of the tail-cone tip, outer panels 12 deg dihedral with the dogtooth at the fold, stabilator
23 deg anhedral, main track 5.46 m, wheelbase 7.10 m, wing area 49 m2.

Texturing: every opaque exterior part is box-projected into islands of one atlas (T_F4_Ext_N/ORM 2048, T_F4_Ext_BC 4096).
Port-side parts own the texels; starboard parts are mirrored copies that share the UVs (panel lines, rivets, wear and paint are
symmetric). Markings (insignia, NAVY, modex, BuNo, squadron marking, flashes, stencils, walkway lines, intake warning chevrons)
are painted into the base colour, not laid on as geometry: port and centre in T_F4_Ext_BC (M_F4_Exterior), starboard copies
in T_F4_Ext_BC_R (M_F4_Exterior_R, same normal / ORM maps). Nothing is coplanar with the skin.
"""
import math, os
import numpy as np
from core import Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, T, S, Rx, Ry, Rz, chain, D
from assets import Lq, chaikin
from ext.aircraft import (pslab, bevel_prof, loft, grid_mesh, sweep, rrect, circ, lat, cyl, orient, chull, stv, sgnpow,
                          _resample, _sock, fbm, vnoise, sstep, _curv, _dilate, _nmap_from_height, _text_img, _insignia, srgb,
                          _earclip, _line, _rect_dist, _sample)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEV = os.environ.get("F4_DEV") == "1"

# =================================================================== frame numbers (published in SOCKETS / REG)
LEN = 17.76                       # overall length (radome tip to tail-cone tip)
ZN = 10.40                        # radome tip z (stations below are s = metres aft of the radome tip)
def Z(s): return ZN - np.asarray(s, float)
S_TAIL = LEN                      # tail-cone tip
S_RADOME = 1.65                   # radome joint (ogive over the 32 in dish; flush, tangent-continuous with the nose)
S_WS0, S_WS1, S_CF1, S_CR0, S_CR1 = 2.05, 3.30, 4.62, 4.70, 5.90   # windscreen base, windscreen arch, front canopy aft,
                                                                    # rear canopy front, rear canopy aft
S_LIP = 4.45                      # intake lip (mid height; raked): the top sits under the windscreen arch
S_SPLIT = 3.72                    # splitter-plate leading edge (mid height), 0.73 m ahead of the lip (r09 profile)
S_NOZ = 13.30                     # nozzle shroud trailing edge (petal hinge ring), under the fin leading edge
S_EXIT = 13.72                    # nozzle exit plane (the tail boom runs on 4 m past it, carrying the stabilators)
ENG_X, ENG_Y, ENG_R = 0.56, 1.76, 0.47
EXIT_R = (0.31, 0.43)             # nozzle exit radius at min / max opening (diameters 0.62 / 0.86 m)
MAIN = np.array((2.73, 0.381, 0.0))       # left main axle centre (track 5.46 m)
NOSE_EXT = 0.508                          # catapult nose-strut extension (20 in): the static stance is nose-high
NOSE = np.array((0.0, 0.2285 - NOSE_EXT, 6.30))   # nose axle centre in the level body frame (wheelbase 6.30 m)
WHEEL_M = (0.381, 0.098)                  # 30 x 7.7 main tyre radius, half width
WHEEL_N = (0.2285, 0.070)                 # 18 x 5.5 nose tyres (twin)
Y_W = 1.62                                # inner-wing chord plane
X_FOLD = 4.13                             # wing-fold hinge line (|x|)
X_TIP = 5.855                             # wing tip (span 11.71)
DIHEDRAL = 12.0                           # outer-panel dihedral, deg
STAB_ANH = 23.0                           # stabilator anhedral, deg
S_SPINDLE, Y_SPINDLE, X_STAB_ROOT = 16.00, 2.50, 0.30   # spindle low on the tail-boom sides, well aft of the nozzles
FIN_TIP_Y = 4.92

# =================================================================== small helpers
def V(*a): return np.array(a, float)

def _rot(axis, ang, c=(0, 0, 0)):
    """4x4 rotation about an arbitrary axis through c."""
    a = np.asarray(axis, float); a /= np.linalg.norm(a); x, y, z = a; cs, sn = math.cos(ang), math.sin(ang); C = 1 - cs
    R = np.array([[cs + x * x * C, x * y * C - z * sn, x * z * C + y * sn], [y * x * C + z * sn, cs + y * y * C, y * z * C - x * sn],
                  [z * x * C - y * sn, z * y * C + x * sn, cs + z * z * C]])
    M = np.eye(4); M[:3, :3] = R; c = np.asarray(c, float); M[:3, 3] = c - R @ c
    return M

def patch(G, ref=None, cen=None):
    """Quad grid (rows, cols, 3) -> mesh with smooth normals, wound so the normals agree with ref (vector) or point away
    from cen (point)."""
    m = grid_mesh(np.asarray(G, float))
    if ref is not None: ok = np.einsum("ij,j->", m.N, np.asarray(ref, float)) >= 0
    elif cen is not None: ok = np.einsum("ij,ij->", m.N, m.P - np.asarray(cen, float)) >= 0
    else: ok = True
    if not ok: m.I = m.I[:, ::-1].copy(); m.N = -m.N
    return m

def fan_cap(loop, ref):
    loop = np.asarray(loop, float); c = loop.mean(0); n = len(loop)
    P = np.vstack([c, loop]); I = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    m = Mesh(P, np.tile(np.asarray(ref, float) / np.linalg.norm(ref), (len(P), 1)), np.zeros((len(P), 2)), I, "M")
    return fix_winding(m)

def poly_cap(loop, ref):
    """Ear-clipped flat cap of a planar (possibly concave) loop, normal along ref."""
    loop = np.asarray(loop, float); ref = np.asarray(ref, float); ref = ref / np.linalg.norm(ref)
    a = np.cross(ref, (1, 0, 0) if abs(ref[0]) < 0.9 else (0, 1, 0)); a /= np.linalg.norm(a); b = np.cross(ref, a)
    Q = np.c_[loop @ a, loop @ b]
    if 0.5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]) < 0: loop, Q = loop[::-1], Q[::-1]
    m = Mesh(loop, np.tile(ref, (len(loop), 1)), np.zeros((len(loop), 2)), _earclip(Q), "M")
    return fix_winding(m)

def ring_loft(rings, closed=True, cen_fn=None):
    """Loft rings (nr, k, 3) without caps; smooth normals oriented away from the per-ring centre."""
    R = np.asarray(rings, float); nr, k, _ = R.shape
    if closed: R = np.concatenate([R, R[:, :1]], 1)
    m = grid_mesh(R)
    cen = np.repeat(R.mean(1), R.shape[1], 0) if cen_fn is None else cen_fn(m.P)
    if np.einsum("ij,ij->", m.N, m.P - cen) < 0: m.I = m.I[:, ::-1].copy(); m.N = -m.N
    if closed:   # weld the seam column
        weld_normals(m, 1e-6, keep_sharp=60)
    return m

def box3(x0, x1, y0, y1, z0, z1, r=0.0, seg=1):
    m = rbox(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0), r, seg if r > 0 else 0, "M", center=True)
    return m.xf(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))

def sphere_m(r, seg, rings, c=(0, 0, 0)):
    p = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    p[0] = (0, -r); p[-1] = (0, r)
    return lathe(p, seg, "M", sharp=89).xf(T(*c))

def cylz(c, r, z0, z1, seg, caps=True, r1=None):
    return cyl((c[0], c[1], z0), (c[0], c[1], z1), r, seg, caps, r1)

def mirror_mesh(m):
    out = m.xf(S(-1, 1, 1))
    return out

def mirror_name(n):
    if n is None: return None
    for a, b in (("_L_", "_R_"), ("_LF", "_RF"), ("_LR", "_RR")):
        if a in n: return n.replace(a, b)
    if n.endswith("_L"): return n[:-2] + "_R"
    return n

# =================================================================== fuselage core (side / plan tables in s)
# s ascending. YB bottom, YS sill / shoulder line, W half width at YS, HU arch height above YS, RB lower corner radius,
# EU upper-arch superellipse exponent. Radome stations (s < 2.05) are an ogive of revolution.
TB_YB = [(1.65, 1.495), (2.05, 1.44), (2.4, 1.39), (3.2, 1.30), (4.2, 1.25), (5.0, 1.22), (6.0, 1.22), (12.45, 1.22), (12.9, 1.42), (13.3, 1.88),
         (13.72, 2.20), (14.2, 2.27), (14.8, 2.29), (15.5, 2.34), (16.4, 2.42), (17.0, 2.47), (17.4, 2.55), (17.76, 2.80)]
TB_YS = [(1.65, 1.985), (2.05, 2.17), (2.6, 2.37), (3.3, 2.50), (4.0, 2.55), (5.0, 2.57), (5.9, 2.55), (6.6, 2.53), (7.3, 2.53), (11.5, 2.53),
         (12.5, 2.50), (13.3, 2.47), (13.9, 2.49), (14.6, 2.52), (15.5, 2.55), (16.4, 2.59), (17.0, 2.65), (17.4, 2.73), (17.76, 2.82)]
TB_W = [(1.65, 0.49), (2.05, 0.542), (2.4, 0.578), (3.0, 0.605), (4.0, 0.61), (6.0, 0.605), (6.55, 0.63), (7.3, 0.90), (8.3, 1.10), (11.5, 1.05),
        (12.5, 0.97), (13.3, 0.88), (13.8, 0.72), (14.5, 0.48), (15.0, 0.39), (15.5, 0.34), (16.0, 0.31), (16.6, 0.255), (17.0, 0.21),
        (17.4, 0.15), (17.76, 0.03)]
TB_HU = [(1.65, 0.49), (2.05, 0.37), (2.6, 0.40), (3.3, 0.57), (3.6, 0.655), (3.9, 0.695), (4.3, 0.712), (4.7, 0.712), (5.2, 0.705), (5.9, 0.675),
         (6.6, 0.67), (7.3, 0.64), (11.5, 0.64), (12.5, 0.67), (13.3, 0.70), (13.9, 0.68), (14.6, 0.65), (15.5, 0.62), (16.4, 0.565),
         (17.0, 0.46), (17.4, 0.33), (17.76, 0.03)]
TB_RB = [(1.65, 0.49), (2.1, 0.30), (2.7, 0.22), (3.3, 0.21), (5.0, 0.19), (7.0, 0.18), (12.4, 0.20), (13.0, 0.26), (13.7, 0.22), (14.6, 0.17),
         (16.4, 0.13), (17.4, 0.09), (17.76, 0.015)]
TB_EU = [(1.65, 2.0), (2.5, 2.0), (3.5, 2.0), (5.9, 2.0), (6.6, 2.2), (7.6, 2.5), (12.4, 2.5), (13.6, 2.1), (14.4, 1.9), (15.4, 1.55), (17.76, 1.5)]
# the cockpit arch carries a little bell (canopy glass on a narrow shoulder)
TB_BL = [(1.65, 0.0), (2.6, 0.0), (3.4, 0.25), (5.8, 0.25), (6.6, 0.10), (7.4, 0.0), (17.76, 0.0)]
P_BELL = 1.7
# aft of the rear canopy the upper deck is a narrow turtle-deck spine (about the canopy width) on square trunk shoulders,
# joined by broad concave fillets (front view of the three-view): SP blends it in, FS = shoulder height / arch height,
# WS_ABS = half width (m) of the spine's base where its fillets meet the shoulders
TB_SP = [(1.65, 0.0), (5.9, 0.0), (6.4, 0.0), (7.4, 1.0), (12.6, 1.0), (13.9, 0.0), (17.76, 0.0)]
TB_LE = [(1.65, 0.0), (13.6, 0.0), (14.4, 1.0), (17.76, 1.0)]   # lower half: U -> half ellipse (oval tail boom)
# forward fuselage: the sill drops and the arch grows by the same amount (top and bottom lines unchanged), so the flanks
# below the windscreen turn over in a round shoulder instead of a vertical side with a tight upper corner; zero at the
# radome joint (circular section) and aft of the intake lip; the glass edge keeps its absolute height (gf)
TB_DS = [(1.65, 0.0), (1.75, 0.012), (2.0, 0.10), (2.4, 0.19), (2.9, 0.175), (3.4, 0.09), (3.9, 0.025), (4.3, 0.0), (17.76, 0.0)]
TB_FS = [(1.65, 0.52), (7.4, 0.52), (12.6, 0.48), (17.76, 0.48)]
WS_ABS = 0.88
P_SPINE = 1.35

def arch_g(t, eu, bl, sp=0.0, fs=0.5, ws=0.65):
    """Upper-arch height fraction at |x| / w = t: superellipse blended into a bell that meets the sill tangentially;
    with sp > 0, blended toward the deck profile (square shoulders + narrow spine with concave fillets)."""
    t = np.clip(np.abs(t), 0, 1)
    a = (1 - bl) * (1 - t ** eu) ** (1 / eu) + bl * (1 - t * t) ** P_BELL
    if sp <= 0: return a
    u = np.clip(t / max(ws, 1e-3), 0, 1)
    deck = fs * (1 - t ** 4) ** 0.25 + (1 - fs) * (1 - u * u) ** P_SPINE
    return a * (1 - sp) + deck * sp

R_RADOME = 0.49                  # radome base radius: 0.98 m base, length 1.65 = 1.68 x the base
K_RADOME = 0.13                  # radome slope dr/ds at the joint = the nose's growth just aft of it (no lip, no kink)
def _ogive_fit():
    """Secant ogive (a tangent ogive of length Lp > S_RADOME, cut where its radius is R_RADOME) whose slope at the joint
    is K_RADOME. Returns (Rp, Lp, rho)."""
    def ogr(Rp, Lp, s):
        rho = (Rp * Rp + Lp * Lp) / (2 * Rp); return math.sqrt(max(rho * rho - (Lp - s) ** 2, 0)) + Rp - rho, rho
    def rp_for(Lp):
        lo, hi = 1e-3, 5.0
        for _ in range(80):
            m = 0.5 * (lo + hi)
            if ogr(m, Lp, S_RADOME)[0] < R_RADOME: lo = m
            else: hi = m
        return 0.5 * (lo + hi)
    lo, hi = S_RADOME + 1e-3, 12.0
    for _ in range(80):
        Lp = 0.5 * (lo + hi); Rp = rp_for(Lp); rho = (Rp * Rp + Lp * Lp) / (2 * Rp)
        sl = (Lp - S_RADOME) / math.sqrt(rho * rho - (Lp - S_RADOME) ** 2)
        if sl > K_RADOME: hi = Lp
        else: lo = Lp
    return Rp, Lp, rho
OG_RP, OG_LP, OG_RHO = _ogive_fit()
RN_TIP = 0.05                    # tip rounding radius
def ogive_r(s):
    """Secant ogive (pointed) with the tip rounded off (radius ~5 cm); its slope at the joint matches the nose."""
    s = np.clip(np.asarray(s, float), 0, S_RADOME)
    og = np.sqrt(np.maximum(OG_RHO ** 2 - (OG_LP - s) ** 2, 0)) + OG_RP - OG_RHO
    return np.sqrt(np.maximum(og, 0) ** 2 + 2 * RN_TIP * s * np.exp(-s / 0.10))

Y_RTIP = 1.495 + 0.37 * 2 * R_RADOME   # radome tip height: the drooped axis puts the tip 37 % up the base (r09)
def radome_yc(s):
    """Section centre: the lower line runs nearly straight from the tip back into the chin (slope -K_RADOME at the
    joint, matching TB_YB), the upper line carries the curvature up into the windscreen."""
    s = np.clip(np.asarray(s, float), 0, S_RADOME); t = s / S_RADOME
    yb0 = 1.985 - R_RADOME; B = 0.14 * S_RADOME             # lower line slope at the joint = the chin's (TB_YB)
    yb_line = yb0 + B * (1 - t) + (Y_RTIP - yb0 - B) * (1 - t) ** 2
    return yb_line + ogive_r(s)

def core_wrb(s, w, rb):
    """One blended body: aft of the rear canopy the upper fuselage widens until its flat sides run flush over the intake
    trunks (6 mm proud, so the trunk skins are hidden inside it), then tapers over the afterburner cans to the boom. The
    bottom corner radius follows the trunk's so no trunk corner shows through."""
    k = sstep(5.95, 7.3, s) * (1.0 - sstep(12.4, 13.5, s))
    xo = stv(DT_XO, s) + 0.006
    w2 = w * (1 - k) + k * np.maximum(xo, w)
    rb2 = rb * (1 - k) + k * np.minimum(rb, stv(DT_RBO, s))
    return w2, rb2

def core_params(s):
    s = float(s)
    if s <= S_RADOME + 1e-9:
        r = float(ogive_r(s)); yc = float(radome_yc(s))
        return dict(yb=yc - r, ys=yc, w=r, hu=r, rb=r, eu=2.0, bl=0.0)
    p = dict(yb=stv(TB_YB, s), ys=stv(TB_YS, s), w=stv(TB_W, s), hu=stv(TB_HU, s), rb=stv(TB_RB, s), eu=stv(TB_EU, s), bl=stv(TB_BL, s),
             sp=stv(TB_SP, s), fs=stv(TB_FS, s), le=stv(TB_LE, s))
    p = {k: float(v) for k, v in p.items()}
    p["w"], p["rb"] = (float(v) for v in core_wrb(s, p["w"], p["rb"]))
    p["ws"] = min(0.98, WS_ABS / p["w"])
    ds = float(stv(TB_DS, s)); hu0 = p["hu"]
    if ds > 1e-6: p["ys"] -= ds; p["hu"] += ds
    p["gf"] = (GLASS_F * hu0 + ds) / p["hu"]
    p["rb"] = min(p["rb"], p["w"] - 1e-4, p["ys"] - p["yb"] - 1e-4)
    return p

def _lower_curve(p, n=400):
    """Lower U of the core (left sill -> belly -> right sill): flat sides, corner radius rb, flat bottom."""
    w, ys, yb, rb = p["w"], p["ys"], p["yb"], max(p["rb"], 1e-4)
    side = np.c_[np.full(n, w), np.linspace(ys, yb + rb, n)]
    a = np.linspace(0, -math.pi / 2, n); arc = np.c_[w - rb + rb * np.cos(a), yb + rb + rb * np.sin(a)]
    bot = np.c_[np.linspace(w - rb, 0, n), np.full(n, yb)]
    half = np.vstack([side, arc[1:], bot[1:]])
    le = p.get("le", 0.0)
    if le > 1e-6:                            # tail boom: blend toward a half ellipse (tangent to the arch at the sill)
        a = np.linspace(0, math.pi / 2, 3 * n); ell = np.c_[w * np.cos(a), ys - (ys - yb) * np.sin(a)]
        half = _resample(half, 3 * n, True) * (1 - le) + _resample(ell, 3 * n, True) * le
    return np.vstack([half, (half[::-1] * (-1, 1))[1:]])

def _upper_curve(p, n=800):
    ph = np.linspace(math.pi, 0, n)          # right sill (-x) over the top to the left sill (+x)
    c = np.cos(ph); xx = p["w"] * sgnpow(c, 2 / p["eu"])
    return np.c_[xx, p["ys"] + p["hu"] * arch_g(xx / p["w"], p["eu"], p.get("bl", 0.0), p.get("sp", 0.0), p.get("fs", 0.5), p.get("ws", 0.65))]

def core_section(s, nl, nu):
    """nl points of the lower U (left sill .. belly .. right sill, both sills included; nl odd so the keel is a vertex),
    then nu interior points of the upper arch from the right sill over the top to the left sill (nu odd)."""
    p = core_params(s)
    lo = _lower_curve(p); L = _resample(lo, nl, True)
    up = _upper_curve(p)
    U = _split_upper(up, p, nu)
    return np.vstack([L, U])

GLASS_F = 0.40                    # canopy glass edge: height fraction of the upper arch (painted shoulders below it)
def n_shoulder(nu): return {47: 9, 29: 6, 15: 3, 9: 2}.get(nu, max(1, nu // 5))
def _split_upper(up, p, nu):
    """nu interior points of the upper arch in three arc-length runs with fixed counts: right shoulder, glass, left
    shoulder. The glass edge (height fraction GLASS_F) is a vertex line along the whole body, so the canopy glass is cut
    clean along it and sits on painted shoulders."""
    ns_ = n_shoulder(nu); ng = nu - 2 * ns_
    f = (up[:, 1] - p["ys"]) / max(p["hu"], 1e-6)
    hi = np.nonzero(f >= p.get("gf", GLASS_F))[0]
    if len(hi) < 2: return _resample(up, nu, False)
    a, b = hi[0], hi[-1]
    r_sh = _resample(up[: a + 1], ns_ + 1, True)[1:-1] if a > 0 else np.repeat(up[:1], ns_ - 1, 0)
    gl = _resample(up[a: b + 1], ng + 2, True)
    l_sh = _resample(up[b:], ns_ + 1, True)[1:-1] if b < len(up) - 1 else np.repeat(up[-1:], ns_ - 1, 0)
    return np.vstack([r_sh, gl, l_sh])

LEAN0 = 0.50                      # canopy bows lean aft: ds/dy over the glass (r09)
def lean(s): return LEAN0 * float(sstep(1.80, 2.15, s)) * (1.0 - float(sstep(5.95, 6.50, s)))
def lean_ref(s):
    p = core_params(s); return p["ys"] + 0.30 * p["hu"]

def leaned(s, sec_fn):
    """Sample a section family sec_fn(s) -> (n, 2) (fixed point counts) on a leaning cut: each point is taken from the
    section at s + lean(s) * (height above the lean datum), so the cut through the canopy (glass splits, bows) leans aft
    while every point stays on the same lofted surface. Returns (n, 3) points (x, y, z)."""
    sec = sec_fn(s); L = lean(s)
    if L < 1e-6: return np.c_[sec, Z(np.full(len(sec), s))]
    d = L * np.clip(sec[:, 1] - lean_ref(s), 0, None); dm = float(d.max())
    if dm < 1e-6: return np.c_[sec, Z(np.full(len(sec), s))]
    ds = np.linspace(0, dm, 7); S_ = np.array([sec] + [sec_fn(s + v) for v in ds[1:]])
    f = d / (dm / 6); i = np.clip(np.floor(f).astype(int), 0, 5); w = (f - i)[:, None]; j = np.arange(len(sec))
    xy = S_[i, j] * (1 - w) + S_[i + 1, j] * w
    return np.c_[xy, Z(s + d)]

def core_rings(stations, nl, nu):
    return np.array([leaned(s, lambda v: core_section(v, nl, nu)) for s in stations])

# =================================================================== intake ducts / engine shrouds (left side; mirrored)
DT_XI = [(S_LIP, 0.685), (5.3, 0.655), (6.0, 0.55), (7.0, 0.42), (10.6, 0.38), (11.6, 0.22), (12.2, 0.13), (S_NOZ, ENG_X - ENG_R)]
DT_XO = [(S_LIP, 1.30), (5.4, 1.335), (6.2, 1.355), (8.5, 1.35), (10.5, 1.31), (11.4, 1.25), (12.0, 1.16), (12.6, 1.08), (S_NOZ, ENG_X + ENG_R)]
DT_Y0 = [(S_LIP, 1.245), (5.6, 1.226), (11.6, 1.224), (12.1, 1.24), (12.6, 1.27), (S_NOZ, ENG_Y - ENG_R)]
DT_Y1 = [(S_LIP, 2.56), (5.8, 2.60), (8.0, 2.58), (10.0, 2.52), (11.2, 2.42), (12.0, 2.32), (12.6, 2.25), (S_NOZ, ENG_Y + ENG_R)]
DT_RTO = [(S_LIP, 0.40), (5.6, 0.42), (6.8, 0.46), (10.0, 0.46), (11.0, 0.42), (11.8, 0.44), (12.3, 0.46), (S_NOZ, ENG_R)]
DT_RBO = [(S_LIP, 0.24), (6.5, 0.14), (10.0, 0.15), (11.0, 0.20), (11.8, 0.32), (12.3, 0.44), (S_NOZ, ENG_R)]
DT_RI = [(S_LIP, 0.045), (6.5, 0.06), (10.8, 0.10), (11.8, 0.32), (12.3, 0.44), (S_NOZ, ENG_R)]
DT_RTI = [(S_LIP, 0.045), (6.0, 0.12), (8.0, 0.24), (10.8, 0.24), (11.8, 0.36), (12.3, 0.44), (S_NOZ, ENG_R)]
S_CAN = 12.70                     # trunk skin ends: the afterburner can runs bare (dark metal) from here to the nozzle
Y_TI, KEEL_X = 2.33, 0.32         # bare-metal boundary panel lines (A10): side line y, keel strip half width

def duct_params(s):
    g = lambda t: float(stv(t, s, 1))
    xi, xo, y0, y1 = g(DT_XI), g(DT_XO), g(DT_Y0), g(DT_Y1)
    hw, hh = (xo - xi) / 2, (y1 - y0) / 2
    r = [min(g(DT_RTO), hw, hh), min(g(DT_RBO), hw, hh), min(g(DT_RTI), hw, hh), min(g(DT_RI), hw, hh)]
    return xi, xo, y0, y1, r

def rr_loop(xi, xo, y0, y1, r, ns, nc, inset=0.0, inner_inset=None):
    """Rounded-rectangle loop with per-corner radii r = (top-outer, bottom-outer, top-inner, bottom-inner), fixed point
    counts (ns per side, nc per corner) so stations loft. Starts at the top middle, runs over the outer side (+x)."""
    ii = inset if inner_inset is None else inner_inset
    rto, rbo = [max(v - inset, 1e-4) for v in r[:2]]
    rti, rbi = [max(v - max(inset, ii), 1e-4) for v in r[2:]]
    xi, xo, y0, y1 = xi + ii, xo - inset, y0 + inset, y1 - inset
    pts = []
    def side(a, b):
        for t in np.linspace(0, 1, ns, endpoint=False): pts.append(a + (b - a) * t)
    def corner(c, rad, a0, a1):
        for t in np.linspace(0, 1, nc, endpoint=False): a = a0 + (a1 - a0) * t; pts.append(c + rad * np.array((math.cos(a), math.sin(a))))
    xm = 0.5 * (xi + xo)
    side(V(xm, y1), V(xo - rto, y1)); corner(V(xo - rto, y1 - rto), rto, math.pi / 2, 0)
    side(V(xo, y1 - rto), V(xo, y0 + rbo)); corner(V(xo - rbo, y0 + rbo), rbo, 0, -math.pi / 2)
    side(V(xo - rbo, y0), V(xi + rbi, y0)); corner(V(xi + rbi, y0 + rbi), rbi, -math.pi / 2, -math.pi)
    side(V(xi, y0 + rbi), V(xi, y1 - rti)); corner(V(xi + rti, y1 - rti), rti, math.pi, math.pi / 2)
    side(V(xi + rti, y1), V(xm, y1))
    P = np.array(pts)
    # drop the duplicate closing half-side start: the last side ends where the first began
    return P

LIP_RAKE = 0.18                 # dz per metre of height: the lip top is ahead of the bottom (~16 deg rake)
def lip_dz(y, s=S_LIP):
    ym = 0.5 * (float(stv(DT_Y0, s, 1)) + float(stv(DT_Y1, s, 1)))
    return LIP_RAKE * (np.asarray(y) - ym)

# =================================================================== wing / tail surfaces
def thick(u):
    u = np.clip(u, 0, 1)
    return 5 * (0.2969 * np.sqrt(u) - 0.1260 * u - 0.3516 * u ** 2 + 0.2843 * u ** 3 - 0.1036 * u ** 4)

def useq(ua, ub, n, le=True):
    """Chord fractions from ua to ub, cosine-clustered toward the leading edge."""
    t = np.linspace(0, 1, n)
    if le and ua < 0.05: t = 1 - np.cos(t * math.pi / 2)
    return ua + (ub - ua) * t

class Surf:
    """A lifting surface in a local frame: span coordinate x (0 at the root), chord fraction u, upper/lower. f(x, u, sgn)
    -> (n, 3) points. LE(x), TE(x) give the local chord in metres along -Z of the local frame."""
    def __init__(self, f): self.f = f
    def seg(self, xa, xb, ua, ub, nx, nu, caps=(True, True), cut_faces=(True, True), xs=None):
        xs = np.linspace(xa, xb, nx) if xs is None else np.asarray(xs, float)
        out = []
        us = useq(ua, ub, nu)
        if ua <= 1e-6:      # one grid round the leading edge (smooth LE)
            uu = np.r_[us[::-1], us[1:]]; sg = np.r_[np.ones(len(us)), -np.ones(len(us) - 1)]
            G = np.array([self.f(np.full(len(uu), x), uu, sg) for x in xs])
            out.append(patch(G, cen=G.reshape(-1, 3).mean(0)))
        else:
            for sg in (1, -1):
                G = np.array([self.f(np.full(len(us), x), us, np.full(len(us), sg)) for x in xs])
                out.append(patch(G, ref=self.up * sg))
        for k, (u, on) in enumerate(((ua, cut_faces[0] and ua > 1e-6), (ub, cut_faces[1]))):
            if not on: continue
            A = np.array([self.f(np.array([x]), np.array([u]), np.array([1]))[0] for x in xs])
            B = np.array([self.f(np.array([x]), np.array([u]), np.array([-1]))[0] for x in xs])
            if np.linalg.norm(A - B, axis=1).max() < 1e-5: continue
            G = np.stack([A, B], 1)
            d = self.f(np.array([xs[len(xs) // 2]]), np.array([min(u + 0.01, 1)]), np.array([1]))[0] - \
                self.f(np.array([xs[len(xs) // 2]]), np.array([max(u - 0.01, 0)]), np.array([1]))[0]
            out.append(patch(G, ref=-d if k == 0 else d))
        for x, on, sgn in ((xs[0], caps[0], -1), (xs[-1], caps[1], 1)):
            if not on: continue
            loop = np.r_[self.f(np.full(len(us), x), us, np.ones(len(us))), self.f(np.full(len(us) - 2, x), us[1:-1][::-1], -np.ones(len(us) - 2))]
            if ub >= 0.999: loop = np.r_[self.f(np.full(len(us), x), us, np.ones(len(us))), self.f(np.full(len(us) - 1, x), us[:-1][::-1], -np.ones(len(us) - 1))]
            out.append(fan_cap(loop, self.span * sgn))
        m = merge(out)
        return m

def make_surf(le, te, tc, frame, up=(0, 1, 0), span=(1, 0, 0), droop=None):
    """le(x), te(x): local leading / trailing edge coordinate along the chord axis (metres, LE > TE in +Z), tc(x) thickness
    ratio; frame(x, c_coord, h) -> 3D points (x span, c chord coord, h thickness offset)."""
    def f(x, u, sg):
        L, Tt = le(x), te(x); c = L - Tt
        h = sg * c * tc(x) * thick(u)          # thick() peaks at 0.5: half thickness = tc * c / 2
        if droop is not None: h = h + droop(x, u) * c
        return frame(x, L - u * c, h)
    s = Surf(f); s.up = np.asarray(up, float); s.span = np.asarray(span, float)
    s.le, s.te, s.tc = le, te, tc
    return s

# inner wing (left, x from the root inside the duct to the fold line), chord plane y = Y_W
W_LE0, W_TE0 = 5.93, 11.59            # LE / TE stations at x = 1.20 (plan view: LE ds/dx 1.11, TE swept back 12.5 deg)
W_LE_K, W_TE_K = 1.11, 0.221
def W_LE(x): return Z(W_LE0 + W_LE_K * (np.asarray(x) - 1.20))
def W_TE(x): return Z(W_TE0 + W_TE_K * (np.asarray(x) - 1.20))
def W_TC(x): return 0.070 - 0.019 * np.clip((np.asarray(x) - 1.2) / (X_FOLD - 1.2), 0, 1)
INNER = make_surf(W_LE, W_TE, W_TC, lambda x, c, h: np.c_[x, Y_W + h, c])

# outer panel: built flat (x' from the fold) and turned up 12 deg about the fold line
COS_D = math.cos(D(DIHEDRAL))
def OW_X(xp): return X_FOLD + (np.asarray(xp) - X_FOLD) * COS_D
DOGTOOTH = 0.08                       # outer-panel LE extension ahead of the inner LE at the fold
def OW_LE(xp): return Z(W_LE0 + W_LE_K * (X_FOLD - 1.20) - DOGTOOTH + 1.13 * (OW_X(xp) - X_FOLD))
def OW_TE(xp): return Z(W_TE0 + W_TE_K * (OW_X(xp) - 1.20))
def OW_TC(xp): return 0.051 - 0.021 * np.clip((OW_X(xp) - X_FOLD) / (X_TIP - X_FOLD), 0, 1)
X_TIPP = X_FOLD + (X_TIP - X_FOLD) / COS_D
OUTER_FLAT = make_surf(OW_LE, OW_TE, OW_TC, lambda x, c, h: np.c_[x, Y_W + h, c])
M_DIH = _rot((0, 0, 1), D(DIHEDRAL), (X_FOLD, Y_W, 0))

# stabilator (left): local span along the drooped panel from the root, chord plane through the spindle
ST_LE0, ST_TE0, ST_LE1, ST_TE1, ST_SPAN = 15.02, 17.08, 16.72, 17.36, 2.39   # plan view: 5.0 m over the tips (projected)
def ST_LE(x): return Z(ST_LE0 + (ST_LE1 - ST_LE0) * np.asarray(x) / ST_SPAN)
def ST_TE(x): return Z(ST_TE0 + (ST_TE1 - ST_TE0) * np.asarray(x) / ST_SPAN)
def ST_TC(x): return 0.042 - 0.012 * np.asarray(x) / ST_SPAN
M_ANH = _rot((0, 0, 1), -D(STAB_ANH), (X_STAB_ROOT, Y_SPINDLE, 0))
STAB_FLAT = make_surf(ST_LE, ST_TE, ST_TC, lambda x, c, h: np.c_[X_STAB_ROOT + x, Y_SPINDLE + h, c])

# fin: span coordinate = y, thickness along x
FIN_Y0, FIN_LE0, FIN_TE0, FIN_LE1, FIN_TE1 = 2.85, 11.96, 17.62, 16.00, 17.80   # LE leaves the level spine (y 3.17) at s 12.6
def FN_LE(y): return Z(FIN_LE0 + (FIN_LE1 - FIN_LE0) * (np.asarray(y) - FIN_Y0) / (FIN_TIP_Y - FIN_Y0))
def FN_TE(y): return Z(FIN_TE0 + (FIN_TE1 - FIN_TE0) * (np.asarray(y) - FIN_Y0) / (FIN_TIP_Y - FIN_Y0))
def FN_TC(y): return 0.042 - 0.010 * (np.asarray(y) - FIN_Y0) / (FIN_TIP_Y - FIN_Y0)
FIN = make_surf(FN_LE, FN_TE, FN_TC, lambda y, c, h: np.c_[h, y, c], up=(1, 0, 0), span=(0, 1, 0))


# =================================================================== parts
class It:
    """One part: mesh in the asset frame (port side for mirrored parts) + texturing / hierarchy data."""
    __slots__ = ("m", "part", "mat", "node", "cls", "mirror", "dens")
    def __init__(s, m, part, mat="ext", node=None, cls="paint", mirror=False, dens=1.0):
        s.m, s.part, s.mat, s.node, s.cls, s.mirror, s.dens = m, part, mat, node, cls, mirror, dens

def core_stations(q):
    sp = Lq(q, (0.10, 0.075, 0.13, 0.14), (0.16, 0.12, 0.22, 0.24), (0.4, 0.3, 0.6, 0.6), (0.9, 0.8, 1.8, 1.6))
    zs = list(np.arange(S_RADOME, S_WS0, sp[0])) + list(np.arange(S_WS0, S_CR1 + 0.3, sp[1])) + \
        list(np.arange(S_CR1 + 0.3, 14.0, sp[2])) + list(np.arange(14.0, S_TAIL, sp[3]))
    key = [S_RADOME, S_WS0, S_WS1, S_CF1, S_CR0, S_CR1, S_LIP, BELLY[0], BELLY[1], S_NOZ, S_EXIT, S_TC, S_CHUTE, S_TAIL] + ([S_TAIL - 0.08, 17.6] if q <= 1 else [])
    if q < 3: key += [S_WS0 + 0.012, S_WS1 - 0.01, S_WS1 + 0.01, S_CF1 - 0.01, S_CR0 + 0.01, S_CR1 - 0.012, S_SPLIT, S_LIP + 0.3, S_CAN]
    zs = np.unique(np.round(np.r_[zs, key], 4)); keep = [zs[0]]
    for v in zs[1:]:
        if v - keep[-1] > 0.006: keep.append(v)
    keep[-1] = S_TAIL
    return np.array(keep)

S_TC, S_CHUTE = 17.22, 17.48          # tail-cone break joint, drag-chute door hinge
HOOK_S = (13.95, 15.55)                # tailhook pivot (between the nozzles) and point stations
def hook_y(): return float(stv(TB_YB, HOOK_S[0])) - 0.03
NOSE_WELL = (4.02, 5.80, 0.175)        # s0, s1, half width
BELLY = (4.70, 12.56, 1.00, 1.215)     # s0, s1, half width, y (v9: longer, so the Sparrow troughs run past both missile ends)
STA = {"Sta1": (3.550, 1.505, -0.100), "Sta2": (2.130, 1.450, 1.000), "Sta5": (0.0, 1.215, 1.150)}   # v7 (port; 8/9 mirror)
# v9: all four AIM-7 at the lower fuselage corners, two in line per side (x 0.76 clears the 600 gal tank; front pair moved
# forward so its tails clear the rear noses; rear pair stays: further aft its tail leaves the belly and its fins reach the tailpipe)
WELL_SOCK = {"LF": (0.76, 6.75), "LR": (0.76, 10.45)}           # x, s of SOCKET_Well_* (hook engagement face midpoint)
WELL_RAMP = (0.22, 0.10)                                         # trough end ramps (front, aft)
WELLS = {k: (x, s - 1.70 - 0.06 - WELL_RAMP[0], s + 1.96 + 0.04 + WELL_RAMP[1]) for k, (x, s) in WELL_SOCK.items()}   # recess x, s0, s1 (port side; RF/RR mirrored): full depth from 60 mm ahead of the nose tip to 40 mm behind the tail
BEACON_S = 10.25                       # belly anti-collision light (v9: aft of the Sta5 pylon footprint; was 9.9)
SPARROW_R, WELL_R, WELL_TOP = 0.1015, 0.115, 0.0565               # body radius, trough radius, body top above the belly
def well_axis_y(): return BELLY[3] + WELL_TOP - SPARROW_R

def ext_body(q, add):
    nl, nu = Lq(q, (41, 47), (27, 29), (13, 15), (9, 9))
    st = core_stations(q)
    R = core_rings(st, nl, nu); nr, k, _ = R.shape
    ss = np.repeat(st, k)
    m = ring_loft(R, closed=True, cen_fn=lambda P: np.c_[np.zeros(len(P)), np.full(len(P), 2.0), P[:, 2]])
    # classify triangles
    P = m.P; I = m.I; cen = P[I].mean(1); scen = ZN - cen[:, 2]
    ring_i = (np.arange(len(P)) % (k + 1))
    snom = st[np.minimum(np.arange(len(P)) // (k + 1), len(st) - 1)][I].mean(1)     # nominal (leaning-cut) station
    upper = np.min(ring_i[I], 1) >= nl - 1
    ns_ = n_shoulder(nu); ng = nu - 2 * ns_
    glass = (np.min(ring_i[I], 1) >= nl + ns_ - 1) & (np.max(ring_i[I], 1) <= nl + ns_ + ng)
    left = cen[:, 0] >= -1e-6
    def sub(sel):
        II = I[sel]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
        return Mesh(P[u], m.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), "M")
    # belly under the belly plate and the nose-well footprint: removed (the plate / well liner replaces them)
    fn = np.cross(P[I][:, 1] - P[I][:, 0], P[I][:, 2] - P[I][:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    if q <= 1:
        cutA = (fn[:, 1] < -0.85) & (scen > BELLY[0] + 0.02) & (scen < BELLY[1] - 0.02) & (np.abs(cen[:, 0]) < BELLY[2] - 0.05)
        cutB = (fn[:, 1] < -0.85) & (scen > NOSE_WELL[0] + 0.03) & (scen < NOSE_WELL[1] - 0.03) & (np.abs(cen[:, 0]) < NOSE_WELL[2] - 0.03)
        cutB |= _over_trough(cen, scen, fn)
        cut = cutA | cutB
    else: cut = cutA = cutB = np.zeros(len(I), bool)
    glass_rng = (S_WS0, S_CR1)
    in_c = glass & (snom > glass_rng[0]) & (snom < glass_rng[1]) & ~((snom > S_CF1) & (snom < S_CR0))
    body = left & ~in_c & ~cut
    _MG[("lowskin", q)] = P[I][left & ~in_c]                 # the body skin (the belly plate fits to it)
    # A11: the belly cut drops whole triangles (centroid test), which left a gap past the plate's side edge where long
    # triangles reached out over it: give back their part outboard of 4 mm inside the plate edge
    rest = left & ~in_c & cutA & ~cutB
    back = _mesh_minus_convex(sub(rest), [(np.array((1.0, 0.0, 0.0)), BELLY[2] - 0.004)]) if rest.any() else None
    sb_ = ZN - back.P[back.I].mean(1)[:, 2] if back is not None and len(back.I) else np.zeros(0)
    for (a, b, nm, node) in ((0, S_WS0, "fus_nose", None), (S_WS0, 7.0, "fus_cockpit", None), (7.0, 11.5, "fus_mid", None),
                             (11.5, S_TC, "fus_aft", None), (S_TC, S_CHUTE, "fus_tailcone", "TailCone"), (S_CHUTE, 99, "fus_chute", "DragChuteDoor")):
        sel = body & (snom >= a) & (snom < b)
        if sel.any():
            ms = sub(sel); kb = (sb_ >= a) & (sb_ < b)
            if kb.any():
                II = back.I[kb]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
                ms = merge([ms, Mesh(back.P[u], back.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), "M")])
            add(ms, nm, node=node, mirror=True)
    if q <= 2:
        for (a, b, nm, node) in ((S_WS0, S_WS1, "canopy_ws", None), (S_WS1, S_CF1, "canopy_f", "Canopy_Front"), (S_CR0, S_CR1, "canopy_r", "Canopy_Rear")):
            sel = left & in_c & (snom >= a) & (snom < b)
            add(_sheet(sub(sel), q), nm, "glass", node=node, mirror=True)
    else:
        add(sub(left & in_c), "canopy_opq", "opq", mirror=True)
    return dict(rings=R, st=st, nl=nl, nu=nu)

CANOPY_T = 0.008
def _sheet(m, q, t=CANOPY_T):
    if q >= 2: return m
    inner = Mesh(m.P - m.N * t, -m.N, m.UV.copy(), m.I[:, ::-1].copy(), m.mat)
    return merge([m, inner])

def ext_radome(q, add):
    nl, nu = Lq(q, (41, 47), (27, 29), (13, 15), (9, 9))
    n = Lq(q, 18, 11, 6, 4)
    t = np.linspace(0, 1, n) ** 1.9
    ss = list(S_RADOME * t[1:])
    R = np.array([np.c_[core_section(s, nl, nu), Z(np.full(nl + nu, s))] for s in ss])
    m = ring_loft(R, True, cen_fn=lambda P: np.c_[np.zeros(len(P)), radome_yc(ZN - P[:, 2]), P[:, 2]])
    tip = np.array((0.0, float(radome_yc(0)), ZN))
    cap = fan_cap(np.vstack([R[0]]), (0, 0, 1))
    cap.P[0] = tip; cap.N[:] = (0, 0, 1)
    full = merge([m, cap])
    cen = full.P[full.I].mean(1)
    sel = cen[:, 0] >= -1e-6
    II = full.I[sel]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
    add(Mesh(full.P[u], full.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), "M"), "radome", node="Radome", cls="radome", mirror=True)
    # pitot boom on the radome tip (F-4B: short nose pitot)
    if q <= 1:
        add(cyl((0, float(radome_yc(0)), ZN - 0.05), (0, float(radome_yc(0)), ZN + 0.26), 0.012, Lq(q, 10, 6), r1=0.008), "pitot", node="Radome", cls="steel")

def ext_ducts(q, add):
    ns, nc = Lq(q, (5, 6), (3, 4), (2, 2), (1, 1))
    th = 0.055
    sp = Lq(q, 0.15, 0.26, 0.75, 1.4)
    st = np.unique(np.r_[np.arange(S_LIP, S_NOZ, sp), [S_LIP + 0.03, S_LIP + 0.08, 6.3, BELLY[1], S_NOZ]])
    def ring(s, inset=0.0, rake=1.0, dz=0.0):
        """C-shaped lip: top, outer and bottom lips curl; the inboard side has no lip -- the duct's inner wall runs flat
        into the splitter plate (variable ramp) that stands off the fuselage ahead of it."""
        xi, xo, y0, y1, r = duct_params(s)
        L = rr_loop(xi, xo, y0, y1, r, ns, nc, inset, inner_inset=min(inset, 0.012))
        f = rake * max(0.0, 1 - (s - S_LIP) / 0.35)
        z = Z(s) - lip_dz(L[:, 1]) * f * (-1) + dz
        return np.c_[L, np.full(len(L), 0.0) + z]
    rings = [ring(s) for s in st]
    # lip curl and inner duct (one continuous surface: inner duct -> lip -> outer skin)
    nlip = Lq(q, 6, 4, 2, 0)
    lipr = []
    for a in np.linspace(math.pi, 0, nlip + 2)[1:-1]:
        lipr.append(ring(S_LIP, th * (1 - math.cos(a)) / 2, dz=th * 0.55 * math.sin(a)))
    def deep_ring(d):
        """Inner duct d metres behind the lip: the walls converge and turn inboard toward the engine face (the inboard
        wall is the variable ramp), so the trunk reads deep from the front and the dark compressor blank sits round a bend."""
        R = ring(S_LIP, th, dz=-d); k = sstep(0.0, 1.8, d)
        c0 = np.array((0.5 * (R[:, 0].max() + R[:, 0].min()), 0.5 * (R[:, 1].max() + R[:, 1].min())))
        c1 = np.array((0.80, 1.86)); sc = 1 - 0.24 * k
        R[:, :2] = c0 + (c1 - c0) * k + (R[:, :2] - c0) * sc
        return R
    deep = [deep_ring(d) for d in (Lq(q, [1.8, 1.45, 1.1, 0.75, 0.45, 0.22, 0.08, 0.02], [1.8, 1.2, 0.7, 0.3, 0.05], [1.6, 0.6, 0.1], [1.2])[0:])]
    allr = deep + lipr + rings
    m = ring_loft(np.array(allr), True)
    kk = len(rings[0]) + 1; last = m.P[-kk:]; nlast = m.N[-kk:]
    if np.einsum("ij,ij->", nlast[:, :2], last[:, :2] - (ENG_X, ENG_Y)) < 0: m.I = m.I[:, ::-1].copy(); m.N = -m.N
    # split by ring index: inner duct (+ lip) vs outer skin
    k = len(rings[0]) + 1; ri = np.arange(len(m.P)) // k
    tri_r = ri[m.I].max(1); n_in = len(deep) + len(lipr)
    def sub(sel):
        II = m.I[sel]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
        return Mesh(m.P[u], m.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), "M")
    cenz = ZN - m.P[m.I].mean(1)[:, 2]; cy = m.P[m.I].mean(1)[:, 1]
    inner = tri_r <= len(deep) - 1
    lip = (tri_r > len(deep) - 1) & (tri_r <= n_in)
    outer = tri_r > n_in
    fn = np.cross(m.P[m.I][:, 1] - m.P[m.I][:, 0], m.P[m.I][:, 2] - m.P[m.I][:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    cut = (fn[:, 1] < -0.85) & (cenz > BELLY[0] + 0.02) & (cenz < BELLY[1] - 0.02) & (cy < BELLY[3] + 0.03) & (m.P[m.I][:, :, 0].max(1) < BELLY[2] - 0.005) if q <= 1 else np.zeros(len(fn), bool)
    if q <= 1: cut |= _over_trough(m.P[m.I].mean(1), cenz, fn)
    add(sub(inner), "duct_in", cls="intake", mirror=True, dens=0.5)
    add(sub(lip), "duct_lip", cls="lip", mirror=True)
    for (a, b, nm) in ((0, 9.0, "duct_fwd"), (9.0, 12.0, "duct_mid"), (12.0, 99, "duct_aft")):
        sel = outer & ~cut & (cenz >= a) & (cenz < b)
        add(sub(sel), nm, mirror=True)
    # compressor-face blank at the end of the inner duct (dark)
    if q <= 2: add(fan_cap(deep[0], (0, 0, 1)), "duct_face", cls="dark", mirror=True, dens=0.3)

def ext_splitter(q, add):
    """Splitter plate (perforated boundary-layer plate) standing 6 cm off the fuselage side, raked like the lip, running
    back into the variable ramp (the inner wall of the intake)."""
    x0, x1 = 0.665, 0.681
    def s_front(y): return S_SPLIT - LIP_RAKE * (y - 1.89)
    ya, yb_ = 1.235, 2.585
    pts = []
    n = Lq(q, 6, 3, 2, 1)
    for t in np.linspace(0, 1, Lq(q, 8, 5, 3, 2)): y = ya + 0.04 + (yb_ - ya - 0.08) * t; pts.append((float(Z(s_front(y))), y))
    for a in np.linspace(0, math.pi / 2, n + 1): pts.append((float(Z(s_front(yb_ - 0.04))) - 0.04 + 0.04 * math.cos(a) * 0, yb_ - 0.04 + 0.04 * math.sin(a)))
    pts += [(float(Z(S_LIP + 0.60)), yb_ - 0.12), (float(Z(S_LIP + 0.60)), ya + 0.03)]
    pts.append((float(Z(s_front(ya + 0.04))), ya))
    poly = [(zz, yy) for zz, yy in pts]
    from ext.aircraft import ex_x
    plate = ex_x(poly[::-1], x0, x1, Lq(q, 0.004, 0.003, 0, 0), Lq(q, 2, 1, 0, 0))
    add(plate, "splitter", cls="splitter", mirror=True)
    if q == 0:   # three standoff struts between plate and fuselage side
        for (s_, y_) in ((S_LIP - 0.10, 1.55), (S_LIP - 0.10, 2.20), (S_LIP + 0.35, 1.85)):
            add(box3(0.585, x0 + 0.002, y_ - 0.02, y_ + 0.02, float(Z(s_)) - 0.06, float(Z(s_)) + 0.06, 0.008, 1), "split_strut", cls="paint", mirror=True)

def _belly_xs(q):
    xs = list(np.linspace(0, BELLY[2], Lq(q, 11, 7, 5, 2)))
    if q <= 1:
        for nm, (xc, s0, s1) in WELLS.items():
            xs += list(xc + np.linspace(-WELL_R - 0.02, WELL_R + 0.02, Lq(q, 9, 5)))
        for (xa, xb, s0, s1) in _slot_feet(): xs += [xa, xb]
    xs += [NOSE_WELL[2]]                     # the belly plate now starts ahead of the nose-wheel well's aft end
    return np.unique(np.round(xs, 4))

# AIM-7D upper wings / fins (X layout) run up into the fuselage: slots in the 45 deg planes through the body axis.
# (z0, z1 relative to the well socket, missile +Z = forward; radial reach from the axis; slot width) -- stores spec v3
SLOTS = ((-0.135, 0.610, 0.53, 0.05), (-1.940, -1.480, 0.425, 0.02))   # A10: 10 mm open past the store's wing / fin roots at both ends
def _slot_x(w):
    """Lateral offsets (from the well centre) where a 45 deg slot of width w leaves the trough surface."""
    a = math.asin(w / 2 / WELL_R)
    return WELL_R * math.cos(math.radians(45) + a), WELL_R * math.cos(math.radians(45) - a)

def _slot_feet():
    """Belly-plane footprints of all slots, port side: (x0, x1, s0, s1)."""
    out = []
    for nm, (xc, ss_) in WELL_SOCK.items():
        for (z0, z1, rr, w) in SLOTS:
            a, b = _slot_x(w)
            for sx in (1, -1):
                xa, xb = sorted((xc + sx * a, xc + sx * b))
                out.append((xa, xb, ss_ - z1, ss_ - z0))
    return out

def _over_trough(cen, scen, fn):
    """Lower skin faces that hang below the Sparrow trough roof (aft corners of the trunks): removed, the trough covers them."""
    out = np.zeros(len(cen), bool); ya = well_axis_y()
    for nm, (xc, s0, s1) in WELLS.items():
        out |= (fn[:, 1] < -0.3) & (np.abs(np.abs(cen[:, 0]) - xc) < WELL_R + 0.03) & (cen[:, 1] < ya + WELL_R + 0.03) & (scen > s0) & (scen < s1)
    return out

def well_depth(x, s):
    """Recess height above the belly plane at (x, s) (port side; >= 0)."""
    ya = well_axis_y(); out = np.zeros(np.broadcast(x, s).shape)
    for nm, (xc, s0, s1) in WELLS.items():
        dx = np.asarray(x) - xc
        yt = ya + np.sqrt(np.clip(WELL_R ** 2 - dx ** 2, 0, None)) - BELLY[3]
        yt = np.where(np.abs(dx) < WELL_R, np.clip(yt, 0, None), 0)
        ramp = np.clip(np.minimum((np.asarray(s) - s0) / WELL_RAMP[0], (s1 - np.asarray(s)) / WELL_RAMP[1]), 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        out = np.maximum(out, yt * ramp)
    return out

def ext_belly(q, add):
    if q >= 2: return
    xs = _belly_xs(q)
    ss = list(np.arange(BELLY[0], BELLY[1], Lq(q, 0.30, 0.6))) + [BELLY[1], NOSE_WELL[1]]
    ss += list(np.arange(10.35, BELLY[1], Lq(q, 0.06, 0.15)))     # A11: dense rows where the plate follows the curved skin
    for nm, (xc, s0, s1) in WELLS.items():
        ss += list(np.linspace(s0, s0 + WELL_RAMP[0] + 0.04, Lq(q, 5, 3))) + list(np.linspace(s1 - WELL_RAMP[1] - 0.02, s1, Lq(q, 5, 3)))
    feet = _slot_feet()
    for (xa, xb, s0, s1) in feet: ss += [s0, s1]
    ss = np.unique(np.round(ss, 4))
    X, Sg = np.meshgrid(xs, ss)
    Y = BELLY[3] + well_depth(X, Sg)
    Y = np.where(X > BELLY[2] - 0.04, BELLY[3] + 0.007 * (X - (BELLY[2] - 0.04)) / 0.04, Y)
    # A10: aft of s 10.35 the body / trunk bottom rises above the plate: there the plate follows the lowest skin 3 mm below
    # it, so its aft and side edges meet the skin; the front and side edges get a short closing skirt up to the skin
    Tall = np.concatenate([_MG.get(("lowskin", q), np.zeros((0, 3, 3)))] + [it.m.P[it.m.I] for it in getattr(add, "L", []) if it.part.startswith("duct")])
    fn = np.cross(Tall[:, 1] - Tall[:, 0], Tall[:, 2] - Tall[:, 0]); T = Tall[fn[:, 1] < -0.05 * np.linalg.norm(fn, axis=1)]
    upv = lambda n: np.tile((0.0, 1.0, 0.0), (n, 1))
    O = np.c_[X.ravel(), np.zeros(X.size), Z(Sg).ravel()]
    ysk = _ray_tris(O, upv(len(O)), T[:, 0], T[:, 1], T[:, 2])[0].reshape(X.shape)
    ysk = np.where((ysk < BELLY[3] + 0.25) & (Sg > 9.0), ysk, np.inf)
    for r in range(len(ysk)):                 # rays that slip through skin cut over the troughs: interpolate across
        f = np.isfinite(ysk[r])
        if f.sum() >= 2:
            a, b = X[r][f].min(), X[r][f].max(); g = ~f & (X[r] > a - 0.1) & (X[r] < b + 0.1)
            ysk[r][g] = np.interp(X[r][g], X[r][f], ysk[r][f])
    wr = np.clip((Sg - 10.35) / 0.45, 0, 1)        # flat (as A9) under the Sta5 pylon, blending in aft of s 10.35
    tgt_ = np.where(np.isfinite(ysk), ysk - 0.003, -np.inf)       # A11: no edge ramp here (it lifted the edge above the skin)
    Y = Y + wr * np.maximum(tgt_ - Y, 0.0)
    def skirt(Pb, nrm, lip=0.0):               # vertical strip from the plate edge points Pb up to the first skin above
        h = _ray_tris(Pb + (0, 0.001, 0), upv(len(Pb)), Tall[:, 0], Tall[:, 1], Tall[:, 2])[0]
        h = np.where(np.isfinite(h) & (h < 0.30), h + 0.004, lip)    # (no skin above: a short lip closes the edge view)
        if h.max() < 0.004: return None
        m = patch(np.stack([Pb, Pb + np.c_[np.zeros(len(h)), h, np.zeros(len(h))]], 1), ref=nrm)
        Tm = m.P[m.I]; m.I = m.I[np.linalg.norm(np.cross(Tm[:, 1] - Tm[:, 0], Tm[:, 2] - Tm[:, 0]), axis=1) > 1e-6]
        nn = np.asarray(nrm, float) * 0.35 + (0, -1, 0); m.N = np.tile(nn / np.linalg.norm(nn), (len(m.P), 1))   # A11: shaded like the plate (no bright edge line)
        return m
    skirts = [skirt(np.c_[X[0], Y[0], np.full(X.shape[1], Z(Sg[0, 0]))], (0, 0, 1)),
              skirt(np.c_[X[:, -1], Y[:, -1], Z(Sg[:, -1])], (1, 0, 0), lip=0.025),
              skirt(np.c_[X[-1], Y[-1], np.full(X.shape[1], Z(Sg[-1, 0]))], (0, 0, -1))]
    G = np.dstack([X, Y, Z(Sg)])
    bm = patch(G, ref=(0, -1, 0))
    c = bm.P[bm.I].mean(1); cs = ZN - c[:, 2]; hole = np.zeros(len(c), bool)
    # (the slot mouths are cut exactly by _slot_pass)
    hole |= (c[:, 0] < NOSE_WELL[2]) & (cs < NOSE_WELL[1])
    bm.I = bm.I[~hole]
    add(merge([bm] + [k for k in skirts if k is not None]), "belly", mirror=True)
    # slot liners: thin dark boxes up into the fuselage, open where they leave the trough
    ya = well_axis_y()
    for nm, (xc, ss_) in WELL_SOCK.items():
        for (z0, z1, rr, w) in SLOTS:
            for sx in (1, -1):
                e = np.array((sx * math.cos(math.radians(45)), math.sin(math.radians(45)), 0.0)); t = np.array((-e[1], e[0], 0.0))
                M = np.eye(4); M[:3, 0] = t; M[:3, 1] = e; M[:3, 3] = (xc, ya, 0.0)
                bx = box3(-w / 2, w / 2, WELL_R - 0.012, rr, float(Z(ss_)) + z0, float(Z(ss_)) + z1).flip()
                keep = bx.P[bx.I][:, :, 1].max(1) > WELL_R - 0.011
                bx.I = bx.I[keep]
                add(bx.xf(M), "well_slot", cls="dark", mirror=True, dens=0.25)
    # nose wheel well liner: box up into the nose with a flange that covers the cut skin edge
    s0, s1, hw = NOSE_WELL
    yb0 = float(stv(TB_YB, s0)); yb1 = float(stv(TB_YB, s1))
    yr = 1.84; sv_ = np.linspace(s0, s1, 7); ybv = [float(stv(TB_YB, v)) - 0.003 for v in sv_]
    cen = np.array((0.0, 1.55, float(Z(0.5 * (s0 + s1)))))
    wl = [patch(np.array([[(hw, yb_, float(Z(v))), (hw, yr, float(Z(v)))] for v, yb_ in zip(sv_, ybv)]), cen=cen).flip(),
          patch(np.array([[(0.0, ybv[0], float(Z(s0))), (0.0, yr, float(Z(s0)))], [(hw, ybv[0], float(Z(s0))), (hw, yr, float(Z(s0)))]]), cen=cen).flip(),
          patch(np.array([[(0.0, ybv[-1], float(Z(s1))), (0.0, yr, float(Z(s1)))], [(hw, ybv[-1], float(Z(s1))), (hw, yr, float(Z(s1)))]]), cen=cen).flip(),
          patch(np.array([[(0.0, yr, float(Z(v))), (hw, yr, float(Z(v)))] for v in sv_]), cen=cen).flip()]
    add(merge(wl), "nosewell", cls="white", mirror=True, dens=0.5)

# ------------------------------------------------------------------ wings
LEF_U, TEF_U = 0.14, 0.80               # inner wing LE flap / TE flap-aileron hinge chord fractions
OLEF_U = 0.16
W_ROOT = 1.22                            # inner-wing root rib: buried in the trunk side, clear of the intake duct
FLAP_X = (1.68, 2.77); AIL_X = (2.80, 4.085); LEFI_X = (1.98, 4.11); SPOIL = (2.92, 3.98, 0.60, 0.77)
# speed brake: under the wing root, inboard of the Sta2/8 pylon and its inboard AIM-9, just aft of the main-wheel well
# (A10: moved aft 1.01 m, the wheel now stows flat where it was); plan rectangle (level frame): x0, x1, s0 (front hinge,
# spanwise axis), s1
SB = (1.37, 1.655, 9.86, 10.46)

def wing_u(x, s):
    """Inner-wing chord fraction at span x and level station s."""
    le = W_LE(x); te = W_TE(x)
    return (Z(s) - le) / (te - le)

def wing_pt(x, s, sg):
    x = np.atleast_1d(np.asarray(x, float)); s = np.broadcast_to(np.asarray(s, float), x.shape)
    return INNER.f(x, wing_u(x, s), np.full(len(x), sg))
OLEFX = (4.16, 5.80)

def hinge_pts(surf, x0, x1, u, sg=0, M=None):
    """Hinge line end points at chord fraction u (sg 0: mid thickness, -1 lower skin, +1 upper skin)."""
    out = []
    for x in (x0, x1):
        a = surf.f(np.array([x]), np.array([u]), np.array([1]))[0]; b = surf.f(np.array([x]), np.array([u]), np.array([-1]))[0]
        p = 0.5 * (a + b) if sg == 0 else (a if sg > 0 else b)
        if M is not None: p = (M @ np.r_[p, 1])[:3]
        out.append(p)
    return np.array(out)

def _wing_lower_cut(q, xa, xb):
    """Inner-wing main box (u LEF..TEF): skin grid with constant-station lines through the speed-brake and leg-door
    opening (lower skin) and constant-u lines round the spoiler opening (upper skin); the openings are cut out. The main-gear
    wheel well and leg bay (convex plan polygons) are clipped out of the lower skin exactly."""
    nx = Lq(q, 18, 10, 6, 3)
    holes_lo = [SB] if q <= 2 else []
    xs = np.unique(np.r_[np.linspace(xa, xb, nx), [h[i] for h in holes_lo for i in (0, 1)], [SPOIL[0], SPOIL[1]] if q <= 2 else []])
    base = np.unique(np.r_[useq(0.0, TEF_U, Lq(q, 22, 12, 7, 4)), [SPOIL[2], SPOIL[3], LEF_U]])
    base = base[base >= LEF_U - 1e-9]    # the leading edge ahead of LEF_U is the wing_le / LE-flap pieces (no doubled skin)
    keep_u = {LEF_U, TEF_U, SPOIL[2], SPOIL[3], float(base[-1])}
    lines = []                           # constant-station lines, active over [x0, x1] (constant u beyond the ends)
    for (x0, x1, s0, s1) in holes_lo:
        for st in (s0, s1): lines.append((st, x0, x1))
    def line_u(L, x): return wing_u(np.clip(x, L[1], L[2]), L[0])
    drop = np.zeros(len(base), bool)
    for L in lines:
        uu = line_u(L, xs); a, b = uu.min() - 0.012, uu.max() + 0.012
        drop |= (base > a) & (base < b) & ~np.isin(base, list(keep_u))
    base = base[~drop]
    U = np.array([np.sort(np.r_[base, [line_u(L, x) for L in lines]]) for x in xs])
    for k in range(1, U.shape[1]):       # crossing lines: keep a minimum spacing
        U[:, k] = np.maximum(U[:, k], U[:, k - 1] + 1e-3)
    f = INNER.f
    Gu = np.array([f(np.full(U.shape[1], x), U[i], np.ones(U.shape[1])) for i, x in enumerate(xs)])
    Gl = np.array([f(np.full(U.shape[1], x), U[i], -np.ones(U.shape[1])) for i, x in enumerate(xs)])
    mu = patch(Gu, ref=(0, 1, 0)); ml = patch(Gl, ref=(0, -1, 0))
    def cut(m, G, holes, by_u):
        # grid quads -> triangles (two per quad, row-major over (xs, cols)); drop the quads whose centre is inside a hole
        nxs, nus = G.shape[0], G.shape[1]
        ii, jj = np.meshgrid(np.arange(nxs - 1), np.arange(nus - 1), indexing="ij")
        xc = 0.5 * (xs[ii] + xs[ii + 1])
        uc = 0.25 * (U[ii, jj] + U[ii + 1, jj] + U[ii, jj + 1] + U[ii + 1, jj + 1])
        sc = ZN - (W_LE(xc) + uc * (W_TE(xc) - W_LE(xc)))
        inside = np.zeros(xc.shape, bool)
        for (x0, x1, a, b) in holes:
            if by_u: inside |= (xc > x0) & (xc < x1) & (uc > a) & (uc < b)
            else: inside |= (xc > x0) & (xc < x1) & (sc > a) & (sc < b)
        m.I = m.I[~np.repeat(inside.ravel(), 2)]
    if holes_lo: cut(ml, Gl, holes_lo, False)
    if q <= 2: ml = _mesh_minus_polys(ml, list(mg_wells(q)[:2]))
    if q <= 2: cut(mu, Gu, [SPOIL], True)
    return merge([mu, ml]), xs, base

def ext_wings(q, add):
    nx = Lq(q, 14, 8, 5, 3); nu = Lq(q, 16, 9, 6, 3)
    W = INNER
    # leading edge: fixed inboard, LE flap outboard (node)
    xr = W_ROOT if q < 3 else 1.33   # LOD3: no buried root (at far range depth precision would let it show through the trunk)
    add(W.seg(xr, LEFI_X[0], 0.0, LEF_U, Lq(q, 6, 3, 2, 2), Lq(q, 12, 7, 5, 3)), "wing_le", mirror=True)
    add(W.seg(LEFI_X[0] + 0.004, LEFI_X[1], 0.0, LEF_U - 0.002, nx, Lq(q, 12, 7, 5, 3)), "wing_lef", node="LEFlapIn_L", cls="white", mirror=True)
    # main box (cut faces closed), speed-brake hole in the lower skin
    box, xs, us = _wing_lower_cut(q, xr, X_FOLD)
    caps = []
    for x, sgn in ((xr, -1), (X_FOLD, 1)):
        uu = useq(0.0, TEF_U, Lq(q, 22, 12, 7, 4))
        uu = uu[uu >= LEF_U - 0.01] if x > LEFI_X[0] else uu
        loop = np.r_[W.f(np.full(len(uu), x), uu, np.ones(len(uu))), W.f(np.full(len(uu), x), uu[::-1], -np.ones(len(uu)))]
        caps.append(fan_cap(loop, (sgn, 0, 0)))
    for u in (TEF_U,):
        A = np.array([W.f(np.array([x]), np.array([u]), np.array([1]))[0] for x in xs])
        B = np.array([W.f(np.array([x]), np.array([u]), np.array([-1]))[0] for x in xs])
        caps.append(patch(np.stack([A, B], 1), ref=(0, 0, -1)))
    A = np.array([W.f(np.array([x]), np.array([LEF_U]), np.array([1]))[0] for x in xs if x >= LEFI_X[0]])
    B = np.array([W.f(np.array([x]), np.array([LEF_U]), np.array([-1]))[0] for x in xs if x >= LEFI_X[0]])
    caps.append(patch(np.stack([A, B], 1), ref=(0, 0, 1)))
    add(merge([box] + caps), "wing_in", mirror=True)
    # trailing edge: root fillet piece, flap, aileron (nodes)
    add(W.seg(xr, FLAP_X[0] - 0.004, TEF_U, 1.0, 2, nu), "wing_te", mirror=True)
    add(W.seg(FLAP_X[0], FLAP_X[1], TEF_U + 0.004, 1.0, nx, nu), "flap", node="Flap_L", cls="white", mirror=True)
    add(W.seg(AIL_X[0], AIL_X[1], TEF_U + 0.004, 1.0, nx, nu), "aileron", node="Aileron_L", cls="white", mirror=True)
    add(W.seg(FLAP_X[1] + 0.003, AIL_X[0] - 0.003, TEF_U + 0.004, 1.0, 2, nu), "wing_te2", mirror=True)
    add(W.seg(AIL_X[1] + 0.003, X_FOLD, TEF_U + 0.004, 1.0, 2, nu), "wing_te3", mirror=True)
    # upper-surface spoiler: flush plate in its own opening (shallow well under it), hinged at its leading edge
    if q <= 2:
        x0, x1, u0, u1 = SPOIL; xs_ = np.linspace(x0 + 0.004, x1 - 0.004, Lq(q, 6, 3, 2)); us_ = np.linspace(u0 + 0.003, u1 - 0.003, Lq(q, 5, 3, 2))
        G = np.array([W.f(np.full(len(us_), x), us_, np.ones(len(us_))) for x in xs_])
        Gi = G - (0, 0.012, 0)
        sp = [patch(G, ref=(0, 1, 0))]
        for E, Ei in ((G[0], Gi[0]), (G[-1], Gi[-1]), (G[:, 0], Gi[:, 0]), (G[:, -1], Gi[:, -1])):
            sp.append(patch(np.stack([E, Ei], 1), cen=G.reshape(-1, 3).mean(0) - (0, 0.006, 0)))
        if q <= 1: sp.append(patch(Gi, ref=(0, -1, 0)))
        add(merge(sp), "spoiler", node="Spoiler_L", cls="white", mirror=True)
        xs_ = np.linspace(x0, x1, Lq(q, 6, 3, 2)); us_ = np.linspace(u0, u1, Lq(q, 5, 3, 2))
        Gs = np.array([W.f(np.full(len(us_), x), us_, np.ones(len(us_))) for x in xs_]); Gw = Gs - (0, 0.04, 0)
        wl = [patch(Gw, ref=(0, 1, 0))]
        for E, Ei in ((Gs[0], Gw[0]), (Gs[-1], Gw[-1]), (Gs[:, 0], Gw[:, 0]), (Gs[:, -1], Gw[:, -1])):
            wl.append(patch(np.stack([E - (0, 0.001, 0), Ei], 1), cen=Gw.reshape(-1, 3).mean(0) + (0, 0.02, 0)).flip())
        add(merge(wl), "spoiler_well", cls="dark", mirror=True, dens=0.4)
    # speed brake: flush panel in its own opening (red inner face, red well above it), hinged at its front edge
    if q <= 2:
        x0, x1, s0, s1 = SB
        xs_ = np.linspace(x0 + 0.004, x1 - 0.004, Lq(q, 4, 3, 2)); ss_ = np.linspace(s0 + 0.004, s1 - 0.004, Lq(q, 7, 4, 2))
        G = np.array([wing_pt(np.full(len(ss_), x), ss_, -1) for x in xs_])
        Gi = G + (0, 0.025, 0)
        pan = [patch(G, ref=(0, -1, 0))]
        side = []
        for E, Ei in ((G[0], Gi[0]), (G[-1], Gi[-1]), (G[:, 0], Gi[:, 0]), (G[:, -1], Gi[:, -1])):
            side.append(patch(np.stack([E, Ei], 1), cen=G.reshape(-1, 3).mean(0) + (0, 0.012, 0)))
        add(merge(pan + side), "sbrake", node="SpeedBrake_L", mirror=True)
        add(patch(Gi, ref=(0, 1, 0)), "sbrake_in", node="SpeedBrake_L", cls="red", mirror=True, dens=0.6)
        xs_ = np.linspace(x0, x1, Lq(q, 4, 3, 2)); ss_ = np.linspace(s0, s1, Lq(q, 7, 4, 2))
        Gs = np.array([wing_pt(np.full(len(ss_), x), ss_, -1) for x in xs_]); Gw = Gs + (0, 0.12, 0)
        wl = [patch(Gw, ref=(0, -1, 0))]
        for E, Ei in ((Gs[0], Gw[0]), (Gs[-1], Gw[-1]), (Gs[:, 0], Gw[:, 0]), (Gs[:, -1], Gw[:, -1])):
            wl.append(patch(np.stack([E + (0, 0.001, 0), Ei], 1), cen=Gw.reshape(-1, 3).mean(0) - (0, 0.06, 0)).flip())
        add(merge(wl), "sbrake_well", cls="red", mirror=True, dens=0.5)
    # main-gear wheel well and leg bay (open with the gear down; the doors close them flush): white walls up to a roof
    # 8 mm under the upper skin; no wall between the two
    if q <= 2:
        Wp, Gp, cp, dv, tl = mg_wells(q)
        wl = []
        for Q in (Wp, Gp):
            st_ = Lq(q, 0.05, 0.08, 0.16)
            rf, Bh = _poly_patch(Q, 1, nr=Lq(q, 3, 2, 1), dy=-0.008, step=st_)
            wl.append(rf.flip())
            _, Bl = _poly_patch(Q, -1, nr=1, dy=0.001, step=st_)
            k = len(Bl); S_ = np.concatenate([np.stack([Bl, Bh], 1), np.stack([Bl[:1], Bh[:1]], 1)], 0)
            w = patch(S_, cen=np.r_[Q.mean(0)[0], 1.6, float(Z(Q.mean(0)[1]))]).flip()
            cc = w.P[w.I].mean(1); onl = np.abs(np.c_[cc[:, 0], ZN - cc[:, 2]] @ dv - tl) < 2e-3
            w.I = w.I[~onl]; wl.append(w)
        add(merge(wl), "mg_bay", cls="white", mirror=True, dens=0.4)
    # ---- outer panel (node OuterWing_L): built flat, turned up 12 deg about the fold line
    O = OUTER_FLAT; xo0 = X_FOLD - 0.06
    parts = [(O.seg(xo0, OLEFX[0] - 0.004, 0.0, 1.0, 2, Lq(q, 20, 11, 7, 4)), "owing_root", None, "paint"),
             (O.seg(OLEFX[0], OLEFX[1], 0.0, OLEF_U - 0.002, nx, Lq(q, 12, 7, 5, 3)), "owing_lef", "LEFlapOut_L", "white"),
             (O.seg(OLEFX[0] - 0.004, X_TIPP - 0.05, OLEF_U, 1.0, nx, Lq(q, 18, 10, 6, 3)), "owing", None, "paint"),
             (O.seg(OLEFX[1] + 0.004, X_TIPP - 0.05, 0.0, OLEF_U, 2, Lq(q, 12, 7, 5, 3)), "owing_le_tip", None, "paint")]
    for m, nm, nd, cl in parts:
        add(m.xf(M_DIH), nm, node=nd or "OuterWing_L", cls=cl, mirror=True)
    # wing tip: rounded fairing with the nav light (lens separate)
    if q <= 2:
        xs_t = np.linspace(X_TIPP - 0.05, X_TIPP, Lq(q, 4, 3, 2))
        us_t = useq(0, 1, Lq(q, 18, 10, 6))
        rings = []
        for x in xs_t:
            k = (x - (X_TIPP - 0.05)) / 0.05; sc = math.sqrt(max(1 - k * k, 0.0)) * 0.98 + 0.02
            up_ = O.f(np.full(len(us_t), x), us_t, np.ones(len(us_t))); lo_ = O.f(np.full(len(us_t) - 2, x), us_t[::-1][1:-1], -np.ones(len(us_t) - 2))
            ring = np.r_[up_, lo_]; c = Y_W
            ring[:, 1] = c + (ring[:, 1] - c) * sc
            rings.append(ring)
        tipm = ring_loft(np.array(rings), True)
        tipm = merge([tipm, fan_cap(rings[-1], (1, 0, 0))])
        add(tipm.xf(M_DIH), "owing_tip", node="OuterWing_L", mirror=True)
        # nav light: clear lens fairing at the tip leading edge (red port / green starboard: lens material by side)
        c = O.f(np.array([X_TIPP]), np.array([0.25]), np.array([1]))[0] * 0 + np.r_[X_TIPP + 0.005, Y_W, float(OW_LE(X_TIPP)) - 0.35]
        lens = lat([(0.0, 0.0), (0.024, 0.0), (0.024, 0.03), (0.016, 0.05), (0.0, 0.055)], Lq(q, 12, 8, 6), "x", tuple(c))
        add(lens.xf(M_DIH), "lens_nav", "lens", node="OuterWing_L", mirror=True)
    # level pylon attach pads under Sta 1/2 (Sta 8/9 mirrored): bottom face at the socket height, top buried in the wing
    if q <= 2:
        for (sx_, sy_, sz_), (L_, W_) in ((STA["Sta2"], (2.20, 0.15)), (STA["Sta1"], (1.60, 0.14))):
            add(box3(sx_ - W_ / 2, sx_ + W_ / 2, sy_, sy_ + 0.12, sz_ - L_ / 2, sz_ + L_ / 2, Lq(q, 0.006, 0.0, 0.0), 1), "pylon_pad", mirror=True)
    # fold hinge fairing on the upper skin (small knuckles)
    if q <= 1:
        for s_ in (9.05, 10.05, 11.05):
            p = INNER.f(np.array([X_FOLD]), np.array([(s_ - float(ZN - W_LE(X_FOLD))) / float(W_LE(X_FOLD) - W_TE(X_FOLD))]), np.array([1]))[0]
            add(cyl((X_FOLD, p[1] + 0.006, p[2] - 0.06), (X_FOLD, p[1] + 0.006, p[2] + 0.06), 0.016, Lq(q, 10, 6)), "fold_knuckle", cls="paint", mirror=True)

# ------------------------------------------------------------------ tail
FIN_RUD = (3.20, 4.38, 0.84)          # rudder y0, y1, hinge chord fraction

def ext_tail(q, add):
    nx = Lq(q, 12, 7, 4, 3); nu = Lq(q, 16, 9, 6, 3)
    F = FIN; y0, y1, ur = FIN_RUD
    fy0 = FIN_Y0 if q < 3 else 3.12      # LOD3: root at the spine (nothing buried; see the wing root)
    add(F.seg(fy0, FIN_TIP_Y - 0.06, 0.0, ur, nx, nu), "fin", node="Fin", mirror="half")
    add(F.seg(fy0, y0 - 0.004, ur, 1.0, 3, nu), "fin_te0", node="Fin", mirror="half")
    add(F.seg(y1 + 0.004, FIN_TIP_Y - 0.06, ur, 1.0, 4, nu), "fin_te1", node="Fin", mirror="half")
    add(F.seg(y0, y1, ur + 0.004, 1.0, nx, nu), "rudder", node="Rudder", cls="white", mirror="half")
    # fin cap: rounded tip with the white tail light at the trailing corner
    if q <= 2:
        ys_ = np.linspace(FIN_TIP_Y - 0.06, FIN_TIP_Y, Lq(q, 4, 3, 2)); us_ = useq(0, 1, Lq(q, 18, 10, 6))
        rings = []
        for y in ys_:
            k = (y - (FIN_TIP_Y - 0.06)) / 0.06; sc = math.sqrt(max(1 - k * k, 0.0)) * 0.97 + 0.03
            r_ = np.r_[F.f(np.full(len(us_), y), us_, np.ones(len(us_))), F.f(np.full(len(us_) - 2, y), us_[::-1][1:-1], -np.ones(len(us_) - 2))]
            r_[:, 0] *= sc; rings.append(r_)
        add(merge([ring_loft(np.array(rings), True), fan_cap(rings[-1], (0, 1, 0))]), "fin_tip", node="Fin", mirror="half")
        add(lat([(0, 0), (0.022, 0), (0.022, 0.02), (0.0, 0.045)], Lq(q, 10, 6, 5), "-z", (0, FIN_TIP_Y - 0.12, float(FN_TE(FIN_TIP_Y - 0.12)) + 0.005)),
            "lens_tail", "lens", node="Fin")
    # fin-root fillets: concave quarter-round blends (radius up to 9 cm) from the fin skin onto the spine, so the fin grows
    # out of the boom instead of standing on it
    if q <= 2:
        def body_y(s, x):
            p = core_params(s)
            return p["ys"] + p["hu"] * float(arch_g(x / p["w"], p["eu"], p["bl"], p.get("sp", 0.0), p.get("fs", 0.5), p.get("ws", 0.65)))
        sa_ = float(ZN - FN_LE(3.17)) + 0.05; sb2 = 17.55
        na = Lq(q, 5, 3, 2)
        rows = []
        for s in np.linspace(sa_, sb2, Lq(q, 34, 18, 9)):
            yb_ = body_y(s, 0.0)
            L_, T_ = float(ZN - FN_LE(yb_)), float(ZN - FN_TE(yb_))
            u = np.clip((s - L_) / max(T_ - L_, 1e-3), 0, 1)
            hf = float(FN_TC(yb_)) * (T_ - L_) * float(thick(u)) / 2
            rf = 0.09 * min(1.0, (s - sa_) / 0.9, (sb2 - s) / 0.5) + 0.004
            yb2 = body_y(s, hf + rf) - 0.004
            row = []
            for a in np.linspace(0, math.pi / 2, na):
                row.append((hf - 0.003 + rf * (1 - math.cos(a)), yb2 + rf * (1 - math.sin(a)), float(Z(s))))
            rows.append(row)
        G = np.array(rows)
        add(patch(G, ref=(1, 1, 0)), "fin_fillet", mirror=True)
    # stabilators (built flat at the root, drooped 23 deg about the root point; pivot on the spindle)
    S_ = STAB_FLAT
    add(S_.seg(-0.30 if q < 3 else -0.02, ST_SPAN - 0.03, 0.0, 1.0, nx, Lq(q, 18, 10, 6, 3)).xf(M_ANH), "stab", node="Stabilator_L", cls="paint", mirror=True)
    if q <= 2:
        xs_ = np.linspace(ST_SPAN - 0.03, ST_SPAN, 3); us_ = useq(0, 1, Lq(q, 18, 10, 6))
        rings = []
        for x in xs_:
            k = (x - (ST_SPAN - 0.03)) / 0.03; sc = math.sqrt(max(1 - k * k, 0.0)) * 0.96 + 0.04
            r_ = np.r_[S_.f(np.full(len(us_), x), us_, np.ones(len(us_))), S_.f(np.full(len(us_) - 2, x), us_[::-1][1:-1], -np.ones(len(us_) - 2))]
            r_[:, 1] = Y_SPINDLE + (r_[:, 1] - Y_SPINDLE) * sc; rings.append(r_)
        add(merge([ring_loft(np.array(rings), True), fan_cap(rings[-1], (1, 0, 0))]).xf(M_ANH), "stab_tip", node="Stabilator_L", cls="paint", mirror=True)
    # spindle (joint node): a tube across the aft fuselage, hidden inside except the root fairings
    add(cyl((-0.34, Y_SPINDLE, float(Z(S_SPINDLE))), (0.34, Y_SPINDLE, float(Z(S_SPINDLE))), 0.05, Lq(q, 10, 6, 4, 3)), "spindle", node="Stabilator", cls="steel")

# ------------------------------------------------------------------ nozzles
N_PET = 12
TURB_D = 0.85        # turbine face / tailpipe start, metres ahead of the nozzle hinge ring (v9: was 1.05; 1.27 m ahead of the exit)
def petal_frame(k, layer):
    th = 2 * math.pi * (k + 0.5) / N_PET
    rh = ENG_R - 0.018 - (0.016 if layer else 0.0)
    return th, rh

def ext_nozzles(q, add):
    c = np.array((ENG_X, ENG_Y))
    zh, ze = float(Z(S_NOZ)), float(Z(S_EXIT))
    nseg = Lq(q, 36, 20, 10, 8)
    # liner inside the shroud, from the hinge ring forward to the turbine
    if q <= 2: add(lat([(ENG_R - 0.012, 0.0), (ENG_R - 0.03, 0.45), (0.40, TURB_D + 0.05)], nseg, "z", (c[0], c[1], zh)).flip(), "noz_liner", cls="hot", mirror=True, dens=0.4)
    # shroud trailing-edge lip
    lp = [(ENG_R + 0.002, -0.06), (ENG_R + 0.001, 0.0), (ENG_R - 0.012, 0.004), (ENG_R - 0.014, -0.06)] if q <= 2 else [(ENG_R + 0.002, -0.06), (ENG_R + 0.001, 0.0), (ENG_R - 0.014, 0.0)]
    lip = lat(lp, nseg, "-z", (c[0], c[1], zh))
    # the shroud skin is not round here (it blends into the fuselage between the engines and its facets are coarser than
    # the lip), so pull each outer lip vertex in to 2.5 mm under the skin: no lip teeth poke through the facets
    sk = [it.m for it in add.L if it.part in ("duct_aft", "fus_aft")]
    if sk:
        T = np.vstack([m.P[m.I] for m in sk]); sT = ZN - T[:, :, 2]
        rT = np.hypot(T[:, :, 0] - c[0], T[:, :, 1] - c[1])
        T = T[((sT > S_NOZ - 0.12) & (sT < S_NOZ + 0.02)).any(1) & (T[:, :, 0] > 0).any(1) & (rT > ENG_R - 0.03).all(1)]
        rv = np.hypot(lip.P[:, 0] - c[0], lip.P[:, 1] - c[1])
        if len(T):      # the whole lip section moves in by the outer vertex's deficit, so its thickness is kept
            O = np.c_[np.full(len(rv), c[0]), np.full(len(rv), c[1]), lip.P[:, 2]]
            Dv = np.c_[lip.P[:, 0] - c[0], lip.P[:, 1] - c[1], np.zeros(len(rv))] / rv[:, None]
            th_ = _ray_tris(O, Dv, T[:, 0], T[:, 1], T[:, 2])[0]
            ky = np.round(np.arctan2(Dv[:, 1], Dv[:, 0]), 5)
            d_ = np.where(np.isfinite(th_), np.maximum(0.0, ENG_R + 0.002 - (th_ - 0.0025)), 0.0)
            for k_ in np.unique(ky):
                g_ = ky == k_; d_[g_] = d_[g_].max()
            lip.P[:, :2] = O[:, :2] + Dv[:, :2] * (rv - d_)[:, None]
    add(lip, "noz_lip", cls="nozzle", mirror=True)
    # turbine face (hot, emissive) and the flame-holder ring in front of it
    tf = lat([(0.0, 0.0), (0.405, 0.0)], nseg, "-z", (c[0], c[1], zh + TURB_D))
    add(tf, "turbine", "glow", node="TurbineGlow_L", mirror=True)
    if q == 0:
        for r_ in (0.17, 0.30):
            add(lat([(r_ - 0.012, 0), (r_ + 0.012, 0), (r_ + 0.012, 0.02), (r_ - 0.012, 0.02)], nseg, "-z", (c[0], c[1], zh + TURB_D - 0.30)), "flameholder", cls="dark", mirror=True)
        add(lat([(0.0, 0.0), (0.11, 0.0), (0.06, 0.25), (0.0, 0.3)], Lq(q, 16, 10), "-z", (c[0], c[1], zh + TURB_D - 0.05)), "tailcone_inner", cls="dark", mirror=True)
    # petals: 12 per engine, alternating master flaps (outer) and seals (inner); each its own node
    L_ = S_EXIT - S_NOZ
    npu = Lq(q, 3, 2, 1, 1); npl = Lq(q, 3, 1, 1, 1)
    if q >= 3:   # LOD3: one closed cone for the petal ring (static part of the Nozzle node)
        cone = lat([(ENG_R - 0.02, 0.0), (EXIT_R[0], L_), (EXIT_R[0] - 0.03, L_)], 8, "-z", (c[0], c[1], zh))
        add(cone, "petal", node="Nozzle_L", cls="nozzle", mirror=True)
        return
    for k in range(N_PET):
        layer = k % 2; th, rh = petal_frame(k, layer)
        re = EXIT_R[0] - (0.016 if layer else 0.0)
        half_h = 0.5 * 0.24 / rh; half_e = 0.5 * 0.23 / max(re, 0.2) if not layer else 0.5 * 0.22 / re
        G = []
        for t in np.linspace(0, 1, npl + 1):
            r = rh + (re - rh) * t; z = zh - L_ * t; hw = half_h + (half_e - half_h) * t
            row = []
            for a in np.linspace(-hw, hw, npu + 1):
                row.append((c[0] + r * math.cos(th + a), c[1] + r * math.sin(th + a), z))
            G.append(row)
        G = np.array(G)
        ax = np.array((math.cos(th), math.sin(th), 0.0))
        out = patch(G, ref=ax)
        inn = patch(G - ax * 0.012, ref=-ax)
        edges = [patch(np.stack([G[:, 0], G[:, 0] - ax * 0.012], 1), cen=G.reshape(-1, 3).mean(0)),
                 patch(np.stack([G[:, -1], G[:, -1] - ax * 0.012], 1), cen=G.reshape(-1, 3).mean(0)),
                 patch(np.stack([G[-1], G[-1] - ax * 0.012], 1), ref=(0, 0, -1))]
        nm = f"Nozzle_L_P{k:02d}"
        add(merge([out, inn] + edges), "petal", node=nm, cls="nozzle", mirror=True)
    # actuator ring (static part of the Nozzle node) just inside the shroud lip
    rp = [(ENG_R - 0.014, 0.0), (ENG_R - 0.014, 0.05), (ENG_R - 0.035, 0.05), (ENG_R - 0.035, 0.0)] if q <= 1 else [(ENG_R - 0.014, 0.0), (ENG_R - 0.014, 0.05)]
    add(lat(rp, nseg, "-z", (c[0], c[1], zh + 0.05)).flip(),
        "noz_ring", node="Nozzle_L", cls="nozzle", mirror=True)

# ------------------------------------------------------------------ landing gear
# A10 main gear: no wing bulge. The oleo sits 5 cm outboard of the wheel mid-plane and ends just above the tyre in a yoke;
# a single side arm carries the stub axle (half fork), so stowed flat the wheel lies beside the leg's end instead of under
# it and the whole gear fits the 0.28-0.30 m deep wing root. The leg is raked 13 deg (trunnion ahead of the axle) and
# swings up, inboard and forward about one oblique axis; the wheel turns flat on the way and lies in the root, inboard of
# the Sta2/8 pylon. Built in the gear-down pose; MG_RET about MG_AXIS (through mg_pivot) stows it.
MG_OFF = 0.05                              # leg axis outboard of the wheel mid-plane
MG_RAKE = 13.0                             # deg, trunnion ahead of the axle
MG_L = 1.27                                # axle line to trunnion along the leg
MG_STOW = (35.57, 1.51, 1.0, -2.19, 0.67)  # stowed leg heading (deg inboard -> forward), droop, wheel-face up, axle tilts (deg)
_MG = {}
WELL_X0 = 1.365                            # wheel-well inboard edge (the trunk side skin runs at x 1.34..1.36 inside the root)
def _rx(deg):
    a = math.radians(deg); c, s_ = math.cos(a), math.sin(a)
    return np.array(((1.0, 0, 0), (0, c, -s_), (0, s_, c)))
def mg_down_M(): return _rx(MG_RAKE)
def mg_canon(Pc):
    """Canonical gear frame (axle centre origin; +x toward the leg, +y up the leg, +z forward) -> level, gear down."""
    return np.asarray(MAIN, float) + np.asarray(Pc, float) @ mg_down_M().T
def mg_pivot(): return mg_canon((MG_OFF, MG_L, 0.0))
def _mg_kin():
    if "k" in _MG: return _MG["k"]
    Md = mg_down_M(); d0 = Md @ (0, -1.0, 0); a0 = Md @ (-1.0, 0, 0)
    psi, dl, up, tx, tz = (math.radians(v) if i != 2 else v for i, v in enumerate(MG_STOW))
    d1 = np.array((-math.cos(psi), 0, math.sin(psi))) * math.cos(dl) + np.array((0, -math.sin(dl), 0)); a1 = np.array((tx, up, tz))
    def fr(d, a_):
        d = d / np.linalg.norm(d); a_ = a_ - d * (a_ @ d); a_ = a_ / np.linalg.norm(a_); return np.c_[d, a_, np.cross(d, a_)]
    R = fr(d1, a1) @ fr(d0, a0).T
    ang = math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    k = np.array((R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])); k /= np.linalg.norm(k)
    _MG["k"] = (R, -k, -ang)
    return _MG["k"]
MG_AXIS = tuple(_mg_kin()[1])              # retraction axis (level frame)
MG_RET = round(_mg_kin()[2], 2)            # deg about MG_AXIS: gear up
def mg_rot(P, deg):
    """Rotate points about the main-gear retraction axis (MG_AXIS through the pivot), level frame."""
    P = np.asarray(P, float); c = mg_pivot()
    R = _rot(MG_AXIS, math.radians(deg))[:3, :3]
    return (P - c) @ R.T + c
def mg_rotv(N, deg): return np.asarray(N, float) @ _rot(MG_AXIS, math.radians(deg))[:3, :3].T

def _mg_leg_canon(q):
    """Leg parts (MainGear node) in the canonical frame: list of (mesh, part, cls)."""
    o, L = MG_OFF, MG_L; seg = Lq(q, 16, 10, 6, 4); out = []
    out.append((cyl((o, L + 0.02, 0), (o, 0.68, 0), 0.072, seg), "mg_cyl", "white"))
    if q <= 1: out.append((cyl((o, 0.68, 0), (o, 0.665, 0), 0.080, seg), "mg_gland", "steel"))
    out.append((cyl((o, 0.70, 0), (o, 0.42, 0), 0.050, seg), "mg_piston", "chrome"))
    # yoke under the piston, side arm down the outboard face of the tyre to the stub axle (half fork)
    out.append((box3(o - 0.06, 0.140, 0.40, 0.46, -0.055, 0.055, Lq(q, 0.01, 0.008, 0, 0), Lq(q, 1, 1, 0, 0)), "mg_yoke", "white"))
    out.append((box3(0.105, 0.140, -0.075, 0.43, -0.058, 0.058, Lq(q, 0.01, 0.008, 0, 0), Lq(q, 1, 1, 0, 0)), "mg_arm", "white"))
    out.append((cyl((0.11, 0, 0), (0.02, 0, 0), 0.035, Lq(q, 12, 8, 5, 4)), "mg_axle", "steel"))
    if q <= 2:
        # torque links ahead of the strut (cylinder to yoke), drag brace forward and up into the wing
        k = np.array((o, 0.57, 0.17))
        for a_, b_ in (((o, 0.70, 0.06), k), (k, (o, 0.445, 0.06))):
            out.append((sweep(np.array([a_, b_]), [(1, 0, 0)] * 2, rrect(0.030, 0.022, 0.006, Lq(q, 1, 0, 0))), "mg_link", "white"))
        if q <= 1: out.append((cyl((o - 0.03, k[1], k[2]), (o + 0.03, k[1], k[2]), 0.016, Lq(q, 8, 6, 4)), "mg_pin", "steel"))
        out.append((cyl((o, 0.75, 0.03), (o - 0.02, L - 0.02, 0.30), 0.032, Lq(q, 10, 6, 4)), "mg_brace", "white"))
    if q <= 1:
        path = np.array([(o - 0.06, L - 0.12, -0.06), (o - 0.075, 0.90, -0.065), (o - 0.06, 0.55, -0.06), (0.122, 0.12, -0.066)])
        out.append((tube(chaikin(path, 2), 0.008, 6, "M"), "mg_hose", "black"))
    return out

def _mg_trun(q):
    c = mg_pivot(); k = np.asarray(MG_AXIS)
    return cyl(tuple(c - 0.10 * k), tuple(c + 0.10 * k), 0.045, Lq(q, 16, 10, 6, 4))

def _hull2(P):
    """2D convex hull (monotone chain), counter-clockwise."""
    P = np.unique(np.round(np.asarray(P, float), 6), axis=0); P = P[np.lexsort((P[:, 1], P[:, 0]))]
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
            h.append(tuple(p))
        return h
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])

def _clip_poly(Q, n, d):
    """Keep the part of convex polygon Q (k,2) with n.p <= d."""
    out = []; k = len(Q)
    for i in range(k):
        a, b = Q[i], Q[(i + 1) % k]; fa, fb = a @ n - d, b @ n - d
        if fa <= 0: out.append(a)
        if fa * fb < 0: out.append(a + (b - a) * fa / (fa - fb))
    return np.array(out)

def _simp_out(Q, nmax, keep):
    """Reduce convex CCW polygon Q to <= nmax vertices by dropping the edges that add the least area when their
    neighbours are extended to meet (the polygon only grows). keep(a, b) -> True protects edge a-b; no new corner
    may land where avoid(p) is True."""
    Q = [np.asarray(v, float) for v in Q]
    def X(i):
        k = len(Q); a0, a1, b0, b1 = Q[i - 1], Q[i], Q[(i + 1) % k], Q[(i + 2) % k]
        d1, d2 = a1 - a0, b1 - b0; den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12: return None
        t = ((b0 - a0)[0] * d2[1] - (b0 - a0)[1] * d2[0]) / den
        if t < 1.0: return None
        return a0 + d1 * t
    while len(Q) > nmax:
        best = None
        for i in range(len(Q)):
            a, b = Q[i], Q[(i + 1) % len(Q)]
            if keep(a, b) or keep(Q[i - 1], a) or keep(b, Q[(i + 2) % len(Q)]): continue
            x = X(i)
            if x is None or _MG_AVOID(x): continue
            ar = 0.5 * abs((b - a)[0] * (x - a)[1] - (b - a)[1] * (x - a)[0])
            if best is None or ar < best[0]: best = (ar, i, x)
        if best is None: break
        _, i, x = best; j = (i + 1) % len(Q)
        Q[i] = x; del Q[j]
    return np.array(Q)

_MG_AVOID = lambda p: p[0] > 2.0 and p[1] < 9.25      # Sta2 pylon zone: no grown corners there

def mg_wells(q=0):
    """Stowed main-gear footprint in plan (x, s), level frame: (wheel-well polygon, leg-bay polygon), both convex and
    counter-clockwise, sharing one straight edge; plus the stowed wheel centre. Inflated 12 mm round the parts."""
    key = ("wells", q <= 1)
    if key in _MG: return _MG[key]
    R = _mg_kin()[0]; P0 = mg_pivot()
    stow = lambda X: P0 + (np.asarray(X, float) - P0) @ R.T
    t_, hub = tyre(WHEEL_M[0], WHEEL_M[1], 1, tuple(MAIN))
    Tw = stow(np.vstack([t_.P, hub.P]))
    legd = np.vstack([mg_canon(m.P) for m, part, cls in _mg_leg_canon(1)])
    Lg = np.vstack([stow(legd), _mg_trun(1).P])
    # gear down: whatever of the leg is inside the wing (it passes the lower skin inside the leg bay)
    sL = ZN - legd[:, 2]; inw = legd[:, 1] > wing_pt(legd[:, 0], sL, -1)[:, 1] - 0.03
    Lg = np.vstack([Lg, legd[inw]])
    c = stow(np.asarray(MAIN, float)); cp = np.array((c[0], ZN - c[2]))
    pp = np.array((P0[0], ZN - P0[2])); dvec = (pp - cp) / np.linalg.norm(pp - cp)
    xy = lambda X: np.c_[X[:, 0], ZN - X[:, 2]]
    T2, L2 = xy(Tw), xy(Lg)
    t0 = float(((T2 - cp) @ dvec).max()) + 0.012
    ring = np.c_[np.cos(np.linspace(0, 2 * math.pi, 12, endpoint=False)), np.sin(np.linspace(0, 2 * math.pi, 12, endpoint=False))] * 0.012
    infl = lambda Q: (Q[:, None, :] + ring[None]).reshape(-1, 2)
    lt = (L2 - cp) @ dvec
    Wp = _clip_poly(_hull2(infl(np.vstack([T2, L2[lt < t0]]))), dvec, t0 + cp @ dvec)
    Wp = _clip_poly(Wp, np.array((-1.0, 0.0)), -WELL_X0)        # inboard edge clear of the trunk side skin
    Gp = _clip_poly(_hull2(infl(L2)), -dvec, -(t0 + cp @ dvec))
    tl = t0 + cp @ dvec
    on = lambda a, b: abs(a @ dvec - tl) < 1e-6 and abs(b @ dvec - tl) < 1e-6 or abs(a[0] - WELL_X0) < 1e-6 and abs(b[0] - WELL_X0) < 1e-6
    # wheel well, LOD0/1: rounded outline (tiny hull edges merged, 24 segments round the wheel); LOD2: few corners for budget.
    # leg bay: straight-sided, the same 8 corners at every LOD.
    # Simplification only grows the outline, so every LOD still clears the stowed gear; the inboard hinge edge is kept.
    dd = lambda Q: Q[np.linalg.norm(Q - np.roll(Q, 1, 0), axis=1) > 1e-5]
    Wp, Gp = dd(Wp), dd(Gp)
    Wp, Gp = (_simp_out(Wp, 32, on) if q <= 1 else _simp_out(Wp, 13, on)), _simp_out(Gp, 8, on)
    if q <= 1:     # merge the near-coincident corners the simplifier leaves (zero / few-mm edges)
        fix = np.array([abs(p @ dvec - tl) < 1e-6 or abs(p[0] - WELL_X0) < 1e-6 for p in Wp])     # corners on the kept edges
        k = [int(np.argmax(fix))]; n_ = len(Wp)
        for j in range(1, n_ + 1):
            i = (k[0] + j) % n_
            if np.linalg.norm(Wp[i] - Wp[k[-1]]) > 0.015:
                if i != k[0]: k.append(i)
            elif fix[i] and not fix[k[-1]]: k[-1] = i
        Wp, fix = Wp[k], fix[k]
        # then halve every curved edge with a point on the local arc (outward only, so the clearance can only grow)
        n_ = len(Wp); out = []
        tq = lambda i: (lambda e0, e1: math.atan2(e0[0] * e1[1] - e0[1] * e1[0], e0 @ e1))(Wp[i] - Wp[i - 1], Wp[(i + 1) % n_] - Wp[i])
        for i in range(n_):
            a_, b_ = Wp[i], Wp[(i + 1) % n_]; out.append(a_)
            if fix[i] and fix[(i + 1) % n_]: continue
            e = b_ - a_; L_ = np.linalg.norm(e); th = 0.5 * (abs(tq(i)) + abs(tq((i + 1) % n_)))
            if L_ < 0.03 or th < 1e-3: continue
            nrm = np.array((e[1], -e[0])) / L_                      # outward for a counter-clockwise loop
            out.append(0.5 * (a_ + b_) + nrm * 0.5 * L_ * math.tan(min(th, 0.6) / 4))
        Wp = np.array(out)
    _MG[key] = (Wp, Gp, cp, dvec, tl)
    return _MG[key]

def _poly_patch(Q, sg, inset=0.0, nr=4, dy=0.0, step=0.05):
    """Skin patch (sg -1 lower / +1 upper surface of the inner wing) over convex plan polygon Q (x, s), optionally inset:
    concentric rings to a centre fan. Returns (mesh, boundary loop 3D)."""
    Q = np.asarray(Q, float); c = Q.mean(0)
    if inset > 0:
        k = len(Q); Qn = []
        for i in range(k):   # offset each vertex inward along its angle bisector (convex polygon)
            a, b, cc = Q[i - 1], Q[i], Q[(i + 1) % k]
            e1 = (b - a) / np.linalg.norm(b - a); e2 = (cc - b) / np.linalg.norm(cc - b)
            n1 = np.array((-e1[1], e1[0])); n2 = np.array((-e2[1], e2[0]))
            if (c - b) @ n1 < 0: n1, n2 = -n1, -n2
            bis = n1 + n2; bis /= np.linalg.norm(bis); Qn.append(b + bis * inset / max(bis @ n1, 0.2))
        Q = np.array(Qn)
    # resample the boundary evenly
    seg_l = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1); per = seg_l.sum(); m_ = max(10, int(per / step))
    tt = np.linspace(0, per, m_, endpoint=False); cum = np.r_[0, np.cumsum(seg_l)]
    B = []
    for t in tt:
        i = min(int(np.searchsorted(cum, t, side="right") - 1), len(Q) - 1); f = (t - cum[i]) / max(seg_l[i], 1e-9)
        B.append(Q[i] + (Q[(i + 1) % len(Q)] - Q[i]) * f)
    B = np.array(B)
    rings = [c + (B - c) * r for r in np.linspace(1.0 / nr, 1.0, nr)]
    to3 = lambda X: np.c_[X[:, 0], wing_pt(X[:, 0], X[:, 1], sg)[:, 1] + dy, Z(X[:, 1])]
    R3 = np.array([to3(r) for r in rings]); R3 = np.concatenate([R3, R3[:, :1]], 1)
    ref = (0, sg, 0)
    m = merge(([patch(R3, ref=ref)] if len(R3) > 1 else []) + [fan_cap(R3[0, :-1], ref)])
    return m, R3[-1, :-1]

def _mesh_minus_polys(m, polys):
    """Cut convex plan polygons (x, s) out of a skin mesh: triangles are clipped exactly (unwelded pieces)."""
    P, N, I = m.P, m.N, m.I
    P2 = np.c_[P[:, 0], ZN - P[:, 2]]
    keepI, newP, newN = [], [], []
    for tri in I:
        V = [(P2[v], P[v], N[v]) for v in tri]
        hit = False
        for Q in polys:
            lo, hi = Q.min(0), Q.max(0); X = np.array([v[0] for v in V])
            if (X.max(0) < lo).any() or (X.min(0) > hi).any(): continue
            hit = True
        if not hit: keepI.append(tri); continue
        pieces = [V]
        for Q in polys:
            nxt = []
            for pc in pieces:
                rest = pc
                cen = Q.mean(0)
                for i in range(len(Q)):
                    a, b = Q[i], Q[(i + 1) % len(Q)]; nrm = np.array((b[1] - a[1], -(b[0] - a[0])))
                    if (cen - a) @ nrm > 0: nrm = -nrm          # outward normal
                    dd = a @ nrm
                    out_, in_ = [], []
                    k = len(rest)
                    for j in range(k):
                        A_, B_ = rest[j], rest[(j + 1) % k]; fa, fb = A_[0] @ nrm - dd, B_[0] @ nrm - dd
                        if fa >= -1e-9: out_.append(A_)   # on-line vertices belong to both sides
                        if fa <= 1e-9: in_.append(A_)
                        if (fa > 1e-9 and fb < -1e-9) or (fa < -1e-9 and fb > 1e-9):
                            t = fa / (fa - fb); X_ = tuple(A_[q_] + (B_[q_] - A_[q_]) * t for q_ in range(3))
                            out_.append(X_); in_.append(X_)
                    if len(out_) >= 3: nxt.append(out_)
                    rest = in_
                    if len(rest) < 3: break
            pieces = nxt
        for pc in pieces:
            base = len(P) + len(newP)
            for v in pc: newP.append(v[1]); newN.append(v[2] / np.linalg.norm(v[2]))
            for j in range(1, len(pc) - 1): keepI.append((base, base + j, base + j + 1))
    out = Mesh(np.vstack([P] + ([np.array(newP)] if newP else [])), np.vstack([N] + ([np.array(newN)] if newN else [])),
               np.zeros((len(P) + len(newP), 2)), np.array(keepI, int), m.mat)
    # keep the original winding: clipped polygons keep the vertex order of their triangle
    return out

NG_TR = np.array((0.0, 1.60, 6.26))        # nose trunnion
NG_COLLAR_Y = 1.12

def tyre(r, hw, q, c, axis="x"):
    """Tyre (rounded section) + hub, axle along X through c. Returns (tyre, hub)."""
    seg = Lq(q, 32, 20, 10, 8); n = Lq(q, 4, 3, 2, 1)
    rr = r * 0.62
    prof = [(rr, -hw * 0.92)]
    for a in np.linspace(-math.pi / 2, math.pi / 2, 2 * n + 1):
        prof.append((r - hw * 0.55 + hw * 0.55 * math.cos(a), hw * 0.92 * math.sin(a)))
    prof.append((rr, hw * 0.92))
    if q >= 3:   # LOD3: one closed lathe (tyre + hub face), no separate hub
        t = lat([(0.0, -hw * 0.85), (r * 0.93, -hw * 0.92), (r, 0.0), (r * 0.93, hw * 0.92), (0.0, hw * 0.85)], 7, "x", c)
        return t, None
    t = lat(prof, seg, "x" if axis == "x" else axis, c)
    hp = [(0.0, -hw * 0.80), (rr * 0.97, -hw * 0.80), (rr * 0.97, hw * 0.85), (rr * 0.45, hw * 0.95), (0.06 * r, hw * 1.05), (0, hw * 1.05)]
    if q >= 2: hp = [(0.0, -hw * 0.80), (rr * 0.97, -hw * 0.80), (rr * 0.97, hw * 0.85), (0, hw * 1.0)]
    hub = lat(hp, Lq(q, 20, 12, 8, 6), "x", c)
    return t, hub

def ext_main_gear(q, add):
    nd = "MainGear_L"
    for m, part, cls in _mg_leg_canon(q):
        m = m.copy(); m.P = mg_canon(m.P); m.N = m.N @ mg_down_M().T
        add(m, part, node=nd, cls=cls, mirror=True)
    if q <= 2: add(_mg_trun(q), "mg_trun", node=nd, cls="white", mirror=True)
    if q <= 2:
        Wp, Gp = mg_wells(q)[:2]
        # leg door: the patch of lower skin over the leg bay, carried on the leg -- flush with the skin when stowed
        dm = _door_plate(Gp, q)
        dm.P = mg_rot(dm.P, -MG_RET); dm.N = mg_rotv(dm.N, -MG_RET)
        add(dm, "mg_door", node="MainLegDoor_L", cls="door", mirror=True)
        # wheel-well door: the patch of lower skin over the stowed wheel, hinged on its inboard edge, open with the gear down
        wm = _door_plate(Wp, q)
        hp, ha = wd_hinge()
        wm = wm.xf(_rot(ha, math.radians(-WD_RET), hp))
        add(wm, "mg_wdoor", node="MainWellDoor_L", cls="door", mirror=True)
    t, hub = tyre(WHEEL_M[0], WHEEL_M[1], q, tuple(MAIN))
    add(t, "mg_tyre", node="MainWheel_L", cls="tyre", mirror=True)
    add(hub, "mg_hub", node="MainWheel_L", cls="white", mirror=True)

WD_RET = -82.0          # wheel-well door: closed at gear up (deg about its hinge axis); open (hanging, 8 deg off vertical) at 0
def wd_hinge():
    """Wheel-well door hinge: a chordwise line along the door's inboard edge on the lower skin (point, axis)."""
    Wp = mg_wells(2)[0]; xh = float(Wp[:, 0].min()) + 0.004
    ss = Wp[np.abs(Wp[:, 0] - Wp[:, 0].min()) < 0.25][:, 1]; s0, s1 = float(ss.min()), float(ss.max())
    a = wing_pt(xh, s1, -1)[0]; b = wing_pt(xh, s0, -1)[0]            # aft -> forward
    ax_ = (b - a) / np.linalg.norm(b - a)
    return 0.5 * (a + b), tuple(-ax_)

def _door_plate(Q, q):
    """Flush door over plan polygon Q (lower skin), inset 4 mm, 8 mm thick with edge faces."""
    nr = Lq(q, 4, 2, 1)
    st_ = Lq(q, 0.05, 0.08, 0.16)
    m0, B0 = _poly_patch(Q, -1, inset=0.004, nr=nr, step=st_)
    m1, B1 = _poly_patch(Q, -1, inset=0.004, nr=nr, dy=0.008, step=st_)
    m1 = m1.flip()
    E = np.concatenate([np.stack([B0, B1], 1), np.stack([B0[:1], B1[:1]], 1)], 0)
    edge = patch(E, cen=np.r_[Q.mean(0)[0], B0[:, 1].mean() + 0.004, float(Z(Q.mean(0)[1]))])
    mm = [m0, edge] + ([m1] if q <= 1 else [])
    return merge(mm)

def ext_nose_gear(q, add):
    x, ytr, ztr = NG_TR; seg = Lq(q, 16, 10, 6, 4); ax = NOSE
    zc = ax[2] + 0.0
    add(cyl((0, ytr, ztr), (0, NG_COLLAR_Y, ztr), 0.068, seg), "ng_cyl", node="NoseGear", cls="white")
    add(cyl((-0.17, ytr - 0.03, ztr), (0.17, ytr - 0.03, ztr), 0.045, seg), "ng_trun", node="NoseGear", cls="white")
    if q <= 2:
        add(cyl((0, 1.0, ztr - 0.02), (0, 1.55, ztr - 0.62), 0.03, Lq(q, 10, 6, 4)), "ng_brace", node="NoseGear", cls="white")
    # steering collar and everything below it steers (node NoseSteer)
    st = "NoseSteer"
    add(cyl((0, NG_COLLAR_Y, ztr), (0, NG_COLLAR_Y - 0.07, ztr), 0.085, seg), "ng_collar", node=st, cls="white")
    add(cyl((0, NG_COLLAR_Y - 0.07, ztr), (0, 0.68, ztr), 0.066, seg), "ng_cyl2", node=st, cls="white")
    # catapult extension (node NoseStrut, slides along the strut): exposed chrome inner cylinder, then the normal oleo
    E = NOSE_EXT; sn = "NoseStrut"
    add(cyl((0, 0.71, ztr), (0, 0.70 - E, ztr), 0.056, seg), "ng_ext", node=sn, cls="chrome")
    if q <= 1: add(cyl((0, 0.70 - E + 0.03, ztr), (0, 0.70 - E - 0.02, ztr), 0.064, seg), "ng_gland", node=sn, cls="white")
    add(cyl((0, 0.72 - E, ztr), (0, 0.32 - E, ztr + 0.0), 0.048, seg), "ng_piston", node=sn, cls="chrome")
    add(box3(-0.075, 0.075, ax[1] - 0.05, 0.36 - E, ztr - 0.06, ztr + 0.06, 0.012, Lq(q, 1, 1, 0, 0)), "ng_fork", node=sn, cls="white")
    add(cyl((-0.20, ax[1], ax[2]), (0.20, ax[1], ax[2]), 0.028, Lq(q, 12, 8, 5, 4)), "ng_axle", node=sn, cls="steel")
    if q <= 2:
        k = np.array((0, 0.55 - E, ztr + 0.17))
        for a_, b_ in (((0, 0.68 - E, ztr + 0.05), k), (k, (0, 0.36 - E, ztr + 0.05))):
            add(sweep(np.array([a_, b_]), [(1, 0, 0)] * 2, rrect(0.026, 0.02, 0.005, Lq(q, 1, 0, 0))), "ng_link", node=sn, cls="white")
        # taxi light on the front of the oleo (lens separate) and the catapult tow fitting
        add(cyl((0, 0.98, ztr + 0.05), (0, 0.98, ztr + 0.14), 0.055, Lq(q, 14, 8, 6)), "ng_lamp", node=st, cls="white")
        add(lat([(0, 0), (0.048, 0), (0.042, 0.012), (0, 0.016)], Lq(q, 14, 8, 6), "z", (0, 0.98, ztr + 0.14)), "lens_taxi", "lens", node=st)
        add(box3(-0.03, 0.03, 0.40 - E, 0.46 - E, ztr + 0.06, ztr + 0.15, Lq(q, 0.008, 0.008, 0), 1), "ng_tow", node=sn, cls="steel")
        # leg door on the front of the strut
        G = np.array([[(xx, y, ztr + 0.10 + 0.03 * (1 - (xx / 0.17) ** 2)) for xx in np.linspace(-0.16, 0.16, Lq(q, 5, 3, 2))] for y in np.linspace(0.78, 1.32, 3)])
        Gi = G - (0, 0, 0.01)
        dm = [patch(G, ref=(0, 0, 1)), patch(Gi, ref=(0, 0, -1))]
        for E, Ei in ((G[0], Gi[0]), (G[-1], Gi[-1]), (G[:, 0], Gi[:, 0]), (G[:, -1], Gi[:, -1])):
            dm.append(patch(np.stack([E, Ei], 1), cen=G.reshape(-1, 3).mean(0) - (0, 0, 0.005)))
        add(merge(dm), "ng_door", node="NoseLegDoor", cls="door")
    for sx in (1, -1):
        t, hub = tyre(WHEEL_N[0], WHEEL_N[1], q, (sx * 0.135, ax[1], ax[2]))
        if sx < 0 and hub is not None: hub = hub.xf(_rot((0, 1, 0), math.pi, (sx * 0.135, ax[1], ax[2])))
        add(t, "ng_tyre", node="NoseWheels", cls="tyre")
        add(hub, "ng_hub", node="NoseWheels", cls="white")
    # well doors: two long side doors hinged at the well edges, open (hanging)
    if q <= 2:
        s0, s1, hw = NOSE_WELL
        for sx, nm in ((1, "NoseDoor_L"),):
            yb0 = float(stv(TB_YB, s0 + 0.05)); yb1 = float(stv(TB_YB, s1 - 0.05))
            G = np.array([[(sx * hw + sx * 0.012, yb - h, float(Z(s))) for s, yb in ((s0 + 0.05, yb0), (s1 - 0.05, yb1))] for h in np.linspace(0.0, 0.34, 3)])
            Gi = G - (sx * 0.012, 0, 0)
            dm = [patch(G, ref=(sx, 0, 0)), patch(Gi, ref=(-sx, 0, 0))]
            for E, Ei in ((G[0], Gi[0]), (G[-1], Gi[-1]), (G[:, 0], Gi[:, 0]), (G[:, -1], Gi[:, -1])):
                dm.append(patch(np.stack([E, Ei], 1), cen=G.reshape(-1, 3).mean(0) - (sx * 0.006, 0, 0)))
            add(merge(dm), "ng_welldoor", node=nm, cls="door", mirror=True)

# ------------------------------------------------------------------ canopy frames, cockpit shell
def glass_edge(s):
    """(x, y) of the port canopy-glass edge (the sill line the canopy sits on) at station s."""
    p = core_params(s); up = _upper_curve(p); f = (up[:, 1] - p["ys"]) / max(p["hu"], 1e-6)
    i = np.nonzero(f >= p.get("gf", GLASS_F))[0][-1]
    return float(up[i, 0]), float(up[i, 1])

def _arch2(s, n, glass=True):
    p = core_params(s)
    up = _upper_curve(p)
    if glass:
        f = (up[:, 1] - p["ys"]) / max(p["hu"], 1e-6); up = up[f >= p.get("gf", GLASS_F) - 0.01]
    return _resample(up, n, True)

def arch_at(s, n=41, lift=0.0, glass=True):
    """Canopy arch on the leaning cut at nominal station s (see leaned()), with outward offsets."""
    P = leaned(s, lambda v: _arch2(v, n, glass))
    e = np.roll(P, -1, 0) - np.roll(P, 1, 0); e[0] = P[1] - P[0]; e[-1] = P[-1] - P[-2]
    nn = np.cross(e, np.array([0.0, 0.0, 1.0])); nn[:, 2] = 0; nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    if np.mean(nn[:, 1]) < 0: nn = -nn
    return P + nn * lift, nn

def ext_canopy(q, add):
    if q >= 3: return
    n = Lq(q, 41, 23, 11)
    def frame(s, w, h, part, node=None, cls="frame"):
        P, O = arch_at(s, n)
        sec = [(a + h / 2 - 0.002, b) for a, b in rrect(h, w, 0.004, Lq(q, 1, 1, 0))]
        add(sweep(P, O, sec), part, node=node, cls=cls, mirror="half", dens=0.4)
    frame(S_WS0 + 0.01, 0.028, 0.010, "cf_base")
    frame(S_WS1, 0.036, 0.013, "cf_bow")
    frame(S_WS1 + 0.03, 0.028, 0.011, "cf_front", "Canopy_Front")
    frame(S_CF1 - 0.025, 0.032, 0.011, "cf_front", "Canopy_Front")
    frame(S_CR0 + 0.025, 0.032, 0.011, "cf_rear", "Canopy_Rear")
    frame(S_CR1 - 0.025, 0.032, 0.011, "cf_rear", "Canopy_Rear")
    # windscreen posts between the flat centre panel and the side quarter panels
    for sx in (1,):
        pts = []
        for s in np.linspace(S_WS0 + 0.02, S_WS1 - 0.02, Lq(q, 6, 3, 2)):
            P, O = arch_at(s, 201)
            i = np.argmin(np.abs(P[:, 0] - sx * 0.27 * (P[:, 0].max() / 0.58)))
            pts.append(P[i] + np.r_[O[i, :2], 0] * 0.004)
        pts = np.array(pts); o = np.tile((sx * 0.4, 1, 0), (len(pts), 1))
        add(sweep(pts, o, rrect(0.011, 0.026, 0.003, Lq(q, 1, 0, 0))), "cf_post", cls="frame", mirror=True, dens=0.4)
    # canopy sill rails (each canopy carries its own; fixed rail along the windscreen)
    for (a, b, node) in ((S_WS1 + 0.02, S_CF1 - 0.02, "Canopy_Front"), (S_CR0 + 0.02, S_CR1 - 0.02, "Canopy_Rear")):
        for sx in (1,):
            pts = []
            for s in np.linspace(a, b, Lq(q, 10, 5, 3)):
                gx, gy = glass_edge(s); pts.append((sx * (gx + 0.006), gy + 0.004, float(Z(s))))
            add(sweep(np.array(pts), [(sx, 0.35, 0)] * len(pts), rrect(0.013, 0.019, 0.004, Lq(q, 1, 0, 0))), "cf_sill", node=node, cls="frame", mirror=True, dens=0.5)
    # rear-canopy centre reinforcing bow (the F-4B rear canopy has one) and the fixed blast shield between the canopies
    frame(0.5 * (S_CR0 + S_CR1) + 0.1, 0.018, 0.007, "cf_rear", "Canopy_Rear")

SEAT_F, SEAT_R = 3.58, 5.05            # seat reference stations (front, rear)
SEAT_RISE = 0.12                       # the rear seat sits higher than the front one
def ext_cockpit(q, add):
    """Low-poly open-cockpit shell: dark grey tub, two ejection-seat silhouettes with headbox and face-curtain handle,
    coaming and glareshield, plain dark panel faces. No gauges."""
    if q >= 3: return
    # tub: inside the sill line, from the windscreen to the rear bulkhead
    nT = Lq(q, 14, 7, 4)
    ss = np.linspace(S_WS0 + 0.35, S_CR1 - 0.02, nT)
    rings = []
    for s in ss:
        p = core_params(s); w = p["w"] - 0.035; yt = p["ys"] + 0.005; yf = 1.86
        rings.append([(w, yt, float(Z(s))), (w, yf + 0.08, float(Z(s))), (w - 0.08, yf, float(Z(s))), (-w + 0.08, yf, float(Z(s))),
                      (-w, yf + 0.08, float(Z(s))), (-w, yt, float(Z(s)))])
    R = np.array(rings)
    tubm = grid_mesh(R)
    if np.einsum("ij,ij->", tubm.N, tubm.P - np.c_[np.zeros(len(tubm.P)), np.full(len(tubm.P), 2.3), tubm.P[:, 2]]) > 0: tubm = tubm.flip()
    end_f = poly_cap(R[0], (0, 0, -1)); end_r = poly_cap(R[-1], (0, 0, 1))
    add(merge([tubm, end_f, end_r]), "ck_tub", cls="dark", dens=0.4)
    # aft cockpit dividers / instrument panels: plain dark faces under hooded glareshields
    for s_p, ytop, w in ((SEAT_F - 0.74, 2.66, 0.44), (SEAT_R - 0.68, 2.70 + SEAT_RISE * 0.7, 0.40)):
        p = core_params(s_p)
        yb = 2.20
        add(box3(-w, w, yb, ytop, float(Z(s_p)) - 0.03, float(Z(s_p)) + 0.03), "ck_panel", cls="black", dens=0.3)
        # coaming / glareshield: a hood over the panel top
        add(box3(-w - 0.02, w + 0.02, ytop - 0.01, ytop + 0.035, float(Z(s_p)) - 0.08, float(Z(s_p)) + 0.18, 0.012, Lq(q, 1, 1, 0)), "ck_coaming", cls="black", dens=0.3)
        add(box3(-0.12, 0.12, 2.0, yb + 0.02, float(Z(s_p)) - 0.25, float(Z(s_p)) - 0.03, Lq(q, 0.01, 0.01, 0), 1), "ck_pedestal", cls="dark", dens=0.3)
    # ejection seats: bucket, back, headbox, face-curtain handle loop, side rails
    for s0, dy in ((SEAT_F, 0.0), (SEAT_R, SEAT_RISE)):
        z0 = float(Z(s0)); yseat = 2.02 + dy
        add(box3(-0.24, 0.24, 1.88 + dy, yseat + 0.08, z0 - 0.02, z0 + 0.42, 0.03, Lq(q, 1, 1, 0)), "seat_bucket", cls="seat", dens=0.3)
        add(box3(-0.23, 0.23, yseat, yseat + 0.72, z0 - 0.12, z0 + 0.02, 0.03, Lq(q, 1, 1, 0)).xf(_rot((1, 0, 0), D(-12), (0, yseat, z0))), "seat_back", cls="seat", dens=0.3)
        add(box3(-0.17, 0.17, yseat + 0.70, yseat + 0.98, z0 - 0.26, z0 - 0.02, 0.03, Lq(q, 1, 1, 0)).xf(_rot((1, 0, 0), D(-12), (0, yseat, z0))), "seat_head", cls="seat", dens=0.3)
        for sx in ((1, -1) if q <= 1 else ()):
            add(box3(sx * 0.25 - 0.025, sx * 0.25 + 0.025, 1.88 + dy, yseat + 0.92, z0 - 0.16, z0 - 0.08).xf(_rot((1, 0, 0), D(-12), (0, yseat, z0))), "seat_rail", cls="dark", dens=0.2)
        # face-curtain handle: a yellow-black loop on top of the headbox
        hp = np.array([(-0.08, yseat + 0.98, z0 - 0.05), (-0.07, yseat + 1.04, z0 - 0.03), (0.07, yseat + 1.04, z0 - 0.03), (0.08, yseat + 0.98, z0 - 0.05)])
        hp = (np.c_[hp, np.ones(4)] @ _rot((1, 0, 0), D(-12), (0, yseat, z0)).T)[:, :3]
        add(tube(chaikin(hp, 2) if q <= 1 else hp, 0.011, Lq(q, 6, 4, 3), "M"), "seat_handle", cls="handle", dens=0.3)
        if q <= 1:   # lower ejection handle between the knees
            add(tube(np.array([(-0.05, yseat + 0.09, z0 + 0.43), (0.0, yseat + 0.12, z0 + 0.46), (0.05, yseat + 0.09, z0 + 0.43)]), 0.009, 6, "M"), "seat_handle", cls="handle", dens=0.3)

# ------------------------------------------------------------------ small details
FORM_S = 7.0                                # fuselage (trunk-side) position light station
PROBE_S = (2.55, 3.70)                      # refuelling-probe bay on the starboard forward fuselage (s range)
RAT_S = (2.50, 2.95)                        # ram-air-turbine door (starboard, low on the nose)
def ext_details(q, add):
    # IR seeker chin pod under the radome (F-4B tell): a modest black teardrop -- round nose 0.5 m behind the radome tip,
    # tapering aft along the radome's lower line and fading into it before the joint
    if True:
        nr = Lq(q, 16, 10, 6, 4); nc = Lq(q, 14, 10, 8, 6)
        sa, sm, sb_ = 0.50, 0.74, 1.55; RW, RH = 0.085, 0.072
        def ybot(s): return float(radome_yc(s) - ogive_r(s))
        rings = []; ss_ = np.r_[sa + (sm - sa) * (1 - np.cos(np.linspace(0, math.pi / 2, max(nr // 3, 2) + 1)))[1:], np.linspace(sm, sb_, nr - nr // 3)[1:]]
        for s in ss_:
            if s < sm: k = math.sqrt(max(1 - ((sm - s) / (sm - sa)) ** 2, 0.0))
            else: k = max(1 - ((s - sm) / (sb_ - sm)) ** 1.4, 0.06)
            yc = ybot(s) - 0.012
            a_ = np.linspace(0, 2 * math.pi, nc, endpoint=False)
            rings.append(np.c_[RW * k * np.cos(a_), yc + 0.35 * RH * (1 - k) + RH * k * np.sin(a_) * np.where(np.sin(a_) > 0, 1.6, 1.0), np.full(nc, float(Z(s)))])
        R = np.array(rings)
        pod = ring_loft(R, True)
        ya = ybot(sa) - 0.012
        front = fan_cap(R[0], (0, 0, 1)); front.P[0] = (0.0, ya, float(Z(sa))); front.N[:] = (0, 0, 1)
        add(merge([pod, front, fan_cap(R[-1], (0, 0, -1))]), "irst", node="Radome", cls="radome", mirror="half")
        if q <= 1: add(sphere_m(0.028, 10, 5, (0.0, ya - 0.005, float(Z(sa + 0.05)))), "irst_win", node="Radome", cls="black")
    # refuelling probe (starboard, retracted flush): the bay door is the probe fairing; node RefuelProbe swings it out
    p0 = core_params(PROBE_S[0]); p1 = core_params(PROBE_S[1])
    if True:
        yp = 2.30
        pts = []
        for s in np.linspace(PROBE_S[0], PROBE_S[1], Lq(q, 8, 4, 2, 2)):
            w = core_params(s)["w"]; pts.append((-(w + 0.004), yp, float(Z(s))))
        pts = np.array(pts)
        G = np.stack([pts - (0, 0.05, 0), pts + (0, 0.05, 0)], 1)
        add(patch(G, ref=(-1, 0, 0)), "probe_door", node="RefuelProbe", cls="paint")
        tip = np.array(pts[0]) + (0.03, 0, 0)
        if q <= 2: add(cyl(tuple(pts[-1] + (0.035, 0, 0)), tuple(tip + (0.0, 0, 0.06)), 0.032, Lq(q, 10, 6, 4), r1=0.026), "probe", node="RefuelProbe", cls="steel")
        if q <= 2: add(lat([(0.0, 0.0), (0.03, 0.0), (0.04, 0.05), (0.02, 0.08), (0.0, 0.08)], Lq(q, 10, 6, 4), "z", tuple(tip + (0.0, 0, 0.06))), "probe_nozzle", node="RefuelProbe", cls="chrome")
    # ram-air-turbine door (starboard, below the front cockpit) and the AoA probe (port)
    if q <= 2:
        s0, s1, y0, y1 = RAT_S[0], RAT_S[1], 1.62, 1.86
        pts = np.array([[(-(core_params(s)["w"] + 0.0006), y, float(Z(s))) for s in np.linspace(s0, s1, 3)] for y in (y0, y1)])
        add(patch(pts, ref=(-1, 0, 0)), "rat_door", node="RATDoor", cls="paint")
        w = core_params(2.75)["w"]
        add(cyl((w - 0.01, 2.02, float(Z(2.75))), (w + 0.10, 2.02, float(Z(2.75)) + 0.03), 0.010, Lq(q, 8, 5, 4), r1=0.004), "aoa", cls="steel")
    # anti-collision beacons (red, top behind the rear canopy and under the belly) and the UHF blade
    if q <= 2:
        st = 7.35; p = core_params(st); yt = p["ys"] + p["hu"]
        add(lat([(0, 0), (0.07, 0), (0.07, 0.02)], Lq(q, 14, 8, 6), "y", (0, yt - 0.01, float(Z(st)))), "beacon_base", cls="paint")
        add(lat([(0.06, 0), (0.06, 0.05), (0.03, 0.085), (0, 0.09)], Lq(q, 14, 8, 6), "y", (0, yt + 0.01, float(Z(st)))), "lens_beacon", "lens")
        add(lat([(0, 0), (0.07, 0), (0.07, 0.02)], Lq(q, 14, 8, 6), "-y", (0, BELLY[3] + 0.005, float(Z(BEACON_S)))), "beacon_base", cls="paint")
        add(lat([(0.06, 0), (0.06, 0.04), (0.03, 0.07), (0, 0.075)], Lq(q, 14, 8, 6), "-y", (0, BELLY[3] - 0.012, float(Z(BEACON_S)))), "lens_beacon", "lens")
        st = 9.0; p = core_params(st); yt = p["ys"] + p["hu"]
        blade = [(float(Z(st)) + 0.16, 0.0), (float(Z(st)) - 0.02, 0.26), (float(Z(st)) - 0.12, 0.26), (float(Z(st)) - 0.16, 0.0)]
        from ext.aircraft import ex_x
        add(ex_x([(z, yt - 0.02 + h) for z, h in blade], -0.009, 0.009, Lq(q, 0.003, 0), Lq(q, 1, 0)), "uhf_blade", cls="paint")
    # tailhook: stowed in its keel recess under the aft fuselage, pivot at the forward end
    if True:
        zh0, zh1 = float(Z(HOOK_S[0])), float(Z(HOOK_S[1])); yk = hook_y()
        path = np.array([(0, yk, zh0), (0, float(stv(TB_YB, HOOK_S[1])) - 0.07, zh1)])
        add(cyl(tuple(path[0]), tuple(path[1]), 0.04, Lq(q, 10, 6, 4)), "hook_shank", node="Tailhook", cls="steel")
        add(box3(-0.045, 0.045, yk + 0.06, yk + 0.17, zh1 - 0.03, zh1 + 0.12, Lq(q, 0.015, 0.015, 0), 1), "hook_point", node="Tailhook", cls="black")
    # formation / position lights on the fuselage sides (incandescent; lenses)
    if q <= 1:
        for s_ in (FORM_S,):
            p = core_params(s_)
            add(lat([(0, 0), (0.03, 0), (0.025, 0.012), (0, 0.015)], 8, "x", (duct_params(s_)[1] - 0.002, 2.20, float(Z(s_)))), "lens_form", "lens", mirror=True)

# ------------------------------------------------------------------ hidden-face culling
# Faces buried inside another solid (core sides inside the intake trunks, trunk inner walls inside the core, wing / stab /
# fin roots inside the fuselage) are dropped: they cost triangles and atlas texels and are never seen.
def _rr_in(x, y, xi, xo, y0, y1, rto, rbo, rti, rbi, m):
    x0_, x1_, ya, yb_ = xi + m, xo - m, y0 + m, y1 - m
    ok = (x > x0_) & (x < x1_) & (y > ya) & (y < yb_)
    for cx, cy, r, sx, sy in ((xo - rto, y1 - rto, rto, 1, 1), (xo - rbo, y0 + rbo, rbo, 1, -1),
                              (xi + rti, y1 - rti, rti, -1, 1), (xi + rbi, y0 + rbi, rbi, -1, -1)):
        inq = ((x - cx) * sx > 0) & ((y - cy) * sy > 0)
        ok &= ~inq | (np.hypot(x - cx, y - cy) < r - m)
    return ok

def duct_inside(P, m=0.004):
    """Port intake trunk / engine shroud solid (aft of the open intake), points (n, 3)."""
    x, y, s = P[:, 0], P[:, 1], ZN - P[:, 2]
    g = lambda t: stv(t, s, 1)
    xi, xo, y0, y1 = g(DT_XI), g(DT_XO), g(DT_Y0), g(DT_Y1)
    hw, hh = (xo - xi) / 2, (y1 - y0) / 2; lim = np.minimum(hw, hh)
    r = [np.minimum(g(t), lim) for t in (DT_RTO, DT_RBO, DT_RTI, DT_RI)]
    return _rr_in(x, y, xi, xo, y0, y1, *r, m) & (s > S_LIP + 2.0) & (s < S_NOZ - 1.1)

def core_inside(P, m=0.004):
    x, y, s = np.abs(P[:, 0]), P[:, 1], ZN - P[:, 2]
    yb, ys, w, hu, rb, eu, bl = (stv(t, s) for t in (TB_YB, TB_YS, TB_W, TB_HU, TB_RB, TB_EU, TB_BL))
    w, rb = core_wrb(s, w, rb)
    rb = np.minimum(rb, np.minimum(w - 1e-4, ys - yb - 1e-4))
    low = (y < ys) & _rr_in(x, y, -w, w, yb, ys + 1.0, 0 * w, rb, 0 * w, rb, m)
    up = (y >= ys) & (x < w - m) & (y - ys < np.maximum(hu - m, 1e-3) * arch_g(x / np.maximum(w - m, 1e-3), eu, bl))
    return (low | up) & (s > S_RADOME + 0.1) & (s < S_TAIL - 0.3)

HIDE_VS = {"fus_cockpit": "duct", "fus_mid": "duct", "fus_aft": "duct", "duct_fwd": "core", "duct_mid": "core", "duct_aft": "core",
           "wing_in": "both", "wing_le": "both", "wing_te": "both", "stab": "core", "fin": "core", "fin_te0": "core"}
def cull_hidden(it):
    vs = HIDE_VS.get(it.part)
    if vs is None: return
    m = it.m; P = m.P
    ins = np.zeros(len(P), bool)
    # the blended upper body runs 6 mm proud of the trunks: its skin is only culled where it is clearly (2 cm) inside a trunk
    if vs in ("duct", "both"): ins |= duct_inside(P, 0.02 if it.part.startswith("fus_") else 0.004)
    if vs in ("core", "both"): ins |= core_inside(P)
    keep = ~ins[m.I].all(1)
    if keep.all(): return
    II = m.I[keep]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
    it.m = Mesh(P[u], m.N[u], m.UV[u], inv.reshape(-1, 3), m.mat)

# =================================================================== assembly
BUILD = (ext_body, ext_radome, ext_ducts, ext_splitter, ext_belly, ext_wings, ext_tail, ext_nozzles, ext_main_gear, ext_nose_gear,
         ext_canopy, ext_cockpit, ext_details)
_CACHE = {}

def build_parts(q):
    L = []
    def add(m, part, mat="ext", node=None, cls="paint", mirror=False, dens=1.0):
        if m is None or not len(m.I): return m
        if mirror == "half":    # symmetric centre part: keep the port half (clean x = 0 vertex seam), mirror the rest
            cx = m.P[m.I].mean(1)[:, 0]; II = m.I[cx >= -1e-6]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
            m = Mesh(m.P[u], m.N[u], m.UV[u], inv.reshape(-1, 3), m.mat); mirror = True
        L.append(It(m, part, mat, node, cls, mirror, dens)); return m
    add.L = L                            # earlier parts, for builders that fit to them (belly plate)
    for fn in BUILD: fn(q, add)
    for it in L: cull_hidden(it)
    if q <= 1: _slot_pass(L, q)
    return [it for it in L if len(it.m.I)]

SLOT_TIP = 0.006      # slot depth beyond the store spec radius
SLOT_SKIN = ("fus_cockpit", "fus_mid", "fus_aft", "duct_fwd", "duct_mid", "duct_aft")
def _slot_frames():
    """Port-side Sparrow slots: (origin on the well axis, e radial, t across, z0, z1, r0, rr, w)."""
    ya = well_axis_y(); out = []
    for nm, (xc, ss_) in WELL_SOCK.items():
        for (z0, z1, rr, w) in SLOTS:
            for sx in (1, -1):
                e = np.array((sx * math.cos(math.radians(45)), math.sin(math.radians(45)), 0.0)); t = np.array((-e[1], e[0], 0.0))
                out.append((np.array((xc, ya, float(Z(ss_)))), e, t, z0, z1, WELL_R - 0.012, rr, w))
    return out

def _mesh_minus_convex(m, planes):
    """Clip a convex solid {p: n.p <= d for all (n, d)} out of a triangle mesh (pieces unwelded, winding kept)."""
    P, N, I = m.P, m.N, m.I
    T = P[I]; inside_all = np.ones(len(I), bool); outside_any = np.zeros(len(I), bool)
    for n, d in planes:
        v = T @ n - d
        outside_any |= (v >= -1e-9).all(1)
    keepI = list(map(tuple, I[outside_any])); newP, newN = [], []
    for tri in I[~outside_any]:
        rest = [(P[v], N[v]) for v in tri]; kept = []
        for n, d in planes:
            out_, in_ = [], []; k = len(rest)
            for j in range(k):
                A_, B_ = rest[j], rest[(j + 1) % k]; fa, fb = A_[0] @ n - d, B_[0] @ n - d
                if fa >= -1e-9: out_.append(A_)           # on-plane vertices belong to both sides
                if fa <= 1e-9: in_.append(A_)
                if (fa > 1e-9 and fb < -1e-9) or (fa < -1e-9 and fb > 1e-9):
                    t = fa / (fa - fb); X_ = (A_[0] + (B_[0] - A_[0]) * t, A_[1] + (B_[1] - A_[1]) * t)
                    out_.append(X_); in_.append(X_)
            if len(out_) >= 3: kept.append(out_)
            rest = in_
            if len(rest) < 3: break
        for pc in kept:
            base = len(P) + len(newP)
            for v in pc: newP.append(v[0]); newN.append(v[1] / (np.linalg.norm(v[1]) + 1e-12))
            for j in range(1, len(pc) - 1): keepI.append((base, base + j, base + j + 1))
    P2 = np.vstack([P] + ([np.array(newP)] if newP else [])); N2 = np.vstack([N] + ([np.array(newN)] if newN else []))
    II = np.array(keepI, int).reshape(-1, 3); u, inv = np.unique(II.reshape(-1), return_inverse=True)
    return Mesh(P2[u], N2[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), m.mat)

def _slot_pass(L, q):
    """A10: every Sparrow slot is cut through the trunk / fuselage skin where it reaches it (the stores' wings and fins
    pass out through clean slots), and the dark slot liners end at the skin instead of running on outside it.
    A11: along each slot wall the ray from the trough passes the entry layers (belly plate / trough, skin hugging it,
    faces turned against the ray) and stops at the first exit face (turned along the ray), belly side skirt included.
    Where that exit lies short of the slot tip the slot leaves the body: hole plus liner walls up to the skin. Where the
    skin lies at or beyond the tip (within 20 mm of the store spec radius counts: the stores' fins end well inside it)
    the slot ends inside the body on a closing face just under the skin or at the tip, and that skin keeps no hole."""
    fr = _slot_frames()
    skins = [it for it in L if it.part in SLOT_SKIN]
    tg = [it for it in L if it.part != "well_slot" and it.node is None]          # belly included (its side skirts)
    T = np.concatenate([it.m.P[it.m.I] for it in tg]); CC = T.mean(1)
    Tn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    bel = [it for it in L if it.part == "belly"]
    Tb = np.concatenate([it.m.P[it.m.I] for it in bel]) if bel else np.zeros((0, 3, 3))
    rows = []
    for (o, e, t, z0, z1, r0, rr, w) in fr:
        R_, Rt = rr + SLOT_TIP, rr - 0.020
        zs = np.linspace(z0, z1, max(3, int((z1 - z0) / Lq(q, 0.045, 0.09)) + 1)); H, S = [], []
        ex = Tn @ e > 0
        for zz in zs:
            Oa = np.array([o + t * a_ + np.array((0, 0, zz)) for a_ in (-w / 2, w / 2)])
            tb = _ray_tris(Oa, np.tile(e, (2, 1)), Tb[:, 0], Tb[:, 1], Tb[:, 2])[0] if len(Tb) else np.full(2, np.inf)
            st = np.where(np.isfinite(tb), np.maximum(r0, tb - 0.002), r0)     # 2 mm under the belly / trough surface
            near = ex & (np.abs((CC - o) @ t) < 0.4) & (np.abs(CC[:, 2] - o[2] - zz) < 0.4)
            tt = _ray_tris(Oa + e * st[:, None], np.tile(e, (2, 1)), T[near, 0], T[near, 1], T[near, 2])[0] if near.any() else np.full(2, np.inf)
            H.append(np.minimum(tt + st, R_ + 0.1)); S.append(st)
        H, S = np.array(H), np.array(S)
        ins = H >= Rt                                                           # slot ends inside the body here
        cap = np.where(ins, np.minimum(R_, H - 0.003), H)                       # closing face / exit distance
        reach = np.maximum(S + 0.002, cap)
        rows.append((zs, H, S, ins, cap, reach))
    for it in skins + bel:
        for (o, e, t, z0, z1, r0, rr, w), (zs, H, S, ins, cap, reach) in zip(fr, rows):
            Pt = it.m.P[it.m.I].reshape(-1, 3)
            if not ((np.abs((Pt - o) @ t) < w / 2 + 0.3) & ((Pt - o)[:, 2] > z0 - 0.3) & ((Pt - o)[:, 2] < z1 + 0.3)).any(): continue
            for i in range(len(zs) - 1):            # row by row: through the entry layers, and through the exit skin only where the slot leaves
                c4 = cap[i:i + 2]
                ro = float(c4.min()) - 0.001 if ins[i:i + 2].all() else min(rr + SLOT_TIP, float(H[i:i + 2].max()) + 0.006)
                planes = [(e, e @ o + ro), (-e, -(e @ o + r0)), (t, t @ o + w / 2), (-t, -(t @ o - w / 2)),
                          (np.array((0, 0, 1.0)), o[2] + zs[i + 1]), (np.array((0, 0, -1.0)), -(o[2] + zs[i]))]
                it.m = _mesh_minus_convex(it.m, planes)
    liners = [it for it in L if it.part == "well_slot"]
    out = []
    for (o, e, t, z0, z1, r0, rr, w), (zs, H, S, ins, cap, reach) in zip(fr, rows):
        mid = o + e * (r0 + rr) / 2 + np.array((0, 0, (z0 + z1) / 2))
        pt = lambda a_, zz, r: o + t * a_ + np.array((0, 0, zz)) + e * r
        Rt = rr - 0.020
        walls = []
        for j, a_ in enumerate((-w / 2, w / 2)):     # side walls: from the trough / belly surface to the skin or the closing face
            walls.append(patch(np.array([[pt(a_, zz, sc[j]), pt(a_, zz, rc[j])] for zz, rc, sc in zip(zs, reach, S)]), cen=mid).flip())
        for j, zz in ((0, z0), (-1, z1)):           # end walls
            walls.append(patch(np.array([[pt(-w / 2, zz, S[j][0]), pt(-w / 2, zz, reach[j][0])], [pt(w / 2, zz, S[j][1]), pt(w / 2, zz, reach[j][1])]]), cen=mid).flip())
        # closing face where the slot ends inside the body: the (wall, row) grid split into triangles, each clipped to
        # the 'inside' part (skin distance >= Rt, linear in the triangle); its height follows the closing distance
        cP, cI = [], []
        for i in range(len(zs) - 1):
            g4 = [(-w / 2, zs[i], H[i, 0], cap[i, 0]), (w / 2, zs[i], H[i, 1], cap[i, 1]),
                  (w / 2, zs[i + 1], H[i + 1, 1], cap[i + 1, 1]), (-w / 2, zs[i + 1], H[i + 1, 0], cap[i + 1, 0])]
            for tri_ in ((g4[0], g4[1], g4[2]), (g4[0], g4[2], g4[3])):
                poly = []
                for k_ in range(3):
                    A_, B_ = tri_[k_], tri_[(k_ + 1) % 3]; ia, ib = A_[2] >= Rt, B_[2] >= Rt
                    if ia: poly.append((A_[0], A_[1], A_[3]))
                    if ia != ib:
                        f_ = (Rt - A_[2]) / (B_[2] - A_[2])
                        poly.append((A_[0] + f_ * (B_[0] - A_[0]), A_[1] + f_ * (B_[1] - A_[1]), Rt))
                if len(poly) < 3: continue
                b_ = len(cP); cP += [pt(a_, zz, rc_) for a_, zz, rc_ in poly]
                cI += [(b_, b_ + j, b_ + j + 1) for j in range(1, len(poly) - 1)]
        if cI:
            cP = np.array(cP); cI = np.array(cI, int)
            nn = np.cross(cP[cI[:, 1]] - cP[cI[:, 0]], cP[cI[:, 2]] - cP[cI[:, 0]])
            ok = np.linalg.norm(nn, axis=1) > 1e-9; cI, nn = cI[ok], nn[ok]
            flip = nn @ e > 0; cI[flip] = cI[flip][:, ::-1]                   # face the well (inward)
            if len(cI): walls.append(Mesh(cP, np.tile(-e, (len(cP), 1)), np.zeros((len(cP), 2)), cI, "ext"))
        out.append(merge(walls))
    for it in liners: it.m = Mesh(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), int), it.m.mat)
    if liners: liners[0].m = merge(out)

def _surf_pt(surf, x, u, sg, M=None):
    p = surf.f(np.array([x]), np.array([u]), np.array([sg]))[0]
    return (M @ np.r_[p, 1])[:3] if M is not None else p

def node_pivots():
    """Pivots (asset space) and hinge axes of the port-side / centre nodes; starboard nodes mirror x."""
    pv, ax = {}, {}
    c = core_params(S_RADOME); pv["Radome"] = (0.0, float(radome_yc(S_RADOME)), float(Z(S_RADOME)))
    c = core_params(S_TC); pv["TailCone"] = (0.0, 0.5 * (c["yb"] + c["ys"] + c["hu"]), float(Z(S_TC)))
    c = core_params(S_CHUTE); pv["DragChuteDoor"] = (0.0, c["ys"] + c["hu"], float(Z(S_CHUTE))); ax["DragChuteDoor"] = (1, 0, 0)
    for nm, s in (("Canopy_Front", S_CF1 - 0.02), ("Canopy_Rear", S_CR1 - 0.02)):
        c = core_params(s); pv[nm] = (0.0, c["ys"] + 0.5 * c["hu"], float(Z(s))); ax[nm] = (1, 0, 0)
    pv["Fin"] = (0.0, 2.70, float(Z(15.1)))
    h = hinge_pts(FIN, FIN_RUD[0], FIN_RUD[1], FIN_RUD[2]); pv["Rudder"] = tuple(h.mean(0)); ax["Rudder"] = tuple((h[1] - h[0]) / np.linalg.norm(h[1] - h[0]))
    pv["Stabilator"] = (0.0, Y_SPINDLE, float(Z(S_SPINDLE))); ax["Stabilator"] = (1, 0, 0)
    pv["Stabilator_L"] = (X_STAB_ROOT, Y_SPINDLE, float(Z(S_SPINDLE))); ax["Stabilator_L"] = (1, 0, 0)
    uf = (float(Z(10.05)) - float(W_LE(X_FOLD))) / float(W_TE(X_FOLD) - W_LE(X_FOLD))
    pf = _surf_pt(INNER, X_FOLD, uf, 1); pv["OuterWing_L"] = (X_FOLD, float(pf[1]), float(pf[2])); ax["OuterWing_L"] = (0, 0, 1)
    for nm, surf, x0, x1, u, sg, M in (("LEFlapIn_L", INNER, LEFI_X[0], LEFI_X[1], LEF_U, -1, None),
                                       ("LEFlapOut_L", OUTER_FLAT, OLEFX[0], OLEFX[1], OLEF_U, -1, M_DIH),
                                       ("Flap_L", INNER, FLAP_X[0], FLAP_X[1], TEF_U, 0, None), ("Aileron_L", INNER, AIL_X[0], AIL_X[1], TEF_U, 0, None),
                                       ("Spoiler_L", INNER, SPOIL[0], SPOIL[1], SPOIL[2], 1, None)):
        h = hinge_pts(surf, x0, x1, u, sg, M); pv[nm] = tuple(h.mean(0)); d = h[1] - h[0]; ax[nm] = tuple(d / np.linalg.norm(d))
    h = np.r_[wing_pt(SB[0], SB[2], -1), wing_pt(SB[1], SB[2], -1)]; pv["SpeedBrake_L"] = tuple(h.mean(0)); ax["SpeedBrake_L"] = tuple((h[1] - h[0]) / np.linalg.norm(h[1] - h[0]))
    pv["MainGear_L"] = tuple(mg_pivot()); ax["MainGear_L"] = tuple(MG_AXIS)
    pv["MainWheel_L"] = tuple(MAIN); ax["MainWheel_L"] = (1, 0, 0)
    Gp = mg_wells()[1]; gc = Gp.mean(0)
    pv["MainLegDoor_L"] = tuple(mg_rot(wing_pt(gc[0], gc[1], -1)[0], -MG_RET))
    hp, ha = wd_hinge(); pv["MainWellDoor_L"] = tuple(hp); ax["MainWellDoor_L"] = tuple(ha)
    pv["NoseGear"] = tuple(NG_TR + (0, -0.03, 0)); ax["NoseGear"] = (1, 0, 0)
    pv["NoseSteer"] = (0.0, NG_COLLAR_Y, NG_TR[2]); ax["NoseSteer"] = (0, 1, 0)
    pv["NoseStrut"] = (0.0, 0.70 - NOSE_EXT, NG_TR[2]); ax["NoseStrut"] = (0, 1, 0)
    pv["NoseWheels"] = tuple(NOSE); ax["NoseWheels"] = (1, 0, 0)
    pv["NoseLegDoor"] = (0.0, 1.05, NG_TR[2] + 0.10)
    s0, s1, hw = NOSE_WELL; pv["NoseDoor_L"] = (hw + 0.006, float(stv(TB_YB, 0.5 * (s0 + s1))), float(Z(0.5 * (s0 + s1)))); ax["NoseDoor_L"] = (0, 0, 1)
    w = core_params(PROBE_S[1])["w"]; pv["RefuelProbe"] = (-(w + 0.004), 2.30, float(Z(PROBE_S[1]))); ax["RefuelProbe"] = (0, 1, 0)
    pv["RATDoor"] = (-(core_params(RAT_S[0])["w"]), 1.74, float(Z(RAT_S[0]))); ax["RATDoor"] = (0, 1, 0)
    pv["Tailhook"] = (0.0, hook_y(), float(Z(HOOK_S[0]))); ax["Tailhook"] = (1, 0, 0)
    pv["Nozzle_L"] = (ENG_X, ENG_Y, float(Z(S_NOZ))); ax["Nozzle_L"] = (0, 0, -1)
    pv["TurbineGlow_L"] = (ENG_X, ENG_Y, float(Z(S_NOZ)) + TURB_D)
    for k in range(N_PET):
        th, rh = petal_frame(k, k % 2)
        pv[f"Nozzle_L_P{k:02d}"] = (ENG_X + rh * math.cos(th), ENG_Y + rh * math.sin(th), float(Z(S_NOZ)))
        ax[f"Nozzle_L_P{k:02d}"] = (round(math.sin(th), 4), round(-math.cos(th), 4), 0.0)
    pv = {k: tuple(round(float(c), 4) for c in v) for k, v in pv.items()}
    ax = {k: tuple(round(float(c), 4) for c in v) for k, v in ax.items()}
    for k in list(pv):
        mk = mirror_name(k)
        if mk != k: pv[mk] = (-pv[k][0], pv[k][1], pv[k][2])
        if mk != k and k in ax: ax[mk] = (ax[k][0], -ax[k][1], -ax[k][2])    # mirrored axis (pseudo-vector)
    return pv, ax

# =================================================================== static stance (nose-high)
# The airframe is modelled level (fuselage datum horizontal). On the ground it sits nose-high on the catapult-extended nose
# strut: every mesh, pivot, hinge axis, hull, socket and light is pitched nose-up by PITCH about the main-axle line, so the
# main tyres stay on y = 0 and the nose tyres land on y = 0.
PITCH_C = np.array((0.0, float(MAIN[1]), 0.0))
def _solve_pitch():
    a = float(NOSE[1]) - PITCH_C[1]; b = float(NOSE[2]); t = WHEEL_N[0] - PITCH_C[1]
    R = math.hypot(a, b); phi = math.atan2(a, b)
    return math.asin(t / R) - phi
PITCH = _solve_pitch()                       # radians, nose up (~4.1 deg)
R_PITCH = np.array(((1.0, 0.0, 0.0), (0.0, math.cos(PITCH), math.sin(PITCH)), (0.0, -math.sin(PITCH), math.cos(PITCH))))
def pitch_pts(P): return (np.asarray(P, float) - PITCH_C) @ R_PITCH.T + PITCH_C
def pitch_vec(v): return np.asarray(v, float) @ R_PITCH.T
def pitch_mesh(m):
    m.P = pitch_pts(m.P); m.N = pitch_vec(m.N)
    if getattr(m, "pivot", None) is not None: m.pivot = tuple(float(c) for c in pitch_pts(m.pivot))
    return m
def pivots_out():
    """Node pivots and hinge axes as written (pitched)."""
    pv, ax = node_pivots()
    return ({k: tuple(round(float(c), 4) for c in pitch_pts(v)) for k, v in pv.items()},
            {k: tuple(round(float(c), 4) for c in pitch_vec(v)) for k, v in ax.items()})
def _psock(name, p, fwd=(0, 0, 1), up=(0, 1, 0), parent=None):
    return _sock(name, pitch_pts(p), fwd=pitch_vec(fwd), up=pitch_vec(up), parent=parent)

# =================================================================== exterior atlas: layout, UVs, rasteriser
# Every "ext" part of LOD0 (port side and centre parts; starboard copies share the texels) is split into box-projection
# islands (dominant normal axis, outer / inner faces, depth layers) and shelf-packed into one 2048 atlas at a uniform texel
# density (scaled per part by It.dens). Lower LODs map onto the LOD0 islands of the part with the same name.
from ext.aircraft import _tri_keys, _proj, _pack, _chunks, _tri_proj, _facet_bad
from ext import aircraft as _AC
EXT_W = EXT_H = 2048
ISL_MARGIN = 0.035          # m of extrapolated paint round the islands that carry markings
TX = {}

def lod0_parts():
    if "lod0" not in TX: TX["lod0"] = build_parts(0)
    return TX["lod0"]

def _chunk_loose(uvc, area, lo, hi, idx, depth, fac=1e9):
    """_chunk_box with a looser box / content ratio (islands under markings)."""
    def box(ii): e = hi[ii].max(0) - lo[ii].min(0); return max(e[0], 1e-4) * max(e[1], 1e-4)
    b0 = box(idx); cont = area[idx].sum()
    if len(idx) < 2 or depth >= 10 or b0 < fac * cont + 0.002: return [idx]
    best = None
    for ax in (0, 1):
        c = uvc[idx, ax]; med = np.median(c)
        l, r = idx[c <= med], idx[c > med]
        if not len(l) or not len(r): continue
        sc = box(l) + box(r)
        if best is None or sc < best[0]: best = (sc, l, r)
    if best is None or best[0] > 0.8 * b0: return [idx]
    return _chunk_loose(uvc, area, lo, hi, best[1], depth + 1, fac) + _chunk_loose(uvc, area, lo, hi, best[2], depth + 1, fac)

def layout():
    if "lay" in TX: return TX["lay"]
    items = [it for it in lod0_parts() if it.mat == "ext"]
    mparts = _mparts()
    lay = {"canon": [], "isl": {}, "chunks": {}, "trimap": {}}
    _AC._CHUNK.clear(); _AC._CHUNK.update(slack=0.002)
    groups = []
    for k, it in enumerate(items):
        P = it.m.P; lo, hi = P.min(0), P.max(0); cen = (lo + hi) / 2; major = int(np.argmax(hi - lo))
        lay["canon"].append(dict(part=it.part, cen=cen, major=major, item=it, k=k))
        keys = _tri_keys(P, it.m.I, cen, major)
        tmap = np.zeros(len(keys), np.int64)
        lay["trimap"][k] = (keys.copy(), tmap)
        for key in np.unique(keys):
            I = it.m.I[keys == key]
            uvc, ar = _tri_proj(P, I, key)
            dep = P[I][:, :, key // 4]; dmid = dep.mean(1)
            o = np.argsort(dmid); lo_, hi_ = dep.min(1)[o], dep.max(1)[o]
            run = np.maximum.accumulate(hi_)
            cut = np.nonzero(lo_[1:] - run[:-1] > 0.008)[0]
            lab = np.zeros(len(o), np.int64); lab[o] = np.searchsorted(cut, np.arange(len(o)), side="left")
            chs = []
            for L_ in np.unique(lab):
                sub = np.nonzero(lab == L_)[0]
                lh = _AC._CHUNK["lohi"]
                if it.part in mparts:     # fewer, larger islands under the markings: lower LODs cross fewer island borders
                    chs += [sub[c_] for c_ in _chunk_loose(uvc[sub], ar[sub], lh[0][sub], lh[1][sub], np.arange(len(sub)), 0)]
                else:
                    chs += [sub[c_] for c_ in _chunks(uvc[sub], ar[sub], lohi=(lh[0][sub], lh[1][sub]))]
            boxes = []; kidx = np.nonzero(keys == key)[0]
            for ci, tix in enumerate(chs):
                tmap[kidx[tix]] = ci
                vv = np.unique(I[tix].reshape(-1))
                uv = _proj(P[vv], key); a, b = uv.min(0), uv.max(0)
                boxes.append((a, b, float(P[vv, key // 4].min()), float(P[vv, key // 4].max())))
                mg = ISL_MARGIN if it.part in mparts else 0.0   # painted margin round islands under markings (lower LODs overhang)
                groups.append((k, int(key), ci, a[0] - mg, a[1] - mg, b[0] - a[0] + 2 * mg, b[1] - a[1] + 2 * mg, it.dens, mg))
            lay["chunks"][(k, int(key))] = boxes
    pad = 2; lo_d, hi_d = 20.0, 2000.0
    rects = [(g[5], g[6], g[7]) for g in groups]
    for _ in range(24):
        d = (lo_d + hi_d) / 2
        if _pack(rects, EXT_W, EXT_H, d, pad) is None: hi_d = d
        else: lo_d = d
    d = lo_d; pos = _pack(rects, EXT_W, EXT_H, d, pad)
    lay["dens"] = d
    for g, p_ in zip(groups, pos):
        lay["isl"][(g[0], g[1], g[2])] = dict(x=p_[0], y=p_[1], w=p_[2], h=p_[3], u0=g[3], v0=g[4], d=d * g[7], pad=pad, mg=g[8] * d * g[7])
    TX["lay"] = lay
    return lay

def _canon_for(lay, it):
    lst = [c for c in lay["canon"] if c["part"] == it.part]
    if not lst: raise KeyError(f"part {it.part} not in the LOD0 layout")
    c0 = (it.m.P.min(0) + it.m.P.max(0)) / 2
    return min(lst, key=lambda c: np.linalg.norm(c["cen"] - c0))

def _key_for(lay, k, key):
    for kk in (key, key ^ 1, (key // 4) * 4, (key // 4) * 4 + 2, (key // 4) * 4 + 1, (key // 4) * 4 + 3):
        if (k, kk) in lay["chunks"]: return kk
    return [kk for (k_, kk) in lay["chunks"] if k_ == k][0]

def _lod0_labels(lay, c):
    if ("lab0", c["k"]) not in TX:
        m0 = c["item"].m; t = m0.P[m0.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        k0, tm = lay["trimap"][c["k"]]
        TX[("lab0", c["k"])] = (t.mean(1), fn, k0 * 256 + tm)
    return TX[("lab0", c["k"])]

def _nearest_lab(C0, F0, L0, Q, nq):
    """LOD0 island label of the closest LOD0 face (centroid distance, faces turned away from nq penalised)."""
    out = np.empty(len(Q), np.int64); k = max(8, int(3e6 // max(len(C0), 1)))
    c2 = (C0 ** 2).sum(1)
    for a in range(0, len(Q), k):
        q = Q[a:a + k]; n_ = nq[a:a + k]
        d2 = (q ** 2).sum(1)[:, None] - 2 * q @ C0.T + c2[None] + (0.3 * np.clip(1 - n_ @ F0.T, 0, 2)) ** 2
        out[a:a + k] = L0[d2.argmin(1)]
    return out

def _marked(P, part, mirror):
    """Points that lie under a marking (art alpha, grown by ~3 cm), on either side for mirrored parts."""
    if "mk_specs" not in TX:
        A, _ = decal_cells(); G = {}
        for nm, a in A.items():
            al = a[..., 3] > 0.02; g = al.copy()
            for _ in range(5):
                g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)
            G[nm] = g
        TX["mk_specs"] = (decal_specs(), G)
    specs, G = TX["mk_specs"]
    hit = np.zeros(len(P), bool)
    for Q0 in ((P, P * np.array((-1.0, 1.0, 1.0))) if mirror else (P,)):
        for art, c, d, up, w, h, node, parts, major in specs:
            if part not in parts: continue
            nm = art.split("|")[0]; flip = art.endswith("|m")
            d = np.array(d, float); d /= np.linalg.norm(d); r = np.cross(d, up); r /= np.linalg.norm(r); u = np.cross(r, d)
            Q = Q0 - np.array(c, float); a = Q @ r; b = Q @ u
            ins = (np.abs(a) < w / 2 + 0.03) & (np.abs(b) < h / 2 + 0.03) & (np.abs(Q @ d) < 1.0)
            if not ins.any(): continue
            gh, gw = G[nm].shape
            col = np.clip(np.round(((w / 2 - a) if flip else (a + w / 2)) / w * (gw - 1)), 0, gw - 1).astype(int)
            row = np.clip(np.round((h / 2 - b) / h * (gh - 1)), 0, gh - 1).astype(int)
            hit |= ins & G[nm][row, col]
    return hit

def uv_mesh(it, px=False, split=0):
    """UVs into the LOD0 atlas. Lower LODs take, per triangle, the island of the LOD0 surface under it (closest LOD0 face);
    triangles whose corners lie over different LOD0 islands are split (1 -> 4, up to `split` times) so the painted markings
    stay continuous across island borders."""
    lay = layout(); Pc = it.m.P
    c = _canon_for(lay, it)
    keys = _tri_keys(Pc, it.m.I, c["cen"], c["major"])
    k0, tm = lay["trimap"][c["k"]]
    ci_ = c["item"]
    if len(k0) == len(keys) and (k0 == keys).all() and len(ci_.m.P) == len(Pc) and np.allclose(Pc, ci_.m.P, atol=1e-6):
        return _uv_from(it, lay, c, keys * 256 + tm, Pc, px)
    # LOD0 faces of the same part
    lo, hi = it.m.P.min(0) - 0.08, it.m.P.max(0) + 0.08
    cands = [c]
    C0, F0, L0 = [], [], []
    for cc in cands:
        a_, b_, l_ = _lod0_labels(lay, cc)
        sel = ((a_ >= lo) & (a_ <= hi)).all(1) if cc is not c else np.ones(len(a_), bool)
        C0.append(a_[sel]); F0.append(b_[sel]); L0.append(l_[sel] + cc["k"] * 65536)
    C0, F0, L0 = np.vstack(C0), np.vstack(F0), np.concatenate(L0)
    P = it.m.P.copy(); N = it.m.N.copy(); I = it.m.I.copy()
    for depth in range(split + 1):
        t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        lv = _nearest_lab(C0, F0, L0, t.reshape(-1, 3), np.repeat(fn, 3, 0)).reshape(-1, 3)
        mixed = ~((lv[:, 0] == lv[:, 1]) & (lv[:, 1] == lv[:, 2]))
        if mixed.any():
            sp7 = np.concatenate([t, 0.5 * (t + t[:, [1, 2, 0]]), t.mean(1, keepdims=True)], 1)[mixed]
            mk = _marked(sp7.reshape(-1, 3), it.part, it.mirror).reshape(-1, 7).any(1)
            mixed[np.nonzero(mixed)[0][~mk]] = False
        if depth == split or not mixed.any(): break
        bi = np.nonzero(mixed)[0]; T_ = I[bi]; n0 = len(P)
        mids = []
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            mids.append(n0 + len(bi) * len(mids) + np.arange(len(bi)))
            P = np.vstack([P, 0.5 * (P[T_[:, a_]] + P[T_[:, b_]])])
            nn = N[T_[:, a_]] + N[T_[:, b_]]; N = np.vstack([N, nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12)])
        m01, m12, m20 = mids
        sub = np.vstack([np.c_[T_[:, 0], m01, m20], np.c_[m01, T_[:, 1], m12], np.c_[m20, m12, T_[:, 2]], np.c_[m01, m12, m20]])
        I = np.vstack([I[~mixed], sub])
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    lc = _nearest_lab(C0, F0, L0, t.mean(1), fn)
    lv = _nearest_lab(C0, F0, L0, t.reshape(-1, 3), np.repeat(fn, 3, 0)).reshape(-1, 3)
    maj = np.where(lv[:, 1] == lv[:, 2], lv[:, 1], lv[:, 0])
    ck = np.where((lv == maj[:, None]).sum(1) >= 2, maj, lc)
    out = []
    for kc in np.unique(ck // 65536):
        sel = ck // 65536 == kc; II = I[sel]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
        it2 = It(Mesh(P[u], N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), it.m.mat), it.part, it.mat, it.node, it.cls, it.mirror, it.dens)
        out.append(_uv_from(it2, lay, lay["canon"][kc], ck[sel] % 65536, P[u], px))
    m = merge(out)
    if px: m.groups = [g for o in out for g in o.groups]
    return m

def _mparts():
    if "mparts" not in TX: TX["mparts"] = set().union(*[set(sp[7]) for sp in decal_specs()])
    return TX["mparts"]

def _uv_from(it, lay, c, ck, Pc, px):
    out = []
    for cc in np.unique(ck):
        II = it.m.I[ck == cc]; u, inv = np.unique(II.reshape(-1), return_inverse=True)
        kk, ci = int(cc) // 256, int(cc) % 256
        I = lay["isl"][(c["k"], kk, ci)]
        uv = _proj(Pc[u], (kk // 4) * 4)
        x = (uv[:, 0] - I["u0"]) * I["d"] + I["x"] + I["pad"]
        y = (uv[:, 1] - I["v0"]) * I["d"] + I["y"] + I["pad"]
        x = np.clip(x, I["x"] + 1, I["x"] + I["w"] - 1); y = np.clip(y, I["y"] + 1, I["y"] + I["h"] - 1)
        sm = Mesh(it.m.P[u], it.m.N[u], np.c_[x, y] if px else np.c_[x / EXT_W, y / EXT_H], inv.reshape(-1, 3), it.m.mat)
        sm.isl = (I["x"], I["y"]); sm.mg = I["mg"]
        out.append(sm)
    m = merge(out)
    if px: m.groups = out
    return m

def _raster(items, W, H, sc=1.0):
    """Rasterise the canonical parts into the atlas: position, normal, part id, island id per texel (sc: texels per atlas px)."""
    FP = np.zeros((H, W, 3), np.float32); FN = np.zeros((H, W, 3), np.float32)
    PID = np.full((H, W), -1, np.int32); ISL = np.full((H, W), -1, np.int32); Q = np.full((H, W), -9.0, np.float32)
    isl_ids = {}
    for pid, it in enumerate(items):
        m = uv_mesh(it, px=True)
        for sm in m.groups:
            iid = isl_ids.setdefault((pid, sm.isl), len(isl_ids))
            UV, PP, NN = sm.UV * sc, sm.P, sm.N
            T3 = UV[sm.I]; lim = sm.mg * sc
            x0s = np.maximum(np.floor(T3[:, :, 0].min(1) - 1 - lim).astype(int), 0); x1s = np.minimum(np.ceil(T3[:, :, 0].max(1) + 1 + lim).astype(int), W)
            y0s = np.maximum(np.floor(T3[:, :, 1].min(1) - 1 - lim).astype(int), 0); y1s = np.minimum(np.ceil(T3[:, :, 1].max(1) + 1 + lim).astype(int), H)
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
                sub = Q[y0:y1, x0:x1]; win = (qd > -0.75 - lim) & (qd > sub)
                if not win.any(): continue
                if lim > 0: bb = np.dstack([b0, b1, b2])      # margin: extrapolate the triangle's plane
                else: bb = np.clip(np.dstack([b0, b1, b2]), 0, 1); bb /= bb.sum(2, keepdims=True)
                p = bb @ PP[tri]; n = bb @ NN[tri]
                FP[y0:y1, x0:x1][win] = p[win]; FN[y0:y1, x0:x1][win] = n[win]
                PID[y0:y1, x0:x1][win] = pid; ISL[y0:y1, x0:x1][win] = iid; sub[win] = qd[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    return FP, FN, PID, ISL


# =================================================================== exterior paint (US Navy, 1962)
# Light gull grey FS 16440 (gloss) upper surfaces and sides; gloss insignia white FS 17875 undersides, every control surface,
# gear, wells and doors (doors red-edged); satin black radome, flat black anti-glare panel; red intake lips over white ducts; red
# speed brakes and wells; bare titanium / steel aft fuselage with heat tint; dark heat-stained steel nozzle petals. Panel lines, Dzus
# fasteners and rivet rows go into the height (normal) map; light carrier wear (grime, salt streaks, touch-up patches,
# leading-edge erosion, exhaust soot). Everything here is symmetric; markings are composited on top in bake_markings.
GREY = srgb(163, 164, 160); WHITE = srgb(236, 236, 233); BLACK = srgb(31, 31, 32); RED = srgb(170, 30, 34)
TI = srgb(150, 148, 144); STEEL = srgb(140, 140, 138)
FR_S = [2.72, 3.40, 6.72, 7.86, 9.05, 10.25, 11.45, 12.65, 13.92, 14.38, 15.18, 15.98, 16.55]
DOORS_SIDE = [(2.40, 3.28, 1.56, 2.02), (3.55, 4.00, 1.50, 1.95), (6.45, 7.55, 1.72, 2.24),
              (7.95, 8.85, 1.76, 2.30), (9.10, 10.15, 1.76, 2.30), (10.40, 11.40, 1.74, 2.26), (11.60, 12.55, 1.70, 2.18),
              (6.45, 7.55, 1.30, 1.54), (14.40, 15.20, 2.62, 2.92), (15.50, 16.30, 2.66, 2.92)]
DOORS_TOP = [(7.05, 7.62, 0.17), (8.25, 8.85, 0.19), (9.55, 10.20, 0.19), (10.85, 11.50, 0.17), (12.05, 12.62, 0.15), (13.30, 13.85, 0.13)]
DOORS_BOT = [(11.30, 12.35, 0.30, 0.95), (3.20, 3.90, 0.20, 0.42)]
WING_PARTS = {"wing_le", "wing_lef", "wing_in", "wing_te", "flap", "aileron", "wing_te2", "wing_te3", "spoiler", "sbrake", "fold_knuckle"}
OWING_PARTS = {"owing_root", "owing_lef", "owing", "owing_le_tip", "owing_tip"}
FIN_PARTS = {"fin", "fin_te0", "fin_te1", "rudder", "fin_tip"}
STAB_PARTS = {"stab", "stab_tip"}
BODY_PARTS = {"fin_fillet", "fus_nose", "fus_cockpit", "fus_mid", "fus_aft", "fus_tailcone", "fus_chute", "duct_fwd", "duct_mid", "duct_aft", "belly",
              "nosewell_rim", "radome", "probe_door", "rat_door", "irst", "beacon_base", "uhf_blade"}

def y_dem(s):
    """Grey / white demarcation height on the fuselage and trunk sides (white below)."""
    return stv([(0.0, 1.70), (2.05, 1.66), (3.6, 1.58), (5.4, 1.60), (9.0, 1.60), (12.4, 1.60), (13.6, 2.30), (14.6, 2.46), (17.8, 2.56)], s)

def _wing_uv(P, part):
    """Span coordinate (asset metres, flat frame) and chord fraction of texels on the wings, stabs and fin."""
    if part in OWING_PARTS:
        Pf = (np.c_[P, np.ones(len(P))] @ np.linalg.inv(M_DIH).T)[:, :3]; x = Pf[:, 0]
        le, te = OW_LE(x), OW_TE(x); return x, (le - Pf[:, 2]) / (le - te)
    if part in STAB_PARTS:
        Pf = (np.c_[P, np.ones(len(P))] @ np.linalg.inv(M_ANH).T)[:, :3]; x = Pf[:, 0] - X_STAB_ROOT
        le, te = ST_LE(x), ST_TE(x); return x, (le - Pf[:, 2]) / (le - te)
    if part in FIN_PARTS:
        y = P[:, 1]; le, te = FN_LE(y), FN_TE(y); return y, (le - P[:, 2]) / (le - te)
    x = P[:, 0]; le, te = W_LE(x), W_TE(x); return x, (le - P[:, 2]) / (le - te)

def _door_rect(a0, a1, b0, b1, A, B, wl, pitch=0.075, inset=0.018):
    """Panel line + Dzus fastener ring of a rectangular access door in surface coordinates (A, B) metres."""
    d = _rect_dist(A, B, a0, a1, b0, b1, 0.03)
    g = _line(d, wl)
    # fasteners on a rectangle inset from the edge
    ins = (A > a0 + inset * 0.5) & (A < a1 - inset * 0.5) & (B > b0 + inset * 0.5) & (B < b1 - inset * 0.5)
    di = np.abs(_rect_dist(A, B, a0 + inset, a1 - inset, b0 + inset, b1 - inset, 0.02))
    ta = np.where(np.minimum(np.abs(A - a0 - inset), np.abs(A - a1 + inset)) < np.minimum(np.abs(B - b0 - inset), np.abs(B - b1 + inset)), B, A)
    ph = (np.mod(ta / pitch, 1.0) - 0.5) * pitch
    f = np.exp(-(di ** 2 + ph ** 2) / (2 * 0.0042 ** 2)) * (np.abs(d) < 0.05)
    return g, f, (d < 0) & ins

def _border_dist(ISL, valid, n):
    """Texel distance (px, capped at n) to the edge of the texel's own island."""
    dist = np.full(ISL.shape, n, np.float32); edge = np.zeros(ISL.shape, bool)
    for ax in (0, 1):
        for sh in (1, -1): edge |= np.roll(ISL, sh, ax) != ISL
    edge &= valid; cur = edge.copy(); dist[cur] = 0
    for k in range(1, n):
        nb = np.zeros_like(cur)
        for ax in (0, 1):
            for sh in (1, -1): nb |= np.roll(cur, sh, ax)
        nb &= valid & (np.roll(ISL, 0, 0) == ISL) & (dist >= n); dist[nb] = k; cur = nb
    return dist

def bake_ext(out):
    from textures import save
    lay = layout(); items = [c["item"] for c in lay["canon"]]
    FP, FN, PID, ISL = _raster(items, EXT_W, EXT_H)
    valid = PID >= 0; dens = lay["dens"]; px_m = 1.0 / dens
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    pid = PID[idx]
    part = np.array([it.part for it in items])[pid]; cls = np.array([it.cls for it in items])[pid]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]; s = ZN - z
    BD = _border_dist(ISL, valid, 8)[idx]
    low = fbm(P, 1 / 2.0, 3, 21); mid = fbm(P, 1 / 0.35, 3, 22); fine = fbm(P, 1 / 0.04, 2, 23)
    bodyp = np.isin(part, list(BODY_PARTS)); wing = np.isin(part, list(WING_PARTS)); owing = np.isin(part, list(OWING_PARTS))
    fin = np.isin(part, list(FIN_PARTS)); stab = np.isin(part, list(STAB_PARTS)); lift = wing | owing | stab | fin
    paint = np.isin(cls, ["paint", "frame", "splitter"])
    # ---------------- base colour by class
    bc = np.tile(GREY, (n, 1)); rough = np.full(n, 0.32); metal = np.zeros(n); occ = np.ones(n); hgt = np.zeros(n)
    white = np.isin(cls, ["white", "door", "intake"])
    # painted surfaces: white below the demarcation line, under the wings and on everything facing down
    under = np.zeros(n, bool)
    under |= bodyp & (y < y_dem(s) + 0.015 * low)
    under |= (wing | owing) & (ny < -0.05)
    under |= stab & (ny < -0.05)
    under |= bodyp & (part == "belly")
    under |= (part == "splitter") & (y < y_dem(s))
    wh = white | (paint & under)
    feather = np.clip(0.5 + (y_dem(s) - y) / 0.03, 0, 1)
    bc[wh] = WHITE; rough[wh] = 0.28
    edge_m = bodyp & paint & (np.abs(y - y_dem(s)) < 0.03)
    bc[edge_m] = GREY * (1 - feather[edge_m, None]) + WHITE * feather[edge_m, None]
    # satin gloss black radome, flat black anti-glare panel ahead of the windscreen
    rad = part == "radome"
    bc[rad] = srgb(30, 30, 31); rough[rad] = 0.25; metal[rad] = 0.0
    ag = bodyp & (s > S_RADOME - 0.01) & (s < S_WS0 + 0.02) & (ny > 0.25) & (np.abs(x) < 0.30 + 0.10 * np.clip((s - S_RADOME) / 1.5, 0, 1))
    bc[ag] = BLACK; rough[ag] = 0.75
    # bare metal: the afterburner cans run exposed from the end of the trunk skin (S_CAN) to the nozzles, dark and heat
    # stained; the keel between them and the underside of the tail boom are titanium; the inboard stabilator panels are
    # titanium on both faces. The spine and the boom sides stay painted.
    can = np.isin(part, ["duct_mid", "duct_aft"]) & (s > S_CAN + 0.005)
    # A10: every paint / bare-metal boundary is a crisp panel line (no noise, no normal threshold): the keel strip between
    # the trunks (|x| < KEEL_X) from S_CAN - 0.30; the whole side below the y 2.33 panel line from S_CAN + 0.10 to just
    # past the nozzles; then the boom underside below a line 0.12 m above its bottom, ending on a frame at ST_LE0 + 0.25
    nb_ = ~np.isin(part, ["beacon_base", "uhf_blade", "belly"])
    ybot = stv(TB_YB, s)
    keel = bodyp & nb_ & (s > S_CAN - 0.30) & (s < S_CAN + 0.10) & (np.abs(x) < KEEL_X) & (y < Y_TI)
    keel |= bodyp & nb_ & (s >= S_CAN + 0.10) & (s < S_EXIT + 0.15) & (y < Y_TI)
    boomlow = bodyp & nb_ & (s >= S_EXIT + 0.15) & (s < ST_LE0 + 0.25) & (y < ybot + 0.12)
    sti = stab & (np.abs(x) < 1.30)                      # clean panel line between titanium and painted skin
    hot = can | keel | boomlow | sti
    tpan = np.floor((s - S_CAN) / 0.42) + 7 * np.floor(y / 0.35)
    tint = 0.92 + 0.08 * np.sin(tpan * 12.9898) ** 2
    bc[hot] = srgb(160, 161, 163) * tint[hot, None]; metal[hot] = 0.55      # A11: neutral titanium grey; rough[hot] = 0.38 + 0.10 * np.abs(mid[hot])
    dk = can | keel
    bc[dk] = srgb(138, 139, 142) * tint[dk, None]; metal[dk] = 0.55        # A11: neutral steel, a bit darker than the paint; rough[dk] = 0.46 + 0.10 * np.abs(mid[dk])
    # heat: a smooth fore-aft ramp, modulated only by fine streaks running aft with the flow (no blotches)
    flow = np.clip(0.55 + 0.8 * fbm(P, 1 / 0.3, 2, 54, aniso=(5, 5, 0.12)), 0, 1)       # streaks along the flow (z)
    flow2 = np.clip(0.5 + 0.9 * fbm(P, 1 / 0.25, 3, 31, aniso=(9, 9, 0.05)), 0, 1)
    heat = np.clip((s - S_CAN) / 1.0, 0, 1) * np.clip((ST_LE0 + 0.3 - s) / 1.2, 0, 1) * (can | keel | boomlow) + sti * (0.15 + 0.25 * flow)
    # A11: only a faint straw / blue tint, and only within ~0.8 m of the nozzles; grain contrast halved; no brown
    straw, blue = srgb(148, 140, 116), srgb(102, 106, 124)
    hb = (heat * np.clip(1 - np.abs(s - S_NOZ) / 0.8, 0, 1))[:, None]
    bc = bc * (1 - 0.15 * hb) + (straw * (1 - hb) + blue * hb) * 0.15 * hb
    bc = bc * (1 - 0.26 * (heat * (0.72 + 0.28 * flow2)))[:, None]
    # intake: white trunk interior getting darker with depth, red lips
    lip = cls == "lip"; bc[lip] = WHITE; rough[lip] = 0.30
    lipr = lip & (nz > 0.95); bc[lipr] = RED            # thin red band on the forward face of the lip only (~2 cm)
    # duct interior: white at the lip, dark grey 0.25 m in, near black 0.6 m in (the duct turns away from the light)
    din = cls == "intake"; dd = s - (S_LIP - LIP_RAKE * (y - 1.86))
    kd = np.clip((dd - 0.015) / 0.22, 0, 1) ** 0.6
    dcol = WHITE * (1 - kd[:, None]) + srgb(46, 46, 48) * kd[:, None]
    dcol = dcol * (1 - 0.5 * np.clip((dd - 0.35) / 0.5, 0, 1))[:, None]
    rampw = din & (x < float(stv(DT_XI, S_LIP)) + 0.03)          # inboard wall = the ramp: lit, stays light ~1 m in
    kr = np.clip((dd - 0.6) / 0.8, 0, 1) ** 0.8
    dcol[rampw] = (WHITE * 0.92 * (1 - kr[:, None]) + srgb(70, 70, 72) * kr[:, None])[rampw]
    kd = np.where(rampw, kr, kd)
    bc[din] = dcol[din]; rough[din] = 0.55; occ[din] *= 1 - 0.35 * kd[din]
    # bleed perforations on the inboard (ramp) wall of the duct
    ramp = din & (x < float(stv(DT_XI, S_LIP)) + 0.10) & (dd > 0.05) & (dd < 1.1)
    hp_ = (np.mod(s / 0.03, 1.0) - 0.5) ** 2 + (np.mod(y / 0.03 + 0.5 * (np.floor(s / 0.03) % 2), 1.0) - 0.5) ** 2
    rh = ramp & (hp_ < 0.07); bc[rh] = bc[rh] * 0.55; occ[rh] *= 0.5
    # red speed-brake faces and wells
    red = cls == "red"; bc[red] = RED; rough[red] = 0.36
    sb = part == "sbrake"; sbe = sb & (np.abs(ny) < 0.6); bc[sbe] = RED
    # doors: white with a red edge band (2.5 cm) on both faces and red edge faces
    door = cls == "door"; mgd = (part == "mg_door") | (part == "mg_wdoor")
    de = door & ~mgd & (BD * px_m < 0.011)
    hp_, ha_ = wd_hinge(); Wq, Gq = mg_wells()[:2]
    for dp_, dn_, Mc, Q in (("mg_door", mg_rotv((0, -1.0, 0), -MG_RET), None, Gq),
                            ("mg_wdoor", _rot(ha_, math.radians(-WD_RET))[:3, :3] @ np.array((0, -1.0, 0)), _rot(ha_, math.radians(WD_RET), hp_), Wq)):
        k = part == dp_
        if not k.any(): continue
        de |= k & (np.abs(N @ dn_) < 0.5)                    # edge faces of the main-gear doors
        Pc = mg_rot(P[k], MG_RET) if Mc is None else P[k] @ Mc[:3, :3].T + Mc[:3, 3]     # the door closed, flush in the skin
        q2 = np.c_[Pc[:, 0], ZN - Pc[:, 2]]; dmin = np.full(len(q2), np.inf)
        for i in range(len(Q)):                              # plan distance to the door outline: a clean, even band
            a, b = Q[i], Q[(i + 1) % len(Q)]; t = np.clip(((q2 - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            dmin = np.minimum(dmin, np.linalg.norm(q2 - (a + t[:, None] * (b - a)), axis=1))
        sub = np.zeros(len(part), bool); sub[np.where(k)[0][dmin < 0.004 + 0.016]] = True; de |= sub
    bc[de] = RED
    # gear, wheels, hardware
    tyre = cls == "tyre"; bc[tyre] = srgb(26, 26, 27); rough[tyre] = 0.88
    for c_, col, r_, m_ in (("steel", STEEL, 0.42, 1.0), ("chrome", srgb(200, 200, 202), 0.10, 1.0), ("metal", srgb(155, 152, 148), 0.38, 1.0),
                            ("dark", srgb(40, 40, 41), 0.7, 0.0), ("black", srgb(24, 24, 25), 0.65, 0.0), ("seat", srgb(64, 66, 54), 0.75, 0.0),
                            ("hot", srgb(52, 44, 38), 0.72, 0.6), ("radome", srgb(36, 36, 37), 0.62, 0.0)):
        sel = cls == c_; bc[sel] = col; rough[sel] = r_; metal[sel] = m_
    # cockpit shell: dark gull grey tub
    ck = np.char.startswith(part, "ck_"); bc[ck & (cls == "dark")] = srgb(62, 64, 66)
    # face-curtain handle: yellow / black stripes
    hd = cls == "handle"; st_ = np.mod((x + y + z) / 0.025, 1.0) < 0.5
    bc[hd] = np.where(st_[hd, None], srgb(220, 180, 30), srgb(25, 25, 25)); rough[hd] = 0.5
    # tailhook: black / white bands (10 cm)
    hk = part == "hook_shank"; band = np.mod((s - HOOK_S[0]) / 0.10, 1.0) < 0.5
    bc[hk] = np.where(band[hk, None], srgb(232, 232, 228), srgb(28, 28, 28)); metal[hk] = 0; rough[hk] = 0.4
    nz_ = cls == "nozzle"
    rr = np.hypot(x - ENG_X * np.sign(x), y - ENG_Y); inner = (nx * (x - ENG_X * np.sign(x)) + ny * (y - ENG_Y)) < 0
    t_ = np.clip((s - S_NOZ) / (S_EXIT - S_NOZ), 0, 1)
    # A11: petals, shroud lip and actuator ring are one dark heat-stained steel (faint blue toward the exit), every face
    pet = srgb(100, 101, 104) * (1 - 0.2 * t_[:, None]) + srgb(88, 92, 106) * 0.2 * t_[:, None]
    pet = pet * (0.95 + 0.05 * fbm(P, 1 / 0.05, 2, 41, aniso=(1, 1, 0.2)))[:, None]
    bc[nz_] = pet[nz_]; metal[nz_] = 0.65; rough[nz_] = 0.42 + 0.08 * t_[nz_]
    bc[nz_ & inner] = srgb(56, 56, 58); rough[nz_ & inner] = 0.6
    # ---------------- panel lines, fasteners, rivets (height in mm; grooves negative)
    wl = max(0.0016, 0.42 * px_m)
    groove = np.zeros(n); fast = np.zeros(n); riv = np.zeros(n)
    body_l = bodyp & (part != "radome")
    side = body_l & (np.abs(nx) > 0.45); top = body_l & (ny > 0.55); bot = body_l & (ny < -0.55)
    for fs in FR_S:
        g = _line(s - fs, wl) * body_l; groove = np.maximum(groove, g)
        for off in (-0.012, 0.012):
            tt = y + np.abs(x); ph = (np.mod(tt / 0.035, 1.0) - 0.5) * 0.035
            riv = np.maximum(riv, np.exp(-((s - fs - off) ** 2 + ph ** 2) / (2 * 0.0026 ** 2)) * body_l)
    for yl in (Y_TI, 1.93):
        g = _line(y - yl, wl) * side * (s > S_LIP + 0.5) * (s < (S_EXIT + 0.15 if yl == Y_TI else S_CAN)); groove = np.maximum(groove, g)
    # A10: panel lines on the bare-metal boundaries (keel strip edges and front frame, boom heat-shield edge and aft frame)
    nbg = body_l & ~np.isin(part, ["beacon_base", "uhf_blade", "belly"])
    ks = nbg & (s > S_CAN - 0.30 - 0.01) & (s < S_CAN + 0.10) & (y < Y_TI)
    groove = np.maximum(groove, _line(np.abs(x) - KEEL_X, wl) * ks)
    groove = np.maximum(groove, _line(s - (S_CAN - 0.30), wl) * ks * (np.abs(x) < KEEL_X + 0.01))
    yb_ = stv(TB_YB, s); bs = nbg & (s >= S_EXIT + 0.15) & (s < ST_LE0 + 0.25 + 0.01)
    groove = np.maximum(groove, _line(y - (yb_ + 0.12), wl) * bs)
    groove = np.maximum(groove, _line(s - (ST_LE0 + 0.25), wl) * bs * (y < yb_ + 0.13))
    for (a0, a1, b0, b1) in DOORS_SIDE:
        g, f, _ = _door_rect(a0, a1, b0, b1, s, y, wl); groove = np.maximum(groove, g * side); fast = np.maximum(fast, f * side)
    for (a0, a1, hw) in DOORS_TOP:
        g, f, _ = _door_rect(a0, a1, -hw, hw, s, x, wl); groove = np.maximum(groove, g * top); fast = np.maximum(fast, f * top)
    for (a0, a1, b0, b1) in DOORS_BOT:
        g, f, _ = _door_rect(a0, a1, b0, b1, s, np.abs(x), wl); groove = np.maximum(groove, g * bot); fast = np.maximum(fast, f * bot)
    # wings / tails: spar and rib lines with rivet rows
    sp_, u_ = np.zeros(n), np.zeros(n)
    for prt in set(part[lift].tolist()):
        sel = part == prt; a_, b_ = _wing_uv(P[sel], prt); sp_[sel] = a_; u_[sel] = b_
    chord = np.where(wing, W_LE(np.where(wing, x, 1.5)) - W_TE(np.where(wing, x, 1.5)), 3.0)
    lines = []
    lines += [(wing & (sp_ > 0.95) & (sp_ < X_FOLD), "u", u) for u in (0.33, 0.56)]
    lines += [(wing & (u_ > LEF_U) & (u_ < TEF_U), "x", xx) for xx in (1.62, 2.38, 3.15)]
    lines += [(owing, "u", 0.46), (owing & (u_ > OLEF_U), "x", 4.98)]
    lines += [(stab, "u", 0.30), (stab, "x", 0.95), (fin & (u_ < 0.77), "u", 0.28), (fin & (u_ < 0.77), "u", 0.55), (fin, "x", 3.35), (fin, "x", 4.20)]
    for sel, kind, v in lines:
        if kind == "u":
            d = (u_ - v) * np.where(wing, chord, np.where(owing, OW_LE(np.where(owing, sp_, 4.5)) - OW_TE(np.where(owing, sp_, 4.5)), 2.2))
            ph = np.mod(sp_ / 0.03, 1.0) - 0.5
        else:
            d = sp_ - v; ph = np.mod(u_ * 4.0 / 0.03, 1.0) - 0.5
        groove = np.maximum(groove, _line(d, wl) * sel)
        for off in (-0.011, 0.011):
            riv = np.maximum(riv, np.exp(-((d - off) ** 2 + (ph * 0.03) ** 2) / (2 * 0.0025 ** 2)) * sel)
    # walkway outline (black, 2.5 cm) on the upper inner wing next to the trunk
    wk = wing & (ny > 0.2)
    wd = _rect_dist(sp_, u_ * 6.0, 1.30, 2.05, 0.18 * 6.0, 0.62 * 6.0, 0.02)
    wkl = wk & (np.abs(wd + 0.0125) < 0.0125)
    bc[wkl] = BLACK; rough[wkl] = 0.8
    wkin = wk & (wd < -0.025)
    bc[wkin] = bc[wkin] * 0.93; rough[wkin] = 0.62; hgt[wkin] += 0.15 * fine[wkin]
    # splitter-plate / ramp bleed perforations (aft of the lip)
    spl = part == "splitter"
    rough[spl] = 0.40                                         # fuselage-coloured plate (same paint as the skin)
    hp = (np.mod(s / 0.03, 1.0) - 0.5) ** 2 + (np.mod(y / 0.03 + 0.5 * (np.floor(s / 0.03) % 2), 1.0) - 0.5) ** 2
    holes = spl & (hp < 0.05) & (s > S_SPLIT - LIP_RAKE * (y - 1.89) + 0.10)   # bleed-hole field (plain strip at the edge)
    bc[holes] *= 0.55; occ[holes] *= 0.5; hgt[holes] -= 0.8
    # ---------------- wear
    # kept light: a clean, glossy Navy finish (faint panel-line wash, a little belly and exhaust staining)
    grime = np.clip(0.5 + 0.5 * low, 0, 1) * 0.018 + np.clip(mid, 0, 1) * 0.010
    streak = np.clip(fbm(P, 1 / 0.6, 3, 51, aniso=(1.0, 0.25, 4.0)), 0, 1) * (np.abs(ny) < 0.7) * 0.015
    belly_dirt = np.clip((1.65 - y) / 0.5, 0, 1) * (ny < 0.2) * bodyp * (0.015 + 0.03 * np.clip(fbm(P, 1 / 0.4, 3, 52, aniso=(1, 1, 0.3)), 0, 1))
    soot = np.clip((s - S_NOZ + 0.3) / 1.4, 0, 1) * (bodyp | stab) * np.clip(0.5 * fbm(P, 1 / 0.4, 3, 53, aniso=(6, 6, 0.06)) + 0.38, 0, 1) * 0.14   # A10: streaks aft, no blotches
    soot *= ~stab
    dirt = np.clip(grime + streak + belly_dirt + soot + 0.18 * groove, 0, 0.5) * (~np.isin(cls, ["tyre", "chrome", "dark", "black", "intake", "radome"]))
    bc = bc * (1 - dirt[:, None]) + srgb(56, 56, 55) * dirt[:, None]
    rough = np.clip(rough + 0.15 * dirt, 0, 1)
    # touch-up patches on the grey (fresher, slightly bluer)
    tp = vnoise(P, 1 / 0.45, 61) > 0.72
    tu = tp & (bc.mean(1) > 0.45) & paint & ~wh & ~hot
    bc[tu] = bc[tu] * 0.96 + srgb(150, 156, 158) * 0.04; rough[tu] -= 0.05
    # faint leading-edge erosion (the radome stays a clean satin black)
    le = lift & (u_ < 0.025)
    ero = le & (fine > 0.45)
    bc[ero] = bc[ero] * 0.88 + srgb(170, 172, 172) * 0.12; rough[ero] += 0.08
    # ---------------- maps
    hgt += -1.1 * groove + 0.45 * riv * (~lift | True) - 0.35 * fast + 0.06 * fine
    hgt[np.isin(cls, ["tyre"])] += 0.2 * fine[np.isin(cls, ["tyre"])]
    occ *= 1 - 0.45 * groove - 0.25 * fast
    # contact shadow where the wing meets the trunk, and under the splitter gap
    xo_ = stv(DT_XO, s, 1)
    wr = (bodyp & (np.abs(y - Y_W) < 0.3) & (x > xo_ - 0.1) & (s > 6.6) & (s < 12.9)); occ[wr] *= 1 - 0.35 * np.exp(-np.abs(y[wr] - Y_W) / 0.07)
    wr2 = (wing & (x < xo_ + 0.35)); occ[wr2] *= 1 - 0.3 * np.exp(-(x[wr2] - xo_[wr2]) / 0.1)
    sg = bodyp & (s > S_SPLIT) & (s < S_LIP + 0.65) & (x > 0.5) & (x < 0.66) & (y > 1.25) & (y < 2.55); occ[sg] *= 0.6
    wl_ = np.isin(part, ["nosewell", "sbrake_well"]); occ[wl_] *= 0.55
    def img(v, ch=3):
        a = np.zeros((EXT_H, EXT_W, ch), np.float32); a[idx] = v.reshape(n, ch); return _dilate(a, valid, 6)
    BC = img(np.clip(bc, 0, 1))
    ORM = img(np.c_[np.clip(occ, 0, 1), np.clip(rough, 0.04, 1), np.clip(metal, 0, 1)])
    Hm = np.zeros((EXT_H, EXT_W), np.float32); Hm[idx] = hgt
    NM = _nmap_from_height(Hm, valid, ISL, px_m * 1000.0)
    NM = _dilate(NM.astype(np.float32), valid, 6)
    TX["bake"] = dict(FP=FP, FN=FN, PID=PID, ISL=ISL)
    BCL, BCR = bake_markings(BC)
    return [save(out, "T_F4_Ext_BC.jpg", BCL, q=90), save(out, "T_F4_Ext_BC_R.jpg", BCR, q=90), save(out, "T_F4_Ext_N.jpg", NM, q=92),
            save(out, "T_F4_Ext_ORM.jpg", ORM, q=90)]


# =================================================================== break caps (crash system)
# The game throws off the outer wing panels, the stabilators, the fin (with the rudder), the radome (with the pitot) and the
# tail cone (with the drag-chute door). Each part is already its own node pivoted on its joint; every joint gets two closed
# torn caps, BreakCap_<Part>_Body (stays) and BreakCap_<Part>_Part (rides the part), hidden by default (node extras
# {"hidden": true, "break_cap": "<Part>", "side": "Body"|"Part"}) and buried inside the intact skin.
BREAK_PARTS = ("OuterWing_L", "OuterWing_R", "Stabilator_L", "Stabilator_R", "Fin", "Radome", "TailCone")
CAP_BODY_PARENT = {"Stabilator_L": "Stabilator", "Stabilator_R": "Stabilator"}

def _cap_mesh(loop, nrm, jag_dir, seed, q, inset=0.006, th=0.010, jag=(0.006, 0.05)):
    """Torn closed cap on a joint loop: jagged teeth toward jag_dir (+nrm or -nrm), flat back face th behind. Unwelded
    triangles; torn and back faces shade with the single joint normal, side walls with flat facet normals."""
    L = np.asarray(loop, float); n = np.asarray(nrm, float); n = n / np.linalg.norm(n)
    c = L.mean(0)
    d = L - c; d -= np.outer(d @ n, n); dl = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    L = L - d / dl * inset
    rng = np.random.default_rng(seed); k = len(L)
    h = jag[0] + (jag[1] - jag[0]) * rng.random(k) ** 1.8; h[::2] *= 0.35
    js = float(np.sign(jag_dir)); fwd = js * n
    outer = L + np.outer(h, fwd)
    mid = c + (L - c) * 0.55 + np.outer(0.4 * h[::-1] + 0.008, fwd)
    cen = c + fwd * 0.02
    back = L - fwd * th; bc = c - fwd * th
    T = []   # (a, b, c, wanted direction)
    for i in range(k):
        j = (i + 1) % k
        T += [(outer[i], outer[j], mid[j], fwd), (outer[i], mid[j], mid[i], fwd), (mid[i], mid[j], cen, fwd), (back[i], back[j], bc, -fwd)]
        rad = 0.5 * (d[i] / dl[i] + d[j] / dl[j])
        T += [(back[i], back[j], outer[j], rad), (back[i], outer[j], outer[i], rad)]
    P = np.array([[a, b_, c_] for a, b_, c_, w in T]); W = np.array([w for *_, w in T])
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = np.einsum("ij,ij->i", fn, W) < 0
    P[flip] = P[flip][:, ::-1]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); fl = np.linalg.norm(fn, axis=1, keepdims=True)
    ok = fl[:, 0] > 1e-12; P = P[ok]; fn = fn[ok] / fl[ok]; W = W[ok]
    # shading normals: the torn face and the back face each carry ONE normal (the joint-plane normal), so the fan of
    # jagged facets cannot shade as a starburst; only the thin side walls keep their own flat facet normals
    face = np.abs(W @ n) > 0.99
    fn[face] = np.sign(W[face] @ n)[:, None] * n[None, :]
    V = P.reshape(-1, 3); N_ = np.repeat(fn, 3, axis=0)
    return Mesh(V, N_, np.zeros((len(V), 2)), np.arange(len(V)).reshape(-1, 3), "M_F4_BreakCap")

def _wing_loop(surf, x, n, M=None):
    us = useq(0, 1, n)
    L = np.r_[surf.f(np.full(n, x), us, np.ones(n)), surf.f(np.full(n - 2, x), us[1:-1][::-1], -np.ones(n - 2))]
    return (np.c_[L, np.ones(len(L))] @ M.T)[:, :3] if M is not None else L

def break_pivots():
    pv = {"Radome": (0.0, float(radome_yc(S_RADOME)), float(Z(S_RADOME)))}
    c = core_params(S_TC); pv["TailCone"] = (0.0, 0.5 * (c["yb"] + c["ys"] + c["hu"]), float(Z(S_TC)))
    pv["Fin"] = (0.0, float(_spine_y(14.8)), float(Z(14.8)))
    uf = (float(Z(10.05)) - float(W_LE(X_FOLD))) / float(W_TE(X_FOLD) - W_LE(X_FOLD))
    pf = _surf_pt(INNER, X_FOLD, uf, 1); pv["OuterWing_L"] = (X_FOLD, float(pf[1]), float(pf[2]))
    pv["Stabilator_L"] = (X_STAB_ROOT, Y_SPINDLE, float(Z(S_SPINDLE)))
    return pv

def _spine_y(s):
    p = core_params(s); return p["ys"] + p["hu"]

def break_caps(q):
    if q >= 3: return []
    n = Lq(q, 20, 12, 6)
    out = []
    def put(m, part, side):
        nd = f"BreakCap_{part}_{side}"; m.node = nd
        m.extras = {"hidden": True, "break_cap": part, "side": side}
        out.append(m)
    # radome joint (plane z = Z(2.05), part ahead)
    nl, nu = (n // 2) | 1, (n // 2) | 1
    L = np.c_[core_section(S_RADOME + 0.01, nl, nu), np.full(nl + nu, float(Z(S_RADOME)))]
    put(_cap_mesh(L + (0, 0, -0.006), (0, 0, 1), +1, 11, q), "Radome", "Body")
    put(_cap_mesh(L + (0, 0, 0.006), (0, 0, 1), -1, 12, q), "Radome", "Part")
    # tail cone joint (part aft)
    L = np.c_[core_section(S_TC, nl, nu), np.full(nl + nu, float(Z(S_TC)))]
    put(_cap_mesh(L + (0, 0, 0.006), (0, 0, -1), +1, 13, q), "TailCone", "Body")
    put(_cap_mesh(L + (0, 0, -0.006), (0, 0, -1), -1, 14, q), "TailCone", "Part")
    # fin: root airfoil draped on the spine
    yy = np.array([0.0])
    # A10: the loop is the fin section 0.2 m above the spine (shorter, set back from the swept leading edge, thinner),
    # draped 5 cm above the spine: both caps and their teeth stay inside the intact fin skin (they showed as a dark sliver
    # at the leading-edge root in renderers that ignore extras.hidden)
    L = _wing_loop(FIN, 3.17 + 0.20, n)
    L[:, 0] *= 0.90; zc = 0.5 * (L[:, 2].min() + L[:, 2].max()); L[:, 2] = zc + (L[:, 2] - zc) * 0.96
    sL = ZN - L[:, 2]; L[:, 1] = np.array([_spine_y(v) for v in sL]) + 0.05
    put(_cap_mesh(L, (0, 1, 0), +1, 15, q), "Fin", "Body")
    put(_cap_mesh(L + (0, 0.02, 0), (0, 1, 0), -1, 16, q, th=0.008), "Fin", "Part")
    # outer wings at the fold (part outboard), stabilators at the root
    for sd, sx in (("L", 1), ("R", -1)):
        Lb = _wing_loop(INNER, X_FOLD - 0.008, n); Lp = _wing_loop(OUTER_FLAT, X_FOLD + 0.012, n, M_DIH)
        mb = _cap_mesh(Lb, (1, 0, 0), +1, 17, q); mp = _cap_mesh(Lp, (1, 0, 0), -1, 18, q)
        Ls = _wing_loop(STAB_FLAT, 0.0, n, M_ANH); Ls2 = _wing_loop(STAB_FLAT, 0.03, n, M_ANH)
        ms = _cap_mesh(Ls, (1, 0, 0), +1, 19, q); ms2 = _cap_mesh(Ls2, (1, 0, 0), -1, 20, q)
        for m, part, side in ((mb, f"OuterWing_{sd}", "Body"), (mp, f"OuterWing_{sd}", "Part"), (ms, f"Stabilator_{sd}", "Body"), (ms2, f"Stabilator_{sd}", "Part")):
            put(m if sx > 0 else mirror_mesh(m), part, side)
    pv = break_pivots()
    for k in list(pv):
        mk = mirror_name(k)
        if mk != k: pv[mk] = (-pv[k][0], pv[k][1], pv[k][2])
    for m in out: m.pivot = pv[m.extras["break_cap"]]
    return out

BREAK_PARENTS = {**{f"BreakCap_{k}_Part": k for k in BREAK_PARTS}, **{f"BreakCap_{k}_Body": v for k, v in CAP_BODY_PARENT.items()}}


# =================================================================== convex-hull colliders
# None spans a moving or breakable joint: the radome, tail cone, canopies, outer panels, stabilators, fin and gear legs /
# wheels each have their own hulls tagged with their node (written under that node's holder).
def _hsub(P, k=260):
    P = np.unique(np.round(P, 4), axis=0)
    return P[np.linspace(0, len(P) - 1, k).astype(int)] if len(P) > k else P

def _h(P, node=None):
    if P is None or len(P) < 4: return None
    h = chull(_hsub(P)); h.node = node; return h

def phantom_hulls():
    src = build_parts(2)
    def pts(pred, mir=False):
        L = [it.m.P for it in src if pred(it)]
        if not L: return None
        P = np.vstack(L)
        return P * (-1, 1, 1) if mir else P
    H = []
    # fuselage core segments (upper arch clipped at the sill under the canopies)
    def core_pts(s0, s1, clip_sill=False):
        out = []
        for s in np.linspace(s0, s1, 7):
            sec = core_section(s, 13, 11)
            if clip_sill: sec = sec[sec[:, 1] <= core_params(s)["ys"] + 0.005]
            out += [(x, y, float(Z(s))) for x, y in sec]
        return np.array(out)
    H.append(_h(core_pts(S_RADOME + 0.002, S_WS0)))
    H.append(_h(core_pts(S_WS0, S_CR1, clip_sill=True)))
    for (a, b) in ((S_CR1, 9.5), (9.5, 12.5), (12.5, S_TC - 0.002)):
        H.append(_h(core_pts(a, b)))
    H.append(_h(core_pts(S_TC + 0.002, S_TAIL), "TailCone"))
    H.append(_h(pts(lambda it: it.node == "Radome"), "Radome"))
    # windscreen and canopies
    H.append(_h(pts(lambda it: it.part in ("canopy_ws",) or it.part in ("cf_base", "cf_bow", "cf_post")), None))
    for nd in ("Canopy_Front", "Canopy_Rear"):
        P = pts(lambda it, nd=nd: it.node == nd); H.append(_h(np.vstack([P, P * (-1, 1, 1)]), nd))
    # intake trunks / engine shrouds, both sides
    for mir in (False, True):
        for (a, b) in ((S_SPLIT - 0.4, 8.6), (8.6, 12.4), (12.4, S_NOZ)):
            def duct_pts(a=a, b=b):
                out = []
                for s in np.linspace(max(a, S_LIP), b, 6):
                    xi, xo, y0, y1, r = duct_params(s)
                    out += [(x, y, float(Z(s))) for x, y in rr_loop(xi, xo, y0, y1, r, 2, 3)]
                return np.array(out)
            P = duct_pts()
            if a < S_LIP:
                sp = pts(lambda it: it.part == "splitter"); P = np.vstack([P, sp])
            H.append(_h(P * (-1, 1, 1) if mir else P))
        P = pts(lambda it: it.node is not None and it.node.startswith("Nozzle_L"), mir)
        H.append(_h(P, "Nozzle_R" if mir else "Nozzle_L"))
    # wings (inner box with its fixed surfaces and moving surfaces in neutral), outer panels, stabilators, fin
    for mir, sd in ((False, "L"), (True, "R")):
        H.append(_h(pts(lambda it: it.part in WING_PARTS or it.part in ("pylon_pad",), mir)))
        H.append(_h(pts(lambda it: it.part in OWING_PARTS, mir), "OuterWing_" + sd))
        H.append(_h(pts(lambda it: it.part in STAB_PARTS, mir), "Stabilator_" + sd))
    P = pts(lambda it: it.part in FIN_PARTS); H.append(_h(np.vstack([P, P * (-1, 1, 1)]), "Fin"))
    # landing gear: legs and wheels
    for mir, sd in ((False, "L"), (True, "R")):
        H.append(_h(pts(lambda it: it.node == "MainGear_L" and it.part.startswith("mg_") and it.part not in ("mg_act", "mg_actrod", "mg_brace"), mir), "MainGear_" + sd))
        H.append(_h(pts(lambda it: it.node == "MainWheel_L", mir), "MainWheel_" + sd))
        H.append(_h(pts(lambda it: it.node == "MainLegDoor_L", mir), "MainLegDoor_" + sd))
        H.append(_h(pts(lambda it: it.node == "MainWellDoor_L", mir), "MainWellDoor_" + sd))
    H.append(_h(pts(lambda it: it.node == "NoseGear" and it.part in ("ng_cyl", "ng_trun")), "NoseGear"))
    H.append(_h(pts(lambda it: it.node == "NoseSteer" and it.part not in ("lens_taxi",)), "NoseSteer"))
    H.append(_h(pts(lambda it: it.node == "NoseStrut"), "NoseStrut"))
    P = pts(lambda it: it.node == "NoseWheels"); H.append(_h(P, "NoseWheels"))
    H.append(_h(pts(lambda it: it.node == "Tailhook"), "Tailhook"))
    return [h for h in H if h is not None]


# =================================================================== decals (asymmetric markings and stencils)
# Each decal is a grid projected along a direction onto the LOD's own skin (0.4-1.5 mm proud), cut where it misses,
# textured from one 2048 RGBA atlas (T_F4_Decal_BC.png, alpha-masked). Invented markings: modex 107, tail code "KZ" in a
# black cat-head badge, VF-269 above NAVY, BuNo 147967, an orange-yellow lightning flash with a thin black border along the
# spine deck and up the fin leading edge; none match a 1962 F4H-1 / F-4B unit or aircraft. Placement follows a 1962 broadside photo: NAVY above the wing trailing edge,
# star-and-bar just aft of the intake lip, modex on the nose and the fin tip, BuNo block on the boom under the fin.
MODEX, TAILCODE, BUNO, SQUADRON = "107", "KZ", "147967", "VF-269"
DEC_W = DEC_H = 2048
NAVY_BLUE = (24, 38, 88); FLASH = (240, 168, 24); INS_RED = (176, 30, 36); DEC_BLACK = (22, 22, 24); DEC_WHITE = (238, 238, 232); YELLOW = (236, 190, 40)

def _rgba(L, col, a=1.0):
    out = np.zeros(L.shape + (4,), np.float32); out[..., :3] = np.array(col, np.float32) / 255.0; out[..., 3] = L * a; return out

def _txt(lines, col, px=96, font=None, track=0):
    from ext.aircraft import FONT
    return _rgba(_text_img(lines, px, track, font or FONT), col)

def _pil(w, h, draw):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im); draw(d, w, h)
    return np.asarray(im, np.float32) / 255.0

def _star(d, cx, cy, r, fill):
    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.382; a = -math.pi / 2 + k * math.pi / 5
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)

FL_K = 150.0                                   # marking art px per metre
EMB_W, EMB_H = 1.50, 1.45                      # fin badge size, metres
FL_BOX = (6.70, 13.16, -0.12, 0.72)              # spine flash: s0, s1, v0, v1 (slope coordinates)              # spine flash box: s0, s1, y0, y1 (port side, nose left)
FF_BOX = (12.40, 15.40, 3.10, 4.35)             # fin flash box

def _pil_aa(w, h, draw, k, ss=4):
    """Draw at ss x resolution and box-filter down with premultiplied alpha (crisp, anti-aliased, no dark fringes)."""
    w, h = int(round(w)), int(round(h))
    big = _pil(w * ss, h * ss, lambda d, W, H: draw(d, W, H, k * ss))
    a = big[..., 3:4]; pm = np.concatenate([big[..., :3] * a, a], -1)
    sm = pm.reshape(h, ss, w, ss, 4).mean((1, 3))
    out = sm.copy(); out[..., :3] = sm[..., :3] / np.maximum(sm[..., 3:4], 1e-6)
    return out

def _outlined(d, pts, col, bw, edge=None):
    """Filled polygon with a border of width bw (pixels; black unless edge is given), drawn as the polygon in the border
    colour and an inset fill."""
    d.polygon(pts, fill=(DEC_BLACK if edge is None else edge) + (255,))
    P = np.array(pts, float); n = len(P)
    sgn = np.sign(sum(P[i, 0] * P[(i + 1) % n, 1] - P[(i + 1) % n, 0] * P[i, 1] for i in range(n)))
    lines = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]; e = (b - a) / (np.linalg.norm(b - a) + 1e-9); nrm = np.array((-e[1], e[0])) * sgn
        lines.append((a + nrm * bw, e))
    Q = []
    for i in range(n):
        (p1, e1), (p2, e2) = lines[i - 1], lines[i]
        M = np.array([e1, -e2]).T
        try: t_ = np.linalg.solve(M, p2 - p1); Q.append(tuple(p1 + e1 * t_[0]))
        except np.linalg.LinAlgError: Q.append(tuple(p2))
    d.polygon(Q, fill=tuple(col) + (255,))

def _crop(img, pad=6):
    a = img[..., 3] > 0.02; ys, xs = np.nonzero(a)
    return img[max(ys.min() - pad, 0):ys.max() + pad + 1, max(xs.min() - pad, 0):xs.max() + pad + 1].copy()

def _art():
    """name -> RGBA image (float). Sizes are pixels; the projection size is set per placement."""
    A = {}
    A["insignia"] = _insignia(256)
    A["modex"] = _crop(_txt([MODEX], DEC_BLACK, 160, track=6))
    A["navy"] = _crop(_txt(["NAVY"], DEC_BLACK, 150, track=14))
    A["bunoblock"] = _crop(_txt(["NAVY", "F-4B", "BUNO " + BUNO], DEC_BLACK, 40))
    A["nostep"] = _txt(["NO STEP"], DEC_BLACK, 48, track=2)
    A["danger"] = _txt(["DANGER", "JET INTAKE"], INS_RED, 48)
    A["jp5"] = _pil(96, 128, lambda d, w, h: (d.ellipse([12, 4, 84, 76], outline=INS_RED + (255,), width=7),
                                              d.text((16, 84), "JP-5", fill=INS_RED + (255,), font=__import__("PIL.ImageFont", fromlist=["x"]).truetype(_font_path(), 30))))
    A["hoist"] = _pil(128, 128, lambda d, w, h: (d.polygon([(64, 8), (118, 92), (10, 92)], outline=DEC_BLACK + (255,), width=6),
                                                 d.text((22, 96), "HOIST", fill=DEC_BLACK + (255,), font=__import__("PIL.ImageFont", fromlist=["x"]).truetype(_font_path(), 26))))
    A["jack"] = _pil(128, 128, lambda d, w, h: (d.polygon([(64, 8), (118, 92), (10, 92)], fill=DEC_BLACK + (255,)),
                                                d.text((10, 96), "JACK PT", fill=DEC_BLACK + (255,), font=__import__("PIL.ImageFont", fromlist=["x"]).truetype(_font_path(), 24))))
    def eject(d, w, h):
        d.polygon([(w / 2, 6), (w - 8, h * 0.62), (8, h * 0.62)], fill=INS_RED + (255,))
        d.polygon([(w / 2, 26), (w - 30, h * 0.62 - 10), (30, h * 0.62 - 10)], fill=DEC_WHITE + (255,))
        from PIL import ImageFont; f = ImageFont.truetype(_font_path(), 20)
        d.text((w / 2, h * 0.47), "!", fill=INS_RED + (255,), font=ImageFont.truetype(_font_path(), 44), anchor="mm")
        d.text((w / 2, h * 0.73), "EJECTION", fill=INS_RED + (255,), font=f, anchor="mm"); d.text((w / 2, h * 0.88), "SEAT", fill=INS_RED + (255,), font=f, anchor="mm")
    A["eject"] = _pil(160, 180, eject)
    def rescue(d, w, h):
        from PIL import ImageFont
        d.polygon([(w / 2, 4), (w / 2 + 34, 44), (w / 2 + 12, 44), (w / 2 + 12, 120), (w / 2 - 12, 120), (w / 2 - 12, 44), (w / 2 - 34, 44)], fill=INS_RED + (255,))
        d.text((w / 2, 146), "RESCUE", fill=INS_RED + (255,), font=ImageFont.truetype(_font_path(), 30), anchor="mm")
        d.text((w / 2, 178), "CANOPY JETTISON", fill=DEC_BLACK + (255,), font=ImageFont.truetype(_font_path(), 14), anchor="mm")
        d.text((w / 2, 196), "PULL HANDLE", fill=DEC_BLACK + (255,), font=ImageFont.truetype(_font_path(), 14), anchor="mm")
    A["rescue"] = _pil(170, 210, rescue)
    def chevrons(d, w, h):
        n = 9; step = h / n
        for k in range(n):
            y0 = k * step
            col = INS_RED if k % 2 == 0 else DEC_WHITE
            d.polygon([(0, y0), (w / 2, y0 + step * 0.6), (w, y0), (w, y0 + step), (w / 2, y0 + step * 1.6), (0, y0 + step)], fill=col + (255,))
        d.rectangle([0, 0, 4, h], fill=INS_RED + (255,)); d.rectangle([w - 5, 0, w, h], fill=INS_RED + (255,))
    A["chevrons"] = _pil(64, 640, chevrons)
    def ramp(d, w, h):
        d.rectangle([3, 3, w - 4, h - 4], outline=INS_RED + (255,), width=6)
        from PIL import ImageFont; f = ImageFont.truetype(_font_path(), 22)
        d.text((w / 2, h * 0.5), "RAMP", fill=INS_RED + (255,), font=f, anchor="mm")
    A["ramp"] = _pil(128, 420, ramp)
    # Squadron markings, drawn as vector shapes at 4x and box-filtered (premultiplied) for clean anti-aliased edges.
    # Spine flash: an orange-yellow lightning lance with a thin black border on the upper fuselage deck (port view, nose
    # left; the starboard copy samples the same art mirrored). Coordinates: s (m aft of the radome tip) and v, the slope
    # distance from the flash centre line, metres.
    def flash(d, w, h, k):
        P = lambda s, v: ((s - FL_BOX[0]) * k, (FL_BOX[3] - v) * k)
        pts = [(6.80, 0.03), (10.40, 0.46), (10.00, 0.25), (13.10, 0.66), (13.10, 0.28), (10.15, -0.07), (10.55, 0.14), (7.00, -0.05)]
        _outlined(d, [P(*q) for q in pts], FLASH, 0.03 * k)
    A["flash"] = _pil_aa((FL_BOX[1] - FL_BOX[0]) * FL_K, (FL_BOX[3] - FL_BOX[2]) * FL_K, flash, FL_K)
    def finflash(d, w, h, k):
        P = lambda s, y: ((s - FF_BOX[0]) * k, (FF_BOX[3] - y) * k)
        le = lambda y: float(ZN - FN_LE(y))
        y0, y1 = 3.24, 4.28
        pts = [(le(y0) + 0.12, y0), (le(y1) + 0.10, y1), (le(y1 - 0.30) + 0.52, y1 - 0.30), (le(y0) + 0.60, y0)]
        _outlined(d, [P(*q) for q in pts], FLASH, 0.03 * k)
    A["finflash"] = _pil_aa((FF_BOX[1] - FF_BOX[0]) * FL_K, (FF_BOX[3] - FF_BOX[2]) * FL_K, finflash, FL_K)
    def emblem(d, w, h, k):
        # invented squadron badge in the period style (one bold graphic shape, like the spade badges of the day): a solid
        # black cat-head silhouette with two pointed ears and a thin white keyline, the tail code large and white inside
        from PIL import Image, ImageFont
        from ext.aircraft import FONT_N
        kl = 0.022 * k                                   # keyline width (2.2 cm)
        cx, cy, rx, ry, ex_ = 0.5 * w, 0.615 * h, 0.485 * w - kl, 0.37 * h - kl, 3.0
        def head(a):
            a = math.radians(a); c, s_ = math.cos(a), math.sin(a)
            return (cx + rx * sgnpow(c, 2 / ex_), cy - ry * sgnpow(s_, 2 / ex_))
        def ear(sg):
            a0, a1 = (22, 64) if sg > 0 else (116, 158)
            tip = (cx + sg * 0.43 * w, kl + 0.01 * h)
            b0, b1 = head(a0), head(a1)
            mid0 = (0.5 * (b0[0] + tip[0]) + sg * 0.012 * w, 0.5 * (b0[1] + tip[1]))     # slightly convex outer edge
            return [b0, mid0, tip, b1] if sg > 0 else [b0, tip, (0.5 * (b1[0] + tip[0]) - 0.012 * w, 0.5 * (b1[1] + tip[1])), b1]
        pts = [head(a) for a in np.linspace(-90, 22, 30)] + ear(1)[1:-1] + [head(a) for a in np.linspace(64, 116, 12)] \
            + ear(-1)[1:-1] + [head(a) for a in np.linspace(158, 270, 30)]
        _outlined(d, pts, DEC_BLACK, kl, edge=DEC_WHITE)
        # tail code: bold narrow letters, cap height 0.78 m, set condensed to fit the head
        f = ImageFont.truetype(FONT_N, int(1.3 * k))
        tmp = Image.new("RGBA", (int(3.0 * k), int(1.8 * k)), (0, 0, 0, 0))
        from PIL import ImageDraw
        ImageDraw.Draw(tmp).text((0.1 * k, 0.1 * k), TAILCODE, fill=DEC_WHITE + (255,), font=f)
        tmp = tmp.crop(tmp.getbbox())
        th_, tw_ = int(0.78 * k), int(min(1.08 * k, tmp.width * 0.78 * k / tmp.height))
        tmp = tmp.resize((tw_, th_), Image.LANCZOS)
        d._image.alpha_composite(tmp, (int(cx - tw_ / 2), int(cy + 0.02 * h - th_ / 2)))
    A["tailcode"] = _pil_aa(EMB_W * FL_K, EMB_H * FL_K, emblem, FL_K)
    A["tcwing"] = _crop(_txt([TAILCODE], DEC_BLACK, 200, track=10))
    A["vfsq"] = _crop(_txt([SQUADRON], DEC_BLACK, 70, track=4))
    return A

def _font_path():
    from ext.aircraft import FONT
    return FONT

def _wing_pt(x, u, up=True):
    return INNER.f(np.array([x]), np.array([u]), np.array([1 if up else -1]))[0]

def decal_specs():
    """(art, centre, dir, up, w, h, node, target parts, major)."""
    D = []
    def both(art, c, d, up, w, h, node, parts, major=False, mir_node=None, flip=False):
        """Port placement plus its starboard mirror; flip=True samples the art mirrored on starboard (directional art)."""
        D.append((art, c, d, up, w, h, node, parts, major))
        c2 = (-c[0], c[1], c[2]); d2 = (-d[0], d[1], d[2]); u2 = (-up[0], up[1], up[2])
        D.append((art + ("|m" if flip else ""), c2, d2, u2, w, h, mir_node if mir_node else mirror_name(node), parts, major))
    trunk = ("duct_fwd", "duct_mid", "duct_aft")
    A, _ = decal_cells(); hw = lambda nm, w: w * A[nm].shape[0] / A[nm].shape[1]     # height from width at the art's aspect
    X = 1.9                                         # grid plane ~0.5 m outboard of the skin (rays run 1 m either side of it)
    both("insignia", (X, 1.86, float(Z(5.40))), (-1, 0, 0), (0, 1, 0), 1.46, 0.73, None, trunk + ("fus_cockpit",), True)
    rk = np.array((0.0, 1.0, LIP_RAKE)); rk /= np.linalg.norm(rk)
    both("chevrons", (X, 1.85, float(Z(S_LIP + 0.16))), (-1, 0, 0), tuple(rk), 0.07, 0.95, None, trunk)
    both("danger", (X, 1.47, float(Z(S_LIP + 0.62))), (-1, 0, 0), (0, 1, 0), 0.30, 0.12, None, trunk)
    both("ramp", (0.95, 1.90, float(Z(0.5 * (S_SPLIT + S_LIP) + 0.05))), (-1, 0, 0), tuple(rk), 0.12, 0.40, None, ("splitter",))
    both("navy", (X, 2.13, float(Z(11.30))), (-1, 0, 0), (0, 1, 0), 2.20, hw("navy", 2.20), None, trunk + ("fus_aft", "fus_mid"), True)
    both("bunoblock", (1.0, 2.52, float(Z(14.55))), (-1, 0, 0), (0, 1, 0), 0.52, hw("bunoblock", 0.52), None, trunk + ("fus_aft",))
    both("modex", (1.0, 2.14, float(Z(2.27))), (-1, 0, 0), (0, 1, 0), hw("modex", 1) ** -1 * 0.34, 0.34, None, ("fus_nose", "fus_cockpit"), True)
    both("rescue", (1.0, 2.30, float(Z(3.20))), (-1, 0, 0), (0, 1, 0), 0.17, 0.21, None, ("fus_nose", "fus_cockpit"))
    for s_ in (SEAT_F + 0.05, SEAT_R - 0.05):
        both("eject", (1.2, 2.40, float(Z(s_))), (-1, 0, 0), (0, 1, 0), 0.12, 0.135, None, ("fus_cockpit",))
    fb = FL_BOX; ff = FF_BOX
    # the spine flash lies on the ~60 deg upper deck: project along the deck normal; art v = slope distance from the
    # deck line y 2.85 at s 7.5 (the art rises in v aft so it climbs toward the fin root as the body narrows)
    dn = np.array((-0.5, -0.866, 0.0)); un = np.array((-0.866, 0.5, 0.0))
    cf = np.array((1.17, 2.85, float(Z(0.5 * (fb[0] + fb[1]))))) - dn * 0.5 + un * 0.5 * (fb[2] + fb[3])
    both("flash", tuple(cf), tuple(dn), tuple(un), fb[1] - fb[0], fb[3] - fb[2], None, trunk + ("fus_cockpit", "fus_mid", "fus_aft"), True, flip=True)
    both("finflash", (1.0, 0.5 * (ff[2] + ff[3]), float(Z(0.5 * (ff[0] + ff[1])))), (-1, 0, 0), (0, 1, 0), ff[1] - ff[0], ff[3] - ff[2], "Fin",
         ("fin",), True, mir_node="Fin", flip=True)
    both("tailcode", (1.0, 3.66, float(Z(16.18))), (-1, 0, 0), (0, 1, 0), EMB_W, EMB_H, "Fin", ("fin",), True, mir_node="Fin")
    both("modex", (1.0, 4.50, float(Z(17.10))), (-1, 0, 0), (0, 1, 0), hw("modex", 1) ** -1 * 0.17, 0.17, "Fin", ("fin", "fin_te1", "fin_tip"), False, mir_node="Fin")
    both("vfsq", (X, 2.52, float(Z(11.40))), (-1, 0, 0), (0, 1, 0), hw("vfsq", 1) ** -1 * 0.19, 0.19, None, trunk + ("fus_aft", "fus_mid"), True)
    # wings: insignia upper port / lower starboard, tail code upper starboard, stencils
    s_ = lambda x, u: float(W_LE(x) + u * (W_TE(x) - W_LE(x)))
    D.append(("insignia", (3.30, 2.2, s_(3.30, 0.40)), (0, -1, 0), (0, 0, 1), 1.50, 0.75, None, WING_PARTS, True))
    D.append(("insignia", (-3.45, 1.0, s_(3.45, 0.40)), (0, 1, 0), (0, 0, 1), 1.30, 0.65, None, WING_PARTS, True))
    D.append(("tcwing", (-3.30, 2.2, s_(3.30, 0.40)), (0, -1, 0), (0, 0, 1), 0.90, hw("tcwing", 0.90), None, WING_PARTS, True))
    for x, u, node in ((1.95, 0.885, "Flap_L"), (3.45, 0.885, "Aileron_L"), (3.05, 0.065, "LEFlapIn_L"), (2.15, 0.40, None)):
        both("nostep", (x, 2.2, s_(x, u)), (0, -1, 0), (0, 0, 1), 0.36, 0.06, node, WING_PARTS)
    both("jp5", (2.55, 2.2, s_(2.55, 0.26)), (0, -1, 0), (0, 0, 1), 0.075, 0.10, None, WING_PARTS)
    both("jack", (2.55, 1.0, s_(2.55, 0.55)), (0, 1, 0), (0, 0, 1), 0.10, 0.10, None, WING_PARTS)
    D.append(("jp5", (0.0, 3.4, float(Z(9.2))), (0, -1, 0), (0, 0, 1), 0.075, 0.10, None, ("fus_mid",), False))
    for s0 in (8.4, 13.2):
        D.append(("hoist", (0.0, 3.4, float(Z(s0))), (0, -1, 0), (0, 0, 1), 0.10, 0.10, None, ("fus_mid", "fus_aft"), False))
    # stabilator NO STEP (upper surface, port; starboard mirrored)
    nup = (M_ANH[:3, :3] @ np.array((0.0, 1.0, 0.0)))
    c = (M_ANH @ np.r_[_surf_pt(STAB_FLAT, 1.0, 0.35, 1), 1])[:3] + nup * 0.3
    both("nostep", tuple(c), tuple(-nup), (0, 0, 1), 0.36, 0.06, "Stabilator_L", STAB_PARTS)
    return D

def _ray_tris(O, Dv, A, B, C):
    """Moller-Trumbore, rays (k) x triangles (m): nearest positive t per ray (inf if none) and the triangle index."""
    e1 = B - A; e2 = C - A
    p = np.cross(Dv[:, None, :], e2[None]); det = np.einsum("kmi,mi->km", p, e1)
    ok = np.abs(det) > 1e-12; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    tv = O[:, None, :] - A[None]
    u = np.einsum("kmi,kmi->km", tv, p) * inv
    qv = np.cross(tv, e1[None]); v = np.einsum("ki,kmi->km", Dv, qv) * inv
    t = np.einsum("kmi,mi->km", qv, e2) * inv
    hit = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)
    t = np.where(hit, t, np.inf); j = t.argmin(1)
    return t[np.arange(len(O)), j], j, u[np.arange(len(O)), j], v[np.arange(len(O)), j]

def _scene(q):
    key = ("scene", q)
    if key in TX: return TX[key]
    out = []
    for it in build_parts(q):
        if it.mat != "ext": continue
        out.append((it.part, it.m.P, it.m.N, it.m.I))
        if it.mirror:
            mm = mirror_mesh(it.m); out.append((it.part, mm.P, mm.N, mm.I))
    TX[key] = out
    return out

def decal_cells():
    if "dcells" in TX: return TX["dcells"]
    A = _art(); cells = {}; x = y = rowh = 0; pad = 4
    TX["dcells"] = (A, cells)
    for nm in sorted(A, key=lambda k: -A[k].shape[0]):
        h, w = A[nm].shape[:2]
        if x + w + pad > DEC_W: x = 0; y += rowh + pad; rowh = 0
        cells[nm] = (x + pad // 2, y + pad // 2, w, h); x += w + pad; rowh = max(rowh, h)
    assert y + rowh <= DEC_H, "decal atlas overflow"
    TX["dcells"] = (A, cells)
    return A, cells

# =================================================================== markings painted into the base colour
# No decal geometry: every marking is composited into the exterior base-colour texture, so nothing sits coplanar over the
# skin (no depth fighting at any near/far range). Mirrored parts share UVs with their port originals, so the starboard copies
# use their own base colour (M_F4_Exterior_R, T_F4_Ext_BC_R) with the same normal / ORM maps. Base colour 4096 (2x the
# ORM / normal atlas, same UVs): ~266 px/m on the skin.
EXT_BC_W = 4096

def _bilin(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1); y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy

def _grow(img, valid, iters):
    """Push values of valid texels into their invalid neighbours (island padding; nothing beyond)."""
    img = img.copy(); v = valid.copy()
    for _ in range(iters):
        acc = np.zeros_like(img); c = np.zeros(v.shape, np.float32)
        for ax in (0, 1):
            for sh in (1, -1):
                vs = np.roll(v, sh, ax); acc += np.where(vs[..., None], np.roll(img, sh, ax), 0); c += vs
        new = (~v) & (c > 0)
        img[new] = acc[new] / c[new][:, None]; v = v | new
    return img

def bake_markings(BC2):
    W = EXT_BC_W; k = W / EXT_W
    lay = layout(); items = [c["item"] for c in lay["canon"]]
    FP, FN, PID, _ = _raster(items, W, W, sc=k)
    valid = PID >= 0
    BC4 = np.zeros((W, W, 3), np.float32)
    xs = (np.arange(W) + 0.5) / k - 0.5
    for r0 in range(0, W, 512):
        yy, xx = np.meshgrid((np.arange(r0, r0 + 512) + 0.5) / k - 0.5, xs, indexing="ij")
        BC4[r0:r0 + 512] = _bilin(BC2, xx.ravel(), yy.ravel()).reshape(512, W, 3)
    idx = np.nonzero(valid); n = len(idx[0])
    P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); pid = PID[idx]
    del FP, FN
    part = np.array([it.part for it in items])[pid]; mir = np.array([bool(it.mirror) for it in items])[pid]
    A, _ = decal_cells()
    APM = {nm: np.concatenate([a[..., :3] * a[..., 3:4], a[..., 3:4]], 2) for nm, a in A.items()}    # premultiplied
    base = BC4[idx].astype(np.float64)
    res = []
    M = np.array((-1.0, 1.0, 1.0))
    for Pd, Nd, dom in ((P, N, np.ones(n, bool)), (P * M, N * M, mir)):
        out = base.copy()
        for art, c, d, up, w, h, node, parts, major in decal_specs():
            nm = art.split("|")[0]; flip = art.endswith("|m")
            c = np.array(c, float); d = np.array(d, float); d /= np.linalg.norm(d)
            r = np.cross(d, up); r /= np.linalg.norm(r); u = np.cross(r, d)
            ii = np.nonzero(dom & np.isin(part, list(parts)))[0]
            Q = Pd[ii] - c; a = Q @ r; b = Q @ u; t = Q @ d; cn = Nd[ii] @ -d
            ok = (np.abs(a) < w / 2) & (np.abs(b) < h / 2) & (np.abs(t) < 1.0) & (cn > 0.05)
            ii, a, b, t, cn = ii[ok], a[ok], b[ok], t[ok], cn[ok]
            if not len(ii): continue
            # first surface along the projection only (z-buffer over 1.5 cm cells, slope-aware tolerance)
            cz = 0.015; ny_ = int(h / cz) + 2
            key = np.floor((a + w / 2) / cz).astype(np.int64) * ny_ + np.floor((b + h / 2) / cz).astype(np.int64)
            uk, inv = np.unique(key, return_inverse=True); zmin = np.full(len(uk), np.inf); np.minimum.at(zmin, inv, t)
            tol = 0.02 + 1.5 * cz * np.sqrt(np.clip(1 - cn ** 2, 0, 1)) / np.maximum(cn, 0.05)
            fr = t <= zmin[inv] + tol
            ii, a, b = ii[fr], a[fr], b[fr]
            ah, aw = A[nm].shape[:2]
            col = ((w / 2 - a) if flip else (a + w / 2)) / w * (aw - 1); row = (h / 2 - b) / h * (ah - 1)
            s4 = _bilin(APM[nm], col, row)
            out[ii] = out[ii] * (1 - s4[:, 3:4]) + s4[:, :3]
        img = BC4.copy()
        dl = np.zeros((W, W, 3), np.float32); dl[idx] = (out - base).astype(np.float32)
        img += _grow(dl, valid, 4)
        res.append(np.clip(img, 0, 1))
    return res

# =================================================================== registry description
MOTION = {   # node: (range / sign convention about the listed axis)
    "MainGear_L": f"retract {MG_RET:.1f} deg about the oblique axis in its extras (up, inboard and forward; the wheel turns flat and lies in the wing root; leg, leg door and wheel ride along; stowed, everything is inside the wing and both doors close flush, no bulge)", "MainWheel_L": "roll (positive = forward roll)",
    "MainLegDoor_L": "rides MainGear_L (fixed to the leg)", "MainWellDoor_L": f"wheel-well door, hinged on its inboard edge: {WD_RET:.0f} deg closes it (gear up), 0 = open with the gear down", "NoseGear": "retract aft +90 deg",
    "NoseSteer": "steer +/-70 deg (positive = wheels point to port)",
    "NoseStrut": f"catapult extension, modelled EXTENDED {NOSE_EXT:.3f} m (20 in; the static nose-high stance); slide +{NOSE_EXT:.3f} m "
                 "along its axis to compress (do this before NoseGear retracts; the airframe then sits level)", "NoseWheels": "roll", "NoseLegDoor": "rides NoseGear",
    "NoseDoor_L": "modelled hanging open; close -90 deg", "Canopy_Front": "open -40 deg (front edge up)", "Canopy_Rear": "open -40 deg",
    "OuterWing_L": "fold +100 deg (tip up and over)", "LEFlapIn_L": "droop +30 deg", "LEFlapOut_L": "droop +30 deg (rides OuterWing_L)",
    "Flap_L": "down -30 deg (positive = trailing edge up)", "Aileron_L": "+/-20 deg (positive = trailing edge up)",
    "Spoiler_L": "raise +45 deg", "SpeedBrake_L": "open -55 deg (front-hinged on a spanwise axis, trailing edge down; red inside and red well)",
    "Stabilator": "spindle, -10..+18 deg (positive = trailing edge up; limits in node extras range_deg); Stabilator_L/_R ride it",
    "Rudder": "+/-30 deg (positive = trailing edge to starboard)", "Tailhook": "lower -30 deg (hook point down/aft)",
    "RefuelProbe": "extend -40 deg (probe nose swings out to starboard)", "RATDoor": "open +60 deg",
    "DragChuteDoor": "open +60 deg (rides TailCone)", "Nozzle_L": "petal holder (static); node extras control 'nozzle' 0..1 drives the 12 petals",
    "Nozzle_L_P00": "12 petals Nozzle_L_P00..P11, each opens +15.6 deg about its own tangential hinge axis (pivot on the hinge ring): "
                    "exit diameter 0.62 m closed (0) to 0.86 m open (+15.6)",
    "TurbineGlow_L": "emissive turbine disc (M_F4_TurbineGlow; drive emissive strength with throttle)",
    "Radome": "break part", "TailCone": "break part", "Fin": "break part (Rudder rides it)",
}

def _desc():
    pv, ax = pivots_out(); bp = {k: tuple(float(c) for c in pitch_pts(v)) for k, v in break_pivots().items()}
    f = lambda v: "(" + ", ".join(f"{x:.3f}" for x in v) + ")"
    nodes = []
    for nm in MOTION:
        if nm not in pv: continue
        side = ""
        a = f" axis {f(ax[nm])}" if nm in ax else ""
        nodes.append(f"{nm} pivot {f(pv[nm])}{a}: {MOTION[nm]}{side}")
    socks = ", ".join(s["name"] for s in _sockets())
    return ("US Navy F-4B Phantom II (F4H-1 until September 1962), carrier fighter as delivered late 1962: gloss light gull grey FS 16440 "
            "over gloss insignia white FS 17875 (undersides, flaps, ailerons, spoilers and rudder white; stabilator grey on top, white "
            "below, titanium inboard on both faces), soft demarcation, satin black ogive radome (flush joint, drooped rounded tip) and anti-glare panel, a "
            "thin red band on the C-shaped intake lips (the inboard wall is the fuselage-grey perforated splitter plate / ramp, standing off the "
            "fuselage on a gap ahead of the lip), trunk interiors white at the lip and dark within 0.3-0.6 m, ogive radome with a small black IR "
            "seeker teardrop under the chin, low rounded clamshell canopies on painted sills, slim red/white "
            "warning chevrons, thin red edges on the white gear doors, red speed brakes and wells, bare heat-stained dark metal on the lower "
            "aft fuselage round the exposed afterburner cans and the keel (spine and boom top stay painted), dark heat-stained steel nozzle petals; a clean gloss finish (faint panel-line "
            f"wash, light belly and exhaust staining, slight leading-edge erosion). Markings (invented, matching no 1962 F4H-1/F-4B unit or aircraft): modex {MODEX}, tail code {TAILCODE} "
            f"inside a black cat-head badge (fin both sides; tail code alone on the upper starboard wing), modex also on the fin tip, squadron {SQUADRON} "
            f"above NAVY, BuNo block {BUNO} on the boom under the fin, an orange-yellow lightning flash with a thin black border along the "
            "upper fuselage deck and up the fin leading edge; star-and-bar just aft of the intake "
            "lips, upper port and lower starboard wing; large NAVY above the wing trailing edge; stencils NO STEP, RESCUE / canopy jettison, EJECTION SEAT triangles, DANGER JET INTAKE, JP-5, "
            "HOIST, JACK PT, walkway outlines, intake ramp boundary. Low-poly open-cockpit shell (dark tub, two ejection-seat silhouettes "
            "with headbox and face-curtain handle, coamings, plain dark panel faces); 8 mm two-surface acrylic canopies (M_F4_Canopy: "
            "dark grey-green tint, transmission 0.25, IOR 1.49, gloss clearcoat, alpha-blended fallback), opaque at LOD3. "
            "Frame: metres, +Y up, nose +Z, port/left = +X; origin on the ground (tyre bottoms y = 0) on the centreline at the main-axle "
            f"station. STANCE: nose-high on the catapult-extended nose strut (NoseStrut extended {NOSE_EXT:.3f} m = 20 in): the whole "
            f"airframe is pitched {math.degrees(PITCH):.2f} deg nose-up about the main-axle line (0, {PITCH_C[1]:.3f}, 0); every pivot, axis, "
            "socket and light below is given in that pitched asset frame. Dimensions in the level datum: length "
            f"{LEN:.2f} m (+0.26 m pitot), span 11.71 m (11.83 over the nav lenses; folded 8.41 m), height {FIN_TIP_Y:.2f} m (static, level; "
            f"{float(pitch_pts(np.array((0.0, FIN_TIP_Y, float(Z(FIN_LE1)))))[1]):.2f} m to the fin tip as posed), 48 deg leading-edge sweep (plan view), wing reference area 49.2 m^2 (530 ft^2, incl. carry-through), "
            "root chord 7.0 m, 12 deg outer-panel dihedral with the dogtooth at the fold, 23 deg stabilator anhedral (spindle "
            f"{Y_SPINDLE:.2f} m, span {2 * (X_STAB_ROOT + ST_SPAN * math.cos(math.radians(STAB_ANH))):.2f} m), width over the intake trunks "
            f"3.40 m, main track 5.46 m, wheelbase {NOSE[2]:.2f} m. Moving nodes (pivot, axis; right-hand rule about the axis). Every *_L node has a *_R twin with x mirrored and the "
            "mirrored axis (x, -y, -z), so the same signed angle gives the symmetric motion (ailerons: opposite signs): " + "; ".join(nodes) + ". "
            "Breakable parts for the crash system (each node pivots on its joint; the intact aircraft is the same geometry): "
            f"Radome {f(bp['Radome'])} (with pitot), TailCone {f(bp['TailCone'])} (with DragChuteDoor), Fin {f(bp['Fin'])} (with Rudder), "
            f"OuterWing_L/_R {f(bp['OuterWing_L'])} at the fold (with LEFlapOut, nav light), Stabilator_L/_R {f(bp['Stabilator_L'])} at the "
            "root (on the Stabilator spindle). Each joint has two closed torn caps, BreakCap_<Part>_Body (stays; the stabilator body caps "
            "ride Stabilator) and BreakCap_<Part>_Part (child of the part), M_F4_BreakCap, HIDDEN BY DEFAULT (glTF node extras hidden=true, "
            "break_cap=<Part>, side=Body|Part): show both when the part detaches. Caps sit inside the intact skin. LOD0-2; LOD3 has none. "
            f"Sockets SOCKET_* (+Z forward unless noted; all carry the {math.degrees(PITCH):.2f} deg nose-up airframe pitch, i.e. rotation "
            f"{-math.degrees(PITCH):.2f} deg about +X, except Boarding, which sits level on the ground): {socks}. Sta1/2/8/9 sit on pylon attach pads that are level in the airframe datum (pad bottom = socket), Sta5 on "
            "the flat belly; Well_* are the AIM-7 hook faces in four semi-recessed troughs with 45 deg wing and fin slots; Exhaust_L/R and "
            "TurbineFace_L/R point aft (+Z aft, attach F4B_Burner_Plume / F4B_Dry_Exhaust, scale x/y by exit diameter / 0.80); "
            f"ReflectionProbe {f(PROBE_C)} with box half-extents {f(PROBE_EXT)} m: use its cube map for the canopy; Refuel rides "
            "RefuelProbe, Bridle_L/_R are the catapult bridle hooks under the wing roots, HookPoint rides Tailhook, DragChute rides DragChuteDoor. Lights: red port / green "
            "starboard nav (on the outer panels), white tail (Fin), red top and bottom anti-collision beacons, trunk formation lights, nose "
            "taxi spot (NoseSteer), two red cockpit floods. Materials: M_F4_Exterior (atlas T_F4_Ext_BC 4096 / N, ORM 2048, unique UVs per port "
            "and centre part, all markings painted into the base colour: no decal geometry), M_F4_Exterior_R (the mirrored starboard "
            "parts: same UVs and N / ORM, own base colour T_F4_Ext_BC_R with the starboard markings), M_F4_Canopy, M_F4_CanopyOpaque, M_F4_LensRed/Green/Clear, M_F4_TurbineGlow, M_F4_BreakCap. Colliders: convex hulls for "
            "the fuselage segments, radome, tail cone, windscreen, each canopy, trunks, nozzles, inner and outer wings, stabilators, fin, "
            "gear legs, wheels and doors, tailhook; none spans a joint, moving-part hulls sit under their nodes.")


LENS_MAT = {"lens_nav": "M_F4_LensRed", "lens_beacon": "M_F4_LensRed", "lens_tail": "M_F4_LensClear", "lens_taxi": "M_F4_LensClear",
            "lens_form": "M_F4_LensClear"}
PARENTS_F4 = {"Rudder": "Fin", "Stabilator_L": "Stabilator", "Stabilator_R": "Stabilator", "LEFlapOut_L": "OuterWing_L",
              "LEFlapOut_R": "OuterWing_R", "MainWheel_L": "MainGear_L", "MainWheel_R": "MainGear_R", "MainLegDoor_L": "MainGear_L",
              "MainLegDoor_R": "MainGear_R", "NoseSteer": "NoseGear", "NoseStrut": "NoseSteer", "NoseWheels": "NoseStrut", "NoseLegDoor": "NoseGear",
              "DragChuteDoor": "TailCone", **{f"Nozzle_{s}_P{k:02d}": f"Nozzle_{s}" for s in "LR" for k in range(N_PET)}}

DEV_COL = {"paint": (0.55, 0.57, 0.58), "white": (0.85, 0.85, 0.84), "radome": (0.05, 0.05, 0.05), "steel": (0.6, 0.6, 0.6),
           "chrome": (0.8, 0.8, 0.8), "tyre": (0.04, 0.04, 0.04), "dark": (0.12, 0.12, 0.12), "black": (0.03, 0.03, 0.03),
           "red": (0.6, 0.05, 0.04), "intake": (0.8, 0.8, 0.8), "lip": (0.7, 0.1, 0.1), "splitter": (0.55, 0.57, 0.58),
           "hot": (0.2, 0.15, 0.12), "nozzle": (0.4, 0.38, 0.35), "metal": (0.5, 0.5, 0.52), "frame": (0.55, 0.57, 0.58),
           "seat": (0.15, 0.16, 0.14), "handle": (0.8, 0.7, 0.1), "door": (0.85, 0.85, 0.84)}

def phantom_meshes(q):
    items = build_parts(q)
    pv, ax = node_pivots()
    out = []
    for it in items:
        m = it.m.copy()
        if DEV:
            m.mat = {"glass": "M_F4_Canopy", "lens": "M_F4_Lens", "glow": "M_F4_TurbineGlow", "opq": "M_F4_CanopyOpaque"}.get(it.mat, "M_F4_Dev_" + it.cls)
            m.UV = np.zeros((len(m.P), 2))
        elif it.mat == "ext":
            m = _facet_bad(uv_mesh(it, split=Lq(q, 0, 2, 1, 0))); m.mat = "M_F4_Exterior"
        else:
            m.UV = np.zeros((len(m.P), 2))
            m.mat = {"glass": "M_F4_Canopy", "glow": "M_F4_TurbineGlow", "opq": "M_F4_CanopyOpaque"}.get(it.mat) or LENS_MAT.get(it.part, "M_F4_LensClear")
        m.node = it.node; m.pivot = pv.get(it.node) if it.node else None
        out.append(m)
        if it.mirror:
            mm = mirror_mesh(m); mm.node = mirror_name(it.node); mm.pivot = pv.get(mm.node) if mm.node else None
            if it.part == "lens_nav" and not DEV: mm.mat = "M_F4_LensGreen"
            if mm.mat == "M_F4_Exterior": mm.mat = "M_F4_Exterior_R"     # starboard markings (shared UVs, own base colour)
            out.append(mm)
    ex = node_extras()
    for m in out:
        if m.node in ex and not getattr(m, "extras", None): m.extras = ex[m.node]
    return out

SB_OPEN = -55.0      # speed-brake travel (deg, trailing edge down)
STAB_RANGE = (-10.0, 18.0)   # stabilator travel (deg about +x; positive = trailing edge up); -10 keeps the trailing edge out of the jet,
                             # +18 keeps the drooping leading edge 13 mm clear of the open-burner plume (A10: was +20)
NOZ_OPEN = 15.6      # petal opening at nozzle = 1 (deg)

def node_extras():
    """glTF node extras for the driven controls (asset frame axes, after the stance pitch)."""
    pv, ax = pivots_out(); r = lambda v: [round(float(c), 4) for c in v]
    ex = {}
    for sd in ("L", "R"):
        ex[f"Nozzle_{sd}"] = {"control": "nozzle", "range": [0.0, 1.0], "exit_diameter_m": [0.62, 0.86],
                              "drive": f"rotate each child Nozzle_{sd}_P00..P11 by control*{NOZ_OPEN} deg about its own axis (in its extras)",
                              "exhaust_socket": f"SOCKET_Exhaust_{sd} stays at the closed-lip centre on the axis; at nozzle = 1 the petal trailing edges sit 26.5..31.6 mm aft of it (exit 0.86 m)"}
        for k in range(N_PET):
            nm = f"Nozzle_{sd}_P{k:02d}"
            ex[nm] = {"control": "nozzle", "axis": r(ax[nm]), "deg_at_1": NOZ_OPEN}
        ex[f"SpeedBrake_{sd}"] = {"control": "speedbrake", "axis": r(ax[f"SpeedBrake_{sd}"]), "range_deg": [SB_OPEN, 0.0],
                                  "note": "front-hinged, trailing edge down; -55 clears the Sta2/8 pylon and both AIM-9 by >= 25 mm"}
        ex[f"MainGear_{sd}"] = {"control": "gear", "axis": r(ax[f"MainGear_{sd}"]), "range_deg": [MG_RET, 0.0]}
        ex[f"MainWellDoor_{sd}"] = {"control": "gear", "axis": r(ax[f"MainWellDoor_{sd}"]), "range_deg": [WD_RET, 0.0],
                                    "note": "wheel-well door, hinged on its inboard edge: open (hanging) with the gear down, closed flush at gear up"}
    ex["Stabilator"] = {"control": "stabilator", "axis": r(ax["Stabilator"]), "range_deg": list(STAB_RANGE),
                        "note": "positive = trailing edge up; -10 deg trailing-edge-down limit (further down the trailing edge enters the jet); +18 deg trailing-edge-up limit (further up the leading edge drops into the open-burner plume)"}
    return ex

def phantom(q):
    ms = [pitch_mesh(m) for m in phantom_meshes(q) + break_caps(q)]
    hs = [pitch_mesh(h) for h in phantom_hulls()] if q == 0 else []
    return ms, hs

MATS = {
    "M_F4_Canopy": dict(color=(0.11, 0.13, 0.14), alpha=0.72, rough=0.02, metal=0.0, blend=True,
                        gltf_ext={"KHR_materials_transmission": {"transmissionFactor": 0.25}, "KHR_materials_ior": {"ior": 1.49},
                                  "KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.02}}),
    "M_F4_CanopyOpaque": dict(color=(0.035, 0.04, 0.042), rough=0.12, metal=0.0),
    "M_F4_Lens": dict(color=(0.9, 0.2, 0.15), alpha=0.75, rough=0.08, metal=0.0, blend=True),
    "M_F4_Exterior": dict(bc="T_F4_Ext_BC.jpg", n="T_F4_Ext_N.jpg", orm="T_F4_Ext_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_F4_LensRed": dict(color=(1.0, 0.12, 0.08), alpha=0.82, rough=0.06, metal=0.0, blend=True, emit=(1.0, 0.1, 0.05), emit_strength=0.4),
    "M_F4_LensGreen": dict(color=(0.15, 1.0, 0.4), alpha=0.82, rough=0.06, metal=0.0, blend=True, emit=(0.1, 1.0, 0.35), emit_strength=0.4),
    "M_F4_LensClear": dict(color=(0.95, 0.95, 0.92), alpha=0.55, rough=0.04, metal=0.0, blend=True),
    "M_F4_Exterior_R": dict(bc="T_F4_Ext_BC_R.jpg", n="T_F4_Ext_N.jpg", orm="T_F4_Ext_ORM.jpg", tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_F4_BreakCap": dict(color=(0.16, 0.15, 0.14), rough=0.72, metal=0.55),
    "M_F4_TurbineGlow": dict(color=(0.08, 0.03, 0.02), rough=0.6, metal=0.0, emit=(1.0, 0.35, 0.08), emit_strength=3.0),
}
if DEV:
    for k, c in DEV_COL.items(): MATS["M_F4_Dev_" + k] = dict(color=c, rough=0.5, metal=0.0)

def _sockets():
    S = []
    for nm, p in STA.items():
        S.append(_psock(nm, p))
        if p[0] > 0: S.append(_psock({"Sta1": "Sta9", "Sta2": "Sta8"}[nm], (-p[0], p[1], p[2])))
    for k, (x, s) in WELL_SOCK.items():
        S.append(_psock("Well_" + k, (x, BELLY[3] + WELL_TOP + 0.025, float(Z(s)))))
        S.append(_psock("Well_" + mirror_name("_" + k)[1:], (-x, BELLY[3] + WELL_TOP + 0.025, float(Z(s)))))
    for sd, sx in (("L", 1), ("R", -1)):
        S.append(_psock("Exhaust_" + sd, (sx * ENG_X, ENG_Y, float(Z(S_EXIT))), fwd=(0, 0, -1)))
        S.append(_psock("TurbineFace_" + sd, (sx * ENG_X, ENG_Y, float(Z(S_NOZ)) + TURB_D), fwd=(0, 0, -1)))
    S.append(_psock("ReflectionProbe", PROBE_B))
    for nm, s0 in (("Front", SEAT_F), ("Rear", SEAT_R)):
        z0 = float(Z(s0))
        dy = SEAT_RISE if nm == "Rear" else 0.0
        S.append(_psock("Seat_" + nm, (0.0, 2.04 + dy, z0 + 0.10)))
        S.append(_psock("Eye_" + nm, (0.0, 2.86 + dy, z0 - 0.02)))
    S.append(_psock("Refuel", (-(core_params(PROBE_S[0])["w"] + 0.034), 2.30, float(Z(PROBE_S[0])) + 0.14), parent="RefuelProbe"))
    for sd, sx in (("L", 1), ("R", -1)):   # catapult bridle hooks under the wing roots (the F-4B launches on a bridle)
        S.append(_psock("Bridle_" + sd, (sx * BRIDLE[0], BRIDLE[1], float(Z(BRIDLE[2])))))
    S.append(_psock("Holdback", (0.0, float(stv(TB_YB, 9.6)) - 0.02, float(Z(9.6))), fwd=(0, 0, -1)))
    S.append(_psock("HookPoint", (0.0, float(stv(TB_YB, HOOK_S[1])) - 0.03, float(Z(HOOK_S[1] + 0.05))), parent="Tailhook"))
    S.append(_psock("DragChute", (0.0, 2.62, float(Z(S_CHUTE)) - 0.2), fwd=(0, 0, -1), parent="DragChuteDoor"))
    S.append(_sock("Boarding", (2.05, 0.0, round(float(pitch_pts((2.05, 0.0, float(Z(4.4))))[2]), 4)), fwd=(-1, 0, 0)))   # on the ground
    return S

PROBE_B = (0.0, 2.85, float(Z(0.5 * (SEAT_F + SEAT_R) + 0.15)))          # canopy reflection probe (both cockpits, between the seats), body frame
PROBE_C = tuple(round(float(c), 4) for c in pitch_pts(PROBE_B))
BRIDLE = (1.50, 1.36, 7.35)                     # bridle hook (x, y, s), port; starboard mirrored
PROBE_EXT = (0.65, 0.55, 1.55)                  # influence box half extents
def _nav_pos():
    c = np.r_[X_TIPP + 0.03, Y_W, float(OW_LE(X_TIPP)) - 0.35 + 0.0]
    return tuple(np.round((M_DIH @ np.r_[c, 1])[:3], 4))

def _lights():
    nv = _nav_pos(); ytop = core_params(7.35)["ys"] + core_params(7.35)["hu"]
    return [dict(type="point", name="Nav_Red_Port", pos=nv, color=(1.0, 0.10, 0.05), lumens=60, range_m=10.0, node="OuterWing_L"),
            dict(type="point", name="Nav_Green_Stbd", pos=(-nv[0], nv[1], nv[2]), color=(0.10, 1.0, 0.35), lumens=60, range_m=10.0, node="OuterWing_R"),
            dict(type="point", name="Tail_White", pos=(0.0, FIN_TIP_Y - 0.12, float(FN_TE(FIN_TIP_Y - 0.12)) - 0.02), color=(1.0, 0.88, 0.72), kelvin=2900,
                 lumens=50, range_m=10.0, node="Fin"),
            dict(type="point", name="Beacon_Top", pos=(0.0, ytop + 0.06, float(Z(7.35))), color=(1.0, 0.08, 0.04), lumens=300, range_m=30.0),
            dict(type="point", name="Beacon_Bottom", pos=(0.0, BELLY[3] - 0.05, float(Z(BEACON_S))), color=(1.0, 0.08, 0.04), lumens=300, range_m=30.0),
            dict(type="point", name="Formation_Port", pos=(float(duct_params(FORM_S)[1]) + 0.01, 2.20, float(Z(FORM_S))), color=(1.0, 0.9, 0.75), lumens=15, range_m=5.0),
            dict(type="point", name="Formation_Stbd", pos=(-float(duct_params(FORM_S)[1]) - 0.01, 2.20, float(Z(FORM_S))), color=(1.0, 0.9, 0.75), lumens=15, range_m=5.0),
            dict(type="spot", name="Taxi_Light", pos=(0.0, 0.98, NG_TR[2] + 0.16), dir=(0, -0.10, 1), inner_deg=8, outer_deg=20,
                 color=(1.0, 0.86, 0.66), kelvin=3000, lumens=5000, range_m=120.0, node="NoseSteer", shadows=True),
            dict(type="point", name="Cockpit_Flood_Front", pos=(0.0, 2.72, float(Z(4.18)) - 0.25), color=(1.0, 0.35, 0.30), lumens=10, range_m=1.2),
            dict(type="point", name="Cockpit_Flood_Rear", pos=(0.0, 2.76, float(Z(5.42)) - 0.25), color=(1.0, 0.35, 0.30), lumens=10, range_m=1.2)]

def _lights_out():
    out = []
    for L in _lights():
        L = dict(L); L["pos"] = tuple(round(float(c), 4) for c in pitch_pts(L["pos"]))
        if "dir" in L: L["dir"] = tuple(round(float(c), 4) for c in pitch_vec(L["dir"]))
        out.append(L)
    return out

SOCKETS = {"F4B_Phantom": _sockets()}
LIGHTS = {"F4B_Phantom": _lights_out()}
PARENTS = {"F4B_Phantom": {**PARENTS_F4, **BREAK_PARENTS}}
AO = {"F4B_Phantom": dict(off=True)}
REG = {"F4B_Phantom": (phantom, "Vehicles", 4, "ground (tyres on the floor plane, gear down) or in flight", _desc())}

def make_textures(out):
    os.makedirs(out, exist_ok=True)
    return bake_ext(out)

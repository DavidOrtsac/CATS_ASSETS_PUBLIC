"""Soft goods: upholstered seating, pillows, throws, rug, rubber plant, draperies (early-1960s USA).
Owned by the soft-goods worker. Overrides ids from assets.REG, removes FiddleLeafFig and adds
RubberPlant_Stand, Curtains_180 / Curtains_220.

Construction notes
  * cushion(): boxed cushion built from concentric rounded-rectangle rings (top panel, boxing band,
    bottom panel as separate UV islands), deformed by a per-asset function (crown, sit sag, boxing
    bulge, compression wrinkles) and finished with welt (piping) tubes that follow the seam rings.
  * Everything stays metric-UV so the shared tinted textiles keep their texel density.
"""
import math
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, box_uv, rbox, box, Prof, lathe, tube, slab, grid,
                  outline_rrect, outline_circle, hull_box, hull_prism, T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, put, chaikin, sphere, torus_ring, leg, OCT
from materials import tint, lin, SATIN, SPECK

# ====================================================================== generic helpers
def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def signed_volume(m):
    t = m.P[m.I]; return np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6

def tag(ms, node, pivot):
    for m in ms: m.node, m.pivot = node, tuple(float(v) for v in pivot)
    return ms

def rr_ring(hx, hz, rc, nx, nz, nc, nxb=None):
    """Closed rounded-rectangle outline (no repeated end point), CCW seen from +Y, starting at the
    middle of the +Z (front) edge. Same point count/ordering for any size so rings can be stitched.
    nx, nz = segments along the straight X and Z edges (each half of the front/back edge gets nx//2)."""
    hx, hz = max(hx, 0.0), max(hz, 0.0); rc = max(min(rc, hx, hz), 0.0)
    ax, az = hx - rc, hz - rc
    pts = []
    def straight(p0, p1, n, first=True):
        for k in range(0 if first else 1, n): pts.append(p0 + (p1 - p0) * k / n)
    # corners in CCW order seen from +Y (x right, z toward viewer -> CCW from above is +x -> -z ...)
    # walk: front edge middle (0, hz) -> +x, front-right corner, right edge to back, back-right corner,
    # back edge to -x, back-left corner, left edge to front, front-left corner, back to middle.
    corners = [((ax, az), 90, 0), ((ax, -az), 0, -90), ((-ax, -az), -90, -180), ((-ax, az), 180, 90)]
    edges = [(np.array((0.0, hz)), np.array((ax, hz)), nx // 2), (np.array((hx, az)), np.array((hx, -az)), nz),
             (np.array((ax, -hz)), np.array((-ax, -hz)), nx if nxb is None else nxb), (np.array((-hx, -az)), np.array((-hx, az)), nz)]
    for i, ((cx, cz), a0, a1) in enumerate(corners):
        e0, e1, n = edges[i]; straight(e0, e1, n)
        for k in range(nc + 1):
            a = D(a0 + (a1 - a0) * k / nc); pts.append(np.array((cx + rc * math.cos(a), cz + rc * math.sin(a))))
    straight(np.array((-ax, hz)), np.array((0.0, hz)), nx - nx // 2)
    return np.array(pts)

def _stitch_rows(rows_xyz, closed=True):
    """rows_xyz: list of (K,3) arrays -> quads between consecutive rows (ring topology)."""
    K = len(rows_xyz[0]); P = np.vstack(rows_xyz); I = []
    for r in range(len(rows_xyz) - 1):
        for k in range(K if closed else K - 1):
            a = r * K + k; b = r * K + (k + 1) % K; c = a + K; d = b + K
            I += [(a, b, d), (a, d, c)]
    return P, np.array(I, np.int64)

def cushion(w, h, d, rc, re, nx, nz, nc, cap_rings=4, side_rows=2, bot_rings=2, deform=None, mat="M",
            seam=40, welt_r=0.0045, welt_seg=6, welt_mat=None, bottom=True, top_welt=True, bot_welt=True,
            nxb=None, welt_seg_bot=None, stitch=(), stitch_mat="M_SG_Stitch"):
    """Boxed cushion, origin bottom centre, w along X, d along Z, h along Y.
    rc = plan corner radius, re = edge (profile) radius, seam = seam angle in degrees from the top plane.
    Returns (meshes, info) where info has the deformed seam rings for stitching strips."""
    hx, hz = w / 2, d / 2; tmax = min(hx, hz)
    def ring(t, y):
        R = rr_ring(hx - t, hz - t, max(rc - t, 0), nx, nz, nc, nxb); R = np.vstack([R, R[:1]])
        return np.c_[R[:, 0], np.full(len(R), y), R[:, 1]]
    def edge(phi, top=True):  # phi 0 = flat panel, 90 = vertical boxing
        s, c = math.sin(D(phi)), math.cos(D(phi)); t = re * (1 - s); dy = re * (1 - c)
        return t, (h - dy) if top else dy
    def pring(sc, y):  # flat panel ring scaled about the centre (sc = 0 centre point, 1 = panel edge)
        R = rr_ring(sc * (hx - re), sc * (hz - re), sc * max(rc - re, 0), nx, nz, nc, nxb); R = np.vstack([R, R[:1]])
        return np.c_[R[:, 0], np.full(len(R), y), R[:, 1]]
    # ---- top panel: centre -> edge start -> seam
    top_rows = [pring((k / cap_rings) ** 0.85, h) for k in range(cap_rings + 1)]
    for phi in np.linspace(0, seam, 3)[1:]: top_rows.append(ring(*edge(phi)))
    # ---- boxing band: seam -> side -> bottom seam
    band = [ring(*edge(phi)) for phi in np.linspace(seam, 90, 3)]
    for k in range(1, side_rows + 1): band.append(ring(0, h - re - (h - 2 * re) * k / (side_rows + 1)))
    band += [ring(*edge(phi, False)) for phi in np.linspace(90, seam, 3)]
    bot_rows = [ring(*edge(phi, False)) for phi in np.linspace(seam, 0, 3)]
    bot_rows += [pring(1 - k / bot_rings, 0.0) for k in range(1, bot_rings + 1)] if bot_rings else []
    parts = []
    def make(rows, uvmode):
        P0, I = _stitch_rows(rows, closed=False)
        if uvmode == "plan": UV = P0[:, [0, 2]].copy()
        else:
            K = len(rows[0]); R = rows[len(rows) // 2]
            per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, [0, 2]], axis=0), axis=1))]
            vv = np.r_[0, np.cumsum([np.linalg.norm(rows[i + 1][0] - rows[i][0]) for i in range(len(rows) - 1)])]
            UV = np.c_[np.tile(per, len(rows)), np.repeat(h - vv, K)]
        return P0, I, UV
    pieces = [make(top_rows, "plan"), make(band, "side")]
    if bottom: pieces.append(make(bot_rows, "plan"))
    offs = 0; Ps, Is, UVs = [], [], []
    for P0, I, UV in pieces: Ps.append(P0); Is.append(I + offs); UVs.append(UV); offs += len(P0)
    P0 = np.vstack(Ps); P = deform(P0.copy()) if deform else P0.copy()
    m = Mesh(P, np.zeros_like(P), np.vstack(UVs), np.vstack(Is), mat)
    t = P[m.I]; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); m.I = m.I[ar > 1e-12]
    m.N[:] = (0, 1, 0); weld_normals(m)
    cen = P.mean(0)
    if np.einsum("ij,ij->i", m.N, P - cen).mean() < 0: m.I = m.I[:, ::-1].copy(); weld_normals(m)
    # seam rings (deformed) + their normals
    K = len(top_rows[0]); out = [m]; info = {}
    n_top = len(top_rows) * K
    seams = {"top": (n_top - K, n_top), "bot": (n_top + (len(band) - 1) * K, n_top + len(band) * K)}
    for key, (a, b) in seams.items():
        sp, sn = m.P[a:b - 1], m.N[a:b - 1]; info[key] = (sp, sn, P0[a:b - 1])
        sel = top_welt if key == "top" else bot_welt
        if welt_r > 0 and sel is not False:
            path = sp + sn * welt_r * 0.45; ws = welt_seg if key == "top" or not welt_seg_bot else welt_seg_bot
            if callable(sel):  # partial welt: keep the contiguous run where sel(base point) is true
                keep = sel(P0[a:b - 1]); n = len(keep)
                if keep.all(): sel = True
                else:
                    st = next(i for i in range(n) if keep[i] and not keep[i - 1])
                    idx = [(st + k) % n for k in range(n)]; idx = [i for i in idx[:next(k for k in range(n) if not keep[idx[k]])]]
                    path = path[idx]
                    out.append(tube(path, welt_r, ws, welt_mat or mat, caps=(True, True))); continue
            path = np.roll(path, -(len(path) // 2), axis=0)  # closure joint at the back, out of sight
            path = np.vstack([path, path[:1]])
            out.append(tube(path, welt_r, ws, welt_mat or mat, caps=(False, False)))
    info["K"] = K
    for phi, top in stitch:  # top-stitch rows (alpha-tested thread strip) parallel to a seam
        base = ring(*edge(phi, top))[:-1]; sp = deform(base.copy()) if deform else base.copy()
        d2 = ((sp[:, None, :] - m.P[None, :, :]) ** 2).sum(-1); sn = m.N[d2.argmin(1)]
        sp = np.roll(sp, -(len(sp) // 2), axis=0); sn = np.roll(sn, -(len(sn) // 2), axis=0)
        out.append(surface_strip(sp, sn, .0024, .0004, stitch_mat, vmax=.05))
    return out, info

def surface_strip(pts, nrm, width, lift, mat, v_per_m=1.0, inward=None, closed=True, vmax=1.0):
    """Flat strip (decal) following a polyline on a surface: pts/nrm (K,3). Offset `lift` along the
    normal; spans `width` across. UV u = arclength (metres, divided by tile at write), v 0..1."""
    P = np.asarray(pts, float); N = np.asarray(nrm, float)
    if closed: P = np.vstack([P, P[:1]]); N = np.vstack([N, N[:1]])
    tg = np.gradient(P, axis=0)
    if closed: tg[0] = tg[-1] = P[1] - P[-2]
    tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    side = np.cross(N, tg); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
    c = P + N * lift + (inward if inward is not None else 0)
    A = c - side * width / 2; B = c + side * width / 2
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    K = len(P); Pm = np.vstack([A, B]); Nm = np.vstack([N, N])
    UV = np.r_[np.c_[L * v_per_m, np.zeros(K)], np.c_[L * v_per_m, np.full(K, vmax)]]
    I = []
    for k in range(K - 1): I += [(k, k + 1, K + k + 1), (k, K + k + 1, K + k)]
    return fix_winding(Mesh(Pm, Nm, UV, I, mat))

def ribbon(path, across, width, thick, mat):
    """Flat strap swept along a path: width along `across` (projected perpendicular to the path),
    thickness along the remaining axis. Closed box section, metric UVs."""
    P = np.asarray(path, float); tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    a = np.asarray(across, float); a = a - tg * (tg @ a)[:, None]; a /= np.linalg.norm(a, axis=1, keepdims=True)
    n = np.cross(tg, a)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    rows = [P + a * (cx * width / 2) + n * (cy * thick / 2) for cx, cy in corners]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    parts = []
    for i in range(4):  # four flat sides, each its own strip (hard edges)
        A, B = rows[i], rows[(i + 1) % 4]; K = len(P)
        nn = -(n if i == 0 else a if i == 1 else -n if i == 2 else -a)
        nn = n * corners[i][1] if i in (0, 2) else a * corners[i][0]
        nn = (A + B) / 2 - P; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        span = width if i in (0, 2) else thick
        Pm = np.vstack([A, B]); Nm = np.vstack([nn, nn]); UV = np.r_[np.c_[np.zeros(K), L], np.c_[np.full(K, span), L]]
        I = [(k, k + 1, K + k + 1) for k in range(K - 1)] + [(k, K + k + 1, K + k) for k in range(K - 1)]
        parts.append(fix_winding(Mesh(Pm, Nm, UV, I, mat)))
    for end, sgn in ((0, -1), (len(P) - 1, 1)):
        cp = np.array([r[end] for r in rows]); parts.append(fix_winding(Mesh(cp, np.tile(tg[end] * sgn, (4, 1)), np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], mat)))
    return merge(parts)

def rr_quad_grid(hx, hz, nx, nz):
    xs = np.linspace(-hx, hx, nx + 1); zs = np.linspace(-hz, hz, nz + 1)
    return np.meshgrid(xs, zs, indexing="ij")

def u_seam(cx, y0, hx, hy, r, zf, n, lift):
    """Inverted-U seam path on the front (+Z) face of an rbox (centre x cx, bottom y0, half sizes hx, hy,
    edge radius r, front plane zf): the 45 degree line between the front panel and the top/sides."""
    c = math.sqrt(.5); ax, ay = hx - r, hy - r; rc = c * r; z = zf - r + c * r + lift * c
    cy = y0 + hy; pts = [(cx - ax - rc, y0 + .004, z)]
    for k in range(n + 1):
        a = math.pi - math.pi / 2 * k / n; pts.append((cx - ax + rc * math.cos(a), cy + ay + rc * math.sin(a), z))
    for k in range(n + 1):
        a = math.pi / 2 - math.pi / 2 * k / n; pts.append((cx + ax + rc * math.cos(a), cy + ay + rc * math.sin(a), z))
    pts.append((cx + ax + rc, y0 + .004, z))
    P = np.array(pts); P[:, 0] += 0; return P

# ====================================================================== materials / textures
MATS = {
    # waxed linen thread for leather top-stitching, tone-on-tone dark tan: alpha-tested dashed strip
    "M_SG_Stitch": dict(bc="T_SG_Stitch_BC.png", color=lin(96, 56, 30), rough=0.85, mask=0.5, tile=0.05),
    # black rubber (Pirelli-type) seat webbing
    "M_SG_Webbing": dict(color=lin(34, 31, 29), rough=0.62),
    # rug: same design texture as M_Rug, new carved-pile normal map (unique 0-1 UVs)
    "M_SG_Rug": dict(bc="T_Rug_BC.jpg", n="T_SG_RugPile_N.jpg", rough=0.96, nscale=1.0),
    # rubber plant leaf atlas: glossy leathery top, matte paler underside; strips for petiole and red stipule
    "M_SG_RubberLeaf": dict(bc="T_SG_RubberLeaf_BC.jpg", n="T_SG_RubberLeaf_N.jpg", rough=0.3, nscale=0.7,
                            gltf_ext={"KHR_materials_clearcoat": {"clearcoatFactor": 0.35, "clearcoatRoughnessFactor": 0.25}}),
    "M_SG_RubberBark": dict(bc="T_SG_RubberBark_BC.jpg", n="T_SG_RubberBark_N.jpg", tile=0.12, rough=0.7, nscale=0.8),
    # 1960 glazed stoneware planter: harvest-gold gloss over the shared speckle
    "M_SG_PlanterGlaze": dict(bc=SPECK, color=tint((198, 140, 44), 0.85), rough=0.14, tile=0.25,
                              gltf_ext={"KHR_materials_clearcoat": {"clearcoatFactor": 0.6, "clearcoatRoughnessFactor": 0.08}}),
    # traverse / sheer rods, brackets, pulley: ivory baked enamel; cotton draw cord
    "M_SG_RodEnamel": dict(color=tint((236, 228, 208)), rough=0.32, **SATIN),
    "M_SG_Cord": dict(bc="T_SG_Linen_BC.jpg", tile=0.03, color=tint((232, 224, 204)), rough=0.85),
    # drapery: textured linen-look rayon blend, warm greige, lined (low transmission), soft sheen
    "M_SG_LinenCurtain": dict(bc="T_SG_Linen_BC.jpg", n="T_SG_Linen_N.jpg", tile=0.09, rough=0.86, nscale=0.7, double=True,
                              color=tint((198, 178, 138)),
                              gltf_ext={"KHR_materials_transmission": {"transmissionFactor": 0.12},
                                        "KHR_materials_sheen": {"sheenColorFactor": [0.86, 0.8, 0.7], "sheenRoughnessFactor": 0.55}}),
    # ninon sheer: fine open weave, alpha-blended so the window reads through it
    "M_SG_Sheer": dict(bc="T_SG_Linen_BC.jpg", n="T_SG_Linen_N.jpg", tile=0.035, rough=0.8, nscale=0.4, double=True, blend=True,
                       alpha=0.55, color=tint((246, 243, 236))),
    "M_SG_RugFringe": dict(bc="T_SG_RugFringe_BC.png", tile=0.6, rough=0.9, mask=0.35, double=True),
}

def make_textures(out):
    import textures as tx
    from PIL import Image
    files = []
    # stitch strip: 64 x 16 px per 5 cm => stitch every 4.2 mm (12 per 5 cm)
    w, hgt = 256, 32; v, u = np.mgrid[0:hgt, 0:w]
    per = w / 12; f = (u % per) / per
    vv = (v + 0.5) / hgt - 0.5
    fs = f - 0.5 - 0.35 * vv                                   # saddle stitches lie slightly slanted
    dash = (np.abs(fs) < 0.3) & (np.abs(vv) < 0.26)
    alpha = dash.astype(float)
    shade = 0.55 + 0.45 * np.clip(np.cos(fs / 0.3 * math.pi / 2), 0, 1) ** 1.5 * np.clip(np.cos(vv / 0.26 * math.pi / 2), 0, 1) ** .5   # ends dive into the holes
    col = np.dstack([shade] * 3)
    files.append(tx.save(out, "T_SG_Stitch_BC.png", col, alpha=alpha))
    files += _tex_rug_pile(out, tx)
    files += _tex_rug_fringe(out, tx)
    files += _tex_rubber(out, tx)
    files += _tex_linen(out, tx)
    return files

def _tex_linen(out, tx, n=512, p=4):
    """Slub linen, plain weave, 128 threads per 9 cm tile (0.7 mm yarns). Grayscale, tinted by the
    material factor; deliberately low contrast. Yarn tone drifts along each thread (no full-width
    stripes); occasional short slubs - thick, slightly paler runs - in both weft and warp."""
    yy, xx = np.mgrid[0:n, 0:n]
    cx, cy = xx // p, yy // p; fx, fy = (xx % p + .5) / p, (yy % p + .5) / p
    warp_top = ((cx + cy) % 2) == 0
    # slubs: elongated blobs along the thread, thresholded so only a few percent of the yarn is slubbed
    sw_ = np.clip(tx.noise(n, n, 0, sx=.25, sy=1.0, seed=72, band=(n / 40, n / 60)) - 1.6, 0, 1.2)  # weft (runs along x)
    sp_ = np.clip(tx.noise(n, n, 0, sx=1.0, sy=.25, seed=74, band=(n / 40, n / 60)) - 1.7, 0, 1.2)  # warp (runs along y)
    slw = sw_[cy * p + p // 2, xx]; slp = sp_[yy, cx * p + p // 2]          # constant across each yarn's width
    tw = np.sin(np.pi * np.clip((fx - .5) / (1 + .45 * slp) + .5, 0, 1)) ** .8
    tf = np.sin(np.pi * np.clip((fy - .5) / (1 + .45 * slw) + .5, 0, 1)) ** .8
    hgt = np.where(warp_top, tw * (.85 + .3 * slp), tf * (.88 + .3 * slw))
    # yarn tone: low-frequency drift along the yarn, different for every thread
    dw = tx.noise(n, n, 2.0, sx=.3, sy=1.0, seed=75); dp = tx.noise(n, n, 2.0, sx=1.0, sy=.3, seed=76)
    tone = np.where(warp_top, dp[yy, cx * p], dw[cy * p, xx])
    t = .82 + .012 * tone + .025 * np.where(warp_top, slp, slw) + .06 * (hgt - .6)
    t += .008 * tx.noise(n, n, 2.0, seed=73)
    col = np.dstack([t, t * .992, t * .975])
    return [tx.save(out, "T_SG_Linen_BC.jpg", col, q=88), tx.save(out, "T_SG_Linen_N.jpg", tx.normal_map(hgt + .25 * np.where(warp_top, slp, slw), 1.4), q=85)]

def _tex_rubber(out, tx, n=1024):
    """Rubber-plant leaf atlas (u 0..0.5 upper surface, 0.5..1 mirrored underside). Upper: deep
    glossy green, cream sunken midrib, dozens of fine near-parallel laterals, thin pale margin.
    Underside: paler olive, raised rosy midrib. Strips at u .4725 (petiole) and .5275 (stipule red).
    Plus a small tileable bark (smooth grey-brown, lenticels)."""
    h, w = n, n
    v, u = np.mgrid[0:h, 0:w]; uu = (u + .5) / w; V = 1 - (v + .5) / h
    uf = np.where(uu < .5, uu, 1 - uu)                       # mirror the back half onto the front layout
    U = ((uf - .005) / .44 - .5) / .47                       # -1..1 across the blade
    hw = np.clip(np.sin(np.pi * np.clip(V, 0, 1) ** 1.12) ** .5 * (1 - .12 * V ** 8), .02, None)
    Ur = U / hw                                              # normalised to the local half-width
    mid = np.exp(-(U / (.018 + .02 * (1 - V))) ** 2)
    rng = np.random.default_rng(5)
    t = np.clip(np.abs(Ur), 0, 1)
    vc = V - .2 * t ** 1.2 * hw                              # laterals leave the midrib at ~75 deg, curve forward
    lat = np.exp(-((((vc * 62) % 1) - .5) / .09) ** 2) * ss_(t, .05, .15) * (1 - ss_(t, .85, .97))
    marg = ss_(np.abs(Ur), .9, .99)
    tone = tx.noise(h, w, 2.6, seed=51); speck = tx.noise(h, w, .4, seed=52)
    front = tx.lerp(tx.C(16, 36, 18), tx.C(30, 58, 28), np.clip(.5 + .16 * tone + .2 * V, 0, 1))
    front = tx.lerp(front, tx.C(52, 80, 40), lat * .22)
    front = tx.lerp(front, tx.C(176, 178, 124), mid * .75)
    front = tx.lerp(front, tx.C(64, 86, 44), marg * .3)
    back = tx.lerp(tx.C(76, 98, 52), tx.C(98, 118, 66), np.clip(.5 + .15 * tone + .2 * V, 0, 1))
    back = tx.lerp(back, tx.C(118, 134, 80), lat * .3)
    back = tx.lerp(back, tx.C(170, 104, 84), mid * .9)
    col = np.where((uu < .5)[..., None], front, back) * (1 + .02 * speck)[..., None]
    col[:, int(.462 * w):int(.484 * w)] = tx.C(70, 92, 44)              # petiole
    sh = int(.516 * w), int(.54 * w)
    col[:, sh[0]:sh[1]] = tx.lerp(tx.C(150, 40, 46), tx.C(196, 82, 78), np.clip(.5 + .3 * tone[:, sh[0]:sh[1]], 0, 1))
    hf = -1.0 * mid - .12 * lat + .03 * tone
    hb = 1.1 * mid + .25 * lat + .03 * tone
    hgt = np.where(uu < .5, hf, hb)
    files = [tx.save(out, "T_SG_RubberLeaf_BC.jpg", col, q=88), tx.save(out, "T_SG_RubberLeaf_N.jpg", tx.normal_map(hgt, 2.4), q=84)]
    b = 256
    streak = tx.noise(b, b, 1.6, sx=1, sy=6, seed=41); mott = tx.noise(b, b, 2.5, seed=42)
    len_ = np.clip(tx.noise(b, b, 0, sx=1.0, sy=.35, seed=43, band=(b / 10, b / 24)) - 1.9, 0, 1)
    colb = tx.lerp(tx.C(92, 88, 70), tx.C(124, 118, 94), np.clip(.5 + .2 * mott + .1 * streak, 0, 1))
    colb = tx.lerp(colb, tx.C(168, 150, 116), len_ * .8)
    hb_ = .25 * streak + .1 * mott + 1.0 * len_
    files += [tx.save(out, "T_SG_RubberBark_BC.jpg", colb), tx.save(out, "T_SG_RubberBark_N.jpg", tx.normal_map(hb_, 2.0), q=85)]
    return files

def ss_(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def _tex_rug_fringe(out, tx, w=1024, h=128):
    """0.6 m x 0.075 m of cotton warp fringe: knotted bundles every ~2.2 cm (tileable in U).
    Rendered at 2x with PIL lines, downsampled; alpha = threads."""
    from PIL import Image, ImageDraw, ImageFilter
    S = 2; W2, H2 = w * S, h * S; rng = np.random.default_rng(55)
    col = Image.new("L", (W2, H2), 0); al = Image.new("L", (W2, H2), 0)
    dc, da = ImageDraw.Draw(col), ImageDraw.Draw(al)
    px_m = W2 / .6; nb = int(.6 / .018)
    for bi in range(nb):
        x0 = (bi + .5) / nb * W2 + rng.normal(0, 4)
        knot_y = .012 * px_m + rng.normal(0, 3)
        sway = rng.normal(0, .25)
        for th in range(8):
            off = (th - 3.5) * .0019 * px_m
            L = (.05 + rng.uniform(-.008, .01)) * px_m
            pts = []
            for k in range(12):
                f = k / 11; y = f * (knot_y + L)
                spread = 0 if y < knot_y else (y - knot_y) / L
                x = x0 + off * (0.35 + 1.4 * spread) + sway * (y - knot_y) * (spread ** 1.5) * .5 + rng.normal(0, .6)
                pts.append((x, y))
            for dx in (-W2, 0, W2):
                q_ = [(a + dx, b) for a, b in pts]
                tone = int(205 + rng.uniform(-25, 30))
                dc.line(q_, fill=tone, width=max(2, int(.0021 * px_m))); da.line(q_, fill=255, width=max(2, int(.0021 * px_m)))
        for dx in (-W2, 0, W2):  # the knot
            kx, ky = x0 + dx, knot_y
            dc.ellipse([kx - .0045 * px_m, ky - .003 * px_m, kx + .0045 * px_m, ky + .003 * px_m], fill=190)
            da.ellipse([kx - .0045 * px_m, ky - .003 * px_m, kx + .0045 * px_m, ky + .003 * px_m], fill=255)
    # warp threads emerging from the binding before the knot: denser, straight
    c = np.asarray(col.resize((w, h), Image.LANCZOS)).astype(float) / 255
    a = np.asarray(al.resize((w, h), Image.LANCZOS)).astype(float) / 255
    base = np.array((236, 226, 204)) / 255
    rgb = base[None, None, :] * (0.55 + 0.5 * c[..., None])
    return [tx.save(out, "T_SG_RugFringe_BC.png", rgb, alpha=a)]

def _tex_rug_pile(out, tx, n=1024):
    """Carved-pile normal map for the rug, registered to T_Rug_BC's design (same layout maths as
    textures.tex_rug): tuft noise, a pile lay that drifts, crushed/abrash patches, and hand-carved
    grooves where colours meet (mid-century carved wool rugs)."""
    W, Lm = 2.74, 3.66
    v, u = np.mgrid[0:n, 0:n]; X = (u + 0.5) / n * W; Y = (v + 0.5) / n * Lm
    dx = np.minimum(X, W - X); dy = np.minimum(Y, Lm - Y); d = np.minimum(dx, dy)
    s_ = np.where(dx < dy, Y, X)
    lab = np.zeros((n, n), np.int8)
    t = (d - 0.07) / 0.22; inb = (t >= 0) & (t <= 1); lab[inb] = 1
    per = 0.22; fs = (s_ / per) % 1.0; dia = np.abs(fs - 0.5) * 2 + np.abs(t - 0.5) * 2
    lab[inb & (dia < 0.82)] = 2; lab[inb & (dia < 0.42)] = 3; lab[inb & (dia < 0.14)] = 4
    for a, b in ((0.29, 0.305), (0.05, 0.065)): lab[(d >= a) & (d < b)] = 5
    lab[d < 0.022] = 6
    fx = ((X - W / 2) / 0.34) % 1.0; fy = ((Y - Lm / 2) / 0.34 + 0.5 * (np.floor((X - W / 2) / 0.34) % 2)) % 1.0
    lab[(np.abs(fx - 0.5) < 0.18) & (np.abs(fy - 0.5) < 0.035) & (d > 0.42)] = 7
    from PIL import Image, ImageFilter
    L8 = Image.fromarray((lab * 30).astype(np.uint8))
    edge = (np.asarray(L8.filter(ImageFilter.FIND_EDGES)) > 0).astype(float)
    edge = np.asarray(Image.fromarray((edge * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1))).astype(float) / 255
    tuft = tx.noise(n, n, 0, seed=301, band=(n / 2.6, n / 5))          # ~4-6 mm tufts
    clump = tx.noise(n, n, 0, seed=302, band=(n / 9, n / 18))         # tuft clumps ~2 cm
    lay = tx.noise(n, n, 2.8, seed=303)                                 # pile lay drift
    crush = np.clip(tx.noise(n, n, 2.2, seed=304) - .8, 0, None)         # crushed traffic patches
    hgt = .55 * tuft + .35 * clump - 2.4 * np.clip(edge * 1.6, 0, 1) - .5 * crush
    hgt -= 1.2 * (lab == 6)  # binding sits a touch lower than the pile
    nm = tx.normal_map(hgt, 1.3)
    # pile lay: tilt normals a little along a slowly varying direction (reads as sheen shift)
    nm[..., 0] += .04 * lay; nm[..., 1] += .03 * lay
    return [tx.save(out, "T_SG_RugPile_N.jpg", np.clip(nm, 0, 1), q=86)]

# ====================================================================== SOFA
SOFA_CW = 1.88 / 3

def _seat_deform(w, h, d, crown, sag, sag_c, wrinkle, side_bulge, seed):
    rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, 4)
    hx, hz = w / 2, d / 2
    def f(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        fx = np.clip(1 - (x / hx) ** 2, 0, 1) ** 0.7; fz = np.clip(1 - (z / hz) ** 2, 0, 1) ** 0.7
        up = np.clip(y / h, 0, 1)
        # crown (upper half inflates), slight bottom crown so it rocks on the deck less obviously
        P[:, 1] = y + crown * fx * fz * up ** 1.5
        # boxing bulge outward at mid height
        mid = np.clip(1 - ((y - h / 2) / (h / 2)) ** 2, 0, 1)
        P[:, 0] += np.sign(x) * side_bulge * mid * (np.abs(x) / hx) ** 6
        P[:, 2] += np.sign(z) * side_bulge * mid * (np.abs(z) / hz) ** 6
        # sit sag: soft dent, a little forward of centre; the front edge rolls down with it
        g = np.exp(-(((x - sag_c[0]) / (0.45 * hx)) ** 2 + ((z - sag_c[1]) / (0.75 * hz)) ** 2))
        P[:, 1] -= sag * g * up ** 2
        # front boxing: compression wrinkles below the top seam, strongest in front of the sag,
        # slightly diagonal, fading toward the bottom seam
        front = smooth(hz * 0.72, hz, z)
        yy = smooth(0.15 * h, 0.85 * h, y)
        xs = x + (h - y) * 0.35 * np.sign(x - sag_c[0])
        wav = np.sin(xs * 82 + ph[0]) * 0.65 + np.sin(xs * 141 + ph[1]) * 0.35
        env = np.exp(-((x - sag_c[0]) / (0.6 * hx)) ** 4)
        P[:, 2] += wrinkle * front * yy * wav * env
        P[:, 1] += 0.5 * wrinkle * front * wav * env * smooth(0.7 * h, h, y)
        # faint drag lines on the top panel running back from the front edge
        top = smooth(0.8 * h, h, y)
        P[:, 1] -= 0.35 * wrinkle * top * (0.5 + 0.5 * np.sin(xs * 60 + ph[2])) * smooth(0.0, hz, z) * env
        return P
    return f

def _back_deform(w, h, d, crown, dent, seed):
    """Back cushion modelled lying flat (thickness along Y); rotated upright afterwards."""
    rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, 3)
    hx, hz = w / 2, d / 2
    def f(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        fx = np.clip(1 - (x / hx) ** 2, 0, 1) ** 0.6; fz = np.clip(1 - (z / hz) ** 2, 0, 1) ** 0.6
        up = np.clip(y / h, 0, 1)
        P[:, 1] = y + crown * fx * fz * up ** 1.3 - 0.35 * crown * fx * fz * (1 - up) ** 1.3
        mid = np.clip(1 - ((y - h / 2) / (h / 2)) ** 2, 0, 1)
        P[:, 0] += np.sign(x) * 0.004 * mid * (np.abs(x) / hx) ** 6
        # lumbar dent (z>0 is the lower end once stood up)
        g = np.exp(-((x / (0.5 * hx)) ** 2 + ((z - 0.25 * hz) / (0.45 * hz)) ** 2))
        P[:, 1] -= dent * g * up ** 2
        # top edge (z<0) slumps forward a little: soft, irregular
        tz = smooth(0.6 * hz, hz, -z)
        P[:, 1] += 0.006 * tz * np.sin(x * 9 + ph[0]) * up
        return P
    return f

def sofa(q):
    cw = SOFA_CW; ms = []
    wool = "M_WoolTeal"
    # ---- frame: deck/base, arms, back frame (upholstered, rounded) -------------------------------
    sg = Lq(q, 3, 2, 1)
    ms.append(put(rbox(1.9, .19, .9, .02, Lq(q, 2, 1, 1), wool, div=(Lq(q, 2, 1, 0), 0, Lq(q, 1, 0, 0))), T(0, .12, 0)))
    for sx in (-1, 1):
        arm = rbox(.16, .48, .9, .035, sg, wool, div=(0, Lq(q, 2, 1, 0), Lq(q, 4, 2, 0)), bulge=Lq(q, .004, .003, 0), bulge_axis=0)
        ms.append(put(arm, T(sx * 1.02, .12, 0)))
        if q < 2:  # welt on the seam between the arm's front panel and its top/sides
            ms.append(tube(u_seam(sx * 1.02, .12, .08, .24, .035, .45, Lq(q, 5, 3), .0045), .0045, Lq(q, 6, 4), wool, caps=(True, True)))
        for sz in (-1, 1):
            ms += leg((sx * 1.0, .125, sz * .36), (sx * 1.03, 0, sz * .39), .02, .013, Lq(q, 10, 7, 5), ferrule=Lq(q, .025, .025, 0))
    ms.append(put(rbox(1.88, .36, .16, .03, Lq(q, 2, 1, 1), wool, div=(Lq(q, 2, 1, 0), 0, 0)), T(0, .31, -.37)))
    # ---- seat cushions ---------------------------------------------------------------------------
    nx, nxb, nz, nc = Lq(q, 18, 10, 4), Lq(q, 4, 4, 2), Lq(q, 9, 6, 3), Lq(q, 4, 2, 1)
    wr = Lq(q, .0045, .0045, 0)
    for i, sxc in enumerate((-1, 0, 1)):
        w, h, d = .62, .118, .74
        df = _seat_deform(w, h, d, crown=.013, sag=Lq(q, .02, .02, .014), sag_c=(0.015 * (i - 1), .07), wrinkle=Lq(q, .005, .003, 0),
                          side_bulge=.004, seed=11 + i)
        cm, info = cushion(w, h, d, .055, .028, nx, nz, nc, nxb=nxb, cap_rings=Lq(q, 4, 3, 2), side_rows=Lq(q, 1, 1, 0), bot_rings=1,
                           deform=df, mat=wool, welt_r=wr, welt_seg=Lq(q, 5, 4, 3), bot_welt=lambda P: P[:, 2] > .2,
                           top_welt=lambda P: P[:, 2] > -.3)
        ms += [put(m, T(sxc * cw, .31, .08)) for m in cm]
    # ---- back cushions (built lying down: d = height of cushion, h = thickness) ------------------
    a = D(-12)
    for i, sxc in enumerate((-1, 0, 1)):
        w, h, d = .62, .16, .40
        df = _back_deform(w, h, d, crown=Lq(q, .02, .02, .015), dent=Lq(q, .012, .01, 0), seed=21 + i)
        cm, info = cushion(w, h, d, .055, .035, Lq(q, 10, 6, 4), Lq(q, 6, 4, 2), nc, cap_rings=Lq(q, 3, 2, 2), side_rows=Lq(q, 1, 1, 0), bot_rings=1,
                           deform=df, mat=wool, welt_r=wr, welt_seg=Lq(q, 5, 4, 3), welt_seg_bot=Lq(q, 4, 3, 3))
        # lying cushion: +Y = front face, -Z = top edge. Rx(90) stands it up, then it leans back.
        ms += [put(m, T(sxc * cw, .62, -.246), Rx(a), Rx(D(90)), T(0, -h / 2, 0)) for m in cm]
    hulls = [hull_box(0, .215, 0, 1.88, .43, .9), hull_box(0, .555, -.30, 1.88, .49, .30)] + [hull_box(sx * 1.02, .30, 0, .16, .60, .9) for sx in (-1, 1)]
    return ms, hulls

# ====================================================================== LOUNGE CHAIR
CH_SIDE = [(0, .37), (.56, .335), (.615, .30), (.62, -.16), (.55, -.22), (0, -.38)]
def _chair_leg_z(y, front):
    P = chaikin([(0, yy, zz) for yy, zz in CH_SIDE], 3)
    sel = P[:, 2] > .2 if front else P[:, 2] < -.2
    Q = P[sel]; o = np.argsort(Q[:, 1]); return float(np.interp(y, Q[o, 1], Q[o, 2]))

def lounge_chair(q):
    seg = Lq(q, 10, 8, 6); ms = []; wal = "M_Walnut"; lea = "M_LeatherCognac"
    zf, zr = _chair_leg_z(.31, True), _chair_leg_z(.27, False)
    for sx in (-1, 1):
        x = sx * .39
        path = chaikin([(x, yy, zz) for yy, zz in CH_SIDE], Lq(q, 2, 2, 1))
        rad = .013 + .008 * np.clip(path[:, 1] / .6, 0, 1)
        ms.append(tube(path, rad, seg, wal, shape=OCT if q < 2 else None))
        ms.append(put(rbox(.075, .022, .5, Lq(q, .008, .006, 0), Lq(q, 3, 1, 0), wal, grain=2), T(x, .62, .05)))
        ms.append(tube([(sx * .33, .262, -.296), (sx * .33, .85, -.42)], [.017, .014], seg, wal))
        if q < 2:
            # joinery: two walnut dowel plugs through the armrest into the frame, flush-proud 0.4 mm,
            # and the wedged through-tenon of the front stretcher showing on the leg's outer face
            for zz in (.255, -.12):
                plug = lathe([(0, 0), (.0055, 0), (.0055, .0006), (.0045, .001), (0, .001)], Lq(q, 12, 8), wal, sharp=60)
                plug.UV = plug.P[:, [0, 2]] * 0.2 + (.31, .07)  # end grain: squashed, offset sample of the walnut
                ms.append(put(plug, T(x, .6418, zz)))
            ten = put(rbox(.002, .026, .016, .0008, 1, wal, grain=1, center=True), T(sx * .4064, .31, zf))
            ten.UV = ten.P[:, [1, 2]] * 0.25 + (.4, .2); ms.append(ten)
            ms.append(put(box(.0006, .022, .0012, "M_PaintBlack", center=True), T(sx * .4077, .31, zf)))
            ten2 = put(rbox(.002, .026, .016, .0008, 1, wal, grain=1, center=True), T(sx * .4045, .27, zr))
            ten2.UV = ten2.P[:, [1, 2]] * 0.25 + (.1, .5); ms.append(ten2)
    ms.append(tube([(-.39, .31, zf), (.39, .31, zf)], .016, seg, wal))
    ms.append(tube([(-.39, .27, zr), (.39, .27, zr)], .016, seg, wal))
    ms.append(tube([(-.34, .84, -.415), (.34, .84, -.415)], .015, seg, wal))
    # ---- rubber webbing deck: straps wrap over the front and rear stretchers -------------------------
    tilt = math.atan2((.31 - .27), (zf - zr)); yb_front = .31 + .016 + .0025
    yb = lambda z: yb_front - (zf - z) * math.tan(tilt)
    if q < 2:
        for xs in np.linspace(-.27, .27, 5):
            pts = [(xs, .31 - .004, zf + .019)] + [(xs, .31 + .0185 * math.sin(a), zf + .0185 * math.cos(a)) for a in np.linspace(D(10), D(90), 4)]
            pts += [(xs, yb(z) - .0012, z) for z in np.linspace(zf - .03, zr + .03, 6)]
            pts += [(xs, .27 + .0185 * math.sin(a), zr + .0185 * math.cos(a)) for a in np.linspace(D(90), D(170), 4)]
            pts += [(xs, .27 - .004, zr - .019)]
            ms.append(ribbon(np.array(pts), (1, 0, 0), .05, .0024, "M_SG_Webbing"))
        for yy in (.48, .70):  # back webbing between the back posts, behind the back cushion
            zc = -.296 - (yy - .262) / (.85 - .262) * (.42 - .296)
            ms.append(ribbon(np.array([(-.345, yy, zc + .006), (-.33, yy, zc + .0185), (.33, yy, zc + .0185), (.345, yy, zc + .006)]),
                             (0, 1, .2), .05, .0024, "M_SG_Webbing"))
    # ---- leather cushions ----------------------------------------------------------------------------
    nx, nxb, nz, nc = Lq(q, 18, 10, 4), Lq(q, 6, 4, 2), Lq(q, 9, 6, 3), Lq(q, 4, 2, 1)
    wr = Lq(q, .0038, .0038, 0); st = [(12, True), (62, True)] if q == 0 else []
    w, h, d = .735, .105, .60
    df = _seat_deform(w, h, d, crown=.012, sag=Lq(q, .016, .016, .012), sag_c=(0, .05), wrinkle=Lq(q, .004, .0025, 0), side_bulge=.003, seed=5)
    cm, _ = cushion(w, h, d, .05, .022, nx, nz, nc, nxb=nxb, cap_rings=Lq(q, 4, 3, 2), side_rows=Lq(q, 1, 1, 0), bot_rings=1, deform=df,
                    mat=lea, welt_r=wr, welt_seg=Lq(q, 5, 4, 3), bot_welt=lambda P: P[:, 2] > -.2, stitch=st)
    ms += [put(m, T(0, yb(.03), .03), Rx(-tilt)) for m in cm]
    w, h, d = .64, .095, .50
    df = _back_deform(w, h, d, crown=.016, dent=Lq(q, .01, .008, 0), seed=6)
    cm, _ = cushion(w, h, d, .05, .022, Lq(q, 12, 8, 4), Lq(q, 6, 4, 2), nc, cap_rings=Lq(q, 3, 2, 2), side_rows=Lq(q, 1, 1, 0), bot_rings=1,
                    deform=df, mat=lea, welt_r=wr, welt_seg=Lq(q, 5, 4, 3), welt_seg_bot=Lq(q, 4, 3, 3), stitch=[(12, True)] if q == 0 else [])
    ms += [put(m, T(0, .625, -.287), Rx(D(-16)), Rx(D(90)), T(0, -h / 2, 0)) for m in cm]
    hulls = [hull_box(0, .22, 0, .76, .44, .78), hull_box(0, .62, -.36, .70, .46, .14)] + [hull_box(sx * .39, .315, 0, .05, .63, .76) for sx in (-1, 1)]
    return ms, hulls

# ====================================================================== PILLOWS
def pillow(w, hgt, mat, seed=0):
    """Knife-edge throw pillow with a self-welt (piping) seam, filled corners with soft dog-ears,
    corner drag wrinkles; closed by hand along the welt seam (no zipper). Upright, front +Z,
    origin bottom centre."""
    T0 = .34 * min(w, hgt) / 2
    def build(q):
        rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, 6)
        n = Lq(q, 18, 12, 9)
        g = np.sin(np.linspace(-math.pi / 2, math.pi / 2, n + 1))  # denser toward the seam
        def panel(us, vs, back):
            u, v = np.meshgrid(us, vs, indexing="ij"); u = u.ravel(); v = v.ravel()
            # plan shape: gently pinched sides, corners pulled out into dog-ears
            corner = (np.abs(u) * np.abs(v)) ** 6
            x = w / 2 * u * (1 - .045 * (1 - v * v) + .035 * corner)
            y = hgt / 2 * v * (1 - .045 * (1 - u * u) + .035 * corner)
            f = np.clip(1 - u * u, 0, 1) ** .42 * np.clip(1 - v * v, 0, 1) ** .42
            z = T0 * f * (1 + .03 * np.sin(u * 4.1 + v * 3.3 + ph[0]))
            if q < 2:  # drag wrinkles fanning in from each corner
                for cu in (-1, 1):
                    for cv in (-1, 1):
                        du, dv = u - cu, v - cv; r = np.sqrt(du * du + dv * dv)
                        ang = np.arctan2(dv, du)
                        env = np.exp(-(r / .55) ** 2) * smooth(.02, .15, r)
                        z += T0 * .06 * env * np.sin(ang * 7 + ph[1] + cu * 1.3 + cv * .7)
            y = y - .012 * (u * u) * (1 + v) * .5  # settles a little under its own weight
            P = np.c_[x, y + hgt / 2, z * (-1 if back else 1)]
            nu, nv = len(us), len(vs); I = []
            for i in range(nu - 1):
                for j in range(nv - 1):
                    a = i * nv + j; b = a + 1; c = a + nv; d = c + 1
                    I += [(a, c, d), (a, d, b)]
            m = Mesh(P, np.zeros_like(P), P[:, [0, 1]].copy(), np.array(I), mat)
            t = P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            if (fn[:, 2].sum() < 0) != back: m.I = m.I[:, ::-1].copy()
            return m, u.reshape(nu, nv), P.reshape(nu, nv, 3)
        front, _, PF = panel(g, g, False)
        back, _, _ = panel(g, g, True)
        m = merge([front, back]); m.N[:] = (0, 0, 1); weld_normals(m)
        out = [m]
        if q < 2:  # welt along the perimeter seam
            ring = np.vstack([PF[:, 0], PF[-1, 1:], PF[::-1, -1][1:], PF[0, ::-1][1:-1]])
            ring = np.roll(ring, -len(ring) // 8, axis=0)
            out.append(tube(np.vstack([ring, ring[:1]]), Lq(q, .0048, .0045), Lq(q, 6, 4), mat, caps=(False, False)))
        lo = min(mm.P[:, 1].min() for mm in out)
        out = [put(mm, T(0, -lo, 0)) for mm in out]
        return out, [hull_box(0, hgt / 2, 0, w, hgt, 2 * T0)]
    return build

# ====================================================================== THROWS
def thick_sheet(S, t, mat, uv_scale=1.0, thick=None):
    """Cloth with real thickness from a centreline grid S (nu, nv, 3): top/bottom shells offset along
    the sheet normal by +-t/2 and half-round edges all around. `thick` optional (nu, nv) multiplier."""
    S = np.asarray(S, float); nu, nv = S.shape[:2]
    du = np.gradient(S, axis=0); dv = np.gradient(S, axis=1)
    n = np.cross(du, dv); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    th = (t if thick is None else t * np.asarray(thick)[..., None]) / 2 if True else 0
    th = np.broadcast_to(th if np.ndim(th) else np.full((nu, nv, 1), th), (nu, nv, 1))
    top, bot = S + n * th, S - n * th
    Lu = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S.mean(1), axis=0), axis=1))]
    Lv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S.mean(0), axis=0), axis=1))]
    U, V = np.meshgrid(Lu, Lv, indexing="ij"); UVg = np.dstack([U, V]).reshape(-1, 2) * uv_scale
    def grid_mesh(G, N, UV):
        I = []
        for i in range(nu - 1):
            for j in range(nv - 1):
                a = i * nv + j; b = a + 1; c = a + nv; d = c + 1; I += [(a, c, d), (a, d, b)]
        return fix_winding(Mesh(G.reshape(-1, 3), N.reshape(-1, 3), UV, I, mat))
    parts = [grid_mesh(top, n, UVg), grid_mesh(bot, -n, UVg)]
    # boundary edges: (indices along the side, outward in-plane direction)
    sides = [(lambda k: (0, k), nv, -du[0]), (lambda k: (nu - 1, k), nv, du[-1]), (lambda k: (k, 0), nu, -dv[:, 0]), (lambda k: (k, nv - 1), nu, dv[:, -1])]
    for ij, cnt, out in sides:
        idx = [ij(k) for k in range(cnt)]
        o = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
        A = np.array([top[i, j] for i, j in idx]); B = np.array([bot[i, j] for i, j in idx]); C = np.array([S[i, j] for i, j in idx])
        hw = np.array([th[i, j, 0] for i, j in idx])[:, None]
        M_ = C + o * hw * 0.9
        nn = np.array([n[i, j] for i, j in idx])
        rows = [A, M_, B]; norms = [nn * .7 + o * .3, o, -nn * .7 + o * .3]
        P = np.vstack(rows); N = np.vstack(norms)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] * uv_scale
        UV = np.vstack([np.c_[L, np.full(cnt, r * .006)] for r in range(3)])
        I = []
        for r in range(2):
            for k in range(cnt - 1):
                a = r * cnt + k; b = a + 1; c = a + cnt; d = c + 1; I += [(a, b, d), (a, d, c)]
        parts.append(fix_winding(Mesh(P, N, UV, I, mat)))
    m = merge(parts); return weld_normals(m), n

def tassels(roots, dirs, length, width, segs, mat, rng, collide=None, gravity=1.0, up=(0, 1, 0), uv_u=(.0, .006), stiff=.35, round_seg=0):
    """Fringe: one flat tapered strand per root, bending under gravity; collide(p) -> pushed point."""
    out = []; g = np.array((0, -1.0, 0)); up = np.array(up, float)
    for p0, d0 in zip(roots, dirs):
        L = length * rng.uniform(.85, 1.1); st = L / segs; d = np.array(d0, float); d /= np.linalg.norm(d)
        sway = rng.normal(0, .25, 3) * (1, 0, 1)
        pts = np.array([np.array(p0, float) + d * st * k for k in range(segs + 1)])
        for it in range(60):  # position-based relaxation: gravity, inextensible links, bend stiffness, collisions
            pts[1:] += (g * gravity + sway * .3) * st * .25
            for k in range(1, segs + 1):
                prev = pts[k - 1]; want = d if k == 1 else (pts[k - 1] - pts[k - 2]) / st
                v = pts[k] - prev; v = v / (np.linalg.norm(v) + 1e-12)
                v = v * (1 - stiff) + want * stiff; v /= np.linalg.norm(v) + 1e-12
                pts[k] = prev + v * st
                if collide is not None: pts[k] = collide(pts[k])
        pts = list(pts)
        P = np.array(pts)
        if round_seg:  # twisted yarn bundle: knot at the root, tapering, frayed tip
            r = width / 2 * np.interp(np.linspace(0, 1, len(P)), [0, .12, .2, 1], [1.25, 1.3, .95, .6])
            tb = tube(P, r, round_seg, mat, caps=(False, True))
            tb.UV = np.c_[tb.UV[:, 0] * 1.5 + tb.UV[:, 1] * .05 + rng.uniform(0, .4), tb.UV[:, 1] * .03 + rng.uniform(0, .4)]
            out.append(tb); continue
        tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        a = np.cross(tg, up); bad = np.linalg.norm(a, axis=1) < .2
        a[bad] = np.cross(tg[bad], (1, 0, 0)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        wdt = width * np.linspace(1, .55, len(P))[:, None]
        A, B = P - a * wdt / 2, P + a * wdt / 2; nrm = np.cross(a, tg)
        K = len(P); Pm = np.vstack([A, B]); Nm = np.vstack([nrm, nrm])
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        UV = np.r_[np.c_[np.full(K, uv_u[0]), s_], np.c_[np.full(K, uv_u[1]), s_]]
        I = [(k, k + 1, K + k + 1) for k in range(K - 1)] + [(k, K + k + 1, K + k) for k in range(K - 1)]
        out.append(fix_winding(Mesh(Pm, Nm, UV, I, mat)))
    return out

def _snake(sp, t, depth, front_end):
    """Centreline (z, y) of a three-layer folded throw: bottom layer -> front fold -> middle layer ->
    back fold -> top layer ending at z = front_end. Returns points and per-point 'fold' weight."""
    zf = depth / 2 - sp / 2 - t / 2; y1 = t / 2; pts = []; fw = []
    def line(z0, z1, y, n):
        for k in range(n): f = k / n; pts.append((z0 + (z1 - z0) * f, y)); fw.append(0.0)
    def turn(zc, yc, a0, a1, n, rz):
        for k in range(n):
            a = D(a0 + (a1 - a0) * k / n); pts.append((zc + rz * math.cos(a), yc + sp / 2 * math.sin(a))); fw.append(1.0)
    rz = sp / 2 * 1.35  # folds are puffier than the layer pitch
    zl = zf - rz + sp / 2
    line(-zf - .012, zl, y1, 7); turn(zl, y1 + sp / 2, -90, 90, 8, rz)
    line(zl, -zl, y1 + sp, 7); turn(-zl, y1 + 1.5 * sp, -90, -270, 8, rz)
    line(-zl, front_end, y1 + 2 * sp, 7); pts.append((front_end, y1 + 2 * sp)); fw.append(0.0)
    return np.array(pts), np.array(fw), (zl, y1 + sp / 2, rz)

def throw_folded(q):
    rng = np.random.default_rng(4); t, sp, W, Dp = .016, .0205, .50, .35
    nz = Lq(q, 1, 2, 4)
    zy, fw, (zl, yc1, rz) = _snake(sp, t, Dp, .135)
    zy, fw = zy[::nz], fw[::nz]
    if q: zy = np.vstack([zy, [(.135, t / 2 + 2 * sp)]]); fw = np.r_[fw, 0]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(zy, axis=0), axis=1))]
    xs = np.linspace(-W / 2, W / 2, Lq(q, 17, 9, 4))
    ph = rng.uniform(0, 6.28, 8)
    S = np.zeros((len(xs), len(zy), 3))
    for i, x in enumerate(xs):
        shift = .006 * np.sin(s * 4.2 + ph[0]) + .003 * np.sin(s * 9.1 + ph[1])  # layers not perfectly aligned
        zz = zy[:, 0] + .004 * np.sin(x * 9 + ph[2]) * np.sign(zy[:, 0]) * smooth(.05, .15, np.abs(zy[:, 0]))
        lift = .0035 * smooth(.08, .16, np.abs(zy[:, 0])) * (zy[:, 1] > .015)   # puffy toward the folds => middle sags
        wav = .0018 * np.sin(x * 23 + s * 7 + ph[3]) + .0012 * np.sin(x * 41 - s * 11 + ph[4])
        edge = -.003 * smooth(.20, .25, abs(x)) * (zy[:, 1] > .015)               # loose selvages droop a touch
        S[i, :, 0] = x + shift * (abs(x) / (W / 2)) ** 2
        S[i, :, 1] = zy[:, 1] + (lift + wav + edge) * (1 - .6 * fw) + (0 if q else 0)
        S[i, :, 2] = zz
    S[:, :, 1] = np.maximum(S[:, :, 1], t / 2)
    m, nrm = thick_sheet(S, t, "M_KnitOat")
    if np.einsum("ij,ij->i", m.N, m.P - m.P.mean(0)).mean() < 0: pass
    ms = [m]
    if q < 2:
        ytop = t / 2 + 2 * sp
        def col_front(p):
            c = np.array((0, yc1, zl)); r = rz + t / 2 + .003
            dz, dy = p[2] - zl, p[1] - yc1; d = math.hypot(dz, dy)
            if p[2] > zl - .01 and d < r: p = p.copy(); p[2] = zl + dz / d * r; p[1] = yc1 + dy / d * r
            p[1] = max(p[1], .0025); return p
        n_t = Lq(q, 13, 9); xr = np.linspace(-W / 2 + .02, W / 2 - .02, n_t) + rng.normal(0, .002, n_t)
        roots = [(x, ytop - .002, .128) for x in xr]
        ms += tassels(roots, [(0, -.3, 1)] * n_t, .085, .0075, Lq(q, 7, 4), "M_KnitOat", rng, col_front, gravity=1.0, stiff=.25,
                      round_seg=Lq(q, 5, 4))
        roots = [(x, t / 2 - .002, S[0, 0, 2] + .006) for x in xr]
        ms += tassels(roots, [(rng.normal(0, .35), -.4, -1) for _ in range(n_t)], .065, .0075, Lq(q, 5, 3), "M_KnitOat", rng,
                      lambda p: np.array((p[0], max(p[1], .0035), p[2])), gravity=1.0, stiff=.3, round_seg=Lq(q, 5, 4))
    lo = min(mm.P[:, 1].min() for mm in ms)
    ms = [put(mm, T(0, -lo, 0)) for mm in ms]
    return ms, [hull_box(0, .033, 0, W, .066, Dp)]

def _sofa_seat_top(x, z):
    """Top surface height of the rebuilt east seat cushion at sofa-space (x, z)."""
    w, h, d = .62, .118, .74; re = .028
    xl, zl = x - SOFA_CW, z - .08
    over = np.clip(np.abs(xl) - (w / 2 - re), 0, re - 1e-4)
    yb = h - (re - np.sqrt(re * re - over * over))
    P = np.c_[np.clip(xl, -w / 2, w / 2), yb, np.clip(zl, -d / 2, d / 2)]
    df = _seat_deform(w, h, d, crown=.013, sag=.02, sag_c=(0.015, .07), wrinkle=0, side_bulge=.004, seed=13)
    return df(P)[:, 1] + .31

def throw_draped(q):
    """Chunky-knit throw over the sofa's east arm, authored in Sofa_3Seat space."""
    rng = np.random.default_rng(9); t = .013; ph = rng.uniform(0, 6.28, 8)
    nz = Lq(q, 22, 12, 6); zs = np.linspace(-.075, .435, nz + 1)
    g = t / 2 + .0015
    # cross path in (x, y): seat -> inner arm face -> rounded top -> outer face, hanging away a little
    path = []
    for x in np.linspace(.765, .895, Lq(q, 5, 3, 2)): path.append((x, None))
    cx, cy = .94 - g - .032, .44 + g + .032  # fillet where the seat cushion meets the arm
    for a in np.linspace(D(-60), D(0), Lq(q, 4, 3, 2))[:-1]: path.append((cx + .032 * math.cos(a), cy + .032 * math.sin(a)))
    for y in np.linspace(cy, .55, Lq(q, 3, 2, 1)): path.append((.94 - g, y))
    for a in np.linspace(180, 90, Lq(q, 5, 3, 2)): path.append((.975 + (.035 + g) * math.cos(D(a)), .565 + (.035 + g) * math.sin(D(a))))
    for a in np.linspace(90, 0, Lq(q, 5, 3, 2))[1:]: path.append((1.065 + (.035 + g) * math.cos(D(a)), .565 + (.035 + g) * math.sin(D(a))))
    for y in np.linspace(.53, .245, Lq(q, 9, 5, 3)):
        f = (.565 - y) / .32; path.append((1.10 + g + .03 * f ** 1.6, y))
    nu = len(path); S = np.zeros((nu, nz + 1, 3))
    for i, (x, y) in enumerate(path):
        for j, z in enumerate(zs):
            yy = _sofa_seat_top(np.array([x]), np.array([z]))[0] + g if y is None else y
            S[i, j] = (x, yy, z)
    # follow the arm's upholstery crown (rbox bulge .004 on the X faces)
    yy_, zz_ = S[:, :, 1], S[:, :, 2]
    fb = (np.clip(1 - ((yy_ - .36) / .24) ** 2, 0, 1) * np.clip(1 - (zz_ / .45) ** 2, 0, 1)) ** .7
    onarm = (S[:, :, 0] > .925) & (yy_ > .44)
    S[:, :, 0] += onarm * np.sign(S[:, :, 0] - 1.02) * .0042 * fb
    # hanging part: soft vertical folds that deepen toward the hem, hem line not ruler straight
    hang = np.clip((.565 - S[:, :, 1]) / .32, 0, 1) * (S[:, :, 0] > 1.09)
    zz = S[:, :, 2]
    wave = np.sin(zz * 34 + ph[0]) * .65 + np.sin(zz * 61 + ph[1]) * .35
    S[:, :, 0] += .022 * hang ** 1.3 * (wave * .5 + .5)
    S[:, :, 1] += .012 * hang ** 2 * np.sin(zz * 21 + ph[2])
    # free side edges hang a touch lower and curl outward; seat part has a couple of soft ripples
    edge = np.maximum(smooth(.36, .435, zz), smooth(-.0, -.075, zz))
    S[:, :, 1] -= .02 * edge * hang
    S[:, :, 0] += .006 * edge * hang
    seat = (S[:, :, 0] < .93)
    S[:, :, 1] += seat * .006 * np.clip(np.sin(zz * 15 + ph[3] + S[:, :, 0] * 30), 0, 1)
    m, nrm = thick_sheet(S, t, "M_KnitOat", thick=None)
    ms = [m]
    if q < 2:
        n_t = Lq(q, 13, 8)
        zr = np.linspace(zs[0] + .015, zs[-1] - .015, n_t) + rng.normal(0, .002, n_t)
        jj = np.interp(zr, zs, np.arange(nz + 1))
        bottom = np.array([S[-1, int(round(j))] for j in jj]); bottom[:, 2] = zr
        ms += tassels([b + (0, .004, 0) for b in bottom], [(.05, -1, 0)] * n_t, .085, .0075, Lq(q, 7, 4), "M_KnitOat", rng,
                      lambda p: np.array((max(p[0], 1.105), p[1], p[2])), gravity=1.0, stiff=.3, round_seg=Lq(q, 5, 4))
        first = np.array([S[0, int(round(j))] for j in jj]); first[:, 2] = zr
        def on_seat(p):
            p = p.copy(); p[1] = max(p[1], _sofa_seat_top(np.array([p[0]]), np.array([p[2]]))[0] + .0035); return p
        ms += tassels([f_ + (.004, -.002, 0) for f_ in first], [(-1, -.3, rng.normal(0, .3)) for _ in range(n_t)], .075, .0075, Lq(q, 5, 3),
                      "M_KnitOat", rng, on_seat, gravity=1.0, stiff=.3, round_seg=Lq(q, 5, 4))
    return ms, []

# ====================================================================== RUG
RUG_W, RUG_L, RUG_H = 2.74, 3.66, .012

def _rug_lift(x, z):
    """Edge curl and ripple (metres): corners lift a few mm, long edges have a lazy wave."""
    W, L = RUG_W / 2, RUG_L / 2
    dx, dz = W - np.abs(x), L - np.abs(z)
    corner = np.exp(-(dx / .16) ** 2 - (dz / .16) ** 2)
    edge_x = np.exp(-(dx / .07) ** 2); edge_z = np.exp(-(dz / .07) ** 2)
    lift = .0065 * corner * (1 + .3 * np.sign(x) * np.sign(z))
    lift += .0022 * edge_x * np.clip(np.sin(z * 4.1 + 1.3 + np.sign(x)), 0, None) + .0016 * edge_z * np.clip(np.sin(x * 5.3 + .4), 0, None)
    lift += .0012 * np.clip(np.sin(x * 2.1 + .7) * np.sin(z * 1.7 + .2), 0, None) * (1 - np.exp(-(np.minimum(dx, dz) / .4) ** 2))
    return lift

def rug(q):
    W, L, H = RUG_W, RUG_L, RUG_H; rng = np.random.default_rng(12)
    nu, nv = Lq(q, 26, 16), Lq(q, 34, 22)
    xs = np.linspace(-W / 2, W / 2, nu + 1); zs = np.linspace(-L / 2, L / 2, nv + 1)
    # densify toward the edges so the curl stays smooth
    f = lambda a, h: np.sign(a) * h * (1 - (1 - np.abs(a) / h) ** 1.35)
    xs, zs = f(xs, W / 2), f(zs, L / 2)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    ins = .006  # pile surface stops under the binding cord
    Xi = np.clip(X, -W / 2 + ins, W / 2 - ins); Zi = np.clip(Z, -L / 2 + ins, L / 2 - ins)
    Y = H + _rug_lift(Xi, Zi) - .0015 * (np.maximum(np.abs(Xi) / (W / 2), np.abs(Zi) / (L / 2)) > .995)
    P = np.c_[Xi.ravel(), Y.ravel(), Zi.ravel()]
    I = []
    for i in range(nu):
        for j in range(nv):
            a = i * (nv + 1) + j; b = a + 1; c = a + nv + 1; d = c + 1; I += [(a, b, d), (a, d, c)]
    top = Mesh(P, np.tile((0, 1.0, 0), (len(P), 1)), np.c_[P[:, 0] / W + .5, P[:, 2] / L + .5], I, "M_SG_Rug")
    top = fix_winding(top); weld_normals(top)
    ms = [top]
    if q < 1 or True:
        # backing (only visible where an edge lifts): coarse grid following the same lift
        bu, bv = Lq(q, 8, 3), Lq(q, 10, 4)
        bx, bz = np.meshgrid(np.linspace(-W / 2 + ins, W / 2 - ins, bu + 1), np.linspace(-L / 2 + ins, L / 2 - ins, bv + 1), indexing="ij")
        BP = np.c_[bx.ravel(), _rug_lift(bx, bz).ravel(), bz.ravel()]
        BI = []
        for i in range(bu):
            for j in range(bv):
                a = i * (bv + 1) + j; b = a + 1; c = a + bv + 1; d = c + 1; BI += [(a, d, b), (a, c, d)]
        bot = fix_winding(Mesh(BP, np.tile((0, -1.0, 0), (len(BP), 1)), np.c_[BP[:, 0] / W + .5, BP[:, 2] / L + .5] * 0 + (.003, .003), BI, "M_SG_Rug"))
        ms.append(bot)
    # bound edge: a serged cord all round, coloured by the texture's binding band
    per = []
    nb_x, nb_z = Lq(q, 20, 12), Lq(q, 26, 16)
    hw, hl = W / 2 - .0055, L / 2 - .0055
    for k in range(nb_x): per.append((-hw + 2 * hw * k / nb_x, hl))
    for k in range(nb_z): per.append((hw, hl - 2 * hl * k / nb_z))
    for k in range(nb_x): per.append((hw - 2 * hw * k / nb_x, -hl))
    for k in range(nb_z): per.append((-hw, -hl + 2 * hl * k / nb_z))
    per = np.array(per); cr = H * .58
    path = np.c_[per[:, 0], cr + _rug_lift(per[:, 0], per[:, 1]) * .97, per[:, 1]]
    path = np.vstack([path, path[:1]])
    cord = tube(path, np.full(len(path), cr) * np.r_[1, 1, 1].repeat(1)[0], Lq(q, 6, 4), "M_SG_Rug", caps=(False, False),
                shape=[(math.cos(a), .9 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, Lq(q, 6, 4) + 1)[:-1]])
    cu = np.clip(cord.P[:, 0] / W + .5, .002, .998); cv = np.clip(cord.P[:, 2] / L + .5, .002, .998)
    # pull the UVs into the dark binding band of the texture (outer 2 cm)
    cu = np.where(cu < .5, np.minimum(cu, .004), np.maximum(cu, .996)) * (np.abs(cord.P[:, 0]) > W / 2 - .03) + cu * (np.abs(cord.P[:, 0]) <= W / 2 - .03)
    cv = np.where(cv < .5, np.minimum(cv, .003), np.maximum(cv, .997)) * (np.abs(cord.P[:, 2]) > L / 2 - .03) + cv * (np.abs(cord.P[:, 2]) <= L / 2 - .03)
    cord.UV = np.c_[cu, cv]; ms.append(cord)
    # warp-thread fringe on the short ends: an alpha-tested strip lying on the floor (knotted bundles
    # painted in T_SG_RugFringe_BC), following the end's lift so it stays attached at the curled corners
    FL, TILE = .075, .6
    nseg = Lq(q, 40, 22)
    for sz in (-1, 1):
        xs_ = np.linspace(-W / 2 + .012, W / 2 - .012, nseg + 1)
        rows = []
        for k, dd in enumerate((0, .03, FL)):
            zz = sz * (L / 2 - .006 + dd)
            base = _rug_lift(xs_, np.full_like(xs_, sz * (L / 2 - .01)))
            yy = np.maximum(.0045 + base * (1 - k / 2) - [0, .002, .0028][k], .0012)
            rows.append(np.c_[xs_, yy + .0004 * np.sin(xs_ * 37 + k), np.full_like(xs_, zz)])
        Pf = np.vstack(rows); K = len(xs_)
        UVf = np.vstack([np.c_[xs_ + 1.3 * (sz > 0), np.full(K, [0, .03, FL][k] / FL * TILE)] for k in range(3)])
        If = []
        for r in range(2):
            for k in range(K - 1):
                a_ = r * K + k; b_ = a_ + 1; c_ = a_ + K; d_ = c_ + 1; If += [(a_, b_, d_), (a_, d_, c_)]
        ms.append(fix_winding(Mesh(Pf, np.tile((0, 1.0, 0), (len(Pf), 1)), UVf, If, "M_SG_RugFringe")))
    return ms, [hull_box(0, H / 2, 0, W, H, L)]

# ====================================================================== FIDDLE-LEAF FIG
def _rub_leaf(Lg, Wd, nu, nv, rng, age):
    """Two-sided rubber-plant leaf (Ficus elastica 'Decora'): thick leathery ellipse with a short
    abrupt tip, slight V along the sunken midrib, margins rolled under, blade arching down with age.
    Length along +Y from the base (origin), top face +Z. Top samples the left half of the atlas,
    the underside the mirrored right half."""
    us = np.linspace(-1, 1, nu + 1); vs = np.linspace(0, 1, nv + 1) ** .85
    ph = rng.uniform(0, 6.28, 2)
    fold = .1 + .1 * (1 - age) + rng.normal(0, .02); droop = .03 + .16 * age + rng.normal(0, .025)
    def shape(v):  # oblong ellipse, rounded base, short acuminate point
        return np.clip(np.sin(np.pi * np.clip(v, 0, 1) ** 1.12) ** .5 * (1 - .12 * v ** 8), .06, None) + .1 * (v < .02)
    U, V = np.meshgrid(us, vs, indexing="ij")
    hw = Wd / 2 * shape(V)
    x = U * hw
    y = V * Lg
    z = fold * np.abs(x) - droop * Lg * V ** 2 - .09 * hw * np.abs(U) ** 3       # margins roll under
    z += .004 * np.sin(V * 9 + ph[0]) * U ** 2 * (Wd / .12)                         # faint undulation
    if age > .3: z += .035 * Lg * V * (1 - V)                                         # older blades arch
    thick = .0012 * (1 - np.abs(U) ** 2) * (1 - .4 * V) + .0006 * np.exp(-(U / .14) ** 2) + .0002
    P = np.dstack([x, y, z]).reshape(-1, 3); th = thick.reshape(-1)
    I = []
    for i in range(nu):
        for j in range(nv):
            a = i * (nv + 1) + j; b = a + 1; c = a + nv + 1; d = c + 1; I += [(a, c, d), (a, d, b)]
    I = np.array(I)
    m = Mesh(P, np.tile((0, 0, 1.0), (len(P), 1)), np.zeros((len(P), 2)), I, "M_SG_RubberLeaf"); weld_normals(m)
    if m.N[:, 2].mean() < 0: m.N = -m.N; m.I = m.I[:, ::-1].copy()
    n = m.N.copy()
    uvt = np.c_[(U.reshape(-1) * .47 + .5) * .44 + .005, V.reshape(-1) * .96 + .02]
    top = Mesh(P + n * th[:, None], n, uvt, m.I.copy(), "M_SG_RubberLeaf")
    uvb = uvt.copy(); uvb[:, 0] = 1 - uvb[:, 0]
    bot = Mesh(P - n * th[:, None], -n, uvb, m.I[:, ::-1].copy(), "M_SG_RubberLeaf")
    return merge([top, bot])

RL_PET_U, RL_SHEATH_U = .4725, .5275     # atlas strips: petiole green, stipule red

def _orient(d, up=(0, 1, 0)):
    """Rotation matrix taking +Y to direction d, keeping +Z as close to `up` as possible."""
    d = np.asarray(d, float); d /= np.linalg.norm(d); up = np.asarray(up, float)
    zc = up - d * (up @ d)
    if np.linalg.norm(zc) < 1e-6: zc = np.cross(d, (1, 0, 0))
    zc /= np.linalg.norm(zc); xc = np.cross(d, zc)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = xc, d, zc; return M

# planter and stand dimensions (metres, origin = floor centre)
POT_Y0, POT_Y1, POT_R0, POT_R1 = .25, .53, .104, .146     # glazed tapered cylinder
RING_Y = .34                                              # stand ring grips the taper here
def _pot_r(y): return POT_R0 + (POT_R1 - POT_R0) * (y - POT_Y0) / (POT_Y1 - POT_Y0)

def rubber_plant(q):
    rng = np.random.default_rng(11); ms = []
    seg = Lq(q, 22, 14, 10)
    # ---- brass ring stand: ring under the planter's taper, three splayed legs, lower stretcher ring ----
    rr, wr = _pot_r(RING_Y) + .0045, .0045
    ms.append(torus_ring(rr, wr, RING_Y, seg, "M_Brass", Lq(q, 6, 4, 3)))
    legs = []
    for k in range(3):
        a = D(90 + 120 * k); ca, sa = math.cos(a), math.sin(a)
        top_ = (rr * ca, RING_Y + .004, rr * sa); foot = (.205 * ca, .012, .205 * sa)
        path = chaikin([top_, (rr * ca, RING_Y - .02, rr * sa), (.17 * ca, .18, .17 * sa), foot], Lq(q, 2, 1, 0))
        ms.append(tube(path, .0055, Lq(q, 8, 6, 4), "M_Brass", caps=(True, False)))
        legs.append(path)
        ball = sphere(.012, Lq(q, 10, 6, 4), Lq(q, 6, 4, 3), "M_Brass")   # brass ball foot
        ms.append(put(ball, T(foot[0], .012, foot[2])))
    if q < 2:
        y_lr = .13; r_lr = float(np.interp(-y_lr, -legs[0][:, 1], np.hypot(legs[0][:, 0], legs[0][:, 2])))
        ms.append(torus_ring(r_lr - .004, .0032, y_lr, seg, "M_Brass", 4))
    # ---- glazed ceramic planter (ochre gloss), rolled lip, soil ------------------------------------------
    pot = Prof(0, POT_Y0).line(POT_R0 - .006, POT_Y0).arc(POT_R0 - .006, POT_Y0 + .006, .006, -90, 0, Lq(q, 3, 2, 1)) \
        .line(_pot_r(POT_Y1 - .06), POT_Y1 - .06, Lq(q, 2, 1, 1)) \
        .bez((_pot_r(POT_Y1 - .055) + .004, POT_Y1 - .055), (_pot_r(POT_Y1 - .047) + .004, POT_Y1 - .047), (_pot_r(POT_Y1 - .042), POT_Y1 - .042), Lq(q, 3, 2, 1)) \
        .bez((_pot_r(POT_Y1 - .037) + .004, POT_Y1 - .037), (_pot_r(POT_Y1 - .029) + .004, POT_Y1 - .029), (_pot_r(POT_Y1 - .024), POT_Y1 - .024), Lq(q, 3, 2, 1)) \
        .line(POT_R1 - .001, POT_Y1 - .008).arc(POT_R1 - .0045, POT_Y1 - .006, .0055, -10, 180, Lq(q, 5, 3, 2)) \
        .line(POT_R1 - .012, POT_Y1 - .04).pts()
    ms.append(lathe(pot, seg + 6 * (q == 0), "M_SG_PlanterGlaze"))
    ys = POT_Y1 - .036
    soil = Prof(POT_R1 - .0122, ys).bez((.09, ys + .004), (.05, ys + .009), (0, ys + .01), Lq(q, 3, 2, 1)).pts()
    sm = lathe(soil, seg, "M_Soil")
    if q < 2:
        sm.P[:, 1] += .0025 * np.sin(sm.P[:, 0] * 80) * np.sin(sm.P[:, 2] * 71) * (np.hypot(sm.P[:, 0], sm.P[:, 2]) < .12)
        weld_normals(sm)
    ms.append(sm)
    # ---- stems: tall main trunk, a shorter second cane, one side shoot ------------------------------------
    y0 = ys + .008
    main = chaikin([(0, y0, 0), (.008, .8, .01), (-.006, 1.1, .02), (.01, 1.36, .0), (.0, 1.58, -.012)], Lq(q, 2, 2, 1))
    cane = chaikin([(.03, y0, -.02), (.06, .7, -.05), (.09, .95, -.07), (.1, 1.18, -.08)], Lq(q, 2, 2, 1))
    side = chaikin([(-.004, 1.0, .018), (-.07, 1.1, .05), (-.14, 1.24, .08), (-.17, 1.34, .09)], Lq(q, 2, 2, 1))
    bark = "M_SG_RubberBark"
    stems = [(main, np.interp(np.linspace(0, 1, len(main)), [0, .05, .7, 1], [.017, .015, .011, .0065]), .3),
             (cane, np.linspace(.012, .0065, len(cane)), .24),
             (side, np.linspace(.008, .0055, len(side)), .2)]
    for st, rad, _ in stems:
        ms.append(tube(st, rad, Lq(q, 8, 6, 4), bark, caps=(False, True)))
    if q < 2:  # leaf scars: thin rings on the bare lower canes
        for st, rad, _ in stems[:2]:
            for y in np.linspace(st[0, 1] + .12, st[0, 1] + .3, 4):
                i = int(np.argmin(np.abs(st[:, 1] - y))); r = float(np.interp(y, st[:, 1], rad)) + .0007
                ms.append(put(torus_ring(r, .001, 0, Lq(q, 8, 6), bark, 3), T(st[i, 0], st[i, 1], st[i, 2])))
    # ---- leaves: spiral (2/5) on short petioles; big, near-horizontal old leaves low, small upright young ---
    nu, nv = Lq(q, 4, 2, 2), Lq(q, 7, 4, 3)
    keep = Lq(q, 1, 1, 2); k = 0
    for si, (st, rad, frac) in enumerate(stems):
        L_st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(st, axis=0), axis=1))]; Ltot = L_st[-1]
        sn = Ltot * frac; nodes = []
        while sn < Ltot - .02: nodes.append(sn); sn += .03 + .026 * (1 - sn / Ltot)
        for sn in nodes:
            k += 1
            if keep > 1 and k % keep: continue
            p = np.array([np.interp(sn, L_st, st[:, c]) for c in range(3)])
            i = min(np.searchsorted(L_st, sn), len(st) - 1); tg = st[i] - st[max(i - 1, 0)]; tg /= np.linalg.norm(tg)
            age = float(np.clip((Ltot - sn) / .4, 0, 1))
            Lg = (.12 + .19 * age ** .7) * rng.uniform(.92, 1.08) * (1.12 if q == 2 else 1)
            yaw = k * 2.39996 + rng.normal(0, .2)
            out = np.array((math.cos(yaw), 0, math.sin(yaw))); out = out - tg * (out @ tg); out /= np.linalg.norm(out)
            elev = D(62 - 58 * age + rng.normal(0, 6))
            pet_dir = out * math.cos(elev + D(15)) + np.array((0, 1, 0)) * math.sin(elev + D(15))
            pl = (.018 + .03 * age) * rng.uniform(.85, 1.15)
            r0 = float(np.interp(sn, L_st, rad)) * .8
            base = p + out * r0 + pet_dir * pl
            if q < 2:
                pet = tube([p + out * r0 * .4, p + out * r0 + pet_dir * pl * .5, base], [.0036, .0031, .0028], 4, "M_SG_RubberLeaf", caps=(False, False))
                pet.UV = np.c_[np.full(len(pet.P), RL_PET_U), .1 + pet.UV[:, 1] * .2]; ms.append(pet)
            leaf_dir = out * math.cos(elev) + np.array((0, 1, 0)) * math.sin(elev)
            lf = _rub_leaf(Lg, Lg * rng.uniform(.5, .58), nu, nv, rng, age)
            lf = lf.xf(chain(T(*base), _orient(leaf_dir, np.array((0, 1, 0)) - leaf_dir * .15), Ry(rng.normal(0, .1))))
            ms.append(lf)
        # growing tip: the rolled new leaf wrapped in a long red stipule sheath
        tip = st[-1]; tg = st[-1] - st[-3]; tg /= np.linalg.norm(tg)
        sh_l = .075 if si == 0 else .055
        sheath = lathe([(0, 0), (.0062, .004), (.0058, .3 * sh_l), (.0035, .75 * sh_l), (0, sh_l)], Lq(q, 7, 5, 4), "M_SG_RubberLeaf", sharp=70)
        sheath.UV = np.c_[np.full(len(sheath.P), RL_SHEATH_U), .1 + sheath.P[:, 1] * 3]
        ms.append(sheath.xf(chain(T(*tip), _orient(tg, (1, 0, 0)), Rz(D(4)))))
    return ms, [hull_prism(0, 0, .2, .21, 0, POT_Y1), hull_box(0, 1.05, 0, .06, 1.05, .06)]

# ====================================================================== DRAPERIES
# Pinch-pleated draperies on a cord-drawn traverse rod (ivory enamel), sheers behind on their own rod.
TRAV_Y, TRAV_Z = 2.405, .092             # traverse rod: 15 cm above the 2.27 m head casing
SHEER_Y, SHEER_Z = 2.395, .046           # sheer rod, closer to the wall
DR_TOP, SH_TOP = TRAV_Y + .028, SHEER_Y + .022   # headings ride above their rods and hide them

def _fold(sw, lam, depth):
    """Offset-circle drapery profile: alternating half-circles (crest toward +Z at integer s, trough
    at half-integers) joined with vertical tangents, so crests and troughs are both round (C1, no V).
    depth < lam/2 squashes the arcs into half-ellipses."""
    u = 2 * sw; h = np.floor(u + .5); a = (u - h) * math.pi; r = lam / 4
    sign = np.where(np.mod(h, 2) == 0, 1.0, -1.0)
    return h * lam / 2 + r * np.sin(a), sign * np.cos(a) * depth / 2

def _panel(q, x_rod, side, width, n_pleat, rng, top, hem, zc, A, mat, rows, cps, beads):
    """One pinch-pleated panel. x_rod = its rod end (pivot), side = +1 grows toward +X. A = fold depth.
    Heading (top ~10 cm): stiff buckram, the fabric of each pleat gathered into a tight triple-pinch
    goblet at every integer s. Below the tack it opens into soft offset-circle waves whose depth varies
    pleat to pleat and grows a little toward the floor; weighted double-turned hem bead follows the wave."""
    lam = width / n_pleat
    offs = np.arange(cps) / cps - .5
    s = np.array([k + o for k in range(n_pleat + 1) for o in offs] + [n_pleat + .5])
    s = s[(s >= -.3) & (s <= n_pleat + .3)]; s = np.r_[-.3, s, n_pleat + .3]
    nh, nb, nm, nl = rows
    ys = np.r_[np.linspace(top, top - .1, nh), [top - .16, top - .24][:nb], np.linspace(top - .34, .4, nm), np.linspace(.25, hem, nl)]
    amp = 1 + rng.normal(0, .08, n_pleat + 3)
    ph = rng.uniform(0, 6.28, 4)
    S = np.zeros((len(s), len(ys), 3))
    for j, y in enumerate(ys):
        down = np.clip((top - y) / (top - hem), 0, 1)
        body = smooth(top - .1, top - .32, y)                # 0 in the stiff heading, 1 in the drop
        flare = 1 + .14 * smooth(.9, 0, y)                   # folds deepen / soften toward the floor
        sw = s + .04 * np.sin(s * 1.7 + ph[0]) * down + .025 * np.sin(s * 3.1 + ph[1]) * down ** 2
        dep = A * flare * np.interp(sw, np.arange(-1, n_pleat + 2), amp[:n_pleat + 3])
        x_body, z_off = _fold(sw, lam, dep)
        z_body = zc + z_off
        fr = sw - np.round(sw)
        gath = np.exp(-(fr / .16) ** 2)                      # goblet: fabric pulled into the pinch
        x_head = (np.round(sw) + fr * (1 - .9 * gath)) * lam
        z_head = zc - .3 * A + .8 * A * np.exp(-(fr / .11) ** 2) + .12 * A * (1 - np.cos(2 * math.pi * sw)) * .5
        x = x_head + (x_body - x_head) * body
        z = z_head + (z_body - z_head) * body
        x = x * (1 + .04 * smooth(.9, 0, y))                 # skirt spreads a touch at the hem
        S[:, j, 0] = x_rod + side * (x + .012)
        S[:, j, 1] = y + .003 * np.sin(s * 1.3 + ph[2]) * smooth(.12, hem, y)   # hem not ruler-straight
        S[:, j, 2] = z
    P = S.reshape(-1, 3); nu, nv = S.shape[:2]
    I = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j; b_ = a + 1; c = a + nv; d = c + 1; I += [(a, c, d), (a, d, b_)]
    Lu = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S[:, len(ys) // 2], axis=0), axis=1))]
    UV = np.c_[np.repeat(Lu, nv), np.tile(top - ys, nu)]
    m = Mesh(P, np.zeros_like(P), UV, I, mat); m.N[:] = (0, 0, 1); weld_normals(m)
    if m.N[:, 2].mean() < 0: m.I = m.I[:, ::-1].copy(); m.N = -m.N
    out = [m]
    if beads:  # weighted double-turned hem: a rounded bead that follows every column of the wave
        out.append(tube(S[:, -1] + (0, .0022, 0), .0028, 3, mat, caps=(True, True)))
        for i_e in (0, -1): out.append(tube(S[i_e, :], .0016, 3, mat, caps=(True, True)))
    return out

def _flat_rod(x0, x1, y, z, h, d, mat):
    """Rectangular enamelled channel rod (slightly rounded edges)."""
    return put(rbox(x1 - x0, h, d, .0025, 1, mat, center=True), T((x0 + x1) / 2, y, z))

def curtains(x0, x1, gap):
    """Pinch-pleat draperies + sheers for a window opening x0..x1 (Window_* / Wall_Window_* origin)."""
    def build(q):
        rng = np.random.default_rng(int(x1 * 100)); ms = []
        casing_l, casing_r = x0 - .07, x1 + .07
        bl, br_ = casing_l - .1, casing_r + .1                 # bracket centres 10 cm outside the casing
        rod_l, rod_r = bl - .07, br_ + .07
        mid = (x0 + x1) / 2; enamel = "M_SG_RodEnamel"
        # ---- traverse rod (ivory baked enamel) and plain sheer rod, on shared double brackets ----------------
        ms.append(_flat_rod(rod_l, rod_r, TRAV_Y, TRAV_Z, .016, .022, enamel))
        ms.append(_flat_rod(rod_l + .012, rod_r - .012, SHEER_Y, SHEER_Z, .011, .012, enamel))
        brackets = [bl, br_] + ([mid] if x1 - x0 > 2.0 else [])
        for xb in brackets:
            ms.append(put(box(.022, .05, .004, enamel, center=True), T(xb, TRAV_Y - .002, .002)))         # wall plate
            ms.append(put(box(.016, .004, TRAV_Z + .01, enamel, center=True), T(xb, TRAV_Y - .0095, (TRAV_Z + .01) / 2)))  # arm
            if q < 2:
                ms.append(put(box(.016, .004, .016, enamel, center=True), T(xb, SHEER_Y - .0075, SHEER_Z)))  # sheer hook
        # cord pulley housing at the right end, two-strand cord down to a tension pulley on the wall
        xc = rod_r - .016
        ms.append(put(box(.024, .03, .03, enamel, center=True), T(xc, TRAV_Y - .004, TRAV_Z)))
        y_pul = .32
        for dz in (-.006, .006):
            ms.append(tube([(xc, TRAV_Y - .02, TRAV_Z + dz), (xc, y_pul + .03, TRAV_Z * .55 + dz), (xc, y_pul + .012, TRAV_Z * .5 + dz)],
                           .0014, Lq(q, 4, 3, 3), "M_SG_Cord", caps=(False, False)))
        ms.append(put(box(.014, .04, .006, enamel, center=True), T(xc, y_pul, .003)))                 # pulley plate
        ms.append(put(lathe([(0, -.004), (.011, -.004), (.012, 0), (.011, .004), (0, .004)], Lq(q, 10, 8, 6), enamel), T(xc, y_pul + .006, .046), Rz(D(90))))
        ms.append(put(box(.006, .006, .044, enamel, center=True), T(xc, y_pul + .006, .024)))
        # ---- sheers (nearly closed) and draperies (slightly open): each panel its own node on its rod end ---
        cps_d, rows_d = Lq(q, 8, 6, 4), (Lq(q, 4, 3, 2), 2, Lq(q, 5, 3, 2), Lq(q, 4, 3, 2))
        cps_s, rows_s = Lq(q, 4, 4, 2), (Lq(q, 3, 2, 2), 1, Lq(q, 3, 2, 2), Lq(q, 3, 2, 2))
        for name, xr, side, inner, kind in (("Sheer_L", bl + .015, 1, mid + .012, "s"), ("Sheer_R", br_ - .015, -1, mid - .012, "s"),
                                            ("Panel_L", bl, 1, mid - gap / 2, "d"), ("Panel_R", br_, -1, mid + gap / 2, "d")):
            width = abs(inner - xr) - .012
            if kind == "d":
                n_pl = max(4, int(round(width / .1)))
                part = _panel(q, xr, side, width, n_pl, rng, DR_TOP, .012, .142, .05, "M_SG_LinenCurtain", rows_d, cps_d, q < 2)
                piv = (xr, TRAV_Y, TRAV_Z)
            else:
                n_pl = max(4, int(round(width / .085)))
                part = _panel(q, xr, side, width, n_pl, rng, SH_TOP, .022, .056, .02, "M_SG_Sheer", rows_s, cps_s, False)
                piv = (xr, SHEER_Y, SHEER_Z)
            tag(part, name, piv); ms += part
        return ms, []
    return build

REMOVE = ["FiddleLeafFig"]   # 2010s trend plant; replaced by RubberPlant_Stand

REG = {
    "Pillow_Square_Mustard": (pillow(.5, .5, "M_VelvetMustard", 1), "Textiles", 3, "sofa",
        "Square knife-edge throw pillow, mustard velvet, 50 x 50 cm: self-welt seam, soft dog-ear corners, corner drag wrinkles, hand-closed seam (no zipper). Origin bottom centre, front +Z."),
    "Pillow_Square_Rust": (pillow(.5, .5, "M_WoolRust", 2), "Textiles", 3, "sofa",
        "Square knife-edge throw pillow, rust wool, 50 x 50 cm: self-welt seam, dog-ear corners, hand-closed seam. Origin bottom centre, front +Z."),
    "Pillow_Lumbar_Oat": (pillow(.6, .35, "M_LinenOat", 3), "Textiles", 3, "chairA",
        "Lumbar pillow, oat linen, 60 x 35 cm: self-welt seam, dog-ear corners, hand-closed seam. Origin bottom centre, front +Z."),
    "Curtains_220": (curtains(.15, 2.35, .5), "Textiles", 3, "shell",
        "Pinch-pleat draperies (warm greige linen-look, lined) on a cord-drawn ivory-enamel traverse rod at 2.405 m, white ninon sheers on their own rod behind, hems 1-2 cm above the floor; cord loop and tension pulley at the right end. Origin = Window_220 / Wall_Window_250 origin. Nodes Panel_L/Panel_R (drapery, pivot at the outer rod end) and Sheer_L/Sheer_R; scale X about the pivot to draw open/closed."),
    "Curtains_180": (curtains(.10, 1.90, .4), "Textiles", 3, "shell",
        "Pinch-pleat draperies + sheers on traverse / sheer rods for Window_180, as Curtains_220. Origin = Window_180 / Wall_Window_200 origin. Nodes Panel_L/Panel_R, Sheer_L/Sheer_R pivoting at the outer rod ends."),
    "RubberPlant_Stand": (rubber_plant, "Decor", 3, "plant",
        "Rubber plant (Ficus elastica), 1.6 m: two canes and a side shoot, ~50 thick glossy oval leaves on petioles (large and level low, small and upright at the tips), red stipule sheaths at the growing tips; harvest-gold glazed tapered planter held in a brass ring stand with three splayed legs and ball feet. Origin floor centre."),
    "Rug_9x12": (rug, "Textiles", 2, "rug",
        "Ochre carved-wool rug, 2.74 x 3.66 m: pile thickness, bound edges, cotton fringe on the short ends, slight corner curl and ripple. Origin floor centre, long axis Z."),
    "Throw_Draped_SofaArm": (throw_draped, "Textiles", 3, "sofa",
        "Oat knit throw draped over Sofa_3Seat's east arm, authored in sofa space (place with the sofa's transform): real thickness, hanging folds, tassel fringe."),
    "Throw_Folded": (throw_folded, "Textiles", 3, "chairB / hearth",
        "Folded chunky-knit throw, oat: three rolled layers with thickness, slight sag, tassel fringe on one end. Origin bottom centre."),
    "LoungeChair": (lounge_chair, "Furniture", 3, "chairA, chairB",
        "Walnut lounge chair with cognac leather cushions: welts and top-stitching, pegged joinery, rubber seat webbing over the stretchers. Seat 0.43 m, arm 0.63 m. Origin floor centre, front +Z."),
    "Sofa_3Seat": (sofa, "Furniture", 3, "sofa",
        "Three-seat mid-century sofa, slate-teal wool, 2.2 x 0.9 x 0.81 m: welted boxed seat and back cushions with crown, sit sag and front wrinkles, piped arm fronts. Seat 0.43 m, arm 0.60 m. Origin floor centre, front +Z."),
}

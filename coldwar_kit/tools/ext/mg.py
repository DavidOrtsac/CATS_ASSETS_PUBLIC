"""US 7.62 mm general-purpose machine gun M60 (early 1960s pattern), the M151 jeep's pedestal (pintle post) mount,
the period steel 7.62 ammunition can, and the three assembled for the jeep bed (owner: machine-gun worker).

Visual game models only: the exterior and the parts a player sees and handles, at real overall proportions
(M60: 1105 mm long, 560 mm barrel class). No internal mechanism beyond what shows from outside (through the open feed
cover, the ejection port and the charging-handle slot), no manufacturing data. Maker, serial, lot and part numbers are invented.

WEAPON CONVENTION (as ext/rifle.py and ext/sidearm.py): metres, bore axis along +Z (muzzle forward), +Y up,
+X = the gun's LEFT (feed side). Authoring frame (mm): z from the buttplate face (0) to the flash-suppressor tip (1105),
y = 0 on the bore axis; MG_M60's asset origin is moved to the Grip_R socket (pistol grip, middle-finger height).

Assets
  MG_M60                     4 LODs, nodes FeedCover, BarrelAssembly > (CarryHandle, Bipod_L, Bipod_R), ChargingHandle,
                             Trigger, RearSight, ShoulderRest; sockets for hands, shoulder, muzzle, eject, belt feed, mount,
                             sight; 8 hulls (FeedCover, BarrelAssembly, Bipod_L/_R ride their nodes)
  Mount_M151_Pedestal        3 LODs, origin = base-plate centre on the bed floor; Yaw > Pitch; SOCKET_Gun, _AmmoCan, _Base
  AmmoCan_762                3 LODs, origin = bottom centre (long axis X); Lid > Latch, Belt; SOCKET_BeltOut, _Tray
  Gun_M60_Pedestal_Assembled 4 LODs, mount + gun + can at the socket transforms in the mount frame:
                             Yaw > Pitch > (Gun > gun nodes, AmmoCan > Lid > Latch, Belt); its belt runs into the feed tray

Texturing (as ext/rifle.py / ext/ordnance.py): unique-UV atlases. Every part is box- or cylinder-projected into its own
islands at uniform texel density; make_textures() rasterises the LOD0 parts and shades every texel from its 3D position,
normal and curvature, so phosphate, paint, chips, wear, grease and stampings run continuously across seams. Repeated parts
(cartridges, links, bolts) are instanced onto one island. Lower LODs reuse the LOD0 islands.
  T_MG_Gun_BC/N/ORM 2048   parkerized grey-black steel, a slightly different barrel tone, fibreglass-plastic furniture,
                           edge and handling wear, oil sheen, fine scratches, carbon, receiver markings
  T_MG_OD_BC/N/ORM  2048   Army OD paint (the gunship's OD 72,70,52 / chalk 116,112,98 and its sun-fade law) worn to
                           primer and steel, collar grease, can stencils, brass cases, gilding-metal bullets, steel links
"""
import math, os
import numpy as np
from core import (Mesh, merge, fix_winding, weld_normals, rbox, lathe, tube, hull_box, _profile_normals,
                  T, S, Rx, Ry, Rz, chain, D)
from assets import Lq, chaikin

MAKER = "HALLORAN ORDNANCE CORP."     # invented manufacturer
MAKER_SHORT = "HALLORAN ORD. CORP."
CITY = "EASTVALE, CONN."              # invented town
SERIAL = "18437"                      # invented, plausible early serial
CAN_LOT = "LOT HQ 6-61"               # invented ammunition lot
ATLAS = {"gun": (2048, 2048), "od": (2048, 2048)}
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_ST = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

MATS = {
    "M_MG_Gun": dict(bc="T_MG_Gun_BC.jpg", n="T_MG_Gun_N.jpg", orm="T_MG_Gun_ORM.jpg", ao="T_MG_Gun_ORM.jpg", ao_strength=0.8,
                     tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
    "M_MG_OD":  dict(bc="T_MG_OD_BC.jpg", n="T_MG_OD_N.jpg", orm="T_MG_OD_ORM.jpg", ao="T_MG_OD_ORM.jpg", ao_strength=0.8,
                     tile=1.0, rough=1.0, metal=1.0, nscale=1.0),
}
MATNAME = {"gun": "M_MG_Gun", "od": "M_MG_OD"}


# =================================================================== geometry helpers (mm)
def lz(prof, seg, x=0.0, y=0.0, sharp=40, arc=(0, 360)):
    """Lathe about an axis parallel to Z through (x, y). prof = [(r, z)] walked rear -> front, outside on the right."""
    return lathe(prof, seg, "M", sharp, arc=arc).xf(chain(T(x, y, 0), Rx(D(90))))

def lx(prof, seg, y=0.0, z=0.0, sharp=40):
    """Lathe about an axis parallel to X through (y, z). prof = [(r, x)] walked -X -> +X."""
    return lathe(prof, seg, "M", sharp).xf(chain(T(0, y, z), Rz(D(-90))))

def ly(prof, seg, x=0.0, z=0.0, sharp=40):
    """Lathe about an axis parallel to Y. prof = [(r, y)] walked bottom -> top."""
    return lathe(prof, seg, "M", sharp).xf(T(x, 0, z))

def bx(x0, x1, y0, y1, z0, z1, r=0.0, seg=2):
    m = rbox(x1 - x0, y1 - y0, z1 - z0, r, seg if r > 0 else 0, "M", center=True)
    return m.xf(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))

def _earclip(Q):
    Q = np.asarray(Q, float); idx = list(range(len(Q))); tris = []
    def cr(a, b, c): return (Q[b, 0] - Q[a, 0]) * (Q[c, 1] - Q[a, 1]) - (Q[b, 1] - Q[a, 1]) * (Q[c, 0] - Q[a, 0])
    guard = 0
    while len(idx) > 3 and guard < 20000:
        guard += 1; done = False
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(a, b, c) <= 1e-9: continue
            ok = True
            for p in idx:
                if p in (a, b, c): continue
                if cr(a, b, p) >= -1e-9 and cr(b, c, p) >= -1e-9 and cr(c, a, p) >= -1e-9: ok = False; break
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
    """Extrude a simple polygon (u, v) along +w with an edge profile [(offset_out, w)] walked bottom -> out -> top.
    Concave outlines are fine (ear-clipped caps, mitred offsets). Output coords (u, v, w)."""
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

def loft(rings, caps=(True, True)):
    """Skin closed rings (list of (k,3) arrays, matching order). Smooth normals, fan caps."""
    R = np.asarray(rings, float); nr, k, _ = R.shape
    P = R.reshape(-1, 3); I = []
    for j in range(nr - 1):
        for i in range(k):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + i, (j + 1) * k + (i + 1) % k
            I += [(a, b, d), (a, d, c)]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "M")
    weld_normals(m)
    cen = np.repeat(R.mean(1), k, axis=0)
    if np.einsum("ij,ij->", m.N, P - cen) < 0: m = m.flip()
    parts = [m]
    for j, sgn in ((0, -1), (nr - 1, 1)):
        if not caps[0 if j == 0 else 1]: continue
        ring = R[j]; c = ring.mean(0); ax = R[min(j + 1, nr - 1)].mean(0) - R[max(j - 1, 0)].mean(0)
        ax /= np.linalg.norm(ax) + 1e-12
        cp = np.vstack([c, ring]); ci = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)]
        parts.append(fix_winding(Mesh(cp, np.tile(ax * sgn, (len(cp), 1)), np.zeros((len(cp), 2)), ci, "M")))
    return merge(parts)

def sweep(path, shape, up=(0, 1, 0), caps=True, side=None):
    """Sweep a closed 2D section along a path; section x -> side vector, section y -> in-plane normal."""
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    upv = np.asarray(up, float)
    sd = np.cross(tg, upv); bad = np.linalg.norm(sd, axis=1) < 1e-6
    sd[bad] = np.cross(tg[bad], (1, 0, 0)); sd /= np.linalg.norm(sd, axis=1, keepdims=True)
    if side is not None:
        h = np.asarray(side, float); sd = h[None, :] - np.einsum("ij,j->i", tg, h)[:, None] * tg
        sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-12
    nr = np.cross(sd, tg)
    sh = np.asarray(shape, float); m = len(sh)
    if 0.5 * np.sum(sh[:, 0] * np.roll(sh[:, 1], -1) - np.roll(sh[:, 0], -1) * sh[:, 1]) < 0: sh = sh[::-1]
    e = np.roll(sh, -1, 0) - sh; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
    vn = en + np.roll(en, 1, 0); vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    P = (path[:, None, :] + (sd[:, None, :] * sh[None, :, 0:1] + nr[:, None, :] * sh[None, :, 1:2])).reshape(-1, 3)
    N = (sd[:, None, :] * vn[None, :, 0:1] + nr[:, None, :] * vn[None, :, 1:2]).reshape(-1, 3)
    I = []
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            I += [(a, b, d), (a, d, c)]
    parts = [fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M"))]
    if caps:
        for i, sgn in ((0, -1), (n - 1, 1)):
            ring = P[i * m:(i + 1) * m]; cp = np.vstack([ring.mean(0), ring])
            parts.append(fix_winding(Mesh(cp, np.tile(tg[i] * sgn, (len(cp), 1)), np.zeros((len(cp), 2)),
                                          [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)], "M")))
    return merge(parts)

def resample(path, step):
    path = np.asarray(path, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    n = max(2, int(math.ceil(L[-1] / step)) + 1); s = np.linspace(0, L[-1], n)
    return np.c_[[np.interp(s, L, path[:, k]) for k in range(3)]].T

def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]; p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3

def rect_shape(w, h, c=0.0):
    a, b = w / 2, h / 2
    if c <= 0: return [(a, -b), (a, b), (-a, b), (-a, -b)]
    return [(a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b), (a - c, -b)]

def rrect(w, h, r, n):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for kk in range(n + 1):
            a = D(a0 + 90 * kk / max(n, 1)); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts if n > 0 else [(w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)]

def strap_yz(path, shape):
    """Sweep a 2D section (radial r, lateral x) along a path in the YZ plane, flats facing +-X."""
    path = np.asarray(path, float); n = len(path)
    tg = np.gradient(path, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nr = np.c_[np.zeros(n), -tg[:, 2], tg[:, 1]]
    sh = np.asarray(shape, float); m = len(sh)
    e = np.roll(sh, -1, 0) - sh; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True)
    if 0.5 * np.sum(sh[:, 0] * np.roll(sh[:, 1], -1) - np.roll(sh[:, 0], -1) * sh[:, 1]) < 0: en = -en
    vn = en + np.roll(en, 1, 0); vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    X = np.array((1.0, 0, 0))
    P = (path[:, None, :] + nr[:, None, :] * sh[None, :, 0:1] + X[None, None, :] * sh[None, :, 1:2]).reshape(-1, 3)
    N = (nr[:, None, :] * vn[None, :, 0:1] + X[None, None, :] * vn[None, :, 1:2]).reshape(-1, 3)
    I = []
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            I += [(a, b, d), (a, d, c)]
    parts = [fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M"))]
    for i, sgn in ((0, -1), (n - 1, 1)):
        ring = P[i * m:(i + 1) * m]; cp = np.vstack([ring.mean(0), ring])
        parts.append(fix_winding(Mesh(cp, np.tile(tg[i] * sgn, (len(cp), 1)), np.zeros((len(cp), 2)), [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)], "M")))
    return merge(parts)

def knurl(m, axis, r_min, teeth, depth):
    """Scallop the radius of vertices beyond r_min around a lathe axis (0 = X, 2 = Z)."""
    a, b = [k for k in range(3) if k != axis]
    c = np.array([m.P[:, a].mean(), m.P[:, b].mean()])
    u = m.P[:, a] - c[0]; v = m.P[:, b] - c[1]; r = np.hypot(u, v); th = np.arctan2(v, u)
    sel = r >= r_min - 1e-6
    f = 1 - depth * (0.5 + 0.5 * np.cos(teeth * th)) ** 2
    m.P[sel, a] = c[0] + u[sel] * f[sel]; m.P[sel, b] = c[1] + v[sel] * f[sel]
    return weld_normals(m, 1e-4, keep_sharp=50)

def sector(r0, r1, a0, a1, n):
    """Annular sector outline in (x, y); angles in degrees from -Y toward +X (matches lz arcs)."""
    out = [(r1 * math.sin(D(a)), -r1 * math.cos(D(a))) for a in np.linspace(a0, a1, n + 1)]
    inn = [(r0 * math.sin(D(a)), -r0 * math.cos(D(a))) for a in np.linspace(a1, a0, n + 1)]
    return out + inn

def hexagon(r, c=(0.0, 0.0), rot=0.0):
    return [(c[0] + r * math.cos(D(rot + 60 * k)), c[1] + r * math.sin(D(rot + 60 * k))) for k in range(6)]

def dome_x(x0, sx, y, z, r=2.8, h=1.6, seg=10):
    """Domed rivet / pin head on a face at x0, bulging toward sign sx."""
    if sx > 0: prof = [(0.01, x0 - 0.3), (r, x0 - 0.3), (r, x0 + 0.25 * h), (0.72 * r, x0 + 0.75 * h), (0.01, x0 + h)]
    else: prof = [(0.01, x0 - h), (0.72 * r, x0 - 0.75 * h), (r, x0 - 0.25 * h), (r, x0 + 0.3), (0.01, x0 + 0.3)]
    return lx(prof, seg, y=y, z=z, sharp=60)

def rr_ring(yt, yb, wt, wb, rt, rb, bul=0.0, k=32, ns=10, na=8):
    """Rounded-rectangle section (top half width wt at yt, bottom wb at yb, corner radii rt / rb, convex sides
    bulging by bul), resampled to k points by arc length, starting mid right side (+x), counter-clockwise."""
    h = yt - yb
    rt = min(rt, wt * 0.98, 0.48 * h); rb = min(rb, wb * 0.98, 0.48 * h)
    pts = []
    for u in np.linspace(0, 1, ns, endpoint=False):
        pts.append((wb + (wt - wb) * u + bul * math.sin(math.pi * u), yb + rb + (yt - rt - yb - rb) * u))
    for a in np.linspace(0, 90, na, endpoint=False): pts.append((wt - rt + rt * math.cos(D(a)), yt - rt + rt * math.sin(D(a))))
    for a in np.linspace(90, 180, na, endpoint=False): pts.append((-wt + rt + rt * math.cos(D(a)), yt - rt + rt * math.sin(D(a))))
    for u in np.linspace(0, 1, ns, endpoint=False):
        pts.append((-(wt + (wb - wt) * u + bul * math.sin(math.pi * u)), yt - rt - (yt - rt - yb - rb) * u))
    for a in np.linspace(180, 270, na, endpoint=False): pts.append((-wb + rb + rb * math.cos(D(a)), yb + rb + rb * math.sin(D(a))))
    for a in np.linspace(270, 360, na, endpoint=False): pts.append((wb - rb + rb * math.cos(D(a)), yb + rb + rb * math.sin(D(a))))
    Pp = np.array(pts); Pp = np.vstack([Pp[ns // 2:], Pp[:ns // 2]])
    cl = np.vstack([Pp, Pp[:1]]); seg = np.linalg.norm(np.diff(cl, axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
    tt = (np.arange(k) + 0.5) / k * cs[-1]
    return np.c_[np.interp(tt, cs, cl[:, 0]), np.interp(tt, cs, cl[:, 1])]

def hull_pts(pts):
    """Convex hull mesh (UCX) from a small point cloud (brute-force facets)."""
    P = np.unique(np.round(np.asarray(pts, float), 6), axis=0); n = len(P); c = P.mean(0); F = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nn = np.cross(P[j] - P[i], P[k] - P[i]); L = np.linalg.norm(nn)
                if L < 1e-10: continue
                nn /= L; d = (P - P[i]) @ nn
                if (d <= 1e-7).all(): F.append((i, j, k))
                elif (d >= -1e-7).all(): F.append((i, k, j))
    out = {}
    for f in F:
        nn = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]); nn /= np.linalg.norm(nn)
        key = tuple(np.round(np.r_[nn, nn @ P[f[0]]], 4)); out.setdefault(key, set()).update(f)
    I = []
    for key, vs in out.items():
        nn = np.array(key[:3]); vs = list(vs); Q = P[vs]; cc = Q.mean(0)
        a = np.cross(nn, (1, 0, 0) if abs(nn[0]) < 0.9 else (0, 1, 0)); a /= np.linalg.norm(a); b = np.cross(nn, a)
        ang = np.arctan2((Q - cc) @ b, (Q - cc) @ a); o = [vs[i] for i in np.argsort(ang)]
        I += [(o[0], o[i], o[i + 1]) for i in range(1, len(o) - 1)]
    return fix_winding(Mesh(P, P - c, np.zeros((n, 2)), I, "UCX"))

def box_pts(x0, x1, y0, y1, z0, z1):
    return [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]

def cyl_pts(c, ax, r, a0, a1, n=8):
    k = 1 / math.cos(math.pi / n); out = []
    for t in (a0, a1):
        for i in range(n):
            u, v = r * k * math.cos(2 * math.pi * i / n), r * k * math.sin(2 * math.pi * i / n)
            p = list(c); o = [q for q in range(3) if q != ax]
            p[ax] = t; p[o[0]] += u; p[o[1]] += v; out.append(p)
    return out

def wall_strip(outline, y0, y1, inward=False, sharp=35):
    """Vertical wall along a closed (x, z) outline from y0 to y1; normals out of (or into) the enclosed area."""
    O = np.asarray(outline, float); n = len(O)
    ar = 0.5 * np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1])
    e = np.roll(O, -1, 0) - O; en = np.c_[e[:, 1], -e[:, 0]]; en /= np.linalg.norm(en, axis=1, keepdims=True) + 1e-12
    if ar < 0: en = -en
    if inward: en = -en
    P, N, I = [], [], []
    prev = np.roll(en, 1, 0)
    for i in range(n):
        j = (i + 1) % n
        na = en[i] + (prev[i] if np.dot(prev[i], en[i]) > math.cos(D(sharp)) else 0)
        nb = en[i] + (en[j] if np.dot(en[j], en[i]) > math.cos(D(sharp)) else 0)
        na = na / np.linalg.norm(na); nb = nb / np.linalg.norm(nb)
        b = len(P)
        for (p, nn) in ((O[i], na), (O[j], nb)):
            P += [(p[0], y0, p[1]), (p[0], y1, p[1])]; N += [(nn[0], 0, nn[1])] * 2
        I += [(b, b + 2, b + 3), (b, b + 3, b + 1)]
    return fix_winding(Mesh(P, N, np.zeros((len(P), 2)), I, "M"))


# =================================================================== parts + atlas UVs
class It:
    """One part: mesh in its authoring frame (mm) + texturing / hierarchy data. post = instance transforms applied
    after the UVs (instanced parts share one island)."""
    __slots__ = ("m", "part", "mat", "cls", "node", "dens", "proj", "ax", "nsec", "post")
    def __init__(s, m, part, mat="gun", cls="park", node=None, dens=1.0, proj="box", ax=2, nsec=4, post=None):
        s.m, s.part, s.mat, s.cls, s.node, s.dens, s.proj, s.ax, s.nsec, s.post = m, part, mat, cls, node, dens, proj, ax, nsec, post

_PERM = {2: [0, 1, 2], 0: [1, 2, 0], 1: [2, 0, 1]}
_CACHE = {}
WELD = {}     # part -> ("ring", centre, axis) | ("line", p0, p1): weld-bead ripple direction for the bake

def _tri_n(m):
    t = m.P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return t, fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)

def _keys(m, info):
    t, fn = _tri_n(m); c = t.mean(1) - info["cen"]
    if info["proj"] == "cyl":
        A = c[:, _PERM[info["ax"]]]; Nn = fn[:, _PERM[info["ax"]]]
        cap = np.abs(Nn[:, 2]) > 0.72
        ang = np.arctan2(A[:, 0], -A[:, 1]); ns = info["nsec"]
        sec = np.floor((ang + math.pi) / (2 * math.pi / ns)).astype(int) % ns
        rl = np.linalg.norm(A[:, :2], axis=1) + 1e-12
        inner = (np.einsum("ij,ij->i", Nn[:, :2], A[:, :2]) / rl) < -0.3
        return np.where(cap, 100 + (Nn[:, 2] > 0).astype(int), sec + 8 * inner.astype(int))
    ax = np.abs(fn).argmax(1); sg = (fn[np.arange(len(fn)), ax] > 0).astype(int)
    d = c.copy(); d[:, info["major"]] = 0
    along = ax == info["major"]; d[along] = c[along]          # faces across the long axis: inner = facing the centre along it
    dl = np.linalg.norm(d, axis=1)
    inner = ((np.einsum("ij,ij->i", fn, d) < -0.35 * dl) & (dl > 0.6)).astype(int)
    return ax * 2 + sg + 16 * inner

def _proj(P, key, info):
    if info["proj"] == "cyl":
        A = (P - info["cen"])[:, _PERM[info["ax"]]]
        if key >= 100: return np.c_[A[:, 0], -A[:, 1]]
        ns = info["nsec"]; ths = -math.pi + ((key % 8) + 0.5) * 2 * math.pi / ns
        ang = np.arctan2(A[:, 0], -A[:, 1]); d = (ang - ths + math.pi) % (2 * math.pi) - math.pi
        rr = np.linalg.norm(A[:, :2], axis=1); d[rr < 1e-7] = 0.0
        return np.c_[info["R"] * d, A[:, 2]]
    ax = (key % 16) // 2
    if ax == 0: return np.c_[P[:, 2], -P[:, 1]]
    if ax == 1: return np.c_[P[:, 2], P[:, 0]]
    return np.c_[P[:, 0], -P[:, 1]]

def _split(m, keys):
    out = {}
    for k in np.unique(keys):
        I = m.I[keys == k]; u, inv = np.unique(I.reshape(-1), return_inverse=True)
        out[int(k)] = Mesh(m.P[u], m.N[u], np.zeros((len(u), 2)), inv.reshape(-1, 3), m.mat)
    return out

def _pack(rects, W, H, d, pad):
    sz = [(max(2, int(math.ceil(w * d * dm))) + 2 * pad, max(2, int(math.ceil(h * d * dm))) + 2 * pad) for w, h, dm in rects]
    order = sorted(range(len(sz)), key=lambda i: (-sz[i][1], -sz[i][0]))
    pos = [None] * len(sz); x = y = rowh = 0
    for i in order:
        w, h = sz[i]
        if w > W: return None
        if x + w > W: x = 0; y += rowh; rowh = 0
        if y + h > H: return None
        pos[i] = (x, y, w, h); x += w; rowh = max(rowh, h)
    return pos

def atlas_items(mat, q=0):
    if mat == "gun": return gun_parts(q)
    return mount_parts(q) + can_parts(q) + belt_parts(q, "can") + belt_parts(q, "feed")

def layout(mat):
    key = "layout_" + mat
    if key in _CACHE: return _CACHE[key]
    items = atlas_items(mat, 0)
    parts = {}
    for it in items: parts.setdefault(it.part, []).append(it)
    info, groups = {}, []
    for pn, pl in parts.items():
        allP = np.vstack([it.m.P for it in pl]); lo, hi = allP.min(0), allP.max(0); cen = (lo + hi) / 2
        f = pl[0]
        inf = dict(cen=cen, major=int(np.argmax(hi - lo)), proj=f.proj, ax=f.ax, nsec=f.nsec, dens=f.dens)
        if f.proj == "cyl":
            A = (allP - cen)[:, _PERM[f.ax]]; inf["R"] = float(np.linalg.norm(A[:, :2], axis=1).max())
        info[pn] = inf
        acc = {}
        seen = set()
        for it in pl:
            if id(it.m) in seen: continue
            seen.add(id(it.m))
            for k, sm in _split(it.m, _keys(it.m, inf)).items(): acc.setdefault(k, []).append(_proj(sm.P, k, inf))
        for k, uvl in acc.items():
            uv = np.vstack(uvl); a, b = uv.min(0), uv.max(0)
            groups.append((pn, k, a[0], a[1], b[0] - a[0], b[1] - a[1], f.dens))
    W, H = ATLAS[mat]; pad = 4; lo_d, hi_d = 0.05, 40.0
    for _ in range(30):
        d = (lo_d + hi_d) / 2
        if _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad) is None: hi_d = d
        else: lo_d = d
    d = lo_d; pos = _pack([(g[4], g[5], g[6]) for g in groups], W, H, d, pad)
    isl = {}
    for g, p in zip(groups, pos):
        isl[(g[0], g[1])] = dict(x=p[0], y=p[1], w=p[2], h=p[3], u0=g[2], v0=g[3], d=d * g[6], pad=pad)
    lay = dict(info=info, isl=isl, d=d)
    _CACHE[key] = lay
    return lay

def _island_for(lay, part, k):
    isl = lay["isl"]
    if (part, k) in isl: return isl[(part, k)]
    alts = [k ^ 1, k ^ 16, k ^ 17, k ^ 8, (k % 8)] if k < 100 else [k ^ 1]
    for kk in alts:
        if (part, kk) in isl: return isl[(part, kk)]
    cand = [v for (p, kk), v in isl.items() if p == part]
    return max(cand, key=lambda v: v["w"] * v["h"])

def uv_mesh(it, px=False):
    lay = layout(it.mat); info = lay["info"].get(it.part)
    if info is None: raise KeyError(f"part {it.part} is not in the LOD0 {it.mat} layout")
    W, H = ATLAS[it.mat]; out = []
    for k, sm in _split(it.m, _keys(it.m, info)).items():
        I = _island_for(lay, it.part, k)
        uv = _proj(sm.P, k, info)
        x = (uv[:, 0] - I["u0"]) * I["d"] + I["x"] + I["pad"]
        y = (uv[:, 1] - I["v0"]) * I["d"] + I["y"] + I["pad"]
        x = np.clip(x, I["x"] + 1, I["x"] + I["w"] - 1); y = np.clip(y, I["y"] + 1, I["y"] + I["h"] - 1)
        sm.UV = np.c_[x, y] if px else np.c_[x / W, y / H]
        sm.isl = (I["x"], I["y"]); out.append(sm)
    m = merge(out)
    if px: m.groups = out
    return m

def assemble(items, pivots, M, rename=None, root_node=None):
    """Parts -> metre meshes: atlas UVs, instance transforms, asset transform M (mm -> asset metres), node tags.
    rename maps a part's node to the node used in this asset; parts without a node go to root_node (or the root)."""
    out = []
    for it in items:
        base = uv_mesh(it); base.mat = MATNAME[it.mat]
        nd = it.node if it.node is not None else root_node
        if rename and nd in rename: nd = rename[nd]
        for f in (it.post or [None]):
            m = base.copy() if f is None else base.xf(f)
            m = m.xf(M); m.mat = base.mat
            m.node = nd
            m.pivot = tuple(float(v) for v in (M @ np.r_[np.asarray(pivots[nd], float), 1.0])[:3]) if nd else None
            out.append(m)
    return out


# =================================================================== 1. M60 machine gun (authoring frame, mm)
Z_REC0, Z_REC1 = 262.0, 598.0         # receiver rear (butt joint) / front face
RW = 24.0                             # receiver half width
R_TOP, R_BOT = 18.0, -52.0            # receiver top (behind the cover) / bottom
SIGHT_Y = 54.0                        # sight line above the bore
RS_Z, FS_Z = 438.0, 984.0             # rear aperture / front blade
GA = np.array((0.0, -math.cos(D(15)), -math.sin(D(15))))   # down the grip axis
GF = np.array((0.0, -math.sin(D(15)), math.cos(D(15))))    # forward, perpendicular to the grip axis
GRIP_TOP = np.array((0.0, -64.0, 398.0))
MOUNT_LUG = np.array((0.0, -60.0, 570.0))                  # SOCKET_Mount: front mounting-lug pin
FEED_RD = np.array((0.0, 22.5, 504.0))                     # centre line of a round on the feed tray (case head z)
BIPOD_SPLAY = 14.0                                         # deg each leg leans out when deployed
CARRY_REST = -60.0                                         # carry handle rest angle about the bore (deg, + = up)
PIV_GUN = {"FeedCover": (0.0, 24.0, 590.0), "BarrelAssembly": (0.0, 0.0, 598.0), "CarryHandle": (0.0, 0.0, 700.0),
           "Bipod_L": (12.0, -62.0, 811.0), "Bipod_R": (-12.0, -62.0, 811.0), "ChargingHandle": (-24.0, -26.0, 488.0),
           "Trigger": (0.0, -63.0, 436.0), "EjectCover": (-25.2, -42.0, 529.0), "RearSight": (0.0, 27.0, 438.0), "ShoulderRest": (0.0, 6.0, -9.0)}

def grip_pt(s, u=0.0): return GRIP_TOP + s * GA + u * GF

LEG_ZB = 902.0                                             # where the folded legs bend up
def leg_bend(sx):
    """Frame of a leg's bent (front) part: local +Z along the leg from the bend, origin on the bend point."""
    p0 = np.array((sx * 12.0, -62.0, LEG_ZB)); p1 = np.array((sx * 11.0, -44.0, LEG_ZB + 168.0))
    d = (p1 - p0) / np.linalg.norm(p1 - p0); z = np.array((0, 0, 1.0))
    ax = np.cross(z, d); sn = np.linalg.norm(ax); cs = float(z @ d)
    if sn < 1e-9: R = np.eye(3)
    else:
        ax /= sn; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + sn * K + (1 - cs) * K @ K
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p0
    return M
def grip_hf(s): return 23.0 - 1.1 * (0.5 + 0.5 * math.cos(2 * math.pi * (s - 22) / 27)) * (1 if 8 < s < 90 else 0)
def grip_hb(s): return 23.5 - 0.016 * s
def grip_hw(s): return 15.6 - 0.008 * s
GRIP = grip_pt(46.0)                                       # Grip_R socket = asset origin
RSW_X, RSW_Y = 23.4, -66.0                                 # rear sling swivel (left side of the butt, near the toe)

def butt_tab(z):
    yt = float(np.interp(z, [0, 262], [10.0, 14.0]))
    yb = float(np.interp(z, [0, 25, 60, 150, 225, 262], [-91, -90, -86, -74, -59, -51]))
    hw = float(np.interp(z, [0, 200, 262], [20.5, 22.0, 23.2]))
    return yt, yb, hw

def butt_ring(z, k, flute=True):
    """Butt section: rounded on every long edge (r 15 / 17), sides slightly crowned, one shallow flute along each
    side that fades out at both ends."""
    yt, yb, hw = butt_tab(z)
    p = rr_ring(yt, yb, hw, hw + 0.4, 15.0, 17.0, 1.2, k)
    if flute:
        yc = 0.55 * yt + 0.45 * yb; half = 0.22 * (yt - yb)
        f = np.clip(1 - ((p[:, 1] - yc) / half) ** 2, 0, None) * (np.abs(p[:, 0]) > hw - 4.0)
        fade = float(sstep(18, 60, z) * sstep(250, 205, z))
        p[:, 0] -= np.sign(p[:, 0]) * 1.4 * f * fade
    return np.c_[p, np.full(k, z)]

def fore_ring(z, k, sc=1.0):
    """Forearm section: rounded box under the barrel, a channel (r 20) along the top for the barrel, three broad
    flutes down each side."""
    p = rr_ring(3.0, -70.0, 31.0, 30.0, 6.0, 12.0, 0.6, k, ns=14, na=8)
    x, y = p[:, 0].copy(), p[:, 1].copy()
    Rc = 20.0
    ch = (np.abs(x) < Rc) & (y > -np.sqrt(np.clip(Rc * Rc - x * x, 0, None)))
    y[ch] = -np.sqrt(np.clip(Rc * Rc - x[ch] ** 2, 0, None))
    side = np.abs(x) > 26.0
    for yc in (-18.0, -34.0, -50.0):
        x[side] -= np.sign(x[side]) * 1.5 * np.clip(1 - ((y[side] - yc) / 5.5) ** 2, 0, None)
    cy = -34.0
    x = x * sc; y = cy + (y - cy) * sc
    return np.c_[x, y, np.full(len(x), z)]

def gun_parts(q):
    L = []
    def add(m, part, cls="park", node=None, dens=1.0, proj="box", ax=2, nsec=4, post=None):
        L.append(It(m, part, "gun", cls, node, dens, proj, ax, nsec, post)); return m
    sg = lambda a, b, c, d: Lq(q, a, b, c, d)
    bev = lambda b: Lq(q, b, b * 0.7, 0, 0)
    hi, mid, lo3 = q == 0, q <= 1, q >= 3

    # ---------------------------------------------------------------- butt (fibreglass plastic), ferrule, buttplate
    k = sg(52, 28, 14, 8)
    zs = np.unique(np.r_[np.linspace(4, 249, sg(14, 8, 4, 2)), [4, 6.5, 247, 249] if q < 2 else [4, 249]])
    add(loft([butt_ring(z, k, q < 2) for z in zs]), "butt", "plastic", dens=0.9)
    fr = []
    for z, s_ in ((247.5, 1.0), (249.0, 1.032), (261.0, 1.032), (262.5, 1.0)):
        r_ = butt_ring(z, k, False); c = np.array((0, (butt_tab(z)[0] + butt_tab(z)[1]) / 2, z)); r_ = (r_ - c) * (s_, s_, 1) + c; fr.append(r_)
    add(loft(fr), "butt_ferrule", dens=1.2)
    bp_ring = butt_ring(4.0, sg(40, 22, 12, 6), False)[:, :2] * (1.012, 1.0)
    bp_ring[:, 1] = (bp_ring[:, 1] - (-57)) * 1.01 + (-57)
    add(ex_z(bp_ring, -6.0, 4.5, bev(1.2), sg(2, 1, 0, 0)), "buttplate")
    if q <= 2:   # shoulder rest: pressed plate hinged at the top of the buttplate, folded down over its face
        rest = [(-13, 6), (13, 6), (13.5, -46), (11, -54), (6, -58), (-6, -58), (-11, -54), (-13.5, -46)]
        add(ex_z(rest, -9.2, -6.2, Lq(q, 0.8, 0.5, 0, 0), sg(2, 1, 0, 0)), "rest", node="ShoulderRest")
        if q <= 1:
            add(ex_z([(-5, -8), (5, -8), (5, -44), (3, -49), (-3, -49), (-5, -44)], -10.0, -9.0, 0.5, 1), "rest_boss", node="ShoulderRest")
            add(lx([(0.01, -12), (3.6, -12), (3.6, 12), (0.01, 12)], sg(12, 8, 6, 4), y=6.0, z=-9.0), "rest_hinge", node="ShoulderRest")
            for sx in (-1, 1):
                add(lx([(0.01, min(sx * 12.4, sx * 20)), (3.6, min(sx * 12.4, sx * 20)), (3.6, max(sx * 12.4, sx * 20)), (0.01, max(sx * 12.4, sx * 20))],
                       sg(12, 8, 6, 4), y=6.0, z=-9.0), "bp_knuckle")
                add(bx(min(sx * 12.4, sx * 20), max(sx * 12.4, sx * 20), 2.0, 8.0, -9.5, -5.5, 0.5, 1), "bp_knuckle")
    # rear sling swivel on the butt's left side, near the toe
    RSW = np.array((RSW_X, RSW_Y, 44.0)); sx0 = RSW_X - 2.2
    if q <= 2:
        add(lx([(0.01, sx0), (6.5, sx0), (6.5, sx0 + 2.5), (5.0, sx0 + 3.8), (0.01, sx0 + 3.8)], sg(14, 8, 6, 4), y=RSW[1], z=RSW[2]), "rsw_base")
    if not lo3:
        lx_ = sx0 + 5.2
        loop = [(lx_, RSW[1], RSW[2] - 15), (lx_, RSW[1] - 9, RSW[2] - 15), (lx_, RSW[1] - 15, RSW[2] - 10), (lx_, RSW[1] - 15, RSW[2] + 10),
                (lx_, RSW[1] - 9, RSW[2] + 15), (lx_, RSW[1], RSW[2] + 15)]
        lp = chaikin(np.array(loop), Lq(q, 2, 1, 0, 0))
        lp = np.vstack([lp, lp[:1]])
        add(tube(lp, 2.0, sg(6, 5, 4, 3), "M", caps=(False, False)), "rsw_loop")
        add(lx([(0.01, sx0 + 3.2), (2.4, sx0 + 3.2), (2.4, sx0 + 7.2), (0.01, sx0 + 7.2)], sg(8, 6, 4, 4), y=RSW[1], z=RSW[2]), "rsw_loop")
    # stock-to-receiver latch: spring lever under the receiver's rear block, finger tab pointing down-rear
    add(ex_x([(263.5, -52.4), (284.0, -52.4), (284.0, -55.0), (270.0, -56.0), (262.0, -60.5), (259.5, -59.0), (263.5, -55.0)], -8.0, 8.0, bev(0.6), sg(1, 1, 0, 0)), "butt_latch")
    if q <= 1:
        add(lx([(0.01, -9.5), (2.2, -9.5), (2.2, 9.5), (0.01, 9.5)], 8, y=-54.5, z=280.0), "butt_latch_pin", "bright")

    # ---------------------------------------------------------------- receiver (stamped sheet steel box)
    rb = Lq(q, 0.7, 0.5, 0, 0); nb = sg(2, 1, 0, 0)
    up_L = [(282, -26), (560, -26), (560, 14), (452, 14), (452, 15.5), (282, 15.5)]
    add(ex_x(up_L, 21.5, 24.0, rb, nb), "rcv_L_up", dens=3.4)
    add(ex_x([(282, -52), (560, -52), (560, -26), (282, -26)], 21.5, 24.0, rb, nb), "rcv_L_lo")
    up_R = [(282, -26), (360, -26), (360, -22), (500, -22), (500, -26), (506, -26), (506, -8), (552, -8), (552, -26), (560, -26),
            (560, 14), (452, 14), (452, 15.5), (282, 15.5)]
    lo_R = [(282, -52), (560, -52), (560, -26), (552, -26), (552, -40), (506, -40), (506, -26), (500, -26), (500, -30), (360, -30),
            (360, -26), (282, -26)]
    add(ex_x(up_R, -24.0, -21.5, rb, nb), "rcv_R_up", dens=1.3)
    add(ex_x(lo_R, -24.0, -21.5, rb, nb), "rcv_R_lo", dens=1.3)
    add(bx(-24.0, 24.0, 15.5, R_TOP, 262, 452, Lq(q, 0.8, 0.5, 0, 0), 1), "rcv_top")
    add(bx(-21.5, 21.5, -52.0, -49.5, 282, 560), "rcv_floor", dens=0.5)
    add(bx(-24.6, 24.6, -52.6, 18.3, 262, 282, Lq(q, 1.0, 0.8, 0, 0), sg(2, 1, 0, 0)), "rcv_rear")
    add(bx(-24.6, 24.6, -52.6, 14.0, 560, 598, Lq(q, 1.2, 0.8, 0, 0), sg(2, 1, 0, 0)), "rcv_trunnion")
    if q <= 2:
        add(bx(-21.4, 21.4, -49.4, 13.9, 282, 560), "rcv_inner", "dark", dens=0.25)
        add(bx(-21.0, 21.0, 12.0, 14.0, 452, 472), "rcv_seat", dens=0.6)
    if q <= 1:   # bolt body seen through the ejection port and the charging-handle slot
        add(bx(-16, 12, -38, -10, 498, 556, 1.0, 1), "bolt", "bolt", dens=0.6)
        add(bx(-21.2, -16, -29.6, -22.4, 360, 500, 0.4, 1), "oprod_rail", "bolt", dens=0.5)
    add(lz([(17.0, 597.5), (19.5, 597.5), (19.5, 600.4), (18.5, 601.2), (17.0, 601.2)], sg(36, 16, 10, 6)), "rcv_socket", proj="cyl", nsec=4)
    # ejection port: bolt guide rails along the inside of the port's top and bottom edges
    if q <= 2:
        for (y0, y1) in ((-11.0, -8.0), (-40.0, -37.0)):
            add(bx(-21.5, -17.5, y0, y1, 506, 552, Lq(q, 0.4, 0, 0, 0), 1), "port_rail", "bolt", dens=0.8)
    # hinged dust cover over the port (node EjectCover, closed): pressed plate, stiffening rib, hinge along the bottom
    ec = "EjectCover"
    add(ex_x([(503.5, -40.2), (554.5, -40.2), (554.5, -9.0), (551.0, -6.0), (507.0, -6.0), (503.5, -9.0)], -25.4, -24.05, bev(0.4), nb), "ej_cover", node=ec, dens=1.3)
    if q <= 2:
        add(ex_x([(510, -33), (548, -33), (548, -13), (510, -13)], -26.1, -25.3, Lq(q, 0.6, 0.4, 0, 0), 1), "ej_rib", node=ec)
        add(lz([(0.01, 503.0), (1.9, 503.0), (1.9, 555.0), (0.01, 555.0)], sg(8, 6, 4, 4), x=-25.2, y=-42.0), "ej_hinge", node=ec, proj="cyl")
    if q <= 1:   # catch stud at the free edge
        add(dome_x(-26.1, -1, -9.5, 529.0, 2.4, 1.0, 6), "ej_stud", node=ec)
    if q <= 1:   # rivets on the trunnion and rear block, trigger-housing pin
        for sx in (-1, 1):
            for (zz, yy) in ((571, -42), (571, 1), (587, -20), (272, -40), (272, 4)):
                add(dome_x(sx * 24.6, sx, yy, zz, 2.7, 1.5, sg(7, 5, 4, 4)), "rivet")
            add(dome_x(sx * 24.0, sx, -46.5, 345.0, 3.3, 1.2, sg(12, 6, 4, 4)), "pin_head")
    # mounting lug under the receiver front with its cross bore
    add(ex_x([(552, -52.6), (588, -52.6), (588, -57), (583, -66), (557, -66), (552, -57)], -10, 10, bev(1.0), nb), "mount_lug")
    if q <= 1:
        for (a, b) in ((10.0, 10.4), (-10.4, -10.0)):
            add(lx([(0.01, a), (3.6, a), (3.6, b), (0.01, b)], sg(12, 8, 6, 4), y=MOUNT_LUG[1], z=MOUNT_LUG[2]), "lug_bore", "dark")
    # barrel locking lever (left side, front)
    if q <= 2:
        add(ex_x([(562, -28), (591, -20.5), (596.5, -17), (594, -12.5), (588, -13), (560, -22.5)], 24.4, 27.4, bev(0.6), nb), "bl_lever")
        add(lx([(0.01, 24.0), (5.0, 24.0), (5.0, 27.8), (4.2, 28.6), (0.01, 28.6)], sg(14, 8, 6, 4), y=-17.0, z=590.0), "bl_lever")

    # ---------------------------------------------------------------- feed tray (fixed) with belt-entry and link lips
    add(ex_y([(470, -34), (586, -34), (586, 34), (583, 60), (475, 60), (470, 34)], 14.0, 16.5, bev(0.6), nb), "tray", dens=1.2)
    add(ex_z([(60.0, 16.5), (59.2, 14.0), (65.8, 5.6), (68.0, 7.2)], 475, 583, bev(0.4), sg(1, 1, 0, 0)), "tray_lip", dens=1.2)
    add(ex_z([(-34.0, 16.5), (-41.5, 7.5), (-39.6, 5.8), (-33.2, 14.0)], 498, 548, bev(0.4), sg(1, 1, 0, 0)), "tray_chute")
    if q <= 2:
        for xx in (-8.0, 8.0):
            add(bx(xx - 1.6, xx + 1.6, 16.5, 18.4, 476, 581, Lq(q, 0.6, 0, 0, 0), 1), "tray_rail", "bright")
        add(bx(-22, 22, 16.5, 27.0, 582.5, 586, Lq(q, 0.6, 0, 0, 0), 1), "tray_stop")
    if q <= 1:
        for zz in (478.0, 578.0):   # belt-guide cheeks on the entry lip
            add(ex_z([(40, 16.5), (60, 16.5), (65.8, 8.6), (67.6, 10.0), (62, 24.0), (44, 24.0)], zz - 1.2, zz + 1.2, 0.3, 1), "tray_cheek")
        add(bx(-21, 21, 14.0, 16.5, 586, 590), "tray_stop")
    # hinge block on the trunnion for the cover
    add(bx(-20, 20, 14.0, 27.5, 583, 596.5, Lq(q, 1.0, 0.6, 0, 0), 1), "hinge_block")
    if not lo3: add(lx([(0.01, -34.5), (2.2, -34.5), (2.2, 34.5), (0.01, 34.5)], sg(10, 6, 4, 4), y=24.0, z=590.0), "hinge_pin", "bright")

    # ---------------------------------------------------------------- feed cover (node FeedCover, hinged at the front)
    cv = "FeedCover"
    add(ex_y([(456, -35), (580, -35), (588, -31), (588, 31), (580, 35), (456, 35)], 40.0, 42.5, bev(0.8), nb), "cv_top", node=cv, dens=1.3)
    add(ex_x([(585.5, 40.0), (588.0, 42.5), (597.5, 30.5), (594.6, 28.6)], -31.0, 31.0, bev(0.6), nb), "cv_nose", node=cv)
    skL = [(456, 20), (472, 20), (472, 31), (584, 31), (584, 22), (597.5, 22), (597.5, 30.5), (588, 42.5), (456, 42.5)]
    skR = [(456, 20), (498, 20), (498, 31), (548, 31), (548, 20), (597.5, 20), (597.5, 30.5), (588, 42.5), (456, 42.5)]
    add(ex_x(skL, 33.4, 35.0, bev(0.5), nb), "cv_skirt_L", node=cv)
    add(ex_x(skR, -35.0, -33.4, bev(0.5), nb), "cv_skirt_R", node=cv)
    add(bx(-33.4, 33.4, 21.0, 40.0, 456, 458), "cv_rear", node=cv)
    for sx in (-1, 1):   # hinge knuckles round the pin
        add(lx([(2.3, min(sx * 20.5, sx * 33.0)), (5.0, min(sx * 20.5, sx * 33.0)), (5.0, max(sx * 20.5, sx * 33.0)), (2.3, max(sx * 20.5, sx * 33.0))],
               sg(16, 10, 6, 4), y=24.0, z=590.0), "cv_knuckle", node=cv)
        add(bx(min(sx * 20.5, sx * 33.0), max(sx * 20.5, sx * 33.0), 26.0, 40.0, 584.0, 592.0), "cv_knuckle", node=cv)
    if q <= 1:   # pressed stiffening ribs on the cover top
        for xx in (-13.0, 13.0):
            add(bx(xx - 2.5, xx + 2.5, 42.0, 43.7, 468, 574, Lq(q, 0.8, 0.6), 1), "cv_rib", node=cv)
    # cover latch at the rear right: thumb lever on the top, tongue down into the receiver top
    add(ex_y([(450, -31), (469, -31), (469, -20), (457, -18.5), (450, -21)], 42.5, 45.2, bev(0.6), nb), "cv_latch", node=cv)
    if q <= 2:
        add(bx(-30, -21, 18.6, 42.6, 451.5, 455.5, Lq(q, 0.5, 0, 0, 0), 1), "cv_latch", node=cv)
    if q <= 1:   # underside: feed cam, feed lever, pawls, cartridge guide spring (seen with the cover open)
        cam = [(-26, 36.5, 518), (-12, 36.5, 520), (0, 36.5, 528), (12, 36.5, 536), (26, 36.5, 538)]
        add(sweep(chaikin(np.array(cam), 2 if hi else 1), rect_shape(5.0, 6.0, 0.6), up=(0, 1, 0)), "cv_cam", node=cv)
        add(bx(-4, 28, 31.0, 40.0, 540, 552, 0.8, 1), "cv_lever", node=cv)
        for xx in (-16.0, 4.0):
            add(bx(xx, xx + 7, 25.0, 40.0, 556, 563, 0.6, 1), "cv_pawl", node=cv)
        add(bx(-18, 18, 37.4, 40.0, 470, 506, 0.4, 1), "cv_spring", "spring", node=cv)
        add(lx([(0.01, -24), (2.4, -24), (2.4, 24), (0.01, 24)], 8, y=36.0, z=559.5), "cv_pawlpin", "bright", node=cv)

    # ---------------------------------------------------------------- rear sight (base fixed, leaf = node RearSight)
    if not lo3:
        add(bx(-13, 13, R_TOP - 0.2, 23.0, 404, 450, Lq(q, 1.0, 0.6, 0, 0), 1), "rs_base")
        ear = [(406, 23), (406, 33), (411, 38.5), (443, 38.5), (448, 33), (448, 23)]
        for sx in (-1, 1):
            add(ex_x(ear, min(sx * 9.5, sx * 13), max(sx * 9.5, sx * 13), bev(0.6), nb), "rs_ear")
        add(lx([(0.01, -13.6), (2.0, -13.6), (2.0, 13.6), (0.01, 13.6)], sg(10, 6, 4, 4), y=27.0, z=RS_Z), "rs_pin", "bright")
    rsn = "RearSight"
    for xx0, xx1 in ((4.0, 8.0), (-8.0, -4.0)):
        add(bx(xx0, xx1, 23.5, 64.0, RS_Z - 1.5, RS_Z + 1.5, Lq(q, 0.5, 0.3, 0, 0), 1), "rs_leaf", node=rsn, dens=2.0)
    add(bx(-8, 8, 23.5, 27.5, RS_Z - 1.5, RS_Z + 1.5, Lq(q, 0.5, 0.3, 0, 0), 1), "rs_leaf", node=rsn, dens=2.0)
    add(bx(-8, 8, 61.0, 64.5, RS_Z - 1.5, RS_Z + 1.5, Lq(q, 0.5, 0.3, 0, 0), 1), "rs_leaf", node=rsn, dens=2.0)
    if q <= 2:
        rb_ = Lq(q, 0.6, 0.4, 0, 0)
        for (x0, x1, y0, y1) in ((4.6, 10.5, SIGHT_Y - 7, SIGHT_Y + 7), (-10.5, -4.6, SIGHT_Y - 7, SIGHT_Y + 7),
                                 (-4.7, 4.7, SIGHT_Y + 4.6, SIGHT_Y + 7), (-4.7, 4.7, SIGHT_Y - 7, SIGHT_Y - 4.6)):
            add(bx(x0, x1, y0, y1, RS_Z - 3.0, RS_Z + 3.0, rb_, 1), "rs_slide", node=rsn)
        add(lz([(1.1, RS_Z - 1.0), (6.4, RS_Z - 1.0), (6.4, RS_Z + 1.0), (1.1, RS_Z + 1.0), (1.1, RS_Z - 1.0)],
               sg(20, 12, 6, 6), y=SIGHT_Y), "rs_aperture", node=rsn, proj="cyl")
    if q <= 1:   # elevation knob right (-X), windage knob left (+X), both knurled
        ek = lx([(0.01, -21.5), (6.6, -21.5), (7.4, -20.7), (7.4, -14.6), (6.6, -13.8), (3.5, -13.8), (3.5, -13.0), (0.01, -13.0)], sg(22, 12, 8, 6), y=30.0, z=426.0)
        if hi: ek = knurl(ek, 0, 7.3, 26, 0.08)
        add(ek, "rs_knob_e", proj="cyl", ax=0, dens=1.4)
        wk = lx([(0.01, 13.0), (3.0, 13.0), (3.0, 13.8), (5.6, 13.8), (6.4, 14.6), (6.4, 19.2), (5.6, 20.0), (0.01, 20.0)], sg(20, 12, 8, 6), y=31.0, z=443.5)
        if hi: wk = knurl(wk, 0, 6.3, 22, 0.08)
        add(wk, "rs_knob_w", proj="cyl", ax=0, dens=1.4)

    # ---------------------------------------------------------------- charging handle (right side, rests forward)
    ch = "ChargingHandle"
    add(bx(-35.5, -21.0, -29.4, -22.6, 482, 494, Lq(q, 1.0, 0.6, 0, 0), 1), "ch_stem", node=ch)
    add(lx([(0.01, -46.5), (5.0, -46.5), (6.8, -44.2), (6.8, -38.0), (5.2, -35.0), (0.01, -35.0)] if q < 2 else [(0.01, -46.5), (6.8, -46.5), (6.8, -35.0), (0.01, -35.0)],
           sg(20, 10, 6, 4), y=-26.0, z=488.0), "ch_knob", node=ch, proj="cyl", ax=0)

    # ---------------------------------------------------------------- trigger housing, grip, guard, trigger, safety
    add(ex_x([(333, -52.3), (449, -52.3), (449, -58), (443, -70), (338, -70), (333, -63)], -17.0, 17.0, bev(1.6), nb), "th_box")
    if q <= 1:
        for sx in (-1, 1):
            for (zz, yy) in ((341.0, -58.0), (431.0, -59.5)):
                add(dome_x(sx * 17.0, sx, yy, zz, 3.0, 1.1, sg(10, 6, 4, 4)), "th_pin")
    kg = sg(36, 18, 10, 6)
    srs = list(np.linspace(-4, 104, sg(19, 8, 5, 3))) + ([108.5, 111.5, 113.2] if q < 2 else [110.5, 113.2] if q < 3 else [113.2])
    rings = []
    for s in srs:
        f = 1.0 if s <= 104 else float(np.interp(s, [104, 108.5, 111.5, 113.2], [1.0, 0.95, 0.8, 0.45]))
        hf, hb, hw = grip_hf(min(s, 104)), grip_hb(min(s, 104)), grip_hw(min(s, 104))
        sec = rr_ring(hf, -hb, hw, hw, 13.0, 13.0, 1.8, kg) * f
        c = grip_pt(s)
        rings.append(c[None] + sec[:, 1:2] * GF[None] + sec[:, 0:1] * np.array((1.0, 0, 0))[None])
    add(loft(rings), "grip", "plastic", dens=1.2)
    if q <= 1:
        gs = grip_pt(52.0, -2.0)
        add(dome_x(grip_hw(52) - 0.4, 1, gs[1], gs[2], 4.6, 1.3, sg(14, 8, 6, 4)), "grip_screw")
    gend = grip_pt(40.0, grip_hf(40.0) - 1.0)
    gpath = chaikin(np.array([(0, -69.5, 441.5), (0, -82, 451.5), (0, -96, 452.5), (0, -106, 446), (0, -110, 432), (0, gend[1] + 1.5, gend[2] + 6), (0, gend[1], gend[2])]),
                    Lq(q, 2, 1, 1, 0))
    add(strap_yz(gpath, rrect(3.0, 11.0, Lq(q, 1.2, 1.0, 1.0, 1.0), Lq(q, 2, 1, 0, 0))), "guard", dens=1.4)
    if not lo3:
        tp = chaikin(np.array([(0, -64, 437), (0, -76, 436.5), (0, -86, 434.5), (0, -94, 431), (0, -98, 427.5)]), Lq(q, 2, 1, 0, 0))
        add(strap_yz(tp, rrect(4.0, 6.6, 1.0, Lq(q, 2, 1, 0, 0))), "trigger", node="Trigger")
    else:
        add(bx(-3, 3, -98, -64, 428, 438), "trigger", node="Trigger")
    if q <= 2:   # safety lever, left side of the housing
        add(ex_x([(429, -56.5), (437, -56.5), (439, -60), (432.5, -71.0), (427.5, -69.5)], 17.0, 19.6, bev(0.6), nb), "safety")
        if q <= 1: add(lx([(0.01, 17.0), (4.2, 17.0), (4.2, 20.2), (3.4, 21.0), (0.01, 21.0)], sg(12, 8, 6, 4), y=-59.0, z=433.0), "safety")

    # ---------------------------------------------------------------- forearm (plastic) and front sling swivel
    kf = sg(64, 36, 16, 8)
    fz = [599.0, 600.5, 603.0] + list(np.linspace(612, 772, sg(9, 4, 2, 1))) + [781.0, 787.0, 790.5, 792.0]
    fs = [0.975, 1.0, 1.0] + [1.0] * sg(9, 4, 2, 1) + [1.0, 0.985, 0.95, 0.88]
    if q >= 2: fz, fs = [599.0, 603.0, 781.0, 792.0], [0.975, 1.0, 1.0, 0.9]
    add(loft([fore_ring(z, kf, s_) for z, s_ in zip(fz, fs)]), "fore", "plastic", dens=1.0)
    FSW = np.array((31.0, -50.0, 768.0))
    if q <= 2:
        add(lx([(0.01, 29.5), (6.0, 29.5), (6.0, 32.6), (4.6, 34.0), (0.01, 34.0)], sg(14, 8, 6, 4), y=FSW[1], z=FSW[2]), "fsw_base")
    if not lo3:
        loop = [(35.0, FSW[1], FSW[2] - 15), (35.0, FSW[1] - 9, FSW[2] - 15), (35.0, FSW[1] - 15, FSW[2] - 10), (35.0, FSW[1] - 15, FSW[2] + 10),
                (35.0, FSW[1] - 9, FSW[2] + 15), (35.0, FSW[1], FSW[2] + 15)]
        lp = chaikin(np.array(loop), Lq(q, 2, 1, 0, 0)); lp = np.vstack([lp, lp[:1]])
        add(tube(lp, 2.0, sg(6, 5, 4, 3), "M", caps=(False, False)), "fsw_loop")
        add(lx([(0.01, 33.0), (2.4, 33.0), (2.4, 37.0), (0.01, 37.0)], sg(8, 6, 4, 4), y=FSW[1], z=FSW[2]), "fsw_loop")

    # ---------------------------------------------------------------- barrel assembly (node BarrelAssembly)
    ba = "BarrelAssembly"
    bprof = [(0.01, 598.0), (16.5, 598.0), (16.5, 615.0), (15.6, 616.8), (14.5, 617.6), (14.3, 700.0), (13.8, 790.0), (13.3, 838.0),
             (12.2, 868.0), (11.6, 900.0), (11.5, 999.5), (4.4, 999.5), (3.9, 998.0), (3.9, 985.0), (0.01, 985.0)]
    if q >= 2: bprof = [(0.01, 598.0), (16.5, 598.0), (16.5, 617.0), (14.3, 618.0), (13.3, 838.0), (11.5, 900.0), (11.5, 999.5), (0.01, 999.5)]
    add(lz(bprof, sg(28, 16, 10, 6)), "barrel", "barrel", node=ba, proj="cyl", nsec=4, dens=0.8)
    if not lo3:
        add(lz([(13.2, 836), (16.6, 836), (17.2, 837), (17.2, 861), (16.6, 862), (13.2, 862)], sg(28, 14, 8, 6)), "gas_band", "barrel", node=ba, proj="cyl")
        add(bx(-7.0, 7.0, -24.0, -11.5, 838, 860, Lq(q, 1.0, 0.6, 0, 0), 1), "gas_web", "barrel", node=ba)
    add(lz([(0.01, 784.0), (13.6, 784.0), (15.0, 786.0), (15.0, 868.0), (14.2, 870.0), (0.01, 870.0)] if q < 2 else [(0.01, 784.0), (15.0, 784.0), (15.0, 870.0), (0.01, 870.0)],
           sg(28, 14, 8, 6), y=-36.0), "gas_cyl", "barrel", node=ba, proj="cyl")
    add(ex_z(hexagon(14.6, (0, -36.0), 30.0), 869.5, 884.0, bev(1.0), nb), "gas_nut", node=ba)
    if q <= 1:
        add(lz([(0.01, 883.5), (6.0, 883.5), (6.0, 887.5), (5.2, 889.0), (0.01, 889.0)], sg(14, 8, 6, 4), y=-36.0), "gas_plug", node=ba)
    # bipod yoke clamped round the gas cylinder; legs hinge on a cross pin below it
    add(lz([(14.8, 798), (18.0, 798), (18.6, 799), (18.6, 821), (18.0, 822), (14.8, 822)], sg(28, 14, 8, 6), y=-36.0), "yoke_band", node=ba, proj="cyl")
    add(bx(-4.6, 4.6, -70.0, -50.0, 800, 822, Lq(q, 1.0, 0.6, 0, 0), 1), "yoke_spine", node=ba)
    for sx in (-1, 1):
        add(bx(min(sx * 19.6, sx * 23.0), max(sx * 19.6, sx * 23.0), -70.0, -49.0, 800, 822, Lq(q, 1.0, 0.6, 0, 0), 1), "yoke_cheek", node=ba)
    if not lo3:
        add(lx([(0.01, -25.2), (3.6, -25.2), (3.6, -23.0), (2.3, -23.0), (2.3, 23.0), (3.6, 23.0), (3.6, 25.2), (0.01, 25.2)], sg(12, 8, 6, 4), y=-62.0, z=811.0),
            "yoke_pin", "bright", node=ba)
    # legs (rest = folded forward): straight under the gas cylinder, then bent up toward the barrel so the two spade
    # feet meet side by side behind the flash suppressor
    for nd, sx in (("Bipod_L", 1), ("Bipod_R", -1)):
        px, py, pz = PIV_GUN[nd]
        Mb = leg_bend(sx)
        add(lx([(0.01, min(sx * 5.2, sx * 19.0)), (6.6, min(sx * 5.2, sx * 19.0)), (6.6, max(sx * 5.2, sx * 19.0)), (0.01, max(sx * 5.2, sx * 19.0))],
               sg(14, 10, 6, 4), y=py, z=pz), "leg_knuckle", node=nd, proj="cyl", ax=0)
        add(lz([(0.01, pz + 2.0), (6.8, pz + 3.0), (7.6, pz + 6.0), (7.6, LEG_ZB + 3.0), (0.01, LEG_ZB + 3.0)], sg(14, 10, 6, 4), x=px, y=py),
            "leg_upper", node=nd, proj="cyl", nsec=3, dens=0.9)
        add(lz([(0.01, -3.0), (7.6, -3.0), (7.6, 62.0), (6.8, 64.0), (5.9, 64.0)] if q < 3 else [(0.01, -3.0), (7.6, -3.0), (7.6, 64.0), (0.01, 64.0)],
               sg(14, 10, 6, 4)).xf(Mb), "leg_upper", node=nd, proj="cyl", nsec=3, dens=0.9)
        add(lz([(5.9, 50.0), (5.9, 150.0), (0.01, 150.0)] if q < 3 else [(0.01, 60.0), (5.9, 60.0), (5.9, 150.0), (0.01, 150.0)],
               sg(12, 8, 6, 4)).xf(Mb), "leg_lower", node=nd, proj="cyl", nsec=3)
        if not lo3:
            col = lz([(5.9, 54.0), (8.8, 54.0), (9.6, 55.0), (9.6, 67.0), (8.8, 68.0), (5.9, 68.0)], sg(18, 12, 8, 6))
            if hi: col = knurl(col, 2, 9.5, 18, 0.07)
            add(col.xf(Mb), "leg_collar", node=nd, proj="cyl")
        # foot: socket cap and a flat two-claw spade, its blade across the leg (faces the ground thrust when deployed)
        add(lz([(5.6, 146.0), (7.4, 147.0), (7.4, 153.0), (5.0, 155.0), (0.01, 155.0)], sg(12, 8, 6, 4)).xf(Mb), "leg_foot", node=nd, proj="cyl")
        spade = [(151, -4.5), (151, 4.5), (158, 9.0), (169, 9.0), (175, 6.5), (170.5, 2.2), (170.5, -2.2), (175, -6.5), (169, -9.0), (158, -9.0)]
        add(ex_y(spade, -1.7, 1.7, Lq(q, 0.5, 0.3, 0, 0), sg(1, 1, 0, 0)).xf(Mb), "leg_spade", node=nd, dens=1.4)
        if q <= 1:   # latch spring wound round the leg below the knuckle
            t = np.linspace(0, 4 * 2 * math.pi, sg(26, 18, 12, 8))
            hel = np.c_[px + 9.0 * np.cos(t), py + 9.0 * np.sin(t), pz + 12.0 + 18.0 * t / t[-1]]
            add(tube(hel, 0.9, 4, "M", caps=(True, True)), "leg_spring", "spring", node=nd)
    # carry handle: barrel clamps and bail, folded down to the left (rotate about the bore axis to carry)
    chn = "CarryHandle"; Mh = Rz(D(CARRY_REST))
    if not lo3:
        for z0 in (652.0, 734.0):
            add(lz([(14.4, z0), (19.0, z0), (19.6, z0 + 1), (19.6, z0 + 13), (19.0, z0 + 14), (14.4, z0 + 14)], sg(28, 14, 8, 6)).xf(Mh), "ch_ring", node=chn, proj="cyl")
            add(bx(-6.5, 6.5, 16.0, 26.0, z0 + 0.5, z0 + 13.5, Lq(q, 1.0, 0.6, 0, 0), 1).xf(Mh), "ch_lug", node=chn)
            if q <= 1:
                add(lx([(0.01, -9.5), (2.8, -9.5), (2.8, 9.5), (0.01, 9.5)], 8, y=21.0, z=z0 + 7).xf(Mh), "ch_bolt", "bright", node=chn)
                add(ex_x(hexagon(4.4, (z0 + 7, 21.0)), 6.4, 9.6, 0.4, 1).xf(Mh), "ch_nut", node=chn)
    hpath = np.array([(0, 24.0, 659.0), (0, 38.0, 661.0), (0, 48.0, 668.0), (0, 51.5, 680.0), (0, 51.5, 712.0), (0, 48.0, 734.0), (0, 38.0, 739.0), (0, 24.0, 741.0)])
    hpath = chaikin(hpath, Lq(q, 2, 1, 0, 0))
    add(sweep(hpath, rect_shape(10.0, 6.5, Lq(q, 1.2, 1.0, 0.0, 0.0)), side=(1, 0, 0)).xf(Mh), "ch_bail", node=chn)
    if q <= 2:
        add(bx(-7.6, 7.6, 46.0, 57.5, 684.0, 708.0, Lq(q, 3.0, 2.0, 0, 0), sg(1, 1, 0, 0)).xf(Mh), "ch_grip", "plastic", node=chn)
    # front sight on its barrel band
    if not lo3:
        add(lz([(11.4, 972.0), (14.8, 972.0), (15.4, 973.0), (15.4, 993.0), (14.8, 994.0), (11.4, 994.0)], sg(28, 14, 8, 6)), "fs_band", node=ba, proj="cyl")
    add(ex_x([(975.0, 13.0), (975.0, 34.0), (978.5, 45.0), (989.5, 45.0), (993.0, 34.0), (993.0, 13.0)], -6.0, 6.0, bev(0.8), nb), "fs_post", node=ba)
    add(ex_x([(980.0, 44.5), (981.5, SIGHT_Y), (986.5, SIGHT_Y), (988.0, 44.5)], -1.3, 1.3, Lq(q, 0.3, 0, 0, 0), 1), "fs_blade", node=ba, dens=1.5)
    # flash suppressor: threaded collar, five slotted prongs, closed front ring
    fsn = sg(36, 18, 10, 6)
    add(lz([(11.4, 993.5), (14.4, 993.5), (15.0, 994.5), (15.0, 1009.5), (14.6, 1010.0), (11.0, 1010.0)], fsn), "fsupp_collar", node=ba, proj="cyl")
    if q <= 1:
        for i in range(5):
            a0 = i * 72 - 21; a1 = i * 72 + 21
            add(ex_z(sector(11.0, 14.6, a0, a1, Lq(q, 5, 2)), 1009.5, 1090.5, Lq(q, 0.5, 0), 1), "fsupp_prong", node=ba, dens=0.8)
        add(lz([(11.0, 1090.0), (14.6, 1090.0), (14.6, 1102.5), (13.6, 1105.0), (11.8, 1105.0), (11.0, 1104.0), (11.0, 1090.0)], fsn), "fsupp_ring", node=ba, proj="cyl")
    else:
        add(lz([(0.01, 1009.5), (14.6, 1009.5), (14.6, 1105.0), (9.0, 1105.0), (9.0, 1095.0), (0.01, 1095.0)], fsn), "fsupp_ring", node=ba, proj="cyl")
    return L


# =================================================================== 2. pedestal mount (mm, origin = base plate centre on the bed)
YAW_Y, PITCH_Y = 1010.0, 1160.0
GUN_SOCK = np.array((0.0, 1205.0, 60.0))        # SOCKET_Gun (on Pitch) = gun SOCKET_Mount
CAN_SOCK = np.array((223.5, 1035.0, 29.5))      # SOCKET_AmmoCan (on Pitch) = can SOCKET_Tray
PIV_MNT = {"Yaw": (0.0, YAW_Y, 0.0), "Pitch": (0.0, PITCH_Y, 0.0)}
POST_R = 32.5                                   # post tube 65 mm OD
CLAMP_Y = 560.0                                 # mid-post clamp collar
CR_Z0 = -50.0                                   # rear end of the cradle (clear of the trigger guard at every elevation)
PLATE = 320.0; PLATE_T = 12.0; PLATE_RC = 22.0; HOLE_R = 9.5
HOLES = [(-1, -1), (1, -1), (-1, 1), (1, 1), (-1, 0), (1, 0)]    # cell indices (x, z) relative to the centre cell
BOLTED = [(-1, -1), (1, -1), (-1, 1), (1, 1)]

def cell_plate(n, hseg_mul=1):
    """Base plate top surface: 3 x 3 cells sharing boundary samples; six cells carry a bolt hole (annulus), the
    plate corners are rounded. Returns (top mesh, hole outlines)."""
    W = PLATE; c3 = W / 3; e = np.linspace(-W / 2, W / 2, 4)
    def corner_arc(cx, cz, din, dout, na):
        cpt = np.array((cx, cz)); din = np.asarray(din, float); dout = np.asarray(dout, float)
        st = cpt - din * PLATE_RC; en = cpt + dout * PLATE_RC; cc = st + dout * PLATE_RC
        a0 = math.atan2(*(st - cc)[::-1]); a1 = math.atan2(*(en - cc)[::-1])
        if a1 < a0: a1 += 2 * math.pi
        if a1 - a0 > math.pi: a1 -= 2 * math.pi
        return [tuple(cc + PLATE_RC * np.array((math.cos(a), math.sin(a)))) for a in np.linspace(a0, a1, na)]
    def boundary(i, j):
        x0, x1, z0, z1 = e[i], e[i + 1], e[j], e[j + 1]
        sides = [((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0))]
        pts = []
        for (a, b) in sides:
            for t in np.linspace(0, 1, n, endpoint=False): pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        out = []
        for k_, p in enumerate(pts):
            if abs(abs(p[0]) - W / 2) < 1e-6 and abs(abs(p[1]) - W / 2) < 1e-6:
                prv, nxt = np.array(pts[k_ - 1]), np.array(pts[(k_ + 1) % len(pts)])
                din = np.array(p) - prv; din /= np.linalg.norm(din); dout = nxt - np.array(p); dout /= np.linalg.norm(dout)
                out += corner_arc(p[0], p[1], din, dout, 5)
            else: out.append(p)
        return out
    tops = []; holes = []
    for i in range(3):
        for j in range(3):
            B = np.array(boundary(i, j)); cc = np.array(((e[i] + e[i + 1]) / 2, (e[j] + e[j + 1]) / 2))
            if (i - 1, j - 1) in HOLES:
                ang = np.arctan2(B[:, 1] - cc[1], B[:, 0] - cc[0])
                Hc = cc + HOLE_R * np.c_[np.cos(ang), np.sin(ang)]
                P = np.vstack([B, Hc]); k_ = len(B); I = []
                for a in range(k_):
                    b = (a + 1) % k_; I += [(a, b, k_ + b), (a, k_ + b, k_ + a)]
                holes.append(Hc)
            else:
                P = np.vstack([cc, B]); k_ = len(B); I = [(0, 1 + a, 1 + (a + 1) % k_) for a in range(k_)]
            P3 = np.c_[P[:, 0], np.full(len(P), PLATE_T), P[:, 1]]
            tops.append(fix_winding(Mesh(P3, np.tile((0, 1.0, 0), (len(P3), 1)), np.zeros((len(P3), 2)), I, "M")))
    return merge(tops), holes

def plate_outline(n):
    """Rounded-square perimeter of the base plate with n samples per cell side (matches cell_plate)."""
    W = PLATE; pts = []
    m = 3 * n
    for (a, b) in (((-W / 2, -W / 2), (W / 2, -W / 2)), ((W / 2, -W / 2), (W / 2, W / 2)), ((W / 2, W / 2), (-W / 2, W / 2)), ((-W / 2, W / 2), (-W / 2, -W / 2))):
        for t in np.linspace(0, 1, m, endpoint=False): pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    out = []
    for k_, p in enumerate(pts):
        if abs(abs(p[0]) - W / 2) < 1e-6 and abs(abs(p[1]) - W / 2) < 1e-6:
            prv, nxt = np.array(pts[k_ - 1]), np.array(pts[(k_ + 1) % len(pts)])
            din = np.array(p) - prv; din /= np.linalg.norm(din); dout = nxt - np.array(p); dout /= np.linalg.norm(dout)
            cpt = np.array(p); st = cpt - din * PLATE_RC; en = cpt + dout * PLATE_RC; cc = st + dout * PLATE_RC
            a0 = math.atan2(*(st - cc)[::-1]); a1 = math.atan2(*(en - cc)[::-1])
            if a1 < a0: a1 += 2 * math.pi
            if a1 - a0 > math.pi: a1 -= 2 * math.pi
            out += [tuple(cc + PLATE_RC * np.array((math.cos(a), math.sin(a)))) for a in np.linspace(a0, a1, 5)]
        else: out.append(p)
    return out

_MSWAP = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])   # holed_plate (x=a, y=t, z=b) -> (x = t, y = a, z = b)

def holed_plate(a0, a1, b0, b1, holes, ns, t0, t1, hn):
    """Flat rectangular plate in the (x=a, z=b) plane, thickness along y (t0..t1), with round through-holes
    (ca, cb, r). The face is split into one cell per hole along a; each cell is an annulus from its sampled
    boundary to the hole circle at the same angles, so the holes are real (no T-junctions inside a face)."""
    hs = sorted(holes)
    e = [a0] + [(hs[i][0] + hs[i + 1][0]) / 2 for i in range(len(hs) - 1)] + [a1]
    tops, walls = [], []
    for i, (ca, cb, r) in enumerate(hs):
        x0, x1 = e[i], e[i + 1]
        sides = [((x0, b0), (x1, b0)), ((x1, b0), (x1, b1)), ((x1, b1), (x0, b1)), ((x0, b1), (x0, b0))]
        B = []
        for (p, q_) in sides:
            for t in np.linspace(0, 1, max(ns, hn // 4), endpoint=False): B.append((p[0] + (q_[0] - p[0]) * t, p[1] + (q_[1] - p[1]) * t))
        B = np.array(B); ang = np.arctan2(B[:, 1] - cb, B[:, 0] - ca)
        Hc = np.c_[ca + r * np.cos(ang), cb + r * np.sin(ang)]
        k_ = len(B); Pp = np.vstack([B, Hc]); I = []
        for a in range(k_):
            b = (a + 1) % k_; I += [(a, b, k_ + b), (a, k_ + b, k_ + a)]
        for yy, ny_ in ((t1, 1.0), (t0, -1.0)):
            P3 = np.c_[Pp[:, 0], np.full(len(Pp), yy), Pp[:, 1]]
            tops.append(fix_winding(Mesh(P3, np.tile((0, ny_, 0), (len(P3), 1)), np.zeros((len(P3), 2)), I, "M")))
        walls.append(wall_strip([tuple(p) for p in Hc], t0, t1, inward=True))
    walls.append(wall_strip([(a0, b0), (a1, b0), (a1, b1), (a0, b1)], t0, t1))
    return merge(tops + walls)

def weld_ring(part_name, add, c, R, y, r, n, cls="weld"):
    path = np.array([(c[0] + R * math.cos(2 * math.pi * i / n), y, c[1] + R * math.sin(2 * math.pi * i / n)) for i in range(n + 1)])
    WELD[part_name] = ("ring", np.array((c[0], y, c[1])), np.array((0, 1.0, 0)))
    return add(tube(path, r, 4, "M", caps=(False, False)), part_name, cls)

def weld_line(part_name, add, p0, p1, r, n, cls="weld"):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    path = np.array([p0 + (p1 - p0) * t for t in np.linspace(0, 1, n)])
    WELD[part_name] = ("line", p0, p1)
    return add(tube(path, r, 4, "M", caps=(True, True)), part_name, cls)

def mount_parts(q):
    L = []
    def add(m, part, cls="od", node=None, dens=1.0, proj="box", ax=2, nsec=4, post=None):
        L.append(It(m, part, "od", cls, node, dens, proj, ax, nsec, post)); return m
    sg = lambda a, b, c: Lq(q, a, b, c)
    hi, mid = q == 0, q <= 1
    # ---------------------------------------------------------------- base plate with six bolt holes, four bolts
    n = sg(3, 3, 2)
    top, holes = cell_plate(n)
    add(top, "plate", dens=0.8)
    add(wall_strip(plate_outline(n), 0.0, PLATE_T), "plate_edge", dens=0.8)
    for hc in holes:
        add(wall_strip([tuple(p) for p in hc], 0.0, PLATE_T, inward=True), "plate_hole")
    if q <= 1:
        bolt = ex_y(hexagon(13.6, (0, 0), 0), 15.0, 24.5, Lq(q, 1.2, 0.8), 1)
        wash = ly([(16.8, 12.0), (16.8, 14.6), (16.2, 15.2), (0.01, 15.2)], sg(10, 8, 8))
        posts_b, posts_w = [], []
        for k_, (i, j) in enumerate(BOLTED):
            c = np.array((i * PLATE / 3, j * PLATE / 3))
            posts_b.append(chain(T(c[0], 0, c[1]), Ry(D(7 + 23 * k_))))
            posts_w.append(T(c[0], 0, c[1]))
        add(bolt, "bolt_head", "steel", post=posts_b, dens=1.5)
        add(wash, "washer", "steel", post=posts_w, proj="cyl", ax=1, dens=1.2)
    else:
        bolt = ly([(0.01, 12.0), (15.0, 12.0), (15.0, 24.5), (0.01, 24.5)], 6)
        add(bolt, "bolt_head", "steel", post=[T(i * PLATE / 3, 0, j * PLATE / 3) for (i, j) in BOLTED])
    # ---------------------------------------------------------------- post: welded sleeve with gussets, tube, clamp, yaw collar
    sseg = sg(22, 16, 12)
    add(ly([(44.5, PLATE_T - 0.5), (44.5, 158.0), (43.5, 161.0), (34.0, 167.0), (POST_R, 167.5)], sseg), "sleeve", proj="cyl", ax=1, nsec=4)
    add(ly([(POST_R, 166.0), (POST_R, 972.0)], sg(24, 16, 10)), "post", proj="cyl", ax=1, nsec=4, dens=0.6)
    gus = [(43.5, PLATE_T), (112.0, PLATE_T), (112.0, PLATE_T + 9.0), (43.5, 146.0)]
    gus_m = ex_z(gus, -5.0, 5.0, Lq(q, 0.8, 0.5, 0), sg(1, 1, 0))
    gpost = [chain(Ry(D(45 + 90 * k_))) for k_ in range(4)]
    add(gus_m, "gusset", post=gpost, dens=1.0)
    if q <= 1:
        weld_ring("weld_sleeve", add, (0, 0), 46.2, PLATE_T + 1.0, 3.2, sg(20, 16, 12))
        weld_line("weld_gus_plate", add, (47.0, PLATE_T + 0.8, 6.6), (110.5, PLATE_T + 0.8, 6.6), 3.0, sg(4, 3, 3))
        weld_line("weld_gus_sleeve", add, (46.0, PLATE_T + 3.0, 6.6), (46.0, 141.0, 6.6), 3.0, sg(5, 3, 3))
        L[-2].post = [chain(Ry(D(45 + 90 * k_)), S(1, 1, sz)) for k_ in range(4) for sz in (1, -1)]
        L[-1].post = [chain(Ry(D(45 + 90 * k_)), S(1, 1, sz)) for k_ in range(4) for sz in (1, -1)]
    # split clamp collar at mid-post (height adjustment): band, two ears at the rear, two bolts and nuts
    add(ly([(POST_R - 0.2, CLAMP_Y - 18.0), (39.0, CLAMP_Y - 18.0), (40.5, CLAMP_Y - 16.5), (40.5, CLAMP_Y + 16.5), (39.0, CLAMP_Y + 18.0),
            (POST_R - 0.2, CLAMP_Y + 18.0)], sseg), "clamp", proj="cyl", ax=1, dens=1.2)
    for sx in (-1, 1):
        add(ex_x([(-36.0, CLAMP_Y - 16.0), (-58.0, CLAMP_Y - 14.0), (-60.0, CLAMP_Y - 10.0), (-60.0, CLAMP_Y + 10.0), (-58.0, CLAMP_Y + 14.0),
                  (-36.0, CLAMP_Y + 16.0)], min(sx * 2.0, sx * 8.0), max(sx * 2.0, sx * 8.0), Lq(q, 0.8, 0.5, 0), sg(1, 1, 0)), "clamp_ear")
    for yy in (CLAMP_Y - 7.0, CLAMP_Y + 7.0):
        add(lx([(0.01, -16.0), (4.0, -16.0), (4.0, 15.0), (3.2, 16.0), (0.01, 16.0)], sg(8, 6, 6), y=yy, z=-51.0), "clamp_bolt", "steel", proj="cyl", ax=0)
        add(ex_x(hexagon(6.6, (-51.0, yy), 0.0), -14.0, -8.0), "clamp_nut", "steel")
        add(ex_x(hexagon(6.6, (-51.0, yy), 0.0), 8.0, 13.0), "clamp_nut", "steel")
    # yaw collar welded on the post top
    add(ly([(POST_R, 966.0), (36.0, 966.0), (40.0, 970.0), (40.0, 1006.5), (39.0, 1009.0), (36.0, YAW_Y), (0.01, YAW_Y)], sseg), "collar", proj="cyl", ax=1, nsec=4, dens=1.3)
    if q <= 1:
        weld_ring("weld_collar", add, (0, 0), POST_R + 1.8, 967.2, 2.4, sg(20, 16, 12))

    # ---------------------------------------------------------------- Yaw: cast pintle head
    yn = "Yaw"
    add(ly([(0.01, YAW_Y), (38.6, YAW_Y), (38.6, YAW_Y + 3.0), (0.01, YAW_Y + 3.0)], sseg), "yaw_washer", "grease", node=yn, proj="cyl", ax=1)
    if q <= 1:
        tor = [(39.0 + 1.6 * math.cos(a), YAW_Y + 1.5 + 1.6 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 4)]
        add(ly(tor, sg(18, 14, 12)), "grease_ring", "grease", node=yn, proj="cyl", ax=1)
    add(ly([(0.01, YAW_Y + 3.0), (41.0, YAW_Y + 3.0), (42.5, YAW_Y + 5.0), (42.5, 1022.0), (40.0, 1026.0), (38.0, 1032.0), (38.0, 1056.0)], sseg),
        "yaw_sleeve", node=yn, proj="cyl", ax=1, nsec=4)
    # the head casting: blends from the round sleeve into the yoke base with generous fillets
    kk = sg(24, 16, 12)
    def ring_y(hw_, hd_, rc, yy):
        p = rr_ring(hd_, -hd_, hw_, hw_, rc, rc, 0.0, kk, ns=8, na=6); return np.c_[p[:, 0], np.full(kk, yy), p[:, 1]]
    def circ(r, yy):
        a = np.linspace(0, 2 * math.pi, kk, endpoint=False) + math.pi / kk
        p = rr_ring(r, -r, r, r, r * 0.99, r * 0.99, 0.0, kk, ns=8, na=6); return np.c_[p[:, 0], np.full(kk, yy), p[:, 1]]
    head = [circ(38.0, 1055.0), circ(40.5, 1062.0), ring_y(52.0, 44.0, 26.0, 1069.0), ring_y(58.0, 50.0, 22.0, 1074.0), ring_y(58.0, 50.0, 22.0, 1079.0),
            ring_y(56.0, 48.0, 20.0, 1081.0)] if q < 2 else [circ(38.0, 1055.0), ring_y(58.0, 50.0, 22.0, 1072.0), ring_y(58.0, 50.0, 22.0, 1081.0)]
    add(loft(head, caps=(False, True)), "yoke_base", node=yn, dens=1.0)
    arc = [(50.0 * math.cos(D(a)), PITCH_Y + 50.0 * math.sin(D(a))) for a in np.linspace(0, 180, sg(13, 7, 4))]
    cheek = [(-48.0, 1079.5), (48.0, 1079.5)] + arc
    for sx in (-1, 1):
        add(ex_x(cheek, min(sx * 44.0, sx * 54.0), max(sx * 44.0, sx * 54.0), Lq(q, 2.4, 1.5, 0), sg(2, 1, 0)), "yoke_cheek_" + ("L" if sx > 0 else "R"), node=yn, dens=1.2)
        add(lx([(0.01, 54.0), (22.0, 54.0), (22.0, 61.0), (21.0, 62.0), (0.01, 62.0)][:: 1] if sx > 0 else [(0.01, -62.0), (21.0, -62.0), (22.0, -61.0), (22.0, -54.0), (0.01, -54.0)],
               sg(14, 12, 10), y=PITCH_Y, z=0.0), "yoke_boss", node=yn, proj="cyl", ax=0)
    if q <= 1:   # cast fillets where the cheeks rise from the base, inside and out (instanced)
        weld_line("weld_yoke", add, (55.6, 1081.6, -44.0), (55.6, 1081.6, 44.0), 2.6, sg(6, 4, 3))
        L[-1].node = yn; L[-1].cls = "od"
        L[-1].post = [np.eye(4), S(-1, 1, 1), T(-13.2, 0, 0), chain(S(-1, 1, 1), T(-13.2, 0, 0))]
    # left: trunnion nut and pin end
    add(ex_x(hexagon(14.5, (0.0, PITCH_Y), 0.0), 61.5, 70.5, Lq(q, 1.0, 0.6, 0), sg(1, 1, 0)), "tr_nut", "steel", node=yn)
    add(lx([(0.01, 70.0), (5.4, 70.0), (5.4, 73.0), (4.6, 74.0), (0.01, 74.0)], sg(10, 8, 6), y=PITCH_Y, z=0.0), "tr_pin", "steel", node=yn)
    # right: elevation friction lock hub and handle
    add(lx([(0.01, -75.0), (11.0, -75.0), (12.0, -74.0), (12.0, -61.5), (0.01, -61.5)], sg(18, 12, 8), y=PITCH_Y, z=0.0), "el_hub", node=yn, proj="cyl", ax=0)
    lev = np.array([(-70.0, PITCH_Y, 0.0), (-70.0, PITCH_Y - 10.0, -20.0), (-70.0, PITCH_Y - 22.0, -48.0), (-70.0, PITCH_Y - 30.0, -72.0)])
    add(sweep(lev, rect_shape(8.0, 9.0, Lq(q, 1.2, 0.8, 0)), side=(1, 0, 0)), "el_lever", node=yn)
    add(lx([(0.01, -77.5), (5.8, -77.0), (8.6, -74.0), (9.2, -70.0), (8.6, -66.0), (5.8, -63.0), (0.01, -62.5)], sg(12, 8, 6), y=PITCH_Y - 31.0, z=-75.0),
        "el_knob", node=yn, proj="cyl", ax=0)
    # yaw lock: boss on the sleeve's rear, clamp screw onto the collar, lever handle with a ball grip
    add(lz([(0.01, -54.0), (10.5, -54.0), (11.5, -53.0), (11.5, -36.0), (0.01, -36.0)], sg(16, 10, 8), y=1036.0), "yl_boss", node=yn, proj="cyl")
    if q <= 2:
        add(lz([(0.01, -60.0), (7.0, -60.0), (7.0, -54.0), (0.01, -54.0)], sg(12, 8, 6), y=1036.0), "yl_hub", "steel", node=yn, proj="cyl")
        ylp = np.array([(0.0, 1036.0, -57.0), (-22.0, 1034.0, -64.0), (-48.0, 1030.0, -70.0), (-66.0, 1027.0, -73.0)])
        add(sweep(chaikin(ylp, Lq(q, 1, 1, 0)), rect_shape(7.0, 6.0, Lq(q, 1.0, 0.6, 0)), side=(0, 1, 0)), "yl_lever", node=yn)
        add(lx([(0.01, -6.0), (4.6, -5.2), (6.8, -2.6), (7.2, 0.0), (6.8, 2.6), (4.6, 5.2), (0.01, 6.0)], sg(12, 8, 6), y=1027.0, z=-73.0).xf(T(-71.0, 0, 0)),
            "yl_ball", node=yn, proj="cyl", ax=0)
    # grease fitting on the sleeve skirt (front-left)
    if q <= 1:
        zf = chain(T(0, 1018.0, 0), Ry(D(40.0)), T(0, 0, 42.0))
        add(ex_y(hexagon(4.6, (0, 0), 0.0), -0.1, 0.1, 0, 0).xf(T(0, 0, 0)) if False else
            ly([(0.01, -3.5), (4.6, -3.5), (4.6, 3.5), (0.01, 3.5)], 6).xf(chain(zf, Rx(D(90)), T(0, 3.5, 0))), "zerk", "steel", node=yn)
        add(ly([(0.01, 7.0), (2.0, 7.0), (2.0, 10.0), (3.0, 11.5), (2.4, 13.5), (0.01, 14.0)], 8).xf(chain(zf, Rx(D(90)))), "zerk", "steel", node=yn)
    # travel lock: lug hanging from the sleeve front; T-handle pin (stowed, withdrawn) on a short chain
    add(ex_x([(36.5, 1035.0), (53.0, 1035.0), (53.0, 984.0), (49.0, 980.0), (44.5, 980.0), (41.5, 984.0), (41.5, 1013.0), (36.5, 1017.0)], -8.0, 8.0,
             Lq(q, 0.8, 0.5, 0), sg(1, 1, 0)), "tp_lug", node=yn)
    add(lz([(0.01, 43.0), (4.0, 43.0), (4.0, 64.0), (5.2, 64.0), (5.2, 67.0), (0.01, 67.0)], sg(10, 8, 6), y=992.0), "tp_pin", "steel", node=yn, proj="cyl")
    add(lx([(0.01, -18.0), (3.4, -18.0), (3.6, -16.0), (3.6, 16.0), (3.4, 18.0), (0.01, 18.0)], sg(10, 8, 6), y=992.0, z=68.5), "tp_handle", "steel", node=yn, proj="cyl", ax=0)
    if q <= 1:   # chain: handle end -> eye on the lug, sagging
        ch_pts = [(16.5, 988.0, 69.0), (13.0, 978.0, 66.0), (10.0, 971.5, 61.0), (8.5, 972.0, 55.0), (8.3, 980.0, 50.0)]
        cp_ = resample(chaikin(np.array(ch_pts), 2), 7.0)
        links = []
        for i in range(len(cp_) - 1):
            a, b = cp_[i], cp_[i + 1]; c = (a + b) / 2; d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
            u = np.cross(d, (1, 0, 0) if i % 2 == 0 else (0, 0, 1)); u /= np.linalg.norm(u) + 1e-9
            ring = [c + d * 3.6 * math.cos(t) + u * 1.9 * math.sin(t) for t in np.linspace(0, 2 * math.pi, 7)]
            links.append(tube(np.array(ring), 0.65, 4, "M", caps=(False, False)))
        add(merge(links), "tp_chain", "steel", node=yn, dens=1.5)

    # ---------------------------------------------------------------- Pitch: trunnion hub, pressed cradle channel, clevis + sprung pin, saddle, latch
    pn = "Pitch"
    add(lx([(0.01, -43.5), (19.0, -43.5), (20.0, -42.5), (20.0, 42.5), (19.0, 43.5), (0.01, 43.5)], sg(16, 12, 10), y=PITCH_Y, z=0.0), "cr_hub", node=pn, proj="cyl", ax=0)
    add(bx(-30, 30, PITCH_Y, 1181.0, -26, 26, Lq(q, 2.0, 1.2, 0), sg(1, 1, 0)), "cr_web", node=pn)
    # pressed U channel, 3 mm sheet, bend radius 5, the flange tops rolled
    bn = sg(4, 2, 1)
    def bend(cx, cy, r, a0, a1): return [(cx + r * math.cos(D(a)), cy + r * math.sin(D(a))) for a in np.linspace(a0, a1, bn + 1)]
    outer = [(-38.0, 1197.0)] + bend(-33.0, 1185.0, 5.0, 180, 270) + bend(33.0, 1185.0, 5.0, 270, 360) + [(38.0, 1197.0)]
    inner = [(35.0, 1197.0)] + bend(33.0, 1185.0, 2.0, 360, 270) + bend(-33.0, 1185.0, 2.0, 270, 180) + [(-35.0, 1197.0)]
    add(ex_z(outer + inner, CR_Z0, 145.0, Lq(q, 0.6, 0.4, 0), 1), "cr_channel", node=pn, dens=1.0)
    if q <= 1:
        for sx in (-1, 1):
            add(lz([(0.01, CR_Z0), (2.2, CR_Z0), (2.2, 145.0), (0.01, 145.0)], 6, x=sx * 36.5, y=1197.8), "cr_roll", node=pn, proj="cyl")
    ear_arc = [(60.0 + 7.5 * math.cos(D(a)), GUN_SOCK[1] + 7.5 * math.sin(D(a))) for a in np.linspace(0, 180, sg(9, 5, 3))]
    ear = [(52.5, 1184.0), (67.5, 1184.0)] + ear_arc
    for sx in (-1, 1):
        add(ex_x(ear, min(sx * 10.6, sx * 16.6), max(sx * 10.6, sx * 16.6), Lq(q, 0.8, 0.5, 0), sg(1, 1, 0)), "cr_ear", node=pn)
    # spring-loaded cradle pin: head and ring pull on the left, the spring between the ear and a washer
    add(lx([(0.01, -18.0), (3.0, -18.0), (3.0, 31.0), (5.6, 31.0), (5.6, 34.5), (4.8, 35.5), (0.01, 35.5)], sg(12, 8, 6), y=GUN_SOCK[1], z=GUN_SOCK[2]),
        "cr_pin", "steel", node=pn, proj="cyl", ax=0)
    if q <= 2:
        add(lx([(3.0, 27.5), (6.2, 27.5), (6.2, 29.0), (3.0, 29.0)], sg(12, 8, 6), y=GUN_SOCK[1], z=GUN_SOCK[2]), "cr_washer", "steel", node=pn, proj="cyl", ax=0)
        rc = np.array((38.0, GUN_SOCK[1] - 9.5, GUN_SOCK[2]))
        ring = [rc + np.array((0.0, 9.5 * math.cos(t), 9.5 * math.sin(t))) for t in np.linspace(0, 2 * math.pi, sg(13, 9, 7))]
        add(tube(np.array(ring), 1.3, sg(5, 4, 4), "M", caps=(False, False)), "cr_ring", "steel", node=pn)
    if q <= 1:
        t = np.linspace(0, 5 * 2 * math.pi, 26)
        hel = np.c_[17.2 + 10.0 * t / t[-1], GUN_SOCK[1] + 4.4 * np.cos(t), GUN_SOCK[2] + 4.4 * np.sin(t)]
        add(tube(hel, 0.75, 4, "M", caps=(True, True)), "cr_spring", "steel", node=pn)
        add(lx([(0.01, -19.5), (3.4, -19.5), (3.4, -17.5), (0.01, -17.5)], 8, y=GUN_SOCK[1], z=GUN_SOCK[2]), "cr_pin", "steel", node=pn)
    add(bx(-20, 20, 1183.0, 1210.5, CR_Z0, CR_Z0 + 13, Lq(q, 1.5, 1.0, 0), sg(1, 1, 0)), "cr_saddle", node=pn)
    if q <= 2:
        add(bx(-18, 18, 1210.2, 1212.9, CR_Z0 + 1, CR_Z0 + 12, Lq(q, 0.8, 0, 0), 1), "cr_pad", "rubber", node=pn)
        add(bx(-27.6, -24.8, 1194.0, 1224.0, CR_Z0 + 0.5, CR_Z0 + 12.5, Lq(q, 0.8, 0, 0), 1), "cr_latch", node=pn)
        add(bx(-25.0, -20.0, 1194.0, 1201.0, CR_Z0 + 0.5, CR_Z0 + 12.5), "cr_latch", node=pn)
        if q <= 1:
            add(lz([(0.01, CR_Z0 - 2.0), (3.2, CR_Z0 - 2.0), (3.2, CR_Z0 + 15.0), (0.01, CR_Z0 + 15.0)], 8, x=-23.0, y=1197.5), "cr_latch_pin", "steel", node=pn)
    # ---------------------------------------------------------------- can tray (left of the cradle): pressed tray, lightening holes, guide lip
    tx0, tx1 = CAN_SOCK[0] - 143.5, CAN_SOCK[0] + 143.5          # 80 .. 367
    tz0, tz1 = CAN_SOCK[2] - 51.0, CAN_SOCK[2] + 51.0             # -21.5 .. 80.5
    ty = CAN_SOCK[1]
    hz = CAN_SOCK[2]
    if q <= 1:
        add(holed_plate(tx0, tx1, tz0, tz1, [(tx0 + 80.0, hz, 19.0), (tx1 - 80.0, hz, 19.0)], sg(3, 3, 2), ty - 3.0, ty, sg(16, 10, 8)), "tray_floor", node=pn, dens=0.8)
        for cx in (tx0 + 80.0, tx1 - 80.0):
            add(ly([(19.0, ty - 3.0), (19.0, ty - 6.5), (22.5, ty - 3.0)], sg(16, 10, 8), x=cx, z=hz), "tray_lip_hole", node=pn, proj="cyl", ax=1)
    else:
        add(bx(tx0, tx1, ty - 3.0, ty, tz0, tz1), "tray_floor", node=pn, dens=0.8)
    # side walls pressed up from the floor with a radiused bend and a rolled top edge
    for (za, zb, zr) in ((tz1 - 2.0, tz1, tz1 - 1.0), (tz0, tz0 + 2.0, tz0 + 1.0)):
        add(bx(tx0 + 2.0, tx1 - 2.0, ty - 1.0, ty + 45.0, za, zb), "tray_side", node=pn)
        if q <= 1:
            add(lx([(0.01, tx0 + 2.0), (2.0, tx0 + 2.0), (2.0, tx1), (0.01, tx1)], 6, y=ty + 45.5, z=zr), "tray_roll", node=pn, proj="cyl", ax=0)
    add(bx(tx1 - 2.0, tx1, ty - 1.0, ty + 45.0, tz0, tz1, Lq(q, 0.6, 0, 0), 1), "tray_end", node=pn)
    if q <= 1:
        add(lz([(0.01, tz0), (2.0, tz0), (2.0, tz1), (0.01, tz1)], 6, x=tx1 - 1.0, y=ty + 45.5), "tray_roll", node=pn, proj="cyl")
    # inner wall (cradle side): two flanged lightening holes in its lower part
    hy = (1095.0, 1160.0)
    if q <= 1:
        wm = holed_plate(ty - 1.0, 1214.0, tz0, tz1, [(hy[0], hz, 18.0), (hy[1], hz, 18.0)], sg(3, 3, 2), tx0, tx0 + 2.0, sg(16, 10, 8))
        add(wm.xf(_MSWAP), "tray_inner", node=pn, dens=0.8)
        for yy in hy:
            add(lx([(18.0, tx0 + 2.0), (18.0, tx0 + 5.5), (21.5, tx0 + 2.0)], sg(16, 10, 8), y=yy, z=hz), "tray_lip_hole", node=pn, proj="cyl", ax=0)
    else:
        add(bx(tx0, tx0 + 2.0, ty - 1.0, 1214.0, tz0, tz1), "tray_inner", node=pn, dens=0.8)
    # link-guide lip: curved sheet from the inner wall top up toward the gun's feed-tray entry
    lp = bezier((tx0 + 1.0, 1213.0), (tx0 + 0.0, 1236.0), (tx0 - 4.0, 1252.0), (71.0, 1263.0), sg(9, 5, 3))
    lip_poly = [(p[0] + 1.0, p[1]) for p in lp] + [(p[0] - 1.0, p[1] + 0.3) for p in lp[::-1]]
    add(ex_z(lip_poly, tz0 + 6.0, tz1 - 8.0, Lq(q, 0.5, 0, 0), 1), "guide_lip", node=pn, dens=1.0)
    if q <= 1:
        for zz in (tz0 + 6.0, tz1 - 8.0):
            tg_ = np.gradient(lp, axis=0); tg_ /= np.linalg.norm(tg_, axis=1, keepdims=True); nr_ = np.c_[tg_[:, 1], -tg_[:, 0]]
            chk = [tuple(p) for p in lp] + [tuple(p) for p in (lp + nr_ * 13.0)[::-1]]
            add(ex_z(chk, zz - 1.0, zz + 1.0), "guide_cheek", node=pn)
    # front bracket plate (cradle channel -> tray), its lower edge folded over as a stiffening flange
    brk = [(38.0, 1180.0), (38.0, 1197.0), (112.0, 1197.0), (132.0, 1176.0), (132.0, ty - 3.0), (tx0, ty - 3.0), (tx0, 1150.0), (60.0, 1180.0)]
    add(ex_z(brk, tz1, tz1 + 3.0, Lq(q, 0.8, 0.5, 0), sg(1, 1, 0)), "tray_bracket", node=pn, dens=0.8)
    fl = [(60.0, 1180.0), (tx0, 1150.0)]
    d_ = np.array(fl[1]) - np.array(fl[0]); L_ = float(np.linalg.norm(d_)); a_ = math.degrees(math.atan2(d_[1], d_[0]))
    add(bx(0.0, L_, -3.0, 0.0, tz1, tz1 + 14.0).xf(chain(T(fl[0][0], fl[0][1], 0), Rz(D(a_)))), "tray_flange", node=pn)
    add(bx(0.0, 1197.0 - 1180.0, -3.0, 0.0, tz1, tz1 + 14.0).xf(chain(T(38.0, 1180.0, 0), Rz(D(90)), S(1, -1, 1))), "tray_flange", node=pn)
    if q <= 1:
        weld_line("weld_bracket", add, (38.5, 1197.5, tz1 + 1.5), (38.5, 1180.0, tz1 + 1.5), 1.8, 5)
        L[-1].node = pn
    return L


# =================================================================== 3. ammunition can (mm, origin bottom centre, long axis X)
CAN_L, CAN_W, CAN_H = 279.0, 94.0, 155.0       # body (the lid adds to 180)
CAN_RC = 6.0
LID_HINGE = np.array((143.0, 172.0, 0.0))
LID_OPEN = -112.0                              # deg about +Z at the hinge (rest pose = open)
LATCH_PIV_C = np.array((-143.0, 171.0, 0.0))   # latch pivot on the lid end (closed-lid frame)
M_LID = chain(T(*LID_HINGE), Rz(D(LID_OPEN)), T(*(-LID_HINGE)))
BELT_OUT = np.array((-139.5, 166.0, 0.0))      # where the belt leaves the can (over the inner-end rim)
RD_Z0 = -35.5                                  # case head of a round in the can (rounds point +Z)

def can_ring(hw, hd, rc, y, na):
    """Rounded rectangle (half sizes hw along X, hd along Z, corner radius rc) with na samples per corner only: the
    flat faces need no in-between vertices."""
    pts = []
    for (cx, cz, a0) in ((hw - rc, hd - rc, 0), (-hw + rc, hd - rc, 90), (-hw + rc, -hd + rc, 180), (hw - rc, -hd + rc, 270)):
        for a in np.linspace(a0, a0 + 90, na): pts.append((cx + rc * math.cos(D(a)), y, cz + rc * math.sin(D(a))))
    return np.array(pts)

def can_parts(q):
    L = []
    def add(m, part, cls="can", node=None, dens=1.0, proj="box", ax=2, nsec=4, post=None):
        L.append(It(m, part, "od", cls, node, dens, proj, ax, nsec, post)); return m
    sg = lambda a, b, c: Lq(q, a, b, c)
    k = sg(5, 3, 2)
    hw, hd = CAN_L / 2, CAN_W / 2
    # body: open-topped shell, rolled top rim, inner floor
    rings = [can_ring(hw - 1.5, hd - 1.5, CAN_RC, 0.0, k), can_ring(hw, hd, CAN_RC, 2.5, k), can_ring(hw, hd, CAN_RC, CAN_H - 1.0, k),
             can_ring(hw - 0.6, hd - 0.6, CAN_RC, CAN_H, k), can_ring(hw - 1.3, hd - 1.3, CAN_RC, CAN_H - 1.0, k), can_ring(hw - 1.3, hd - 1.3, CAN_RC, 12.0, k)]
    R = np.asarray(rings)
    body = loft(R, caps=(True, False))
    fl = R[-1]; c = fl.mean(0); kk = len(fl)
    floor = fix_winding(Mesh(np.vstack([c, fl]), np.tile((0, 1.0, 0), (kk + 1, 1)), np.zeros((kk + 1, 2)), [(0, 1 + i, 1 + (i + 1) % kk) for i in range(kk)], "M"))
    add(merge([body, floor]), "can_body", dens=1.6)
    if q <= 1:   # pressed bead round the body below the lid line and the bottom skirt bead
        for yy in (138.0, 8.0):
            add(loft([can_ring(hw + 0.01, hd + 0.01, CAN_RC, yy - 2.5, k), can_ring(hw + 1.2, hd + 1.2, CAN_RC + 1.2, yy, k),
                      can_ring(hw + 0.01, hd + 0.01, CAN_RC, yy + 2.5, k)], caps=(False, False)),
                "can_bead", dens=0.6)
    # hinge hooks at the outer end (+X) and the catch lug at the inner end (-X)
    for zz in (-28.0, 22.0):
        add(ex_z([(hw - 0.5, 128.0), (hw + 2.5, 128.0), (hw + 5.5, 150.0), (hw + 7.0, 166.0), (hw + 4.5, 170.0), (hw + 1.0, 168.0), (hw + 1.5, 150.0), (hw - 0.5, 140.0)],
                  zz, zz + 6.0, Lq(q, 0.6, 0.4, 0), 1), "can_hook")
    add(ex_x([(-16, 116), (16, 116), (14, 127), (-14, 127)], -hw - 3.6, -hw + 0.5, Lq(q, 0.8, 0.5, 0), 1), "can_catch")
    # ---------------------------------------------------------------- lid (node Lid): authored closed, rotated open about the hinge
    lid = []
    lk = k
    lrings = [can_ring(hw + 1.0, hd + 1.0, CAN_RC + 1, 150.0, lk), can_ring(hw + 1.6, hd + 1.6, CAN_RC + 1.5, 151.5, lk), can_ring(hw + 1.6, hd + 1.6, CAN_RC + 1.5, 177.0, lk),
              can_ring(hw + 0.4, hd + 0.4, CAN_RC + 0.5, 180.0, lk), can_ring(hw - 2.0, hd - 2.0, CAN_RC, 180.2, lk)]
    lid.append((loft(lrings, caps=(False, True)), "lid_shell", "can"))
    # inside of the lid: inner skirt and the rubber gasket
    lid.append((loft([can_ring(hw + 1.0, hd + 1.0, CAN_RC + 1, 150.0, lk), can_ring(hw + 0.4, hd + 0.4, CAN_RC + 0.5, 150.0, lk),
                      can_ring(hw + 0.4, hd + 0.4, CAN_RC + 0.5, 176.5, lk)], caps=(False, False)).flip(),
                "lid_inner", "can"))
    lid.append((loft([can_ring(hw + 0.4, hd + 0.4, CAN_RC + 0.5, 176.5, lk), can_ring(hw - 5.0, hd - 5.0, CAN_RC, 176.5, lk),
                      can_ring(hw - 5.0, hd - 5.0, CAN_RC, 179.0, lk)], caps=(False, True)).flip(), "lid_gasket", "gasket"))
    lid.append((bx(-118, 118, 180.0, 182.0, -30, 30, Lq(q, 2.0, 1.2, 0), 1), "lid_panel", "can"))
    # carry handle: folding strap on two pivot brackets
    for xx in (-62.0, 62.0):
        lid.append((ex_x([(-7, 180.0), (7, 180.0), (5, 189.0), (-5, 189.0)], xx - 4.0, xx + 4.0, Lq(q, 0.6, 0.4, 0), 1), "lid_bracket", "can"))
    hp = np.array([(-62.0, 186.0, 0.0), (-56.0, 188.5, 0.0), (-40.0, 189.6, 0.0), (40.0, 189.6, 0.0), (56.0, 188.5, 0.0), (62.0, 186.0, 0.0)])
    lid.append((sweep(chaikin(hp, Lq(q, 1, 1, 0)), rect_shape(14.0, 3.0, 0.0), side=(0, 0, 1)), "lid_handle", "steel"))
    # hinge knuckle rod at the +X end
    lid.append((lz([(0.01, -32.0), (3.6, -32.0), (3.6, 32.0), (0.01, 32.0)], sg(8, 6, 5), x=LID_HINGE[0], y=LID_HINGE[1]), "lid_knuckle", "can"))
    lid.append((bx(hw - 1.0, LID_HINGE[0] + 1.0, 168.0, 178.0, -20.0, 20.0, Lq(q, 1.0, 0.6, 0), 1), "lid_knuckle", "can"))
    for m, pn_, cl in lid:
        add(m.xf(M_LID), pn_, cl, node="Lid", dens=0.85 if pn_ == "lid_shell" else 1.0)
    # latch lever (node Latch, child of Lid): hinged on the lid's inner end, released (swung out 28 deg)
    lat = [bx(-hw - 4.4, -hw - 1.8, 118.0, 171.0, -19.0, 19.0, Lq(q, 0.8, 0.5, 0), 1),
           bx(-hw - 4.4, -hw + 1.0, 116.0, 120.0, -19.0, 19.0, Lq(q, 0.6, 0, 0), 1)]
    Mlat = chain(T(*LATCH_PIV_C), Rz(D(-28.0)), T(*(-LATCH_PIV_C)))
    for m in lat: add(m.xf(Mlat).xf(M_LID), "latch", "can", node="Latch")
    add(lz([(0.01, -21.0), (3.2, -21.0), (3.2, 21.0), (0.01, 21.0)], sg(6, 5, 4), x=LATCH_PIV_C[0], y=LATCH_PIV_C[1]).xf(M_LID), "latch_pin", "steel", node="Latch")
    return L


# =================================================================== 4. 7.62 mm linked belt (instanced rounds and M13 links)
RD_PROF_HI = [(0.01, 0.0), (5.2, 0.0), (5.97, 0.6), (5.97, 1.3), (4.95, 1.6), (4.95, 2.8), (5.97, 3.6), (5.95, 10.0), (5.77, 39.6), (4.4, 43.6),
              (4.39, 51.0)]
BU_PROF_HI = [(0.01, 50.8), (3.91, 50.8), (3.91, 55.5), (3.6, 60.5), (2.7, 65.5), (1.5, 69.4), (0.7, 71.0), (0.01, 71.1)]
PITCH_BELT = 16.0

def belt_path(kind):
    """Centre line (x, y) of the belt's rounds in the can frame ('can': hanging over the inner end) or in the mount
    frame ('feed': rising from the can on the tray, up the guide lip, into the gun's feed tray)."""
    if kind == "can":
        layer = [(110.0, 142.0), (-118.0, 142.0)]
        up = bezier((-118.0, 142.0), (-132.0, 142.5), (-136.0, 154.0), (-139.5, 166.5), 8)
        over = [(-139.5 + 9.0 * math.cos(D(a)) - 9.0, 157.5 + 9.0 * math.sin(D(a))) for a in np.linspace(90, 180, 6)]
        hang = bezier((-148.5, 157.5), (-149.5, 120.0), (-150.0, 90.0), (-146.5, 58.0), 10)
        pts = np.vstack([np.array(layer), up[1:], np.array(over)[1:], hang[1:]])
    else:
        cx, cy = CAN_SOCK[0], CAN_SOCK[1]
        layer = [(cx + 110.0, cy + 142.0), (cx - 118.0, cy + 142.0)]
        up = bezier((cx - 118.0, cy + 142.0), (cx - 132.0, cy + 143.0), (cx - 137.0, cy + 156.0), (cx - 139.5, cy + 172.0), 8)
        top = GUN_SOCK[1] - MOUNT_LUG[1] + FEED_RD[1]            # round centre height on the gun's feed tray
        rise = bezier((cx - 139.5, cy + 172.0), (cx - 143.0, 1236.0), (72.0, 1268.0), (60.0, top), 10)
        tray = [(60.0, top), (0.0, top)]
        pts = np.vstack([np.array(layer), up[1:], rise[1:], np.array(tray)[1:]])
    return pts

def belt_stations(kind):
    pts = belt_path(kind)
    p3 = np.c_[pts, np.zeros(len(pts))]
    L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p3, axis=0), axis=1))]
    if kind == "can":
        s = np.arange(0.0, L_[-1] - 2.0, PITCH_BELT)
        s = s[s >= L_[-1] - 2.0 - PITCH_BELT * 13]          # 13 rounds: the rest of the top layer, over the rim, hanging
    else:
        s = L_[-1] - np.arange(0.0, L_[-1] - 2.0, PITCH_BELT)  # first round sits exactly on the feed position
        s = np.sort(s)
        s = s[s >= L_[-1] - PITCH_BELT * 19]
    x = np.interp(s, L_, p3[:, 0]); y = np.interp(s, L_, p3[:, 1])
    tx = np.gradient(x); ty = np.gradient(y); nrm = np.hypot(tx, ty) + 1e-9
    return np.c_[x, y], np.c_[tx / nrm, ty / nrm]

def round_meshes(q, full=True):
    seg = Lq(q, 7, 6, 4) if full else Lq(q, 4, 3, 3)
    arc = (0, 360) if full else (90, 270)            # in-can layer: only the upper half shows (lathe 180 deg -> +Y)
    cp = [(0.01, 0.0), (5.97, 0.0), (5.97, 3.4), (5.77, 39.6), (4.39, 43.6), (4.39, 51.0)]
    if not full: cp = cp[2:]
    bp = [(3.91, 50.0), (3.91, 56.0), (2.9, 64.0), (1.4, 69.5), (0.01, 71.1)] if q == 0 else [(3.91, 50.0), (3.91, 56.0), (2.2, 66.0), (0.01, 71.1)]
    if q >= 2: cp, bp = [(0.01, 0.0), (5.97, 0.0), (5.77, 41.0), (4.39, 51.0)], [(3.91, 50.0), (0.01, 71.1)]
    case = lathe(cp, seg, "M", 30, arc=arc).xf(Rx(D(90)))
    bull = lathe(bp, seg, "M", 30, arc=arc).xf(Rx(D(90)))
    return case, bull

def link_mesh(q, full=True):
    """M13 link round one case: a front loop behind the shoulder, a double rear loop, and the connecting spine on the
    belt's outer side (local +Y), in the round's frame (axis +Z, case head at z = 0)."""
    seg = Lq(q, 5, 4, 3) if full else 3
    out = []
    r0, r1 = 6.05, 6.75
    arc = (-150, 150) if full else (-95, 95)
    for (z0, z1) in ((27.0, 34.0), (6.0, 14.5)):
        prof = [(r0, z0), (r1, z0 + 0.4), (r1, z1 - 0.4), (r0, z1)]
        out.append(lathe(prof, seg, "M", 50, arc=(arc[0] + 180, arc[1] + 180)).xf(Rx(D(90))))
    out.append(bx(-1.8, 1.8, 6.2, 7.6, 6.0, 34.0, 0.0, 0))
    return merge(out)

def belt_parts(q, kind):
    """Rounds + links along the belt path. kind 'can' (AmmoCan_762 frame) or 'feed' (mount frame). Every fifth round is a
    tracer (orange-tipped bullet)."""
    L = []
    if q >= 3: q = 2
    st, tg = belt_stations(kind)
    zc = RD_Z0 + (CAN_SOCK[2] if kind == "feed" else 0.0)
    full_k = []; half_k = []
    for i, ((x, y), t) in enumerate(zip(st, tg)):
        in_layer = abs(t[1]) < 0.05 and y < (CAN_SOCK[1] if kind == "feed" else 0.0) + 150.0
        (half_k if in_layer else full_k).append(i)
    def inst(idx):
        Ms_c, Ms_b, Ms_t, Ms_l = [], [], [], []
        for i in idx:
            (x, y), t = st[i], tg[i]
            ang = math.atan2(t[1], t[0])
            nrm_ang = ang + math.pi / 2                     # spine on the belt's left-hand side of travel
            M = chain(T(x, y, zc), Rz(nrm_ang - math.pi / 2))
            Mr = chain(T(x, y, zc), Rz(D(37.0 * i)))        # rounds turned arbitrarily (headstamps vary)
            Ms_c.append(Mr)
            (Ms_t if i % 5 == 2 else Ms_b).append(Mr)
            Ms_l.append(M)
        return Ms_c, Ms_b, Ms_t, Ms_l
    for idx, full in ((full_k, True), (half_k, False)):
        if not idx: continue
        Ms_c, Ms_b, Ms_t, Ms_l = inst(idx)
        if not full:   # upper-half shells point up: turn them to face +Y whatever the instance rotation
            Ms_c = [chain(T(st[i][0], st[i][1], zc)) for i in idx]
            Ms_b = [chain(T(st[i][0], st[i][1], zc)) for i in idx if i % 5 != 2]
            Ms_t = [chain(T(st[i][0], st[i][1], zc)) for i in idx if i % 5 == 2]
        case, bull = round_meshes(q, full)
        sfx = "" if full else "_h"
        L.append(It(case, "rd_case" + sfx, "od", "brass", "Belt", 2.0, "cyl", 2, 3, Ms_c))
        if Ms_b: L.append(It(bull, "rd_bullet" + sfx, "od", "copper", "Belt", 2.0, "cyl", 2, 3, Ms_b))
        if Ms_t: L.append(It(bull, "rd_tracer" + sfx, "od", "copper", "Belt", 2.0, "cyl", 2, 3, Ms_t))
        L.append(It(link_mesh(q, full), "link" + sfx, "od", "link", "Belt", 2.0, "box", 2, 4, Ms_l))
    if kind == "can" and q <= 1:   # the layers below the top one: a dark bed of rounds glimpsed between the top layer's cases
        L.append(It(bx(-128.0, 128.0, 118.0, 134.0, -37.0, 37.0), "rd_bed", "od", "bed", "Belt", 0.5))
    return L


# =================================================================== assets
def _M_gun(): return chain(S(0.001), T(*(-GRIP)))
M_MNT = S(0.001)
M_CANF = S(0.001)
def _M_gun_in_mnt(): return chain(S(0.001), T(*(GUN_SOCK - MOUNT_LUG)))
def _M_can_in_mnt(): return chain(S(0.001), T(*CAN_SOCK))

GUN_NODES = ("FeedCover", "BarrelAssembly", "CarryHandle", "Bipod_L", "Bipod_R", "ChargingHandle", "Trigger", "RearSight", "ShoulderRest", "EjectCover")
PIV_CAN = {"Lid": tuple(LID_HINGE), "Latch": tuple((M_LID @ np.r_[LATCH_PIV_C, 1.0])[:3]), "Belt": tuple(BELT_OUT)}

def gun_hulls(M, node_root=None):
    def H(pts, node=None):
        P = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M.T
        h = hull_pts(P[:, :3]); nd = node if node is not None else node_root
        if nd is not None:
            h.node = nd
            src = PIV_GUN.get(node) if node else None
            h.pivot = tuple(float(v) for v in (M @ np.r_[np.asarray(src if src is not None else (GUN_SOCK - (GUN_SOCK - MOUNT_LUG) if False else MOUNT_LUG), float), 1.0])[:3]) if node else None
        return h
    hs = []
    yt0, yb0, _ = butt_tab(-6); yt1, yb1, _ = butt_tab(262)
    hs.append(H([(x, y, z) for x in (-26.5, 26.5) for (y, z) in ((yt0, -9.5), (yb0 - 1, -9.5), (yt1 + 0.5, 262), (yb1, 262))]))
    hs.append(H(box_pts(-25, 25, -66.5, 28.0, 262, 598)))                                         # receiver, tray, sight base
    gb = [grip_pt(s, u) for s in (-4, 113) for u in (-grip_hb(0), grip_hf(10))]
    hs.append(H([(x, p[1], p[2]) for p in gb for x in (-16, 16)] + box_pts(-17, 17, -110.5, -52, 333, 453)))   # housing, guard, grip
    hs.append(H(box_pts(-37.5, 37.5, -71, 4, 599, 792)))                                          # forearm + front swivel
    hs.append(H(box_pts(-35.5, 35.5, 18.5, 45.5, 450, 598), "FeedCover"))
    bpts = cyl_pts((0, 0, 0), 2, 17.0, 598, 1105, 8) + cyl_pts((0, -36, 0), 2, 19.0, 784, 889, 8) + [(-6, 45, 975), (6, 45, 993), (0, SIGHT_Y, 984)] + box_pts(-23, 23, -70, -50, 800, 822)
    hs.append(H(bpts, "BarrelAssembly"))
    for nd, sx in (("Bipod_L", 1), ("Bipod_R", -1)):
        Mb = leg_bend(sx)
        tip = [tuple((Mb @ np.r_[p, 1.0])[:3]) for p in ((9.5, 9.5, 176.0), (-9.5, 9.5, 176.0), (9.5, -9.5, 176.0), (-9.5, -9.5, 176.0))]
        hs.append(H(cyl_pts((sx * 12.0, -62.0, 0), 2, 10.0, 805, LEG_ZB, 6) + tip, nd))
    return hs

def gun_sockets(M, parent_root=None, skip=()):
    from gltf_writer import _quat_from_matrix
    def sock(name, p, fwd=(0, 0, 1), up=(0, 1, 0), parent=None):
        z = np.asarray(fwd, float); z /= np.linalg.norm(z)
        y = np.asarray(up, float); y = y - z * np.dot(y, z); y /= np.linalg.norm(y)
        x = np.cross(y, z); R = np.c_[x, y, z]
        pp = (M @ np.r_[np.asarray(p, float), 1.0])[:3]
        d = dict(name=name, pos=tuple(round(float(v), 6) for v in pp), rot=tuple(_quat_from_matrix(R)))
        par = parent if parent is not None else parent_root
        if par: d["parent"] = par
        return d
    ej = np.array((-1.0, -0.35, 0.3)); ej /= np.linalg.norm(ej)
    out = [
        sock("Grip_R", GRIP, fwd=GF, up=-GA),                                       # +Y up the grip axis, +Z forward
        sock("Support_L", (0.0, -70.0, 700.0)),                                     # palm under the forearm, +Y up
        sock("Trigger_Finger", (0.0, -82.0, 438.5), parent="Trigger"),
        sock("Shoulder", (0.0, -57.0, -6.2)),                                       # buttplate centre, +Z forward
        sock("Cheek_Weld", (9.0, 13.0, 170.0), up=(0.25, 1, 0)),
        sock("Muzzle", (0.0, 0.0, 1105.0), parent="BarrelAssembly"),
        sock("Eject", (-24.6, -24.0, 529.0), fwd=ej, up=(0, 1, 0)),               # +Z = ejection direction (right, a little down)
        sock("FeedIn", (60.0, FEED_RD[1], FEED_RD[2] + 35.5), fwd=(-1, 0, 0)),     # belt entry on the feed-tray lip, +Z = belt travel
        sock("Mount", MOUNT_LUG),                                                    # front mounting-lug pin = Mount_M151_Pedestal SOCKET_Gun
        sock("Sight", (0.0, SIGHT_Y, RS_Z), parent="RearSight"),                    # rear aperture (ADS eye point along -Z)
        sock("Sight_Front", (0.0, SIGHT_Y, FS_Z), parent="BarrelAssembly"),
        sock("Sling_Front", (35.0, -65.0, 768.0)),
        sock("Sling_Rear", (RSW_X + 3.0, RSW_Y - 15.0, 44.0)),
        sock("Bipod_L_Axis", PIV_GUN["Bipod_L"], fwd=(0, 0, 1), up=(0, 1, 0), parent="Bipod_L"),
        sock("Bipod_R_Axis", PIV_GUN["Bipod_R"], fwd=(0, 0, 1), up=(0, 1, 0), parent="Bipod_R"),
    ]
    # the bipod axis sockets: local +X = the leg's hinge axis (rotate the leg node +90 deg about it to deploy)
    for d, sx in ((out[-2], 1), (out[-1], -1)):
        xa = np.array((math.cos(D(BIPOD_SPLAY)), sx * math.sin(D(BIPOD_SPLAY)), 0.0))
        za = np.array((0.0, 0.0, 1.0)); ya = np.cross(za, xa)
        d["rot"] = tuple(_quat_from_matrix(np.c_[xa, ya, za]))
    return [d for d in out if d["name"] not in skip]

def mg_m60(q):
    M = _M_gun()
    return assemble(gun_parts(q), PIV_GUN, M), gun_hulls(M)

def mount_hulls(M):
    def H(pts, node=None):
        P = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M.T
        h = hull_pts(P[:, :3])
        if node: h.node = node; h.pivot = tuple(float(v) for v in (M @ np.r_[PIV_MNT[node], 1.0])[:3])
        return h
    return [H(box_pts(-160, 160, 0, 25, -160, 160)),
            H(cyl_pts((0, 0, 0), 1, 45.0, 0, 170, 8) + cyl_pts((0, 0, 0), 1, 40.0, 966, YAW_Y, 8) + box_pts(-16, 16, CLAMP_Y - 18, CLAMP_Y + 18, -60, -30)),
            H(box_pts(-62, 62, YAW_Y, 1080, -50, 50) + cyl_pts((0, PITCH_Y, 0), 0, 50.0, -78, 78, 8) + [(-78, PITCH_Y - 40, -84)], "Yaw"),
            H(box_pts(-12, 12, 1020, 1048, -60, -36) + box_pts(-78, -64, 1020, 1036, -82, -64), "Yaw"),        # yaw lock lever
            H(box_pts(-18, 18, 970, 1035, 36, 73), "Yaw"),                                                    # travel lock lug + pin
            H(box_pts(-38, 38, 1140, 1213, -55, 145) + box_pts(-28, 28, 1186, 1224, -55, -42), "Pitch"),
            H(box_pts(CAN_SOCK[0] - 143.5, CAN_SOCK[0] + 143.5, CAN_SOCK[1] - 4, 1270, CAN_SOCK[2] - 51, CAN_SOCK[2] + 57), "Pitch")]

def mount_m151(q):
    return assemble(mount_parts(q), PIV_MNT, M_MNT), mount_hulls(M_MNT)

def can_hulls(M, root_node=None):
    def H(pts, node=None):
        P = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M.T
        h = hull_pts(P[:, :3]); nd = node or root_node
        if nd: h.node = nd; h.pivot = tuple(float(v) for v in (M @ np.r_[(PIV_CAN[nd] if nd in PIV_CAN else (0, 0, 0)), 1.0])[:3])
        return h
    hw, hd = CAN_L / 2, CAN_W / 2
    lid = np.c_[np.array(box_pts(-hw - 2, hw + 2, 150, 190, -hd - 2, hd + 2)), np.ones(8)] @ M_LID.T
    return [H(box_pts(-hw - 4, hw + 7, 0, 170, -hd - 1.5, hd + 1.5)), H(lid[:, :3], "Lid")]

def ammo_can(q):
    ms = assemble(can_parts(q) + belt_parts(q, "can"), PIV_CAN, M_CANF)
    hs = can_hulls(M_CANF)
    P = np.c_[np.array(box_pts(-158, -140, 50, 172, -36, 36)), np.ones(8)] @ M_CANF.T
    h = hull_pts(P[:, :3]); h.node = "Belt"; h.pivot = tuple(float(v) for v in (M_CANF @ np.r_[BELT_OUT, 1.0])[:3]); hs.append(h)
    return ms, hs

ASM_PIV = None
def _asm_pivots():
    Mg = chain(T(*(GUN_SOCK - MOUNT_LUG)))
    piv = dict(PIV_MNT)
    for k, v in PIV_GUN.items(): piv[k] = tuple((Mg @ np.r_[v, 1.0])[:3])
    piv["Gun"] = tuple(GUN_SOCK); piv["AmmoCan"] = tuple(CAN_SOCK)
    for k, v in PIV_CAN.items(): piv[k] = tuple(np.asarray(v) + CAN_SOCK)
    return piv

def assembled(q):
    qm = min(q, 2)
    piv = _asm_pivots()
    ms = assemble(mount_parts(qm), PIV_MNT, M_MNT)
    gM = _M_gun_in_mnt()
    ms += assemble(gun_parts(q), {**PIV_GUN, "Gun": tuple(MOUNT_LUG)}, gM, root_node="Gun")
    cM = _M_can_in_mnt()
    ms += assemble(can_parts(qm), {**PIV_CAN, "AmmoCan": (0.0, 0.0, 0.0)}, cM, root_node="AmmoCan")
    ms += assemble(belt_parts(qm, "feed"), {"Belt": tuple(np.asarray(PIV_CAN["Belt"]) + CAN_SOCK)}, M_MNT)
    hs = mount_hulls(M_MNT) + gun_hulls(gM, node_root="Gun")
    for h in hs:
        if getattr(h, "node", None) == "Gun": h.pivot = tuple(float(v) for v in GUN_SOCK * 0.001)
    ch = can_hulls(cM, root_node="AmmoCan")
    for h in ch:
        if h.node == "AmmoCan": h.pivot = tuple(float(v) for v in CAN_SOCK * 0.001)
    return ms, hs + ch

PARENTS = {
    "MG_M60": {"CarryHandle": "BarrelAssembly", "Bipod_L": "BarrelAssembly", "Bipod_R": "BarrelAssembly"},
    "Mount_M151_Pedestal": {"Pitch": "Yaw"},
    "AmmoCan_762": {"Latch": "Lid"},
    "Gun_M60_Pedestal_Assembled": {"Pitch": "Yaw", "Gun": "Pitch", "AmmoCan": "Pitch",
                                   "FeedCover": "Gun", "BarrelAssembly": "Gun", "ChargingHandle": "Gun", "Trigger": "Gun",
                                   "RearSight": "Gun", "ShoulderRest": "Gun", "EjectCover": "Gun",
                                   "CarryHandle": "BarrelAssembly", "Bipod_L": "BarrelAssembly", "Bipod_R": "BarrelAssembly",
                                   "Lid": "AmmoCan", "Latch": "Lid", "Belt": "AmmoCan"},
}

def _mount_sockets(M):
    from gltf_writer import _quat_from_matrix
    p = lambda v: tuple(round(float(x), 6) for x in (M @ np.r_[np.asarray(v, float), 1.0])[:3])
    return [dict(name="Base", pos=p((0, 0, 0))),
            dict(name="Gun", pos=p(GUN_SOCK), parent="Pitch"),
            dict(name="AmmoCan", pos=p(CAN_SOCK), parent="Pitch"),
            dict(name="Gunner_Feet", pos=p((0, 0, -560)))]

def _can_sockets(M, parent_root=None, skip=()):
    p = lambda v: tuple(round(float(x), 6) for x in (M @ np.r_[np.asarray(v, float), 1.0])[:3])
    from gltf_writer import _quat_from_matrix
    rot_out = tuple(_quat_from_matrix(np.c_[(0, 0, 1.0), (0, 1.0, 0), (-1.0, 0, 0)]))
    hp = (M_LID @ np.r_[(0.0, 190.0, 0.0), 1.0])[:3]
    out = [dict(name="BeltOut", pos=p(BELT_OUT), rot=rot_out),
           dict(name="Tray", pos=p((0, 0, 0))),
           dict(name="Handle", pos=p(hp), parent="Lid")]
    for d in out:
        if "parent" not in d and parent_root: d["parent"] = parent_root
    return [d for d in out if d["name"] not in skip]

def _asm_sockets():
    s = _mount_sockets(M_MNT)
    s += gun_sockets(_M_gun_in_mnt(), parent_root="Gun", skip=("Mount",))
    for d in _can_sockets(_M_can_in_mnt(), parent_root="AmmoCan", skip=("Tray",)):
        d["name"] = "Can_" + d["name"]; s.append(d)
    return s

SOCKETS = {"MG_M60": gun_sockets(_M_gun()), "Mount_M151_Pedestal": _mount_sockets(M_MNT), "AmmoCan_762": _can_sockets(M_CANF),
           "Gun_M60_Pedestal_Assembled": _asm_sockets()}
AO = {k: dict(floor=False, ceiling=False, wall=False, refine=0.0) for k in ("MG_M60", "AmmoCan_762")}
AO.update({k: dict(floor=False, ceiling=False, wall=False, refine=0.0) for k in ("Mount_M151_Pedestal", "Gun_M60_Pedestal_Assembled")})

_D_GUN = ("US Machine Gun 7.62 mm M60, early-1960s pattern: stamped sheet-steel receiver with riveted trunnion and rear block, "
          "hinged sheet-metal feed cover over the left-feed tray (belt-entry lip on the left, link chute on the right), folding "
          "leaf rear sight, fixed fibreglass butt with the hinged steel shoulder rest, pistol grip and big trigger guard, fluted "
          "forearm, quick-change barrel carrying the gas cylinder, bipod (original pattern, on the barrel), carry handle, front "
          "sight and slotted flash suppressor. Parkerized grey-black, barrel a shade greyer; edge, handle and latch wear, oil sheen, "
          f"fine scratches; receiver markings MACHINE GUN, 7.62 MM, M60 / U.S. / {MAKER} {CITY} / SER. NO. {SERIAL} (invented maker). "
          "1105 mm long, 560 mm barrel class. WEAPON FRAME: bore +Z, +Y up, +X = the gun's left; origin = Grip_R socket. Nodes "
          "(translation only, rotate in place): FeedCover (hinge at its front, about +X; +85 deg opens), BarrelAssembly (slides +Z out of "
          "the receiver) with children CarryHandle (about the bore axis +Z; +60 deg raises it from its folded-left rest), Bipod_L / "
          "Bipod_R (rest = folded forward under the barrel; deploy = +90 deg about the leg's SOCKET_Bipod_*_Axis local +X, i.e. "
          "(cos14, +-sin14, 0)), ChargingHandle (pull -Z, 120 mm), Trigger (about +X), RearSight (leaf, about +X; -90 folds it "
          "forward), ShoulderRest (about +X; +90 flips it up). LOD0 first person / LOD1 third person / LOD2 world / LOD3 far.")
_D_MNT = ("Pintle post (pedestal) mount for the M151's rear bed, Army OD over steel: 320 mm base plate with six bolt holes (four "
          "bolted), welded sleeve with four gussets, 63.5 mm post, yaw collar with greased thrust washer and traverse-lock T-handle; "
          "yoke with trunnion caps and elevation-lock lever; pitch cradle with front clevis pin and rear saddle latch; ammo-can tray "
          "on the left of the cradle with a link-guide lip rising to the gun's feed tray. Worn to primer and steel at the collar "
          "and handles. Origin = base-plate centre on the bed floor (gunner stands behind it, SOCKET_Gunner_Feet). Nodes: Yaw "
          "(about +Y at the post top, y 1.010 m) > Pitch (about +X at y 1.160 m; negative raises the muzzle, about -20..+45 deg "
          "elevation clear). SOCKET_Gun on Pitch takes MG_M60's SOCKET_Mount (identity), SOCKET_AmmoCan on Pitch takes "
          "AmmoCan_762's SOCKET_Tray (identity), SOCKET_Base = the origin.")
_D_CAN = ("Period steel 7.62 mm ammunition can (M19A1 class), OD with yellow stencil (100 CARTRIDGES 7.62 MM, 4 BALL M80 - 1 TRACER "
          f"M62, LINKED M13, {CAN_LOT}), chipped paint; 279 x 94 x 180 mm. Lid hinged at the +X end, shown open; latch lever on the "
          "lid's -X end; a short belt of linked 7.62 rounds (brass cases, gilding-metal bullets, tracer every fifth, steel M13 "
          "links) leaves the top layer and hangs over the -X end. Origin = bottom centre, long axis X. Nodes: Lid (about +Z at the "
          "hinge; rest is open 112 deg, +112 closes) > Latch (about +Z), Belt (hide when empty). SOCKET_BeltOut (+Z = belt travel), "
          "SOCKET_Tray (= Mount SOCKET_AmmoCan).")
_D_ASM = ("Mount_M151_Pedestal + MG_M60 + AmmoCan_762 assembled at the socket transforms, in the mount's frame (origin on the "
          "jeep bed). Yaw > Pitch > (Gun > the M60's nodes, AmmoCan > Lid > Latch, Belt); the belt runs from the can up the guide lip "
          "into the feed tray. Gun and AmmoCan nodes sit at SOCKET_Gun / SOCKET_AmmoCan. All node names are the source assets' names.")

REG = {
    "MG_M60": (mg_m60, "Weapons", 4, "hand / weapon (first- and third-person); Mount_M151_Pedestal SOCKET_Gun", _D_GUN),
    "Mount_M151_Pedestal": (mount_m151, "Weapons", 3, "M151 rear bed, centre line (origin on the bed floor)", _D_MNT),
    "AmmoCan_762": (ammo_can, "Weapons", 3, "Mount_M151_Pedestal SOCKET_AmmoCan / floor / pickup", _D_CAN),
    "Gun_M60_Pedestal_Assembled": (assembled, "Weapons", 4, "M151 rear bed, centre line (origin on the bed floor)", _D_ASM),
}


# =================================================================== textures (placeholder until the bake lands)
# =================================================================== texture bake (helpers as ext/rifle.py)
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
    """Rasterise parts (UVs in px) into the atlas: authoring-frame position, normal, part id, island id per texel."""
    FP = np.zeros((H, W, 3), np.float32); FN = np.zeros((H, W, 3), np.float32)
    PID = np.full((H, W), -1, np.int32); ISL = np.full((H, W), -1, np.int32); Q = np.full((H, W), -9.0, np.float32)
    parts, isl_ids, done = [], {}, set()
    for it in items:
        key = (it.part, id(it.m))
        if key in done: continue
        done.add(key)
        m = uv_mesh(it, px=True); pid = len(parts); parts.append(it)
        for sm in m.groups:
            iid = isl_ids.setdefault((it.part, sm.isl), len(isl_ids))
            UV, PP, NN = sm.UV, sm.P, sm.N
            for tri in sm.I:
                uv = UV[tri]
                x0 = max(int(math.floor(uv[:, 0].min() - 1)), 0); x1 = min(int(math.ceil(uv[:, 0].max() + 1)), W)
                y0 = max(int(math.floor(uv[:, 1].min() - 1)), 0); y1 = min(int(math.ceil(uv[:, 1].max() + 1)), H)
                if x1 <= x0 or y1 <= y0: continue
                v0 = uv[1] - uv[0]; v1 = uv[2] - uv[0]; den = v0[0] * v1[1] - v1[0] * v0[1]
                if abs(den) < 1e-9: continue
                X, Y = np.meshgrid(np.arange(x0, x1) + 0.5 - uv[0, 0], np.arange(y0, y1) + 0.5 - uv[0, 1])
                b1 = (X * v1[1] - v1[0] * Y) / den; b2 = (v0[0] * Y - X * v0[1]) / den; b0 = 1 - b1 - b2
                g0 = np.linalg.norm(v1 - v0) / abs(den); g1 = np.linalg.norm(v1) / abs(den); g2 = np.linalg.norm(v0) / abs(den)
                q = np.minimum(np.minimum(b0 / g0, b1 / g1), b2 / g2)
                sub = Q[y0:y1, x0:x1]; win = (q > -0.75) & (q > sub)
                if not win.any(): continue
                bb = np.clip(np.dstack([b0, b1, b2]), 0, 1); bb /= bb.sum(2, keepdims=True)
                p = bb @ PP[tri]; n = bb @ NN[tri]
                FP[y0:y1, x0:x1][win] = p[win]; FN[y0:y1, x0:x1][win] = n[win]
                PID[y0:y1, x0:x1][win] = pid; ISL[y0:y1, x0:x1][win] = iid; sub[win] = q[win]
    FN /= np.linalg.norm(FN, axis=2, keepdims=True) + 1e-9
    return FP, FN, PID, ISL, parts

def _curv(FP, FN, ISL):
    acc = np.zeros(ISL.shape, np.float32); cnt = np.zeros(ISL.shape, np.float32)
    for ax in (0, 1):
        for sh in (1, -1):
            In = np.roll(ISL, -sh, ax); ok = (ISL >= 0) & (In == ISL)
            dP = np.roll(FP, -sh, ax) - FP; dN = np.roll(FN, -sh, ax) - FN
            k = (dN * dP).sum(2) / np.maximum((dP * dP).sum(2), 1e-6)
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

def _dilate(img, valid, iters=10):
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

def _text_img(lines, size_px, track=0, font=FONT, stencil=False, lead=1.45, align="center"):
    """Text lines rendered white on black (0..1). stencil=True cuts a bridge through every closed counter (O, A, B,
    D, P, R, 0, 4, 6, 8, 9), the way a cut-stencil letter is held together."""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(font, size_px)
    def glyph(ch):
        bb = f.getbbox(ch); w = max(bb[2], 1) + 4; h = int(size_px * 1.3)
        im = Image.new("L", (w, h), 0); ImageDraw.Draw(im).text((2, 0), ch, fill=255, font=f)
        a = np.asarray(im, np.float32) / 255.0
        if stencil and ch.strip():
            b = Image.fromarray(((a > 0.5) * 255).astype(np.uint8)); ImageDraw.floodfill(b, (0, 0), 128)
            hole = np.asarray(b) == 0
            cols = np.nonzero(hole.any(0))[0]
            if len(cols):
                runs = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)
                gw = max(1, int(round(size_px * 0.075)))
                for r in runs:
                    cx = int(round(r.mean())); a[:, max(cx - gw // 2 - 1, 0):cx + gw // 2 + 1] = 0
        return a, bb[2]
    adv = lambda ch: (f.getbbox(ch)[2] if ch != " " else f.getbbox("n")[2]) + track
    ws = [sum(adv(ch) for ch in l) for l in lines]
    Wd = int(max(ws) + size_px); Hh = int(len(lines) * size_px * lead + size_px * 0.4)
    out = np.zeros((Hh, Wd), np.float32)
    for i, l in enumerate(lines):
        x = (Wd - ws[i]) / 2 if align == "center" else size_px / 2; y = int(size_px * 0.2 + i * size_px * lead)
        for ch in l:
            if ch != " ":
                g, _ = glyph(ch); xi = int(round(x)) - 2
                hh, ww = g.shape; y1 = min(y + hh, Hh); x1 = min(xi + ww, Wd)
                out[y:y1, max(xi, 0):x1] = np.maximum(out[y:y1, max(xi, 0):x1], g[:y1 - y, max(-xi, 0):x1 - xi])
            x += adv(ch)
    # trim to the ink plus a small margin (so the stamp size is the lettering's size)
    ys, xs = np.nonzero(out > 0.05); m = int(size_px * 0.15)
    return out[max(ys.min() - m, 0):ys.max() + m + 1, max(xs.min() - m, 0):xs.max() + m + 1]

def _sample(img, u, v):
    Hh, Ww = img.shape; x = u * Ww - 0.5; y = v * Hh - 0.5
    ok = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    x0 = np.clip(np.floor(x).astype(int), 0, Ww - 1); y0 = np.clip(np.floor(y).astype(int), 0, Hh - 1)
    x1 = np.clip(x0 + 1, 0, Ww - 1); y1 = np.clip(y0 + 1, 0, Hh - 1); fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
    r = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(ok, r, 0)

def _stamp(P, N, img, c, au, av, h, nax, nmin=0.5, wmax=None, dmax=4.0):
    """Project a text/stamp image: centre c, image right au, image down av, image height h (mm); width from the
    aspect, shrunk (with h) to fit wmax so nothing is clipped."""
    sv = h; su = h * img.shape[1] / img.shape[0]
    if wmax is not None and su > wmax: sv *= wmax / su; su = wmax
    d = P - np.asarray(c, float)
    u = d @ np.asarray(au, float) / su + 0.5; v = d @ np.asarray(av, float) / sv + 0.5
    near = np.abs(d @ np.asarray(nax, float)) < dmax           # only the face at c, not a parallel face behind it
    return _sample(img, u, v) * (N @ np.asarray(nax, float) > nmin) * near

def _scratches(H, W, valid, seed, count, lmin, lmax, curved=0.3):
    from textures import scratch_field
    n = 1024
    f = scratch_field(n, count, seed, lmin, lmax, 1, curved=curved)
    return np.tile(f, (H // n, W // n)) * valid

C = lambda *v: np.array(v, float) / 255.0
OD = C(72, 70, 52); OD_CHALK = C(116, 112, 98)       # = ext/ordnance.py (the gunship's OD and its sun-fade chalk)
PRIMER = C(118, 122, 70); BARE = C(112, 114, 112); YELLOW = C(196, 156, 34)
PARK = C(52, 57, 50); BARREL = C(40, 43, 52); STEEL = C(150, 150, 146); PLAST = C(33, 30, 27)

def _handling(part, P, N, n):
    """Extra wear (0..1) where hands, belts, links, the mount and the ground rub each gun part."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    w = np.zeros(n)
    if part in ("ch_knob",): w = np.full(n, 0.75)
    elif part == "ch_stem": w = np.full(n, 0.35)
    elif part == "cv_latch": w = 0.7 + 0.3 * (ny > 0.5)
    elif part in ("ch_bail",): w = 0.65 + 0.35 * sstep(0.2, 0.8, -ny)
    elif part in ("ch_ring", "ch_lug"): w = np.full(n, 0.25)
    elif part == "trigger": w = 0.45 + 0.35 * (nz > 0.3)
    elif part == "safety": w = np.full(n, 0.5)
    elif part == "bl_lever": w = np.full(n, 0.5)
    elif part in ("leg_foot", "leg_spade"): w = 0.7 + 0.25 * (np.abs(ny) > 0.5)
    elif part in ("ej_cover", "ej_rib", "ej_stud"): w = 0.15 + 0.4 * sstep(-14, -8, y)
    elif part == "butt_latch": w = np.full(n, 0.55)
    elif part in ("leg_collar", "rs_knob_e", "rs_knob_w"): w = np.full(n, 0.5)
    elif part == "leg_upper": w = np.full(n, 0.22)
    elif part == "leg_lower": w = np.full(n, 0.4)
    elif part in ("tray_lip", "tray_cheek", "tray", "tray_chute"): w = 0.35 + 0.35 * (ny > 0.6)
    elif part in ("cv_top", "cv_rib"): w = 0.12 + 0.25 * sstep(470, 455, z)
    elif part in ("cv_skirt_L", "cv_skirt_R", "cv_nose"): w = np.full(n, 0.15)
    elif part == "mount_lug": w = 0.45 * (ny < -0.5) + 0.2
    elif part == "guard": w = 0.3 + 0.3 * (ny < -0.5)
    elif part in ("buttplate", "rest", "rest_boss"): w = 0.35 + 0.5 * (nz < -0.6) * (sstep(-60, -85, y) + sstep(-5, 8, y))
    elif part in ("fsupp_ring", "fsupp_prong", "fsupp_collar"): w = 0.2 + 0.3 * (nz > 0.6)
    elif part in ("rsw_loop", "fsw_loop"): w = np.full(n, 0.55)
    elif part in ("rcv_L_up", "rcv_L_lo", "rcv_R_up", "rcv_R_lo", "rcv_top"): w = 0.06 + 0.1 * (ny > 0.6)
    elif part in ("fs_post", "fs_blade", "rs_ear", "rs_leaf", "rs_slide"): w = 0.2 * (ny > 0.5) + 0.1
    return np.asarray(w, float) * np.ones(n)

def _fields(Pm):
    return dict(low=fbm(Pm, 1 / 60.0, 3, 11), mid=fbm(Pm, 1 / 6.0, 3, 12), brk=fbm(Pm, 1 / 2.5, 4, 13) * 0.5 + 0.5,
                fine=fbm(Pm, 1 / 0.7, 2, 14), oil=fbm(Pm, 1 / 25.0, 3, 15) * 0.5 + 0.5)

def bake_gun(out):
    from textures import save, blur_wrap
    W, H = ATLAS["gun"]
    items = atlas_items("gun", 0)
    FP, FN, PID, ISL, parts = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP, FN, ISL)
    px_mm = layout("gun")["d"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    pid = PID[idx]; k = K[idx]
    part = np.array([it.part for it in parts])[pid]; cls = np.array([it.cls for it in parts])[pid]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    F = _fields(P); low, mid, brk, fine, oil = F["low"], F["mid"], F["brk"], F["fine"], F["oil"]
    rng = np.random.default_rng(7)
    cr = rng.standard_normal((H, W)).astype(np.float32); cr = 0.6 * cr + 0.8 * blur_wrap(cr, 0.9) / (blur_wrap(cr, 0.9).std() + 1e-6)
    crystal = cr[idx] / 1.2
    edge = sstep(0.14, 0.6, k); cav = sstep(-0.04, -0.3, k)
    hand = np.zeros(n)
    for nm in np.unique(part):
        s_ = part == nm; hand[s_] = _handling(nm, P[s_], N[s_], int(s_.sum()))
    # charging-handle slot and ejection-port edges on the right side: worn bright by the handle and the brass
    rs = np.isin(part, ["rcv_R_up", "rcv_R_lo"])
    def rect_d(z0, z1, y0, y1): return np.maximum(np.maximum(z0 - z, z - z1), np.maximum(y0 - y, y - y1))
    dslot = np.minimum(np.abs(rect_d(360, 500, -30, -22)), np.abs(rect_d(506, 552, -40, -8)))
    hand[rs] = np.maximum(hand[rs], (0.95 * sstep(2.6, 0.6, dslot))[rs])
    patch = sstep(0.35, 0.75, brk)
    # ---------------- parkerized steel: matte, dry, grey-black with a green-grey cast
    tone = np.ones(n)
    for nm in np.unique(part): tone[part == nm] = 0.93 + 0.14 * _hash(np.array([sum(map(ord, nm))]), np.array([3]), np.array([5]), 21)[0]
    wear = np.clip(edge * (0.12 + 0.7 * patch) + hand * (0.8 + 0.3 * patch) - 0.08, 0, 1.2)
    bright = sstep(0.6, 0.9, wear); burn = sstep(0.18, 0.6, wear)
    oily = sstep(0.58, 0.85, oil) * (1 - bright)
    bc = PARK * tone[:, None] * (1 + 0.07 * low[:, None] + 0.04 * mid[:, None] + 0.07 * crystal[:, None])
    bc = bc * (1 - 0.12 * burn[:, None]) * (1 - 0.12 * oily[:, None])
    bc = bc * (1 - bright[:, None]) + STEEL * (1 + 0.05 * mid[:, None]) * bright[:, None]
    bc *= (1 - 0.35 * cav)[:, None]
    rough = 0.84 + 0.04 * low + 0.06 * crystal - 0.32 * oily
    rough = rough * (1 - 0.25 * burn) * (1 - 0.45 * bright)
    metal = 0.12 + 0.2 * burn + 0.75 * bright
    occ = 1 - 0.35 * cav
    hgt = 0.006 * crystal + 0.004 * mid - 0.01 * bright
    # barrel group: a separate darker, bluer steel; heat colours ahead of the chamber; carbon at the gas port
    sel = cls == "barrel"
    if sel.any():
        zs_, ys_ = z[sel], y[sel]
        b = BARREL * (1 + 0.08 * low[sel, None] + 0.05 * mid[sel, None] + 0.03 * crystal[sel, None])
        nz_ = 0.5 + 0.5 * mid[sel]
        tz = zs_ - 618.0 + 14.0 * low[sel]
        heat = sstep(-6, 6, tz) * sstep(118, 80, tz) * (ys_ > -14)
        hcol = np.where((tz < 26)[:, None], C(64, 62, 92), np.where((tz < 58)[:, None], C(104, 72, 48), C(138, 114, 70)))
        a_ = 0.42 * heat * (0.7 + 0.3 * nz_)
        b = b * (1 - a_[:, None]) + hcol * a_[:, None]
        carb = sstep(0.2, 0.9, fbm(P[sel], 1 / 8.0, 3, 31) * 0.5 + 0.5) * (sstep(825, 845, zs_) * sstep(880, 860, zs_) * (ys_ < -8))
        b = b * (1 - 0.6 * carb[:, None]) + C(22, 21, 20) * 0.6 * carb[:, None]
        w_ = sstep(0.6, 0.95, edge[sel] * (0.3 + 0.8 * patch[sel]))
        b = b * (1 - w_[:, None]) + STEEL * w_[:, None]
        bc[sel] = b; rough[sel] = 0.46 + 0.06 * mid[sel] + 0.3 * carb - 0.15 * oily[sel] + 0.1 * a_
        metal[sel] = 0.6 + 0.35 * w_ - 0.4 * carb
    # flash suppressor: soot streaming out of the slots onto the prongs, heavier at the root ring
    sel = np.isin(part, ["fsupp_prong", "fsupp_ring", "fsupp_collar"])
    if sel.any():
        r_ = np.hypot(x[sel], y[sel]); ang = np.degrees(np.arctan2(y[sel], x[sel]))
        dsl = np.abs(((ang - 36.0) + 36.0) % 72.0 - 36.0)            # degrees from the nearest slot centre
        side = sstep(14.0, 24.0, 36.0 - dsl) * 0 + sstep(26.0, 17.0, dsl)
        soot = np.clip(sstep(14.2, 11.2, r_) * 0.95 + 0.75 * side * sstep(1008, 1030, z[sel]) * (0.6 + 0.4 * mid[sel])
                       + 0.4 * sstep(1080, 1100, z[sel]) * (0.5 + 0.5 * mid[sel]), 0, 0.95)
        bc[sel] = bc[sel] * (1 - soot[:, None]) + C(18, 17, 16) * soot[:, None]; rough[sel] = rough[sel] * (1 - soot) + 0.92 * soot
        metal[sel] *= (1 - 0.8 * soot)
    # fibreglass/plastic furniture: black, a little warmer and smoother than the steel, satin where hands and cheek rub
    sel = cls == "plastic"
    if sel.any():
        sat = np.zeros(n)
        sat[part == "grip"] = 0.55
        sat[(part == "butt") & (x > 0) & (ny > 0.2) & (z > 110) & (z < 230)] = 0.7          # cheek weld (right-handed: left side top)
        sat[(part == "butt") & (z < 40)] = np.maximum(sat[(part == "butt") & (z < 40)], 0.35)
        sat[(part == "fore") & (ny < 0.3)] = 0.45
        sat[part == "ch_grip"] = 0.6
        sat = sat * (0.6 + 0.4 * sstep(0.3, 0.7, brk))
        rub = np.clip(edge * (0.3 + 0.8 * patch), 0, 1)
        p_ = PLAST * (1 + 0.08 * low[:, None] + 0.05 * mid[:, None] + 0.04 * fine[:, None])
        p_ = p_ * (1 - 0.35 * rub[:, None]) + C(70, 66, 60) * 0.35 * rub[:, None]
        p_ = p_ * (1 + 0.12 * sat[:, None])
        bc[sel] = p_[sel]; rough[sel] = (0.5 + 0.05 * mid - 0.2 * sat - 0.1 * rub)[sel]; metal[sel] = 0.0; occ[sel] = (1 - 0.3 * cav)[sel]
        hgt[sel] = (0.004 * fine + 0.002 * crystal)[sel]
        # pistol-grip side panels: stippled, framed by a smooth border
        g = (part == "grip")
        dvec = P - GRIP_TOP; sgp = dvec @ GA; ugp = dvec @ GF
        inpan = g & (np.abs(nx) > 0.55) & (sgp > 14) & (sgp < 98) & (ugp > -grip_hb(50) + 6) & (ugp < grip_hf(50) - 5)
        st_ = sstep(0.35, 0.75, 0.5 + 0.5 * vnoise(P, 1 / 1.1, 41))
        hgt[inpan] += (0.12 * st_)[inpan]; rough[inpan] = np.clip(rough[inpan] + 0.22 - 0.1 * st_[inpan], 0, 1)
        bc[inpan] *= (0.8 + 0.14 * st_[inpan])[:, None]
        bord = g & (np.abs(nx) > 0.55) & ~inpan & (sgp > 11) & (sgp < 101)
        hgt[bord] += 0.01; rough[bord] -= 0.08; bc[bord] *= 1.06
        fo = sel & (part == "fore") & (np.abs(nx) > 0.5)
        hgt[fo] += 0.02 * np.cos(z[fo] * 2 * math.pi / 1.2)
        pl = sel & np.isin(part, ["butt", "grip"]) & (np.abs(x) < 0.5)
        hgt[pl] += 0.04; bc[pl] *= 1.08
    sel = cls == "dark"
    bc[sel] = C(14, 14, 13); rough[sel] = 0.7; metal[sel] = 0.3; occ[sel] = 0.45
    sel = cls == "bolt"   # bolt / rails: oily, bright-worn steel
    bc[sel] = (C(96, 96, 92) * (1 + 0.08 * mid[sel, None])) * (1 - 0.3 * cav[sel, None]); rough[sel] = 0.36 + 0.05 * mid[sel]; metal[sel] = 0.9
    sel = cls == "bright"
    bc[sel] = C(128, 128, 124) * (1 + 0.06 * mid[sel, None]); rough[sel] = 0.36 + 0.06 * mid[sel]; metal[sel] = 0.95
    sel = cls == "spring"
    bc[sel] = C(58, 60, 66) * (1 + 0.06 * mid[sel, None]); rough[sel] = 0.4; metal[sel] = 0.9
    hgt[sel] += 0.06 * np.cos(z[sel] * 2 * math.pi / 2.2)
    sel = np.isin(part, ["rs_knob_e", "rs_knob_w", "leg_collar"])
    bc[sel] = bc[sel] * (1 + 0.25 * sstep(0.0, 0.3, k[sel])[:, None])
    # ---------------- stampings: roll-stamped, recessed, slightly uneven depth
    def stamp(selp, img, c, au, av, h, nax, wmax=None, depth=0.10, uneven=0.0):
        st_ = _stamp(P, N, img, c, au, av, h, nax, 0.7, wmax) * selp
        dep = depth * (1 + uneven * fbm(P, 1 / 9.0, 2, 77))
        hgt[:] -= dep * st_; bc[:] *= (1 - 0.30 * st_)[:, None]; rough[:] -= 0.06 * st_; occ[:] -= 0.2 * st_
        return st_
    SZ = 96; lead = 1.32
    lines = ["M60  7.62 MM", MAKER_SHORT, CITY, "U.S.  SER. " + SERIAL]
    txt = _text_img(lines, SZ, track=3, lead=lead, align="left")
    cap = 3.5; em = cap / 0.72; h_img = txt.shape[0] / SZ * em; w_img = txt.shape[1] / SZ * em
    stamp(part == "rcv_L_up", txt, (RW, 4.5 - h_img / 2, 360.0 - w_img / 2), (0, 0, -1), (0, -1, 0), h_img, (1, 0, 0), depth=0.14, uneven=0.5)
    for pn, lines_, c, h, nax, wm in (
            ("th_box", ["S       F"], (17.0, -65.5, 433.0), 3.6, (1, 0, 0), 26.0),
            ("th_box", ["7269041"], (-17.0, -61.0, 392.0), 2.6, (-1, 0, 0), 30.0),
            ("rcv_trunnion", [SERIAL], (0.0, -52.6, 579.0), 3.0, (0, -1, 0), 24.0)):
        img = _text_img(lines_, 80, track=4)
        au = (0, 0, -1) if nax[0] > 0 else ((0, 0, 1) if nax[0] < 0 else (1, 0, 0))
        av = (0, -1, 0) if nax[1] == 0 else (0, 0, -1)
        stamp(part == pn, img, c, au, av, h, nax, wmax=wm, depth=0.1, uneven=0.4)
    s_ = part == "barrel"     # barrel: rolled round its top just ahead of the socket, read from the left
    if s_.any():
        img = _text_img(["7.62 MM", "B " + SERIAL[-3:] + "  5-61"], 80, track=4)
        ang = np.arctan2(x[s_], y[s_]); u = 14.3 * ang / 26.0 + 0.5; v = (z[s_] - 621.0) / 10.0
        m_ = _sample(img, u, v) * (np.abs(ang) < 1.4)
        hgt[s_] -= 0.08 * m_; bc[s_] *= (1 - 0.3 * m_)[:, None]; occ[s_] -= 0.2 * m_
    stamp(part == "cv_top", _text_img(["U.S.  M60"], 80, track=4), (0, 42.5, 515.0), (0, 0, -1), (-1, 0, 0), 4.0, (0, 1, 0), wmax=40.0, depth=0.06)
    # ---------------- image space: fine scratches on the steel and the plastic
    BCi = np.zeros((H, W, 3), np.float32); BCi[idx] = np.clip(bc, 0, 1)
    RO = np.zeros((H, W), np.float32); RO[idx] = rough; MT = np.zeros((H, W), np.float32); MT[idx] = metal
    OC = np.zeros((H, W), np.float32); OC[idx] = occ; HG = np.zeros((H, W), np.float32); HG[idx] = hgt
    pm = np.zeros((H, W), bool); pm[idx] = np.isin(cls, ["park", "barrel"])
    scr = _scratches(H, W, pm, 91, 520, 6, 40, 0.35)
    BCi = BCi * (1 - 0.35 * scr[..., None]) + C(122, 122, 116)[None, None, :] * 0.35 * scr[..., None]
    RO -= 0.15 * scr; MT += 0.25 * scr; HG -= 0.02 * scr
    pl = np.zeros((H, W), bool); pl[idx] = cls == "plastic"
    scr2 = _scratches(H, W, pl, 92, 260, 5, 30, 0.4)
    BCi = BCi * (1 - 0.25 * scr2[..., None]) + C(84, 80, 74)[None, None, :] * 0.25 * scr2[..., None]; RO += 0.08 * scr2; HG -= 0.02 * scr2
    BC = _dilate(BCi, valid); ORM = _dilate(np.dstack([np.clip(OC, 0, 1), np.clip(RO, 0.08, 1), np.clip(MT, 0, 1)]), valid)
    NM = _dilate(_nmap_from_height(HG, valid, ISL, 1.0 / px_mm), valid)
    return [save(out, "T_MG_Gun_BC.jpg", BC, q=88), save(out, "T_MG_Gun_N.jpg", NM, q=86), save(out, "T_MG_Gun_ORM.jpg", ORM, q=84)]

LID_PARTS = ("lid_shell", "lid_inner", "lid_gasket", "lid_panel", "lid_bracket", "lid_handle", "lid_knuckle", "latch", "latch_pin")
MOUNT_TOUCH = {"yl_lever": 0.7, "yl_ball": 0.9, "yl_boss": 0.4, "tp_lug": 0.45, "clamp": 0.3, "clamp_ear": 0.45,
               "cr_channel": 0.2, "cr_roll": 0.45, "cr_web": 0.15, "yoke_base": 0.2, "el_lever": 0.6, "el_knob": 0.8, "el_hub": 0.35, "cr_latch": 0.6,
               "cr_saddle": 0.3, "cr_ear": 0.35, "tray_roll": 0.45, "tray_end": 0.2, "tray_side": 0.2, "tray_floor": 0.3,
               "guide_lip": 0.55, "guide_cheek": 0.4, "yoke_boss": 0.3, "collar": 0.4, "yaw_sleeve": 0.45, "tr_nut": 0.3,
               "cr_hub": 0.25, "yoke_cheek_L": 0.15, "yoke_cheek_R": 0.2}

def bake_od(out):
    from textures import save
    W, H = ATLAS["od"]
    items = atlas_items("od", 0)
    FP, FN, PID, ISL, parts = _raster(items, W, H)
    valid = PID >= 0; K = _curv(FP, FN, ISL)
    px_mm = layout("od")["d"]
    idx = np.nonzero(valid); P = FP[idx].astype(np.float64); N = FN[idx].astype(np.float64); n = len(P)
    pid = PID[idx]; k = K[idx]
    part = np.array([it.part for it in parts])[pid]; cls = np.array([it.cls for it in parts])[pid]
    # lid parts were authored closed and baked open: shade them in the closed frame (sun from above, stencils upright)
    lid = np.isin(part, LID_PARTS)
    if lid.any():
        Mi = np.linalg.inv(M_LID)
        P[lid] = (np.c_[P[lid], np.ones(lid.sum())] @ Mi.T)[:, :3]; N[lid] = N[lid] @ Mi[:3, :3].T
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    F = _fields(P); low, mid, brk, fine = F["low"], F["mid"], F["brk"], F["fine"]
    lowc = fbm(P, 1 / 45.0, 3, 17) * 0.5 + 0.5; wz = fbm(P, 1 / 30.0, 3, 83) * 0.5 + 0.5
    edge = sstep(0.06, 0.45, k); cav = sstep(-0.03, -0.3, k)
    bc = np.tile(OD, (n, 1)); rough = np.full(n, 0.8); metal = np.zeros(n); occ = np.ones(n); hgt = 0.004 * fine
    paint = np.isin(cls, ["od", "can", "weld"])
    can = np.isin(cls, ["can"])
    # ---------------- OD paint: the gunship's fade law; the can a little fresher (newer issue)
    tone = np.ones(n)
    for pn in np.unique(part[paint]): tone[part == pn] = 0.94 + 0.12 * _hash(np.array([sum(map(ord, pn))]), np.array([1]), np.array([2]), 9)[0]
    fade = np.clip(0.14 + 0.40 * np.clip(ny, 0, 1) ** 1.2 + 0.10 * low + 0.03 * mid, 0, 1) * np.where(can, 0.7, 1.0)
    col = OD * tone[:, None] * (1 - fade[:, None]) + OD_CHALK * fade[:, None]
    col *= (1 + 0.05 * mid + 0.025 * fine)[:, None]
    touch = np.zeros(n)
    for pn, v in MOUNT_TOUCH.items(): touch[part == pn] = v
    touch[np.isin(part, ["latch", "can_catch", "lid_handle", "lid_bracket", "can_hook", "lid_knuckle"])] = 0.45
    touch[(part == "can_body") & (y < 12)] = 0.35; touch[(part == "lid_shell") & (y > 176)] = 0.2
    touch[(part == "plate")] = 0.25 * sstep(0.4, 0.9, lowc[(part == "plate")])                    # boots on the plate
    # yaw collar and the sleeve skirt: handled and turned all day -> worn through to primer and steel
    near = np.isin(part, ["collar", "yaw_sleeve"]) & (np.abs(y - YAW_Y) < 30)
    touch[near] += 0.5 * sstep(30, 4, np.abs(y[near] - YAW_Y))
    chipv = edge * (0.35 + 0.9 * lowc) + 0.30 * brk + 0.05 * mid + 1.15 * touch * (0.35 + 0.65 * wz)
    chip = sstep(0.98, 1.04, chipv); prim = sstep(0.80, 0.86, chipv) * (1 - chip)
    crim = sstep(0.72, 0.79, chipv) * (1 - chip - prim)
    streak = fbm(P, 1 / 9.0, 3, 5, aniso=(1, 0.06, 1))
    grime = np.clip(0.5 * cav + 0.12 * sstep(0.1, -0.9, ny) + 0.16 * sstep(0.25, 0.85, streak) * (np.abs(ny) < 0.6) * (~can), 0, 1)
    col = col * (1 - 0.22 * crim[:, None]) + C(44, 42, 30) * 0.22 * crim[:, None]
    col = col * (1 - prim[:, None] * 0.85) + PRIMER * prim[:, None] * 0.85
    bare = BARE * (0.85 + 0.15 * mid[:, None])
    col = col * (1 - chip[:, None]) + bare * chip[:, None]
    col = col * (1 - 0.45 * grime[:, None]) + C(40, 36, 28) * 0.45 * grime[:, None]
    bc[paint] = col[paint]; rough[paint] = (0.80 + 0.06 * mid - 0.25 * chip - np.where(can, 0.12, 0.0))[paint]
    metal[paint] = (0.85 * chip)[paint]; hgt[paint] += (0.006 * mid - 0.035 * chip - 0.012 * prim)[paint]; occ[paint] = (1 - 0.35 * cav)[paint]
    cast = np.isin(part, ["yoke_base", "yoke_cheek_L", "yoke_cheek_R", "yoke_boss", "yaw_sleeve", "weld_yoke", "yl_boss", "tp_lug"])
    peb = vnoise(P, 1 / 1.6, 91) * 0.6 + 0.4 * fbm(P, 1 / 4.0, 2, 93)
    hgt[cast] += (0.05 * peb)[cast]; bc[cast] *= (1 + 0.04 * peb[cast])[:, None]; rough[cast] += 0.04
    # rust bloom in the bare chips on the mount (outdoors), not on the can
    rb = chip * sstep(0.55, 0.85, fbm(P, 1 / 5.0, 3, 47) * 0.5 + 0.5) * (~can) * paint
    bc[:] = bc * (1 - 0.6 * rb[:, None]) + C(98, 56, 30) * 0.6 * rb[:, None]; rough[:] += 0.3 * rb; metal[:] *= (1 - 0.7 * rb)
    # weld beads: painted over, rippled along the run, rougher
    sel = cls == "weld"
    if sel.any():
        t_ = np.zeros(n)
        for pn, spec in WELD.items():
            s_ = part == pn
            if not s_.any(): continue
            if spec[0] == "ring":
                c = spec[1]; t_[s_] = np.arctan2(z[s_] - c[2], x[s_] - c[0]) * 46.0
            else:
                p0, p1 = spec[1], spec[2]; dv = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-9); t_[s_] = (P[s_] - p0) @ dv
        rip = 0.5 + 0.5 * np.cos(t_ * 2 * math.pi / 2.4 + 0.6 * mid)
        hgt[sel] += (0.10 * rip ** 2 + 0.03 * fine)[sel]; rough[sel] += 0.06; bc[sel] *= (0.9 + 0.08 * rip[sel])[:, None]
    # grease: thrust washer, the bead squeezed out round it, smeared on the collar top and sleeve skirt, a drip or two
    sel = cls == "grease"
    g_ = C(34, 30, 22) * (1 + 0.15 * mid[:, None] + 0.1 * fine[:, None])
    bc[sel] = g_[sel]; rough[sel] = (0.22 + 0.1 * sstep(0.3, 0.8, brk))[sel]; metal[sel] = 0.0; hgt[sel] += (0.05 * fine + 0.03 * mid)[sel]
    ang = np.arctan2(z, x)
    drip = sstep(0.82, 0.95, 0.5 + 0.5 * np.sin(ang * 5.0 + 1.3) * (0.6 + 0.4 * mid)) * sstep(YAW_Y - 4 - 22 * (0.5 + 0.5 * low), YAW_Y - 1, y)
    smear = np.isin(part, ["collar", "yaw_sleeve"]) * np.clip(sstep(9, 2, np.abs(y - YAW_Y)) * (0.6 + 0.4 * sstep(0.2, 0.7, brk)) + drip * (part == "collar"), 0, 1)
    smear *= (np.hypot(x, z) < 44.5)
    bc[:] = bc * (1 - 0.85 * smear[:, None]) + g_ * 0.85 * smear[:, None]; rough[:] = rough * (1 - smear) + 0.25 * smear
    metal[:] *= (1 - smear); hgt[:] += 0.03 * smear
    # grease and dirt finger-prints on the elevation lever and traverse T-bar
    gm = np.isin(part, ["el_lever", "el_knob", "yl_lever", "yl_ball"]) * sstep(0.55, 0.8, fbm(P, 1 / 7.0, 3, 53) * 0.5 + 0.5) * 0.5
    bc[:] = bc * (1 - gm[:, None]) + C(46, 42, 32) * gm[:, None]; rough[:] -= 0.2 * gm
    # dirt washed down the post and onto the base plate
    sel = np.isin(part, ["plate", "plate_edge", "gusset", "sleeve", "weld_sleeve", "weld_gus_plate", "weld_gus_sleeve", "bolt_head", "washer"])
    dirt = np.clip(0.25 + 0.5 * sstep(0.0, 0.7, fbm(P, 1 / 40.0, 3, 61) * 0.5 + 0.5) * sstep(120, 10, y), 0, 0.75) * sel
    bc[:] = bc * (1 - 0.55 * dirt[:, None]) + C(96, 84, 64) * 0.55 * dirt[:, None]; rough[:] += 0.12 * dirt; metal[:] *= (1 - dirt)
    # ---------------- plain steel hardware: dark phosphate, the bolts painted over in place with the mount
    sel = cls == "steel"
    if sel.any():
        hw = C(62, 62, 58) * (1 + 0.08 * low[:, None] + 0.06 * mid[:, None]) * (1 - 0.3 * cav[:, None])
        w_ = sstep(0.4, 0.8, edge * (0.4 + 0.8 * brk)); hw = hw * (1 - w_[:, None]) + STEEL * w_[:, None]
        bc[sel] = hw[sel]; rough[sel] = (0.5 + 0.1 * mid - 0.2 * w_)[sel]; metal[sel] = 0.85
        hp = np.isin(part, ["tp_handle", "tp_pin", "cr_ring", "cr_pin"]) * sstep(0.3, 0.7, 0.5 + 0.5 * mid + 0.4 * edge)
        bc[sel] = bc[sel] * (1 - hp[sel, None]) + STEEL * hp[sel, None]; rough[sel] -= 0.15 * hp[sel]
        ov = np.isin(part, ["bolt_head", "washer", "tr_nut"]) & (sstep(0.9, 1.04, edge * (0.35 + 0.9 * lowc) + 0.3 * brk) < 0.5)
        bc[ov] = col[ov]; rough[ov] = 0.8; metal[ov] = 0.1
    sel = cls == "rubber"
    bc[sel] = C(26, 26, 25) * (1 + 0.08 * mid[sel, None]); rough[sel] = 0.88; metal[sel] = 0
    sel = cls == "gasket"
    bc[sel] = C(30, 29, 27) * (1 + 0.08 * mid[sel, None]); rough[sel] = 0.85; metal[sel] = 0
    hgt[sel] += 0.02 * fine[sel]
    # ---------------- cartridges, links, the bed of rounds in the can
    sel = cls == "brass"
    if sel.any():
        r_ = np.hypot(x, y)
        tar = sstep(0.1, 0.9, fbm(P, 1 / 6.0, 3, 21) * 0.5 + 0.5) * 0.3
        b = C(196, 150, 82) * (1 - 0.35 * tar[:, None]) * (1 + 0.04 * mid[:, None])
        head = (z < 0.3) & (nz < -0.8)
        b[head & (r_ < 2.6)] = C(170, 140, 96)                   # primer
        b[head & (r_ > 2.6) & (r_ < 2.95)] *= 0.4
        grv = (z > 1.3) & (z < 3.2); b[grv] *= 0.55              # extractor groove
        neck = sstep(40, 44, z); b = b * (1 - 0.15 * neck[:, None])
        bc[sel] = b[sel]; rough[sel] = (0.3 + 0.2 * tar)[sel]; metal[sel] = 1.0; hgt[sel] -= (0.15 * grv)[sel]
    sel = cls == "copper"
    if sel.any():
        b = C(184, 112, 74) * (1 + 0.05 * mid[:, None])
        trc = np.isin(part, ["rd_tracer", "rd_tracer_h"]) & (z > 64.5)
        b[trc] = C(214, 92, 26) * (1 + 0.05 * mid[trc, None])
        bc[sel] = b[sel]; rough[sel] = np.where(trc, 0.6, 0.3)[sel]; metal[sel] = np.where(trc, 0.0, 1.0)[sel]
    sel = cls == "link"
    if sel.any():
        w_ = sstep(0.4, 0.8, edge * (0.5 + 0.8 * brk))
        lk = C(48, 48, 46) * (1 + 0.08 * mid[:, None]) * (1 - w_[:, None]) + C(120, 120, 114) * w_[:, None]
        bc[sel] = lk[sel]; rough[sel] = (0.45 - 0.15 * w_)[sel]; metal[sel] = 0.85
    sel = cls == "bed"
    if sel.any():   # the next layer down: rows of rounds (cases toward -Z, bullets +Z) with links, in shadow
        xx = ((x - 4.0) % PITCH_BELT) - PITCH_BELT / 2; cyl = np.clip(1 - (xx / 6.0) ** 2, 0, 1)
        zz = z - RD_Z0
        isb = (zz > 51) & (zz < 71); rr = np.where(isb, np.interp(zz, [51, 56, 66, 71], [3.9, 3.9, 2.2, 0.0]), 6.0)
        on = np.abs(xx) < rr
        cc = np.where((zz < 51)[:, None], C(150, 112, 60), C(150, 90, 60)) * (0.4 + 0.6 * np.sqrt(cyl))[:, None]
        lnk = ((zz > 6) & (zz < 14.5)) | ((zz > 27) & (zz < 34))
        cc = np.where(lnk[:, None], C(38, 38, 36), cc)
        cc = np.where(on[:, None], cc, C(16, 15, 13))
        bc[sel] = (cc * 0.55)[sel]; rough[sel] = 0.5; metal[sel] = np.where(on & ~lnk, 0.8, 0.3)[sel]; occ[sel] = 0.45
        hgt[sel] += (2.0 * np.sqrt(cyl) * on)[sel]
    # ---------------- stencils (yellow, cut-stencil letters) on the can; small marks on the mount
    def paint(selp, m, col=YELLOW, worn=True):
        m = m * selp
        if worn: m = m * (0.8 + 0.2 * sstep(0.2, 0.7, brk)) * (1 - sstep(0.75, 0.95, edge * 0.85 + 0.42 * brk)) * (1 - chip)
        bc[:] = bc * (1 - m[:, None]) + col * (1 + 0.04 * mid[:, None]) * m[:, None]; hgt[:] += 0.004 * m; rough[:] -= 0.04 * m
    st_lines = ["100 CARTRIDGES", "7.62 MM", "4 BALL M80 - 1 TRACER M62", "LINKED M13", CAN_LOT]
    img = _text_img(st_lines, 96, track=6, font=FONT_ST, stencil=True)
    body = part == "can_body"
    for sz, au in ((1, (1, 0, 0)), (-1, (-1, 0, 0))):
        paint(body, _stamp(P, N, img, (0.0, 72.0, sz * CAN_W / 2), au, (0, -1, 0), 86.0, (0, 0, sz), 0.8, wmax=236.0))
    img2 = _text_img(["7.62 MM"], 96, track=6, font=FONT_ST, stencil=True)
    for sx, au in ((1, (0, 0, -1)), (-1, (0, 0, 1))):
        paint(body, _stamp(P, N, img2, (sx * CAN_L / 2, 72.0, 0.0), au, (0, -1, 0), 15.0, (sx, 0, 0), 0.8, wmax=76.0))
    img3 = _text_img(["CTG 7.62 MM  M80/M62 4/1"], 96, track=6, font=FONT_ST, stencil=True)
    paint(part == "lid_panel", _stamp(P, N, img3, (0.0, 182.0, 18.5), (1, 0, 0), (0, 0, 1), 17.0, (0, 1, 0), 0.8, wmax=150.0))
    img4 = _text_img(["USA  " + "M-4 PED. MT.", "LUBE COLLAR WEEKLY"], 96, track=4)
    paint(part == "plate", _stamp(P, N, img4, (0.0, PLATE_T, 118.0), (1, 0, 0), (0, 0, 1), 18.0, (0, 1, 0), 0.8, wmax=120.0), col=C(168, 160, 132))
    # ---------------- image space scratches on paint
    BCi = np.zeros((H, W, 3), np.float32); BCi[idx] = np.clip(bc, 0, 1)
    RO = np.zeros((H, W), np.float32); RO[idx] = rough; MT = np.zeros((H, W), np.float32); MT[idx] = metal
    OC = np.zeros((H, W), np.float32); OC[idx] = occ; HG = np.zeros((H, W), np.float32); HG[idx] = hgt
    pm = np.zeros((H, W), bool); pm[idx] = paint
    scr = _scratches(H, W, pm, 77, 300, 4, 30, 0.3)
    BCi = BCi * (1 - 0.22 * scr[..., None]) + C(108, 106, 96)[None, None, :] * 0.22 * scr[..., None]
    RO -= 0.08 * scr; MT += 0.12 * scr; HG -= 0.015 * scr
    BC = _dilate(BCi, valid); ORM = _dilate(np.dstack([np.clip(OC, 0, 1), np.clip(RO, 0.08, 1), np.clip(MT, 0, 1)]), valid)
    NM = _dilate(_nmap_from_height(HG, valid, ISL, 1.0 / px_mm), valid)
    return [save(out, "T_MG_OD_BC.jpg", BC, q=88), save(out, "T_MG_OD_N.jpg", NM, q=86), save(out, "T_MG_OD_ORM.jpg", ORM, q=84)]

def make_textures(out):
    return bake_gun(out) + bake_od(out)

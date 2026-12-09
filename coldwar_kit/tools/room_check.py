"""Checks for the assembled living room (reads room/scene.json + the kit's asset files; run room.py first).

usage: python3 room_check.py [--renders DIR] [--no-renders] [--three DIR] [--playwright PATH] [--port 8770]

  1 collision  collider hulls of different instances must not interpenetrate by more than 3 mm, except resting
               contacts (an instance and its declared support), the architecture shell among itself, and soft
               coverings (rug pile).  Depth = exact SAT minimum translation distance of the two convex hulls.
  2 support    every supported instance's nearest point lies within 0.5 mm of its support surface, measured along
               the support direction (down; back into the wall for wall-mounted items; up for ceiling hung).
  3 nav        2-D occupancy grid (2 cm) from the scene's nav polygon: an r = 0.35 m agent walks from inside the
               south door to the north cased opening; every sit point's approach spot (0.5 m in front of the seat)
               is reachable by an r = 0.20 m agent (side-stepping into a seat) connected to that walkable region.
  4 lights     count, lumens = 4 pi cd, shadow casters exactly the fire, the pendant and the reading lamp,
               default states match the toggles, every light inside the room / its lamp.
  5 visual     eye-height (1.68 m) renders of viewer/room.html through headless Chromium (playwright), written to
               --renders DIR: from the south door, from the cased opening, from the sofa to the fireplace, from
               chair A, top-down plan, close-ups (TV niche, coffee table, console, hearth), the four room corners.
Exit code 0 when all checks pass.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from room_glb import load, load_catalog, asset_file, ROOT, trs, node_matrix, surface_below

SC = json.load(open(os.path.join(ROOT, "room", "scene.json")))
CAT = load_catalog()          # catalog.json + any asset folder it does not list yet
INST = {i["instance"]: i for i in SC["instances"]}
LIVE = [i for i in SC["instances"] if i.get("default_visible", True)]
ARCH = ("arch", "trim", "architecture")
SOFT_COVER = {"Rug"}                    # walkable soft covering: furniture feet sink into the pile
TOL_COLLIDE, TOL_SUPPORT = 0.003, 0.0005
RESULTS = []

def M_of(i): return trs(i["position"], i["rotation_quat"], i["scale"])

def report(name, ok, lines):
    RESULTS.append((name, ok))
    print(f"\n[{'PASS' if ok else 'FAIL'}] {name}")
    for l in lines: print("   " + l)


# =========================================================================== geometry access
def render_tris(i):
    """World-space LOD0 triangles of an instance, solid materials only, node_states applied."""
    if i["asset"].startswith("Room_"):
        g = load(os.path.join(ROOT, "room", i["asset"] + "_LOD0.glb"))
    else:
        g = load(asset_file(i["asset"]))
    skip = {m["name"] for m in g.g.get("materials", []) if m.get("alphaMode") == "BLEND" or "KHR_materials_unlit" in m.get("extensions", {})}
    ns = i.get("node_states", {}); par = g.parent_of(); W = g.world(); M = M_of(i)
    # recompute world matrices with node_states (one level deep is enough for the kit)
    def wm(k):
        n = g.nodes[k]; st = ns.get(n.get("name"), {})
        if any(x in st for x in ("rotation", "scale", "translation")):
            nd = dict(n); nd.pop("matrix", None); nd.update({x: st[x] for x in ("rotation", "scale", "translation") if x in st})
            L = node_matrix(nd)
        else: L = node_matrix(n)
        return (wm(par[k]) if k in par else np.eye(4)) @ L
    hidden = {nm for nm, st in ns.items() if st.get("visible") is False}
    def is_hidden(k):
        while True:
            if g.nodes[k].get("name") in hidden: return True
            if k not in par: return False
            k = par[k]
    Ps, Is, o = [], [], 0
    for k, n in enumerate(g.nodes):
        if "mesh" not in n or is_hidden(k): continue
        for mn, P, I in g.mesh_tris(n["mesh"], M @ wm(k)):
            if mn in skip: continue
            Ps.append(P); Is.append(I + o); o += len(P)
    if not Ps: return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(Ps), np.vstack(Is)

def hulls(i):
    rec = CAT.get(i["asset"], {})
    if not rec.get("collider"): return []
    g = load(asset_file(i["asset"], "collider")); W = g.world(); M = M_of(i); out = []
    for k, n in enumerate(g.nodes):
        if "mesh" not in n: continue
        for mn, P, I in g.mesh_tris(n["mesh"], M @ W[k]): out.append((n.get("name"), P, I))
    return out


# =========================================================================== 1 collision
def hull_axes(P, I):
    A, B, C = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
    n = np.cross(B - A, C - A); l = np.linalg.norm(n, axis=1); n = n[l > 1e-12] / l[l > 1e-12, None]
    e = np.vstack([B - A, C - B, A - C]); le = np.linalg.norm(e, axis=1); e = e[le > 1e-9] / le[le > 1e-9, None]
    return uniq_dirs(n), uniq_dirs(e)

def uniq_dirs(D):
    if len(D) == 0: return D
    D = D * np.where(D[:, [0]] < -1e-9, -1, 1)
    _, ix = np.unique(np.round(D, 4), axis=0, return_index=True); return D[np.sort(ix)]

def sat_depth(h1, h2):
    (P1, n1, e1), (P2, n2, e2) = h1, h2
    ax = [n1, n2]
    if len(e1) and len(e2):
        c = np.cross(e1[:, None, :], e2[None, :, :]).reshape(-1, 3); l = np.linalg.norm(c, axis=1)
        ax.append(uniq_dirs(c[l > 1e-6] / l[l > 1e-6, None]))
    A = np.vstack([a for a in ax if len(a)])
    p1, p2 = P1 @ A.T, P2 @ A.T
    ov = np.minimum(p1.max(0) - p2.min(0), p2.max(0) - p1.min(0))
    return float(max(0.0, ov.min()))

def support_set(i):
    s = i.get("support")
    if s is None: return set()
    return set([s] if isinstance(s, str) else s)

def check_collision():
    H = []
    for i in LIVE:
        for hn, P, I in hulls(i):
            n, e = hull_axes(P, I); H.append((i["instance"], hn, P, n, e, P.min(0), P.max(0)))
    bad, rest, n_pairs = [], [], 0
    for a in range(len(H)):
        for b in range(a + 1, len(H)):
            ia, ib = H[a][0], H[b][0]
            if ia == ib: continue
            if np.any(H[a][5] > H[b][6] + TOL_COLLIDE) or np.any(H[b][5] > H[a][6] + TOL_COLLIDE): continue
            A, B = INST[ia], INST[ib]
            if A["kind"] in ARCH and B["kind"] in ARCH and not ({ia, ib} & {"Hearth", "FireplaceBreast"} and A["kind"] != B["kind"]): continue
            n_pairs += 1
            d = sat_depth(H[a][2:5], H[b][2:5])
            if d <= TOL_COLLIDE: continue
            why = None
            if ib in support_set(A) or ia in support_set(B): why = "resting on its support"
            elif ia in SOFT_COVER or ib in SOFT_COVER: why = "soft covering (rug pile)"
            elif support_set(A) & support_set(B) and (A["kind"] == "soft" or B["kind"] == "soft"): why = "soft goods sharing a support"
            (rest if why else bad).append((d, ia, H[a][1], ib, H[b][1], why))
    lines = [f"{len(H)} hulls, {n_pairs} candidate pairs tested (shell-vs-shell pairs skipped: built to interlock)"]
    for d, ia, ha, ib, hb, _ in sorted(bad, reverse=True): lines.append(f"INTERPENETRATION {d * 1000:6.1f} mm  {ia}:{ha}  x  {ib}:{hb}")
    if rest:
        lines.append(f"{len(rest)} exempt contacts deeper than 3 mm (resting / soft); deepest:")
        for d, ia, ha, ib, hb, why in sorted(rest, reverse=True)[:8]: lines.append(f"   {d * 1000:6.1f} mm  {ia} x {ib}  ({why})")
    report("1 collision (hull interpenetration <= 3 mm unless resting)", not bad, lines)


# =========================================================================== 2 support
def frame_to(d):
    d = np.asarray(d, float); d /= np.linalg.norm(d); a = np.array([0, -1.0, 0])
    v = np.cross(d, a); c = float(np.dot(d, a)); s = np.linalg.norm(v)
    if s < 1e-12: return np.eye(3) if c > 0 else np.diag([1, -1, -1])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)

PLANE = {"floor": 0.0, "ceiling": SC["header"]["room"]["ceiling"]}
def support_mesh(names):
    Ps, Is, o = [], [], 0
    for nm in names:
        if nm in PLANE:
            y = PLANE[nm]; P = np.array([[-20, y, -20], [20, y, -20], [20, y, 20], [-20, y, 20]], float)
            I = np.array([[0, 2, 1], [0, 3, 2]]) if nm == "floor" else np.array([[0, 1, 2], [0, 2, 3]])   # floor faces up, ceiling down
        elif nm == "wall":
            P, I = support_mesh([k for k, v in INST.items() if v["asset"].startswith("Wall_")])
        else:
            P, I = render_tris(INST[nm])
        Ps.append(P); Is.append(I + o); o += len(P)
    return np.vstack(Ps), np.vstack(Is)

def contact_gap(i, names, direction, front_only=False):
    """Signed distance the instance would travel along `direction` to touch the support (neg = inside it).
    Only support faces turned toward the item count.  front_only (wall-mounted): ignore parts the kit puts
    behind the plate's back plane (duct boot, switch lever pivot in the box)."""
    R = frame_to(direction)
    P, I = render_tris(i)
    if front_only:
        M = M_of(i); loc = (P - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
        P = P[loc[:, 2] >= -1e-4]
    pts = P @ R.T
    sP, sI = support_mesh(names); sP = sP @ R.T
    lo, hi = pts[:, [0, 2]].min(0) - .01, pts[:, [0, 2]].max(0) + .01
    tri = sP[sI]; keep = (tri[:, :, 0].max(1) >= lo[0]) & (tri[:, :, 0].min(1) <= hi[0]) & (tri[:, :, 2].max(1) >= lo[1]) & (tri[:, :, 2].min(1) <= hi[1])
    sI = sI[keep]
    A, B, C = sP[sI[:, 0]], sP[sI[:, 1]], sP[sI[:, 2]]; sI = sI[np.cross(B - A, C - A)[:, 1] > 0]
    if len(pts) > 6000: pts = pts[np.argsort(pts[:, 1])[:6000]]
    sy = surface_below(pts + (0, 0.03, 0), sP, sI)
    ok = np.isfinite(sy)
    if not ok.any(): return None
    return float((pts[ok, 1] - sy[ok]).min())

def check_support():
    lines, bad = [], 0
    for i in LIVE:
        sup = support_set(i)
        if not sup or i["kind"] in ("fx",) or i["instance"].startswith(("Floor_", "Ceiling_")): continue
        if i["kind"] in ("arch", "trim") and not i["asset"].startswith(("Wall_", "Baseboard")): continue
        R = np.array(M_of(i))[:3, :3]
        fo = False
        if "ceiling" in sup: d, lab = (0, 1.0, 0), "up"
        elif "wall" in sup or any(INST.get(s, {}).get("asset", "").startswith("Wall_") for s in sup):
            d = R @ np.array([0, 0, -1.0]); d /= np.linalg.norm(d); lab = "back"; fo = True
        else: d, lab = (0, -1.0, 0), "down"
        g = contact_gap(i, sorted(sup), d, front_only=fo)
        if g is None: lines.append(f"NO SUPPORT FOUND  {i['instance']} on {sorted(sup)}"); bad += 1; continue
        ok = abs(g) <= TOL_SUPPORT + 1e-6
        if not ok:
            bad += 1; lines.append(f"GAP {g * 1000:+7.2f} mm  {i['instance']} ({lab}) on {sorted(sup)}")
        RESULTS_SUPPORT.append((i["instance"], lab, sorted(sup), g))
    n = len(RESULTS_SUPPORT)
    worst = sorted(RESULTS_SUPPORT, key=lambda r: -abs(r[3]))[:5]
    lines.insert(0, f"{n} supported instances measured; worst |gap|: " + ", ".join(f"{a} {g * 1000:+.2f} mm" for a, _, _, g in worst))
    report("2 support (nearest point within 0.5 mm of the support)", bad == 0, lines)
RESULTS_SUPPORT = []


# =========================================================================== 3 nav
def seg_dist(px, py, a, b):
    ax, ay = a; bx, by = b; dx, dy = bx - ax, by - ay; L = dx * dx + dy * dy or 1e-12
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / L, 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))

def point_in_poly(px, py, poly):
    ins = np.zeros(px.shape, bool); n = len(poly)
    for k in range(n):
        (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % n]
        c = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / ((y2 - y1) or 1e-12) + x1)
        ins ^= c
    return ins

def clearance(nav, h=0.02):
    xs = np.arange(-0.3, 5.8 + 1e-9, h); ys = np.arange(-0.5, 6.9 + 1e-9, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    out = nav["outline"]; inside = point_in_poly(X, Y, out)
    D = np.full(X.shape, np.inf)
    for k in range(len(out)): D = np.minimum(D, seg_dist(X, Y, out[k], out[(k + 1) % len(out)]))
    D[~inside] = -1
    for hole in nav["holes"]:
        p = hole["polygon"]
        if len(p) < 3: continue
        bx0, by0 = np.min(p, 0) - 0.5; bx1, by1 = np.max(p, 0) + 0.5
        sel = (X >= bx0) & (X <= bx1) & (Y >= by0) & (Y <= by1)
        if not sel.any(): continue
        x, y = X[sel], Y[sel]; d = np.full(x.shape, np.inf)
        for k in range(len(p)): d = np.minimum(d, seg_dist(x, y, p[k], p[(k + 1) % len(p)]))
        d[point_in_poly(x, y, p)] = -1
        D[sel] = np.minimum(D[sel], d)
    return xs, ys, D

def flood(free, seeds):
    from collections import deque
    R = np.zeros(free.shape, bool); q = deque()
    for s in seeds:
        if free[s]: R[s] = True; q.append(s)
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b = i + di, j + dj
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b] and not R[a, b]: R[a, b] = True; q.append((a, b))
    return R

def check_nav():
    nav = SC["nav"]; xs, ys, D = clearance(nav)
    ix = lambda x, y: (int(round((x - xs[0]) / (xs[1] - xs[0]))), int(round((y - ys[0]) / (ys[1] - ys[0]))))
    r = nav["agent_radius"]; free35 = D >= r; free20 = D >= 0.20
    start, goal = (4.85, 0.40), (4.85, 4.70)
    R35 = flood(free35, [ix(*start)])
    lines = [f"grid {len(xs)}x{len(ys)} @ 2 cm, {len(nav['holes'])} obstacle hulls; door modelled closed (start just inside it)"]
    ok = bool(R35[ix(*start)]) and bool(R35[ix(*goal)])
    lines.append(f"r={r:.2f} south door {start} -> cased opening {goal}: {'connected' if ok else 'NOT CONNECTED'}"
                 f" (start clearance {D[ix(*start)]:.2f} m, goal clearance {D[ix(*goal)]:.2f} m)")
    # narrowest point on the corridor: max-min clearance path via binary search on the radius
    lo, hi = r, 1.2
    for _ in range(14):
        mid = (lo + hi) / 2; Rm = flood(D >= mid, [ix(*start)])
        if Rm[ix(*goal)]: lo = mid
        else: hi = mid
    lines.append(f"widest agent that still makes the door -> opening trip: r = {lo:.2f} m (clear width {2 * lo:.2f} m)")
    R20 = flood(free20, list(zip(*np.nonzero(R35))))
    lines.append("sit points: an r=0.20 agent (side-stepping) connected to the r=0.35 region must stand within 0.75 m of the seat, in front of it")
    I20, J20 = np.nonzero(R20); I35, J35 = np.nonzero(R35)
    for sp in SC["sit_points"]:
        f = np.array([sp["facing"][0], -sp["facing"][2]], float); f /= np.linalg.norm(f) or 1
        seat = np.array(sp["layout"], float)
        vx, vy = xs[I20] - seat[0], ys[J20] - seat[1]; dist = np.hypot(vx, vy); front = vx * f[0] + vy * f[1] > 0.05
        cand = np.nonzero(front)[0]
        k = cand[np.argmin(dist[cand])] if len(cand) else None
        d20 = float(dist[k]) if k is not None else 9.0
        d35 = float(np.min(np.hypot(xs[I35] - seat[0], ys[J35] - seat[1]))) if len(I35) else 9.0
        good = d20 <= 0.75
        ok &= good
        spot = f"({xs[I20[k]]:.2f}, {ys[J20[k]]:.2f})" if k is not None else "none"
        lines.append(f"sit {sp['name']:9s} at ({seat[0]:.2f}, {seat[1]:.2f}): stand spot {spot} {d20:.2f} m from the seat "
                     f"[{'ok' if good else 'TOO FAR'}]; r=0.35 region {d35:.2f} m away")
    report("3 nav (r=0.35 door -> opening, every sit point reachable)", ok, lines)
    return xs, ys, D, R35


# =========================================================================== 4 lights
def check_lights():
    L = SC["lights"]; lines = []; ok = True
    punct = [l for l in L if l["type"] in ("point", "spot")]
    lines.append("directional: " + ", ".join(f"{l['name']} {l['illuminance_lux']:.0f} lux, shadows {l['shadows']}" for l in L if l["type"] == "directional"))
    area = [l for l in L if l["type"] == "rect_area"]
    lines.append(f"{len(punct)} punctual lights ({sum(l['type'] == 'spot' for l in punct)} spot), {len(area)} rect-area (daylight)")
    want_shadow = {"Fire_Flames", "Pendant", "ReadingLamp", None}      # None = the day-only sun
    got_shadow = {l["instance"] for l in L if l.get("shadows")}
    sun = [l for l in L if l.get("shadows") and l["instance"] is None]
    if len(sun) != 1 or sun[0]["type"] != "directional" or sun[0]["group"] != "daylight": ok = False; lines.append("SUN: expected one day-only directional shadow caster")
    if got_shadow != want_shadow: ok = False; lines.append(f"SHADOW CASTERS {sorted(got_shadow)} != {sorted(want_shadow)}")
    else: lines.append("shadow casters: " + ", ".join(l["name"] for l in L if l.get("shadows")) + " (sun in day mode only)")
    groups = {}
    for l in punct:
        lm = 4 * math.pi * l["intensity_cd"]
        if abs(lm - l["lumens"]) > 0.02 * l["lumens"] + 1: ok = False; lines.append(f"LUMENS {l['name']}: {l['lumens']} vs 4 pi cd = {lm:.0f}")
        p = l["position"]
        inside = -0.01 <= p[0] <= 5.51 and 0 < p[1] < SC["header"]["room"]["ceiling"] and -6.66 <= p[2] <= 0.01
        if not inside: ok = False; lines.append(f"OUTSIDE ROOM {l['name']} {p}")
        g = groups.setdefault(l["group"], [0, 0]); g[0] += l["lumens"]; g[1] += l["lumens"] if l["default_on"] else 0
        inst = INST.get(l["instance"])
        if inst and inst.get("default_visible", True) != False:
            P, _ = render_tris(inst)
            if len(P):
                lo, hi = P.min(0) - .02, P.max(0) + .02
                if not (np.all(p >= lo) and np.all(p <= hi)): ok = False; lines.append(f"LIGHT OUTSIDE ITS ASSET {l['name']} {p}")
    for g, (tot, on) in sorted(groups.items()): lines.append(f"group {g:6s}: {tot:5.0f} lm total, {on:5.0f} lm on by default")
    night = sum(v[1] for v in groups.values())
    lines.append(f"night default: {night:.0f} lm in {5.5 * 4.5:.1f} m2 -> {night / (5.5 * 4.5):.0f} lm/m2 before bounce")
    T = SC["toggles"]; D = SC["defaults"]
    for name in ("lamps", "fire", "tv", "curtains", "door", "cat", "daylight"):
        if name not in T: ok = False; lines.append(f"MISSING TOGGLE {name}")
    for l in L:
        gs = l["group"]
        if gs in D and gs != "daylight" and gs in T:
            want = any(a.get("set") == "light" and a.get("light") == l["name"] and a.get("value") for a in T[gs]["states"][D[gs]])
            if want != bool(l["default_on"]): ok = False; lines.append(f"DEFAULT MISMATCH {l['name']}")
    lines.append("toggles: " + ", ".join(f"{k} [{'/'.join(v.get('order') or v['states'])}] default {v['default']}" for k, v in T.items()))
    report("4 lights (count, lumens, shadow flags, defaults)", ok, lines)


# =========================================================================== 0 shell (walls tile exactly, floor covered)
def check_shell():
    lines, ok = [], True
    runs = {}
    for i in LIVE:
        if not i["asset"].startswith("Wall_") or i["instance"].startswith("Dining"): continue
        M = M_of(i); W = CAT[i["asset"]]["bounds_max"][0]
        a = (M @ np.array([0, 0, 0, 1.0]))[:3]; b = (M @ np.array([W, 0, 0, 1.0]))[:3]
        side = i["instance"].split("_")[1]
        k = 0 if side in "SN" else 2
        runs.setdefault(side, []).append(tuple(sorted((round(a[k], 5), round(b[k], 5)))))
    expect = {"S": (-0.15, 5.60), "N": (-0.15, 5.60), "W": (-4.5, 0.0), "E": (-4.65, 0.15)}
    # no X scaling anywhere (wall UVs are local metric), and each piece's u offset = its distance along its run
    walls = [i for i in LIVE if i["asset"].startswith("Wall_")]
    scaled = [i["instance"] for i in walls if any(abs(v - 1) > 1e-9 for v in i["scale"])]
    ok &= not scaled
    lines.append(f"wall pieces: {len(walls)}, unscaled: {'all' if not scaled else 'NO, scaled: ' + ', '.join(scaled)}")
    byrun = {}
    for i in walls:
        M = M_of(i); ex = M[:3, 0] / np.linalg.norm(M[:3, 0])
        byrun.setdefault(re.match(r"(.*?)_\d\d_", i["instance"]).group(1), []).append(float(i["uv_affine"]["offset"][0]) - float(M[:3, 3] @ ex))
    drift = max(max(v) - min(v) for v in byrun.values())
    ok &= drift < 1e-4
    lines.append(f"plaster u continuity: {len(byrun)} runs, max (u offset - distance along run) spread {drift * 1000:.3f} mm")
    for side, segs in sorted(runs.items()):
        segs.sort(); gaps = [(round(s1[0] - s0[1], 5)) for s0, s1 in zip(segs, segs[1:])]
        span = (segs[0][0], segs[-1][1])
        good = all(abs(g) < 1e-4 for g in gaps) and abs(span[0] - expect[side][0]) < 1e-4 and abs(span[1] - expect[side][1]) < 1e-4
        ok &= good
        lines.append(f"wall {side}: {len(segs)} pieces cover {span[0]:+.3f}..{span[1]:+.3f} (want {expect[side][0]:+.2f}..{expect[side][1]:+.2f}); "
                     f"joint gaps {', '.join(f'{g * 1000:+.2f}' for g in gaps)} mm")
    # floor: sample the living-room outline on a 5 cm grid; every sample must be covered by exactly one tile
    tiles = [i for i in LIVE if i["asset"] == "Floor_Oak_200"]
    xs = np.arange(0.025, 5.5, 0.05); ys = np.arange(0.025, 4.5, 0.05); X, Y = np.meshgrid(xs, ys, indexing="ij")
    cnt = np.zeros(X.shape, int)
    for t in tiles:
        M = M_of(t); Mi = np.linalg.inv(M)
        P = np.c_[X.ravel(), np.zeros(X.size), -Y.ravel(), np.ones(X.size)] @ Mi.T
        cnt += ((P[:, 0] >= -1e-6) & (P[:, 0] <= 2 + 1e-6) & (P[:, 2] >= -1e-6) & (P[:, 2] <= 2 + 1e-6)).reshape(X.shape)
    fl = (cnt == 1).all()
    ok &= bool(fl)
    lines.append(f"floor: {len(tiles)} oak tiles; room samples covered once: {int((cnt == 1).sum())}/{cnt.size}, uncovered {int((cnt == 0).sum())}, double {int((cnt > 1).sum())}")
    sh = [(t["uv_world"]["band_y0"], t["uv_world"]["du"] * 35) for t in tiles]
    whole = all(abs(v - round(v)) < 1e-6 for _, v in sh)
    ok &= whole
    lines.append("floor band u shifts in whole 57 mm strips: " + ", ".join(sorted({f'y0 {a:+.2f}: {round(v)} strips' for a, v in sh})))
    report("0 shell (wall runs tile exactly, floor covered once, strip-aligned band shifts)", ok, lines)


# =========================================================================== 5 visual
SHOTS_JS = r"""
const [,,shotsf,outdir,base,pwpath,threeDir]=process.argv;
const {chromium}=require(pwpath||'playwright');const fs=require('fs');
const S=JSON.parse(fs.readFileSync(shotsf,'utf8'));
(async()=>{const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--ignore-gpu-blocklist']});
 const pg=await b.newPage({viewport:{width:S.w,height:S.h}});const errs=[];
 pg.on('pageerror',e=>errs.push(e.message));pg.on('console',m=>{if(m.type()==='error')errs.push(m.text())});
 if(threeDir)await pg.route('https://cdn.jsdelivr.net/npm/three@0.170.0/**',r=>r.fulfill({path:r.request().url().replace('https://cdn.jsdelivr.net/npm/three@0.170.0/',threeDir+'/'),contentType:'text/javascript'}));
 await pg.goto(base+'/viewer/room.html?render=1'+(S.query||''));
 await pg.waitForFunction(()=>window.__ready||window.__error,null,{timeout:600000});
 const e=await pg.evaluate(()=>window.__error);if(e){console.log(JSON.stringify({error:e}));process.exit(1)}
 for(const s of S.shots){const info=await pg.evaluate(o=>window.__view(o),Object.assign({w:S.w,h:S.h},s));
  await (await pg.$('#cv')).screenshot({path:outdir+'/'+s.name+'.png'});console.log(JSON.stringify(Object.assign({name:s.name},info)))}
 if(errs.length)console.log(JSON.stringify({errors:errs.slice(0,10)}));await b.close()})();
"""

def W3(x, y, z): return [x, z, -y]
def shots():
    E = 1.68
    def eye(name, cam, look, fov=70): return dict(name=name, cam=W3(*cam), look=W3(*look), fov=fov)
    def corner(name, cx, cy, dx, dy): return eye(name, (cx + dx * 2.3, cy + dy * 2.3, E), (cx, cy, 1.4), fov=88)
    return [
        eye("01_eye_south_door", (4.85, 0.30, E), (1.6, 3.4, 1.0), 70),
        eye("02_eye_cased_opening", (4.85, 4.35, E), (1.6, 0.9, 1.0), 70),
        eye("03_eye_sofa_to_fireplace", (3.62, 2.25, E), (0.2, 1.45, 1.15), 65),
        eye("04_eye_chairA", (2.00, 3.30, E), (3.6, 0.5, 0.85), 65),
        dict(name="05_plan", mode="plan", center=[2.75, 3.2], half=3.6),
        eye("06_close_tv_niche", (1.45, 3.475, 1.25), (0.2, 3.475, 0.9), 55),
        eye("07_close_coffee_table", (2.43, 1.08, 1.35), (2.43, 1.98, 0.42), 55),
        eye("08_close_console", (5.15, 2.25, 1.45), (4.3, 2.25, 0.8), 60),
        eye("09_close_hearth", (1.55, 1.05, 1.35), (0.25, 1.5, 0.55), 60),
        corner("10_corner_SW", 0.0, 0.0, 1, 1), corner("11_corner_SE", 5.5, 0.0, -1, 1),
        corner("12_corner_NE", 5.5, 4.5, -1, -1), corner("13_corner_NW", 0.0, 4.5, 1, -1),
    ]

def check_visual(outdir, three, pw, port, extra):
    os.makedirs(outdir, exist_ok=True); lines = []; ok = True
    node = shutil.which("node")
    if not node: report("5 visual renders", False, ["node not found"]); return
    sets = [("", shots())] + extra
    with tempfile.TemporaryDirectory() as td:
        js = os.path.join(td, "shots.js"); open(js, "w").write(SHOTS_JS)
        for query, sh in sets:
            sf = os.path.join(td, "shots.json"); json.dump({"w": 1280, "h": 800, "shots": sh, "query": query}, open(sf, "w"))
            p = subprocess.run([node, js, sf, outdir, f"http://localhost:{port}", pw or "", three or ""], capture_output=True, text=True, timeout=1800)
            for l in p.stdout.splitlines():
                try: o = json.loads(l)
                except Exception: continue
                if "error" in o or "errors" in o: ok = False; lines.append("PAGE ERROR " + json.dumps(o)[:300])
                else: lines.append(f"{os.path.join(outdir, o['name'] + '.png')}  ({o['calls']} draw calls, {o['tris'] / 1000:.0f}k tris)")
            if p.returncode: ok = False; lines.append("renderer failed: " + p.stderr[-400:])
    report("5 visual (eye height 1.68 m renders + plan + close-ups + corners)", ok, lines)

def toggle_shots():
    E = 1.68
    v1 = dict(cam=W3(4.85, 0.30, E), look=W3(1.6, 3.4, 1.0), fov=70)
    v2 = dict(cam=W3(3.0, 3.2, E), look=W3(3.0, -0.2, 1.1), fov=70)
    return [("", [dict(name="20_day_south_door", toggles={"daylight": "day"}, **v1),
                  dict(name="21_day_to_south_window", toggles={"daylight": "day"}, **v2),
                  dict(name="25_day_to_north_window", toggles={"daylight": "day", "tv": "off"}, cam=W3(2.6, 1.0, E), look=W3(2.4, 4.6, 1.2), fov=70),
                  dict(name="22_night_lamps_off_fire_only", toggles={"daylight": "night", "lamps": "off"}, **v1),
                  dict(name="23_night_tv_on_curtains_closed_door_open", toggles={"lamps": "on", "tv": "on", "curtains": "closed", "door": "open"},
                       cam=W3(2.4, 2.6, E), look=W3(4.85, -0.1, 1.0), fov=75),
                  dict(name="24_tv_on_close", toggles={"tv": "on", "door": "closed", "curtains": "open"}, cam=W3(1.45, 3.475, 1.25), look=W3(0.2, 3.475, 0.9), fov=55)])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", default=os.path.join(ROOT, "room", "renders"))
    ap.add_argument("--no-renders", action="store_true"); ap.add_argument("--toggle-renders", action="store_true")
    ap.add_argument("--three", default=os.environ.get("THREE_LOCAL", ""), help="local three@0.170.0 package dir to serve instead of the CDN")
    ap.add_argument("--playwright", default=os.environ.get("PLAYWRIGHT_PATH", ""))
    ap.add_argument("--port", default="8770")
    a = ap.parse_args()
    check_shell(); check_collision(); check_support(); check_nav(); check_lights()
    if not a.no_renders: check_visual(a.renders, a.three, a.playwright, a.port, toggle_shots() if a.toggle_renders else [])
    print("\nSUMMARY: " + ", ".join(f"{n.split(' ')[0]}{' ' + n.split(' ')[1] if n[0].isdigit() else ''} {'ok' if o else 'FAIL'}" for n, o in RESULTS))
    sys.exit(0 if all(o for _, o in RESULTS) else 1)

if __name__ == "__main__":
    main()

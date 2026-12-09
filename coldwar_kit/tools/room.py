"""Assemble the early-1960s living room from the finished asset kit.

usage: python3 room.py            build everything (scene.json, merged GLBs, room-only GLBs, viewer data)
       python3 room.py --no-viewer  skip the viewer/data export

Outputs (all re-generated from the asset files; run again after any asset rebuild):
  room/scene.json                       instances, lights, sockets, sit points, nav polygon, toggle groups
  room/LivingRoom_LOD0.glb              merged render file (asset meshes stored once, reused per instance)
  room/LivingRoom_collider.glb          every instance's UCX hulls, world-placed
  room/LivingRoom_lights.glb            every light (KHR_lights_punctual), world-placed, state in extras
  room/Room_Cords_LOD0.glb              room-dressed lamp cords + plugs (replace the kit's authored Cord nodes)
  room/Room_Materials.glb               swap-target materials (lamp off, dial off ...) for runtimes/viewer
  viewer/room/scene.json, viewer/room/Room_*.json   (viewer copies; run tools/viewer_data.py for kit assets --
                                        it prunes viewer/data, so room-only data lives in viewer/room)

Frames.  layout.json: origin = south-west inner corner, x east, y north, z up.
World (glTF, this file's output): +Y up, metres; layout (x, y, z) -> world (x, z, -y): north = -Z, east = +X.
Asset fronts face +Z; yaw is about +Y (yaw 0 = front faces south, 90 = east, -90 = west, 180 = north).
"""
import base64, copy, json, math, os, shutil, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from room_glb import (GLB, load, load_catalog, asset_file, ROOT, ASSETS, trs, yaw_quat, axis_quat, qmul, mat_to_quat, quat_to_mat,
                      L2W, surface_below, node_matrix)

OUT = os.path.join(ROOT, "room")
VIEW = os.path.join(ROOT, "viewer")
CAT = load_catalog()          # catalog.json + any asset folder it does not list yet
WALL_T, CEIL = 0.15, 2.8
LAYOUT = json.load(open("/home/user/living_room/layout.json"))


# =========================================================================== instances
class Inst:
    def __init__(self, name, asset, t, q=(0, 0, 0, 1), s=(1, 1, 1), kind="prop", support=None, notes="", group=None):
        self.name, self.asset = name, asset
        self.t, self.q, self.s = np.array(t, float), list(q), list(s)
        self.kind, self.support, self.notes, self.group = kind, support, notes, group
        self.node_states = {}      # node name -> {"visible": bool, "rotation": q, "scale": s, "translation": t}
        self.mat_over = {}         # material overrides (uv transforms etc.)
        self.uv = None             # world uv mode for walls / floor / ceiling
        self.clip = None           # trim end treatment
        self.uv_aff = None         # uv' = uv * scale + offset (walls: u offset along the run; trim: v rescaled to metric)
        self.default = True        # False: alternate state (not in the merged default file)
        self.sit = []
        self.lod_link = None

    @property
    def M(self): return trs(self.t, self.q, self.s)

    def set_M(self, M):
        t, q, s = decompose(M); self.t, self.q, self.s = np.array(t), q, s


def decompose(M):
    A = M[:3, :3].copy(); s = np.linalg.norm(A, axis=0)
    if np.linalg.det(A) < 0: s[2] = -s[2]
    R = A / s
    return M[:3, 3].tolist(), mat_to_quat(R), [float(v) for v in s]


INST, BY = [], {}
def add(name, asset, t, yaw=0.0, q=None, s=(1, 1, 1), **kw):
    if asset not in CAT and not asset.startswith("Room_"): raise KeyError(asset)
    if name in BY: raise KeyError("duplicate instance " + name)
    it = Inst(name, asset, t, q if q is not None else yaw_quat(yaw), s, **kw)
    INST.append(it); BY[name] = it; return it

def addL(name, asset, x, y, z=0.0, yaw=0.0, **kw):
    """Place at layout coordinates."""
    return add(name, asset, L2W(x, y, z), yaw, **kw)

def add_rel(name, asset, parent, t_local, yaw=0.0, q=None, s=(1, 1, 1), **kw):
    """Place in another instance's asset space."""
    it = add(name, asset, (0, 0, 0), **kw)
    it.set_M(BY[parent].M @ trs(t_local, q if q is not None else yaw_quat(yaw), s)); return it


# =========================================================================== mesh access (LOD0, world)
_mat_cache = {}
def _skip_mats(g):
    out = set()
    for m in g.g.get("materials", []):
        if m.get("alphaMode") == "BLEND" or "KHR_materials_unlit" in m.get("extensions", {}): out.add(m["name"])
    return out

def hidden_nodes(it):
    return {n for n, st in it.node_states.items() if st.get("visible") is False}

def world_tris(it, solid_only=True, kind="LOD0", extra_skip=()):
    """(P, I) of the instance's render mesh in world space (hidden nodes skipped)."""
    if it.asset.startswith("Room_"): return np.zeros((0, 3)), np.zeros((0, 3), int)
    g = load(asset_file(it.asset, kind)); sk = _skip_mats(g) if solid_only else set()
    Ps, Is, o = [], [], 0
    W = g.world(); M = it.M
    for i, n in enumerate(g.nodes):
        if "mesh" not in n: continue
        if n.get("name") in hidden_nodes(it) or n.get("name") in extra_skip: continue
        Mn = M @ node_state_matrix(it, n, W[i], g, i)
        for mn, P, I in g.mesh_tris(n["mesh"], Mn):
            if mn in sk: continue
            Ps.append(P); Is.append(I + o); o += len(P)
    if not Ps: return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(Ps), np.vstack(Is)

def node_state_matrix(it, n, Wi, g, i):
    """File-space matrix of node i with the instance's node_states applied (one level: the node's own TRS)."""
    st = it.node_states.get(n.get("name"))
    if not st or not any(k in st for k in ("rotation", "scale", "translation")): return Wi
    par = g.parent_of(); pM = np.eye(4) if i not in par else g.world()[par[i]]
    nd = dict(n); nd.pop("matrix", None)
    for k in ("rotation", "scale", "translation"):
        if k in st: nd[k] = st[k]
    return pM @ node_matrix(nd)

FLOOR_QUAD = (np.array([[-20, 0, -20], [20, 0, -20], [20, 0, 20], [-20, 0, 20]], float), np.array([[0, 2, 1], [0, 3, 2]]))

def support_mesh(names):
    Ps, Is, o = [], [], 0
    for nm in names:
        P, I = FLOOR_QUAD if nm == "floor" else world_tris(BY[nm])
        Ps.append(P); Is.append(I + o); o += len(P)
    return np.vstack(Ps), np.vstack(Is)

def _frame_to(d):
    """Rotation R with R @ d = (0,-1,0)."""
    d = np.asarray(d, float); d /= np.linalg.norm(d); a = np.array([0, -1.0, 0])
    v = np.cross(d, a); c = float(np.dot(d, a)); s = np.linalg.norm(v)
    if s < 1e-12: return np.eye(3) if c > 0 else np.diag([1, -1, -1])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)

def settle(it, onto, direction=(0, -1, 0), lift=0.03, band=None, skip_nodes=(), max_move=None):
    """Move `it` along `direction` until it touches the support meshes (rests on the first contact).
    lift: how far the item may currently be inside the support (it is backed off by this first)."""
    R = _frame_to(direction)
    P, I = world_tris(it, extra_skip=skip_nodes)
    pts = P @ R.T
    if band is not None: pts = pts[pts[:, 1] < pts[:, 1].min() + band]
    sP, sI = support_mesh(onto); sP = sP @ R.T
    # restrict support to the item's footprint
    lo, hi = pts[:, [0, 2]].min(0) - .01, pts[:, [0, 2]].max(0) + .01
    tri = sP[sI]; keep = ((tri[:, :, 0].max(1) >= lo[0]) & (tri[:, :, 0].min(1) <= hi[0]) & (tri[:, :, 2].max(1) >= lo[1]) & (tri[:, :, 2].min(1) <= hi[1]))
    sI = sI[keep]
    # only surfaces facing the item (against the travel direction) can hold it: drop undersides of shelves above
    A, B, C = sP[sI[:, 0]], sP[sI[:, 1]], sP[sI[:, 2]]; sI = sI[np.cross(B - A, C - A)[:, 1] > 0]
    if len(pts) > 6000: pts = pts[np.argsort(pts[:, 1])[:6000]]
    raised = pts + (0, lift, 0)
    sy = surface_below(raised, sP, sI)
    ok = np.isfinite(sy)
    if not ok.any(): raise RuntimeError(f"settle {it.name}: no support under it in {onto}")
    dy = float((sy[ok] - pts[ok, 1]).max())          # >0: must move up (against direction)
    if max_move is not None and abs(dy) > max_move: raise RuntimeError(f"settle {it.name}: move {dy:.3f} too large")
    it.t = it.t - np.asarray(direction, float) / np.linalg.norm(direction) * dy
    return dy

def rest(it, onto, lift=0.03, **kw):
    if isinstance(onto, str): onto = [onto]
    it.support = list(onto)
    return settle(it, onto, (0, -1, 0), lift, **kw)

def lean(it, onto, back_dir, iters=8):
    """Seat a cushion on a seat and against a back: alternate dropping and pushing back."""
    it.support = list(onto)
    for _ in range(iters):
        settle(it, onto, (0, -1, 0), lift=.04)
        settle(it, onto, back_dir, lift=.03)
    settle(it, onto, (0, -1, 0), lift=.04)


# =========================================================================== architecture
# Exact-length wall runs: pieces are never scaled (their plaster UVs are local metric, u = local x in metres,
# repeating every 1.0 m), so every filler length is built from Wall_050 / Wall_025 / Wall_010.
FILL = {0.35: ["Wall_025", "Wall_010"], 0.8: ["Wall_050", "Wall_010", "Wall_010", "Wall_010"],
        0.9: ["Wall_050", "Wall_010", "Wall_010", "Wall_010", "Wall_010"], 0.95: ["Wall_050", "Wall_025", "Wall_010", "Wall_010"],
        0.3: ["Wall_010", "Wall_010", "Wall_010"]}

def wall_run(prefix, seq, start_layout, direction, yaw, support="floor"):
    """Place pieces end to end along local +X from start_layout (layout xy), stepping by each piece's exact
    length along `direction` (layout unit vector = local +X).  Each instance's U is offset by its distance
    along the run, so the plaster continues across the joints."""
    out, d = [], 0.0
    sx, sy = start_layout; dx, dy = direction
    pieces = []
    for a in seq: pieces += FILL[a] if isinstance(a, float) else [a]
    for k, a in enumerate(pieces):
        L = float(CAT[a]["bounds_max"][0])
        it = add(f"{prefix}_{k:02d}_{a}", a, L2W(sx + dx * d, sy + dy * d), yaw, kind="arch", support=support)
        it.uv_aff = {"scale": [1.0, 1.0], "offset": [round(d, 4), 0.0]}
        it.mat_over["uv_transform"] = {"scale": [1.0, 1.0], "offset": [round(d, 4), 0.0],
                                       "note": "u offset = distance along the run (plaster repeats every 1.0 m); baked into LivingRoom_LOD0.glb"}
        out.append(it); d += L
    return out, d

def build_architecture():
    # ---- south wall (layout y = 0, room face north): yaw 180, local +X runs west; starts at the door piece's east end.
    # Ends: 5.60 (the east wall run covers the SE outer corner) .. -0.15 (covers the SW outer corner).
    WS, L = wall_run("Wall_S", ["Wall_Door_150", 0.95, "Wall_Window_250", 0.8], (5.60, 0.0), (-1, 0), 180)
    assert abs(L - 5.75) < 1e-6
    # ---- north wall (layout y = 4.5, room face south): yaw 0, local +X runs east from the NW outer corner to the opening's east end.
    WN, L = wall_run("Wall_N", ["Wall_100", 0.35, "Wall_Window_200", 0.9, "Wall_Opening_150"], (-0.15, 4.5), (1, 0), 0)
    assert abs(L - 5.75) < 1e-6
    # ---- west wall (layout x = 0, room face east): yaw 90, local +X runs north; corners closed by the S/N runs
    wall_run("Wall_W", ["Wall_200", "Wall_200", "Wall_050"], (0.0, 0.0), (0, 1), 90)
    # ---- east wall (layout x = 5.5, room face west): yaw -90, local +X runs south, from the dining corner (4.65) to -0.15
    _, L = wall_run("Wall_E", ["Wall_200", "Wall_200", 0.8], (5.5, 4.65), (0, -1), -90)
    assert abs(L - 4.8) < 1e-6

    piece = lambda run, a: next(w.name for w in run if w.asset == a)
    def S_origin(x_east): return L2W(x_east, 0)
    # ---- windows (same origin + transform as their wall pieces)
    add("Window_S", "Window_220", S_origin(3.15), 180, kind="arch", support=piece(WS, "Wall_Window_250"),
        notes="XO slider in the south wall, opening layout x 0.8-3.0; Sash_L slides +X local (= west).")
    add("Window_N", "Window_180", L2W(1.20, 4.5), 0, kind="arch", support=piece(WN, "Wall_Window_200"),
        notes="XO slider in the north wall, opening layout x 1.3-3.1.")
    # ---- south door 4.3-5.4: hinge east, swings in.  The kit frame/leaf hinge on local x = 1.273 (the right
    # jamb seen from the room).  With the wall's yaw 180 that jamb lands west, so frame + leaf are mirrored:
    # T(4.1, 0, 0) . S(1, 1, -1)  (local x -> world x, local room side +Z -> world -Z = into the room).
    add("DoorFrame_S", "DoorFrame_110", L2W(4.10, 0), 0, s=(1, 1, -1), kind="arch", support=piece(WS, "Wall_Door_150"),
        notes="Mirrored (scale z -1) so the hinge jamb is east and the stop faces the room (in-swing). Origin = mirrored Wall_Door_150 space origin.")
    leaf = add("Door_S_Leaf", "Door_110_Leaf", L2W(4.10 + 1.273, 0), 0, s=(1, 1, -1), kind="arch", support="DoorFrame_S",
               notes="Hinge axis at (1.273, 0, 0) of the mirrored frame space; rotate the root about +Y (positive = into the room). Closed by default.")
    leaf.group = "door"
    add("Casing_N", "OpeningCasing_110", L2W(4.10, 4.5), 0, kind="arch", support=piece(WN, "Wall_Opening_150"),
        notes="Cased opening to the dining room, layout x 4.3-5.4.")

    # ---- dining-room stub behind the cased opening (so the opening does not look into a void)
    wall_run("Dining_W", ["Wall_200"], (3.5, 4.65), (0, 1), 90)
    wall_run("Dining_E", ["Wall_200"], (5.5, 6.65), (0, -1), -90)
    wall_run("Dining_N", ["Wall_200", 0.3], (3.35, 6.65), (1, 0), 0)

    # ---- floor: Floor_Oak_200 tiles yawed 90 so the 57 mm strips run east-west (the long axis).
    # Bands across the strips (layout y) are 2 m; each band gets its own UV shift (v any, u a whole number
    # of strips) so neighbouring bands never repeat, and strip edges stay aligned across band seams.
    bands = [(-0.15, 2.0), (1.85, 2.0), (3.85, 2.0), (5.85, 0.8)]
    shift = {0: (0 / 35, 0.000), 1: (11 / 35, 0.437), 2: (23 / 35, 0.811), 3: (5 / 35, 0.263)}
    xsplit = [(0.0, 2.0), (2.0, 1.5), (3.5, 2.0)]
    for b, (y0, sy) in enumerate(bands):
        for (x0, sx) in xsplit:
            yy0, yy1 = y0, y0 + sy
            if x0 < 3.5: yy1 = min(yy1, 4.65)          # living room (+ the wall footprint), not the dining stub
            if yy1 <= yy0 + 1e-6: continue
            syy = yy1 - yy0
            it = add(f"Floor_{b}_{int(round(x0 * 10)):02d}", "Floor_Oak_200", L2W(x0, yy0), 90, s=(syy / 2, 1, sx / 2), kind="arch", support=None)
            du, dv = shift[b]
            it.uv = {"mode": "floor_bands", "tile": 2.0, "band_y0": y0, "du": du, "dv": dv}
            it.mat_over["uv_transform"] = {"scale": [round(syy / 2, 5), round(sx / 2, 5)], "offset": [round((yy0 - y0) / 2 + du, 5), round(x0 / 2 + dv, 5)],
                                           "note": "u across the strips (layout y), v along them (layout x); whole-strip u shift per band"}
    # ---- ceiling: Ceiling_200 at 2.8 (faces down), world-continuous plaster UVs
    for (x0, sx) in xsplit:
        for (y0, sy) in [(-0.15, 2.0), (1.85, 2.0), (3.85, 2.8)]:
            yy1 = y0 + sy
            if x0 < 3.5: yy1 = min(yy1, 4.65)
            syy = yy1 - y0
            if syy <= 1e-6: continue
            # tile covers world x [ox, ox+2 sx'], z [oz, oz+2 sz'] with yaw 0: oz = -(y0 + syy)
            it = add(f"Ceiling_{int(round(x0 * 10)):02d}_{int(round((y0 + .15) * 10)):02d}", "Ceiling_200", (x0, CEIL, -(y0 + syy)), 0,
                     s=(sx / 2, 1, syy / 2), kind="arch", support=None)
            it.uv = {"mode": "world_box", "tile": 1.0}
            it.mat_over["uv_transform"] = {"scale": [sx / 2, syy / 2], "offset": [x0, -(y0 + syy)]}


# ---------------------------------------------------------------- trim (baseboard + crown), cut to length
TRIM_UV_PER_M = 1 / 0.12

def trim(name, asset, start_layout, end_layout, room_side, mitre=(False, False), z=0.0):
    """A straight trim run along a wall face from start to end (layout xy).  room_side: unit layout
    vector pointing from the wall into the room.  The asset runs +X with its profile projecting +Z,
    so +Z must map to room_side.  mitre: inside-corner mitre at (start, end)."""
    a, b = np.array(start_layout, float), np.array(end_layout, float)
    L = float(np.linalg.norm(b - a)); d = (b - a) / L
    nx, ny = room_side
    # world dirs: run d -> (d0, -d1), room -> (nx, -ny); yaw maps local +Z -> room: (sin, cos) = (nx, -ny)
    yaw = math.degrees(math.atan2(nx, -ny))
    ex = np.array([math.cos(math.radians(yaw)), -math.sin(math.radians(yaw))])  # local +X in world (x, z)
    run_w = np.array([d[0], -d[1]])
    if np.dot(ex, run_w) < 0: a, b = b, a; mitre = (mitre[1], mitre[0])   # run must follow local +X
    it = add(name, asset, L2W(a[0], a[1], z), yaw, s=(L, 1, 1), kind="trim", support="floor" if z == 0 else None)
    # Trim UVs: v runs along local X at TRIM_UV_PER_M (the 0.12 m paint tile) for the 1 m piece, so scaling the piece to
    # length L would stretch the paint grain L x.  Rescale v by L and offset it by the run start's distance along the wall.
    d0 = float(np.dot(a, np.abs(d)))
    it.uv_aff = {"scale": [1.0, round(L, 5)], "offset": [0.0, round(d0 * TRIM_UV_PER_M, 5)]}
    it.mat_over["uv_transform"] = {"scale": [1.0, round(L, 5)], "offset": [0.0, round(d0 * TRIM_UV_PER_M, 5)],
                                   "note": "v along the run back to metric (8.333 per m) after the length scale; baked into LivingRoom_LOD0.glb"}
    it.clip = {"start": "mitre_inside" if mitre[0] else "square", "end": "mitre_inside" if mitre[1] else "square",
               "rule": "vertices at local x=0 move +z/scale_x, at x=1 move -z/scale_x (45-degree inside mitre)"}
    return it

def build_trim():
    # Baseboards stop at casing outer edges (local x 0.13 / 1.37 of the door/opening pieces) and at
    # the hearth ends / built-in sides; inside corners are mitred.
    C = 0.0
    runs_b = [
        # south (room side north): SW corner .. door casing west outer edge, door casing east outer edge .. SE corner
        ("Base_S_1", (0.0, C), (4.23, C), (0, 1), (True, False)),
        ("Base_S_2", (5.47, C), (5.5, C), (0, 1), (False, True)),
        # north (room side south)
        ("Base_N_1", (0.0, 4.5), (4.23, 4.5), (0, -1), (True, False)),
        ("Base_N_2", (5.47, 4.5), (5.5, 4.5), (0, -1), (False, True)),
        # east (room side west): full, both corners mitred
        ("Base_E", (5.5, 0.0), (5.5, 4.5), (-1, 0), (True, True)),
        # west: SW corner .. hearth south end; built-in north side .. NW corner
        ("Base_W_1", (0.0, 0.0), (0.0, 0.2), (1, 0), (True, False)),
        ("Base_W_2", (0.0, 4.3), (0.0, 4.5), (1, 0), (False, True)),
        # dining stub
        ("Base_D_S1", (3.5, 4.65), (4.23, 4.65), (0, 1), (True, False)),
        ("Base_D_S2", (5.47, 4.65), (5.5, 4.65), (0, 1), (False, True)),
        ("Base_D_W", (3.5, 4.65), (3.5, 6.65), (1, 0), (True, True)),
        ("Base_D_E", (5.5, 4.65), (5.5, 6.65), (-1, 0), (True, True)),
        ("Base_D_N", (3.5, 6.65), (5.5, 6.65), (0, -1), (True, True)),
    ]
    for nm, a, b, rs, mt in runs_b: trim(nm, "Baseboard_100", a, b, rs, mt)
    # Crown: full runs with inside mitres; west wall stops square against the stone chimney breast sides.
    runs_c = [
        ("Crown_S", (0.0, 0.0), (5.5, 0.0), (0, 1), (True, True)),
        ("Crown_N", (0.0, 4.5), (5.5, 4.5), (0, -1), (True, True)),
        ("Crown_E", (5.5, 0.0), (5.5, 4.5), (-1, 0), (True, True)),
        ("Crown_W_1", (0.0, 0.0), (0.0, 0.6), (1, 0), (True, False)),
        ("Crown_W_2", (0.0, 2.3), (0.0, 4.5), (1, 0), (False, True)),
        ("Crown_D_W", (3.5, 4.65), (3.5, 6.65), (1, 0), (True, True)),
        ("Crown_D_E", (5.5, 4.65), (5.5, 6.65), (-1, 0), (True, True)),
        ("Crown_D_N", (3.5, 6.65), (5.5, 6.65), (0, -1), (True, True)),
        ("Crown_D_S", (3.5, 4.65), (5.5, 4.65), (0, 1), (True, True)),
    ]
    for nm, a, b, rs, mt in runs_c: trim(nm, "Crown_100", a, b, rs, mt, z=CEIL)


# =========================================================================== furniture and dressing
def build_furnishing():
    # ---------------- hearth wall (west)
    hb = addL("Hearth", "HearthBench", 0.225, 1.40, 0, 90, kind="architecture", support="floor",
              notes="Layout 'hearth' box 0-0.45 x 0.2-2.6 (back on the west wall).")
    br = addL("FireplaceBreast", "FireplaceBreast", 0.15, 1.45, 0.38, 90, kind="architecture", support="Hearth",
              notes="Layout 'fire' box 0-0.3 x 0.6-2.3; back on the wall, sits on the hearth top (0.38), top at the ceiling.")
    add_rel("Fire_Grate", "Fireplace_Grate_Logs", "FireplaceBreast", (0, 0.17, 0), kind="prop", support="FireplaceBreast",
            notes="Breast transform x T(0, 0.17, 0).", group="fire")
    add_rel("Fire_Flames", "FireplaceFire", "FireplaceBreast", (0, 0.17, 0), kind="fx", support="FireplaceBreast", group="fire",
            notes="Same origin as the grate; unlit flame cards + FireFlicker (wide 1200 lm spot into the room, shadows) + FireGlow (90 lm point lighting the firebox, no shadows); both in the 'fire' toggle.")
    sc = add_rel("Fire_Screen", "Fireplace_Screen", "FireplaceBreast", (0, 0, 0.15 + 0.09), kind="prop",
                 notes="z = breast face (0.15) + 0.09 on the hearth ledge. Mesh must not cast shadows (castShadow off).")
    rest(sc, ["Hearth"])
    sc.mat_over["cast_shadow"] = False
    ts = addL("Fire_ToolSet", "Fireplace_ToolSet", 0.225, 2.45, 0.38, 90 + 20, kind="prop", notes="On the north hearth wing.")
    rest(ts, ["Hearth"])
    fb = addL("Firewood", "Firewood_Basket", 0.68, 2.45, 0, 90, kind="prop", notes="Floor, against the hearth front below the tool set, end grain toward the room.")
    rest(fb, ["floor"])

    # ---------------- media built-in (west wall north)
    mb = addL("MediaBuiltin", "MediaBuiltin", 0.225, 3.475, 0, 90, kind="furniture", support="floor",
              notes="Layout 'builtin' 0-0.45 x 2.65-4.3; back panel on the wall, pulls proud to 0.475.")
    tv = add_rel("TV", "TV_Table_21", "MediaBuiltin", (0, 0.625, 0.005), kind="electronics", support="MediaBuiltin",
                 notes="REG offset (0, 0.625, 0.005) in MediaBuiltin space: on the niche deck, centred. Replaces the layout's 55-inch TV box.")
    tvon = add_rel("TV_ScreenOn", "TV_Table_21_ScreenOn", "MediaBuiltin", (0, 0.625, 0.005), kind="electronics", support="TV", group="tv",
                   notes="Screen-on swap (toggle 'tv'); hidden by default.")
    tvon.default = False
    rp = add_rel("RecordPlayer", "RecordPlayer", "MediaBuiltin", (-0.565, 0.625, 0.03), kind="electronics")
    rest(rp, ["MediaBuiltin"])
    rx = add_rel("Receiver", "HiFi_TubeReceiver", "MediaBuiltin", (0.565, 0.625, 0.0), kind="electronics", group="hifi",
                 notes="Over the niche cord hole (x 0.65, y 0.665).")
    rest(rx, ["MediaBuiltin"])
    # 'now playing' sleeve standing on the deck, leaning back against the niche back panel behind the turntable
    lean_deg = 9.0
    q_up = axis_quat((1, 0, 0), 90 - lean_deg)   # flat (+Y normal) -> standing, art faces +Z, top leans back
    sl = add_rel("RecordSleeve", "RecordSleeve", "MediaBuiltin", (-0.56, 0.625 + 0.16, -0.17), q=q_up, kind="prop",
                 notes="Standing on the niche deck, leaning on the V-grooved back panel behind the turntable.")
    back = BY["MediaBuiltin"].M[:3, :3] @ np.array([0, 0, -1.0])
    for _ in range(6):
        settle(sl, ["MediaBuiltin"], (0, -1, 0), lift=.03)
        settle(sl, ["MediaBuiltin"], back, lift=.03)
    settle(sl, ["MediaBuiltin"], (0, -1, 0), lift=.03); sl.support = ["MediaBuiltin"]
    # speakers: 0.302 m tall, the shelf gaps are 0.275 m -> on top of the built-in, toed in a little
    for k, (x, ty) in enumerate(((-0.62, 8), (0.62, -8))):
        sp = add_rel(f"Speaker_{'LR'[k]}", "Speaker_Bookshelf", "MediaBuiltin", (x, 2.2, 0.0), yaw=ty, kind="electronics",
                     notes="On top of the built-in: the 0.302 m cabinet does not fit the 0.275 m shelf gaps (asset/carcass mismatch).")
        rest(sp, ["MediaBuiltin"])
    # shelf 1 (top 1.60): book rows, spines 1 cm behind the 0.195 shelf edge; frame between (clear of the light dome)
    for nm, a, x in (("Books_Row75", "BookRow_75", -0.42), ("Books_Row60", "BookRow_60", 0.479)):
        it = add_rel(nm, a, "MediaBuiltin", (x, 1.60, 0.185), kind="prop"); rest(it, ["MediaBuiltin"])
    pf = add_rel("PictureFrame", "PictureFrame_Tabletop", "MediaBuiltin", (0.085, 1.60, 0.125), yaw=-6, kind="prop")
    rest(pf, ["MediaBuiltin"])
    # shelf 2 (top 1.90, 0.275 clear, light dome at x 0 down to 2.128): stack, three upright books, folded throw
    bs = add_rel("Books_Stack", "BookStack_3", "MediaBuiltin", (-0.56, 1.90, 0.02), yaw=4, kind="prop"); rest(bs, ["MediaBuiltin"])
    for k, (a, x) in enumerate((("Book_B", -0.215), ("Book_A", -0.183), ("Book_C", -0.159))):
        it = add_rel(f"Shelf2_{a}", a, "MediaBuiltin", (x, 1.90, 0.18), kind="prop"); rest(it, ["MediaBuiltin"])
    th = add_rel("Throw_Folded", "Throw_Folded", "MediaBuiltin", (0.50, 1.90, -0.015), kind="soft",
                 notes="Folded on the top shelf (0.42 deep): the only flat support that takes its 0.53 x 0.42 footprint.")
    rest(th, ["MediaBuiltin"])

    # ---------------- seating group
    # The conversation group (rug, coffee table, chairs, pendant) sits GROUP_DY south of the layout so a 0.7 m
    # walkway runs along the north wall from the hall side to the hearth / TV side (layout gaps there are 0.35-0.4 m).
    rug = addL("Rug", "Rug_9x12", 2.37, 2.25 + GROUP_DY, 0, 0, kind="soft", support="floor",
               notes=f"Layout 'rug' 1.0-3.74 x 0.42-4.08, moved {GROUP_DY:+.2f} m in y with the conversation group (north walkway).")
    ct = addL("CoffeeTable", "CoffeeTable", 2.425, 2.25 + GROUP_DY, 0.0, 90, kind="furniture",
              notes=f"Layout 'coffee' moved {GROUP_DY:+.2f} m in y; long axis north-south, under the pendant.")
    rest(ct, ["Rug"])
    so = addL("Sofa", "Sofa_3Seat", 3.65, 2.25, 0, -90, kind="furniture", support="floor",
              notes="Layout 'sofa' 3.2-4.1 x 1.15-3.35 facing west; front legs stand in the rug pile (soft covering).")
    co = addL("Console", "ConsoleTable", 4.295, 2.25, 0, 90, kind="furniture", support="floor",
              notes="Layout 'console' 4.12-4.47; drawers face the hall path (east), back 2 cm off the sofa back.")
    for nm, x, y, yaw in (("ChairA", CH_A[0], CH_A[1], CH_A[2]), ("ChairB", CH_B[0], CH_B[1], CH_B[2])):
        c = addL(nm, "LoungeChair", x, y, 0.0, yaw, kind="furniture"); rest(c, ["Rug"])
    stb = addL("SideTable", "SideTable", 3.50, 0.80, 0.0, SIDE_YAW, kind="furniture", notes="All three feet on the rug pile.")
    rest(stb, ["Rug"])
    rl = addL("ReadingLamp", "ReadingFloorLamp", RL[0], RL[1], 0.0, RL[2], kind="lighting", group="lamps",
              notes="Beside chair A (its right hand), crook arm over the chair; authored cord hidden, room cord dressed to the north outlet.")
    rl.node_states["Cord"] = {"visible": False}
    rest(rl, ["Rug"])
    pl = addL("RubberPlant", "RubberPlant_Stand", PLANT[0], PLANT[1], 0, PLANT[2], kind="decor", notes="At the layout 'plant' spot (fiddle-leaf fig is out: 2010s).")
    rest(pl, ["floor"])
    addL("GalleryWall", "GalleryWall", 5.5, 2.275, 0, -90, kind="decor", support="wall",
         notes="East wall over the console line, group centred on the sofa (y 2.25).")
    pe = addL("Pendant", "SputnikPendant", 2.42, 2.25 + GROUP_DY, CEIL, 15, kind="lighting", support="ceiling", group="lamps",
              notes=f"Hung from the ceiling over the coffee table centre (layout point 2.42, 2.25 moved {GROUP_DY:+.2f} m with the group); bottom at 2.13 m.")

    # ---------------- lamps on tables (cords dressed by the room: kit Cord nodes hidden)
    for nm, a, x, y in (("Lamp_Console_S", "TableLamp_Ochre", 4.295, 1.75), ("Lamp_Console_N", "TableLamp_Ochre", 4.295, 2.75)):
        it = addL(nm, a, x, y, 0.72, 90, kind="lighting", group="lamps", notes="Console lamp; back (cord exit) toward the sofa.")
        it.node_states["Cord"] = {"visible": False}; rest(it, ["Console"])
    it = addL("Lamp_Side", "TableLamp_Teal", 3.50, 0.80, 0.58, TEAL_YAW, kind="lighting", group="lamps", notes="Side table lamp; cord exits toward the south outlet.")
    it.node_states["Cord"] = {"visible": False}; rest(it, ["SideTable"])

    # ---------------- soft goods
    td = add("Throw_Draped", "Throw_Draped_SofaArm", BY["Sofa"].t, q=BY["Sofa"].q, kind="soft", support=["Sofa"],
             notes="Authored in sofa space: placed with the sofa transform (south arm), then lifted off the arm (asset sits 1.0 mm inside it).")
    rest(td, ["Sofa"], lift=0.01)
    sofa_back = BY["Sofa"].M[:3, :3] @ np.array([0, 0, -1.0])
    for nm, a, xl, yaw, tilt in (("Pillow_Sofa_N", "Pillow_Square_Mustard", -0.74, 8, 14), ("Pillow_Sofa_S", "Pillow_Square_Rust", 0.46, -10, 17)):
        p = add_rel(nm, a, "Sofa", (xl, 0.47, -0.08), q=qmul(yaw_quat(yaw), axis_quat((1, 0, 0), -tilt)), kind="soft")
        lean(p, ["Sofa"], sofa_back)
    for ch, yaw, tilt in (("ChairA", 6, 18), ("ChairB", -5, 20)):
        cb = BY[ch].M[:3, :3] @ np.array([0, 0, -1.0])
        p = add_rel(f"Pillow_{ch}", "Pillow_Lumbar_Oat", ch, (0.0, 0.47, -0.12), q=qmul(yaw_quat(yaw), axis_quat((1, 0, 0), -tilt)), kind="soft")
        lean(p, [ch], cb)
    add("Curtains_S", "Curtains_220", BY["Window_S"].t, q=BY["Window_S"].q, kind="soft", support="wall",
        group="curtains", notes="Origin = Window_220 origin. Panels drawn open, sheers closed by default.")
    add("Curtains_N", "Curtains_180", BY["Window_N"].t, q=BY["Window_N"].q, kind="soft", support="wall",
        group="curtains", notes="Origin = Window_180 origin.")
    for c in ("Curtains_S", "Curtains_N"):
        for nd, s in CURTAIN_OPEN.items(): BY[c].node_states[nd] = {"scale": [s, 1, 1]}

    # ---------------- table-top dressing
    tr = addL("Tray", "Tray_Walnut", 2.455, 1.93 + GROUP_DY, 0.43, 90 + 4, kind="prop"); rest(tr, ["CoffeeTable"])
    mg = addL("Mug_Coffee", "Mug_Coffee", 2.50, 1.83 + GROUP_DY, 0.45, 75, kind="prop", notes="In the tray, handle toward the sofa."); rest(mg, ["Tray"])
    cs = addL("Coasters", "Coasters_Set", 2.38, 2.03 + GROUP_DY, 0.45, 30, kind="prop"); rest(cs, ["Tray"])
    bw = addL("Bowl", "Bowl", 2.41, 2.62 + GROUP_DY, 0.42, 0, kind="prop"); rest(bw, ["CoffeeTable"])
    mz = addL("Magazine", "Magazine", 2.60, 2.30 + GROUP_DY, 0.42, -90 + 12, kind="prop", notes="Near the sofa edge, slightly askew."); rest(mz, ["CoffeeTable"])
    rm = addL("Remote", "Remote", 2.27, 2.33 + GROUP_DY, 0.42, -90 - 8, kind="prop", notes="Sound-port end toward the TV.") ; rest(rm, ["CoffeeTable"])
    bv = addL("BudVase", "BudVase", 4.30, 2.40, 0.73, 20, kind="prop", notes="Console centre, stems up (42 cm)."); rest(bv, ["Console"])
    cd = addL("Candle", "Candle", 4.30, 2.10, 0.73, 0, kind="prop", group="fire"); rest(cd, ["Console"])
    me = addL("Mug_Empty", "Mug_Empty", MUG_E[0], MUG_E[1], 0.59, MUG_E[2], kind="prop", notes="Side table, beside the lamp."); rest(me, ["SideTable"])
    bd = addL("Book_SideShelf", "Book_D", 3.50, 0.80, 0.30, 0, q=qmul(yaw_quat(SIDE_YAW + 25), axis_quat((0, 0, 1), 90)), kind="prop",
              notes="Lying on the side table's lower shelf.")
    P, _ = world_tris(bd); c = (P.min(0) + P.max(0)) / 2          # the book's origin is at its spine corner: centre it
    bd.t = bd.t + np.array([BY["SideTable"].t[0] - c[0], 0, BY["SideTable"].t[2] - c[2]])
    rest(bd, ["SideTable"], lift=.05)

    # ---------------- wall devices
    addL("LightSwitch_S", "LightSwitch", 4.13, 0.0, 0, 180, kind="device", support="wall",
         notes="1.20 m, latch side of the in-swinging door (door hinges east). Switched-leg for the pendant.")
    for nm, (x, y, yaw), note in OUTLETS:
        addL(nm, "Outlet", x, y, 0, yaw, kind="device", support="wall", notes=note)
    addL("Thermostat", "Thermostat", 5.5, 3.75, 0, -90, kind="device", support="wall", notes="Interior (east) wall, centre 1.50 m, clear of the gallery and the door swing.")
    addL("HVAC_Register", "HVAC_Register", 5.5, 0.75, 0, -90, kind="device", support="wall", notes="High sidewall supply, centre 2.30 m, above the open door (leaf top 2.178).")

    # ---------------- cat
    addL("CatBowl", "CatBowl", CAT_POS[0], CAT_POS[1], 0, CAT_POS[2], kind="prop", support="floor", group="cat",
         notes="Pet corner beside the cased opening, against the east wall, out of the hall path.")
    for st in CAT_STATES:
        it = addL(f"Cat_{st}", st, CAT_POS[0], CAT_POS[1], 0, CAT_POS[2], kind="prop", support="CatBowl", group="cat",
                  notes="Fill state at the CatBowl transform (toggle 'cat').")
        it.default = (st == CAT_DEFAULT)
        it.lod_link = "CatBowl"                 # same LOD switch distances as the bowl (kit: kibble seated exactly at every LOD)


# --- tunables (iterated against the checks / renders)
GROUP_DY = -0.27               # conversation group shift (see build_furnishing)
CH_A = (2.17, 3.36, 0)          # layout x, y, yaw: faces south; back 0.71 m off the north wall, 0.33 m legroom
CH_B = (2.17, 0.61, 180)        # faces north; 0.33 m legroom, rear legs still on the rug pile
SIDE_YAW = 180.0
TEAL_YAW = -156.0
RL = (2.85, 3.55, 0.0)          # reading lamp, beside chair A toward the sofa; yaw set in build() to aim over the chair
PLANT = (0.78, 4.12, 20)
MUG_E = (3.372, 0.936, 140)
CAT_POS = (5.40, 4.30, -45)
CAT_STATES = ["CatKibble_100", "CatKibble_80", "CatKibble_60", "CatKibble_40", "CatKibble_20", "CatKibble_Crumbs"]
CAT_DEFAULT = "CatKibble_60"
CURTAIN_OPEN = {"Panel_L": 0.45, "Panel_R": 0.45}
CURTAIN_CLOSED = {"Panel_L": None, "Panel_R": None}      # filled from geometry in build_toggles
OUTLETS = [("Outlet_S", (3.62, 0.0, 180), "South wall behind the side table: console lamp S (top) + side-table lamp (bottom)."),
           ("Outlet_S2", (3.40, 0.0, 180), "South wall behind the side table: console lamp N (top) + reading lamp (bottom)."),
           ("Outlet_N", (3.95, 4.5, 0), "North wall west of the cased opening: free (vacuum cleaner / radio)."),
           ("Outlet_W", (0.0, 4.40, 90), "West wall beside the built-in: free (TV / hi-fi are wired inside the cabinet).")]


# =========================================================================== lamp cords (room dressing)
def _cord_tools():
    import ext.hearth_lighting as HL
    return HL

def floor_height(xz_world):
    """Support height under world (x, z) points: max(floor, rug)."""
    P, I = world_tris(BY["Rug"])
    pts = np.c_[xz_world[:, 0], np.full(len(xz_world), 1.0), xz_world[:, 1]]
    h = surface_below(pts, P, I)
    return np.maximum(np.nan_to_num(h, neginf=0.0), 0.0)

def floor_path(waypts_layout, r, step=0.03):
    """Layout (x, y) polyline -> world points lying on floor/rug (cord centre r above)."""
    W = np.array([[x, -y] for x, y in waypts_layout], float)
    out = [W[0]]
    for a, b in zip(W[:-1], W[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        for k in range(1, n + 1): out.append(a + (b - a) * k / n)
    out = np.array(out); h = floor_height(out)
    return [np.array([p[0], hh + r, p[1]]) for p, hh in zip(out, h)]

def outlet_plug(outlet, top, HL, q=0):
    """Plug seated in a receptacle of an Outlet instance.  Returns (meshes, cord end point, approach points
    (from the plug out into the room and down to the floor), floor anchor)."""
    it = BY[outlet]; M = it.M; R = M[:3, :3]
    nrm = R @ np.array([0, 0, 1.0])                         # out of the wall
    yc = 0.3195 if top else 0.2805
    face = M @ np.array([0, yc - 0.0065, 0.0074 + 0.0405, 1.0])
    origin = face[:3]
    ms = HL.plug_mesh(origin, -nrm, q)
    end = origin + np.array([0, HL.CORD_R, 0]) + nrm * 0.002
    wall = (M @ np.array([0, 0, 0, 1.0]))[:3]
    side = R @ np.array([1.0, 0, 0])
    return ms, end, nrm, side

def cord_meshes():
    from core import Mesh
    from assets import chaikin, put
    from core import lathe, T, Rx, D, chain
    HL = _cord_tools(); r = HL.CORD_R
    meshes = []
    from core import tube
    def cord_tube(ctrl):
        """Kit zip-cord section (6 sides) on a lighter path simplification than HL.cord_mesh LOD0 (5 deg / 12 cm
        instead of 3 deg / 9 cm): the floor runs are long and the full-density version cost 8k triangles."""
        pts = HL.simplify_path(chaikin(np.array(ctrl), 4), 5.0, .12)
        return tube(pts, r, mat="M_LampCord", caps=(False, False), shape=HL.zip_section(6))
    def grommet(it, ye, re):
        g = put(lathe([(0, 0), (.0058, 0), (.0062, .003), (.0052, .007), (0, .007)], 10, "M_Brass", sharp=50), T(0, ye, -re + .002), Rx(D(-90)))
        return g.xf(it.M)
    def to_world(it, pts):
        M = it.M; return [(M @ np.array([*p, 1.0]))[:3] for p in pts]
    def plug_run(outlet, top, floor_end, drop_side=0.0):
        """Points from the floor anchor up to the plug (in that order) + the plug meshes."""
        ms, end, nrm, side = outlet_plug(outlet, top, HL)
        e = np.array(end); fy = floor_height(np.array([[e[0] + nrm[0] * .14, e[2] + nrm[2] * .14]]))[0] + r
        sd = side * drop_side
        pts = [e + nrm * .10 + sd + np.array([0, fy - e[1], 0]) * 1.0 + np.array([0, 0, 0]),
               e + nrm * .075 + sd * .9 + np.array([0, (fy - e[1]) * .80, 0]),
               e + nrm * .055 + sd * .6 + np.array([0, (fy - e[1]) * .45, 0]),
               e + nrm * .035 + sd * .25 + np.array([0, -.035, 0]),
               e + nrm * .016 + np.array([0, -.006, 0]), e]
        pts[0][1] = fy
        return pts, ms
    # ---- console lamps: over the back (west) edge, straight down the 2 cm gap to the sofa, along the floor
    re, ye = 0.067654, 0.022
    for lamp, outlet, top, route in (
            # down the 2 cm console/sofa gap, under the sofa (0.12 m clearance), out at its south end into the
            # 0.1 m gap to the side table, under the side table between its legs, straight back to the wall outlet
            ("Lamp_Console_S", "Outlet_S", True, [(4.112, 1.75), (4.11, 1.62), (3.92, 1.45), (3.72, 1.30), (3.62, 1.12), (3.60, 0.85), (3.62, 0.45), (3.63, 0.20)]),
            ("Lamp_Console_N", "Outlet_S2", True, [(4.112, 2.75), (4.11, 2.62), (3.90, 2.30), (3.60, 1.70), (3.47, 1.25), (3.44, 1.05), (3.43, 0.80), (3.415, 0.45), (3.41, 0.20)])):
        it = BY[lamp]; E = 0.175; H = 0.72
        loc = [(0, ye, -(re - .008)), (0, ye, -(re + .006)), (0, ye - .006, -(re + .018)), (.002, r + .002, -(re + .036)),
               (.004, r, -(re + .06)), (.006, r, -(E - .035)), (.006, r, -(E - .012))]
        for a in (0, 30, 60, 90): loc.append((.006, r * math.cos(D(a)), -E - r * math.sin(D(a))))
        loc += [(.006, -.03, -E - r - .0015), (.006, -.25, -E - .003), (.006, -.55, -E - .003), (.006, -H + .06, -E - .003), (.006, -H + .015, -E - .004)]
        pts = to_world(it, loc)
        fp = floor_path(route, r); fp[0] = fp[0] + np.array([0, 0, 0])
        up, plug = plug_run(outlet, top, fp[-1], drop_side=0.02)
        ctrl = pts + fp[1:] + up
        meshes.append(tag_node(cord_tube(ctrl), f"Cord_{lamp}"))
        meshes += [tag_node(m, f"Cord_{lamp}") for m in plug + [grommet(it, ye, re)]]
    # ---- side-table lamp: authored edge wrap + free drop, then to the south outlet's bottom receptacle
    it = BY["Lamp_Side"]; E, H = 0.25, 0.58
    ctrl0 = HL.table_cord_ctrl(re, ye, H, E, -1)
    keep = ctrl0[:len(ctrl0) - 5]
    pts = to_world(it, keep)
    last = pts[-1]
    route = [(last[0], -last[2]), (3.60, 0.35), (3.615, 0.20)]
    fp = floor_path(route, r)
    up, plug = plug_run("Outlet_S", False, fp[-1], drop_side=-0.015)
    meshes.append(tag_node(cord_tube(pts + fp[1:] + up), "Cord_Lamp_Side"))
    meshes += [tag_node(m, "Cord_Lamp_Side") for m in plug + [grommet(it, ye, re)]]
    # ---- reading lamp: out of the base, foot switch on the rug, under the sofa and the side table to Outlet_S2
    it = BY["ReadingLamp"]; yb = .011
    loc = [(0, yb, -.124), (0, yb, -.141), (0, .006, -.152), (0, r, -.17), (.0, r, -.22)]
    pts = to_world(it, loc)
    last = pts[-1]
    sw_l = SWITCH_AT
    route = [(last[0], -last[2]), RL_ROUTE[0], sw_l, *RL_ROUTE[1:]]
    fp = floor_path(route, r, step=0.02)
    # lift the cord over the foot switch (switch top 0.021-0.027)
    swW = np.array([sw_l[0], -sw_l[1]])
    for k, p in enumerate(fp):
        d = np.hypot(p[0] - swW[0], p[2] - swW[1])
        if d < .05: fp[k] = p + np.array([0, max(0.0, .008 * (1 - (d / .05) ** 2)), 0]) * 1.0
    up, plug = plug_run("Outlet_S2", False, fp[-1], drop_side=-0.015)
    meshes.append(tag_node(cord_tube(pts + fp[1:] + up), "Cord_ReadingLamp"))
    gr = put(lathe([(0, 0), (.0058, 0), (.0062, .003), (.0052, .007), (0, .007)], 10, "M_Brass", sharp=50), T(0, yb, -.1335), Rx(D(-90))).xf(it.M)
    meshes += [tag_node(m, "Cord_ReadingLamp") for m in plug + [gr]]
    # foot switch (same profile as the kit's) sitting on the floor under the cord
    from core import Prof
    hsw = floor_height(np.array([swW]))[0]
    for prof in (Prof(0, 0).line(.031, 0).arc(.031, .004, .004, -90, 0, 2).line(.035, .006).bez((.032, .016), (.02, .02), (.014, .021), 4).line(0, .021).pts(),
                 [(0, .019), (.012, .019), (.0125, .024), (.010, .0265), (0, .0268)]):
        m = put(lathe(prof, 20, "M_LampCord", sharp=50), T(swW[0], hsw, swW[1]))
        meshes.append(tag_node(m, "Cord_ReadingLamp"))
    # a cord resting on the floor flattens a little: no vertex may dip below the floor / rug surface
    # (the smoothed tube overshoots by ~1 mm where it bends from a drop onto the floor)
    for m in meshes:
        P = np.asarray(m.P, float)
        low = P[:, 1] < 0.06
        if low.any():
            h = floor_height(P[low][:, [0, 2]]); y = P[low, 1]; P[np.nonzero(low)[0], 1] = np.maximum(y, h)
            m.P = P
    return meshes

SWITCH_AT = (3.14, 3.51)         # reading-lamp foot switch on the rug between the lamp and the sofa corner
RL_ROUTE = [(3.10, 3.57), (3.24, 3.41), (3.33, 3.20), (3.38, 2.40), (3.36, 1.60), (3.37, 1.25), (3.37, 1.05), (3.37, 0.80),
            (3.38, 0.45), (3.39, 0.20)]   # under the sofa front (feet at x 3.263) and the side table (legs 3.315 / 3.5 / 3.685)

def tag_node(m, node):
    m.node = node; m.pivot = (0.0, 0.0, 0.0); return m

_KIT = {}
def kit_mats():
    if not _KIT:
        from materials import MATS
        import ext
        from assets import REG
        ext.apply(REG, MATS); _KIT["MATS"] = MATS
    return _KIT["MATS"]

def write_room_asset(name, meshes, path):
    from core import write_asset
    return write_asset(path, name, meshes, kit_mats(), "../textures/", uv2=False)

def write_swap_materials(path):
    """Tiny GLB holding one triangle per swap-target material, so runtimes (and the viewer) can fetch
    the exact kit material definitions by name."""
    from core import Mesh
    names = ["M_LampBulbOff", "M_LinenShade", "M_LinenShadeLit", "M_BulbOn", "M_El_DialOff", "M_El_DialLit", "M_El_CRTOn", "M_El_CRTOff"]
    MATS = kit_mats()
    ms = []
    for k, n in enumerate(names):
        if n not in MATS: continue
        P = np.array([[k * .01, 0, 0], [k * .01 + .005, 0, 0], [k * .01, .005, 0]])
        m = Mesh(P, np.tile((0, 0, 1), (3, 1)), np.zeros((3, 2)), [(0, 1, 2)], n); m.node = n; m.pivot = (0, 0, 0)
        ms.append(m)
    from core import write_asset
    write_asset(path, "Room_Materials", ms, MATS, "../textures/", uv2=False)
    return [m.mat for m in ms]


# =========================================================================== lights, toggles, sit points, nav
def lights_of(it):
    rec = CAT.get(it.asset, {})
    if not rec.get("lights_file"): return []
    g = load(asset_file(it.asset, "lights")); W = g.world(); out = []
    LJ = g.g.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
    byname = {L.get("name"): L for L in rec.get("lights", [])}
    for i, n in enumerate(g.nodes):
        ext_ = n.get("extensions", {}).get("KHR_lights_punctual")
        if not ext_: continue
        L = LJ[ext_["light"]]; M = it.M @ W[i]
        pos = M[:3, 3]; d = M[:3, :3] @ np.array([0, 0, -1.0]); d /= np.linalg.norm(d)
        ex = n.get("extras", {}); cr = byname.get(L.get("name") or n.get("name"), {})
        o = {"name": f"{it.name}/{n.get('name')}", "instance": it.name, "asset": it.asset, "type": L["type"],
             "position": [round(float(v), 4) for v in pos], "color": L["color"], "intensity_cd": L["intensity"],
             "lumens": cr.get("lumens", round(L["intensity"] * 4 * math.pi)), "range": L.get("range"),
             "shadows": bool(ex.get("shadows", False)), "kelvin": ex.get("kelvin"), "parent_node": cr.get("node"),
             "source_radius_m": ex.get("source_radius_m"), "flicker": ex.get("flicker"), "shadow_near_m": ex.get("shadow_near_m")}
        if L["type"] == "spot":
            o["direction"] = [round(float(v), 4) for v in d]
            o["inner_cone_rad"] = L["spot"].get("innerConeAngle", 0); o["outer_cone_rad"] = L["spot"].get("outerConeAngle", math.pi / 4)
        o["rotation_quat"] = mat_to_quat(M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0))
        out.append(o)
    return out

LIGHT_GROUP = {"TableLamp_Ochre": "lamps", "TableLamp_Teal": "lamps", "ReadingFloorLamp": "lamps", "SputnikPendant": "lamps",
               "MediaBuiltin": "lamps", "FireplaceFire": "fire", "Candle": "fire", "HiFi_TubeReceiver": "hifi",
               "TV_Table_21_ScreenOn": "tv"}
DEFAULTS = {"daylight": "night", "lamps": "on", "fire": "on", "tv": "off", "hifi": "on", "curtains": "open", "door": "closed",
            "cat": CAT_DEFAULT}

def daylight_lights():
    """Window light for day mode: one rect area light per window (sky through the glass), plus the
    dining stub spill.  Not shadow casters (shadows come only from fire, pendant and reading lamp)."""
    out = []
    for nm, x0, x1, y, inward in (("Daylight_Window_S", 0.8, 3.0, 0.0, 1), ("Daylight_Window_N", 1.3, 3.1, 4.5, -1)):
        c = L2W((x0 + x1) / 2, y + inward * 0.05, 1.4)
        out.append({"name": nm, "instance": None, "asset": None, "type": "rect_area", "position": [round(float(v), 4) for v in c],
                    "width": round(x1 - x0 - 0.1, 3), "height": 1.5, "normal": [0, 0, -float(inward)], "color": [0.86, 0.92, 1.0] if inward < 0 else [1.0, 0.95, 0.86],
                    "luminance_nits": 1400 if inward > 0 else 900, "lumens": None, "shadows": False, "group": "daylight",
                    "note": "sky/sun light entering through the glazing (south brighter); runtime area light or baked"})
    # sun: SSW afternoon (azimuth 200 deg from north, elevation 38 deg) through the south window, soft shadows, day only
    az, el = math.radians(SUN_AZ_EL[0]), math.radians(SUN_AZ_EL[1])
    to_sun = L2W(math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))
    d = -to_sun / np.linalg.norm(to_sun)
    z = -d; x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    out.append({"name": "Daylight_Sun", "instance": None, "asset": None, "type": "directional", "direction": [round(float(v), 4) for v in d],
                "position": [round(float(v), 4) for v in (np.array([2.75, 0.0, -3.4]) + to_sun * 12)],
                "rotation_quat": mat_to_quat(np.c_[x, y, z]), "color": [1.0, 0.95, 0.88], "illuminance_lux": SUN_LUX, "lumens": None,
                "shadows": True, "shadow_softness": "PCF soft, ~2 cm penumbra", "group": "daylight",
                "note": f"direct sun through the south glazing (azimuth {SUN_AZ_EL[0]} deg, elevation {SUN_AZ_EL[1]} deg); "
                        "illuminance kept below real 1e5 lux so the room exposure still holds the sun patch"})
    out.append({"name": "Daylight_Dining_Spill", "instance": None, "asset": None, "type": "point", "position": [4.5, 2.2, -5.7],
                "color": [0.95, 0.96, 1.0], "intensity_cd": 25.0, "lumens": 314, "range": 5.0, "shadows": False, "group": "daylight",
                "note": "stand-in for the dining room's own window light seen through the cased opening"})
    return out

SUN_AZ_EL = (200.0, 38.0)
SUN_LUX = 2000.0

EXTERIOR = [
    {"name": "Exterior_Ground", "kind": "ground", "center": [2.75, -0.20, -2.25], "size": [70, 70], "normal": [0, 1, 0],
     "look": "mown lawn, faint mowing stripes", "note": "grade 0.2 m below the finished floor"},
    {"name": "Backdrop_S", "kind": "backdrop", "center": [2.75, 6.8, 9.0], "size": [60, 14], "normal": [0, 0, -1], "seed": 3,
     "look": "front lawn, low privet hedge at the lot line, the ranch house across the street, elms, pale afternoon sky"},
    {"name": "Backdrop_N", "kind": "backdrop", "center": [2.75, 6.8, -14.0], "size": [60, 14], "normal": [0, 0, 1], "seed": 7,
     "look": "back yard: lawn, clothesline posts, board fence, neighbour's trees"},
]

def build_lights():
    L = []
    for it in INST:
        for o in lights_of(it):
            o["group"] = LIGHT_GROUP.get(it.asset, "misc")
            g = o["group"]; dflt = DEFAULTS.get(g)
            o["default_on"] = (dflt == "on") and it.default
            L.append(o)
    L += daylight_lights()
    for o in L:
        if o["group"] == "daylight": o["default_on"] = DEFAULTS["daylight"] == "day"
    return L

def curtain_closed_scales():
    """Scale on each drapery panel's pivot so the leading edges meet 1 cm past the window centre."""
    out = {}
    for asset, mid in (("Curtains_220", 1.25), ("Curtains_180", 1.0)):
        g = load(asset_file(asset)); W = g.world(); s = {}
        for i, n in enumerate(g.nodes):
            if n.get("name") in ("Panel_L", "Panel_R"):
                P = np.vstack([p for _, p, _ in g.mesh_tris(n["mesh"], W[i])]); pv = W[i][0, 3]
                if n["name"] == "Panel_L": s["Panel_L"] = round((mid + .012 - pv) / (P[:, 0].max() - pv), 4)
                else: s["Panel_R"] = round((pv - (mid - .012)) / (pv - P[:, 0].min()), 4)
        out[asset] = s
    return out

def build_toggles(lights):
    T = {}
    lamp_inst = [it for it in INST if it.asset in ("TableLamp_Ochre", "TableLamp_Teal", "ReadingFloorLamp")]
    def lights_in(group): return [o["name"] for o in lights if o["group"] == group]
    on, off = [], []
    for it in lamp_inst:
        for a, b in (("M_BulbOn", "M_LampBulbOff"), ("M_LinenShadeLit", "M_LinenShade")):
            on.append({"set": "material", "instance": it.name, "from": b, "to": a}); off.append({"set": "material", "instance": it.name, "from": a, "to": b})
    for nm in ("Pendant", "MediaBuiltin"):
        on.append({"set": "material", "instance": nm, "from": "M_LampBulbOff", "to": "M_BulbOn"}); off.append({"set": "material", "instance": nm, "from": "M_BulbOn", "to": "M_LampBulbOff"})
    on.append({"set": "node_transform", "instance": "LightSwitch_S", "node": "Toggle", "rotation": [0, 0, 0, 1]})
    off.append({"set": "node_transform", "instance": "LightSwitch_S", "node": "Toggle", "rotation": axis_quat((1, 0, 0), 60)})
    on += [{"set": "light", "light": n, "value": True} for n in lights_in("lamps")]
    off += [{"set": "light", "light": n, "value": False} for n in lights_in("lamps")]
    T["lamps"] = {"default": DEFAULTS["lamps"], "states": {"on": on, "off": off},
                  "note": "Table lamps, reading lamp, sputnik pendant (on the door switch) and the three cabinet lights. Kit ships lamps lit."}
    fon = [{"set": "instance_visible", "instance": "Fire_Flames", "value": True}, {"set": "node_visible", "instance": "Fire_Grate", "node": "Embers", "value": True},
           {"set": "node_visible", "instance": "Candle", "node": "Flame", "value": True}] + [{"set": "light", "light": n, "value": True} for n in lights_in("fire")]
    foff = [{"set": "instance_visible", "instance": "Fire_Flames", "value": False}, {"set": "node_visible", "instance": "Fire_Grate", "node": "Embers", "value": False},
            {"set": "node_visible", "instance": "Candle", "node": "Flame", "value": False}] + [{"set": "light", "light": n, "value": False} for n in lights_in("fire")]
    T["fire"] = {"default": DEFAULTS["fire"], "states": {"on": fon, "off": foff}, "note": "Fireplace flames + embers + flicker light, and the console candle."}
    T["tv"] = {"default": DEFAULTS["tv"], "states": {
        "on": [{"set": "node_visible", "instance": "TV", "node": "Screen", "value": False}, {"set": "instance_visible", "instance": "TV_ScreenOn", "value": True}] + [{"set": "light", "light": n, "value": True} for n in lights_in("tv")],
        "off": [{"set": "node_visible", "instance": "TV", "node": "Screen", "value": True}, {"set": "instance_visible", "instance": "TV_ScreenOn", "value": False}] + [{"set": "light", "light": n, "value": False} for n in lights_in("tv")]},
        "note": "Black-and-white CRT: hide TV/Screen and show TV_Table_21_ScreenOn (carries the 80 lm glow)."}
    T["hifi"] = {"default": DEFAULTS["hifi"], "states": {
        "on": [{"set": "material", "instance": "Receiver", "node": "DialLamp", "from": "M_El_DialOff", "to": "M_El_DialLit"}] + [{"set": "light", "light": n, "value": True} for n in lights_in("hifi")],
        "off": [{"set": "material", "instance": "Receiver", "node": "DialLamp", "from": "M_El_DialLit", "to": "M_El_DialOff"}] + [{"set": "light", "light": n, "value": False} for n in lights_in("hifi")]}}
    cl = curtain_closed_scales(); cstates = {"open": [], "closed": []}
    for nm in ("Curtains_S", "Curtains_N"):
        a = BY[nm].asset
        for nd in ("Panel_L", "Panel_R"):
            cstates["open"].append({"set": "node_transform", "instance": nm, "node": nd, "scale": [CURTAIN_OPEN[nd], 1, 1]})
            cstates["closed"].append({"set": "node_transform", "instance": nm, "node": nd, "scale": [cl[a][nd], 1, 1]})
    T["curtains"] = {"default": DEFAULTS["curtains"], "states": cstates,
                     "note": "Pinch-pleat draperies scale in X about their outer rod-end pivots; sheers stay drawn (period daytime privacy)."}
    T["door"] = {"default": DEFAULTS["door"], "states": {
        "closed": [{"set": "node_transform", "instance": "Door_S_Leaf", "node": "Door_110_Leaf", "rotation": [0, 0, 0, 1]}],
        "open": [{"set": "node_transform", "instance": "Door_S_Leaf", "node": "Door_110_Leaf", "rotation": yaw_quat(88)}]},
        "note": "Front door, hinge east, swings in to 88 degrees (parallel to the east wall, clear of the HVAC register)."}
    cat = {}
    for st in CAT_STATES + ["empty"]:
        cat[st] = [{"set": "instance_visible", "instance": f"Cat_{s}", "value": s == st} for s in CAT_STATES]
    T["cat"] = {"default": DEFAULTS["cat"], "order": CAT_STATES + ["empty"], "states": cat,
                "note": "CatBowl fill states share the bowl's transform (ext/pet.py STATE_ORDER)."}
    T["daylight"] = {"default": DEFAULTS["daylight"], "states": {
        "day": [{"set": "light", "light": n, "value": True} for n in lights_in("daylight")] + [{"set": "toggle", "toggle": "lamps", "value": "off"}, {"set": "environment", "value": "day"}],
        "night": [{"set": "light", "light": n, "value": False} for n in lights_in("daylight")] + [{"set": "toggle", "toggle": "lamps", "value": "on"}, {"set": "environment", "value": "night"}]},
        "note": "Day: window light only (lamps off). Night: lamps (+ fire) only."}
    return T

def build_sit_points():
    out = []
    def seat_y(inst, x, y):
        P, I = world_tris(BY[inst]); h = surface_below(np.array([L2W(x, y, 3.0)]), P, I)[0]
        return float(h)
    so = BY["Sofa"]
    for k, yy in enumerate((1.6, 2.25, 2.9)):
        out.append({"name": f"Sofa_{'SCN'[k]}", "on": "Sofa", "layout": [3.6, yy], "position": [3.6, round(seat_y("Sofa", 3.6, yy), 4), -yy], "facing": [-1, 0, 0]})
    for ch, face in (("ChairA", (0, 0, 1)), ("ChairB", (0, 0, -1))):
        c = BY[ch]; f = c.M[:3, :3] @ np.array([0, 0, 1.0]); p = c.M @ np.array([0, 0, 0.03, 1.0])
        out.append({"name": ch, "on": ch, "layout": [round(float(p[0]), 3), round(float(-p[2]), 3)],
                    "position": [round(float(p[0]), 4), round(seat_y(ch, p[0], -p[2]), 4), round(float(p[2]), 4)], "facing": [round(float(v), 4) for v in f]})
    out.append({"name": "Hearth_S", "on": "Hearth", "layout": [0.25, 0.42], "position": [0.25, round(seat_y("Hearth", 0.25, 0.42), 4), -0.42], "facing": [1, 0, 0],
                "note": "South hearth wing. The north wing (layout 2.45) holds the tool set, so its layout sit point is dropped."})
    return out

def hull_list(default_only=True):
    """[(instance, hull name, world points)] for every collider hull."""
    out = []
    for it in INST:
        if default_only and not it.default: continue
        rec = CAT.get(it.asset, {})
        if not rec.get("collider"): continue
        g = load(asset_file(it.asset, "collider")); W = g.world()
        for i, n in enumerate(g.nodes):
            if "mesh" not in n: continue
            M = it.M @ W[i]
            for mn, P, I in g.mesh_tris(n["mesh"], M): out.append((it.name, n.get("name"), P))
    return out

NAV_BAND = (0.06, 1.90)
SOFT = {"Rug"}
def nav_obstacles():
    """2D convex footprints (layout xy) of every hull that blocks walking (height band 0.06-1.9 m)."""
    obs = []
    for inst, hn, P in hull_list():
        if inst in SOFT or BY[inst].kind in ("arch",) and BY[inst].asset.startswith("Floor"): continue
        if P[:, 1].max() < NAV_BAND[0] or P[:, 1].min() > NAV_BAND[1]: continue
        xy = np.c_[P[:, 0], -P[:, 2]]
        obs.append((inst, hn, convex_hull_2d(xy)))
    return obs

def convex_hull_2d(pts):
    pts = sorted(set(map(lambda p: (round(float(p[0]), 5), round(float(p[1]), 5)), pts)))
    if len(pts) <= 2: return pts
    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]

def nav_polygon():
    outline = [[0, 0], [4.3, 0], [4.3, -0.15], [5.4, -0.15], [5.4, 0], [5.5, 0], [5.5, 4.5], [5.4, 4.5], [5.4, 4.65], [5.5, 4.65], [5.5, 6.65],
               [3.5, 6.65], [3.5, 4.65], [4.3, 4.65], [4.3, 4.5], [0, 4.5]]
    holes = [{"instance": i, "hull": h, "polygon": [[round(x, 4), round(y, 4)] for x, y in p]} for i, h, p in nav_obstacles()
             if not BY[i].asset.startswith(("Wall_", "Window_", "DoorFrame", "OpeningCasing", "Baseboard", "Crown"))]
    return {"frame": "layout xy (x east, y north); world = (x, 0, -y)", "agent_radius": 0.35, "height_band_m": list(NAV_BAND),
            "outline": outline, "holes": holes,
            "note": "Walkable floor = outline minus holes (2D hulls of colliders in the height band; the rug is walkable). "
                    "Bake a navmesh from this or from LivingRoom_collider.glb. Front door modelled closed; open it adds the doorway."}


# =========================================================================== merged glTF writer
from room_glb import CT, NC

def acc_raw(g, i):
    a = g.g["accessors"][i]; v = g.g["bufferViews"][a["bufferView"]]
    dt = CT[a["componentType"]]; n = NC[a["type"]]; off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(g.bin, dt, count=a["count"] * n, offset=off).reshape(a["count"], n).copy(), a

class Merger:
    def __init__(self, name):
        self.g = {"asset": {"version": "2.0", "generator": "living_room_assets/tools/room.py"}, "scene": 0,
                  "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "children": []}], "meshes": [], "materials": [],
                  "textures": [], "images": [], "samplers": [], "accessors": [], "bufferViews": []}
        self.bin = bytearray(); self.mat_ix, self.img_ix, self.tex_ix, self.smp_ix, self.mesh_cache = {}, {}, {}, {}, {}
        self.ext = set(); self.tris = 0; self.tris_unique = 0

    def add_array(self, arr, ctype, typ, target=None, normalized=False, minmax=False):
        while len(self.bin) % 4: self.bin += b"\0"
        data = np.ascontiguousarray(arr).tobytes()
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target: v["target"] = target
        self.bin += data; self.g["bufferViews"].append(v)
        a = {"bufferView": len(self.g["bufferViews"]) - 1, "componentType": ctype, "count": int(len(arr)), "type": typ}
        if normalized: a["normalized"] = True
        if minmax: a["min"] = [float(x) for x in arr.min(0)]; a["max"] = [float(x) for x in arr.max(0)]
        self.g["accessors"].append(a); return len(self.g["accessors"]) - 1

    def texture(self, src, ti):
        T = src.g["textures"][ti]; img = src.g["images"][T["source"]]
        uri = img.get("uri", ""); uri = "../textures/" + uri.split("textures/")[-1] if "textures/" in uri else uri
        smp = json.dumps(src.g["samplers"][T["sampler"]], sort_keys=True) if "sampler" in T else None
        key = (uri, smp)
        if key in self.tex_ix: return self.tex_ix[key]
        if uri not in self.img_ix:
            self.g["images"].append({"uri": uri, "name": img.get("name", os.path.splitext(os.path.basename(uri))[0])}); self.img_ix[uri] = len(self.g["images"]) - 1
        t = {"source": self.img_ix[uri]}
        if smp is not None:
            if smp not in self.smp_ix: self.g["samplers"].append(json.loads(smp)); self.smp_ix[smp] = len(self.g["samplers"]) - 1
            t["sampler"] = self.smp_ix[smp]
        self.g["textures"].append(t); self.tex_ix[key] = len(self.g["textures"]) - 1; return self.tex_ix[key]

    def material(self, src, mi):
        m = src.g["materials"][mi]; name = m.get("name")
        if name in self.mat_ix: return self.mat_ix[name]
        m = copy.deepcopy(m)
        def remap(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k.endswith("Texture") and isinstance(v, dict) and "index" in v: v["index"] = self.texture(src, v["index"])
                    remap(v)
            elif isinstance(o, list):
                for v in o: remap(v)
        remap(m)
        for e in m.get("extensions", {}): self.ext.add(e)
        def find_tt(o):
            if isinstance(o, dict):
                if "KHR_texture_transform" in o.get("extensions", {}): self.ext.add("KHR_texture_transform")
                for v in o.values(): find_tt(v)
        find_tt(m)
        self.g["materials"].append(m); self.mat_ix[name] = len(self.g["materials"]) - 1; return self.mat_ix[name]

    def mesh(self, src, mi, mod=None, key=None):
        ck = (src.path, mi) if mod is None else None
        if ck is not None and ck in self.mesh_cache: return self.mesh_cache[ck]
        sm = src.g["meshes"][mi]; prims = []
        for pr in sm["primitives"]:
            attrs = {}
            arrs = {k: acc_raw(src, v) for k, v in pr["attributes"].items()}
            if mod is not None: arrs = mod(arrs)
            for k, (arr, a) in arrs.items():
                attrs[k] = self.add_array(arr, a["componentType"], a["type"], 34962, a.get("normalized", False), minmax=(k == "POSITION"))
            p = {"attributes": attrs}
            if "indices" in pr:
                ia, a = acc_raw(src, pr["indices"]); p["indices"] = self.add_array(ia.reshape(-1), a["componentType"], "SCALAR", 34963)
                self.tris_unique += len(ia) // 3 if ia.ndim == 1 else ia.size // 3
            if "material" in pr: p["material"] = self.material(src, pr["material"])
            if "mode" in pr: p["mode"] = pr["mode"]
            prims.append(p)
        self.g["meshes"].append({"name": sm.get("name", "") + ("" if mod is None else f"__{key}"), "primitives": prims})
        ix = len(self.g["meshes"]) - 1
        if ck is not None: self.mesh_cache[ck] = ix
        return ix

    def mesh_tris(self, ix):
        n = 0
        for p in self.g["meshes"][ix]["primitives"]:
            if "indices" in p: n += self.g["accessors"][p["indices"]]["count"] // 3
        return n

    def add_node(self, nj, parent=0):
        self.g["nodes"].append(nj); i = len(self.g["nodes"]) - 1
        self.g["nodes"][parent].setdefault("children", []).append(i); return i

    def write(self, path, extra_ext=()):
        g = self.g
        for k in ("meshes", "materials", "textures", "images", "samplers", "accessors", "bufferViews"):
            if not g[k]: del g[k]
        if self.bin:
            g["buffers"] = [{"byteLength": len(self.bin)}]
        ext_ = sorted(self.ext | set(extra_ext))
        if ext_: g["extensionsUsed"] = ext_
        js = json.dumps(g, separators=(",", ":")).encode(); js += b" " * ((4 - len(js) % 4) % 4)
        bb = bytes(self.bin) + b"\0" * ((4 - len(self.bin) % 4) % 4)
        with open(path, "wb") as f:
            total = 12 + 8 + len(js) + (8 + len(bb) if bb else 0)
            f.write(struct.pack("<III", 0x46546C67, 2, total)); f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            if bb: f.write(struct.pack("<II", len(bb), 0x004E4942) + bb)
        return os.path.getsize(path)


def inst_trs_json(it, name=None):
    nj = {"name": name or it.name}
    t = [round(float(v), 6) for v in it.t]; q = [round(float(v), 7) for v in it.q]; s = [round(float(v), 6) for v in it.s]
    if any(abs(v) > 1e-9 for v in t): nj["translation"] = t
    if abs(q[3]) < 1 - 1e-9: nj["rotation"] = q
    if any(abs(v - 1) > 1e-9 for v in s): nj["scale"] = s
    return nj

def uv_mod_factory(it, src, node_world):
    """Return an attribute modifier for walls / floor / ceiling (world UVs) and trim (mitre clip)."""
    M = it.M @ node_world
    def mod(arrs):
        P = arrs["POSITION"][0].astype(np.float64)
        if it.clip is not None:
            sx = abs(it.s[0]); P = P.copy()
            x, z = P[:, 0], P[:, 2]
            if it.clip["start"] == "mitre_inside":
                s0 = x < 1e-4; P[s0, 0] = x[s0] + z[s0] / sx
            if it.clip["end"] == "mitre_inside":
                s1 = x > 1 - 1e-4; P[s1, 0] = x[s1] - z[s1] / sx
            arrs = dict(arrs); arrs["POSITION"] = (P.astype(np.float32), arrs["POSITION"][1])
        if it.uv_aff is not None and "TEXCOORD_0" in arrs:
            uv = arrs["TEXCOORD_0"][0].astype(np.float64) * np.array(it.uv_aff["scale"]) + np.array(it.uv_aff["offset"])
            arrs = dict(arrs); arrs["TEXCOORD_0"] = (uv.astype(np.float32), arrs["TEXCOORD_0"][1])
        if it.uv is not None and "TEXCOORD_0" in arrs:
            Pw = P @ M[:3, :3].T + M[:3, 3]
            N = arrs["NORMAL"][0].astype(np.float64) @ np.linalg.inv(M[:3, :3]).T if "NORMAL" in arrs else np.tile((0, 1, 0), (len(P), 1))
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
            if it.uv["mode"] == "floor_bands":
                u = (-Pw[:, 2] - it.uv["band_y0"]) / 2.0 + it.uv["du"]; v = Pw[:, 0] / 2.0 + it.uv["dv"]
            else:
                tile = it.uv.get("tile", 1.0)
                ax = np.abs(N).argmax(1); u = np.zeros(len(P)); v = np.zeros(len(P))
                y_ = ax == 1; u[y_] = Pw[y_, 0]; v[y_] = Pw[y_, 2]
                nz, nx = np.sign(N[:, 2]), np.sign(N[:, 0])
                zf = ax == 2; u[zf] = nz[zf] * Pw[zf, 0]; v[zf] = Pw[zf, 1]
                xf = ax == 0; u[xf] = -nx[xf] * Pw[xf, 2]; v[xf] = Pw[xf, 1]
                u /= tile; v /= tile
            arrs = dict(arrs); arrs["TEXCOORD_0"] = (np.c_[u, v].astype(np.float32), arrs["TEXCOORD_0"][1])
        return arrs
    return mod

def copy_tree(mg, src, i, it, parent, W):
    n = src.nodes[i]; name = n.get("name")
    st = it.node_states.get(name, {})
    nj = {"name": name}
    for k in ("translation", "rotation", "scale", "matrix"):
        if k in n: nj[k] = n[k]
    for k in ("translation", "rotation", "scale"):
        if k in st: nj.pop("matrix", None); nj[k] = st[k]
    if "mesh" in n and st.get("visible", True):
        if it.clip is not None or it.uv is not None or it.uv_aff is not None:
            nj["mesh"] = mg.mesh(src, n["mesh"], uv_mod_factory(it, src, W[i]), key=it.name)
        else:
            nj["mesh"] = mg.mesh(src, n["mesh"])
        mg.tris += mg.mesh_tris(nj["mesh"])
    if "extras" in n: nj["extras"] = n["extras"]
    ni = mg.add_node(nj, parent)
    for c in n.get("children", []): copy_tree(mg, src, c, it, ni, W)
    return ni

def write_merged_lod0(path):
    mg = Merger("LivingRoom")
    for it in INST:
        if not it.default: continue
        f = os.path.join(OUT, f"{it.asset}_LOD0.glb") if it.asset.startswith("Room_") else asset_file(it.asset)
        src = load(f); W = src.world()
        nj = inst_trs_json(it); nj["extras"] = {"asset": it.asset, "kind": it.kind}
        ni = mg.add_node(nj, 0)
        for r in src.roots(): copy_tree(mg, src, r, it, ni, W)
    size = mg.write(path)
    return size, mg.tris, mg.tris_unique, len(mg.g.get("meshes", [])), len(mg.g.get("materials", []))

def write_merged_collider(path):
    mg = Merger("LivingRoom_Collider"); cache = {}; nh = 0
    for it in INST:
        if not it.default or not CAT.get(it.asset, {}).get("collider"): continue
        src = load(asset_file(it.asset, "collider")); W = src.world()
        nj = inst_trs_json(it, f"COL_{it.name}"); nj["extras"] = {"asset": it.asset}
        ni = mg.add_node(nj, 0); k = 0
        for i, n in enumerate(src.nodes):
            if "mesh" not in n: continue
            hj = {"name": f"UCX_{it.name}_{k:02d}", "mesh": mg.mesh(src, n["mesh"]), "extras": {"source": n.get("name")}}
            M = W[i]
            if not np.allclose(M, np.eye(4)):
                t, q, s = decompose(M); hj["translation"] = t; hj["rotation"] = q; hj["scale"] = s
            mg.add_node(hj, ni); k += 1; nh += 1
    mg.write(path); return nh

def write_merged_lights(path, lights):
    g = {"asset": {"version": "2.0", "generator": "living_room_assets/tools/room.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"name": "LivingRoom_Lights", "children": []}], "extensionsUsed": ["KHR_lights_punctual"],
         "extensions": {"KHR_lights_punctual": {"lights": []}}}
    for o in lights:
        if o["type"] not in ("point", "spot", "directional"): continue
        L = {"type": o["type"], "color": o["color"], "intensity": o.get("intensity_cd", o.get("illuminance_lux", 0)), "name": o["name"]}
        if o.get("range"): L["range"] = o["range"]
        if o["type"] == "spot": L["spot"] = {"innerConeAngle": o["inner_cone_rad"], "outerConeAngle": o["outer_cone_rad"]}
        g["extensions"]["KHR_lights_punctual"]["lights"].append(L)
        nj = {"name": o["name"].replace("/", "__"), "translation": o["position"], "extensions": {"KHR_lights_punctual": {"light": len(g["extensions"]["KHR_lights_punctual"]["lights"]) - 1}},
              "extras": {k: o[k] for k in ("instance", "group", "default_on", "shadows", "kelvin", "flicker", "source_radius_m", "lumens", "parent_node") if o.get(k) is not None}}
        if o.get("rotation_quat") and o["type"] in ("spot", "directional"): nj["rotation"] = o["rotation_quat"]
        g["nodes"].append(nj); g["nodes"][0]["children"].append(len(g["nodes"]) - 1)
    js = json.dumps(g, separators=(",", ":")).encode(); js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js))); f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
    return len(g["extensions"]["KHR_lights_punctual"]["lights"])


# =========================================================================== scene.json
def inst_json(it):
    o = {"instance": it.name, "asset": it.asset, "position": [round(float(v), 5) for v in it.t],
         "rotation_quat": [round(float(v), 7) for v in it.q], "scale": [round(float(v), 6) for v in it.s],
         "kind": it.kind, "support": it.support, "node_states": it.node_states, "material_overrides": it.mat_over, "notes": it.notes}
    if it.uv: o["uv_world"] = it.uv
    if it.clip: o["clip"] = it.clip
    if it.uv_aff: o["uv_affine"] = it.uv_aff
    if it.lod_link: o["lod_link"] = it.lod_link
    if it.group: o["group"] = it.group
    if not it.default: o["default_visible"] = False
    o["layout_xy"] = [round(float(it.t[0]), 4), round(float(-it.t[2]), 4)]
    return o

def scene_json(lights, toggles, sit, files):
    return {
        "header": {"name": "LivingRoom_1961", "units": "metres", "up": "+Y",
                   "frame": "glTF: +Y up, right-handed; asset fronts face +Z",
                   "layout_mapping": "layout.json (x east, y north, z up; origin south-west inner corner) -> world (x, z, -y): north = -Z, east = +X",
                   "rotation": "rotation_quat [x, y, z, w]; yaw about +Y (0: front faces south, 90 east, -90 west, 180 north)",
                   "transform_order": "world = T * R * S per instance; node_states replace the named asset node's local TRS",
                   "room": {"inner_w_x": 5.5, "inner_d_y": 4.5, "ceiling": CEIL, "wall_thickness": WALL_T},
                   "era": "USA 1960-62", "asset_root": "../assets/<asset>/<asset>_LOD<n>.glb (room-only assets: ./<asset>_LOD0.glb)",
                   "files": files,
                   "uv_note": "Walls (exact unscaled pieces) and trim: uv_affine (uv' = uv*scale + offset; wall u offset = distance along the run, trim v rescaled to metric). Floor/ceiling: uv_world describes the world-space mapping. Both are baked into LivingRoom_LOD0.glb; "
                              "material_overrides.uv_transform is the equivalent per-instance KHR_texture_transform (uv' = uv*scale + offset).",
                   "trim_note": "clip.start/end = mitre_inside: shift local-x=0 vertices by +z/scale_x and local-x=1 vertices by -z/scale_x (45-degree cut)."},
        "instances": [inst_json(it) for it in INST],
        "lights": lights, "exterior": EXTERIOR, "sockets": sockets_world(), "sit_points": sit, "nav": nav_polygon(), "toggles": toggles,
        "defaults": DEFAULTS,
    }

def sockets_world():
    out = []
    for it in INST:
        for S in CAT.get(it.asset, {}).get("sockets", []) or []:
            M = it.M @ trs(S["pos"], S["rot"])
            t, q, s = decompose(M)
            out.append({"instance": it.name, "name": S["name"], "node": S["node"], "position": t, "rotation_quat": q})
    return out


# =========================================================================== main
def build():
    INST.clear(); BY.clear()
    global RL
    # reading lamp: crook arm aimed over chair A's back corner
    d = np.array([CH_A[0] - RL[0], CH_A[1] - RL[1]]); RL = (RL[0], RL[1], math.degrees(math.atan2(d[0], -d[1])))
    global TEAL_YAW
    o = np.array([OUTLETS[0][1][0] - 3.50, 0.0 - 0.80]); TEAL_YAW = math.degrees(math.atan2(-o[0], o[1]))    # cord (local -Z) toward the outlet
    build_architecture(); build_trim(); build_furnishing()
    for p in (("Base", "trim"),): pass

def main(argv):
    os.makedirs(OUT, exist_ok=True)
    build()
    cords = cord_meshes()
    info = write_room_asset("Room_Cords", cords, os.path.join(OUT, "Room_Cords_LOD0.glb"))
    add("Room_Cords", "Room_Cords", (0, 0, 0), kind="dressing", support=["floor", "Rug"],
        notes="Room-dressed lamp cords (18 AWG brown rubber zip cord) and molded two-prong plugs seated in the outlets; replaces the kit's hidden Cord nodes.")
    mats = write_swap_materials(os.path.join(OUT, "Room_Materials.glb"))
    lights = build_lights(); toggles = build_toggles(lights); sit = build_sit_points()
    size, tris, tris_u, nmesh, nmat = write_merged_lod0(os.path.join(OUT, "LivingRoom_LOD0.glb"))
    nh = write_merged_collider(os.path.join(OUT, "LivingRoom_collider.glb"))
    nl = write_merged_lights(os.path.join(OUT, "LivingRoom_lights.glb"), lights)
    files = {"lod0": "LivingRoom_LOD0.glb", "collider": "LivingRoom_collider.glb", "lights": "LivingRoom_lights.glb",
             "room_assets": ["Room_Cords_LOD0.glb", "Room_Materials.glb"]}
    sc = scene_json(lights, toggles, sit, files)
    sc["header"]["stats"] = {"instances": len(INST), "default_instances": sum(it.default for it in INST), "lod0_tris_drawn": int(tris),
                             "lod0_tris_stored": int(tris_u), "meshes": nmesh, "materials": nmat, "hulls": nh, "lights": len(lights)}
    with open(os.path.join(OUT, "scene.json"), "w") as f: json.dump(sc, f, indent=1)
    print(f"instances {len(INST)}  LOD0 {tris} tris drawn / {tris_u} stored, {size/1e6:.2f} MB, {nmesh} meshes, {nmat} materials; hulls {nh}; lights {nl} (+area)")
    if "--no-viewer" not in argv:
        os.makedirs(os.path.join(VIEW, "room"), exist_ok=True)
        shutil.copy(os.path.join(OUT, "scene.json"), os.path.join(VIEW, "room", "scene.json"))
        for nm, fn in (("Room_Cords", "Room_Cords_LOD0.glb"), ("Room_Materials", "Room_Materials.glb")):
            b = base64.b64encode(open(os.path.join(OUT, fn), "rb").read()).decode()
            with open(os.path.join(VIEW, "room", nm + ".json"), "w") as f: json.dump({"lods": [b], "collider": None, "lights": None}, f, separators=(",", ":"))
        # assets on disk that catalog.json does not list yet (viewer_data.py exports catalog entries only)
        import viewer_data
        for aid in sorted({it.asset for it in INST if CAT.get(it.asset, {}).get("synthesized")}):
            viewer_data.export(CAT[aid]); print(f"viewer/data/{aid}.json written (asset not in catalog.json yet)")
    return sc

if __name__ == "__main__":
    main(sys.argv[1:])

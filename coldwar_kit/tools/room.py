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
        self.zone = None           # light zone of the instance's lights ('living' unless set)
        self.light_group = None    # toggle group of its lights (default: LIGHT_GROUP by asset)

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
    # (the cased opening to the dining room is closed: the south door is the room's only door)
    WN, L = wall_run("Wall_N", ["Wall_100", 0.35, "Wall_Window_200", 0.9, "Wall_100", "Wall_050"], (-0.15, 4.5), (1, 0), 0)
    assert abs(L - 5.75) < 1e-6
    # ---- west wall (layout x = 0, room face east): yaw 90, local +X runs north; corners closed by the S/N runs
    wall_run("Wall_W", ["Wall_200", "Wall_200", "Wall_050"], (0.0, 0.0), (0, 1), 90)
    # ---- east wall (layout x = 5.5, room face west): yaw -90, local +X runs south, from the NE outer corner (4.65) to -0.15,
    # then on as the hallway's east wall to its SE outer corner (-13.75): one run, so the plaster continues through.
    # It stops at the hallway's south wall back plane (-13.6): the waiting room's north run covers the hall's SE outer corner.
    _, L = wall_run("Wall_E", ["Wall_200", "Wall_200", 0.8] + ["Wall_200"] * 6 + ["Wall_100", "Wall_025", "Wall_010", "Wall_010"], (5.5, 4.65), (0, -1), -90)
    assert abs(L - 18.25) < 1e-6
    # ---- hallway (x 4.0-5.5, y -0.15 .. -13.6) behind the south door.  Its west wall stops at y -3.45: from -3.6 to
    # -13.6 the whole west side is open to the range (Room_RangeHall), whose north wall end closes -3.45 .. -3.6.
    wall_run("Hall_W", ["Wall_200", "Wall_100", 0.3], (HALL_X0, RANGE_Y1 + WALL_T), (0, 1), 90)
    # hallway south end: one door piece (1.5 m = the hall's width) into the waiting room
    HS, _ = wall_run("Hall_S", ["Wall_Door_150"], (5.5, HALL_Y0), (-1, 0), 180)
    # ---- waiting room (interior x 4.0-7.5, y -17.75 .. -13.75) south of the hallway.  North: the hall door piece's back face
    # (x 4.0-5.5) and Wait_N (5.5-7.5, covering the hall's SE outer corner, so Wall_E's open end sits on its back face).
    # East covers both outer corners, south runs east -> west with the exit door at its west end, west covers the SW corner
    # and stops under the range's south wall (whose exterior face is outside the room: the room starts at x 4.0).
    wall_run("Wait_N", ["Wall_200"], (5.5, WAIT_Y1), (1, 0), 0)
    _, L = wall_run("Wait_E", ["Wall_200", "Wall_200", 0.3], (WAIT_X1, HALL_Y0), (0, -1), -90); assert abs(L - 4.3) < 1e-6
    WSx, L = wall_run("Wait_S", ["Wall_200", "Wall_Door_150"], (WAIT_X1, WAIT_Y0), (-1, 0), 180); assert abs(L - 3.5) < 1e-6
    _, L = wall_run("Wait_W", ["Wall_200", "Wall_100", "Wall_050", "Wall_025"] + ["Wall_010"] * 4, (WAIT_X0, WAIT_Y0 - WALL_T), (0, 1), 90)
    assert abs(L - 4.15) < 1e-6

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
    set_leaf_state(leaf)
    # ---- hall -> waiting room door (x 4.2-5.3): hinge WEST, swings south into the waiting room, so the open leaf stands
    # along the waiting room's west wall.  The door piece belongs to the hall's run (yaw 180, room face north); the frame
    # and leaf work in the waiting room's frame: origin on the waiting-room face (y -13.75) at the piece's east end,
    # yaw 180 (local +X west, hinge jamb 1.273 -> x 4.227) and mirrored S(1, 1, -1) so local +Z (stop / swing side) is south.
    add("DoorFrame_W", "DoorFrame_110", L2W(5.5, WAIT_Y1), 180, s=(1, 1, -1), kind="arch", support=HS[0].name,
        notes="Hall door: mirrored (scale z -1) on yaw 180 so the hinge jamb is west and the stop faces the waiting room (swings south). "
              "Origin = the hall door piece's east end on its waiting-room face.")
    leaf = add("Door_W_Leaf", "Door_110_Leaf", L2W(5.5 - 1.273, WAIT_Y1), 180, s=(1, 1, -1), kind="arch", support="DoorFrame_W",
               notes="Hinge axis at (1.273, 0, 0) of the mirrored frame space (layout x 4.227); rotate the root about +Y (positive = into the waiting room).")
    leaf.group = "door_waiting"; set_leaf_state(leaf)
    # ---- exit door (south wall x 4.2-5.3): the door piece's own frame (yaw 180, room face north), unmirrored: the kit
    # hinge jamb (local 1.273) lands west (x 4.227), the stop faces the room, the leaf swings in against the west wall.
    add("DoorFrame_X", "DoorFrame_110", L2W(5.5, WAIT_Y0), 180, kind="arch", support=piece(WSx, "Wall_Door_150"),
        notes="Exit door to the yard: same origin and transform as its Wall_Door_150 (hinge west, in-swing).")
    leaf = add("Door_X_Leaf", "Door_110_Leaf", L2W(5.5 - 1.273, WAIT_Y0), 180, kind="arch", support="DoorFrame_X",
               notes="Exterior door leaf: hinge axis at frame (1.273, 0, 0) = layout x 4.227; positive root rotation swings it in (north). Closed by default.")
    leaf.group = "door_exit"; set_leaf_state(leaf)

    # ---- floor: Floor_Oak_200 tiles yawed 90 so the 57 mm strips run east-west (the long axis).
    # Bands across the strips (layout y) are 2 m; each band gets its own UV shift (v any, u a whole number
    # of strips) so neighbouring bands never repeat, and strip edges stay aligned across band seams.
    bands = [(-0.15, 2.0), (1.85, 2.0), (3.85, 2.0), (5.85, 0.8)]
    shift = {0: (0 / 35, 0.000), 1: (11 / 35, 0.437), 2: (23 / 35, 0.811), 3: (5 / 35, 0.263)}
    xsplit = [(0.0, 2.0), (2.0, 1.5), (3.5, 2.0)]
    for b, (y0, sy) in enumerate(bands):
        for (x0, sx) in xsplit:
            yy0, yy1 = y0, y0 + sy
            yy1 = min(yy1, 4.65)                       # living room + the north wall footprint
            if yy1 <= yy0 + 1e-6: continue
            syy = yy1 - yy0
            it = add(f"Floor_{b}_{int(round(x0 * 10)):02d}", "Floor_Oak_200", L2W(x0, yy0), 90, s=(syy / 2, 1, sx / 2), kind="arch", support=None)
            du, dv = shift[b]
            it.uv = {"mode": "floor_bands", "tile": 2.0, "band_y0": y0, "du": du, "dv": dv}
            it.mat_over["uv_transform"] = {"scale": [round(syy / 2, 5), round(sx / 2, 5)], "offset": [round((yy0 - y0) / 2 + du, 5), round(x0 / 2 + dv, 5)],
                                           "note": "u across the strips (layout y), v along them (layout x); whole-strip u shift per band"}
    # ---- hallway floor: the same oak, strips still east-west (one floor laid through the house), 2 m bands running south
    hb = [(-13.75, 1.6)] + [(-12.15 + 2 * k, 2.0) for k in range(6)]
    hshift = [(17 / 35, 0.152), (29 / 35, 0.618), (8 / 35, 0.344), (20 / 35, 0.905), (2 / 35, 0.471), (26 / 35, 0.077), (14 / 35, 0.733)]
    for b, (y0, sy) in enumerate(hb):
        x0, sx = HALL_X0, 5.5 - HALL_X0
        it = add(f"Floor_H{b}", "Floor_Oak_200", L2W(x0, y0), 90, s=(sy / 2, 1, sx / 2), kind="arch", support=None)
        du, dv = hshift[b]
        it.uv = {"mode": "floor_bands", "tile": 2.0, "band_y0": y0, "du": du, "dv": dv}
        it.mat_over["uv_transform"] = {"scale": [round(sy / 2, 5), round(sx / 2, 5)], "offset": [round(du, 5), round(x0 / 2 + dv, 5)],
                                       "note": "u across the strips (layout y), v along them (layout x); whole-strip u shift per band"}
    # ---- waiting room floor: the same oak and strip direction, two more bands south of the hall's (the southern one runs
    # on under the south wall to its outer face, so the exit door's threshold is oak too)
    wb = [(-15.75, 2.0), (WAIT_Y0 - WALL_T, 2.15)]
    wshift = [(31 / 35, 0.559), (11 / 35, 0.213)]
    for b, (y0, sy) in enumerate(wb):
        for (x0, sx) in ((WAIT_X0, 2.0), (WAIT_X0 + 2.0, WAIT_X1 - WAIT_X0 - 2.0)):
            it = add(f"Floor_W{b}_{int(round(x0 * 10)):02d}", "Floor_Oak_200", L2W(x0, y0), 90, s=(sy / 2, 1, sx / 2), kind="arch", support=None)
            du, dv = wshift[b]
            it.uv = {"mode": "floor_bands", "tile": 2.0, "band_y0": y0, "du": du, "dv": dv}
            it.mat_over["uv_transform"] = {"scale": [round(sy / 2, 5), round(sx / 2, 5)], "offset": [round(du, 5), round(x0 / 2 + dv, 5)],
                                           "note": "u across the strips (layout y), v along them (layout x); whole-strip u shift per band"}
    # ---- ceiling: Ceiling_200 at 2.8 (faces down), world-continuous plaster UVs
    for (x0, sx) in xsplit:
        for (y0, sy) in [(-0.15, 2.0), (1.85, 2.0), (3.85, 2.8)]:
            yy1 = min(y0 + sy, 4.65)
            syy = yy1 - y0
            if syy <= 1e-6: continue
            # tile covers world x [ox, ox+2 sx'], z [oz, oz+2 sz'] with yaw 0: oz = -(y0 + syy)
            it = add(f"Ceiling_{int(round(x0 * 10)):02d}_{int(round((y0 + .15) * 10)):02d}", "Ceiling_200", (x0, CEIL, -(y0 + syy)), 0,
                     s=(sx / 2, 1, syy / 2), kind="arch", support=None)
            it.uv = {"mode": "world_box", "tile": 1.0}
            it.mat_over["uv_transform"] = {"scale": [sx / 2, syy / 2], "offset": [x0, -(y0 + syy)]}
    # hallway ceiling (x 4.0-5.5, y -13.6 .. -0.15)
    for (y0, syy) in [(HALL_Y0, 1.45)] + [(-12.15 + 2 * k, 2.0) for k in range(6)]:
        x0, sx = HALL_X0, 5.5 - HALL_X0
        it = add(f"Ceiling_H{int(round(-y0 * 100)):04d}", "Ceiling_200", (x0, CEIL, -(y0 + syy)), 0, s=(sx / 2, 1, syy / 2), kind="arch", support=None)
        it.uv = {"mode": "world_box", "tile": 1.0}
        it.mat_over["uv_transform"] = {"scale": [sx / 2, syy / 2], "offset": [x0, -(y0 + syy)]}
    # waiting room ceiling (x 4.0-7.5, y -17.75 .. -13.75)
    for (x0, sx) in ((WAIT_X0, 2.0), (WAIT_X0 + 2.0, WAIT_X1 - WAIT_X0 - 2.0)):
        for (y0, syy) in ((WAIT_Y0, 2.0), (WAIT_Y0 + 2.0, 2.0)):
            it = add(f"Ceiling_W{int(round(x0 * 10)):02d}_{int(round(-y0 * 100)):04d}", "Ceiling_200", (x0, CEIL, -(y0 + syy)), 0,
                     s=(sx / 2, 1, syy / 2), kind="arch", support=None)
            it.uv = {"mode": "world_box", "tile": 1.0}
            it.mat_over["uv_transform"] = {"scale": [sx / 2, syy / 2], "offset": [x0, -(y0 + syy)]}


# ---------------------------------------------------------------- trim (baseboard + crown), cut to length
TRIM_UV_PER_M = 1 / 0.12

# hallway + range frame (layout): hall x 4.0-5.5 from the south wall's back face (-0.15) to -13.6; the range opens off
# its west side between y -3.6 and -13.6 (block walls 0.15 thick outside that), back wall face at x -22.0.
HALL_X0, HALL_Y0 = 4.0, -13.6
# waiting room (interior) south of the hallway: windowless, door to the hall (north wall x 4.2-5.3), exit door (south wall x 4.2-5.3)
WAIT_X0, WAIT_X1, WAIT_Y0, WAIT_Y1 = 4.0, 7.5, -17.75, -13.75
RANGE_X0, RANGE_Y0, RANGE_Y1, RANGE_H = -22.0, -13.6, -3.6, 3.6
DOOR_OPEN_DEG = 88.0
# door leaves: instance -> (toggle, open angle).  Hall door and exit door open to 88 deg as well (parallel to the waiting
# room's west wall, 0.2 m off it: the jamb return).
DOORS = {"Door_S_Leaf": ("door", DOOR_OPEN_DEG), "Door_W_Leaf": ("door_waiting", DOOR_OPEN_DEG), "Door_X_Leaf": ("door_exit", DOOR_OPEN_DEG)}

def leaf_rotation(leaf, state):
    return yaw_quat(DOORS[leaf][1]) if state == "open" else [0, 0, 0, 1]

def set_leaf_state(leaf):
    """Root node_state of a door leaf from its toggle's default, so the merged LOD0 / collider match the default."""
    tg, _ = DOORS[leaf.name]
    if DEFAULTS[tg] == "open": leaf.node_states["Door_110_Leaf"] = {"rotation": leaf_rotation(leaf.name, "open")}
    else: leaf.node_states.pop("Door_110_Leaf", None)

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
        # north (room side south): one run, the cased opening is closed
        ("Base_N", (0.0, 4.5), (5.5, 4.5), (0, -1), (True, True)),
        # east (room side west): full, both corners mitred
        ("Base_E", (5.5, 0.0), (5.5, 4.5), (-1, 0), (True, True)),
        # west: SW corner .. hearth south end; built-in north side .. NW corner
        ("Base_W_1", (0.0, 0.0), (0.0, 0.2), (1, 0), (True, False)),
        ("Base_W_2", (0.0, 4.3), (0.0, 4.5), (1, 0), (False, True)),
        # hallway: north end either side of the door casing, the east wall, the south end, and the west wall
        # from the door corner to the range opening (square end at the plaster jamb, y -3.6)
        ("Base_H_N1", (HALL_X0, -0.15), (4.23, -0.15), (0, -1), (True, False)),
        ("Base_H_N2", (5.47, -0.15), (5.5, -0.15), (0, -1), (False, True)),
        ("Base_H_E", (5.5, -0.15), (5.5, HALL_Y0), (-1, 0), (True, True)),
        # hall south end: either side of the waiting-room door casing (outer edges x 4.13 / 5.37); square at the range jamb (4.0)
        ("Base_H_S1", (HALL_X0, HALL_Y0), (4.13, HALL_Y0), (0, 1), (False, False)),
        ("Base_H_S2", (5.37, HALL_Y0), (5.5, HALL_Y0), (0, 1), (False, True)),
        # waiting room: north either side of the hall door casing, south either side of the exit door casing, east and west full
        ("Base_Wt_N1", (WAIT_X0, WAIT_Y1), (4.13, WAIT_Y1), (0, -1), (True, False)),
        ("Base_Wt_N2", (5.37, WAIT_Y1), (WAIT_X1, WAIT_Y1), (0, -1), (False, True)),
        ("Base_Wt_E", (WAIT_X1, WAIT_Y1), (WAIT_X1, WAIT_Y0), (-1, 0), (True, True)),
        ("Base_Wt_S1", (WAIT_X0, WAIT_Y0), (4.13, WAIT_Y0), (0, 1), (True, False)),
        ("Base_Wt_S2", (5.37, WAIT_Y0), (WAIT_X1, WAIT_Y0), (0, 1), (False, True)),
        ("Base_Wt_W", (WAIT_X0, WAIT_Y0), (WAIT_X0, WAIT_Y1), (1, 0), (True, True)),
        ("Base_H_W", (HALL_X0, RANGE_Y1), (HALL_X0, -0.15), (1, 0), (False, True)),
    ]
    for nm, a, b, rs, mt in runs_b: trim(nm, "Baseboard_100", a, b, rs, mt)
    # Crown: full runs with inside mitres; west wall stops square against the stone chimney breast sides.
    runs_c = [
        ("Crown_S", (0.0, 0.0), (5.5, 0.0), (0, 1), (True, True)),
        ("Crown_N", (0.0, 4.5), (5.5, 4.5), (0, -1), (True, True)),
        ("Crown_E", (5.5, 0.0), (5.5, 4.5), (-1, 0), (True, True)),
        ("Crown_W_1", (0.0, 0.0), (0.0, 0.6), (1, 0), (True, False)),
        ("Crown_W_2", (0.0, 2.3), (0.0, 4.5), (1, 0), (False, True)),
        ("Crown_H_N", (HALL_X0, -0.15), (5.5, -0.15), (0, -1), (True, True)),
        ("Crown_H_E", (5.5, -0.15), (5.5, HALL_Y0), (-1, 0), (True, True)),
        ("Crown_H_S", (HALL_X0, HALL_Y0), (5.5, HALL_Y0), (0, 1), (False, True)),
        ("Crown_H_W", (HALL_X0, RANGE_Y1), (HALL_X0, -0.15), (1, 0), (False, True)),
        ("Crown_Wt_N", (WAIT_X0, WAIT_Y1), (WAIT_X1, WAIT_Y1), (0, -1), (True, True)),
        ("Crown_Wt_E", (WAIT_X1, WAIT_Y1), (WAIT_X1, WAIT_Y0), (-1, 0), (True, True)),
        ("Crown_Wt_S", (WAIT_X0, WAIT_Y0), (WAIT_X1, WAIT_Y0), (0, 1), (True, True)),
        ("Crown_Wt_W", (WAIT_X0, WAIT_Y0), (WAIT_X0, WAIT_Y1), (1, 0), (True, True)),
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
    # (the hi-fi -- turntable, receiver, speakers, record -- moved to the waiting room's credenza: see build_waiting)
    niche_refill()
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
    addL("LightSwitch_Hall", "LightSwitch", 4.13, -0.15, 0, 0, kind="device", support="wall",
         notes="Hallway side of the south wall, latch side of the door: hall globes + range lights (toggle 'range').")
    for nm, (x, y, yaw), note in OUTLETS:
        addL(nm, "Outlet", x, y, 0, yaw, kind="device", support="wall", notes=note)
    addL("Thermostat", "Thermostat", 5.5, 3.75, 0, -90, kind="device", support="wall", notes="Interior (east) wall, centre 1.50 m, clear of the gallery and the door swing.")
    addL("HVAC_Register", "HVAC_Register", 5.5, 0.75, 0, -90, kind="device", support="wall", notes="High sidewall supply, centre 2.30 m, above the open door (leaf top 2.178).")

    # ---------------- cat
    addL("CatBowl", "CatBowl", CAT_POS[0], CAT_POS[1], 0, CAT_POS[2], kind="prop", support="floor", group="cat",
         notes="Pet corner in the NE corner, against the east wall, out of the walking path.")
    for st in CAT_STATES:
        it = addL(f"Cat_{st}", st, CAT_POS[0], CAT_POS[1], 0, CAT_POS[2], kind="prop", support="CatBowl", group="cat",
                  notes="Fill state at the CatBowl transform (toggle 'cat').")
        it.default = (st == CAT_DEFAULT)
        it.lod_link = "CatBowl"                 # same LOD switch distances as the bowl (kit: kibble seated exactly at every LOD)


def niche_refill():
    """TV niche (deck top 0.625, 0.48 m clear either side of the TV) after the hi-fi moved to the waiting room: a run of
    hardcovers against the south side panel with the last one leaning, an ochre bowl beside them; on the north side a
    small stack of magazines and two books lying flat.  All in MediaBuiltin space (local +x = north)."""
    deck = ["MediaBuiltin"]
    x = -0.80 + 0.002
    prev = None
    for a in ("Book_D", "Book_B", "Book_A"):
        w = float(CAT[a]["size_m"][0]); x += w / 2
        it = add_rel(f"Niche_{a}", a, "MediaBuiltin", (x, 0.625, 0.195), kind="prop"); rest(it, deck)
        x += w / 2 + 0.0015; prev = it.name
    # the last book leans on the run: tilted about its spine axis toward the books, pushed against them, dropped onto the deck
    lc = add_rel("Niche_Book_C_Lean", "Book_C", "MediaBuiltin", (x + 0.05, 0.64, 0.19), q=axis_quat((0, 0, 1), 16), kind="prop")
    side = BY["MediaBuiltin"].M[:3, :3] @ np.array([-1.0, 0, 0])
    lean(lc, deck + [prev], side)
    bw = add_rel("Niche_Bowl", "Bowl", "MediaBuiltin", (-0.50, 0.625, 0.03), kind="prop"); rest(bw, deck)
    # north side: two books lying flat (largest under), magazines beside them, slightly askew
    for k, (a, yaw, dx, dz) in enumerate((("Book_D", 3, 0.0, 0.0), ("Book_B", -4, 0.01, 0.012))):
        it = add_rel(f"Niche_Flat_{a}", a, "MediaBuiltin", (0.68, 0.70 + 0.04 * k, 0.0), q=qmul(yaw_quat(90 + yaw), axis_quat((0, 0, 1), 90)), kind="prop")
        P, _ = world_tris(it); c = (P.min(0) + P.max(0)) / 2
        tgt = BY["MediaBuiltin"].M @ np.array([0.68 + dx, 0, dz, 1.0])
        it.t = it.t + np.array([tgt[0] - c[0], 0, tgt[2] - c[2]])
        rest(it, deck + (["Niche_Flat_Book_D"] if k else []), lift=0.06)
    for k, yaw in enumerate((2, -3)):
        it = add_rel(f"Niche_Magazine_{k}", "Magazine", "MediaBuiltin", (0.447 + 0.004 * k, 0.65 + 0.01 * k, 0.03 - 0.008 * k), yaw=yaw, kind="prop")
        rest(it, deck + ([f"Niche_Magazine_{k - 1}"] if k else []))


# =========================================================================== waiting room furnishing
# A 1961 guest waiting room: walnut hi-fi credenza centred on the east wall (the focal point: straight across the room from
# the walk between the doors), starburst clock over it, table lamps on round side tables either side; two lounge chairs facing
# each other over a coffee table with the day's magazines; smoking stand by the north chair; coat tree and rubber plant on the
# west wall between the two doors (both leaves open against that wall), framed prints over the north chair.
CRED_Y = (WAIT_Y0 + WAIT_Y1) / 2
CRED_GAP = 0.07                 # credenza case back 70 mm off the wall: room for the receiver's plug in the outlet behind it
WAIT_CHAIR_X = 6.15
WAIT_SIDE = {"N": (7.17, -14.22), "S": (7.17, -17.28)}
WAIT_OUTLETS = [("Outlet_Wt_N", (6.95, WAIT_Y1, 0), "North wall behind the NE side table: its lamp (switched half, LightSwitch_Wait)."),
                ("Outlet_Wt_S", (6.95, WAIT_Y0, 180), "South wall behind the SE side table: its lamp (switched half, LightSwitch_Wait)."),
                ("Outlet_Wt_E", (WAIT_X1, CRED_Y - 0.10, -90), "East wall behind the credenza: the receiver (turntable on the receiver's switched AC outlet)."),
                ("Outlet_Wt_W", (WAIT_X0, -15.75, 90), "West wall between the doors: free (floor polisher).")]
CLOCK_Z = 1.72

def have(a): return a in CAT

def build_waiting():
    floor = ["floor"]
    # ---- wall devices
    addL("LightSwitch_Wait", "LightSwitch", 5.47, WAIT_Y1, 0, 0, kind="device", support="wall",
         notes="Waiting room side of the hall door, latch side (hinge west): ceiling fixture + the switched outlet halves (table lamps).")
    for nm, (x, y, yaw), note in WAIT_OUTLETS:
        addL(nm, "Outlet", x, y, 0, yaw, kind="device", support="wall", notes=note)
    addL("HVAC_Register_Wt", "HVAC_Register", WAIT_X0, -15.70, 0, 90, kind="device", support="wall",
         notes="High sidewall supply on the west wall between the doors, centre 2.30 m, over the coat tree and the plant.")
    # ---- rug (a 6 x 9 ft cut of the kit's carved-wool rug: scaled 0.62 / 0.66) under the coffee table and the chairs' front legs
    rug = addL("Rug_Wt", "Rug_9x12", WAIT_CHAIR_X, CRED_Y, 0, 0, s=(0.62, 1, 0.66), kind="soft", support="floor",
               notes="6 x 9 ft rug (kit 9 x 12 scaled 0.62 x 0.66, pile height unchanged), long axis north-south between the chairs.")
    # ---- seating: lounge chairs facing each other across the coffee table, backs 3 cm off the baseboards
    zb = float(-CAT["LoungeChair"]["bounds_min"][2]); off = 0.018 + 0.03
    for nm, y, yaw in (("Wait_ChairN", WAIT_Y1 - off - zb, 0), ("Wait_ChairS", WAIT_Y0 + off + zb, 180)):
        c = addL(nm, "LoungeChair", WAIT_CHAIR_X, y, 0.0, yaw, kind="furniture", notes="Front legs stand in the rug pile; rear legs on the oak.")
        c.zone = "waiting"; rest(c, floor)
    ct = addL("Wait_CoffeeTable", "CoffeeTable", WAIT_CHAIR_X, CRED_Y, 0.0, 90, kind="furniture", notes="Long axis north-south between the chairs.")
    rest(ct, ["Rug_Wt"])
    for k, (dy, yaw) in enumerate(((-0.38, -86), (-0.36, -97), (-0.40, -79))):
        it = addL(f"Wait_Magazine_{k}", "Magazine", WAIT_CHAIR_X + 0.03 * (k - 1), CRED_Y + dy + 0.0 * k, 0.45, yaw, kind="prop",
                  notes="The day's magazines, fanned at the south end of the coffee table.")
        rest(it, ["Wait_CoffeeTable"] + [f"Wait_Magazine_{j}" for j in range(k)])
    bw = addL("Wait_Bowl", "Bowl", WAIT_CHAIR_X - 0.02, CRED_Y + 0.33, 0.45, 0, kind="prop", notes="Candy dish at the north end."); rest(bw, ["Wait_CoffeeTable"])
    cs = addL("Wait_Coasters", "Coasters_Set", WAIT_CHAIR_X + 0.12, CRED_Y + 0.05, 0.45, 25, kind="prop"); rest(cs, ["Wait_CoffeeTable"])
    # ---- side tables + lamps either side of the credenza (lamp backs = cord exits toward their outlets)
    for k, (key, lamp) in enumerate((("N", "TableLamp_Ochre"), ("S", "TableLamp_Teal"))):
        x, y = WAIT_SIDE[key]
        st = addL(f"Wait_Side{key}", "SideTable", x, y, 0.0, 180 if key == "N" else 0, kind="furniture"); rest(st, floor)
        ox, oy = WAIT_OUTLETS[k][1][:2]
        yaw = math.degrees(math.atan2(-(ox - x), (oy - y)))
        lp = addL(f"Wait_Lamp{key}", lamp, x, y, 0.60, yaw, kind="lighting", group="waiting",
                  notes="Side-table lamp; cord exits toward its outlet (kit cord hidden, room-dressed cord in Room_Cords).")
        lp.node_states["Cord"] = {"visible": False}; lp.zone = "waiting"; lp.light_group = "waiting"; rest(lp, [st.name])
    # ---- west wall between the doors: rubber plant, coat tree
    pl = addL("Wait_RubberPlant", "RubberPlant_Stand", 4.42, -15.12, 0, 35, kind="decor"); rest(pl, floor)
    if have("CoatTree"):
        ctr = addL("Wait_CoatTree", "CoatTree", 4.40, -16.25, 0, 75, kind="furniture",
                   notes="West wall just inside the exit door (guests arrive from the yard), clear of both leaves' swing; hat hook toward the room.")
        rest(ctr, floor)
    if have("SmokingStand"):
        ss = addL("Wait_SmokingStand", "SmokingStand", 5.42, -14.30, 0, 30, kind="furniture", notes="Beside the north chair, on the walk side.")
        rest(ss, floor)
    # (the two framed prints over the chairs are part of Room_WaitingRoom: prints the living room's gallery does not use)
    # ---- the hi-fi: credenza on the east wall, the living room's components on it, starburst clock above
    if have("HiFi_Credenza"):
        cr = addL("HiFi_Credenza", "HiFi_Credenza", WAIT_X1 - CRED_GAP - 0.225, CRED_Y, 0, -90, kind="furniture",
                  notes="Centred on the east wall, case back 70 mm off the wall (the receiver's plug sits in the outlet behind it); the hi-fi on its top.")
        rest(cr, floor)
        top = float(CAT["HiFi_Credenza"]["bounds_max"][1])
        rp = add_rel("RecordPlayer", "RecordPlayer", "HiFi_Credenza", (-0.235, top + 0.02, 0.01), kind="electronics")
        rest(rp, ["HiFi_Credenza"])
        rx = add_rel("Receiver", "HiFi_TubeReceiver", "HiFi_Credenza", (0.235, top + 0.02, 0.02), kind="electronics", group="hifi")
        rx.zone = "waiting"; rest(rx, ["HiFi_Credenza"])
        for k, (x, ty) in enumerate(((-0.68, 8), (0.68, -8))):
            sp = add_rel(f"Speaker_{'LR'[k]}", "Speaker_Bookshelf", "HiFi_Credenza", (x, top + 0.02, 0.0), yaw=ty, kind="electronics",
                         notes="On the credenza ends, toed in toward the chairs (left channel north).")
            rest(sp, ["HiFi_Credenza"])
        # 'now playing' jacket standing on the top behind the turntable, leaning back against the wall
        lean_deg = 15.0
        sl = add_rel("RecordSleeve", "RecordSleeve", "HiFi_Credenza", (-0.215, top + 0.17, -0.205), q=axis_quat((1, 0, 0), 90 - lean_deg), kind="prop",
                     notes="Standing on the credenza top behind the turntable, leaning on the wall.")
        wall = [w.name for w in INST if w.name.startswith("Wait_E_")]
        back = BY["HiFi_Credenza"].M[:3, :3] @ np.array([0, 0, -1.0])
        for _ in range(6):
            settle(sl, ["HiFi_Credenza"], (0, -1, 0), lift=.03)
            settle(sl, wall, back, lift=.03)
        settle(sl, ["HiFi_Credenza"], (0, -1, 0), lift=.03); sl.support = ["HiFi_Credenza"]
    if have("WallClock_Starburst"):
        addL("WallClock", "WallClock_Starburst", WAIT_X1, CRED_Y, CLOCK_Z, -90, kind="decor", support="wall",
             notes="Starburst clock centred over the credenza, centre 1.72 m.")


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
           ("Outlet_N", (3.95, 4.5, 0), "North wall, east end: free (vacuum cleaner / radio)."),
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
    # ---- waiting room table lamps: authored edge wrap + drop (as the living room's side-table lamp), floor run to the
    # switched (top) half of the wall outlet behind each side table
    for key, outlet in (("N", "Outlet_Wt_N"), ("S", "Outlet_Wt_S")):
        it = BY[f"Wait_Lamp{key}"]; E, H = 0.25, 0.58
        ctrl0 = HL.table_cord_ctrl(re, ye, H, E, -1)
        pts = to_world(it, ctrl0[:len(ctrl0) - 6]); last = pts[-1]
        o = BY[outlet]; nrm = o.M[:3, :3] @ np.array([0, 0, 1.0]); w = o.t + nrm * 0.15
        fp = floor_path([(last[0], -last[2]), (w[0], -w[2])], r)
        up, plug = plug_run(outlet, True, fp[-1], drop_side=0.012)
        meshes.append(tag_node(cord_tube(pts + fp[1:] + up), f"Cord_{it.name}"))
        meshes += [tag_node(m, f"Cord_{it.name}") for m in plug + [grommet(it, ye, re)]]
    if "HiFi_Credenza" in BY: meshes += hifi_cords(HL, r, cord_tube)
    # a cord resting on the floor flattens a little: no vertex may dip below the floor / rug surface
    # (the smoothed tube overshoots by ~1 mm where it bends from a drop onto the floor)
    for m in meshes:
        P = np.asarray(m.P, float)
        low = P[:, 1] < 0.06
        if low.any():
            h = floor_height(P[low][:, [0, 2]]); y = P[low, 1]; P[np.nonzero(low)[0], 1] = np.maximum(y, h)
            m.P = P
    return meshes

def hifi_cords(HL, r, cord_tube):
    """The hi-fi's wiring on and behind the credenza (credenza space C: top surface y 0.62, back edge z -0.23, wall at
    z -(CRED_GAP + 0.225)): receiver AC cord over the back edge and down the gap into the outlet's top receptacle;
    zip-cord speaker leads from each speaker's binding posts along the back of the top to the receiver's screw
    terminals; the turntable's shielded phono lead to the receiver's PHONO jacks and its AC cord to the receiver's
    switched convenience outlet."""
    from core import tube, lathe, T, Rx, D
    from assets import put
    C = BY["HiFi_Credenza"]; TOP = 0.62; ZE = -0.23; ZW = -(CRED_GAP + 0.225)
    def at(inst, p): return (BY[inst].M @ np.array([*p, 1.0]))[:3]
    def inC(inst, p):                                    # point of an instance (its local frame) in credenza space
        w = at(inst, p); return (np.linalg.inv(C.M) @ np.array([*w, 1.0]))[:3]
    def W(pts): return [(C.M @ np.array([*p, 1.0]))[:3] for p in pts]
    out = []
    zb_rx = -0.165                                         # receiver back panel (local z)
    def jack(inst, p, n_local=(0, 0, -1.0), rr=0.0042, L=0.012, mat="M_El_BrassBrushed"):
        """Short strain-relief / plug shell where a lead enters a back panel."""
        R = BY[inst].M[:3, :3]; d = R @ np.asarray(n_local, float); d /= np.linalg.norm(d)
        return _lathe_at([(0.0, 0.0), (rr, 0.0), (rr, L * 0.7), (rr * 0.7, L), (0.0, L)], 10, mat, at(inst, p), d, sharp=50)
    # receiver AC cord: out of the back panel low left, down onto the top, back over the rear edge, down to the outlet
    a = inC("Receiver", (-0.135, 0.030, zb_rx - 0.012)); y0 = TOP + r
    ms, end, nrm, side = outlet_plug("Outlet_Wt_E", True, HL)
    e = (np.linalg.inv(C.M) @ np.array([*end, 1.0]))[:3]          # cord end at the plug, in C
    ctrl = [a, a + (0, -0.010, -0.010), (a[0], y0 + 0.004, a[2] - 0.028), (a[0] - 0.01, y0, ZE + 0.03), (a[0] - 0.012, y0, ZE + 0.008)]
    for k in (0, 30, 60, 90):
        ctrl.append((a[0] - 0.012, TOP + r * math.cos(D(k)) - 0.0, ZE - r * math.sin(D(k))))
    ctrl += [(a[0] - 0.012, TOP - 0.06, ZE - r - 0.004), (e[0] + 0.01, TOP - 0.16, (ZE + ZW) / 2), (e[0] + 0.004, e[1] + 0.09, e[2] + 0.012),
             (e[0], e[1] + 0.035, e[2] + 0.006), (e[0], e[1] + 0.008, e[2] + 0.001), tuple(e)]
    out.append(tag_node(cord_tube(W(ctrl)), "Cord_Receiver_AC"))
    out += [tag_node(m, "Cord_Receiver_AC") for m in ms + [jack("Receiver", (-0.135, 0.030, zb_rx), rr=0.0045, mat="M_PlasticBlack")]]
    # speaker leads: binding posts (speaker local x +-0.012, y 0.088, z -0.13) -> along the back of the top (z -0.188,
    # in front of the record jacket's foot) -> receiver screw terminals (local x 0.10 / 0.155, y 0.045)
    zr = -0.190
    for spk, tx in (("Speaker_L", 0.100), ("Speaker_R", 0.155)):
        p0 = inC(spk, (0.0, 0.088, -0.134)); t = inC("Receiver", (tx, 0.045, zb_rx - 0.004))
        sx = 1.0 if p0[0] < t[0] else -1.0
        ctrl = [p0, p0 + (0, -0.02, -0.012), (p0[0], y0 + 0.01, p0[2] - 0.035), (p0[0] + 0.02 * sx, y0, zr + 0.004), (p0[0] + 0.07 * sx, y0, zr),
                (t[0] - 0.12 * sx, y0, zr - 0.002), (t[0] - 0.04 * sx, y0, zr + 0.006), (t[0] - 0.008 * sx, y0 + 0.008, t[2] - 0.02),
                (t[0], t[1] - 0.012, t[2] - 0.012), tuple(t)]
        out.append(tag_node(cord_tube(W(ctrl)), f"Cord_{spk}"))
        for dx in (-0.012, 0.012):                       # spade ends under the posts' knurled nuts
            out.append(tag_node(jack(spk, (dx, 0.088, -0.131), rr=0.0028, L=0.006, mat="M_Brass"), f"Cord_{spk}"))
        out.append(tag_node(jack("Receiver", (tx, 0.045, zb_rx), rr=0.003, L=0.006, mat="M_Brass"), f"Cord_{spk}"))
    # turntable: shielded phono lead (round, black) and AC cord, from the plinth back to the receiver's back panel
    for nm, tt_p, rx_p, rad, mat in (("Cord_Phono", (0.120, 0.045, -0.172), (-0.050, 0.060, zb_rx - 0.006), 0.0024, "M_PlasticBlack"),
                                     ("Cord_Turntable_AC", (0.165, 0.030, -0.172), (-0.175, 0.055, zb_rx - 0.010), r, None)):
        p0 = inC("RecordPlayer", tt_p); t = inC("Receiver", rx_p)
        ctrl = [p0, p0 + (0, -0.012, -0.010), (p0[0], y0 + 0.003 + rad, p0[2] - 0.022), ((p0[0] + t[0]) / 2, y0 - r + rad, zr + 0.012),
                (t[0] - 0.015, y0 - r + rad + 0.002, t[2] - 0.02), (t[0], t[1] - 0.012, t[2] - 0.01), tuple(t)]
        if mat:
            from assets import chaikin
            pts = HL.simplify_path(chaikin(np.array(W(ctrl)), 4), 5.0, .06)
            out.append(tag_node(tube(pts, rad, 8, mat, caps=(False, False)), nm))
        else:
            out.append(tag_node(cord_tube(W(ctrl)), nm))
        out.append(tag_node(jack("RecordPlayer", (tt_p[0], tt_p[1], -0.170), rr=rad + 0.0015, L=0.010, mat="M_PlasticBlack"), nm))
        out.append(tag_node(jack("Receiver", (rx_p[0], rx_p[1], zb_rx), rr=rad + 0.0025 if mat else 0.009, L=0.014 if mat else 0.010,
                                 mat="M_El_BrassBrushed" if mat else "M_LampCord"), nm))
    return out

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
    names = ["M_LampBulbOff", "M_LinenShade", "M_LinenShadeLit", "M_BulbOn", "M_El_DialOff", "M_El_DialLit", "M_El_CRTOn", "M_El_CRTOff",
             "M_RangeHall_MilkGlass", "M_RangeHall_MilkGlassLit"]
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


# =========================================================================== hallway range (room-only asset Room_RangeHall)
# A 1962 private indoor range off the hallway: the hall's west wall is gone from y -3.6 to -13.6 and the range runs
# 26 m west.  Everything here is authored in world space (the instance sits at the origin); materials from ext/rangehall.py.
RANGE_T, RANGE_TOP, GRADE = 0.15, 3.75, -0.25
RANGE_RAW_LIGHTS = []
WAINSCOT = 6 * 8 * 0.0254                    # six block courses (1.219 m): the green wainscot ends on a bed joint
FIRING_X = 3.77                              # firing line (stripe centre), 0.23 m inside the range
TRAP_TOE, TRAP_LO, TRAP_HI = -20.3, 1.25, 1.55   # escalator bullet trap: lower plate toe, throat at the back wall
LANES = 8
LANE_W = (RANGE_Y1 - RANGE_Y0) / LANES       # 1.25 m
def lane_y(k): return RANGE_Y1 - LANE_W * (k + 0.5)
RLM_X = (1.5, -4.5, -10.5, -16.5)
RLM_ROWS = (RANGE_Y1 - 2.5, RANGE_Y0 + 2.5)
RLM_BULB_Z = 3.04
FLOOD_X, FLOOD_Z = -14.5, 3.38
FLOOD_AIM_X = -20.0                          # floods aim just behind the 25 yd line so the cones also wash the trap
# 15 and 7 yd target floods: same PAR38 cans, one per lamp row (each row sits over the middle of its four lanes), on
# boxes in the row runs east of and above their line; the RLMs hang above / behind those lines and leave the faces dark.
# (x, lumens, inner, outer deg): the 15 yd cans sit 4.5 m east of their line (as the 25 yd cans do); the 7 yd cans go
# west of the first RLMs (x 1.5), whose shades would sit in their beams, so they are closer (3.5 m) and wider.
FLOOD_LINE = {15: (-5.4, 1700, 22, 38), 7: (0.9, 1400, 28, 42)}
FLOOD_LINE_Z = 3.40                          # pivot 0.2 m under the tiles: the shortest swivel stud the tilted yoke clears
FLOOD_LINE_AIM_Z = 1.2                       # beam axis through the middle of the target faces
HALL_GLOBES = (-3.3, -6.8, -10.3)
HALL_GLOBE_DROP = 0.9                         # light point well below the flush globe (no shadows): stands in for the
                                             # light the walls bounce onto the ceiling, which grazing light alone leaves dark
HALL_GLOBE_LM = 900
YD = 0.9144
TARGET_LINES = {25: FIRING_X - 25 * YD, 15: FIRING_X - 15 * YD, 7: FIRING_X - 7 * YD}

def _W(x, y, z): return np.array([x, z, -y], float)

def rquad(o, du, dv, mat, n, uv_axes=None):
    """Rectangle o, o+du, o+du+dv, o+dv in layout xyz, facing layout normal n.  UVs are metric and world-continuous:
    the projection of each corner on the face's two axes (uv_axes, default du/dv directions)."""
    from core import Mesh, fix_winding
    o, du, dv, n = (np.asarray(v, float) for v in (o, du, dv, n))
    C = [o, o + du, o + du + dv, o + dv]
    a, b = uv_axes if uv_axes is not None else (du / np.linalg.norm(du), dv / np.linalg.norm(dv))
    UV = [(float(np.dot(c, a)), float(np.dot(c, b))) for c in C]
    m = Mesh([_W(*c) for c in C], np.tile(_W(*n), (4, 1)), UV, [(0, 1, 2), (0, 2, 3)], mat)
    return fix_winding(m)

def wall_face(x0, y0, x1, y1, z0, z1, n, split=None, lower="M_RangeHall_BlockLower", upper="M_RangeHall_Block"):
    """Vertical face from (x0,y0) to (x1,y1), z0..z1, facing layout normal n (2D); u along the face, v = z.
    split: z where the lower (wainscot) material ends."""
    d = np.array([x1 - x0, y1 - y0, 0.0]); L = np.linalg.norm(d); a = d / L
    out = []
    zs = [(z0, z1, upper)] if split is None else [(z0, split, lower), (split, z1, upper)]
    for za, zb, mat in zs:
        out.append(rquad((x0, y0, za), d, (0, 0, zb - za), mat, (n[0], n[1], 0), (a, np.array([0, 0, 1.0]))))
    return out

def hbox(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box hull in layout coordinates -> world-space Mesh (for write_colliders)."""
    from core import Mesh
    P = np.array([_W(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    I = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return Mesh(P, np.zeros_like(P), np.zeros((8, 2)), I, "COL")

def prism(xz, y0, y1):
    """Convex prism hull: a CCW (x, z) section extruded along layout y (the trap wedges)."""
    from core import Mesh, fix_winding
    n = len(xz); P = np.array([_W(x, y, z) for y in (y0, y1) for x, z in xz])
    c = P.mean(0); I = []
    for k in range(1, n - 1): I += [(0, k, k + 1), (n, n + k, n + k + 1)]
    for k in range(n): a, b = k, (k + 1) % n; I += [(a, b, n + b), (a, n + b, n + a)]
    m = Mesh(P, np.zeros_like(P), np.zeros((len(P), 2)), I, "COL")
    t = P[m.I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); out = ((t.mean(1) - c) * fn).sum(1) < 0
    m.I[out] = m.I[out][:, ::-1]
    return m

# ---------------------------------------------------------------- 1962 lighting installation
# Surface-run 1/2 in EMT on the acoustic tile: one run per lamp row (box to box), a cross run between the two
# east-end boxes, and a home run along the firing-line side to a 6 x 6 x 4 in pull box on the header, where the
# circuit goes concealed into the hall ceiling and down to LightSwitch_Hall.  Every RLM hangs from a 4 in octagon
# box (round cover, cast ball-aligner canopy, 1/2 in rigid stem); each target flood sits on a box in its row on a
# swivel stud and steel yoke, fed by a short loop of 3/8 in flexible steel conduit.
EMT_R = 0.0179 / 2                  # 1/2 in EMT, 17.9 mm OD
RMC_R = 0.0213 / 2                  # 1/2 in rigid steel conduit / nipple, 21.3 mm OD (pendant stems, flood studs)
EMT_ZC = RANGE_H - 0.022            # conduit centreline: 13 mm clear of the tiles on the straps' clamp-backs
EMT_BEND_R = 0.105                  # 1/2 in hand-bender centreline radius (4 1/8 in)
EMT_STICK = 3.05                    # 10 ft sticks: a set-screw coupling every 3.05 m
OCT_AF, OCT_D = 0.102, 0.054        # 4 in octagon box, 2 1/8 in deep
COVER_R, COVER_T = 0.058, 0.003
Z_COVER = RANGE_H - OCT_D - COVER_T  # underside of the box covers (3.543)
PULL_W, PULL_D = 0.152, 0.102       # 6 x 6 x 4 in screw-cover pull box on the header's range face
PULL_Y, PULL_ZTOP = RANGE_Y1 - 0.40, 3.40
HOME_X = HALL_X0 - RANGE_T - PULL_D / 2   # home run drops into the pull box top: 3.799
GALV, CASTAL, BOXEN, WIRE = "M_RangeHall_Galv", "M_RangeHall_CastAl", "M_RangeHall_BoxEnamel", "M_Range_Steel"

def _unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)

def _frame(p, ydir, xhint=None):
    """4x4 placing a lathe: local +Y -> world ydir, origin at world p."""
    y = _unit(ydir)
    h = np.array([0, 1.0, 0]) if xhint is None else np.asarray(xhint, float)
    if abs(np.dot(h, y)) > 0.95: h = np.array([1.0, 0, 0]) if abs(y[0]) < 0.9 else np.array([0, 0, 1.0])
    x = _unit(np.cross(h, y)); z = np.cross(x, y)
    M = np.eye(4); M[:3, :3] = np.c_[x, y, z]; M[:3, 3] = p
    return M

def _lathe_at(prof, seg, mat, p, ydir=(0, 1.0, 0), sharp=40, xhint=None):
    from core import lathe
    return lathe(prof, seg, mat, sharp=sharp).xf(_frame(np.asarray(p, float), ydir, xhint))

def _prism_w(poly, z0, z1, mat, top=False, bottom=True):
    """Vertical prism over a CCW layout polygon from z0 to z1: flat-shaded sides, bottom (and top) cap."""
    from core import Mesh, fix_winding
    P, N, UV, I = [], [], [], []
    n = len(poly); per = 0.0
    for k in range(n):
        a = np.asarray(poly[k], float); b = np.asarray(poly[(k + 1) % n], float); e = b - a; L = np.linalg.norm(e)
        nn = np.array([e[1], -e[0]]) / L
        base = len(P)
        for pt, u in ((a, per), (b, per + L)):
            for z in (z0, z1):
                P.append(_W(pt[0], pt[1], z)); N.append(_W(nn[0], nn[1], 0)); UV.append((u, z))
        I += [(base, base + 2, base + 3), (base, base + 3, base + 1)]
        per += L
    for z, s, on in ((z0, -1, bottom), (z1, 1, top)):
        if not on: continue
        base = len(P)
        for pt in poly: P.append(_W(pt[0], pt[1], z)); N.append(_W(0, 0, s)); UV.append((pt[0], pt[1]))
        I += [(base, base + k, base + k + 1) for k in range(1, n - 1)]
    return fix_winding(Mesh(P, N, UV, I, mat))

def _rect(c, u, hu, v0, v1):
    """CCW layout rectangle: centre line point c, axis u (unit 2D), +-hu along u, v0..v1 along rot90(u)."""
    c, u = np.asarray(c, float), np.asarray(u, float); v = np.array([-u[1], u[0]])
    return [c - u * hu + v * v0, c + u * hu + v * v0, c + u * hu + v * v1, c - u * hu + v * v1]

def _screw_head(p, out_dir, r=0.0042, h=0.0022, mat=CASTAL, seg=8):
    """Pan / round screw head on a surface at world p, dome pointing along out_dir."""
    return _lathe_at([(r, 0.0), (r, h * 0.35), (r * 0.65, h * 0.85), (0.0, h)], seg, mat, p, out_dir, sharp=60)

def oct_box(cx, cy):
    """Surface-mounted 4 in octagon box (black enamel) with a round blank-centre fixture cover and two cover screws."""
    R = OCT_AF / 2 / math.cos(math.pi / 8)
    poly = [(cx + R * math.cos(math.pi / 8 + k * math.pi / 4), cy + R * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    out = [_prism_w(poly, RANGE_H - OCT_D, RANGE_H, BOXEN)]
    cov = [(0.0, 0.0), (COVER_R - 0.0025, 0.0), (COVER_R, 0.0012), (COVER_R, COVER_T)]
    out.append(_lathe_at(cov, 24, BOXEN, _W(cx, cy, Z_COVER), sharp=50))
    for s in (-1, 1):                       # cover screws into the box ears (on the diagonal, clear of the knockouts)
        out.append(_screw_head(_W(cx + s * 0.034, cy + s * 0.034, Z_COVER), (0, -1.0, 0), mat=WIRE))
    return out

def oct_wall(cx, cy, d):
    """Point on the octagon box's flat facing layout direction d (unit axis), at conduit height."""
    return _W(cx + d[0] * OCT_AF / 2, cy + d[1] * OCT_AF / 2, EMT_ZC)

def emt_connector(p, d):
    """1/2 in EMT set-screw connector into a box knockout at world p, body along world d (out of the box)."""
    d = _unit(d)
    nut = [(0.0, 0.0), (0.0158, 0.0), (0.0158, 0.003), (0.0, 0.003)]
    body = [(0.0, 0.003), (0.0125, 0.003), (0.0125, 0.011), (0.0115, 0.0125), (0.0115, 0.028), (0.0104, 0.031), (EMT_R + 0.0004, 0.031)]
    out = [_lathe_at(nut, 6, GALV, p, d, sharp=50), _lathe_at(body, 12, GALV, p, d, sharp=50)]
    sd = np.array([0, -1.0, 0]) if abs(d[1]) < 0.9 else _unit(_W(-1, 0, 0))     # set screw faces down (or into the range)
    sd = _unit(sd - d * np.dot(sd, d))
    out.append(_lathe_at([(0.0, 0.0), (0.0033, 0.0), (0.0033, 0.004), (0.0, 0.004)], 8, GALV, p + d * 0.020 + sd * 0.0110, sd, sharp=50))
    return out

def emt_coupling(p, d):
    d = _unit(d)
    prof = [(EMT_R, -0.021), (0.0111, -0.021), (0.0118, -0.019), (0.0118, 0.019), (0.0111, 0.021), (EMT_R, 0.021)]
    out = [_lathe_at(prof, 12, GALV, p, d, sharp=50)]
    sd = np.array([0, -1.0, 0]); sd = _unit(sd - d * np.dot(sd, d))
    for s in (-0.010, 0.010):
        out.append(_lathe_at([(0.0, 0.0), (0.0033, 0.0), (0.0033, 0.0035), (0.0, 0.0035)], 8, GALV, p + d * s + sd * 0.0114, sd, sharp=50))
    return out

def emt_strap(p, d):
    """One-hole strap on a clamp-back at world p (conduit axis point), conduit along horizontal world d."""
    from core import tube
    u = _unit(d); up = np.array([0, 1.0, 0]); v = np.cross(up, u)        # v: horizontal, foot side
    t = 0.0016; rb = EMT_R + t / 2; zt = EMT_R - t / 2                    # band centre radius, foot height over the axis
    pts = [v * 0.040 + up * zt, v * 0.018 + up * zt]
    for k in range(17):
        a = math.radians(60 - 300 * k / 16)
        pts.append(v * rb * math.cos(a) + up * rb * math.sin(a))
    shape = [(-0.008, -t / 2), (0.008, -t / 2), (0.008, t / 2), (-0.008, t / 2)]
    out = [tube([p + q for q in pts], 1.0, mat=GALV, caps=(True, True), shape=shape)]
    # clamp-back spacer between the conduit and the tile; the strap foot is screwed through it
    c = np.array([p[0], -p[2]]); u2 = np.array([u[0], -u[2]])
    out.append(_prism_w(_rect(c, u2, 0.0125, -0.016, 0.044), EMT_ZC + EMT_R, RANGE_H, GALV))
    out.append(_screw_head(p + v * 0.031 + up * (zt - t / 2), -up, mat=GALV))
    return out

def _fillet_path(C, R=EMT_BEND_R, n=9):
    """Corner polyline (world) -> swept path with radius-R bends; pieces [(kind, s0, s1, p0, dir)] for fittings."""
    C = [np.asarray(c, float) for c in C]
    pts = [C[0]]; pieces = []; cur = C[0]; s = 0.0
    for i in range(1, len(C) - 1):
        a = _unit(C[i] - C[i - 1]); b = _unit(C[i + 1] - C[i])
        t_in = C[i] - a * R; O = t_in + b * R
        L = np.linalg.norm(t_in - cur); pieces.append(("S", s, s + L, cur, a)); s += L
        for k in range(n + 1):
            th = math.pi / 2 * k / n; pts.append(O - b * R * math.cos(th) + a * R * math.sin(th))
        pieces.append(("A", s, s + math.pi / 2 * R, None, None)); s += math.pi / 2 * R
        cur = C[i] + b * R
    a = _unit(C[-1] - cur); L = np.linalg.norm(C[-1] - cur)
    pieces.append(("S", s, s + L, cur, a)); pts.append(C[-1])
    return np.array(pts), pieces

def emt_run(C, conn=(True, True)):
    """1/2 in EMT from a box knockout through 90 deg bends to another: connectors, conduit, couplings, straps."""
    from core import tube
    C = [np.asarray(c, float) for c in C]; out = []
    d0 = _unit(C[1] - C[0]); d1 = _unit(C[-1] - C[-2])
    if conn[0]: out += emt_connector(C[0], d0)
    if conn[1]: out += emt_connector(C[-1], -d1)
    C[0] = C[0] + d0 * 0.016; C[-1] = C[-1] - d1 * 0.016          # conduit ends seat inside the connector glands
    path, pieces = _fillet_path(C)
    out.append(tube(path, EMT_R, 10, GALV, caps=(False, False)))
    total = pieces[-1][2]
    def at(s):
        for kind, s0, s1, p0, dd in pieces:
            if kind == "S" and s0 <= s <= s1: return p0 + dd * (s - s0), dd
        return None, None
    def straight_of(s):
        for pc in pieces:
            if pc[0] == "S" and pc[1] - 1e-9 <= s <= pc[2] + 1e-9: return pc
    couplings = []
    s = EMT_STICK
    while s < total - 0.35:
        pc = straight_of(s)
        if pc is None or s > pc[2] - 0.08:                          # never on a bend: pull back onto the straight before it
            prev = [q for q in pieces if q[0] == "S" and q[2] <= s + 1e-9]
            s = prev[-1][2] - 0.08 if prev else s
        p, dd = at(s)
        if p is not None: couplings.append(s); out += emt_coupling(p, dd)
        s += EMT_STICK
    for i, (kind, s0, s1, p0, dd) in enumerate(pieces):           # one-hole straps: ~0.25 m off boxes, <= 1.8 m apart
        if kind != "S" or abs(dd[1]) > 0.5: continue
        e0 = 0.25 if i == 0 else 0.12; e1 = 0.25 if i == len(pieces) - 1 else 0.12
        span = (s1 - e1) - (s0 + e0)
        if span < 0: continue
        n = max(1, int(math.ceil(span / 1.8)) + 1) if span > 0.3 else 1
        ss = [s0 + e0 + span * k / (n - 1) for k in range(n)] if n > 1 else [(s0 + s1) / 2]
        for sk in ss:
            for c in couplings:
                if abs(sk - c) < 0.08: sk = c + (0.09 if sk >= c else -0.09)
            out += emt_strap(p0 + dd * (sk - s0), dd)
    return out

def pull_box():
    """6 x 6 x 4 in pull box on the header's range face at its north end (black enamel, screw cover)."""
    xb = HALL_X0 - RANGE_T; z0 = PULL_ZTOP - PULL_W
    out = [_prism_w(_rect((xb - PULL_D / 2, PULL_Y), (1, 0), PULL_D / 2, -PULL_W / 2, PULL_W / 2), z0, PULL_ZTOP, BOXEN, top=True)]
    cw = PULL_W / 2 + 0.004
    out.append(_prism_w(_rect((xb - PULL_D - 0.002, PULL_Y), (1, 0), 0.002, -cw, cw), z0 - 0.004, PULL_ZTOP + 0.004, BOXEN, top=True))
    for sy in (-1, 1):
        for sz in (-1, 1):
            out.append(_screw_head(_W(xb - PULL_D - 0.004, PULL_Y + sy * 0.060, z0 + PULL_W / 2 + sz * 0.060), _W(-1, 0, 0), mat=WIRE))
    return out

def rlm_shade(cx, cy, bulb_z):
    """18 in porcelain-enamel RLM dome under a 4 in octagon box: cast ball-aligner canopy on the box cover, 1/2 in rigid
    stem, cast-aluminium socket housing with set-screw collar, PS30 lamp, wire lamp guard clamped to the rim."""
    from core import lathe, Prof, tube
    rim = bulb_z - 0.035                    # shade rim height (bulb tip hangs ~4 cm below it)
    o = Prof(0.232, 0.0).line(0.229, 0.006).bez((0.215, 0.05), (0.17, 0.12), (0.085, 0.158), 6).line(0.05, 0.172).line(0.046, 0.18).pts()
    i = [(r - 0.003, y + 0.002) for r, y in reversed(o)]
    i[-1] = o[0]                            # inner and outer skins meet at the rolled rim
    house = (Prof(0.0, 0.176).line(0.054, 0.176).line(0.054, 0.185).line(0.045, 0.19).line(0.044, 0.25)
             .bez((0.044, 0.262), (0.034, 0.27), (0.024, 0.272), 3).line(0.0215, 0.274).line(0.0215, 0.298).line(0.014, 0.300).line(RMC_R, 0.300).pts())
    glass = Prof(0.0, -0.075).bez((0.03, -0.075), (0.062, -0.05), (0.062, -0.005), 5).bez((0.062, 0.04), (0.03, 0.07), (0.02, 0.1), 4).line(0.017, 0.13).line(0.0, 0.13).pts()
    M = np.eye(4); M[:3, 3] = _W(cx, cy, rim)
    parts = [lathe(o, 32, "M_RangeHall_Enamel", sharp=50), lathe(i, 32, "M_RangeHall_EnamelIn", sharp=50),
             lathe(house, 16, CASTAL, sharp=40)]
    bulb = lathe(glass, 16, "M_BulbOn", sharp=60)
    bulb.P[:, 1] += 0.035                          # glass centre ~ at bulb_z
    out = [p.xf(M) for p in parts] + [bulb.xf(M)]
    # set screw in the housing collar, locking the stem
    out.append(_lathe_at([(0.0, 0.0), (0.0034, 0.0), (0.0034, 0.005), (0.0, 0.005)], 8, WIRE, _W(cx + 0.020, cy, rim + 0.287), _W(1, 0, 0), sharp=50))
    # ball-aligner canopy under the box cover, ball peeking out of its throat, rigid stem down to the collar
    can = Prof(0.0158, -0.040).line(0.0158, -0.045).line(0.024, -0.045).bez((0.036, -0.045), (0.044, -0.03), (0.044, -0.012), 4).line(0.045, 0.0).pts()
    out.append(_lathe_at(can, 20, CASTAL, _W(cx, cy, Z_COVER), sharp=50))
    ball = [(0.019 * math.sin(math.pi * k / 8), -0.019 * math.cos(math.pi * k / 8)) for k in range(9)]
    zb = Z_COVER - 0.030
    out.append(_lathe_at(ball, 12, CASTAL, _W(cx, cy, zb), sharp=80))
    out.append(_lathe_at([(RMC_R, 0.0), (RMC_R, zb - (rim + 0.296))], 12, GALV, _W(cx, cy, rim + 0.296), sharp=50))
    # wire guard: rim ring (4 screw clamps), mid and bottom rings, 8 meridians
    gw = 0.0016
    def gpt(t):                                    # meridian profile (r, dz under the rim), cubic bezier
        P0, P1, P2, P3 = np.array([0.2255, -0.007]), np.array([0.2255, -0.060]), np.array([0.150, -0.102]), np.array([0.055, -0.102])
        u = 1 - t; return u ** 3 * P0 + 3 * u * u * t * P1 + 3 * u * t * t * P2 + t ** 3 * P3
    for tt in (0.0, 0.5, 1.0):
        r, dz = gpt(tt); ring = [_W(cx + r * math.cos(a), cy + r * math.sin(a), rim + dz) for a in np.linspace(0, 2 * math.pi, 33)]
        out.append(tube(ring, gw, 5, WIRE, caps=(False, False)))
    for k in range(8):
        a = math.pi / 8 + k * math.pi / 4; ca, sa = math.cos(a), math.sin(a)
        mer = [_W(cx + r * ca, cy + r * sa, rim + dz) for r, dz in (gpt(t) for t in np.linspace(0, 1, 9))]
        out.append(tube(mer, gw, 5, WIRE, caps=(False, True)))
    for k in range(4):                             # rim clamps: a bent tab over the rolled rim, its screw
        a = k * math.pi / 2; ca, sa = math.cos(a), math.sin(a)
        c = np.array([cx + 0.229 * ca, cy + 0.229 * sa]); u2 = np.array([-sa, ca])
        out.append(_prism_w(_rect(c, u2, 0.006, -0.009, 0.011), rim - 0.011, rim + 0.009, WIRE, top=True))
        out.append(_screw_head(_W(cx + 0.2375 * ca, cy + 0.2375 * sa, rim - 0.001), _W(ca, sa, 0), r=0.0032, mat=WIRE))
    return out, _W(cx, cy, rim + 0.035)

def flood_can(px, py, pz, aim):
    """PAR38 target flood: green enamel hood (white inside), cast-aluminium back cap and lamp holder, lamp face set
    back in the hood; trunnion lugs in a steel yoke on a swivel stud under the box cover; 3/8 in flex to the back."""
    from core import lathe, tube
    piv = _W(px, py, pz)
    d = _unit(_W(*aim) - piv)
    y = -d                                        # lathe axis +Y points back from the lens
    x = _unit(np.cross([0, 1.0, 0], y)); z = np.cross(x, y)
    M = np.eye(4); M[:3, :3] = np.c_[x, y, z]; M[:3, 3] = piv
    hood_o = [(0.0765, -0.088), (0.0805, -0.088), (0.0805, -0.084), (0.0805, 0.060)]
    hood_i = [(0.0765, -0.046), (0.0765, -0.088)]
    cap = [(0.074, 0.055), (0.0835, 0.055), (0.0835, 0.066), (0.078, 0.072), (0.062, 0.090), (0.038, 0.102), (0.024, 0.106),
           (0.0225, 0.108), (0.0225, 0.124), (0.016, 0.126), (0.016, 0.136), (0.0, 0.136)]
    ring = [(0.0603, -0.0468), (0.0700, -0.0462), (0.0766, -0.0452)]   # lamp retaining ring (dished: a flat ring seen edge-on leaks through the hood in the viewer)
    lens = [(0.0, -0.0525), (0.025, -0.0518), (0.045, -0.0495), (0.0605, -0.0465)]
    can = [lathe(hood_o, 32, "M_RangeHall_Enamel", sharp=40), lathe(hood_i, 32, "M_RangeHall_EnamelIn", sharp=40),
           lathe(cap, 24, CASTAL, sharp=40), lathe(ring, 32, CASTAL, sharp=40), lathe(lens, 24, "M_BulbOn", sharp=60)]
    parts = [p.xf(M) for p in can]
    for s in (-1, 1):                              # trunnion lugs cast on the hood sides, wing-bolt knobs outside the yoke
        parts.append(_lathe_at([(0.0, 0.0), (0.0125, 0.0), (0.0125, 0.0875 - 0.074), (0.0, 0.0875 - 0.074)], 12, CASTAL, piv + x * s * 0.074, x * s, sharp=50))
        parts.append(_lathe_at([(0.0, 0.0), (0.0145, 0.0), (0.0155, 0.003), (0.0155, 0.008), (0.010, 0.012), (0.0, 0.012)], 12, WIRE,
                               piv + x * s * 0.0935, x * s, sharp=50))
    # yoke bridge height: just clear of the tilted hood under the bar
    V = np.vstack([p.P for p in parts[:3]]); rel = V - piv
    under = np.abs(rel @ np.cross(x, [0, 1.0, 0])) < 0.02
    hb = float(rel[under, 1].max()) + 0.008
    up = np.array([0, 1.0, 0]); ya, rr = 0.0905, 0.016
    path = [piv + x * ya - up * 0.014, piv + x * ya + up * (hb - rr)]
    for k in range(1, 7):
        th = math.pi / 2 * k / 6; path.append(piv + x * (ya - rr + rr * math.cos(th)) + up * (hb - rr + rr * math.sin(th)))
    path += [piv - x * (ya - rr) + up * hb]
    for k in range(1, 7):
        th = math.pi / 2 * k / 6; path.append(piv - x * (ya - rr + rr * math.sin(th)) + up * (hb - rr + rr * math.cos(th)))
    path.append(piv - x * ya - up * 0.014)
    bar = [(-0.003, -0.0125), (0.003, -0.0125), (0.003, 0.0125), (-0.003, 0.0125)]
    parts.append(tube(path, 1.0, mat=WIRE, caps=(True, True), shape=bar))
    # swivel stud: hex locknut on the bridge, 1/2 in nipple, cast swivel hub under the box cover
    top = piv + up * (hb + 0.003)
    parts.append(_lathe_at([(0.0, 0.0), (0.016, 0.0), (0.016, 0.007), (0.0, 0.007)], 6, GALV, top, up, sharp=50))
    parts.append(_lathe_at([(RMC_R, 0.0), (RMC_R, Z_COVER - 0.018 - top[1] + 0.002)], 12, GALV, top + up * 0.006, up, sharp=50))
    hub = [(0.0, 0.0), (0.016, 0.0), (0.0175, 0.003), (0.0175, 0.012), (0.024, 0.016), (0.024, 0.018)]
    parts.append(_lathe_at(hub, 16, CASTAL, np.array([piv[0], Z_COVER - 0.018, piv[2]]), up, sharp=50))
    # 3/8 in flexible steel conduit: squeeze connector on the cover (east of the stud), loop down into the back gland
    S = _W(px + 0.040, py, Z_COVER)
    parts.append(_lathe_at([(0.0, 0.0), (0.0135, 0.0), (0.0135, 0.004), (0.0105, 0.005), (0.0105, 0.020), (0.0, 0.020)], 10, GALV, S, -up, sharp=50))
    parts.append(_lathe_at([(0.0, 0.0), (0.0105, 0.0), (0.0105, 0.016), (0.0, 0.016)], 10, GALV, piv + y * 0.134, y, sharp=50))
    A = S - up * 0.018; G = piv + y * 0.146
    c1 = A - up * 0.07; c2 = G + y * 0.09
    L = 0.3; n = 120
    fp = []
    for k in range(n + 1):
        t = k / n; u = 1 - t
        fp.append(u ** 3 * A + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t ** 3 * G)
    fp = np.array(fp); sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fp, axis=0), axis=1))]
    rad = 0.0071 + 0.0006 * np.cos(2 * math.pi * sl / 0.0065)
    parts.append(tube(fp, rad, 8, GALV, caps=(False, False)))
    return parts, piv + d * 0.095, d

def hall_globe(cx, cy):
    """Flush-mount milk-glass ceiling globe: stepped enamel fixture pan with a beaded lip seating the globe, held by
    a centre rod and a knurled nickel cap nut with a ball finial (hallway ceiling 2.8 m)."""
    from core import lathe, Prof
    pan = Prof(0.0, -0.012).line(0.118, -0.012).line(0.128, -0.026).line(0.134, -0.0265).line(0.137, -0.022).line(0.137, -0.016) \
        .line(0.146, -0.008).line(0.150, -0.003).line(0.150, 0.0).pts()
    dome = [(0.0, -0.13), (0.06, -0.122), (0.1, -0.09), (0.118, -0.045), (0.124, -0.024), (0.124, -0.015), (0.0, -0.015)]
    nut = [(0.0, -0.1435), (0.006, -0.1435), (0.0105, -0.140), (0.0105, -0.131), (0.013, -0.129), (0.013, -0.126), (0.0, -0.126)]
    fin = [(0.0055 * math.sin(math.pi * k / 6), -0.149 - 0.0055 * math.cos(math.pi * k / 6)) for k in range(7)]
    M = np.eye(4); M[:3, 3] = _W(cx, cy, CEIL)
    return [lathe(pan, 32, "M_RangeHall_EnamelIn", sharp=40).xf(M), lathe(dome, 32, "M_RangeHall_MilkGlassLit", sharp=60).xf(M),
            lathe(nut, 16, "M_RangeHall_Nickel", sharp=40).xf(M), lathe(fin, 10, "M_RangeHall_Nickel", sharp=80).xf(M)], \
        _W(cx, cy, CEIL - HALL_GLOBE_DROP)

def range_wiring():
    """Boxes on the ceiling, row runs, the cross run, the home run to the pull box on the header."""
    out = []
    xs = sorted(set(RLM_X) | {FLOOD_X} | {v[0] for v in FLOOD_LINE.values()}, reverse=True)          # east -> west
    for yy in RLM_ROWS:
        for xx in xs: out += oct_box(xx, yy)
        for xa, xb in zip(xs[:-1], xs[1:]):
            out += emt_run([oct_wall(xa, yy, (-1, 0)), oct_wall(xb, yy, (1, 0))])
    yn, ys = max(RLM_ROWS), min(RLM_ROWS); xe = xs[0]
    out += emt_run([oct_wall(xe, ys, (0, 1)), oct_wall(xe, yn, (0, -1))])                    # cross run between the rows
    out += emt_run([oct_wall(xe, yn, (1, 0)), _W(HOME_X, yn, EMT_ZC), _W(HOME_X, PULL_Y, EMT_ZC), _W(HOME_X, PULL_Y, PULL_ZTOP)])
    out += pull_box()
    return out

def build_rangehall():
    """Meshes, collider hulls and lights of Room_RangeHall (world space)."""
    X0, X1, Y0, Y1, H, T = RANGE_X0, HALL_X0, RANGE_Y0, RANGE_Y1, RANGE_H, RANGE_T
    XJ = X1 - T                                     # 3.85: hall west wall back plane = opening jamb line
    M = []
    # block walls, interior (wainscot green under cream); the 0.15 m jamb strips at the opening are hall plaster
    M += wall_face(X0, Y1, XJ, Y1, 0, RANGE_TOP, (0, -1), WAINSCOT)            # north wall, faces south
    M += wall_face(XJ, Y0, X0, Y0, 0, RANGE_TOP, (0, 1), WAINSCOT)             # south wall, faces north
    M += wall_face(X0, Y0, X0, Y1, 0, RANGE_TOP, (1, 0), None, upper="M_RangeHall_Throat")   # back wall: only its throat strip shows
    M += wall_face(XJ, Y1, X1, Y1, 0, CEIL, (0, -1), None, upper="M_Plaster")  # jambs
    M += wall_face(X1, Y0, XJ, Y0, 0, CEIL, (0, 1), None, upper="M_Plaster")
    M += wall_face(X1, Y1, X1, Y1 + T, 0, CEIL, (1, 0), None, upper="M_Plaster")    # north wall end = hall wall y -3.6..-3.45
    # header over the opening (hall ceiling 2.8 -> range ceiling 3.6)
    M.append(rquad((XJ, Y0, CEIL), (0, Y1 - Y0, 0), (T, 0, 0), "M_Plaster", (0, 0, -1)))
    M.append(rquad((XJ, Y0, CEIL), (0, Y1 - Y0, 0), (0, 0, H - CEIL), "M_Plaster", (-1, 0, 0), (np.array([0, -1.0, 0]), np.array([0, 0, 1.0]))))
    M.append(rquad((XJ, Y0, H), (0, Y1 - Y0, 0), (T, 0, 0), "M_Plaster", (0, 0, 1)))
    # exterior (stucco-painted block), wall tops, footing under the hall's west wall
    M += wall_face(X0 - T, Y1 + T, XJ, Y1 + T, GRADE, RANGE_TOP, (0, 1), None, upper="M_Plaster")
    M += wall_face(X1, Y0 - T, X0 - T, Y0 - T, GRADE, RANGE_TOP, (0, -1), None, upper="M_Plaster")
    M += wall_face(X0 - T, Y0 - T, X0 - T, Y1 + T, GRADE, RANGE_TOP, (-1, 0), None, upper="M_Plaster")
    M += wall_face(XJ, Y1 + T, XJ, -0.15, GRADE, 0.0, (-1, 0), None, upper="M_Plaster")
    for (xa, xb, ya, yb) in ((X0 - T, X1, Y1, Y1 + T), (X0 - T, X1, Y0 - T, Y0), (X0 - T, X0, Y0, Y1)):
        M.append(rquad((xa, ya, RANGE_TOP), (xb - xa, 0, 0), (0, yb - ya, 0), "M_Plaster", (0, 0, 1)))
    # acoustic tile ceiling (faces down; ends where the trap's upper plate meets it), slab, firing line
    M.append(rquad((TRAP_TOE, Y0, H), (XJ - TRAP_TOE, 0, 0), (0, Y1 - Y0, 0), "M_RangeHall_Acoustic", (0, 0, -1)))
    M.append(rquad((X0, Y0, 0), (X1 - X0, 0, 0), (0, Y1 - Y0, 0), "M_RangeHall_Concrete", (0, 0, 1)))
    M.append(rquad((FIRING_X - 0.05, Y0, 0.0015), (0.10, 0, 0), (0, Y1 - Y0, 0), "M_RangeHall_LinePaint", (0, 0, 1)))
    # escalator bullet trap: lower plate rises from the toe to the throat, upper plate drops from the ceiling to it
    lo = ((TRAP_TOE, Y0, 0.0), (X0, Y0, TRAP_LO)); hi = ((X0, Y0, TRAP_HI), (TRAP_TOE, Y0, H))
    for (a, b), nz in ((lo, 1), (hi, -1)):
        du = np.array(b) - np.array(a); nrm = np.cross((0, 1, 0), du) * nz
        nrm = nrm / np.linalg.norm(nrm)
        if nrm[0] < 0: nrm = -nrm
        M.append(rquad(a, du, (0, Y1 - Y0, 0), "M_RangeHall_Backstop", nrm, (du / np.linalg.norm(du), np.array([0, 1.0, 0]))))
        # lane-joint battens (plates are lane-wide sheets): 50 mm flat bar standing 12 mm proud
        for k in range(1, LANES):
            yk = Y1 - LANE_W * k
            off = nrm * 0.012
            ak = np.array([a[0], yk, a[2]])          # plate edge point on the joint line (a itself sits at y = Y0)
            M.append(rquad(ak + off + (0, -0.025, 0), du, (0, 0.05, 0), "M_RangeHall_TrapBar", nrm, (du / np.linalg.norm(du), np.array([0, 1.0, 0]))))
            for side in (-0.025, 0.025):
                M.append(rquad(ak + (0, side, 0), du, off, "M_RangeHall_TrapBar", (0, np.sign(side), 0),
                               (du / np.linalg.norm(du), nrm)))
    # toe angle: 75 mm steel angle along the floor at the trap toe
    M.append(rquad((TRAP_TOE, Y0, 0.075), (0, Y1 - Y0, 0), (0, 0, -0.075), "M_RangeHall_TrapBar", (1, 0, 0), (np.array([0, -1.0, 0]), np.array([0, 0, 1.0]))))
    M.append(rquad((TRAP_TOE, Y0, 0.075), (0, Y1 - Y0, 0), (-0.006, 0, 0), "M_RangeHall_TrapBar", (0, 0, 1)))
    # fixtures and their wiring
    lights = []
    M += range_wiring()
    for r, yy in enumerate(RLM_ROWS):
        for c, xx in enumerate(RLM_X):
            ms, p = rlm_shade(xx, yy, RLM_BULB_Z); M += ms
            lights.append(dict(name=f"Range_RLM_{r}{c}", type="point", position=p, lumens=4000, range=16.0, kelvin=2850))
    for k, yy in enumerate(RLM_ROWS):
        aim = (FLOOD_AIM_X, yy, 1.0)
        ms, p, d = flood_can(FLOOD_X, yy, FLOOD_Z, aim); M += ms
        lights.append(dict(name=f"Range_TargetFlood_{k}", type="spot", position=p, direction=d, lumens=1700, range=12.0, kelvin=2850,
                           outer=math.radians(38), inner=math.radians(22)))
    for yd, (fx, lm, inner, outer) in FLOOD_LINE.items():
        for k, yy in enumerate(RLM_ROWS):
            ms, p, d = flood_can(fx, yy, FLOOD_LINE_Z, (TARGET_LINES[yd], yy, FLOOD_LINE_AIM_Z)); M += ms
            lights.append(dict(name=f"Range_TargetFlood_{yd}yd_{k}", type="spot", position=p, direction=d, lumens=lm, range=12.0,
                               kelvin=2850, outer=math.radians(outer), inner=math.radians(inner)))
    for k, yy in enumerate(HALL_GLOBES):
        ms, p = hall_globe(4.75, yy); M += ms
        lights.append(dict(name=f"Hall_Globe_{k}", type="point", position=p, lumens=HALL_GLOBE_LM, range=8.0, kelvin=2700))
    # collider hulls (boxes; trap plates as solid wedges)
    Hh = [hbox(X0 - T, X1, Y1, Y1 + T, GRADE, RANGE_TOP), hbox(X0 - T, X1, Y0 - T, Y0, GRADE, RANGE_TOP), hbox(X0 - T, X0, Y0, Y1, GRADE, RANGE_TOP),
          hbox(X0, X1, Y0, Y1, -0.2, 0.0), hbox(X0, XJ, Y0, Y1, H, H + 0.15), hbox(XJ, X1, Y0, Y1, CEIL, H + 0.15),
          prism([(TRAP_TOE, 0.0), (X0, 0.0), (X0, TRAP_LO)], Y0, Y1), prism([(TRAP_TOE, H), (X0, TRAP_HI), (X0, H)], Y0, Y1)]
    return M, Hh, lights

def rangehall_lights(raw):
    """Light records (scene.json schema) for the range / hall fixtures."""
    out = []
    col = {2850: [1.0, 0.4145, 0.1046], 2700: [1.0, 0.3926, 0.0948]}
    for L in raw:
        o = {"name": f"RangeHall/{L['name']}", "instance": "RangeHall", "asset": "Room_RangeHall", "type": L["type"],
             "position": [round(float(v), 4) for v in L["position"]], "color": col[L["kelvin"]], "lumens": L["lumens"], "range": L["range"],
             "shadows": False, "kelvin": L["kelvin"], "parent_node": None, "source_radius_m": 0.05, "flicker": None, "shadow_near_m": None,
             "group": "range", "zone": "hall"}
        if L["type"] == "spot":
            sa = 2 * math.pi * (1 - math.cos((L["outer"] + L["inner"]) / 2))
            o["intensity_cd"] = round(L["lumens"] / sa, 3)
            o["direction"] = [round(float(v), 4) for v in L["direction"]]
            o["inner_cone_rad"] = round(L["inner"], 4); o["outer_cone_rad"] = round(L["outer"], 4)
            z = -np.asarray(L["direction"]); x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
            o["rotation_quat"] = mat_to_quat(np.c_[x, y, z])
        else:
            o["intensity_cd"] = round(L["lumens"] / (4 * math.pi), 3)
        out.append(o)
    return out

# =========================================================================== waiting room (room-only asset Room_WaitingRoom)
# Semi-flush ceiling fixture (the room's main light: no windows), the exterior foundation skirt under the room's walls
# (the yard is 0.2 m below the floor) and the concrete stoop outside the exit door.  World space, instance at the origin.
WAIT_RAW_LIGHTS = []
WAIT_FIX = ((WAIT_X0 + WAIT_X1) / 2, (WAIT_Y0 + WAIT_Y1) / 2)    # fixture centre (layout), the room's centre
PRINT_Z = 1.42                                                  # framed prints' centre height
WAIT_FIX_LM = 1700                                              # two 60 W lamps behind the glass
STOOP = (4.0, 5.5, WAIT_Y0 - WALL_T - 0.95, WAIT_Y0 - WALL_T, -0.04)   # x0, x1, y0, y1, top z: 40 mm step down from the oak sill

def saucer_fixture(cx, cy):
    """1960 semi-flush 'saucer' ceiling fixture: spun-brass canopy, short brass stem with a collar, shallow spun-brass hood
    with a rolled flange, a 16 in frosted milk-glass dish seated under the flange, a knurled brass cap nut and ball finial
    holding the dish on the centre rod.  Returns (meshes, light position)."""
    from core import lathe
    M = np.eye(4); M[:3, 3] = _W(cx, cy, CEIL)
    canopy = [(0.0, -0.034), (0.030, -0.0335), (0.054, -0.028), (0.067, -0.018), (0.072, -0.007), (0.0735, -0.002), (0.0735, 0.0)]
    stem = [(0.0, -0.090), (0.0068, -0.090), (0.0068, -0.033), (0.0, -0.033)]
    collar = [(0.0, -0.096), (0.0125, -0.096), (0.0135, -0.092), (0.0135, -0.086), (0.0105, -0.083), (0.0, -0.083)]
    hood = [(0.0, -0.1405), (0.186, -0.1405), (0.2065, -0.1405), (0.2095, -0.138), (0.2095, -0.1335), (0.205, -0.1305), (0.172, -0.1255),
            (0.120, -0.1145), (0.062, -0.1015), (0.024, -0.0935), (0.012, -0.0915), (0.0, -0.0915)]
    dish = [(0.0, -0.236), (0.045, -0.2345), (0.095, -0.229), (0.140, -0.2185), (0.176, -0.2015), (0.196, -0.180), (0.2035, -0.160),
            (0.2045, -0.149), (0.2025, -0.1415), (0.0, -0.1415)]
    nut = [(0.0, -0.2475), (0.0065, -0.2475), (0.0115, -0.2445), (0.0125, -0.2395), (0.0125, -0.2355), (0.0150, -0.2345), (0.0150, -0.2325), (0.0, -0.2325)]
    fin = [(0.0058 * math.sin(math.pi * k / 6), -0.2528 - 0.0058 * math.cos(math.pi * k / 6)) for k in range(7)]
    parts = [lathe(canopy, 32, "M_Brass", sharp=40), lathe(stem, 12, "M_Brass", sharp=40), lathe(collar, 16, "M_Brass", sharp=40),
             lathe(hood, 40, "M_Brass", sharp=35), lathe(dish, 40, "M_RangeHall_MilkGlassLit", sharp=60),
             lathe(nut, 16, "M_Brass", sharp=40), lathe(fin, 10, "M_Brass", sharp=80)]
    out = [p.xf(M) for p in parts]
    for k in range(2):                                   # canopy screws into the outlet-box bar, opposite sides
        a = math.pi / 2 + k * math.pi
        out.append(_screw_head(_W(cx + 0.046 * math.cos(a), cy + 0.046 * math.sin(a), CEIL - 0.0295), _W(0, 0, -1), r=0.0032, h=0.0018, mat="M_Brass"))
    return out, _W(cx, cy, CEIL - HALL_GLOBE_DROP)   # light point dropped below the dish like the hall globes: the dish
                                                      # throws most of its light up and out onto the ceiling, which a point
                                                      # just under it would only graze

def build_waitingroom():
    """Meshes and lights of Room_WaitingRoom (world space)."""
    M = []
    ms, p = saucer_fixture(*WAIT_FIX); M += ms
    lights = [dict(name="Wait_Ceiling", type="point", position=p, lumens=WAIT_FIX_LM, range=8.0, kelvin=2700)]
    # framed prints over the two chairs, facing each other across the room: the kit's frame (walnut / black mitred moulding,
    # glass, bevelled mat, hardboard back, sawtooth hanger on the wall plane) with art-atlas prints the living room's gallery
    # does not use, so the house has no repeated print.  Centre 1.42 m: 0.3 m clear over the chair backs.
    from ext.tabletop import frame
    from core import T as cT, Ry as cRy, chain as cchain
    Hh = []
    for (x, wy, rot, w, h, fm, tile, mb) in ((WAIT_CHAIR_X, WAIT_Y1, 0, .46, .62, "M_Walnut", 4, .06),         # north wall: leaf
                                             (WAIT_CHAIR_X, WAIT_Y0, 180, .52, .52, "M_PaintBlack", 8, .06)):  # south wall: sun on the horizon
        Mf = cchain(cT(*_W(x, wy, 0)), cRy(math.radians(rot)))
        M += [m.xf(Mf) for m in frame(w, h, 0, PRINT_Z, fm, tile, mb, 0)]
        dy = -1 if rot == 0 else 1
        Hh.append(hbox(x - w / 2, x + w / 2, *sorted((wy, wy + dy * .03)), PRINT_Z - h / 2, PRINT_Z + h / 2))
    # foundation skirt: the walls' exterior faces carried down from the floor line to grade (painted block like the range)
    xo0, xo1, yo0, yo1 = WAIT_X0 - WALL_T, WAIT_X1 + WALL_T, WAIT_Y0 - WALL_T, HALL_Y0
    M += wall_face(xo1, yo0, xo0, yo0, GRADE, 0.0, (0, -1), None, upper="M_Plaster")          # south
    M += wall_face(xo1, yo1, xo1, yo0, GRADE, 0.0, (1, 0), None, upper="M_Plaster")           # east
    M += wall_face(xo0, yo0, xo0, WAIT_Y1, GRADE, 0.0, (-1, 0), None, upper="M_Plaster")      # west (to the range's south wall)
    M += wall_face(5.5 + WALL_T, yo1, xo1, yo1, GRADE, 0.0, (0, 1), None, upper="M_Plaster")  # north, east of the hall
    # concrete stoop outside the exit door: 1.5 x 0.95 m, 40 mm under the oak sill, top and three faces down to grade
    x0, x1, y0, y1, zt = STOOP
    M.append(rquad((x0, y0, zt), (x1 - x0, 0, 0), (0, y1 - y0, 0), "M_RangeHall_Concrete", (0, 0, 1)))
    M += wall_face(x1, y0, x0, y0, GRADE, zt, (0, -1), None, upper="M_RangeHall_Concrete")
    M += wall_face(x0, y0, x0, y1, GRADE, zt, (-1, 0), None, upper="M_RangeHall_Concrete")
    M += wall_face(x1, y1, x1, y0, GRADE, zt, (1, 0), None, upper="M_RangeHall_Concrete")
    hulls = [hbox(x0, x1, y0, y1, GRADE, zt)] + Hh
    return M, hulls, lights

def waiting_lights(raw):
    out = []
    col = {2700: [1.0, 0.3926, 0.0948]}
    for L in raw:
        out.append({"name": f"WaitingRoom/{L['name']}", "instance": "WaitingRoom", "asset": "Room_WaitingRoom", "type": "point",
                    "position": [round(float(v), 4) for v in L["position"]], "color": col[L["kelvin"]], "lumens": L["lumens"], "range": L["range"],
                    "intensity_cd": round(L["lumens"] / (4 * math.pi), 3), "shadows": False, "kelvin": L["kelvin"], "parent_node": None,
                    "source_radius_m": 0.08, "flicker": None, "shadow_near_m": None, "group": "waiting", "zone": "waiting"})
    return out


TARGETS = [   # (lane 1-8, distance yd, kind): fresh = Target_OnStand_X, used = Target_Stand + Target_Cardboard_Used_X snapped on.
              # Human silhouettes are crossed out in red (no-shoot): the cat trains on other things.
    (1, 25, "fresh"), (2, 25, "used"), (3, 25, "fresh"), (4, 25, "used"), (5, 25, "fresh"), (6, 25, "used"), (7, 25, "fresh"), (8, 25, "fresh"),
    (2, 15, "used"), (6, 15, "fresh"), (7, 15, "used"), (4, 7, "used"),
]
def build_range_targets():
    rng = np.random.default_rng(1962)
    for lane, yd, kind in TARGETS:
        x, y = TARGET_LINES[yd], lane_y(lane - 1)
        yaw = 90 + float(rng.uniform(-2.5, 2.5))
        x += float(rng.uniform(-0.04, 0.04))
        tag = f"L{lane}_{yd}yd"
        note = f"Lane {lane}, {yd} yd from the firing line; faces the hallway (east)."
        if kind == "fresh":
            addL(f"Target_{tag}", "Target_OnStand_X", x, y, 0, yaw, kind="prop", support="floor", group="range", notes=note)
        else:
            addL(f"Stand_{tag}", "Target_Stand", x, y, 0, yaw, kind="prop", support="floor", group="range", notes=note)
            add_rel(f"Target_{tag}", "Target_Cardboard_Used_X", f"Stand_{tag}", (0.0, 0.082, 0.0), kind="prop", support=f"Stand_{tag}", group="range",
                    notes="Used target (holes, pasters) dropped into the stand's lath sleeves: target origin at stand space (0, 0.082, 0).")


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
DEFAULTS = {"daylight": "night", "lamps": "on", "fire": "on", "tv": "off", "hifi": "on", "curtains": "open", "door": "open",
            "cat": CAT_DEFAULT, "range": "on", "waiting": "on", "door_waiting": "open", "door_exit": "closed"}

def daylight_lights():
    """Window light for day mode: one rect area light per window (sky through the glass), plus the sun.  Not shadow casters (shadows come only from fire, pendant and reading lamp)."""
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
    return out

SUN_AZ_EL = (200.0, 38.0)
SUN_LUX = 2000.0

EXTERIOR = [
    {"name": "Exterior_Ground", "kind": "ground", "center": [-5.0, -0.20, 2.0], "size": [90, 90], "normal": [0, 1, 0],
     "look": "mown lawn, faint mowing stripes", "note": "grade 0.2 m below the finished floor"},
    {"name": "Backdrop_S", "kind": "backdrop", "center": [-5.0, 6.8, 33.0], "size": [120, 14], "normal": [0, 0, -1], "seed": 3,
     "look": "front lawn, low privet hedge at the lot line, the ranch house across the street, elms, pale afternoon sky",
     "note": "33 m south of the living room: 15 m beyond the waiting room's exit door (layout y -17.9)"},
    {"name": "Backdrop_N", "kind": "backdrop", "center": [2.75, 6.8, -14.0], "size": [60, 14], "normal": [0, 0, 1], "seed": 7,
     "look": "back yard: lawn, clothesline posts, board fence, neighbour's trees"},
]

def build_lights():
    L = []
    for it in INST:
        for o in lights_of(it):
            o["group"] = it.light_group or LIGHT_GROUP.get(it.asset, "misc")
            g = o["group"]; dflt = DEFAULTS.get(g)
            o["default_on"] = (dflt == "on") and it.default
            o["zone"] = it.zone or "living"
            L.append(o)
    L += daylight_lights()
    for o in L:
        if o["group"] == "daylight": o["default_on"] = DEFAULTS["daylight"] == "day"
        o.setdefault("zone", "living")
    for o in rangehall_lights(RANGE_RAW_LIGHTS):
        o["default_on"] = DEFAULTS["range"] == "on"; L.append(o)
    for o in waiting_lights(WAIT_RAW_LIGHTS):
        o["default_on"] = DEFAULTS["waiting"] == "on"; L.append(o)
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
    lamp_inst = [it for it in INST if it.asset in ("TableLamp_Ochre", "TableLamp_Teal", "ReadingFloorLamp") and (it.zone or "living") == "living"]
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
    door_notes = {"door": "The living room's only door (to the hallway and the range), hinge east, swings in to 88 degrees (parallel to the east wall, "
                          "clear of the HVAC register).",
                  "door_waiting": "Hallway -> waiting room door, hinge west, swings into the waiting room to 88 degrees (along its west wall).",
                  "door_exit": "Waiting room exit to the yard (south wall), hinge west, swings in to 88 degrees (along the west wall); closed by default."}
    for leaf, (tg, _) in DOORS.items():
        T[tg] = {"default": DEFAULTS[tg], "states": {st: [{"set": "node_transform", "instance": leaf, "node": "Door_110_Leaf", "rotation": leaf_rotation(leaf, st)}]
                                                     for st in ("closed", "open")},
                 "note": door_notes[tg] + " nav.dynamic_holes carries the leaf footprint for both states."}
    won, woff = [], []
    for it in INST:
        if it.zone == "waiting" and it.asset in ("TableLamp_Ochre", "TableLamp_Teal"):
            for a, b in (("M_BulbOn", "M_LampBulbOff"), ("M_LinenShadeLit", "M_LinenShade")):
                won.append({"set": "material", "instance": it.name, "from": b, "to": a}); woff.append({"set": "material", "instance": it.name, "from": a, "to": b})
    won += [{"set": "material", "instance": "WaitingRoom", "from": "M_RangeHall_MilkGlass", "to": "M_RangeHall_MilkGlassLit"},
            {"set": "node_transform", "instance": "LightSwitch_Wait", "node": "Toggle", "rotation": [0, 0, 0, 1]}] + [{"set": "light", "light": n, "value": True} for n in lights_in("waiting")]
    woff += [{"set": "material", "instance": "WaitingRoom", "from": "M_RangeHall_MilkGlassLit", "to": "M_RangeHall_MilkGlass"},
             {"set": "node_transform", "instance": "LightSwitch_Wait", "node": "Toggle", "rotation": axis_quat((1, 0, 0), 60)}] + [{"set": "light", "light": n, "value": False} for n in lights_in("waiting")]
    T["waiting"] = {"default": DEFAULTS["waiting"], "states": {"on": won, "off": woff},
                    "note": "Waiting room: the milk-glass ceiling fixture and the two table lamps (switch by the hall door)."}
    ron = [{"set": "material", "instance": "RangeHall", "from": "M_LampBulbOff", "to": "M_BulbOn"},
           {"set": "material", "instance": "RangeHall", "from": "M_RangeHall_MilkGlass", "to": "M_RangeHall_MilkGlassLit"},
           {"set": "node_transform", "instance": "LightSwitch_Hall", "node": "Toggle", "rotation": [0, 0, 0, 1]}] + [{"set": "light", "light": n, "value": True} for n in lights_in("range")]
    roff = [{"set": "material", "instance": "RangeHall", "from": "M_BulbOn", "to": "M_LampBulbOff"},
            {"set": "material", "instance": "RangeHall", "from": "M_RangeHall_MilkGlassLit", "to": "M_RangeHall_MilkGlass"},
            {"set": "node_transform", "instance": "LightSwitch_Hall", "node": "Toggle", "rotation": axis_quat((1, 0, 0), 60)}] + [{"set": "light", "light": n, "value": False} for n in lights_in("range")]
    T["range"] = {"default": DEFAULTS["range"], "states": {"on": ron, "off": roff},
                  "note": "Hallway milk-glass globes, the eight RLM lane lights and the two target floods (hall switch by the door)."}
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
    for ch in ("Wait_ChairN", "Wait_ChairS"):
        c = BY[ch]; f = c.M[:3, :3] @ np.array([0, 0, 1.0]); p = c.M @ np.array([0, 0, 0.03, 1.0])
        out.append({"name": ch, "on": ch, "layout": [round(float(p[0]), 3), round(float(-p[2]), 3)],
                    "position": [round(float(p[0]), 4), round(seat_y(ch, p[0], -p[2]), 4), round(float(p[2]), 4)], "facing": [round(float(v), 4) for v in f],
                    "zone": "waiting"})
    out.append({"name": "Hearth_S", "on": "Hearth", "layout": [0.25, 0.42], "position": [0.25, round(seat_y("Hearth", 0.25, 0.42), 4), -0.42], "facing": [1, 0, 0],
                "note": "South hearth wing. The north wing (layout 2.45) holds the tool set, so its layout sit point is dropped."})
    return out

def hull_list(default_only=True):
    """[(instance, hull name, world points)] for every collider hull."""
    out = []
    for it in INST:
        if default_only and not it.default: continue
        f = collider_file(it)
        if not f: continue
        g = load(f); W = g.world(); par = g.parent_of(); R0 = root_state(it)
        for i, n in enumerate(g.nodes):
            if "mesh" not in n: continue
            M = it.M @ (R0 if i not in par else np.eye(4)) @ W[i]
            for mn, P, I in g.mesh_tris(n["mesh"], M): out.append((it.name, n.get("name"), P))
    return out

def collider_file(it):
    if it.asset.startswith("Room_"):
        f = os.path.join(OUT, f"{it.asset}_collider.glb"); return f if os.path.exists(f) else None
    return asset_file(it.asset, "collider") if CAT.get(it.asset, {}).get("collider") else None

def root_state(it, state=None):
    """Matrix of the asset root node's node_state (the door leaf: hulls are root nodes, the LOD root is the hinge)."""
    st = state if state is not None else it.node_states.get(it.asset, {})
    if "rotation" not in st: return np.eye(4)
    return trs((0, 0, 0), st["rotation"], (1, 1, 1))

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

# Walkable outline: living room, through the south door opening (x 4.3-5.4) into the hallway, the range up to the trap toe,
# through the hall door opening (x 4.2-5.3, y -13.6 .. -13.75) into the waiting room, which stops at its south wall face
# (the exit door leads outside: the walkable area ends at the closed or open leaf's wall line).
NAV_OUTLINE = [[0, 0], [4.3, 0], [4.3, -0.15], [HALL_X0, -0.15], [HALL_X0, RANGE_Y1], [TRAP_TOE, RANGE_Y1], [TRAP_TOE, RANGE_Y0],
               [4.2, HALL_Y0], [4.2, WAIT_Y1], [WAIT_X0, WAIT_Y1], [WAIT_X0, WAIT_Y0], [WAIT_X1, WAIT_Y0], [WAIT_X1, WAIT_Y1],
               [5.3, WAIT_Y1], [5.3, HALL_Y0], [5.5, HALL_Y0], [5.5, -0.15], [5.4, -0.15], [5.4, 0], [5.5, 0], [5.5, 4.5], [0, 4.5]]
DYNAMIC = {leaf: tg for leaf, (tg, _) in DOORS.items()}
def door_footprints(leaf):
    """Leaf footprint (layout xy) for each state of its door toggle: rotate the leaf's hull about its hinge (asset root)."""
    it = BY[leaf]; g = load(asset_file(it.asset, "collider")); W = g.world(); out = {}
    for state in ("closed", "open"):
        rot = leaf_rotation(leaf, state); pts = []
        for i, n in enumerate(g.nodes):
            if "mesh" not in n: continue
            for mn, P, I in g.mesh_tris(n["mesh"], it.M @ root_state(it, {"rotation": rot}) @ W[i]): pts.append(np.c_[P[:, 0], -P[:, 2]])
        out[state] = [[round(x, 4), round(y, 4)] for x, y in convex_hull_2d(np.vstack(pts))]
    return out

def nav_polygon():
    holes = [{"instance": i, "hull": h, "polygon": [[round(x, 4), round(y, 4)] for x, y in p]} for i, h, p in nav_obstacles()
             if not BY[i].asset.startswith(("Wall_", "Window_", "DoorFrame", "OpeningCasing", "Baseboard", "Crown", "Room_RangeHall")) and i not in DYNAMIC]
    dyn = [{"instance": leaf, "toggle": tg, "states": door_footprints(leaf)} for leaf, tg in DYNAMIC.items()]
    return {"frame": "layout xy (x east, y north); world = (x, 0, -y)", "agent_radius": 0.35, "height_band_m": list(NAV_BAND),
            "outline": NAV_OUTLINE, "holes": holes, "dynamic_holes": dyn,
            "note": "Walkable floor = outline minus holes (2D hulls of colliders in the height band; the rug is walkable) minus the "
                    "dynamic hole of each door toggle's current state (its leaf). Living room, the hallway behind the south door, "
                    "the range floor up to the bullet trap's toe, and the waiting room through the hall's south door (up to its "
                    "exit door). Bake a navmesh from this or from LivingRoom_collider.glb."}

# Light zones (layout xy, CCW): room interiors, meeting at the mid-thickness of the doors between them (living / hall at
# y -0.075, hall / waiting at y -13.675) so every walkable point, doorways included, lies in exactly one zone.
ZY_LH, ZY_HW = -WALL_T / 2, HALL_Y0 - WALL_T / 2
ZONE_POLYGONS = [
    {"name": "living", "polygon": [[0, ZY_LH], [5.5, ZY_LH], [5.5, 4.5], [0, 4.5]]},
    {"name": "hall", "polygon": [[HALL_X0, ZY_LH], [HALL_X0, RANGE_Y1], [RANGE_X0, RANGE_Y1], [RANGE_X0, RANGE_Y0], [HALL_X0, RANGE_Y0],
                                 [HALL_X0, ZY_HW], [5.5, ZY_HW], [5.5, ZY_LH]]},
    {"name": "waiting", "polygon": [[WAIT_X0, ZY_HW], [WAIT_X0, WAIT_Y0], [WAIT_X1, WAIT_Y0], [WAIT_X1, ZY_HW]]},
]
DOOR_ZONES = [{"instance": "Door_S_Leaf", "toggle": "door", "zones": ["living", "hall"]},
              {"instance": "Door_W_Leaf", "toggle": "door_waiting", "zones": ["hall", "waiting"]},
              {"instance": "Door_X_Leaf", "toggle": "door_exit", "zones": ["waiting", "outside"]}]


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
        f = collider_file(it) if it.default else None
        if not f: continue
        src = load(f); W = src.world(); par = src.parent_of(); R0 = root_state(it)
        nj = inst_trs_json(it, f"COL_{it.name}"); nj["extras"] = {"asset": it.asset}
        ni = mg.add_node(nj, 0); k = 0
        for i, n in enumerate(src.nodes):
            if "mesh" not in n: continue
            hj = {"name": f"UCX_{it.name}_{k:02d}", "mesh": mg.mesh(src, n["mesh"]), "extras": {"source": n.get("name")}}
            M = (R0 if i not in par else np.eye(4)) @ W[i]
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
                   "room": {"inner_w_x": 5.5, "inner_d_y": 4.5, "ceiling": CEIL, "wall_thickness": WALL_T,
                            "hallway": {"x": [HALL_X0, 5.5], "y": [HALL_Y0, -0.15], "ceiling": CEIL, "open_west_side_y": [RANGE_Y0, RANGE_Y1]},
                            "range": {"x": [RANGE_X0, HALL_X0], "y": [RANGE_Y0, RANGE_Y1], "ceiling": RANGE_H, "lanes": LANES, "lane_width": LANE_W,
                                      "firing_line_x": FIRING_X, "target_lines_x": {f"{k} yd": round(v, 3) for k, v in TARGET_LINES.items()},
                                      "trap_toe_x": TRAP_TOE},
                            "waiting_room": {"x": [WAIT_X0, WAIT_X1], "y": [WAIT_Y0, WAIT_Y1], "ceiling": CEIL, "windows": 0,
                                             "doors": {"hall": {"wall": "north", "opening_x": [4.2, 5.3], "hinge": "west", "swing": "into the waiting room",
                                                                "toggle": "door_waiting"},
                                                       "exit": {"wall": "south", "opening_x": [4.2, 5.3], "hinge": "west", "swing": "in (north)",
                                                                "toggle": "door_exit", "leads_to": "the front yard (stoop 40 mm below the sill)"}}},
                            "light_zones": "lights carry zone 'living', 'hall' or 'waiting' (scene.json zones: layout polygons meeting at the door "
                                           "mid-planes); a light reaches another zone only through an open door (scene.json doors)"},
                   "era": "USA 1960-62", "asset_root": "../assets/<asset>/<asset>_LOD<n>.glb (room-only assets: ./<asset>_LOD0.glb)",
                   "files": files,
                   "uv_note": "Walls (exact unscaled pieces) and trim: uv_affine (uv' = uv*scale + offset; wall u offset = distance along the run, trim v rescaled to metric). Floor/ceiling: uv_world describes the world-space mapping. Both are baked into LivingRoom_LOD0.glb; "
                              "material_overrides.uv_transform is the equivalent per-instance KHR_texture_transform (uv' = uv*scale + offset).",
                   "trim_note": "clip.start/end = mitre_inside: shift local-x=0 vertices by +z/scale_x and local-x=1 vertices by -z/scale_x (45-degree cut)."},
        "instances": [inst_json(it) for it in INST],
        "lights": lights, "exterior": EXTERIOR, "sockets": sockets_world(), "sit_points": sit, "nav": nav_polygon(), "toggles": toggles,
        "zones": ZONE_POLYGONS, "doors": DOOR_ZONES,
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
    build_architecture(); build_trim(); build_furnishing(); build_waiting(); build_range_targets()
    for p in (("Base", "trim"),): pass

def main(argv):
    os.makedirs(OUT, exist_ok=True)
    build()
    cords = cord_meshes()
    info = write_room_asset("Room_Cords", cords, os.path.join(OUT, "Room_Cords_LOD0.glb"))
    add("Room_Cords", "Room_Cords", (0, 0, 0), kind="dressing", support=["floor", "Rug"],
        notes="Room-dressed lamp cords (18 AWG brown rubber zip cord) and molded two-prong plugs seated in the outlets; replaces the kit's hidden Cord nodes.")
    global RANGE_RAW_LIGHTS
    rm, rh, RANGE_RAW_LIGHTS = build_rangehall()
    write_room_asset("Room_RangeHall", rm, os.path.join(OUT, "Room_RangeHall_LOD0.glb"))
    from core import write_colliders
    write_colliders(os.path.join(OUT, "Room_RangeHall_collider.glb"), "Room_RangeHall", rh)
    add("RangeHall", "Room_RangeHall", (0, 0, 0), kind="arch", support=None,
        notes="Indoor range off the hallway's west side (room-only asset, world space): block walls, sealed slab, acoustic ceiling, "
              "escalator bullet trap, RLM lane lights, target floods, the hall's milk-glass globes, plaster header and jambs at the opening.")
    BY["RangeHall"].mat_over["cast_shadow"] = False
    global WAIT_RAW_LIGHTS
    wm, wh, WAIT_RAW_LIGHTS = build_waitingroom()
    write_room_asset("Room_WaitingRoom", wm, os.path.join(OUT, "Room_WaitingRoom_LOD0.glb"))
    write_colliders(os.path.join(OUT, "Room_WaitingRoom_collider.glb"), "Room_WaitingRoom", wh)
    add("WaitingRoom", "Room_WaitingRoom", (0, 0, 0), kind="arch", support=None,
        notes="Waiting room fixtures (room-only asset, world space): the brass and milk-glass semi-flush ceiling fixture (switched with "
              "the table lamps by LightSwitch_Wait), the two framed prints over the chairs, the foundation skirt under the room's exterior walls and the concrete stoop outside "
              "the exit door.")
    mats = write_swap_materials(os.path.join(OUT, "Room_Materials.glb"))
    lights = build_lights(); toggles = build_toggles(lights); sit = build_sit_points()
    size, tris, tris_u, nmesh, nmat = write_merged_lod0(os.path.join(OUT, "LivingRoom_LOD0.glb"))
    nh = write_merged_collider(os.path.join(OUT, "LivingRoom_collider.glb"))
    nl = write_merged_lights(os.path.join(OUT, "LivingRoom_lights.glb"), lights)
    files = {"lod0": "LivingRoom_LOD0.glb", "collider": "LivingRoom_collider.glb", "lights": "LivingRoom_lights.glb",
             "room_assets": ["Room_Cords_LOD0.glb", "Room_Materials.glb", "Room_RangeHall_LOD0.glb", "Room_RangeHall_collider.glb",
                             "Room_WaitingRoom_LOD0.glb", "Room_WaitingRoom_collider.glb"]}
    sc = scene_json(lights, toggles, sit, files)
    sc["header"]["stats"] = {"instances": len(INST), "default_instances": sum(it.default for it in INST), "lod0_tris_drawn": int(tris),
                             "lod0_tris_stored": int(tris_u), "meshes": nmesh, "materials": nmat, "hulls": nh, "lights": len(lights)}
    with open(os.path.join(OUT, "scene.json"), "w") as f: json.dump(sc, f, indent=1)
    print(f"instances {len(INST)}  LOD0 {tris} tris drawn / {tris_u} stored, {size/1e6:.2f} MB, {nmesh} meshes, {nmat} materials; hulls {nh}; lights {nl} (+area)")
    if "--no-viewer" not in argv:
        os.makedirs(os.path.join(VIEW, "room"), exist_ok=True)
        shutil.copy(os.path.join(OUT, "scene.json"), os.path.join(VIEW, "room", "scene.json"))
        for nm, fn in (("Room_Cords", "Room_Cords_LOD0.glb"), ("Room_Materials", "Room_Materials.glb"), ("Room_RangeHall", "Room_RangeHall_LOD0.glb"),
                       ("Room_WaitingRoom", "Room_WaitingRoom_LOD0.glb")):
            b = base64.b64encode(open(os.path.join(OUT, fn), "rb").read()).decode()
            with open(os.path.join(VIEW, "room", nm + ".json"), "w") as f: json.dump({"lods": [b], "collider": None, "lights": None}, f, separators=(",", ":"))
        # assets on disk that catalog.json does not list yet (viewer_data.py exports catalog entries only)
        import viewer_data
        for aid in sorted({it.asset for it in INST if CAT.get(it.asset, {}).get("synthesized")}):
            viewer_data.export(CAT[aid]); print(f"viewer/data/{aid}.json written (asset not in catalog.json yet)")
    return sc

if __name__ == "__main__":
    main(sys.argv[1:])

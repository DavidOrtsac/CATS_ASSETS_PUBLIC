# Living room asset kit: early-1960s USA

177 game-ready assets: a 1960–62 American middle-class living room, plus the furniture of a guest waiting room (hi-fi credenza, smoking stand, coat tree, starburst wall clock), the cat bowl set, a military range target with no-shoot (red X) variants, the M1911A1 and M14 service-weapon kits, the M60 machine gun with its M151 jeep pedestal mount and ammunition can, a 1962 US Navy F-4B Phantom II carrier fighter (moving gear, wing fold, flight controls, nozzles and break-apart parts) with its pylons, drop tanks, AIM-7D Sparrow and AIM-9B Sidewinder missiles and J79 afterburner and dry-exhaust effects, a 1962 prototype gunship (breakable for crashes) with its turret, stores and ground equipment, sandbags, sandbag walls and a sandbagged gun pit, street traffic signals, a railroad grade crossing, two telephone poles, a rural outhouse with a cat-head door cutout, and 34 pieces of rural Louisiana vegetation (pines, live oak, bald cypress, sweetgum, understory and ground cover) built for instancing into whole forests. Everything is generated from code in `tools/`. Every file is glTF 2.0 binary (`.glb`). The kit is assembled in `room/` into a finished house interior: the living room, a hallway with an indoor shooting range, and a windowless guest waiting room.

Brand names on objects are invented. Weapons and ordnance are visual models only: externally visible parts, with no internal mechanism.

## Layout

```
assets/<Id>/<Id>_LOD0.glb … _LODn.glb   render meshes (3 LODs; weapons, gunship and its stores, F-4B, street pieces, sandbag walls, the outhouse and trees 4; the F-4B FX 2)
assets/<Id>/<Id>_collider.glb           convex collision hulls (UCX_<Id>_NN)
assets/<Id>/<Id>_LOD0_UCX.glb           LOD0 + hulls in one file (Unreal collision-by-name)
assets/<Id>/<Id>_lights.glb             KHR_lights_punctual lights, only for assets that emit light
assets/<Id>/<Id>_zones.json             target scoring polygons (Target_Cardboard_*; the _X variants add a "marking" entry)
textures/                               229 shared textures (60 MB), referenced as ../../textures/<file>
catalog.json                            per asset: category, placement, description, LOD tris and KB, bounds, materials, collider, nodes, sockets, lights
materials.json                          the shared material library
room/                                   assembled house: scene.json, LivingRoom_LOD0.glb, _collider.glb, _lights.glb, room-only Room_*.glb
viewer/index.html                       asset gallery    viewer/room.html   room walkthrough
tools/                                  generators (Python + numpy + Pillow)
```

## Rebuild

```
cd tools
python3 textures.py ../textures     # all textures, about 2 min
python3 build.py --ucx              # all 177 assets, about 5 min on 4 cores (808 GLBs)
python3 validate.py                 # structural check of every GLB: 0 issues at ship
python3 room.py                     # assemble the house (about 12 s)
python3 room_check.py --no-renders  # shell / collision / support / nav / lights checks
python3 viewer_data.py              # export for the web viewers
```

`build.py Sofa_3Seat LoungeChair` rebuilds only those assets. Other flags are `--no-ao`, `--no-uv2`, `-j N` and `--out DIR`. Asset families live in plug-in modules, `tools/ext/<domain>.py`, which add or override assets, materials, textures, lights, sockets, node parents and AO settings (see [Plug-in pipeline](#plug-in-pipeline-node-parents-and-moving-part-colliders)).

## Era

The kit is held to 1960–62:
- 21-inch black-and-white CRT with VHF channels 2–13 and rabbit ears;
- tube hi-fi receiver with an amber pilot-lamp dial, record player without a dust cover, ultrasonic 4-button remote;
- ivory Bakelite two-prong outlets and toggle switches, round dial thermostat;
- zip cord with molded two-prong plugs, incandescent lamps (2700 K), pinch-pleat drapery, a rubber plant.

The kit has no LEDs, flat panels, IR remotes, three-prong outlets or smoke detectors. The outdoor families keep the same years: incandescent signal lamps behind glass roundels, lettered WALK / DONT WALK glass, a creosoted pole with glass insulators, jute burlap sandbags (no polypropylene), the early-pattern M60, a 1962 helicopter test article, a plank privy with a mail-order catalogue, and the native pine, oak, cypress and sweetgum of rural Louisiana. The indoor range is built and wired as in 1962: painted concrete block, fiberboard acoustic tile, porcelain-enamel RLM shades and PAR38 floods on surface-run EMT conduit, incandescent lamps throughout. The waiting room has a walnut and cane hi-fi credenza, a chrome push-button smoking stand, a bentwood coat tree and a starburst wall clock.

## Conventions

- **Units and axes.** Metres, +Y up, the front faces +Z.
- **Pivots by placement.**
  - Floor pieces sit at bottom centre, with contact flattened to exactly y = 0.
  - Wall pieces sit on the wall plane at floor level with the install height baked in: switch 1.20 m, outlet 0.30 m, thermostat 1.50 m, register 2.30 m.
  - Ceiling pieces hang in −Y from the ceiling plane.
  - Kit walls have their origin at bottom left on the room face. Wall_* comes in fixed lengths: 0.10, 0.25, 0.50, 1.00 and 2.00 m. Never scale walls in X; offset U by the distance along the run instead.
  - Authored in another asset's space: Throw_Draped_SofaArm (Sofa_3Seat), Sling_M1 (Rifle_M14), and every CatKibble_* state (CatBowl, swap states at the same transform).
- **Weapons.** The bore runs along +Z and the origin is the Grip_R socket, so the weapon parents straight onto a hand bone.
- **Nodes.** Interactive parts are separate glTF child nodes. Vertices are stored relative to the node's pivot, so you animate the node's local transform. Examples:
  - doors and cabinet doors (hinge axis);
  - the TV channel knob (30° per channel);
  - curtain panels (scale X about the pivot);
  - lamp bulbs (material swap for the off state);
  - Slide, Hammer, Trigger, Magazine, Bolt and OpRod on the weapons;
  - rotors, canopies, turret yaw and pitch, the crossing gate arm, the controller cabinet door, crossarms and insulators;
  - the gunship's breakable parts (see [Breakable gunship](#breakable-gunship-crash-parts));
  - the F-4B's gear and doors, wing fold, flaps, ailerons, spoilers, stabilator, rudder, speed brakes, canopies, hook, nozzle petals and breakable parts (see [F-4B Phantom II](#f-4b-phantom-ii-toolsextjetpy));
  - the M60's feed cover, barrel, bipod legs and sights, the pedestal mount's yaw and pitch, and the ammo can lid;
  - the outhouse's walls, door, latch, roof and seat lid (see [Outhouse](#outhouse-toolsextouthousepy));
  - every tree's upper trunk, for felling (see [Destruction](#destruction-felling));
  - signal lamps as `_On` / `_Off` node pairs (see [Street signals](#street-signals-and-grade-crossing-toolsextstreetsignalspy)).

  Nodes can nest (`PARENTS`): a child's translation is relative to its parent's pivot, and each catalog node record gives `pivot` in asset space plus `parent` when nested. Each asset's description in catalog.json gives the motion values.
- **Sockets.** Empty nodes named `SOCKET_<name>` are present in every LOD, for example Grip_R, Support_L, Muzzle, EjectionPort, Sight_Rear/Front and Shoulder_Stock. +Z is forward unless the description says otherwise.
- **Materials.**
  - One primitive per material.
  - Names are identical across files, so map each name to one engine material instance.
  - Textiles share a grayscale weave tinted by `baseColorFactor`.
- **Texel density.** UVs are metric, divided by the material's `tile` repeat size. Atlases use unique 0–1 UVs.
- **Normal maps** use the OpenGL convention (+Y green). Flip G for DirectX engines if the importer does not.
- **Baked lighting data.**
  - `TEXCOORD_1` holds non-overlapping lightmap UVs.
  - `COLOR_0` holds baked per-vertex ambient occlusion in the RGB channels.
  - In Unreal, multiply Base Color (or AO) by Vertex Color in the master material. In Unity, use a vertex-colour-aware shader.
  - Engines that ignore COLOR_0 still render correctly.
  - The sandbags use COLOR_0 for a per-bag tint (RGB multiplier) instead, with no baked AO.
  - Vegetation uses COLOR_0 for baked canopy-interior and ground-contact darkening (no vertex AO bake), and carries the `_WIND` attribute (see [Wind](#wind-_wind)).
- **Extensions used.**
  - `KHR_materials_emissive_strength`, `KHR_materials_unlit`, `KHR_materials_sheen` (textiles, canvas), `KHR_materials_clearcoat` (lacquer, glaze), `KHR_materials_transmission` and `KHR_materials_ior` (canopy acrylic, glass insulators), `KHR_materials_variants` (sandbag conditions, Summer / Fall foliage, Live / Practice / Inert missile bands), `KHR_materials_specular` (pine needles), `KHR_texture_transform` and `KHR_lights_punctual`, the last in the lights files only.
  - Transmission materials are also flagged `BLEND`. In three.js, set `transparent = false` and `depthWrite = true` on them so the transmission pass refracts, and render with an environment map.
  - Every material still looks right if an extension is ignored.
- **Lights.**
  - Lights live in `<Id>_lights.glb`, never in the LOD files, so LOD switching never drops a light.
  - Intensity is physical: candela = lumens / 4π for points.
  - `extras` carries kelvin, lumens, shadows, source_radius_m and flicker.
  - A light with `node` set sits under that node in the lights file; re-parent it onto the LOD file's node of the same name so it follows a door, gate arm or lamp state.
  - Shadow casters are only the fire, the reading lamp, the pendant, the daylight sun, the gunship's search/landing light and the F-4B's taxi light.

## Levels of detail

| LOD | Triangle share | Typical switch distance |
|---|---|---|
| LOD0 | 100% | under about 4 m (weapons: first person) |
| LOD1 | about 50% | 4–10 m (weapons: third person) |
| LOD2 | about 15–25% | beyond 10 m |
| LOD3 | weapons, gunship and its stores, F-4B, street pieces, sandbag walls and the outhouse, about 1–8%; trees, a crossed-quad impostor | far |

Vegetation has its own distances, written per file in the root `extras.lod_distances_m`; see [Vegetation](#vegetation-toolsexttrees_pinepy-trees_broadleafpy-understorypy).

## Collision

- Each `_collider.glb` holds convex hulls named `UCX_<Id>_00`, `_01` and so on. `--ucx` also writes them merged into `<Id>_LOD0_UCX.glb` for Unreal's collision-by-name.
- Decorative items have no hulls: foliage, understory plants, ground-cover patches, kibble states, wall plates, rotor blur discs. Trees have trunk hulls only.
- Hulls of moving parts ride their node; see [moving-part colliders](#moving-part-colliders). The catalog's `collider.moving_hulls` counts them per node.
- **Unreal (Interchange glTF).** Import `_LOD0_UCX.glb`, then LOD1 and up as LODs of the same mesh.
- **Unity (glTFast / UnityGLTF).** Instantiate the collider GLB as a child. Add a convex `MeshCollider` to each `UCX_` node and disable its renderer.
- **Godot 4.** Use an import script that turns each `UCX_` mesh into a `ConvexPolygonShape3D`, or rename the nodes with `-convcolonly`.
- **three.js / Rapier.** Pass each hull's vertices to `ColliderDesc.convexHull`; for a hull under a holder node, use the holder's transform as the collider's local pose and update it from the mesh node each frame.

## Assembled room (`room/`)

- The house has three rooms on one floor level:
  - the living room, 5.5 × 4.5 m, 2.8 m ceiling. The cased opening to the dining room is closed, so the south door is its only door;
  - behind that door a 1.5 m wide hallway running 13.5 m south, whose west side opens into a 26 m indoor range (see [Hallway and indoor range](#hallway-and-indoor-range-room_rangehall-toolsextrangehallpy));
  - at the hall's south end a windowless guest waiting room with the hi-fi and the exit to the yard (see [Waiting room](#waiting-room-toolsextwaitingroompy-room_waitingroom)).
- `scene.json` is the engine-neutral placement file: 264 instances (258 in the default state) with asset id, position, rotation quaternion, scale, node states and material overrides.
  - It also lists world-space lights with on/off states, sockets, sit points, a nav polygon with per-door dynamic holes, a day exterior, light zones and doors (see [Zones and doors](#zones-and-doors-scenejson-and-the-walkthrough)), and toggle groups: lamps, fire, tv, hifi, curtains, door, door_waiting, door_exit, waiting, range, cat (bowl state) and daylight.
  - `header.room` gives the dimensions of the living room, `hallway`, `range` (lanes, firing line, target lines, trap toe) and `waiting_room` (its two doors).
  - Layout mapping: layout (x east, y north, z up) maps to world (x, z, −y).
- `LivingRoom_LOD0.glb`, `LivingRoom_collider.glb` and `LivingRoom_lights.glb` are the whole house merged into single files, for quick import or reference: 560,558 LOD0 triangles drawn (379,816 stored), 540 hulls, 33 punctual lights plus the daylight rect lights and sun.
- Room-only assets are authored in world space and placed at the origin: `Room_Cords_LOD0.glb` (dressed lamp cords and plugs), `Room_Materials.glb` (swap-target materials such as lamp off and dial off), `Room_RangeHall_LOD0.glb` / `_collider.glb` and `Room_WaitingRoom_LOD0.glb` / `_collider.glb`.
- The living room's south door and the hall door are mirrored (scale z = −1) so each hinge lands on the wanted jamb. Engines must flip the winding for those four instances (frame and leaf of each). The exit door is not mirrored.
- The hi-fi (receiver, record player, speakers, record sleeve) moved from the living room's built-in onto the waiting room's credenza. The TV niche in the built-in is refilled with books, a bowl and magazines.
- `tools/room_check.py` checks:
  - shell: every wall run tiles its span with unscaled pieces and continuous plaster U; exactly the three door pieces and no windows in the hall and waiting room; the floors of all three rooms and both door sills, and the waiting room ceiling, are covered exactly once;
  - hull interpenetration;
  - support contact;
  - nav, with a 0.35 m radius agent from inside the south door through the hallway into the range, up to every 25 yd lane, and through the hall door into the waiting room; each closed door seals its room, and the walkable area stops at the exit door. Every sit point is reachable;
  - lights: counts, lumens, shadow casters, defaults, every light inside its zone (box and zone polygon), the zones and doors in scene.json, and lumens per zone.
- `viewer/room.html` is the walkthrough. It has a first-person walk at 1.68 m eye height (WASD and mouse), a third-person orbit and a plan view, every toggle, and white balance per time of day (3300 K at night, 5500 K by day). Lights are gated per zone and pass through open doors; see [Zones and doors](#zones-and-doors-scenejson-and-the-walkthrough).

## Hallway and indoor range (`Room_RangeHall`, `tools/ext/rangehall.py`)

A 1962 private indoor pistol and small-bore range off the hallway. `tools/room.py` builds it as the room-only asset `Room_RangeHall` (instance `RangeHall`); `tools/ext/rangehall.py` holds its materials and textures.

- **Plan (layout metres).**
  - Hallway: x 4.0–5.5, y −0.15 to −13.6, ceiling 2.8 m. Its east wall continues the living room's east wall as one run. Its west wall stops at y −3.45; from y −3.6 to −13.6 the west side is open to the range.
  - Range: x −22.0 to 4.0 (26 m), y −13.6 to −3.6 (10 m), ceiling 3.6 m. A plaster header and jambs frame the opening; the step from the hall ceiling (2.8 m) to the range ceiling is on the header.
  - Eight lanes, 1.25 m wide. The firing line is a 10 cm red stripe at x 3.77, just inside the range. Target lines are 7, 15 and 25 yd from it (x −2.631, −9.946, −19.09).
  - Escalator bullet trap at the west end: the lower plate rises from the toe (x −20.3) to the throat at 1.25 m, the upper plate drops from the ceiling to 1.55 m. Lane-joint battens and a steel toe angle on the plates; the throat shows an unlit back wall.
- **Surfaces.** Painted concrete block, green wainscot to 1.219 m (six courses, ending on a bed joint) and cream above, running bond; a steel-troweled sealed slab; 12 in fissured fiberboard acoustic tile. The exterior walls are stucco-painted block down to grade.
- **Lighting installation.** Every fixture is mounted the way an electrician would have hung it, from surface-run 1/2 in EMT on the tile:
  - one conduit run per lamp row, box to box, with set-screw connectors, a coupling every 10 ft stick (3.05 m), one-hole straps on clamp-backs and 105 mm hand-bender bends; a cross run joins the two rows, and a home run drops into a 6 × 6 × 4 in pull box on the header, where the circuit goes concealed to `LightSwitch_Hall`;
  - 8 RLM shades (two rows of four): 18 in green porcelain-enamel domes, white inside, each on a 1/2 in rigid stem under a ball-aligner canopy on a 4 in black-enamel octagon box, with a cast-aluminium socket housing, a PS30 lamp and a wire guard;
  - 6 PAR38 target floods (two per target line) in green enamel hoods, on trunnion yokes on swivel studs under box covers, fed by short loops of 3/8 in flexible conduit;
  - 3 flush milk-glass globes down the hallway, with a nickel cap nut and ball finial.
- **Lights.** 17, all in zone `hall` and toggle group `range` (`LightSwitch_Hall`), none casting shadows, 2850 K in the range and 2700 K in the hall:

  | Lights | Lumens | Notes |
  |---|---|---|
  | `Range_RLM_00`–`_03`, `_10`–`_13` | 4000 each | point, bulb 3.04 m up |
  | `Range_TargetFlood_0` / `_1` | 1700 | spot 22° / 38°, aimed just behind the 25 yd line so the cones also wash the trap |
  | `Range_TargetFlood_15yd_0` / `_1` | 1700 | spot 22° / 38° |
  | `Range_TargetFlood_7yd_0` / `_1` | 1400 | spot 28° / 42° |
  | `Hall_Globe_0`–`_2` | 900 | point, dropped 0.9 m under the globe to stand in for the ceiling bounce |

  Spot intensity is lumens over the cone's solid angle (taken at the mean of the inner and outer angles), not lumens / 4π.
- **Materials.** `M_RangeHall_Block`, `_BlockLower`, `_Concrete`, `_Acoustic`, `_Backstop`, `_TrapBar`, `_Throat`, `_Enamel`, `_EnamelIn`, `_MilkGlass` / `_MilkGlassLit`, `_LinePaint`, `_Galv`, `_CastAl`, `_BoxEnamel` and `_Nickel`. Textures `T_RangeHall_Block_*`, `_Concrete_*` and `_Acoustic_*` are tileable at 1.626 m, 2.0 m and 1.219 m. The toggle swaps `M_RangeHall_MilkGlass` and `M_LampBulbOff` on `RangeHall` for the lit materials.
- **Colliders.** `Room_RangeHall_collider.glb`: 8 hulls (three walls, slab, ceiling, header, and the two trap plates as solid wedges). The instance does not cast shadows.
- **Targets.** Twelve no-shoot targets (see [No-shoot targets](#no-shoot-targets-toolsextrangepy)) face the hallway (east, yaw 90° ± 2.5°): all eight lanes at 25 yd, lanes 2, 6 and 7 at 15 yd and lane 4 at 7 yd. Fresh ones are `Target_OnStand_X`; used ones are a `Target_Stand` with `Target_Cardboard_Used_X` dropped into its sleeves at stand space (0, 0.082, 0).

## No-shoot targets (`tools/ext/range.py`)

- **Ids.** `Target_Cardboard_Fresh_X`, `Target_Cardboard_Used_X` and `Target_OnStand_X`, in the Props category. They are the range target, the used target and the target on its stand, with the human silhouette crossed out by a hand-brushed red enamel X. On this range the cat trains on mice, so a silhouette is a no-shoot target.
- **The X.** One alpha-tested planar decal, node `PaintX`, material `M_Target_PaintX`, a fraction of a millimetre over the printed face:
  - two 7–8 cm strokes corner to corner, ragged edges, dry-brush streaks, heavier paint where they cross, three drips and oil soaked into the kraft at the edges;
  - textures `T_Range_PaintX_BC.png` (2048 RGBA), `_N.jpg` (2048: brush ridges, drips, the flute washboard through the film) and `_ORM.jpg` (1024), mapped over board x −0.30 to 0.30, y 0.02 to 0.92;
  - the decal mesh hugs the paint outline at every LOD.
- **Painted before the shooting.** On `Target_Cardboard_Used_X` the decal is cut by the same 23 bullet holes as the board and clipped by the torn top edge; the entry sprites, pasters, mud and tear fringe sit over it.
- **Nodes.** On the loose boards `PaintX` is a child of the root. On `Target_OnStand_X` it is a child of `Target` (`PARENTS`), so the paint falls with the board.
- **Still destructible.** The X variants keep the base assets' hulls (3 per board, 18 on the stand) and the stand's `Target` node, so a game can knock the board over or swap it. `Target_Cardboard_Fresh_X` swaps for `Target_Cardboard_Used_X` at the same transform (on a stand, at the stand's snap), and the bullet holes go through the paint.
- **Zones.** Each `<Id>_zones.json` repeats the base board's scoring zones and adds `base_asset` and a `marking` entry:
  ```json
  {"marking": {"type": "red_x", "meaning": "no-shoot (human silhouette)", "no_shoot": true,
    "node": "PaintX", "material": "M_Target_PaintX", "texture": "T_Range_PaintX_BC.png", "color_srgb": [146, 18, 14],
    "finish": "brushed red enamel, one coat, painted after printing and before shooting",
    "strokes": [{"order": 1, "from": [-0.178, 1.498], "to": [0.214, 0.752], "width_m": 0.078}, …],
    "drips": [{"x": -0.0095, "y_top": 1.1136, "length_m": 0.069}, …]}}
  ```
  Score any hit on a target with `marking.no_shoot` as a no-shoot penalty; the scoring zones are kept for reference. `Target_OnStand_X_zones.json` also gives `node: "Target"` and is in that node's space.

## Waiting room (`tools/ext/waitingroom.py`, `Room_WaitingRoom`)

- **Plan.** Interior x 4.0–7.5, y −17.75 to −13.75 (3.5 × 4.0 m), ceiling 2.8 m, no windows.
  - Hall door in the north wall, opening x 4.2–5.3, hinged west, swinging south into the room (toggle `door_waiting`, open by default).
  - Exit door in the south wall, opening x 4.2–5.3, hinged west, swinging in (toggle `door_exit`, closed by default). Outside it is a concrete stoop 40 mm below the sill.
- **Furnishing.** `HiFi_Credenza` centred on the east wall, case back 70 mm off the wall, with the record player, the receiver, the two speakers (toed in toward the chairs) and a record sleeve on top, and `WallClock_Starburst` over it at 1.72 m. Two lounge chairs face each other across a coffee table on a 6 × 9 ft rug (`Rug_9x12` scaled 0.62 × 0.66). Side tables with the ochre and teal table lamps stand in the east corners. The rubber plant and `CoatTree` stand on the west wall between the doors, and `SmokingStand` beside the north chair.
- **`Room_WaitingRoom`** (instance `WaitingRoom`) holds:
  - the ceiling fixture, a 1960 semi-flush saucer: spun-brass canopy, stem and hood, a 16 in milk-glass dish, cap nut and finial; 1700 lm at 2700 K, switched with the table lamps by `LightSwitch_Wait` (toggle `waiting`);
  - two framed prints over the chairs, centre 1.42 m, in the kit's frame with prints from the art atlas that the living room's gallery does not use;
  - the foundation skirt under the exterior walls and the stoop.
  - `Room_WaitingRoom_collider.glb` has 3 hulls: the stoop and the two prints.
- **Lights.** Zone `waiting`: the ceiling fixture, both table lamps and the receiver's dial lamp, 2604 lm in all.
- **Receiver dial lamp.** `HiFi_TubeReceiver`'s `Receiver_DialLamp` is now a 4 lm, 2300 K amber pilot lamp with a 0.9 m range, standing for two 6.3 V pilot bulbs behind the dial glass (it was 20 lm warm white). `M_El_DialLit` glows amber to match. It is still parented to node `DialLamp` and switched by the `hifi` toggle.

### New ids

| Id | Triangles per LOD | Nodes | Hulls |
|---|---|---|---|
| `HiFi_Credenza` | 8176 / 5150 / 758 | `Door_Cane` (knife-hinge pin axis; about Y, negative opens, to −100°), `Door_SlideFront` (+X up to 0.33 m), `Door_SlideBack` (−X up to 0.33 m), `Records` (hide to empty the bay) | 20; one each under the three doors |
| `SmokingStand` | 10872 / 5374 / 1618 | `Spinner` (tray centre, about Y) > `Butts` (hide for a clean tray) | 3 |
| `CoatTree` | 19714 / 9008 / 2876 | `Fedora` (hide to remove) | 25; one under `Fedora` |
| `WallClock_Starburst` | 14546 / 5214 / 3484 | `HourHand`, `MinuteHand`, `SecondHand` (dial centre (0, 0, 0.0566), about Z, negative is clockwise; shipped at 10:09:36) | 1 |

- **HiFi_Credenza.** Danish-modern American walnut credenza, 1960: 1.60 × 0.46 × 0.62 m. The flat top (y = 0.620, usable x ±0.796, z ±0.226) takes a turntable and receiver side by side. Left bay: woven-cane door on brass knife hinges. Centre bay: two bypass sliding doors with brass finger cups. Right bay: open record compartment with 64 LP jackets. Turned, tapered legs in brass ferrules; hardboard back with two cord notches. Origin bottom centre, front +Z.
- **SmokingStand.** Floor smoking stand, 0.26 m diameter × 0.62 m: weighted black-enamel base with a chrome band, chrome column, ash receptacle under a dished bowl with three cigarette rests, push-button spinner tray with a Bakelite knob. Origin bottom centre.
- **CoatTree.** Bentwood coat tree, 1.80 m, dark-stained beech: three S-bent legs on a 0.72 m circle, umbrella ring at 0.30 m, enamelled drip pan, three large scroll hooks over three small ones. The fedora hangs on the front upper hook. Origin bottom centre, front +Z.
- **WallClock_Starburst.** 0.60 m starburst wall clock: walnut dial with brass index bars, 48 brass rays in two planes with ball tips. Wall item: origin at the centre of the back plane, face +Z.
- **Materials.** `M_WR_Cane` (alpha-tested, double-sided), `M_WR_Hardboard`, `M_WR_Records`, `M_WR_Chrome`, `M_WR_EnamelBlack`, `M_WR_CigPaper`, `M_WR_CigTip`, `M_WR_Char`, `M_WR_Ash`, `M_WR_BentBeech` (clearcoat), `M_WR_Felt` and `M_WR_Grosgrain` (sheen), plus kit walnut, brass and black materials.
- **Textures.** `T_WR_Cane_BC.png` / `_N.jpg` (tileable six-way pre-woven cane, 16 mm repeat) and `T_WR_Records_BC.jpg` (1024 LP atlas: 32 spines and 8 jacket faces, invented labels and titles).

## Zones and doors (`scene.json` and the walkthrough)

- **`zones`.** One polygon per room in layout xy, counter-clockwise: `living`, `hall` (the hallway and the range) and `waiting`. Neighbouring zones meet at the mid-thickness of the door between them (y −0.075 and y −13.675), so every walkable point, doorways included, lies in exactly one zone.
  ```json
  "zones": [{"name": "living", "polygon": [[0, -0.075], [5.5, -0.075], [5.5, 4.5], [0, 4.5]]}, …]
  ```
- **`doors`.** One entry per door leaf: the instance, its toggle and the two zones it joins. `outside` stands for the yard.
  ```json
  "doors": [{"instance": "Door_S_Leaf", "toggle": "door", "zones": ["living", "hall"]},
            {"instance": "Door_W_Leaf", "toggle": "door_waiting", "zones": ["hall", "waiting"]},
            {"instance": "Door_X_Leaf", "toggle": "door_exit", "zones": ["waiting", "outside"]}]
  ```
- **Lights.** Every light record carries `zone` (`living`, `hall` or `waiting`) and `group` (its toggle). A point or spot light reaches another zone only while a door joining the two zones is open. Window lights (the daylight rect lights and the sun) light only the living room.
- **Nav.** `nav.dynamic_holes` gives each door leaf's footprint per state of its toggle (open / closed). Merge the current state with the static holes.
- **In the walkthrough** (`viewer/room.html`):
  - The camera's zone is the zone polygon that holds it; inside a wall or a doorway gap it keeps the last zone. Lights are shown when they are on and in the camera's zone, or in a zone joined to it by an open door. Plan view shows every light.
  - Zones that own a window light (the living room) see daylight. In day mode a windowless zone (hall and range, waiting room) keeps the night look, and its fill is a low neutral ambient (0.35 of the look's fill, grey at the current white balance) instead of the cool skylight. The yard seen through the open exit door keeps the time of day.
  - The plan view opens on the whole house, fitted to the union of the zone polygons plus the outer walls (living room top right, hallway and range below, waiting room bottom right).

## Plug-in pipeline: node parents and moving-part colliders

### Node parents (`PARENTS`)

- A module in `tools/ext/` may export `PARENTS = {asset_id: {child_node: parent_node}}`. `ext.apply` merges every module's entries into `ext.PARENTS`, and `build.py` passes them to the writer with the LOD0 node pivots.
- Pivots stay in asset space, in the builders and in catalog.json. The writer (`gltf_writer._reparent`) moves each tagged child under its parent in the rest pose, with no rotation, and stores the child's translation as child pivot minus parent pivot.
- A parent that has no mesh in some LOD (a lower LOD drops the part) is written as an empty transform at its LOD0 pivot, so the chain is the same in every LOD. A parent with no pivot at all falls back to the asset origin with a warning. A parent cycle stops the build.
- Sockets and lights parented to a nested node stay relative to that node's pivot. `<Id>_lights.glb` repeats the same hierarchy of empty nodes, so a light re-parented in-engine lands in the right place.
- catalog.json lists each node with `pivot` (asset space) and, when nested, `parent`.
- In use: Prototype_Gunship (MainRotor > MainRotor_Teeter, TailBoom > TailRotor / Elevator, each breakable part > its BreakCap_<Part>_Part), Turret_Proto_Minigun (Turret_Yaw > Turret_Pitch > Barrels), TrafficController_Cabinet (Door > PolicePanel), RRCrossing_Gate (GateArm > ArmLamp_*_On/_Off), both telephone poles (Pole > Crossarm_* > Insulator_*), MG_M60 (BarrelAssembly > CarryHandle / Bipod_L / Bipod_R), Mount_M151_Pedestal (Yaw > Pitch), AmmoCan_762 (Lid > Latch), Gun_M60_Pedestal_Assembled (Yaw > Pitch > Gun / AmmoCan > …), F4B_Phantom (NoseGear > NoseSteer > NoseStrut > NoseWheels, MainGear_* > MainWheel_* / MainLegDoor_*, Stabilator > Stabilator_L / _R, Fin > Rudder, OuterWing_* > LEFlapOut_*, TailCone > DragChuteDoor, Nozzle_* > Nozzle_*_P00…P11) and AIM9B_Sidewinder (Fin_k > Rolleron_k).

### Moving-part colliders

- A builder marks a hull as belonging to a moving part by setting `hull.node` (and optionally `hull.pivot`; otherwise the LOD0 pivot of that node is used).
- `core.write_colliders` writes such hulls under an empty holder node with the same name as the mesh node, placed at the pivot, with the hull vertices relative to it. Holders nest through `PARENTS` exactly like the LOD files. Hulls without a node stay at the root, as before.
- In `<Id>_LOD0_UCX.glb` the same hulls are children of the real mesh node, so they move with it in Unreal.
- The catalog's collider record gains `"moving_hulls": {node: count}`, for example `{"GateArm": 5}`.
- In an engine, drive each holder from the mesh node of the same name (copy its local transform every frame, or parent the collider to it). The gallery viewer's collider overlay does exactly that.
- ConsoleTable (Drawer_1, Drawer_2) and MediaBuiltin (Door_1 to Door_4) already tagged their hulls, so their colliders now use holders too. The hulls' world positions are unchanged, and `room.py` and `room_check.py` read colliders through world transforms, so the assembled room is unaffected.

### Writer features: node extras, material variants, vertex colour

These are optional. A file whose builder does not use them is written byte for byte as before.

- **Node extras.** A builder can set `Mesh.extras` (a dict). On a tagged mesh (one with `Mesh.node`) it becomes that glTF node's `extras`, for example `{"hidden": true}` on the gunship's break caps. On an untagged mesh it goes to the root node's `extras`, for example the sandbag walls' `sandbag_layout`.
- **Material variants.** `MATS[name]["variants"] = {"VariantName": "M_Other", …}` writes `KHR_materials_variants`. The listed materials are added to the file after the ones in use, the variant names go in the file's extension block, and every primitive that uses `M_name` maps each variant to its material. `validate.py` allows the extension.
- **Vertex colour.** `Mesh.COL` (n × 3, 0–1) is written as `COLOR_0` (RGBA8, normalised). When a baked AO also exists the two are multiplied, and the AO edge refinement is skipped. `core.Mesh.copy` and `core.merge` carry COL; merged meshes without one get white.
- **Lightmap packing.** The lightmap packer tries the default 256-cell grid first and retries on a 512- and then a 1024-cell grid only when the charts do not all fit. The catalog's `lightmap` record notes the `grid` when it is not 256.
- **Wind attribute.** `Mesh.WIND` (n × 4, 0–1) is written as the custom vertex attribute `_WIND` (RGBA8, normalised). It survives the lightmap split, `core.Mesh.copy` and `core.merge` (merged meshes without one get zeros), and its presence skips the AO edge refinement. See [Wind](#wind-_wind) for the channel layout.

## Prototype gunship (`tools/ext/aircraft.py`)

- **Ids.** `Prototype_Gunship` (LOD0 to LOD3: 94,895 / 34,993 / 8,829 / 2,160 triangles), `Prototype_RotorBlur_Main` and `Prototype_RotorBlur_Tail` (translucent motion-blur discs, no collider).
- **Frame.** A 1962 tandem-seat test article (invented maker Argent Rotorcraft). Origin on the ground under the mast, skid bottoms at y = 0, nose +Z, port (left) = +X. Fuselage 13.6 m, main rotor 13.41 m, tail rotor 2.59 m on the port side.
- **Nodes.**
  - MainRotor, pivot (0, 3.98, 0): spin about +Y. Its child MainRotor_Teeter teeters about X at the same pivot.
  - TailRotor, pivot (0.375, 2.86, −8.19): spin about +X. It is a child of TailBoom.
  - Elevator, pivot (0, 1.40, −5.27): pitch about X. It is a child of TailBoom.
  - SearchLight retracts about X. Beacon spins about +Y.
  - Canopy_Gunner hinges on the left (port) sill and Canopy_Pilot on the right sill. Their hinge axes are given in the description: about (−0.002, −0.139, 0.990) and (0, −0.167, 0.986). Open each by the sign that lifts its free edge: negative for the gunner, positive for the pilot.
  - Cockpit controls (Cyclic_, Collective_, Pedals_ for both stations, Sight_Gunner) and six gauge needles that rotate about their dial normals.
  - Cockpit_Pilot, Cockpit_Gunner, Cockpit_PilotSide and Airframe_Fittings are static grouping nodes at the origin, split off so each lightmap stays packable.
  - TailBoom, StubWing_L, StubWing_R, Exhaust and EngineCowl are the breakable parts, and BreakCap_* are their hidden break caps; see [Breakable gunship](#breakable-gunship-crash-parts).
- **Sockets.** Turret, HP_LO / LI / RI / RO (stub-wing hardpoints, lugs 0.356 m apart; HP_LO / LI ride StubWing_L and HP_RI / RO ride StubWing_R), GHW_L / R (ground-handling wheels), Seat_ and Eye_ for both stations, Cat_Pilot, Door_Gunner / Door_Pilot, Refuel, RotorBlurMain / RotorBlurTail (on MainRotor / TailRotor), and ReflectionProbe.
- **Glass.**
  - The canopy is two-surface 6 mm acrylic in `M_Proto_Canopy`: transmission 1.0, IOR 1.49, a scratch and haze roughness map and a light blue-grey tint. LOD3 swaps it for an opaque canopy.
  - SOCKET_ReflectionProbe sits at the cockpit, (0, 2.04, 2.04), with box half-extents 0.55 × 0.60 × 1.60 m. Use its capture as the canopy's environment map. The gallery viewer does this with a box-projected cube capture taken once per load.
- **Lights.** Nine in `_lights.glb`: wing-tip nav (red and green, nodes StubWing_L / StubWing_R), the white tail light (node TailBoom), the red beacon (node Beacon), the search/landing spot (node SearchLight, casts shadows), and dim red-white cockpit floods and instrument lights.
- **Colliders.** 30 hulls: fuselage, canopy, boom, fin, elevator, wings, racks, skids, cross tubes, mast and hub, tail gearbox, exhaust stack, grille panel and the chin-turret volume. No hull spans a break joint. Rotor blades have none, and stores bring their own.

### Breakable gunship (crash parts)

The crash system can throw off the tail boom, both stub wings, the exhaust stack and the oil-cooler grille panel. Each is its own node with its pivot on the joint it breaks from. The intact aircraft is the same geometry as before, only regrouped.

```
Prototype_Gunship                      root
├─ TailBoom          (0, 1.314, −2.900)   boom aft of station z −2.90, fin, tail skid, tail light, gearboxes, whip
│  ├─ TailRotor      (0.375, 2.86, −8.19)
│  ├─ Elevator       (0, 1.40, −5.27)
│  └─ BreakCap_TailBoom_Part
├─ StubWing_L        (0.439, 1.42, −0.045)  wing, pylons, racks, nav light; SOCKET_HP_LO, HP_LI
│  └─ BreakCap_StubWing_L_Part
├─ StubWing_R        (−0.439, 1.42, −0.045) SOCKET_HP_RI, HP_RO
│  └─ BreakCap_StubWing_R_Part
├─ Exhaust           (0, 2.318, −2.312)   stack and soot liner, pivot at the mounting flange
│  └─ BreakCap_Exhaust_Part
├─ EngineCowl        (0, 2.846, −1.950)   bolt-on grille panel on the cowl top (not in LOD3)
│  └─ BreakCap_EngineCowl_Part
├─ BreakCap_TailBoom_Body, BreakCap_StubWing_L_Body, BreakCap_StubWing_R_Body,
│  BreakCap_Exhaust_Body, BreakCap_EngineCowl_Body   (at the root, at the same joint pivots)
└─ MainRotor, canopies, cockpit nodes, … as above
```

- **Pivots.** The wing pivots are on the root rib at the fuselage skin, at the root-chord midpoint. The boom pivot is on the centreline at the joint station. Each cap node sits at its part's pivot, so a `_Part` cap has zero translation under its part.
- **Break caps.** Every joint has two closed caps: torn skin, bent stringers, exposed frame and a scorched interior. `BreakCap_<Part>_Body` stays on the airframe and `BreakCap_<Part>_Part` leaves with the part. They reuse texels of the existing atlases, so they add no texture. The caps sit inside the intact skin, so a viewer that ignores the convention still draws the intact aircraft.
- **Extras convention.** Each cap node carries glTF node extras:
  ```json
  {"hidden": true, "break_cap": "TailBoom", "side": "Body"}
  ```
  `break_cap` names the part and `side` is `Body` or `Part`. Treat `hidden: true` as "start hidden". Engines that drop extras can match by name instead: every node named `BreakCap_*` starts hidden.
- **Per LOD.** LOD0 has the full caps. LOD1 has one closure polygon per boom and wing cap (no exhaust or grille caps). LOD2 has a torn lip and closure plate for the boom, wings and exhaust, plus a scorched deck patch. LOD3 has the same part nodes and no caps.
- **Colliders.** The hulls of each part sit under a holder of the same name in `_collider.glb` (`moving_hulls`: TailBoom 5, Elevator 1 under TailBoom, StubWing_L 3, StubWing_R 3, Exhaust 1, EngineCowl 1). No hull spans a joint.
- **In a game.**
  1. At load, hide every node whose extras say `hidden: true` (or whose name starts with `BreakCap_`).
  2. When a part breaks, detach its node keeping its world transform, and give it a rigid body built from the hulls under the holder of the same name.
  3. Show both caps of that joint: `BreakCap_<Part>_Body` on the airframe and `BreakCap_<Part>_Part` on the part.
  4. Everything under the part goes with it: TailRotor and Elevator with the boom, the stores on SOCKET_HP_* with their wing, and the nav and tail lights once re-parented onto their nodes.
- The gallery viewer's **Break apart** toggle does this: the parts drift off their joints with a small tumble and the caps appear.

## Ordnance and ground equipment (`tools/ext/ordnance.py`)

- **Turret_Proto_Minigun** attaches at SOCKET_Turret with identity rotation and hangs in −Y.
  - Nodes nest Turret_Yaw > Turret_Pitch > Barrels:
    - Turret_Yaw, pivot (0, 0, 0): about Y, ±110°.
    - Turret_Pitch, pivot (0, −0.155, 0.2): about X, from +20° up to −50° down; up is a negative rotation about +X.
    - Barrels: spin about +Z.
  - Sockets Muzzle and Ejection ride Turret_Pitch.
  - 3 hulls.
- **RocketPod_19 and RocketPod_7** (2.75 in launchers) attach at SOCKET_HP_* with identity rotation. The origin is the lug midpoint on top of the skin. Sockets Tube_00 to Tube_18 (or Tube_06) sit at each tube mouth, with +Z the launch direction. 2 hulls each.
- **Rocket_275** is the rocket in flight, origin at the centre of mass, +Z forward.
  - Nodes Fin_0 to Fin_3 are hinged at the nozzle. Rotate Fin_k by +68° about its tangential axis (−sin a, cos a, 0) to fold it.
  - Socket Exhaust, with +Z pointing aft.
- **GroundHandlingWheels_Proto** attaches at SOCKET_GHW_L and GHW_R; one asset serves both sides. Node Lever is modelled raised; rotate it −40° about +X to lower the handle.
- **RotorTieDown_Proto and IntakeCovers_Proto** are authored in Prototype_Gunship space: give them the airframe's transform.
  - The tie-down fits the default rotor pose.
  - The intake covers have nodes IntakeCover_L / _R; hide or animate them away to remove the covers.

## F-4B Phantom II (`tools/ext/jet.py`)

- **Id.** `F4B_Phantom` (Vehicles; LOD0 to LOD3: 97,892 / 43,592 / 11,892 / 2,728 triangles; 84 nodes, 10 lights, 25 sockets, 38 hulls).
- **What.** A US Navy F-4B Phantom II (F4H-1 until September 1962) carrier fighter as delivered late 1962: gloss light gull grey FS 16440 over gloss insignia white FS 17875, satin black radome and anti-glare panel, red-edged white gear doors, red speed brakes and wells, bare heat-stained metal round the J79 afterburner cans and nozzles. The markings (modex 107, tail code KZ in a cat-head badge, VF-269) are invented and match no real unit or aircraft. All markings and stencils are painted into the base colour; there is no decal geometry. Visual model only: the cockpit is a low-poly open shell.
- **Frame.** Metres, +Y up, nose +Z, port (left) = +X. The origin is on the ground on the centreline at the main-axle station, tyre bottoms at y = 0.
  - **Stance.** The aircraft sits nose-high on its catapult-extended nose strut: the whole airframe is pitched 4.61° nose-up about the main-axle line (0, 0.381, 0). Every pivot, axis and socket below is in that pitched frame.
  - Length 17.76 m (+0.26 m pitot), span 11.71 m (8.41 m folded), 4.46 m to the fin tip as posed, main track 5.46 m, wheelbase 6.30 m.
- **Nodes and controls.** Every `*_L` node has a `*_R` twin with x mirrored and the axis mirrored to (x, −y, −z), so the same signed angle moves both sides symmetrically (ailerons: opposite signs). Rotations are right-handed about the axis. Where a node carries extras, the extras are the reference; every pivot and axis is also listed in the catalog description.

  | Node | Motion | Axis | Range / extras |
  |---|---|---|---|
  | MainGear_L / _R | retract inboard; the wheel lies flat in the wing root. MainWheel_* and MainLegDoor_* ride it | (0.388, −0.3125, 0.8671) | extras `control: "gear"`, `range_deg` [−98.24, 0]: −98.24 = up |
  | MainWellDoor_L / _R | wheel-well door, hinged on its inboard edge | (0, −0.0332, −0.9995) | extras `control: "gear"`, `range_deg` [−82, 0]: 0 = open (gear down), −82 = closed flush (gear up) |
  | NoseGear | retract aft; NoseLegDoor rides it | +X | +90° |
  | NoseStrut | compress the 20 in (0.508 m) catapult extension before NoseGear retracts | (0, 0.997, −0.080) | slide +0.508 m |
  | NoseSteer | steer (positive = wheels to port) | (0, 0.997, −0.080) | ±70° |
  | NoseDoor_L / _R | modelled hanging open | (0, 0.080, 0.997) | −90° closes |
  | OuterWing_L / _R | wing fold at x 4.13, tip up and over | (0, 0.080, 0.997) | +100° |
  | Flap_L / _R | trailing edge down | (0.929, −0.030, −0.369) | −30° |
  | LEFlapIn_* / LEFlapOut_* | leading-edge droop (LEFlapOut rides OuterWing) | in the description | +30° |
  | Aileron_L / _R | positive = trailing edge up | (0.929, −0.030, −0.369) | ±20° |
  | Spoiler_L / _R | raise | (0.866, −0.064, −0.496) | +45° |
  | Stabilator | spindle; Stabilator_L / _R ride it | +X | extras `control: "stabilator"`, `range_deg` [−10, 18], positive = trailing edge up |
  | Rudder | positive = trailing edge to starboard; rides Fin | (0, 0.901, −0.433) | ±30° |
  | SpeedBrake_L / _R | front-hinged, trailing edge down | in extras | extras `control: "speedbrake"`, `range_deg` [−55, 0] |
  | Canopy_Front, Canopy_Rear | front edge up | +X | −40° |
  | Tailhook | hook point down and aft | +X | −30° |
  | RefuelProbe, RATDoor, DragChuteDoor | extend / open | in the description | −40°, +60°, +60° |
  | Nozzle_L / _R | petal holder (static) | – | extras `control: "nozzle"`, `range` [0, 1], `exit_diameter_m` [0.62, 0.86] |
  | Nozzle_*_P00 … P11 | 12 petals each; rotate control × 15.6° about the petal's own hinge axis | in extras | extras `axis`, `deg_at_1` 15.6 |
  | TurbineGlow_L / _R | emissive turbine disc (M_F4_TurbineGlow), 1.27 m inside the exit | – | drive emissive strength with throttle |

  - Retract the gear in this order: nose strut, then nose and main legs, then the doors (MainWellDoor at −82, NoseDoor at −90). Lower it in reverse.
  - At LOD3 the nozzle petals are one static cone.
- **Breakable parts.** Same convention as the [gunship](#breakable-gunship-crash-parts): each part pivots on its joint, and the intact aircraft is the same geometry.
  ```
  F4B_Phantom                               root
  ├─ Radome          (0, 2.682, 8.593)      with the pitot
  ├─ TailCone        (0, 2.243, −6.992)     > DragChuteDoor
  ├─ Fin             (0, 2.808, −4.610)     > Rudder
  ├─ OuterWing_L/_R  (±4.130, 1.722, 0.243) at the fold, > LEFlapOut_*, nav light
  └─ Stabilator      (0, 2.043, −5.752)     > Stabilator_L/_R (±0.300 at the root)
  ```
  - Each joint has `BreakCap_<Part>_Body` (stays; the stabilator body caps ride Stabilator) and `BreakCap_<Part>_Part` (under the part), material `M_F4_BreakCap`, with extras `{"hidden": true, "break_cap": "<Part>", "side": "Body" | "Part"}`. Show both when the part detaches. The caps sit inside the intact skin. LOD0–LOD2 have them; LOD3 has none.
- **Sockets.** All carry the 4.61° nose-up pitch (rotation −4.61° about +X) except Boarding, which sits level on the ground. +Z is forward unless noted.
  - Sta1 / Sta9 (±3.550, 1.493, −0.190): outboard pylons (370 gal tanks).
  - Sta2 / Sta8 (±2.130, 1.527, 0.911): inboard pylons (LAU-7 rails, AIM-9B).
  - Sta5 (0, 1.305, 1.079): centreline pylon (600 gal tank), on the flat belly.
  - Sta1/2/8/9 sit on level pylon attach pads (pad bottom = socket).
  - Well_LF / RF (±0.760, 1.587, 3.565) and Well_LR / RR (±0.760, 1.290, −0.123): the AIM-7D hook faces in four semi-recessed troughs with 45° wing and fin slots.
  - Exhaust_L / _R (±0.560, 1.489, −3.420): the closed nozzle's exit centre, +Z aft. TurbineFace_L / _R (±0.560, 1.591, −2.154), +Z aft.
  - Seat_Front / Eye_Front, Seat_Rear / Eye_Rear, Refuel (rides RefuelProbe), Bridle_L / _R (catapult bridle hooks under the wing roots), Holdback (+Z aft), HookPoint (rides Tailhook), DragChute (rides DragChuteDoor, +Z aft), Boarding (2.05, 0, 6.01).
  - ReflectionProbe (0, 3.319, 5.718), box half-extents 0.65 × 0.55 × 1.55 m: use its capture as the canopy's environment map.
- **Glass.** 8 mm two-surface acrylic canopies in `M_F4_Canopy` (dark grey-green tint, transmission 0.25, IOR 1.49, clearcoat, alpha-blended fallback). LOD3 swaps them for `M_F4_CanopyOpaque`.
- **Materials.** `M_F4_Exterior` (atlas `T_F4_Ext_BC` 4096, `T_F4_Ext_N` / `_ORM` 2048, unique UVs on the port and centre parts), `M_F4_Exterior_R` (the mirrored starboard parts: same UVs, N and ORM, own base colour `T_F4_Ext_BC_R` with the starboard markings), `M_F4_Canopy`, `M_F4_LensRed` / `Green` / `Clear`, `M_F4_TurbineGlow`, `M_F4_BreakCap`. 8 draw calls at LOD0.
- **Lights.** Ten in `_lights.glb`: red port and green starboard nav (nodes OuterWing_L / _R), the white tail light (node Fin), red top and bottom anti-collision beacons, two trunk formation lights, the nose taxi spot (node NoseSteer, 5000 lm, casts shadows) and two red cockpit floods.
- **Colliders.** 38 hulls: fuselage segments, radome, tail cone, windscreen, each canopy, trunks, nozzles, inner and outer wings, stabilators, fin, gear legs, wheels and doors, tailhook. No hull spans a break joint. 24 ride their nodes under holders (TailCone, Radome, both canopies, Nozzle_*, OuterWing_*, Stabilator_*, Fin, MainGear_*, MainWheel_*, MainLegDoor_*, MainWellDoor_*, NoseGear, NoseSteer, NoseStrut, NoseWheels, Tailhook).

## F-4B stores and FX (`tools/ext/jet_stores.py`)

Visual models only. Every store attaches with identity rotation at the socket named in its catalog `placement`; the frames and clearances were checked against the F-4B in eight states (gear up and down, flaps −30° with speed brakes −55°, nozzle 0 and 1). No store penetrates the airframe in any of them; the tightest gap is 25 mm (MainWellDoor under the Sta2/8 pylon, gear up).

| Id | LODs (triangles) | Attaches to | Nodes and sockets | Hulls |
|---|---|---|---|---|
| `Pylon_F4_Inboard` | 2,892 / 1,316 / 532 | F4B_Phantom SOCKET_Sta2 / Sta8 | Rail_L / Rail_R (LAU-7 rails canted 45°, hide both for a clean pylon); SafetyPin; SOCKET_Store (0, −0.36, 0), SOCKET_Rail_L / _R (ride the rails) | 3 (one per rail under its holder) |
| `Pylon_F4_Outboard` | 1,692 / 776 / 292 | SOCKET_Sta1 / Sta9 | SafetyPin; SOCKET_Store (0, −0.30, 0) | 1 |
| `Pylon_F4_Centerline` | 1,692 / 776 / 292 | SOCKET_Sta5 | SafetyPin; SOCKET_Store (0, −0.18, 0) | 1 |
| `Tank_F4_370` | 2,580 / 1,092 / 424 | Pylon_F4_Outboard SOCKET_Store | Flange (modelled on the +X side: on the right wing, Sta9, rotate it 180° about +Z) | 2 |
| `Tank_F4_600` | 2,704 / 1,120 / 408 | Pylon_F4_Centerline SOCKET_Store | – | 2 |
| `AIM9B_Sidewinder` | 2,694 / 1,460 / 440 | Pylon_F4_Inboard SOCKET_Rail_L / _R | Canard_0…3 (rotate about the radial axis), Fin_0…3 > Rolleron_0…3 (spin about the fin normal), DomeCover; SOCKET_Exhaust (+Z aft), SOCKET_Seeker | 5 |
| `AIM7D_Sparrow` | 3,020 / 1,612 / 536 | F4B_Phantom SOCKET_Well_LF / RF / LR / RR | Wing_0…3 (rotate about the radial axis), Fin_0…3; SOCKET_Exhaust (+Z aft), SOCKET_Seeker | 6 |
| `F4B_Burner_Plume` | 84 / 34 | F4B_Phantom SOCKET_Exhaust_L / _R | Plume_Core, Plume_Flame, Plume_Diamonds (pivots at the open lip, 33 mm aft of the socket), TurbineFace (hidden); BurnerGlow light (90,000 lm, node Plume_Flame) | – |
| `F4B_Dry_Exhaust` | 84 / 34 | F4B_Phantom SOCKET_Exhaust_L / _R | Dry_Glow, Dry_Smoke (9 m charcoal trail), TurbineFace (hidden) | – |

- **Loadouts.** Clean: nothing. Full: 4 × AIM-7D in the wells; Pylon_F4_Inboard on Sta2 / Sta8, each with 2 × AIM-9B on its rails; Pylon_F4_Outboard and a 370 gal tank on Sta1 / Sta9; Pylon_F4_Centerline and the 600 gal tank on Sta5. Intercept: the AIM-7Ds and the inboard pylons with their AIM-9Bs, no tanks.
- **Remove before flight.** SafetyPin on every pylon and DomeCover on the AIM-9B carry extras `remove_before_flight: true`: hide them in flight.
- **Missile bands.** `M_F4S_BandWarhead` and `M_F4S_BandMotor` switch with `KHR_materials_variants`: Live (yellow warhead, brown motor), Practice (blue warhead band), Inert (both blue).
- **Materials.** Pylons, tanks and missiles share one atlas, `M_F4S_Atlas` (`T_F4S_BC` / `_N` / `_ORM`), plus the band materials and `M_F4S_Dome` (the AIM-9B seeker).
- **Exhaust FX.** Use F4B_Burner_Plume with the nozzle at 1 (0.86 m exit) and F4B_Dry_Exhaust with it at 0 (0.62 m exit). For a nozzle in between, scale X / Y by exit diameter / 0.86 (plume) or / 0.62 (dry); scale the plume's Z for thrust.
  - The plume cards (`M_F4S_PlumeCore`, `_Cap`, `_Flame`, `_Diamonds`) and the dry glow (`M_F4S_DryGlow`, `M_F4S_DryCap`) are unlit, blended and double-sided with premultiplied textures: draw them additively. `M_F4S_DrySmoke` is lit, with normal alpha blending.
  - TurbineFace (`M_F4S_TurbineFace`) is hidden by default (extras `hidden: true`), because F4B_Phantom carries its own TurbineGlow discs. Show it only on an airframe without one.
  - Neither FX has a collider. Only the plume has a light.

## M60 machine gun, pedestal mount and ammo can (`tools/ext/mg.py`)

- **Ids.** All are in the Weapons category.
  - `MG_M60`: the US 7.62 mm M60, early-1960s pattern, 1105 mm long. 4 LODs (first person, third person, world, far).
  - `Mount_M151_Pedestal`: the pintle-post mount for the M151 jeep's rear bed. 3 LODs.
  - `AmmoCan_762`: a steel 7.62 mm ammunition can (M19A1 class), lid open, with a short belt hanging out. 3 LODs.
  - `Gun_M60_Pedestal_Assembled`: the three put together at the socket transforms, in the mount's frame. 4 LODs.
- **Materials.** Two unique-UV atlases at 2048: `M_MG_Gun` (parkerized steel and fibreglass furniture, `T_MG_Gun_BC/N/ORM`) and `M_MG_OD` (Army OD paint, brass, links, `T_MG_OD_BC/N/ORM`). The gun is one draw call, the mount and can one each, the assembly two. Maker, serial and lot markings are invented.

### MG_M60

The weapon frame: bore +Z, +Y up, +X is the gun's left (feed side). The origin is the Grip_R socket. Nodes translate only, so rotate each in place about its pivot.

```
MG_M60
├─ FeedCover        about +X at its front hinge; +85° opens
├─ BarrelAssembly   slides +Z out of the receiver (barrel change)
│  ├─ CarryHandle   about +Z (the bore axis); +60° raises it from its folded-left rest
│  ├─ Bipod_L       +90° about SOCKET_Bipod_L_Axis local +X = (cos 14°, sin 14°, 0) deploys it
│  └─ Bipod_R       +90° about SOCKET_Bipod_R_Axis local +X = (cos 14°, −sin 14°, 0) deploys it
├─ ChargingHandle   slides −Z, 120 mm
├─ Trigger          about +X
├─ RearSight        leaf, about +X; −90° folds it forward
├─ ShoulderRest     about +X; +90° flips it up
└─ EjectCover       dust cover over the ejection port, hinged along its bottom edge (axis parallel to +Z); positive swings it open outward
```

- **Rest pose.** Feed cover closed, bipod legs folded forward under the barrel, carry handle folded left, rear sight up.
- **Sockets.** Grip_R (origin), Support_L, Trigger_Finger (on Trigger), Shoulder, Cheek_Weld, Muzzle and Sight_Front (on BarrelAssembly), Sight (rear aperture, on RearSight), Eject (+Z is the ejection direction), FeedIn (belt entry on the feed-tray lip, +Z is belt travel), Mount (front mounting-lug pin), Sling_Front, Sling_Rear, and Bipod_L_Axis / Bipod_R_Axis (on the legs).
- **Colliders.** 8 hulls; FeedCover, BarrelAssembly, Bipod_L and Bipod_R have one each under holders.

### Mount_M151_Pedestal

```
Mount_M151_Pedestal        origin = base-plate centre on the bed floor
└─ Yaw     (0, 1.010, 0)   traverse about +Y at the post top
   └─ Pitch (0, 1.160, 0)  elevation about +X; a negative rotation raises the muzzle
```

- Elevation clears about −20° to +45° (node rotation about +20° to −45° about +X).
- **Sockets.** Gun (on Pitch, takes MG_M60's SOCKET_Mount), AmmoCan (on Pitch, takes AmmoCan_762's SOCKET_Tray), Base (the origin) and Gunner_Feet (0.56 m behind the post).
- **Colliders.** 7 hulls: 3 under Yaw and 2 under Pitch.

### AmmoCan_762

```
AmmoCan_762                     origin = bottom centre, long axis X
├─ Lid   (0.143, 0.172, 0)      about +Z at the hinge (+X end); authored open 112°, +112° closes
│  └─ Latch                     about +Z
└─ Belt                         hide it when the can is empty
```

- **Sockets.** BeltOut (+Z is belt travel), Tray (the origin; matches the mount's SOCKET_AmmoCan) and Handle (on Lid).
- **Colliders.** 3 hulls, one under Lid and one under Belt.

### Assembly

- To mount the gun yourself, put MG_M60 so that its SOCKET_Mount coincides with the mount's SOCKET_Gun, with identity rotation between the two sockets: gun transform = SOCKET_Gun (world) × inverse(SOCKET_Mount local). Do the same for the can with SOCKET_Tray onto SOCKET_AmmoCan. Parent both to Pitch so they traverse and elevate with it.
- `Gun_M60_Pedestal_Assembled` is that result, ready made. All node names are the source assets' names:
  ```
  Yaw > Pitch > Gun > FeedCover, BarrelAssembly > (CarryHandle, Bipod_L, Bipod_R), ChargingHandle, Trigger, RearSight, ShoulderRest, EjectCover
              > AmmoCan > Lid > Latch
                        > Belt
  ```
  Gun and AmmoCan sit at SOCKET_Gun and SOCKET_AmmoCan. The belt runs from the can up the mount's guide lip into the feed tray. The sockets are the mount's, the gun's (without Mount) and the can's as Can_BeltOut and Can_Handle. 17 hulls, 16 of them under holders (Yaw, Pitch, Gun, AmmoCan and the moving parts).
- `Sandbag_GunPit_Ring`'s SOCKET_MG_Base takes the mount's SOCKET_Base; the bore then sits 1.27 m above grade and clears the parapet.

## Sandbags (`tools/ext/sandbags.py`)

- **Ids.** All are in the Fortification category.
  - Single bags (3 LODs, the last a 20-triangle box): `Sandbag_Filled` (neck tied), `Sandbag_Filled_Laid` (the standard wall bag), `Sandbag_Filled_Slumped` (older, bottom-course shape), `Sandbag_Empty`, `Sandbag_Torn` (split, with spilt sand).
  - `Sandbag_Pile`: ten bags tipped off a truck (3 LODs, LOD2 one box per bag).
  - Walls (4 LODs): `Sandbag_Wall_1m` and `_2m` (1.13 m chest high), `Sandbag_Wall_Low` (0.63 m, 2 m long), `Sandbag_Wall_Corner` (90° outside corner), `Sandbag_Wall_FiringSlot` (2 m with a loophole), `Sandbag_Wall_Damaged` (Wall_2m after a blast, same frame), and `Sandbag_GunPit_Ring` (a 2.5 m machine-gun pit with a rear entrance).
- **Frame.** Origin at the bottom centre of the footprint, wall along X, front (enemy side) +Z. Single bags: origin at the bag's bottom centre, length along X.
- **Build.** Each wall or stack is one merged mesh with one material, so one draw call. Running bond, with headers and stretchers alternating. The front face is battered 1:4 and the back 1:10. LOD2 is a ridged prism and LOD3 a plain battered prism, both carrying a baked bag pattern.

### Conditions

- Four materials share the same mesh and UVs: `M_Sandbag_New` (the default in every file), `M_Sandbag_Weathered`, `M_Sandbag_Wet` and `M_Sandbag_Rot`.
- Every sandbag GLB lists all four through `KHR_materials_variants`, with variants named New, Weathered, Wet and Rot. Select a variant to swap the material.
- **Fallback.** Engines without the extension swap by material name: replace `M_Sandbag_New` with `M_Sandbag_Weathered`, `_Wet` or `_Rot`. The three extra materials are in every file and in `materials.json`.
- **Texture cost.** One shared 1024 atlas set:
  - `T_Sandbag_N` (1024) and `T_Sandbag_ORM` (512) serve every condition;
  - each condition adds only its base colour, `T_Sandbag_<Cond>_BC` (1024, 120–155 KB as JPEG; about 0.7 MB on the GPU as BC1 with mips);
  - one condition loaded costs three maps; all four cost six.
- The conditions also differ in factors: Wet has roughness 0.62 and normal strength 1.1, Weathered and Rot have weaker normals.

### Destruction layout (`sandbag_layout`)

The pile, walls and gun pit draw as one merged mesh. On a hit, the game swaps it for individual physics bags. The root node of every LOD file carries the layout in its glTF extras:

```json
{"sandbag_layout": {
  "format": ["variant", "x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg", "sx", "sy", "sz", "tint"],
  "transform": "asset space; M = T(x,y,z) * Ry(yaw) * Rz(pitch) * Rx(roll) * S(sx,sy,sz) …",
  "variants": ["Sandbag_Filled_Laid", "Sandbag_Filled_Slumped"],
  "count": 88,
  "bags": [[0, -1.001, -0.012, 0.213, 92.7, -1.3, 1.6, 0.917, 1.088, 1.229, 0.97], …],
  "hidden": [ … row indices … ]}}
```

- One row per bag. `variant` indexes this file's own `variants` list of asset ids, so the order can differ between files.
- Position is the bag's local origin (bottom centre) in asset space. Rotation is yaw about +Y, then pitch about the bag's +Z, then roll about its +X, in degrees: R = Ry(yaw) · Rz(pitch) · Rx(roll). Scale is non-uniform, in the bag's own frame (length x, height y, width z).
- `tint` is the bag's COLOR_0 brightness in the merged mesh; apply it to the physics bag so it matches.
- `hidden` lists core bags that have no triangle in that LOD's merged mesh. They are still real bags, so spawn them too.
- Counts: Wall_1m 44, Wall_2m 88, Wall_Low 34, Corner 87, FiringSlot 88, Damaged 79, GunPit_Ring 334, Pile 10.
- **The swap.** Hide or remove the merged mesh and its hulls, then spawn the variant asset (Sandbag_Filled_Laid and so on) at M for each row, as a rigid body of about 15 kg. Sandbag_Wall_Damaged can also replace Sandbag_Wall_2m at the same transform after a blast.

### Tiling and sockets

- **End_L / End_R** on the straight walls, the firing slot, the damaged wall and the corner. Put SOCKET_End_L of the next segment on SOCKET_End_R of the last. Alternate courses overhang End_L by half a bag and leave the matching gap at End_R, so the bond continues across the joint. The corner's End_R is rotated +90° about Y, so the next segment runs toward −Z with its front +X.
- **Loophole** (Sandbag_Wall_FiringSlot): at the sill centre, 0.875 m up, looking +Z.
- **MG_Base** and **Entrance** (Sandbag_GunPit_Ring): MG_Base takes Mount_M151_Pedestal's SOCKET_Base; Entrance is at the rear gap.

### Shadows

The merged walls keep only the triangles that can be seen from above the ground. Bag faces underneath and inside are culled, so the shells are open. Render their shadows from front faces or two-sided. If shadow casting uses back faces only, light leaks through the walls.

## Street signals and grade crossing (`tools/ext/streetsignals.py`)

- **Ids.** TrafficSignal_Pedestal, TrafficSignal_Head3_Span, TrafficController_Cabinet, RRCrossing_FlasherMast and RRCrossing_Gate. All are about 1960, with incandescent lamps.
- **Lamp convention.**
  - Every lamp is a pair of nodes at the same pivot (the lens centre): `<name>_Off` (dark glass) and `<name>_On` (emissive, 0.6 mm proud of the Off insert).
  - Show exactly one of each pair. The lights in `_lights.glb` are parented to the `_On` nodes, so enable a light only while its `_On` node is shown.
- **TrafficSignal_Pedestal.**
  - Lamp_R_F / Y_F / G_F face +Z and Lamp_R_B / Y_B / G_B face −Z. Walk and DontWalk are on the pedestrian signal facing +X.
  - A typical cycle is red, green, yellow, with WALK during red and DONT WALK otherwise.
  - Sockets: PushButton, PedSignal, Head_F, Head_B and BaseDoor. 6 hulls.
- **TrafficSignal_Head3_Span.**
  - The origin is on the span wire (SOCKET_SpanWire); the wire runs along X and the head hangs in −Y, facing +Z.
  - Lamp_R / Y / G pairs, plus socket Head. 2 hulls.
- **TrafficController_Cabinet.**
  - Door opens by a negative rotation about +Y, up to −110°. Its child PolicePanel opens the same way, up to −100°. Hide Padlock before opening the door.
  - The door hull rides the Door node (`moving_hulls: {"Door": 1}`).
- **RRCrossing_FlasherMast.**
  - Flash_L (the −X pair, front and back) and Flash_R (+X) alternate about 45 times a minute.
  - Sockets: Bell, JunctionBox and Lights. 11 hulls.
- **RRCrossing_Gate.**
  - The same mast plus a gate mechanism. Node GateArm has its pivot at (0, 1.15, 0.60) on the shaft and is authored lowered, pointing −X across the road.
  - To raise it, rotate about +Z by a negative angle, −85° to −90°.
  - Arm lamps are children of GateArm: ArmLamp_1 flashes with Flash_L, ArmLamp_2 with Flash_R, and ArmLamp_Tip burns steady.
  - 17 hulls; the five on the arm and counterweight sit under a GateArm holder (`moving_hulls: {"GateArm": 5}`).
  - Socket ArmTip rides GateArm.

## Utility poles (`tools/ext/utilitypoles.py`)

- **Ids.** TelephonePole_Crossarm (two crossarms) and TelephonePole_Bare (one crossarm, with the holes of a removed second arm). Each is a class 4, 35 ft creosoted pine pole, 8.90 m above grade.
- **Frame.** The origin is at grade on the pole axis. +Z faces the street, and the line (wires) runs along Z.
- **Nodes.**
  - The hierarchy is Pole (pivot at grade) > Crossarm_Upper / Crossarm_Lower (pivot at the arm centre) > Insulator_<arm>_<pin> (pivot at the insulator base, pins 1 to 6 from −X to +X).
  - Drop an arm or knock an insulator off by animating or detaching its node.
- **Glass.** The insulators use `M_Pole_GlassAqua`, `M_Pole_GlassGreen` and `M_Pole_GlassPurple`, all transmissive with IOR 1.52.
- **Sockets.** Wire_<arm>_<pin> sit at each insulator's wire groove, parented to the insulator. Climb_Base and Climb_Top are on Pole.
- **Colliders.** Four stacked hulls follow the taper and sweep (under Pole), plus one box per crossarm (under its Crossarm node). Insulators have none. There are no wires or cables.

## Outhouse (`tools/ext/outhouse.py`)

- **Id.** `Outhouse`, category Architecture. 1.1 × 1.2 m, 2.1 m to the high front eave. LOD0–LOD3: 11,524 / 4,576 / 1,070 / 72 triangles; textures about 1.7 MB (`T_Outhouse_*`).
- **Build.** A 2×4-framed box sheathed in weathered, patchwork, butt-jointed vertical boards, every board its own geometry. A single-slope corrugated-iron roof falls to the back, with an open vent gap under the front eave. A cat head and a star are cut right through the door. Inside: a one-hole bench seat with a hinged lid, a screened back vent under a weather hood, toilet paper on a nail and an old Tri-Parish Mercantile catalogue. Two timber skids and a loose step board.
- **Materials.** Seven: `M_Outhouse_Wood`, `M_Outhouse_WoodIn`, `M_Outhouse_Metal`, `M_Outhouse_Decal`, `M_Outhouse_Card`, `M_Outhouse_Props` and `M_Outhouse_Void`. `M_Outhouse_WoodIn` is the same wood with a base colour factor of 0.125, so by day the cutouts read dark against the interior.
- **Nodes.** All are in the rest pose; the root holds the skids and the floor.

  | Node | Parent | Pivot | Motion |
  |---|---|---|---|
  | Wall_Front / Wall_Back / Wall_Left / Wall_Right | root | bottom outer edge of the wall | fall outward: Front +90° about X, Back −90° about X, Left +90° about Z, Right −90° about Z |
  | Door | Wall_Front | strap-hinge axis, x −0.3075, z 0.6035 | opens −100° about +Y (swings out) |
  | TurnButton | Wall_Front | its nail | −78° about +Z latches it across the door edge |
  | Roof | root | centre | free body |
  | Seat > Lid | root > Seat | Seat: floor under the seat box; Lid: back edge | Lid opens −96° about +X |
  | Step | root | | loose board |

- **Sockets.** Door_Handle and CatCutout ride the Door; Seat rides Seat; Lamp_Hook rides the Roof; Interior_Center and Entrance (facing out, rotated 180°) are at the root.
- **Night.** Hang a warm point light on SOCKET_Lamp_Hook. It shines out through the cat, the star, the eave gap and the board gaps, and throws the cat and star onto the ground in front. The projection lands upside down because the lamp hangs above the cutout.
- **Colliders.** 13 hulls, each riding its node (`collider.moving_hulls`): four on Wall_Front, one on each other wall, and one each on Door, Seat, Lid, Step and Roof. The floor and skids hull stays at the root.
- **Destruction data.** The root node's extras hold `outhouse_destruction`:
  - `total_mass_kg` (221.8);
  - `panels`: one entry per breakable node, with `mass_kg`, `center`, `size`, `pivot`, its `fall` (axis and degrees) or `hinge` (axis and open_deg), and `children`;
  - `boards`: 75 sheathing and door boards in their rest pose. Each has `node`, centre `c`, rotation `q` (x, y, z, w; the columns are U across the board, V along the grain and W out of the face), `wlt` (width, length and thickness) and `cut` (true for a notched board).

  On a blast, either drop the panel nodes on their fall axes, or hide a panel and spawn one loose board per `boards` row as rigid bodies.

## Vegetation (`tools/ext/trees_pine.py`, `trees_broadleaf.py`, `understory.py`)

The natural vegetation of rural Louisiana around 1962: piney-woods uplands, live-oak home places and cypress-tupelo swamp. All 34 ids are in the Vegetation category. They are built to be instanced by the thousand: a mature tree is two materials and two draw calls at every distance (one at the impostor), and all variants of a species share one texture set.

### Ids

| Species | Ids | Height | LOD0 triangles | Notes |
|---|---|---|---|---|
| Loblolly pine (*Pinus taeda*) | Pine_Loblolly_A / B / C, Pine_Loblolly_Young | 22–27 m; young 7.6 m | 8.7–8.9k; young 4.7k | the commonest tree of the region; self-pruned straight bole, high crown |
| Longleaf pine (*P. palustris*) | Pine_Longleaf_A / B, Pine_Longleaf_GrassStage | 26–28.5 m; grass stage 0.85 m | 4.4–4.7k; grass stage 272 | open savanna pine, long needle tufts at branch ends; the grass stage is a seedling |
| Dead pine | Pine_Snag, Log_Pine_Fallen | 15.5 m snag; 9.6 m log | 1.7k; 1.1k | bare grey wood, broken top |
| Southern live oak (*Quercus virginiana*) | Oak_Live_A / B, Oak_Live_Young | 11.5–13 m tall, 25–32 m spread; young 5.5 m | 19.7k; young 4.9k | the hero tree: low massive limbs, wide dome. 25 hulls including the big low limbs |
| Bald cypress (*Taxodium distichum*) | Cypress_Bald_A / B, Cypress_Bald_OldStump, Cypress_Knees_Cluster | 22.5–25.5 m | 11.6–11.9k; stump 2.0k; knees 1.4k | buttressed, fluted base and feathery foliage. Summer / Fall (rusty orange) |
| Sweetgum (*Liquidambar styraciflua*) | Sweetgum_A / B | 19–22 m | 8.4–8.8k | star-leaf bottomland tree with gumballs. Summer / Fall (red, purple, orange, yellow) |
| Understory | Palmetto_Dwarf_A / B, Fern_Clump_A / B, Grass_Clump_A / B / C, Shrub_WaxMyrtle, Shrub_Yaupon, Bramble_Blackberry, Cattail_Clump, Reeds_Clump | 0.55–3.6 m | 216–2.7k | dwarf palmetto, cinnamon fern, bracken, wiregrass, broomsedge, pasture grass, wax myrtle, yaupon holly, blackberry, cattail and reeds. Grasses, ferns, cattail and reeds have Summer / Fall |
| Spanish moss | SpanishMoss_Hang_A / B | 1.4 m / 0.6 m long | 264 / 192 | origin at the top attach point, hangs down −Y; parent it under a branch or a fence wire (`extras.attach`) |
| Ground cover | GroundCover_LeafLitter_Patch, GroundCover_PineStraw_Patch | 2.8 × 2.4 m / 2.8 × 2.0 m | 140 | draped patches, rim tucked 2–3 cm under the terrain |

- **Frame.** The origin is at the trunk base (plants: base centre) on the ground plane, +Y up, in real metres. Root flare and roots continue 0.15–0.3 m below y = 0, so trees sit on slopes without floating.
- **Root extras.** `species`, `wind`, `lod_distances_m` and, on trees, `destruction`. Understory adds `cull_m`; cattail and reeds add `water_depth_m` (their origin is the pond or ditch bed, with the lower 0.3 m darkened as a wet band); moss adds `attach`; the patches add `ground_patch`.

### LODs

| | LOD0 | LOD1 | LOD2 | LOD3 |
|---|---|---|---|---|
| Mature tree | 0–25 m | 25–60 m, about 30–40% | 60–150 m, about 1.5k or less | 150 m+, impostor, 6–8 triangles |
| Young pine, grass stage, fallen log | 0–15 / 20 m | to 35–45 m | to 70–100 m | impostor |
| Shrubs, palmettos, bramble, cattail, reeds | 0–18 m | 18–50 m | 50 m+, cross-card, 6–8 triangles; cull at 150 m | |
| Small plants (grass, fern, moss) | 0–15 m | 15–40 m | 40 m+, cross-card; cull at 90 m | |
| Ground-cover patches | 0–15 m | 15 m+ (30 triangles); cull at 120 m | | |

- `lod_distances_m` in each file's root extras lists the start distance of each LOD, beginning with 0; `cull_m` is where the understory stops drawing.
- LOD1 and LOD2 keep the silhouette with fewer, larger clump cards on simplified branches, using the same atlas.
- The tree impostor (LOD3) is two or three crossed vertical quads textured from a baked albedo, alpha and normal capture of LOD0 (`T_<Species>_Imp_BC` / `_N`), with all variants of a species sharing one atlas. Cypress and sweetgum have Fall impostor materials, switched by the same variant.

### Materials and textures

- A tree uses two materials per LOD (bark and foliage) plus one impostor material at LOD3. Cones, gumballs and seed heads are in the foliage atlas.
- **Foliage is alphaMode MASK** (cutoff 0.4–0.5), double-sided, with PNG base colour + alpha. It is never BLEND, so it writes depth, casts real shadows and needs no sorting across thousands of instances.
- **Engine requirements for foliage.**
  - Render the MASK foliage with alpha-to-coverage under MSAA (three.js `material.alphaToCoverage = true`; Unity `AlphaToMask On`), or with temporal antialiasing in a deferred renderer. A plain hard cutoff makes fine needles alias and shimmer at distance.
  - Mips must keep the alpha coverage, or crowns thin out and go see-through with distance. The atlases are push-pull filled so mips do not fringe dark; if your engine regenerates mips, turn on its coverage-preserving option where it has one (Unity: Mip Maps Preserve Coverage, at the material's cutoff).
- **Foliage normals** are bent toward the canopy hull, so crowns shade as a soft volume and never show black back faces. COLOR_0 darkens the canopy interior (slightly blue) and the ground contact.
- **Pine needles** carry `KHR_materials_specular` (0.3) to take the waxy sheen down.
- **Seasons.** `KHR_materials_variants` with variants Summer and Fall on cypress, sweetgum, the grasses, ferns, cattail and reeds. Without the extension, swap `M_X` for `M_X_Fall` by name (`M_Cypress_Leaf_Fall`, `M_Sweetgum_Leaf_Fall`, `M_Understory_Seasonal_Fall` and the `_Impostor_Fall` materials).
- **Texture cost on disk.**

  | Set | Size | Used by |
  |---|---|---|
  | `T_PineLob_*` | 2.1 MB | loblolly |
  | `T_PineLong_*` | 1.8 MB | longleaf |
  | `T_PineDead_*` | 1.0 MB | snag and fallen log |
  | `T_LiveOak_*` | 1.1 MB | live oak |
  | `T_Cypress_*` | 1.4 MB | cypress, Summer and Fall |
  | `T_Sweetgum_*` | 1.4 MB | sweetgum, Summer and Fall |
  | `T_Understory_*` | 3.9 MB | all 16 understory ids: a 2048 RGBA atlas (2.7 MB), its Fall twin (1.1 MB), normal and ORM |

  Three materials cover all of the understory (`M_Understory_Foliage`, `M_Understory_Seasonal` and `M_Understory_Ground`), so a mixed field of plants batches into very few draw calls.

### Wind (`_WIND`)

Every vegetation LOD, the impostors included, carries a custom vertex attribute `_WIND` (RGBA8, normalised 0–1). Read it in the vertex shader to sway the plant:

| Channel | Meaning |
|---|---|
| R | Bend weight: 0 at the base, rising about quadratically with height to the top. Branches inherit their parent's value at the attachment point and add their own along their length. |
| G | Phase: random, constant per branch, frond, blade or cane, so neighbouring parts do not move in lockstep. |
| B | Flutter: 0 on wood and stems, rising to 1 at leaf, needle and blade tips and card edges. |
| A | Hierarchy: 0 trunk or stem, 1/3 primary branch, 2/3 secondary branch or seed head, 1 foliage. |

The root extras' `wind` gives `height` (m), `crown_radius` (m) and `stiffness` (0–1) to scale the motion per species. The pines are stiff boles with flexible crowns; live-oak limbs barely move but the leaves flutter; cypress is feathery; the moss hangs almost free (stiffness 0.05). Engines that ignore `_WIND` render the plants static. If your importer drops custom attributes, repack `_WIND` into a spare UV channel at import.

### Destruction (felling)

- Every tree with a real trunk (pines, snag, live oak, cypress A / B, sweetgum) has a node `Trunk_Upper` containing everything above a cut 0.4–0.8 m up: trunk, branches and foliage. Its pivot is at the trunk centre at the cut. What stays at the root is the stump and roots.
- Two hidden break caps sit at the cut, with splintered wood, pale fresh wood in the centre and bark at the rim: `BreakCap_Trunk_Stump` (at the root) and `BreakCap_Trunk_Upper` (under Trunk_Upper), with extras `{"hidden": true, "break_cap": "Trunk", "side": "Stump" | "Upper"}`.
- The root extras' `destruction` gives the `node`, `cut_height`, `pivot` and the cap names.
- To fell a tree after a blast or a vehicle hit: show both caps, then rotate Trunk_Upper about a horizontal axis through its pivot, or detach it as a rigid body. The trunk hulls above the cut ride Trunk_Upper (`collider.moving_hulls: {"Trunk_Upper": n}`); the stump hulls stay at the root.
- LOD0–LOD2 have the split; the LOD3 impostor does not.

### Scattering forests

- Random yaw, uniform scale 0.85–1.15 and a slight lean per instance keep repeats from showing. Mix the A / B / C variants.
- Measured review scenes: a pine forest plot of 850 trees at about 930k triangles from a road; a cypress swamp at about 300k; a live-oak alley at about 180k; a longleaf savanna understory of 3,416 plants at 290k triangles in 15 draw calls.
- Ground-cover patches: random yaw, non-uniform XZ scale 0.7–1.6 and 30–50% overlap, with each instance offset 0–8 mm in Y, for a continuous carpet.
- Hang Spanish moss on live oak and cypress limbs, fence wire and power lines.
- Plant cattail and reeds with their origin on the water bed, in 0–0.3 m of water.

## Gallery viewer

- `viewer/index.html` loads `viewer/data/<id>.json` in a Web Worker, falling back to the main thread, with a progress bar, so the 10 MB gunship never blocks the page. It then uploads textures a few at a time and compiles shaders asynchronously before showing the asset.
- Transmission materials are switched to `transparent = false`, `depthWrite = true` so three.js refracts them, under a PMREM room environment. The gunship's canopy also gets the ReflectionProbe capture.
- Asset-specific controls appear on the stage:
  - **Lamps** cycles the traffic signals red, green, yellow with WALK / DONT WALK, and alternates the crossing flashers and arm lamps. Lights under `_On` nodes are shown only while on.
  - **Gate arm** raises RRCrossing_Gate from 0° to 90°.
  - **Canopy open** opens the gunship canopy.
  - **Spin rotors** spins the gunship's rotors.
  - **Break apart** throws off the gunship's breakable parts and shows their break caps. Nodes whose extras say `hidden: true` start hidden.
  - **Feed cover**, **Bipod**, **Dust cover** and **Traverse** work the M60 and its mount; **Lid closed** closes the ammo can and hides the belt.
  - **Door open**, **Latch** and **Seat lid up** work the outhouse. Its **Break apart** drops the four walls outward and the roof onto the floor.
  - On the trees, **Break apart** fells Trunk_Upper off the stump and shows the break caps.
  - A variant picker switches between the files' `KHR_materials_variants`: the sandbag conditions, Summer / Fall on the seasonal vegetation, and the missile bands.
  - On the F-4B (driven by its node extras and the pivot / axis / angle list in its description):
    - **Loadout** attaches stores at the sockets named in each store's catalog placement: Clean, Full (4 × AIM-7D in the wells, 4 × AIM-9B on the Sta2 / Sta8 rails, 370 gal tanks on Sta1 / Sta9, the 600 gal tank on Sta5, each on its pylon) or Intercept (the missiles, no tanks). The stores follow the LOD buttons, wireframe and the collider overlay.
    - **Gear up** runs the sequence: lift off and level out, compress the nose strut, retract the nose and main gear, then close MainWellDoor (−82°) and the nose doors. Gear down runs it backwards. Once airborne the REMOVE BEFORE FLIGHT pins and covers come off.
    - **Wing fold**, **Canopy open** (both canopies), **Hook down** and **Speed brakes** (`range_deg` −55°).
    - **Controls** cycles a gentle demo of flaps and leading-edge droop, ailerons with spoilers, the stabilator within its `range_deg` and the rudder.
    - **Nozzle** (0–1) opens the petals by `deg_at_1` × control. **Afterburner** sets it to 1 and shows F4B_Burner_Plume, drawn additively, at SOCKET_Exhaust_L / _R; off, it returns to 0 and shows F4B_Dry_Exhaust, whose smoke trail is hidden while the gear is down. Each is scaled to the current exit diameter.
    - **Break apart** throws off the radome, tail cone, fin, outer wings and stabilators and shows their break caps, as on the gunship.
  - MASK materials render with alpha-to-coverage on the antialiased canvas.
- The collider overlay follows moving nodes.

## Assets

| Id | Category | Triangles per LOD | W × D × H cm | Hulls | Extras | Placement |
|---|---|---|---|---|---|---|
| FireplaceBreast | Architecture | 646 / 632 / 121 | 170.0 × 31.2 × 242.0 | 7 | – | fire |
| HearthBench | Architecture | 178 / 86 / 26 | 240.0 × 45.0 × 38.0 | 1 | – | hearth |
| Outhouse | Architecture | 11524 / 4576 / 1070 / 72 | 140.6 × 166.5 × 210.7 | 13 | 10 nodes, 6 sockets | ground |
| BookRow_60 | Books | 5592 / 1922 / 262 | 61.6 × 18.6 × 24.8 | 1 | – | builtin shelves |
| BookRow_75 | Books | 7064 / 2428 / 330 | 75.8 × 19.1 × 25.5 | 1 | – | builtin shelves |
| BookStack_3 | Books | 882 / 302 / 40 | 32.8 × 28.0 × 9.0 | 1 | – | coffee |
| Book_A | Books | 294 / 100 / 12 | 2.5 × 15.0 × 23.0 | 1 | – | shelves |
| Book_B | Books | 294 / 100 / 12 | 3.5 × 17.0 × 25.0 | 1 | – | shelves |
| Book_C | Books | 294 / 100 / 12 | 2.0 × 13.0 × 20.0 | 1 | – | shelves |
| Book_D | Books | 294 / 100 / 12 | 3.0 × 21.0 × 28.0 | 1 | – | shelves |
| GalleryWall | Decor | 2448 / 1256 / 298 | 157.0 × 3.0 × 87.5 | 1 | – | gallery |
| PictureFrame_Tabletop | Decor | 316 / 206 / 72 | 13.0 × 12.3 × 17.8 | 1 | – | builtin shelf |
| RubberPlant_Stand | Decor | 10281 / 4426 / 1259 | 75.9 × 75.5 × 170.1 | 2 | – | plant |
| WallClock_Starburst | Decor | 14546 / 5214 / 3484 | 59.0 × 6.5 × 59.0 | 1 | 3 nodes | waiting room wall |
| HiFi_TubeReceiver | Electronics | 6610 / 4186 / 888 | 40.0 × 34.4 × 13.0 | 1 | 1 nodes, 1 light | hi-fi credenza top |
| Speaker_Bookshelf | Electronics | 3456 / 1558 / 106 | 18.0 × 24.1 × 30.2 | 1 | 1 nodes | hi-fi credenza top (pair) |
| TV_Table_21 | Electronics | 5318 / 2864 / 652 | 64.0 × 44.9 × 85.2 | 3 | 2 nodes | media builtin niche |
| TV_Table_21_ScreenOn | Electronics | 384 | 44.0 × 1.3 × 33.5 | 0 | 1 nodes, 1 light | media builtin niche |
| F4B_Burner_Plume | FX | 84 / 34 | 85.4 × 671.3 × 85.4 | 0 | 4 nodes, 1 light | attach to F4B_Phantom SOCKET_Exhaust_L / SOCKET_Exhaust_R |
| F4B_Dry_Exhaust | FX | 84 / 34 | 186.2 × 1008.0 × 186.2 | 0 | 3 nodes | attach to F4B_Phantom SOCKET_Exhaust_L / SOCKET_Exhaust_R |
| FireplaceFire | FX | 10 | 46.0 × 18.0 × 34.0 | 0 | 2 lights | fire |
| Sandbag_Empty | Fortification | 202 / 84 / 12 | 41.8 × 35.6 × 2.6 | 1 | – | ground, bale or truck bed |
| Sandbag_Filled | Fortification | 392 / 184 / 20 | 55.8 × 32.4 × 14.8 | 1 | – | ground or on other bags; physics prop (~15 kg) |
| Sandbag_Filled_Laid | Fortification | 280 / 140 / 20 | 50.0 × 34.0 × 12.8 | 1 | – | ground / wall course; physics prop (~15 kg) |
| Sandbag_Filled_Slumped | Fortification | 280 / 140 / 20 | 52.0 × 37.6 × 10.7 | 1 | – | ground / wall course; physics prop (~15 kg) |
| Sandbag_GunPit_Ring | Fortification | 9455 / 4386 / 1410 / 306 | 431.4 × 424.5 × 90.0 | 14 | 2 sockets | ground (level pad), field of fire +Z |
| Sandbag_Pile | Fortification | 2527 / 1136 / 200 | 115.6 × 110.4 × 54.3 | 2 | – | ground |
| Sandbag_Torn | Fortification | 724 / 350 / 25 | 50.0 × 46.8 × 11.3 | 1 | – | ground / wall course (blast debris) |
| Sandbag_Wall_1m | Fortification | 2670 / 1136 / 146 / 26 | 127.9 × 92.0 × 114.2 | 1 | 2 sockets | ground; snaps by SOCKET_End_L / End_R |
| Sandbag_Wall_2m | Fortification | 4384 / 1880 / 220 / 40 | 228.1 × 92.5 × 114.5 | 2 | 2 sockets | ground; snaps by SOCKET_End_L / End_R |
| Sandbag_Wall_Corner | Fortification | 4290 / 1849 / 414 / 66 | 174.2 × 147.3 × 114.3 | 2 | 2 sockets | ground; snaps by SOCKET_End_L / End_R |
| Sandbag_Wall_Damaged | Fortification | 4803 / 1989 / 474 / 196 | 230.4 × 247.2 × 113.4 | 7 | 2 sockets | ground; replaces Sandbag_Wall_2m after a blast (same transform) |
| Sandbag_Wall_FiringSlot | Fortification | 4553 / 1939 / 234 / 62 | 227.2 × 92.0 × 114.9 | 4 | 3 sockets | ground; snaps by SOCKET_End_L / End_R |
| Sandbag_Wall_Low | Fortification | 2148 / 911 / 124 / 28 | 226.9 × 67.2 × 64.7 | 2 | 2 sockets | ground; snaps by SOCKET_End_L / End_R |
| CoatTree | Furniture | 19714 / 9008 / 2876 | 64.5 × 68.0 × 180.4 | 25 | 1 nodes | waiting room |
| CoffeeTable | Furniture | 2446 / 1218 / 284 | 130.0 × 65.0 × 40.0 | 5 | – | coffee |
| ConsoleTable | Furniture | 4874 / 2250 / 522 | 180.0 × 35.0 × 72.0 | 8 | 2 nodes | console |
| HiFi_Credenza | Furniture | 8176 / 5150 / 758 | 160.0 × 46.7 × 62.0 | 20 | 4 nodes | waiting room |
| LoungeChair | Furniture | 10324 / 5914 / 1306 | 85.5 × 81.7 × 87.7 | 4 | – | chairA, chairB |
| MediaBuiltin | Furniture | 11732 / 6076 / 382 | 165.0 × 47.6 × 220.0 | 11 | 4 nodes, 3 lights | builtin |
| SideTable | Furniture | 2382 / 1299 / 292 | 50.0 × 50.0 × 58.0 | 1 | – | side |
| SmokingStand | Furniture | 10872 / 5374 / 1618 | 26.5 × 26.5 × 62.3 | 3 | 2 nodes | waiting room |
| Sofa_3Seat | Furniture | 19448 / 9912 / 3016 | 220.7 × 90.6 × 82.7 | 4 | – | sofa |
| Baseboard_100 | Kit | 40 | 100.0 × 1.8 × 14.0 | 1 | – | shell |
| Ceiling_200 | Kit | 2 | 200.0 × 200.0 × 0.0 | 0 | – | shell |
| Crown_100 | Kit | 72 | 100.0 × 8.0 × 8.0 | 0 | – | shell |
| DoorFrame_110 | Kit | 790 | 124.0 × 19.0 × 227.7 | 2 | – | shell |
| Door_110_Leaf | Kit | 3964 / 1598 / 532 | 105.9 × 17.2 × 217.0 | 1 | 1 nodes | shell |
| Floor_Oak_200 | Kit | 2 | 200.0 × 200.0 × 0.0 | 1 | – | shell |
| HVAC_Register | Kit | 2568 / 332 | 30.5 × 7.9 × 20.3 | 0 | – | shell |
| LightSwitch | Kit | 724 / 254 | 7.0 × 2.0 × 11.4 | 0 | 1 nodes | shell |
| OpeningCasing_110 | Kit | 276 | 124.0 × 19.0 × 237.0 | 2 | – | shell |
| Outlet | Kit | 690 / 174 | 7.0 × 0.7 × 11.4 | 0 | – | shell |
| Thermostat | Kit | 1348 / 540 | 8.6 × 3.8 × 8.6 | 0 | – | shell |
| Wall_010 | Kit | 6 | 10.0 × 15.0 × 280.0 | 1 | – | shell |
| Wall_025 | Kit | 6 | 25.0 × 15.0 × 280.0 | 1 | – | shell |
| Wall_050 | Kit | 6 | 50.0 × 15.0 × 280.0 | 1 | – | shell |
| Wall_100 | Kit | 6 | 100.0 × 15.0 × 280.0 | 1 | – | shell |
| Wall_200 | Kit | 6 | 200.0 × 15.0 × 280.0 | 1 | – | shell |
| Wall_Door_150 | Kit | 32 | 150.0 × 15.0 × 280.0 | 3 | – | shell |
| Wall_Opening_150 | Kit | 32 | 150.0 × 15.0 × 280.0 | 3 | – | shell |
| Wall_Window_200 | Kit | 48 | 200.0 × 15.0 × 280.0 | 4 | – | shell |
| Wall_Window_250 | Kit | 48 | 250.0 × 15.0 × 280.0 | 4 | – | shell |
| Window_180 | Kit | 2157 | 200.0 × 19.0 × 174.0 | 1 | 1 nodes | shell |
| Window_220 | Kit | 2156 | 240.0 × 19.0 × 174.0 | 1 | 1 nodes | shell |
| ReadingFloorLamp | Lighting | 5690 / 2950 / 715 | 34.3 × 178.8 × 161.4 | 3 | 2 nodes, 1 light | read |
| SputnikPendant | Lighting | 5662 / 3006 / 1094 | 66.2 × 65.8 × 67.3 | 2 | 1 nodes, 1 light | pendant |
| TableLamp_Ochre | Lighting | 5852 / 3020 / 859 | 38.3 × 148.2 × 136.9 | 2 | 2 nodes, 1 light | lamps |
| TableLamp_Teal | Lighting | 5794 / 3008 / 859 | 38.3 × 155.7 × 122.9 | 2 | 2 nodes, 1 light | lamps |
| Bowl | Props | 4080 / 1408 / 482 | 23.9 × 23.9 × 6.9 | 1 | – | console |
| BudVase | Props | 3434 / 1286 / 437 | 14.9 × 12.7 × 42.2 | 1 | 1 nodes | builtin shelf |
| Candle | Props | 2899 / 1496 / 642 | 9.0 × 9.0 × 20.3 | 2 | 1 nodes, 1 light | console |
| CatBowl | Props | 3760 / 2136 / 932 | 15.4 × 15.4 × 6.5 | 2 | – | floor (pet corner) |
| CatKibble_100 | Props | 4736 / 2352 / 256 | 12.7 × 12.8 × 3.5 | 0 | – | with CatBowl |
| CatKibble_20 | Props | 3554 / 2136 / 284 | 27.3 × 23.5 × 5.6 | 0 | – | with CatBowl |
| CatKibble_40 | Props | 3889 / 2130 / 299 | 19.4 × 23.7 × 6.6 | 0 | – | with CatBowl |
| CatKibble_60 | Props | 4656 / 2360 / 266 | 19.2 × 18.5 × 6.3 | 0 | – | with CatBowl |
| CatKibble_80 | Props | 4666 / 2348 / 258 | 13.4 × 18.5 × 7.3 | 0 | – | with CatBowl |
| CatKibble_Crumbs | Props | 568 / 386 / 116 | 12.3 × 17.7 × 4.6 | 0 | – | with CatBowl |
| Coasters_Set | Props | 2544 / 1432 / 202 | 21.3 × 13.6 × 2.8 | 2 | – | coffee |
| DinnerPlate | Props | 4608 / 1280 / 384 | 27.0 × 27.0 × 2.0 | 1 | – | console / coffee table |
| Fireplace_Grate_Logs | Props | 2689 / 1402 / 586 | 52.0 × 25.7 × 29.0 | 1 | 1 nodes | fire |
| Fireplace_Screen | Props | 1836 / 1046 / 240 | 100.0 × 13.0 × 83.0 | 1 | – | hearth |
| Fireplace_ToolSet | Props | 3590 / 1706 / 822 | 22.4 × 22.4 × 73.1 | 2 | – | hearth |
| Firewood_Basket | Props | 2824 / 938 / 496 | 36.1 × 45.1 × 35.9 | 1 | – | hearth |
| Magazine | Props | 1112 | 21.3 × 27.5 × 1.3 | 1 | – | coffee |
| Mug_Coffee | Props | 3578 / 1384 / 528 | 11.4 × 8.7 × 9.3 | 1 | – | coffee |
| Mug_Empty | Props | 3096 / 1216 / 486 | 11.4 × 8.7 × 9.3 | 1 | – | coffee |
| RecordPlayer | Props | 6213 / 3183 / 1166 | 42.0 × 34.0 × 16.3 | 2 | – | hi-fi credenza top |
| RecordSleeve | Props | 36 | 31.4 × 31.4 × 0.4 | 1 | – | hi-fi credenza top |
| Remote | Props | 2786 / 916 / 222 | 5.0 × 15.0 × 4.0 | 1 | – | coffee |
| Rocket_275 | Props | 1040 / 456 / 174 | 15.0 × 132.1 × 15.0 | 2 | 4 nodes, 1 sockets | spawned projectile (launch from a pod SOCKET_Tube_NN) |
| Target_Cardboard_Fresh | Props | 3628 / 1333 / 326 | 61.0 × 3.7 × 155.0 | 3 | – | range |
| Target_Cardboard_Fresh_X | Props | 3900 / 1461 / 360 | 61.0 × 3.7 × 155.0 | 3 | 1 nodes | range |
| Target_Cardboard_Used | Props | 5103 / 2174 / 363 | 61.0 × 3.7 × 155.8 | 3 | – | range |
| Target_Cardboard_Used_X | Props | 5851 / 2722 / 431 | 61.0 × 3.7 × 155.8 | 3 | 1 nodes | range |
| Target_OnStand | Props | 6296 / 2501 / 926 | 80.0 × 66.0 × 163.2 | 18 | 1 nodes | range |
| Target_OnStand_X | Props | 6568 / 2629 / 960 | 80.0 × 66.0 × 163.2 | 18 | 2 nodes | range |
| Target_Stand | Props | 2124 / 970 / 552 | 80.0 × 66.0 × 38.2 | 15 | – | range |
| Tray_Walnut | Props | 3054 / 1104 / 138 | 51.8 × 30.0 × 4.0 | 5 | – | coffee |
| RRCrossing_FlasherMast | Railroad | 11441 / 5191 / 2048 / 880 | 126.8 × 108.0 × 559.0 | 11 | 4 nodes, 4 lights, 3 sockets | ground beside the road at a grade crossing, +Z faces approaching traffic |
| RRCrossing_Gate | Railroad | 17285 / 7341 / 3141 / 1288 | 966.0 × 132.4 × 559.0 | 17 | 11 nodes, 7 lights, 5 sockets | ground at the road edge, arm reaching across the lane toward -X, +Z faces approaching traffic |
| TelephonePole_Bare | Street | 6272 / 2929 / 1490 / 400 | 243.8 × 39.3 × 924.5 | 5 | 6 nodes, 6 sockets | ground: sidewalk edge / roadside (origin at grade on the pole axis), +Z faces the street, line (wires) along Z |
| TelephonePole_Crossarm | Street | 9157 / 4364 / 2290 / 698 | 244.7 × 38.2 × 924.5 | 6 | 12 nodes, 11 sockets | ground: sidewalk edge / roadside (origin at grade on the pole axis), +Z faces the street, line (wires) along Z |
| TrafficController_Cabinet | Street | 7688 / 3458 / 1472 / 542 | 60.0 × 49.0 × 115.8 | 3 | 3 nodes, 4 sockets | on its concrete plinth at grade (origin = footprint centre), door +Z |
| TrafficSignal_Head3_Span | Street | 4984 / 2164 / 896 / 288 | 33.3 × 46.4 × 139.8 | 2 | 6 nodes, 3 lights, 2 sockets | hang from a span wire (SOCKET_SpanWire on the wire, wire along X) |
| TrafficSignal_Pedestal | Street | 13075 / 5875 / 2266 / 690 | 89.7 × 99.8 × 466.4 | 6 | 16 nodes, 8 lights, 5 sockets | ground: street corner (y = 0 at sidewalk grade), +Z faces the main traffic |
| Curtains_180 | Textiles | 8026 / 4994 / 2158 | 228.0 × 17.8 × 242.4 | 0 | 4 nodes | shell |
| Curtains_220 | Textiles | 9042 / 5636 / 2440 | 268.0 × 17.6 × 242.4 | 0 | 4 nodes | shell |
| Pillow_Lumbar_Oat | Textiles | 2354 / 1103 / 372 | 62.6 × 12.1 × 35.8 | 1 | – | chairA |
| Pillow_Square_Mustard | Textiles | 2484 / 1103 / 372 | 52.4 × 17.1 × 51.2 | 1 | – | sofa |
| Pillow_Square_Rust | Textiles | 2484 / 1103 / 372 | 52.4 × 17.5 × 51.2 | 1 | – | sofa |
| Rug_9x12 | Textiles | 3854 / 1554 | 274.3 × 379.8 × 2.2 | 1 | – | rug |
| Throw_Draped_SofaArm | Textiles | 4722 / 1728 / 386 | 47.7 × 54.4 × 47.3 | 0 | – | sofa |
| Throw_Folded | Textiles | 5014 / 1610 / 256 | 52.8 × 42.2 × 6.3 | 1 | – | chairB / hearth |
| Bramble_Blackberry | Vegetation | 1330 / 464 / 6 | 239.0 × 133.9 × 140.1 | 0 | – | ground |
| Cattail_Clump | Vegetation | 990 / 168 / 8 | 107.2 × 146.8 × 200.7 | 0 | – | water edge, bed 0-0.3 m under water |
| Cypress_Bald_A | Vegetation | 11598 / 3982 / 745 / 6 | 1370.2 × 1374.9 × 2457.5 | 4 | 3 nodes | ground (outdoor); instanced in forests |
| Cypress_Bald_B | Vegetation | 11896 / 4058 / 804 / 6 | 2350.1 × 2048.7 × 2725.6 | 4 | 3 nodes | ground (outdoor); instanced in forests |
| Cypress_Bald_OldStump | Vegetation | 1991 / 509 / 118 | 369.7 × 337.1 × 444.7 | 2 | – | ground or shallow water (outdoor), swamp props |
| Cypress_Knees_Cluster | Vegetation | 1428 / 504 / 175 | 270.4 × 267.8 × 112.0 | 7 | – | ground or shallow water (outdoor), around bald cypress |
| Fern_Clump_A | Vegetation | 476 / 80 / 6 | 137.8 × 134.6 × 70.8 | 0 | – | ground |
| Fern_Clump_B | Vegetation | 418 / 144 / 6 | 143.3 × 187.8 × 65.3 | 0 | – | ground |
| Grass_Clump_A | Vegetation | 240 / 40 / 6 | 116.7 × 96.8 × 104.6 | 0 | – | ground |
| Grass_Clump_B | Vegetation | 216 / 40 / 6 | 117.5 × 116.2 × 136.9 | 0 | – | ground |
| Grass_Clump_C | Vegetation | 216 / 36 / 6 | 123.3 × 114.0 × 79.7 | 0 | – | ground |
| GroundCover_LeafLitter_Patch | Vegetation | 140 / 30 | 283.0 × 237.3 × 3.3 | 0 | – | ground |
| GroundCover_PineStraw_Patch | Vegetation | 140 / 30 | 283.2 × 195.3 × 3.7 | 0 | – | ground |
| Log_Pine_Fallen | Vegetation | 1062 / 422 / 96 / 20 | 964.9 × 84.6 × 56.3 | 3 | – | ground (terrain); partly sunk |
| Oak_Live_A | Vegetation | 19696 / 7323 / 1353 / 6 | 2482.8 × 3188.4 × 1560.9 | 25 | 3 nodes | ground (outdoor); instanced in forests |
| Oak_Live_B | Vegetation | 19700 / 7215 / 1460 / 6 | 3239.4 × 2788.1 × 1488.7 | 25 | 3 nodes | ground (outdoor); instanced in forests |
| Oak_Live_Young | Vegetation | 4948 / 2102 / 505 / 6 | 816.8 × 633.5 × 712.4 | 2 | 3 nodes | ground (outdoor); instanced in forests |
| Palmetto_Dwarf_A | Vegetation | 1100 / 300 / 6 | 162.8 × 161.0 × 158.7 | 0 | – | ground |
| Palmetto_Dwarf_B | Vegetation | 770 / 210 / 6 | 146.0 × 119.0 × 130.4 | 0 | – | ground |
| Pine_Loblolly_A | Vegetation | 8870 / 2650 / 1504 / 8 | 1378.2 × 942.7 × 2787.5 | 4 | 3 nodes | ground (terrain); instanced |
| Pine_Loblolly_B | Vegetation | 8782 / 2654 / 1496 / 8 | 1102.3 × 1263.8 × 2696.7 | 4 | 3 nodes | ground (terrain); instanced |
| Pine_Loblolly_C | Vegetation | 8676 / 2575 / 1476 / 8 | 1132.7 × 1102.7 × 2983.7 | 4 | 3 nodes | ground (terrain); instanced |
| Pine_Loblolly_Young | Vegetation | 4736 / 2174 / 1148 / 8 | 532.2 × 494.2 × 860.3 | 3 | 3 nodes | ground (terrain); instanced |
| Pine_Longleaf_A | Vegetation | 4650 / 1620 / 840 / 8 | 974.1 × 742.2 × 3067.0 | 4 | 3 nodes | ground (terrain); instanced |
| Pine_Longleaf_B | Vegetation | 4350 / 1494 / 768 / 8 | 1023.0 × 800.8 × 2871.3 | 4 | 3 nodes | ground (terrain); instanced |
| Pine_Longleaf_GrassStage | Vegetation | 272 / 90 / 18 / 4 | 103.6 × 110.5 × 81.9 | 0 | – | ground (terrain); instanced understory |
| Pine_Snag | Vegetation | 1680 / 690 / 156 / 8 | 283.7 × 314.8 × 1611.3 | 4 | 3 nodes | ground (terrain); instanced |
| Reeds_Clump | Vegetation | 868 / 252 / 8 | 149.4 × 178.1 × 276.4 | 0 | – | water edge, bed 0-0.3 m under water |
| Shrub_WaxMyrtle | Vegetation | 2708 / 1026 / 8 | 339.2 × 321.7 × 358.5 | 0 | – | ground |
| Shrub_Yaupon | Vegetation | 2530 / 930 / 8 | 360.8 × 248.0 × 299.9 | 0 | – | ground |
| SpanishMoss_Hang_A | Vegetation | 264 / 60 / 8 | 38.6 × 30.9 × 138.0 | 0 | – | hang from a branch / fence wire (origin = attach point) |
| SpanishMoss_Hang_B | Vegetation | 192 / 42 / 8 | 30.5 × 21.6 × 61.0 | 0 | – | hang from a branch / fence wire (origin = attach point) |
| Sweetgum_A | Vegetation | 8397 / 2762 / 680 / 6 | 1124.4 × 1026.5 × 2090.7 | 4 | 3 nodes | ground (outdoor); instanced in forests |
| Sweetgum_B | Vegetation | 8800 / 2774 / 718 / 6 | 1441.0 × 1452.2 × 2455.5 | 4 | 3 nodes | ground (outdoor); instanced in forests |
| AIM7D_Sparrow | Vehicles | 3020 / 1612 / 536 | 72.3 × 366.0 × 72.3 | 6 | 8 nodes, 2 sockets | attach to F4B_Phantom SOCKET_Well_LF / LR / RF / RR (identity rotation) |
| AIM9B_Sidewinder | Vehicles | 2694 / 1460 / 440 | 41.8 × 283.8 × 53.5 | 5 | 13 nodes, 2 sockets | attach to Pylon_F4_Inboard SOCKET_Rail_L / SOCKET_Rail_R |
| F4B_Phantom | Vehicles | 97892 / 43592 / 11892 / 2728 | 1182.7 × 1826.8 × 445.5 | 38 | 84 nodes, 10 lights, 25 sockets | ground (tyres on the floor plane, gear down) or in flight |
| GroundHandlingWheels_Proto | Vehicles | 2432 / 1196 / 528 | 33.2 × 91.5 × 79.8 | 3 | 1 nodes | attach to Prototype_Gunship SOCKET_GHW_L and SOCKET_GHW_R (identity rotation) |
| IntakeCovers_Proto | Vehicles | 2524 / 870 | 101.4 × 82.7 × 108.6 | 2 | 2 nodes | Prototype_Gunship space (same transform as the airframe) |
| Prototype_Gunship | Vehicles | 94895 / 34993 / 8829 / 2160 | 334.2 × 1618.0 × 407.8 | 30 | 40 nodes, 9 lights, 18 sockets | ground (skids on the floor plane) or in flight |
| Prototype_RotorBlur_Main | Vehicles | 1008 / 192 | 1341.0 × 1341.0 × 27.5 | 0 | – | attach at SOCKET_RotorBlurMain of Prototype_Gunship |
| Prototype_RotorBlur_Tail | Vehicles | 1008 / 192 | 0.0 × 259.0 × 259.0 | 0 | – | attach at SOCKET_RotorBlurTail of Prototype_Gunship |
| Pylon_F4_Centerline | Vehicles | 1692 / 776 / 292 | 48.6 × 140.0 × 32.6 | 1 | 1 nodes, 1 sockets | attach to F4B_Phantom SOCKET_Sta5 (identity rotation) |
| Pylon_F4_Inboard | Vehicles | 2892 / 1316 / 532 | 68.2 × 279.0 × 54.0 | 3 | 3 nodes, 3 sockets | attach to F4B_Phantom SOCKET_Sta2 / SOCKET_Sta8 (identity rotation) |
| Pylon_F4_Outboard | Vehicles | 1692 / 776 / 292 | 39.0 × 160.0 × 39.7 | 1 | 1 nodes, 1 sockets | attach to F4B_Phantom SOCKET_Sta1 / SOCKET_Sta9 (identity rotation) |
| RocketPod_19 | Vehicles | 3932 / 1696 / 480 / 32 | 42.6 × 160.0 × 44.5 | 2 | 19 sockets | attach to Prototype_Gunship SOCKET_HP_LO/LI/RI/RO (identity rotation) |
| RocketPod_7 | Vehicles | 2264 / 1056 / 432 / 32 | 28.8 × 136.0 × 29.8 | 2 | 7 sockets | attach to Prototype_Gunship SOCKET_HP_LO/LI/RI/RO (identity rotation) |
| RotorTieDown_Proto | Vehicles | 2602 / 1260 / 524 | 167.1 × 130.9 × 406.3 | 1 | – | Prototype_Gunship space (same transform as the airframe) |
| Tank_F4_370 | Vehicles | 2580 / 1092 / 424 | 72.6 × 493.5 × 77.0 | 2 | 1 nodes | attach to Pylon_F4_Outboard SOCKET_Store (identity rotation) |
| Tank_F4_600 | Vehicles | 2704 / 1120 / 408 | 78.0 × 658.5 × 82.4 | 2 | – | attach to Pylon_F4_Centerline SOCKET_Store (identity rotation) |
| Turret_Proto_Minigun | Vehicles | 6914 / 3504 / 1314 / 424 | 63.1 × 127.0 × 30.0 | 3 | 3 nodes, 2 sockets | attach to Prototype_Gunship SOCKET_Turret (identity rotation) |
| AmmoCan_762 | Weapons | 3950 / 3030 / 1506 | 41.9 × 9.7 × 48.0 | 3 | 3 nodes, 3 sockets | Mount_M151_Pedestal SOCKET_AmmoCan / floor / pickup |
| Cartridge_45ACP | Weapons | 648 / 384 / 160 | 1.2 × 3.2 × 1.2 | 1 | – | table / pickup |
| Cartridge_762NATO | Weapons | 1008 / 576 / 128 | 1.2 × 1.2 × 7.1 | 1 | – | pickup |
| Gun_M60_Pedestal_Assembled | Weapons | 38714 / 24222 / 8554 / 6498 | 64.0 × 111.8 × 151.5 | 17 | 17 nodes, 20 sockets | M151 rear bed, centre line (origin on the bed floor) |
| MG_M60 | Weapons | 24872 / 13764 / 3792 / 1736 | 11.5 × 111.8 × 24.1 | 8 | 10 nodes, 15 sockets | hand / weapon (first- and third-person); Mount_M151_Pedestal SOCKET_Gun |
| Magazine_1911 | Weapons | 564 / 300 / 60 | 1.5 × 3.5 × 11.3 | 1 | – | table / pickup |
| Magazine_M14 | Weapons | 2820 / 456 / 24 | 3.0 × 9.0 × 14.4 | 1 | – | pickup (floor, table, ammo pouch) |
| Mount_M151_Pedestal | Weapons | 8988 / 6708 / 2736 | 52.8 × 32.0 × 126.8 | 7 | 2 nodes, 4 sockets | M151 rear bed, centre line (origin on the bed floor) |
| Pistol_M1911A1 | Weapons | 12889 / 4703 / 1414 / 389 | 3.3 × 21.6 × 13.4 | 3 | 7 nodes, 10 sockets | hand (Grip_R socket) / holster / table |
| Rifle_M14 | Weapons | 24830 / 6728 / 1964 / 628 | 6.4 × 112.8 × 29.6 | 5 | 9 nodes, 13 sockets | hand / weapon (first- and third-person); rack or floor when dropped |
| Sling_M1 | Weapons | 2196 / 388 / 160 | 3.6 × 71.4 × 21.0 | 0 | – | attach to Rifle_M14 (same transform) |

DinnerPlate is the earlier plate deliverable brought into the set. Its textures are embedded and its material is `M_Porcelain_GoldRim`.

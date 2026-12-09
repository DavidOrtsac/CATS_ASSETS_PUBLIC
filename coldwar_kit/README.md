# Living room asset kit: early-1960s USA

108 game-ready assets: a 1960–62 American middle-class living room, plus the cat bowl set, a military range target, the M1911A1 and M14 service-weapon kits, a 1962 prototype gunship with its turret, stores and ground equipment, street traffic signals, a railroad grade crossing and two telephone poles. Everything is generated from code in `tools/`. Every file is glTF 2.0 binary (`.glb`). The kit is assembled into a finished room in `room/`.

Brand names on objects are invented. Weapons and ordnance are visual models only: externally visible parts, with no internal mechanism.

## Layout

```
assets/<Id>/<Id>_LOD0.glb … _LODn.glb   render meshes (3 LODs; weapons, gunship, stores and street pieces 4)
assets/<Id>/<Id>_collider.glb           convex collision hulls (UCX_<Id>_NN)
assets/<Id>/<Id>_LOD0_UCX.glb           LOD0 + hulls in one file (Unreal collision-by-name)
assets/<Id>/<Id>_lights.glb             KHR_lights_punctual lights, only for assets that emit light
assets/<Id>/<Id>_zones.json             target scoring polygons (Target_Cardboard_*)
textures/                               139 shared textures (37 MB), referenced as ../../textures/<file>
catalog.json                            per asset: category, placement, description, LOD tris and KB, bounds, materials, collider, nodes, sockets, lights
materials.json                          the shared material library
room/                                   assembled room: scene.json, LivingRoom_LOD0.glb, _collider.glb, _lights.glb
viewer/index.html                       asset gallery    viewer/room.html   room walkthrough
tools/                                  generators (Python + numpy + Pillow)
```

## Rebuild

```
cd tools
python3 textures.py ../textures     # all textures, about 2 min
python3 build.py --ucx              # all 108 assets, about 50 s on 4 cores (476 GLBs)
python3 validate.py                 # structural check of every GLB: 0 issues at ship
python3 room.py                     # assemble the room (about 12 s)
python3 room_check.py --no-renders  # shell / collision / support / nav / lights checks
python3 viewer_data.py              # export for the web viewers
```

`build.py Sofa_3Seat LoungeChair` rebuilds only those assets. Other flags are `--no-ao`, `--no-uv2`, `-j N` and `--out DIR`. Asset families live in plug-in modules, `tools/ext/<domain>.py`, which add or override assets, materials, textures, lights, sockets, node parents and AO settings (see [Plug-in pipeline](#plug-in-pipeline-node-parents-and-moving-part-colliders)).

## Era

The kit is held to 1960–62:
- 21-inch black-and-white CRT with VHF channels 2–13 and rabbit ears;
- tube hi-fi receiver, record player without a dust cover, ultrasonic 4-button remote;
- ivory Bakelite two-prong outlets and toggle switches, round dial thermostat;
- zip cord with molded two-prong plugs, incandescent lamps (2700 K), pinch-pleat drapery, a rubber plant.

The kit has no LEDs, flat panels, IR remotes, three-prong outlets or smoke detectors. The outdoor families keep the same years: incandescent signal lamps behind glass roundels, lettered WALK / DONT WALK glass, a creosoted pole with glass insulators, and a 1962 helicopter test article.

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
- **Extensions used.**
  - `KHR_materials_emissive_strength`, `KHR_materials_unlit`, `KHR_materials_sheen` (textiles, canvas), `KHR_materials_clearcoat` (lacquer, glaze), `KHR_materials_transmission` and `KHR_materials_ior` (canopy acrylic, glass insulators), `KHR_texture_transform` and `KHR_lights_punctual`, the last in the lights files only.
  - Transmission materials are also flagged `BLEND`. In three.js, set `transparent = false` and `depthWrite = true` on them so the transmission pass refracts, and render with an environment map.
  - Every material still looks right if an extension is ignored.
- **Lights.**
  - Lights live in `<Id>_lights.glb`, never in the LOD files, so LOD switching never drops a light.
  - Intensity is physical: candela = lumens / 4π for points.
  - `extras` carries kelvin, lumens, shadows, source_radius_m and flicker.
  - A light with `node` set sits under that node in the lights file; re-parent it onto the LOD file's node of the same name so it follows a door, gate arm or lamp state.
  - Shadow casters are only the fire, the reading lamp, the pendant, the daylight sun and the gunship's search/landing light.

## Levels of detail

| LOD | Triangle share | Typical switch distance |
|---|---|---|
| LOD0 | 100% | under about 4 m (weapons: first person) |
| LOD1 | about 50% | 4–10 m (weapons: third person) |
| LOD2 | about 15–25% | beyond 10 m |
| LOD3 | weapons, gunship, stores and street pieces, about 1–8% | far |

## Collision

- Each `_collider.glb` holds convex hulls named `UCX_<Id>_00`, `_01` and so on. `--ucx` also writes them merged into `<Id>_LOD0_UCX.glb` for Unreal's collision-by-name.
- Decorative items have no hulls: foliage, kibble states, wall plates, rotor blur discs.
- Hulls of moving parts ride their node; see [moving-part colliders](#moving-part-colliders). The catalog's `collider.moving_hulls` counts them per node.
- **Unreal (Interchange glTF).** Import `_LOD0_UCX.glb`, then LOD1 and up as LODs of the same mesh.
- **Unity (glTFast / UnityGLTF).** Instantiate the collider GLB as a child. Add a convex `MeshCollider` to each `UCX_` node and disable its renderer.
- **Godot 4.** Use an import script that turns each `UCX_` mesh into a `ConvexPolygonShape3D`, or rename the nodes with `-convcolonly`.
- **three.js / Rapier.** Pass each hull's vertices to `ColliderDesc.convexHull`; for a hull under a holder node, use the holder's transform as the collider's local pose and update it from the mesh node each frame.

## Assembled room (`room/`)

- `scene.json` is the engine-neutral placement file: 149 instances with asset id, position, rotation quaternion, scale, node states and material overrides.
  - It also lists world-space lights with on/off states, sockets, sit points, a nav polygon, a day exterior, and toggle groups: lamps, fire, TV, hi-fi, curtains, door, cat bowl state and day/night.
  - Layout mapping: layout (x east, y north, z up) maps to world (x, z, −y).
- `LivingRoom_LOD0.glb`, `LivingRoom_collider.glb` and `LivingRoom_lights.glb` are the same room merged into single files, for quick import or reference.
- The front door frame and leaf are mirrored (scale z = −1) to put the hinge on the east jamb. Engines must flip the winding for those two instances.
- `tools/room_check.py` checks:
  - wall joints and floor coverage;
  - hull interpenetration;
  - support contact;
  - nav, with a 0.35 m radius agent from the front door to the dining opening and to every seat;
  - the light budget.
- `viewer/room.html` is the walkthrough. It has a first-person walk at 1.68 m eye height (WASD and mouse), a third-person orbit and a plan view, every toggle, and white balance per time of day (3300 K at night, 5500 K by day).

## Plug-in pipeline: node parents and moving-part colliders

### Node parents (`PARENTS`)

- A module in `tools/ext/` may export `PARENTS = {asset_id: {child_node: parent_node}}`. `ext.apply` merges every module's entries into `ext.PARENTS`, and `build.py` passes them to the writer with the LOD0 node pivots.
- Pivots stay in asset space, in the builders and in catalog.json. The writer (`gltf_writer._reparent`) moves each tagged child under its parent in the rest pose, with no rotation, and stores the child's translation as child pivot minus parent pivot.
- A parent that has no mesh in some LOD (a lower LOD drops the part) is written as an empty transform at its LOD0 pivot, so the chain is the same in every LOD. A parent with no pivot at all falls back to the asset origin with a warning. A parent cycle stops the build.
- Sockets and lights parented to a nested node stay relative to that node's pivot. `<Id>_lights.glb` repeats the same hierarchy of empty nodes, so a light re-parented in-engine lands in the right place.
- catalog.json lists each node with `pivot` (asset space) and, when nested, `parent`.
- In use: Prototype_Gunship (MainRotor > MainRotor_Teeter), Turret_Proto_Minigun (Turret_Yaw > Turret_Pitch > Barrels), TrafficController_Cabinet (Door > PolicePanel), RRCrossing_Gate (GateArm > ArmLamp_*_On/_Off) and both telephone poles (Pole > Crossarm_* > Insulator_*).

### Moving-part colliders

- A builder marks a hull as belonging to a moving part by setting `hull.node` (and optionally `hull.pivot`; otherwise the LOD0 pivot of that node is used).
- `core.write_colliders` writes such hulls under an empty holder node with the same name as the mesh node, placed at the pivot, with the hull vertices relative to it. Holders nest through `PARENTS` exactly like the LOD files. Hulls without a node stay at the root, as before.
- In `<Id>_LOD0_UCX.glb` the same hulls are children of the real mesh node, so they move with it in Unreal.
- The catalog's collider record gains `"moving_hulls": {node: count}`, for example `{"GateArm": 5}`.
- In an engine, drive each holder from the mesh node of the same name (copy its local transform every frame, or parent the collider to it). The gallery viewer's collider overlay does exactly that.
- ConsoleTable (Drawer_1, Drawer_2) and MediaBuiltin (Door_1 to Door_4) already tagged their hulls, so their colliders now use holders too. The hulls' world positions are unchanged, and `room.py` and `room_check.py` read colliders through world transforms, so the assembled room is unaffected.

## Prototype gunship (`tools/ext/aircraft.py`)

- **Ids.** `Prototype_Gunship` (LOD0 to LOD3: 89,847 / 34,973 / 8,615 / 2,160 triangles), `Prototype_RotorBlur_Main` and `Prototype_RotorBlur_Tail` (translucent motion-blur discs, no collider).
- **Frame.** A 1962 tandem-seat test article (invented maker Argent Rotorcraft). Origin on the ground under the mast, skid bottoms at y = 0, nose +Z, port (left) = +X. Fuselage 13.6 m, main rotor 13.41 m, tail rotor 2.59 m on the port side.
- **Nodes.**
  - MainRotor, pivot (0, 3.98, 0): spin about +Y. Its child MainRotor_Teeter teeters about X at the same pivot.
  - TailRotor, pivot (0.375, 2.86, −8.19): spin about +X.
  - Elevator, pitch about X. SearchLight retracts about X. Beacon spins about +Y.
  - Canopy_Gunner hinges on the left (port) sill and Canopy_Pilot on the right sill. Their hinge axes are given in the description: about (−0.002, −0.139, 0.990) and (0, −0.167, 0.986). Open each by the sign that lifts its free edge: negative for the gunner, positive for the pilot.
  - Cockpit controls (Cyclic_, Collective_, Pedals_ for both stations, Sight_Gunner) and six gauge needles that rotate about their dial normals.
  - Cockpit_Pilot, Cockpit_Gunner, Cockpit_PilotSide and Airframe_Fittings are static grouping nodes at the origin, split off so each lightmap stays packable.
- **Sockets.** Turret, HP_LO / LI / RI / RO (stub-wing hardpoints, lugs 0.356 m apart), GHW_L / R (ground-handling wheels), Seat_ and Eye_ for both stations, Cat_Pilot, Door_Gunner / Door_Pilot, Refuel, RotorBlurMain / RotorBlurTail (on MainRotor / TailRotor), and ReflectionProbe.
- **Glass.**
  - The canopy is two-surface 6 mm acrylic in `M_Proto_Canopy`: transmission 1.0, IOR 1.49, a scratch and haze roughness map and a light blue-grey tint. LOD3 swaps it for an opaque canopy.
  - SOCKET_ReflectionProbe sits at the cockpit, (0, 2.04, 2.04), with box half-extents 0.55 × 0.60 × 1.60 m. Use its capture as the canopy's environment map. The gallery viewer does this with a box-projected cube capture taken once per load.
- **Lights.** Nine in `_lights.glb`: wing-tip nav (red and green), the white tail light, the red beacon (node Beacon), the search/landing spot (node SearchLight, casts shadows), and dim red-white cockpit floods and instrument lights.
- **Colliders.** 28 hulls: fuselage, canopy, boom, fin, elevator, wings, racks, skids, cross tubes, mast and hub, tail gearbox and the chin-turret volume. Rotor blades have none, and stores bring their own.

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

## Gallery viewer

- `viewer/index.html` loads `viewer/data/<id>.json` in a Web Worker, falling back to the main thread, with a progress bar, so the 9 MB gunship never blocks the page. It then uploads textures a few at a time and compiles shaders asynchronously before showing the asset.
- Transmission materials are switched to `transparent = false`, `depthWrite = true` so three.js refracts them, under a PMREM room environment. The gunship's canopy also gets the ReflectionProbe capture.
- Asset-specific controls appear on the stage:
  - **Lamps** cycles the traffic signals red, green, yellow with WALK / DONT WALK, and alternates the crossing flashers and arm lamps. Lights under `_On` nodes are shown only while on.
  - **Gate arm** raises RRCrossing_Gate from 0° to 90°.
  - **Canopy open** opens the gunship canopy.
  - **Spin rotors** spins the gunship's rotors.
- The collider overlay follows moving nodes.

## Assets

| Id | Category | Triangles per LOD | W × D × H cm | Hulls | Extras | Placement |
|---|---|---|---|---|---|---|
| FireplaceBreast | Architecture | 646 / 632 / 121 | 170.0 × 31.2 × 242.0 | 7 | – | fire |
| HearthBench | Architecture | 178 / 86 / 26 | 240.0 × 45.0 × 38.0 | 1 | – | hearth |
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
| HiFi_TubeReceiver | Electronics | 6610 / 4186 / 888 | 40.0 × 34.4 × 13.0 | 1 | 1 nodes, 1 light | builtin shelf |
| Speaker_Bookshelf | Electronics | 3456 / 1558 / 106 | 18.0 × 24.1 × 30.2 | 1 | 1 nodes | builtin shelves (pair) |
| TV_Table_21 | Electronics | 5318 / 2864 / 652 | 64.0 × 44.9 × 85.2 | 3 | 2 nodes | media builtin niche |
| TV_Table_21_ScreenOn | Electronics | 384 | 44.0 × 1.3 × 33.5 | 0 | 1 nodes, 1 light | media builtin niche |
| FireplaceFire | FX | 10 | 46.0 × 18.0 × 34.0 | 0 | 2 lights | fire |
| CoffeeTable | Furniture | 2446 / 1218 / 284 | 130.0 × 65.0 × 40.0 | 5 | – | coffee |
| ConsoleTable | Furniture | 4874 / 2250 / 522 | 180.0 × 35.0 × 72.0 | 8 | 2 nodes | console |
| LoungeChair | Furniture | 10324 / 5914 / 1306 | 85.5 × 81.7 × 87.7 | 4 | – | chairA, chairB |
| MediaBuiltin | Furniture | 11732 / 6076 / 382 | 165.0 × 47.6 × 220.0 | 11 | 4 nodes, 3 lights | builtin |
| SideTable | Furniture | 2382 / 1299 / 292 | 50.0 × 50.0 × 58.0 | 1 | – | side |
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
| Cartridge_762NATO | Weapons | 1008 / 576 / 128 | 1.2 × 1.2 × 7.1 | 1 | – | pickup |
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
| Magazine_M14 | Weapons | 2820 / 456 / 24 | 3.0 × 9.0 × 14.4 | 1 | – | pickup (floor, table, ammo pouch) |
| Mug_Coffee | Props | 3578 / 1384 / 528 | 11.4 × 8.7 × 9.3 | 1 | – | coffee |
| Mug_Empty | Props | 3096 / 1216 / 486 | 11.4 × 8.7 × 9.3 | 1 | – | coffee |
| RecordPlayer | Props | 6213 / 3183 / 1166 | 42.0 × 34.0 × 16.3 | 2 | – | builtin |
| RecordSleeve | Props | 36 | 31.4 × 31.4 × 0.4 | 1 | – | builtin |
| Remote | Props | 2786 / 916 / 222 | 5.0 × 15.0 × 4.0 | 1 | – | coffee |
| Rifle_M14 | Weapons | 24830 / 6728 / 1964 / 628 | 6.4 × 112.8 × 29.6 | 5 | 9 nodes, 13 sockets | hand / weapon (first- and third-person); rack or floor when dropped |
| Rocket_275 | Props | 1040 / 456 / 174 | 15.0 × 132.1 × 15.0 | 2 | 4 nodes, 1 sockets | spawned projectile (launch from a pod SOCKET_Tube_NN) |
| Sling_M1 | Weapons | 2196 / 388 / 160 | 3.6 × 71.4 × 21.0 | 0 | – | attach to Rifle_M14 (same transform) |
| Target_Cardboard_Fresh | Props | 3628 / 1333 / 326 | 61.0 × 3.7 × 155.0 | 3 | – | range |
| Target_Cardboard_Used | Props | 5103 / 2174 / 363 | 61.0 × 3.7 × 155.8 | 3 | – | range |
| Target_OnStand | Props | 6296 / 2501 / 926 | 80.0 × 66.0 × 163.2 | 18 | 1 nodes | range |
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
| GroundHandlingWheels_Proto | Vehicles | 2432 / 1196 / 528 | 33.2 × 91.5 × 79.8 | 3 | 1 nodes | attach to Prototype_Gunship SOCKET_GHW_L and SOCKET_GHW_R (identity rotation) |
| IntakeCovers_Proto | Vehicles | 2524 / 870 | 101.4 × 82.7 × 108.6 | 2 | 2 nodes | Prototype_Gunship space (same transform as the airframe) |
| Prototype_Gunship | Vehicles | 89847 / 34973 / 8615 / 2160 | 334.2 × 1618.0 × 407.8 | 28 | 25 nodes, 9 lights, 18 sockets | ground (skids on the floor plane) or in flight |
| Prototype_RotorBlur_Main | Vehicles | 1008 / 192 | 1341.0 × 1341.0 × 27.5 | 0 | – | attach at SOCKET_RotorBlurMain of Prototype_Gunship |
| Prototype_RotorBlur_Tail | Vehicles | 1008 / 192 | 0.0 × 259.0 × 259.0 | 0 | – | attach at SOCKET_RotorBlurTail of Prototype_Gunship |
| RocketPod_19 | Vehicles | 3932 / 1696 / 480 / 32 | 42.6 × 160.0 × 44.5 | 2 | 19 sockets | attach to Prototype_Gunship SOCKET_HP_LO/LI/RI/RO (identity rotation) |
| RocketPod_7 | Vehicles | 2264 / 1056 / 432 / 32 | 28.8 × 136.0 × 29.8 | 2 | 7 sockets | attach to Prototype_Gunship SOCKET_HP_LO/LI/RI/RO (identity rotation) |
| RotorTieDown_Proto | Vehicles | 2602 / 1260 / 524 | 167.1 × 130.9 × 406.3 | 1 | – | Prototype_Gunship space (same transform as the airframe) |
| Turret_Proto_Minigun | Vehicles | 6914 / 3504 / 1314 / 424 | 63.1 × 127.0 × 30.0 | 3 | 3 nodes, 2 sockets | attach to Prototype_Gunship SOCKET_Turret (identity rotation) |
| Cartridge_45ACP | Weapons | 648 / 384 / 160 | 1.2 × 3.2 × 1.2 | 1 | – | table / pickup |
| Magazine_1911 | Weapons | 564 / 300 / 60 | 1.5 × 3.5 × 11.3 | 1 | – | table / pickup |
| Pistol_M1911A1 | Weapons | 12889 / 4703 / 1414 / 389 | 3.3 × 21.6 × 13.4 | 3 | 7 nodes, 10 sockets | hand (Grip_R socket) / holster / table |

DinnerPlate is the earlier plate deliverable brought into the set. Its textures are embedded and its material is `M_Porcelain_GoldRim`.

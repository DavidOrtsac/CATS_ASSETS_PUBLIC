"""Plugin modules. Each file ext/<domain>.py is owned by exactly one worker and may export:
  REG     {asset_id: (builder, category, lods, placement, description)}  new ids, or overrides of ids in assets.REG
  MATS    {material_name: dict(...)}   NEW materials only (unique names). Overriding an existing name raises
          unless the name is listed in MATS_OVERRIDE (only the surfaces owner should do that).
  REMOVE  iterable of asset ids to drop from the set
  make_textures(out_dir) -> list of written files   (unique file prefixes per module)
  LIGHTS  {asset_id: [dict(type="point"|"spot", pos=(x,y,z), color=(r,g,b) linear, lumens=..., range_m=...,
          node="optional parent node", dir=(x,y,z) spot only, inner_deg=, outer_deg=, name=)]}
          written as KHR_lights_punctual nodes in LOD0 (cd = lm / 4pi) and listed in catalog.json
  SOCKETS {asset_id: [dict(name="Grip_R", pos=(x,y,z), rot=(qx,qy,qz,qw) | euler_deg=(x,y,z), parent="node")]}
          empty nodes SOCKET_<name> in every LOD file (euler: about fixed X, then Y, then Z = Blender XYZ);
          parent = a tagged Mesh.node name, else the root. Listed in catalog.json
  LIGHTS keys beyond the standard ones (kelvin, shadows, source_radius_m, shadow_near_m, flicker, name...)
          go to the light node's extras and the catalog; kelvin sets the colour when color is omitted
  AO      {asset_id: dict(off=True) | dict(floor=bool, ceiling=bool, wall=bool, strength=0..1, radius=m, refine=0..1)}
          optional overrides of the baked vertex AO (occluder planes are inferred from placement;
          refine = max extra triangle fraction for AO edge refinement, default 0.15)
  PARENTS {asset_id: {child_node: parent_node}}  node hierarchy (e.g. Turret_Yaw > Turret_Pitch > Barrels).
          Pivots stay in asset space; the writer stores child translation = child pivot - parent pivot.
          A parent with no mesh in some LOD is written as an empty transform at its LOD0 pivot.
A module that fails to import is skipped with a warning, so one broken module never blocks the others."""
import importlib, os, pkgutil, sys, traceback

def modules(strict=False):
    out = []
    for m in sorted(pkgutil.iter_modules([os.path.dirname(__file__)]), key=lambda x: x.name):
        if m.name.startswith("_"): continue
        try: out.append(importlib.import_module(f"ext.{m.name}"))
        except Exception:
            if strict: raise
            print(f"[ext] WARNING: ext/{m.name}.py failed to import, skipped:\n" + traceback.format_exc(limit=3), file=sys.stderr)
    return out

LIGHTS = {}   # filled by apply(): {asset_id: [light dict, ...]}
AO = {}       # filled by apply(): {asset_id: override dict}
SOCKETS = {}  # filled by apply(): {asset_id: [socket dict, ...]}
PARENTS = {}  # filled by apply(): {asset_id: {child: parent}}

def apply(REG, MATS, strict=False):
    """Merge every module's MATS/REG/REMOVE into the given dicts; collects LIGHTS and AO into the
    module globals ext.LIGHTS / ext.AO / ext.SOCKETS. Returns {asset_id or 'mat:'name: module name}."""
    owner = {}; LIGHTS.clear(); AO.clear(); SOCKETS.clear(); PARENTS.clear()
    for mod in modules(strict):
        allow = set(getattr(mod, "MATS_OVERRIDE", ()))
        for k, v in getattr(mod, "MATS", {}).items():
            if k in MATS and k not in allow and "mat:" + k not in owner:
                raise ValueError(f"{mod.__name__} redefines existing material {k}; pick a new name")
            if "mat:" + k in owner: raise ValueError(f"material {k} defined by {owner['mat:'+k]} and {mod.__name__}")
            owner["mat:" + k] = mod.__name__; MATS[k] = v
        for k, v in getattr(mod, "REG", {}).items():
            if k in owner: raise ValueError(f"asset {k} claimed by {owner[k]} and {mod.__name__}")
            owner[k] = mod.__name__; REG[k] = v
        for k in getattr(mod, "REMOVE", ()): REG.pop(k, None)
        for k, v in getattr(mod, "LIGHTS", {}).items(): LIGHTS.setdefault(k, []).extend(v)
        for k, v in getattr(mod, "AO", {}).items(): AO.setdefault(k, {}).update(v)
        for k, v in getattr(mod, "SOCKETS", {}).items(): SOCKETS.setdefault(k, []).extend(v)
        for k, v in getattr(mod, "PARENTS", {}).items(): PARENTS.setdefault(k, {}).update(v)
    return owner

def make_textures(out, only=None):
    files = []
    for mod in modules():
        if only and mod.__name__.split(".")[-1] not in only: continue
        if hasattr(mod, "make_textures"): files += mod.make_textures(out) or []
    return files

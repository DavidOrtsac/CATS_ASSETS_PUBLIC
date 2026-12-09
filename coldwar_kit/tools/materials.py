"""Shared material library. Names are identical in every GLB so engines can map them to
one material instance each (Unreal: reuse existing materials on import; Unity: remap by name).

Keys: color (LINEAR rgb), alpha, metal, rough, bc / n / mr (texture files), nscale, tile (metres per
texture repeat; UVs are metric and divided by tile at write time), emit*, unlit, blend, mask, double.
  mr / orm   metallicRoughness texture (R occlusion, G roughness, B metal). glTF multiplies it by
             rough/metal, so 'rough' is the factor and the map's G (~0.6-1.0) breaks it up.
  gltf_ext   {extension: {...}} written verbatim into material.extensions (sheen, clearcoat ...).
             Every material still looks right in engines that ignore the extension.
Palette: warm mid-century, whites are warm off-whites (sRGB <= ~232), no chalky values."""

def lin(*srgb): return tuple(round((c / 255) ** 2.2, 4) for c in srgb)
def tint(target_srgb, tex_avg=0.61):  # textures with ~0.80 sRGB average = 0.61 linear
    return tuple(min(1.0, round(c / tex_avg, 4)) for c in lin(*target_srgb))
def sheen(srgb, rough):  # KHR_materials_sheen: fibre retro-reflection, colour is linear
    return {"KHR_materials_sheen": {"sheenColorFactor": list(lin(*srgb)), "sheenRoughnessFactor": rough}}
def coat(f, rough):      # KHR_materials_clearcoat: lacquer / glaze layer
    return {"KHR_materials_clearcoat": {"clearcoatFactor": f, "clearcoatRoughnessFactor": rough}}

# shared breakup maps for factor-only materials (one file each, reused at different tile sizes)
METAL = dict(mr="T_Metal_ORM.jpg", orm="T_Metal_ORM.jpg")       # G ~0.72 avg, fingerprints, polish lines along U
SATIN = dict(mr="T_Satin_ORM.jpg", orm="T_Satin_ORM.jpg", metal=0.0)  # G ~0.77 avg, handling wear, scratches; B = 0
PEEL = "T_OrangePeel_N.jpg"                                      # paint orange peel / glaze waviness
SPECK = "T_Speckle_BC.jpg"                                       # stoneware speckle, linear avg ~0.85

MATS = {
    # wood / stone / plaster (tileable, metric UVs; 'tile' = metres per texture repeat)
    "M_Walnut":          dict(bc="T_Walnut_BC.jpg", n="T_Walnut_N.jpg", tile=0.8, rough=0.5, nscale=0.8,
                              gltf_ext=coat(0.2, 0.38)),                                 # 1960 satin lacquer: faint, not piano gloss
    "M_OakFloor":        dict(bc="T_OakFloor_BC.jpg", n="T_OakFloor_N.jpg", mr="T_OakFloor_ORM.jpg", orm="T_OakFloor_ORM.jpg",
                              ao="T_OakFloor_ORM.jpg", tile=2.0, rough=0.5, metal=0.0),                                      # satin poly ~0.30-0.50
    "M_Limestone":       dict(bc="T_Limestone_BC.jpg", n="T_Limestone_N.jpg", tile=1.2, rough=0.6, nscale=0.8),
    "M_LimestoneBlocks": dict(bc="T_LimestoneBlocks_BC.jpg", n="T_LimestoneBlocks_N.jpg", mr="T_LimestoneBlocks_ORM.jpg", orm="T_LimestoneBlocks_ORM.jpg",
                              ao="T_LimestoneBlocks_ORM.jpg", tile=1.8, rough=0.66, metal=0.0, nscale=1.0),   # courses along U
    "M_Plaster":         dict(bc="T_Plaster_BC.jpg", n="T_Plaster_N.jpg", mr="T_Plaster_ORM.jpg", orm="T_Plaster_ORM.jpg",
                              tile=1.0, rough=0.95, metal=0.0, nscale=1.0),
    # textiles + leather: grayscale texture tinted by baseColorFactor; sheen for the fibre rim
    "M_WoolTeal":        dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.2, rough=0.92, nscale=0.8, color=tint((60, 92, 94), 0.6),
                              gltf_ext=sheen((64, 86, 86), 0.6)),
    "M_WoolRust":        dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.2, rough=0.92, nscale=0.8, color=tint((142, 68, 42), 0.6),
                              gltf_ext=sheen((104, 64, 48), 0.6)),
    "M_VelvetMustard":   dict(bc="T_Velvet_BC.jpg", n="T_Velvet_N.jpg", tile=0.3, rough=0.85, nscale=1.0, color=tint((170, 122, 40), 0.6),
                              gltf_ext=sheen((232, 186, 104), 0.32)),
    "M_LinenOat":        dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.1, rough=0.88, nscale=0.6, color=tint((186, 172, 148), 0.6),
                              gltf_ext=sheen((120, 114, 104), 0.5)),
    "M_LinenShade":      dict(bc="T_Weave_BC.jpg", n="T_Weave_N.jpg", tile=0.08, rough=0.88, nscale=0.5, color=tint((226, 216, 194), 0.6), double=True,
                              gltf_ext=sheen((110, 106, 98), 0.5)),
    "M_KnitOat":         dict(bc="T_Knit_BC.jpg", n="T_Knit_N.jpg", tile=0.4, rough=0.95, nscale=1.0, color=tint((192, 176, 150), 0.5), double=True,
                              gltf_ext=sheen((110, 102, 90), 0.7)),
    "M_LeatherCognac":   dict(bc="T_Leather_BC.jpg", n="T_Leather_N.jpg", mr="T_Leather_ORM.jpg", orm="T_Leather_ORM.jpg", ao="T_Leather_ORM.jpg",
                              tile=0.3, rough=0.5, metal=0.0, nscale=0.8, color=tint((118, 62, 34), 0.66)),   # ~0.30 tops, 0.50 creases
    "M_Rug":             dict(bc="T_Rug_BC.jpg", n="T_Rug_N.jpg", rough=0.96, nscale=0.8, gltf_ext=sheen((84, 76, 64), 0.7)),
    # atlases (unique UVs)
    "M_Books":           dict(bc="T_Books_BC.jpg", rough=0.72),
    "M_Art":             dict(bc="T_Art_BC.jpg", rough=0.62),
    "M_Leaf":            dict(bc="T_Leaf_BC.jpg", n="T_Leaf_N.jpg", rough=0.4, nscale=0.8, double=True),
    "M_Fire":            dict(bc="T_Fire_BC.png", unlit=True, blend=True, double=True),
    "M_Embers":          dict(bc="T_Embers_BC.jpg", emit_tex="T_Embers_BC.jpg", emit=(1, 1, 1), emit_strength=3.0, rough=0.9),
    # metals: factors + shared fingerprint/polish ORM (tile 0.25 m: one fingerprint ~1.5 x 2 cm)
    "M_Brass":           dict(color=(0.80, 0.62, 0.36), metal=1.0, rough=0.44, tile=0.25, **METAL),     # satin aged brass, ~0.32
    "M_Aluminium":       dict(color=(0.90, 0.91, 0.91), metal=1.0, rough=0.38, tile=0.25, **METAL),     # turned/brushed, ~0.27
    "M_BlackSteel":      dict(color=(0.035, 0.034, 0.033), metal=0.7, rough=0.58, tile=0.25, **METAL),  # blackened steel, ~0.42
    # paints / plastics: factors + shared satin ORM (+ orange-peel normal on paints)
    "M_PaintBlack":      dict(color=lin(30, 29, 28), rough=0.62, tile=0.15, n=PEEL, nscale=0.4, **SATIN),
    "M_PlasticBlack":    dict(color=lin(30, 26, 23), rough=0.42, tile=0.1, **SATIN),     # black Bakelite, warm, glossy ~0.32
    "M_PlasticWarmWhite": dict(color=lin(226, 214, 186), rough=0.36, tile=0.1, **SATIN),  # ivory urea/Bakelite ~0.28
    "M_TrimPaint":       dict(color=lin(230, 225, 212), rough=0.44, tile=0.12, n=PEEL, nscale=0.35, **SATIN),  # semi-gloss
    "M_TVScreen":        dict(color=(0.004, 0.004, 0.005), rough=0.09, tile=0.6, **SATIN),
    "M_Glass":           dict(color=(0.92, 0.96, 0.96), alpha=0.12, rough=0.03, blend=True),
    "M_BulbOn":          dict(color=(1, 1, 1), emit=(1.0, 0.8, 0.55), emit_strength=6.0, rough=0.2),
    # ceramics: speckled stoneware body/glaze tint + satin ORM + glaze waviness
    "M_CeramicOchre":    dict(bc=SPECK, color=tint((200, 144, 60), 0.85), rough=0.28, tile=0.25, **SATIN),
    "M_CeramicTeal":     dict(bc=SPECK, color=tint((56, 100, 104), 0.85), rough=0.28, tile=0.25, **SATIN),
    "M_CeramicWhite":    dict(bc=SPECK, color=tint((228, 222, 210), 0.85), rough=0.3, tile=0.2, **SATIN),
    "M_CeramicMatteWhite": dict(bc=SPECK, color=tint((218, 212, 200), 0.85), rough=0.8, tile=0.3, **SATIN),
    "M_Bark":            dict(bc=SPECK, color=tint((100, 84, 64), 0.85), rough=0.9, tile=0.05),
    "M_Soil":            dict(bc=SPECK, color=tint((56, 42, 32), 0.85), rough=1.0, tile=0.03),
    "M_MatBoard":        dict(color=lin(230, 226, 214), rough=0.9),
    "M_Paper":           dict(color=lin(226, 220, 204), rough=0.85),
    "M_Vinyl":           dict(color=(0.008, 0.008, 0.008), rough=0.32, tile=0.1, **SATIN),
    "M_Coffee":          dict(color=lin(44, 26, 16), rough=0.08),
    "M_Wax":             dict(color=lin(232, 224, 204), rough=0.7, tile=0.1, **SATIN),
}

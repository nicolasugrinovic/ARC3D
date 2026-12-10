"""Scene-level checks. Run inside Blender on an opened .blend.

material_roles(): which materials actually carry a generated surface tile, compared with the materials that
should, by the role rule (surface_application_v002.json): the asphalt material, and '<building_id>_brick'
on buildings that have a tile (a photo-ground tile copy, `<material>__photo_<tile>`, counts as its source material).
Also lists procedural Noise textures with no coordinate input.
Catches two material bugs that cost full renders:
  - 'brick' substring rule tiling glass/metal/roof materials (apply_surface_tiles_v003/v004) -> wrong_tiled
  - Noise nodes left without Object coordinates (apply_surface_tiles_v005)                  -> unlinked_noise
Checks the given .blend itself, not a scene rebuilt from a fixed recipe.
"""
import json
import pathlib
import re


DEFAULT_RULES = str(pathlib.Path(__file__).resolve().parent / 'defaults' / 'surface_application_v002.json')


def material_roles(project, rules_path=DEFAULT_RULES, manifest=None):
    import bpy
    p = pathlib.Path(project)
    rules = json.loads((p / rules_path).read_text())
    tiles = json.loads((p / (manifest or rules['texture_manifest'])).read_text())
    label = rules['generated_texture_label']
    base = lambda name: re.sub(r'\.\d{3}$', '', name)  # noqa: E731  same normalisation as the tile module

    tiled = sorted(m.name for m in bpy.data.materials if m.use_nodes and
                   any(n.type == 'TEX_IMAGE' and n.label == label for n in m.node_tree.nodes))
    expected, uses = set(), {}
    for ob in bpy.data.objects:
        if ob.type != 'MESH':
            continue
        used = {f.material_index for f in ob.data.polygons}
        for i, slot in enumerate(ob.material_slots):
            mat = slot.material
            if i not in used or not mat or not mat.use_nodes:
                continue
            name, bid = base(mat.name), ob.get('building_id')
            if mat.get('photo_ground_tile') is not None:  # photo ground: a per-tile copy keeps its source's role
                name = base(name.split('__photo_')[0])
            brick = bid + rules['building_brick_material_suffix'] if bid else None
            if name == rules['asphalt_material_name'] or (bid in tiles and (name == brick or re.fullmatch(
                    re.escape(brick) + '_(front|back|start|end)', name))):  # a wall colour per side
                expected.add(mat.name)
                uses.setdefault(mat.name, []).append(ob.name)
    wrong = sorted(set(tiled) - expected)
    missing = sorted(expected - set(tiled))
    unlinked = sorted(f'{m.name}/{n.name}' for m in bpy.data.materials if m.use_nodes for n in m.node_tree.nodes
                      if n.type == 'TEX_NOISE' and not n.inputs['Vector'].is_linked)
    return {
        'check': 'material_roles', 'blend': bpy.data.filepath, 'rules': rules_path,
        'materials_total': len(bpy.data.materials), 'tiled': tiled, 'expected_tiled': sorted(expected),
        'wrong_tiled': wrong, 'wrong_tiled_used_by': {m: [o.name for o in bpy.data.objects if o.type == 'MESH' and any(
            s.material and s.material.name == m for s in o.material_slots)][:5] for m in wrong},
        'missing_tiles': missing, 'unlinked_noise': unlinked,
        'passed': not wrong and not missing and not unlinked,
    }

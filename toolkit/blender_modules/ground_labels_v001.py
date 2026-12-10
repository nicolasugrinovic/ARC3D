"""The ground from the photos' labels (feature ground_labels).

Runs after the road's colour (apply_surface_tiles_v006 and apply_road_variation_v001): the street spec's `ground_labels`
(astra curbs' grid) holds, per 0.25 m cell of the ground in world x, y, a concrete and a grass weight (the photos'
raised and grass labels, eroded by a cell and smoothed). The road material ('Road weathered aggregate', whatever the
modules before made of it) gets them as an image in world coordinates: its base colour mixed towards the sidewalks'
concrete and towards grass by those weights, so concrete and grass follow the photos' borders, not the triangles.
Every face of the LiDAR ground mesh (Mainland_LiDAR_ground) takes the road material, so the ground is asphalt where no
photo labels it instead of concrete. Without ground_labels nothing changes.
Writes the scene's `ground_labels_report`.
"""
import json
import pathlib

ROAD = 'Road weathered aggregate'
CONCRETE = 'Concrete and granite'
GROUND = 'Mainland_LiDAR_ground'


def _colour(mat, fallback):
    """A material's base colour (its Principled BSDF's, when not linked), else the fallback."""
    if mat and mat.use_nodes:
        bs = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bs is not None and not bs.inputs['Base Color'].is_linked:
            return tuple(bs.inputs['Base Color'].default_value)[:3]
    return tuple(fallback[:3])


def _mix(nodes, links, fac, a_socket, colour):
    m = nodes.new('ShaderNodeMix')
    m.data_type = 'RGBA'
    m.blend_type = 'MIX'
    links.new(fac, m.inputs[0])
    a, b = [s for s in m.inputs if s.type == 'RGBA'][:2]
    links.new(a_socket, a)
    b.default_value = (*colour, 1.0)
    return [s for s in m.outputs if s.type == 'RGBA'][0]


def apply(project, spec_path):
    import bpy
    import numpy as np
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    spec = json.loads((p / spec_path).read_text())
    rel = spec.get('ground_labels')
    report = {'ground_labels': rel, 'applied': False}
    if not rel:
        bpy.context.scene['ground_labels_report'] = json.dumps(report)
        return report
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from toolkit import sidewalk_strips
    z = np.load(p / rel)
    cw, gw = z['concrete_weight'].astype(np.float32), z['grass_weight'].astype(np.float32)
    lo, cell = z['origin_cell'].astype(float), float(z['cell_m'])
    nx, ny = cw.shape
    # the weight image: R concrete, G grass; Blender's pixels run row by row from the bottom-left (x fastest)
    px = np.zeros((ny, nx, 4), np.float32)
    px[..., 0], px[..., 1], px[..., 3] = cw.T, gw.T, 1.0
    img = bpy.data.images.new('Ground labels (photos)', width=nx, height=ny, alpha=True, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(px.ravel())
    img.pack()
    road = bpy.data.materials.get(ROAD)
    if road is None or not road.use_nodes:
        raise RuntimeError(f'ground_labels: no node material {ROAD!r} to label')
    concrete = _colour(bpy.data.materials.get(CONCRETE), (spec.get('style') or {}).get('concrete_color', (.5, .5, .48)))
    grass = sidewalk_strips.grass_colour(p, spec)
    nodes, links = road.node_tree.nodes, road.node_tree.links
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    base_in = bs.inputs['Base Color']
    if base_in.is_linked:
        base = base_in.links[0].from_socket
    else:
        rgb = nodes.new('ShaderNodeRGB')
        rgb.outputs[0].default_value = tuple(base_in.default_value)
        base = rgb.outputs[0]
    geo = nodes.new('ShaderNodeNewGeometry')
    sep = nodes.new('ShaderNodeSeparateXYZ')
    links.new(geo.outputs['Position'], sep.inputs[0])
    uv = nodes.new('ShaderNodeCombineXYZ')
    for axis, n_cells, origin in ((0, nx, lo[0]), (1, ny, lo[1])):
        m = nodes.new('ShaderNodeMath')
        m.operation = 'MULTIPLY_ADD'  # u = x / (cell * n) - origin / n
        links.new(sep.outputs[axis], m.inputs[0])
        m.inputs[1].default_value = 1.0 / (cell * n_cells)
        m.inputs[2].default_value = -origin / n_cells
        links.new(m.outputs[0], uv.inputs[axis])
    tex = nodes.new('ShaderNodeTexImage')
    tex.image, tex.interpolation, tex.extension = img, 'Linear', 'CLIP'
    links.new(uv.outputs[0], tex.inputs['Vector'])
    rgb_sep = nodes.new('ShaderNodeSeparateColor')
    links.new(tex.outputs['Color'], rgb_sep.inputs[0])
    out = _mix(nodes, links, rgb_sep.outputs[0], base, concrete)
    out = _mix(nodes, links, rgb_sep.outputs[1], out, grass)
    links.new(out, base_in)
    road['ground_labels'] = rel
    # the LiDAR ground mesh: every face asphalt (labelled like the road), none concrete by default
    faces = 0
    obj = bpy.data.objects.get(GROUND)
    if obj is not None and obj.type == 'MESH':
        slot = next((i for i, s in enumerate(obj.material_slots) if s.material is road), None)
        if slot is None:
            obj.data.materials.append(road)
            slot = len(obj.data.materials) - 1
        for poly in obj.data.polygons:
            if poly.material_index != slot:
                poly.material_index = slot
                faces += 1
        obj.data.update()
        obj['ground_labels'] = rel
    users = sorted({o.name for o in bpy.data.objects if o.type == 'MESH' and any(s.material is road for s in o.material_slots)})
    report.update(applied=True, cells=[int(nx), int(ny)], cell_m=cell, concrete_share=round(float((cw > 0.5).mean()), 4),
                  grass_share=round(float((gw > 0.5).mean()), 4), concrete_rgb=[round(c, 4) for c in concrete],
                  grass_rgb=[round(c, 4) for c in grass], ground_faces_to_asphalt=faces, objects_with_road_material=len(users))
    bpy.context.scene['ground_labels_report'] = json.dumps(report)
    log('static', 'ground_labels', producer=__file__, spec=spec_path, **{k: v for k, v in report.items() if k != 'ground_labels'},
        labels=rel)
    print('GROUND_LABELS', json.dumps(report))
    return report

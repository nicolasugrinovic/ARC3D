"""recipe: your recipe (which spec files make the scene) -> the build's fixed module list.

Your recipe, derived/recipe_vNNN.json (docs/spec_formats.md, "Recipe"):
    {"vehicles": "derived/agents/vehicle_specs_vNNN.json",
     "street": "derived/static/static_specs_vNNN.json",
     "rear_road": "derived/static/rear_road_vNNN.json",        (or null: no rear road)
     "buildings": "derived/buildings/building_inventory_vNNN.json",
     "tiles": "derived/materials/surface_tiles_vNNN.json",     (astra textures)
     "outline_jobs": ["derived/cameras/outline_jobs_vNNN.json", <traced outline files>, ...],
     "overrides": "derived/overrides.json",                    (or null; step 5)
     "composites": "derived/composites/composites_vNNN.json",  (optional)
     "sun": "derived/light/sun_vNNN.json",                     (optional; astra sun)
     "sky": "derived/light/sky_vNNN.json",                     (optional; astra sky)
     "far_context": "derived/buildings/far_context_vNNN.json", (optional; astra skyline)
     "bridge": "derived/static/bridge_vNNN.json",              (optional; astra bridge)
     "exposure_offset": 0.0,                                   (optional; stops, astra colors --regions)
     "ground_texture": "derived/materials/ground_texture_vNNN.json",  (optional; astra ground-texture)
     "notes": "..."}                                           (optional)

expand() turns it into the module recipe reproduce_scene reads, in a fixed module order
(cameras, street, buildings, rear road, vehicles, mesh integrity, surface tiles, render settings,
geometry finalisation; export_scene_v004), every spec path passed explicitly (never a generator default), and an
`audit` block with the outline jobs. A module recipe (with `modules`) is accepted from the Python API (harness
grading builds) but not from the command line.
"""
import json
import pathlib

# walls (astra walls) and objects (the scene object list) are checked, not built
FIELDS = ('vehicles', 'street', 'rear_road', 'buildings', 'tiles', 'outline_jobs', 'overrides', 'composites', 'sun', 'sky',
          'objects', 'far_context', 'bridge', 'exposure_offset', 'notes', 'sky_hdri', 'ground_texture', 'walls')
REQUIRED = ('vehicles', 'street', 'buildings', 'tiles', 'outline_jobs')
SCENE_NAME = 'nuScenes_scene_0103_independent'
COORDINATES = 'nuScenes global XYZ minus origin; metres; Z up'


class RecipeError(ValueError):
    pass


def is_module_recipe(data):
    return isinstance(data, dict) and 'modules' in data


def problems(data):
    """What is wrong with an agent recipe's shape (not the files it names)."""
    if not isinstance(data, dict):
        return ['a recipe is a JSON object']
    if is_module_recipe(data):
        return ['name your spec files (vehicles, street, buildings, ...), not generator modules: the build has a fixed module list']
    out = [f'{k} missing' for k in REQUIRED if not data.get(k)]
    out += [f'unknown field {k!r}' for k in data if k not in FIELDS]
    for k in ('vehicles', 'street', 'rear_road', 'buildings', 'tiles', 'overrides', 'composites', 'sun', 'sky', 'objects',
              'far_context', 'bridge', 'sky_hdri', 'ground_texture', 'walls'):
        if data.get(k) is not None and not isinstance(data[k], str):
            out.append(f'{k} must be a path relative to the project (or null)')
    if data.get('exposure_offset') is not None and not (isinstance(data['exposure_offset'], (int, float))
                                                        and -3 <= data['exposure_offset'] <= 3):
        out.append('exposure_offset must be a number of stops between -3 and 3')
    jobs = data.get('outline_jobs')
    if jobs is not None and not (isinstance(jobs, list) and all(isinstance(j, str) for j in jobs)):
        out.append('outline_jobs must be a list of paths')
    return out


def expand(data, smooth_shading=False, scene_id='scene_0103', textured_vehicles=False, measured_light=False,
           measured_asphalt=False, far_context=False, bridge=False, neutral_light=False, polygons=False, object_support=False,
           sky_hdri=False, ground_walls=False, continued_motion=False, ground_labels=False, photo_ground=False,
           lidar_objects=False, cone_types=False, vegetation=False, organic=False, far_textures=False):
    """Agent recipe -> module recipe (the fixed module order). smooth_shading: composites shaded smooth
    (feature smooth_composites). scene_id names the scene. textured_vehicles, vehicles with baked textures (feature
    vehicle_texture_bake); measured_light, the recipe's `sun` and `sky` light the render (measured_sun, measured_sky);
    measured_asphalt, the tile manifest's road colour on the asphalt (measured_asphalt). far_context, the recipe's
    `far_context` blocks after the buildings and composites (feature far_context); bridge, the recipe's `bridge` lines
    (astra bridge) right after the street (feature bridge_tool); neutral_light, configure_render_v006 (a neutral light
    at unity gain, the recipe's exposure_offset) in place of v005 (feature neutral_light). polygons,
    buildings_apply_v010 (footprint_xy polygons) in place of v009 (feature footprint_polygons). object_support, the
    street objects' support_offset_m (astra support-fit) applied after the static scene (object_support_v001; feature
    object_contact). sky_hdri, configure_render_v007 (the recipe's `sky_hdri` panorama as the sky the cameras see) in
    place of v006 when the recipe names one (feature sky_hdri). ground_walls, the buildings' walls continued down to
    the lowest ground outside them (building_walls_v001, after all the ground and the buildings, before the vehicles
    and the surface tiles; feature ground_walls). continued_motion, moving vehicles continued past their last pose at
    their last speed and heading (continue_motion_v001, right after the vehicles; feature continued_motion).
    ground_labels, the street spec's `ground_labels` on the road material and the LiDAR ground mesh
    (ground_labels_v001, after the road colour; it changes nothing when the spec names none; feature ground_labels).
    photo_ground, every build exports its ground for astra ground-texture and puts the recipe's `ground_texture` on it
    when it names one (photo_ground_v001, after the ground labels; feature photo_ground); lidar_objects, every build
    writes its objects' footprints for astra lidar-objects and the audit (scene_boxes_v001, after the ground texture;
    feature lidar_objects); cone_types, the street's cones as cones, posts or drums (cone_types_v001, right after the
    street; feature cone_types). vegetation, the street spec's hedges, shrubs and grass built with leaves and blades
    (vegetation_v001, right after the street and any bridge) and composites_v002 (its foliage and grass parts) in
    place of v001 (feature vegetation_kinds); organic, composites_v002's scatter, noise and texture (feature
    organic_composites). far_textures, the far blocks with the textures astra skyline wrote (apply_far_context_v002
    in place of v001; feature far_textures)."""
    bad = problems(data)
    if bad:
        raise RecipeError('; '.join(bad))
    modules = [{'module': 'apply_cameras_v001', 'kwargs': {}},
               {'module': 'apply_static_v010', 'kwargs': {'spec_path': data['street']}}]
    if cone_types:
        modules.append({'module': 'cone_types_v001', 'kwargs': {'spec_path': data['street']}})
    if bridge and data.get('bridge'):
        modules.append({'module': 'apply_bridge_v001', 'kwargs': {'bridge_path': data['bridge']}})
    if vegetation:
        modules.append({'module': 'vegetation_v001', 'kwargs': {'spec_path': data['street']}})
    modules.append({'module': 'buildings_apply_v010' if polygons else 'buildings_apply_v009', 'kwargs': {'inventory_path': data['buildings']}})
    if data.get('composites'):  # optional
        kwargs = {'composites_path': data['composites']}
        if smooth_shading:
            kwargs['smooth_shading'] = True
        if vegetation:
            kwargs['vegetation'] = True
        if organic:
            kwargs['organic'] = True
        modules.append({'module': 'composites_v002' if (vegetation or organic) else 'composites_v001', 'kwargs': kwargs})
    if far_context and data.get('far_context'):
        modules.append({'module': 'apply_far_context_v002', 'kwargs': {'spec_path': data['far_context'],
                                                                      'exposure_offset': float(data.get('exposure_offset') or 0.0)}}
                       if far_textures else {'module': 'apply_far_context_v001', 'kwargs': {'spec_path': data['far_context']}})
    if data.get('rear_road'):
        modules.append({'module': 'apply_rear_road_v001', 'kwargs': {'spec_path': data['rear_road']}})
    if object_support:
        modules.append({'module': 'object_support_v001', 'kwargs': {'spec_path': data['street']}})
    if ground_walls:
        modules.append({'module': 'building_walls_v001', 'kwargs': {'inventory_path': data['buildings'],
                                                                    'composites_path': data.get('composites')}})
    modules.append({'module': 'agents_apply_v023' if textured_vehicles else 'agents_apply_v022', 'kwargs': {'spec_path': data['vehicles']}})
    if continued_motion:
        modules.append({'module': 'continue_motion_v001', 'kwargs': {'spec_path': data['vehicles'], 'street_path': data.get('street')}})
    modules += [{'module': 'apply_mesh_integrity_v001', 'kwargs': {}},
                {'module': 'apply_surface_tiles_v006', 'kwargs': {'manifest': data['tiles']}}]
    if measured_asphalt:
        modules.append({'module': 'apply_road_variation_v001', 'kwargs': {'manifest': data['tiles']}})
    if ground_labels:
        modules.append({'module': 'ground_labels_v001', 'kwargs': {'spec_path': data['street']}})
    if photo_ground:
        modules.append({'module': 'photo_ground_v001', 'kwargs': {'manifest': data.get('ground_texture'), 'street': data['street']}})
    if lidar_objects:
        modules.append({'module': 'scene_boxes_v001', 'kwargs': {}})
    if neutral_light:
        hdri = {'sky_hdri': data['sky_hdri']} if sky_hdri and data.get('sky_hdri') else {}
        modules.append({'module': 'configure_render_v007' if hdri else 'configure_render_v006',
                        'kwargs': {'building_inventory': data['buildings'], 'sun': data.get('sun'), 'sky': data.get('sky'),
                                   'exposure_offset': float(data.get('exposure_offset') or 0.0), **hdri}})
    elif measured_light:
        modules.append({'module': 'configure_render_v005', 'kwargs': {'building_inventory': data['buildings'],
                                                                     'sun': data.get('sun'), 'sky': data.get('sky')}})
    else:
        modules.append({'module': 'configure_render_v004', 'kwargs': {'building_inventory': data['buildings']}})
    modules.append({'module': 'finalize_geometry_v001', 'kwargs': {}})
    evidence = {'camera': 'derived/cameras/camera_specs_v001.json', 'world': 'derived/geometry/world_v001.json',
                'buildings': data['buildings'], 'agents': data['vehicles'], 'static': data['street']}
    if data.get('rear_road'):
        evidence['rear_road'] = data['rear_road']
    if data.get('composites'):
        evidence['composites'] = data['composites']
    for k in ('sun', 'sky'):
        if (measured_light or neutral_light) and data.get(k):
            evidence[k] = data[k]
    if sky_hdri and neutral_light and data.get('sky_hdri'):
        evidence['sky_hdri'] = data['sky_hdri']
    if far_context and data.get('far_context'):
        evidence['far_context'] = data['far_context']
    if bridge and data.get('bridge'):
        evidence['bridge'] = data['bridge']
    if photo_ground and data.get('ground_texture'):
        evidence['ground_texture'] = data['ground_texture']
    out = {'producer': 'toolkit.recipe', 'scene_name': SCENE_NAME.replace('scene_0103', scene_id), 'coordinates': COORDINATES, 'modules': modules,
           'export_module': 'export_scene_v004', 'evidence': evidence, 'audit': {'outline_jobs': list(data['outline_jobs'])}}
    if data.get('overrides'):
        out['overrides'] = data['overrides']
    return out


def load(run, rel):
    """The module form of a recipe file (an agent recipe is expanded; a module recipe is returned as is)."""
    data = json.loads((pathlib.Path(run) / rel).read_text())
    return data if is_module_recipe(data) else expand(data)

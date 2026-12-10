"""Apply original surface tiles only to exact brick/asphalt material roles."""
import pathlib,json,re

def apply(project,manifest='derived/materials/surface_tiles_v002.json',application_spec='derived/materials/surface_application_v001.json'):
 import bpy
 from mathutils import Vector
 from hdd_runtime_environment import log
 p=pathlib.Path(project);rules=json.loads((p/application_spec).read_text());textures=json.loads((p/manifest).read_text());applied={};uv_objects=[];basis={}
 for key,tile in textures.items():
  if 'building_spec' in tile:
   s=json.loads((p/tile['building_spec']).read_text());basis[key]=(Vector((*s['front_tangent_xy'],0)),Vector((*s['inward_xy'],0)))
 def role(mat,building_id):
  if not mat or not mat.use_nodes:return None
  name=re.sub(r'\.\d{3}$','',mat.name)
  if name==rules['asphalt_material_name']:return 'asphalt'
  if building_id in textures and name==building_id+rules['building_brick_material_suffix']:return building_id
  # a wall colour per side (buildings_apply_v001 side_colors): the building's tile, tinted by the material's tile_tint
  if building_id in textures and re.fullmatch(re.escape(building_id+rules['building_brick_material_suffix'])+'_(front|back|start|end)',name):return building_id
  return None
 for ob in bpy.data.objects:
  if ob.type!='MESH':continue
  used={poly.material_index for poly in ob.data.polygons};targets={i:role(slot.material,ob.get('building_id')) for i,slot in enumerate(ob.material_slots) if i in used};targets={i:key for i,key in targets.items() if key is not None}
  if not targets:continue
  uv=ob.data.uv_layers.get(rules['uv_name']) or ob.data.uv_layers.new(name=rules['uv_name']);uv.active_render=True;matrix=ob.matrix_world;uv_objects.append(ob.name)
  for poly in ob.data.polygons:
   key=targets.get(poly.material_index)
   if key is None:continue
   tile=textures[key]
   if key!='asphalt':
    u,v=basis[key];normal=matrix.to_3x3()@poly.normal;horizontal=v if abs(normal.dot(u))>abs(normal.dot(v)) else u
   for loop_idx in poly.loop_indices:
    co=matrix@ob.data.vertices[ob.data.loops[loop_idx].vertex_index].co;uv.data[loop_idx].uv=(co.x/tile['tile_size_m'][0],co.y/tile['tile_size_m'][1]) if key=='asphalt' else (co.dot(horizontal)/tile['tile_size_m'][0],co.z/tile['tile_size_m'][1])
  for index,key in targets.items():
   mat=ob.material_slots[index].material
   if mat.name in applied:continue
   tile=textures[key];nodes=mat.node_tree.nodes;links=mat.node_tree.links;bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');tex=nodes.new('ShaderNodeTexImage');tex.label=rules['generated_texture_label'];im=bpy.data.images.load(str(p/tile['file']),check_existing=True);im.pack();tex.image=im;tex.extension=rules['texture_extension'];links.new(tex.outputs['Color'],bs.inputs['Base Color'])
   if mat.get('tile_tint'):
    mix=nodes.new('ShaderNodeMix');mix.data_type='RGBA';mix.blend_type='MULTIPLY';mix.inputs['Factor'].default_value=1.0;mix.inputs[7].default_value=(*mat['tile_tint'],1.0)
    links.new(tex.outputs['Color'],mix.inputs[6]);links.new(mix.outputs[2],bs.inputs['Base Color'])
   bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=rules['bump_strength'];bump.inputs['Distance'].default_value=rules['bump_distance_m'];links.new(tex.outputs['Color'],bump.inputs['Height']);links.new(bump.outputs['Normal'],bs.inputs['Normal']);mat['surface_tile_role']='asphalt' if key=='asphalt' else 'brick';mat['surface_tile_spec']=manifest;applied[mat.name]={'role':mat['surface_tile_role'],'tile_key':key,'image':tile['file']}
 result={'application_spec':application_spec,'texture_manifest':manifest,'textured_materials':applied,'uv_objects':uv_objects};log('materials','semantic_surface_tiles_applied',producer=__file__,result=result);return result

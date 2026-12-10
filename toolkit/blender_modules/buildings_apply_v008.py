"""Frozen architecture plus the source-reviewed L05 upper block and L06 sign."""
from pathlib import Path
import json,math
import bpy
from mathutils import Matrix
import buildings_apply_v007 as previous
base=previous.base

def add_details(spec,collection):
 if spec.get('upper_modern_block'):
  q=spec['upper_modern_block'];materials=[base.simple_material(spec['id']+'_upper_gray',q['color'],.8),base.simple_material(spec['id']+'_upper_glazing',q['window_color'],.35,.15),base.simple_material(spec['id']+'_upper_frame',[.13,.15,.14],.5,.25)]
  batch=base.MeshBatch(spec['id']+'_upper_modern_block',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,materials);x,y,z=q['x_m'],q['y_m'],spec['height_m'];w,d,h=q['width_m'],q['depth_m'],q['height_m'];batch.box(x,y,z,w,d,h,0)
  for side in ['front','near']:
   width=w if side=='front' else d;count=q['bays'];bay=width/count;fh=h/q['floors']
   for floor in range(q['floors']):
    for k in range(count):
     a=(k+.5)*bay;zz=z+floor*fh+.55;ww=bay*(.27 if k%2 else .38);hh=fh-.95
     if side=='front':batch.box(x+a-ww/2,y-.06,zz,ww,.08,hh,1);batch.box(x+a-ww/2,y-.085,zz,.045,.05,hh,2)
     else:batch.box(x-.06,y+a-ww/2,zz,.08,ww,hh,1);batch.box(x-.085,y+a-ww/2,zz,.05,.045,hh,2)
  batch.box(x-.08,y-.08,z+h-.18,w+.16,d+.16,.22,2);batch.finish(spec['id'])
 if spec.get('vertical_blade_sign'):
  q=spec['vertical_blade_sign'];materials=[base.simple_material(spec['id']+'_blade_red',q['panel_color'],.8),base.simple_material(spec['id']+'_blade_letters',q['letter_color'],.6)];batch=base.MeshBatch(spec['id']+'_vertical_blade_sign',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,materials);x=q['x_m'];y=-q['projection_m'];z=q['bottom_m'];h=q['height_m'];batch.box(x,y,z,q['thickness_m'],q['projection_m'],h,0)
  for zz in [z,z+h-.06]:batch.box(x-.02,y-.02,zz,q['thickness_m']+.04,q['projection_m']+.04,.06,1)
  batch.finish(spec['id']);pos=batch.xyz((x-.025,y+q['projection_m']/2,z+h/2));ob=base.text_object(collection,spec['id']+'_blade_raised_letters',q['text'],pos,-batch.u,q['text_size_m'],materials[1],spec['id']);ob.matrix_world=ob.matrix_world@Matrix.Rotation(-math.pi/2,4,'Z')

def refined_building(spec,collection):
 ob=previous.refined_building(spec,collection);add_details(spec,collection);return ob

def apply(project,inventory_path='derived/buildings/building_inventory_v009.json'):
 p=Path(project);inventory=json.loads((p/inventory_path).read_text());collection=bpy.data.collections.new('Architecture_and_Landmarks');bpy.context.scene.collection.children.link(collection);created=[]
 for row in inventory['objects']:
  s=json.loads((p/row['path']).read_text());created.append(base.make_bottle(s,collection) if s['kind']=='lathed_landmark' else refined_building(s,collection))
  for ob in collection.objects:
   if ob.get('building_id')==s['id']:ob['evidence_spec']=row['path']
 return {'building_root_objects':len(created),'inventory':inventory_path,'late_facade_detail_ids':['L05_buff_corner','L06_long_warehouse']}

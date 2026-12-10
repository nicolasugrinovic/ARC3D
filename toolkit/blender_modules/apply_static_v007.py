"""Final detailed static scene with continuous cross-street and lowered access curb."""
import pathlib,json
def apply(project,spec_path='derived/static/static_specs_v009.json'):
 import bpy
 from mathutils import Vector
 from hdd_runtime_environment import log
 import apply_static_v006
 s=apply_static_v006.apply(project,spec_path);p=pathlib.Path(project);axis=Vector((*s['world']['street_axis_xy'],0));count=0
 for crossing in s.get('access_crossings',[]):
  root=bpy.data.objects['Sidewalk_'+crossing['side']];a,b=crossing['flat_s'];lo,hi=crossing['ramp_s']
  for obj in root.children_recursive:
   if obj.type!='MESH':continue
   for vertex in obj.data.vertices:
    ss=(obj.matrix_world@vertex.co).dot(axis);weight=max(0.,min(1.,(ss-lo)/(a-lo),(hi-ss)/(hi-b)))
    if weight:vertex.co.z-=crossing['lowering_m']*weight;count+=1
   obj.data.update()
  root['access_crossing_evidence']=crossing['evidence']
 bpy.context.view_layer.update();rows=[]
 for item in s['objects']:
  obj=bpy.data.objects[item['id']];row={'id':item['id'],'source_base_z':item['location'][2]}
  if 'support_z_m' in obj:row.update(status='supported',surface=obj['support_surface'],support_z=obj['support_z_m'],delta_m=obj['support_adjustment_m'],actual_geometry_base_z_before=obj['support_z_m']-obj['support_adjustment_m'],method='extend base profile retaining finial' if item['kind'] in ['lamp','stone_light'] else 'translate complete static object to actual support')
  else:row['status']='unmeasured_support'
  rows.append(row)
 report={'producer':__file__,'spec':spec_path,'terrain':s['mainland_ground'],'rows':rows,'summary':{'supported':sum(r['status']=='supported' for r in rows),'unmeasured':sum(r['status']!='supported' for r in rows),'max_adjustment_m':max((abs(r.get('delta_m',0)) for r in rows),default=0.0)}};out=p/'outputs/validation'/('static_contact_adjustments_v004_'+__import__('os').environ.get('ASTRA_BUILD_VERSION','build')+'.json')
 if not out.exists():
  with out.open('x') as f:json.dump(report,f,indent=2)
 log('static','final_access_geometry_applied',producer=__file__,spec=spec_path,report=str(out),sidewalk_vertices_lowered=count,summary=report['summary']);return s

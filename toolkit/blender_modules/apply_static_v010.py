"""Final source-reviewed intersection paint gap; support geometry unchanged."""
import pathlib,json
def apply(project,spec_path='derived/static/static_specs_v011.json'):
 import bpy,bmesh,apply_static_v008
 from hdd_runtime_environment import log
 s=apply_static_v008.apply(project,spec_path);p=pathlib.Path(project);axis=s['world']['street_axis_xy'];gaps=s['road']['paint']['centerline_exclusion_intervals'];root=bpy.data.objects['Road_markings'];components=0;removed_faces=0
 for obj in [root,*root.children_recursive]:
  if obj.type!='MESH':continue
  yellow={i for i,slot in enumerate(obj.material_slots) if slot.material and slot.material.name=='Road marking yellow'}
  if not yellow:continue
  bm=bmesh.new();bm.from_mesh(obj.data);seen=set();remove=[]
  for seed in bm.faces:
   if seed in seen or seed.material_index not in yellow:continue
   stack=[seed];group=[];seen.add(seed)
   while stack:
    face=stack.pop();group.append(face)
    for edge in face.edges:
     for other in edge.link_faces:
      if other not in seen and other.material_index in yellow:seen.add(other);stack.append(other)
   vertices={v for face in group for v in face.verts};center=sum((obj.matrix_world@v.co).x*axis[0]+(obj.matrix_world@v.co).y*axis[1] for v in vertices)/len(vertices)
   if any(g['s_start']<=center<=g['s_end'] for g in gaps):remove.extend(group);components+=1
  removed_faces+=len(remove);bmesh.ops.delete(bm,geom=remove,context='FACES');bm.to_mesh(obj.data);bm.free();obj.data.update();obj['paint_gap_evidence']='derived/static/intersection_paint_review_v001.json'
 assert components>0 or not gaps,'centerline_exclusion_intervals remove no yellow paint: check their s range'
 rows=[]
 for item in s['objects']:
  root=bpy.data.objects[item['id']];row={'id':item['id'],'source_base_z':item['location'][2]}
  if 'support_z_m' in root:row.update(status='supported',surface=root['support_surface'],support_z=root['support_z_m'],delta_m=root['support_adjustment_m'],actual_geometry_base_z_before=root['support_z_m']-root['support_adjustment_m'],method='extend base profile retaining finial' if item['kind'] in ['lamp','stone_light'] else 'translate complete static object to actual support')
  else:row['status']='unmeasured_support'
  rows.append(row)
 report={'producer':__file__,'spec':spec_path,'terrain':s['mainland_ground'],'scope':'Paint-only change from static_specs_v010; all support surfaces and static object geometry/locations remain unchanged. Contact rows are read from actual generated objects.','removed_yellow_strip_components':components,'rows':rows,'summary':{'supported':sum(r['status']=='supported' for r in rows),'unmeasured':sum(r['status']!='supported' for r in rows),'max_adjustment_m':max((abs(r.get('delta_m',0)) for r in rows),default=0.0)}};out=p/'outputs/validation'/('static_contact_adjustments_v006_'+__import__('os').environ.get('ASTRA_BUILD_VERSION','build')+'.json')
 if not out.exists():
  with out.open('x') as f:json.dump(report,f,indent=2)
 log('static','final_paint_only_contact_report',producer=__file__,spec=spec_path,report=str(out),removed_yellow_strip_components=components,summary=report['summary']);return s

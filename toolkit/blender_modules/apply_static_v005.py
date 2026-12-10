"""Apply final detailed static set, corrected curb clearance and continuous measured ground."""
import json,pathlib
def apply(project,spec_path='derived/static/static_specs_v007.json'):
 import bpy,bmesh
 from mathutils import Vector
 from mathutils.bvhtree import BVHTree
 from hdd_runtime_environment import log
 import apply_static_v003
 s=apply_static_v003.apply(project,spec_path);p=pathlib.Path(project);coll=bpy.data.collections['Street_Infrastructure'];terrain=json.loads((p/s['mainland_ground']).read_text());mesh=bpy.data.meshes.new('Mainland_LiDAR_ground_surface');mesh.from_pydata(terrain['vertices'],[],terrain['triangles']);mesh.materials.append(bpy.data.materials['Concrete and granite']);mesh.materials.append(bpy.data.materials['Road weathered aggregate']);mesh.update()
 for polygon,index in zip(mesh.polygons,terrain['face_materials']):polygon.material_index=index
 ground=bpy.data.objects.new('Mainland_LiDAR_ground',mesh);coll.objects.link(ground);ground['evidence']='Foreground-removed LiDAR, bounded robust local planes, explicit fallback';ground['source']=s['mainland_ground'];ground['confidence']=.65
 roots=['Metric_ground_and_road','Sidewalk_left','Sidewalk_right','Measured_pedestrian_plaza_support','Mainland_LiDAR_ground']
 for name in roots[:-1]:
  root=bpy.data.objects.get(name)
  if not root:continue
  for obj in root.children_recursive:
   if obj.type=='MESH':
    bm=bmesh.new();bm.from_mesh(obj.data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(obj.data);bm.free();obj.data.update()
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();surfaces=[]
 for name in roots:
  root=bpy.data.objects.get(name)
  if not root:continue
  for obj in [root]+list(root.children_recursive):
   if obj.type!='MESH':continue
   evaluated=obj.evaluated_get(deps);me=evaluated.to_mesh();verts=[evaluated.matrix_world@v.co for v in me.vertices];faces=[tuple(poly.vertices) for poly in me.polygons];surfaces.append((name,BVHTree.FromPolygons(verts,faces)));evaluated.to_mesh_clear()
 contacts=[]
 for item in s['objects']:
  root=bpy.data.objects[item['id']];x,y,z=item['location'];hits=[]
  for name,tree in surfaces:
   hit=tree.ray_cast(Vector((x,y,5)),Vector((0,0,-1)),12)
   if hit[0] is not None:hits.append((hit[0].z,name))
  if not hits:contacts.append({'id':item['id'],'status':'unmeasured_support','source_base_z':z});continue
  support_z,surface=max(hits);actual_z=z
  if item['kind']=='tree':
   bark=[child for child in root.children if child.type=='MESH' and any(m and m.name.startswith('Tree bark') for m in child.data.materials)]
   if bark:actual_z=min((child.matrix_world@v.co).z for child in bark for v in child.data.vertices)
  delta=support_z-actual_z
  if item['kind'] in ['lamp','stone_light']:
   affected=0
   for child in root.children_recursive:
    if child.type!='MESH':continue
    for v in child.data.vertices:
     if abs(v.co.z-actual_z)<.002:v.co.z+=delta;affected+=1
    child.data.update()
   mode='extend base profile to support; calibrated finial retained';root['support_vertices_adjusted']=affected
  else:root.location.z+=delta;mode='translate complete static object to actual support'
  root['support_surface']=surface;root['support_z_m']=support_z;root['support_adjustment_m']=delta;contacts.append({'id':item['id'],'status':'supported','surface':surface,'source_base_z':z,'actual_geometry_base_z_before':actual_z,'support_z':support_z,'delta_m':delta,'method':mode})
 report={'producer':__file__,'spec':spec_path,'terrain':s['mainland_ground'],'rows':contacts,'summary':{'supported':sum(r['status']=='supported' for r in contacts),'unmeasured':sum(r['status']!='supported' for r in contacts),'max_adjustment_m':max((abs(r.get('delta_m',0)) for r in contacts),default=0.0)}};out=p/'outputs/validation'/('static_contact_adjustments_v002_'+__import__('os').environ.get('ASTRA_BUILD_VERSION','build')+'.json')
 if not out.exists():
  with out.open('x') as f:json.dump(report,f,indent=2)
 log('static','corrected_static_support_applied',producer=__file__,spec=spec_path,terrain=s['mainland_ground'],summary=report['summary'],report=str(out));return s

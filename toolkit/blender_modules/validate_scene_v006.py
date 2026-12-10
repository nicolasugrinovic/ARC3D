"""Audit actual rendered vehicle surfaces against evaluated road and terrain."""
import pathlib,json,math,collections

def run(project,version='v006'):
 import bpy,numpy as np
 from mathutils import Vector
 from mathutils.bvhtree import BVHTree
 from hdd_runtime_environment import log
 p=pathlib.Path(project);scene=bpy.context.scene;cameras=json.loads((p/'derived/cameras/camera_specs_v001.json').read_text());times=sorted(set(f['timestamp_us'] for c in cameras['cameras'].values() for f in c['frames']));t0=cameras['t0_us'];objects=[o for o in bpy.data.objects if o.type=='MESH' and 'instance_token' in o]
 support_names=('Metric_ground_and_road','Sidewalk_left','Sidewalk_right','Measured_pedestrian_plaza_support','Mainland_LiDAR_ground');vertices=[];faces=[];owners=[];mesh_names=[];deps=bpy.context.evaluated_depsgraph_get()
 for name in support_names:
  root=bpy.data.objects.get(name)
  if not root:continue
  for obj in [root,*root.children_recursive]:
   if obj.type!='MESH':continue
   evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();mesh.calc_loop_triangles();start=len(vertices);vertices.extend(evaluated.matrix_world@v.co for v in mesh.vertices);mesh_names.append(obj.name)
   for tri in mesh.loop_triangles:
    points=[vertices[start+i] for i in tri.vertices];normal=(points[1]-points[0]).cross(points[2]-points[0])
    if normal.length<1e-10 or abs(normal.normalized().z)<.1:continue
    faces.append(tuple(start+i for i in tri.vertices));owners.append(name)
   evaluated.to_mesh_clear()
 if not faces:raise RuntimeError('No support triangles found')
 tree=BVHTree.FromPolygons(vertices,faces,all_triangles=True);cached={};all_rendered={};vertex_scope={};results={o.name:[] for o in objects};pose_cache={};failures=[];missing=[];lowest_failures=[]
 for obj in objects:
  indices=sorted({int(i) for polygon in obj.data.polygons for i in polygon.vertices})
  if not indices:raise RuntimeError('Vehicle has no rendered polygon vertices: '+obj.name)
  a=np.array([obj.data.vertices[i].co[:] for i in indices],dtype=float);all_rendered[obj.name]=a;cached[obj.name]=a[a[:,2]<=a[:,2].min()+.30];vertex_scope[obj.name]={'rendered_face_referenced_vertices':len(a),'loose_vertices_excluded':len(obj.data.vertices)-len(a)}
 def measure(obj):
  matrix=np.array(obj.matrix_world);key=(obj.name,matrix.tobytes())
  if key in pose_cache:return pose_cache[key]
  a=all_rendered[obj.name] if max(abs(matrix[2,0]),abs(matrix[2,1]))>1e-6 else cached[obj.name];v=a@matrix[:3,:3].T+matrix[:3,3];v=v[v[:,2]<=v[:,2].min()+.30];gaps=[];roots=collections.Counter();lowest_indices=set(np.flatnonzero(v[:,2]<=v[:,2].min()+.002).tolist());lowest_gaps=[];lowest_roots=collections.Counter()
  for i,point in enumerate(v):
   hit,normal,index,distance=tree.ray_cast(Vector((point[0],point[1],point[2]+2.)),Vector((0,0,-1)),6.)
   if hit is None:continue
   gap=float(point[2]-hit.z);gaps.append(gap);roots[owners[index]]+=1
   if i in lowest_indices:lowest_gaps.append(gap);lowest_roots[owners[index]]+=1
  row={'lower_vertices':len(v),'support_hits':len(gaps),'missing_vertex_rays':len(v)-len(gaps),'support_roots':dict(roots),'minimum_signed_gap_m':min(gaps) if gaps else None,'maximum_signed_gap_m':max(gaps) if gaps else None,'lowest_2mm_band_vertices':len(lowest_indices),'lowest_band_support_hits':len(lowest_gaps),'lowest_band_min_gap_m':min(lowest_gaps) if lowest_gaps else None,'lowest_band_max_gap_m':max(lowest_gaps) if lowest_gaps else None,'lowest_band_support_roots':dict(lowest_roots)};pose_cache[key]=row;return row
 for ts in times:
  frame=1+(ts-t0)*cameras['fps']/1e6;scene.frame_set(math.floor(frame),subframe=frame%1);bpy.context.view_layer.update()
  for obj in objects:
   # a continued vehicle removed (continue_motion_v001)
   if 'removed_after_us' in obj and ts>=int(obj['removed_after_us']):continue
   row=measure(obj);results[obj.name].append(row);gap=row['minimum_signed_gap_m'];lowest=row['lowest_band_min_gap_m']
   if gap is None:missing.append({'object':obj.name,'timestamp_us':ts,'reason':'No downward lower-vertex support hits'})
   elif abs(gap)>.10:failures.append({'object':obj.name,'timestamp_us':ts,'signed_gap_m':gap,'support_roots':row['support_roots']})
   if lowest is None or abs(lowest)>.10:lowest_failures.append({'object':obj.name,'timestamp_us':ts,'lowest_band_signed_gap_m':lowest,'support_roots':row['lowest_band_support_roots']})
 per=[]
 for obj in objects:
  rows=results[obj.name];gaps=[r['minimum_signed_gap_m'] for r in rows if r['minimum_signed_gap_m'] is not None];lower=[r['lowest_band_min_gap_m'] for r in rows if r['lowest_band_min_gap_m'] is not None];roots=collections.Counter()
  for row in rows:roots.update(row['support_roots'])
  per.append({'object':obj.name,'evaluated_timestamps':len(times),**vertex_scope[obj.name],'max_abs_gap_m':max(map(abs,gaps)) if gaps else None,'min_gap_m':min(gaps) if gaps else None,'max_gap_m':max(gaps) if gaps else None,'off_surface_count':sum(abs(v)>.10 for v in gaps),'missing_support_pose_count':len(rows)-len(gaps),'lowest_band_max_abs_gap_m':max(map(abs,lower)) if lower else None,'lowest_band_missing_pose_count':len(rows)-len(lower),'lower_vertex_missing_rays':sum(row['missing_vertex_rays'] for row in rows),'support_roots':dict(roots),'first_pose_measurement':rows[0]})
 roots=[o for o in bpy.data.objects if 'kind' in o and 'evidence' in o];counts=collections.Counter(o['kind'] for o in roots);evidence=collections.Counter(str(o['evidence']) for o in roots);matched=sum(o.get('lidar_points',0)>0 for o in roots);nonfinite=[];vertex_count=polygon_count=0
 for obj in bpy.data.objects:
  if obj.type=='MESH':
   vertex_count+=len(obj.data.vertices);polygon_count+=len(obj.data.polygons)
   if not np.all(np.isfinite(np.array([v.co[:] for v in obj.data.vertices]))):nonfinite.append(obj.name)
 measured=[row['max_abs_gap_m'] for row in per if row['max_abs_gap_m'] is not None]
 overall={'objects':len(objects),'agent_timestamp_pairs':len(objects)*len(times),'unique_evaluated_transforms':len(pose_cache),'off_surface_over_0_10m':len(failures),'unsupported_agent_timestamp_pairs':len(missing),'max_abs_gap_m':max(measured) if measured else None,'failures':failures,'missing_support':missing,'lowest_mesh_band_off_surface_or_missing_pairs':len(lowest_failures),'lowest_mesh_band_failures':lowest_failures,'passed':not failures and not missing and not lowest_failures,'scope':'Only vertices referenced by valid rendered polygons are evaluated. Downward raycasts test every rendered vertex within bottom0.30m. Strict lowest2mm rendered-mesh band is reported separately. Missing support is never zero. Road/sidewalk normals accepted either winding. Decorative Bridge_and_harbor excluded; bridge roadway belongs to Metric_ground_and_road. Static transforms cached; all source object/timestamp pairs counted.'}
 report={'producer':__file__,'blend':bpy.data.filepath,'objects':len(bpy.data.objects),'mesh_objects':sum(o.type=='MESH' for o in bpy.data.objects),'camera_objects':sum(o.type=='CAMERA' for o in bpy.data.objects),'frames':[scene.frame_start,scene.frame_end],'unit_scale':scene.unit_settings.scale_length,'support_geometry':{'root_names':support_names,'mesh_names':mesh_names,'triangles':len(faces)},'ground_contact':per,'ground_contact_overall':overall,'static_inventory':{'total':len(roots),'by_class':dict(counts),'by_evidence':dict(evidence),'with_lidar_points':matched,'scope':'Modeled inventory, not proof of exhaustive source detection.'},'geometry':{'vertices':vertex_count,'polygons':polygon_count,'nonfinite_objects':nonfinite}}
 out=p/'outputs/validation'/f'scene_audit_{version}.json';out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('x') as f:json.dump(report,f,indent=2)
 # every vehicle's lowest-vertex gap at every evaluated timestamp, for astra support-fit
 with (p/'outputs/validation'/f'contact_rows_{version}.json').open('x') as f:json.dump({'times':[int(t) for t in times],'gaps':{o.name:[r['minimum_signed_gap_m'] for r in results[o.name]] for o in objects},'lowest':{o.name:[r['lowest_band_min_gap_m'] for r in results[o.name]] for o in objects}},f)
 scene.frame_set(1);log('validation','rendered_surface_scene_audit_complete',producer=__file__,output=out,ground_contact_pairs=len(objects)*len(times),off_surface=len(failures),missing_support=len(missing),lowest_band_failures=len(lowest_failures),max_gap_m=overall['max_abs_gap_m']);return report

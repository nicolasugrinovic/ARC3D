"""Final vehicle integration with explicit derived spec selection and full timeline."""
import json,pathlib
import bpy,numpy as np
from agents_apply_v002 import fallback,curves,vertex_material

def apply(project,spec_path='derived/agents/vehicle_specs_v003.json'):
 P=pathlib.Path(project);spec=json.loads((P/spec_path).read_text());cams=json.loads((P/'derived/cameras/camera_specs_v001.json').read_text());world=json.loads((P/'derived/geometry/world_v001.json').read_text());plane=np.array(world['ground_plane_z_from_local_xy']);from hdd_runtime_environment import ground_model;G=ground_model(P,world);gz=(lambda x,y:G.z(x,y)) if G.measured else (lambda x,y:float(np.r_[x,y,1]@plane));t0=cams['t0_us'];fps=cams['fps'];col=bpy.data.collections.new('Vehicles and parked bicycles');bpy.context.scene.collection.children.link(col);material=vertex_material();made=[]
 for s in spec['vehicles']:
  if s.get('metric_mesh_path'):
   data=np.load(P/s['metric_mesh_path']);vertices=data['vertices'];faces=data['faces'];colors=data['colors'].astype(np.float32)/255
  else:vertices,faces,colors=fallback(s)
  mesh=bpy.data.meshes.new(s['object_name']+'_mesh');mesh.from_pydata(vertices.tolist(),[],faces.tolist() if hasattr(faces,'tolist') else faces);mesh.update();o=bpy.data.objects.new(s['object_name'],mesh);col.objects.link(o);mesh.materials.append(material);attr=mesh.color_attributes.new(name='Col',type='BYTE_COLOR',domain='POINT');attr.data.foreach_set('color_srgb',colors.ravel())
  for poly in mesh.polygons:poly.use_smooth=True
  for k in ['instance_token','asset_source','category','review_reason']:o[k]=s[k]
  o['evidence']=s['confidence'];o['support_model']=spec['support_model'];o['spec_path']=spec_path;o['static']=s['static'];poses=s['poses']
  if s['static']:
   p=poses[len(poses)//2];o.location=p['location'];o.location.z=gz(o.location.x,o.location.y);o.rotation_euler=(0,0,p['yaw'])
  else:
   yaw_values=np.unwrap([p['yaw'] for p in poses])
   for p,yaw in zip(poses,yaw_values):
    frame=1+(p['timestamp_us']-t0)*fps/1e6;loc=p['location'];o.location=(loc[0],loc[1],gz(loc[0],loc[1]));o.rotation_euler=(0,0,float(yaw));o.keyframe_insert('location',frame=frame);o.keyframe_insert('rotation_euler',frame=frame)
   if o.animation_data and o.animation_data.action:
    for fc in curves(o.animation_data.action):
     for kp in fc.keyframe_points:kp.interpolation='LINEAR'
  made.append(o.name)
 from hdd_runtime_environment import log
 log('agents','vehicles_applied',producer=__file__,spec_path=spec_path,objects=len(made),static=sum(s['static'] for s in spec['vehicles']),dynamic=sum(not s['static'] for s in spec['vehicles']),support_model=spec['support_model'])
 print('AGENTS_APPLY_V003',len(made));return made

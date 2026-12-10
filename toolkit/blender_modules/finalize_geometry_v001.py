"""Make raised signage exportable, set visible scene defaults, preserve metric metadata."""
def apply(project):
 import bpy
 from hdd_runtime_environment import log,SCENE_NAME,PROJECT_NAME
 scene=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();converted=[]
 for ob in list(bpy.data.objects):
  if ob.type!='FONT':continue
  name=ob.name;mesh=bpy.data.meshes.new_from_object(ob.evaluated_get(deps));matrix=ob.matrix_world.copy();parent=ob.parent;props={k:ob[k] for k in ob.keys()};collections=list(ob.users_collection);new=bpy.data.objects.new(name+'_mesh',mesh)
  for c in collections:c.objects.link(new)
  new.parent=parent;new.matrix_world=matrix
  for k,v in props.items():new[k]=v
  bpy.data.objects.remove(ob,do_unlink=True);new.name=name;converted.append(name)
 scene.camera=bpy.data.objects['CAM_FRONT'];scene.frame_set(1);scene.render.resolution_percentage=100;scene.render.resolution_x=scene.camera.get('source_width',1600);scene.render.resolution_y=scene.camera.get('source_height',900)
 scene['project']=PROJECT_NAME;scene['source_scene']='nuScenes '+SCENE_NAME;scene['reconstruction_independence']='Factory-empty build; independent geometry and checks; approved SAM3D vehicles only';scene['no_pedestrians_or_cyclists']=True
 for screen in bpy.data.screens:
  for area in screen.areas:
   if area.type=='VIEW_3D':area.spaces.active.region_3d.view_perspective='CAMERA';area.spaces.active.clip_end=2000
 log('export','signage_converted_to_mesh',producer=__file__,count=len(converted),objects=converted)
 return converted

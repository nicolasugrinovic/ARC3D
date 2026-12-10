"""Export from a valid explicit context after a factory-empty rebuild via MCP."""
def export(project,version='v002'):
 import bpy
 import export_scene_v003
 from hdd_runtime_environment import log
 scene=bpy.context.scene
 windows=list(bpy.context.window_manager.windows)
 window=next((w for w in windows if w.scene==scene),windows[0] if windows else None)
 view=scene.view_layers[0]
 active=next((o for o in scene.objects if o.type=='MESH'),None)
 assert active is not None,'No mesh to establish export context'
 view.objects.active=active
 context={'scene':scene,'view_layer':view,'active_object':active,'object':active}
 if window:
  window.scene=scene;window.view_layer=view;context['window']=window
  area=next((a for a in window.screen.areas if a.type=='VIEW_3D'),None)
  if area:
   context['area']=area
   region=next((r for r in area.regions if r.type=='WINDOW'),None)
   if region:context['region']=region
 log('export','explicit_factory_context_export',producer=__file__,version=version,active_object=active.name,window_available=window is not None)
 with bpy.context.temp_override(**context):
  return export_scene_v003.export(project,version)

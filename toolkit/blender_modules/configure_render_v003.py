"""Render and illumination configuration driven by the reviewed appearance spec."""
import pathlib,json
DEFAULT_APPEARANCE=str(pathlib.Path(__file__).resolve().parents[1]/'defaults'/'appearance_v001.json')
def apply(project,preview=False,appearance=DEFAULT_APPEARANCE):
 import bpy
 from hdd_runtime_environment import log
 p=pathlib.Path(project);s=json.loads((p/appearance).read_text());scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=s['preview_samples'] if preview else s['samples'];scene.cycles.use_denoising=True;scene.cycles.max_bounces=5;scene.cycles.diffuse_bounces=3;scene.cycles.glossy_bounces=3;scene.cycles.transparent_max_bounces=4
 prefs=bpy.context.preferences.addons['cycles'].preferences
 try:
  prefs.compute_device_type='OPTIX';prefs.get_devices();gpu=[d for d in prefs.devices if d.type=='OPTIX'];chosen=gpu[min(4,len(gpu)-1)] if gpu else None
  for d in prefs.devices:d.use=d==chosen
  scene.cycles.device='GPU';log('render','gpu_selected',device=chosen.name if chosen else None,id=chosen.id if chosen else None)
 except Exception as e:scene.cycles.device='CPU';log('render','gpu_fallback_cpu',error=str(e))
 scene.render.use_persistent_data=True;scene.render.film_transparent=False;world=bpy.data.worlds.new('Procedural overcast sky');world.use_nodes=True;scene.world=world;n=world.node_tree.nodes;l=world.node_tree.links;bg=next(x for x in n if x.type=='BACKGROUND');bg.inputs['Strength'].default_value=s['world_strength'];coord=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=s['sky_noise_scale'];noise.inputs['Detail'].default_value=s['sky_noise_detail'];noise.inputs['Roughness'].default_value=s['sky_noise_roughness'];l.new(coord.outputs['Normal'],noise.inputs['Vector']);ramp=n.new('ShaderNodeValToRGB')
 for e,(position,color) in zip(ramp.color_ramp.elements,s['sky_ramp']):e.position=position;e.color=color
 l.new(noise.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs['Color'],bg.inputs['Color']);light=bpy.data.lights.new('Cloud filtered daylight','SUN');light.energy=s['sun_energy'];light.angle=s['sun_angle'];ob=bpy.data.objects.new(light.name,light);scene.collection.objects.link(ob);ob.rotation_euler=s['sun_rotation'];scene.view_settings.view_transform='AgX';scene.view_settings.exposure=s['exposure'];scene.view_settings.gamma=s['gamma']
 for mat in bpy.data.materials:
  if mat.use_nodes and ('glazing' in mat.name.lower()):
   bs=next((x for x in mat.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None)
   if bs:bs.inputs['Base Color'].default_value=s['glazing_color'];bs.inputs['Metallic'].default_value=s['glazing_metallic'];bs.inputs['Roughness'].default_value=s['glazing_roughness']
 scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8';scene.render.image_settings.compression=30;scene['appearance_spec']='toolkit/defaults/appearance_v001.json' if appearance==DEFAULT_APPEARANCE else str(appearance);log('render','appearance_config_applied',producer=__file__,spec=scene['appearance_spec'],samples=scene.cycles.samples)

"""Review exported GLB in independent Blender with imported NLA tracks activated."""
import argparse,json,pathlib,sys,math,traceback,struct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from hdd_runtime_environment import PROJECT as P  # run folder from the launcher
from hdd_runtime_environment import configure,log
configure()
import bpy,numpy as np
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
from review_glb_import_v001 import curves
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--glb',required=True);ap.add_argument('--version',default='glb_import_v002');a=ap.parse_args(sys.argv[sys.argv.index('--')+1:]);out=P/'outputs/validation'/a.version;out.mkdir(parents=True,exist_ok=False);source=P/a.glb;spec=json.loads((P/'derived/cameras/camera_specs_v001.json').read_text());appearance=json.loads(((P/'derived/render/appearance_v001.json') if (P/'derived/render/appearance_v001.json').is_file() else pathlib.Path(__file__).resolve().parents[1]/'defaults'/'appearance_v001.json').read_text());bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;scene.render.fps=spec['fps'];scene.render.fps_base=1.;bpy.ops.import_scene.gltf(filepath=str(source));scene.render.resolution_x=1600;scene.render.resolution_y=900;scene.render.resolution_percentage=100;scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1.;activated=[]
 for obj in bpy.data.objects:
  ad=obj.animation_data
  if not ad:continue
  strips=[strip for track in ad.nla_tracks for strip in track.strips if strip.action]
  if not ad.action and strips:
   strip=strips[0];action=strip.action;slot=strip.action_slot if hasattr(strip,'action_slot') else None;ad.action=action
   if slot is not None:ad.action_slot=slot
   activated.append({'object':obj.name,'action':action.name,'source':'first imported NLA strip'})
  for track in ad.nla_tracks:track.mute=True
 with source.open('rb') as f:
  header=f.read(20);length,kind=struct.unpack_from('<I4s',header,12);assert kind==b'JSON';doc=json.loads(f.read(length))
 cameras={}
 for name,c in spec['cameras'].items():
  # the camera's own photo size (KITTI-360: 1408 x 376)
  scene.render.resolution_x,scene.render.resolution_y=c['width'],c['height']
  obj=bpy.data.objects[name];raw=obj.get('source_intrinsics',obj.data.get('source_intrinsics'));k=np.array(json.loads(raw) if isinstance(raw,str) else raw);obj.data.sensor_fit='HORIZONTAL';obj.data.sensor_width=36.;obj.data.lens=k[0,0]*36/c['width'];obj.data.shift_x=(c['width']/2-k[0,2])/c['width'];obj.data.shift_y=(k[1,2]-c['height']/2)/c['width'];obj.data.clip_start=.05;obj.data.clip_end=1000.;assert obj.animation_data.action,name;keys=sorted({float(key.co.x) for fc in curves(obj.animation_data.action) for key in fc.keyframe_points});frame=keys[0];scene.frame_set(math.floor(frame),subframe=frame%1);bpy.context.view_layer.update();f=c['frames'][0];expected=Matrix(f['world_from_cv'])@Matrix.Diagonal((1.,-1.,-1.,1.));delta=np.array(obj.matrix_world)-np.array(expected);probes=np.array([[x*z,y*z,z] for z in [5.,20.,60.] for x in [-.45,-.15,.2,.5] for y in [-.25,0.,.25]]);m=np.array(f['world_from_cv']);points=probes@m[:3,:3].T+m[:3,3];pred=probes@k.T;expected_uv=pred[:,:2]/pred[:,2:3];actual=[]
  for pt in points:
   uv=world_to_camera_view(scene,obj,Vector(pt));actual.append([uv.x*c['width'],(1-uv.y)*c['height']])
  error=np.linalg.norm(np.array(actual)-expected_uv,axis=1);cameras[name]={'first_frame':frame,'source_time_s':f['time_s'],'translation_error_m':float(np.linalg.norm(delta[:3,3])),'rotation_max_abs_error':float(np.max(abs(delta[:3,:3]))),'projection_rms_px':float(np.sqrt(np.mean(error**2))),'projection_max_px':float(max(error)),'restored_shift_xy':[obj.data.shift_x,obj.data.shift_y]}
 expected={n['name'] for n in doc['nodes'] if 'asset_source' in n.get('extras',{})};colors=[]
 for name in sorted(expected):
  obj=bpy.data.objects[name];attrs=[x.name for x in obj.data.color_attributes];nodes=[n.name for mat in obj.data.materials if mat and mat.use_nodes for n in mat.node_tree.nodes if n.type in ['VERTEX_COLOR','ATTRIBUTE']];assert attrs and nodes,name;colors.append({'object':name,'color_attributes':attrs,'vertex_color_nodes':nodes})
 textures=[{'name':im.name,'size':list(im.size),'packed':bool(im.packed_file or len(im.packed_files))} for im in bpy.data.images if im.name!='Render Result'];assert len(textures)>=len(doc.get('images',[]));assert all(min(x['size'])>0 for x in textures);texture_nodes=[{'material':m.name,'image':n.image.name,'linked':any(link.from_node==n for link in m.node_tree.links)} for m in bpy.data.materials if m.use_nodes for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
 scene.render.engine='CYCLES';scene.cycles.samples=16;scene.cycles.use_denoising=True;scene.cycles.max_bounces=5;scene.cycles.diffuse_bounces=3;scene.cycles.glossy_bounces=3;scene.render.film_transparent=False;pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.get_devices()
 for device in pref.devices:device.use=device.type=='OPTIX'
 scene.cycles.device='GPU';world=bpy.data.worlds.new('Imported GLB review overcast sky');world.use_nodes=True;scene.world=world;nodes=world.node_tree.nodes;links=world.node_tree.links;bg=next(n for n in nodes if n.type=='BACKGROUND');bg.inputs['Strength'].default_value=appearance['world_strength'];coord=nodes.new('ShaderNodeTexCoord');noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=appearance['sky_noise_scale'];noise.inputs['Detail'].default_value=appearance['sky_noise_detail'];noise.inputs['Roughness'].default_value=appearance['sky_noise_roughness'];links.new(coord.outputs['Normal'],noise.inputs['Vector']);ramp=nodes.new('ShaderNodeValToRGB')
 for element,(pos,color) in zip(ramp.color_ramp.elements,appearance['sky_ramp']):element.position=pos;element.color=color
 links.new(noise.outputs['Fac'],ramp.inputs[0]);links.new(ramp.outputs['Color'],bg.inputs['Color']);data=bpy.data.lights.new('Imported GLB review daylight','SUN');data.energy=appearance['sun_energy'];data.angle=appearance['sun_angle'];light=bpy.data.objects.new(data.name,data);scene.collection.objects.link(light);light.rotation_euler=appearance['sun_rotation'];scene.view_settings.view_transform='AgX';scene.view_settings.exposure=appearance['exposure'];scene.view_settings.gamma=appearance['gamma'];scene.camera=bpy.data.objects['CAM_FRONT'];frame=cameras['CAM_FRONT']['first_frame'];scene.frame_set(math.floor(frame),subframe=frame%1);scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.filepath=str(out/'CAM_FRONT_first.png');bpy.ops.render.render(write_still=True);maximum=max(v['projection_max_px'] for v in cameras.values());report={'producer':__file__,'glb':a.glb,'activated_imported_actions':activated,'cameras':cameras,'images':textures,'expected_gltf_images':len(doc.get('images',[])),'image_texture_nodes':texture_nodes,'vehicle_vertex_colors':colors,'render':str((out/'CAM_FRONT_first.png').relative_to(P)),'passed_camera_orientation':maximum<.1,'scope':'Independent Blender GLB import; activates imported NLA actions and restores off-axis calibration from extras. Imported material/color/texture nodes are unchanged. Reviewed illumination recreated only for visual inspection; browser-engine appearance may differ.'}
 with (out/'review.json').open('x') as f:json.dump(report,f,indent=2)
 log('export','independent_glb_review_complete',producer=__file__,output=str(out/'review.json'),cameras=len(cameras),max_projection_error_px=maximum,images=len(textures),colored_vehicles=len(colors));print(json.dumps({'camera_max_px':maximum,'images':len(textures),'colored_vehicles':len(colors),'output':str(out)}));assert maximum<.1
if __name__=='__main__':
 try:main()
 except Exception as e:log('export','glb_review_error',producer=__file__,error=str(e),traceback=traceback.format_exc());raise

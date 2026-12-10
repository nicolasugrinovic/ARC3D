"""Resumable depth-occluded masks with immutable per-object completion records.

A variant of validate_silhouettes_v003 for parallel GPU workers (claim=True): each worker walks the full item
list and renders only items it claims by atomically creating <stem>.claim; numbering stays global. Workers do not
write the manifest: the unchanged v003 render_masks then runs once over all items, finds every record and writes it.
"""
import json,pathlib,math,time,hashlib,os
def render_masks(project,items,version,blend_path,claim=False):
 import bpy
 from hdd_runtime_environment import configure,log
 configure();p=pathlib.Path(project);spec=json.loads((p/'derived/cameras/camera_specs_v001.json').read_text());folder=p/'outputs/validation'/version;folder.mkdir(parents=True,exist_ok=True);source=pathlib.Path(blend_path);identity={'blend':str(source.resolve()),'blend_size':source.stat().st_size,'blend_mtime_ns':source.stat().st_mtime_ns,'jobs_sha256':hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()};identity_path=folder/'input_identity.json'
 try:  # tolerate parallel workers creating the identity file at the same time
  with identity_path.open('x') as f:json.dump(identity,f,indent=2)
 except FileExistsError:  # another worker may still be writing it; wait until it parses (up to 10 s)
  other=None
  for _ in range(100):
   try:other=json.loads(identity_path.read_text());break
   except ValueError:time.sleep(.1)
  assert other==identity,'Cannot resume masks with changed inputs'
 original=bpy.context.scene;backup={o.name:tuple(o.color) for o in original.objects};mask=original.copy();mask.name='TemporaryResumableSilhouetteValidation';mask.world=bpy.data.worlds.new('TemporaryMaskWorld');mask.world.use_nodes=True;nodes=mask.world.node_tree.nodes;nodes.clear();bg=nodes.new('ShaderNodeBackground');bg.inputs['Color'].default_value=(0,0,0,1);bg.inputs['Strength'].default_value=0;out=nodes.new('ShaderNodeOutputWorld');mask.world.node_tree.links.new(bg.outputs['Background'],out.inputs['Surface']);mat=bpy.data.materials.new('TemporaryObjectMaskMaterial');mat.use_nodes=True;nodes=mat.node_tree.nodes;nodes.clear();info=nodes.new('ShaderNodeObjectInfo');emission=nodes.new('ShaderNodeEmission');out=nodes.new('ShaderNodeOutputMaterial');mat.node_tree.links.new(info.outputs['Color'],emission.inputs['Color']);mat.node_tree.links.new(emission.outputs['Emission'],out.inputs['Surface'])
 for layer in mask.view_layers:layer.material_override=mat
 mask.render.engine='CYCLES';mask.cycles.device='GPU';mask.cycles.samples=1;mask.cycles.use_denoising=False;mask.cycles.use_adaptive_sampling=False;mask.cycles.max_bounces=0;mask.render.film_transparent=False;mask.render.resolution_percentage=100;mask.render.image_settings.file_format='PNG';mask.render.image_settings.color_mode='RGB';mask.render.image_settings.color_depth='8';mask.render.image_settings.compression=30;mask.view_settings.view_transform='Standard';mask.view_settings.look='None';mask.view_settings.exposure=0;mask.view_settings.gamma=1;records=[];window=bpy.context.window;previous=window.scene
 try:
  window.scene=mask
  for number,item in enumerate(items):
   stem=f"{number:04d}_{item['object_name']}";record_path=folder/(stem+'_record.json')
   if claim:  # render only items this worker claims first
    if record_path.exists():continue
    try:os.close(os.open(str(folder/(stem+'.claim')),os.O_CREAT|os.O_EXCL|os.O_WRONLY))
    except FileExistsError:continue
   if record_path.exists():
    record=json.loads(record_path.read_text());assert record['object_name']==item['object_name']
    if record['status']=='rendered':assert (p/record['rendered_mask']).is_file()
    records.append(record);continue
   root=bpy.data.objects.get(item['object_name']);camera=item.get('camera');observation=None;record=None
   if not item.get('source_mask_path') and not item.get('observed_polygon'):record=dict(item,status='missing_observed_outline')
   elif root is None:record=dict(item,status='missing_scene_object')
   if record is None:
    for channel,c in spec['cameras'].items():
     if camera and channel!=camera:continue
     matches=[f for f in c['frames'] if (item.get('source_sample_data_token') and f['sample_data_token']==item['source_sample_data_token']) or (item.get('source_timestamp') and f['timestamp_us']==item['source_timestamp']) or ('index' in item and f['index']==item['index'])]
     if matches:camera=channel;observation=matches[0];break
    if observation is None:record=dict(item,status='missing_camera_observation')
   if record is None:
    c=spec['cameras'][camera];mask.camera=bpy.data.objects[camera];mask.render.resolution_x=c['width'];mask.render.resolution_y=c['height'];names={root.name,*[o.name for o in root.children_recursive]}
    for obj in mask.objects:obj.color=(1.,1.,1.,1.) if obj.name in names else (0.,0.,0.,1.)
    frame=observation['blender_frame'];mask.frame_set(math.floor(frame),subframe=frame-math.floor(frame));bpy.context.view_layer.update();output=folder/(stem+'.png');attempt=0
    while output.exists():attempt+=1;output=folder/(stem+f'_retry_{attempt:03d}.png')
    mask.render.filepath=str(output);begin=time.time();bpy.ops.render.render(write_still=True);record=dict(item,status='rendered',rendered_mask=str(output.relative_to(p)),source_image=observation['filename'],camera=camera,index=observation['index'],source_timestamp_us=observation['timestamp_us'],method='Cycles emission object colors; visible depth-occluded mask; one sample without denoising; native materials preserved');log('validation','resumable_object_mask_rendered',producer=__file__,object_name=root.name,camera=camera,output=str(output),seconds=time.time()-begin,completed_index=number,total=len(items))
   with record_path.open('x') as f:json.dump(record,f,indent=2)
   records.append(record)
 finally:
  for name,color in backup.items():
   if name in bpy.data.objects:bpy.data.objects[name].color=color
  window.scene=previous;world=mask.world;bpy.data.scenes.remove(mask);bpy.data.worlds.remove(world);bpy.data.materials.remove(mat)
 if claim:  # workers stop here; the unchanged v003 pass writes the manifest
  log('validation','mask_worker_complete',producer=__file__,rendered=sum(r.get('status')=='rendered' for r in records),total=len(items));return None
 manifest=folder/'mask_manifest.json'
 if not manifest.exists():
  with manifest.open('x') as f:json.dump({'producer':__file__,'identity':identity,'records':records},f,indent=2)
 log('validation','resumable_masks_complete',producer=__file__,output=str(manifest),rendered=sum(r['status']=='rendered' for r in records),total=len(records));return str(manifest)

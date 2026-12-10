"""Apply vehicles with source-corrected station identities and supported animation."""
import json,pathlib
from agents_apply_v003 import apply as apply_vehicles
from agents_apply_v002 import curves
def apply(project,spec_path='derived/agents/vehicle_specs_v022.json'):
 import bpy
 from hdd_runtime_environment import log
 p=pathlib.Path(project);made=apply_vehicles(project,spec_path);spec=json.loads((p/spec_path).read_text());cams=json.loads((p/'derived/cameras/camera_specs_v001.json').read_text())
 for item in spec['vehicles']:
  obj=bpy.data.objects[item['object_name']]
  if item.get('support_offset_m') or item.get('static_orientation_euler'):
   assert item['static'];obj.location.z+=item.get('support_offset_m',0)
   if item.get('static_orientation_euler'):obj.rotation_euler=item['static_orientation_euler']
   obj['support_offset_m']=item.get('support_offset_m',0);obj['support_evidence']=item['support_evidence'] if isinstance(item['support_evidence'],str) else json.dumps(item['support_evidence'])
  if item.get('dynamic_support_poses'):
   assert not item['static'];obj.animation_data_clear()
   for pose in item['dynamic_support_poses']:
    frame=1+(pose['timestamp_us']-cams['t0_us'])*cams['fps']/1e6;obj.location=pose['location'];obj.rotation_euler=pose['rotation_euler'];obj.keyframe_insert('location',frame=frame);obj.keyframe_insert('rotation_euler',frame=frame)
   for fc in curves(obj.animation_data.action):
    for kp in fc.keyframe_points:kp.interpolation='LINEAR'
   obj['dynamic_support_evidence']=item['dynamic_support_evidence'] if isinstance(item['dynamic_support_evidence'],str) else json.dumps(item['dynamic_support_evidence'])
  for key in ['pre_observation_motion_policy','post_observation_motion_policy','orientation_correction_v012','source_identity_review_v022']:
   if key in item:obj[key]=json.dumps(item[key])
 log('agents','source_corrected_station_vehicles_applied',producer=__file__,spec=spec_path,objects=len(made));return made

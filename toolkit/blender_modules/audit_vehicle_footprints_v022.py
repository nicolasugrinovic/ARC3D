"""Final conservative footprint audit after station source-identity corrections."""
import json,math,numpy as np,cv2
import os
from hdd_runtime_environment import configure,log,PROJECT  # run folder, spec and output from the launcher
def main():
 configure();p=PROJECT;spec_path=os.environ.get('ASTRA_VEHICLE_SPEC','derived/agents/vehicle_specs_v022.json');spec=json.loads((p/spec_path).read_text());cams=json.loads((p/'derived/cameras/camera_specs_v001.json').read_text());times=sorted({f['timestamp_us'] for c in cams['cameras'].values() for f in c['frames']});pairs={}
 continued=os.environ.get('ASTRA_CONTINUED_MOTION')=='1'  # feature continued_motion: toolkit.motion past the last pose
 if continued:
  from toolkit import motion
  from toolkit.ground import Ground
  ground=Ground.load(p);street=motion.street_support(p,os.environ.get('ASTRA_STREET_SPEC'))
 def pose(v,t):
  poses=v['poses']
  if v['static']:q=poses[len(poses)//2];return np.array(q['location'][:2]),q['yaw']
  if continued and t>poses[-1]['timestamp_us']:xyz,yaw,where=motion.pose_at(v,t,ground,street,cams=cams);return (None,None) if where=='removed' else (xyz[:2],yaw)  # as the build continues it
  tt=np.array([q['timestamp_us'] for q in poses],float);xy=np.array([q['location'][:2] for q in poses]);yaw=np.unwrap([q['yaw'] for q in poses]);return np.array([np.interp(t,tt,xy[:,i]) for i in range(2)]),float(np.interp(t,tt,yaw))
 for ts in times:
  boxes=[]
  for v in spec['vehicles']:
   pos,yaw=pose(v,ts)
   if pos is None:boxes.append(None);continue  # removed after its continued motion
   length,width,height=v['dimensions_lwh_m'];r=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]]);poly=(np.array([[-length/2,-width/2],[length/2,-width/2],[length/2,width/2],[-length/2,width/2]])@r.T+pos).astype(np.float32);boxes.append((pos,poly,length*width))
  for i in range(len(boxes)):
   for j in range(i+1,len(boxes)):
    if boxes[i] is None or boxes[j] is None:continue
    if np.linalg.norm(boxes[i][0]-boxes[j][0])>12:continue
    area,_=cv2.intersectConvexConvex(boxes[i][1],boxes[j][1]);fraction=float(area/min(boxes[i][2],boxes[j][2]))
    if area>.08 and fraction>.08:
     a,b=spec['vehicles'][i],spec['vehicles'][j];key=a['object_name']+'|'+b['object_name'];row=pairs.setdefault(key,{'a':a['object_name'],'b':b['object_name'],'timestamps':0,'maximum_overlap_m2':0,'maximum_fraction':0,'first_timestamp_us':ts,'last_timestamp_us':ts});row['timestamps']+=1;row['last_timestamp_us']=ts;row['maximum_overlap_m2']=max(row['maximum_overlap_m2'],float(area));row['maximum_fraction']=max(row['maximum_fraction'],fraction)
 report={'producer':__file__,'spec':spec_path,'objects':len(spec['vehicles']),'timestamps':len(times),'agent_timestamp_pairs':len(spec['vehicles'])*len(times),'significant_pairs':len(pairs),'pairs':list(pairs.values()),'method':'Conservative metric oriented planar rectangles; significant area>0.08m² and>8% smaller footprint. Actual static midpoint positions and dynamic piecewise-linear paths. This does not establish full3D collision or suspension realism.'};out=p/'outputs/validation'/os.environ.get('ASTRA_FOOTPRINT_OUT','footprint_overlap_audit_v022.json')
 with out.open('x') as f:json.dump(report,f,indent=2)
 log('validation','vehicle_footprints_final_station',producer=__file__,output=out,pairs=len(pairs));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

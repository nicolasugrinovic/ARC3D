"""Calibrated Blender cameras. All measured inputs reside in derived/cameras."""
import json, math, pathlib

def rig(p):
    """Every camera the scene replays from: derived/cameras/camera_rig_v001.json when some cameras have no photos
    (toolkit.ingest), else the camera specs."""
    r=pathlib.Path(p)/'derived/cameras/camera_rig_v001.json'
    return json.loads((r if r.is_file() else pathlib.Path(p)/'derived/cameras/camera_specs_v001.json').read_text())

def apply(project):
    import bpy
    from mathutils import Matrix
    from hdd_runtime_environment import log
    p=pathlib.Path(project); specs=rig(p); scene=bpy.context.scene
    coll=bpy.data.collections.new('Calibrated_Cameras'); scene.collection.children.link(coll)
    cv_to_blender=Matrix.Diagonal((1.,-1.,-1.,1.))
    scene.render.fps=specs['fps']; scene.render.fps_base=1.; scene.frame_start=1; scene.frame_end=specs['frame_end']
    scene['source_t0_us']=str(specs['t0_us']); scene['source_duration_s']=specs['duration_s']; scene['world_origin']=specs['world_origin']
    for name,c in specs['cameras'].items():
        data=bpy.data.cameras.new(name); obj=bpy.data.objects.new(name,data); coll.objects.link(obj)
        data.type='PERSP'; data.sensor_fit='HORIZONTAL'; data.sensor_width=36.; data.clip_start=.05; data.clip_end=1000.
        obj.rotation_mode='QUATERNION'; prev=None
        for f in c['frames']:
            k=f['K']; fx,fy=k[0][0],k[1][1]; w,h=c['width'],c['height']
            assert abs(fx-fy)<1e-6, 'Per-camera pixel aspect required for unequal focal axes'
            data.lens=fx*data.sensor_width/w; data.shift_x=(w/2-k[0][2])/w; data.shift_y=(k[1][2]-h/2)/w
            mat=Matrix(f['world_from_cv'])@cv_to_blender; obj.location=mat.translation; q=mat.to_quaternion()
            if prev is not None and q.dot(prev)<0:q.negate()
            prev=q.copy(); obj.rotation_quaternion=q
            obj.keyframe_insert('location',frame=f['blender_frame']); obj.keyframe_insert('rotation_quaternion',frame=f['blender_frame'])
        # Custom properties pass through GLB extras; the target viewer reads these.
        for owner in (obj,data):
            owner['source_intrinsics']=json.dumps(c['frames'][0]['K']); owner['source_width']=c['width']; owner['source_height']=c['height']; owner['evidence']='calibrated_sensor + ego_pose'
        if obj.animation_data and obj.animation_data.action:
            action=obj.animation_data.action; action.name=name+'_SourcePoseTrack'
            try:
                curves=action.fcurves
            except AttributeError:
                curves=[fc for layer in action.layers for strip in layer.strips for slot in action.slots for fc in strip.channelbag(slot).fcurves]
            for fc in curves:
                for key in fc.keyframe_points:key.interpolation='LINEAR'
    scene.camera=bpy.data.objects['CAM_FRONT']; scene.render.resolution_x=specs['cameras']['CAM_FRONT']['width']; scene.render.resolution_y=specs['cameras']['CAM_FRONT']['height']; scene.render.resolution_percentage=100; scene.render.pixel_aspect_x=1.; scene.render.pixel_aspect_y=1.
    scene.frame_set(1)
    log('calibration','blender_cameras_applied',producer=__file__,cameras=list(specs['cameras']),frames_per_camera={k:len(v['frames']) for k,v in specs['cameras'].items()},fps=specs['fps'],source_duration_s=specs['duration_s'])
    return specs

def validate(project, output_name='camera_reprojection_v001.json'):
    """Compare saved Blender camera transforms+projection against independent K[R|t]."""
    import bpy
    import numpy as np
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    from hdd_runtime_environment import log
    p=pathlib.Path(project); s=rig(p); scene=bpy.context.scene; report={'producer':__file__,'blend_file':bpy.data.filepath,'method':'Open Blender camera projection vs calibrated K[R|t], 36 independent camera-local probes per timestamp','cameras':{}}
    probes=np.array([[x*z,y*z,z] for z in [5.,20.,60.] for x in [-.45,-.15,.2,.5] for y in [-.25,0.,.25]])
    all_errors=[]
    for name,c in s['cameras'].items():
        errors=[]; pose_errors=[]
        for f in c['frames']:
            frame=f['blender_frame']; scene.frame_set(math.floor(frame),subframe=frame-math.floor(frame)); bpy.context.view_layer.update(); obj=bpy.data.objects[name]
            mat=np.array(f['world_from_cv']); pts=probes@mat[:3,:3].T+mat[:3,3]; k=np.array(f['K']); expected=probes@k.T; expected=expected[:,:2]/expected[:,2:3]
            actual=[]
            for pt in pts:
                v=world_to_camera_view(scene,obj,Vector(pt)); actual.append([v.x*c['width'],(1-v.y)*c['height']])
            e=np.linalg.norm(np.array(actual)-expected,axis=1); errors.extend(e.tolist())
            pose_errors.append(float(np.linalg.norm(np.array(obj.matrix_world.translation)-mat[:3,3])))
        report['cameras'][name]={'points':len(errors),'rms_px':float(np.sqrt(np.mean(np.square(errors)))),'max_px':max(errors),'max_camera_translation_error_m':max(pose_errors),'source_width':c['width'],'source_height':c['height']}; all_errors.extend(errors)
    report['overall']={'rms_px':float(np.sqrt(np.mean(np.square(all_errors)))),'max_px':max(all_errors),'passed_subpixel':max(all_errors)<.1}; report['scope']='Numeric calibration consistency only; does not measure reconstructed geometry/source image fidelity.'
    out=p/'outputs/validation'/output_name; out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as file:json.dump(report,file,indent=2)
    log('validation','saved_blend_camera_reprojection',producer=__file__,output=str(out),**report['overall']); scene.frame_set(1)
    return report

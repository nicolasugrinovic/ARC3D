"""Render native camera observations through live Blender, called by MCP."""
import json, math, pathlib, time

def rig(p):
    """Every camera the scene replays from: derived/cameras/camera_rig_v001.json when some cameras have no photos
    (toolkit.ingest), else the camera specs."""
    r=pathlib.Path(p)/'derived/cameras/camera_rig_v001.json'
    return json.loads((r if r.is_file() else pathlib.Path(p)/'derived/cameras/camera_specs_v001.json').read_text())

def render(project, version='render_v001', preview=False, indices=None, cameras=None):
    import bpy
    from hdd_runtime_environment import configure, log
    configure(); p=pathlib.Path(project); spec=rig(p); scene=bpy.context.scene
    n=min(len(c['frames']) for c in spec['cameras'].values()); chosen=indices if indices is not None else ([0,n//2-1,n-1] if preview else list(range(n)))
    selected=cameras or (json.loads((p/'derived/cameras/camera_specs_v001.json').read_text())['camera_order'] if preview else spec['camera_order']);  # previews: the cameras with photos; full renders: the rig
    folder=p/'outputs'/('comparisons' if preview else 'frames')/version; folder.mkdir(parents=True,exist_ok=True)
    scene.render.image_settings.file_format='PNG'; scene.render.image_settings.color_mode='RGB'; scene.render.image_settings.color_depth='8'; scene.render.image_settings.compression=20
    scene.render.resolution_percentage=25 if preview else 100
    outputs=[]; started=time.time()
    log('render','render_batch_start',producer=__file__,version=version,preview=preview,indices=chosen,cameras=selected)
    for name in selected:
        camera=spec['cameras'][name]; scene.camera=bpy.data.objects[name]; scene.render.resolution_x=camera['width']; scene.render.resolution_y=camera['height']; (folder/name).mkdir(exist_ok=True)
        for i in chosen:
            record=camera['frames'][i]; out=folder/name/f'frame_{i:04d}.png'
            if out.exists():
                log('render','render_existing_skipped',output=str(out)); continue
            f=record['blender_frame']; scene.frame_set(math.floor(f),subframe=f-math.floor(f)); bpy.context.view_layer.update(); scene.render.filepath=str(out)
            t=time.time(); bpy.ops.render.render(write_still=True); outputs.append(str(out.relative_to(p)))
            log('render','camera_frame_complete',producer=__file__,camera=name,index=i,source_timestamp_us=record['timestamp_us'],blender_frame=f,output=str(out),resolution=[round(camera['width']*scene.render.resolution_percentage/100),round(camera['height']*scene.render.resolution_percentage/100)],seconds=time.time()-t)
    scene.camera=bpy.data.objects['CAM_FRONT']; scene.render.resolution_percentage=100; scene.frame_set(1)
    log('render','render_batch_complete',producer=__file__,version=version,produced=len(outputs),seconds=time.time()-started)
    return {'produced':len(outputs),'seconds':time.time()-started,'folder':str(folder)}

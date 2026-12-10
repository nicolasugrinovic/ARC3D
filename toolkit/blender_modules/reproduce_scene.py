"""Rebuild the delivered metric scene from a factory-empty Blender.

The JSON recipe pins every apply module and spec. No earlier blend is opened.
Run through scripts/hdd_runtime_environment.py; see README.md for commands.
"""
import argparse, importlib, json, pathlib, sys, traceback
P=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'scripts'))
from hdd_runtime_environment import configure,log,SCENE_ID,SCENE_NAME

def build(project=P,recipe='derived/final_recipe_v001.json',version='v001',export_glb=False):
    import bpy
    p=pathlib.Path(project).resolve();configure();recipe_path=p/recipe
    spec=json.loads(recipe_path.read_text());dst=p/'outputs'/f'{SCENE_ID}_{version}.blend'
    assert not dst.exists(),dst
    assert (p/'data').is_symlink() and (p/'data').resolve().is_dir()
    log('integration','reproduce_start',producer=__file__,recipe=str(recipe_path),version=version,output=str(dst))
    try:
        # Remove this run's generator imports to avoid layered callbacks surviving
        # a second build in the same live Blender Python interpreter.
        modules={x['module'] for x in spec['modules']}
        for name in list(sys.modules):
            if name in modules or name.startswith(('buildings_apply_','agents_apply_','apply_static_','apply_surface_tiles_')):
                sys.modules.pop(name,None)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.preferences.filepaths.temporary_directory=str(p/'runtime/tmp')
        scene=bpy.context.scene;scene.name=spec['scene_name'];scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.0
        for entry in spec['modules']:
            mod=importlib.import_module(entry['module']);result=getattr(mod,entry.get('function','apply'))(p,**entry.get('kwargs',{}))
            log('integration','apply_module_complete',producer=__file__,module=entry['module'],kwargs=entry.get('kwargs',{}),result=result if isinstance(result,(int,float,str,bool,type(None))) else 'See module audit log')
        scene['reconstruction_recipe']=recipe;scene['reconstruction_entry_point']='scripts/reproduce_scene.py';scene['source_dataset']='nuScenes '+SCENE_NAME;scene['metric_coordinate_convention']=spec['coordinates']
        bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(dst))
        report={'producer':__file__,'recipe':recipe,'blend':str(dst.relative_to(p)),'objects':len(bpy.data.objects),'meshes':len(bpy.data.meshes),'cameras':sum(o.type=='CAMERA' for o in bpy.data.objects),'actions':len(bpy.data.actions),'unit_scale':scene.unit_settings.scale_length,'module_versions':spec['modules']}
        if export_glb:
            module=importlib.import_module(spec['export_module']);report['glb']=module.export(p,version)
        output=p/'outputs/validation'/f'build_{version}.json';output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as f:json.dump(report,f,indent=2)
        log('integration','reproduce_complete',producer=__file__,output=str(dst),report=str(output),objects=len(bpy.data.objects))
        print(json.dumps(report,indent=2));return str(dst)
    except Exception as e:
        log('integration','reproduce_error',producer=__file__,recipe=recipe,version=version,error=str(e),traceback=traceback.format_exc());raise

if __name__=='__main__':
    argv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    a=argparse.ArgumentParser();a.add_argument('--recipe',default='derived/final_recipe_v001.json');a.add_argument('--version',default='v001');a.add_argument('--export-glb',action='store_true');args=a.parse_args(argv)
    build(recipe=args.recipe,version=args.version,export_glb=args.export_glb)

"""Remove demonstrably invalid tangent-normal bindings made from color/height images."""
import argparse,json,pathlib
from export_scene_v002 import _read_glb,_write_glb
from hdd_runtime_environment import configure,log
def repair(project,source,target,source_report,target_report,allowed_materials=None):
 p=pathlib.Path(project);doc,binary=_read_glb(p/source);removed=[]
 for mat in doc.get('materials',[]):
  if allowed_materials is not None and mat.get('name') not in allowed_materials:continue
  normal=mat.get('normalTexture');base=mat.get('pbrMetallicRoughness',{}).get('baseColorTexture')
  if not normal or not base:continue
  ni=doc['textures'][normal['index']].get('source');bi=doc['textures'][base['index']].get('source')
  if ni==bi:
   removed.append({'material':mat.get('name'),'removed_normal_texture':normal,'image_index':ni,'image_name':doc['images'][ni].get('name'),'reason':'Same generated color image was fed through native Bump Height and incorrectly exported as tangent-space RGB normals'});del mat['normalTexture']
 assert removed,'No unsupported shared color/height normal bindings found';doc.setdefault('extras',{})['height_normal_export_correction']={'method':'Removed invalid normalTexture bindings sharing the same source image as baseColorTexture; native Bump height shading preserved in BLEND','materials':[r['material'] for r in removed]};_write_glb(p/target,doc,binary);report=json.loads((p/source_report).read_text());report.update(producer=__file__,output=str(p/target),source_before_normal_fix=source,source_structure_report=source_report,removed_invalid_normal_bindings=removed,bytes=(p/target).stat().st_size);report['scope']+=' Invalid shared albedo/height-as-normal bindings removed; geometry, vertex colors, images and animation binary unchanged.'
 with (p/target_report).open('x') as f:json.dump(report,f,indent=2)
 log('export','invalid_height_normal_bindings_removed',producer=__file__,output=str(p/target),report=str(p/target_report),source=source,materials=removed);return report
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--target',required=True);ap.add_argument('--source-report',required=True);ap.add_argument('--target-report',required=True);a=ap.parse_args();configure();p=pathlib.Path(__file__).resolve().parents[1];report=repair(p,a.source,a.target,a.source_report,a.target_report);print(json.dumps({'removed_materials':len(report['removed_invalid_normal_bindings']),'output':report['output']}))
if __name__=='__main__':main()

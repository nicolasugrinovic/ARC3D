"""Export calibrated GLB while excluding native bump-height images from normal slots."""
import pathlib
def export(project,version='v001'):
 import bpy
 import export_scene_v002
 from repair_glb_height_normals_v001 import repair
 from hdd_runtime_environment import log,SCENE_ID
 p=pathlib.Path(project);allowed=[]
 for material in bpy.data.materials:
  if not material.use_nodes:continue
  bs=next((node for node in material.node_tree.nodes if node.type=='BSDF_PRINCIPLED'),None)
  if bs and any(link.from_node.type=='BUMP' for link in bs.inputs['Normal'].links):allowed.append(material.name)
 intermediate=version+'_before_height_normal_fix';export_scene_v002.export(p,intermediate);report=repair(p,f'outputs/exports/{SCENE_ID}_{intermediate}.glb',f'outputs/exports/{SCENE_ID}_{version}.glb',f'outputs/validation/glb_structure_{intermediate}.json',f'outputs/validation/glb_structure_{version}.json',allowed_materials=allowed);log('export','final_material_safe_export',producer=__file__,output=report['output'],report=f'outputs/validation/glb_structure_{version}.json',removed_invalid_normal_materials=len(report['removed_invalid_normal_bindings']));return report

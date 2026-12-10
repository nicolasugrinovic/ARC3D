"""Semantic surface tiles plus the prior explicit metric Noise coordinates."""
import pathlib,json
DEFAULT_RULES=str(pathlib.Path(__file__).resolve().parents[1]/'defaults'/'surface_application_v002.json')
def apply(project,manifest='derived/materials/surface_tiles_v002.json',application_spec=DEFAULT_RULES):
 import bpy
 import apply_surface_tiles_v005
 from hdd_runtime_environment import log
 p=pathlib.Path(project);rules=json.loads((p/application_spec).read_text());result=apply_surface_tiles_v005.apply(p,manifest,application_spec);rule=rules['noise_coordinate_rule'];changes=[]
 if rule['enabled']:
  for mat in bpy.data.materials:
   if not mat.use_nodes:continue
   for node in list(mat.node_tree.nodes):
    if node.type!=rule['target_node_type'] or node.inputs[rule['target_socket']].is_linked:continue
    coord=mat.node_tree.nodes.new('ShaderNodeTexCoord');mat.node_tree.links.new(coord.outputs[rule['source_output']],node.inputs[rule['target_socket']]);changes.append({'material':mat.name,'noise_node':node.name,'coordinate_node':coord.name,'source_output':rule['source_output'],'target_socket':rule['target_socket']})
 result['noise_coordinate_connections']=changes;log('materials','semantic_tiles_metric_noise_applied',producer=__file__,application_spec=application_spec,connections=changes);return result

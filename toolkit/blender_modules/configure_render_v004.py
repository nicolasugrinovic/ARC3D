"""Configure daylight while preserving individually reviewed window appearances."""
import pathlib,json
def apply(project,preview=False,building_inventory='derived/buildings/building_inventory_v006.json',appearance=None):
 import bpy
 import configure_render_v003
 from hdd_runtime_environment import log
 p=pathlib.Path(project);saved={}
 for item in json.loads((p/building_inventory).read_text())['objects']:
  s=json.loads((p/item['path']).read_text())
  for suffix,key in [('_glazing','window_lower_color'),('_lit_glazing','window_upper_color')]:
   if key not in s and not (s.get('style')=='arch_entry' and suffix=='_glazing'):continue
   mat=bpy.data.materials.get(s['id']+suffix)
   if mat and mat.use_nodes:
    bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');saved[mat.name]={k:tuple(bs.inputs[k].default_value) if k=='Base Color' else bs.inputs[k].default_value for k in ['Base Color','Metallic','Roughness']}
 configure_render_v003.apply(project,preview,**({'appearance':appearance} if appearance else {}))
 for name,inputs in saved.items():
  bs=next(n for n in bpy.data.materials[name].node_tree.nodes if n.type=='BSDF_PRINCIPLED')
  for key,value in inputs.items():bs.inputs[key].default_value=value
 log('render','individual_window_appearance_preserved',producer=__file__,materials=list(saved))

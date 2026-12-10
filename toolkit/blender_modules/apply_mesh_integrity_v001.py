"""Repair invalid mesh topology before both native save and GLB export."""
def apply(project):
 import bpy
 from hdd_runtime_environment import log
 records=[];seen=set()
 for obj in bpy.data.objects:
  if obj.type!='MESH' or obj.data.as_pointer() in seen:continue
  mesh=obj.data;seen.add(mesh.as_pointer());before={'vertices':len(mesh.vertices),'edges':len(mesh.edges),'polygons':len(mesh.polygons)};colors=list(mesh.color_attributes.keys());changed=mesh.validate(verbose=False,clean_customdata=True);mesh.update(calc_edges=True)
  if not set(colors).issubset(set(mesh.color_attributes.keys())):raise RuntimeError('Mesh repair removed source color attribute: '+obj.name)
  if mesh.validate(verbose=False,clean_customdata=True):raise RuntimeError('Mesh repair was not stable: '+obj.name)
  if changed:records.append({'object':obj.name,'before':before,'after':{'vertices':len(mesh.vertices),'edges':len(mesh.edges),'polygons':len(mesh.polygons)},'color_attributes':colors})
 log('geometry','mesh_topology_repaired',producer=__file__,changed=len(records),removed_polygons=sum(x['before']['polygons']-x['after']['polygons'] for x in records),objects=records)
 return len(records)

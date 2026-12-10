"""Final support geometry plus source-facing real signal lenses and corrected assumed tree."""
import json,pathlib,math
def apply(project,spec_path='derived/static/static_specs_v008.json'):
 import bpy
 from mathutils import Vector
 import apply_static_v005
 from hdd_runtime_environment import log
 s=apply_static_v005.apply(project,spec_path);p=pathlib.Path(project);coll=bpy.data.collections['Street_Infrastructure'];axis=Vector((*s['world']['street_axis_xy'],0));side=Vector((*s['world']['street_lateral_xy'],0));up=Vector((0,0,1));materials=[]
 for name,color,emission in [('Signal front dark red',(.15,.008,.004,1),0.),('Signal front amber lens',(.95,.63,.10,1),1.2),('Signal front dark green',(.008,.065,.025,1),0.)]:
  mat=bpy.data.materials.new(name);mat.diffuse_color=color;mat.use_nodes=True;bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=color;bs.inputs['Roughness'].default_value=.32
  if emission:bs.inputs['Emission Color'].default_value=color;bs.inputs['Emission Strength'].default_value=emission
  materials.append(mat)
 for item in s['objects']:
  if item['kind']!='signal':continue
  base=Vector(item['location']);normal=side if base.dot(side)<3 else -side;verts=[];faces=[];indices=[];count=24
  for distance in [3.2,6.5]:
   head=base+normal*distance+up*(item['height']-.9)
   for material,(zoff,radius) in enumerate([(.34,.115),(0,.115),(-.34,.115)]):
    center=head-axis*.235+up*zoff;start=len(verts)
    for depth in [-.015,.015]:
     verts.extend(tuple(center+axis*depth+side*math.cos(i*math.tau/count)*radius+up*math.sin(i*math.tau/count)*radius) for i in range(count))
    polygons=[tuple(start+i for i in range(count-1,-1,-1)),tuple(start+count+i for i in range(count))]+[(start+i,start+(i+1)%count,start+(i+1)%count+count,start+i+count) for i in range(count)];faces.extend(polygons);indices.extend([material]*len(polygons))
  mesh=bpy.data.meshes.new(item['id']+'_source_facing_lenses');mesh.from_pydata(verts,[],faces)
  for mat in materials:mesh.materials.append(mat)
  for face,index in zip(mesh.polygons,indices):face.material_index=index
  mesh.update();obj=bpy.data.objects.new(mesh.name,mesh);coll.objects.link(obj);obj.parent=bpy.data.objects[item['id']];obj['evidence']='image-review: corrected physical lens facing; light state static assumption'
 rows=[]
 for item in s['objects']:
  obj=bpy.data.objects[item['id']];row={'id':item['id'],'source_base_z':item['location'][2]}
  if 'support_z_m' in obj:row.update(status='supported',surface=obj['support_surface'],support_z=obj['support_z_m'],delta_m=obj['support_adjustment_m'],actual_geometry_base_z_before=obj['support_z_m']-obj['support_adjustment_m'],method='extend base profile retaining finial' if item['kind'] in ['lamp','stone_light'] else 'translate complete static object to actual support')
  else:row['status']='unmeasured_support'
  rows.append(row)
 report={'producer':__file__,'spec':spec_path,'terrain':s['mainland_ground'],'rows':rows,'summary':{'supported':sum(r['status']=='supported' for r in rows),'unmeasured':sum(r['status']!='supported' for r in rows),'max_adjustment_m':max((abs(r.get('delta_m',0)) for r in rows),default=0.0)}};out=p/'outputs/validation'/('static_contact_adjustments_v003_'+__import__('os').environ.get('ASTRA_BUILD_VERSION','build')+'.json')
 if not out.exists():
  with out.open('x') as f:json.dump(report,f,indent=2)
 log('static','final_static_faces_and_support',producer=__file__,spec=spec_path,report=str(out),summary=report['summary']);return s

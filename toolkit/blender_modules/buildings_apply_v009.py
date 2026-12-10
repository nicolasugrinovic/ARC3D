"""Pinned corrected footprints with a clean geometric arch silhouette."""
from pathlib import Path
import json,math
import bpy
from mathutils import Vector
import buildings_apply_v008 as previous
base=previous.base
old_facade=base.facade
old_box=base.MeshBatch.box
current_spec={}
clip_stats=[]

def clip(poly,normal,offset,inside=True):
 if not poly:return []
 out=[];a=poly[-1];da=normal.dot(a)-offset;ia=da>=-1e-8 if inside else da<=1e-8
 for b in poly:
  db=normal.dot(b)-offset;ib=db>=-1e-8 if inside else db<=1e-8
  if ia!=ib and abs(da-db)>1e-12:out.append(a+(b-a)*(da/(da-db)))
  if ib:out.append(b)
  a=b;da=db;ia=ib
 return out

def clipped_facade(batch,origin,u,v,width,height,floors,bays,style,arched=False,entry=None):
 begin=len(batch.faces);old_facade(batch,origin,u,v,width,height,floors,bays,style,arched,entry)
 if not (current_spec.get('clip_front_facade_around_arch') and entry and tuple(origin)==(0,0) and tuple(u)==(1,0)):return
 cx=width*entry['x_fraction'];radius=entry['outer_radius']+.035;spring=entry['spring_z'];outline=[(cx-radius,-.05),(cx+radius,-.05)]+[(cx+radius*math.cos(math.pi*j/64),spring+radius*math.sin(math.pi*j/64)) for j in range(65)];planes=[]
 for a,b in zip(outline,outline[1:]+outline[:1]):
  normal=Vector((-(b[1]-a[1]),0,b[0]-a[0]));planes.append((normal,normal.x*a[0]+normal.z*a[1]))
 planes += [(Vector((0,1,0)),-1.2),(Vector((0,-1,0)),-.8)]
 old_faces=batch.faces[begin:];old_ids=batch.ids[begin:];batch.faces=batch.faces[:begin];batch.ids=batch.ids[:begin];removed=0;new_count=0
 for face,material in zip(old_faces,old_ids):
  local=[]
  for index in face:
   q=Vector(batch.verts[index])-batch.origin;local.append(Vector((q.dot(batch.u),q.dot(batch.v),q.z)))
  remaining=local;fragments=[]
  for normal,offset in planes:
   outside=clip(remaining,normal,offset,False)
   if len(outside)>=3:fragments.append(outside)
   remaining=clip(remaining,normal,offset,True)
   if len(remaining)<3:break
  if len(remaining)>=3:removed+=1
  for poly in fragments:
   if len(poly)<3:continue
   area=sum((poly[i]-poly[0]).cross(poly[i+1]-poly[0]).length for i in range(1,len(poly)-1))
   if area<1e-8:continue
   start=len(batch.verts);batch.verts.extend([tuple(batch.xyz(q)) for q in poly]);batch.faces.append(tuple(range(start,len(batch.verts))));batch.ids.append(material);new_count+=1
 clip_stats.append({'id':current_spec['id'],'facade_faces_before':len(old_faces),'facade_faces_after':new_count,'faces_intersecting_cut_volume':removed})
base.facade=clipped_facade

def roof_preserving_box(batch,x,y,z,dx,dy,dz,mat=0):
 if current_spec.get('preserved_roof_fixtures'):
  h=current_spec['height_m']
  if (abs(z-h)<1e-7 and (dx,dy,dz,mat)==(2.0,1.7,.85,6)) or (abs(z-h-.85)<1e-7 and (dx,dy,dz,mat)==(2.2,1.9,.12,3)):return
 return old_box(batch,x,y,z,dx,dy,dz,mat)
base.MeshBatch.box=roof_preserving_box

def refined_building(spec,collection):
 global current_spec
 current_spec=spec;ob=previous.refined_building(spec,collection)
 if spec.get('preserved_roof_fixtures'):
  batch=base.MeshBatch(spec['id']+'_preserved_roof_fixtures',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,list(ob.data.materials))
  for q in spec['preserved_roof_fixtures']:
   x,y,z=q['x_m'],q['y_m'],q['z_m'];old_box(batch,x-1,y,z,2.0,1.7,.85,6);old_box(batch,x-1.1,y-.1,z+.85,2.2,1.9,.12,3)
  batch.finish(spec['id'])
 return ob

def apply(project,inventory_path='derived/buildings/building_inventory_v010.json'):
 from hdd_runtime_environment import log
 p=Path(project);inventory=json.loads((p/inventory_path).read_text());collection=bpy.data.collections.new('Architecture_and_Landmarks');bpy.context.scene.collection.children.link(collection);created=[]
 for row in inventory['objects']:
  s=json.loads((p/row['path']).read_text());created.append(base.make_bottle(s,collection) if s['kind']=='lathed_landmark' else refined_building(s,collection))
  for ob in collection.objects:
   if ob.get('building_id')==s['id']:ob['evidence_spec']=row['path']
 result={'building_root_objects':len(created),'inventory':inventory_path,'arch_clipping':clip_stats};log('buildings','corrected_frontages_applied',producer=__file__,result=result);return result

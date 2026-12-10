"""Refined architectural roof forms and tower banding; all measurements in specs."""
from pathlib import Path
import json
import bpy
import buildings_apply_v001 as base

original_facade=base.facade
def refined_facade(batch,origin,u,v,width,height,floors,bays,style,arched=False,entry=None):
    original_facade(batch,origin,u,v,width,height,floors,bays,'glass_dark' if style=='tower_banded' else style,arched,entry)
    if style=='tower_banded':
        for floor in range(floors+1):
            z=height*floor/floors;batch.oriented_box((origin[0]-v[0]*.12,origin[1]-v[1]*.12,z),u,v,width,.24,.52,1)
        # Massive vertical end piers distinguish the white banded office towers.
        for x in [0,width-.65]:batch.oriented_box((origin[0]+u[0]*x-v[0]*.15,origin[1]+u[1]*x-v[1]*.15,0),u,v,.65,height+.85,.65,1)
base.facade=refined_facade
original_building=base.make_building
def refined_building(spec,collection):
    obj=original_building(spec,collection);w=spec['width_m'];d=spec['depth_m'];h=spec['height_m'];style=spec['style'];batch=base.MeshBatch(spec['id']+'_roof_details',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,list(obj.data.materials))
    if style=='gabled':
        rise=spec['roof_pitch_height_m'];batch.poly([(-.4,-.4,h),(w/2,-.4,h+rise),(w/2,d+.4,h+rise),(-.4,d+.4,h)],4);batch.poly([(w/2,-.4,h+rise),(w+.4,-.4,h),(w+.4,d+.4,h),(w/2,d+.4,h+rise)],4)
        batch.poly([(0,0,h),(w,0,h),(w/2,0,h+rise)],0);batch.poly([(w,d,h),(0,d,h),(w/2,d,h+rise)],0)
        batch.box(w*.48,d*.55,h+rise-.2,.65,.8,1.5,0)
    if style=='glass_silver_tower':
        rise=spec['crown_height_m'];batch.box(w*.13,d*.13,h,w*.74,d*.74,rise*.65,2);batch.box(w*.27,d*.27,h+rise*.65,w*.46,d*.46,rise*.35,3)
        for xx in range(1,max(2,int(w)-1),3):batch.box(xx,d*.13-.03,h,.06,.1,rise*.65,3)
    if batch.faces:batch.finish(spec['id'])
    return obj

def apply(project):
    project=Path(project);inventory_path=sorted((project/'derived/buildings').glob('building_inventory_v*.json'))[-1];inventory=json.loads(inventory_path.read_text());collection=bpy.data.collections.new('Architecture_and_Landmarks');bpy.context.scene.collection.children.link(collection);created=[]
    for entry in inventory['objects']:
        spec=json.loads((project/entry['path']).read_text());created.append(base.make_bottle(spec,collection) if spec['kind']=='lathed_landmark' else refined_building(spec,collection))
    return {'building_root_objects':len(created),'collection':collection.name,'mesh_vertices':sum(len(o.data.vertices) for o in collection.objects if o.type=='MESH'),'inventory':str(inventory_path.relative_to(project))}

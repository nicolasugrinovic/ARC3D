"""Frozen final architecture with historic ground floor and true portal recesses."""
from pathlib import Path
import json
import bpy
from mathutils import Vector
import buildings_apply_v004 as previous
base=previous.base
old_facade=base.facade
current_spec={}

def historic_facade(batch,origin,u,v,width,height,floors,bays,style,arched=False,entry=None):
    if current_spec.get('residential_groundfloor'):style='tower_grid'
    return old_facade(batch,origin,u,v,width,height,floors,bays,style,arched,entry)
base.facade=historic_facade

def clip(poly,axis,value,greater):
    if not poly:return []
    out=[];a=poly[-1];ia=(a[axis]>=value) if greater else (a[axis]<=value)
    for b in poly:
        ib=(b[axis]>=value) if greater else (b[axis]<=value)
        if ia!=ib:
            t=(value-a[axis])/(b[axis]-a[axis]);out.append(a+(b-a)*t)
        if ib:out.append(b)
        a=b;ia=ib
    return out

def subtract_box(poly,lo,hi):
    # Polygon difference by a convex box; keep outer fragments, discard cavity.
    remaining=poly;outer=[]
    for axis,value,greater in [(0,lo[0],True),(0,hi[0],False),(1,lo[1],True),(1,hi[1],False),(2,lo[2],True),(2,hi[2],False)]:
        outside=clip(remaining,axis,value,not greater)
        if len(outside)>=3:outer.append(outside)
        remaining=clip(remaining,axis,value,greater)
        if len(remaining)<3:break
    return outer

def portals(obj,spec,collection):
    u=Vector((*spec['front_tangent_xy'],0));v=Vector((*spec['inward_xy'],0));a=Vector((*spec['front_start_xy'],spec['base_z']));cuts=[]
    for p in spec['recessed_portals']:
        lo=p['start_m'];hi=p['end_m'];z=p['bottom_m'];top=z+p['height_m'];depth=p['depth_m']
        cuts.append(([-.65,lo,z-.025],[depth,hi,top]) if p['face']=='side' else ([lo,-.65,z-.025],[hi,depth,top]))
    mesh=obj.data;vertices=[];faces=[];mats=[]
    for face in mesh.polygons:
        local=[]
        for i in face.vertices:
            w=mesh.vertices[i].co-a;local.append(Vector((w.dot(u),w.dot(v),w.z)))
        fragments=[local]
        for lo,hi in cuts:
            fragments=[q for poly in fragments for q in subtract_box(poly,lo,hi)]
        for poly in fragments:
            if len(poly)<3:continue
            area=sum((poly[i]-poly[0]).cross(poly[i+1]-poly[0]).length for i in range(1,len(poly)-1))
            if area<1e-8:continue
            start=len(vertices);vertices.extend([tuple(a+u*q.x+v*q.y+Vector((0,0,q.z))) for q in poly]);faces.append(list(range(start,len(vertices))));mats.append(face.material_index)
    replacement=bpy.data.meshes.new(mesh.name+'_recessed');replacement.from_pydata(vertices,[],faces)
    for material in mesh.materials:replacement.materials.append(material)
    for face,idx in zip(replacement.polygons,mats):face.material_index=idx
    replacement.update();obj.data=replacement;bpy.data.meshes.remove(mesh)
    materials=list(replacement.materials);white=base.simple_material(spec['id']+'_portal_ivory',[.78,.79,.74],.82);materials.append(white);whiteid=len(materials)-1;batch=base.MeshBatch(spec['id']+'_entrance_portals',tuple(a),spec['front_tangent_xy'],spec['inward_xy'],collection,materials)
    for p in spec['recessed_portals']:
        lo=p['start_m'];hi=p['end_m'];z=p['bottom_m'];top=z+p['height_m'];depth=p['depth_m'];width=hi-lo;mat=whiteid if p['white_lining'] else 1
        def box(c,r,h,w,d,t,m):
            if p['face']=='side':batch.box(r,c,h,d,w,t,m)
            else:batch.box(c,r,h,w,d,t,m)
        box(lo-.12,-.12,z,.12,depth+.12,p['height_m'],mat);box(hi,-.12,z,.12,depth+.12,p['height_m'],mat);box(lo-.2,-.16,top,width+.4,depth+.16,p['lintel_m'],1);box(lo,-.15,z-.04,width,depth+.15,.07,1);box(lo,depth-.055,z,width,.07,p['height_m'],2)
        for x in [lo,lo+width*.5,hi-.055]:box(x,depth-.11,z,.055,.1,p['height_m'],3)
        box(lo,depth-.11,z+min(2.3,p['height_m']*.7),width,.1,.055,3)
        if p['face']=='side':position=batch.xyz((-.18,hi+.35,top-.40));normal=-batch.u
        else:position=batch.xyz((lo-.45,-.18,top-.40));normal=-batch.v
        base.text_object(collection,spec['id']+'_entrance_number_'+p['face'],p['number'],position,normal,.28,materials[3],spec['id'])
    batch.finish(spec['id'])

def refined_building(spec,collection):
    global current_spec
    current_spec=spec;obj=previous.refined_building(spec,collection)
    if spec.get('recessed_portals'):portals(obj,spec,collection)
    return obj

def apply(project,inventory_path='derived/buildings/building_inventory_v008.json'):
    project=Path(project);inventory=json.loads((project/inventory_path).read_text());collection=bpy.data.collections.new('Architecture_and_Landmarks');bpy.context.scene.collection.children.link(collection);created=[]
    for entry in inventory['objects']:
        spec=json.loads((project/entry['path']).read_text());created.append(base.make_bottle(spec,collection) if spec['kind']=='lathed_landmark' else refined_building(spec,collection))
        for obj in collection.objects:
            if obj.get('building_id')==spec['id']:obj['evidence_spec']=entry['path']
    bands=[m.name for m in bpy.data.materials if '_white_floor_bands' in m.name]
    return dict(building_root_objects=len(created),collection=collection.name,mesh_vertices=sum(len(o.data.vertices) for o in collection.objects if o.type=='MESH'),inventory=inventory_path,white_band_materials=bands,white_bands_with_image_textures=[m.name for m in bpy.data.materials if m.name in bands and m.use_nodes and any(n.type=='TEX_IMAGE' for n in m.node_tree.nodes)])

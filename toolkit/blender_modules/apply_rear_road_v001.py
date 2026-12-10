"""Apply frozen rear road bend to support meshes, paint and bridge rails only."""
from pathlib import Path
import json,math
def apply(project,spec_path='derived/static/rear_road_continuation_v002.json'):
    import bpy
    from mathutils import Vector
    from hdd_runtime_environment import log
    p=Path(project);spec=json.loads((p/spec_path).read_text());imp=spec['implementation'];fit=spec['fit'];world=json.loads((p/'derived/geometry/world_v001.json').read_text());axis=Vector((*world['street_axis_xy'],0));side=Vector((*world['street_lateral_xy'],0));plane=world['ground_plane_z_from_local_xy'];minimum=imp['rear_extent_s_min_m'];baseline=imp['current_bridge_centerline_t_m'];rows=[]
    from hdd_runtime_environment import ground_model
    G=ground_model(p,world)  # the measured surface (feature measured_ground), else the plane
    def ground(x,y):return G.z(x,y) if G.measured else plane[0]*x+plane[1]*y+plane[2]
    def shift(s):
        if s>=0:return 0.
        u=min(1.,-s/45.);return (3*u*u-2*u*u*u)*(fit['line_t_intercept_m']+fit['line_t_slope']*s-baseline)
    def clip(poly,bound,greater):
        if not poly:return []
        out=[];a=poly[-1];sa=a.dot(axis);ia=sa>=bound if greater else sa<=bound
        for b in poly:
            sb=b.dot(axis);ib=sb>=bound if greater else sb<=bound
            if ia!=ib:out.append(a+(b-a)*((bound-sa)/(sb-sa)))
            if ib:out.append(b)
            a=b;sa=sb;ia=ib
        return out
    for root_name in ['Metric_ground_and_road','Road_markings','Bridge_and_harbor']:
        root=bpy.data.objects.get(root_name)
        if root is None:continue
        for obj in [root]+list(root.children_recursive):
            if obj.type!='MESH':continue
            if any(mat and 'water' in mat.name.lower() for mat in obj.data.materials):continue
            old=obj.data;verts=[];faces=[];indices=[];matworld=obj.matrix_world;inv=matworld.inverted();changed=0
            for face in old.polygons:
                poly=[matworld@old.vertices[i].co for i in face.vertices];poly=clip(poly,minimum,True)
                if len(poly)<3:continue
                coords=[q.dot(axis) for q in poly];lo,hi=min(coords),max(coords)
                if lo<0 and hi-lo>3:
                    bounds=[lo]+[float(i) for i in range(math.ceil(lo/2)*2,math.floor(min(hi,0)/2)*2+1,2) if lo<i<hi]+[hi];fragments=[]
                    for a,b in zip(bounds,bounds[1:]):
                        cut=clip(clip(poly,a,True),b,False)
                        if len(cut)>=3:fragments.append(cut)
                else:fragments=[poly]
                for polygon in fragments:
                    start=len(verts)
                    for q in polygon:
                        ss=q.dot(axis);delta=shift(ss);old_z=ground(q.x,q.y);q=q+side*delta;q.z+=ground(q.x,q.y)-old_z;verts.append(tuple(inv@q));changed+=int(abs(delta)>.00001)
                    faces.append(tuple(range(start,len(verts))));indices.append(face.material_index)
            mesh=bpy.data.meshes.new(old.name+'_rear_curve');mesh.from_pydata(verts,[],faces)
            for material in old.materials:mesh.materials.append(material)
            for face,idx in zip(mesh.polygons,indices):face.material_index=idx
            mesh.update();obj.data=mesh;bpy.data.meshes.remove(old);obj['rear_road_spec']=spec_path;rows.append({'object':obj.name,'changed_vertices':changed,'vertices':len(verts)})
    # A bounded end cap closes the volumetric asphalt slab. It is not a claimed
    # dead-end feature; distant continuation is outside the reconstructed region.
    coll=bpy.data.collections['Street_Infrastructure'];sample=spec['samples'][0];t0,t1=sample['slab_t_min_m'],sample['slab_t_max_m'];a=axis*minimum+side*t0;b=axis*minimum+side*t1;a.z=ground(a.x,a.y);b.z=ground(b.x,b.y);me=bpy.data.meshes.new('Rear_road_extent_cap');me.from_pydata([tuple(a),tuple(b),tuple(b-Vector((0,0,.3))),tuple(a-Vector((0,0,.3)))],[],[(0,1,2,3)]);me.materials.append(bpy.data.materials['Road weathered aggregate']);ob=bpy.data.objects.new('Rear_road_extent_cap',me);coll.objects.link(ob)
    tr=spec['truss'];mat=bpy.data.materials.new('Rear bridge aged structural steel');mat.diffuse_color=(*tr['steel_color'],1);mat.use_nodes=True;bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(*tr['steel_color'],1);bs.inputs['Roughness'].default_value=.7;bs.inputs['Metallic'].default_value=.6;tv=[];tf=[]
    def beam(a,b,width):
        a=Vector(a);b=Vector(b);d=(b-a).normalized();u=d.cross(Vector((0,0,1)))
        if u.length<1e-6:u=axis.copy()
        u.normalize();v=d.cross(u).normalized();base=len(tv)
        for c in [a,b]:
            for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]:tv.append(tuple(c+u*x*width/2+v*y*width/2))
        for face in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:tf.append(tuple(base+i for i in face))
    def point(s,t,z):q=axis*s+side*t;q.z=z;return q
    lo,hi=sorted([tr['left_t_m'],tr['right_t_m']]);top=tr['top_z_m'];bottom=top-tr['top_band_height_m'];stations=[tr['station_s_m'],tr['station_s_m']-tr['assumed_longitudinal_depth_m']]
    for station in stations:
        for tt in [lo,hi]:q=point(station,tt,0);beam(point(station,tt,ground(q.x,q.y)),point(station,tt,top),tr['post_width_m'])
        for zz in [bottom,top]:beam(point(station,lo,zz),point(station,hi,zz),tr['cross_beam_width_m'])
        for j in range(tr['lattice_bays']):
            a=lo+(hi-lo)*j/tr['lattice_bays'];b=lo+(hi-lo)*(j+1)/tr['lattice_bays'];beam(point(station,a,bottom),point(station,b,top),tr['diagonal_width_m']);beam(point(station,a,top),point(station,b,bottom),tr['diagonal_width_m'])
    for tt in [lo,hi]:
        for zz in [bottom,top]:beam(point(stations[0],tt,zz),point(stations[1],tt,zz),tr['cross_beam_width_m'])
    me=bpy.data.meshes.new(tr['id']);me.from_pydata(tv,[],tf);me.materials.append(mat);me.update();ob=bpy.data.objects.new(tr['id'],me);coll.objects.link(ob);ob['spec_path']=spec_path;ob['evidence']='source-reviewed angular outline, assumed metric station and depth';ob['confidence']=tr['evidence']['confidence'];report={'producer':__file__,'spec_path':spec_path,'objects':rows,'truss':tr['id'],'source_observed_s_min_m':-60.55,'bounded_s_min_m':minimum,'unchanged_s_ge_m':0,'collision_audit':spec['final_collision_audit']};out=p/'outputs/validation/rear_road_apply_v001.json'
    if not out.exists():
        with out.open('x') as f:json.dump(report,f,indent=2)
    log('static','rear_road_and_truss_applied',producer=__file__,spec_path=spec_path,affected_objects=len(rows),truss=tr['id']);return report

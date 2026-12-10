"""General volumetric building, facade and lathed-landmark generators.

All fitted measurements and reviewed appearance choices come from derived specs.
No source image is used as a material texture.
"""
from pathlib import Path
import json,math
import bpy
from mathutils import Vector,Matrix

class MeshBatch:
    def __init__(self,name,origin,u,v,collection,materials):
        self.name=name;self.origin=Vector(origin);self.u=Vector((*u,0));self.v=Vector((*v,0));self.collection=collection;self.materials=materials;self.verts=[];self.faces=[];self.ids=[]
    def xyz(self,p):return self.origin+self.u*p[0]+self.v*p[1]+Vector((0,0,p[2]))
    def poly(self,points,mat=0):
        start=len(self.verts);self.verts.extend([tuple(self.xyz(p)) for p in points]);face=list(range(start,start+len(points)))
        if self.u.cross(self.v).z<0:face.reverse()
        self.faces.append(face);self.ids.append(mat)
    def box(self,x,y,z,dx,dy,dz,mat=0):
        if min(dx,dy,dz)<=0:return
        verts=[(x+sx*dx,y+sy*dy,z+sz*dz) for sx,sy,sz in [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]]
        for face in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:self.poly([verts[i] for i in face],mat)
    def oriented_box(self,origin,u,v,w,h,depth,mat):
        # local footprint coordinates; height follows local scene Z.
        x,y,z=origin;ux,uy=u;vx,vy=v
        verts=[(x+ux*a+vx*b,y+uy*a+vy*b,z+c) for a,b,c in [(0,0,0),(w,0,0),(w,depth,0),(0,depth,0),(0,0,h),(w,0,h),(w,depth,h),(0,depth,h)]]
        for face in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:self.poly([verts[i] for i in face],mat)
    def finish(self,building_id):
        mesh=bpy.data.meshes.new(self.name+'_mesh');mesh.from_pydata(self.verts,[],self.faces);mesh.materials.clear()
        for m in self.materials:mesh.materials.append(m)
        for face,idx in zip(mesh.polygons,self.ids):face.material_index=idx
        mesh.update();obj=bpy.data.objects.new(self.name,mesh);self.collection.objects.link(obj);obj['building_id']=building_id;obj['evidence_spec']=f'derived/buildings/{building_id}/spec_v001.json';return obj

def simple_material(name,color,rough=.6,metal=0):
    mat=bpy.data.materials.new(name);mat.diffuse_color=(*color,1);mat.use_nodes=True;bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;return mat

def brick_material(name,color):
    m=simple_material(name,color,.88);n=m.node_tree.nodes;links=m.node_tree.links;bs=n.get('Principled BSDF');coord=n.new('ShaderNodeTexCoord');brick=n.new('ShaderNodeTexBrick');brick.inputs['Color1'].default_value=(*[v*.87 for v in color],1);brick.inputs['Color2'].default_value=(*[min(1,v*1.12) for v in color],1);brick.inputs['Mortar'].default_value=(*[v*.75 for v in color],1);brick.inputs['Scale'].default_value=1;brick.inputs['Mortar Size'].default_value=.008;brick.inputs['Mortar Smooth'].default_value=.005;brick.inputs['Brick Width'].default_value=.23;brick.inputs['Row Height'].default_value=.072
    # Generated world-space texture projects on vertical faces using object coordinates.
    separate=n.new('ShaderNodeSeparateXYZ');combine=n.new('ShaderNodeCombineXYZ');links.new(coord.outputs['Object'],separate.inputs[0]);links.new(separate.outputs['X'],combine.inputs['X']);links.new(separate.outputs['Z'],combine.inputs['Y']);links.new(separate.outputs['Y'],combine.inputs['Z']);links.new(combine.outputs[0],brick.inputs['Vector']);links.new(brick.outputs['Color'],bs.inputs['Base Color']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=.018;links.new(brick.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],bs.inputs['Normal']);return m

def text_object(collection,name,text,location,normal,size,material,building_id):
    curve=bpy.data.curves.new(name+'_type','FONT');curve.body=text;curve.align_x='CENTER';curve.align_y='CENTER';curve.size=size;curve.extrude=.014;curve.bevel_depth=.002;curve.resolution_u=3;curve.space_line=1.05
    obj=bpy.data.objects.new(name,curve);collection.objects.link(obj);curve.materials.append(material);normal=Vector(normal).normalized();up=Vector((0,0,1));right=up.cross(normal).normalized();obj.matrix_world=Matrix(((right.x,up.x,normal.x,location[0]),(right.y,up.y,normal.y,location[1]),(right.z,up.z,normal.z,location[2]),(0,0,0,1)));obj['building_id']=building_id;return obj

def facade(batch,origin,u,v,width,height,floors,bays,style,arched=False,entry=None):
    ox,oy=origin;ux,uy=u;vx,vy=v;wall=getattr(batch,'wall',0)  # this side's wall material (side_colors)
    def pt(x,y,z):return (ox+ux*x+vx*y,oy+uy*x+vy*y,z)
    def box(x,y,z,dx,dy,dz,mat):batch.oriented_box(pt(x,y,z),u,v,dx,dz,dy,mat)
    glass=style.startswith('glass')
    first=min(height/floors*1.18,4.7);rest=(height-.6-first)/(floors-1) if floors>1 else first
    levels=[0]+[first+i*rest for i in range(floors)];levels[-1]=height-.6
    bw=width/bays
    for floor in range(floors):
        bottom=levels[floor];top=levels[floor+1];fh=top-bottom
        for bay in range(bays):
            x=bay*bw;cx=x+bw*.5
            if entry and floor<2 and abs(cx-entry['x_fraction']*width)<entry['outer_radius']+.5:
                # Main entrance has a real volumetric opening assembled separately.
                continue
            shop=floor==0 and style not in ['museum','arch_entry','tower_grid']
            ww=bw*(.88 if glass or shop else .40 if style=='museum' else .48 if style=='tower_grid' else .47)
            pad=(bw-ww)/2;wb=bottom+(.34 if glass or shop else .8);wh=fh-(.54 if glass else .6 if shop else 1.25);wh=max(.6,wh);wt=wb+wh
            box(x,0,bottom,pad,.32,fh,wall);box(x+pad+ww,0,bottom,pad,.32,fh,wall)
            box(x+pad,0,bottom,ww,.32,wb-bottom,wall);box(x+pad,0,wt,ww,.32,top-wt,wall)
            # Glass sits behind masonry skin, with individual frame/mullion volumes.
            box(x+pad,.19,wb,ww,.035,wh,2 if (bay+floor)%5 else 5)
            frame=.055 if glass else .065
            for xx in [x+pad,x+pad+ww-frame]:box(xx,.10,wb,frame,.10,wh,3)
            for zz in [wb,wt-frame]:box(x+pad,.10,zz,ww,.10,frame,3)
            box(cx-frame/2,.08,wb,frame,.12,wh,3)
            box(x+pad,.08,wb+wh*(.62 if shop else .49),ww,.12,frame,3)
            if glass or shop:
                if ww>2:box(x+pad+ww*.25,.08,wb,frame,.12,wh,3);box(x+pad+ww*.75,.08,wb,frame,.12,wh,3)
            if not glass:
                box(x+pad-.12,-.12,wb-.09,ww+.24,.39,.10,1)
                if arched and not shop:
                    radius=ww/2;rise=min(.3,ww*.2);segments=8
                    for j in range(segments):
                        a=math.pi*j/segments;b=math.pi*(j+1)/segments
                        inner=[pt(cx+radius*math.cos(t),-.025,wt-rise+rise*math.sin(t)) for t in [a,b]];outer=[pt(cx+(radius+.13)*math.cos(t),-.025,wt-rise+(rise+.16)*math.sin(t)) for t in [a,b]]
                        batch.poly([inner[0],inner[1],outer[1],outer[0]],1)
                else:box(x+pad-.10,-.035,wt,ww+.20,.35,.12,1)
        # Floor ledges, roof cornice and first-storey masonry plinth.
        if glass:box(0,-.035,top-.12,width,.18,.12,3)
        elif style in ['ornate','penthouse'] or floor==0:box(0,-.12,top-.12,width,.42,.14,1)
    box(0,0,height-.6,width,.35,.6,wall);box(0,-.16,height-.45,width,.55,.18,1);box(0,-.28,height-.15,width,.7,.15,1)
    if not glass:
        for i in range(bays+1):
            if style=='museum' or i%3==0:box(i*bw-.09,-.055,0,.18,.40,height-.6,wall)
    box(0,-.04,0,width,.39,.20,1)

def arch_entry(batch,spec):
    e=spec['entry_arch'];cx=spec['width_m']*e['x_fraction'];ro=e['outer_radius'];ri=e['inner_radius'];spring=e['spring_z'];depth=e['depth'];steps=36
    batch.box(cx-ro,-depth,0,ro-ri,depth+1,spring,1);batch.box(cx+ri,-depth,0,ro-ri,depth+1,spring,1)
    for j in range(steps):
        a=math.pi*j/steps;b=math.pi*(j+1)/steps
        def ring(r,t,y):return (cx+r*math.cos(t),y,spring+r*math.sin(t))
        for y in [-depth,.55]:batch.poly([ring(ri,a,y),ring(ri,b,y),ring(ro,b,y),ring(ro,a,y)],1)
        batch.poly([ring(ri,a,-depth),ring(ri,a,.55),ring(ri,b,.55),ring(ri,b,-depth)],1)
        if j%3==0:batch.poly([ring(ri,a,-depth-.008),ring(ro,a,-depth-.008),ring(ro,a+.003,-depth-.008),ring(ri,a+.003,-depth-.008)],3)
    # Recessed entrance vestibule and doors, with passage floor.
    batch.box(cx-ri,2.4,0,2*ri,.10,spring+ri,2);batch.box(cx-ri,-.7,0,2*ri,3.2,.08,1)
    for x in [cx-1.25,cx,cx+1.25]:batch.box(x-.045,2.2,0,.09,.20,3.0,3)
    batch.box(cx-1.8,2.15,3.0,3.6,.25,.12,3)

def museum_annex(batch,spec,collection,materials):
    annex=spec.get('annex')
    if not annex:return
    x,y,z=annex['origin'];w,d,h=annex['size'];batch.box(x,y,z,w,d,h,6)
    # Harbor-facing glass entrance and structural frame, built in local coordinates.
    for j in range(annex['bay_count']):
        yy=y+j*d/annex['bay_count'];bh=d/annex['bay_count'];batch.box(x-.06,yy+.16,z+.2,.08,bh-.32,h-.4,2);batch.box(x-.20,yy,z,.50,.28,h+.4,6);batch.box(x-.19,yy,z+h*.52,.48,bh,.25,7)
        for k in range(1,3):batch.box(x-.14,yy+k*bh/3,z,.16,.08,h,3)
    batch.box(x-.24,y-.20,z+h-.25,.65,d+.4,.75,6)
    normal=-batch.u;pos=batch.xyz((x-.59,y+d*.5,z+h+.05));text_object(collection,spec['id']+'_museum_letters',annex['sign'],pos,normal,annex['sign_size'],materials[1],spec['id'])
    # Rectangular roof exhibition tower; exposed braces give true geometric depth.
    tx,ty,tz=annex['tower_origin'];tw,td,th=annex['tower_size']
    for xx in [tx,tx+tw]:
        for yy in [ty,ty+td]:batch.box(xx,yy,tz,.20,.20,th,7)
    for level in range(4):
        zz=tz+th*level/3;batch.box(tx,ty,zz,tw+.20,.20,.20,7);batch.box(tx,ty+td,zz,tw+.2,.2,.2,7);batch.box(tx,ty,zz,.2,td+.2,.2,7);batch.box(tx+tw,ty,zz,.2,td+.2,.2,7)
    for level in range(3):
        za=tz+th*level/3;zb=tz+th*(level+1)/3
        for yy in [ty,ty+td]:
            batch.poly([(tx,yy,za),(tx+.16,yy,za),(tx+tw+.16,yy,zb),(tx+tw,yy,zb)],7)

def make_building(spec,collection):
    ident=spec['id'];color=spec['brick_color'];style=spec['style'];glass=style.startswith('glass')
    materials=[simple_material(ident+'_skin',color,.32,.3) if glass else brick_material(ident+'_brick',color),simple_material(ident+'_stone',[.49,.48,.43],.85),simple_material(ident+'_glazing',[.065,.095,.11],.23,.35),simple_material(ident+'_metal',[.055,.062,.059],.42,.6),simple_material(ident+'_roof',[.10,.115,.12],.94),simple_material(ident+'_lit_glazing',[.17,.19,.18],.32,.2),simple_material(ident+'_annex_gray',[.20,.23,.24],.75),simple_material(ident+'_ochre',[.52,.35,.13],.64)]
    batch=MeshBatch(ident+'_architecture',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,materials);w=spec['width_m'];d=spec['depth_m'];h=spec['height_m'];entry=spec.get('entry_arch')
    if entry:
        cx=w*entry['x_fraction'];r=entry['outer_radius'];top=entry['spring_z']+r;batch.box(.32,.32,0,cx-r-.32,d-.64,h,0);batch.box(cx+r,.32,0,w-cx-r-.32,d-.64,h,0);batch.box(cx-r,.32,top,2*r,d-.64,h-top,0);batch.box(cx-r,3.0,0,2*r,d-3.32,top,0)
    else:batch.box(.32,.32,0,w-.64,d-.64,h-.18,0)
    # A wall colour per side (side_colors: front, back, start = the end at front_start_xy, end = the far end), each its own
    # material, so a buff front can have a red-brick end. The brick tile, when
    # there is one, is tinted by side colour / brick_color (apply_surface_tiles_v005).
    walls={}
    for side_name,c in (spec.get('side_colors') or {}).items():
        m=simple_material(ident+'_skin_'+side_name,c,.32,.3) if glass else brick_material(ident+'_brick_'+side_name,c)
        m['tile_tint']=[c[i]/max(color[i],1e-3) for i in range(3)];walls[side_name]=len(materials);materials.append(m)
    # (the side's wall material rides on the batch: later modules wrap facade() with its original arguments)
    batch.wall=walls.get('front',0);facade(batch,(0,0),(1,0),(0,1),w,h,spec['floors'],spec['bay_count'],style,spec['arched_windows'],entry)
    batch.wall=walls.get('back',0);facade(batch,(w,d),(-1,0),(0,-1),w,h,spec['floors'],max(3,spec['bay_count']),style,spec['arched_windows'])
    batch.wall=walls.get('start',0);facade(batch,(0,d),(0,-1),(1,0),d,h,spec['floors'],max(3,round(d/4)),style,spec['arched_windows'])
    batch.wall=walls.get('end',0);facade(batch,(w,0),(0,1),(-1,0),d,h,spec['floors'],max(3,round(d/4)),style,spec['arched_windows']);batch.wall=0
    batch.box(.2,.2,h-.18,w-.4,d-.4,.18,4)
    # Roof structures are modest, plausible volumetric rear details, tagged assumed.
    for i in range(max(1,int(w/20))):
        xx=w*(i+1)/(max(1,int(w/20))+1);batch.box(xx-1,d*.6,h,2.0,1.7,.85,6);batch.box(xx-1.1,d*.6-.1,h+.85,2.2,1.9,.12,3)
    if style=='penthouse':
        ph=spec.get('penthouse',{});phh=ph.get('height_m',2.7);batch.box(1.3,1.7,h,w-2.6,d-3.4,phh,2);batch.box(1,1.4,h+phh,w-2,d-2.8,.22,1)
        for xx in range(2,max(3,int(w)-1),3):batch.box(xx,1.55,h,.08,.20,phh,3)
    if entry:arch_entry(batch,spec)
    museum_annex(batch,spec,collection,materials)
    obj=batch.finish(ident);obj['confidence']=spec['evidence']['position']['confidence'];obj['evidence_source']=spec['evidence']['position']['source']
    for i,s in enumerate(spec.get('signs',[])):
        loc=batch.xyz((w*s['x_fraction'],-.22,s['z']));normal=-batch.v;textmat=simple_material(ident+'_letters_'+str(i),s['color'],.6);text_object(collection,ident+'_sign_'+str(i),s['text'],loc,normal,s['size'],textmat,ident)
    if style=='glass_silver':
        sign=spec['side_sign'];loc=batch.xyz((-.20,d*sign['y_fraction'],sign['z']));text_object(collection,ident+'_harbor_sign',sign['text'],loc,-batch.u,sign['size'],materials[1],ident)
    return obj

def make_bottle(spec,collection):
    ident=spec['id'];body=simple_material(ident+'_ivory',spec['body_color'],.51);red=simple_material(ident+'_red',spec['sign_color'],.65);metal=simple_material(ident+'_window_frame',[.18,.19,.17],.5);glass=simple_material(ident+'_windows',[.035,.045,.04],.34);materials=[body,red,metal,glass]
    batch=MeshBatch(ident,(*spec['center_xy'],spec['base_z']),(1,0),(0,1),collection,materials);H=spec['height_m'];R=spec['body_radius_m'];profile=spec['profile_normalized'];segments=96
    for j in range(len(profile)-1):
        z0,r0=profile[j];z1,r1=profile[j+1]
        for k in range(segments):
            a=2*math.pi*k/segments;b=2*math.pi*(k+1)/segments;batch.poly([(r0*R*math.cos(a),r0*R*math.sin(a),z0*H),(r0*R*math.cos(b),r0*R*math.sin(b),z0*H),(r1*R*math.cos(b),r1*R*math.sin(b),z1*H),(r1*R*math.cos(a),r1*R*math.sin(a),z1*H)],1 if z0>=.87 else 0)
    batch.poly([(profile[-1][1]*R*math.cos(2*math.pi*k/segments),profile[-1][1]*R*math.sin(2*math.pi*k/segments),H) for k in range(segments)],1)
    for k in range(spec['awning_count']):
        a=2*math.pi*k/spec['awning_count'];n=Vector((math.cos(a),math.sin(a)));t=Vector((-n.y,n.x));center=n*(R+.1);width=1.5
        def q(x,r,z):return (n.x*r+t.x*x,n.y*r+t.y*x,z)
        batch.poly([q(-width/2,R-.10,2.6),q(width/2,R-.10,2.6),q(width/2,R+.9,2.15),q(-width/2,R+.9,2.15)],1)
        batch.poly([q(-.55,R+.025,.7),q(.55,R+.025,.7),q(.55,R+.025,2.0),q(-.55,R+.025,2)],3)
    # Curved raised oval logo and separately extruded lettering.
    normal=Vector(spec['sign_normal_xy']);normal.normalize();angle=math.atan2(normal.y,normal.x);zc=H*.49;wr=R*.78;hr=H*.073;steps=48;center=(normal.x*(R+.04),normal.y*(R+.04),zc)
    outline=[]
    for k in range(steps):
        a=2*math.pi*k/steps;theta=angle+(wr/R)*math.cos(a);outline.append(((R+.045)*math.cos(theta),(R+.045)*math.sin(theta),zc+hr*math.sin(a)))
    for k in range(steps):batch.poly([center,outline[k],outline[(k+1)%steps]],1)
    obj=batch.finish(ident)
    for face in obj.data.polygons:face.use_smooth=True
    loc=batch.xyz((normal.x*(R+.07),normal.y*(R+.07),zc));text_object(collection,ident+'_hood_letters',spec['sign_text'],loc,(*normal,0),H*.083,body,ident);return obj

def apply(project):
    project=Path(project);inventory_path=project/'derived/buildings/building_inventory_v002.json'
    if not inventory_path.exists():inventory_path=project/'derived/buildings/building_inventory_v001.json'
    inventory=json.loads(inventory_path.read_text());collection=bpy.data.collections.new('Architecture_and_Landmarks');bpy.context.scene.collection.children.link(collection);created=[]
    for record in inventory['objects']:
        spec=json.loads((project/record['path']).read_text());created.append(make_bottle(spec,collection) if spec['kind']=='lathed_landmark' else make_building(spec,collection))
    return {'building_root_objects':len(created),'collection':collection.name,'mesh_vertices':sum(len(o.data.vertices) for o in collection.objects if o.type=='MESH')}

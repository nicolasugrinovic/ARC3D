"""Native-review refinements: layered arch, pale upper windows, tower banding."""
import math,copy
import buildings_apply_v003 as previous
base=previous.base
current_spec={}
old_facade=base.facade

def refined_facade(batch,origin,u,v,width,height,floors,bays,style,arched=False,entry=None):
    is_terminal=style=='terminal_white_custom';is_parking=style=='parking_banded';call_style='glass_silver' if is_terminal or is_parking else style
    old_facade(batch,origin,u,v,width,height,floors,bays,call_style,arched,entry)
    ox,oy=origin;ux,uy=u;vx,vy=v
    def box(x,y,z,w,d,h,mat):batch.oriented_box((ox+ux*x+vx*y,oy+uy*x+vy*y,z),u,v,w,h,d,mat)
    if style=='tower_banded':
        detail=current_spec['banded_details'];material=base.simple_material(current_spec['id']+'_white_floor_bands',detail['band_color'],.76);idx=len(batch.materials);batch.materials.append(material);bh=detail['horizontal_band_height_m'];pier=detail['perimeter_pier_width_m']
        for floor in range(floors+1):box(0,-.21,height*floor/floors-bh/2,width,.58,bh,idx)
        for x in [0,width-pier]:box(x,-.27,0,pier,.65,height+detail['crown_height_m'],idx)
        box(pier,-.17,height-.15,width-2*pier,.50,detail['crown_height_m']*.4,idx)
    if is_terminal or is_parking:
        bh=current_spec.get('terminal_band_height_m',.75)
        for floor in range(floors+1):box(0,-.16,height*floor/floors-bh/2,width,.5,bh,1)
    # The historic warehouse panes usually show light upper blinds/glazing.
    if current_spec.get('window_upper_color') and not style.startswith('glass'):
        first=min(height/floors*1.18,4.7);rest=(height-.6-first)/(floors-1) if floors>1 else first;levels=[0]+[first+i*rest for i in range(floors)];levels[-1]=height-.6;bw=width/bays
        for floor in range(floors):
            bottom=levels[floor];top=levels[floor+1];fh=top-bottom
            for bay in range(bays):
                cx=(bay+.5)*bw
                if entry and floor<2 and abs(cx-entry['x_fraction']*width)<entry['outer_radius']+.5:continue
                shop=floor==0 and style not in ['museum','arch_entry','tower_grid'];ww=bw*(.88 if shop else .40 if style=='museum' else .48 if style=='tower_grid' else .47);wb=bottom+(.34 if shop else .8);wh=max(.6,fh-(.6 if shop else 1.25));pad=(bw-ww)/2
                box(bay*bw+pad+.065,.165,wb+wh*.51,ww-.13,.025,wh*.49-.065,5)
base.facade=refined_facade

def layered_arch(batch,spec):
    e=spec['entry_arch'];cx=spec['width_m']*e['x_fraction'];spring=e['spring_z'];steps=44
    for ring in e['ring_bands']:
        ri,ro=ring['inner'],ring['outer'];front=ring['front_y'];back=front+.28;mat=1 if ring['material']=='stone' else 0
        batch.box(cx-ro,front,0,ro-ri,.28,spring,mat);batch.box(cx+ri,front,0,ro-ri,.28,spring,mat)
        def point(r,t,y):return (cx+r*math.cos(t),y,spring+r*math.sin(t))
        for j in range(steps):
            a=math.pi*j/steps;b=math.pi*(j+1)/steps
            batch.poly([point(ri,a,front),point(ri,b,front),point(ro,b,front),point(ro,a,front)],mat)
            batch.poly([point(ri,a,front),point(ri,a,back),point(ri,b,back),point(ri,b,front)],mat)
            batch.poly([point(ro,a,front),point(ro,b,front),point(ro,b,back),point(ro,a,back)],mat)
            if j%5==0 and mat==1:batch.poly([point(ri,a,front-.006),point(ro,a,front-.006),point(ro,a+.002,front-.006),point(ri,a+.002,front-.006)],3)
    ri=e['inner_radius'];recess=e['glass_recess_m'];doorh=e['door_height_m'];dr=e['door_radius_m'];batch.box(cx-ri,recess,0,2*ri,.06,spring+ri,2);batch.box(cx-ri,-.15,0,2*ri,recess+.3,.07,1)
    for x in [cx-ri,cx-ri*.5,cx+ri*.5,cx+ri]:batch.box(x-.025,recess-.05,0,.05,.13,spring+ri*.84,3)
    batch.box(cx-ri,recess-.10,doorh,2*ri,.13,.06,3)
    # Curved revolving vestibule projects slightly out of the glass screen.
    cy=recess-.03
    for k in range(32):
        a=2*math.pi*k/32;b=2*math.pi*(k+1)/32
        for za,zb,mat in [(0,doorh,2),(doorh-.13,doorh+.06,3),(.02,.10,3)]:batch.poly([(cx+dr*math.cos(a),cy+dr*math.sin(a),za),(cx+dr*math.cos(b),cy+dr*math.sin(b),za),(cx+dr*math.cos(b),cy+dr*math.sin(b),zb),(cx+dr*math.cos(a),cy+dr*math.sin(a),zb)],mat)
    for a in [0,math.pi/2,math.pi,3*math.pi/2]:batch.box(cx+dr*math.cos(a)-.035,cy+dr*math.sin(a)-.035,0,.07,.07,doorh,3)
base.arch_entry=layered_arch
old_building=previous.refined_building
def refined_building(spec,collection):
    global current_spec
    current_spec=spec;actual=copy.deepcopy(spec)
    if actual['style']=='terminal_white':actual['style']='terminal_white_custom'
    obj=old_building(actual,collection)
    for slot,key in [(2,'window_lower_color'),(5,'window_upper_color')]:
        if key in spec:
            mat=obj.data.materials[slot];color=spec[key];mat.diffuse_color=(*color,1);bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(*color,1)
    if spec['style']=='arch_entry':
        mat=obj.data.materials[2];bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(.20,.23,.23,1);bs.inputs['Metallic'].default_value=.35;bs.inputs['Roughness'].default_value=.24
    if spec['style']=='terminal_white':
        batch=base.MeshBatch(spec['id']+'_sloped_curved_roof_towers',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,list(obj.data.materials));h=spec['height_m']
        for t in spec['roof_towers']:
            r=t['radius'];height=t['height'];slope=t['top_slope_m'];cx=t['x'];cy=t['y'];segs=32;top=[]
            for k in range(segs):
                a=2*math.pi*k/segs;b=2*math.pi*(k+1)/segs
                za=h+height+slope*math.cos(a);zb=h+height+slope*math.cos(b);batch.poly([(cx+r*math.cos(a),cy+r*math.sin(a),h),(cx+r*math.cos(b),cy+r*math.sin(b),h),(cx+r*.82*math.cos(b),cy+r*.82*math.sin(b),zb),(cx+r*.82*math.cos(a),cy+r*.82*math.sin(a),za)],1);top.append((cx+r*.82*math.cos(a),cy+r*.82*math.sin(a),za))
                if k%4==0:batch.poly([(cx+r*math.cos(a),cy+r*math.sin(a),h),(cx+r*math.cos(a+.015),cy+r*math.sin(a+.015),h),(cx+r*.82*math.cos(a+.015),cy+r*.82*math.sin(a+.015),za),(cx+r*.82*math.cos(a),cy+r*.82*math.sin(a),za)],6)
            batch.poly(top,1)
        batch.finish(spec['id'])
    return obj
previous.previous.refined_building=refined_building
def apply(project):return previous.apply(project)

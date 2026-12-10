"""Refined solid street geometry from measured static specs, including local support."""
import json,math,pathlib,random

LANE_WIDTH={'white':.12,'yellow':.11};DOUBLE_GAP=.12;SYMBOL_STROKE=.08
def _corner(v):
 # A crosswalk corner [x, y] or [x, y, z]; the build puts it on the ground anyway.
 return (float(v[0]),float(v[1]),float(v[2]) if len(v)>2 else 0.0)
def _dash_segments(edge,dashes):
 # Each lane dash between its line's own positions at its two ends: the curbs need not run parallel to the street
 # axis, and dashes drawn parallel to the axis make a sawtooth. [((s0, t0), (s1, t1))]
 out=[]
 for ss in range(int(dashes['s_range'][0]),int(dashes['s_range'][1]),int(dashes['step_m'])):
  for which,sign in [('left',-1),('right',1)]:out.append(((ss-1,edge(which,ss-1)+sign*dashes['offset_m']),(ss+1,edge(which,ss+1)+sign*dashes['offset_m'])))
 return out
def _resample(points,step):
 # A polyline [[s, t], ...] cut into pieces of at most `step` metres: [(s0, t0, s1, t1, arc length at the start)]
 out,arc=[],0.0
 for (s0,t0),(s1,t1) in zip(points,points[1:]):
  n=max(1,math.ceil(math.hypot(s1-s0,t1-t0)/step))
  for i in range(n):
   a=(s0+(s1-s0)*i/n,t0+(t1-t0)*i/n);b=(s0+(s1-s0)*(i+1)/n,t0+(t1-t0)*(i+1)/n);out.append((*a,*b,arc));arc+=math.hypot(b[0]-a[0],b[1]-a[1])
 return out
def _lane_segments(line):
 # A lane line {points_st, color: white | yellow, style: solid | dashed | double, width_m, dash_m, gap_m} as paint
 # segments [((s0, t0), (s1, t1), width, color)]; a double line is two lines DOUBLE_GAP apart.
 color=line.get('color','white');width=line.get('width_m',LANE_WIDTH.get(color,.12));style=line.get('style','solid');pts=line['points_st']
 offsets=[-(width+DOUBLE_GAP)/2,(width+DOUBLE_GAP)/2] if style=='double' else [0.0];dash,gap=line.get('dash_m',3.0),line.get('gap_m',9.0);out=[]
 for s0,t0,s1,t1,arc in _resample(pts,.5 if style=='dashed' else 2.0):
  if style=='dashed' and arc%(dash+gap)>=dash:continue
  ln=math.hypot(s1-s0,t1-t0) or 1;ns,nt=-(t1-t0)/ln,(s1-s0)/ln
  for o in offsets:out.append(((s0+ns*o,t0+nt*o),(s1+ns*o,t1+nt*o),width,color))
 return out
def _symbol_segments(sym):
 # A road symbol {kind: bicycle, s, t, direction: +1 (facing +s) or -1, length_m} as thin strokes
 # [((s0, t0), (s1, t1), width)]: a bicycle seen from the side, laid flat on the road, and an arrow ahead of it.
 L=sym.get('length_m',1.8);d=1 if sym.get('direction',1)>=0 else -1;strokes=[]
 def at(u,v):return (sym['s']+d*u*L,sym['t']+d*v*L)
 for cu in (-.32,.32):
  ring=[at(cu+.17*math.cos(2*math.pi*k/16),.17*math.sin(2*math.pi*k/16)) for k in range(17)];strokes+=list(zip(ring,ring[1:]))
 frame=[((-.32,0),(0,0)),((0,0),(-.08,.28)),((-.08,.28),(-.32,0)),((-.08,.28),(.18,.26)),((0,0),(.18,.26)),((.18,.26),(.32,0)),((.18,.26),(.22,.34)),((-.14,.30),(-.02,.30))]
 strokes+=[(at(*a),at(*b)) for a,b in frame]
 if sym.get('arrow',True):strokes+=[(at(.62,0),at(1.12,0)),(at(1.12,0),at(.98,.1)),(at(1.12,0),at(.98,-.1))]
 return [(a,b,SYMBOL_STROKE) for a,b in strokes]

def apply(project,spec_path='derived/static/static_specs_v005.json'):
 import bpy
 from mathutils import Vector
 from hdd_runtime_environment import log
 import apply_static_v002
 s=apply_static_v002.apply(project,spec_path);p=pathlib.Path(project);coll=bpy.data.collections['Street_Infrastructure'];w=s['world'];ax=Vector((*w['street_axis_xy'],0));side=Vector((*w['street_lateral_xy'],0));up=Vector((0,0,1));plane=w['ground_plane_z_from_local_xy'];basis=(ax,side,up)
 labels={'asphalt':'Road weathered aggregate','concrete':'Concrete and granite','iron':'Painted cast iron','glass':'Lantern glass','bark':'Tree bark','leaf':'Leaf midgreen','leaflight':'Leaf lightgreen','leafdark':'Leaf shaded green','white':'Paint off white','red':'Fire alarm red','yellow':'Road marking yellow','brick':'Sidewalk brick pavers'};mats={k:bpy.data.materials[v] for k,v in labels.items()}
 def remove(name):
  root=bpy.data.objects.get(name)
  if root:
   for obj in list(root.children_recursive):bpy.data.objects.remove(obj,do_unlink=True)
   bpy.data.objects.remove(root,do_unlink=True)
 from hdd_runtime_environment import ground_model
 G=ground_model(p,w)  # the measured surface (feature measured_ground), else the plane
 def ground(x,y):return G.z(x,y) if G.measured else plane[0]*x+plane[1]*y+plane[2]
 def edge(which,ss):
  f=s['road']['curb_fits'][which];value=f['intercept']+f['slope']*ss
  for a in s['road'].get('local_curb_adjustments',[]):
   if a['side']==which:
    d=abs(ss-a['s_center'])/a['half_length_m'];value+=a['offset_t_m']*max(0,1-d*d)**2
  return value
 def xy(ss,tt):return ax*ss+side*tt
 def outside_road(point):
  ss=point.dot(ax);tt=point.dot(side);return tt>edge('left',ss) or tt<edge('right',ss)
 def sidewalk_z(point):
  z=ground(point.x,point.y)+.145
  if outside_road(point):
   for patch in s.get('ground_patches',[]):
    d=math.hypot(point.x-patch['center_xy'][0],point.y-patch['center_xy'][1])/patch['radius_m']
    if d<1:z+=patch['offset_from_nominal_sidewalk_m']*(1-d*d)**2
  return z
 def point(ss,tt,height=0,support='road'):
  v=xy(ss,tt);v.z=(sidewalk_z(v) if support=='sidewalk' else ground(v.x,v.y))+height;return v
 class B:
  def __init__(self,name):self.name=name;self.parts={}
  def add(self,verts,faces,mat):
   v,f=self.parts.setdefault(mat,([],[]));n=len(v);v.extend(tuple(x) for x in verts);f.extend(tuple(i+n for i in q) for q in faces)
  def box(self,center,dim,mat,axes=basis):
   c=Vector(center);verts=[c+axes[0]*x*dim[0]/2+axes[1]*y*dim[1]/2+axes[2]*z*dim[2]/2 for x,y,z in [(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)]];self.add(verts,[(0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)],mat)
  def prism(self,top,thickness,mat):
   n=len(top);verts=[Vector(v)-up*thickness for v in top]+[Vector(v) for v in top];faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)];self.add(verts,faces,mat)
  def tube(self,a,b,r,mat,r2=None,n=10):
   a=Vector(a);b=Vector(b);direction=(b-a).normalized();u=direction.cross(up)
   if u.length<.001:u=Vector((1,0,0))
   u.normalize();v=direction.cross(u);verts=[center+(u*math.cos(i*math.tau/n)+v*math.sin(i*math.tau/n))*rr for center,rr in [(a,r),(b,r if r2 is None else r2)] for i in range(n)];self.add(verts,[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],mat)
  def profile(self,base,rings,mat,shape='round',segments=12):
   base=Vector(base);verts=[]
   if shape=='square':outline=[(-.5,-.38),(-.38,-.5),(.38,-.5),(.5,-.38),(.5,.38),(.38,.5),(-.38,.5),(-.5,.38)]
   else:outline=[(math.cos(i*math.tau/segments),math.sin(i*math.tau/segments)) for i in range(segments)]
   n=len(outline)
   for z,r in rings:verts.extend(base+ax*u*r+side*v*r+up*z for u,v in outline)
   faces=[tuple(range(n-1,-1,-1)),tuple(range((len(rings)-1)*n,len(rings)*n))]
   for j in range(len(rings)-1):faces.extend((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for i in range(n))
   self.add(verts,faces,mat)
  def finish(self,props=None):
   root=bpy.data.objects.new(self.name,None);coll.objects.link(root)
   for key,value in (props or {}).items():root[key]=value
   root['spec_path']=spec_path
   for key,(verts,faces) in self.parts.items():
    mesh=bpy.data.meshes.new(self.name+'_'+key);mesh.from_pydata(verts,[],faces);mesh.materials.append(mats[key]);mesh.update();obj=bpy.data.objects.new(mesh.name,mesh);coll.objects.link(obj);obj.parent=root
   return root
 # Exact road-plane support is retained only inside the actual road corridor.
 remove('Metric_ground_and_road');road=B('Metric_ground_and_road');thick=s['road']['slab']['thickness_m']
 for slab in s['road']['slabs']:
  start,end=slab['s_start'],slab['s_end'];step=2.;count=math.ceil((end-start)/step)
  for i in range(count):
   a=start+(end-start)*i/count;b=start+(end-start)*(i+1)/count
   if slab.get('corridor_from_curbs'):lo0,hi0,lo1,hi1=edge('right',a),edge('left',a),edge('right',b),edge('left',b)
   else:lo0=lo1=slab['t_min'];hi0=hi1=slab['t_max']
   cols=math.ceil(max(hi0-lo0,hi1-lo1)/1.) if G.measured else 1  # measured ground: 1 m strips follow its crown too
   if cols<=1:road.prism([point(a,lo0),point(b,lo1),point(b,hi1),point(a,hi0)],thick,'asphalt')
   else:
    for k in range(cols):
     f0,f1=k/cols,(k+1)/cols;road.prism([point(a,lo0+(hi0-lo0)*f0),point(b,lo1+(hi1-lo1)*f0),point(b,lo1+(hi1-lo1)*f1),point(a,lo0+(hi0-lo0)*f1)],thick,'asphalt')
 road.finish({'evidence':'LiDAR support plane; observed road and bridge corridor','confidence':.85})
 # Sidewalks as continuous strips along their curb lines (feature sidewalk_strips; toolkit/sidewalk_strips.py):
 # road.sidewalk_strips, else the curb_fits sidewalks with the spec's own sidewalk_gaps. One closed mesh per strip, its
 # top at the ground plus the curb height, a curb face down below the road; no per-metre boxes, bricks or joint lines.
 import numpy as np
 from toolkit import sidewalk_strips as SS
 srange,gaps,dashes=apply_static_v002._layout(s['road'])
 walks=SS.from_spec(s)
 def walk_ground(X,Y):
  X=np.asarray(X,float);Y=np.asarray(Y,float);z=np.asarray(G.z(X,Y) if G.measured else plane[0]*X+plane[1]*Y+plane[2],float)
  for patch in s.get('ground_patches',[]):
   d=np.hypot(X-patch['center_xy'][0],Y-patch['center_xy'][1])/patch['radius_m'];z=z+patch['offset_from_nominal_sidewalk_m']*np.clip(1-d*d,0,None)**2*(d<1)
  return z
 builders={}
 for which in ('left','right'):remove('Sidewalk_'+which);builders['Sidewalk_'+which]=B('Sidewalk_'+which)
 if any(w['surface']=='grass' for w in walks):  # raised planted verges (astra curbs: surface grass)
  gm=bpy.data.materials.get('Planted verge grass') or bpy.data.materials.new('Planted verge grass');gm.use_nodes=True;col=SS.grass_colour(p,s);gm.diffuse_color=(*col,1)
  bs=next(n for n in gm.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=.95;mats['grass']=gm
 for walk in walks:
  verts,faces=SS.mesh(walk,walk_ground);builders[walk['root']].add([Vector(v) for v in verts],faces,walk['surface'])
 for name,b in builders.items():
  mine=[w for w in walks if w['root']==name]
  b.finish({'evidence':'; '.join(sorted({str(w['evidence']) for w in mine if w['evidence']}))[:900] or 'curb lines of the street spec','confidence':.7,'strips':json.dumps([w['id'] for w in mine]),'strip_source':mine[0]['source'] if mine else 'none'})
 walk_index=SS.Index(walks)
 # Local plaza surfaces fill measured areas outside the normal sidewalk strips.
 patchmesh=B('Measured_pedestrian_plaza_support')
 for patch in s.get('ground_patches',[]):
  center=Vector((*patch['center_xy'],0));r=patch['radius_m'];step=.4;count=math.ceil(2*r/step)
  for i in range(count):
   for j in range(count):
    x=center.x-r+(i+.5)*step;y=center.y-r+(j+.5)*step;mid=Vector((x,y,0))
    if (mid-center).length>r or not outside_road(mid):continue
    if walk_index.query([[mid.x,mid.y]])[0]>=0:continue
    verts=[]
    for dx,dy in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]:v=Vector((x+dx*step,y+dy*step,0));v.z=sidewalk_z(v);verts.append(v)
    patchmesh.prism(verts,.18,'concrete')
 patchmesh.finish({'evidence':'LiDAR local pedestrian support elevations','confidence':.7})
 # Volumetric painted strips with reviewed source-ground crosswalk polygons.
 remove('Road_markings');paint=B('Road_markings');raw=sorted((Vector(v).dot(ax),Vector(v).dot(side)) for v in s['road']['centerline_points']);raw=[(s['road']['extent_s'][0],raw[0][1])]+raw+[(s['road']['extent_s'][1],raw[-1][1]+(s['road']['extent_s'][1]-raw[-1][0])*(raw[-1][1]-raw[-2][1])/(raw[-1][0]-raw[-2][0]))]
 crosswalks=s['road'].get('reviewed_crosswalks',[]);  # optional (docs/spec_formats.md)
 cross_ranges=[(min(Vector(_corner(v)).dot(ax) for v in c['world_corners'])-.4,max(Vector(_corner(v)).dot(ax) for v in c['world_corners'])+.4) for c in crosswalks]
 def strip(a,b,width,mat,z=.012):
  a=Vector(a);b=Vector(b);delta=b-a;delta.z=0
  if delta.length<.001:return
  normal=up.cross(delta.normalized())*width/2;top=[]
  for v in [a-normal,b-normal,b+normal,a+normal]:v.z=ground(v.x,v.y)+z;top.append(v)
  paint.prism(top,.008,mat)
 for (a,ta),(b,tb) in zip(raw,raw[1:]):
  count=max(1,math.ceil((b-a)/.8))
  for i in range(count):
   s0=a+(b-a)*i/count;s1=a+(b-a)*(i+1)/count
   if any(lo<(s0+s1)/2<hi for lo,hi in cross_ranges):continue
   t0=ta+(tb-ta)*i/count;t1=ta+(tb-ta)*(i+1)/count
   for off in [-.16,.16]:strip(point(s0,t0+off),point(s1,t1+off),s['road']['paint']['width_double_yellow_m'],'yellow')
 for c in crosswalks:
  a,b,d,e=[Vector(_corner(v)) for v in c['world_corners']]
  for i in range(c['bars']):
   u=(i+.5)/c['bars'];half=c['stripe_fraction']/c['bars']/2;verts=[a.lerp(b,u-half),a.lerp(b,u+half),e.lerp(d,u+half),e.lerp(d,u-half)]
   for v in verts:v.z=ground(v.x,v.y)+.016
   paint.prism(verts,.008,'white')
  for first,last in [(a,b),(e,d)]:strip(first,last,s['road']['paint']['white_border_m'],'white')
 srange,gaps,dashes=apply_static_v002._layout(s['road'])
 for (s0,t0),(s1,t1) in _dash_segments(edge,dashes):strip(point(s0,t0),point(s1,t1),s['road']['paint']['white_dash_width_m'],'white')
 # Lane lines and road symbols the photos show (bike lanes; docs/spec_formats.md).
 for line in s['road'].get('lane_lines',[]):
  for (s0,t0),(s1,t1),width,color in _lane_segments(line):strip(point(s0,t0),point(s1,t1),width,color)
 for sym in s['road'].get('road_symbols',[]):
  for (s0,t0),(s1,t1),width in _symbol_segments(sym):strip(point(s0,t0),point(s1,t1),width,'white',z=.013)
 paint.finish({'evidence':'image-review projected onto fitted ground','confidence':.7})
 # Replace generic profiles while preserving all other furniture geometry.
 for obj in s['objects']:
  kind=obj['kind'];name=obj['id']
  if kind not in ['lamp','stone_light','tree']:continue
  remove(name);b=B(name);base=Vector(obj['location']);height=obj['height'];rng=random.Random(name)
  if kind=='lamp':
   cfg=obj['lamp_profile'];head=cfg['head_length_m'];r=cfg['lantern_radius_m'];shaft=cfg['shaft_radius_m'];foot=cfg['foot_radius_m'];b.profile(base,[(0,foot),(.12,foot),(.18,foot*.73),(.43,foot*.56),(.52,shaft*1.3),(height-head,shaft*.78),(height-head+.07,shaft*1.15)],'iron');low=height-head+.12;high=height-.22
   b.profile(base,[(low,r*.60),(low+.16,r),(high,r*.88)],'glass',segments=8)
   b.profile(base,[(low-.04,r*.70),(low+.01,r*.85),(low+.06,r*.70)],'iron',segments=12);b.profile(base,[(high,r*1.12),(high+.08,r*1.14),(height-.08,r*.25),(height,r*.06)],'iron',segments=12)
   for i in range(8):
    angle=i*math.tau/8;direction=ax*math.cos(angle)+side*math.sin(angle);b.tube(base+direction*r*.60+up*low,base+direction*r+up*(low+.16),.013,'iron',n=6);b.tube(base+direction*r+up*(low+.16),base+direction*r*.88+up*high,.013,'iron',n=6)
   if obj.get('attached_plate'):
    plate=obj['attached_plate'];normal=Vector((*plate['normal_xy'],0));horizontal=normal.cross(up).normalized();center=base+up*plate['center_height_m']+normal*.08;pw,ph=plate['width_m'],plate['height_m'];b.box(center,(pw,.025,ph),'white',(horizontal,normal,up));radius=min(pw*.38,ph*.27);cy=center+up*(ph*.08)+normal*.018
    for i in range(40):
     a=i*math.tau/40;z=(i+1)*math.tau/40;b.tube(cy+horizontal*math.cos(a)*radius+up*math.sin(a)*radius,cy+horizontal*math.cos(z)*radius+up*math.sin(z)*radius,.015,'red',n=5)
    b.tube(cy-horizontal*radius*.68-up*radius*.72,cy+horizontal*radius*.68+up*radius*.72,.018,'red',n=5);b.tube(cy+up*radius*.5,cy-up*radius*.4,.016,'iron',n=5);b.tube(cy+up*radius*.35,cy-horizontal*radius*.48+up*radius*.35,.017,'iron',n=5)
  elif kind=='stone_light':
   cfg=obj['stone_profile'];h=cfg['height_m'];width=cfg['base_width_m'];b.profile(base,[(z*h,r*width) for z,r in cfg['pedestal_profile']],'concrete',shape='square');lo=cfg['glass_bottom_fraction']*h;hi=cfg['glass_top_fraction']*h;rr=cfg['lantern_width_m']/2
   b.profile(base,[(h*.655,rr*.72),(lo-.05,rr*.72),(lo+.08,rr)],'iron',segments=8);b.profile(base,[(lo,rr*.82),(hi,rr)],'glass',segments=8)
   for i in range(8):
    d=ax*math.cos(i*math.tau/8)+side*math.sin(i*math.tau/8);b.tube(base+d*rr*.82+up*lo,base+d*rr+up*hi,.025,'iron',n=6)
   for z,rad in [(lo,rr*.86),(lo+.1,rr*.89),(hi-.04,rr*1.02)]:b.profile(base,[(z,rad),(z+.045,rad)],'iron',segments=8)
   b.profile(base,[(hi,rr*1.2),(hi+.08,rr*1.22),(h-.10,rr*.25),(h-.07,rr*.25),(h,.015)],'iron',segments=8)
  else:
   cfg=obj['foliage'];radius=obj['radius'];willow=cfg['mode']=='drooping';support=sidewalk_z(base)
   if outside_road(base) and any(math.hypot(base.x-q['center_xy'][0],base.y-q['center_xy'][1])<q['radius_m'] for q in s.get('ground_patches',[])):base.z=support
   crown_info=None
   if not willow:  # feature measured_crowns: the crown at crown_xy, inside its profile, clustered foliage
    import tree_crowns_v001;crown_info=tree_crowns_v001.grow(b,obj,base,up,rng,Vector)
   else:
    b.tube(base,base+up*(height*.60),.17 if willow else .14,'bark',.07,n=12);anchors=[]
    for j in range(cfg['branch_count']):
     angle=rng.random()*math.tau;rad=radius*(.35+.65*rng.random());z=height*(.45+.42*rng.random());tip=base+ax*math.cos(angle)*rad+side*math.sin(angle)*rad+up*z;anchor=base+up*z*.55;b.tube(anchor,tip,.045,'bark',.012,n=6);anchors.append(tip)
     if willow:
      bottom=tip-up*height*(.15+.30*rng.random());b.tube(tip,bottom,.012,'bark',.003,n=5)
    for j in range(cfg['leaf_count']):
     if willow:
      tip=anchors[j%len(anchors)];center=tip+Vector((rng.gauss(0,.48),rng.gauss(0,.48),-rng.random()*height*.32));direction=Vector((rng.uniform(-.4,.4),rng.uniform(-.4,.4),-1)).normalized()
     else:
      angle=rng.random()*math.tau;u=rng.uniform(-1,1);rad=(rng.random()**(1/3));c=Vector((math.sqrt(1-u*u)*math.cos(angle),math.sqrt(1-u*u)*math.sin(angle),u))*rad;center=base+Vector((c.x*radius,c.y*radius,c.z*height*.32+height*cfg['crown_center_fraction']));direction=Vector((rng.uniform(-1,1),rng.uniform(-1,1),rng.uniform(-.7,.7))).normalized()
     if center.z<base.z+height*cfg['crown_bottom_fraction'] or center.z>base.z+height:continue
     length=cfg['leaf_length_m']*rng.uniform(.7,1.2);wide=cfg['leaf_width_m']*rng.uniform(.8,1.2);cross=direction.cross(Vector((.17,.31,1))).normalized();a=center-direction*length/2;c=center+direction*length/2;mid=center+up*wide*.25;left=center+cross*wide/2;right=center-cross*wide/2;b.add([a,left,c,right,mid],[(0,1,4),(1,2,4),(2,3,4),(3,0,4)],rng.choice(['leaf','leaf','leaflight','leafdark']))
  root=b.finish({'kind':kind,'evidence':obj['evidence'],'confidence':obj['confidence'],'support_model':obj.get('support_model','fitted plane or observed original base'),'lidar_points':obj.get('point_count',0)})
  if kind=='tree' and crown_info:root['crown']=json.dumps(crown_info)
 log('static','refined_static_apply_complete',producer=__file__,spec=spec_path,roots=len(s['objects']),mesh_objects=len(coll.objects),local_support_patches=len(s.get('ground_patches',[])),foliage_requested=sum(o.get('foliage',{}).get('leaf_count',0) for o in s['objects']))
 return s

"""Volumetric street infrastructure with facade-constrained curbs and exact ground top."""
import json,math,pathlib,random

def _layout(road):
 # Street layout from the road spec. scene-0103's own specs predate these fields, so its values remain the
 # fallback there only; any other scene must give them (specs check requires them).
 from hdd_runtime_environment import SCENE_ID
 keys=('sidewalk_s_range','sidewalk_gaps','parking_dashes')
 if SCENE_ID!='scene_0103':
  missing=[k for k in keys if k not in road]
  if missing:raise ValueError(f'street spec road lacks {missing} (no fallback outside scene-0103; astra specs check)')
 return (road.get('sidewalk_s_range',[15,220]),road.get('sidewalk_gaps',{'left':[[62,74]],'right':[[74,86]]}),
         road.get('parking_dashes',{'s_range':[30,170],'step_m':6,'offset_m':2.1}))
def _parapets(bridge):
 # Parapet lines [right t, left t] of a bridge. scene-0103's spec gives none, so its values remain the fallback
 # there only; elsewhere a bridge names them (a scene without a bridge leaves `bridge` out).
 from hdd_runtime_environment import SCENE_ID
 if 'parapet_t' in bridge:return bridge['parapet_t']
 if SCENE_ID!='scene_0103':raise ValueError('bridge.parapet_t [right t, left t] missing (no fallback outside scene-0103)')
 return [-6.5,11.0]
def _gap(gaps,which,ss):return any(a<ss<b for a,b in gaps.get(which,[]))
def _cone_bands(h):
 # A cone's white bands, just outside its orange shell (.16 m across at .07 m, .025 m at the top): one on a standard
 # cone, two on a tall one (over .8 m), as the photos show.
 # [(z0, z1, r0, r1)] above the base.
 shell=lambda z:.16+(.025-.16)*(z-.07)/(h-.07)
 return [(h*lo,h*hi,shell(h*lo)+.004,shell(h*hi)+.004) for lo,hi in ([(.45,.58),(.72,.85)] if h>.8 else [(.55,.72)])]

def apply(project,spec_path='derived/static/static_specs_v003.json'):
 import bpy
 from mathutils import Vector
 from hdd_runtime_environment import log
 p=pathlib.Path(project);s=json.loads((p/spec_path).read_text());w=s['world'];ax=Vector((*w['street_axis_xy'],0));side=Vector((*w['street_lateral_xy'],0));plane=w['ground_plane_z_from_local_xy'];scene=bpy.context.scene
 coll=bpy.data.collections.new('Street_Infrastructure');scene.collection.children.link(coll)
 def material(name,color,rough=.7,metal=0,noise=0):
  m=bpy.data.materials.new(name);m.diffuse_color=color;m.use_nodes=True;n=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');n.inputs['Base Color'].default_value=color;n.inputs['Roughness'].default_value=rough;n.inputs['Metallic'].default_value=metal
  if noise:
   t=m.node_tree.nodes.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=noise;t.inputs['Detail'].default_value=3.;b=m.node_tree.nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.22;b.inputs['Distance'].default_value=.045;m.node_tree.links.new(t.outputs['Fac'],b.inputs['Height']);m.node_tree.links.new(b.outputs['Normal'],n.inputs['Normal'])
  return m
 mats={'asphalt':material('Road weathered aggregate',s['style']['road_color'],noise=55),'concrete':material('Concrete and granite',s['style']['concrete_color'],noise=16),'iron':material('Painted cast iron',s['style']['metal_color'],.45,.65),'steel':material('Galvanized rail steel',(.46,.50,.49,1),.4,.75),'white':material('Paint off white',(.72,.74,.70,1)),'yellow':material('Road marking yellow',(.66,.42,.06,1)),'orange':material('Safety orange',(.82,.12,.018,1)),'red':material('Fire alarm red',(.40,.025,.018,1)),'glass':material('Lantern glass',(.25,.31,.31,1),.18,.45),'bark':material('Tree bark',(.13,.11,.075,1),noise=10),'leaf':material('Leaf midgreen',s['style']['leaf_color']),'leaflight':material('Leaf lightgreen',(.20,.26,.12,1)),'leafdark':material('Leaf shaded green',(.065,.10,.035,1)),'water':material('Harbor water',(.085,.125,.135,1),.18,.35,2),'sign':material('Sign green',(.025,.16,.11,1)),'brick':material('Sidewalk brick pavers',(.25,.23,.19,1),noise=30)}
 from hdd_runtime_environment import ground_model
 G=ground_model(p,w)  # the measured surface (feature measured_ground), else the plane
 def ground(x,y):return G.z(x,y) if G.measured else plane[0]*x+plane[1]*y+plane[2]
 def xyz(ss,tt,z=0):
  v=ax*ss+side*tt;v.z=ground(v.x,v.y)+z;return v
 class Builder:
  def __init__(self,name):self.name=name;self.parts={}
  def add(self,verts,faces,mat):
   vs,fs=self.parts.setdefault(mat,([],[]));offset=len(vs);vs.extend([tuple(v) for v in verts]);fs.extend([tuple(i+offset for i in f) for f in faces])
  def box(self,center,dim,mat,basis=None):
   c=Vector(center);basis=basis or (Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)));v=[c+basis[0]*x*dim[0]/2+basis[1]*y*dim[1]/2+basis[2]*z*dim[2]/2 for x,y,z in [(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)]];self.add(v,[(0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)],mat)
  def tube(self,a,b,r,mat,r2=None,n=10):
   a=Vector(a);b=Vector(b);d=(b-a).normalized();u=d.cross(Vector((0,0,1)))
   if u.length<.001:u=Vector((1,0,0))
   u.normalize();v=d.cross(u);verts=[point+(u*math.cos(i*2*math.pi/n)+v*math.sin(i*2*math.pi/n))*rr for point,rr in [(a,r),(b,r if r2 is None else r2)] for i in range(n)];faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)];self.add(verts,faces,mat)
  def ellipsoid(self,c,radii,mat,segments=10,rings=6):
   c=Vector(c);vs=[]
   for j in range(rings+1):
    th=math.pi*j/rings
    for i in range(segments):
     ph=2*math.pi*i/segments;vs.append(c+Vector((radii[0]*math.sin(th)*math.cos(ph),radii[1]*math.sin(th)*math.sin(ph),radii[2]*math.cos(th))))
   fs=[(j*segments+i,j*segments+(i+1)%segments,(j+1)*segments+(i+1)%segments,(j+1)*segments+i) for j in range(rings) for i in range(segments)];self.add(vs,fs,mat)
  def finish(self,props=None):
   parent=bpy.data.objects.new(self.name,None);coll.objects.link(parent)
   for k,v in (props or {}).items():
    if isinstance(v,(str,int,float,bool)):parent[k]=v
   for key,(verts,faces) in self.parts.items():
    mesh=bpy.data.meshes.new(self.name+'_'+key);mesh.from_pydata(verts,[],faces);mesh.materials.append(mats[key]);ob=bpy.data.objects.new(mesh.name,mesh);coll.objects.link(ob);ob.parent=parent
   return parent
 def text(name,body,pos,size,mat='white',normal=None):
  curve=bpy.data.curves.new(name,'FONT');curve.body=body;curve.size=size;curve.extrude=.003;curve.align_x='CENTER';ob=bpy.data.objects.new(name,curve);coll.objects.link(ob);ob.location=pos
  if normal:ob.rotation_euler=Vector(normal).to_track_quat('Z','Y').to_euler()
  curve.materials.append(mats[mat]);return ob
 up=Vector((0,0,1));basis=(ax,side,up)
 # Non-normalized slope vectors preserve XY dimensions while placing every top
 # corner exactly on the fitted plane. Vertical thickness is explicit in specs.
 slope_basis=(Vector((ax.x,ax.y,plane[0]*ax.x+plane[1]*ax.y)),Vector((side.x,side.y,plane[0]*side.x+plane[1]*side.y)),up)
 b=Builder('Metric_ground_and_road');extent=s['road']['extent_s'];thickness=s['road']['slab']['thickness_m'];b.box(xyz(sum(extent)/2,3,-thickness/2),(extent[1]-extent[0],65,thickness),'asphalt',slope_basis);b.finish({'evidence':'LiDAR','confidence':.95,'support_surface':'fitted plane, exact top vertices'})
 def edge(which,ss):
  fit=s['road'].get('curb_fits',{}).get(which)
  return fit['intercept']+fit['slope']*ss if fit else s['road'][which+'_t']
 for which,sign in [('left',1),('right',-1)]:
  b=Builder('Sidewalk_'+which);fit=s['road']['curb_fits'][which];width=fit['sidewalk_width_m']
  srange,gaps,dashes=_layout(s['road'])
  for j in range(int(srange[0]),int(srange[1])):
   ss=j+.5
   if _gap(gaps,which,ss):continue
   tt=edge(which,ss);b.box(xyz(ss,tt+sign*width/2,.065),(1.0,width,.16),'concrete',slope_basis);b.box(xyz(ss,tt,.075),(.98,.18,.18),'concrete',slope_basis);b.box(xyz(ss,tt+sign*.45,.15),(.98,.62,.025),'brick',slope_basis);b.box(xyz(j,tt+sign*width/2,.151),(.012,width,.006),'iron',slope_basis)
  b.finish({'evidence':fit['evidence'],'confidence':fit['confidence'],'sidewalk_width_m':width})
 b=Builder('Road_markings');raw=[Vector(x) for x in s['road']['centerline_points']];st=sorted((x.dot(ax),x.dot(side)) for x in raw);st=[(extent[0],st[0][1])]+st+[(extent[1],st[-1][1]+(extent[1]-st[-1][0])*(st[-1][1]-st[-2][1])/(st[-1][0]-st[-2][0]))]
 for (s0,t0),(s1,t1) in zip(st,st[1:]):
  length=math.hypot(s1-s0,t1-t0);direction=(ax*(s1-s0)+side*(t1-t0)).normalized();perp=up.cross(direction)
  for off in [-.16,.16]:b.box(xyz((s0+s1)/2,(t0+t1)/2,.011)+perp*off,(length,.10,.009),'yellow',(direction,perp,up))
 for row in s['road']['crosswalk']['street_st']:
  ss=row[0]
  for j in range(10):
   tt=edge('right',ss)+(edge('left',ss)-edge('right',ss))*(j+.5)/10;b.box(xyz(ss,tt,.015),(2.1,.45,.012),'white',basis)
 srange,gaps,dashes=_layout(s['road'])
 for ss in range(int(dashes['s_range'][0]),int(dashes['s_range'][1]),int(dashes['step_m'])):
  for which in ['left','right']:
   tt=edge(which,ss)+(1 if which=='right' else -1)*dashes['offset_m'];b.box(xyz(ss,tt,.01),(2.0,.07,.009),'white',basis)
 b.finish({'evidence':'ground-contact','confidence':.65})
 if s.get('bridge'):  # optional: a street over water
  b=Builder('Bridge_and_harbor');start,end=s['bridge']['span_s'];b.box(xyz((start+end)/2,0,-3.5),(end-start,210,.15),'water',basis)
  # parapets false: astra bridge's lines
  for sign,tt in zip([-1,1],_parapets(s['bridge']) if s['bridge'].get('parapets',True) else []):
   b.box(xyz((start+end)/2,tt,.20),(end-start,1.7,.40),'concrete',basis)
   for zoff in [.65,.89]:b.box(xyz((start+end)/2,tt-sign*.7,zoff),(end-start,.10,.20),'steel',basis)
   b.box(xyz((start+end)/2,tt+sign*.65,1.3),(end-start,.065,.065),'steel',basis)
   for j in range(int(start),int(end)):
    if j%3==0:b.box(xyz(j,tt-sign*.55,.65),(.11,.10,.95),'steel',basis)
    for sub in [0,.25,.5,.75]:b.tube(xyz(j+sub,tt+sign*.65,.45),xyz(j+sub,tt+sign*.65,1.3),.018,'steel',n=6)
  b.finish({'evidence':s['bridge']['confidence'],'confidence':.65})
 for ob in s['objects']:
  b=Builder(ob['id']);base=Vector(ob['location']);h=ob['height'];kind=ob['kind'];rng=random.Random(ob['id']);normal=side if base.dot(side)<3 else -side
  if kind in ['lamp','parking_sign','signal','alarm']:
   b.box(base+up*.12,(.38,.38,.24),'iron',basis);b.tube(base+up*.20,base+up*.52,.17,'iron',.11,n=12);b.tube(base+up*.5,base+up*(h-.65),.075,'iron',.048,n=12)
   if kind=='lamp':
    b.tube(base+up*(h-.75),base+up*(h-.12),.16,'glass',.14,n=6)
    for zz,rr in [(h-.76,.20),(h-.12,.21)]:b.tube(base+up*zz,base+up*(zz+.07),rr,'iron',n=12)
    b.tube(base+up*(h-.08),base+up*h,.22,'iron',.015,n=12)
    for a in range(6):
     d=Vector((math.cos(a*math.pi/3),math.sin(a*math.pi/3),0))*.16;b.tube(base+d+up*(h-.73),base+d*.88+up*(h-.12),.015,'iron',n=6)
   elif kind=='signal':
    end=base+normal*8+up*(h-.4);b.tube(base+up*(h-.4),end,.09,'iron',n=10)
    for dist in [3.2,6.5]:
     c=base+normal*dist+up*(h-.9);b.box(c,(.4,.26,1.12),'iron',basis)
     for zoff,color in [(.34,'red'),(0,'yellow'),(-.34,'sign')]:b.tube(c+ax*.16+up*zoff,c+ax*.23+up*zoff,.115,color,n=16)
   elif kind=='alarm':b.box(base+up*1.65,(.38,.30,.52),'red',basis);b.ellipsoid(base+up*(h-.25),(.28,.28,.25),'red')
   else:b.box(base+up*(h-.4),(.55,.035,.8),'white',basis)
  elif kind=='tree':
   radius=ob['radius'];b.tube(base,base+up*(h*.66),.14,'bark',.07,n=10)
   for j in range(28):
    angle=rng.random()*math.tau;rr=radius*(rng.random()**.5);zz=h*(.40+.55*rng.random());tip=base+Vector((math.cos(angle)*rr,math.sin(angle)*rr,zz));anchor=base+up*(zz*.66);b.tube(anchor,tip,.035,'bark',.008,n=6)
    for k in range(95):
     d=Vector((rng.gauss(0,.65),rng.gauss(0,.65),rng.gauss(0,.6)));c=tip+d;u=Vector((rng.uniform(-1,1),rng.uniform(-1,1),rng.uniform(-.5,.5))).normalized()*.12;v=u.cross(Vector((.3,.5,1))).normalized()*.045;key=rng.choice(['leaf','leaf','leafdark','leaflight']);b.add([c-u,c+v,c+u,c-v],[(0,1,2,3)],key)
  elif kind=='cone':
   b.box(base+up*.035,(.39,.39,.07),'iron',basis);b.tube(base+up*.07,base+up*h,.16,'orange',.025,n=12)
   for z0,z1,r0,r1 in _cone_bands(h):b.tube(base+up*z0,base+up*z1,r0,'white',r1,n=12)
  elif kind=='hydrant':
   b.tube(base,base+up*(h-.13),.11,'iron',n=12);b.ellipsoid(base+up*(h-.13),(.14,.14,.12),'yellow');b.tube(base-side*.20+up*.36,base+side*.20+up*.36,.075,'iron',n=10)
  elif kind in ['mailbox','bin']:
   for d in [-.22,.22]:b.box(base+side*d+up*.22,(.08,.08,.44),'iron',basis)
   b.box(base+up*.75,(.58,.50,.8),'iron',basis);b.ellipsoid(base+up*1.12,(.29,.25,.23),'iron');b.box(base+normal*.255+up*.88,(.40,.02,.07),'glass',basis)
  elif kind=='stone_light':
   b.box(base+up*.4,(1.4,1.4,.8),'concrete',basis);b.box(base+up*1.3,(1.0,1.0,1.0),'concrete',basis);b.tube(base+up*1.8,base+up*2.55,.7,'concrete',.4,n=4);b.box(base+up*2.5,(.8,.8,.2),'concrete',basis);b.box(base+up*3.1,(.72,.72,.9),'glass',basis)
   for u in [-1,1]:
    for v in [-1,1]:b.tube(base+ax*u*.36+side*v*.36+up*2.65,base+ax*u*.36+side*v*.36+up*3.55,.045,'iron',n=6)
   b.tube(base+up*3.55,base+up*3.85,.55,'iron',.08,n=4)
  elif kind=='kiosk':
   b.box(base+up*1.2,(2.2,1.6,2.4),'white',basis);b.box(base+normal*.81+up*1.65,(1.45,.03,.6),'glass',basis);b.tube(base+up*2.4,base+up*3.0,1.6,'concrete',0,n=4)
  elif kind=='bike_dock':
   width=ob.get('dimensions',[1,12,1])[1]
   for j in range(max(4,round(width/.65))):
    c=base+ax*(j*.65-width/2);b.box(c+up*.4,(.18,.25,.8),'steel',basis);b.box(c+up*.85,(.20,.28,.12),'glass',basis)
  parent=b.finish({'evidence':ob['evidence'],'confidence':ob['confidence'],'kind':kind,'source_id':ob.get('source_candidate',ob.get('annotation_instance','image-review'))});parent['spec_path']=spec_path;parent['lidar_points']=ob.get('point_count',0)
  if kind=='alarm':text(ob['id']+'_label','FIRE',base+normal*.17+up*1.8,.1,normal=normal)
  if kind=='parking_sign':text(ob['id']+'_label','P',base+normal*.03+up*(h-.55),.35,'iron',normal)
 roadmesh=bpy.data.objects['Metric_ground_and_road_asphalt'];errors=[abs(v.co.z-ground(v.co.x,v.co.y)) for i,v in enumerate(roadmesh.data.vertices) if i in [1,3,5,7]]
 # On the measured ground this one sloped slab cannot follow the surface; apply_static_v003 rebuilds the road on it.
 log('static','apply_complete',producer=__file__,roots=len(s['objects']),mesh_objects=len(coll.objects),spec=spec_path,road_top_max_ground_error_m=None if G.measured else max(errors),ground=G.source,curb_fits=s['road']['curb_fits'])
 assert G.measured or max(errors)<1e-5,errors
 return s

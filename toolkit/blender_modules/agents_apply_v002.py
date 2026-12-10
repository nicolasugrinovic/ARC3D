"""Context-independent Blender5 vehicle builder using metric derived specifications."""
import json,pathlib,math
import bpy,bmesh,numpy as np
from mathutils import Vector

class Geometry:
 def __init__(self):self.v=[];self.f=[];self.c=[]
 def add(self,v,f,color):
  start=len(self.v);self.v.extend(v);self.f.extend([[start+i for i in face] for face in f]);self.c.extend([color]*len(v))
 def box(self,loc,size,color,bevel=.02):
  bm=bmesh.new();bmesh.ops.create_cube(bm,size=1);bmesh.ops.scale(bm,vec=Vector(size),verts=list(bm.verts))
  if bevel:bmesh.ops.bevel(bm,geom=list(bm.edges),offset=bevel,segments=2,affect='EDGES')
  bm.verts.index_update();self.add([tuple(v.co+Vector(loc)) for v in bm.verts],[[v.index for v in f.verts] for f in bm.faces],color);bm.free()
 def rod(self,a,b,r,color,n=10):
  a=np.array(a);b=np.array(b);z=(b-a)/max(np.linalg.norm(b-a),1e-6);u=np.cross(z,[0,0,1] if abs(z[2])<.9 else [1,0,0]);u/=max(np.linalg.norm(u),1e-6);v=np.cross(z,u);pts=[p+r*(math.cos(i*math.tau/n)*u+math.sin(i*math.tau/n)*v) for p in [a,b] for i in range(n)];faces=[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]+[list(range(n-1,-1,-1)),list(range(n,n*2))];self.add(pts,faces,color)
 def wheel(self,x,y,z,r,width,tire,rim):
  n,m=32,8;pts=[]
  for i in range(n):
   a=math.tau*i/n
   for j in range(m):
    b=math.tau*j/m;rr=r*(.82+.18*math.cos(b));pts.append((x+rr*math.cos(a),y+width*.5*math.sin(b),z+rr*math.sin(a)))
  faces=[[i*m+j,((i+1)%n)*m+j,((i+1)%n)*m+(j+1)%m,i*m+(j+1)%m] for i in range(n) for j in range(m)];self.add(pts,faces,tire);self.rod((x,y-width/2,z),(x,y+width/2,z),r*.25,rim)
  for i in range(6):
   a=math.tau*i/6;self.rod((x,y,z),(x+r*.75*math.cos(a),y,z+r*.75*math.sin(a)),r*.035,rim,8)

def fallback(s):
 g=Geometry();l,w,h=s['dimensions_lwh_m'];style=s['procedural_style'];paint=s['body_color'];tire=[.025,.025,.03,1];glass=[.09,.15,.19,1];rim=[.55,.57,.59,1];lamp=[.9,.92,.82,1];red=[.6,.025,.02,1]
 if style in ['bicycle','motorcycle']:
  r=h*.29;back=(-l*.31,0,r);front=(l*.31,0,r);seat=(-l*.08,0,h*.75);crank=(-l*.03,0,r*.7);head=(l*.21,0,h*.78)
  for x in [back[0],front[0]]:g.wheel(x,0,r,r,w*.30,tire,rim)
  for a,b in [(back,seat),(seat,crank),(crank,back),(crank,head),(seat,head),(head,front)]:g.rod(a,b,.025 if style=='bicycle' else .05,paint)
  g.box((seat[0],0,h*.8),(l*.16,w*.4,.07),tire,.02);g.rod((head[0],-w/2,h*.91),(head[0],w/2,h*.91),.025,rim)
  if style=='motorcycle':g.box((0,0,r*1.45),(l*.35,w*.65,h*.25),rim,.07);g.box((0,0,h*.69),(l*.34,w*.63,h*.22),paint,.07)
 else:
  r=h*.195;g.box((0,0,h*.35),(l,w*.96,h*.34),paint,.12);g.box((-l*.06,0,h*.72),(l*.57,w*.89,h*.46),paint,.14);g.box((l*.34,0,h*.53),(l*.27,w*.94,h*.13),paint,.06)
  for y in [-w*.452,w*.452]:
   for x in [-l*.20,l*.065]:g.box((x,y,h*.76),(l*.23,.017,h*.27),glass,.006)
   for x in [-l*.22,l*.12]:g.box((x,y*1.07,h*.54),(l*.07,.026,.025),rim,.006)
  g.box((l*.23,0,h*.76),(.028,w*.78,h*.30),glass,.008);g.box((-l*.355,0,h*.75),(.028,w*.76,h*.25),glass,.008)
  for x in [-l*.31,l*.31]:
   for y in [-w*.46,w*.46]:g.wheel(x,y,r,r,w*.16,tire,rim)
  for x,c in [(l*.501,lamp),(-l*.501,red)]:
   for y in [-w*.33,w*.33]:g.box((x,y,h*.43),(.035,w*.20,h*.10),c,.01)
  g.box((l*.505,0,h*.3),(.03,w*.45,h*.13),tire,.008)
 v=np.array(g.v);lo=v.min(axis=0);hi=v.max(axis=0);v=(v-(lo+hi)/2)*np.array([l,w,h])/np.maximum(hi-lo,.001);v[:,2]+=h/2;return v,g.f,np.array(g.c,dtype=np.float32)

def curves(action):
 if hasattr(action,'fcurves'):yield from action.fcurves
 for layer in getattr(action,'layers',[]):
  for strip in layer.strips:
   for bag in getattr(strip,'channelbags',[]):yield from bag.fcurves

def vertex_material():
 name='SAM3D and procedural vehicle colors';m=bpy.data.materials.get(name)
 if m:return m
 m=bpy.data.materials.new(name);m.use_nodes=True;bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Metallic'].default_value=.25;bs.inputs['Roughness'].default_value=.38;node=m.node_tree.nodes.new('ShaderNodeAttribute');node.attribute_name='Col';m.node_tree.links.new(node.outputs['Color'],bs.inputs['Base Color']);return m

def apply(project):
 P=pathlib.Path(project);spec=json.loads((P/'derived/agents/vehicle_specs_v002.json').read_text());cams=json.loads((P/'derived/cameras/camera_specs_v001.json').read_text());world=json.loads((P/'derived/geometry/world_v001.json').read_text());plane=np.array(world['ground_plane_z_from_local_xy']);from hdd_runtime_environment import ground_model;G=ground_model(P,world);gz=(lambda x,y:G.z(x,y)) if G.measured else (lambda x,y:float(np.r_[x,y,1]@plane));t0=cams['t0_us'];fps=cams['fps'];col=bpy.data.collections.new('Vehicles and parked bicycles');bpy.context.scene.collection.children.link(col);material=vertex_material();made=[]
 for s in spec['vehicles']:
  if s.get('metric_mesh_path'):
   data=np.load(P/s['metric_mesh_path']);vertices=data['vertices'];faces=data['faces'];colors=data['colors'].astype(np.float32)/255
  else:vertices,faces,colors=fallback(s)
  mesh=bpy.data.meshes.new(s['object_name']+'_mesh');mesh.from_pydata(vertices.tolist(),[],faces.tolist() if hasattr(faces,'tolist') else faces);mesh.update();o=bpy.data.objects.new(s['object_name'],mesh);col.objects.link(o);mesh.materials.append(material);attr=mesh.color_attributes.new(name='Col',type='BYTE_COLOR',domain='POINT');attr.data.foreach_set('color_srgb',colors.ravel())
  for poly in mesh.polygons:poly.use_smooth=True
  for k in ['instance_token','asset_source','category','review_reason']:o[k]=s[k]
  o['evidence']=s['confidence'];o['support_model']=spec['support_model'];poses=s['poses']
  if s['static']:
   p=poses[len(poses)//2];o.location=p['location'];o.location.z=gz(o.location.x,o.location.y);o.rotation_euler=(0,0,p['yaw'])
  else:
   yaw_values=np.unwrap([p['yaw'] for p in poses])
   for p,yaw in zip(poses,yaw_values):
    frame=1+(p['timestamp_us']-t0)*fps/1e6;loc=p['location'];o.location=(loc[0],loc[1],gz(loc[0],loc[1]));o.rotation_euler=(0,0,float(yaw));o.keyframe_insert('location',frame=frame);o.keyframe_insert('rotation_euler',frame=frame)
   if o.animation_data and o.animation_data.action:
    for fc in curves(o.animation_data.action):
     for kp in fc.keyframe_points:kp.interpolation='LINEAR'
  made.append(o.name)
 print('AGENTS_APPLY',len(made));return made

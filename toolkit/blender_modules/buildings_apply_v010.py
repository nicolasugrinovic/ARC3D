"""Polygon footprints (feature footprint_polygons): a building whose spec has footprint_xy is built on that polygon, in
one stage: its core and roof slab extruded from the polygon (inset as the box's are), a facade along every edge in place
of the box's three side facades (the front edge is the spec's front, with its bays, style and entry; the edge at the far
end takes the `end` wall colour, the one at front_start_xy `start`, the others `back`), the roof fixtures only where
they fall inside it. Buildings without footprint_xy are built exactly as buildings_apply_v009 builds them; the other
modules' details stay in the front's frame."""
from mathutils import Vector
import buildings_apply_v009 as previous
base=previous.base
inner_facade=base.facade
inner_box=base.MeshBatch.box
inner_building=previous.refined_building
current={}
polygon_stats=[]

def local_polygon(spec):
 o=Vector(spec['front_start_xy']);t=Vector(spec['front_tangent_xy']);n=Vector(spec['inward_xy'])
 return [((Vector(p)-o).dot(t),(Vector(p)-o).dot(n)) for p in spec['footprint_xy']]

def inset(poly,d):
 """The polygon with every edge moved d inward (miter corners); its edges keep their order."""
 n=len(poly);area=sum(poly[i][0]*poly[(i+1)%n][1]-poly[(i+1)%n][0]*poly[i][1] for i in range(n))/2;sign=1 if area>0 else -1;lines=[]
 for i in range(n):
  a=Vector(poly[i]);b=Vector(poly[(i+1)%n]);e=(b-a).normalized();inward=Vector((-e.y,e.x))*sign;lines.append((a+inward*d,e))
 out=[]
 for i in range(n):
  (p,e),(q,f)=lines[i-1],lines[i];den=e.x*f.y-e.y*f.x
  if abs(den)<1e-9:out.append(tuple(q));continue
  s=((q.x-p.x)*f.y-(q.y-p.y)*f.x)/den;out.append(tuple(p+e*s))
 return out

def prism(batch,poly,z0,z1,mat):
 n=len(poly);area=sum(poly[i][0]*poly[(i+1)%n][1]-poly[(i+1)%n][0]*poly[i][1] for i in range(n))
 ring=poly if area>0 else poly[::-1]
 batch.poly([(x,y,z0) for x,y in ring[::-1]],mat);batch.poly([(x,y,z1) for x,y in ring],mat)
 for i in range(n):
  (ax,ay),(bx,by)=ring[i],ring[(i+1)%n];batch.poly([(ax,ay,z0),(bx,by,z0),(bx,by,z1),(ax,ay,z1)],mat)

def inside(poly,x,y):
 n=len(poly);c=False
 for i in range(n):
  (ax,ay),(bx,by)=poly[i],poly[(i+1)%n]
  if (ay>y)!=(by>y) and x<(bx-ax)*(y-ay)/(by-ay)+ax:c=not c
 return c

def edge_facades(batch,names,height,floors,style,arched):
 poly=current['poly'];n=len(poly);cx=sum(p[0] for p in poly)/n;cy=sum(p[1] for p in poly)/n
 role={1:'end',n-1:'start'}
 for i in range(1,n):
  if role.get(i,'back') not in names:continue
  a=Vector(poly[i]);b=Vector(poly[(i+1)%n]);length=(b-a).length
  if length<.5:continue
  u=(b-a)/length;v=Vector((-u.y,u.x))
  if v.dot(Vector((cx,cy))-a)<0:v=-v
  inner_facade(batch,(a.x,a.y),(u.x,u.y),(v.x,v.y),length,height,floors,max(3,round(length/4)),style,arched);current['edges']+=1

def polygon_facade(batch,origin,u,v,width,height,floors,bays,style,arched=False,entry=None):
 if current.get('poly'):
  w,d=current['w'],current['d'];side={((w,d),(-1,0)):'back',((0,d),(0,-1)):'start',((w,0),(0,1)):'end'}.get((tuple(origin),tuple(u)))
  if side:return edge_facades(batch,{side},height,floors,style,arched)
 return inner_facade(batch,origin,u,v,width,height,floors,bays,style,arched,entry)
base.facade=polygon_facade

def polygon_box(batch,x,y,z,dx,dy,dz,mat=0):
 if current.get('poly') and batch.name.endswith('_architecture'):
  w,d,h=current['w'],current['d'],current['h']
  if (x,y,z,dx,dy,dz,mat)==(.32,.32,0,w-.64,d-.64,h-.18,0):return prism(batch,inset(current['poly'],.32),0,h-.18,0)
  if (x,y,z,dx,dy,dz,mat)==(.2,.2,h-.18,w-.4,d-.4,.18,4):return prism(batch,inset(current['poly'],.2),h-.18,h,4)
  if abs(z-h)<1e-7 or abs(z-h-.85)<1e-7:
   if not inside(current['poly'],x+dx/2,y+dy/2):return
 return inner_box(batch,x,y,z,dx,dy,dz,mat)
base.MeshBatch.box=polygon_box

def refined_building(spec,collection):
 global current
 current={'poly':local_polygon(spec),'w':spec['width_m'],'d':spec['depth_m'],'h':spec['height_m'],'edges':0} if spec.get('footprint_xy') else {}
 try:
  ob=inner_building(spec,collection)
 finally:
  if current:polygon_stats.append({'id':spec['id'],'corners':len(current['poly']),'side_facades':current['edges']})
  current={}
 return ob

def apply(project,inventory_path='derived/buildings/building_inventory_v010.json'):
 from hdd_runtime_environment import log
 previous.refined_building=refined_building  # v009's apply builds through this module's polygon-aware builder
 try:
  result=previous.apply(project,inventory_path)
 finally:
  previous.refined_building=inner_building
 result['polygon_footprints']=polygon_stats;log('buildings','polygon_footprints_applied',producer=__file__,polygons=polygon_stats);return result

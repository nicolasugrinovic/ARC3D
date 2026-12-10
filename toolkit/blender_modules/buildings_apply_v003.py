"""Locale-safe material lookup and preview-refined architectural landmarks."""
import math
import bpy
import buildings_apply_v002 as previous
base=previous.base

def simple_material(name,color,rough=.6,metal=0):
    mat=bpy.data.materials.new(name);mat.diffuse_color=(*color,1);mat.use_nodes=True;bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;return mat
def brick_material(name,color):
    mat=simple_material(name,color,.88);nodes=mat.node_tree.nodes;links=mat.node_tree.links;bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');coord=nodes.new('ShaderNodeTexCoord');brick=nodes.new('ShaderNodeTexBrick');brick.inputs['Color1'].default_value=(*[v*.87 for v in color],1);brick.inputs['Color2'].default_value=(*[min(1,v*1.12) for v in color],1);brick.inputs['Mortar'].default_value=(*[v*.75 for v in color],1);brick.inputs['Scale'].default_value=1;brick.inputs['Mortar Size'].default_value=.008;brick.inputs['Brick Width'].default_value=.23;brick.inputs['Row Height'].default_value=.072;separate=nodes.new('ShaderNodeSeparateXYZ');combine=nodes.new('ShaderNodeCombineXYZ');links.new(coord.outputs['Object'],separate.inputs[0]);links.new(separate.outputs['X'],combine.inputs['X']);links.new(separate.outputs['Z'],combine.inputs['Y']);links.new(separate.outputs['Y'],combine.inputs['Z']);links.new(combine.outputs[0],brick.inputs['Vector']);links.new(brick.outputs['Color'],bs.inputs['Base Color']);return mat
base.simple_material=simple_material;base.brick_material=brick_material
original=previous.refined_building
def refined_building(spec,collection):
    obj=original(spec,collection);batch=base.MeshBatch(spec['id']+'_landmark_details',(*spec['front_start_xy'],spec['base_z']),spec['front_tangent_xy'],spec['inward_xy'],collection,list(obj.data.materials))
    if spec['style']=='terminal_white':
        h=spec['height_m']
        for tower in spec['roof_towers']:
            cx=tower['x'];cy=tower['y'];r=tower['radius'];height=tower['height'];segments=24
            for k in range(segments):
                a=2*math.pi*k/segments;b=2*math.pi*(k+1)/segments
                # Curved solid tower, a beveled crown, and real vertical ribs.
                for z0,z1,r0,r1 in [(h,h+height-2,r,r),(h+height-2,h+height,r,r*.77)]:batch.poly([(cx+r0*math.cos(a),cy+r0*math.sin(a),z0),(cx+r0*math.cos(b),cy+r0*math.sin(b),z0),(cx+r1*math.cos(b),cy+r1*math.sin(b),z1),(cx+r1*math.cos(a),cy+r1*math.sin(a),z1)],1)
            batch.poly([(cx+r*.77*math.cos(2*math.pi*k/segments),cy+r*.77*math.sin(2*math.pi*k/segments),h+height) for k in range(segments)],1)
        batch.box(0,-.2,h-1.0,spec['width_m'],.5,.55,1)
    annex=spec.get('annex')
    if annex:
        x,y,z=annex['origin'];w,d,h=annex['size']
        # Visible street-facing return is glazed as in the calibrated FRONT_LEFT view.
        for j in range(3):
            xx=x+w*j/3;batch.box(xx+.15,y-.055,z+.18,w/3-.30,.06,h-.42,2);batch.box(xx,y-.14,z,.20,.30,h,6)
            batch.box(xx,y-.16,z+h*.52,w/3,.30,.25,7)
        batch.box(x-.15,y-.20,z+h-.25,w+.30,.50,.75,6)
    if batch.faces:batch.finish(spec['id'])
    return obj
previous.refined_building=refined_building
def apply(project):return previous.apply(project)

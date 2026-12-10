"""Export a self-contained GLB with source-clock alignment and color/track audits."""
import json, math, pathlib, struct

def rig(p):
    """Every camera the scene replays from: derived/cameras/camera_rig_v001.json when some cameras have no photos
    (toolkit.ingest), else the camera specs."""
    r=pathlib.Path(p)/'derived/cameras/camera_rig_v001.json'
    return json.loads((r if r.is_file() else pathlib.Path(p)/'derived/cameras/camera_specs_v001.json').read_text())


def _curves(action):
    if hasattr(action, 'fcurves'):
        return list(action.fcurves)
    return [fc for layer in action.layers for strip in layer.strips
            for bag in strip.channelbags for fc in bag.fcurves]


def _read_glb(path):
    raw=path.read_bytes()
    magic, version, length=struct.unpack_from('<4sII',raw)
    if magic!=b'glTF' or version!=2 or length!=len(raw):
        raise ValueError('Invalid GLB header')
    offset=12; chunks={}
    while offset<len(raw):
        size,kind=struct.unpack_from('<I4s',raw,offset);offset+=8
        if kind in chunks:raise ValueError('Repeated GLB chunk')
        chunks[kind]=raw[offset:offset+size];offset+=size
    return json.loads(chunks[b'JSON']),bytearray(chunks[b'BIN\0'])


def _accessor(doc, binary, index):
    a=doc['accessors'][index]
    if a.get('sparse'):raise ValueError('Sparse accessors are not supported by this audit')
    view=doc['bufferViews'][a['bufferView']]
    if view.get('buffer',0)!=0:raise ValueError('External buffer in GLB')
    formats={5120:('b',1),5121:('B',1),5122:('h',2),5123:('H',2),5125:('I',4),5126:('f',4)}
    widths={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
    fmt,size=formats[a['componentType']];width=widths[a['type']]
    start=view.get('byteOffset',0)+a.get('byteOffset',0);stride=view.get('byteStride',size*width)
    values=[struct.unpack_from('<'+fmt*width,binary,start+i*stride) for i in range(a['count'])]
    return a,values,start,stride


def _write_glb(path,doc,binary):
    encoded=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode('utf8')
    encoded+=b' '*((-len(encoded))%4);binary+=b'\0'*((-len(binary))%4)
    total=12+8+len(encoded)+8+len(binary)
    with path.open('xb') as f:
        f.write(struct.pack('<4sII',b'glTF',2,total))
        f.write(struct.pack('<I4s',len(encoded),b'JSON'));f.write(encoded)
        f.write(struct.pack('<I4s',len(binary),b'BIN\0'));f.write(binary)


def export(project,version='v002'):
    import bpy
    from hdd_runtime_environment import log,SCENE_ID
    p=pathlib.Path(project);out=p/'outputs/exports';out.mkdir(parents=True,exist_ok=True)
    dst=out/f'{SCENE_ID}_{version}.glb';raw=out/f'{SCENE_ID}_{version}_native_frame_clock.glb'
    reportfile=p/'outputs/validation'/f'glb_structure_{version}.json'
    assert not any(x.exists() for x in [dst,raw,reportfile]),'Versioned export already exists'
    scene=bpy.context.scene;cameras=rig(p)
    if scene.render.fps!=cameras['fps'] or abs(scene.render.fps_base-1)>1e-8:
        raise ValueError('Unexpected Blender/source frame rate')
    # Scene keys use 1 + seconds*fps. Native glTF uses frame/fps, hence this one
    # common offset. Per-action "slide to zero" would erase camera exposure offsets.
    offset_seconds=1.0/cameras['fps'];expected={}
    for obj in bpy.data.objects:
        if obj.animation_data and obj.animation_data.action:
            frames=sorted(set(float(k.co[0]) for fc in _curves(obj.animation_data.action)
                              for k in fc.keyframe_points
                              if scene.frame_start<=float(k.co[0])<=scene.frame_end))
            if frames:expected[obj.name]=[frames[0]/cameras['fps']-offset_seconds,frames[-1]/cameras['fps']-offset_seconds]
    colored_names={obj.name for obj in bpy.data.objects if obj.type=='MESH' and 'asset_source' in obj}
    props=bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    kwargs=dict(filepath=str(raw),export_format='GLB',export_animations=True,
                export_cameras=True,export_extras=True,export_yup=True)
    optional={'export_force_sampling':False,'export_frame_range':True,'export_lights':False,
              'export_apply':True,'export_animation_mode':'ACTIONS','export_materials':'EXPORT',
              'export_skins':False,'export_morph':False,'export_optimize_animation_size':False,
              'export_anim_slide_to_zero':False,'export_vertex_color':'MATERIAL'}
    for key,value in optional.items():
        if key in props:kwargs[key]=value
    if 'export_vertex_color' not in kwargs:raise RuntimeError('Exporter lacks explicit vertex-color control')
    log('export','glb_export_start',producer=__file__,native_output=raw,final_output=dst,options=kwargs)
    bpy.ops.export_scene.gltf(**kwargs)
    doc,binary=_read_glb(raw);animations=doc.get('animations',[]);nodes=doc.get('nodes',[])
    inputs={sampler['input'] for animation in animations for sampler in animation['samplers']}
    outputs={sampler['output'] for animation in animations for sampler in animation['samplers']}
    if inputs&outputs:raise RuntimeError('Animation input/output share an accessor')
    failures=[];sampler_report=[];target_times={}
    for index in sorted(inputs):
        accessor,values,start,stride=_accessor(doc,binary,index)
        if accessor['componentType']!=5126 or accessor['type']!='SCALAR':raise RuntimeError('Animation time is not scalar float')
        native=[v[0] for v in values];aligned=[v-offset_seconds for v in native]
        if not aligned or not all(math.isfinite(v) for v in aligned):raise RuntimeError('Nonfinite/empty animation input')
        if min(aligned)<-2e-5:raise RuntimeError('Animation precedes source t0')
        aligned=[max(0.,v) for v in aligned]
        if any(b<=a for a,b in zip(aligned,aligned[1:])):raise RuntimeError('Animation inputs are not strictly increasing')
        for i,value in enumerate(aligned):struct.pack_into('<f',binary,start+i*stride,value)
        accessor['min']=[min(aligned)];accessor['max']=[max(aligned)]
        sampler_report.append({'accessor':index,'keys':len(aligned),'native_span_s':[native[0],native[-1]],'source_aligned_span_s':[aligned[0],aligned[-1]]})
    for animation in animations:
        for channel in animation['channels']:
            target=channel['target'];name=nodes[target['node']].get('name',str(target['node']))
            sampler=animation['samplers'][channel['sampler']];_,values,_,_=_accessor(doc,binary,sampler['input'])
            times=[v[0] for v in values];target_times.setdefault(name,[]).append({'path':target['path'],'first_s':times[0],'last_s':times[-1],'keys':len(times),'interpolation':sampler.get('interpolation','LINEAR')})
    for name,span in expected.items():
        tracks=target_times.get(name,[])
        if not tracks:failures.append({'object':name,'error':'Missing active object animation'});continue
        exported=[min(t['first_s'] for t in tracks),max(t['last_s'] for t in tracks)]
        if max(abs(a-b) for a,b in zip(exported,span))>2e-4:failures.append({'object':name,'error':'Animation span mismatch','expected_s':span,'actual_s':exported})
    camera_spans={}
    for name,spec in cameras['cameras'].items():
        matches=[n for n in nodes if n.get('name')==name and 'camera' in n]
        if len(matches)!=1:failures.append({'object':name,'error':'Missing/ambiguous exported camera'})
        expected_times=[frame['time_s'] for frame in spec['frames']];tracks=target_times.get(name,[])
        camera_spans[name]={'expected_s':[expected_times[0],expected_times[-1]],'tracks':tracks}
        for track in tracks:
            if max(abs(track['first_s']-expected_times[0]),abs(track['last_s']-expected_times[-1]))>2e-4:
                failures.append({'object':name,'error':'Camera/source clock mismatch','track':track})
        if matches:
            camera_extra=doc['cameras'][matches[0]['camera']].get('extras',{});extra={**camera_extra,**matches[0].get('extras',{})}
            if not all(key in extra for key in ['source_intrinsics','source_width','source_height']):failures.append({'object':name,'error':'Missing calibrated projection extras'})
    color_report=[]
    for name in sorted(colored_names):
        matches=[n for n in nodes if n.get('name')==name and 'mesh' in n]
        if len(matches)!=1:failures.append({'object':name,'error':'Missing/ambiguous vehicle mesh'});continue
        for index,primitive in enumerate(doc['meshes'][matches[0]['mesh']]['primitives']):
            attributes=primitive['attributes'];entry={'object':name,'primitive':index,'has_COLOR_0':'COLOR_0' in attributes}
            if 'COLOR_0' not in attributes:failures.append({'object':name,'primitive':index,'error':'Missing COLOR_0'})
            else:
                a,values,_,_=_accessor(doc,binary,attributes['COLOR_0']);position=doc['accessors'][attributes['POSITION']]
                entry.update(count=a['count'],component_type=a['componentType'],normalized=a.get('normalized',False),rgb_range=[[min(v[c] for v in values),max(v[c] for v in values)] for c in range(3)])
                if a['count']!=position['count']:failures.append({'object':name,'primitive':index,'error':'Color/position count mismatch'})
                if not all(math.isfinite(v) for value in values for v in value):failures.append({'object':name,'primitive':index,'error':'Nonfinite vertex color'})
            material=doc.get('materials',[])[primitive['material']] if 'material' in primitive else {}
            entry['base_color_factor']=material.get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1]);color_report.append(entry)
    doc.setdefault('extras',{})['source_clock_alignment']={'t0_us':str(cameras['t0_us']),'native_seconds_subtracted':offset_seconds,'method':'one shared shift across every animation input; asynchronous exposure offsets preserved'}
    report={'producer':__file__,'output':str(dst),'native_export':str(raw),'global_animation_time_offset_subtracted_s':offset_seconds,
            'meshes':len(doc.get('meshes',[])),'nodes':len(nodes),'cameras':len(doc.get('cameras',[])),
            'animations':len(animations),'animation_channels':sum(len(a.get('channels',[])) for a in animations),
            'animation_inputs':sampler_report,'active_animated_object_spans':expected,'camera_spans':camera_spans,
            'vehicle_color_primitives':color_report,'colored_vehicle_objects_expected':len(colored_names),'failures':failures,
            'passed':not failures,'scope':'GLB structure, source clock spans, camera extras and vehicle COLOR_0 presence; visual appearance requires viewer review.'}
    if not failures:
        _write_glb(dst,doc,binary);report['bytes']=dst.stat().st_size
    reportfile.parent.mkdir(parents=True,exist_ok=True)
    with reportfile.open('x') as f:json.dump(report,f,indent=2)
    log('export','glb_export_audit_complete',producer=__file__,output=dst,report=reportfile,passed=not failures,failures=failures)
    if failures:raise RuntimeError('GLB export audit failed; inspect '+str(reportfile))
    return report

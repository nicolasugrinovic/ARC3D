"""Native-resolution VFR videos and the two-row comparison (a column per camera of the rig, source above render), exact
source timestamps. A camera without photos gets a "no photo" tile above its renders."""
import argparse, json, pathlib, subprocess
from PIL import Image, ImageDraw, ImageFont
from assemble_videos_v003 import ffconcat
from hdd_runtime_environment import configure, log, PROJECT  # run folder from the launcher

def rig(p):
    """Every camera the scene replays from: derived/cameras/camera_rig_v001.json when some cameras have no photos
    (toolkit.ingest), else the camera specs."""
    r=pathlib.Path(p)/'derived/cameras/camera_rig_v001.json'
    return json.loads((r if r.is_file() else pathlib.Path(p)/'derived/cameras/camera_specs_v001.json').read_text())
# the six-view's columns, left to right; other cameras follow in camera_order
COLUMNS=('CAM_BACK_LEFT','CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_RIGHT','CAM_BACK')

def no_photo(width, height, font):
    """The source tile of a camera without photos: the render below it is a view no photo shows."""
    tile=Image.new('RGB',(width,height),(38,42,48)); d=ImageDraw.Draw(tile); text='no photo: rendered from the scene'
    box=d.textbbox((0,0),text,font=font); d.text(((width-box[2])//2,(height-box[3])//2),text,fill=(150,156,164),font=font); return tile

def passthrough():
    """Keep every frame at its own timestamp: `-vsync 0` on ffmpeg 4.2 (which has no -fps_mode), `-fps_mode
    passthrough` from ffmpeg 5.1, which deprecated -vsync (later versions removed it)."""
    import re
    m=re.search(r'ffmpeg version n?(\d+)\.(\d+)',subprocess.run(['ffmpeg','-version'],capture_output=True,text=True).stdout)
    return ['-fps_mode','passthrough'] if m and (int(m[1]),int(m[2]))>=(5,1) else ['-vsync','0']

def encode(p, concat, output):
    assert not output.exists(), output
    durations=[float(line.split()[1]) for line in concat.read_text().splitlines() if line.startswith('duration ')]
    times=[0]
    for d in durations:times.append(times[-1]+round(d*1000000))
    expression='+'.join(f'{t}*eq(N,{i})' for i,t in enumerate(times))
    command=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-safe','0','-f','concat','-i',str(concat),'-an','-vf',"settb=1/1000000,setpts='"+expression+"'",'-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-bf','0',*passthrough(),'-enc_time_base','1:1000000','-video_track_timescale','1000000','-movflags','+faststart','-n',str(output)]
    log('video','encode_start',producer=__file__,command=command); subprocess.run(command,check=True)
    result=subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,duration,time_base','-show_entries','frame=best_effort_timestamp_time','-select_streams','v:0','-of','json',str(output)],check=True,capture_output=True,text=True)
    probe=json.loads(result.stdout); actual=[float(f['best_effort_timestamp_time']) for f in probe.get('frames',[]) if 'best_effort_timestamp_time' in f]; expected=[t/1e6 for t in times[:-1]]
    # ffmpeg 4.2 marks the final duplicate packet discard: its PTS sets the exact
    # preceding source frame duration, and all unique source frames remain visible.
    assert len(actual) in (len(expected),len(expected)+1),(len(actual),len(expected))
    max_error=max(abs(a-b) for a,b in zip(actual,expected)); assert max_error<2e-6,max_error
    probe['timestamp_validation']={'max_error_s':max_error,'decoded_source_frames':len(expected),'decoded_total_frames':len(actual),'terminal_timing_sentinel_packet':True}
    log('video','encode_complete',producer=__file__,output=str(output),streams=probe.get('streams'),timing=probe['timestamp_validation']); return probe

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--render-version',default='render_v001'); ap.add_argument('--version',default='v001'); ap.add_argument('--tile-width',type=int,default=800); args=ap.parse_args()
    configure(); p=PROJECT; specs=rig(p); order=specs['camera_order']; columns=[c for c in COLUMNS if c in order]+[c for c in order if c not in COLUMNS]; video=p/'outputs/videos'/args.version; video.mkdir(parents=True,exist_ok=False); lists=p/'runtime'/('video_lists_'+args.version); lists.mkdir(exist_ok=False); grid=p/'outputs/comparisons'/('six_view_'+args.version); grid.mkdir(parents=True,exist_ok=False)
    report={'producer':__file__,'comparison_order':columns,'render_version':args.render_version,'videos':{},'terminal_dwell_s':.5,'scope':'Each source/render pair shares its exact camera timestamp; columns grouped by nuScenes sample token. Terminal duplicate packet defines final 0.5s image dwell and may be marked discard by ffmpeg MP4 muxer.'}; paths={}
    for ch in order:
        c=specs['cameras'][ch]; files=[p/'outputs/frames'/args.render_version/ch/f"frame_{r['index']:04d}.png" for r in c['frames']]; assert all(x.is_file() for x in files),ch; paths[ch]=files; times=[r['time_s'] for r in c['frames']]; concat=lists/(ch+'.ffconcat'); ffconcat(concat,files,times,.5); probe=encode(p,concat,video/(ch+'_'+args.version+'.mp4'))
        report['videos'][ch]={'source_frames':len(times),'time_origin_us':c['frames'][0]['timestamp_us'],'timing':probe['timestamp_validation'],'stream':probe['streams'][0]}
    anchor_cam=specs['cameras']['CAM_FRONT' if 'CAM_FRONT' in specs['cameras'] else columns[0]]; width=args.tile_width; height=round(width*anchor_cam['height']/anchor_cam['width'])  # the photos' shape (nuScenes 900/1600)
    label=28; font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17); front=anchor_cam['frames']; grids=[]; max_sensor_offset=0
    for i,anchor in enumerate(front):
        canvas=Image.new('RGB',(len(columns)*width,2*(height+label)),(20,25,30)); draw=ImageDraw.Draw(canvas)
        for col,ch in enumerate(columns):
            c=specs['cameras'][ch]; matching=[r for r in c['frames'] if r['sample_token']==anchor['sample_token']]; assert len(matching)==1; f=matching[0]; max_sensor_offset=max(max_sensor_offset,abs(f['timestamp_us']-anchor['timestamp_us']))
            photo=c.get('photos',True)
            for row,source in enumerate([p/'data'/f['filename'] if photo else None,paths[ch][f['index']]]):
                if source is None:tile=no_photo(width,height,font)
                else:
                    with Image.open(source) as image:tile=image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
                y=row*(height+label); canvas.paste(tile,(col*width,y+label)); draw.text((col*width+8,y+5),(('SOURCE  ' if photo else 'NO PHOTO  ') if row==0 else 'BLENDER  ')+ch.replace('CAM_','')+f"  {f['time_s']:.3f}s",fill=(235,240,245),font=font)
        output=grid/f'comparison_{i:04d}.png'; canvas.save(output); grids.append(output)
    concat=lists/'six_view.ffconcat'; times=[f['time_s'] for f in front]; ffconcat(concat,grids,times,.5); probe=encode(p,concat,video/('six_view_comparison_'+args.version+'.mp4')); report['comparison']={'width':len(columns)*width,'height':2*(height+label),'columns':len(columns),'rows':2,'source_on_top':True,'cameras_without_photos':[c for c in columns if not specs['cameras'][c].get('photos',True)],'max_sensor_exposure_offset_from_front_s':max_sensor_offset/1e6,'timing':probe['timestamp_validation'],'stream':probe['streams'][0]}
    with (video/'video_validation.json').open('x') as f:json.dump(report,f,indent=2)
    log('video','all_videos_complete',producer=__file__,output=str(video),comparison=report['comparison']);print(json.dumps(report,indent=2))
if __name__=='__main__':main()

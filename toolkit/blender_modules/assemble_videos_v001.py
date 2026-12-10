"""Encode exact observed timing and a six-column original/render comparison."""
import argparse, json, pathlib, subprocess
from PIL import Image, ImageDraw, ImageFont
from hdd_runtime_environment import configure, log

def ffconcat(path, files, times, final_dwell):
    # Per-input microsecond timebase avoids concat's default 25 Hz rounding.
    with path.open('x') as f:
        f.write('ffconcat version 1.0\n')
        for i,file in enumerate(files):
            f.write("file '"+str(file).replace("'","'\\''")+"'\noption framerate 1000000\n")
            duration=times[i+1]-times[i] if i+1<len(times) else final_dwell
            f.write(f'duration {duration:.6f}\n')
        f.write("file '"+str(files[-1]).replace("'","'\\''")+"'\noption framerate 1000000\n")

def encode(p, concat, output):
    assert not output.exists(), output
    command=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-safe','0','-f','concat','-i',str(concat),'-an','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-fps_mode','vfr','-enc_time_base','1:1000000','-video_track_timescale','1000000','-movflags','+faststart','-n',str(output)]
    log('video','encode_start',producer=__file__,command=command); subprocess.run(command,check=True)
    result=subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,duration,time_base','-show_entries','frame=best_effort_timestamp_time','-select_streams','v:0','-of','json',str(output)],check=True,capture_output=True,text=True)
    probe=json.loads(result.stdout); log('video','encode_complete',output=str(output),streams=probe.get('streams'))
    return probe

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--render-version',default='render_v001'); ap.add_argument('--version',default='v001'); ap.add_argument('--tile-width',type=int,default=800); args=ap.parse_args()
    configure(); p=pathlib.Path(__file__).resolve().parents[1]; specs=json.loads((p/'derived/cameras/camera_specs_v001.json').read_text()); order=specs['camera_order']
    video=p/'outputs/videos'/args.version; video.mkdir(parents=True,exist_ok=False); lists=p/'derived/cameras'/('video_lists_'+args.version); lists.mkdir(exist_ok=False)
    grid=p/'outputs/comparisons'/('six_view_'+args.version); grid.mkdir(parents=True,exist_ok=False)
    report={'producer':__file__,'comparison_order':order,'render_version':args.render_version,'videos':{},'terminal_dwell_s':.5,'scope':'Each image/render pair shares exact camera timestamp; six columns grouped by nuScenes sample token. Final source image repeated once after 0.5 s to preserve terminal dwell.'}
    paths={}
    for ch in order:
        c=specs['cameras'][ch]; files=[p/'outputs/frames'/args.render_version/ch/f"frame_{r['index']:04d}.png" for r in c['frames']]
        assert all(x.is_file() for x in files),ch
        paths[ch]=files; times=[r['time_s'] for r in c['frames']]; concat=lists/(ch+'.ffconcat'); ffconcat(concat,files,times,.5)
        probe=encode(p,concat,video/(ch+'_'+args.version+'.mp4')); actual=[float(f['best_effort_timestamp_time']) for f in probe.get('frames',[]) if 'best_effort_timestamp_time' in f]; expected=[t-times[0] for t in times]+[times[-1]-times[0]+.5]
        assert len(actual)==len(expected),(ch,len(actual),len(expected))
        max_error=max(abs(a-b) for a,b in zip(actual,expected)); assert max_error<2e-6,(ch,max_error)
        report['videos'][ch]={'source_frames':len(times),'encoded_frames':len(actual),'time_origin_us':c['frames'][0]['timestamp_us'],'max_timestamp_error_s':max_error,'stream':probe['streams'][0]}
    width=args.tile_width; height=round(width*900/1600); label=28; font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    front=specs['cameras']['CAM_FRONT']['frames']; grids=[]; max_sensor_offset=0
    for i,anchor in enumerate(front):
        canvas=Image.new('RGB',(6*width,2*(height+label)),(20,25,30)); draw=ImageDraw.Draw(canvas)
        for col,ch in enumerate(order):
            c=specs['cameras'][ch]; matching=[r for r in c['frames'] if r['sample_token']==anchor['sample_token']]; assert len(matching)==1
            f=matching[0]; max_sensor_offset=max(max_sensor_offset,abs(f['timestamp_us']-anchor['timestamp_us']))
            for row,source in enumerate([p/'data'/f['filename'],paths[ch][f['index']]]):
                with Image.open(source) as image: tile=image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
                y=row*(height+label); canvas.paste(tile,(col*width,y+label)); draw.text((col*width+8,y+5),('SOURCE  ' if row==0 else 'BLENDER  ')+ch.replace('CAM_','')+f"  {f['time_s']:.3f}s",fill=(235,240,245),font=font)
        output=grid/f'comparison_{i:04d}.png'; canvas.save(output); grids.append(output)
    concat=lists/'six_view.ffconcat'; times=[f['time_s'] for f in front]; ffconcat(concat,grids,times,.5); probe=encode(p,concat,video/('six_view_comparison_'+args.version+'.mp4'))
    report['comparison']={'width':6*width,'height':2*(height+label),'columns':6,'rows':2,'source_on_top':True,'max_sensor_exposure_offset_from_front_s':max_sensor_offset/1e6,'stream':probe['streams'][0]}
    with (video/'video_validation.json').open('x') as f:json.dump(report,f,indent=2)
    log('video','all_videos_complete',producer=__file__,output=str(video),comparison=report['comparison']); print(json.dumps(report,indent=2))
if __name__=='__main__':main()

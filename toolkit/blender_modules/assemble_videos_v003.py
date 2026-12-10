"""Exact VFR timestamps on ffmpeg 4.2 via explicit filter PTS, no concat options."""
import json, subprocess
import assemble_videos_v001 as pipeline
from hdd_runtime_environment import log

def ffconcat(path, files, times, final_dwell):
    with path.open('x') as f:
        f.write('ffconcat version 1.0\n')
        for i,file in enumerate(files):
            f.write("file '"+str(file).replace("'","'\\''")+"'\n")
            duration=times[i+1]-times[i] if i+1<len(times) else final_dwell
            f.write(f'duration {duration:.6f}\n')
        f.write("file '"+str(files[-1]).replace("'","'\\''")+"'\n")

def encode(p, concat, output):
    assert not output.exists(), output
    durations=[float(line.split()[1]) for line in concat.read_text().splitlines() if line.startswith('duration ')]
    times=[0]
    for d in durations:times.append(times[-1]+round(d*1000000))
    expression='+'.join(f'{t}*eq(N,{i})' for i,t in enumerate(times))
    command=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-safe','0','-f','concat','-i',str(concat),'-an','-vf',"settb=1/1000000,setpts='"+expression+"'",'-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-vsync','0','-enc_time_base','1:1000000','-video_track_timescale','1000000','-movflags','+faststart','-n',str(output)]
    log('video','encode_start',producer=__file__,command=command); subprocess.run(command,check=True)
    result=subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,duration,time_base','-show_entries','frame=best_effort_timestamp_time','-select_streams','v:0','-of','json',str(output)],check=True,capture_output=True,text=True)
    probe=json.loads(result.stdout); log('video','encode_complete',producer=__file__,output=str(output),streams=probe.get('streams'))
    return probe

if __name__=='__main__':
    log('video','compatibility_correction',producer=__file__,reason='ffmpeg 4.2 rejects concat option and fps_mode. Explicit microsecond settb/setpts with vsync 0 preserves exact source PTS.')
    pipeline.encode=encode; pipeline.ffconcat=ffconcat; pipeline.main()

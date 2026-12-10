"""Resume numerical outline evaluation without overwriting existing overlays."""
import pathlib,json,argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from hdd_runtime_environment import configure,log,PROJECT  # run folder from the launcher
def main():
 ap=argparse.ArgumentParser();ap.add_argument('manifest');ap.add_argument('--output',required=True);a=ap.parse_args();configure();p=PROJECT;manifest=pathlib.Path(a.manifest);data=json.loads(manifest.read_text());out=p/'outputs/validation'/a.output
 if out.exists():print(out);return
 report={'producer':__file__,'source_manifest':str(manifest),'objects':[],'scope':'Visible projected mesh outlines compared with permitted source SAM masks or reviewed polygons. Missing references retain explicit unmeasured status.'}
 for i,item in enumerate(data['records']):
  row=dict(item)
  if item['status']!='rendered':report['objects'].append(row);continue
  pred_image=Image.open(p/item['rendered_mask']).convert('L');pred=np.array(pred_image)>127
  if item.get('source_mask_path'):
   ref=Image.open(item['source_mask_path']);ref=ref.getchannel('A') if ref.mode=='RGBA' and ref.getchannel('A').getextrema()[0]<255 else ref.convert('L');row['reference_kind']='SAM3D source segmentation; approximate observed outline'
  else:ref=Image.new('L',pred_image.size,0);ImageDraw.Draw(ref).polygon([tuple(x) for x in item['observed_polygon']],fill=255);row['reference_kind']='image-review polygon'
  if ref.size!=pred_image.size:row.update(status='mask_size_mismatch',source_mask_size=ref.size,render_size=pred_image.size);report['objects'].append(row);continue
  observed=np.array(ref)>127;intersection=int((pred&observed).sum());union=int((pred|observed).sum());row.update(status='measured',iou=intersection/union if union else None,intersection_px=intersection,union_px=union,predicted_area_px=int(pred.sum()),observed_area_px=int(observed.sum()));overlay=manifest.parent/f"{i:04d}_{item['object_name']}_overlay.png"
  if not overlay.exists():
   arr=np.asarray(Image.open(p/'data'/item['source_image']).convert('RGB')).copy()
   for mask,color in [(observed,(0,255,80)),(pred,(255,50,220))]:
    image=Image.fromarray(np.uint8(mask)*255);boundary=np.asarray(image.filter(ImageFilter.MaxFilter(3)))!=np.asarray(image.filter(ImageFilter.MinFilter(3)));arr[boundary]=color
   Image.fromarray(arr).save(overlay)
  row['overlay']=str(overlay.relative_to(p));report['objects'].append(row)
 scores=[r['iou'] for r in report['objects'] if r.get('iou') is not None];report['overall']={'measured_objects':len(scores),'mean_iou':float(np.mean(scores)) if scores else None,'min_iou':min(scores) if scores else None,'unmeasured_objects':len(report['objects'])-len(scores)}
 with out.open('x') as f:json.dump(report,f,indent=2)
 log('validation','resumable_outline_metrics_complete',producer=__file__,output=str(out),**report['overall']);print(json.dumps(report['overall']))
if __name__=='__main__':main()

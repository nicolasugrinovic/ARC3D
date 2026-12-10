"""Final static generator with access terrain separated from overlapping support tops."""
import pathlib,json
def apply(project,spec_path='derived/static/static_specs_v010.json'):
 import bpy,apply_static_v007
 from hdd_runtime_environment import log
 s=apply_static_v007.apply(project,spec_path);p=pathlib.Path(project);rows=[]
 for item in s['objects']:
  obj=bpy.data.objects[item['id']];row={'id':item['id'],'source_base_z':item['location'][2]}
  if 'support_z_m' in obj:row.update(status='supported',surface=obj['support_surface'],support_z=obj['support_z_m'],delta_m=obj['support_adjustment_m'],actual_geometry_base_z_before=obj['support_z_m']-obj['support_adjustment_m'],method='extend base profile retaining finial' if item['kind'] in ['lamp','stone_light'] else 'translate complete static object to actual support')
  else:row['status']='unmeasured_support'
  rows.append(row)
 report={'producer':__file__,'spec':spec_path,'terrain':s['mainland_ground'],'rows':rows,'summary':{'supported':sum(r['status']=='supported' for r in rows),'unmeasured':sum(r['status']!='supported' for r in rows),'max_adjustment_m':max((abs(r.get('delta_m',0)) for r in rows),default=0.0)}};out=p/'outputs/validation'/('static_contact_adjustments_v005_'+__import__('os').environ.get('ASTRA_BUILD_VERSION','build')+'.json')
 if not out.exists():
  with out.open('x') as f:json.dump(report,f,indent=2)
 log('static','final_static_support_report',producer=__file__,spec=spec_path,report=str(out),summary=report['summary']);return s

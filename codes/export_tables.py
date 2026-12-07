"""User-readable complete curve tables; no new estimation or interpolation."""
from pathlib import Path
import csv,json
import numpy as np


def export(root):
    folder=Path(root)/'datas/derived/current'
    rows=[json.loads(s) for s in (folder/'sequence_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    fields=['frame','time_s','element','status','track_id','x_m','mode_m','q05_m','q95_m',
            'fuzzy_lower_m','fuzzy_upper_m','fuzzy_width_m','interval_valid','source_frames','prior_used']
    with (folder/'all_curve_points.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        for r in rows:
            for name,lane in r['lanes'].items():
                base={'frame':r['frame'],'time_s':r['time_s'],'element':name,'status':lane['status'],
                      'track_id':str(lane['track_id']),'source_frames':json.dumps(lane.get('source_frames',[])),
                      'prior_used':lane.get('prior_used',False)}
                if not lane['x_m']:
                    w.writerow(base);continue
                for i,x in enumerate(lane['x_m']):
                    q=dict(base,x_m=x)
                    for key in ('mode_m','q05_m','q95_m','fuzzy_lower_m','fuzzy_upper_m'):
                        q[key]=lane.get(key,[])[i] if lane.get(key) else None
                    q['interval_valid']=bool(lane.get('interval_valid_mask',[False]*len(lane['x_m']))[i])
                    q['fuzzy_width_m']=(q['fuzzy_upper_m']-q['fuzzy_lower_m']) if q['interval_valid'] else None
                    w.writerow(q)
    return {'rows':len(rows),'table':str(folder/'all_curve_points.csv')}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args()
    print(json.dumps(export(a.root),ensure_ascii=False))

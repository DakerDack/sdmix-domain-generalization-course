"""Descriptive physical separability; never claims a calibrated gravity reference."""
import numpy as np
from .data import load, select
from .protocol import PUBLIC, proof
from .probes import features
from src.performance_recovery.common import write
from src.performance_recovery.data import load as legacy_load
from src.data.protocol import settings


def angle(a,b):
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/denominator,-1,1)))) if denominator>1e-12 else None


def describe(data,positions,users):
    rows=[]
    for u in users:
        for pos in positions:
            groups={}
            for c,name in enumerate(settings()['labels']):
                ids=np.flatnonzero((data['subject']==u)&(data['y']==c))
                x=data[pos][ids].astype(np.float64);dc=x.mean(2);delta=x-dc[:,:,None]
                groups[name]={'windows':len(ids),'dc_m_s2':dc.mean(0).tolist(),'dc_axis_sd':dc.std(0).tolist(),
                    'dc_unit_centroid':(dc/np.maximum(np.linalg.norm(dc,axis=1,keepdims=True),1e-6)).mean(0).tolist(),
                    'magnitude_mean_m_s2':float(np.linalg.norm(x,axis=1).mean()),
                    'dynamic_rms_m_s2':float(np.sqrt((delta**2).sum(1).mean())),
                    'dynamic_axis_rms':np.sqrt((delta**2).mean((0,2))).tolist()}
            a=groups['sitting'];b=groups['standing'];v=np.array(a['dc_m_s2'])-b['dc_m_s2']
            spread=np.sqrt((np.sum(np.square(a['dc_axis_sd']))+np.sum(np.square(b['dc_axis_sd'])))/2)
            rows.append({'subject':int(u),'position':pos,'classes':groups,'sit_stand':{'dc_angle_degrees':angle(a['dc_m_s2'],b['dc_m_s2']),'dc_distance_m_s2':float(np.linalg.norm(v)),
                'pooled_withinclass_dc_sd':float(spread),'distance_over_within_sd':float(np.linalg.norm(v)/max(spread,1e-9))}})
    return rows


def run():
    pr=proof();data=load();rows=describe(data,['chest','wrist','ankle'],range(101,109));pairs=[]
    for u in range(101,109):
        for c in range(6):
            ids=np.flatnonzero((data['subject']==u)&(data['y']==c))
            for a,b in [('chest','wrist'),('chest','ankle'),('wrist','ankle')]:
                da=data[a][ids].mean(2);db=data[b][ids].mean(2)
                angles=[angle(x,y) for x,y in zip(da,db)]
                pairs.append({'subject':u,'label':settings()['labels'][c],'positions':[a,b],'matched_windows':len(ids),
                    'mean_dc_direction_angle_degrees':float(np.mean([v for v in angles if v is not None])),
                    'mean_dc_difference_m_s2':float(np.linalg.norm(da-db,axis=1).mean())})
    legacy=legacy_load('uci_har');uci={'waist':legacy['X'],'y':legacy['y'],'subject':legacy['subject']}
    write(PUBLIC/'physics.json',{'status':'PASS','provenance':pr,'PAM':rows,'PAM_matched_positions':pairs,'UCI':describe(uci,['waist'],range(1,31)),
         'scope':'descriptive source-only signal summaries, window-mean DC is not true measured gravity; local-frame separability is not transferable anatomical posture; no impossibility proof'})
    print('PHYSICS PASS',len(rows),len(pairs),flush=True)


if __name__=='__main__':run()

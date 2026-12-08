"""Joint finite time support, matched nonoverlap rows; no historical cache writes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.data.preprocess import pam_windows, combine, TRAIN
from src.data.protocol import settings, SourceAccess
from src.performance_recovery.data import POSITIONS, arrays_sha
from src.performance_recovery.common import sha, write
from .protocol import config, ROOT, PUBLIC


def joint_windows(table,subject):
    cfg=settings();out={}
    finite=np.isfinite(table[:,2:]).all(1)
    for j,pos in enumerate(POSITIONS):
        acc=table[:,2+3*j:5+3*j].copy()
        acc[~finite]=np.nan
        windows,_=pam_windows(table[:,0],table[:,1].astype(np.int64),acc,cfg,
            subject=f'pamap2:{subject}',record=f'Protocol/subject{subject}.dat',split=TRAIN)
        out[pos]=windows
    ref=out['chest']
    keys=['source_file','raw_start','raw_stop','filter_start','filter_stop']
    for w in out.values():
        np.testing.assert_array_equal(w.y,ref.y)
        if not w.metadata[keys].equals(ref.metadata[keys]):raise ValueError('Sensor supports differ')
    return out


def select(data,users,cap):
    """Deterministic support-only selection; no amplitudes/predictions inspected."""
    ids=[]
    for u in users:
        for c in range(6):
            candidates=np.flatnonzero((data['subject']==u)&(data['y']==c))
            accepted=[];last=-1
            for i in candidates[np.argsort(data['start'][candidates],kind='stable')]:
                if data['start'][i]>=last:
                    accepted.append(i);last=data['stop'][i]
            if not accepted:raise ValueError(f'Missing class {u}/{c}')
            take=np.linspace(0,len(accepted)-1,min(cap,len(accepted)),dtype=int)
            ids.extend(np.array(accepted)[take].tolist())
    return np.array(ids,dtype=np.int64)


def partitions(data,fold):
    sets=[set(fold[k]) for k in ['train','validation','outer']]
    if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:raise ValueError('Person leakage')
    return {k:select(data,fold[k],cap) for k,cap in [('train',32),('validation',16),('outer',32)]}


def build():
    config();dest=ROOT/'paired.npz'
    if dest.exists():raise FileExistsError('Existing paired data preserved')
    raw=Path('data/raw/pamap2/pamap2_231.zip')
    if sha(raw)!=config()['data']['raw_archive_sha256']:raise ValueError('PAM archive changed')
    access=SourceAccess.for_direction('pamap2_to_uci_har')
    blocks={p:[] for p in POSITIONS}
    for u in range(101,109):
        path=access.path('pamap2',f'Protocol/subject{u}.dat')
        cols=[0,1]+sum(POSITIONS.values(),[])
        table=pd.read_csv(path,sep=r'\s+',header=None,usecols=cols,dtype=np.float64)[cols].to_numpy()
        for pos,w in joint_windows(table,u).items():blocks[pos].append(w)
    merged={p:combine(ws,64) for p,ws in blocks.items()};ref=merged['chest']
    data={p:np.ascontiguousarray(w.X) for p,w in merged.items()}
    data.update(y=ref.y,subject=ref.metadata.subject_id.str.split(':').str[-1].astype(int).to_numpy(),
                record=ref.metadata.record_id.to_numpy().astype(str),start=ref.metadata.raw_start.to_numpy(),
                stop=ref.metadata.raw_stop.to_numpy(),filter_start=ref.metadata.filter_start.to_numpy(),filter_stop=ref.metadata.filter_stop.to_numpy())
    np.savez_compressed(dest,**data)
    report={'scope':'new matched diagnostic only; never replaces G1/S1/S2','archive_sha256':sha(raw),
       'cache_sha256':sha(dest),'array_sha256':{k:arrays_sha(v) for k,v in data.items()},'paired_windows':len(ref.y),
       'subject_class_support':{str(u):np.bincount(data['y'][data['subject']==u],minlength=6).tolist() for u in range(101,109)},'folds':[]}
    for fold in config()['data']['folds']:
        parts=partitions(data,fold)
        report['folds'].append({'fold':fold,'partitions':{k:{'count':len(ids),'rows_sha256':arrays_sha(ids),
             'per_person_class':{str(u):np.bincount(data['y'][ids][data['subject'][ids]==u],minlength=6).tolist() for u in fold[k]}} for k,ids in parts.items()}})
    write(PUBLIC/'paired_manifest.json',report)
    print('Paired data PASS',len(ref.y),[p['partitions']['train']['count'] for p in report['folds']],flush=True)


def load():
    config();report=json.loads((PUBLIC/'paired_manifest.json').read_text())
    if sha(ROOT/'paired.npz')!=report['cache_sha256']:raise ValueError('Paired cache changed')
    with np.load(ROOT/'paired.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
    if {k:arrays_sha(v) for k,v in data.items()}!=report['array_sha256']:raise ValueError('Paired arrays changed')
    return data


if __name__=='__main__':build()

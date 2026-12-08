"""Read-only G1 signal transforms with new subject-group protocols (Issue #7)."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from src.data.source import load_source
from src.data.preprocess import pam_windows, combine, TRAIN
from src.data.protocol import settings, SourceAccess
from src.data.acquire import digest, write_json

CACHE = Path('.tools/recovery/data')
POSITIONS = {'wrist': [4,5,6], 'chest': [21,22,23], 'ankle': [38,39,40]}


def arrays_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def load(name):
    if name not in ('uci_har', 'pamap2'):
        raise PermissionError('Only the two already-seen development datasets are allowed')
    path = CACHE / (name+'.npz')
    if not path.exists():
        raise FileNotFoundError('Run the data audit first: '+str(path))
    audit = json.loads(Path('artifacts/performance_recovery/data_audit.json').read_text())
    expected = audit['datasets'][name]
    if digest(path)['sha256'] != expected['cache']['sha256']:
        raise ValueError('Audited source cache changed')
    with np.load(path, allow_pickle=False) as f:
        result = {k:f[k] for k in f.files}
    if {k:arrays_sha(v) for k,v in result.items()} != expected['array_sha256']:
        raise ValueError('Audited source array changed')
    return result


def folds(name):
    # Fixed deterministic folds; every subject appears in outer exactly once.
    users = list(range(1,31)) if name=='uci_har' else list(range(101,109))
    outer = [users[i::3] for i in range(3)] if name=='uci_har' else [users[i:i+2] for i in range(0,8,2)]
    result=[]
    for i,test in enumerate(outer):
        remaining=[u for u in users if u not in test]
        valid=remaining[:4] if name=='uci_har' else remaining[:2]
        result.append({'fold':i,'train':[u for u in remaining if u not in valid], 'validation':valid,'outer':test})
    return result


def audit():
    CACHE.mkdir(parents=True, exist_ok=True)
    report={'scope':'post-hoc already-seen source data; no independent target access','datasets':{},'folds':{}}
    for name,direction in [('uci_har','uci_har_to_pamap2'),('pamap2','pamap2_to_uci_har')]:
        source=load_source(direction)
        base=source.windows
        blocks=[]
        if name=='uci_har':
            blocks=[('waist',base)]
        else:
            access=SourceAccess.for_direction(direction)
            cfg=settings()
            allblocks={pos:[] for pos in POSITIONS}
            for path in sorted(access.path('pamap2','Protocol').glob('subject*.dat')):
                table=pd.read_csv(path,sep=r'\s+',header=None,usecols=[0,1]+sum(POSITIONS.values(),[]),dtype=np.float64)
                raw_y=table[1].to_numpy().astype(np.int64)
                for pos,columns in POSITIONS.items():
                    w,stats=pam_windows(table[0].to_numpy(), raw_y,table[columns].to_numpy(),cfg,
                                       subject='pamap2:'+path.stem[7:],record='Protocol/'+path.name,split=TRAIN)
                    if len(w.X): allblocks[pos].append(w)
            blocks=[(pos,combine(ws,64)) for pos,ws in allblocks.items()]
            chest=dict(blocks)['chest']
            np.testing.assert_array_equal(chest.X,base.X)
            np.testing.assert_array_equal(chest.y,base.y)
        arrays={k:[] for k in ('X','y','subject','position','record','start','stop')}
        descr={}
        for pos,w in blocks:
            subject=w.metadata.subject_id.str.split(':').str[-1].astype(int).to_numpy()
            for k,v in {'X':w.X,'y':w.y,'subject':subject,'position':np.repeat(pos,len(w.y)),
                        'record':w.metadata.source_file.to_numpy().astype(str),'start':w.metadata.raw_start.to_numpy(),
                        'stop':w.metadata.raw_stop.to_numpy()}.items(): arrays[k].append(v)
            descr[pos]={'windows':len(w.y),'subject_class_counts':{str(u):np.bincount(w.y[subject==u],minlength=6).tolist() for u in sorted(set(subject))},
                        'X_sha256':arrays_sha(w.X),'y_sha256':arrays_sha(w.y),
                        'class_physics':{settings()['labels'][c]:{'mean_dc':w.X[w.y==c].mean((0,2),dtype=np.float64).tolist(),
                            'mean_magnitude':float(np.linalg.norm(w.X[w.y==c],axis=1).mean()),
                            'dynamic_rms':float(np.sqrt(((w.X[w.y==c]-w.X[w.y==c].mean(2,keepdims=True))**2).sum(1).mean()))} for c in range(6)}}
        combined={k:np.ascontiguousarray(np.concatenate(v)) for k,v in arrays.items()}
        np.savez_compressed(CACHE/(name+'.npz'),**combined)
        report['datasets'][name]={'positions':descr,'cache':digest(CACHE/(name+'.npz')),
                                  'array_sha256':{k:arrays_sha(v) for k,v in combined.items()}}
        report['folds'][name]=folds(name)
        for f in folds(name):
            for part in ('train','validation','outer'):
                for pos in descr:
                    mask=np.isin(combined['subject'],f[part]) & (combined['position']==pos)
                    counts=np.bincount(combined['y'][mask],minlength=6)
                    if (counts==0).any(): raise ValueError(f'Missing class {name} {f} {part} {pos}: {counts}')
    write_json(Path('artifacts/performance_recovery/data_audit.json'),report)
    print(json.dumps(report,indent=2))

if __name__=='__main__': audit()

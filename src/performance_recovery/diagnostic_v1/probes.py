"""Fixed interpretable linear probes; binary diagnosis never replaces six classes."""
import warnings
from time import perf_counter
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from src.baselines.rf import score
from src.data.protocol import settings
from src.performance_recovery.data import load as load_legacy
from src.performance_recovery.common import write
from .data import load, partitions, select
from .protocol import ROOT, PUBLIC, config, proof


def features(x,kind):
    x=np.ascontiguousarray(x,dtype=np.float64)/9.80665
    dc=x.mean(2);d=x-dc[:,:,None];diff=np.diff(x,axis=2)*25
    dynamic=np.concatenate([d.std(2),np.abs(diff).mean(2)],1)
    if kind=='dc':return dc
    if kind=='dynamic':return dynamic
    if kind=='joint':return np.concatenate([dc,dynamic],1)
    if kind=='magnitude_control':return np.stack([np.linalg.norm(x,axis=1).mean(1),np.sqrt((d*d).sum(1).mean(1)),np.linalg.norm(diff,axis=1).mean(1)],1)
    raise ValueError('Unregistered probe features')


def evaluate(y,pred,people,names):
    return {'metrics':score(y,pred,names),'by_subject':{str(u):score(y[people==u],pred[people==u],names) for u in sorted(set(people))}}


def fit_probe(data,parts,source,kind,binary,positions):
    started=perf_counter()
    y=data['y'];names=settings()['labels'];ys=y.copy()
    if binary:names=['sitting','standing'];ys=np.where(y==3,0,1)
    chosen={k:ids[np.isin(y[ids],[3,4])] if binary else ids for k,ids in parts.items()}
    ti=chosen['train'];model=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=2000,class_weight='balanced',random_state=7))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(features(data[source][ti],kind),ys[ti])
    result={'source':source,'features':kind,'binary_diagnostic':binary,'coefficients':model[-1].coef_.tolist(),'intercept':model[-1].intercept_.tolist(),
            'train_scaler_mean':model[0].mean_.tolist(),'train_scaler_scale':model[0].scale_.tolist(),
            'warnings':[str(w.message) for w in caught],'partitions':{}}
    if any(isinstance(w.message,ConvergenceWarning) for w in caught):result['convergence']='FAILED'
    else:result['convergence']='PASS'
    for role,ids in chosen.items():
        result['partitions'][role]={p:evaluate(ys[ids],model.predict(features(data[p][ids],kind)),data['subject'][ids],names) for p in positions}
    result['resource']={'seconds':perf_counter()-started,'coefficient_count':int(model[-1].coef_.size+model[-1].intercept_.size),'training_windows':len(ti)}
    return result


def run():
    cfg=config();pr=proof();data=load();rows=[]
    for fold in cfg['data']['folds']:
        parts=partitions(data,fold)
        for source in cfg['data']['source_positions']:
            for kind in cfg['D2']['features']:
                for binary in [False,True]:
                    row=fit_probe(data,parts,source,kind,binary,cfg['data']['evaluation_positions']);row['fold']=fold['fold'];rows.append(row)
    legacy=load_legacy('uci_har');uci={'waist':legacy['X'],'y':legacy['y'],'subject':legacy['subject'],'start':legacy['start'],'stop':legacy['stop']}
    users=sorted(set(uci['subject']));valid=[2,4,9,10,12,13,18,20,24];train=[u for u in users if u not in valid]
    # UCI row IDs do not encode trial timing; subject groups guarantee no cross-split overlap.
    parts={'train':select(uci,train,32),'validation':select(uci,valid,16)}
    ucirows=[fit_probe(uci,parts,'waist',kind,binary,['waist']) for kind in cfg['D2']['features'] for binary in [False,True]]
    gate={}
    for source,target in [('chest','wrist'),('wrist','chest')]:
        selected=[r for r in rows if r['source']==source and r['features']=='joint']
        binary=[v for r in selected if r['binary_diagnostic'] for v in r['partitions']['validation'][target]['by_subject'].values()]
        six=[v for r in selected if not r['binary_diagnostic'] for v in r['partitions']['validation'][target]['by_subject'].values()]
        b=float(np.mean([v['balanced_accuracy'] for v in binary]));f=float(np.mean([v['macro_f1'] for v in six]))
        recall={c:float(np.mean([v['classes'][c]['recall'] for v in six])) for c in ['sitting','standing']}
        gate[source+'_'+target]={'binary_BA':b,'six_class_F1':f,'recall':recall,'PASS':b>=.65 and f>=.4 and min(recall.values())>=.3}
    result={'status':'PASS','fits':len(rows)+len(ucirows),'provenance':pr,'PAM':rows,'UCI':ucirows,'D3_inner_gate':gate,'D3_allowed':all(v['PASS'] for v in gate.values()),
            'note':'Fixed diagnostic probes; no inference of fundamental information absence; no outer metrics choose a candidate'}
    write(PUBLIC/'probes.json',result);print('PROBES',len(rows)+len(ucirows),'D3_GATE',gate,flush=True)


if __name__=='__main__':run()

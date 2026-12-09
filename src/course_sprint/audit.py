"""Offline recomputation of report claims from archived JSON, never signals."""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np
from src.course_sprint.run import write, PUBLIC, plan


def metrics_from_confusion(confusion):
    cm=np.asarray(confusion,dtype=np.float64)
    tp=cm.diagonal();support=cm.sum(1);pred=cm.sum(0)
    recall=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f1=np.divide(2*tp,support+pred,out=np.zeros_like(tp),where=(support+pred)>0)
    return {'macro_f1':float(f1.mean()),'balanced_accuracy':float(recall[support>0].mean()),'accuracy':float(tp.sum()/cm.sum())}


def main():
    verified={}
    for folder,relative in [('artifacts/results/g3_v1',True),('artifacts/performance_recovery',True),
                            ('artifacts/performance_recovery/diagnostic_v1',True),
                            ('artifacts/performance_recovery/pc0_v1',False),
                            ('artifacts/performance_recovery/hhar_qualification_v1',False),
                            ('artifacts/performance_recovery/hhar_temporal_v1',False)]:
        root=Path(folder);count=0
        for line in (root/'evidence.sha256').read_text(encoding='utf8').splitlines():
            expected,name=line.split('  ',1);p=root/name if relative else Path(name)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,str(p)
            count+=1
        verified[folder]=count
    g3=json.loads(Path('artifacts/results/summary/formal_summary.json').read_text())
    summary={'frozen_manifests':verified,'G3':{},'new_exploratory':{},'diagnostic':{},'historical_files_unchanged':True}
    for direction,data in g3['directions'].items():
        methods={}
        for method,values in data['target'].items():
            files=[Path('artifacts/results/g3_v1/targets/cnn')/direction/method/(str(s)+'.json') for s in [7,17,27]]
            raw=[json.loads(p.read_text()) for p in files]
            for r in raw:
                calc=metrics_from_confusion(r['overall']['confusion'])
                assert not r['normalization_fitted_on_target']
                for k,v in calc.items():assert abs(v-r['overall'][k])<1e-12
            f1=np.array([r['overall']['macro_f1'] for r in raw])
            assert abs(f1.mean()-values['seed_summary']['macro_f1']['mean'])<1e-12
            assert abs(f1.std(ddof=1)-values['seed_summary']['macro_f1']['sample_sd'])<1e-12
            methods[method]={'pooled_macro_f1':float(f1.mean()),'sample_sd':float(f1.std(ddof=1))}
        summary['G3'][direction]=methods
    new=json.loads((PUBLIC/'exploratory_summary.json').read_text())
    for d,methods in new['directions'].items():
        summary['new_exploratory'][d]={}
        for m,values in methods.items():
            rows=[json.loads((PUBLIC/'evaluations'/d/m/(str(s)+'.json')).read_text()) for s in [7,17,27]]
            for r in rows:
                for k,v in metrics_from_confusion(r['pooled']['confusion']).items():assert abs(v-r['pooled'][k])<1e-12
            per_seed=[np.mean([u['macro_f1'] for u in r['by_subject'].values()]) for r in rows]
            assert abs(np.mean(per_seed)-values['subject_equal_macro_f1'])<1e-12
            summary['new_exploratory'][d][m]={'subject_macro_f1':float(np.mean(per_seed)),
                                            'sample_sd':float(np.std(per_seed,ddof=1))}
    diag=json.loads(Path('artifacts/performance_recovery/diagnostic_v1/summary.json').read_text())
    for m in ['erm','sdmix']:
        raw=[json.loads(p.read_text()) for p in Path('artifacts/performance_recovery/diagnostic_v1/formal').rglob('result.json')]
        same=[];cross=[]
        for r in raw:
            if r['method']!=m:continue
            own=r['source'];other='wrist' if own=='chest' else 'chest'
            same.extend(u['macro_f1'] for u in r['outer'][own]['by_subject'].values())
            cross.extend(u['macro_f1'] for u in r['outer'][other]['by_subject'].values())
        assert abs(np.mean(same)-diag['contrasts'][m]['same_position_F1'])<1e-12
        assert abs(np.mean(cross)-diag['contrasts'][m]['cross_position_F1'])<1e-12
        summary['diagnostic'][m]={'same_position':float(np.mean(same)),'cross_position':float(np.mean(cross))}
    allowed=('artifacts/course_sprint/','configs/course_sprint/','docs/course_sprint/','src/course_sprint/','tests/course_sprint/','reports/','.github/workflows/course-sprint.yml')
    changes=[p.decode('utf8') for p in subprocess.check_output(['git','diff','708ac2a','--name-only','-z']).split(b'\0') if p]
    assert all(p.startswith(allowed) for p in changes),changes
    summary.update(status='PASS_OFFLINE_RECOMPUTATION',scope='Recorded JSON and manifests only; no signal/target inference/new fits',
                   SDMix_bilateral_reliable_gain=new['SDMix_both_directions_robust'],
                   remaining_limits=['official NPY parity UNKNOWN','GPU test NOT_RUN','UCI-HAR rerun max1.71pp retained',
                                     'G3 reverse cross-run max4.08pp retained','V2/V3 full-score numerical drift not fully explained',
                                     'exploratory multiple comparisons and small user cohorts; no new independent blind test'])
    write(PUBLIC/'scientific_verification.json',summary)
    print('PASS archived metric recomputation, exact history preservation and manifests',verified)


if __name__=='__main__':main()

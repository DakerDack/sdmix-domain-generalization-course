"""One read-only, offline verification of the final course evidence. Python 3.12 or 3.13."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import verify_target_coral as tc

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__ or sys.version_info[:2] not in [(3,12),(3,13)]:
        raise SystemExit("Use Python 3.12 or 3.13 without -O")
    for cmd in (['scripts/validate_scaffold.py'], ['scripts/verify_course_final.py'],
                ['-m','unittest','discover','-s','tests/course_sprint','-p','test_final_tables.py']):
        subprocess.run([sys.executable,'-B',*cmd], cwd=ROOT,check=True)
    tc.main()
    paths = list((ROOT/'artifacts/results/g3_v1/targets').rglob('*.json'))
    assert len(paths)==60
    for path in paths:
        o=json.loads(path.read_bytes())['overall']
        cm=o['confusion']
        tp=[cm[i][i] for i in range(6)]
        actual=list(map(sum,cm))
        predicted=list(map(sum,zip(*cm)))
        f1=statistics.mean(2*t/(a+b) for t,a,b in zip(tp,actual,predicted))
        ba=statistics.mean(t/a for t,a in zip(tp,actual))
        for k,v in [('accuracy',sum(tp)/sum(actual)),('macro_f1',f1),('balanced_accuracy',ba)]:
            assert abs(o[k]-v)<1e-12,(path,k)
    print('G3 verified from 60 confusion matrices. No training or sensor data access.')


if __name__=='__main__':
    main()

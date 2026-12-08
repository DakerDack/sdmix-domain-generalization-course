"""Fixed recovery contract, provenance, and unconditional holdout boundary."""
import hashlib
import json
from pathlib import Path
import subprocess
import platform
from importlib.metadata import version

PLAN = Path('configs/performance_recovery/plan.v1.json')
PLAN_SHA = '36ecf2203f0dd4c5f60cf5acb314ada38acc829588b47e4eb552ff230b4bc27c'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False)+'\n').encode())


def config():
    if sha(PLAN) != PLAN_SHA:
        raise ValueError('Preregistered recovery contract changed')
    return json.loads(PLAN.read_text())


def provenance():
    if subprocess.check_output(['git','status','--porcelain']).strip():
        raise ValueError('Commit implementation before real training')
    paths = sorted(p for p in Path('src').rglob('*.py'))
    return {'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'plan_sha256':sha(PLAN), 'code_sha256':{p.as_posix():sha(p) for p in paths},
            'environment':{name:version(name) for name in ('torch','numpy','scipy','pandas','scikit-learn')},
            'python':platform.python_version(),'platform':platform.platform(),
            'holdout':'HOLDOUT_NOT_OPENED'}


def deny_holdout(*args, **kwargs):
    raise PermissionError('USC-HAD HOLDOUT_NOT_OPENED; separate owner approval required')

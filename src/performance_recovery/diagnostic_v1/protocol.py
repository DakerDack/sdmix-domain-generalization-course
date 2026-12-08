"""Independent diagnostic contract; historical recovery files stay immutable."""
import json
from pathlib import Path
from src.performance_recovery.common import sha, provenance

CONFIG=Path('configs/performance_recovery/diagnostic_v1/plan.json')
SHA='9ca955eb1b1a65a1e99e0830cb80f1b9238a32cacb927a3cde33fa0ce3eac53c'
ROOT=Path('.tools/recovery_diagnostic_v1')
PUBLIC=Path('artifacts/performance_recovery/diagnostic_v1')


def config():
    if sha(CONFIG)!=SHA:raise ValueError('Diagnostic contract changed')
    return json.loads(CONFIG.read_text(encoding='utf8'))


def proof():
    return {**provenance(),'diagnostic_config_sha256':sha(CONFIG)}

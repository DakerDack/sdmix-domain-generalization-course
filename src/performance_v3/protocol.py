"""The committed pre-training V3 protocol and strict source-only request whitelist."""
import hashlib
import json
from pathlib import Path

CONFIG = Path('configs/performance_v3/development.v1.json')
CONFIG_SHA = '14105d873a7fc5101b78802176e124c09ad7d2898032c8fe1a4fb0f9c289094c'
PREREGISTRATION_COMMIT = '52b250aaa1d932823d664496046419de5fd0f817'
MODES = {'uci_only': ['uci_har'], 'pam_only': ['pamap2'], 'pooled': ['uci_har', 'pamap2']}


def read_config():
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA:
        raise ValueError('V3 preregistered configuration fingerprint mismatch')
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def validate_request(mode, candidate, seed, cfg, *, smoke=False):
    if cfg.get('holdout_status') != 'HOLDOUT_NOT_OPENED' or cfg.get('datasets') != ['uci_har', 'pamap2']:
        raise PermissionError('V3 source development cannot access an independent target')
    frozen = read_config()
    if cfg != frozen or mode not in MODES or candidate not in frozen['candidates'] or seed not in frozen['seeds']:
        raise ValueError('Undeclared configuration, budget, mode, candidate or seed')
    if smoke and (mode != 'pooled' or seed != 7):
        raise ValueError('Only preregistered eight pooled seed7 one-epoch smokes allowed')


def deny_holdout(*args, **kwargs):
    raise PermissionError('P2_REVIEW_PENDING: V3 has no authorized independent target I/O')

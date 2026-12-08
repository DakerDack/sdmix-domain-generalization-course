"""Bounded inspection of saved H0 block metadata; no CSV/network/signal reader."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time

from src.performance_recovery.hhar_qualification_v1.qualify import qualify

BASE = Path('artifacts/performance_recovery/hhar_temporal_v1')
COUNTERS = ['blocks', 'rows', 'blocks_with_foreign_rows_between_endpoints',
            'boundaries', 'creation_negative_boundary', 'creation_equal_boundary',
            'index_nonpositive_boundary', 'index_negative_boundary',
            'creation_negative_and_index_nonpositive', 'creation_negative_and_index_increasing',
            'creation_negative_and_arrival_nonnegative', 'label_change_boundary',
            'creation_negative_and_label_change', 'index_drop_to_0_or_1_boundary',
            'creation_drop_gt_1e9_boundary', 'creation_drop_gt_1e9_and_index_drop_to_0_or_1',
            'creation_gap_gt_1e9_boundary', 'arrival_gap_gt_2000_boundary',
            'arrival_negative_boundary', 'observed_index_range_descends_within_block']


def inspect(data, cfg):
    if sum(b['rows'] for b in data['segments']) != data['rows']:
        raise ValueError('Block rows do not reconcile')
    last = {}
    models = defaultdict(lambda: Counter({key: 0 for key in COUNTERS}))
    endpoints = {}
    groups = {}
    for b in data['segments']:
        key = b['user'], b['model'], b['device']
        m = models[b['model']]
        m['blocks'] += 1
        m['rows'] += b['rows']
        if b['row_stop'] - b['row_start'] + 1 < b['rows']:
            raise ValueError('Impossible file-row interval')
        m['blocks_with_foreign_rows_between_endpoints'] += b['row_stop'] - b['row_start'] + 1 > b['rows']
        m['observed_index_range_descends_within_block'] += b['index_stop'] < b['index_start']
        for suffix in ['start', 'stop']:
            row = b['row_' + suffix]
            value = (key, b['index_' + suffix], b['creation_' + suffix], b['arrival_' + suffix], b['label'])
            if row in endpoints and endpoints[row] != value:
                raise ValueError('Conflicting row endpoint identity')
            endpoints[row] = value
        if key not in groups:
            groups[key] = {'user': key[0], 'model': key[1], 'device': key[2], 'blocks': 0,
                           'creation_min': b['creation_start'], 'creation_max': b['creation_stop'],
                           'arrival_min': b['arrival_start'], 'arrival_max': b['arrival_stop'],
                           'observed_endpoint_index_min': b['index_start'], 'observed_endpoint_index_max': b['index_stop']}
        g = groups[key]
        g['blocks'] += 1
        for name in ['creation', 'arrival']:
            g[name + '_min'] = min(g[name + '_min'], b[name + '_start'])
            g[name + '_max'] = max(g[name + '_max'], b[name + '_stop'])
        g['observed_endpoint_index_min'] = min(g['observed_endpoint_index_min'], b['index_start'], b['index_stop'])
        g['observed_endpoint_index_max'] = max(g['observed_endpoint_index_max'], b['index_start'], b['index_stop'])
        prev = last.get(key)
        if prev is not None:
            di = b['index_start'] - prev['index_stop']
            dc = b['creation_start'] - prev['creation_stop']
            da = b['arrival_start'] - prev['arrival_stop']
            change = b['label'] != prev['label']
            m['boundaries'] += 1
            m['creation_negative_boundary'] += dc < 0
            m['creation_equal_boundary'] += dc == 0
            m['index_nonpositive_boundary'] += di <= 0
            m['index_negative_boundary'] += di < 0
            m['creation_negative_and_index_nonpositive'] += dc < 0 and di <= 0
            m['creation_negative_and_index_increasing'] += dc < 0 and di > 0
            m['creation_negative_and_arrival_nonnegative'] += dc < 0 and da >= 0
            m['label_change_boundary'] += change
            m['creation_negative_and_label_change'] += dc < 0 and change
            nearzero = di < 0 and b['index_start'] in (0, 1)
            m['index_drop_to_0_or_1_boundary'] += nearzero
            m['creation_drop_gt_1e9_boundary'] += dc < -1000000000
            m['creation_drop_gt_1e9_and_index_drop_to_0_or_1'] += dc < -1000000000 and nearzero
            m['creation_gap_gt_1e9_boundary'] += dc > 1000000000
            m['arrival_gap_gt_2000_boundary'] += da > 2000
            m['arrival_negative_boundary'] += da < 0
        last[key] = b
    index_counts = Counter(v[1] for v in endpoints.values())
    scoped_indices = Counter((v[0], v[1]) for v in endpoints.values())
    scoped_creation = Counter((v[0], v[2]) for v in endpoints.values())
    exact = Counter(endpoints.values())
    for model, m in models.items():
        expected = sum(r['nonpositive_creation'] for r in data['clocks'] if r['model'] == model)
        if m['creation_negative_boundary'] + m['creation_equal_boundary'] != expected:
            raise ValueError('Retained boundaries do not explain old nonpositive clock count')
    return {'rows': data['rows'], 'by_model': {m: dict(c) for m, c in sorted(models.items())},
            'by_stream': [groups[k] for k in sorted(groups)],
            'endpoint_observations': {'retained_unique_file_rows': len(endpoints),
                'interior_rows_not_individually_retained': data['rows'] - len(endpoints),
                'repeated_index_excess_global': sum(n - 1 for n in index_counts.values()),
                'repeated_index_excess_same_key': sum(n - 1 for n in scoped_indices.values()),
                'repeated_creation_excess_same_key': sum(n - 1 for n in scoped_creation.values()),
                'exact_repeated_seven_field_endpoint_excess': sum(n - 1 for n in exact.values()),
                'scope': 'Observed endpoint rows only. Repeated metadata is not duplicate signal; no conclusion on unretained interior identity.'},
            'independent_sessions': 'NOT_IDENTIFIED', 'signal_duplicates': 'NOT_OBSERVABLE',
            'candidate_prerequisites': {'row_level_identity': False, 'independent_sessions': False,
                                        'calibrated_device_clocks': False},
            'interpretation': 'Global device interleaving is observed in row spans; old reader already groups by user/model/device, so foreign-key interleaving alone cannot cause same-key inversions.'}


def paired_cells(data, cfg):
    report = qualify(data, cfg)
    extra = defaultdict(lambda: {'block_count': 0, 'shorter_than_2_56e9': 0, 'sum_creation_spans_raw': 0,
                                  'nominal_2_56e9_span_slots': 0})
    for b in data['segments']:
        value = extra[b['user'], b['model'], b['label']]
        span = b['creation_stop'] - b['creation_start']
        value['block_count'] += 1
        value['shorter_than_2_56e9'] += span < 2560000000
        value['sum_creation_spans_raw'] += span
        value['nominal_2_56e9_span_slots'] += span // 2560000000
    rows = []
    for cell in report['cells']:
        value = extra[cell['user'], cell['model'], cell['label']]
        rows.append({**cell, **value,
                     'short_block_fraction': value['shorter_than_2_56e9'] / value['block_count'] if value['block_count'] else None,
                     'old_status': 'PASS' if cell['pass_fixed_raw_thresholds'] else 'FAIL',
                     'reconstructed_status': 'NOT_EVALUABLE', 'reconstructed_pass': None,
                     'certified_contiguous_seconds': None, 'certified_window_capacity': None,
                     'nominal_span_qualification': 'Clock convention conditional; overlapping spans may double-count physical time, and span slots are not validated sample/filter windows.'})
    return rows


def run(plan_commit, output):
    cfg_path = Path('configs/performance_recovery/hhar_temporal_v1/plan.json')
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    if subprocess.check_output(['git', 'status', '--porcelain']).strip():
        raise ValueError('Run on a clean committed tree')
    subprocess.run(['git', 'merge-base', '--is-ancestor', plan_commit, 'HEAD'], check=True)
    if output.exists():
        raise FileExistsError('Previous output preserved')
    output.mkdir(parents=True)
    old_cfg = json.loads(Path('configs/performance_recovery/hhar_qualification_v1/access.json').read_text(encoding='utf8'))
    proof = {'plan_commit': plan_commit, 'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
             'config_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(), 'inputs': {},
             'python': __import__('sys').version, 'raw_downloads': 0, 'raw_csv_reads': 0, 'signal_decodes': 0,
             'model_fits': 0, 'probes': 0, 'smokes': 0, 'candidate': None, 'failures': []}
    started = time.time()
    try:
        for name, expected in cfg['inputs'].items():
            path = Path(cfg['input_root']) / name
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError('Frozen metadata hash mismatch')
            data = json.loads(raw)
            result = inspect(data, old_cfg)
            cells = paired_cells(data, old_cfg)
            old = json.loads(Path('artifacts/performance_recovery/hhar_qualification_v1', path.stem + '_coverage.json').read_text(encoding='utf8'))
            if [{k: row[k] for k in old['cells'][0]} for row in cells] != old['cells']:
                raise ValueError('Old216-cell calculation changed')
            result.update(cells=cells, missing_instance_cells=old['missing_instance_cells'])
            (output / name).write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
            proof['inputs'][name] = {'sha256': expected, 'bytes': len(raw), 'rows': data['rows'],
                                    'old_passed_cells': sum(r['old_status'] == 'PASS' for r in cells),
                                    'new_not_evaluable_cells': 216}
            print('PASS existing metadata', name, proof['inputs'][name], flush=True)
    except Exception as error:
        proof['failures'].append({'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        proof['seconds'] = time.time() - started
        (output / 'execution.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--plan-commit', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    run(args.plan_commit, args.output)

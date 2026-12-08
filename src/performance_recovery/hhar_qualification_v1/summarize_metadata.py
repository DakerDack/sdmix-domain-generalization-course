"""Compact existing metadata output; no raw ZIP/CSV access or model imports."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json

from .qualify import qualify


def run():
    root = Path('.tools/hhar_qualification_v1/downloaded')
    output = Path('.tools/hhar_qualification_v1/summary')
    output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path('configs/performance_recovery/hhar_qualification_v1/access.json').read_text(encoding='utf8'))
    execution = json.loads((root / 'metadata/execution.json').read_text(encoding='utf8'))
    (output / 'execution.json').write_text(json.dumps(execution, indent=2), encoding='utf8')
    for name in ['acquisition.json', 'documentation.json']:
        (output / name).write_bytes((root / name).read_bytes())
    for name in ['Phones_accelerometer', 'Phones_gyroscope']:
        path = root / 'metadata' / (name + '.json')
        data = json.loads(path.read_text(encoding='utf8'))
        report = qualify(data, cfg)
        report['full_metadata_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        report['full_metadata_bytes'] = path.stat().st_size
        report['total_segments'] = len(data['segments'])
        report['missing_metadata'] = data['missing_metadata']
        grouped = defaultdict(lambda: {'segments': 0, 'rows': 0, 'max_creation_span_raw': 0,
                                        'max_arrival_span_raw': 0, 'creation_arrival_ratio_min': None,
                                        'creation_arrival_ratio_max': None})
        for row in data['segments']:
            value = grouped[row['user'], row['model'], row['device'], row['label']]
            dc, da = row['creation_stop'] - row['creation_start'], row['arrival_stop'] - row['arrival_start']
            value['segments'] += 1
            value['rows'] += row['rows']
            value['max_creation_span_raw'] = max(value['max_creation_span_raw'], dc)
            value['max_arrival_span_raw'] = max(value['max_arrival_span_raw'], da)
            if da >= 30000 and dc > 0:
                ratio = dc / (da * 1e6)
                for suffix, func in [('min', min), ('max', max)]:
                    key = 'creation_arrival_ratio_' + suffix
                    value[key] = ratio if value[key] is None else func(value[key], ratio)
        compact = {'counts': data['counts'], 'clocks': data['clocks'],
                   'segments_aggregated': [{'user': u, 'model': m, 'device': d, 'label': c, **value}
                                           for (u, m, d, c), value in sorted(grouped.items())],
                   'signal_values': data['signal_fields'], 'physical_sessions': data['physical_sessions']}
        (output / (name + '_coverage.json')).write_text(json.dumps(report, indent=2), encoding='utf8')
        (output / (name + '_metadata.json')).write_text(json.dumps(compact, indent=2), encoding='utf8')
        print(name, 'ROWS', data['rows'], 'SEGMENTS', len(data['segments']),
              'PASSED_CELLS', report['passed_cells'], '/', report['required_cells'],
              'RAW_COVERAGE_GATE', report['coverage_gate_under_frozen_raw_time_convention'], flush=True)
    print('PASS compact metadata only; original full output preserved in run48076311756 artifact16175950235', flush=True)


if __name__ == '__main__':
    run()

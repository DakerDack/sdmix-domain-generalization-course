"""Recompute preread coverage rules from permitted metadata, never CSV signals."""
from collections import Counter, defaultdict
from .metadata import split_role


def qualify(data, cfg):
    rule = cfg['coverage_qualification']
    expected = [(u, m, c) for u in cfg['expected_users'] for m in cfg['expected_models']
                for c in cfg['expected_native_labels']]
    counts = Counter()
    per_instance = Counter()
    models = defaultdict(set)
    devices = defaultdict(set)
    for row in data['counts']:
        key = row['user'], row['model'], row['label']
        counts[key] += row['rows']
        per_instance[key + (row['device'],)] += row['rows']
        models[row['device']].add(row['model'])
        devices[row['model']].add(row['device'])
    longest = defaultdict(int)
    blocks = Counter()
    for row in data['segments']:
        key = row['user'], row['model'], row['label']
        longest[key] = max(longest[key], row['creation_stop'] - row['creation_start'])
        blocks[key] += 1
    cells = []
    for u, m, c in expected:
        n, span = counts[u, m, c], longest[u, m, c]
        cells.append({'user': u, 'model': m, 'label': c, 'rows': n,
                      'blocks': blocks[u, m, c], 'longest_creation_span_raw': span,
                      'pass_fixed_raw_thresholds': n >= rule['minimum_rows_per_user_model_class']
                      and span >= rule['minimum_longest_contiguous_creation_span_raw_units'],
                      'proposed_role': split_role(u, m, cfg)})
    missing_instances = [{'user': u, 'model': m, 'device': d, 'label': c,
                          'rows': per_instance[u, m, c, d]}
                         for u in cfg['expected_users'] for m in cfg['expected_models']
                         for d in sorted(devices[m]) for c in cfg['expected_native_labels']
                         if not per_instance[u, m, c, d]]
    observed_users = sorted({r['user'] for r in data['counts']})
    observed_models = sorted({r['model'] for r in data['counts']})
    observed_labels = sorted({r['label'] for r in data['counts']})
    mapping_ok = (all(len(v) == 1 for v in models.values())
                  and all(len(devices[m]) >= rule['minimum_distinct_instances_per_model_over_dataset']
                          for m in cfg['expected_models']))
    schema_ok = (set(observed_users) == set(cfg['expected_users'])
                 and set(observed_models) == set(cfg['expected_models'])
                 and set(observed_labels) <= set(cfg['expected_native_labels'] + cfg['unlabelled_tokens']))
    return {'rows': data['rows'], 'unlabelled_rows': data['unlabelled_rows'],
            'observed_users': observed_users, 'observed_models': observed_models,
            'observed_labels': observed_labels, 'device_model_mapping': {k: sorted(v) for k, v in sorted(models.items())},
            'schema_and_identity_gate': schema_ok, 'model_instance_gate': mapping_ok,
            'cells': cells, 'required_cells': len(cells),
            'passed_cells': sum(c['pass_fixed_raw_thresholds'] for c in cells),
            'failed_cells': [c for c in cells if not c['pass_fixed_raw_thresholds']],
            'missing_instance_cells': missing_instances,
            'coverage_gate_under_frozen_raw_time_convention': schema_ok and mapping_ok and all(c['pass_fixed_raw_thresholds'] for c in cells),
            'clock_unit_and_final_qualification': 'SEPARATE_DOCUMENTARY_AUDIT_REQUIRED',
            'signal_finiteness': 'NOT_INSPECTED', 'training_authorized': False}

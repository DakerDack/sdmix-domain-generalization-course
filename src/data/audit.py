"""Read the raw releases for integrity and report aggregate quality, without preprocessing."""

import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.acquire import OUTPUT as MANIFEST, RAW, digest, write_json

OUTPUT = Path('artifacts/data_manifest/private/stage_a_audit')
CONFIG = Path('configs/protocol.v1.json')
AXES = 'xyz'
G = 9.80665
PAM_CHEST = {'16g': slice(21, 24), '6g': slice(24, 27)}
PAM_LABELS = {0: 'transient/other', 1: 'lying', 2: 'sitting', 3: 'standing', 4: 'walking',
              5: 'running', 6: 'cycling', 7: 'Nordic walking', 9: 'watching TV', 10: 'computer work',
              11: 'car driving', 12: 'ascending stairs', 13: 'descending stairs', 16: 'vacuum cleaning',
              17: 'ironing', 18: 'folding laundry', 19: 'house cleaning', 20: 'playing soccer', 24: 'rope jumping'}
PAM_FIELDS = ['timestamp_s', 'activity_id', 'heart_rate_bpm'] + [
    f'{site}_{field}' for site in ('hand', 'chest', 'ankle') for field in (
        ['temperature_degC'] + [f'acc_{scale}_{axis}_m_s2' for scale in PAM_CHEST for axis in AXES]
        + [f'gyro_{axis}_rad_s' for axis in AXES] + [f'mag_{axis}_uT' for axis in AXES]
        + [f'orientation_invalid_{index}' for index in range(1, 5)])]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def tally(values):
    ids, counts = np.unique(values, return_counts=True)
    return {int(key): int(value) for key, value in zip(ids, counts)}


def axis_summary(samples, threshold):
    result = []
    for axis, values in zip(AXES, samples.T):
        finite = values[np.isfinite(values)]
        result.append({'axis': axis, 'nan': int(np.isnan(values).sum()), 'inf': int(np.isinf(values).sum()),
                       'min': float(finite.min()) if finite.size else None,
                       'max': float(finite.max()) if finite.size else None,
                       'abs_over_threshold': int((np.abs(finite) > threshold).sum())})
    return result


def matrix_row(dataset, partition, subject, counts, mapping, labels):
    return {'subject_id': f'{dataset}:{subject}', 'partition': partition, **{
        labels[unified]: counts.get(raw, 0) for raw, unified in mapping.items()}}


def audit_uci(root, mapping, labels):
    release_labels = dict(line.split(maxsplit=1) for line in
                          (root / 'activity_labels.txt').read_text().splitlines() if line.strip())
    names = {'WALKING': 'walking', 'WALKING_UPSTAIRS': 'upstairs', 'WALKING_DOWNSTAIRS': 'downstairs',
             'SITTING': 'sitting', 'STANDING': 'standing', 'LAYING': 'lying'}
    check({int(raw): names[name] for raw, name in release_labels.items()} ==
          {raw: labels[unified] for raw, unified in mapping.items()}, 'UCI label mapping differs from release')
    seen = defaultdict(list)
    rows, counts, subjects = [], {}, {}
    for split in ('train', 'test'):
        folder = root / split
        subject = np.loadtxt(folder / f'subject_{split}.txt', dtype=np.int64, ndmin=1)
        y = np.loadtxt(folder / f'y_{split}.txt', dtype=np.int64, ndmin=1)
        check(len(y) == len(subject) and set(y) == set(mapping), f'UCI metadata mismatch: {split}')
        x = np.stack([np.loadtxt(folder / 'Inertial Signals' / f'total_acc_{a}_{split}.txt', ndmin=2)
                      for a in AXES], axis=-1)
        check(x.shape == (len(y), 128, 3), f'UCI signal shape mismatch: {split}')
        subjects[split] = set(map(int, subject))
        for user in sorted(subjects[split]):
            rows.append(matrix_row('uci_har', split, user, tally(y[subject == user]), mapping, labels))
        for user, label, window in zip(subject, y, x):
            seen[hashlib.sha256(window.tobytes()).digest()].append((split, int(user), int(label)))
        finite = np.isfinite(x).all(axis=(1, 2))
        counts[split] = {'shape_windows_time_axes': list(x.shape), 'subjects': len(subjects[split]),
                         'raw_label_counts': tally(y), 'windows_nonfinite': int((~finite).sum()),
                         'axis_g': axis_summary(x.reshape(-1, 3), 2),
                         'scale_threshold_g_diagnostic': 2,
                         'exact_adjacent_half_matches_same_subject_label': int(((subject[:-1] == subject[1:]) &
                             (y[:-1] == y[1:]) & (x[:-1, 64:] == x[1:, :64]).all(axis=(1, 2))).sum())}
    overlap = subjects['train'] & subjects['test']
    check(not overlap, 'Official UCI partitions share subjects')
    duplicates = [members for members in seen.values() if len(members) > 1]
    return {'partitions': counts, 'release_labels': release_labels, 'record_id': 'unknown',
            'subject_overlap': sorted(overlap), 'exact_duplicate_groups': len(duplicates),
            'exact_duplicate_extra_windows': sum(len(x) - 1 for x in duplicates),
            'duplicates_across_users': sum(len({v[1] for v in x}) > 1 for x in duplicates),
            'duplicates_across_original_partitions': sum(len({v[0] for v in x}) > 1 for x in duplicates)}, rows


def constant_runs(labels, invalid_step, valid):
    """Return half-open valid spans of one label and continuous timestamp."""
    cuts = np.flatnonzero(np.r_[True, invalid_step | (labels[1:] != labels[:-1]) |
                               (valid[1:] != valid[:-1]), True])
    start, stop = cuts[:-1], cuts[1:]
    return start[valid[start]], stop[valid[start]]


def candidate_rows(y, valid, irregular, mapping):
    starts, stops = constant_runs(y, irregular, valid & np.isin(y, list(mapping)))
    sizes = stops - starts
    return {raw: {'finite_rows': int(((y == raw) & valid).sum()),
                  'runs': int((y[starts] == raw).sum()),
                  'runs_shorter_than_256': int(((y[starts] == raw) & (sizes < 256)).sum()),
                  'potential_nonoverlap_256_raw_windows': int((sizes[y[starts] == raw] // 256).sum())}
            for raw in mapping}


def audit_pam_file(path, mapping):
    frame = pd.read_csv(path, sep=r'\s+', header=None, dtype=np.float64)
    check(frame.shape[1] == len(PAM_FIELDS) and isinstance(frame.index, pd.RangeIndex),
          f'{path}: expected 54 fields per row and no implicit index')
    values = frame.to_numpy(copy=False)
    t, label = values[:, 0], values[:, 1]
    check(len(t) >= 2 and np.isfinite(t).all(), f'{path}: invalid timestamps')
    check(np.isfinite(label).all() and np.equal(label, np.floor(label)).all(), f'{path}: invalid labels')
    y = label.astype(np.int64)
    raw_counts = tally(y)
    check(set(raw_counts) <= set(PAM_LABELS), f'{path}: unknown label')
    dt = np.diff(t)
    irregular = (dt < 0.005) | (dt > 0.015)
    common = np.isin(y, list(mapping))
    ranges = {}
    for scale, columns in PAM_CHEST.items():
        x = values[:, columns]
        valid = np.isfinite(x).all(axis=1)
        limit = int(scale[:-1]) * G
        ranges[scale] = {'nominal_threshold_m_s2': limit, 'axis_all': axis_summary(x, limit),
                         'axis_common': axis_summary(x[common], limit),
                         'common_rows_any_nonfinite': int((common & ~valid).sum()),
                         'common_rows_nominal_over_range': int((common & (np.abs(x) > limit).any(axis=1)).sum()),
                         'common_runs_by_label': candidate_rows(y, valid, irregular, mapping)}
    return {'rows': len(y), 'raw_label_counts': raw_counts,
            'missing_by_column': dict(zip(PAM_FIELDS, map(int, np.isnan(values).sum(axis=0)))),
            'inf_by_column': dict(zip(PAM_FIELDS, map(int, np.isinf(values).sum(axis=0)))),
            'timestamp_s_first_last': [float(t[0]), float(t[-1])], 'median_dt_s': float(np.median(dt)),
            'min_dt_s': float(dt.min()), 'max_dt_s': float(dt.max()),
            'timestamp_nonincreasing': int((dt <= 0).sum()), 'timestamp_gt_15ms': int((dt > 0.015).sum()),
            'timestamp_positive_lt_5ms': int(((dt > 0) & (dt < 0.005)).sum()),
            'timestamp_and_payload_exact_adjacent_duplicates': int((
                (values[1:] == values[:-1]) | (np.isnan(values[1:]) & np.isnan(values[:-1]))).all(axis=1).sum()),
            'activity_boundaries': int((y[1:] != y[:-1]).sum()), 'chest': ranges}


def audit_pam(root, mapping, labels):
    names = {**PAM_LABELS, 12: 'upstairs', 13: 'downstairs'}
    check(all(names[raw] == labels[unified] for raw, unified in mapping.items()), 'PAMAP2 mapping mismatch')
    rows, clean, records = [], [], []
    for split in ('Protocol', 'Optional'):
        for path in sorted((root / split).glob('subject*.dat')):
            match = re.fullmatch(r'subject(\d+)', path.stem)
            check(match is not None, f'Unexpected PAMAP2 subject filename: {path.name}')
            subject = int(match[1])
            print(f'Audit {split}/{path.name}', flush=True)
            result = audit_pam_file(path, mapping)
            records.append({'record_id': f'{split}/{path.name}', 'partition': split, 'subject': subject,
                            'file': digest(path), **result})
            rows.append(matrix_row('pamap2', split, subject, result['raw_label_counts'], mapping, labels))
            for scale, entry in result['chest'].items():
                for raw, coverage in entry['common_runs_by_label'].items():
                    clean.append({'subject_id': f'pamap2:{subject}', 'partition': split, 'range': scale,
                                  'activity': labels[mapping[raw]], **coverage})
    summaries = {}
    for split in ('Protocol', 'Optional'):
        files = [record for record in records if record['partition'] == split]
        check(files, f'No PAMAP2 {split} files')
        totals = Counter()
        missing = Counter()
        for item in files:
            totals.update(item['raw_label_counts'])
            missing.update(item['missing_by_column'])
        summaries[split] = {'records': len(files), 'subjects': len({item['subject'] for item in files}),
                            'rows': sum(totals.values()), 'raw_label_counts': dict(sorted(totals.items())),
                            'common_rows': sum(totals[raw] for raw in mapping),
                            'missing_by_column': dict(missing),
                            'total_nan_cells': missing.total(),
                            'total_inf_cells': sum(sum(item['inf_by_column'].values()) for item in files),
                            'median_dt_s_range': [min(i['median_dt_s'] for i in files), max(i['median_dt_s'] for i in files)],
                            **{key: sum(item[key] for item in files) for key in (
                                'timestamp_nonincreasing', 'timestamp_gt_15ms', 'timestamp_positive_lt_5ms',
                                'timestamp_and_payload_exact_adjacent_duplicates', 'activity_boundaries')},
                            'chest_common': {scale: {key: sum(item['chest'][scale][key] for item in files)
                                for key in ('common_rows_any_nonfinite', 'common_rows_nominal_over_range')}
                                for scale in PAM_CHEST}}
    return {'partitions': summaries, 'records': records, 'raw_label_dictionary': PAM_LABELS}, rows, clean


def write_csv(name, rows):
    path = OUTPUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    started = datetime.now(timezone.utc)
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    mappings = {name: {int(raw): unified for raw, unified in mapping.items()}
                for name, mapping in config['label_mapping'].items()}
    labels = config['labels']
    for mapping in mappings.values():
        check(set(mapping.values()) == set(range(len(labels))) and len(mapping) == len(labels),
              'Unified mapping must be bijective')
    uci_path, = (RAW / 'uci_har/extracted').rglob('activity_labels.txt')
    pam_path, = (RAW / 'pamap2/extracted').rglob('Protocol')
    uci, uci_rows = audit_uci(uci_path.parent, mappings['uci_har'], labels)
    pam, pam_rows, clean = audit_pam(pam_path.parent, mappings['pamap2'], labels)
    report = {'purpose': 'data integrity and descriptive audit only', 'started_utc': started.isoformat(),
              'completed_utc': datetime.now(timezone.utc).isoformat(),
              'command': [sys.executable, '-m', 'src.data.audit'], 'python': platform.python_version(),
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'config': digest(CONFIG), 'audit_script': digest(Path(__file__).relative_to(Path.cwd())),
              'archives': {key: json.loads((MANIFEST / f'{key}_archive.json').read_text())['outer']
                           for key in mappings}, 'label_mapping_checked': mappings,
              'uci_har': uci, 'pamap2': pam}
    write_csv('uci_har_subject_activity.csv', uci_rows)
    write_csv('pamap2_subject_activity.csv', pam_rows)
    write_csv('pamap2_finite_runs.csv', clean)
    write_json(OUTPUT / 'audit.json', report)
    print(f'Audit PASS: {len(uci_rows)} UCI subjects, {len(pam_rows)} PAMAP2 records', flush=True)


if __name__ == '__main__':
    main()

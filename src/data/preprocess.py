"""Native-device acceleration preprocessing, with source-only file reads."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import firwin, resample_poly

from src.data.audit import AXES, PAM_CHEST, PAM_LABELS, constant_runs

META = ['subject_id', 'domain_id', 'dataset_id', 'record_id', 'split', 'source_partition',
        'source_file', 'raw_start', 'raw_stop', 'filter_start', 'filter_stop']
TRAIN = 'source_train'
VALID = 'source_validation'


@lru_cache(maxsize=8)
def lowpass(input_hz, cutoff_hz, half_duration_s, beta):
    taps = 2 * round(input_hz * half_duration_s) + 1
    return firwin(taps, cutoff_hz, fs=input_hz, window=('kaiser', beta))


def downsample(values, input_hz, config, *, axis):
    rate = config['sampling_rate_hz']
    if input_hz % rate:
        raise ValueError('Stage A requires integer decimation')
    fir = config['fir']
    coeff = lowpass(input_hz, fir['cutoff_hz'], fir['half_duration_s'], fir['kaiser_beta'])
    return resample_poly(values, 1, input_hz // rate, axis=axis, window=coeff, padtype=fir['padding'])


@dataclass(frozen=True)
class Windows:
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame

    def take(self, indices):
        return Windows(self.X[indices], self.y[indices], self.metadata.iloc[indices].reset_index(drop=True))


def combine(blocks, size):
    if not blocks:
        return Windows(np.empty((0, 3, size), dtype=np.float32), np.empty(0, dtype=np.int64),
                       pd.DataFrame(columns=META))
    return Windows(np.concatenate([block.X for block in blocks]), np.concatenate([block.y for block in blocks]),
                   pd.concat([block.metadata for block in blocks], ignore_index=True))


def read_uci(access, config):
    size = config['window_samples']
    params = config['uci_har']
    mapping = config['label_mapping']['uci_har']
    raw_size = size * params['input_rate_hz'] // config['sampling_rate_hz']
    partitions = {}
    for label in ('train', 'test'):
        y = np.loadtxt(access.path('uci_har', f'{label}/y_{label}.txt'), dtype=np.int64, ndmin=1)
        users = np.loadtxt(access.path('uci_har', f'{label}/subject_{label}.txt'), dtype=np.int64, ndmin=1)
        if y.shape != users.shape or (users <= 0).any() or not set(y) <= mapping.keys():
            raise ValueError(f'Invalid UCI-HAR labels or users in {label}')
        partitions[label] = y, users
    if set(partitions['train'][1]) & set(partitions['test'][1]):
        raise ValueError('UCI-HAR official subject splits overlap')

    blocks, exclusions = [], Counter()
    for label, (raw_y, users) in partitions.items():
        arrays = [np.loadtxt(access.path('uci_har', f'{label}/Inertial Signals/total_acc_{a}_{label}.txt'),
                             ndmin=2) for a in AXES]
        if any(axis.shape != (len(users), raw_size) for axis in arrays):
            raise ValueError(f'UCI-HAR signal shape does not align with metadata in {label}')
        acc = np.stack(arrays, axis=1)
        valid = np.isfinite(acc).all(axis=(1, 2))
        exclusions['nonfinite_official_windows'] += int((~valid).sum())
        indices = np.flatnonzero(valid)
        x = downsample(acc[valid] * params['gravity_m_s2'], params['input_rate_hz'], config, axis=2)
        subject = [f'uci_har:{user}' for user in users[indices]]
        split = TRAIN if label == 'train' else VALID
        # The released row is the window locator. It is not a continuous-record ID.
        meta = pd.DataFrame({'subject_id': subject, 'domain_id': subject, 'dataset_id': 'uci_har',
                             'record_id': 'unknown', 'split': split, 'source_partition': label,
                             'source_file': f'{label}/Inertial Signals/total_acc_{{x,y,z}}_{label}.txt',
                             'raw_start': indices, 'raw_stop': indices + 1,
                             'filter_start': indices, 'filter_stop': indices + 1})
        y = np.asarray([mapping[int(label_id)] for label_id in raw_y[valid]], dtype=np.int64)
        blocks.append(Windows(x.astype(np.float32), y, meta))
    groups = {TRAIN: tuple(f'uci_har:{u}' for u in sorted(set(partitions['train'][1]))),
              VALID: tuple(f'uci_har:{u}' for u in sorted(set(partitions['test'][1])))}
    exclusions['released_input_windows'] = sum(len(y) for y, _ in partitions.values())
    return combine(blocks, size), groups, dict(exclusions)


def pam_windows(times, raw_y, acc, config, *, subject, record, split):
    params = config['pamap2']
    mapping = config['label_mapping']['pamap2']
    rate = params['input_rate_hz']
    factor = rate // config['sampling_rate_hz']
    size, stride = config['window_samples'], params['stride_samples']
    needed = size * factor
    if not np.isfinite(times).all() or not set(raw_y) <= PAM_LABELS.keys() or not len(times):
        raise ValueError(f'Invalid timestamp or label in {record}')
    common = np.isin(raw_y, list(mapping))
    finite = np.isfinite(acc).all(axis=1)
    dt = np.diff(times)
    gap = (dt < params['timestamp_step_min_s']) | (dt > params['timestamp_step_max_s'])
    starts, stops = constant_runs(raw_y, gap, common & finite)
    counts = Counter(input_rows=len(times), transient_rows=int((raw_y == 0).sum()),
                     other_noncommon_rows=int((~common & (raw_y != 0)).sum()),
                     nonfinite_common_rows=int((common & ~finite).sum()), time_breaks=int(gap.sum()),
                     activity_changes=int((raw_y[1:] != raw_y[:-1]).sum()),
                     finite_common_runs=len(starts), runs_too_short=0, rows_in_short_runs=0,
                     unused_tail_rows=0, subjects_without_common_labels=int(not common.any()))
    blocks = []
    for start, stop in zip(starts, stops):
        length = stop - start
        if length < needed:
            counts['runs_too_short'] += 1
            counts['rows_in_short_runs'] += int(length)
            continue
        offsets = np.arange(0, length - needed + 1, stride * factor, dtype=np.int64)
        counts['unused_tail_rows'] += int(length - offsets[-1] - needed)
        filtered = downsample(acc[start:stop], rate, config, axis=0)
        index = offsets[:, None] // factor + np.arange(size)
        x = filtered[index].transpose(0, 2, 1).astype(np.float32)
        meta = pd.DataFrame({'subject_id': subject, 'domain_id': subject, 'dataset_id': 'pamap2',
                             'record_id': record, 'split': split, 'source_partition': 'Protocol',
                             'source_file': record, 'raw_start': start + offsets,
                             'raw_stop': start + offsets + needed, 'filter_start': start, 'filter_stop': stop})
        blocks.append(Windows(x, np.full(len(x), mapping[int(raw_y[start])], dtype=np.int64), meta))
    return combine(blocks, size), counts


def read_pam(access, config):
    columns = [0, 1, *range(PAM_CHEST['16g'].start, PAM_CHEST['16g'].stop)]
    records = []
    seen = set()
    for path in sorted(access.path('pamap2', 'Protocol').glob('subject*.dat')):
        match = re.fullmatch(r'subject(\d+)\.dat', path.name)
        if match is None:
            raise ValueError(f'Unexpected PAMAP2 record name: {path.name}')
        subject = f'pamap2:{int(match[1])}'
        if subject in seen:
            raise ValueError(f'Duplicate PAMAP2 subject record: {subject}')
        seen.add(subject)
        record = f'Protocol/{path.name}'
        data = pd.read_csv(access.path('pamap2', record), sep=r'\s+', header=None,
                           usecols=columns, dtype=np.float64).to_numpy()
        t, y, acc = data[:, 0], data[:, 1], data[:, 2:]
        if not np.isfinite(y).all() or not np.equal(y, np.floor(y)).all():
            raise ValueError(f'Invalid PAMAP2 raw label in {record}')
        records.append((subject, record, t, y.astype(np.int64), acc))
    eligible = sorted(subject for subject, _, _, y, _ in records
                      if np.isin(y, list(config['label_mapping']['pamap2'])).any())
    params = config['pamap2']
    n_val = params['validation_subjects']
    if not 0 < n_val < len(eligible):
        raise ValueError('Insufficient PAMAP2 subjects with common activities for grouped holdout')
    val = set(np.random.default_rng(params['seed']).choice(eligible, size=n_val, replace=False).tolist())
    groups = {TRAIN: tuple(u for u in eligible if u not in val), VALID: tuple(sorted(val))}
    blocks, counts = [], Counter()
    for subject, record, times, y, acc in records:
        split = VALID if subject in val else TRAIN if subject in groups[TRAIN] else None
        windows, stats = pam_windows(times, y, acc, config, subject=subject, record=record, split=split)
        if len(windows.X):
            blocks.append(windows)
        counts.update(stats)
    counts['protocol_records'] = len(records)
    return combine(blocks, config['window_samples']), groups, dict(counts)

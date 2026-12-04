"""Source-only arrays, subject groups and train-fitted standardization."""

import hashlib
from dataclasses import dataclass, replace

import numpy as np

from src.data.preprocess import META, TRAIN, VALID, Windows, read_pam, read_uci
from src.data.protocol import SourceAccess, settings


@dataclass(frozen=True)
class SubjectSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]

    def __post_init__(self):
        if not self.train or not self.validation:
            raise ValueError('Both source partitions need at least one subject')
        if len(set(self.train + self.validation)) != len(self.train) + len(self.validation):
            raise ValueError('Repeated subject within or across split lists')

    @property
    def subjects(self):
        return set(self.train + self.validation)

    def for_partition(self, split):
        if split == TRAIN:
            return self.train
        if split == VALID:
            return self.validation
        raise PermissionError(f'This API serves only source train and source validation, got {split}')


def validate_windows(windows, source, config, split):
    x, y, metadata = windows.X, windows.y, windows.metadata
    n = len(metadata)
    if x.shape != (n, 3, config['window_samples']) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('Invalid shape, dtype or non-finite acceleration')
    if y.shape != (n,) or y.dtype != np.int64 or not np.isin(y, range(len(config['labels']))).all():
        raise ValueError('Invalid unified labels')
    if list(metadata.columns) != META or metadata.isna().any().any():
        raise ValueError('Missing or malformed window metadata')
    if set(metadata.dataset_id) != {source} or not metadata.subject_id.str.startswith(f'{source}:').all():
        raise PermissionError('Window metadata includes a non-source dataset or invalid user namespace')
    if not metadata.domain_id.eq(metadata.subject_id).all():
        raise ValueError('Source domain must be the namespaced subject')
    for name in (TRAIN, VALID):
        observed = set(metadata.loc[metadata.split.eq(name), 'subject_id'])
        if observed != set(split.for_partition(name)):
            raise ValueError(f'Output subjects differ from assigned {name} group: {observed}')
    if set(metadata.split) != {TRAIN, VALID}:
        raise PermissionError('Unexpected split in source data')
    if metadata.duplicated(['source_file', 'raw_start', 'raw_stop']).any():
        raise ValueError('Repeated source window locator')
    columns = ['raw_start', 'raw_stop', 'filter_start', 'filter_stop']
    if any(metadata[key].dtype.kind not in 'iu' for key in columns):
        raise ValueError('Window coordinates must be integers')
    if ((metadata.filter_start < 0) | (metadata.raw_start < metadata.filter_start) |
            (metadata.raw_stop > metadata.filter_stop)).any():
        raise ValueError('Window extends beyond the filtering segment')
    width = metadata.raw_stop - metadata.raw_start
    if source == 'pamap2':
        if (metadata.record_id.eq('unknown').any() or not metadata.record_id.eq(metadata.source_file).all()
                or not metadata.source_partition.eq('Protocol').all()):
            raise ValueError('Invalid PAMAP2 record metadata')
        record_counts = metadata.groupby('record_id')[['subject_id', 'split']].nunique()
        if (record_counts > 1).any().any():
            raise ValueError('A continuous record spans subjects or splits')
        factor = config['pamap2']['input_rate_hz'] // config['sampling_rate_hz']
        stride = config['pamap2']['stride_samples'] * factor
        if not width.eq(config['window_samples'] * factor).all() or (
                (metadata.raw_start - metadata.filter_start) % stride != 0).any():
            raise ValueError('PAMAP2 raw window support or stride is incorrect')
    elif (not metadata.record_id.eq('unknown').all() or not width.eq(1).all()
          or not metadata.filter_start.eq(metadata.raw_start).all()
          or not metadata.filter_stop.eq(metadata.raw_stop).all()):
        raise ValueError('UCI-HAR must retain each original window as one row, with unknown record ID')
    seen = {}
    for window, subject in zip(x, metadata.subject_id):
        key = hashlib.sha256(window.tobytes()).digest()
        owner = seen.setdefault(key, subject)
        if owner != subject:
            raise ValueError('Exact signal duplicate across subjects; investigate before splitting')


@dataclass(frozen=True)
class ZScore:
    mean: np.ndarray
    scale: np.ndarray
    constant_axes: np.ndarray
    n_windows: int
    fit_subjects: tuple[str, ...]
    source_dataset: str

    def apply(self, windows):
        metadata = windows.metadata
        if not metadata.dataset_id.eq(self.source_dataset).all() or not metadata.split.isin((TRAIN, VALID)).all():
            raise PermissionError('Source normalizer cannot transform target data')
        belongs_to_fit = metadata.subject_id.isin(self.fit_subjects)
        if not belongs_to_fit.eq(metadata.split.eq(TRAIN)).all():
            raise ValueError('Batch roles do not match the normalizer training subjects')
        x = ((windows.X - self.mean[None, :, None]) / self.scale[None, :, None]).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Standardization produced non-finite values')
        return Windows(x, windows.y, windows.metadata)


@dataclass(frozen=True)
class SourceData:
    access: SourceAccess
    windows: Windows
    split: SubjectSplit
    exclusions: dict

    def with_fold(self, split):
        if split.subjects != set(self.split.train):
            raise ValueError('CV folds must partition the current source training cohort only')
        return replace(self, split=split)

    def loso(self):
        """Leave one training subject out without consuming the outer validation cohort."""
        users = sorted(self.split.train)
        if len(users) < 2:
            return
        for user in users:
            yield SubjectSplit(tuple(other for other in users if other != user), (user,))

    def partition(self, split, *, limit=None, dataset=None):
        if dataset is not None and dataset != self.access.source:
            raise PermissionError('Target dataset unavailable through the source API')
        users = self.split.for_partition(split)
        indices = np.flatnonzero(self.windows.metadata.subject_id.isin(users).to_numpy())
        if limit is not None:
            if limit < 1:
                raise ValueError('Batch limit must be positive')
            indices = indices[:limit]
        batch = self.windows.take(indices)
        batch.metadata['split'] = split
        return batch

    def fit_normalizer(self):
        """Pool time points in this split's source-training windows only."""
        train = self.partition(TRAIN)
        mean = train.X.mean(axis=(0, 2), dtype=np.float64)
        scale = train.X.std(axis=(0, 2), dtype=np.float64)
        constant = scale == 0
        return ZScore(mean, np.where(constant, 1.0, scale), constant, len(train.X), self.split.train, self.access.source)


def load_source(direction, *, source_root=None):
    config = settings()
    access = SourceAccess.for_direction(direction, source_root=source_root)
    reader = read_uci if access.source == 'uci_har' else read_pam
    windows, groups, exclusions = reader(access, config)
    split = SubjectSplit(groups[TRAIN], groups[VALID])
    validate_windows(windows, access.source, config, split)
    return SourceData(access, windows, split, exclusions)

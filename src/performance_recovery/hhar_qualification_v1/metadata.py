"""P-H0 field projection and local-time counts. Never decodes sensor fields."""
from collections import Counter, defaultdict


def allowed_member(name, cfg):
    return name in cfg['csv_members']


def project(line):
    # Locate delimiters without copying or decoding the three sensor fields.
    commas = []
    start = 0
    for _ in range(9):
        found = line.find(b',', start)
        if found < 0:
            raise ValueError('Expected ten columns')
        commas.append(found)
        start = found + 1
    if line.find(b',', start) >= 0:
        raise ValueError('Unexpected extra column')
    bounds = [-1] + commas + [len(line)]
    try:
        return tuple(line[bounds[i] + 1:bounds[i + 1]].strip().decode('ascii')
                     for i in (0, 1, 2, 6, 7, 8, 9))
    except UnicodeDecodeError:
        raise ValueError('Non-ASCII metadata') from None


def split_role(user, model, cfg):
    groups = cfg['proposed_partition_for_metadata_feasibility_only']
    for kind in ('users', 'models'):
        sets = [set(groups[role + '_' + kind]) for role in ('train', 'validation', 'test')]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Partition groups overlap')
    for role in ('train', 'validation', 'test'):
        if user in groups[role + '_users'] and model in groups[role + '_models']:
            return role
    return 'quarantine'


def summarize(stream, cfg, digest=None):
    header_line = stream.readline(cfg['max_line_bytes'] + 1)
    if digest is not None:
        digest.update(header_line)
    header = header_line.strip().decode('ascii').split(',')
    if header != cfg['csv_header']:
        raise ValueError('Unexpected CSV schema')
    counts = Counter()
    missing = Counter()
    last = {}
    segments = []
    clocks = defaultdict(lambda: {'nonpositive_creation': 0, 'negative_arrival': 0,
                                 'creation_dt_histogram': Counter(), 'arrival_dt_histogram': Counter()})
    limits = cfg['continuity']
    dt_bins = [0, 1000000, 2500000, 5000000, 10000000, 20000000, 40000000, 100000000, 1000000000]
    arrival_bins = [0, 1, 2, 5, 10, 20, 40, 100, 1000, 2000]
    rows = unlabelled = 0
    while True:
        line = stream.readline(cfg['max_line_bytes'] + 1)
        if not line:
            break
        if digest is not None:
            digest.update(line)
        rows += 1
        if len(line) > cfg['max_line_bytes']:
            raise ValueError(f'Overlong CSV row {rows}')
        try:
            index, arrival, creation, user, model, device, label = project(line)
            index, arrival, creation = int(index), int(arrival), int(creation)
        except ValueError:
            raise ValueError(f'Invalid metadata at row {rows}') from None
        for name, value in zip(['User', 'Model', 'Device', 'gt'], [user, model, device, label]):
            if not value or value == 'null':
                missing[name] += 1
        if label in cfg['unlabelled_tokens']:
            unlabelled += 1
        key = user, model, device
        counts[key + (label,)] += 1
        previous = last.get(key)
        new = previous is None
        if previous is not None:
            dc, da = creation - previous['creation_stop'], arrival - previous['arrival_stop']
            clock = clocks[key]
            clock['nonpositive_creation'] += dc <= 0
            clock['negative_arrival'] += da < 0
            clock['creation_dt_histogram'][str(next((b for b in dt_bins if dc <= b), 'above_1e9'))] += 1
            clock['arrival_dt_histogram'][str(next((b for b in arrival_bins if da <= b), 'above_2000'))] += 1
            new = (label != previous['label'] or dc <= 0 or da < 0
                   or dc > limits['creation_gap_raw_units'] or da > limits['arrival_gap_raw_units'])
        if new:
            previous = {'user': user, 'model': model, 'device': device, 'label': label,
                        'segment': len(segments), 'rows': 0, 'row_start': rows, 'row_stop': rows,
                        'index_start': index, 'index_stop': index,
                        'creation_start': creation, 'creation_stop': creation,
                        'arrival_start': arrival, 'arrival_stop': arrival}
            segments.append(previous)
            last[key] = previous
        previous.update(rows=previous['rows'] + 1, row_stop=rows, index_stop=index,
                        creation_stop=creation, arrival_stop=arrival)
    return {'rows': rows, 'unlabelled_rows': unlabelled, 'missing_metadata': dict(missing),
            'counts': [{'user': u, 'model': m, 'device': d, 'label': c, 'rows': n}
                       for (u, m, d, c), n in sorted(counts.items())],
            'clocks': [{'user': u, 'model': m, 'device': d, **value}
                       for (u, m, d), value in sorted(clocks.items())],
            'segments': segments,
            'signal_fields': 'NOT_DECODED_NOT_CONVERTED_NOT_SUMMARIZED',
            'physical_sessions': 'UNKNOWN; local metadata continuity blocks only'}

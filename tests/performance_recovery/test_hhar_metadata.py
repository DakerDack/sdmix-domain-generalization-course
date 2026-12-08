import io
import hashlib
import json
import unittest
import os
import tempfile
import zipfile
from collections import Counter, defaultdict
from unittest.mock import patch
from pathlib import Path

from src.performance_recovery.hhar_qualification_v1.metadata import project, summarize, split_role, allowed_member
from src.performance_recovery.hhar_qualification_v1.audit_metadata import run
from src.performance_recovery.hhar_qualification_v1.acquire_metadata_archive import acquire
from src.performance_recovery.hhar_qualification_v1.qualify import qualify
from src.performance_recovery.hhar_qualification_v1.summarize_metadata import run as compact_metadata

CFG = json.loads(Path('configs/performance_recovery/hhar_qualification_v1/access.json').read_text(encoding='utf8'))
HEADER = b'Index,Arrival_Time,Creation_Time,x,y,z,User,Model,Device,gt\n'


class MetadataTests(unittest.TestCase):
    def test_signal_columns_are_not_decoded_or_numeric(self):
        row = b'1,1000,2000000000,DO_NOT_DECODE,\xff\xfe,NaN,a,nexus4,nexus4_1,sit\n'
        self.assertEqual(project(row), ('1', '1000', '2000000000', 'a', 'nexus4', 'nexus4_1', 'sit'))
        report = summarize(io.BytesIO(HEADER + row), CFG)
        text = json.dumps(report)
        self.assertNotIn('DO_NOT_DECODE', text)
        self.assertNotIn('NaN', text)
        self.assertEqual(report['rows'], 1)
        digest = hashlib.sha256()
        summarize(io.BytesIO(HEADER + row), CFG, digest)
        self.assertEqual(digest.hexdigest(), hashlib.sha256(HEADER + row).hexdigest())

    def test_only_exact_phone_activity_members_allowed(self):
        self.assertTrue(allowed_member('Activity recognition exp/Phones_accelerometer.csv', CFG))
        for name in ['Still exp/Phones_accelerometer.csv', 'Watch_accelerometer.csv', '../Phones_accelerometer.csv']:
            self.assertFalse(allowed_member(name, CFG))

    def test_malformed_rows_do_not_echo_signal_values(self):
        secret = b'SECRET_SENSOR_VALUE'
        for row in [b'1,2,3,' + secret + b'\n', b'1,2,3,' + secret + b',4,5,a,nexus4,nexus4_1,sit,extra\n']:
            with self.assertRaises(ValueError) as ctx:
                project(row)
            self.assertNotIn('SECRET', str(ctx.exception))

    def test_header_mismatch_refused(self):
        with self.assertRaises(ValueError):
            summarize(io.BytesIO(HEADER.replace(b'Creation_Time', b'wrong')), CFG)

    def test_continuity_breaks_and_missing_metadata_preserved(self):
        records = [(0, 1000, 0, 'sit'), (1, 1010, 10000000, 'sit'),
                   (2, 1020, 10000000, 'sit'), (3, 1030, 20000000, 'stand'),
                   (4, 4000, 4000000000, 'stand'), (5, 4010, 4010000000, 'null')]
        rows = [f'{i},{arrival},{creation},x,y,z,a,nexus4,nexus4_1,{label}\n'.encode()
                for i, arrival, creation, label in records]
        report = summarize(io.BytesIO(HEADER + b''.join(rows)), CFG)
        self.assertEqual(report['rows'], 6)
        self.assertEqual(sum(s['rows'] for s in report['segments']), 6)
        self.assertEqual(len(report['segments']), 5)
        self.assertEqual(report['unlabelled_rows'], 1)

    def test_no_user_or_model_leaks_through_other_cross_cells(self):
        self.assertEqual(split_role('a', 'nexus4', CFG), 'train')
        self.assertEqual(split_role('f', 's3mini', CFG), 'validation')
        self.assertEqual(split_role('h', 'samsungold', CFG), 'test')
        for user, model in [('h', 'nexus4'), ('a', 'samsungold'), ('f', 'nexus4'), ('a', 's3mini')]:
            self.assertEqual(split_role(user, model, CFG), 'quarantine')
        bad = json.loads(json.dumps(CFG))
        bad['proposed_partition_for_metadata_feasibility_only']['test_users'].append('a')
        with self.assertRaises(ValueError):
            split_role('a', 'nexus4', bad)

    def test_cli_exact_archive_hash_and_quarantine_with_synthetic_zip(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                config_file = Path('configs/performance_recovery/hhar_qualification_v1/access.json')
                config_file.parent.mkdir(parents=True)
                config_file.write_text(json.dumps(CFG), encoding='utf8')
                root = Path('.tools/hhar_qualification_v1')
                (root / 'raw').mkdir(parents=True)
                archive_file = root / 'raw/activity.zip'
                with zipfile.ZipFile(archive_file, 'w') as archive:
                    archive.writestr('Phones_accelerometer.csv', HEADER + b'1,1,1,not_numeric,\xff,NEVER,a,nexus4,nexus4_1,sit\n')
                    archive.writestr('Watch_accelerometer.csv', b'FORBIDDEN_MUST_NOT_BE_PARSED')
                acquisition = {'activity_path': archive_file.as_posix(),
                               'activity_sha256': hashlib.sha256(archive_file.read_bytes()).hexdigest(),
                               'access_config_sha256': hashlib.sha256(config_file.read_bytes()).hexdigest()}
                file = root / 'acquisition.json'
                file.write_text(json.dumps(acquisition), encoding='utf8')
                with patch('subprocess.check_output', side_effect=[b'', 'f' * 40 + '\n']):
                    run('f' * 40)
                execution = json.loads((root / 'metadata/execution.json').read_text(encoding='utf8'))
                self.assertEqual(set(execution['files']), {'Phones_accelerometer'})
                self.assertTrue(execution['files']['Phones_accelerometer']['zip_crc_verified'])
                acquisition['activity_sha256'] = '0' * 64
                file.write_text(json.dumps(acquisition), encoding='utf8')
                with patch('subprocess.check_output', side_effect=[b'', 'f' * 40 + '\n']):
                    with self.assertRaisesRegex(ValueError, 'pre-read fingerprint'):
                        run('f' * 40)
                with patch('subprocess.check_output', return_value=b' M changed'):
                    with self.assertRaisesRegex(ValueError, 'clean committed tree'):
                        run('f' * 40)
            finally:
                os.chdir(previous)

    def test_acquisition_uses_official_zip_and_only_readme_documentation(self):
        previous = Path.cwd()
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, 'w') as archive:
            archive.writestr('readme.txt', 'Synthetic metadata documentation')
            archive.writestr('Watch_accelerometer.csv', b'MUST_NOT_BE_INTERPRETED')
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                config_file = Path('configs/performance_recovery/hhar_qualification_v1/access.json')
                config_file.parent.mkdir(parents=True)
                config_file.write_text(json.dumps(CFG), encoding='utf8')
                response = io.BytesIO(payload.getvalue())
                response.status = 200
                response.url = CFG['official_activity_alternative']
                with patch('urllib.request.urlopen', return_value=response) as request:
                    acquire()
                self.assertEqual(request.call_args.args[0], CFG['official_activity_alternative'])
                root = Path('.tools/hhar_qualification_v1')
                info = json.loads((root / 'acquisition.json').read_text(encoding='utf8'))
                self.assertEqual(info['activity_sha256'], hashlib.sha256(payload.getvalue()).hexdigest())
                docs = json.loads((root / 'documentation.json').read_text(encoding='utf8'))
                self.assertEqual(set(docs), {'readme.txt'})
                with self.assertRaises(FileExistsError):
                    acquire()
            finally:
                os.chdir(previous)

    def test_all_user_model_six_class_cells_required_without_dropping(self):
        data = {'rows': 432000, 'unlabelled_rows': 0, 'counts': [], 'segments': []}
        for u in CFG['expected_users']:
            for m in CFG['expected_models']:
                for label in CFG['expected_native_labels']:
                    for i in [1, 2]:
                        data['counts'].append({'user': u, 'model': m, 'device': m + '_' + str(i),
                                               'label': label, 'rows': 1000})
                    data['segments'].append({'user': u, 'model': m, 'label': label,
                                              'creation_start': 0, 'creation_stop': 30000000000})
        result = qualify(data, CFG)
        self.assertEqual(result['passed_cells'], 216)
        self.assertTrue(result['coverage_gate_under_frozen_raw_time_convention'])
        data['counts'] = [r for r in data['counts'] if (r['user'], r['model'], r['label']) != ('h', 'samsungold', 'stand')]
        result = qualify(data, CFG)
        self.assertEqual(result['required_cells'], 216)
        self.assertEqual(result['passed_cells'], 215)
        self.assertFalse(result['coverage_gate_under_frozen_raw_time_convention'])
        self.assertEqual(len(result['missing_instance_cells']), 2)

    def test_compact_existing_metadata_without_any_zip_or_csv(self):
        previous = Path.cwd()
        data = summarize(io.BytesIO(HEADER + b'1,1,1,NEVER,\xff,HIDDEN,a,nexus4,nexus4_1,sit\n'), CFG)
        # Exercise two timing-summary updates using synthetic metadata only.
        data['segments'][0]['creation_stop'] = 40000000000
        data['segments'][0]['arrival_stop'] = 40001
        data['segments'].append(dict(data['segments'][0]))
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                config_file = Path('configs/performance_recovery/hhar_qualification_v1/access.json')
                config_file.parent.mkdir(parents=True)
                config_file.write_text(json.dumps(CFG), encoding='utf8')
                root = Path('.tools/hhar_qualification_v1/downloaded')
                (root / 'metadata').mkdir(parents=True)
                for name in ['acquisition.json', 'documentation.json', 'metadata/execution.json']:
                    (root / name).write_text('{}', encoding='utf8')
                for name in ['Phones_accelerometer', 'Phones_gyroscope']:
                    (root / 'metadata' / (name + '.json')).write_text(json.dumps(data), encoding='utf8')
                compact_metadata()
                output = Path('.tools/hhar_qualification_v1/summary')
                result = json.loads((output / 'Phones_accelerometer_metadata.json').read_text(encoding='utf8'))
                self.assertEqual(result['counts'], data['counts'])
                self.assertEqual(result['segments_aggregated'][0]['segments'], 2)
                self.assertNotIn('HIDDEN', json.dumps(result))
                self.assertFalse(list(Path('.').rglob('*.csv')))
            finally:
                os.chdir(previous)

    def test_archived_compact_metadata_independently_matches_all_coverage_cells(self):
        root = Path('artifacts/performance_recovery/hhar_qualification_v1')
        for name in ['Phones_accelerometer', 'Phones_gyroscope']:
            data = json.loads((root / (name + '_metadata.json')).read_text(encoding='utf8'))
            report = json.loads((root / (name + '_coverage.json')).read_text(encoding='utf8'))
            counts, blocks = Counter(), Counter()
            spans = defaultdict(int)
            for row in data['counts']:
                counts[row['user'], row['model'], row['label']] += row['rows']
            for row in data['segments_aggregated']:
                key = row['user'], row['model'], row['label']
                spans[key] = max(spans[key], row['max_creation_span_raw'])
                blocks[key] += row['segments']
            self.assertEqual(sum(counts.values()), report['rows'])
            self.assertEqual(sum(blocks.values()), report['total_segments'])
            self.assertEqual(len(report['cells']), 216)
            for cell in report['cells']:
                key = cell['user'], cell['model'], cell['label']
                self.assertEqual(cell['rows'], counts[key])
                self.assertEqual(cell['blocks'], blocks[key])
                self.assertEqual(cell['longest_creation_span_raw'], spans[key])
                rule = CFG['coverage_qualification']
                self.assertEqual(cell['pass_fixed_raw_thresholds'],
                                 counts[key] >= rule['minimum_rows_per_user_model_class']
                                 and spans[key] >= rule['minimum_longest_contiguous_creation_span_raw_units'])
            self.assertEqual(report['passed_cells'], sum(c['pass_fixed_raw_thresholds'] for c in report['cells']))
        primary = json.loads((root / 'Phones_accelerometer_coverage.json').read_text(encoding='utf8'))
        self.assertEqual(primary['passed_cells'], 143)
        self.assertFalse(primary['coverage_gate_under_frozen_raw_time_convention'])


if __name__ == '__main__':
    unittest.main()

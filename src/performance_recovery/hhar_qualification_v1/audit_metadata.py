"""Approved P-H0 CLI. No signal decoder, data window builder, or model imports."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time
import zipfile

from .metadata import allowed_member, summarize


def run(freeze_commit):
    cfg_path = Path('configs/performance_recovery/hhar_qualification_v1/access.json')
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    if subprocess.check_output(['git', 'status', '--porcelain']).strip():
        raise ValueError('Metadata audit requires a clean committed tree')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if head != freeze_commit:
        raise ValueError('Must run the committed pre-access version')
    root = Path('.tools/hhar_qualification_v1')
    acquisition = json.loads((root / 'acquisition.json').read_text(encoding='utf8'))
    archive_path = Path(acquisition['activity_path'])
    if archive_path.resolve().parent != (root / 'raw').resolve():
        raise PermissionError('Only this audit quarantine is accessible')
    config_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    if acquisition['access_config_sha256'] != config_sha:
        raise ValueError('Acquisition access contract changed')
    with archive_path.open('rb') as stream:
        archive_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if archive_sha != acquisition['activity_sha256']:
        raise ValueError('Archive differs from pre-read fingerprint')
    destination = root / 'metadata'
    destination.mkdir(exist_ok=False)
    started = time.time()
    report = {'freeze_commit': freeze_commit, 'config_sha256': config_sha,
              'activity_sha256': archive_sha, 'files': {}, 'failures': [],
              'signal_values': 'NOT_DECODED_NOT_CONVERTED_NOT_INSPECTED',
              'USC_HAD': 'HOLDOUT_NOT_OPENED', 'model_fits': 0}
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            report['archive_directory'] = [{'name': i.filename, 'bytes': i.file_size,
                                             'crc32': format(i.CRC, '08x')} for i in members]
            selected = [i for i in members if allowed_member(i.filename, cfg)]
            if len({Path(i.filename).name for i in selected}) != len(selected):
                raise ValueError('Duplicate phone member names')
            for item in selected:
                print('AUDIT_METADATA_ONLY', item.filename, item.file_size, flush=True)
                digest = hashlib.sha256()
                with archive.open(item) as stream:
                    result = summarize(stream, cfg, digest)
                name = Path(item.filename).stem
                file = destination / (name + '.json')
                file.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
                report['files'][name] = {'metadata_path': file.as_posix(), 'rows': result['rows'],
                                        'csv_sha256': digest.hexdigest(), 'zip_crc_verified': True}
                print('COMPLETE', name, result['rows'], 'metadata rows', flush=True)
            if 'Phones_accelerometer' not in report['files']:
                raise ValueError('No allowed phone acceleration member')
    except Exception as error:
        report['failures'].append({'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        report['elapsed_seconds'] = time.time() - started
        (destination / 'execution.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-commit', required=True)
    run(parser.parse_args().freeze_commit)

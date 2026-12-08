"""Official activity ZIP to an ignored quarantine; documentation, never signals."""
from pathlib import Path
import hashlib
import json
import time
import urllib.request
import zipfile


def acquire():
    cfg_path = Path('configs/performance_recovery/hhar_qualification_v1/access.json')
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    root = Path('.tools/hhar_qualification_v1')
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / 'activity.zip'
    if path.exists():
        raise FileExistsError('Existing quarantine archive preserved')
    record = {'url': cfg['official_activity_alternative'], 'activity_path': path.as_posix(),
              'access_config_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
              'started_unix_seconds': time.time(), 'status': 'STARTED'}
    try:
        digest = hashlib.sha256()
        count = 0
        with urllib.request.urlopen(record['url'], timeout=90) as response, path.open('xb') as output:
            record.update(http_status=response.status, final_url=response.url)
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > 2 * 1024 ** 3:
                    raise ValueError('Archive exceeds fixed 2GiB acquisition budget')
                digest.update(block)
                output.write(block)
        record.update(bytes=count, activity_sha256=digest.hexdigest())
        with zipfile.ZipFile(path) as archive:
            record['directory'] = [{'name': i.filename, 'bytes': i.file_size,
                                    'crc32': format(i.CRC, '08x')} for i in archive.infolist()]
            docs = {}
            for item in archive.infolist():
                if Path(item.filename).name in cfg['documentation_basenames'] and item.file_size < 1024 * 1024:
                    content = archive.read(item)
                    docs[item.filename] = {'sha256': hashlib.sha256(content).hexdigest(),
                                           'text': content.decode('utf8')}
            # Full original documentation stays in the private Actions artifact, not public Git.
            (root / 'documentation.json').write_text(json.dumps(docs, indent=2), encoding='utf8')
        record['status'] = 'PASS_ARCHIVE_DIRECTORY_AND_PRE_READ_SHA'
        print('ACQUIRED_OFFICIAL_ACTIVITY_ZIP', count, digest.hexdigest(), flush=True)
        print('DOC_NAMES', list(docs), flush=True)
    except Exception as error:
        record.update(status='FAILED', failure={'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        record['elapsed_seconds'] = time.time() - record['started_unix_seconds']
        (root / 'acquisition.json').write_text(json.dumps(record, indent=2), encoding='utf8')


if __name__ == '__main__':
    acquire()

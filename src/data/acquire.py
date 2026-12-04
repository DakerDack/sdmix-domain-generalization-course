"""Fetch and verify official archives. Run from the project root with -m."""

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

RAW = Path('data/raw')
OUTPUT = Path('artifacts/data_manifest/stage_a_audit')
UCI = 'https://archive.ics.uci.edu'
DATASETS = {
    'uci_har': (240, 'human+activity+recognition+using+smartphones', '10.24432/C54S4K'),
    'pamap2': (231, 'pamap2+physical+activity+monitoring', '10.24432/C5NW2H'),
    'dsads': (256, 'daily+and+sports+activities', '10.24432/C5C59F'),
}


def digest(path):
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256')
    return {'path': path.as_posix(), 'bytes': path.stat().st_size, 'sha256': sha.hexdigest()}


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def check_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not names or any(
            name.startswith('/') or '\\' in name or ':' in name or '..' in PurePosixPath(name).parts
            for name in names
        ):
            raise ValueError(f'Empty archive or unsafe member path: {path}')
        bad = archive.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f'{path}: CRC check failed for {bad}')
        return names


def unpack(path, destination, *, overwrite=False):
    names = check_archive(path)
    with zipfile.ZipFile(path) as archive:
        for name in names:
            if name.endswith('/'):
                continue
            output = destination / name
            if not overwrite and output.is_file() and output.stat().st_size == archive.getinfo(name).file_size:
                import zlib
                with output.open('rb') as stream:
                    crc = 0
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        crc = zlib.crc32(block, crc)
                if crc == archive.getinfo(name).CRC:
                    continue
            output.parent.mkdir(parents=True, exist_ok=True)
            partial = output.with_suffix(output.suffix + '.partial')
            with archive.open(name) as source, partial.open('wb') as target:
                shutil.copyfileobj(source, target)
            partial.replace(output)
    return names


def acquire(dataset):
    number, slug, doi = DATASETS[dataset]
    url = f'{UCI}/static/public/{number}/{slug}.zip'
    directory = RAW / dataset
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / f'{dataset}_{number}.zip'
    reused = archive.exists()
    if reused:
        try:
            check_archive(archive)
        except (zipfile.BadZipFile, ValueError) as exc:
            print(f'FAILED existing archive check: {exc}', flush=True)
            reused = False
    if not reused:
        partial = archive.with_suffix('.zip.partial')
        subprocess.run(['curl.exe' if shutil.which('curl.exe') else 'curl', '--fail', '--location',
                        '--silent', '--show-error', '--retry', '3', '--retry-all-errors',
                        '--connect-timeout', '20', '--max-time', '900', '--output', str(partial), url], check=True)
        check_archive(partial)
        partial.replace(archive)
    directory_out = directory / 'extracted'
    names = unpack(archive, directory_out)
    nested = []
    pending = [directory_out / n for n in names if n.lower().endswith('.zip')]
    while pending:
        inner = pending.pop()
        members = unpack(inner, inner.parent)
        nested.append({**digest(inner), 'crc': 'PASS', 'entries': len(members)})
        pending.extend(inner.parent / n for n in members if n.lower().endswith('.zip'))
    record = {
        'dataset': dataset, 'url': url, 'doi': doi, 'verified_utc': datetime.now(timezone.utc).isoformat(),
        'license': 'CC BY 4.0 (UCI catalog)', 'license_source': f'{UCI}/dataset/{number}/{slug if dataset != "dsads" else "daily"}',
        'outer': {**digest(archive), 'crc': 'PASS', 'entries': len(names)},
        'nested': nested, 'reused': reused, 'extracted_root': directory_out.as_posix(),
    }
    write_json(OUTPUT / f'{dataset}_archive.json', record)
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    acquire(parser.parse_args().dataset)


if __name__ == '__main__':
    main()

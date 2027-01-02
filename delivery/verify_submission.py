"""Offline submission verification. Standard library only; no model or sensor data loading."""
import os
from pathlib import Path
import subprocess
import sys

from prepare_replay_snapshot import inspect

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__ or sys.version_info[:2] not in [(3, 12), (3, 13)]:
        raise SystemExit('Use Python 3.12 or 3.13 without -O')
    if not (ROOT / 'SOURCE.sha256').is_file():
        raise SystemExit('Export source first: python -B reports/handoff/export_replay_v2.py; then run in the printed directory')
    files, restore = inspect(ROOT)
    print(f'Source manifest PASS: {len(files)} files; {len(restore)} known newline differences.', flush=True)
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    for script in ['scripts/verify_delivery.py', 'scripts/verify_g3_replay_v2_public.py']:
        subprocess.run([sys.executable, '-X', 'utf8', '-B', script], cwd=ROOT, env=env, check=True)
    print('PASS: submission evidence verified. No training, target inference or download.')


if __name__ == '__main__':
    main()

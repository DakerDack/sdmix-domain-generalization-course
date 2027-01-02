"""Fresh worker process per job: audit hooks must never persist across directions."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import check_plan, event, memory_available, read, run_id, sha, train, write, now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['worker', 'remaining'])
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    plan = check_plan()
    if args.mode == 'worker':
        train(plan['jobs'][args.index])
        return
    amendment = HERE / 'launch_amendment.json'
    if not amendment.exists():
        write(amendment, {'created_utc': now(), 'parent_plan_sha256': sha(HERE / 'plan.json'),
                          'reason': 'Persistent audit hook in reused process rejects opposite source. Use one fresh process per job.',
                          'algorithm_data_budget_selection_changed': False, 'maximum_workers': 2,
                          'launcher_sha256': sha(Path(__file__)),
                          'first_failed_attempt_updates': 0})
    else:
        assert read(amendment)['launcher_sha256'] == sha(Path(__file__))
    queue = []
    for i, job in enumerate(plan['jobs']):
        identifier = run_id(job); out = HERE / 'runs' / identifier
        if (out / 'result.json').exists():
            assert read(out / 'result.json')['epochs'] == 50
            continue
        if out.exists():
            assert (out / 'failure.json').exists()
            assert not (out / 'history.jsonl').exists(), 'Partial training must not be silently restarted'
            weights = HERE / 'checkpoints' / identifier
            assert not list(weights.glob('*.pt'))
            backup = HERE / 'failed_attempts' / identifier
            assert not backup.exists()
            assert all(path.resolve().is_relative_to(HERE.resolve()) for path in [out, weights, backup])
            backup.mkdir(parents=True)
            shutil.move(str(out), str(backup / 'run'))
            shutil.move(str(weights), str(backup / 'checkpoints'))
            event('ZERO_UPDATE_FAILED_ATTEMPT_PRESERVED', job=job, path=str(backup.relative_to(HERE)), optimizer_updates=0)
        queue.append((i, job))
    active = []
    logs = HERE / 'dispatch_logs'; logs.mkdir(exist_ok=True)
    while queue or active:
        capacity = 1 if memory_available() < 1.5 * 2**30 else 2
        while queue and len(active) < capacity:
            index, job = queue.pop(0)
            file = (logs / f'{run_id(job)}.txt').open('x', encoding='utf-8')
            event('TRAIN_START_FRESH_WORKER', job=job, active_before=len(active), available_memory_bytes=memory_available())
            process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), 'worker', '--index', str(index)],
                                       cwd=HERE.parents[1], stdout=file, stderr=subprocess.STDOUT,
                                       env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8'})
            active.append((process, job, file)); print('RUN fresh', run_id(job), flush=True)
        for process, job, file in list(active):
            code = process.poll()
            if code is None: continue
            file.close(); active.remove((process, job, file))
            if code != 0:
                event('TRAIN_FAILED_FRESH_WORKER', job=job, exit_code=code)
                for other, other_job, other_file in active:
                    other.wait(); other_file.close()
                raise RuntimeError(f'Failed {run_id(job)}; evidence preserved')
            result = read(HERE / 'runs' / run_id(job) / 'result.json')
            event('TRAIN_COMPLETE_FRESH_WORKER', job=job, seconds=result['total_seconds'])
            print('DONE fresh', run_id(job), round(result['total_seconds'], 2), flush=True)
        if active: sleep(1)


if __name__ == '__main__':
    main()

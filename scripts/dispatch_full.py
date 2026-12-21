"""Run frozen jobs in separate processes. Never replace a failed or partial run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

plan = json.loads(Path("configs/paper_full_v2.json").read_text())
root = Path(".tools/paper_full/runs")


def execute(job):
    name, recipe, hold, seed = job
    path = root/name/recipe/str(hold)/str(seed)
    if (path/"result.json").exists():
        saved = json.loads((path/"result.json").read_text())
        return saved["checkpoint"] == hashlib.sha256((path/"best.pt").read_bytes()).hexdigest()
    log = root/("_".join(map(str, job))+".log")
    if path.exists() or log.exists():
        print("Inspect prior attempt", job, flush=True)
        return False
    with log.open("x") as f:
        t = time.monotonic()
        print("Start", job, flush=True)
        code = subprocess.call([sys.executable, "-m", "src.full_v2", name, recipe,
                                "--hold", str(hold), "--seed", str(seed)],
                               stdout=f, stderr=subprocess.STDOUT)
        print("Exit", code, job, round(time.monotonic()-t), flush=True)
        return code == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    root.mkdir(exist_ok=True)
    tasks = [(name, recipe, h, seed)
             for seed in plan["seeds"] for h in range(5)
             for name in ["person", "position", "pam", "shar"] if h < plan["datasets"][name]
             for recipe in (plan["person_recipes"] if name == "person" else [plan["other_recipe"]])]
    with ThreadPoolExecutor(args.workers) as pool:
        sys.exit(int(not all(list(pool.map(execute, tasks)))))

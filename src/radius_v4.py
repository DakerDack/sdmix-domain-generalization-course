"""One contrast against V3 raw. Run each fit in an isolated process."""
import json
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np
import torch

from src import replay_fast as fast, replay_v3 as v

root = Path(".tools/radius_v4")
archive = Path("artifacts/paper_replay_v3/runs.jsonl")
plan = Path("docs/paper_reproduction/radius_v4_plan.md")
jobs = [(name, "raw", block, h, seed)
        for name, block, count in [("position", 2, 1), ("shar", 0, 4)]
        for h in range(count) for seed in (7, 17, 27)]


def mean_radius(features, labels, centers, style):
    if style != "avg":
        raise ValueError(style)
    d = torch.sqrt(torch.sum(torch.square(features - centers[labels]), dim=1))
    counts = torch.bincount(labels, minlength=len(centers))
    return torch.zeros_like(counts, dtype=d.dtype).index_add_(0, labels, d) / counts.clamp_min(1)


def references():
    if v.sha(archive) != "87db19e8497f108b62dc94694770eb06af9c7e6a595da852ac42e70880faa3b4":
        raise ValueError("V3 results changed")
    return {tuple(r["meta"]["job"]): r for r in map(json.loads, archive.read_text().splitlines())}


def fit(job, smoke=False):
    from alg.algs.SDMix import SDMix
    if job not in jobs:
        raise ValueError(job)
    out = root / ("smoke" if smoke else "runs") / v.key(job)
    out.mkdir(parents=True)
    try:
        v.old.check()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        ref = references()[job]
        meta = dict(job=job, smoke=smoke, config=v.sha(v.cfg), inputs=v.sha(v.work/"inputs.json"),
                    code=v.sha(Path(v.__file__)), fast=v.sha(Path(fast.__file__)),
                    runner=v.sha(Path(__file__)), plan=v.sha(plan), baseline=ref["checkpoint"],
                    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version.split()[0])
        for k in ("config", "inputs", "code", "torch", "numpy", "python"):
            if meta[k] != ref["meta"][k]:
                raise ValueError(k)
        if meta["fast"] != "f81ab43579092c887f4d4ca95d0a8db455e54904605d992802b59afe8cdb2fc1":
            raise ValueError("backend")
        v.write(out/"origin.json", meta)
        original = fast.distances
        ratios = []

        def formula(z, y, centers, style):
            m = mean_radius(z, y, centers, style)
            if len(ratios) < len(ref["train"]):
                b = original(z, y, centers, style)
                ratios.append(dict(batch_max=b.tolist(), global_mean=m.tolist()))
            return m

        with patch.object(SDMix, "update_r", fast.update_r), patch.object(
                fast, "distances", original if smoke else formula):
            row = v.train(job, out, smoke)
        if smoke:
            assert row["trace"][0] == ref["trace"][0] and "confusion" not in row
        else:
            for k in ("updates", "train", "valid", "period", "params", "parameters", "style"):
                assert row[k] == ref[k], k
        v.write(out/"result.json", dict(meta=meta, initial=ratios, **row))
    except Exception:
        (out/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    if sys.argv[1] == "all":
        from concurrent.futures import ThreadPoolExecutor
        for i in (0, 3):
            r = json.loads((root/"smoke"/v.key(jobs[i])/"result.json").read_text())
            assert r["meta"]["runner"] == v.sha(Path(__file__))

        def launch(i):
            with (root/(v.key(jobs[i])+".log")).open("x") as log:
                subprocess.run([sys.executable, "-B", "-m", "src.radius_v4", str(i)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            print(v.key(jobs[i]), "done", flush=True)

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(launch, range(len(jobs))))
    else:
        fit(jobs[int(sys.argv[1])], "--smoke" in sys.argv)

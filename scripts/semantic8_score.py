"""Score only locked Fig. 8d/e Semantic checkpoints. Existing records are never rescored."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path.cwd()))
import torch
from scripts import semantic8_train as trainer
from scripts.score_usc68 import score

out = trainer.out


def main():
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = json.loads((out/"lock.json").read_bytes())
    assert lock["plan"] == trainer.sha(out/"plan.json")
    assert lock["training"] == trainer.sha(out/"training.jsonl")
    plan = json.loads((out/"plan.json").read_bytes())
    assert plan == trainer.contract()
    logs = list(map(json.loads,(out/"training.jsonl").read_bytes().splitlines()))
    assert len(plan["jobs"]) == len(logs) == len(lock["weights"]) == 24
    for j,row in zip(plan["jobs"],logs):
        assert trainer.check(j,lock["plan"]) == row
        assert lock["weights"][j["id"]] == row["sha256"]
    trainer.publish(out/"score_lock.json",dict(lock=trainer.sha(out/"lock.json"),
        scripts={k:trainer.sha(Path(k)) for k in ["scripts/semantic8_score.py","scripts/score_usc68.py"]}))
    target = out/"scores"
    target.mkdir(exist_ok=True)
    for j,row in zip(plan["jobs"],logs):
        result = target/(j["id"]+".json")
        if result.exists():
            saved = json.loads(result.read_bytes())
            assert saved["job"] == j and saved["chosen"] == row["chosen"] and saved["sha256"] == row["sha256"]
            continue
        ck = torch.load(trainer.root/j["id"]/"best.pt",weights_only=True,map_location="cpu")
        prediction = score(j,ck)
        trainer.publish(result,dict(prediction,sha256=row["sha256"]))
    print("24 locked Semantic runs scored")


if __name__=="__main__":
    main()

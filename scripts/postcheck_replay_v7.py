"""Read-only, post-selection cross-checks on the nine CE source holdouts."""
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.controls_replay_v7 import bn, wrong_clip
from src.replay_v7 import v, work, out, key, lines, write_lines, load, forward


@torch.no_grad()
def check(r,ref):
    p = work/("ce_"+key(r))/"best.pt"
    assert key(r)==ref["job"] and v.sha(p)==ref["checkpoint"]
    net = load(r)
    net.load_state_dict(torch.load(p,weights_only=True)["weights"])
    x,y = v.t.source(r["hold"],"validate")
    pred = v.b.predict([net.network],x.flip(0),17).flip(0)
    assert v.b.cm(y,pred)==ref["cm"]
    layers = [forward(net,a) for a in x.split(64)]
    logits = torch.cat([net.classifier(q["embedding"]) for q in layers])
    wrong,clipped = wrong_clip(logits,y,net.classifier.fc.weight)
    assert torch.equal(logits.argmax(1),pred)
    dead = int((torch.cat([q["post2"] for q in layers]).flatten(1)==0).all(1).sum())
    return dict(job=key(r),wrong=wrong,hypothetical_wrong_clip=clipped,
                dead=dead,reversed_batch17=True)


if __name__=="__main__":
    v.setup()
    data = [check(r,q) for r,q in zip(bn,lines(out/"ce_scores.jsonl"),strict=True)]
    write_lines(out/"ce_postcheck.jsonl",data)
    print(data)

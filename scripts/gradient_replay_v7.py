"""Matched source-training gradients on locked weights. No optimizer or BN updates."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.replay_v7 import v, records, key, load, forward, floor, out, write_lines


def gradients(net,x,a,b,r1,r2):
    from loss.margin_loss import LargeMarginLoss
    vals = forward(net,x)
    f,u = vals["embedding"],vals["pre2"]
    logits = net.classifier(f)
    criterion = LargeMarginLoss(net.args.mixup_ld_margin,top_k=net.args.top_k,
                                loss_type=net.args.ldmarginlosstype,reduce="none")
    ma,mb = [criterion(logits,y,[f]) for y in (a,b)]
    ce,cb = [F.cross_entropy(logits,y,reduction="none") for y in (a,b)]
    t = r1.clamp_min(floor)
    t = t/(t+r2.clamp_min(floor))
    loss = dict(margin=t*ma+(1-t)*mb,uniform=(ma+mb)/2,ce=t*ce+(1-t)*cb)
    dead = (u<=0).flatten(1).all(1)
    result = dict(n=len(a),dead=int(dead.sum()),guarded=int(((r1<floor)|(r2<floor)).sum()),
                  both=int(((r1<floor)&(r2<floor)).sum()),extreme=int(((t<.01)|(t>.99)).sum()),
                  clipped=int(sum(((m==-10000)|(m==30000)).sum() for m in (ma,mb))))
    for name,value in loss.items():
        g,h = torch.autograd.grad(value.sum(),(f,u),retain_graph=True)
        fg,hg = g.norm(dim=1),h.flatten(1).norm(dim=1)
        assert (hg[dead]==0).all()
        result[name] = dict(loss=value.detach().mean().item(),embedding=fg.mean().item(),
                            pre2=hg.mean().item(),silent=int((fg==0).sum()),
                            blocked=int(((fg>0)&dead).sum()))
    return result


def probe(r):
    net = load(r)
    _,sets,_ = v.training_data("B",r["hold"])
    v.t.fast.update_r(net,[DataLoader(d,batch_size=64) for d in sets],19)
    net.eval()
    (x,a,_),(y,b,_) = [d.tensors for d in sets]
    # Both sources have the same label order. Rotate the second by one window.
    y,b = y.roll(1,0),b.roll(1)
    r1,r2 = net.class_r
    rows = [gradients(net,(x[i:i+64]+y[i:i+64])/2,a[i:i+64],b[i:i+64],
                      r1[a[i:i+64]],r2[b[i:i+64]]) for i in range(0,len(x),64)]
    return dict(job=key(r),radius=[r1.tolist(),r2.tolist()],batches=rows)


if __name__=="__main__":
    v.setup()
    write_lines(out/"gradients.jsonl",[probe(r) for r in records()])

"""Measure source fit and check archived validation scores at V3 selected weights."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_full_v2 import tab
from src import radius_v4 as r
from loss.margin_loss import LargeMarginLoss
from network.act_network import ActNetwork, var_size
from network.common_network import feat_bottleneck, feat_classifier


@torch.enable_grad()
def gradient_probe(net, features, y, params):
    _, top, gamma = params
    criterion = LargeMarginLoss(gamma,top_k=top,loss_type="avg_top_k",reduce="none")
    z = features.detach().requires_grad_()
    logits = net[2](z)
    loss = criterion(logits, y, [z])
    grad, = torch.autograd.grad(loss.sum(), z)
    assert torch.isfinite(grad).all()
    wrong = logits.argmax(1) != y
    confident = logits.softmax(1).amax(1) >= .99
    clipped = loss >= -criterion.dist_lower
    zero = (grad==0).all(1)
    return np.array([int(x.sum()) for x in (wrong, wrong & confident, wrong & clipped, wrong & zero)])


@torch.no_grad()
def evaluate(job, row):
    name, arm, block, hold, seed = job
    shar = name == "shar"
    n, channels, width = (17,3,992) if shar else (19,9,800)
    var_size[name] = dict(in_size=channels, ker_size=9, fc_size=width)
    net = torch.nn.Sequential(ActNetwork(name), feat_bottleneck(width,256,"bn"), feat_classifier(n,256))
    path = r.v.work/"runs"/r.v.key(job)/"best.pt"
    assert r.v.sha(path) == row["checkpoint"]
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["step"] == row["chosen"] and ck["mu"].item()==0 and ck["sigma"].item()==1
    net.load_state_dict({k.removeprefix("network."):v for k,v in ck["weights"].items() if k.startswith("network.")})
    net.eval()
    scores = []
    probe = np.zeros(4, dtype=int)
    batch_scores = []
    for layer in net.modules():
        if isinstance(layer,(torch.nn.BatchNorm1d,torch.nn.BatchNorm2d)):
            layer.track_running_stats = False
    for split in (0,1):
        domain_scores = []
        for d in range(4 if shar else 5):
            if d == hold:
                continue
            x,y = r.v.fetch(name, arm, block, d, split)
            chunks = [net[:2](a) for a in x.split(64)]
            pred = torch.cat([net[2](a).argmax(1) for a in chunks])
            domain_scores.append(int((pred==y).sum())/len(y))
            if split == 0:
                probe += gradient_probe(net, torch.cat(chunks), y, row["params"])
                net.train()
                per_batch = torch.cat([net(a).argmax(1) for a in x.split(64)])
                net.eval()
                batch_scores.append(int((per_batch==y).sum())/len(y))
        scores.append(float(np.mean(domain_scores)))
    assert abs(scores[1]-row["validation"])<1e-12
    assert all(torch.equal(v,ck["weights"]["network."+k]) for k,v in net.state_dict().items())
    return dict(data=name, arm=arm, block=block, hold=hold, seed=seed, selected=ck["step"],
                train=100*scores[0], valid=100*scores[1], archived_target=100*row["acc"],
                batch_stats_train=100*float(np.mean(batch_scores)), train_n=sum(row["train"]),
                wrong=probe[0], wrong_conf99=probe[1], wrong_clipped=probe[2], wrong_zero_grad=probe[3],
                checkpoint=row["checkpoint"])


if __name__ == "__main__":
    r.v.old.check()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [evaluate(j,x) for j,x in r.references().items() if j[1] in ("raw","balanced")]
    assert len(rows)==69
    tab(Path("artifacts/radius_v4/source_fit.csv"), rows, True)
    for name, arm in (("shar","raw"),("shar","balanced"),("position","raw")):
        group = [x for x in rows if (x["data"],x["arm"])==(name,arm)]
        print(name,arm,len(group),np.mean([[x[k] for k in ("train","valid","archived_target")] for x in group],axis=0))

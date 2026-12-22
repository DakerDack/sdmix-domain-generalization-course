"""Compare source-only radius, RNG, gradients, loss and Adam parameters."""
import copy
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.replay_fast import update_r
from src.replay_v3 import fetch, work, write, old, sha
from alg.algs.SDMix import SDMix
from alg.opt import get_optimizer
from network.act_network import var_size
from utils.util import get_args,set_random_seed
from torch.utils.data import TensorDataset,DataLoader

def check(arm):
    set_random_seed(7)
    args=get_args()
    args.dataset="position"
    args.num_classes=19
    args.algorithm="SDMix"
    args.domain_num=5
    args.mixupregtype="ld-margin"
    if arm=="max":
        args.normstyle="max"
    var_size["position"]=dict(in_size=9,ker_size=9,fc_size=800)
    loaders=[]
    for i in range(1,5):
        x,y=fetch("position",arm,2,i,0)
        loaders.append(DataLoader(TensorDataset(x,y,torch.full_like(y,i-1)),batch_size=64))
    net=SDMix(args)
    twin=copy.deepcopy(net)
    a,b=get_optimizer(net,args),get_optimizer(twin,args)
    state=torch.get_rng_state()
    start=time.monotonic()
    net.update_r(loaders,19)
    ref=time.monotonic()-start
    after=torch.get_rng_state()
    torch.set_rng_state(state)
    start=time.monotonic()
    update_r(twin,loaders,19)
    fast=time.monotonic()-start
    assert torch.equal(after,torch.get_rng_state())
    diff=(torch.tensor(net.class_r)-torch.stack(twin.class_r)).abs().max().item()
    assert diff==0,diff
    for _ in range(5):
        batch=[tuple(x[ix] for x in d.dataset.tensors) for d in loaders
               for ix in [torch.randint(len(d.dataset),(32,))]]
        state=torch.get_rng_state(),np.random.get_state()
        loss=net.update(batch,a,None)
        torch.set_rng_state(state[0])
        np.random.set_state(state[1])
        assert loss==twin.update(batch,b,None)
        for p,q in zip(net.parameters(),twin.parameters(),strict=True):
            assert torch.equal(p.grad,q.grad) and torch.equal(p,q)
    return dict(arm=arm,reference=ref,optimized=fast,max_radius_diff=diff,
                rng_equal=True,identical_gradient_loss_weight_steps=5)

if __name__=="__main__":
    old.check()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tests=[check(arm) for arm in ["raw","max","half"]]
    print(tests)
    write(work/"speed.json",dict(tests=tests,code=sha(Path("src/replay_fast.py"))))

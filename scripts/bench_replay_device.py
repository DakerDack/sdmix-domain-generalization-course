"""Time an isolated synthetic cross-position cycle on CPU or CUDA. No target data."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG","4096:8")
import torch
from torch.utils.data import DataLoader,TensorDataset

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.replay_fast import update_r
from src.replay_v3 import old, work, write

hybrid=sys.argv[1]=="hybrid"
device="cpu" if hybrid else sys.argv[1]
assert device in ("cpu","cuda")
sys.argv=["train.py"]
if device=="cuda":
    assert torch.cuda.is_available()
    original=Path("original/robustlearn/sdmix")
    for item in json.loads((old.work/"source.json").read_text()):
        assert old.v1.sha(original.parent/item["path"])==item["original_sha256"]
    sys.path.insert(0,str(original.resolve()))
else:
    old.check()
from alg.algs.SDMix import SDMix
from alg.opt import get_optimizer
from network.act_network import var_size
from utils.util import get_args,set_random_seed
from datautil.mydataloader import InfiniteDataLoader

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
args=get_args()
args.algorithm="SDMix"
args.mixupregtype="ld-margin"
args.num_classes=19
args.dataset="position"
args.domain_num=5
args.N_WORKERS=0
args.test_envs=[4]
var_size[args.dataset]=dict(in_size=9,ker_size=9,fc_size=800)
set_random_seed(7)
ds=[TensorDataset(torch.randn(4864,9,1,125),torch.arange(4864)%19,torch.full((4864,),i)) for i in range(4)]
batch=zip(*(InfiniteDataLoader(d,None,32,0) for d in ds))
full=[DataLoader(d,batch_size=64) for d in ds]
net=SDMix(args).to(device)
opt=get_optimizer(net,args)


def now():
    if device=="cuda" or hybrid:
        torch.cuda.synchronize()
    return time.monotonic()


def radius():
    if hybrid:
        # Training stays on CPU. Batch the GPU feature pass for radius estimation.
        from src.replay_fast import grouping,distances
        from alg.util import avgmeta
        net.eval()
        net.class_r=[]
        with torch.no_grad():
            net.featurizer.cuda()
            net.bottleneck.cuda()
            for loader in full:
                x,y,_=loader.dataset.tensors
                z=torch.cat([net.bottleneck(net.featurizer(part.cuda())) for part in x.split(512)]).cpu()
                means=[avgmeta() for _ in range(19)]
                for chunk,groups in zip(z.split(64),grouping(loader,19),strict=True):
                    for mean,ix in zip(means,groups):
                        if len(ix):
                            mean.update(len(ix),chunk[ix])
                centers=torch.stack([m.get_avg() for m in means])
                net.class_r.append(distances(z,y,centers,"avg"))
                for _ in range(4):
                    iter(loader)
            net.cpu()
        net.train()
    elif device=="cpu":
        update_r(net,full,19)
    else:
        net.update_r(full,19)


if hybrid:
    update_r(net,full,19)
    reference=torch.stack(net.class_r)
radius()
if hybrid:
    deviation=float((reference-torch.stack(net.class_r)).abs().max())
for _ in range(5):
    net.update(next(batch),opt,None)
start=now()
radius()
dt=now()-start
start=now()
for _ in range(152):
    net.update(next(batch),opt,None)
train=now()-start
start=now()
with torch.no_grad():
    net.eval()
    for d in ds:
        for x in d.tensors[0][:1216].split(64):
            net.predict(x.to(device)).argmax(1).cpu()
val=now()-start
row=dict(backend="vectorized_cpu" if device=="cpu" else "upstream_cuda",
         torch=str(torch.__version__),hardware="CPU" if device=="cpu" else torch.cuda.get_device_name(),
         radius_s=dt,updates152_s=train,validation_s=val,estimate_minutes=(151*dt+22801*train/152+229*val)/60)
if hybrid:
    row.update(backend="hybrid",hardware=torch.cuda.get_device_name(),max_radius_diff=deviation)
    device="hybrid"
print(row)
write(work/("probe_"+device+".json"),row)

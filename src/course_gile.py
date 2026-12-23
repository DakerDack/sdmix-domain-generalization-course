"""Source-validation adaptation of the hash-pinned public GILE SHAR reference."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zipfile

sys.path.insert(0,str(Path(".tools/replay_cuda").resolve()))
import torch
from torch import nn
from src import course_fill as c

config = Path("configs/course_gile.json")
cfg = json.loads(config.read_bytes())
work = c.work/"gile"
archive = Path(".tools/final9/gile2.zip")


class Unpool(nn.Module):
    """Non-overlapping (1,2) windows have unique absolute indices."""
    def __init__(self,width=None):
        super().__init__()
        self.width = width

    def forward(self,x,indices,output_size=None):
        width = self.width if output_size is None else output_size[-1]
        return x.new_zeros(*x.shape[:-1],width).scatter(-1,indices,x)


def model(name):
    import hashlib
    channels,length,classes = cfg["datasets"][name]
    if c.v1.sha(archive)!=cfg["archive"]:
        raise ValueError("Unexpected GILE archive")
    with zipfile.ZipFile(archive) as z:
        code = z.read("cross-person-HAR-main/model_GILE_shar.py")
    if hashlib.sha256(code).hexdigest()!=cfg["source"]:
        raise ValueError("Unexpected GILE module")
    # Only the pinned model definition. No upstream training or data-loading scripts.
    width = (length-3+15)//16
    s = code.decode().replace("640",str(width*64)).replace("64, 1, 10)",f"64, 1, {width})")
    scope = {}
    exec(compile(s,"model_GILE_shar.py","exec"),scope)
    args = SimpleNamespace(n_feature=channels,n_class=classes,d_AE=cfg["d_AE"],target_domain="1",
        x_dim=1152,n_domains=cfg["n_domains"],device="cuda",aux_loss_multiplier_y=cfg["aux"],
        aux_loss_multiplier_d=cfg["aux"],beta_x=cfg["beta"],beta_y=cfg["beta"],
        beta_d=cfg["beta"],weight_true=cfg["aux"],weight_false=cfg["aux"])
    net = scope["GILE"](args)
    for i in range(1,5):
        setattr(net.px,"un"+str(i),Unpool(length-3))
    return net,args


def step(net,args,opts,x,y,d,probe=False):
    for opt in opts:
        opt.zero_grad()
    loss,_ = net.loss_function(d,x,y)
    false = net.loss_function_false(args,d,x,y)
    if not torch.isfinite(loss+false):
        raise ValueError("nonfinite GILE loss")
    loss.backward()
    opts[0].step()
    if probe:
        grads = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    false.backward()
    if probe:
        assert grads and all(torch.equal(g,p.grad) for g,p in zip(grads,[p for p in net.parameters() if p.grad is not None]))
    opts[1].step()
    return loss.detach(),false.detach()


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("Need local GPU")


def smoke(name):
    torch.manual_seed(7)
    channels,length,classes = cfg["datasets"][name]
    net,args = model(name)
    opts = [torch.optim.Adam(net.parameters(),lr=v) for v in cfg["lr"]]
    x = torch.randn(64,channels,length,device="cuda").reshape(64,length,channels)
    y = torch.arange(64,device="cuda")%classes
    d = torch.zeros_like(y)
    with torch.no_grad():
        assert net(d,x,y)[0].shape==(64,1,length,channels)
    first = step(net,args,opts,x,y,d,True)
    torch.cuda.synchronize()
    t = time.monotonic()
    for _ in range(5):
        last = step(net,args,opts,x,y,d)
    torch.cuda.synchronize()
    return dict(first=[a.item() for a in first],last=[a.item() for a in last],
                seconds_per_step=(time.monotonic()-t)/5,parameters=sum(p.numel() for p in net.parameters()),
                peak=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    for name in cfg["datasets"]:
        first = smoke(name)
        print(name,first,flush=True)
        again = smoke(name)
        assert first["first"]==again["first"] and first["last"]==again["last"]
        print("determinism PASS",name,flush=True)

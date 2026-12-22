"""Execution-only CPU acceleration for the fixed replay_v3 position jobs."""
import sys
from pathlib import Path

import numpy as np
import torch

from src import replay_v3 as replay


def grouping(loader,n):
    # Each sequential loader represents a fixed source and fixed order.
    if not hasattr(loader,"radius_groups"):
        assert isinstance(loader.sampler,torch.utils.data.SequentialSampler)
        assert loader.batch_size==64 and not loader.drop_last and not loader.num_workers
        labels=loader.dataset.tensors[1].numpy()
        groups=[]
        for start in range(0,len(labels),64):
            y=labels[start:start+64]
            groups.append([torch.from_numpy(np.flatnonzero(y==k)) for k in range(n)])
        loader.radius_groups=groups
    return loader.radius_groups


def distances(features,labels,centers,style):
    # Match get_class_r: the maximum over *batch* averages or maxima.
    delta=features-centers[labels]
    d=torch.sqrt(torch.sum(torch.square(delta),dim=1)).numpy()
    rows=(len(d)+63)//64
    values=np.zeros((rows,len(centers)),np.float32)
    idx=(np.arange(len(d))//64,labels.numpy())
    if style=="avg":
        counts=np.zeros_like(values)
        np.add.at(counts,idx,1)
        np.add.at(values,idx,d)
        values/=np.maximum(counts,1)
    else:
        assert style=="max"
        np.maximum.at(values,idx,d)
    return torch.from_numpy(values.max(axis=0))


@torch.no_grad()
def update_r(self,loaders,n):
    from alg.util import avgmeta
    assert self.args.disttype=="2-norm"
    self.featurizer.eval()
    self.bottleneck.eval()
    self.class_r=[]
    for loader in loaders:
        x,y,_=loader.dataset.tensors
        chunks=[self.bottleneck(self.featurizer(a)) for a in x.split(64)]
        means=[avgmeta() for k in range(n)]
        for z,groups in zip(chunks,grouping(loader,n),strict=True):
            for mean,ix in zip(means,groups):
                if len(ix):
                    mean.update(len(ix),z[ix])
        centers=torch.stack([m.get_avg() for m in means])
        self.class_r.append(distances(torch.cat(chunks),y,centers,self.args.normstyle))
        # The published update_r iterates four loaders per source. Its domain_r
        # is never read by SDMix.update. Keep all four iterator RNG draws.
        for _ in range(4):
            iter(loader)
    self.featurizer.train()
    self.bottleneck.train()


if __name__=="__main__":
    from alg.algs.SDMix import SDMix
    job=(*sys.argv[1:3],*map(int,sys.argv[3:6]))
    if job[0]!="position":
        raise ValueError("Acceleration is restricted to position tasks")
    SDMix.update_r=update_r
    replay.run(job)
    folder=replay.work/"runs"/replay.key(job)
    replay.write(folder/"backend.json",dict(cpu_fast_sha=replay.sha(Path(__file__))))

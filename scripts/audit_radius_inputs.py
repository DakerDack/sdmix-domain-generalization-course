"""Read-only comparison of the V3 split caches to the two public raw packages."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import audit_full_inputs as prior
from src import replay_v3 as v


def shar():
    with ZipFile(".tools/final9/shar.zip") as z:
        def read(k):
            return loadmat(io.BytesIO(z.read("UniMiB-SHAR/data/"+k+".mat")))[k]
        x, y, names, full = map(read, ("acc_data", "acc_labels", "acc_names", "full_data"))
    keys = [s.item().strip() for s in names.flatten()][-17:]
    rows = prior.shar()
    for h, u in enumerate(v.c["shar_users"]):
        series = x[y[:,1] == u].reshape(-1, 3, 151)
        labels = y[y[:,1] == u][:, [0,2]].astype(int)
        tr, va = v.trials(labels)
        for k, idx in enumerate([tr, va, np.arange(len(labels))]):
            a, b = v.fetch("shar", "raw", 0, h, k)
            assert np.array_equal(a.numpy()[:,:,0], series[idx].astype("f"))
            assert np.array_equal(b.numpy(), labels[idx,0]-1)
        # Resolve each event to the full trial before counting shared raw samples.
        spans = []
        for (c, t), event in zip(labels, series, strict=True):
            raw = full[u-1,0][keys[c-1]][0,0].flatten()[t-1][:3]
            candidates = [np.clip(j+np.arange(-75,76),0,raw.shape[1]-1)
                          for j in np.flatnonzero(raw[0] == event[0,75])]
            matches = [ix for ix in candidates if np.array_equal(raw[:,ix],event)]
            assert len(matches) == 1
            spans.append({(int(c),int(t),int(j)) for j in matches[0]})

        def bounds(train, valid):
            used = set().union(*(spans[i] for i in train))
            shared = used & set().union(*(spans[i] for i in valid))
            return dict(shared_frames=len(shared), valid_overlap=sum(bool(spans[i]&used) for i in valid),
                        valid_n=len(valid), missing_valid=sorted(set(range(17))-set((labels[valid,0]-1).tolist())),
                        singletons=np.flatnonzero(np.bincount(labels[train,0]-1,minlength=17)==1).tolist())
        rows[h].update(grouped=bounds(tr,va), random_proxy=bounds(*v.shuffled(len(labels))))
        assert not rows[h]["grouped"]["shared_frames"]
    return dict(classes=keys, domains=rows, zip_sha=prior.plan["shar"])


def position():
    audit = prior.dsads()
    ref = v.old.v1.dsads().reshape(9120,5,9,125)
    coverage = np.zeros(9120, int)
    for block in range(3):
        tr, va, te = v.position_indices(block)
        assert np.array_equal(np.sort(np.r_[tr,va,te]),np.arange(9120))
        coverage[te] += 1
        for site in range(5):
            for k, idx in enumerate([tr, va, te]):
                a, b = v.fetch("position","raw",block,site,k)
                assert np.array_equal(a.numpy()[:,:,0],ref[idx,site].astype("f"))
                assert np.array_equal(b.numpy(),idx//60%19)
    assert np.all(coverage == 1)
    audit.update(verified_caches=45, held_once_per_site=len(coverage), synchronous_shared=0)
    return audit


if __name__ == "__main__":
    v.old.check()
    files = json.loads((v.old.work/"source.json").read_text())
    for f in files:
        assert prior.sha(Path("original/robustlearn")/f["path"]) == f["original_sha256"]
    v.write("artifacts/radius_v4/inputs.json", dict(shar=shar(), position=position(), source=files))

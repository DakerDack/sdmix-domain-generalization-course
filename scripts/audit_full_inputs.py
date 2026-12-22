"""Compare the training caches with independent readings of the raw archives."""
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

base = Path(".tools/paper_full")
plan = json.loads(Path("configs/paper_v1.json").read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shar():
    p = Path(".tools/final9/shar.zip")
    assert sha(p) == plan["shar"]
    with ZipFile(p) as z:
        full, names, x, y = [loadmat(io.BytesIO(z.read("UniMiB-SHAR/data/"+k+".mat")))[k]
                             for k in ["full_data","acc_names","acc_data","acc_labels"]]
    keys = [n.item().strip() for n in names.flatten()][-17:]
    results = []
    for i, user in enumerate([1,2,3,5]):
        counts = dict(block=0, interleaved=0, edge=0)
        mask = y[:,1] == user
        with np.load(base/"shar"/f"{i}_2.npz") as data:
            assert np.array_equal(data["x"], x[mask].reshape(-1,3,151).astype("f"))
            assert np.array_equal(data["y"], y[mask,0]-1)
        for row, (c,u,t) in zip(x[mask],y[mask].astype(int)):
            a = full[u-1,0][keys[c-1]][0,0].flatten()[t-1][:3]
            for kind, b in [("block", row.reshape(3,151)), ("interleaved", row.reshape(151,3).T)]:
                for j in np.flatnonzero(a[0] == b[0,75]):
                    ix = np.clip(j+np.arange(-75,76),0,a.shape[1]-1)
                    if np.array_equal(a[:,ix], b):
                        counts[kind] += 1
                        if kind == "block" and (j<75 or j+75>=a.shape[1]):
                            counts["edge"] += 1
                        break
        results.append(dict(domain=i,events=int(mask.sum()),**counts))
    return results


def pam():
    root = Path("data/raw/pamap2/extracted/PAMAP2_Dataset/Protocol")
    index = json.loads((base/"pam/index.json").read_text())
    out = []
    cols = [*range(4,7), *range(10,16), *range(21,24), *range(27,33),
            *range(38,41), *range(44,50)]
    for i, group in enumerate([[1,2],[3,4],[5,6],[7,8,9]]):
        frames = eligible = missing = full = continuous = 0
        by_label = {k:dict(frames=0,candidate=0,kept=0) for k in plan["pam_labels"]}
        for u in group:
            p = root/f"subject10{u}.dat"
            assert sha(p) == index["inputs"][p.name]
            rows = np.loadtxt(p, usecols=[0,1]+cols)
            frames += len(rows)
            eligible += int(np.isin(rows[:,1],plan["pam_labels"]).sum())
            times = np.diff(rows[:,0])
            cuts = np.flatnonzero((times<=0)|(times>0.015)|(np.diff(rows[:,1])!=0))+1
            for block in np.split(rows,cuts):
                if block[0,1] not in plan["pam_labels"]:
                    continue
                label = by_label[int(block[0,1])]
                label["frames"] += len(block)
                continuous += len(block)//200
                for start in range(0,len(block)-199,100):
                    full += 1
                    ok = int(np.isfinite(block[start:start+200,2:]).all())
                    missing += 1-ok
                    label["candidate"] += 1
                    label["kept"] += ok
        assert full-missing == index["records"][i*3+2]["shape"][0]
        counts = index["records"][i*3+2]["counts"]
        assert [v["kept"] for v in by_label.values()] == counts+[0]*(12-len(counts))
        out.append(dict(domain=i,frames=frames,eligible_12=eligible,nonoverlap=continuous,
                        by_label=by_label,
                        hop100=full,dropped=missing,kept=full-missing,
                        paper_table2_div200=[2963,3111,3100,3117][i]))
    return out


def dsads():
    folder = Path(".tools/course_sprint")
    archive = folder/"dsads_official.zip"
    digest = sha(archive)
    assert digest == json.loads((folder/"acquisition.json").read_text())["sha256"]
    for k in ("dsads_x","dsads_y"):
        assert sha(folder/"dsads"/(k+".npy")) == plan[k]
    x,y = [np.load(folder/"dsads"/f"dsads_{k}.npy",mmap_mode="r") for k in "xy"]
    n = 0
    with ZipFile(archive) as z:
        for u in range(8):
            for c in range(19):
                for t in range(60):
                    raw = z.read(f"data/a{c+1:02d}/p{u+1}/s{t+1:02d}.txt")
                    a = np.loadtxt(io.BytesIO(raw), delimiter=",")
                    assert a.shape == (125,45)
                    ix = slice(5*n,5*n+5)
                    assert np.array_equal(x[ix],a.T.reshape(5,9,125).astype(x.dtype))
                    assert np.array_equal(y[ix],[[c,u,j] for j in range(5)])
                    n += 1
    del x,y
    sys.path.insert(0,str((base.parent/"recovery/official_cpu/sdmix").resolve()))
    from datautil.actdata.cross_people import ActList
    from datautil.util import split_trian_val_test
    args = SimpleNamespace(test_envs=[0],seed=0)
    pairs = []
    for i in range(4):
        group = ActList(args,"dsads",".tools/course_sprint/",[2*i,2*i+1],i)
        with np.load(base/"person"/f"{i}_2.npz") as d:
            assert np.array_equal(d["x"],group.x.numpy()[:,:,0])
            assert np.array_equal(d["y"],group.labels)
        train,valid = split_trian_val_test(args,group)
        order = np.random.RandomState(0).permutation(len(group))
        for split,idx in [(train,order[:1824]),(valid,order[1824:])]:
            assert np.array_equal(split.x.numpy(),group.x.numpy()[idx])
            assert np.array_equal(split.labels,group.labels[idx])
        pairs.append([len(train),len(valid)])
        del group,train,valid
    return dict(zip_sha=digest,segments=n,matched_values=n*125*45,matched_site_labels=5*n,
                equal_ActList_splits=pairs,upstream_npy_equivalence="UNKNOWN")


if __name__ == "__main__":
    result = dict(shar=shar(), pam=pam(), dsads=dsads())
    print(json.dumps(result,indent=2))
    (base/"audit.json").write_text(json.dumps(result,indent=2)+"\n")

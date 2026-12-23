"""Audit DSADS at the archive and window-index level. No model selection."""
import hashlib
from pathlib import Path
import sys
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import audit_full_inputs
from src import replay_v6 as v


def overlap():
    n = 1+(7500-v.c["A"]["window"])//v.c["A"]["hop"]
    train,valid = v.t.v.shuffled(n*8*19)
    user_class,win = np.divmod(np.arange(n*8*19),n)
    start = user_class*7500+win*62
    assert np.all(start+125<=(user_class+1)*7500)
    frames = start[:,None]+np.arange(125)
    mask = np.zeros((2,1140000),bool)
    mask[0,frames[train]] = True
    mask[1,frames[valid]] = True
    shared = mask[0,frames[valid]].sum(1)
    return dict(per_record=n,train=len(train),select=len(valid),all=n*152,
                train_counts=np.bincount(user_class[train]%19).tolist(),
                select_counts=np.bincount(user_class[valid]%19).tolist(),
                shared_frames=int((mask[0]&mask[1]).sum()),
                select_any=int((shared>0).sum()),select_full=int((shared==125).sum()),
                synchronous_train=len(train),synchronous_select=len(valid),
                unused_tail_per_record=7500-125-(n-1)*62)


def upstream():
    rows = []
    for k in "xy":
        url = f"https://wjdcloud.blob.core.windows.net/dataset/lwdata/act/dsads/dsads/dsads_{k}.npy"
        try:
            with urllib.request.urlopen(urllib.request.Request(url,method="HEAD"),timeout=20) as r:
                rows.append(dict(url=url,status=r.status))
        except urllib.error.HTTPError as e:
            rows.append(dict(url=url,status=e.code,reason=e.reason))
    url = ("https://raw.githubusercontent.com/microsoft/robustlearn/"
           "e8318b68e04590bff7ffdc2ca230abfdb8555d71/ddlearn/data_preprocess/deal_dsads.py")
    with urllib.request.urlopen(url,timeout=20) as r:
        data = r.read()
        assert b"overlapsize=63" in data and b"stepsize = winsize-overlapsize" in data
        rows.append(dict(url=url,status=r.status,sha256=hashlib.sha256(data).hexdigest()))
    return rows


if __name__=="__main__":
    v.setup()
    report = dict(public=upstream(),raw=audit_full_inputs.dsads(),A=overlap())
    print(report)
    v.save(v.out/"inputs.json",report)

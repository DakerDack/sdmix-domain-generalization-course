"""Index-only audit. No sensor arrays, models or test outcomes."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def audit():
    rows = {}
    for hop in (62,62.5,63,125):
        starts = np.floor(np.arange(0,7500-125+1,hop)).astype(int)
        n = len(starts)*8*19
        ids = np.arange(n).reshape(8,19,len(starts))
        valid = np.random.RandomState(0).permutation(n)[int(.8*n):]
        alt = ids.transpose(1,0,2).flatten()[valid]
        common = np.intersect1d(valid,alt)
        mask = np.zeros(n,bool)
        mask[valid] = True
        shared = complete = frames = 0
        for record in mask.reshape(8*19,-1):
            train_frames,valid_frames = np.zeros((2,7500),bool)
            for a,flag in zip(starts,record):
                (valid_frames if flag else train_frames)[a:a+125] = True
            for a in starts[record]:
                shared += int(train_frames[a:a+125].any())
                complete += int(train_frames[a:a+125].all())
            frames += int((train_frames & valid_frames).sum())
        rows[str(hop)] = dict(per_record=len(starts),per_site=n,tail=int(7500-125-starts[-1]),
            validate=len(valid),shared=shared,fully_covered=complete,shared_frames=frames,
            valid_ids_sha256=sha256(valid.astype("<i8").tobytes()).hexdigest(),
            activity_first_common=int(common.size),activity_first_swaps=len(valid)-int(common.size))
    return rows


if __name__=="__main__":
    with Path("artifacts/replay_v7/indices.json").open("x",newline="\n") as f:
        json.dump(audit(),f,indent=2)
        f.write("\n")

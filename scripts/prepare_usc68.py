"""Private reconstruction of Tables 4 and 5. Run from repository root."""
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

root = Path(".tools/usc68")
out = Path("artifacts/usc68")
cfg = json.loads(Path("configs/usc68.json").read_bytes())
raw = {}
parts = {}
dropped = 0


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def record(p):
    raw[p.as_posix()] = sha(p)
    return p


def label(name,y):
    return next((i for i,a in enumerate(cfg["map"][name]) if y in a),None)


def windows(x,n):
    return np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::n//2]


def add(name,user,x,y,trial=0):
    global dropped
    if type(name) is int:
        key = f"t4-{name}"
        val = trial==cfg["usc_valid_trial"]
    else:
        key = "t5-"+str(cfg["datasets"].index(name))
        val = user in cfg["valid_people"][name]
    good = np.isfinite(x).all((1,2))
    dropped += int((~good).sum())
    for a in x[good]:
        parts.setdefault((key,int(val)),[]).append((a.astype("f4"),y,user,trial))


def usc():
    p = record(root/"USC-HAD.zip")
    assert raw[p.as_posix()]==cfg["usc_zip"]
    sizes = []
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None and len([k for k in z.namelist() if k.endswith(".mat")])==840
        for u in range(1,15):
            group = next(i for i,g in enumerate(cfg["groups"]) if u in g)
            size = 0
            for a,t in itertools.product(range(1,13),range(1,6)):
                b = z.read(f"USC-HAD/Subject{u}/a{a}t{t}.mat")
                x = loadmat(io.BytesIO(b),variable_names=["sensor_readings"])["sensor_readings"].astype("f8")
                assert x.shape[1]==6 and np.isfinite(x).all()
                w = windows(x,200)
                size += len(w)*200
                add(group,u,w,a-1,t)
                y = label("USC",a)
                if y is not None:
                    x[:,3:] *= np.pi/180
                    add("USC",u,windows(resample_poly(x,1,4,axis=0),50)[:len(w)],y,t)
            sizes.append(size)
    totals = [1401400,1478000,1522800,1038800]
    choices = [[s for n in range(1,15) for s in itertools.combinations(range(1,15),n)
                if sum(sizes[i-1] for i in s)==total] for total in totals]
    solutions = sorted(g for g in itertools.product(*choices) if sorted(sum(g,()))==list(range(1,15)))
    assert len(solutions)==3 and list(map(list,solutions[0]))==cfg["groups"]
    return solutions


def dsads():
    p = record(Path(".tools/course_sprint/dsads/dsads_x.npy"))
    q = record(p.with_name("dsads_y.npy"))
    ref = json.loads(Path("configs/paper_v1.json").read_bytes())
    assert raw[p.as_posix()]==ref["dsads_x"] and raw[q.as_posix()]==ref["dsads_y"]
    x = np.load(p).reshape(8,19,60,5,9,125)
    for u,a in itertools.product(range(8),range(19)):
        y = label("DSADS",a+1)
        if y is not None:
            for i,r in enumerate(x[u,a,:,0,:6]):
                z = r.T.astype("f8")
                z[:,:3] /= 9.80665
                add("DSADS",u+1,windows(z,50),y,i+1)


def uci():
    for fold in ("train","test"):
        base = Path("data/raw/uci_har/extracted/UCI HAR Dataset")/fold
        user,y = [np.loadtxt(record(base/f"{k}_{fold}.txt"),dtype=int) for k in ("subject","y")]
        x = np.stack([np.loadtxt(record(base/"Inertial Signals"/f"{k}_{a}_{fold}.txt"))
                      for k in ("total_acc","body_gyro") for a in "xyz"],axis=1)
        assert x.shape==(len(y),6,128)
        w = resample_poly(x[:,:,14:114],1,2,axis=2)
        for i,u in enumerate(user):
            add("UCI-HAR",int(u),w[i:i+1],label("UCI-HAR",y[i]),i+1)


def pam():
    base = Path("data/raw/pamap2/extracted/PAMAP2_Dataset/Protocol")
    for u in range(101,110):
        x = np.loadtxt(record(base/f"subject{u}.dat"),usecols=[0,1,21,22,23,27,28,29])
        dt = np.diff(x[:,0])
        cuts = np.flatnonzero((np.diff(x[:,1])!=0)|(dt>.015)|(dt<=0))+1
        for i,s in enumerate(np.split(x,cuts)):
            y = label("PAMAP2",s[0,1])
            if y is None or len(s)<200:
                continue
            s[:,2:5] /= 9.80665
            # Filter within the label/time run. Never interpolate across missing samples.
            add("PAMAP2",u,windows(resample_poly(s[:,2:],1,4,axis=0),50)[:len(s)//100-1],y,i+1)


def queue(files):
    rows = []
    g = json.loads(Path(cfg["gile"]).read_bytes())
    with open("artifacts/course_fill/before.csv",encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["status"]!="HOLD":
                continue
            t,m = r["table"],r["method"]
            h = int(r["target"]) if t=="4" else cfg["datasets"].index(r["target"])
            keys = [f"t{t}-{i}" for i in range(4) if i!=h]
            sizes = [files[k+"-0.npz"]["n"] for k in keys]
            if m=="GILE":
                steps = sum(n//g["batch"] for n in sizes)*g["epochs"]
            else:
                steps = min(sizes)*cfg["epochs"]//cfg["batch"]+1
            rows.append(dict(id=f"t{t}-{h}-{m}-{r['seed']}",table=int(t),hold=h,method=m,
                             seed=int(r["seed"]),sources=keys,updates=steps))
    expected = {f"t{t}-{h}-{m}-{s}" for t in (4,5) for h in range(4) for s in cfg["seeds"]
                for m in cfg["methods"]+(["GILE"] if t==4 else [])}
    assert len(rows)==len(expected)==204 and {j["id"] for j in rows}==expected
    return rows


if __name__=="__main__":
    solutions = usc()
    dsads()
    uci()
    pam()
    files = {}
    out.mkdir(parents=True,exist_ok=True)
    cache = root/"cache"
    cache.mkdir(exist_ok=True)
    for (key,k),values in sorted(parts.items()):
        a,y,u,t = map(np.stack,zip(*values))
        assert a.shape==(len(y),6,200 if key.startswith("t4") else 50)
        assert set(y)==set(range(12 if key.startswith("t4") else 6))
        p = cache/f"{key}-{k}.npz"
        tmp = io.BytesIO()
        np.savez(tmp,x=a,y=y.astype("i8"),user=u,trial=t)
        if p.exists():
            assert p.read_bytes()==tmp.getvalue()
        else:
            p.write_bytes(tmp.getvalue())
        files[p.name] = dict(n=len(y),support=np.bincount(y).tolist(),users=np.unique(u).tolist(),sha256=sha(p))
    assert len(files)==16
    for i in range(4):
        a,b = [files[f"t5-{i}-{k}.npz"] for k in (0,1)]
        assert not set(a["users"]) & set(b["users"])
        print(cfg["datasets"][i],a["n"],b["n"],(a["n"]+b["n"])*50)
    assert [sum(files[f"t4-{i}-{k}.npz"]["n"] for k in (0,1))*200 for i in range(4)]==[1401400,1478000,1522800,1038800]
    assert sum(np.array(files[f"t5-1-{k}.npz"]["support"]) for k in (0,1)).tolist()==[3744,2048,1904,2545,2290,3680]
    jobs = queue(files)
    print("jobs",len(jobs),"updates",sum(j["updates"] for j in jobs),"excluded",dropped)
    obj = dict(raw=raw,files=files,group_solutions=solutions,dropped=dropped,jobs=jobs,
               config=sha(Path("configs/usc68.json")),matrix=sha(Path("artifacts/course_fill/before.csv")))
    target = out/"plan.json"
    data = (json.dumps(obj,indent=2)+"\n").encode()
    if target.exists():
        assert target.read_bytes()==data
    else:
        target.write_bytes(data)

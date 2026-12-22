"""Run search before scoring. Never overwrite interrupted jobs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.replay_v3 import c, jobs, key, work, result, sha, cfg


def execute(job):
    p=work/"runs"/key(job)
    log=work/"logs"/(key(job)+".log")
    if (p/"result.json").is_file():
        r=result(job)
        if (r["meta"]["config"]!=sha(cfg) or r["meta"]["code"]!=sha(Path("src/replay_v3.py"))
                or r["meta"]["inputs"]!=sha(work/"inputs.json") or r["checkpoint"]!=sha(p/"best.pt")):
            raise ValueError(key(job))
        return
    if p.exists() or log.exists():
        raise RuntimeError("Inspect interrupted job "+key(job))
    with log.open("x") as f:
        module="src.replay_fast" if job[0]=="position" and "--fast" in sys.argv else "src.replay_v3"
        subprocess.run([sys.executable,"-m",module,*map(str,job)],stdout=f,
                       stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    (work/"logs").mkdir(exist_ok=True)
    for search,total in [(True,c["search_fit_count"]),(False,c["final_fit_count"])]:
        todo=[j for j in jobs() if (j[1]=="grid")==search]
        assert len(todo)==total
        with ThreadPoolExecutor(5) as pool:
            futures=[pool.submit(execute,j) for j in todo]
            try:
                for i,f in enumerate(as_completed(futures),1):
                    f.result()
                    if i%5==0 or i==total:
                        print("verified",i,total,flush=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

"""Public metadata only. Never follow private links or save data arrays."""
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

repo = "https://api.github.com/repos/microsoft/robustlearn"
root = "https://wjdcloud.blob.core.windows.net/dataset/lwdata/act/dsads/dsads/"
urls = [root+"dsads_"+a+".npy" for a in "xy"]+[repo+"/git/trees/main?recursive=1",
        repo+"/commits?path=sdmix&per_page=1",repo+"/releases?per_page=100"]


def query(url):
    meta = dict(url=url,utc=datetime.now(timezone.utc).isoformat())
    try:
        with urlopen(Request(url,headers={"Range":"bytes=0-0"} if url.startswith(root) else {}),
                     timeout=15) as f:
            meta["status"] = f.status
            if url.startswith(repo):
                data = json.load(f)
                if "trees" in url:
                    meta.update(tree=data["sha"],truncated=data["truncated"],
                        paths={p["path"]:p["sha"] for p in data["tree"] if
                               "dsads" in p["path"].lower() or p["path"].startswith("sdmix/")})
                elif "commits" in url:
                    meta["latest"] = data[0]["sha"]
                else:
                    meta["releases"] = [r["tag_name"] for r in data]
    except HTTPError as e:
        meta.update(status=e.code,error=e.headers.get("x-ms-error-code"),message=e.reason)
    except URLError as e:
        meta.update(error=type(e.reason).__name__)
    return meta


if __name__=="__main__":
    with Path("artifacts/replay_v7/sources.json").open("x",newline="\n") as f:
        json.dump([query(u) for u in urls],f,indent=2)
        f.write("\n")

"""Collect a completed, sealed FS1 run into an unused folder without public weights or data."""
import argparse
import json
from pathlib import Path
import shutil

import verify_fewshot as verify


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', required=True, type=Path)
    out = parser.parse_args().dest
    work = verify.ROOT / '.tools/fewshot_v1'
    verify.OUT = out
    locked = verify.load(work/'locked.json')
    rows = []
    sources = []
    for run in locked['runs']:
        d, m, s, k = [run[t] for t in ['direction', 'method', 'seed', 'shots']]
        root = work/d/m/str(s)
        checkpoint = root/'source/best.pt' if not k else root/f'head{k}.pt'
        assert verify.sha(checkpoint)==run['weights_sha256']
        if not k:
            sources.append(verify.load(root/'source/result.json'))
        rows.append(verify.load(work/'scores'/f'{d}-{m}-{s}-{k}.json'))
    assert len(rows)==72 and len(sources)==24
    out.mkdir(parents=True, exist_ok=False)
    for name in ['pamap2','uci_har']:
        shutil.copyfile(work/name/'roles.json',out/(name+'.json'))
    shutil.copyfile(work/'locked.json',out/'locked.json')
    for name, records in [('source',sources), ('metrics',rows)]:
        with (out/(name+'.jsonl')).open('x',encoding='utf8',newline='\n') as f:
            for r in records:
                f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    csv = verify.tabulate()
    (out/'summary.csv').write_text(csv,encoding='utf8',newline='\n')
    files = sorted(out.iterdir())
    (out/'SHA256SUMS.txt').write_text(''.join(f'{verify.sha(f)}  {f.name}\n' for f in files),
                                      encoding='utf8',newline='\n')
    verify.main()


if __name__ == '__main__':
    main()

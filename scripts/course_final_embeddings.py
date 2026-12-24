"""Full-budget illustrative DSADS checks of Fig. 6c / Fig. 7. No fit or checkpoint selection."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path.cwd()))
from src.paper_v1 import domains,network,sha

torch.set_num_threads(2)
data=list(domains("person"))
import csv
records = list(csv.DictReader(open('artifacts/course_fill/individual.csv')))
out = Path('artifacts/course_final')
panels=[]
for t,methods,labels in [(0,["DeepAll"],[1,6,8,9]),(3,["Mixup","SDMix"],[9,17])]:
    for method in methods:
        row = next(r for r in records if r['mode']=='person' and
                   (r['seed'],r['method'],int(r['hold']))==('7',method,t))
        f = Path(row['local'])
        assert sha(f)==row['sha256']
        ck=torch.load(f,map_location="cpu",weights_only=True)
        x,yy,dd=[],[],[]
        for k,domain in enumerate(data):
            a,b=domain[2 if k==t else 0]
            idx=np.isin(b,labels)
            x.append(a[idx])
            yy.extend(b[idx].tolist())
            dd.extend([k]*int(idx.sum()))
        a=torch.from_numpy(np.concatenate(x))[:,:,None].contiguous()
        net=network(a,19)
        net.load_state_dict(ck["weights"])
        net.eval()
        with torch.no_grad():
            z=net[:2]((a-ck["mu"])/ck["sigma"]).numpy()
        with threadpool_limits(limits=1):
            xy=TSNE(random_state=7,perplexity=30,init="pca",max_iter=1000).fit_transform(z)
        assert np.isfinite(xy).all()
        panels.append((method,t,xy,yy,dd))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="520" viewBox="0 0 1350 520">',
     '<rect width="100%" height="100%" fill="white"/>']
colors={1:"#ce5d27",6:"#346ea8",8:"#21806d",9:"#793299",17:"#c34b36"}
for j,(name,target,xy,yy,dd) in enumerate(panels):
    x0=450*j+20
    svg.append(f'<text x="{x0}" y="30" font-size="20">{name} / held group {target} / n={len(yy)}</text>')
    coords=(xy-xy.min(0))/np.ptp(xy,axis=0)*380
    for (x,y),label,d in zip(coords,yy,dd):
        shape=['M-3 -3h6v6h-6z','M0 -4L4 3H-4z','M0 -4L4 0L0 4L-4 0z','M-4 0h8M0 -4v8'][d]
        svg.append(f'<path d="{shape}" transform="translate({x0+x:.1f} {y+60:.1f})" fill="{colors[label]}" stroke="{colors[label]}" opacity=".64"/>')
    for k,label in enumerate(sorted(set(yy))):
        svg.append(f'<text x="{x0+k*100}" y="477" font-size="17" fill="{colors[label]}">class {label}</text>')
svg.append('<text x="20" y="507" font-size="17">Groups 0 / 1 / 2 / 3 = square / triangle / diamond / plus. Separate t-SNE projections. Seed 7. Not a performance metric.</text></svg>')
(out/"embeddings.svg").write_text("\n".join(svg),encoding="utf8")
print([(a,b,len(y)) for a,b,x,y,d in panels])

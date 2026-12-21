"""Rebuild the pre-training audit from the pinned paper and archived runs."""
import csv
import hashlib
import json
import re
from pathlib import Path
import pdfplumber
from pypdf import PdfReader

out = Path("docs/paper_reproduction")
out.mkdir(exist_ok=True)
paper = Path("references/sdmix.pdf")
assert hashlib.sha256(paper.read_bytes()).hexdigest() == "7d013444b5fdf1e19b1b79dba3d5a8f27db0437fa72736bce08796b991318f12"
text = [p.extract_text() for p in PdfReader(paper).pages]
assert len(text) == 19 and not any("Appendix" in p for p in text)
history = json.loads(Path("artifacts/performance_recovery/A_summary_v2.json").read_text())
methods = "DeepAll DANN CORAL ANDMask GroupDRO RSC Mixup GILE SDMix".split()
control = dict(DeepAll="erm", Mixup="mixup", SDMix="sdmix")
rows = []
for line in text[12].splitlines():
    if line.startswith("Table "):
        table = int(line[6])
        dataset = {4:"", 5:"four_datasets", 6:"DSADS_position"}[table]
    if line in ["SHAR","DSADS","PAMAP2","USC-HAD"]:
        dataset = line
    matches = list(re.finditer(r"(\d+\.\d+)(?:\s*±\s*(\d+\.\d+))?", line))
    if not matches:
        continue
    src, target = line[:matches[0].start()].strip().rsplit(" ",1)
    if src == "AVG all":
        dataset = "all_person"
    names = methods if table == 4 else methods[:7]+["SDMix"]
    assert len(matches)==len(names)
    for name,match in zip(names,matches):
        val,se = match.groups()
        status,actual,sd,delta = "NOT_RUN","","",""
        module = "sdmix/alg/algs/SDMix.py" if name=="SDMix" else "no released runner in sdmix"
        reason = {"SHAR":"person IDs not fixed","PAMAP2":"groups and missing samples unspecified",
                  "USC-HAD":"holdout","four_datasets":"USC required; channel map unknown",
                  "DSADS_position":"no position runner; paired index overlap risk",
                  "DSADS":"no released baseline in sdmix"}.get(dataset,"aggregate")
        if dataset=="DSADS" and name in control:
            m=history["methods"][control[name]]
            a,b=(m["accuracy_mean"],m["accuracy_seed_sd"]) if target=="-" else (
                m["envs"][target]["accuracy_mean"],m["envs"][target]["accuracy_sd"])
            status,actual,sd,delta="REBUILT",round(a*100,4),round(b*100,4),round(a*100-float(val),4)
            module+=" + src/performance_recovery/author.py"
            reason="NPY parity UNKNOWN; source split and CPU"
        if name=="GILE":
            reason+="; external VAE, target selection excluded"
        rows.append([table,dataset,src,target,name,val,se,status,actual,sd,delta,module,reason])
assert len(rows)==277 and sum(r[3]!="-" for r in rows)==216
def save(name,header,values):
    with (out/name).open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(header.split())
        w.writerows(values)
save("matrix.csv","table data source target method paper_acc_pct paper_se_pp before_status rebuilt_acc_pct rebuilt_sd_pp gap_pp module limitation",rows)

draw=[]
def add(panel,series,labels,ys,base,origin,scale):
    assert len(labels)==len(ys)
    draw.extend([panel,series,label,round(base+(origin-y)/scale,1)] for label,y in zip(labels,ys))
with pdfplumber.open(paper) as f:
    for i,x in enumerate([101,325]):
        bars=[r["top"] for r in f.pages[11].rects if x<=r["x0"]<x+201 and r["bottom"]>510]
        assert len(bars)==24
        for k,s in enumerate(["Precision","Recall","F1"]):
            add("5ab"[0]+"ab"[i],s,"DeepAll DANN CORAL ANDMask Mixup RSC GroupDRO SDMix".split(),
                bars[k*8:k*8+8],[70,20][i],497.84,[3.431,2.402][i])
    bars=[r["top"] for r in f.pages[15].rects if r["width"]<20]
    for i,(low,scale) in enumerate(zip([55,79,76,68,36,28],[8,14,7,8,17,11])):
        add("8"+"abcdef"[i],"Accuracy",["DeepAll","Mixup","Semantic","SDMix"],bars[4*i:4*i+4],
            low,380.26 if i<3 else 508.03,(84.82 if i==5 else 85.28)/scale)
    p=f.pages[16]
    curves=[r["pts"] for r in p.curves if r["width"]>20 and len(r["pts"])<=5]
    for i,(xs,origin,scale) in enumerate([([.1,.2,.5,1,10],194.06,.9488),([1,2,5],193.83,3.089),
                                         ([10,100,10000,100000],194.3,1.525)]):
        for j,s in enumerate(["SDMix","DeepAll"]):
            add("9"+"abc"[i],s,xs,[pt[1] for pt in curves[2*i+j]],90,origin,scale)
    for k,s in enumerate(["avg-cos","avg-L1","max-L2"]):
        add("9d",s,[0,1,2,3,"avg"],[r["top"] for r in p.rects[4+5*k:9+5*k]],80,257.47,3.323)
    for k,s in enumerate(["DeepAll","Mixup","SDMix"]):
        add("10",s,[10,25,50,100],[r["top"] for r in p.rects[-15+4*k:-11+4*k]],90,499.45,9.933)
save("figure_readings.csv","panel series setting approximate_pct",draw)
print(len(rows),len(draw))

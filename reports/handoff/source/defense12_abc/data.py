from pathlib import Path
import csv, json, statistics as st, hashlib

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
sources = {}
def read(p):
    p = ROOT / p
    sources[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def rows(p):
    return list(csv.DictReader(read(p).open(encoding='utf-8-sig')))
def jl(p):
    return [json.loads(s) for s in read(p).read_text('utf8').splitlines() if s.strip()]
raw = rows('artifacts/course_final/matrix.csv')
main = {(r['direction'], r['method']): r for r in rows('artifacts/results/summary/table_main.csv')}
dirs = ['uci_har_to_pamap2', 'pamap2_to_uci_har']
paper = []
for tab, data in [('4','SHAR'),('4','DSADS'),('4','PAMAP2'),('4','USC-HAD'),('5',None),('6',None)]:
    rr = [r for r in raw if r['method']=='SDMix' and r['table']==tab and (data is None or r['data']==data)]
    vals = [st.mean(float(r['acc'])*100 for r in rr if int(r['seed'])==s) for s in [7,17,27]]
    paper.append([st.mean(vals), st.stdev(vals)])
assert all(abs(a[0]-b)<.006 for a,b in zip(paper,[35.93,86.15,75.36,68.76,53.23,21.99]))
fs = {(r['direction'],r['shots_per_class']):r for r in rows('artifacts/fewshot_v1/summary.csv') if r['method']=='sdmix'}
tc = {(r['direction'],r['arm']):r for r in rows('artifacts/target_coral_v1/summary.csv') if r['method']=='sdmix'}
charts = []
def add(slide, frame, cats, names, values, maximum, step, *, errors=None, horizontal=False, colors=None, labels='0.00'):
    charts.append(dict(slide=slide,frame=frame,cats=cats,names=names,values=values,maximum=maximum,step=step,errors=errors,horizontal=horizontal,colors=colors,labels=labels))
tasks = ['SHAR 跨人','DSADS 跨人','PAMAP2 跨人','USC-HAD 跨人','四库留一','DSADS 跨位置']
orig = [62.03,91.47,81.50,73.83,51.57,38.32]
add(4,[467,155,757,435],tasks,['原论文 SDMix'],[orig],110,25,horizontal=True)
add(8,[45,145,900,480],tasks,['原论文','近似复现'],[orig,[p[0] for p in paper]],110,25,errors=[[.47,.27,.53,.45,0,0],[p[1] for p in paper]],horizontal=True)
methods=['erm','mixup','coral','semantic_mixup','margin_mixup','sdmix']
for j,d in enumerate(dirs):
    add(9,[45+615*j,174,575,400],['ERM','Mixup','CORAL','语义混合','间隔混合','SDMix'],['Macro-F1'],[[float(main[d,m]['target_macro_f1_mean'])*100 for m in methods]],35,10,errors=[[float(main[d,m]['target_macro_f1_sd'])*100 for m in methods]],horizontal=True,colors=['#8C0A41' if j==0 else '#116D73'])
# Source-only diagnoses: no new input, training, or evaluation is executed.
fixed = jl('artifacts/replay_v7/fixed.jsonl')
dead = {}
for model in ['bn','all','late']:
    rr=[r for r in fixed if r['job'].startswith(model+'_')]
    ss=[s for r in rr for s in r['sites'] if s['split']=='validate' and s['site']==int(r['job'].split('_')[1])]
    assert len(ss)==9
    dead[model]=[sum(sum(s['dead2']) for s in ss),sum(s['n'] for s in ss)]
assert dead == {'bn':[0,3420],'all':[0,3420],'late':[546,3420]},dead
add(10,[443,209,360,158],['BN','全 GN','后置 GN'],['全零特征占比'],[[100*dead[k][0]/dead[k][1] for k in ['bn','all','late']]],22,10,labels='0.00')
grad = jl('artifacts/replay_v7/gradients.jsonl')
batches=[b for r in grad if r['job'].startswith('bn_') for b in r['batches']]
den=sum(b['n'] for b in batches);num=[sum(b[k]['silent'] for b in batches) for k in ['margin','ce']]
assert (den,num)==(15390,[4171,8]),(den,num)
add(10,[846,209,368,158],['大间隔损失','交叉熵'],['零梯度样本比例'],[[100*v/den for v in num]],35,10,labels='0.00')
summary=json.loads(read('artifacts/replay_v7/summary.json').read_bytes())
summary['ce']=summary['bn_ce']
assert round(summary['bn']['mean'][1],2)==8.01 and round(summary['ce']['mean'][1],2)==11.32
add(10,[467,505,744,125],['原 BN + 大间隔','原 BN + 交叉熵'],['源域验证 Macro-F1'],[[summary[k]['mean'][1] for k in ['bn','ce']]],16,5,errors=[[summary[k]['sd'][1] for k in ['bn','ce']]],horizontal=True)
ex=['sdmix','sdmix_a','sdmix_b','sdmix_ab']
add(11,[48,182,515,207],['SDMix','半径 A','配对 B','A+B'],['手机→胸前','胸前→手机'],[[float(main[d,m]['target_macro_f1_mean'])*100 for m in ex] for d in dirs],34,10,errors=[[float(main[d,m]['target_macro_f1_sd'])*100 for m in ex] for d in dirs])
add(11,[615,182,293,207],['0 窗','5 窗'],['手机→胸前','胸前→手机'],[[float(fs[d,str(k)]['macro_f1'])*100 for k in [0,5]] for d in dirs],45,15,errors=[[float(fs[d,str(k)]['macro_f1_sd'])*100 for k in [0,5]] for d in dirs])
add(11,[945,182,293,207],['适配前','适配后'],['手机→胸前','胸前→手机'],[[float(tc[d,k]['macro_f1'])*100 for k in ['source_linear','target_coral']] for d in dirs],45,15,errors=[[float(tc[d,k]['macro_f1_sd'])*100 for k in ['source_linear','target_coral']] for d in dirs])
add(11,[650,473,580,173],['坐姿','站姿','躺卧'],['对齐前','对齐后'],[[float(tc[dirs[0],a][c])*100 for c in ['sitting','standing','lying']] for a in ['source_linear','target_coral']],125,50,errors=[[float(tc[dirs[0],a][c+'_sd'])*100 for c in ['sitting','standing','lying']] for a in ['source_linear','target_coral']])
heat=[]
counts=[]
for seed in [7,17,27]:
    d=json.loads(read(f'artifacts/results/g3_v1/targets/cnn/uci_har_to_pamap2/sdmix/{seed}.json').read_bytes())
    cm=d['overall']['confusion']
    heat.append([100*cm[i][i]/sum(cm[i]) for i in [3,4,5]])
    counts.append([[sum(cm[i]),cm[i][5]] for i in [3,4]])
assert all(r[:2]==[0,0] for r in heat)
read('docs/paper_reproduction/replay_v5_results.md')
read('docs/paper_reproduction/replay_v7_mechanism.md')
read('docs/paper_reproduction/replay_v7_results.md')
read('docs/course_fill/semantic8_results.md')
payload=dict(charts=charts,heat=heat,counts=counts,dead=dead,gradient=dict(n=den,zero=num),sources=sources)
(OUT/'data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
print('Archived sources verified:',len(sources),'native charts:',len(charts))

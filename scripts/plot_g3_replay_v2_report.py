from pathlib import Path
import csv
import statistics as st
import os

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'artifacts/g3_replay_v2/report_figures';DEST.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(ROOT/'.tools/report_replay_v2/mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc',size=10)
with (ROOT/'artifacts/g3_replay_v2/summary.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
groups=[(d,m) for d in ['uci_har_to_pamap2','pamap2_to_uci_har'] for m in ['erm','sdmix']]
labels=[('手机→胸前' if d.startswith('uci') else '胸前→手机')+'\n'+m.upper() for d,m in groups]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.0,3.3))
for offset,budget,strategy,color,title in [(-.24,20,'constant','#999999','前20轮最佳'),(0,50,'constant','#0072B2','50轮恒定LR'),(.24,50,'step25','#D55E00','50轮衰减LR')]:
    for i,(d,m) in enumerate(groups):
        values=[100*float(r['target_macro_f1_'+str(budget)]) for r in rows if (r['direction'],r['method'],r['strategy'])==(d,m,strategy)]
        ax.bar(i+offset,st.mean(values),.22,color=color,yerr=st.stdev(values),capsize=2.5,label=title if i==0 else None)
        ax.scatter([i+offset-.025,i+offset,i+offset+.025],values,color='black',s=9,zorder=3)
ax.set_xticks(range(4));ax.set_xticklabels(labels,fontproperties=font)
ax.set_ylabel('目标域 Macro-F1（%）',fontproperties=font);ax.set_ylim(0,32)
ax.legend(prop=FontProperties(fname='C:/Windows/Fonts/msyh.ttc',size=8.5),loc='upper left',frameon=False,ncol=1)
ax.grid(axis='y',alpha=.18);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(DEST/('budget_comparison.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)
fig,ax=plt.subplots(figsize=(6.0,3.0))
for offset,strategy,color,title in [(-.16,'constant','#0072B2','恒定LR'),(.16,'step25','#D55E00','衰减LR')]:
    values=[]
    for i,(d,m) in enumerate(groups):
        values.append(st.mean(100*float(r['source_f1_sd_epochs41_50']) for r in rows if (r['direction'],r['method'],r['strategy'])==(d,m,strategy)))
    ax.bar([i+offset for i in range(4)],values,.3,color=color,label=title)
    for i,v in enumerate(values):ax.text(i+offset,v+.04,'%.3f'%v,ha='center',fontsize=8)
ax.set_xticks(range(4));ax.set_xticklabels(labels,fontproperties=font)
ax.set_ylabel('末10轮源验证F1波动（百分点）',fontproperties=font);ax.set_ylim(0,3.5)
ax.legend(prop=font,frameon=False);ax.grid(axis='y',alpha=.18);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(DEST/('lr_stability.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)
print('Rendered two report figures from real three-seed metrics')

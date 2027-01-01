import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile,FileBlob} from 'file:///C:/Users/DAKER/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root=path.resolve('.tools/defense_roles_v3');
const orig=await PresentationFile.importPptx(await FileBlob.load(path.join(root,'backup/演讲PPT.pptx')));
const t=orig.toProto(),data=JSON.parse(await fs.readFile(path.join(root,'story.json'),'utf8'));
for(const n of [4,6,11,12])t.slides[n-1].elements=[];
const p=await Presentation.load(t),S=p.slides.items;
const text=(n,v,x,y,w,h=45,sz=20,col='#232737',bold=false)=>{const q=S[n-1].shapes.add({geometry:'textbox',name:v.slice(0,18),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=v;q.text.style={typeface:'Microsoft YaHei',fontSize:sz+'pt',color:col,bold,autoFit:'none',wrap:'none',verticalAlignment:'middle',insets:{left:0,top:0,right:0,bottom:0}};};
for(const n of [4,6,11,12]){text(n,data[n-1].title,53,5,930,70,28,'#FFFFFF',true);text(n,String(n),1192,675,35,26,12,'#59616B');}
// Only the added data-delivery lines are taken from slide 4 below.
text(4,'训练统计只来自源训练组，目标人群不参与选点。',60,604,1160,42,18.5,'#116D73',true);
text(4,'交付：处理代码、分组清单、数据指纹与随机森林源验证基线',60,649,1160,40,18.5,'#8C0A41',true);
text(6,'复现预算：主 CNN 150 轮等价，GILE 独立训练 100 轮。',60,628,1160,43,19,'#116D73',true);
text(11,'半径 A：分位数与收缩，减弱极端距离和小域类的波动',60,113,1160,43,20);
text(11,'配对 B：均衡抽用户与类别，改变混合伙伴的分布',60,159,1160,43,20);
text(11,'Macro-F1（%），三个相同种子的均值 ± 标准差',60,208,1160,38,18.5,'#59616B');
text(11,'源验证预选 A+B / A，两个方向反降 1.75 / 3.49 个百分点。',60,620,1160,47,21,'#8C0A41',true);
text(12,'少量标注微调 · Macro-F1（%）',60,109,560,45,20,'#8C0A41',true);
text(12,'无标签 CORAL · Macro-F1（%）',670,109,550,45,20,'#116D73',true);
text(12,'两图各自配对，适配者与计分者按人隔离；误差线为三种子标准差。',60,449,1160,41,18.5,'#59616B');
text(12,'无标签对齐的类别代价',60,501,615,45,21,'#8C0A41',true);
text(12,'坐 0% → 47.62%　站 0% → 22.04%',60,550,615,46,20,'#116D73',true);
text(12,'躺卧 100% → 0.53%',60,599,615,46,22,'#8C0A41',true);
text(12,'两类方法均使用目标数据，属于适配。',60,650,615,42,18.5);
await (await PresentationFile.exportPptx(p)).save(path.join(root,'draft/text.pptx'));
console.log('Authored editable slide text using imported SZU deck');

import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const {Presentation,PresentationFile,FileBlob}=await import(pathToFileURL(process.env.ARTIFACT_MODULE).href);

// Import the supplied editable deck. Keep its SZU masters and artwork, redesign content.
const root=path.resolve(process.argv[2]||'reports/handoff/source/defense12_abc');
const source=path.resolve(process.argv[3]||'reports/handoff/演讲PPT.pptx');
const original=await PresentationFile.importPptx(await FileBlob.load(source));
const t=original.toProto(),copy=structuredClone;
const story=JSON.parse(await fs.readFile(path.join(root,'story.json'),'utf8'));
const data=JSON.parse(await fs.readFile(path.join(root,'data.json'),'utf8'));
const inspection=await original.inspect({select:'$.slides[*]',include:['index','layout','elements.name','elements.text']});
await fs.writeFile(path.join(root,'draft/source-inspection.json'),JSON.stringify(inspection));
if(t.slides.length!==12)throw Error('Expected original twelve slides');
const [cover,body]=t.slides;
const layout=copy(t.layouts.find(l=>l.id===body.useLayoutId));
await fs.writeFile(path.join(root,'draft/source-layout.json'),JSON.stringify(layout));
// The existing master contains SZU header artwork. Remove the old slogan ribbon.
layout.id='/ppt/slideLayouts/slideLayout90.xml';layout.name='深圳大学 技术答辩';
layout.elements=layout.elements.filter(e=>!e.placeholderType && e.bbox.yEmu/9525<610);
t.layouts.push(layout);
const tableProto=copy(t.slides.flatMap(s=>s.elements).find(e=>e.table));
t.slides=story.map((row,i)=>{
 const s=copy(i?body:cover);s.id='/ppt/slides/slide'+(i+1)+'.xml';s.index=i;s.creationId='defense-final-'+i;
 s.elements=i?[]:s.elements.filter(e=>!e.text && !e.placeholderType && e.bbox.yEmu/9525<170);
 if(i)s.useLayoutId=layout.id;
 return s;
});
t.charts=[];
const ruby='#8C0A41',teal='#116D73',ink='#232737',muted='#59616B',pale='#F5EDF1',line='#D7CCD2',white='#FFFFFF',font='Microsoft YaHei';
function nativeTable(n,rows,x,y,w,h,widths){
 const e=copy(tableProto);e.name='可编辑协议对照';e.id='defense-table-'+n;e.bbox={xEmu:x*9525,yEmu:y*9525,widthEmu:w*9525,heightEmu:h*9525};
 const b=e.table;b.columnWidths=widths.map(v=>Math.round(v*w*9525));
 while(b.rows.length<rows.length)b.rows.push(copy(b.rows.at(-1)));
 b.rows=b.rows.slice(0,rows.length);
 for(const [i,r] of b.rows.entries()){
  r.heightEmu=Math.round(h*9525/rows.length);r.cells=r.cells.slice(0,widths.length);
  for(const [j,c] of r.cells.entries()){
   c.fill.color.value=i===0?'8C0A41':i%2?'FFFFFF':'F5F0F3';c.anchor='ctr';c.marginLeft=c.marginRight=142875;c.marginTop=c.marginBottom=19050;
   for(const o of [c,...c.elements]){o.text=rows[i][j];o.paragraphs=o.paragraphs.slice(0,1);for(const pa of o.paragraphs){pa.runs=pa.runs.slice(0,1);pa.textStyle.alignment=1;for(const r of pa.runs){r.text=rows[i][j];Object.assign(r.textStyle,{fontSize:1800,typeface:font,bold:i===0});r.textStyle.fill.color.value=i===0?'FFFFFF':'232737';}}}
  }
 }
 t.slides[n-1].elements.push(e);
}
nativeTable(5,[['比较条件','论文近似复现','双向跨设备评测'],['研究问题','能否接近论文报告成绩？','未见设备上还能否识别？'],['数据范围','跨人 / 四库留一 / 跨位置','UCI-HAR 与 PAMAP2 互测'],['跨库输入','加速度＋角速度，50 点','三轴加速度，64 点'],['主要指标','准确率 Accuracy','各类等权的 Macro-F1'],['模型选点','对应的源域验证集','留出源用户验证集'],['限制与边界','作者部分数组和索引缺失','目标域不参与训练或选点']],60,167,1160,392,[.20,.40,.40]);
const p=await Presentation.load(t),S=p.slides.items;
const pos=(x,y,w,h)=>({left:x,top:y,width:w,height:h});
const no={fill:'none',style:'solid',width:0};
const style=(s,col=ink,b=false,align='left')=>({typeface:font,fontSize:s+'pt',color:col,bold:b,alignment:align,verticalAlignment:'middle',autoFit:'none',wrap:'none',insets:{left:0,top:0,right:0,bottom:0}});
function text(n,v,x,y,w,h=45,size=20,col=ink,b=false,align='left',name='正文'){
 const o=S[n-1].shapes.add({name,geometry:'textbox',position:pos(x,y,w,h),fill:'none',line:no});o.text=v;o.text.style=style(size,col,b,align);return o;
}
function shape(n,g,x,y,w,h,fill='none',stroke=line,sw=1){return S[n-1].shapes.add({name:'示意 '+g,geometry:g,position:pos(x,y,w,h),fill,line:{fill:stroke,style:'solid',width:sw}});}
function rule(n,x,y,w,col=line){shape(n,'rect',x,y,w,1,col,'none',0);}
function arrow(n,x,y,w,h=10,col=ruby){shape(n,'rightArrow',x,y,w,h,col,'none',0);}
function block(n,title,body,x,y,w){text(n,title,x,y,w,44,21,ruby,true);body.forEach((s,j)=>text(n,s,x,y+53+j*40,w,39,18.5));}
function header(n,v){text(n,v,53,5,930,70,28,white,true,'left','Title');}
function caption(n,v,x,y,w=1160,size=18.5,col=muted,b=false){text(n,v,x,y,w,43,size,col,b);}
for(let n=2;n<=12;n++)header(n,story[n-1].title);
for(let n=1;n<=12;n++)text(n,String(n),1192,675,35,26,12,muted,false,'right','SlideNumber');

// 1. Cover retains the university emblem and open white composition.
text(1,story[0].title,85,258,1110,83,32,ruby,true,'center','CoverTitle');
text(1,'论文复现、跨设备评测与方法探索',130,363,1020,65,22,ink,false,'center');
text(1,'A  背景与方法       B  实现与复现       C  结果与分析',160,504,960,54,20,muted,false,'center');

// 2. Physical schematic, no invented sensor traces.
caption(2,'人体活动识别：从一段传感器信号，判断走路、坐、站等活动。',60,114,1160,21,ink,true);
block(2,'训练时见过的源域',['一组用户','一种设备与安装条件','学习信号与活动的对应'],60,224,344);
shape(2,'ellipse',585,197,68,68,pale,ruby,2);
shape(2,'roundRect',567,279,105,160,'#FCF8FA',ruby,2);
shape(2,'rect',535,288,21,139,pale,ruby,1);
shape(2,'rect',684,288,21,139,pale,ruby,1);
shape(2,'rect',576,440,31,118,pale,ruby,1);
shape(2,'rect',636,440,31,118,pale,ruby,1);
shape(2,'rect',607,304,31,42,teal,'none',0);
shape(2,'rect',644,392,26,45,ruby,'none',0);
text(2,'胸前传感器',755,293,460,45,21,teal,true);arrow(2,650,319,87,9,teal);
text(2,'腰部手机',755,392,460,45,21,ruby,true);arrow(2,677,415,60,9,ruby);
text(2,'安装区域与轴向示意',482,575,290,40,18,muted,false,'center');
text(2,'相同动作，输入仍会改变',60,463,430,48,21,ruby,true);
text(2,'用户体态、局部运动和传感器轴向',60,518,450,45,18.5);
text(2,'共同改变幅值及重力在各轴的投影',60,560,455,45,18.5);
text(2,'位置变化',852,477,300,42,20,ink,true);
text(2,'坐标方向变化',852,523,340,42,20,ink,true);
// Differently oriented local axes are schematic, not recovered mounting frames.
arrow(2,1090,311,66,7,teal);shape(2,'upArrow',1090,259,8,53,teal,'none',0);
text(2,'x',1158,295,30,32,18,teal);text(2,'y',1079,229,30,32,18,teal);
shape(2,'upArrow',1124,361,8,53,ruby,'none',0);shape(2,'leftArrow',1066,407,59,7,ruby,'none',0);
text(2,'x',1113,331,30,32,18,ruby);text(2,'y',1035,391,30,32,18,ruby);
text(2,'统一格式仍不能消除物理差异',60,633,1150,49,21,teal,true);

// 3. Method, equations with inline meaning and a numeric example.
text(3,'两段信号',60,117,218,45,20,ruby,true);arrow(3,278,137,86,10);
text(3,'混合输入',389,117,290,45,20,ruby,true);arrow(3,678,137,83,10);
text(3,'特征与类别分数',799,117,409,45,20,ruby,true);
text(3,'x̃ = λxᵢ + (1−λ)xⱼ',60,178,620,58,23,ink,true);
text(3,'普通 Mixup：标签也按 λ 分配',686,178,534,58,20);
rule(3,60,258,1160);
text(3,'语义半径 R',60,287,285,48,22,ruby,true);
text(3,'同类特征到中心的距离',60,343,354,43,18.5);
text(3,'概括类别分布的分散程度',60,385,354,43,18.5);
text(3,'t = λRᵢ / [λRᵢ + (1−λ)Rⱼ]',414,282,801,65,23,teal,true);
text(3,'算例：走路 R = 2，上楼 R = 1，信号各占 1/2',414,352,800,46,18.5);
text(3,'普通标签：1/2 与 1/2',414,405,362,48,20);
text(3,'语义标签：2/3 与 1/3',813,405,405,48,20,teal,true);
rule(3,60,485,1160);
text(3,'大间隔损失',60,513,300,48,22,ruby,true);
text(3,'拉开正确类与最强竞争类',60,568,354,44,18.5);
text(3,'L = t ℓ(x̃, yᵢ) + (1−t) ℓ(x̃, yⱼ)',414,513,800,56,22,ink,true);
text(3,'ℓ 对区分不足的类别施加约束，两个组件可以分别消融。',414,575,800,55,18.5);

// 4. The original paper's scope and results.
block(4,'五个公开活动数据集',['SHAR / DSADS','PAMAP2 / USC-HAD','UCI-HAR'],60,125,400);
text(4,'跨库用 UCI-HAR 替换 SHAR',60,550,410,43,18.5,teal,true);
block(4,'三种变化',['跨用户：换人','跨数据集：留出一个库','跨位置：换身体佩戴位置'],60,323,410);
text(4,'原论文 SDMix 平均准确率（%）',495,108,710,45,20,ruby,true);
caption(4,'不同任务的类别与难度不同，数值用于介绍论文水平。',61,628,1158,19,muted);

// 5. Table holds the protocol contrasts, no internal gate names.
text(5,'复现一致性与新设备可用性，需要分别评价。',60,111,1160,46,21,ink,true);
text(5,'数据、输入和指标不同，两条线分别记录、分别解释。',60,600,1160,52,21,teal,true);

// 6. Two streams converge into shared processing, with explicit subject splits.
block(6,'UCI-HAR 腰部手机',['30 人，10,299 个官方预窗','三轴总加速度，g 转为 m/s²','保留官方窗与受试者标识'],60,124,557);
block(6,'PAMAP2 胸前传感器',['8 人，7,199 个有效窗','胸部三轴加速度，m/s²','按记录和活动边界处理后切窗'],671,124,550);
shape(6,'downArrow',315,322,20,44,teal,'none',0);shape(6,'downArrow',929,322,20,44,teal,'none',0);
rule(6,60,377,1160);
text(6,'共同六类',60,401,245,44,21,ruby,true);
text(6,'走路 / 上楼 / 下楼 / 坐 / 站 / 躺卧',318,401,902,44,20);
text(6,'统一模型输入',60,460,245,44,21,ruby,true);
text(6,'25 Hz，64 点，三轴加速度，保留重力',318,460,902,44,20);
rule(6,60,523,1160);
text(6,'按人划分源训练 / 验证',60,550,510,46,20,ruby,true);
text(6,'手机 21 / 9 人，胸前 6 / 2 人',660,550,560,46,20);
text(6,'统计量仅拟合源训练组；目标人群不进入选点；未知原记录不虚构。',60,617,1160,49,18.5,teal,true);

// 7. Network and grouped method families.
const nx=[60,355,678,1017],nw=[235,260,267,203];
['3 × 64 信号','两层一维卷积','64 维活动特征','六类分类器'].forEach((v,i)=>{
 shape(7,'rect',nx[i],132,nw[i],73,i%2?pale:'#FFFFFF',line,1);text(7,v,nx[i]+12,145,nw[i]-24,46,19,ink,true,'center');if(i<3)arrow(7,nx[i]+nw[i]+9,164,nx[i+1]-nx[i]-nw[i]-18,10);
});
block(7,'基本对照',['ERM：直接最小化分类误差','Mixup：信号和标签同比例混合'],60,257,560);
block(7,'组件与对齐对照',['语义混合：只修正标签权重','间隔混合：只加大间隔约束','SDMix：联合语义与间隔','CORAL：只对齐源用户协方差'],647,257,574);
text(7,'训练期扩展',60,449,500,44,21,ruby,true);
text(7,'稳健半径 A：减弱极端距离影响',60,501,560,43,18.5);
text(7,'均衡配对 B：减弱用户 / 类别不均',60,544,570,43,18.5);
text(7,'A+B：检验组合收益',60,587,570,43,18.5);
text(7,'双向对照：26,118 参数，20 轮',647,477,574,43,18.5,teal,true);
text(7,'种子 7 / 17 / 27，相同划分和源验证选点',647,521,574,43,18.5);
text(7,'论文重建：主 CNN 150 轮等价预算',647,581,574,43,18.5);
text(7,'GILE 独立配置为 100 轮',647,625,574,43,18.5);

// 8. Large paired comparison and three highlighted gaps.
text(8,'SDMix 准确率（%），每项单独比较论文与近似复现',60,105,1160,45,20,ink,true);
block(8,'差距主要集中在',['SHAR 跨人','−26.10 pp','DSADS 跨位置','−16.33 pp'],950,169,280);
block(8,'四库留一较接近',['51.57% 与 53.23%','数据重建尚有差异','不据此宣称超过作者'],950,415,280);
text(8,'216 单元 × 3 种子，完整预算；部分作者数组与索引仍缺失。',60,629,1160,43,18.5,ink,true);
text(8,'误差：原表 4 为标准误，原表 5 / 6 未报；重建为三种子标准差。',60,674,1160,34,15.5,muted);

// 9. Shared horizontal scale is mandatory.
text(9,'UCI-HAR 手机 → PAMAP2 胸前',60,112,570,46,20,ruby,true);
text(9,'PAMAP2 胸前 → UCI-HAR 手机',675,112,550,46,20,teal,true);
text(9,'Macro-F1（%），均值 ± 三种子标准差；两个方向使用相同横轴范围',60,584,1160,45,18.5,muted);
text(9,'反向迁移尤其困难。CORAL 此处仅使用源用户，不接触目标数据。',60,636,1160,49,21,ruby,true);

// 10. Separate formal target evidence from source-only diagnoses visually.
text(10,'手机→胸前：正式跨设备',50,107,390,44,20,ruby,true);
text(10,'SDMix 类别召回率（%）',50,154,385,42,18.5);
const hcols=['种子 7','种子 17','种子 27'];
hcols.forEach((v,j)=>text(10,v,137+j*94,205,90,35,14,muted,false,'center'));
['坐姿','站姿','躺卧'].forEach((v,i)=>{
 text(10,v,50,254+i*63,85,50,18,ink,true);
 for(let j=0;j<3;j++){
  const val=data.heat[j][i],c=val>90?teal:pale;shape(10,'rect',137+j*94,254+i*63,88,54,c,'#FFFFFF',2);text(10,val.toFixed(2),137+j*94,254+i*63,88,54,18,val>90?white:ruby,true,'center');
 }
});
text(10,'坐、站几乎全被判为躺卧',50,467,390,45,18.5,ruby,true);
text(10,'位置与轴向改变重力投影',50,531,390,43,18.5);
text(10,'仅凭这一点还不能确定唯一根因',50,574,390,43,18.5);
shape(10,'rect',430,107,1,547,line,'none',0);
text(10,'DSADS：严格源域诊断，另一个协议',461,107,757,44,20,teal,true);
text(10,'ReLU 后全零特征（%）',461,158,357,43,18.5,ruby,true);
text(10,'固定混合探针零梯度（%）',857,158,367,43,18.5,ruby,true);
text(10,'后置 GN：546 / 3,420 次归零',461,373,357,39,18);
text(10,'BN 无整行归零，仍存在梯度饱和',857,373,367,39,18);
text(10,'BN 统计失配；GN 按样本分组；ReLU 置零负值。',461,414,757,45,18);
text(10,'只替换损失：源验证 Macro-F1（%）',461,461,757,42,18.5,teal,true);
text(10,'8.01 → 11.32，仍低且 3 / 9 配对退步；未评测外层目标。',461,639,757,43,18,teal,true);

// 11. Four editable plots, matched comparisons kept separate.
text(11,'训练期修改',60,106,500,42,20,ruby,true);
text(11,'目标域适配 · Macro-F1（%）',615,106,614,42,20,teal,true);
text(11,'Macro-F1（%）',60,148,500,35,16,muted);
text(11,'少样本标注微调',615,148,301,35,18,ruby,true);
text(11,'无标签 CORAL',945,148,292,35,18,ruby,true);
text(11,'A：稳健半径　B：均衡配对',60,397,528,43,18.5);
text(11,'未获得稳定的双向收益',60,446,528,43,20,ruby,true);
text(11,'源验证预选联合 / 半径方案',60,505,528,42,18.5);
text(11,'目标反降 1.75 / 3.49 个百分点',60,549,528,42,18.5);
text(11,'适配两图各自配对，不能跨图排名',615,400,610,41,18,teal,true);
text(11,'胸前召回率：坐站恢复，躺卧损失（%）',615,440,615,40,18.5,ruby,true);
text(11,'适配与计分按人隔离。每类 5 窗微调 / 无标签对齐，均值 ± 三种子标准差。',60,655,1160,44,18,muted);

// 12. Three concrete conclusions, without template-style self-assessment.
const conclusions=[
 ['主要论文实验完成完整预算近似复现','代码、配置、日志与指标可追溯，作者预处理细节仍有未对齐项。'],
 ['跨设备迁移暴露静态姿态识别塌缩','坐姿与站姿集中误判为躺卧，平均指标不足以说明类别是否可用。'],
 ['局部改善尚未形成稳定的跨设备能力','源域干预存在位置和种子差异，目标适配也付出了明显类别代价。']
];
conclusions.forEach(([a,b],i)=>{const y=156+i*159;text(12,String(i+1).padStart(2,'0'),60,y,87,69,31,ruby,true);text(12,a,176,y,1045,57,24,ink,true);text(12,b,176,y+66,1045,53,19.5,muted);if(i<2)rule(12,176,y+136,1045);});

// Literal native charts retain editable series, axes, values and real error bars.
const ast={typeface:font,fontSize:19.5,fill:muted};
for(const c of data.charts){
 const horizontal=c.horizontal,colors=c.colors||[ruby,teal,'#C77717'];
 const axis={min:0,max:c.maximum,majorUnit:c.step,numberFormatCode:'0',textStyle:ast,majorGridlines:{fill:'#E3DEE1',style:'solid',width:.6}};
 const cat={textStyle:{...ast,fontSize:20},tickLabelPosition:'low',line:{fill:'#BEB1B8',style:'solid',width:.7},majorGridlines:no};
 S[c.slide-1].charts.add('bar',{name:'真实结果图',position:pos(...c.frame),categories:c.cats,hasLegend:c.names.length>1,
  legend:{position:'bottom',textStyle:{...ast,fontSize:19.5,fill:ink}},barOptions:{direction:horizontal?'bar':'column',grouping:'clustered',gapWidth:horizontal?45:65,overlap:-15},
  chartLine:no,plotAreaLine:no,chartFill:white,plotAreaFill:white,xAxis:horizontal?cat:cat,yAxis:axis,
  dataLabels:{position:'outEnd',showValue:true,numberFormatCode:c.labels,textStyle:{...ast,fontSize:19.5,fill:ink,bold:true}},
  series:c.names.map((name,j)=>({name,categories:c.cats,values:c.values[j],fill:colors[j%colors.length],line:no}))});
}
for(const [i,row] of story.entries())S[i].speakerNotes.text=[`成员 ${row.member}，建议 ${row.sec} 秒`,row.script,'数据与解释边界',row.source].join('\n\n');
await (await PresentationFile.exportPptx(p)).save(path.join(root,'draft/candidate.pptx'));
console.log('Imported SZU deck, redesigned twelve slides, eleven native charts, one native table');

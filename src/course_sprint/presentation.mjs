// Run with the bundled Node/Artifact Tool runtime; no source signals are read.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {pathToFileURL} from 'node:url';
const runtime=process.env.CODEX_RUNTIME_DEPENDENCIES??path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies');
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
process.env.RUNTIME_NODE_MODULES=runtime+'/node/node_modules';
process.env.RUNTIME_NODE=runtime+'/node/bin/node.exe';
process.env.RUNTIME_BIN_DIR=runtime+'/bin/override';
const skill=process.env.CODEX_PRESENTATION_SKILL??path.join(os.homedir(),'.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations');
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
const D=JSON.parse(await fs.readFile('reports/shared/presentation_data.json','utf8'));
const script=await fs.readFile('reports/team_speaker_script.md','utf8');
const speeches=script.split(/^## 第\d+页.*$/m).slice(1);
const p=Presentation.create({slideSize:{width:1280,height:720}});
const F='Microsoft YaHei',C={navy:'#143147',teal:'#007F84',muted:'#526575',orange:'#B95739',bg:'#F6F7F9',grid:'#D8E1E7'};
const build=path.resolve('.tools/course_sprint/ppt_build');await fs.mkdir(build,{recursive:true});
const render=path.resolve('.tools/course_sprint/ppt_render');await fs.mkdir(render,{recursive:true});
function box(s,text,x,y,w,h,size=25,color=C.navy,bold=false){
 const q=s.shapes.add({name:'text',geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 q.text=text;q.text.style={typeface:F,fontSize:size,color,bold};return q;
}
function rect(s,x,y,w,h,color){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:color,line:{fill:'none',width:0}});}
function slide(title,source){
 const s=p.slides.add();s.background.fill=C.bg;const n=p.slides.items.length;
 rect(s,64,56,7,46,C.teal);box(s,title,90,53,1110,66,37,C.navy,true);
 box(s,source,64,663,1100,38,16,C.muted);box(s,String(n).padStart(2,'0'),1182,661,40,30,17,C.muted);
 s.speakerNotes.text=(speeches[n-1]??'').trim()+'\n\n数值与出处：'+source+'\n正式数据：artifacts/results/g3_v1，run47784913469；本轮artifacts/course_sprint；科学核验见docs/course_sprint/final_scientific_audit.md。';
 return s;
}
function table(s,values,x,y,w,h,font=23){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values});
 t.borders.assign({fill:C.grid,width:1,style:'solid'});
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({
  textStyle:{typeface:F,fontSize:font,color:C.navy},margins:{left:12,right:12,top:5,bottom:5}});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const q=t.getCell(r,c);q.fill=r===0?C.navy:r%2?'#FFFFFF':'#EAF0F3';
  q.text.style={typeface:F,fontSize:font,color:r===0?'#FFFFFF':C.navy,bold:r===0};
 }
 return t;
}
function chart(s,categories,series,x,y,w,h,max=30){
 series=series.map(row=>({...row,values:row.values.map(v=>Number(v.toFixed(4)))}));
 s.speakerNotes.text+='\n图表可编辑工作簿按0.0001百分点舍入，显示一位小数；完整数值保留在共享CSV及原始JSON。';
 const c=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series,
  chartFill:'none',plotAreaFill:'none',barOptions:{direction:'column',grouping:'clustered',gapWidth:75},
  hasLegend:true,legend:{position:'bottom',textStyle:{typeface:F,fontSize:20}},
  xAxis:{textStyle:{typeface:F,fontSize:19},line:{fill:C.grid,width:1}},
  yAxis:{min:0,max,numberFormatCode:'0',textStyle:{typeface:F,fontSize:19},majorGridlines:{fill:C.grid,width:1}},
  dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.0',textStyle:{typeface:F,fontSize:18}}});
 applyPresentationChartFont(c,{fontFamily:F});return c;
}
const pct=x=>100*x;
// 1: restrained cover.
{
 const s=slide('语义判别 Mixup 的跨域活动识别','第07题；团队角色占位，正式提交前由本人确认姓名与贡献');
 box(s,'核心方法复现\n实质扩展与跨库失效分析',85,170,1110,170,53,C.navy,true);
 box(s,'UCI-HAR 与 PAMAP2 正式主线',87,380,1080,50,30,C.teal,true);
 box(s,'统一实现与实验闭环已完成\n当前协议尚未获得稳定跨设备性能',87,465,1040,105,30,C.muted);
}
// 2: explicit agenda.
{
 const s=slide('研究问题与汇报结构','正式主线、作者参考和已见数据探索分别报告');
 const columns=[['01 数据与隔离','三轴六类和用户分组\n源验证与目标最终评价'],['02 方法与扩展','语义半径与判别间隔\n稳健估计A与配对B'],['03 结果与证据','双向三种子和组件消融\n位置诊断与一次有界补充']];
 columns.forEach((v,i)=>{const x=72+i*402;box(s,v[0],x,185,370,55,31,C.teal,true);box(s,v[1],x,270,360,150,27);});
 box(s,'核心问题：源用户验证较高，为什么仍发生跨数据集塌缩？',73,520,1130,65,30,C.navy,true);
}
// 3: native evidence table.
{
 const s=slide('正式主线的数据与共同标签','UCI/PAM官方说明；configs/data/stage_a.v1.json；CC BY 4.0');
 table(s,[['项目','UCI-HAR','PAMAP2'],['位置与通道','腰部手机 total_acc 三轴','胸部 IMU ±16g 三轴'],['原始采样率','50 Hz','100 Hz'],['统一输入','25 Hz，64点，保留重力','25 Hz，64点，保留局部轴'],['目标组成','30人，10,299窗','8人，7,199窗']],75,155,1130,330,25);
 box(s,'共同六类',80,520,250,40,28,C.teal,true);
 box(s,'步行、上楼、下楼、坐、站、躺卧',320,520,865,50,29);
 box(s,'同名标签允许采集差异，不能据此假定坐标或姿态完全一致',80,590,1110,40,23,C.muted);
}
// 4: native split diagram.
{
 const s=slide('用户分组与目标信息隔离','G1数据合同；G2冻结与正式批准分别检查；原G3按冻结协议最终评价');
 const stages=[['源训练人','拟合标准化\n更新模型与语义范围'],['源验证人','选择最早最优epoch\n冻结扩展与配置'],['目标最终评价','冻结后统一推理\n禁止反馈选型或调参']];
 stages.forEach((v,i)=>{let x=80+i*405;rect(s,x,190,350,8,i===2?C.orange:C.teal);box(s,v[0],x,220,350,55,33,C.navy,true);box(s,v[1],x,310,355,130,27);});
 box(s,'按用户先划分，窗口不跨记录或标签断点',80,500,1120,55,31,C.teal,true);
 box(s,'后续已见数据仅作探索性分析，USC-HAD继续封存',80,575,1120,45,25,C.muted);
}
// 5: editable method diagram and formulas.
{
 const s=slide('SDMix 的语义标签与判别约束','Lu et al., IMWUT 2022；src/algorithms/sdmix.py；作者loss/梯度定点核验PASS');
 box(s,'输入混合',80,155,400,50,30,C.teal,true);box(s,'x̃ = λ xᵢ + (1−λ) xⱼ',80,225,1100,65,38);
 box(s,'源训练域类范围修正标签',80,335,1100,50,30,C.teal,true);
 box(s,'t = λ Rᵢ / [λ Rᵢ + (1−λ) Rⱼ]',80,400,1100,65,36);
 box(s,'R由源训练特征计算。零半径与缺类显式回退。',80,500,1100,45,25);
 box(s,'Large-margin约束提高混合样本判别性；该损失允许为负',80,570,1110,50,25,C.muted);
}
// 6: extensions and bounded author reproduction.
{
 const s=slide('团队扩展与作者实现核验','A/B机制与消融；作者固定源码a9a986f；重建参考run48026207971');
 box(s,'A 稳健语义范围',80,165,540,50,31,C.teal,true);
 box(s,'最大值改为分位数\n样本量收缩与动量平滑\n假设：抑制异常和小域不稳定',80,245,530,170,27);
 box(s,'B 域类别配对',680,165,530,50,31,C.teal,true);
 box(s,'伙伴域均衡抽样\n固定同类与异类配对概率\n假设：降低大域和常见类支配',680,245,530,170,27);
 box(s,'参数与更新预算相同，保留A、B和组合消融',80,465,1100,45,27,C.navy,true);
 box(s,'作者重建参考：SDMix 85.38% Accuracy，较ERM约+2.26pp\n官方原NPY仍不可访问，预处理一致性 UNKNOWN',80,540,1120,90,24,C.muted);
}
// 7: all methods, native table with seed uncertainty.
{
 const s=slide('正式G3双向目标结果','run47784913469；总体窗口Macro-F1%，三种子均值±样本SD；源验证75.7–92.5%');
 table(s,[['方法','UCI-HAR 到 PAMAP2','PAMAP2 到 UCI-HAR'],...D.main_table],75,145,1130,425,20);
 box(s,'正式结论：严重负迁移，A/B扩展未形成可靠目标收益',80,610,1120,45,26,C.orange,true);
}
// 8: editable ablation chart.
{
 const s=slide('原算法组件与团队模块消融','G3同骨干/预算；图示均值，三种子SD见上页和共享表；CI以受试者为单位');
 const keys=['mixup','semantic_mixup','margin_mixup','sdmix','sdmix_a','sdmix_b','sdmix_ab'];
 chart(s,['Mixup','语义','Margin','SDMix','A','B','A+B'],[
  {name:'UCI 到 PAM',values:keys.map(m=>pct(D.g3.directions.uci_har_to_pamap2.target[m].seed_summary.macro_f1.mean)),fill:C.teal},
  {name:'PAM 到 UCI',values:keys.map(m=>pct(D.g3.directions.pamap2_to_uci_har.target[m].seed_summary.macro_f1.mean)),fill:C.orange}],75,145,1130,395,30);
 box(s,'源验证预选扩展：正向A+B，反向A；目标结果不用于重新选择',80,565,1110,45,25);
 box(s,'总体窗口差与受试者等权bootstrap差分别报告',80,613,1110,35,23,C.muted);
}
// 9: native matrix cells retain exact rounded normalized counts.
{
 const s=slide('错误集中于躺卧类别','G3 ERM三种子合并混淆，按真实类别行归一化%；行=真实，列=预测');
 const labels=['走','上','下','坐','站','躺'];
 ['uci_har_to_pamap2','pamap2_to_uci_har'].forEach((d,i)=>{
  const x=75+i*595;box(s,i===0?'UCI 到 PAM':'PAM 到 UCI',x,145,540,50,29,C.teal,true);
  const cm=D.g3.directions[d].target.erm.confusion_row_normalized;
  const vals=[['真/预',...labels],...cm.map((r,j)=>[labels[j],...r.map(v=>(100*v).toFixed(0))])];
  table(s,vals,x,210,535,340,21);
 });
 box(s,'位置与轴向是有证据的线索；动作、设备与标签差异仍未排除',80,590,1130,55,26,C.orange,true);
}
// 10: matched diagnostic chart.
{
 const s=slide('同人同时间的位置配对诊断','Diagnostic V1：48次CNN、8人；源归一化使用两位置训练数据，非纯未知位置部署');
 chart(s,['ERM','SDMix'],[
  {name:'同位置',values:['erm','sdmix'].map(m=>pct(D.diagnostic_contrasts[m].same_position_F1)),fill:C.teal},
  {name:'跨位置',values:['erm','sdmix'].map(m=>pct(D.diagnostic_contrasts[m].cross_position_F1)),fill:C.orange}],75,150,740,415,70);
 box(s,'位置相关差异\n两算法方向一致',865,205,335,100,29,C.teal,true);
 box(s,'未证明仅轴旋转导致\n有限探针不构成\n信息论不可能结论',865,355,335,160,26);
 box(s,'坐站候选源验证门禁失败，未追加候选训练',80,600,1110,45,25,C.muted);
}
// 11: fixed new matrix, seed SD on side.
{
 const s=slide('一次有界的躯干胸部探索','已见数据事后新协议；24固定训练、2smoke；受试者等权F1%，各方向8人');
 chart(s,['ERM','Mixup','SDMix','CORAL'],[
  {name:'DSADS 到 PAM',values:['erm','mixup','sdmix','coral'].map(m=>pct(D.new.directions.dsads_to_pamap2[m].subject_equal_macro_f1)),fill:C.teal},
  {name:'PAM 到 DSADS',values:['erm','mixup','sdmix','coral'].map(m=>pct(D.new.directions.pamap2_to_dsads[m].subject_equal_macro_f1)),fill:C.orange}],75,145,790,390,35);
 box(s,'SDMix 种子均值±SD\n正向 25.92±9.62%\n反向 3.70±1.37%',900,190,305,150,25);
 box(s,'双向可靠增益门禁\n未通过',900,405,305,95,29,C.orange,true);
 box(s,'正向较ERM+8.62pp，但对Mixup区间跨零、类别召回失败\n不改写G3，不增加模型或种子，技术研究到此停止',80,565,1120,80,24);
}
// 12: conclusion, resources, actionable ownership and sources.
{
 const s=slide('结论与可复现交付','Lu et al. 2022；UCI各库CC BY4.0；Microsoft源码MIT；仓库PR #10与Issue #9');
 box(s,'可核验的实现、扩展和完整评测',80,150,1100,55,34,C.teal,true);
 box(s,'当前协议仍有类别塌缩，未达到稳定跨设备性能',80,225,1120,60,31,C.orange,true);
 box(s,'资源：26,118参数，原checkpoint约112KB\nCPU批量推理约2.4–2.7μs/窗，不含加载',80,330,1120,90,27);
 box(s,'限制：作者NPY parity未知，GPU未跑，跨运行数值漂移未完全解释',80,455,1120,70,25);
 box(s,'A核对数据，负责人核对方法，C核对统计\n共享数值与图；三人独立正文、署名与最终确认',80,550,1120,80,25,C.muted);
}
if(p.slides.items.length!==12)throw Error('Expected exactly12 slides');
const candidate=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const final=path.resolve('reports/deliverables/SDMix团队正式汇报.pptx');
const receipt=await finalizePresentation({workspaceDir:path.resolve('.'),candidatePath:candidate,finalPath:final,
 pythonExecutable:runtime+'/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',
             ...[3,7,9].flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:12,requiredNativeTableOwnerSlides:[3,7,9],requiredNativeChartOwnerSlides:[8,10,11],
 materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[F]},verifyArtifactToolImport:true,
 receiptPath:path.join(build,'validation.json')});
for(const [i,s] of p.slides.items.entries()){
 const blob=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(render,`slide-${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));
}
console.log('PASS 12-slide native PPTX finalized; previews ready; SHA',receipt.finalSha256);

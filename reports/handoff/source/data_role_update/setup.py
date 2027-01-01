from pathlib import Path
import json,shutil

R=Path(__file__).resolve().parent
for n in ['draft','out','qa','backup']:(R/n).mkdir(parents=True,exist_ok=True)
for n in ['演讲PPT.pptx','现场放映备用.pdf','逐页讲稿.md','轮讲结构.md']:shutil.copyfile(Path('reports/handoff')/n,R/'backup'/n)
old=Path('.tools/defense_final_v2')
s=json.loads((old/'story.json').read_text('utf8'));a=s[3].copy();b=s[5].copy();c=s[10].copy()
s[3].update(title='数据工作：统一输入与防泄漏检查',sec=55,script='数据准备这部分的交付，是把两库转成能够公平评测的输入。UCI-HAR来自腰部手机，PAMAP2取胸前传感器。先核对原始标签含义和加速度单位，再统一为六类、二十五赫兹、六十四点三轴窗口，并保留重力。UCI保留官方预窗，原连续记录无法核实的写未知；PAMAP2在记录和活动边界内处理。源数据按人分组，训练统计只从源训练组估计，目标不参与选点。交付不只有处理后的数组，还包括处理代码、分组清单、数据指纹、访问边界检查，以及随机森林的源验证基线。具体个人参与范围仍应按真实分工说明。接下来交给B介绍实现与复现。',source=b['source']+' docs/handoff_A.md 中数据接口、源域归一化、数据测试、RF受试者分组交叉验证与独立接收记录。此处陈述阶段A真实交付，不代认某位成员个人经历。')
s[5].update(title='复现范围：跨人、跨库与跨位置',script='论文涉及五个数据集。跨人用SHAR、DSADS、PAMAP2和USC-HAD，跨数据集以UCI-HAR替换SHAR，DSADS还用于跨佩戴位置。右边列的是论文原始准确率，用作复现参照。主CNN近似复现采用一百五十轮等价预算，GILE是独立的一百轮，不用短程筛查代替完整训练。相同对照组保持相同划分、预算和源验证选点，后面再展示实际复现差距。',source=a['source']+' docs/course_fill/final.md、docs/course_fill/usc68.md。原始论文图与近似重建分开；原作者部分输入数组不可得。')
s[4]['script']='论文复现和实际跨设备评测分开存档。前者尽量还原论文的跨人、跨库和跨位置任务，回答能否接近报告成绩。后者把腰部手机与胸前传感器双向互测，回答在新的设备条件下是否可用。四库重建采用加速度和角速度、五十点窗口，双向评测采用三轴加速度、六十四点窗口。指标也不同，一边主要看准确率，另一边主要看各活动等权的宏F1。两条线都按源验证选点，不能把分数较高的一组替换另一组。数据成员提供统一接口后，算法侧在各自冻结协议下实现模型、对照和训练。'
s[10].update(title='训练期扩展：改半径与配对是否有效？',sec=45,script='这页只讲纯源域训练时的扩展。半径A用分位数和收缩减弱极端距离、小样本域类的影响，配对B均衡用户和类别的伙伴选择，联合方案也保留。这里A和B是算法代号，不是成员代号。图中相同网络、相同二十轮和三个种子，未获得稳定的双向收益。手机到胸前的半径A均值略高，但源验证预选的是联合方案，不能看目标结果再改选。预选方案在两方向分别下降一点七五、三点四九个百分点。下面把问题放宽到允许使用新设备数据，看适配的收益与代价。',source='artifacts/results/summary/table_main.csv；docs/method_spec.md；docs/results_report.md。源验证预选AB/A；按未舍入值相对SDMix目标-1.75/-3.49pp。三种子均值与SD。')
s[11].update(title='目标域适配：坐站改善为何仍有代价？',sec=55,script='左上用每类五个标注窗口微调分类头，右上用无标签目标人群做CORAL对齐，两者分别和自己的相同条件基线比较。它们的分类头和适配规模不同，不能跨图排名。适配者与计分者都按人分开。无标签对齐使手机到胸前的宏F1从十二点零五到二十五点三七，但下图显示坐和站召回提高的同时，躺卧由百分之一百降到零点五三。平均分变好，不代表所有类别都可用。这两类实验使用目标数据，属于适配，不能替换前面的纯源训练评测。我们的技术汇报到这里，谢谢老师。',source=c['source'])
(R/'story.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf8')
d=json.loads((old/'data.json').read_bytes())
for row in d['charts']:
 if row['slide']==4:row['slide']=6
 elif row['slide']==11:
  if row['cats']==['SDMix','半径 A','配对 B','A+B']:row['frame']=[60,239,1160,355]
  else:
   row['slide']=12
   if row['cats']==['0 窗','5 窗']:row['frame']=[55,166,550,275]
   elif row['cats']==['适配前','适配后']:row['frame']=[665,166,550,275]
   else:row['frame']=[690,491,530,185]
(R/'data.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
print('Prepared four revised slides; prior version preserved')

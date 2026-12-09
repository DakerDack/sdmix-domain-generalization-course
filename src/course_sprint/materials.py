"""Build shared report tables and editable lead draft from verified public evidence.

Run with bundled Python (python-docx). No scientific data access or model work.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path('reports/shared');OUT=Path('reports/deliverables');OUT.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
g3=read('artifacts/results/summary/formal_summary.json')
new=read('artifacts/course_sprint/exploratory_summary.json')
diag=read('artifacts/performance_recovery/diagnostic_v1/summary.json')
names={'erm':'ERM','mixup':'Mixup','semantic_mixup':'语义Mixup','margin_mixup':'Margin Mixup','sdmix':'SDMix',
       'sdmix_a':'SDMix-A','sdmix_b':'SDMix-B','sdmix_ab':'SDMix-A+B','coral':'CORAL','random_forest':'RF'}
methods=list(names)[:-1];dirs=['uci_har_to_pamap2','pamap2_to_uci_har']
rows=[]
for method in names:
    values=[]
    for d in dirs:
        r=g3['rf'][d]['target'] if method=='random_forest' else g3['directions'][d]['target'][method]
        v=r['seed_summary']['macro_f1'];values.append(f"{100*v['mean']:.2f} ± {100*v['sample_sd']:.2f}")
        rows.append([d,names[method],100*v['mean'],100*v['sample_sd'],'总体窗口Macro-F1','3种子样本SD'])
    if method=='erm':main=[]
    main.append([names[method],*values])
with (ROOT/'g3_main.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow(['迁移方向','方法','Macro-F1均值百分数','样本标准差百分点','估计量','误差含义']);w.writerows(rows)
copies={'table_per_class.csv':'g3_per_class.csv','table_subjects.csv':'g3_subjects.csv',
        'table_resources.csv':'g3_resources.csv','table_predictions.csv':'g3_predictions.csv',
        'table_comparisons.csv':'g3_comparisons.csv'}
for old,dest in copies.items():
    (ROOT/dest).write_bytes(Path('artifacts/results/summary',old).read_bytes().replace(b'\r\n',b'\n'))
newtable=[]
for m in ['erm','mixup','sdmix','coral']:
    row=[names[m]]
    for d in ['dsads_to_pamap2','pamap2_to_dsads']:
        r=new['directions'][d][m];row.append(f"{100*r['subject_equal_macro_f1']:.2f} ± {100*r['subject_equal_seed_sd']:.2f}")
    newtable.append(row)
with (ROOT/'exploratory_main.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow(['方法','DSADS到PAM受试者等权F1均值及种子SD百分数','PAM到DSADS同口径']);w.writerows(newtable)
figs=[]
for name in ['fig5_target_confusion_matrices.png','fig9_resource_target_pareto.png']:
    dest=ROOT/name;shutil.copyfile(Path('artifacts/figures')/name,dest)
    figs.append({'public_path':str(dest),'source':'artifacts/figures/'+name,'sha256':digest(dest),
                 'generator':'analysis/figures.py','formal_run':47784913469,'license':'team-generated from public metric JSON; no third-party figures'})
write_json(ROOT/'figure_sources.json',figs)
write_json(ROOT/'presentation_data.json',{'g3':g3,'new':new,'diagnostic_contrasts':diag['contrasts'],
                                       'main_table':main,'new_table':newtable,'method_names':names})

doc=Document();sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.85);sec.bottom_margin=Cm(1.8);sec.left_margin=Cm(2.0);sec.right_margin=Cm(2.0)
for key,font,size in [('Normal','SimSun',11),('Title','Microsoft YaHei',19),('Heading 1','Microsoft YaHei',14),('Heading 2','Microsoft YaHei',12)]:
    style=doc.styles[key];style.font.name=font;style.font.size=Pt(size);style.font.color.rgb=RGBColor.from_string('000000')
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),font)
    style.paragraph_format.space_after=Pt(6)
doc.styles['Normal'].paragraph_format.line_spacing=1.25
doc.styles['Normal'].paragraph_format.first_line_indent=Pt(22)
doc.core_properties.author='SDMix course team (role placeholders)';doc.core_properties.last_modified_by='SDMix course team'
doc.core_properties.title='语义判别混合增强的跨数据集活动识别复现与失效分析'
footer=sec.footer.paragraphs[0];footer.alignment=1
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)

def table(title,heads,values):
    p=doc.add_paragraph(title);p.paragraph_format.first_line_indent=Pt(0)
    for r in p.runs:r.font.size=Pt(9)
    t=doc.add_table(rows=1,cols=len(heads));t.style='Table Grid'
    for c,v in zip(t.rows[0].cells,heads):c.text=v
    for row in values:
        for c,v in zip(t.add_row().cells,row):c.text=str(v)
    for i,row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for c in row.cells:
            if i==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'16364A');c._tc.get_or_add_tcPr().append(sh)
            for p in c.paragraphs:
                p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2)
                for r in p.runs:
                    r.font.size=Pt(9);r.font.name='SimSun';r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'SimSun')
                    if i==0:r.font.color.rgb=RGBColor(255,255,255);r.bold=True

text=(ROOT/'leader_report.md').read_text(encoding='utf8');chunks=re.split(r'(?m)^## ',text)
title=chunks[0].splitlines()[0][2:];doc.add_paragraph(title,'Title')
doc.add_paragraph('姓名：待本人填写　学号：待本人填写　角色：项目负责人　课程题号：07')
for chunk in chunks[1:]:
    heading,body=chunk.split('\n',1)
    if heading.startswith(('二 ','三 ','四 ','五 ','六 ','七 ','八 ','九 ','十 ')):doc.add_page_break()
    doc.add_paragraph(heading,'Heading 1')
    for paragraph in body.strip().split('\n\n'):
        paragraph=paragraph.replace('**','')
        doc.add_paragraph(paragraph)
    if heading.startswith('五 '):table('表1 正式G3总体窗口Macro-F1，三种子均值±样本SD，单位%', ['方法','UCI→PAM','PAM→UCI'],main)
    if heading.startswith('二 '):table('表A 作者协议参考的可比性边界', ['项目','已核验','未完成或差异'],[
        ['原始重建','原包与两NPY完整SHA一致','无法对比作者原NPY'],['网络与通道','作者45通道、19类','课程为三轴、六类'],
        ['目标分组','四组跨人目标','源验证仍随机段80/20'],['损失机制','16例数值和梯度相同','原GPU依赖环境未验'],
        ['参考结果','SDMix85.38%，约+2.26pp','不是严格论文表值复现']])
    if heading.startswith('三 '):table('表B 共同六类映射', ['统一活动','UCI标签','PAM标签'],[
        ['walking',1,4],['upstairs',2,12],['downstairs',3,13],['sitting',4,2],['standing',5,3],['lying',6,1]])
    if heading.startswith('四 '):table('表C 组件与扩展的计算差异', ['方法','标签或损失','配对或范围'],[
        ['Mixup','λ标签，交叉熵','经验跨域配对'],['SDMix','语义标签，margin','最大类半径'],
        ['SDMix-A','语义标签，margin','分位数、收缩、动量'],['SDMix-B','语义标签，margin','域类均衡配对']])
    if heading.startswith('六 '):table('表2 事后探索受试者等权Macro-F1，均值±种子SD，单位%', ['方法','DSADS→PAM','PAM→DSADS'],newtable)
    if heading.startswith('七 '):
        doc.add_picture(str(ROOT/'fig9_resource_target_pareto.png'),width=Cm(16.6))
        p=doc.add_paragraph('图1 G3资源与目标性能。源：analysis/figures.py，正式run47784913469。CPU批吞吐不等于部署延迟。')
        for r in p.runs:r.font.size=Pt(8)
    if heading.startswith('八 '):
        doc.add_picture(str(ROOT/'fig5_target_confusion_matrices.png'),width=Cm(16.6))
        p=doc.add_paragraph('图2 正式G3代表性混淆矩阵。行按真实类别归一化，源自正式run47784913469；完整类别值见共享CSV。')
        for r in p.runs:r.font.size=Pt(8)
for tree in [doc.element,doc.styles.element]:
    for node in tree.xpath('.//w:pBdr'):node.getparent().remove(node)
out=OUT/'负责人个人报告初稿.docx';doc.save(out)
write_json(ROOT/'material_build.json',{'lead_report_chinese_characters':len(re.findall('[\u4e00-\u9fff]',text)),
 'docx_path':str(out),'docx_sha256':digest(out),'personal_confirmation':'PENDING',
 'A_C_full_reports':'NOT_WRITTEN_BY_CODEX; independent outlines and evidence indexes only',
 'speaker_seconds_budget':540,'actual_rehearsal':'NOT_RUN','shared_stats':'G3 and exploratory estimands separated',
 'figure_sources':figs})
print('Generated shared tables, editable DOCX and lineage; Chinese characters',len(re.findall('[\u4e00-\u9fff]',text)))

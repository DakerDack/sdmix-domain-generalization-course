from pathlib import Path
import json,copy,posixpath
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E

R=Path(__file__).resolve().parent
with ZipFile(R/'backup/演讲PPT.pptx') as z:parts={n:z.read(n) for n in z.namelist()}
original_parts=parts.copy()
with ZipFile(R/'draft/text.pptx') as z:new={n:z.read(n) for n in z.namelist()}
Q={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','c':'http://schemas.openxmlformats.org/drawingml/2006/chart','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
P='{'+Q['p']+'}';A='{'+Q['a']+'}'
story=json.loads((R/'story.json').read_bytes())
enc=lambda t:E.tostring(t,xml_declaration=True,encoding='utf-8')
def body(t):return t.find('p:cSld/p:spTree',Q)
def texts(sp):return ''.join(sp.xpath('.//a:t/text()',namespaces=Q))
def settext(sp,text):
    tt=sp.findall('.//a:t',Q);tt[0].text=text
    for x in tt[1:]:x.text=''
def addsp(parent,e):
    x=copy.deepcopy(e);pr=x.find('.//p:cNvPr',Q)
    ids=[int(p.get('id')) for p in parent.findall('.//p:cNvPr',Q)]
    if pr is not None:pr.set('id',str(max(ids,default=1)+1))
    parent.append(x)
def rels_from(src,dst,keepcharts=None):
    name=f'ppt/slides/_rels/slide{src}.xml.rels';t=E.fromstring(original_parts[name])
    for e in list(t):
        if e.get('Type','').endswith('/notesSlide'):e.set('Target',f'../notesSlides/notesSlide{dst}.xml')
        if keepcharts is not None and e.get('Type','').endswith('/chart') and posixpath.basename(e.get('Target')) not in keepcharts:t.remove(e)
    return enc(t)
savedrels4=rels_from(6,4);savedrels6=rels_from(4,6)
# Move the existing data slide into A's block, preserve its visual layout.
t=E.fromstring(parts['ppt/slides/slide6.xml']);b=body(t)
for sp in list(b.findall('p:sp',Q)):
    v=texts(sp)
    if v=='先统一输入，再按人隔离训练与验证':settext(sp,story[3]['title'])
    elif v=='6':settext(sp,'4')
    elif v.startswith('统计量仅拟合源训练组'):b.remove(sp)
nt=E.fromstring(new['ppt/slides/slide4.xml'])
for sp in body(nt).findall('p:sp',Q):
    if texts(sp).startswith(('训练统计只来自','交付：')):addsp(b,sp)
parts['ppt/slides/slide4.xml']=enc(t)
# Paper experiment scope now belongs to the reproduction speaker, B.
t=E.fromstring(parts['ppt/slides/slide4.xml']) # restore original slide below
with ZipFile(R/'backup/演讲PPT.pptx') as z:t=E.fromstring(z.read('ppt/slides/slide4.xml'))
b=body(t)
for sp in list(b.findall('p:sp',Q)):
    v=texts(sp)
    if v=='原论文测试了三种跨域变化':settext(sp,story[5]['title'])
    elif v=='4':settext(sp,'6')
    elif v.startswith('不同任务的类别与难度不同'):b.remove(sp)
nt=E.fromstring(new['ppt/slides/slide6.xml'])
for sp in body(nt).findall('p:sp',Q):
    if texts(sp).startswith('复现预算：'):addsp(b,sp)
parts['ppt/slides/slide6.xml']=enc(t)
parts['ppt/slides/_rels/slide4.xml.rels']=savedrels4
parts['ppt/slides/_rels/slide6.xml.rels']=savedrels6
# Split existing extension and adaptation charts. No chart values are changed.
old11=E.fromstring(parts['ppt/slides/slide11.xml'])
relroot=E.fromstring(parts['ppt/slides/_rels/slide11.xml.rels'])
chartrels={x.get('Id'):posixpath.basename(x.get('Target')) for x in relroot if x.get('Type','').endswith('/chart')}
frames={'chart8.xml':(11,[60,239,1160,355]),'chart9.xml':(12,[55,166,550,275]),'chart10.xml':(12,[665,166,550,275]),'chart11.xml':(12,[690,491,530,185])}
for n in [11,12]:
    t=copy.deepcopy(old11);b=body(t)
    for e in list(b):
        if e.tag==P+'sp':b.remove(e)
        elif e.tag==P+'graphicFrame':
            c=e.find('.//c:chart',Q);rid=c.get('{'+Q['r']+'}id');key=chartrels[rid]
            owner,frame=frames[key]
            if owner!=n:b.remove(e);continue
            xf=e.find('p:xfrm',Q);off=xf.find(A+'off');ext=xf.find(A+'ext')
            off.set('x',str(frame[0]*9525));off.set('y',str(frame[1]*9525));ext.set('cx',str(frame[2]*9525));ext.set('cy',str(frame[3]*9525))
    nt=E.fromstring(new[f'ppt/slides/slide{n}.xml'])
    for sp in body(nt).findall('p:sp',Q):addsp(b,sp)
    parts[f'ppt/slides/slide{n}.xml']=enc(t)
    keep={k for k,v in frames.items() if v[0]==n}
    parts[f'ppt/slides/_rels/slide{n}.xml.rels']=rels_from(11,n,keep)
for n,row in enumerate(story,1):
    name=f'ppt/notesSlides/notesSlide{n}.xml';t=E.fromstring(parts[name])
    sp=next(sp for sp in t.findall('.//p:sp',Q) if sp.find('p:nvSpPr/p:nvPr/p:ph',Q) is not None and sp.find('p:nvSpPr/p:nvPr/p:ph',Q).get('type')=='body')
    tx=sp.find('p:txBody',Q)
    for el in list(tx):
        if el.tag==A+'p':tx.remove(el)
    for line in [f'成员 {row["member"]}，建议 {row["sec"]} 秒',row['script'],'数据与解释边界',row['source']]:
        el=E.SubElement(E.SubElement(E.SubElement(tx,A+'p'),A+'r'),A+'t');el.text=line
    parts[name]=enc(t)
with ZipFile(R/'draft/merged.pptx','w',ZIP_DEFLATED) as z:
    for n,b in parts.items():z.writestr(n,b)
print('Four slides updated, eleven original native charts and workbooks preserved')

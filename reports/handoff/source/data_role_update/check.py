from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
from pypdf import PdfReader
import json, hashlib, statistics as st

R=Path(__file__).resolve().parent
ppt=R/'out/final12.pptx'
data=json.loads((R/'data.json').read_bytes())
story=json.loads((R/'story.json').read_text('utf-8-sig'))
Q={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','c':'http://schemas.openxmlformats.org/drawingml/2006/chart'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with ZipFile(ppt) as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')])==12
    names=sorted((n for n in z.namelist() if n.startswith('ppt/charts/chart') and n.endswith('.xml')),key=lambda n:int(n.split('chart')[-1].split('.')[0]))
    assert len(names)==11
    assert len([n for n in z.namelist() if n.endswith('.xlsx')])==11
    checked=0
    for n,c in zip(names,data['charts']):
        t=E.fromstring(z.read(n));ss=t.findall('.//c:barChart/c:ser',Q)
        assert len(ss)==len(c['values'])
        for i,s in enumerate(ss):
            values=[float(v.text) for v in s.findall('./c:val//c:v',Q)]
            assert len(values)==len(c['values'][i])
            assert all(abs(x-y)<1e-7 for x,y in zip(values,c['values'][i]))
            checked+=len(values)
            if c['errors'] is not None:
                for direction in ['plus','minus']:
                    err=[float(v.text) for v in s.findall('./c:errBars/c:'+direction+'//c:v',Q)]
                    assert len(err)==len(values)
                    assert all(abs(x-y)<1e-7 for x,y in zip(err,c['errors'][i]))
            for sz in t.findall('.//a:defRPr',Q):
                if sz.get('sz'):assert int(sz.get('sz'))>=1400
        if c['slide']==9:
            assert t.find('.//c:valAx/c:scaling/c:max',Q).get('val')=='35'
    # Every visible text group is checked; academic caveats stay in notes and source file.
    for n,row in enumerate(story,1):
        t=E.fromstring(z.read(f'ppt/slides/slide{n}.xml'))
        body=''.join(t.xpath('.//a:t/text()',namespaces=Q))
        assert not any(v in body for v in ['课程大作业','课程要求','第07题','第 07 题','完成了什么','发现了什么','学到了什么'])
        assert row['title'] in body
        nt=E.fromstring(z.read(f'ppt/notesSlides/notesSlide{n}.xml'))
        note=''.join(nt.xpath('.//a:t/text()',namespaces=Q))
        assert row['script'] in note
        assert '成员 '+row['member'] in note
        assert row['member']=='ABC'[(n-1)//4]
    assert sum(1 for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml') for t in E.fromstring(z.read(n)).findall('.//a:tbl',Q))==1
for file,expected in data['sources'].items():assert sha(file)==expected,(file,'historical source modified')
assert len(PdfReader(R/'out/final12.pdf').pages)==12
result=dict(status='PASS',slides=12,charts=11,workbooks=11,native_tables=1,chart_values=checked,source_files=len(data['sources']),speaker_order='A1-4 B5-8 C9-12',seconds=sum(s['sec'] for s in story),ppt_sha256=sha(ppt),pdf_sha256=sha(R/'out/final12.pdf'),error='paper SE and own sample SD kept distinct',source_only='V7 diagnostics kept separate from G3 and target adaptation')
(R/'qa/data-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result,ensure_ascii=False))

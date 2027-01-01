from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E

root=Path(__file__).resolve().parent
data=json.loads((root/'data.json').read_bytes())['charts']
C='http://schemas.openxmlformats.org/drawingml/2006/chart'
q=lambda x:'{'+C+'}'+x
with ZipFile(root/'draft/candidate.pptx') as z:parts={n:z.read(n) for n in z.namelist()}
names=sorted((n for n in parts if '/charts/chart' in n and n.endswith('.xml')),key=lambda n:int(n.rsplit('chart',1)[1].split('.')[0]))
assert len(names)==len(data)
for name,c in zip(names,data):
    tree=E.fromstring(parts[name])
    ss=tree.findall('.//'+q('barChart')+'/'+q('ser'))
    assert len(ss)==len(c['values'])
    if c['horizontal']:
        ax=tree.find('.//'+q('catAx'))
        ori=ax.find(q('scaling')+'/'+q('orientation'))
        if ori is None:ori=E.SubElement(ax.find(q('scaling')),q('orientation'))
        ori.set('val','maxMin')
        vax=tree.find('.//'+q('valAx'))
        cross=vax.find(q('crosses'))
        if cross is None:cross=E.SubElement(vax,q('crosses'))
        cross.set('val','max')
    if c['errors'] is not None:
        for s,errors in zip(ss,c['errors']):
            e=E.Element(q('errBars'))
            for k,v in [('errDir','x' if c['horizontal'] else 'y'),('errBarType','both'),('errValType','cust'),('noEndCap','0')]:E.SubElement(e,q(k),val=v)
            for d in ['plus','minus']:
                lit=E.SubElement(E.SubElement(e,q(d)),q('numLit'))
                E.SubElement(lit,q('formatCode')).text='0.00'
                E.SubElement(lit,q('ptCount'),val=str(len(errors)))
                for j,val in enumerate(errors):E.SubElement(E.SubElement(lit,q('pt'),idx=str(j)),q('v')).text=format(val,'.10g')
            s.insert(s.index(s.find(q('cat'))),e)
    # Prevent PowerPoint from splitting decimal values onto multiple lines.
    A='{http://schemas.openxmlformats.org/drawingml/2006/main}'
    for b in tree.findall('.//'+q('dLbls')+'//'+A+'bodyPr'):
        b.set('wrap','none')
    # Excel preserves ten significant digits in these display-only snapshots.
    for v in tree.findall('.//'+q('val')+'//'+q('v')):
        v.text=format(float(v.text),'.10g')
    parts[name]=E.tostring(tree,xml_declaration=True,encoding='utf-8')
with ZipFile(root/'draft/checked.pptx','w',ZIP_DEFLATED) as z:
    for n,b in parts.items():z.writestr(n,b)
print('Eleven native charts, custom standard-error or standard-deviation bars from records')

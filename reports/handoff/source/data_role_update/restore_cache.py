from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
import copy,posixpath
R=Path(__file__).resolve().parent
with ZipFile(R/'draft/compatible.pptx') as z:parts={n:z.read(n) for n in z.namelist()}
with ZipFile(R/'backup/演讲PPT.pptx') as z:old={n:z.read(n) for n in z.namelist()}
C='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
def book(parts,name):
    rel=posixpath.dirname(name)+'/_rels/'+posixpath.basename(name)+'.rels'
    rows=E.fromstring(parts[rel])
    target=next(r.get('Target') for r in rows if r.get('Type','').endswith('/package'))
    return posixpath.normpath(posixpath.join(posixpath.dirname(name),target)).lstrip('/')
count=0
for n,b in list(parts.items()):
    if not n.startswith('ppt/charts/chart') or not n.endswith('.xml'):continue
    t=E.fromstring(b);o=E.fromstring(old[n])
    for s,ref in zip(t.findall('.//'+C+'ser'),o.findall('.//'+C+'ser')):
        for k in ['cat','val']:
            actual=s.find(C+k);source=ref.find(C+k)
            if actual is not None and source is not None:s.replace(actual,copy.deepcopy(source))
    parts[n]=E.tostring(t,xml_declaration=True,encoding='utf-8')
    parts[book(parts,n)]=old[book(old,n)];count+=1
with ZipFile(R/'draft/compatible-cache.pptx','w',ZIP_DEFLATED) as z:
    for n,b in parts.items():z.writestr(n,b)
assert count==11
print('Eleven original workbooks and their exact caches retained; Office part names kept')

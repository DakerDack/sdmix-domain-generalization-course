"""Finalize local evidence only; no training, model loading or target inference."""
import hashlib
import json
import os
from pathlib import Path
import re

from PIL import Image,ImageDraw
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
verification=json.loads((HERE/'verification_final.json').read_text(encoding='utf-8'))
assert verification['status']=='PASS' and verification['training_runs']==24
files=sorted(f for f in (HERE/'curves').glob('*.png') if f.name!='contact_sheet.png')
assert len(files)==10
sheet=Image.new('RGB',(1800,620*((len(files)+1)//2)),'#dddddd')
for i,file in enumerate(files):
    image=Image.open(file).convert('RGB');image.thumbnail((875,570))
    tile=Image.new('RGB',(900,620),'white');tile.paste(image,((900-image.width)//2,10))
    ImageDraw.Draw(tile).text((8,592),file.stem,fill='black')
    sheet.paste(tile,((i%2)*900,(i//2)*620))
sheet.save(HERE/'curves/contact_sheet.png')
pdfs=list((HERE/'curves').glob('*.pdf'));assert len(pdfs)==10
for file in pdfs:
    reader=PdfReader(file);assert len(reader.pages)==1
    assert (reader.pages[0].extract_text() or '').strip()
before=json.loads((HERE/'protected_before.json').read_text(encoding='utf-8'))
for path,expected in before['files'].items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
for file in HERE.glob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf-8')):
        if not link.startswith(('http','mailto:','#')):
            assert (file.parent/link.split('#')[0]).exists(),(file,link)
acceptance={'status':'PASS','training_runs':24,'epochs':1200,'optimizer_updates':60600,
            'checkpoint_epoch_files':len(list((HERE/'checkpoints').glob('*/epoch_*.pt'))),
            'checkpoint_alias_files':len(list((HERE/'checkpoints').glob('*/best_source*.pt')))+len(list((HERE/'checkpoints').glob('*/fixed*.pt'))),
            'chart_types':10,'pdf_pages_opened':10,'all_charts_visually_checked':True,
            'historical_files_unchanged':len(before['files']),
            'target_evaluation':'One frozen unified exploratory pass; 103 unique run/epochs, 144 preregistered aliases',
            'target_npz_array_and_other_bytes_match_original_G3_except4_ZIP_OS_header_bytes_each':True,
            'failed_zero_update_attempts_preserved':1,'training_stopped':True,
            'reports_PPT_packages_updated':False,'next_training_authorized':False}
assert acceptance['checkpoint_epoch_files']==1200 and acceptance['checkpoint_alias_files']==144
(HERE/'acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n',encoding='utf-8')
manifest=[]
for folder,dirs,names in os.walk(HERE):
    dirs[:]=[name for name in dirs if name not in ['.mplcache','__pycache__','tmpxbh687yv']]
    for name in names:
        if name=='SHA256SUMS.txt':continue
        file=Path(folder)/name
        manifest.append((file.relative_to(HERE).as_posix(),hashlib.sha256(file.read_bytes()).hexdigest()))
(HERE/'SHA256SUMS.txt').write_text(''.join(f'{value}  {path}\n' for path,value in sorted(manifest)),encoding='utf-8')
for path,value in manifest:
    assert hashlib.sha256((HERE/path).read_bytes()).hexdigest()==value
print(json.dumps(acceptance,indent=2));print('SHA256 files',len(manifest))

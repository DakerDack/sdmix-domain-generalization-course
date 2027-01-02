"""Metadata-only ZIP audit. No array parsing, model inference or input rewriting."""
import hashlib
import json
from pathlib import Path
import struct
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
records=[]
for dataset in ['uci_har','pamap2']:
    file=HERE/'target_inputs'/f'{dataset}.npz'
    content=bytearray(file.read_bytes())
    with zipfile.ZipFile(file) as archive:
        offset=archive.start_dir
        count=len(archive.infolist())
    edits=[]
    for _ in range(count):
        assert content[offset:offset+4]==b'PK\x01\x02' and content[offset+5]==0
        edits.append({'offset':offset+5,'old':0,'new':3})
        content[offset+5]=3
        name,extra,comment=struct.unpack_from('<HHH',content,offset+28)
        offset+=46+name+extra+comment
    expected=json.loads((ROOT/'artifacts/results/g3_v1/target_manifests'/f'target_manifest_{dataset}.json').read_text(encoding='utf-8'))['output']['sha256']
    normalized=hashlib.sha256(content).hexdigest()
    assert normalized==expected
    records.append({'dataset':dataset,'current_npz_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                    'old_G3_npz_sha256':expected,'windows_to_unix_zip_creator_only_normalized_sha256':normalized,
                    'matches_old_G3_exact_bytes_after_header_only_normalization':True,
                    'edits':edits,'original_target_npz_modified':False})
(HERE/'target_container_diagnosis.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
print('PASS: only 4 ZIP OS-creator bytes per NPZ differ from original G3; inputs unchanged')

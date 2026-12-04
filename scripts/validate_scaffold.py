#!/usr/bin/env python3
"""G0 scaffolding check. NOT a model, data, or reproducibility test."""
from pathlib import Path
import json
import hashlib
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [
    'README.md','AGENTS.md','.gitignore','.gitattributes',
    'docs/00_project_charter.md','docs/01_assignment_requirements.md',
    'docs/02_data_protocol.md','docs/03_experiment_plan.md',
    'docs/04_risk_register.md','docs/05_quality_gates.md',
    'docs/06_handoff_process.md','docs/07_reports_and_presentation.md',
    'docs/08_references.md','docs/09_decision_log.md',
    'tasks/stage_A.md','tasks/stage_B.md','tasks/stage_C.md',
    'templates/handoff_template.md','templates/experiment_run_template.md',
    'templates/personal_analysis_template.md','configs/protocol.v1.json',
    'data/README.md','artifacts/README.md','original/README.md',
    'src/README.md','tests/README.md','reports/README.md',
    '.github/PULL_REQUEST_TEMPLATE.md','.github/workflows/g0-scaffold.yml',
    'scripts/publish_with_gh.ps1','scripts/publish_with_gh.sh',
    'scripts/validate_scaffold.py','tests/test_g0.py','MANIFEST.sha256',
    'docs/g0_acceptance.md','docs/g0_validation.txt','docs/g0_tracked_files.txt',
]
errors = []
for p in NEEDED:
    f = ROOT / p
    if not f.is_file() or not f.read_text(encoding='utf-8').strip():
        errors.append('missing or blank: ' + p)
try:
    obj=json.loads((ROOT/'configs/protocol.v1.json').read_text(encoding='utf-8'))
    assert obj['status']=='PROPOSED_NOT_VALIDATED'
    assert len(obj['main_datasets'])==2
    assert obj['team_size']==3
    assert len(obj['candidate_seeds'])>=3
    assert set(obj['label_mapping'])==set(obj['main_datasets'])
    assert obj['target_usage']=='final_test_only'
    assert obj['source_selection']=='subject_grouped_holdout'
    assert len(obj['labels'])==6
    for mapping in obj['label_mapping'].values():
        assert len(mapping)==6 and set(mapping.values())==set(range(6))
except Exception as exc:
    errors.append('protocol invalid: '+str(exc))

try:
    for line in (ROOT/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        path = ROOT/name
        if not path.is_file():
            errors.append('manifest missing: '+name)
        elif hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            errors.append('manifest hash mismatch: '+name)
except Exception as exc:
    errors.append('manifest invalid: '+str(exc))

for path in ROOT.rglob('*.md'):
    if '.git' in path.relative_to(ROOT).parts:
        continue
    content = path.read_text(encoding='utf-8')
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', content):
        if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', link) or link.startswith('#'):
            continue
        target = unquote(link.split('#', 1)[0].strip('<>'))
        if not (path.parent/target).exists():
            errors.append('broken link: '+str(path.relative_to(ROOT))+' -> '+link)

if errors:
    print('G0 SCAFFOLD CHECK FAILED:')
    for e in errors:
        print(' -',e)
    sys.exit(1)
print(f'G0 scaffold: PASS ({len(NEEDED)} required files, draft config, manifest hashes and local Markdown links)')
print('IMPORTANT: data download, leakage tests, SDMix training and experimental results remain NOT RUN.')

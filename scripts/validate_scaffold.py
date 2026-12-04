#!/usr/bin/env python3
"""G0 scaffolding check. NOT a model, data, or reproducibility test."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [
    'README.md','AGENTS.md','.gitignore',
    'docs/00_project_charter.md','docs/01_assignment_requirements.md',
    'docs/02_data_protocol.md','docs/03_experiment_plan.md',
    'docs/04_risk_register.md','docs/05_quality_gates.md',
    'docs/06_handoff_process.md','docs/07_reports_and_presentation.md',
    'docs/08_references.md','docs/09_decision_log.md',
    'tasks/stage_A.md','tasks/stage_B.md','tasks/stage_C.md',
    'templates/handoff_template.md','templates/experiment_run_template.md',
    'templates/personal_analysis_template.md','configs/protocol.v1.json',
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
except Exception as exc:
    errors.append('protocol invalid: '+str(exc))

if errors:
    print('G0 SCAFFOLD CHECK FAILED:')
    for e in errors:
        print(' -',e)
    sys.exit(1)
print(f'G0 scaffold: PASS ({len(NEEDED)} files present and draft config readable)')
print('IMPORTANT: data download, leakage tests, SDMix training and experimental results remain NOT RUN.')

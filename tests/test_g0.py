"""G0 regression checks. No datasets, models or GitHub writes are used."""
from pathlib import Path
import base64
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScaffoldTests(unittest.TestCase):
    def test_missing_manifest_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for line in (ROOT / 'MANIFEST.sha256').read_text().splitlines():
                _, name = line.split('  ', 1)
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            shutil.copyfile(ROOT / 'MANIFEST.sha256', root / 'MANIFEST.sha256')
            (root / 'data/README.md').unlink()
            result = subprocess.run([sys.executable, str(root / 'scripts/validate_scaffold.py')],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn('data/README.md', result.stdout)

    def test_broken_markdown_link_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for line in (ROOT / 'MANIFEST.sha256').read_text().splitlines():
                _, name = line.split('  ', 1)
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            shutil.copyfile(ROOT / 'MANIFEST.sha256', root / 'MANIFEST.sha256')
            with (root / 'README.md').open('a', encoding='utf-8') as stream:
                stream.write('\n[broken](docs/does-not-exist.md)\n')
            result = subprocess.run([sys.executable, str(root / 'scripts/validate_scaffold.py')],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn('does-not-exist.md', result.stdout)

    def test_publication_ignore_rules(self):
        blocked = ['data/custom.csv', 'data/raw/input.txt', 'weights/model.bin',
                   'checkpoints/model.pt', '.env', 'secrets/token.txt', 'id_rsa',
                   'credentials.json', 'private/notes.md', 'downloads/data.zip',
                   'original/robustlearn/README.md', 'artifacts/model.bin',
                   'artifacts/results/raw/predictions.csv', 'reports/drafts/me.docx']
        allowed = ['data/README.md', 'artifacts/README.md', 'experiments/final/run.py',
                   'analysis/plot.py', 'configs/protocol.v1.json',
                   'artifacts/data_manifest/summary.json']
        for name, ignored in [(p, True) for p in blocked] + [(p, False) for p in allowed]:
            with self.subTest(path=name):
                result = subprocess.run(['git', 'check-ignore', '--no-index', '-q', name], cwd=ROOT)
                self.assertIn(result.returncode, (0, 1))
                self.assertEqual(result.returncode == 0, ignored, name)


class PublishTests(unittest.TestCase):
    def run_helper(self, shell, scenario):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scripts').mkdir()
            suffix = 'ps1' if shell == 'powershell' else 'sh'
            script = root / 'scripts' / ('publish_with_gh.' + suffix)
            shutil.copyfile(ROOT / 'scripts' / script.name, script)
            env = dict(os.environ, SCENARIO=scenario, CALLS=str(root / 'calls.txt'))
            if shell == 'powershell':
                wrapper = r'''
$ErrorActionPreference = 'Stop'
function global:gh {
    Add-Content -LiteralPath $env:CALLS -Value ('gh ' + ($args -join ' '))
    $global:LASTEXITCODE = 0
    if ($args[0] -eq 'auth' -and $env:SCENARIO -eq 'auth') { $global:LASTEXITCODE = 1; return }
    if ($args[0] -eq 'api') { if ($env:SCENARIO -eq 'account') { 'someone-else' } else { 'DakerDack' }; return }
    if ($args[0] -eq 'repo' -and $args[1] -eq 'view') {
        if ($env:SCENARIO -eq 'missing') { 'gh: Not Found (HTTP 404)'; $global:LASTEXITCODE = 1 }
        elseif ($env:SCENARIO -eq 'network') { 'connection refused'; $global:LASTEXITCODE = 1 }
        elseif ($env:SCENARIO -eq 'private') { 'PRIVATE' }
        else { 'PUBLIC' }
    }
}
function global:git {
    Add-Content -LiteralPath $env:CALLS -Value ('git ' + ($args -join ' '))
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        'branch' { if ($env:SCENARIO -eq 'branch') { 'stage/a-data' } else { 'main' } }
        'status' { if ($env:SCENARIO -eq 'dirty') { '?? private.txt' } }
        'remote' { if ($env:SCENARIO -eq 'origin') { 'https://github.com/someone/other.git' } else { 'https://github.com/DakerDack/sdmix-domain-generalization-course.git' } }
        'push' { if ($env:SCENARIO -eq 'push') { $global:LASTEXITCODE = 1 } }
    }
}
try { & './scripts/publish_with_gh.ps1' } catch { Write-Output $_.Exception.Message; exit 1 }
'''
                encoded = base64.b64encode(wrapper.encode('utf-16-le')).decode('ascii')
                command = [shutil.which('pwsh') or shutil.which('powershell'),
                           '-NoProfile', '-EncodedCommand', encoded]
            else:
                # Git for Windows ships Bash; CI uses the system Bash.
                bash = shutil.which('bash') or r'C:\Program Files\Git\bin\bash.exe'
                for program in ('gh', 'git'):
                    mock = root / program
                    mock.write_text('''#!/usr/bin/env bash
echo "'''+program+''' $*" >> "$CALLS"
case "'''+program+''' $1 $2" in
  'gh auth status') [[ "$SCENARIO" != auth ]]; exit $? ;;
  'gh api user') if [[ "$SCENARIO" == account ]]; then echo someone-else; else echo DakerDack; fi ;;
  'gh repo view')
    case "$SCENARIO" in
      missing) echo 'gh: Not Found (HTTP 404)'; exit 1 ;;
      network) echo 'connection refused'; exit 1 ;;
      private) echo PRIVATE ;;
      *) echo PUBLIC ;;
    esac ;;
  'git branch --show-current') if [[ "$SCENARIO" == branch ]]; then echo stage/a-data; else echo main; fi ;;
  'git status --porcelain') if [[ "$SCENARIO" == dirty ]]; then echo '?? private.txt'; fi ;;
  'git remote get-url') if [[ "$SCENARIO" == origin ]]; then echo https://github.com/someone/other.git; else echo https://github.com/DakerDack/sdmix-domain-generalization-course.git; fi ;;
  'git push -u') [[ "$SCENARIO" != push ]]; exit $? ;;
esac
exit 0
''', encoding='utf-8', newline='\n')
                    mock.chmod(0o755)
                # Bash adds the temporary directory to PATH in its own path syntax.
                command = [bash, '-c', 'export PATH="$PWD:$PATH"; bash scripts/publish_with_gh.sh']
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
            calls = (root / 'calls.txt').read_text(encoding='utf-8-sig') if (root / 'calls.txt').exists() else ''
            return result, calls

    def test_create_reuse_and_fail_closed(self):
        for shell in ('powershell', 'bash'):
            for scenario in ('existing', 'missing', 'auth', 'account', 'private',
                             'network', 'origin', 'dirty', 'branch', 'push'):
                with self.subTest(shell=shell, scenario=scenario):
                    result, calls = self.run_helper(shell, scenario)
                    expected_success = scenario in ('existing', 'missing')
                    self.assertEqual(result.returncode == 0, expected_success,
                                     result.stdout + result.stderr + calls)
                    self.assertEqual('gh repo create' in calls, scenario == 'missing')
                    self.assertEqual('git push' in calls, scenario in ('existing', 'missing', 'push'))
                    self.assertNotIn('git add', calls)


if __name__ == '__main__':
    unittest.main()

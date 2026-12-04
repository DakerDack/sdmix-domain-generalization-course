# Optional local helper: requires GitHub CLI, gh auth login, and public publishing authorization.
$ErrorActionPreference = 'Stop'
$repoName = 'sdmix-domain-generalization-course'
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'Please install GitHub CLI (gh).' }
gh auth status | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Please run gh auth login first.' }
Set-Location (Join-Path $PSScriptRoot '..')
if (-not (Test-Path '.git')) { git init -b main }
git add .
git diff --cached --quiet
if ($LASTEXITCODE -eq 1) { git commit -m 'docs: initialize SDMix course project charter and handoff tasks' }
gh repo create $repoName --public --source . --remote origin --push
if ($LASTEXITCODE -ne 0) { throw 'GitHub repository creation/push failed.' }

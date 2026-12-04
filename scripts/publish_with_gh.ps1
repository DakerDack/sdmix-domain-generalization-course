# Publish reviewed, committed main only. Requires gh auth login and authorization.
$ErrorActionPreference = 'Stop'
$repoName = 'DakerDack/sdmix-domain-generalization-course'
$repoUrl = "https://github.com/$repoName.git"
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'Please install GitHub CLI (gh).' }
gh auth status | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Please run gh auth login first.' }
$login = gh api user --jq '.login'
if ($LASTEXITCODE -ne 0 -or $login -ne 'DakerDack') { throw 'Authenticate as DakerDack before publishing.' }
Set-Location (Join-Path $PSScriptRoot '..')
$branch = git branch --show-current
if ($LASTEXITCODE -ne 0 -or $branch -ne 'main') { throw 'Checkout the reviewed main branch first.' }
$changes = git status --porcelain
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Review and commit local changes before publishing.' }
$origin = git remote get-url origin 2>$null
$hasOrigin = $LASTEXITCODE -eq 0
if ($hasOrigin -and $origin -notin @($repoUrl, "git@github.com:$repoName.git")) { throw 'origin points to a different repository.' }
$response = @(gh repo view $repoName --json visibility --jq '.visibility' 2>&1)
if ($LASTEXITCODE -eq 0) {
    if (($response -join '').Trim() -ne 'PUBLIC') { throw 'Existing repository is not public; review its contents before changing visibility.' }
} elseif (($response -join "`n") -match 'HTTP 404|Could not resolve to a Repository') {
    gh repo create $repoName --public
    if ($LASTEXITCODE -ne 0) { throw 'GitHub repository creation failed.' }
} else {
    throw ('Cannot determine repository state: ' + ($response -join "`n"))
}
if (-not $hasOrigin) {
    git remote add origin $repoUrl
    if ($LASTEXITCODE -ne 0) { throw 'Cannot configure origin.' }
}
git push -u origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed; remote history has been preserved. Do not force-push.' }

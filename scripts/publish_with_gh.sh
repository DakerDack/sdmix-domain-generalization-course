#!/usr/bin/env bash
# Publish reviewed, committed main only. Requires gh auth login and authorization.
set -euo pipefail
REPO_NAME="DakerDack/sdmix-domain-generalization-course"
REPO_URL="https://github.com/$REPO_NAME.git"
if ! command -v gh >/dev/null 2>&1; then echo "GitHub CLI (gh) not installed" >&2; exit 1; fi
if ! gh auth status >/dev/null 2>&1; then echo "Please run: gh auth login" >&2; exit 1; fi
[[ "$(gh api user --jq '.login')" == DakerDack ]] || { echo 'Authenticate as DakerDack.' >&2; exit 1; }
cd "$(dirname "$0")/.."
[[ "$(git branch --show-current)" == main ]] || { echo 'Checkout reviewed main first.' >&2; exit 1; }
CHANGES=$(git status --porcelain)
[[ -z "$CHANGES" ]] || { echo 'Review and commit changes first.' >&2; exit 1; }
ORIGIN=$(git remote get-url origin 2>/dev/null) || ORIGIN=''
[[ -z "$ORIGIN" || "$ORIGIN" == "$REPO_URL" || "$ORIGIN" == "git@github.com:$REPO_NAME.git" ]] || { echo 'origin points elsewhere.' >&2; exit 1; }
if RESPONSE=$(gh repo view "$REPO_NAME" --json visibility --jq '.visibility' 2>&1); then
  [[ "$RESPONSE" == PUBLIC ]] || { echo 'Existing repository is not public; review before changing visibility.' >&2; exit 1; }
elif [[ "$RESPONSE" == *'HTTP 404'* || "$RESPONSE" == *'Could not resolve to a Repository'* ]]; then
  gh repo create "$REPO_NAME" --public
else
  echo "Cannot determine repository state: $RESPONSE" >&2
  exit 1
fi
if [[ -z "$ORIGIN" ]]; then git remote add origin "$REPO_URL"; fi
git push -u origin main

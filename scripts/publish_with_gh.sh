#!/usr/bin/env bash
# Optional local helper: requires GitHub CLI, gh auth login and authorization to create a public repository.
# Do not run unless the owner explicitly intends public publication.
set -euo pipefail
REPO_NAME="sdmix-domain-generalization-course"
if ! command -v gh >/dev/null 2>&1; then echo "GitHub CLI (gh) not installed" >&2; exit 1; fi
if ! gh auth status >/dev/null 2>&1; then echo "Please run: gh auth login" >&2; exit 1; fi
cd "$(dirname "$0")/.."
if [ ! -d .git ]; then git init -b main; fi
git add .
if ! git diff --cached --quiet; then git commit -m "docs: initialize SDMix course project charter and handoff tasks"; fi
gh repo create "$REPO_NAME" --public --source . --remote origin --push

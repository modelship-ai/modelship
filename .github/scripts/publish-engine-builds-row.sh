#!/usr/bin/env bash
# Points one build's row of modelship-ai/engine-builds' README at the release just published.
# Usage: publish-engine-builds-row.sh KEY BUILD UPSTREAM WORKFLOW
#   KEY       the row's marker, e.g. sdcpp
#   BUILD     what the release holds, as Markdown
#   UPSTREAM  the upstream GitHub repo, owner/name
#   WORKFLOW  the modelship workflow file that builds it
# Reads ENGINE_BUILDS_REPO, RELEASE and GH_TOKEN (push access to ENGINE_BUILDS_REPO) from the environment.
set -euo pipefail

KEY=$1 BUILD=$2 UPSTREAM=$3 WORKFLOW=$4
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
ROW="| ${BUILD} | [${UPSTREAM}](https://github.com/${UPSTREAM}) | [\`${RELEASE}\`](https://github.com/${ENGINE_BUILDS_REPO}/releases/tag/${RELEASE}) ($(date -u +%Y-%m-%d)) | [\`${WORKFLOW}\`](https://github.com/modelship-ai/modelship/blob/main/.github/workflows/${WORKFLOW}) |"

DIR=$(mktemp -d)
git clone -q --depth 1 "https://x-access-token:${GH_TOKEN}@github.com/${ENGINE_BUILDS_REPO}.git" "$DIR"
cd "$DIR"
git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"

# Another build's publish job may push between our clone and our push: start again from its commit.
for attempt in 1 2 3 4 5; do
  python3 "$SCRIPTS/engine_builds_readme.py" README.md "$KEY" "$ROW"
  if git diff --quiet; then
    echo "README already lists ${RELEASE}"
    exit 0
  fi
  git commit -q -am "docs: ${RELEASE}"
  if git push -q origin HEAD:main; then
    echo "README now lists ${RELEASE}"
    exit 0
  fi
  echo "push ${attempt} lost a race; retrying"
  git fetch -q --depth 1 origin main
  git reset -q --hard origin/main
done
echo "::error::couldn't push the README row for ${RELEASE}"
exit 1

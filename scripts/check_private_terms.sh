#!/usr/bin/env sh
# Refuse a commit that would put a private word (employer name, work email, gateway host...) into this PUBLIC repo.
# The words live only in the git-ignored .env, as PRIVATE_TERMS=word1,word2 (case-insensitive), so this script
# itself names nothing. Installed as the pre-commit and commit-msg hooks by scripts/install_hooks.sh.
#
#   scripts/check_private_terms.sh               # pre-commit: staged added lines + author/committer identity
#   scripts/check_private_terms.sh <msg-file>    # commit-msg: the commit message
set -eu
root=$(git rev-parse --show-toplevel)
terms=$(sed -n 's/^PRIVATE_TERMS=//p' "$root/.env" 2>/dev/null | tail -n 1 | tr -d '"'"'"'\r')
if [ -z "$terms" ]; then
  echo "check_private_terms: PRIVATE_TERMS is not set in .env, so nothing is checked (see AGENTS.md)." >&2
  exit 0
fi
pattern=$(printf '%s' "$terms" | sed 's/[[:space:]]*,[[:space:]]*/|/g; s/^[[:space:]]*//; s/[[:space:]]*$//')

fail() {
  echo "BLOCKED: $1 contains a word from PRIVATE_TERMS (.env). This repo is public; see AGENTS.md." >&2
  exit 1
}

if [ $# -ge 1 ]; then  # commit-msg hook
  grep -v '^#' "$1" | grep -qiE "$pattern" && fail "the commit message"
  exit 0
fi

# pre-commit hook: who is committing, and what is being added
ident="$(git var GIT_AUTHOR_IDENT) $(git var GIT_COMMITTER_IDENT)"
printf '%s' "$ident" | grep -qiE "$pattern" && fail "the git identity (git config user.name / user.email)"
hits=$(git diff --cached --no-color -U0 --diff-filter=ACMR | grep '^+' | grep -v '^+++ ' | grep -iE "$pattern" || true)
[ -n "$hits" ] && fail "a staged line"
names=$(git diff --cached --name-only --diff-filter=ACMR | grep -iE "$pattern" || true)
[ -n "$names" ] && fail "a staged file name"
exit 0

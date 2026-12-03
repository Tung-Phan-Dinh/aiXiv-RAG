#!/usr/bin/env sh
# Install the private-terms guard (scripts/check_private_terms.sh) as this clone's pre-commit and commit-msg hooks.
# Run once per clone, on every machine (hooks are not versioned by git). Works in Git Bash on Windows too.
set -eu
root=$(git rev-parse --show-toplevel)
hooks=$(git rev-parse --git-path hooks)
mkdir -p "$hooks"
printf '#!/usr/bin/env sh\nexec "%s/scripts/check_private_terms.sh"\n' "$root" > "$hooks/pre-commit"
printf '#!/usr/bin/env sh\nexec "%s/scripts/check_private_terms.sh" "$1"\n' "$root" > "$hooks/commit-msg"
chmod +x "$hooks/pre-commit" "$hooks/commit-msg" "$root/scripts/check_private_terms.sh"
echo "installed pre-commit and commit-msg hooks in $hooks"
grep -q '^PRIVATE_TERMS=' "$root/.env" 2>/dev/null || echo "now add PRIVATE_TERMS=word1,word2 to .env (git-ignored)"
echo "git identity for this clone: $(git config user.name) <$(git config user.email)>"

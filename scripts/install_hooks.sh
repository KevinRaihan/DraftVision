#!/usr/bin/env bash
# Install DraftVision git hooks (pre-commit, commit-msg, pre-push) into .git/hooks
# WITHOUT touching any existing post-checkout or post-commit hooks.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOKS_DIR="$REPO_ROOT/.git/hooks"
SRC_DIR="$REPO_ROOT/scripts/hooks"

mkdir -p "$HOOKS_DIR"

for hook in pre-commit commit-msg pre-push; do
  chmod +x "$SRC_DIR/$hook"
  ln -sfn "$SRC_DIR/$hook" "$HOOKS_DIR/$hook"
  echo "Installed $HOOKS_DIR/$hook -> $SRC_DIR/$hook"
done

echo "Preserved existing post-* hooks (if any):"
ls -la "$HOOKS_DIR"/post-* 2>/dev/null || echo "  (none)"

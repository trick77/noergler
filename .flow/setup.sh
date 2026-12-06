#!/usr/bin/env bash
# Flow runs this once per version of this script, on retry and after a sandbox rebuild. Git does not clone
# hooks: without this a session's push has no gate.
set -euo pipefail

# The checkout outlives a rebuild and ship's hook updates itself on push: one that is there needs no
# reinstall, so a rebuild while GitHub is down does not fail the setup.
hook="$(git rev-parse --git-path hooks/pre-push)"
if [ -f "$hook" ] && grep -q "Installed by ship hooks" "$hook"; then
  exit 0
fi
make hooks

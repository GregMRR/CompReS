#!/usr/bin/env bash
# Mutation M3 of round 2: double the half-peak width Δ in peak_of_moment_density.
# The test "linear bin width resolves the peak with bins_per_peak bins" still passes (119/119 CPU and CUDA).
# Run from the repository root: bash design/reviews/src-statistics/r2-E4-mutation.sh
set -euo pipefail
W=$(mktemp -d)/m3
git worktree add -f "$W" HEAD >/dev/null
cp Manifest.toml "$W/"; cp test/Manifest.toml "$W/test/"
sed -i 's|return x\[b_star\], (lo - 1) \* w, hi \* w|return x[b_star], (lo - 1) * w, (2hi - lo + 1) * w|' "$W/src/statistics/bins_estimate.jl"
(cd "$W" && git diff --stat && timeout 900 julia --project=test test/runtests.jl statistics_bins_estimate 2>&1 | grep -E 'Test Summary|\|')
git worktree remove --force "$W"

# A9 competition submission

This directory preserves the A9 candidate frozen on 2026-08-12 from a
worktree based on commit `0c8f9fd16023928eaa4d42dcfb8cb8d80b9773fc`.

Upload `atlas-negative-candidate.zip` to generals.ai. The archive is
self-contained and has the required top-level `my_bot_cpp/` directory. Its
embedded `weights.bin` SHA-256 is
`b57c5852e30e00f93f58b62706ce1382627f00f08b002a7f4f52097f69a01621`.

The remaining files preserve the accepted training checkpoint and its local
evidence:

- `accepted-final.npz`: accepted actor checkpoint.
- `accepted-final.manifest.json`: checkpoint metadata and source bindings.
- `accepted-final.negative-lineage.json`: parent and negative-training lineage.
- `metrics.json`: retention-gate results; A9 selected step 32 and passed all
  local retention checks.
- `run.json`: immutable training configuration and input bindings.
- `SHA256SUMS`: hashes for every preserved payload above.

Before this commit, the exact zip passed an archive integrity check, a clean
extracted C++ build, and an EOF protocol smoke test. These are packaging checks,
not a formal rating qualification: A9 was not promoted through a full fresh-board
arena or demonstrated to have a particular Elo.


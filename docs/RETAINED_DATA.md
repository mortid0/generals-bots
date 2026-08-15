# Repository cleanup and retained data

Cleanup date: 2026-08-13.

The active tree was rebuilt around LG-45. All visible source before cleanup is
preserved on local branch `archive/pre-lg45-20260813`, commit `36519c6`. That
branch contains 284 newly archived source/config/test files plus the three
pre-existing modified RSS-measurement files. It is local and must be pushed or
bundled separately if off-machine recovery is required.

Generated and ignored artifacts were deliberately reduced from about 33 GiB to
119 MiB. Deleted expanded caches, rejected checkpoints, campaign logs, sweep
actors, and failed Run41-Run44 outputs were not copied; they are recoverable
only by regeneration from retained inputs or another external backup.

## Local data allowlist

| Path | Approximate size | Reason retained |
|---|---:|---|
| `data/replays/` | 3.1 GiB, 2,814 JSON files | Raw chronological source replays; best long-term training asset |
| `artifacts/bc_corpus/` | 48 MiB, 2,681 files | Compact competition trajectories and ratings |
| `artifacts/bc_reservoirs/` | 15 MiB | Existing rare-state examples |
| `artifacts/atlas/foundation_20260810/manifests/` | 2.7 MiB | Authenticated board-level BC split and payload hashes |
| `artifacts/atlas/arena_freeze_20260810_a1/` | 7.8 MiB | Held-out development/audit/final board fixtures |
| `artifacts/generals_arena_run3_20260807/` | 1.4 MiB | Authenticated Run3 submission ZIP and evidence |
| `competition/submissions/a9_20260812/` | 5.0 MiB | Frozen A9 opponent and provenance |
| `artifacts/run42/opening-recovery/submission/` | 9.5 MiB | Frozen Run42 actor and native qualification evidence |

The BC split contains 643,668 training actions and is board-disjoint from its
development/audit/final splits. Its absolute paths currently point into
`/home/alex/generals-bots/artifacts/bc_corpus`; moving the corpus requires an
intentional manifest rewrite and reseal.

## Retained identities

```text
045733b7d0cd550c4b0fa09334604c4663de7e04cd120cc1be20e0915b58705c  artifacts/atlas/foundation_20260810/manifests/bc_split_v1.json
bf928a7879fad01f8d93e4a154d05c77500fb77addadfb782cb7e58e270eae5c  artifacts/atlas/arena_freeze_20260810_a1/atlas-arena-board-pool.json
0dbbec6acfb8cfdc26ecf1314d5637340c3df0bee84f85587ff5aba054e66daa  artifacts/generals_arena_run3_20260807/run3_submission.zip
46af0bf715d54be8b4ce4820539e26ea11c3f0311c1d36e6eb627e012c6cea59  competition/submissions/a9_20260812/atlas-negative-candidate.zip
5565541db98ad6873d653f48da6ac6caa30bf4d7b9aae823517302b268c14638  artifacts/run42/opening-recovery/submission/native/actor-v2.bin
```

## Removed categories

- the 28 GiB Run41 expanded 47-plane BC training cache and its development
  cache; LG-45 uses a new 57-plane ABI and must rebuild from compact episodes;
- old Stage 0-12 scripts, docs, GUI, assets, remote client, examples, duplicate
  starter agents, and superseded native actor source;
- Run41-Run44 recovery, DAgger, opening, tempo, selection, and terminal-stop
  experiments;
- rejected Atlas/S4/gate/fixed-PPO checkpoints and training caches;
- the inside-out synthetic sweep weights after its measurements were captured
  in the LG-45 planning record;
- `.orig`, Python caches, compiled agents, generic `.venv`, and package build
  metadata.

The pinned `.venv-cpu` and `.venv-train` environments remain because they are
the active test and training tools. They are rebuildable from `requirements/`.

# LG-45 Generals bot

This repository is the reduced workspace for a submission-scale, stateless
local-global Transformer for the Generals Competition. The frozen v2 deployed
actor is exactly **45,933,583 parameters** and **3,326,498,112 MACs per
21x21 reply**. It is trained in BF16 and submitted with direct INT8 weights
and kernels.

The public v2 carry retains all 1,200 own/enemy spatial deltas but exposes only
12 planes per player: four exact recent deltas and eight signed aggregate
windows spanning lags 4-1199. Two grouped history inputs each contain 2,400
values: army is own-then-opponent for 1,200 turns, and land uses the same
ordering. This is deterministic public state, not recurrent model state.

Progressive depth uses one complete 11-block parameter and checkpoint tree.
Training changes only the active prefix, 3 -> 7 -> 11 blocks; it does not train
or convert three separately shaped models. The immediate local run is a
bootstrap and contract smoke test on retained data, not production training.
Production training remains gated on the planned 50-200M-turn corpus and the
v2 native/export qualification. See [the full plan](docs/LG45_PLAN.md) and the
[retained-data manifest](docs/RETAINED_DATA.md).

## Active layout

- `generals/core/`, `generals/modifiers/`: exact JAX simulator and competition rules.
- `training/lg45/`: authoritative LG-45 architecture/count contract; new code goes here.
- `training/run4/`: frozen, temporary reference for rollout, PPO, checkpoint, export, and evaluation mechanisms.
- `training/{wire,memory,features,policy,symmetry,tactical}.py`: public-state and action ABI foundation.
- `competition/`: constraints, protocol, subprocess harness, fixed boards, and frozen A9 opponent.
- `references/run4_cpp_runtime/`: predecessor native runtime kept only as a rewrite reference.
- `configs/lg45/`: frozen machine-readable model contract.
- `artifacts/` and `data/`: ignored local corpora, fixtures, and frozen opponents listed in `docs/RETAINED_DATA.md`.

The pre-cleanup source is recoverable on local branch
`archive/pre-lg45-20260813` at commit `36519c6`. It is not a remote backup.

## Quick checks

```bash
make spec
make test-core
make test-lg45
make test-reference
```

CPU and GPU environments are pinned separately:

```bash
make env-cpu
make env-train
```

## Competition contract

The checked-in contract currently records a 50 MiB ZIP, 512 MiB unpacked,
2 GiB RAM, one CPU core, a 10 s first reply, 150 ms later replies, no GPU, and
offline execution. The organizer does not publish the arena CPU/ISA. Refresh
and re-attest [arena_constraints.json](competition/arena_constraints.json)
before producing final submission bytes.

The one complete LG-45 tree has deployment exits after global blocks 7, 9,
and 11. The process selects one prefix once, following an exact-kernel startup
calibration. These are three exits from one checkpoint, not three models;
state-dependent early exit is out of scope.

## Current stop condition

Do not treat the current local bootstrap as the production candidate or rent a
production GPU pod for it. First finish the production data gates and qualify
the exact v2 high-entropy INT8 actor, including the full-history public ABI,
through the complete wire-to-features-to-policy path on VNNI and older AVX2
hardware. The existing native timings are historical v1 evidence; if the v2
block-7 prefix cannot meet the internal CPU gate, the architecture must change
before expensive training.

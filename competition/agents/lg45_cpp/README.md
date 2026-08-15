# LG-45 v2 random-q8 feasibility runtime

This directory contains a standalone, single-threaded C++20 execution path for
the frozen `training/lg45/spec.py` v2 architecture. It instantiates one
complete 11-block tree with exactly 45,933,583 logical parameters and
3,326,498,112 full-depth MAC/reply. Signed-q8 dense weights execute directly
with dynamic per-row activation quantization; residuals, RMSNorm, attention,
softmax, and logits remain FP32. Exits 7, 9, and 11 select prefixes of this same
tree, not separately shaped or trained models.

The synthetic game is advanced through one long-lived 1,200-turn public state.
The carry retains full int32 own/enemy spatial-delta rings and exposes exact
lags 0-3 plus eight signed log-spaced sums. Its two 2,400-value history inputs
are grouped army and land, each own-then-opponent with chronological left-zero
padding.
Default checkpoints cover opening, midgame, the turn-800 transition, and late
endgame. The tensor path is fixed-shape, so game phase should affect feature
construction but not model arithmetic.

```bash
./build.sh
./lg45-benchmark --iterations 20 --warmup 2 --kernel auto
./lg45-benchmark --iterations 10 --warmup 1 --kernel avx2 --exits 7,9,11
./lg45-benchmark --iterations 1 --warmup 1 --kernel scalar --exits 7 --turns 800
../../../.venv-cpu/bin/python ../../../scripts/lg45_latency_stress.py --exit 11 --kernel auto
../../../.venv-cpu/bin/python ../../../scripts/lg45_latency_stress.py --exit 11 --kernel avx2
../../../.venv-cpu/bin/python ../../../scripts/lg45_latency_stress.py --turns 100 --exit 11 --tactical-turn800
```

Output is JSONL: one metadata record, one record per exit/turn pair, and a
completion checksum. `auto` selects AVX-512 VNNI, then AVX2, then scalar.
Neither build flags nor runtime use more than one thread.

This is a shape/kernel feasibility actor, not a trained submission. The random
payload contains exactly one byte per deployed logical parameter. Generate it
with `./lg45-generate-weights weights-random-q8.bin`; then pass `--weights` to
the benchmark. The long-lived protocol actor is `run.sh`; configure its fixed
prefix and dispatch path with `LG45_EXIT` and `LG45_KERNEL`. It combines the
retained exact public base-feature builder with the frozen v2 full-history
carry, exact eight-channel legality, and retained tactical resolver.

The current local supervised run is only a bootstrap and contract test over
retained data, not production training. Production status requires the
50-200M-turn data gates, a versioned trained export, complete Python/native
parity, g++ 12.2, all board dimensions, exact archive rehearsal, and VNNI plus
real older-AVX2 qualification.

The random stream is a conservative loader/RSS test rather than the final
exporter ABI. Frozen v2 packing projects:

| Member | Bytes |
|---|---:|
| Packed q8 matrices, including alignment | 45,922,176 |
| FP16 non-matrix parameters | 79,774 |
| FP16 per-output scales | 157,452 |
| Header/version/hash allowance | 4,096 |
| Total production payload | 46,163,498 |

With 24,774 bytes of historical stored-source overhead, the projected ZIP is
46,188,272 bytes, leaving 6,240,528 bytes (5.951 MiB) below the official
52,428,800-byte limit. This remains a projection until the exact production
source and versioned trained payload are archived reproducibly.

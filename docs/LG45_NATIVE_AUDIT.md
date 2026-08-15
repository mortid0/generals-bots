# LG-45 native audit: historical v1 feasibility and frozen v2 status

Date: 2026-08-13

The latency, RSS, archive, and long-lived-process measurements in this report
are historical v1 results. They bind the former 44,946,191-parameter,
3,325,510,976-MAC shape with K=12 raw spatial lags and T=512 opponent-only
scoreboards to real signed-q8 C++ execution. They remain useful kernel evidence
but are not measurements of the frozen v2 candidate.

The frozen v2 candidate has 45,933,583 parameters and 3,326,498,112 MAC/reply.
It retains full 1,200-turn int32 own/enemy spatial-delta rings while exposing
the same 12 planes per player: exact lags 0-3 and signed sums over `[4,8)`,
`[8,16)`, `[16,32)`, `[32,64)`, `[64,128)`, `[128,256)`,
`[256,512)`, and `[512,1200)`. Its two grouped 2,400-value history inputs
are army own-then-opponent and land own-then-opponent, each chronological and
left-zero-padded across 1,200 turns, encoded by `2400 -> 192 -> 512`.

Progressive training and deployment use one complete 11-block parameter and
checkpoint tree. Active depths 3, 7, and 11 are a training curriculum; exits
7, 9, and 11 are prefixes from that same tree, never separate models.

## Frozen v2 accounting and qualification status

The current native packer accounts for this production serialization:

| Member | Bytes |
|---|---:|
| Packed q8 matrices, including alignment | 45,922,176 |
| FP16 non-matrix parameters | 79,774 |
| FP16 per-output scales | 157,452 |
| Header/version/hash allowance | 4,096 |
| Total production payload | 46,163,498 |

Using the historical 24,774-byte stored-source overhead projects a
46,188,272-byte ZIP and 6,240,528 bytes (5.951 MiB) of official ZIP headroom.
The payload ledger is exact for the frozen dimensions; the archive overhead is
still a projection. The v2 actor must repeat all latency, RSS, g++ 12.2,
archive, Python/native parity, and older-AVX2 qualification gates before the
current local bootstrap can be treated as a production training candidate.

## Historical v1 machine and hard contract

- AMD Ryzen 9 7950X, performance governor. Direct microbenchmarks were pinned
  to CPU 0; the end-to-end actor was single-threaded but not affinity-pinned.
- Local compiler: g++ 13.3.0. The final clean build still needs official g++
  12.2 qualification.
- Local ISA: AVX-512 VNNI and AVX2. Both paths were forced separately.
- [Official contract](https://www.generals.bot/docs) rechecked live: 10,000 ms first reply, 150 ms later
  replies, one CPU core, no GPU, 2 GiB RAM, 50 MiB ZIP, and 512 MiB unpacked.
- The arena CPU model and ISA remain unpublished. A forced AVX2 run on this
  Zen 4 CPU is not a substitute for an older AVX2 host.

Random stream:

```text
bytes: 44,946,191
sha256: f87c8456e66ae35f718f957798b1e5732a0c3e738d82275a11e0f2eab8c09317
```

## Historical v1 direct model-kernel results

All rows below use the file-backed high-entropy payload. Values are milliseconds.
Each stage has 30 timed samples after three warmups.

| Kernel | Exit | Stage | p50 | p95 | p99/max |
|---|---:|---|---:|---:|---:|
| VNNI | 11 | opening | 89.56 | 91.78 | 92.30 |
| VNNI | 11 | mid | 89.17 | 89.69 | 89.84 |
| VNNI | 11 | turn 800 | 89.40 | 91.99 | 96.74 |
| VNNI | 11 | end | 89.35 | 89.99 | 90.25 |
| AVX2 | 11 | opening | 111.35 | 113.72 | 113.74 |
| AVX2 | 11 | mid | 111.26 | 111.57 | 111.67 |
| AVX2 | 11 | turn 800 | 111.09 | 112.20 | 124.83 |
| AVX2 | 11 | end | 111.34 | 112.03 | 112.33 |
| AVX2 | 9 | turn 800 | 98.96 | 100.32 | 100.41 |
| AVX2 | 7 | turn 800 | 86.58 | 87.00 | 87.17 |

Full-depth VNNI mean phase split was approximately 20.1 ms local encoding and
tokenization, 48.8 ms global trunk, 14.6 ms local decoding, and 5.7 ms heads.
Full-depth AVX2 was approximately 22.4 + 66.5 + 15.7 + 6.2 ms. Global q8
linears, then local pointwise blocks, are the optimization targets.

The portable scalar exit-7 probe took 203.8 ms warm and 208.2 ms cold. It
cannot satisfy the 150 ms deadline. A non-AVX2 machine needs a small trained
exit or an immediate legal heuristic fallback.

## Historical v1 complete long-lived actor results

The full process parsed 1,200 chronological 21x21 wire frames, maintained
public memory/history, built the 57 planes, decoded a legal action, ran the
tactical resolver, and flushed one reply. All four exit/kernel runs produced
1,200 of 1,200 legal replies with zero protocol faults, no forfeit, and clean
EOF.

| Kernel | Exit | First reply | Opening steady p99/max | Mid p99/max | Turn-800 p99/max | End p99/max |
|---|---:|---:|---:|---:|---:|---:|
| VNNI | 7 | 443.27 | 73.20 / 73.20 | 74.06 / 74.23 | 73.51 / 73.51 | 73.69 / 73.77 |
| AVX2 | 7 | 452.93 | 87.80 / 87.80 | 88.01 / 88.73 | 89.17 / 89.17 | 88.63 / 89.23 |
| VNNI | 11 | 460.04 | 92.93 / 92.93 | 93.84 / 100.94 | 100.39 / 100.39 | 98.83 / 99.03 |
| AVX2 | 11 | 479.96 | 114.88 / 114.88 | 114.26 / 114.79 | 115.49 / 115.49 | 114.91 / 127.63 |

Additional 99-frame adversarial mutual-deathtouch fixtures at turns 800-850
also returned only legal actions with zero faults. VNNI p99/max was 75.92 ms
at exit 7 and 94.84 ms at full exit 11. A direct probe confirmed that the
resolver selected the finishing move from `(10, 11)` onto the opposing general
at `(10, 12)`.

The result is stage-invariant as expected. History is bounded and the dense
tensor shapes do not grow with turn. Turn 800 does not intrinsically make the
network slower; only action/feature branches can differ.

## Historical v1 memory and archive

Observed full-process memory was flat after first inference:

| Kernel | Turn 0 RSS | Turn 1 through 1199 RSS | VmHWM |
|---|---:|---:|---:|
| VNNI | 55,005,184 B | 52,264,960 B | 59,338,752 B |
| AVX2 | 54,931,456 B | 52,191,232 B | 59,256,832 B |

The VNNI high-water mark leaves 2,088,144,896 bytes (1.945 GiB) below the
2 GiB cap. Runtime RAM is not a capacity limit.

The current random stream is deliberately not the final export ABI. A
credible runtime-packed production payload is estimated as:

| Member | Bytes |
|---|---:|
| Packed q8 matrices, including alignment | 44,922,752 |
| FP16 non-matrix parameters | 79,262 |
| FP16 per-output scales | 156,940 |
| Header/version/hash allowance | 4,096 |
| Total | 45,163,050 |

A stored-weight prototype ZIP with the current random payload and required
source/header files is 44,970,965 bytes. Replacing its payload with the above
production estimate projects 45,187,824 bytes, leaving 7,240,976 bytes (6.906
MiB) below the official 52,428,800-byte limit. This is a size rehearsal only:
the prototype still uses repository-relative reference headers, and the final
ABI/hash is not implemented.

## Historical v1 capacity ceiling

One extra global block costs 3,803,136 parameters and about 219,988,992 MAC.
At one byte per scalar:

- 12 blocks: 48,749,327 logical parameters. It should fit, with roughly 3.3
  MiB of projected ZIP margin.
- 13 blocks: 52,552,463 raw parameter bytes, already 123,663 bytes over the
  complete ZIP limit before scales, metadata, or source. It cannot fit as q8.
- Packed q7 could make approximately 14 blocks/~56.36M parameters fit, then
  unpack to q8 during the first-response allowance. It adds QAT/format risk
  and does not reduce compute, so it is not recommended yet.

Compute is the practical hard wall. Full depth has good local VNNI margin but
only about 25 ms observed AVX2 max margin on this unusually fast CPU. Do not
add block 12 before qualification on an older AVX2-only machine.

## Frozen v2 history decision

The former recommendation is now the frozen v2 public-history contract:

- Historical v1 K=12/T=512 history payload: 50,472 B.
- Frozen v2 actor-history payload: 4,257,528 B, including the 4,233,600-byte
  full lossless int32 own/enemy spatial-delta ring.
- Every raw 21x21 public wire frame for 1,200 turns in an int32 layout:
  6,374,400 B.

The frozen decision is:

1. Retain the full 1,200-turn spatial-delta ring, but expose the same 12 input
   planes: four exact recent deltas plus aggregate windows 4-7, 8-15, 16-31,
   32-63, 64-127, 128-255, 256-511, and 512-1199. This covers the full game
   with no parameter or MAC increase.
2. Extend public scoreboards to 1,200 turns and include both players' army and
   land totals. Two grouped `2400 -> 192 -> 512` encoders yield exactly
   45,933,583 parameters and 3,326,498,112 MACs: +987,392 parameters but only
   +987,136 MACs. This is a much safer route to the requested ~46M capacity
   than another always-active trunk block.
3. Keep the grouped learned history encoders in the deployed contract.
   Deterministic-summary alternatives may be studied as diagnostics, but they
   do not silently mutate the frozen actor ABI.

The v2 decision spends spare storage and RAM on public history, not raw depth.
Block 12 is not part of the candidate and remains forbidden until the complete
v2 actor qualifies on a real older AVX2-only host.

Do not cache the existing Transformer's K/V tensors across turns. All spatial
tokens can change, four local blocks spread those changes, and bidirectional
global attention couples every token. Reusing K/V would silently create a
different recurrent model that requires sequence training.

Safe caches are runtime-packed weights/scales, one fixed aligned scratch
arena, RoPE tables, relative-bias lookup indices, direction embeddings,
topology/active masks, and selectively invalidated feature maps. A genuinely
causal event branch is memory-feasible, but it changes LG into a recurrent
model and forfeits the independently shuffled training advantage.

## Frozen v2 work before production qualification

1. Replace per-layer `std::vector` allocation with a 3-5 MiB aligned scratch
   arena.
2. Precompute RoPE sine/cosine, relative-bias indices, and direction vectors.
   The prototype currently evaluates roughly 138,000 RoPE transcendental
   triplets per full reply.
3. Fuse Q/K/V and quantize their shared normalized input once.
4. Add a saturation-safe AVX2 dot path, such as 7-bit activations plus
   `vpmaddubsw` and precomputed weight-sum correction.
5. Train and deep-supervise exits 7/9/11 in one complete checkpoint tree.
   Calibrate once during the 10-second first-reply window, then fix the deepest
   prefix with measured margin for the game.
6. Prove circular-ring and grouped-history Python/native parity for 1,200 turns.
7. Vendor the protocol/features/tactical sources into the submission and
   replace the random stream with a versioned, authenticated tensor ABI.
8. Run exact q8 parity, g++ 12.2 builds, all 16 board dimensions, and a real
   older AVX2-only host before purchasing the production training run.

Reproduction commands are documented in
`competition/agents/lg45_cpp/README.md`; the end-to-end driver is
`scripts/lg45_latency_stress.py`.

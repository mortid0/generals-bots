# Run4 native campaign runtime

This directory is an isolated, dependency-free C++17 deployment path for the
Run4 v2 actor. It does not modify or depend on `my_bot_cpp` v1.

The runtime implements:

- the authenticated Run4 v2 FP16/FP32 actor reader, including strict config
  v1/v2 schemas and every wire/memory/channel/scalar/action/history/weight ABI;
- public-wire memory and Run4 history (seven newest-first spatial delta planes
  and 512 chronological public scoreboard samples for the campaign model);
- the exact 31 legacy planes, coordinates, history planes, temporal inputs,
  legality masks, and 21x21 padding contract;
- patch embedding, temporal MLPs, pre-norm Transformer blocks, masked
  multi-head attention, GELU feed-forwards, move/build/type/value heads, and
  categorical value expectation;
- masked hierarchical joint-greedy move/build/pass inference with frozen
  first-index ties;
- the bounded public-wire one-tick tactical resolver, mechanically ported from
  `my_bot_cpp/tactical.hpp` source SHA-256
  `351fa35b99b98600ea7b05ef386fe0ede43d0dccf5714e63eade505e8c1b8e57`;
  and
- a hardened stdio competition process that consumes every malformed frame
  slot and fails closed to a legal action/pass.

## Compute contract

The embedded config records the **training** compute (`use_bfloat16=true` for
the 4.92M campaign profile). Native deployment deliberately uses FP32. Parity
therefore compares C++ against:

```python
network.actor_forward(parsed_fp16_params, inputs, config,
                      compute_dtype=jax.numpy.float32)
```

It does not claim bit-exact equivalence to BF16 training inference. FP16 is
only the authenticated on-disk representation; both readers dequantize the
same values to FP32. Different valid FP32 reduction orders use the
preregistered maximum absolute logit/value tolerance of 1e-4, while history,
masks, and final greedy actions must match exactly. The measured campaign
fixture's maximum logit error was 6.627454e-6 and its value-expectation error
was 1.129209e-8.

## Build and run

```bash
./build.sh
GENBOT_RUN4_WEIGHTS=/absolute/path/actor-v2.bin ./run.sh
```

`build.sh` produces `run4-agent`, `run4-inspect`, `run4-parity`, and
`run4-benchmark`. The production binary uses runtime-dispatched AVX-512/FMA,
AVX2/FMA, or a portable FP32 kernel; it is compiled without `-march=native`.

## Reproducible latency gate

```bash
./qualify_latency.sh /absolute/path/actor-v2.bin 1000 50
GENBOT_RUN4_DISABLE_AVX512=1 \
  ./qualify_latency.sh /absolute/path/actor-v2.bin 1000 50
```

The benchmark covers the complete per-turn path: public-wire memory/history,
feature construction, Transformer/value forward, masks, hierarchical greedy,
and the tactical resolver. It rejects any actor other than the exact 4,920,276-parameter
campaign architecture and reports nearest-rank percentiles. `taskset` pins it
to one CPU (core 0 by default; override `GENBOT_RUN4_BENCHMARK_CORE`).

Qualification on 2026-08-12 used a Ryzen 9 7950X, GCC 13.3.0, one pinned CPU,
an authenticated random campaign-shape FP16 actor (SHA-256
`340dcd609de3009111e7432878756deac45c44b62ba0f4ce927dbc3303fbf7bd`),
1,000 measured turns, and 50 warmups:

| dense kernel | mean | p50 | p95 | p99 | max | p99 <=100 ms | p99 <=150 ms |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| AVX-512/FMA | 8.880 ms | 8.796 | 10.960 | 12.324 | 13.810 | yes | yes |
| AVX2/FMA | 10.748 ms | 10.742 | 10.784 | 10.897 | 11.347 | yes | yes |

The portable scalar fallback was separately sampled for 50 turns: p99
104.974 ms. It misses the internal 100 ms target but remained below the arena's
150 ms deadline on this CPU. These measurements qualify the architecture on
this machine, not an unpublished arena CPU. A final trained actor must rerun
parity and pinned-core latency qualification before packaging.

The campaign architecture performs approximately 224,179,968 MACs per view
and stores 4,920,276 parameters in about 9.85 MB plus authenticated metadata.

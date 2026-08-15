# LG-45 Cell-Region Architecture Audit

Status: read-only architecture and feasibility audit, 2026-08-13.

This document defines an experimental Cell-Region variant of LG-45 and
accounts for it without changing the frozen LG-45 v2 actor, checkpoint, spec,
exporter, or native runtime. The current patch model remains the control.
Implementing this design requires a separate model/config lineage and a new
weight ABI.

## 1. Frozen control

The authoritative control is `training/lg45/spec.py`:

- board cells `N = 21 * 21 = 441`;
- local width `C = 192`;
- global width `D = 512`;
- global FFN width `F = 1792`;
- 11 global blocks and 8 nonspatial tokens;
- 49 fixed 3x3 patch tokens, hence 57 global tokens;
- 45,933,583 deployed parameters;
- 3,326,498,112 worst-case dense MAC/reply;
- 46,163,498 bytes projected production payload after the 1,200-turn
  history revision.

The dense-MAC ledger intentionally follows the existing spec convention. It
counts convolutions, dense products, attention QK/AV products, and weighted
pooling products. It does not count exponentials, logarithms, divisions,
normalization, bias addition, RoPE, comparisons, or table lookup. Those
operations are listed separately because they can still determine wall-clock
latency.

The Cell-Region experiment removes these control components:

| Removed component | Parameters | Dense MAC/reply |
|---|---:|---:|
| 3x3/stride-3 patch projection | 885,760 | 43,352,064 |
| Patch context projection, skip projection, fusion bias | 135,360 | 21,073,920 |
| Total removed | 1,021,120 | 64,425,984 |

The local stem, four local encoder blocks, histories, learned nonspatial
tokens, 11-block global trunk, policy/value heads, and the first three local
decoder blocks are otherwise unchanged.

## 2. Lean Cell-Region operator

Let `X` be the active-cell local representation with shape `[441, 192]` and
`m` the public active-cell mask. Padding is never allowed to contribute.
Mountains remain active topology unless a separately named ablation says
otherwise.

### 2.1 Learned assignment

For `K` learned region channels:

```text
L[i,k] = X[i,:] W_assignment[:,k] + b_assignment[k]
A[i,:] = softmax(L[i,:]) if m[i] else 0
```

`W_assignment` has shape `[192,K]` and the bias has shape `[K]`.
Region channels keep a fixed learned identity. They are not sorted by
centroid, and no input-dependent permutation is inserted.

Exact cost:

```text
P_assignment = 192K + K = 193K
M_assignment = 441 * 192K = 84,672K
```

### 2.2 Three statistics without redundant width

For every region:

```text
c[k]   = sum_i A[i,k]
S[k,:] = sum_i A[i,k] X[i,:]
mu     = S / max(c, epsilon)
z      = tau * log(
           sum_i A[i,k] exp(X[i,:] / tau) / max(c, epsilon)
         )
ell    = log1p(c)
```

`tau` is a frozen positive contract value. The smooth maximum uses a stable
log-sum-exp implementation in FP32.

The projected statistics are `[mu, z, ell]`, with logical width
`192 + 192 + 1 = 385`. A separate 192-wide sum is intentionally omitted:
`S = c * mu`, while `log1p` is invertible. The lean representation
therefore retains sum, count, mean, and peak information without concatenating
two redundant 192-wide tensors.

Mean and smooth aggregation each cost `84,672K` dense MAC. Count accumulation,
division, and `log1p` are outside the existing dense-MAC convention.

### 2.3 Aligned projection

The logical 385-to-512 affine projection is evaluated as:

```text
R = mu W_mean + z W_smooth + ell w_count + b
R = RMSNorm(R)
```

where `W_mean` and `W_smooth` are each `[192,512]`, `w_count` and
`b` are each `[512]`, and RMSNorm has 512 gains.

This split is mathematically the same as one `385 -> 512` matrix, but it is
important for the native runtime. The current Q8 kernel pads every matrix
input to a multiple of 64. A monolithic 385-wide input pads to 448 and wastes
`63 * 512 = 32,256` packed weight bytes plus corresponding dot-product work.
Two 192-wide Q8 products stay aligned; the count vector is retained in FP16.

Exact logical cost:

```text
P_region_projection = 2 * 192 * 512 + 3 * 512 = 198,144
M_region_projection = K * (2 * 192 * 512 + 512) = 197,120K
```

### 2.4 Global relation and position

The global sequence has `n = K + 8` tokens. The first `K` are regions; the
other eight are the two history tokens and six learned policy/value/belief
tokens.

The mainline relation design retains the existing factorized
`[2,41,8]` relative-bias table, exactly 656 parameters. Assignment-weighted
row and column centroids replace fixed patch-grid coordinates. Continuous
2-D RoPE is evaluated at centroids scaled by `1/3`, preserving roughly the
control patch-grid frequency range. The relative table instead interpolates
raw cell-coordinate deltas at scale `1.0`, so the full 41-entry axis can
represent offsets `-20..20`. These are deliberately separate coordinate
contracts, not an accidental shared scale. The table shape is reusable, but
its meaning differs from v2's patch-grid offsets; a v2-to-v3 partial
initialization must therefore leave this table fresh.

For 11 blocks:

```text
M_global_linear =
    11 * n * (4D^2 + 3DF)
  = 11 * n * 3,801,088

M_global_attention =
    11 * 2 * n^2 * D
  = 11 * 1,024 * n^2
```

Global-trunk parameter count is unchanged.

Centroid construction and four-tap relation interpolation add the following
mul-adds outside the frozen dense-MAC convention:

| K | Centroid plus interpolated relation mul-adds |
|---:|---:|
| 24 | 39,600 |
| 32 | 60,992 |
| 40 | 86,480 |

A full learned `[8,K,K]` pair table is an optional ablation, not the
mainline. It replaces 656 parameters with 4,608, 8,192, or 12,800 parameters
for K=24, 32, or 40. It adds no dense MAC, but binds arbitrary region IDs and
does not itself encode geometry.

An assignment-derived four-neighbor adjacency bias is another later ablation.
Sparse neighbor summation followed by `A^T(EA)` costs approximately
`441K^2 + 8K^2` mul-adds: 258,624, 459,776, or 718,400 for K=24, 32, or 40.
Only eight learned per-head scales are required.

### 2.5 Unpool and local refinement

After the global trunk, region tokens are projected from 512 to 192 and
unpooled with the same assignment:

```text
U_region = R_global W_unpool
U_cell   = A U_region
Y        = SiLU(X + U_cell)
```

The old context projection, skip projection, and fusion bias do not survive.
The direct skip keeps local identity information. Three additional ordinary
local blocks are then applied after unpool, for six decoder blocks total.

Exact unpool cost:

```text
P_unpool = 512 * 192 = 98,304
M_unpool = K * 512 * 192 + 441K * 192 = 182,976K
```

One ordinary `C=192, E=384, kernel=5` local block costs:

```text
P_local_block = 226,560
M_local_block = 99,658,944
```

Three blocks therefore add 679,680 parameters and 298,976,832 MAC.

## 3. Exact full ledgers

The complete Cell-Region bridge before the three extra local blocks is:

```text
P_bridge(K) = 296,448 + 193K
M_bridge(K) = 634,112K
```

The full 11-block result with three extra local blocks is:

```text
P_total(K) =
    45,933,583
  - 1,021,120
  + (296,448 + 193K)
  + 679,680

M_total(K) =
    842,193,216
  + 298,976,832
  + 634,112K
  + 11 * (K + 8) * 3,801,088
  + 11 * 1,024 * (K + 8)^2
```

`842,193,216` is the unchanged non-global dense-MAC core after removing
patch projection and local fusion.

| Design | Global tokens | Parameters | Delta vs control | Dense MAC/reply | Delta vs control | Control MAC fraction |
|---|---:|---:|---:|---:|---:|---:|
| Patch49 control | 57 | 45,933,583 | 0 | 3,326,498,112 | 0 | 100.00% |
| Region K24 + 3 local | 32 | 45,893,223 | -40,360 | 2,505,906,048 | -820,592,064 | 75.33% |
| Region K32 + 3 local | 40 | 45,894,767 | -38,816 | 2,851,962,752 | -474,535,360 | 85.73% |
| Region K40 + 3 local | 48 | 45,896,311 | -37,272 | 3,199,461,248 | -127,036,864 | 96.18% |

All three variants fit both parameter and inference-MAC ceilings. The three
extra local blocks make parameter matching very close, within 0.09% of the
control. K32 is the initial target because it retains 474,535,360 MAC, or
14.27%, as practical runtime/CPU headroom. K40 is the higher-token
matched-compute/capacity ablation; it retains 127,036,864 MAC, or 3.82%, of
headroom.

The remaining K40 compute cannot be filled inside its remaining 37,272
parameter gap with conventional untied per-cell layers. Such a layer yields
at most roughly 441 MAC per added parameter, whereas closing the remaining
gap would require roughly 3,408 MAC per parameter. Weight tying or deliberate
recomputation could consume the gap, but would not be a clean capacity match.

### 3.1 Progressive-depth accounting

The extra local work is active at every depth. Exact dense MACs are:

| Design | Depth 3 | Depth 7 | Depth 11 |
|---|---:|---:|---:|
| Patch49 control | 1,566,586,176 | 2,446,542,144 | 3,326,498,112 |
| Region K24 + 3 | 1,524,438,912 | 2,015,172,480 | 2,505,906,048 |
| Region K32 + 3 | 1,622,507,392 | 2,237,235,072 | 2,851,962,752 |
| Region K40 + 3 | 1,720,969,088 | 2,460,215,168 | 3,199,461,248 |

To equalize theoretical training MAC with the control at each stage, multiply
sample-updates by:

| Design | Depth 3 | Depth 7 | Depth 11 |
|---|---:|---:|---:|
| Region K24 + 3 | 1.02765 | 1.21406 | 1.32746 |
| Region K32 + 3 | 0.96553 | 1.09356 | 1.16639 |
| Region K40 + 3 | 0.91029 | 0.99444 | 1.03971 |

These are initialization ratios. Assignment and smooth-maximum backward work
is not represented by the inference MAC ledger. Final step allocation must use
measured H100 training-step time or profiler FLOPs with the same batch,
optimizer, precision, and auxiliary heads.

## 4. Production payload

The corrected post-history-revision control payload is 46,163,498 bytes.
Using the native runtime's current production accounting:

- Q8 matrix inputs are padded to a multiple of 64;
- one FP16 scale is stored per matrix output;
- nonmatrix parameters are stored in FP16;
- the three-stat projection uses the aligned split described above.

The exact projected model-payload results are:

| Design | Projected payload bytes | Delta vs control |
|---|---:|---:|
| Patch49 control | 46,163,498 | 0 |
| Region K24 + 3 | 46,132,810 | -30,688 |
| Region K32 + 3 | 46,134,378 | -29,120 |
| Region K40 + 3 | 46,135,946 | -27,552 |

These values are model payloads before source drift. A new ZIP projection must
include the actual ABI-v3 source and exporter; it must not reuse the old source
size blindly.

For comparison, a monolithic `385 -> 512` Q8 projection erases almost all
of this saving through input padding. With that layout the K24/K32/K40
payloads would be 32, 1,600, and 3,168 bytes larger than the control,
respectively. The aligned split is therefore part of the proposal, not an
optional implementation detail.

## 5. Mean-only ablation

A clean K32 ablation removes smooth maximum and the count projection, pools
only the weighted mean, and uses one aligned `192 -> 512` projection.
Assignment, relation, unpool, and the three extra local blocks remain.

| Design | Parameters | Dense MAC/reply | Projected payload bytes |
|---|---:|---:|---:|
| K32 three-stat + 3 | 45,894,767 | 2,851,962,752 | 46,134,378 |
| K32 mean-only + 3 | 45,795,951 | 2,846,091,136 | 46,034,026 |
| K32 mean-only delta | -98,816 | -5,871,616 | -100,352 |
| K40 three-stat + 3 | 45,896,311 | 3,199,461,248 | 46,135,946 |
| K40 mean-only + 3 | 45,797,495 | 3,192,121,728 | 46,035,594 |
| K40 mean-only delta | -98,816 | -7,339,520 | -100,352 |

The small dense-MAC difference understates the ablation: mean-only also removes
the smoothmax exponential/logarithm path and its backward activations. Run this
ablation first to establish whether peak information justifies its native and
training latency.

## 6. Optional near-equal P/M diagnostic

If a reviewer requires one arithmetic point that matches both logical
parameters and logical inference MAC almost exactly, a deliberately awkward
K40 construction exists:

- lean K40 three-stat bridge;
- four full extra local blocks;
- one narrow local block with expansion 151;
- reduce the aggregate global FFN width by 183 channels: seven blocks at
  `F=1775` and four at `F=1776`.

It has 45,934,135 parameters, 552 above the control, and 3,326,101,184 logical
MAC, 396,928 below the control.

This is a diagnostic, not the recommended model. Heterogeneous FFNs and the
151-wide expansion trigger 64-wide Q8 padding, so native executed dot work no
longer tracks the logical ledger cleanly. It also confounds the architectural
comparison with uneven block widths.

## 7. Non-dense and numerical risks

The following work is absent from the headline MAC numbers:

- assignment softmax: `441K` exponentials and reductions;
- shared smoothmax input field: 84,672 exponentials;
- smoothmax output: `192K` logarithms and normalization operations;
- count `log1p`, `192K` mean divisions, and empty-region guards;
- continuous RoPE and centroid-relative-bias interpolation;
- FP32 assignment weights, counts, log-sum-exp state, and unpool accumulation;
- backward storage and gradients through assignment and smooth maximum.

Required safeguards:

- compute assignment logits, counts, stable log-sum-exp, and normalization in
  FP32;
- apply the active mask before counts and all aggregates;
- clamp denominators and deterministically zero effectively empty tokens;
- assert finite forward and backward values for collapsed and nearly empty
  regions;
- stream the smoothmax accumulation rather than materializing a
  `[441,K,192]` tensor;
- benchmark smoothmax and mean-only separately in the native runtime.

The assignment matrix alone occupies only 42,336, 56,448, or 70,560 FP32
scratch bytes for K24, K32, or K40. A careless broadcasted smoothmax
implementation is much larger and must not be used as the runtime design.

## 8. Symmetry, padding, and patch-offset hooks

### D4 symmetry

For each held-out public input and all eight D4 transforms:

- compare `A(Tx)` with `T(A(x))` in the same fixed region channels;
- analytically transform centroids and compare them directly;
- inverse-transform move/build logits and report max error, RMS error, KL
  divergence, and selected-action agreement;
- compare type and value outputs without spatial transformation.

Do not permit an optimal post-hoc permutation of region channels in this test.
Such a permutation would hide an ABI-relevant instability.

### Padding

- Inject arbitrary values into inactive cells and require bitwise-identical
  counts, region tokens, and outputs.
- Sweep all supported height/width combinations, including skinny and
  rectangular boards.
- Assert `sum_k c[k]` equals the active-cell count within FP32 tolerance.
- Exercise empty and nearly empty regions without NaNs or unbounded gradients.
- Include active mountains in topology; mask only inactive canvas in the
  mainline.

### Patch phase

Measure the fixed-patch control's modulo-3 sensitivity rather than assuming it:

- translate valid interior/cropped positions by row and column offsets
  `0,1,2`;
- transform coordinate planes, active masks, legality masks, and targets with
  the position;
- inverse-translate spatial outputs;
- group errors by row/column origin modulo 3;
- repeat the sweep under all D4 transforms.

The Cell-Region model has no fixed patch anchor, so the same suite should show
whether it actually reduces phase sensitivity. Canonical competition padding
remains bottom/right; alternate embeddings are diagnostics, not actor inputs.

### Region health

Log assignment entropy, count quantiles, effective region count, maximum mass
share, centroids, weighted radii, argmax-map connected components,
`smoothmax - mean`, and a local unpool reconstruction residual. A model that
uses only a few regions or assigns disconnected islands to every channel has
not validated the premise even if its loss decreases.

## 9. ABI and runtime risks

The current weight ABI cannot represent this model:

- `training/lg45/network.py` constructs and traverses
  `patch_projection`, assumes square patch RoPE positions, and broadcasts
  patches in the local decoder.
- `training/lg45/spec.py` freezes patch/fusion parameter and MAC ledgers.
- `competition/agents/lg45_cpp/lg45_runtime.hpp` hard-codes
  `kPatchTokens=49`, `kTokens=57`, `kExpectedParameters=45933583`,
  discrete patch RoPE, patch extraction, and repeated patch decode.
- Policy/value token offsets and native fixed-size attention scratch arrays
  depend on the patch token count.

Implementation requirements:

- create a separate Cell-Region spec and config; do not mutate
  `DEFAULT_SPEC`;
- use a new checkpoint format/lineage and `WEIGHT_ABI_VERSION=3`;
- bind K, tau, active-mask semantics, centroid coordinate scale, relation
  mode, local-block placement, and tensor traversal into the contract hash;
- define native order for assignment weight/bias, mean and smooth projection
  matrices, FP16 count vector, projection bias/norm, unpool matrix, and any
  relation additions;
- update exporter and native constructor atomically and verify every tensor,
  logical count, packed count, and scale count;
- retain the current LG-45 checkpoint unchanged as the control.

Shared-width tensors could be copied into a separate experimental lineage, but
patch projection/fusion cannot be reinterpreted as region weights. Token
statistics and positional semantics change even where tensor shapes match.

For a K32 partial-initialization diagnostic, exact name+shape+dtype matching
copies 185 tensors / 44,911,807 parameters and freshly initializes 27 tensors /
982,960 parameters, totaling 45,894,767. Region assignment, pooling, unpool,
the relative-position table, and decoder blocks 3-5 are fresh. The three new
decoder blocks retain random internal weights but set only their LayerScale
vectors to zero, making those residual branches exact identities at the
transplant boundary; random-from-scratch initialization retains LayerScale
`0.02`. The optimizer is reset and the artifact is labeled partial
initialization, not resume. The v2 parent SHA and copied/fresh counts are part
of its lineage record. Fair finalists still use matched random seeds.

Every spatial token still changes every turn, and bidirectional global
attention still propagates the change. Cell-Region does not make main-trunk
cross-turn K/V caching valid.

Native benchmark output should add separate assignment/pool and unpool phases,
then report cold latency and warm p50/p95/p99 at turns 0, 512, and 1199 on
AVX2 and AVX-512, plus RSS, scratch high-water mark, region health, and the
mean-only comparison.

## 10. Minimal experiment matrix

Keep board splits, examples, optimizer, precision, augmentations, auxiliary
heads, initialization policy, and promotion suite fixed.

1. Frozen Patch49 LG-45 control.
2. K32 three-stat + three local blocks: primary Cell-Region candidate.
3. K40 three-stat + three local blocks: higher-token matched-compute/capacity
   ablation.
4. K24 three-stat + three local blocks: lower-bound region count.
5. Short K32 mean-only ablation before any full expensive run; retain K40
   mean-only as the corresponding higher-token comparison.

The three main region variants are already parameter-matched. Use the
depth-specific update multipliers in Section 3.1 for a theoretical
equal-training-MAC comparison, then replace those ratios with measured H100
step costs once the implementation is profiled. Report an equal-data view as
a separate result; do not silently conflate more examples with a better
architecture.

The recommended first full candidate is K32 three-stat plus three local
blocks. It preserves the intended single approximately 45M-parameter actor,
stays below the current logical and packed model payloads, eliminates the
fixed 3x3 token anchor, and uses 85.73% of the control's dense inference
budget, retaining meaningful CPU/runtime headroom without padded or
heterogeneous widths. K40+3 is the planned higher-token comparison, not the
default deployment recommendation.

This adaptive-region prototype does not claim exact D4 equivariance. Its
fixed region channels, ordinary local convolutional encoder, and diagnostic
D4 hooks test empirical behavior only. It also keeps the optional
assignment-derived traversable-adjacency hook off in the audited mainline.
An exact D4-equivariant local encoder with a full topology-bias contract is a
separate later architecture and must not be conflated with this prototype's
results or ABI.

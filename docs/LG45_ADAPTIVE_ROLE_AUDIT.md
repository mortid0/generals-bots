# LG-45 Adaptive High-Resolution Role-Token Audit

Status: selected cheap step-3 diagnostic, Python-only ABI-v3 prototype,
2026-08-13. The frozen Patch49 LG-45 v2 actor, config, checkpoint, exporter,
and native runtime remain unchanged.

## Scope

The control sequence remains exactly 57 tokens:

- 49 fixed 3x3 patch tokens;
- two 2,400-value scoreboard-history tokens;
- one policy token and one value token;
- four positions formerly used as constant-only belief/scratch tokens.

Only the last four positions change behavior. Their existing learned rows are
retained as fixed role-identity anchors, but each receives input-dependent
content pooled directly from all 441 high-resolution local cells. Thus
adaptive content replaces constant-only behavior without changing token
indices, policy/value positions, attention dimensions, the 11-block trunk, or
the local decoder.

This is a diagnostic mismatch, not a parameter- or compute-matched finalist.
It retains the complete 45,933,583-parameter control subtree and adds a small
adapter.

## Selected operator

Let `X` have shape `[441,192]`, `m` be the public active-cell mask, and let
`R=4` fixed role channels. The adapter computes:

```text
L[i,r] = X[i,:] W_assignment[r,:] + b_assignment[r]
A[i,:] = softmax_r(L[i,:]) if m[i] else 0
c[r]   = sum_i A[i,r]
mu[r]  = sum_i A[i,r] X[i,:] / max(c[r], epsilon)
z[r]   = RMSNorm(mu[r] W_projection^T + b_projection)
role[r] = learned_token[2+r] + layer_scale * z[r]
```

The softmax is over roles, not cells. Every active cell contributes unit mass
across the four roles, so `sum_r c[r]` exactly reconstructs the active-cell
count. Inactive post-encoder local values are masked before both routing and
pooling. Empty canvases deterministically yield zero adaptive content.

The shared `192 -> 512` projection is aligned for the existing Q8 dense
kernel. The dynamic `A^T X` reduction stays FP32. A native implementation
would add only two small dense calls, one four-role weighted reduction, and
elementwise normalization; no token-count or attention-buffer changes are
needed. Native export is not implemented or claimed by this prototype.

## Exact ledger

Parameters added:

| Component | Shape terms | Parameters |
|---|---:|---:|
| Role assignment | `4*192 + 4` | 772 |
| Shared role projection | `512*192 + bias512 + norm512 + scale512` | 99,840 |
| Total adapter | | 100,612 |

Worst-case dense MAC added per reply:

| Component | Formula | MAC |
|---|---:|---:|
| Cell-to-role assignment | `441*192*4` | 338,688 |
| Role weighted pool | `441*192*4` | 338,688 |
| Shared role projection | `4*192*512` | 393,216 |
| Total adapter | | 1,070,592 |

The deployed experimental tree therefore has exactly 46,034,195 parameters
and 3,327,568,704 dense MAC/reply, versus 45,933,583 parameters and
3,326,498,112 MAC/reply for the control. The mismatch is +100,612 parameters
and +1,070,592 MAC, and every report must retain that qualification.

## Warm-start diagnostic

A v2 partial initialization copies all 192 v2 tensors and all 45,933,583 v2
parameters by exact semantic name, shape, and dtype. Six adapter tensors /
100,612 parameters are fresh. Only the fresh adapter LayerScale is set to
zero, making all four role tokens and the complete actor exactly equal to v2
at step zero. Random-from-scratch initialization uses LayerScale `0.02`.

The optimizer must reset. The lineage records the parent SHA, copied/fresh
counts, zero-gate policy, and labels the operation partial initialization,
never resume. Fair architecture finalists still require matched random seeds;
this cheap probe is not one of those matched finalists.

## Required diagnostics

Log per role:

- mass and mass fraction;
- spatial entropy and entropy normalized by active-cell count;
- row/column centroid;
- low-mass flag.

Also log mean per-cell role entropy and maximum off-diagonal assignment cosine.
The latter detects identical routing maps even when all four masses are equal.
Together these expose starvation, one-role domination, diffuse roles, and
same-location role collapse.

## Why no-new-parameter reuse was rejected

Several shape-compatible shortcuts are semantically unsafe:

- `context_projection_w` is trained as a transformer-to-local decoder
  `512 -> 192`; transposing it as a cell encoder ties incompatible directions
  and makes decoder gradients redefine tokenization.
- A history encoder's `out_w` has the desired shape only because the current
  history hidden width happens to equal the local width. Board and scoreboard
  features do not share a justified basis.
- Summing or slicing the 3x3 patch-projection kernel preserves patch-offset
  and phase semantics precisely where the ablation is meant to add
  high-resolution routing.
- Reusing the first 192 channels of the role identity anchors as assignment
  queries couples routing scale to global token identity and makes a v2
  transplant perturb tokens before the new branch can be gated safely.

The separate aligned adapter costs roughly 0.22% of the actor parameters and
avoids these confounds.

## Symmetry and masking boundary

This model is not exact D4-equivariant. It retains the control's ordinary
local convolutions, absolute-coordinate input planes, fixed patch grid, and
fixed learned role-channel identities. D4 tests are diagnostics only; a later
group-equivariant local encoder remains a separate ABI.

The adapter is exactly invariant to values placed in inactive cells of its
post-encoder local input. The full actor cannot honestly promise invariance to
arbitrary raw-plane noise outside the active mask while also leaving the
frozen patch path unchanged and remaining exactly v2-equivalent at zero gate:
the control's convolutions and patch projection consume that canvas. Tests
therefore bind the precise adapter boundary, plus full-actor empty-canvas
finiteness, rather than claiming an impossible stronger property.

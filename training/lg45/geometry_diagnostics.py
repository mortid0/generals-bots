"""Optional geometry diagnostics for a frozen LG-45 checkpoint.

These measurements do not change the actor, checkpoint, trainer, or runtime
ABI. Two interventions are deliberately kept distinct:

* D4 views are exact game symmetries. Each policy is legality-masked in its
  transformed view and inverse-mapped to canonical action coordinates before
  disagreement is measured.
* Patch phases are not game symmetries. They are internal interventions on
  the stride-3 patch lattice. Offset (r, c) cyclically reindexes the encoded
  21x21 latent grid by (-r, -c), applies the unchanged 3x3/stride-3 projection,
  then reindexes broadcast patch context by (r, c) before local decoding. The
  toroidal convention preserves 49 disjoint nine-cell regions at every phase.
"""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from training import policy as P
from training import symmetry as S
from training.lg45 import adaptive_role_network as AR
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import evaluation as E
from training.lg45 import experimental_pilot as XP
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45.adaptive_role_spec import (
    ADAPTIVE_ROLE_DEFAULT_SPEC,
    AdaptiveRoleSpec,
)
from training.lg45.spec import DEFAULT_SPEC, LG45Spec


GEOMETRY_REPORT_FORMAT = "generals-bots.lg45-geometry-diagnostics"
GEOMETRY_REPORT_VERSION = 1
GEOMETRY_SOURCE_FORMAT = "generals-bots.lg45-geometry-diagnostics-source"
GEOMETRY_SOURCE_VERSION = 1
D4_VIEWS = tuple(range(S.NUM_SYMS))
PATCH_PHASES = tuple(
    (row_offset, col_offset)
    for row_offset in range(DEFAULT_SPEC.patch_size)
    for col_offset in range(DEFAULT_SPEC.patch_size)
)
PATCH_PHASE_CONVENTION = (
    "toroidal-latent-reindex-before-patch-projection-and-"
    "inverse-reindex-after-context-broadcast"
)
GEOMETRY_SOURCE_FILES = (
    "training/lg45/geometry_diagnostics.py",
    "scripts/lg45_geometry_diagnostics.py",
)


class GeometryDiagnosticError(ValueError):
    """A geometry diagnostic input or report violated its contract."""


class PolicyViews(NamedTuple):
    joint: jnp.ndarray
    action_type: jnp.ndarray
    move_conditional: jnp.ndarray
    build_conditional: jnp.ndarray
    move_available: jnp.ndarray
    build_available: jnp.ndarray
    value: jnp.ndarray


class ViewDiagnostics(NamedTuple):
    joint_js: jnp.ndarray
    type_js: jnp.ndarray
    move_js: jnp.ndarray
    build_js: jnp.ndarray
    move_available: jnp.ndarray
    build_available: jnp.ndarray
    mean_tv_from_control: jnp.ndarray
    max_tv_from_control: jnp.ndarray
    max_pairwise_tv: jnp.ndarray
    greedy_consensus_fraction: jnp.ndarray
    greedy_disagreement: jnp.ndarray
    value_mean: jnp.ndarray
    value_variance: jnp.ndarray
    value_range: jnp.ndarray
    normalization_error: jnp.ndarray
    pairwise_tv: jnp.ndarray


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _safe_source(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise GeometryDiagnosticError("geometry source ledger path is unsafe")
    path = root.joinpath(*pure.parts)
    try:
        info = path.lstat()
    except OSError as error:
        raise GeometryDiagnosticError("geometry source dependency is missing") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise GeometryDiagnosticError(
            "geometry source dependency must be a regular non-symlink file"
        )
    return path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_source_identity(root: Path) -> dict[str, Any]:
    files = {
        relative: _file_sha256(_safe_source(root, relative))
        for relative in GEOMETRY_SOURCE_FILES
    }
    value = {
        "format": GEOMETRY_SOURCE_FORMAT,
        "version": GEOMETRY_SOURCE_VERSION,
        "algorithm": "sha256",
        "files": files,
        "baseline_evaluation_source": E.evaluation_source_identity(root),
    }
    value["source_sha256"] = hashlib.sha256(_canonical_json(value)).hexdigest()
    return value


def bind_geometry_report(value: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(_canonical_json(dict(value)))
    if (
        result.get("format") != GEOMETRY_REPORT_FORMAT
        or result.get("version") != GEOMETRY_REPORT_VERSION
        or "report_sha256" in result
    ):
        raise GeometryDiagnosticError("geometry report format/version mismatch")
    result["report_sha256"] = hashlib.sha256(_canonical_json(result)).hexdigest()
    return result


def validate_geometry_report(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise GeometryDiagnosticError("geometry report must be an object")
    declared = value.get("report_sha256")
    body = dict(value)
    body.pop("report_sha256", None)
    if (
        type(declared) is not str
        or len(declared) != 64
        or hashlib.sha256(_canonical_json(body)).hexdigest() != declared
    ):
        raise GeometryDiagnosticError("geometry report digest mismatch")
    return bind_geometry_report(body)


def systematic_midpoint_indices(population: int, samples: int) -> np.ndarray:
    """Return deterministic, unique, population-spanning sample indices."""

    if type(population) is not int or population <= 0:
        raise ValueError("population must be a positive Python integer")
    if type(samples) is not int or not 1 <= samples <= population:
        raise ValueError("samples must lie in [1, population]")
    indices = (
        (2 * np.arange(samples, dtype=np.int64) + 1) * np.int64(population)
    ) // np.int64(2 * samples)
    if np.any(indices[1:] <= indices[:-1]):
        raise AssertionError("systematic midpoint selector produced duplicates")
    return indices.astype(np.int32)


def _resolve_patch_phase(
    patch_phase: Sequence[int], spec: LG45Spec
) -> tuple[int, int]:
    if (
        not isinstance(patch_phase, (tuple, list))
        or len(patch_phase) != 2
        or any(type(item) is not int for item in patch_phase)
    ):
        raise TypeError("patch_phase must contain two static Python integers")
    row_offset, col_offset = (int(item) for item in patch_phase)
    if not (
        0 <= row_offset < spec.patch_size
        and 0 <= col_offset < spec.patch_size
    ):
        raise ValueError("patch phase offsets must lie in [0, patch_size)")
    return row_offset, col_offset


def _local_decode_patch_phase(
    params,
    tokens,
    local_skip,
    spec: LG45Spec,
    compute_dtype,
    patch_phase: tuple[int, int],
):
    patches = tokens[: spec.patch_tokens]
    context = N._linear(
        params["context_projection_w"], patches, compute_dtype
    ).astype(jnp.float32)
    side = spec.board_size // spec.patch_size
    context = context.reshape(side, side, spec.local_width)
    context = jnp.repeat(context, spec.patch_size, axis=0)
    context = jnp.repeat(context, spec.patch_size, axis=1)
    context = jnp.roll(context, shift=patch_phase, axis=(0, 1))
    skip = N._linear(
        params["skip_projection_w"], local_skip, compute_dtype
    ).astype(jnp.float32)
    state = jax.nn.silu(
        skip + context + params["fusion_bias"].astype(jnp.float32)
    )
    for block in params["local_decoder"]:
        state = N._local_block_forward(block, state, spec, compute_dtype)
    return N._rms_norm(state, params["final_local_norm"])


def actor_forward_patch_phase(
    params,
    inputs: H.LG45ActorInputs,
    spec: LG45Spec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
    patch_phase: tuple[int, int] = (0, 0),
) -> N.LG45Outputs:
    """Run the frozen actor under one explicitly non-symmetric patch phase."""

    spec = N._resolve_spec(spec)
    depth = N._resolve_active_depth(active_depth, spec)
    N._validate_parameter_tree(params, spec)
    N._validate_inputs(inputs, spec)
    dtype = N._resolve_compute_dtype(compute_dtype)
    phase = _resolve_patch_phase(patch_phase, spec)

    local_skip = N._local_encode(params, inputs.planes, spec, dtype)
    phase_local = jnp.roll(
        local_skip, shift=(-phase[0], -phase[1]), axis=(0, 1)
    )
    patches = N._patch_tokens(params, phase_local, spec, dtype)
    history_tokens = jnp.stack(
        tuple(
            N._history_token(encoder, inputs.history[index], dtype)
            for index, encoder in enumerate(params["history_encoders"])
        )
    )
    tokens = jnp.concatenate(
        (patches, history_tokens, params["learned_tokens"].astype(jnp.float32)),
        axis=0,
    )
    tokens = (
        tokens.astype(jnp.float32)
        + params["token_type_embeddings"][N._token_type_indices(spec)].astype(
            jnp.float32
        )
    )
    relative_bias = N._relative_attention_bias(params, spec)
    for block_index in range(depth):
        tokens = N._global_block_forward(
            params["global_blocks"][block_index],
            tokens,
            relative_bias,
            spec,
            dtype,
        )
    tokens = N._rms_norm(tokens, params["final_global_norm"])
    local = _local_decode_patch_phase(
        params, tokens, local_skip, spec, dtype, phase
    )
    move_logits, build_logits, type_logits, value_logits = N._policy_heads(
        params, local, tokens, spec, dtype
    )
    probabilities = jax.nn.softmax(value_logits, axis=-1).astype(jnp.float32)
    value = jnp.sum(
        probabilities * N.value_support(spec), dtype=jnp.float32
    )
    return N.LG45Outputs(
        move_logits=move_logits.astype(jnp.float32),
        build_logits=build_logits.astype(jnp.float32),
        type_logits=type_logits.astype(jnp.float32),
        value_logits=value_logits.astype(jnp.float32),
        value=value,
    )


def actor_forward_adaptive_role_patch_phase(
    params,
    inputs: H.LG45ActorInputs,
    spec: AdaptiveRoleSpec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
    patch_phase: tuple[int, int] = (0, 0),
) -> N.LG45Outputs:
    """Apply the patch-lattice intervention to the adaptive-role actor.

    Role assignments continue to see the canonical local grid. Only the
    unchanged Patch49 tokenization/context-broadcast branch is phase-shifted,
    so this does not silently reinterpret roles as spatial translations.
    """

    spec = AR._resolve_spec(spec)
    base = spec.base
    depth = N._resolve_active_depth(active_depth, base)
    AR._validate_parameter_tree(params, spec)
    N._validate_inputs(inputs, base)
    dtype = N._resolve_compute_dtype(compute_dtype)
    phase = _resolve_patch_phase(patch_phase, base)

    local_skip = N._local_encode(params, inputs.planes, base, dtype)
    phase_local = jnp.roll(
        local_skip, shift=(-phase[0], -phase[1]), axis=(0, 1)
    )
    patches = N._patch_tokens(params, phase_local, base, dtype)
    history_tokens = jnp.stack(
        tuple(
            N._history_token(encoder, inputs.history[index], dtype)
            for index, encoder in enumerate(params["history_encoders"])
        )
    )
    role_tokens, _ = AR.adaptive_role_tokens(
        params["role_adapter"],
        params["learned_tokens"][2:],
        local_skip,
        inputs.active,
        spec,
        compute_dtype=dtype,
    )
    special_tokens = jnp.concatenate(
        (params["learned_tokens"][:2].astype(jnp.float32), role_tokens),
        axis=0,
    )
    tokens = jnp.concatenate((patches, history_tokens, special_tokens), axis=0)
    tokens = tokens.astype(jnp.float32) + params["token_type_embeddings"][
        N._token_type_indices(base)
    ].astype(jnp.float32)
    relative_bias = N._relative_attention_bias(params, base)
    for block_index in range(depth):
        tokens = N._global_block_forward(
            params["global_blocks"][block_index],
            tokens,
            relative_bias,
            base,
            dtype,
        )
    tokens = N._rms_norm(tokens, params["final_global_norm"])
    local = _local_decode_patch_phase(
        params, tokens, local_skip, base, dtype, phase
    )
    move_logits, build_logits, type_logits, value_logits = N._policy_heads(
        params, local, tokens, base, dtype
    )
    probabilities = jax.nn.softmax(value_logits, axis=-1).astype(jnp.float32)
    value = jnp.sum(probabilities * N.value_support(base), dtype=jnp.float32)
    return N.LG45Outputs(
        move_logits=move_logits.astype(jnp.float32),
        build_logits=build_logits.astype(jnp.float32),
        type_logits=type_logits.astype(jnp.float32),
        value_logits=value_logits.astype(jnp.float32),
        value=value,
    )


def patch_phase_intervention_identity(
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
) -> dict[str, Any]:
    """Describe or reject the exact architecture-specific patch intervention."""

    architecture, _, _ = E.checkpoint_architecture_components(config)
    if architecture in ("patch49", "patch49-reset"):
        return {
            "architecture": architecture,
            "lattice": "patch49-fixed-stride3",
            "adaptive_role_tokens": "not-applicable",
        }
    if architecture == "adaptive-role":
        return {
            "architecture": architecture,
            "lattice": "inherited-patch49-fixed-stride3",
            "adaptive_role_tokens": "canonical-local-grid-unchanged",
        }
    if architecture == "cell-region-k32":
        raise GeometryDiagnosticError(
            "patch-phase diagnostics are undefined for Cell-Region: it has "
            "learned content-dependent regions, not a stride-3 patch lattice"
        )
    raise GeometryDiagnosticError("patch-phase architecture is unsupported")


def _one_policy_view(
    output: N.LG45Outputs,
    inputs: H.LG45ActorInputs,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    dist = P.make_dist(output, inputs.move_mask8, inputs.build_mask)
    type_probability = jnp.exp(dist.type_logp)
    move = jnp.where(
        dist.move_mask_flat, jnp.exp(dist.move_site_logp), jnp.float32(0.0)
    )
    build = jnp.where(
        dist.build_mask_flat, jnp.exp(dist.build_site_logp), jnp.float32(0.0)
    )
    move_sum = jnp.sum(move, dtype=jnp.float32)
    build_sum = jnp.sum(build, dtype=jnp.float32)
    move_available = move_sum > 0
    build_available = build_sum > 0
    tiny = jnp.finfo(jnp.float32).tiny
    move = jnp.where(move_available, move / jnp.maximum(move_sum, tiny), move)
    build = jnp.where(build_available, build / jnp.maximum(build_sum, tiny), build)
    return type_probability, move, build, move_available, build_available


def canonical_policy_views(
    outputs: N.LG45Outputs,
    inputs: H.LG45ActorInputs,
    *,
    inverse_symmetries: Sequence[int] | None,
) -> PolicyViews:
    """Return legality-aware view policies in canonical action coordinates."""

    views = int(outputs.value.shape[0])
    if views <= 1:
        raise ValueError("geometry diagnostics require at least two views")
    if any(value.shape[0] != views for value in jax.tree.leaves(inputs)):
        raise ValueError("view inputs have inconsistent leading dimensions")
    if inverse_symmetries is not None:
        if tuple(inverse_symmetries) != D4_VIEWS or views != len(D4_VIEWS):
            raise ValueError("D4 diagnostics require the exact ordered eight views")
        board = int(inputs.build_mask.shape[-1])
        if inputs.build_mask.shape[-2:] != (board, board):
            raise ValueError("D4 diagnostic actor canvas must be square")

    types = []
    moves = []
    builds = []
    move_available = []
    build_available = []
    joints = []
    for index in range(views):
        output = jax.tree.map(lambda value: value[index], outputs)
        actor_inputs = jax.tree.map(lambda value: value[index], inputs)
        type_probability, move, build, has_move, has_build = _one_policy_view(
            output, actor_inputs
        )
        if inverse_symmetries is not None:
            move, build = S.inverse_transform_conditional_log_probs(
                move,
                build,
                int(inverse_symmetries[index]),
                board,
                board,
            )
        joint = jnp.concatenate(
            (
                type_probability[P.TYPE_MOVE] * move,
                type_probability[P.TYPE_BUILD] * build,
                type_probability[P.TYPE_PASS][None],
            )
        )
        types.append(type_probability)
        moves.append(move)
        builds.append(build)
        move_available.append(has_move)
        build_available.append(has_build)
        joints.append(joint)
    return PolicyViews(
        joint=jnp.stack(joints),
        action_type=jnp.stack(types),
        move_conditional=jnp.stack(moves),
        build_conditional=jnp.stack(builds),
        move_available=jnp.stack(move_available),
        build_available=jnp.stack(build_available),
        value=outputs.value.astype(jnp.float32),
    )


def _multiway_js(probabilities: jnp.ndarray) -> jnp.ndarray:
    mean = jnp.mean(probabilities, axis=0, dtype=jnp.float32)
    tiny = jnp.finfo(jnp.float32).tiny
    term = jnp.where(
        probabilities > 0,
        probabilities
        * (
            jnp.log(jnp.maximum(probabilities, tiny))
            - jnp.log(jnp.maximum(mean, tiny))
        ),
        jnp.float32(0.0),
    )
    return jnp.mean(jnp.sum(term, axis=-1), dtype=jnp.float32)


def view_diagnostics(views: PolicyViews) -> ViewDiagnostics:
    """Measure exact distribution disagreement across aligned policy views."""

    count = int(views.joint.shape[0])
    if count <= 1:
        raise ValueError("at least two policy views are required")
    if views.joint.ndim != 2:
        raise ValueError("joint view policies must have shape (V, A)")
    if (
        views.action_type.shape != (count, len(P.TYPE_NAMES))
        or views.move_conditional.shape[0] != count
        or views.build_conditional.shape[0] != count
        or views.value.shape != (count,)
    ):
        raise ValueError("policy view shapes are inconsistent")

    pairwise_tv = jnp.float32(0.5) * jnp.sum(
        jnp.abs(views.joint[:, None, :] - views.joint[None, :, :]),
        axis=-1,
        dtype=jnp.float32,
    )
    control_tv = pairwise_tv[0]
    greedy = jnp.argmax(views.joint, axis=-1)
    agreement_counts = jnp.sum(
        greedy[:, None] == greedy[None, :], axis=1, dtype=jnp.int32
    )
    consensus = jnp.max(agreement_counts).astype(jnp.float32) / jnp.float32(count)
    move_available = jnp.all(views.move_available)
    build_available = jnp.all(views.build_available)
    normalization_error = jnp.max(
        jnp.abs(jnp.sum(views.joint, axis=-1) - jnp.float32(1.0))
    )
    return ViewDiagnostics(
        joint_js=_multiway_js(views.joint),
        type_js=_multiway_js(views.action_type),
        move_js=jnp.where(
            move_available,
            _multiway_js(views.move_conditional),
            jnp.float32(0.0),
        ),
        build_js=jnp.where(
            build_available,
            _multiway_js(views.build_conditional),
            jnp.float32(0.0),
        ),
        move_available=move_available,
        build_available=build_available,
        mean_tv_from_control=jnp.mean(control_tv, dtype=jnp.float32),
        max_tv_from_control=jnp.max(control_tv),
        max_pairwise_tv=jnp.max(pairwise_tv),
        greedy_consensus_fraction=consensus,
        greedy_disagreement=consensus < jnp.float32(1.0),
        value_mean=jnp.mean(views.value, dtype=jnp.float32),
        value_variance=jnp.var(views.value, dtype=jnp.float32),
        value_range=jnp.max(views.value) - jnp.min(views.value),
        normalization_error=normalization_error,
        pairwise_tv=pairwise_tv,
    )


def d4_actor_diagnostics(
    params,
    inputs: H.LG45ActorInputs,
    *,
    active_depth: int,
    compute_dtype=jnp.bfloat16,
    spec: LG45Spec = DEFAULT_SPEC,
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig | None = None,
) -> ViewDiagnostics:
    """Run and align the exact eight D4 views for one public actor input."""

    transformed = jax.vmap(
        lambda symmetry: H.transform_actor_inputs_dynamic(inputs, symmetry)
    )(jnp.arange(S.NUM_SYMS, dtype=jnp.int32))
    if config is None:
        outputs = jax.vmap(
            lambda item: N.actor_forward(
                params,
                item,
                spec,
                active_depth=active_depth,
                compute_dtype=compute_dtype,
            )
        )(transformed)
    else:
        outputs = jax.vmap(
            lambda item: E.checkpoint_actor_forward(
                params,
                item,
                config,
                active_depth=active_depth,
                compute_dtype=compute_dtype,
            )
        )(transformed)
    views = canonical_policy_views(
        outputs, transformed, inverse_symmetries=D4_VIEWS
    )
    return view_diagnostics(views)


def patch_phase_actor_diagnostics(
    params,
    inputs: H.LG45ActorInputs,
    *,
    active_depth: int,
    compute_dtype=jnp.bfloat16,
    spec: LG45Spec = DEFAULT_SPEC,
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig | None = None,
) -> ViewDiagnostics:
    """Run all nine non-symmetric stride-3 patch-lattice interventions."""

    if config is None:
        def forward(phase):
            return actor_forward_patch_phase(
                params,
                inputs,
                spec,
                active_depth=active_depth,
                compute_dtype=compute_dtype,
                patch_phase=phase,
            )
    else:
        identity = patch_phase_intervention_identity(config)
        if identity["architecture"] == "adaptive-role":
            def forward(phase):
                return actor_forward_adaptive_role_patch_phase(
                    params,
                    inputs,
                    ADAPTIVE_ROLE_DEFAULT_SPEC,
                    active_depth=active_depth,
                    compute_dtype=compute_dtype,
                    patch_phase=phase,
                )
        else:
            def forward(phase):
                return actor_forward_patch_phase(
                    params,
                    inputs,
                    DEFAULT_SPEC,
                    active_depth=active_depth,
                    compute_dtype=compute_dtype,
                    patch_phase=phase,
                )
    outputs = jax.tree.map(
        lambda *values: jnp.stack(values),
        *(forward(phase) for phase in PATCH_PHASES),
    )
    repeated_inputs = jax.tree.map(
        lambda value: jnp.broadcast_to(
            value, (len(PATCH_PHASES),) + value.shape
        ),
        inputs,
    )
    views = canonical_policy_views(
        outputs, repeated_inputs, inverse_symmetries=None
    )
    return view_diagnostics(views)


def _distribution_summary(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise GeometryDiagnosticError("diagnostic metric values must be finite")
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def summarize_view_diagnostics(
    rows: ViewDiagnostics,
    *,
    view_labels: Sequence[str],
) -> dict[str, Any]:
    """Summarize batched per-sample geometry measurements for a JSON report."""

    host = jax.device_get(rows)
    pairwise = np.asarray(host.pairwise_tv, np.float64)
    views = len(view_labels)
    if pairwise.ndim != 3 or pairwise.shape[1:] != (views, views):
        raise ValueError("pairwise TV rows do not match the declared views")
    samples = int(pairwise.shape[0])
    if samples <= 0:
        raise ValueError("geometry summary requires at least one sample")
    move_available = np.asarray(host.move_available, bool)
    build_available = np.asarray(host.build_available, bool)
    greedy = np.asarray(host.greedy_disagreement, bool)
    normalization = np.asarray(host.normalization_error, np.float64)
    if float(normalization.max()) > 2.0e-5:
        raise GeometryDiagnosticError(
            "legality-aware joint policy failed normalization"
        )

    move_values = np.asarray(host.move_js)[move_available]
    build_values = np.asarray(host.build_js)[build_available]
    move_summary = (
        _distribution_summary(move_values)
        if move_values.size
        else {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    )
    build_summary = (
        _distribution_summary(build_values)
        if build_values.size
        else {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    )
    return {
        "samples": samples,
        "view_labels": list(view_labels),
        "definitions": {
            "joint_js": "equal-weight multiway Jensen-Shannon divergence, nats",
            "pairwise_tv": "half L1 distance over the canonical joint action policy",
            "greedy_consensus_fraction": (
                "largest fraction of views choosing one canonical joint action"
            ),
            "value_variance": "population variance across view value expectations",
        },
        "joint_js": _distribution_summary(host.joint_js),
        "type_js": _distribution_summary(host.type_js),
        "move_conditional_js": {
            "available_samples": int(move_available.sum()),
            **move_summary,
        },
        "build_conditional_js": {
            "available_samples": int(build_available.sum()),
            **build_summary,
        },
        "mean_tv_from_control": _distribution_summary(
            host.mean_tv_from_control
        ),
        "max_tv_from_control": _distribution_summary(host.max_tv_from_control),
        "max_pairwise_tv": _distribution_summary(host.max_pairwise_tv),
        "greedy_consensus_fraction": _distribution_summary(
            host.greedy_consensus_fraction
        ),
        "greedy_disagreement_samples": int(greedy.sum()),
        "greedy_disagreement_rate": float(greedy.mean()),
        "value_mean": _distribution_summary(host.value_mean),
        "value_variance": _distribution_summary(host.value_variance),
        "value_range": _distribution_summary(host.value_range),
        "normalization_error_max": float(normalization.max()),
        "mean_pairwise_tv_matrix": np.mean(pairwise, axis=0).tolist(),
    }


__all__ = [
    "D4_VIEWS",
    "GEOMETRY_REPORT_FORMAT",
    "GEOMETRY_REPORT_VERSION",
    "GEOMETRY_SOURCE_FILES",
    "GeometryDiagnosticError",
    "PATCH_PHASES",
    "PATCH_PHASE_CONVENTION",
    "PolicyViews",
    "ViewDiagnostics",
    "actor_forward_adaptive_role_patch_phase",
    "actor_forward_patch_phase",
    "bind_geometry_report",
    "canonical_policy_views",
    "d4_actor_diagnostics",
    "geometry_source_identity",
    "patch_phase_actor_diagnostics",
    "patch_phase_intervention_identity",
    "summarize_view_diagnostics",
    "systematic_midpoint_indices",
    "validate_geometry_report",
    "view_diagnostics",
]

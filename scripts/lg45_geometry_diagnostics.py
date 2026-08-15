#!/usr/bin/env python3
"""Measure optional D4 and patch-lattice sensitivity for a sealed baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_evaluate_bc as BASE


D4_LABELS = (
    "identity",
    "rotate_ccw_90",
    "rotate_ccw_180",
    "rotate_ccw_270",
    "flip_lr",
    "rotate_ccw_90_then_flip_lr",
    "rotate_ccw_180_then_flip_lr",
    "rotate_ccw_270_then_flip_lr",
)
ENGINE_ACTION_NAMES = {
    0: "move",
    1: "pass",
    2: "build",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument(
        "--baseline-report-sha256",
        required=True,
        help="whole-file SHA-256 of the sealed canonical baseline report",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument(
        "--platform", choices=("cpu", "gpu"), required=True
    )
    parser.add_argument(
        "--mode", choices=("d4", "patch", "both"), default="both"
    )
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument(
        "--materialization-batch-size",
        type=int,
        choices=BASE.SAFE_BATCH_SIZES,
        default=16,
    )
    parser.add_argument("--out-report", type=Path, required=True)
    return parser


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_report(path: Path, expected_sha256: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("baseline report must be a regular non-symlink file")
    if _file_sha256(path) != expected_sha256:
        raise ValueError("baseline report whole-file digest mismatch")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("baseline report is unreadable") from error
    return value


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if os.path.lexists(os.fspath(args.out_report)):
        parser.error("--out-report must name a fresh path")
    if args.out_report.parent.is_symlink() or not args.out_report.parent.is_dir():
        parser.error("--out-report parent must be an existing non-symlink directory")


def _emit(value: dict[str, Any]) -> None:
    print(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ),
        flush=True,
    )


def _write_atomic(path: Path, report: dict[str, Any]) -> None:
    if os.path.lexists(os.fspath(path)):
        raise FileExistsError("geometry report destination must remain fresh")
    payload = (
        json.dumps(
            report,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if os.path.lexists(os.fspath(path)):
            raise FileExistsError("geometry report destination must remain fresh")
        os.link(temporary, path)
        os.unlink(temporary)
        parent_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _selection_identity(indices, population: int) -> dict[str, Any]:
    import numpy as np

    value = np.ascontiguousarray(indices, np.int32)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode())
    digest.update(value.tobytes(order="C"))
    return {
        "policy": "systematic-midpoint-over-authenticated-manifest-order-v1",
        "population": population,
        "samples": int(value.size),
        "first_index": int(value[0]),
        "last_index": int(value[-1]),
        "indices_sha256": digest.hexdigest(),
    }


def _selection_strata(
    *,
    phases,
    action_kinds,
    build_eligible,
    seats,
    record_indices,
    board_indices,
    phase_names: Sequence[str],
) -> dict[str, Any]:
    import numpy as np

    arrays = [
        np.asarray(value).reshape(-1)
        for value in (
            phases,
            action_kinds,
            build_eligible,
            seats,
            record_indices,
            board_indices,
        )
    ]
    size = int(arrays[0].size)
    if size <= 0 or any(value.size != size for value in arrays):
        raise ValueError("selected geometry provenance arrays are inconsistent")
    phases, kinds, eligible, seats, records, boards = arrays
    if (
        np.any((phases < 0) | (phases >= len(phase_names)))
        or np.any((seats < 0) | (seats > 1))
    ):
        raise ValueError("selected geometry provenance index is invalid")
    if any(int(kind) not in ENGINE_ACTION_NAMES for kind in np.unique(kinds)):
        raise ValueError("selected geometry action kind is invalid")
    build = kinds == 2
    eligible = eligible.astype(bool)
    return {
        "samples": size,
        "phase": {
            name: int(np.count_nonzero(phases == index))
            for index, name in enumerate(phase_names)
        },
        "action_type": {
            name: int(np.count_nonzero(kinds == kind))
            for kind, name in ENGINE_ACTION_NAMES.items()
        },
        "build_decision": {
            "eligible_all": int(eligible.sum()),
            "eligible_build_taken": int(np.count_nonzero(eligible & build)),
            "eligible_nonbuild": int(np.count_nonzero(eligible & ~build)),
            "ineligible": int(np.count_nonzero(~eligible)),
        },
        "seat": {
            "seat_0": int(np.count_nonzero(seats == 0)),
            "seat_1": int(np.count_nonzero(seats == 1)),
        },
        "unique_records": int(np.unique(records).size),
        "unique_canonical_boards": int(np.unique(boards).size),
    }


def _diagnostic_strata(
    rows,
    *,
    phases,
    action_kinds,
    build_eligible,
    phase_names: Sequence[str],
    view_labels: Sequence[str],
    summarize,
) -> dict[str, Any]:
    """Summarize the same selected diagnostics over declared label strata."""

    import jax
    import numpy as np

    host = jax.device_get(rows)
    phases = np.asarray(phases, np.int32).reshape(-1)
    kinds = np.asarray(action_kinds, np.int32).reshape(-1)
    eligible = np.asarray(build_eligible, bool).reshape(-1)
    size = int(phases.size)
    if size <= 0 or kinds.size != size or eligible.size != size:
        raise ValueError("diagnostic stratum arrays are inconsistent")
    if int(np.asarray(host.joint_js).shape[0]) != size:
        raise ValueError("diagnostic rows do not match the selected strata")

    def subset(mask) -> dict[str, Any]:
        mask = np.asarray(mask, bool)
        count = int(np.count_nonzero(mask))
        if count == 0:
            return {"samples": 0, "metrics": None}
        selected_rows = jax.tree.map(lambda value: value[mask], host)
        result = summarize(selected_rows, view_labels=view_labels)
        if result.get("samples") != count:
            raise ValueError("diagnostic stratum summary count mismatch")
        return result

    build = kinds == 2
    return {
        "definitions": {
            "phase": "authenticated label tick phase",
            "action_type": "expert engine-wire action kind",
            "build_decision": (
                "whether a legal build existed, crossed with expert build choice"
            ),
        },
        "phase": {
            name: subset(phases == index)
            for index, name in enumerate(phase_names)
        },
        "action_type": {
            name: subset(kinds == kind)
            for kind, name in ENGINE_ACTION_NAMES.items()
        },
        "build_decision": {
            "eligible_build_taken": subset(eligible & build),
            "eligible_nonbuild": subset(eligible & ~build),
            "ineligible": subset(~eligible),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    jax, jnp, jaxlib, np, K, E, _, _ = BASE._runtime_modules()
    from training.lg45 import geometry_diagnostics as G

    baseline_raw = _strict_report(
        args.baseline_report, args.baseline_report_sha256
    )
    baseline = E.validate_report(baseline_raw)
    baseline_contract = baseline["evaluation_contract"]
    checkpoint_identity = baseline_contract["checkpoint"]
    heldout_identity = baseline_contract["heldout_data"]
    evaluation_config = baseline_contract["evaluation_config"]
    if baseline["provenance"].get("paired_game_eval") is not False:
        raise G.GeometryDiagnosticError("baseline provenance is not canonical")

    runtime = BASE._runtime_identity(jax, jaxlib, np, args.platform)
    source = G.geometry_source_identity(ROOT)
    dataset = E.EvaluationDataset(
        args.split_manifest,
        expected_sha256=heldout_identity["split_manifest_sha256"],
        split=heldout_identity["split"],
    )
    if dataset.attestation != baseline["heldout_data"]:
        raise G.GeometryDiagnosticError(
            "geometry dataset differs from the sealed baseline"
        )
    if args.samples > len(dataset):
        parser.error("--samples exceeds the authenticated population")
    state, checkpoint_contract, checkpoint_metadata = K.load(
        args.checkpoint,
        expected_sha256=checkpoint_identity["checkpoint_sha256"],
        expected_contract_sha256=checkpoint_identity["run_contract_sha256"],
    )
    bc_config = E.validate_checkpoint_contract(
        checkpoint_contract,
        expected_config_sha256=checkpoint_identity["config_sha256"],
        expected_source_sha256=checkpoint_identity["training_source_sha256"],
        expected_active_depth=evaluation_config["active_depth"],
        root=ROOT,
    )
    state_summary = E.validate_checkpoint_state(
        state,
        config=bc_config,
        metadata=checkpoint_metadata,
        contract=checkpoint_contract,
    )
    checkpoint_provenance = E.checkpoint_training_provenance(
        checkpoint_contract, bc_config
    )
    architecture, _, _ = E.checkpoint_architecture_components(bc_config)
    if state_summary != baseline["checkpoint_state"]:
        raise G.GeometryDiagnosticError(
            "geometry checkpoint state differs from the sealed baseline"
        )
    if (
        checkpoint_metadata != baseline["checkpoint_metadata"]
        or checkpoint_provenance
        != baseline["checkpoint_training_provenance"]
        or baseline_contract["model"]
        != E.evaluation_model_identity(checkpoint_contract, bc_config)
        or baseline_contract["abi"] != E.abi_identity(bc_config)
    ):
        raise G.GeometryDiagnosticError(
            "geometry checkpoint provenance differs from the sealed baseline"
        )

    selected = G.systematic_midpoint_indices(len(dataset), args.samples)
    selected_set = set(int(index) for index in selected)
    selection = _selection_identity(selected, len(dataset))
    active_depth = int(evaluation_config["active_depth"])
    compute_dtype = jnp.bfloat16

    compiled_d4 = None
    compiled_patch = None
    patch_intervention = None
    if args.mode in ("d4", "both"):
        compiled_d4 = jax.jit(
            lambda params, inputs: G.d4_actor_diagnostics(
                params,
                inputs,
                active_depth=active_depth,
                compute_dtype=compute_dtype,
                config=bc_config,
            )
        )
    if args.mode in ("patch", "both"):
        patch_intervention = G.patch_phase_intervention_identity(bc_config)
        compiled_patch = jax.jit(
            lambda params, inputs: G.patch_phase_actor_diagnostics(
                params,
                inputs,
                active_depth=active_depth,
                compute_dtype=compute_dtype,
                config=bc_config,
            )
        )

    d4_rows = []
    patch_rows = []
    selected_phases = []
    selected_action_kinds = []
    selected_build_eligible = []
    selected_seats = []
    selected_record_indices = []
    selected_board_indices = []
    cursor = 0
    processed = 0
    started = time.monotonic()
    _emit(
        {
            "event": "start",
            "mode": args.mode,
            "checkpoint_architecture": architecture,
            "selected_samples": args.samples,
            "authenticated_population": len(dataset),
        }
    )
    for evaluation_batch in dataset.iter_batches(
        args.materialization_batch_size
    ):
        size = int(evaluation_batch.batch.actions.shape[0])
        local = [
            index - cursor
            for index in sorted(
                selected_set.intersection(range(cursor, cursor + size))
            )
        ]
        for local_index in local:
            actor_inputs = jax.tree.map(
                lambda value: value[local_index],
                evaluation_batch.batch.inputs,
            )
            selected_phases.append(
                int(np.asarray(evaluation_batch.batch.phases[local_index]))
            )
            selected_action_kinds.append(
                int(np.asarray(evaluation_batch.batch.actions[local_index, 0]))
            )
            selected_build_eligible.append(
                bool(np.asarray(actor_inputs.build_mask).any())
            )
            selected_seats.append(
                int(np.asarray(evaluation_batch.seats[local_index]))
            )
            selected_record_indices.append(
                int(
                    np.asarray(
                        evaluation_batch.batch.record_indices[local_index]
                    )
                )
            )
            selected_board_indices.append(
                int(np.asarray(evaluation_batch.board_indices[local_index]))
            )
            if compiled_d4 is not None:
                d4_rows.append(compiled_d4(state.params, actor_inputs))
            if compiled_patch is not None:
                patch_rows.append(compiled_patch(state.params, actor_inputs))
            if compiled_d4 is not None:
                jax.block_until_ready(d4_rows[-1])
            if compiled_patch is not None:
                jax.block_until_ready(patch_rows[-1])
            processed += 1
            if processed == 1 or processed % 8 == 0 or processed == args.samples:
                elapsed = time.monotonic() - started
                _emit(
                    {
                        "event": "progress",
                        "processed": processed,
                        "selected_samples": args.samples,
                        "elapsed_seconds": elapsed,
                        "samples_per_second": processed / elapsed,
                    }
                )
        cursor += size
    if cursor != len(dataset) or processed != args.samples:
        raise G.GeometryDiagnosticError(
            "systematic geometry selection was not emitted exactly"
        )
    selection["strata"] = _selection_strata(
        phases=selected_phases,
        action_kinds=selected_action_kinds,
        build_eligible=selected_build_eligible,
        seats=selected_seats,
        record_indices=selected_record_indices,
        board_indices=selected_board_indices,
        phase_names=E.PHASE_NAMES,
    )

    metrics = {}
    if d4_rows:
        stacked = jax.tree.map(lambda *values: jnp.stack(values), *d4_rows)
        metrics["d4"] = G.summarize_view_diagnostics(
            stacked, view_labels=D4_LABELS
        )
        metrics["d4"]["strata"] = _diagnostic_strata(
            stacked,
            phases=selected_phases,
            action_kinds=selected_action_kinds,
            build_eligible=selected_build_eligible,
            phase_names=E.PHASE_NAMES,
            view_labels=D4_LABELS,
            summarize=G.summarize_view_diagnostics,
        )
        metrics["d4"]["intervention"] = {
            "architecture": architecture,
            "is_game_symmetry": True,
            "views": "exact-complete-D4",
            "alignment": "inverse-transform-to-canonical-action-coordinates",
            "legality_mask": "per-transformed-public-view",
            "control": "identity",
            "parameter_changes": 0,
            "trainer_or_model_abi_changes": False,
        }
    if patch_rows:
        stacked = jax.tree.map(lambda *values: jnp.stack(values), *patch_rows)
        patch_labels = [
            f"row_{row}_col_{col}" for row, col in G.PATCH_PHASES
        ]
        metrics["patch_phase"] = G.summarize_view_diagnostics(
            stacked,
            view_labels=patch_labels,
        )
        metrics["patch_phase"]["strata"] = _diagnostic_strata(
            stacked,
            phases=selected_phases,
            action_kinds=selected_action_kinds,
            build_eligible=selected_build_eligible,
            phase_names=E.PHASE_NAMES,
            view_labels=patch_labels,
            summarize=G.summarize_view_diagnostics,
        )
        metrics["patch_phase"]["intervention"] = {
            **patch_intervention,
            "is_game_symmetry": False,
            "is_input_translation": False,
            "convention": G.PATCH_PHASE_CONVENTION,
            "control": "row_0_col_0",
            "control_is_stock_actor": True,
            "parameter_changes": 0,
            "trainer_or_model_abi_changes": False,
        }

    # Fail closed at commit time against every sealed baseline dependency.
    dataset.revalidate()
    if K.file_sha256(args.checkpoint) != checkpoint_identity["checkpoint_sha256"]:
        raise G.GeometryDiagnosticError("checkpoint changed during diagnostics")
    if _file_sha256(args.baseline_report) != args.baseline_report_sha256:
        raise G.GeometryDiagnosticError("baseline report changed during diagnostics")
    if E.validate_report(
        json.loads(args.baseline_report.read_bytes())
    ) != baseline:
        raise G.GeometryDiagnosticError("baseline report identity changed")
    if G.geometry_source_identity(ROOT) != source:
        raise G.GeometryDiagnosticError("geometry diagnostic source changed")
    revalidated_config = E.validate_checkpoint_contract(
        checkpoint_contract,
        expected_config_sha256=checkpoint_identity["config_sha256"],
        expected_source_sha256=checkpoint_identity["training_source_sha256"],
        expected_active_depth=evaluation_config["active_depth"],
        root=ROOT,
    )
    if (
        revalidated_config != bc_config
        or E.checkpoint_training_provenance(
            checkpoint_contract, revalidated_config
        )
        != checkpoint_provenance
        or E.abi_identity(revalidated_config) != baseline_contract["abi"]
        or E.evaluation_model_identity(checkpoint_contract, revalidated_config)
        != baseline_contract["model"]
    ):
        raise G.GeometryDiagnosticError(
            "checkpoint contract changed during diagnostics"
        )

    report = G.bind_geometry_report(
        {
            "format": G.GEOMETRY_REPORT_FORMAT,
            "version": G.GEOMETRY_REPORT_VERSION,
            "diagnostic_only": True,
            "promotion_evidence": False,
            "canonical_baseline_unchanged": True,
            "model_or_trainer_abi_changed": False,
            "baseline": {
                "whole_file_sha256": args.baseline_report_sha256,
                "report_sha256": baseline["report_sha256"],
                "evaluation_contract_sha256": baseline_contract[
                    "contract_sha256"
                ],
                "checkpoint_sha256": checkpoint_identity["checkpoint_sha256"],
            },
            "checkpoint_architecture": architecture,
            "checkpoint_state": state_summary,
            "checkpoint_metadata": checkpoint_metadata,
            "checkpoint_training_provenance": checkpoint_provenance,
            "heldout_data": dataset.attestation,
            "selection": selection,
            "mode": args.mode,
            "source": source,
            "runtime": runtime,
            "elapsed_seconds": time.monotonic() - started,
            "metrics": metrics,
        }
    )
    _write_atomic(args.out_report, report)
    _emit(
        {
            "event": "complete",
            "report_sha256": report["report_sha256"],
            "samples": args.samples,
            "mode": args.mode,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

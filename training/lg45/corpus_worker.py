"""Spawn-safe CPU worker entry point for LG-45 corpus shard processing.

This module intentionally imports neither JAX nor the rollout/pipeline module.
Spawned children set CPU/thread environment variables before importing the
heavy implementation, preventing them from attaching to the producer's CUDA
runtime or creating implicit BLAS thread pools.
"""

from __future__ import annotations

import os


def process_raw_shard_spawned(
    raw_path: str,
    staging_directory: str,
    contract_sha256: str,
    sequence: int,
    raw_sha256: str,
):
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    from training.lg45.corpus_pipeline import process_raw_shard

    return process_raw_shard(
        raw_path,
        staging_directory,
        contract_sha256,
        sequence,
        raw_sha256,
    )

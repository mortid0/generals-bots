.PHONY: check-uv env-cpu env-train environment-report spec test test-core test-lg45
.PHONY: test-reference reference-build

UV ?= uv
UV_VERSION ?= 0.9.18
PYTHON_VERSION ?= 3.12.10
CPU_ENV ?= .venv-cpu
TRAIN_ENV ?= .venv-train
CPU_PYTHON := $(CPU_ENV)/bin/python
TRAIN_PYTHON := $(TRAIN_ENV)/bin/python

check-uv:
	@test "$$($(UV) --version)" = "uv $(UV_VERSION)" || { \
		echo "expected uv $(UV_VERSION); got $$($(UV) --version)" >&2; \
		exit 1; \
	}

env-cpu: check-uv
	$(UV) venv --python $(PYTHON_VERSION) $(CPU_ENV)
	$(UV) pip sync --python $(CPU_PYTHON) requirements/test-cpu.lock

env-train: check-uv
	$(UV) venv --python $(PYTHON_VERSION) $(TRAIN_ENV)
	$(UV) pip sync --python $(TRAIN_PYTHON) requirements/training-gpu.lock

environment-report:
	$(TRAIN_PYTHON) scripts/environment_report.py

spec:
	$(CPU_PYTHON) -m scripts.lg45_spec

test:
	$(CPU_PYTHON) -m pytest -q tests

test-core:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_game_jax.py \
		tests/test_grid_generation_performance.py \
		tests/test_spawn_distance.py \
		tests/test_move_order.py \
		tests/test_mutual_capture.py \
		tests/test_build_castles.py \
		tests/test_deathtouch.py \
		tests/test_stage0_contract.py \
		tests/test_matchup.py

test-lg45:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_lg45_spec.py \
		tests/test_lg45_history.py \
		tests/test_lg45_network.py \
		tests/test_lg45_bc_bootstrap.py \
		tests/test_lg45_train_bc.py \
		tests/test_lg45_materialized.py \
		tests/test_lg45_bc_scaling_audit.py \
		tests/test_lg45_latency_stress.py \
		tests/test_memory_automaton.py \
		tests/test_features.py \
		tests/test_policy.py \
		tests/test_symmetry.py

test-reference:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_run4_config.py \
		tests/test_run4_history.py \
		tests/test_run4_network.py \
		tests/test_run4_learner.py \
		tests/test_run4_pool.py \
		tests/test_run4_rollout.py \
		tests/test_run4_training.py \
		tests/test_run4_checkpoint.py \
		tests/test_run4_replay.py \
		tests/test_run4_export.py \
		tests/test_run4_deployed_action.py \
		tests/test_run4_evaluation.py

reference-build:
	cd references/run4_cpp_runtime && ./build.sh

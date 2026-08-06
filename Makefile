.PHONY: test test-focused bench match check-uv lock env-cpu env-train env-report reference-build baseline
.PHONY: test-stage1 test-stage2 test-stage3 test-stage4 test-stage5
.PHONY: test-stage6 test-stage7 test-stage8 test-stage9 test-stage10 test-stage11
.PHONY: test-stage12
.PHONY: stage1-golden stage1-golden-update stage3-golden
.PHONY: stage3-golden-update stage6-smoke stage7-smoke stage8-smoke
.PHONY: stage9-smoke stage10-smoke
.PHONY: bench-stage3 bench-stage4 bench-stage5 bench-stage6 bench-stage7 bench-stage8
.PHONY: bench-stage11

UV ?= uv
UV_VERSION ?= 0.9.18
PYTHON_VERSION ?= 3.12.10
CPU_ENV ?= .venv-cpu
TRAIN_ENV ?= .venv-train
CPU_PYTHON := $(CPU_ENV)/bin/python
TRAIN_PYTHON := $(TRAIN_ENV)/bin/python
STAGE11_BENCH_WEIGHTS ?= /tmp/generals-bots-stage11-benchmark-fixture.bin
STAGE11_BENCH_ARGS ?=

check-uv:
	@test "$$($(UV) --version)" = "uv $(UV_VERSION)" || { \
		echo "expected uv $(UV_VERSION); got $$($(UV) --version)" >&2; \
		exit 1; \
	}

lock: check-uv
	$(UV) pip compile --python-version $(PYTHON_VERSION) \
		--index https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match \
		--output-file requirements/test-cpu.lock requirements/test-cpu.txt
	$(UV) pip compile --python-version $(PYTHON_VERSION) \
		--output-file requirements/training-gpu.lock requirements/training-gpu.txt

test:
	$(CPU_PYTHON) -m pytest -q tests

test-stage1:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_memory_automaton.py \
		tests/test_stage1_golden.py

test-stage2:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_features.py \
		tests/test_policy.py \
		tests/test_symmetry.py

test-stage3:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_policy.py \
		tests/test_network.py \
		tests/test_stage3_golden.py

test-stage4:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_memory_automaton.py \
		tests/test_network.py \
		tests/test_critic.py

test-stage5:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_memory_automaton.py \
		tests/test_policy.py \
		tests/test_symmetry.py \
		tests/test_critic.py \
		tests/test_collector.py \
		tests/test_collector_dynamic_symmetry.py \
		tests/test_collector_future_contracts.py \
		tests/test_collector_persistence.py \
		tests/test_collector_stage5_acceptance.py \
		tests/test_stage5_benchmark.py

test-stage6:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_learner.py \
		tests/test_checkpoint.py \
		tests/test_stage6_train.py \
		tests/test_stage6_acceptance.py

test-stage7:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_stage0_contract.py \
		tests/test_curriculum.py \
		tests/test_collector.py \
		tests/test_collector_persistence.py \
		tests/test_learner.py \
		tests/test_checkpoint.py \
		tests/test_stage6_train.py \
		tests/test_stage7_acceptance.py \
		tests/test_stage7_benchmark.py \
		tests/test_stage7_evaluate.py \
		tests/test_stage7_train.py

test-stage8:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_build_castles.py \
		tests/test_build_tracking.py \
		tests/test_build_reservoir.py \
		tests/test_build_metrics.py \
		tests/test_curriculum.py \
		tests/test_collector.py \
		tests/test_collector_future_contracts.py \
		tests/test_collector_persistence.py \
		tests/test_learner.py \
		tests/test_checkpoint.py \
		tests/test_stage8_checkpoint.py \
		tests/test_stage6_train.py \
		tests/test_stage8_train.py \
		tests/test_stage8_benchmark.py \
		tests/test_stage8_evaluate.py

test-stage9:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_features.py \
		tests/test_deathtouch.py \
		tests/test_move_order.py \
		tests/test_mutual_capture.py \
		tests/test_collector_future_contracts.py \
		tests/test_collector_persistence.py \
		tests/test_build_reservoir.py \
		tests/test_deathtouch_reservoir.py \
		tests/test_deathtouch_metrics.py \
		tests/test_checkpoint.py \
		tests/test_stage8_checkpoint.py \
		tests/test_stage9_checkpoint.py \
		tests/test_stage9_tactical.py \
		tests/test_stage9_train.py \
		tests/test_stage9_bootstrap_train.py \
		tests/test_stage9_evaluate.py \
		tests/test_stage9_smoke.py

test-stage10:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_stage10_learner.py \
		tests/test_population_collector.py \
		tests/test_opponent_population.py \
		tests/test_hard_state_reservoir.py \
		tests/test_stage10_promotion.py \
		tests/test_stage10_checkpoint.py \
		tests/test_stage10_training.py \
		tests/test_stage10_evaluate.py \
		tests/test_stage10_smoke.py \
		tests/test_stage10_train.py \
		tests/test_stage10_archive.py

test-stage11:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_stage11_export.py \
		tests/test_stage11_deployment.py \
		tests/test_stage11_protocol.py \
		tests/test_stage11_benchmark.py \
		tests/test_stage11_closed_loop.py \
		tests/test_stage11_cpp.py \
		tests/test_stage11_runtime_hardening.py \
		tests/test_stage11_tactical_cpp.py \
		tests/test_stage11_trajectory_cpp.py

test-stage12:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_stage12_action_trace.py \
		tests/test_stage12_arena_attestation.py \
		tests/test_stage12_cpp_evaluate.py \
		tests/test_stage12_evaluate.py \
		tests/test_stage12_evaluation.py \
		tests/test_stage12_policy.py \
		tests/test_stage12_rehearsal.py \
		tests/test_stage12_rehearse.py \
		tests/test_stage12_subprocess.py

stage1-golden:
	$(CPU_PYTHON) scripts/stage1_golden.py --check

stage1-golden-update:
	$(CPU_PYTHON) scripts/stage1_golden.py

stage3-golden:
	$(CPU_PYTHON) scripts/stage3_golden.py --check

stage3-golden-update:
	$(CPU_PYTHON) scripts/stage3_golden.py

stage6-smoke:
	$(CPU_PYTHON) scripts/stage6_smoke.py

stage7-smoke:
	$(CPU_PYTHON) scripts/stage7_smoke.py

stage8-smoke:
	$(CPU_PYTHON) scripts/stage8_smoke.py

stage9-smoke:
	$(CPU_PYTHON) scripts/stage9_smoke.py

stage10-smoke:
	$(CPU_PYTHON) scripts/stage10_smoke.py

test-focused:
	$(CPU_PYTHON) -m pytest -q \
		tests/test_memory_automaton.py \
		tests/test_stage1_golden.py \
		tests/test_features.py \
		tests/test_policy.py \
		tests/test_symmetry.py \
		tests/test_network.py \
		tests/test_stage3_golden.py \
		tests/test_critic.py \
		tests/test_collector.py \
		tests/test_collector_dynamic_symmetry.py \
		tests/test_collector_future_contracts.py \
		tests/test_collector_persistence.py \
		tests/test_collector_stage5_acceptance.py \
		tests/test_stage5_benchmark.py \
		tests/test_learner.py \
		tests/test_checkpoint.py \
		tests/test_stage6_train.py \
		tests/test_stage6_acceptance.py \
		tests/test_stage0_contract.py \
		tests/test_curriculum.py \
		tests/test_stage7_acceptance.py \
		tests/test_stage7_benchmark.py \
		tests/test_stage7_evaluate.py \
		tests/test_stage7_train.py \
		tests/test_build_castles.py \
		tests/test_build_tracking.py \
		tests/test_build_reservoir.py \
		tests/test_build_metrics.py \
		tests/test_stage8_checkpoint.py \
		tests/test_stage8_train.py \
		tests/test_stage8_benchmark.py \
		tests/test_stage8_evaluate.py \
		tests/test_deathtouch_reservoir.py \
		tests/test_deathtouch_metrics.py \
		tests/test_stage9_checkpoint.py \
		tests/test_stage9_tactical.py \
		tests/test_stage9_train.py \
		tests/test_stage9_bootstrap_train.py \
		tests/test_stage9_evaluate.py \
		tests/test_stage9_smoke.py \
		tests/test_stage10_learner.py \
		tests/test_population_collector.py \
		tests/test_opponent_population.py \
		tests/test_hard_state_reservoir.py \
		tests/test_stage10_promotion.py \
		tests/test_stage10_checkpoint.py \
		tests/test_stage10_training.py \
		tests/test_stage10_evaluate.py \
		tests/test_stage10_smoke.py \
		tests/test_stage10_train.py \
		tests/test_stage10_archive.py \
		tests/test_stage11_export.py \
		tests/test_stage11_deployment.py \
		tests/test_stage11_protocol.py \
		tests/test_stage11_benchmark.py \
		tests/test_stage11_closed_loop.py \
		tests/test_stage11_cpp.py \
		tests/test_stage11_runtime_hardening.py \
		tests/test_stage11_tactical_cpp.py \
		tests/test_stage11_trajectory_cpp.py \
		tests/test_stage12_arena_attestation.py \
		tests/test_stage12_cpp_evaluate.py \
		tests/test_stage12_evaluate.py \
		tests/test_stage12_evaluation.py \
		tests/test_stage12_policy.py \
		tests/test_stage12_rehearsal.py \
		tests/test_stage12_rehearse.py \
		tests/test_stage12_subprocess.py

bench:
	$(TRAIN_PYTHON) bench.py

bench-stage3:
	$(TRAIN_PYTHON) scripts/stage3_benchmark.py

bench-stage4:
	$(TRAIN_PYTHON) scripts/stage4_synthetic_fit.py
	$(TRAIN_PYTHON) scripts/stage4_inference_benchmark.py \
		--include-fused --samples 3 --min-sample-seconds 0.5

bench-stage5:
	$(TRAIN_PYTHON) scripts/stage5_benchmark.py --components

bench-stage6:
	$(TRAIN_PYTHON) scripts/stage6_benchmark.py

bench-stage7:
	$(TRAIN_PYTHON) scripts/stage6_benchmark.py --platform gpu \
		--batch-size 1024 --rollout-length 64 \
		--num-epochs 4 --num-minibatches 64 --samples 1 \
		--compute-dtype bfloat16 --seed 20260803 \
		--stage7-curriculum

bench-stage8:
	$(TRAIN_PYTHON) scripts/stage8_benchmark.py --platform gpu \
		--batch-size 1024 --rollout-length 64 \
		--num-epochs 4 --num-minibatches 64 --samples 1 \
		--compute-dtype bfloat16 --seed 20260803 \
		--reservoir-fill capacity

bench-stage11:
	$(CPU_PYTHON) scripts/stage11_export.py --fixture-seed 7 \
		--output $(STAGE11_BENCH_WEIGHTS)
	$(CPU_PYTHON) scripts/stage11_benchmark.py \
		--weights $(STAGE11_BENCH_WEIGHTS) $(STAGE11_BENCH_ARGS)

# Local match between two reference bots under the competition ruleset
match:
	$(CPU_PYTHON) competition/matchup.py --mode competition

env-cpu: check-uv
	$(UV) venv --python $(PYTHON_VERSION) --clear $(CPU_ENV)
	$(UV) pip install --python $(CPU_PYTHON) \
		--index https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match \
		-r requirements/test-cpu.lock
	$(UV) pip install --python $(CPU_PYTHON) --no-deps -e .

env-train: check-uv
	$(UV) venv --python $(PYTHON_VERSION) --clear $(TRAIN_ENV)
	$(UV) pip install --python $(TRAIN_PYTHON) -r requirements/training-gpu.lock
	$(UV) pip install --python $(TRAIN_PYTHON) --no-deps -e .

env-report:
	$(TRAIN_PYTHON) scripts/environment_report.py --require-gpu

reference-build:
	$(CPU_PYTHON) scripts/stage0_baseline.py --build-only
	bash competition/agents/expander_cpp/build.sh
	bash competition/agents/expander_rust/build.sh

# One deterministic, seat-swapped smoke baseline. Stage reports should add
# larger seed sets rather than silently treating two games as an evaluation.
baseline:
	$(CPU_PYTHON) scripts/stage0_baseline.py --seed 0

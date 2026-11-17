.DEFAULT_GOAL := install
.NOTPARALLEL:
.PHONY: install run debug clean lint test check-path prepare

# Change this to an absolute, writable directory (no quotes, spaces are OK).
# Only its .call-me-maybe child belongs to this project and is deleted by clean.
DEPS_BASE ?= $(CURDIR)

override RUNTIME_DIR := $(DEPS_BASE)/.call-me-maybe
export UV_PROJECT_ENVIRONMENT := $(RUNTIME_DIR)/.venv
export UV_PYTHON_INSTALL_DIR := $(RUNTIME_DIR)/python
export XDG_CACHE_HOME := $(RUNTIME_DIR)/cache
export CUDA_CACHE_PATH := $(RUNTIME_DIR)/cache/cuda
export MYPY_CACHE_DIR := $(RUNTIME_DIR)/cache/mypy
export TMPDIR := $(RUNTIME_DIR)/tmp

# Use the standard cache subdirectories, even with custom paths in the shell.
unexport UV_CACHE_DIR UV_PYTHON_CACHE_DIR HF_HOME TORCH_HOME
unexport HF_HUB_CACHE HF_XET_CACHE HF_ASSETS_CACHE HF_MODULES_CACHE
unexport HUGGINGFACE_HUB_CACHE HUGGINGFACE_ASSETS_CACHE

check-path:
	@case "$(DEPS_BASE)" in /*) ;; *) echo 'DEPS_BASE must be a non-empty absolute path.' >&2; exit 1 ;; esac
	@test ! -L "$(RUNTIME_DIR)" || { echo 'The .call-me-maybe directory must not be a symlink.' >&2; exit 1; }

prepare: check-path
	@mkdir -p "$(TMPDIR)" "$(CUDA_CACHE_PATH)"

install: prepare
	uv sync --locked

run: install
	uv run --locked python -m src $(ARGS)

debug: install
	uv run --locked python -m pdb -m src $(ARGS)

clean: check-path
	rm -rf -- "$(RUNTIME_DIR)"
	rm -rf .venv .mypy_cache .pytest_cache data/output output
	find src llm_sdk tests -type d -name __pycache__ -prune -exec rm -rf {} +

lint: install
	uv run --locked flake8 .
	uv run --locked mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

test: install
	uv run --locked pytest -o "cache_dir=$(RUNTIME_DIR)/cache/pytest" $(ARGS)

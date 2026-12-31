VERSION := $(shell grep -m1 '^version' pyproject.toml | sed 's/version = "\(.*\)"/\1/')
MAJOR   := $(shell echo $(VERSION) | cut -d. -f1)
MINOR   := $(shell echo $(VERSION) | cut -d. -f2)
PATCH   := $(shell echo $(VERSION) | cut -d. -f3)

BOOTSTRAP_DIR ?= $(HOME)/.cache/mship-bootstrap
# The loaders `make bootstrap` adds: every one the variant offers, so the whole integration suite runs.
EXTRA_LOADERS ?= all

# A variant runs the integration tests with no variant mark, plus those marked with it.
VARIANT_TESTS = $(if $(filter-out cpu,$(VARIANT)),$(VARIANT) or )not (cuda or vulkan or metal)

.PHONY: sync unit-test unit-test-base lint-base integration wheel bootstrap launchers lint lint-fix pins release-patch release-minor release-major _release llama-cpp-bump sd-cpp-bump espeak-ng-bump

# The checkout's venvs, and the loaders `make sync` made one for.
VENV = $(or $(UV_PROJECT_ENVIRONMENT),.venv)
LOADER_VENVS = $(patsubst $(VENV)-%/bin/python,%,$(wildcard $(VENV)-*/bin/python))

# One venv per environment `mship bootstrap` installs for VARIANT; ENV= syncs one of them alone.
sync:
	@case "$(VARIANT)" in cuda|cpu|vulkan|metal|thin) ;; *) echo "Error: usage: make sync VARIANT=cuda|cpu|vulkan|metal [ENV=base|vllm|diffusers]" >&2; exit 1;; esac
	uv run --no-project python scripts/sync_venvs.py $(VARIANT) $(if $(ENV),--only $(ENV))

# tests/environments.py says which tests each environment runs.
unit-test: unit-test-base $(LOADER_VENVS:%=unit-test-%)

unit-test-base:
	uv run pytest tests/ -v -m "not integration"

# Not `uv run`, which would install the base's versions into a loader's venv.
unit-test-%:
	$(VENV)-$*/bin/python -m pytest tests/ -v -m "not integration"

integration:
	@case "$(VARIANT)" in ""|cuda|cpu|vulkan|metal) ;; *) echo "Error: usage: make integration [VARIANT=cuda|cpu|vulkan|metal]" >&2; exit 1;; esac
	@test -x $(BOOTSTRAP_DIR)/venv/bin/mship && test -f $(BOOTSTRAP_DIR)/home/env || \
		{ echo "Error: no mship installed in $(BOOTSTRAP_DIR): run make bootstrap VARIANT=cuda|cpu|vulkan|metal" >&2; exit 1; }
	@bin=$$(uv run python -c "import os, sys; print(os.path.dirname(sys.executable))") && \
	PATH="$$bin:$$PATH" MSHIP_HOME=$(BOOTSTRAP_DIR)/home \
		MSHIP_TEST_BIN=$(BOOTSTRAP_DIR)/venv/bin/mship \
		"$$bin/python" -m pytest -v -rs -m "integration$(if $(VARIANT), and ($(VARIANT_TESTS)))$(if $(MARK), and ($(MARK)))" $(ARGS)

wheel:
	rm -rf dist
	uv build -o dist .
	uv build -o dist bootstrap

# The loader launchers for a run from source, which `make sync` writes too; the engine finds them on PATH, which
# `uv run` sets.
launchers:
	uv run --no-sync python bootstrap/mship_bootstrap/launchers.py

bootstrap:
	@case "$(VARIANT)" in cuda|cpu|vulkan|metal) ;; *) echo "Error: usage: make bootstrap VARIANT=cuda|cpu|vulkan|metal" >&2; exit 1;; esac
	@$(MAKE) wheel
	uv venv --allow-existing --python 3.12.15 $(BOOTSTRAP_DIR)/venv
	uv pip install --python $(BOOTSTRAP_DIR)/venv/bin/python --reinstall --no-cache dist/mship-*.whl
	cd $(BOOTSTRAP_DIR) && MSHIP_HOME=$(BOOTSTRAP_DIR)/home UV_FIND_LINKS=$(CURDIR)/dist \
		venv/bin/mship bootstrap --$(VARIANT) --extra-loaders "$(EXTRA_LOADERS)"
	@for venv in $(BOOTSTRAP_DIR)/home/envs/$(VARIANT)/.venv $(BOOTSTRAP_DIR)/home/envs/$(VARIANT)/*/.venv; do \
		[ -x "$$venv/bin/python" ] || continue; \
		uv pip install --python "$$venv/bin/python" --no-deps --reinstall --no-cache dist/mship_engine-*.whl || exit 1; \
		site=$$("$$venv/bin/python" -I -c \
			"import modelship, os; print(os.path.dirname(os.path.dirname(modelship.__file__)))") || exit 1; \
		git ls-files modelship | while read -r f; do \
			cmp -s "$$f" "$$site/$$f" || { echo "Error: $$f differs from the mship-engine $$venv imports" >&2; exit 1; }; \
		done || exit 1; \
	done

lint: lint-base $(LOADER_VENVS:%=lint-%)

lint-base:
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright

lint-%:
	$(VENV)-$*/bin/python -m pyright --pythonpath $(VENV)-$*/bin/python -p pyright-$*.json

lint-fix:
	uv run ruff check --fix .
	uv run ruff format .

llama-cpp-bump:
	@if [ -z "$(TAG)" ]; then echo "Error: usage: make llama-cpp-bump TAG=b10375 [REBUILD=2]" >&2; exit 1; fi
	@BRANCH=$$(git branch --show-current); \
	if [ -z "$$BRANCH" ]; then echo "Error: HEAD is detached; check out a branch" >&2; exit 1; fi; \
	git fetch -q origin "$$BRANCH" 2>/dev/null || { echo "Error: $$BRANCH is not on origin; push it first" >&2; exit 1; }; \
	if [ "$$(git rev-parse HEAD)" != "$$(git rev-parse FETCH_HEAD)" ]; then \
		echo "Error: $$BRANCH differs from origin/$$BRANCH; push it first (the workflow runs the pushed branch)" >&2; exit 1; fi; \
	gh workflow run llama-cpp-build.yml --ref "$$BRANCH" -f tag=$(TAG) $(if $(REBUILD),-f rebuild=$(REBUILD)) && \
	echo "Triggered llama.cpp build for $(TAG) on $$BRANCH (~1h, gated on the CUDA job); its pin PR targets $$BRANCH."
	@echo "Publishes https://github.com/modelship-ai/engine-builds/releases/tag/llamacpp-$(TAG)$(if $(REBUILD),-r$(REBUILD))"

sd-cpp-bump:
	@if [ -z "$(TAG)" ]; then echo "Error: usage: make sd-cpp-bump TAG=master-1106-532d2c1 [REBUILD=2]" >&2; exit 1; fi
	@BRANCH=$$(git branch --show-current); \
	if [ -z "$$BRANCH" ]; then echo "Error: HEAD is detached; check out a branch" >&2; exit 1; fi; \
	git fetch -q origin "$$BRANCH" 2>/dev/null || { echo "Error: $$BRANCH is not on origin; push it first" >&2; exit 1; }; \
	if [ "$$(git rev-parse HEAD)" != "$$(git rev-parse FETCH_HEAD)" ]; then \
		echo "Error: $$BRANCH differs from origin/$$BRANCH; push it first (the workflow runs the pushed branch)" >&2; exit 1; fi; \
	gh workflow run sd-cpp-build.yml --ref "$$BRANCH" -f tag=$(TAG) $(if $(REBUILD),-f rebuild=$(REBUILD)) && \
	echo "Triggered stable-diffusion.cpp build for $(TAG) on $$BRANCH (~80 min, gated on the CUDA jobs); its pin PR targets $$BRANCH."
	@echo "Publishes https://github.com/modelship-ai/engine-builds/releases/tag/sdcpp-$(TAG)$(if $(REBUILD),-r$(REBUILD))"

espeak-ng-bump:
	@if [ -z "$(COMMIT)" ]; then echo "Error: usage: make espeak-ng-bump COMMIT=<full espeak-ng/espeak-ng sha> [REBUILD=2]" >&2; exit 1; fi
	@BRANCH=$$(git branch --show-current); \
	if [ -z "$$BRANCH" ]; then echo "Error: HEAD is detached; check out a branch" >&2; exit 1; fi; \
	git fetch -q origin "$$BRANCH" 2>/dev/null || { echo "Error: $$BRANCH is not on origin; push it first" >&2; exit 1; }; \
	if [ "$$(git rev-parse HEAD)" != "$$(git rev-parse FETCH_HEAD)" ]; then \
		echo "Error: $$BRANCH differs from origin/$$BRANCH; push it first (the workflow runs the pushed branch)" >&2; exit 1; fi; \
	gh workflow run espeak-ng-build.yml --ref "$$BRANCH" -f commit=$(COMMIT) $(if $(REBUILD),-f rebuild=$(REBUILD)) && \
	echo "Triggered espeak-ng build for $(COMMIT) on $$BRANCH; its pin PR targets $$BRANCH."
	@echo "Publishes https://github.com/modelship-ai/engine-builds/releases/tag/espeakng-$(shell echo $(COMMIT) | cut -c1-10)$(if $(REBUILD),-r$(REBUILD))"

release-patch:
	$(eval NEW_VERSION := $(MAJOR).$(MINOR).$(shell echo $$(($(PATCH)+1))))
	@$(MAKE) _release NEW_VERSION=$(NEW_VERSION)

release-minor:
	$(eval NEW_VERSION := $(MAJOR).$(shell echo $$(($(MINOR)+1))).0)
	@$(MAKE) _release NEW_VERSION=$(NEW_VERSION)

release-major:
	$(eval NEW_VERSION := $(shell echo $$(($(MAJOR)+1))).0.0)
	@$(MAKE) _release NEW_VERSION=$(NEW_VERSION)

_release:
	@if [ "$$(git branch --show-current)" != "main" ]; then echo "Error: releases must be made from the main branch" >&2; exit 1; fi
	@if [ -n "$$(git status --porcelain)" ]; then echo "Error: working tree is dirty, commit or stash changes first" >&2; exit 1; fi
	@git pull --rebase origin main
	@echo "Bumping version: $(VERSION) -> $(NEW_VERSION)"
	@sed -i '0,/^version = ".*"/{s/^version = ".*"/version = "$(NEW_VERSION)"/}' pyproject.toml
	@sed -i '0,/^version = ".*"/{s/^version = ".*"/version = "$(NEW_VERSION)"/}' bootstrap/pyproject.toml
	@sed -i 's/^__version__ = ".*"/__version__ = "$(NEW_VERSION)"/' bootstrap/mship_bootstrap/__init__.py
	@uv lock
	@$(MAKE) pins
	@# --- lockstep the Helm chart with the app version (single source of truth: the tag) ---
	@# chart version == appVersion == image tag == app version, so a checked-out tag
	@# renders an installable chart and `helm install --version X.Y.Z` pairs image X.Y.Z.
	@sed -i 's/^version: .*/version: $(NEW_VERSION)/' helm/modelship/Chart.yaml
	@sed -i 's/^appVersion: .*/appVersion: "$(NEW_VERSION)"/' helm/modelship/Chart.yaml
	@sed -i '0,/^  tag: ".*"/{s/^  tag: ".*"/  tag: "$(NEW_VERSION)"/}' helm/modelship/values.yaml
	@# --- sync monitoring assets into the chart (Helm .Files can't read docs/) ---
	@cp docs/grafana-dashboard.json helm/modelship/files/grafana-dashboard.json
	@cp docs/prometheus-alerts.yml helm/modelship/files/prometheus-alerts.yml
	@# --- auto-update CHANGELOG.md ---
	@PREV_TAG=$$(git describe --tags --abbrev=0 2>/dev/null || echo ""); \
	if [ -n "$$PREV_TAG" ]; then \
		RANGE="$$PREV_TAG..HEAD"; \
	else \
		RANGE=""; \
	fi; \
	BREAKING=$$(git log $$RANGE --pretty=format:'%s' --no-merges | grep -iE '^[a-z]+(\(.*\))?!:' | sed 's/^[^:]*: */- /' || true); \
	ADDED=$$(git log $$RANGE --pretty=format:'%s' --no-merges | grep -iE '^feat(\(.*\))?:' | sed 's/^[^:]*: */- /' || true); \
	FIXED=$$(git log $$RANGE --pretty=format:'%s' --no-merges | grep -iE '^fix(\(.*\))?:' | sed 's/^[^:]*: */- /' || true); \
	CHANGED=$$(git log $$RANGE --pretty=format:'%s' --no-merges | grep -iE '^(refactor|perf|docs|chore|build|ci|style|test)(\(.*\))?:' | sed 's/^[^:]*: */- /' || true); \
	TMPF=$$(mktemp); \
	echo "" >> "$$TMPF"; \
	echo "## [$(NEW_VERSION)] - $$(date +%Y-%m-%d)" >> "$$TMPF"; \
	if [ -n "$$BREAKING" ]; then echo "" >> "$$TMPF"; echo "### Breaking" >> "$$TMPF"; echo "$$BREAKING" >> "$$TMPF"; fi; \
	if [ -n "$$ADDED" ]; then echo "" >> "$$TMPF"; echo "### Added" >> "$$TMPF"; echo "$$ADDED" >> "$$TMPF"; fi; \
	if [ -n "$$FIXED" ]; then echo "" >> "$$TMPF"; echo "### Fixed" >> "$$TMPF"; echo "$$FIXED" >> "$$TMPF"; fi; \
	if [ -n "$$CHANGED" ]; then echo "" >> "$$TMPF"; echo "### Changed" >> "$$TMPF"; echo "$$CHANGED" >> "$$TMPF"; fi; \
	sed -i "/^The format is based on/r $$TMPF" CHANGELOG.md; \
	rm -f "$$TMPF"
	@git add pyproject.toml uv.lock CHANGELOG.md helm/modelship/Chart.yaml helm/modelship/values.yaml helm/modelship/files \
		bootstrap/pyproject.toml bootstrap/mship_bootstrap/__init__.py bootstrap/mship_bootstrap/pins
	@git commit -m "release: v$(NEW_VERSION)"
	@git tag -a "v$(NEW_VERSION)" -m "Release v$(NEW_VERSION)"
	@git push origin main --follow-tags
	@echo "Done. GitHub Actions will build and publish the release."

# Hash-pinned dependency lists, one per environment of each variant (pins/<variant>/<env>.txt), shipped in the
# bootstrapper wheel, each the whole environment.
# --locked, not --frozen: a stale lock silently exports the wrong package set.
PINS_DIR := bootstrap/mship_bootstrap/pins
EXPORT := uv export --quiet --locked --no-emit-project --format requirements-txt

pins:
	@mkdir -p $(PINS_DIR)/thin $(PINS_DIR)/cpu $(PINS_DIR)/vulkan $(PINS_DIR)/cuda $(PINS_DIR)/metal
	@$(EXPORT) --extra thin -o $(PINS_DIR)/thin/base.txt
	@$(EXPORT) --extra cpu -o $(PINS_DIR)/cpu/base.txt
	@$(EXPORT) --extra vllm-cpu -o $(PINS_DIR)/cpu/vllm.txt
	@$(EXPORT) --extra cpu -o $(PINS_DIR)/vulkan/base.txt
	@$(EXPORT) --extra vllm-cpu -o $(PINS_DIR)/vulkan/vllm.txt
	@$(EXPORT) --extra cuda -o $(PINS_DIR)/cuda/base.txt
	@$(EXPORT) --extra vllm -o $(PINS_DIR)/cuda/vllm.txt
	@$(EXPORT) --extra diffusers -o $(PINS_DIR)/cuda/diffusers.txt
	@$(EXPORT) --extra metal -o $(PINS_DIR)/metal/base.txt

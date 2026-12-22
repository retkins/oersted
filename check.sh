#!/usr/bin/env bash 
# Run checks before git commits 
# Usage: ./check.sh [old|new|all]   (default: new)

set -euo pipefail 

OLDEST_PYTHON=3.10
NEWEST_PYTHON=3.14 

new() { uv run --locked --python $NEWEST_PYTHON --extra mesh --group dev "$@"; }
old() { UV_PROJECT_ENVIRONMENT=.venv_old uv run --locked --python $OLDEST_PYTHON --extra mesh --group dev "$@"; }

check_rust() {
    cargo fmt 
    cargo test
}

check_new() {
    new maturin develop --release
    new ruff format 
    new ruff check --fix 
    new ty check
    new pytest
}

# Run with oldest supported version of Python to check backwards compatibility
check_old() {
    old ty check
    old pytest
}

case ${1:-new} in
    new) check_rust; check_new ;;
    old) check_rust; check_old ;;
    all) check_rust; check_new; check_old ;;
    *) echo "Usage: $0 [new|old|all]" >&2; exit 1 ;;
esac
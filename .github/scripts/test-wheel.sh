#!/usr/bin/env bash
# Run the test suite and the smoke test against the lauelab that `python` imports.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# The tests of an unwritable destination make a directory read-only and expect
# the write to fail. A privileged root writes there anyway, so in a container
# the tests run without the two capabilities that bypass file permissions.
run() { "$@"; }
if [[ $(id -u) == 0 ]]; then
    locked=$(mktemp -d)
    chmod 555 "$locked"
    if touch "$locked/probe" 2>/dev/null; then
        rm "$locked/probe"
        capabilities=-dac_override,-dac_read_search
        run() { setpriv --inh-caps="$capabilities" --bounding-set="$capabilities" "$@"; }
        if run touch "$locked/probe" 2>/dev/null; then
            echo "error: root still writes into a read-only directory" >&2
            exit 1
        fi
    fi
    rmdir "$locked"
fi

# The fixture generator calls the C library's atan2, whose last bit differs
# between glibc versions, so its bit-for-bit comparison with the committed
# fixtures holds only where they were generated. The source-build job of CI
# runs it; it does not import lauelab.
run python -m pytest -q -rs --strict-markers --require-native \
    --deselect tests/test_energy.py::test_generator_reproduces_numeric_artifacts_without_lauelab_or_igor
run python -I .github/scripts/smoke_test.py

#!/usr/bin/env bash
set -euo pipefail
wheel=$(realpath "$1")
dest=$(realpath -m "$2")
platform=${3:-manylinux_2_28_x86_64}
scripts=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
export LD_LIBRARY_PATH="${HDF5_ROOT:?}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
auditwheel repair --plat "$platform" --only-plat -w repaired "$wheel"
python -m wheel unpack repaired/*.whl
cd lauelab-*/
info_dirs=(*.dist-info)
info=${info_dirs[0]}
licenses="$info/licenses/bundled"
mkdir -p "$licenses" "$dest"
cp "$HDF5_ROOT/licenses/"*.txt "$scripts/COPYING3" "$scripts/COPYING.RUNTIME" "$licenses"

# Identify the runtime that auditwheel actually copied, including vendor patches.
gomp=$(realpath "$(gcc -print-file-name=libgomp.so.1)")
hash=$(sha256sum "$gomp" | cut -c1-8)
gomp_files=(lauelab.libs/libgomp-"$hash".so*)
test -f "${gomp_files[0]}"
if command -v rpm >/dev/null; then
    source_package=$(rpm -qf --qf '%{SOURCERPM}' "$gomp")
else
    source_package=$(dpkg-query -W -f='${source:Package} ${source:Version}' libgomp1)
fi
cat > "$licenses/components.txt" <<TEXT
MINPACK routines from cminpack 1.3.11
Source: https://github.com/devernay/cminpack/releases/tag/v1.3.11
License: Minpack (src/lauelab/indexing/src/minpack/CopyrightMINPACK.txt).

JZT simulator snapshot, commit 477e4beede63598cf8490f42574d350605f4f0da
Source: https://github.com/AdvancedPhotonSource/laue-portal/tree/477e4beede63598cf8490f42574d350605f4f0da/laue_portal/analysis/JZTLaueSim
License: repository UChicago Argonne terms (LICENSE).

HDF5 C and high-level libraries, version 1.14.6
Source: https://github.com/HDFGroup/hdf5/releases/tag/hdf5_1.14.6
License: HDF5 and Berkeley Lab terms (HDF5.txt and HDF5-LBNL.txt).

GNU OpenMP runtime (libgomp), GCC source package $source_package
Source: https://gcc.gnu.org/git/?p=gcc.git and the distribution source package above.
License: GPL-3.0-or-later WITH GCC-exception-3.1 (COPYING3 and COPYING.RUNTIME).
TEXT
# Repair adds code to this distribution. Describe it in the wheel metadata
# before wheel pack regenerates RECORD, including hashes for the new notices.
# SPDX has the identifier HDF5, but tools older than packaging 26, such as the
# twine of the publishing action, reject it; a LicenseRef is valid for all.
sed -i '/^License-Expression:/s/$/ AND LicenseRef-HDF5 AND LicenseRef-HDF5-LBNL AND (GPL-3.0-or-later WITH GCC-exception-3.1)/' "$info/METADATA"
for file in "$licenses"/*; do
    sed -i "/^License-Expression:/a License-File: bundled/$(basename "$file")" "$info/METADATA"
done
cd ..
python -m wheel pack -d "$dest" lauelab-*/

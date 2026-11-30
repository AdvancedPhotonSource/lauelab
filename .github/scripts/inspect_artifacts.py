# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Check sdist and wheel contents against the packaging policy.

Usage: python .github/scripts/inspect_artifacts.py dist/
Exits non-zero on any violation.
"""

from __future__ import annotations

from email.parser import BytesParser
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

# CLI programs must carry the exec bit. liblaue.so is dlopen()ed, which needs
# read only — CMake on Debian-family systems installs shared libraries 0644
# (CMAKE_INSTALL_SO_NO_EXE), so the wheel legitimately ships it either way.
NATIVE_EXECUTABLES = {"peaksearch", "pix2qs", "euler", "reconstructN_cpu"}
NATIVE_FILES = NATIVE_EXECUTABLES | {"liblaue.so"}
GENERATED = re.compile(r"\.(so|o|a|whl|pyc)$|/bin/(peaksearch|pix2qs|euler|reconstructN_[a-z]+)$|egg-info|/_build/|__pycache__")
NATIVE_SOURCE = re.compile(r"\.(c|h|cu|cpp|o|a)$|/indexing/src/|/reconstruct/source/|makefile", re.IGNORECASE)
# The native code includes MINPACK routines; their licence requires the notice
# in source and binary distributions.
MINPACK_NOTICE = "src/lauelab/indexing/src/minpack/CopyrightMINPACK.txt"
MINPACK_NOTICE_TEXT = (Path(__file__).resolve().parents[2] / MINPACK_NOTICE).read_bytes()


def check_sdist(path: Path) -> list[str]:
    archive = tarfile.open(path)
    members = {m.name.split("/", 1)[1]: m for m in archive.getmembers() if m.isfile()}
    names = list(members)
    problems = []
    for required in ("CMakeLists.txt", "pyproject.toml", "LICENSE", "README.md", MINPACK_NOTICE):
        if required not in names:
            problems.append(f"sdist is missing {required}")
    if MINPACK_NOTICE in members and archive.extractfile(members[MINPACK_NOTICE]).read() != MINPACK_NOTICE_TEXT:
        problems.append(f"sdist does not carry the complete MINPACK notice {MINPACK_NOTICE}")
    metadata = archive.extractfile(members["PKG-INFO"])
    expression = BytesParser().parse(metadata)["License-Expression"]
    if expression != "LicenseRef-UChicago-Argonne-BSD AND Minpack":
        problems.append("unexpected sdist licence expression")
    if not any(n.endswith(".c") for n in names):
        problems.append("sdist has no C sources")
    if not any(n.endswith(".cu") for n in names):
        problems.append("sdist has no CUDA source")
    for n in names:
        if GENERATED.search(n):
            problems.append(f"sdist contains generated artifact: {n}")
        if n.startswith(("build/", "dist/", "baselines/", "sandbox/")):
            problems.append(f"sdist contains excluded tree entry: {n}")
    print(f"sdist {path.name}: {len(names)} files")
    return problems


def check_wheel(path: Path, require_release: bool = False,
                release_platform: str = "manylinux_2_28_x86_64") -> list[str]:
    z = zipfile.ZipFile(path)
    names = [name for name in z.namelist() if not name.endswith("/")]
    problems = []
    present = {n.rsplit("/", 1)[-1] for n in names if n.rsplit("/", 1)[-1] in NATIVE_FILES}
    for missing in NATIVE_FILES - present:
        problems.append(f"wheel is missing native file {missing}")
    licenses = [n for n in names if re.match(r"[^/]+\.dist-info/licenses/", n)]
    notice = [n for n in licenses if re.fullmatch(r"[^/]+\.dist-info/licenses/" + re.escape(MINPACK_NOTICE), n)]
    if len(notice) != 1 or z.read(notice[0]) != MINPACK_NOTICE_TEXT:
        problems.append(f"wheel does not carry the complete MINPACK notice {MINPACK_NOTICE} in its licence files")
    for n in names:
        if NATIVE_SOURCE.search(n) and n not in notice:
            problems.append(f"wheel contains native source/build file: {n}")
        base = n.rsplit("/", 1)[-1]
        if base in NATIVE_FILES:
            mode = (z.getinfo(n).external_attr >> 16) & 0o777
            if base in NATIVE_EXECUTABLES and not mode & 0o111:
                problems.append(f"wheel entry is not executable: {n} (mode {oct(mode)})")
            if not mode & 0o444:
                problems.append(f"wheel entry is not readable: {n} (mode {oct(mode)})")
    if not any("_vendor/jzt/elementData.xml" in n for n in names):
        problems.append("wheel is missing the JZT element data")
    release = require_release or "-manylinux_" in path.name
    expected_platform = release_platform if release else "linux_x86_64"
    if not path.name.endswith(f"-py3-none-{expected_platform}.whl"):
        problems.append(f"unexpected wheel tag: {path.name}")
    info = next(n.split("/")[0] for n in names if n.endswith(".dist-info/WHEEL"))
    tag = path.stem.split("-", 2)[-1]
    if BytesParser().parsebytes(z.read(f"{info}/WHEEL")).get_all("Tag") != [tag]:
        problems.append("WHEEL tags disagree with filename")
    meta = BytesParser().parsebytes(z.read(f"{info}/METADATA"))
    files = set(meta.get_all("License-File", []))
    expected = {"LICENSE", MINPACK_NOTICE}
    expression = "LicenseRef-UChicago-Argonne-BSD AND Minpack"
    if release:
        expected.update("bundled/" + n for n in (
            "components.txt", "HDF5.txt", "HDF5-LBNL.txt", "COPYING3", "COPYING.RUNTIME"))
        expression += " AND LicenseRef-HDF5 AND LicenseRef-HDF5-LBNL AND (GPL-3.0-or-later WITH GCC-exception-3.1)"
    if meta["License-Expression"] != expression or files != expected:
        problems.append("incorrect licence expression or file declarations")
    if set(licenses) != {f"{info}/licenses/{n}" for n in expected}:
        problems.append("incorrect licence files")

    bundled = [n for n in names if n.startswith("lauelab.libs/")]
    libraries = {}
    for n in bundled:
        match = re.fullmatch(r"lauelab\.libs/(libgomp|libhdf5|libhdf5_hl)-[0-9a-f]{8}\.so\..+", n)
        if not match or match[1] in libraries:
            problems.append(f"unexpected bundled library: {n}")
        else:
            libraries[match[1]] = Path(n).name
    if set(libraries) != ({"libgomp", "libhdf5", "libhdf5_hl"} if release else set()):
        problems.append("incorrect bundled libraries")
    with TemporaryDirectory() as tmp:
        for n in names:
            if Path(n).name not in NATIVE_FILES and n not in bundled:
                continue
            elf = z.extract(n, tmp)
            dynamic = subprocess.check_output(["readelf", "-d", elf], text=True)
            for paths in re.findall(r"\((?:RPATH|RUNPATH)\).*?\[(.*?)\]", dynamic):
                for entry in paths.split(":"):
                    if not entry.startswith("$ORIGIN") or (release and entry.endswith("/../../../../..")):
                        problems.append(f"{n} has unexpected search path {entry}")
            needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic)
            for lib, consumers in {
                "libgomp": {"liblaue.so", "reconstructN_cpu"},
                "libhdf5": {"peaksearch", "reconstructN_cpu", libraries.get("libhdf5_hl")},
                "libhdf5_hl": {"peaksearch", "reconstructN_cpu"},
            }.items():
                if release and Path(n).name in consumers and libraries.get(lib) not in needed:
                    problems.append(f"{n} does not reference the bundled {lib}")
    print(f"wheel {path.name}: {len(names)} files, native: {sorted(present)}, licence files: {licenses}")
    return problems


def main(argv: list[str]) -> int:
    dist = Path(argv[1] if len(argv) > 1 else "dist")
    sdists = sorted(dist.glob("*.tar.gz"))
    wheels = sorted(dist.glob("*.whl"))
    problems = []
    if len(sdists) != 1:
        problems.append(f"expected exactly one sdist in {dist}, found {len(sdists)}")
    if len(wheels) != 1:
        problems.append(f"expected exactly one wheel in {dist}, found {len(wheels)}")
    for sd in sdists:
        problems += check_sdist(sd)
    for wh in wheels:
        problems += check_wheel(wh, "--release" in argv)
    for p in problems:
        print("ERROR:", p)
    print("artifact check:", "FAILED" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

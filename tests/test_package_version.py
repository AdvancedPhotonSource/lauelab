from pathlib import Path
import re
import tomllib

import lauelab


def test_package_version():
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert lauelab.__version__ == version
    cmake = re.search(r"project\(lauelab\s+VERSION ([0-9.]+)", (root / "CMakeLists.txt").read_text())
    assert cmake[1] == re.fullmatch(r"(\d+\.\d+\.\d+)(?:rc\d+)?", version)[1]

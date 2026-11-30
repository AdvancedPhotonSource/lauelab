"""Check the installed ABI-mode bindings against the public C header."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from cffi import FFI

from lauelab._native import _CDEF, ffi, get_library


def test_native_abi(tmp_path):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is required for the native ABI test")
    include = Path(__file__).resolve().parents[1] / "src/lauelab/indexing/src/liblaue"
    header = re.sub(r"/\*.*?\*/", "", (include / "liblaue.h").read_text(), flags=re.S)
    # Also check the inventory: a field added in trailing padding would leave
    # the structure size and every previously known offset unchanged.
    header_ffi = FFI()
    declarations = header[header.index("typedef struct"):header.index("LAUE_API", header.index("typedef struct"))]
    header_ffi.cdef(declarations)
    structs = {n for n in header_ffi.list_types()[0] if header_ffi.typeof(n).kind == "struct"}
    assert structs == set(ffi.list_types()[0])
    lines = ['#include "liblaue.h"']

    def check(expression, label):
        lines.append(f'_Static_assert({expression}, "{label}");')

    for body, name in re.findall(r"typedef struct\s*\{([^{}]+)\}\s*(\w+);", _CDEF):
        lines.append(f"typedef struct {{{body}}} expected_{name};")
    for name in sorted(structs):
        fields = ffi.typeof(name).fields
        expected = header_ffi.typeof(name).fields
        if expected is None:
            assert fields is None
            continue
        assert [n for n, _ in fields] == [n for n, _ in expected]
        check(f"sizeof({name}) == {ffi.sizeof(name)}", name)
        check(f"_Alignof({name}) == {ffi.alignof(name)}", name)
        for member, field in fields:
            actual = f"(({name} *)0)->{member}"
            declared = f"((expected_{name} *)0)->{member}"
            check(f"offsetof({name}, {member}) == {field.offset}", actual)
            check(f"sizeof({actual}) == {ffi.sizeof(field.type)}", actual)
            check(f"__builtin_types_compatible_p(__typeof__({actual}), __typeof__({declared}))", actual)

    lib = get_library()
    for enum in re.findall(r"typedef enum\s*\{(.*?)\}", header, re.S):
        for constant in re.findall(r"\bLAUE_\w+", enum):
            check(f"{constant} == {getattr(lib, constant)}", constant)
    prototypes = _CDEF.rsplit("}", 1)[1].split(";", 1)[1]
    functions = r"\b(laue_\w+)\s*\("
    assert set(re.findall(functions, header)) == set(re.findall(functions, prototypes))
    # Redeclaring each function checks the return type, arguments and const qualifiers.
    lines.extend([prototypes, "int main(void) { return 0; }"])
    source = tmp_path / "abi.c"
    source.write_text("\n".join(lines))
    subprocess.run([compiler, "-std=gnu11", "-Werror", "-fsyntax-only", f"-I{include}", source], check=True)

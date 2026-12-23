"""Filter icpx-only code generation flags from a CMake compilation database for Clang tooling."""

import json
from pathlib import Path
import shlex
import sys


def filter_arguments(arguments: list[str]) -> list[str]:
    filtered: list[str] = []
    skip_next = False
    for argument in arguments:
        if skip_next:
            skip_next = False
            continue
        if argument == "-Xsycl-target-frontend":
            skip_next = True
            continue
        if (
            argument in ("-ipo", "-Rno-debug-disables-optimization")
            or argument.startswith("-fsycl-targets=")
            or argument.startswith("--rocm-device-lib-path=")
        ):
            continue
        filtered.append(argument)
    return filtered


compile_commands = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for entry in compile_commands:
    # Keep SYCL enabled for host parsing and drop the icpx-only code generation flags.
    raw_arguments = entry.pop("arguments", None)
    if raw_arguments is None:
        raw_arguments = shlex.split(entry.pop("command"))
    else:
        entry.pop("command", None)
    entry["arguments"] = filter_arguments(raw_arguments)

output_path = Path(sys.argv[2])
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(compile_commands, indent=2) + "\n", encoding="utf-8")

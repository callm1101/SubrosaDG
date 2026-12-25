"""Filter icpx-only code generation flags from a CMake compilation database for Clang tooling."""

import argparse
import json
from pathlib import Path
import shlex


def filter_arguments(arguments: list[str], *, drop_sycl: bool) -> list[str]:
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
        if drop_sycl and argument == "-fsycl":
            # Upstream Clang 23's -fsycl prepends <InstalledDir>/../include (/usr/include for system IWYU)
            # before libstdc++ and invokes a device pass; keep the SYCL version macro for host parsing instead.
            filtered.append("-DSYCL_LANGUAGE_VERSION=202012L")
            continue
        filtered.append(argument)
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input compile_commands.json path")
    parser.add_argument("output", type=Path, help="Output filtered compile_commands.json path")
    parser.add_argument(
        "--drop-sycl",
        action="store_true",
        help="Replace -fsycl with -DSYCL_LANGUAGE_VERSION=202012L for upstream Clang tools such as IWYU.",
    )
    args = parser.parse_args()

    compile_commands = json.loads(args.input.read_text(encoding="utf-8"))
    for entry in compile_commands:
        # Keep SYCL enabled for oneAPI tooling, or drop -fsycl for upstream Clang host parsing.
        raw_arguments = entry.pop("arguments", None)
        if raw_arguments is None:
            raw_arguments = shlex.split(entry.pop("command"))
        else:
            entry.pop("command", None)
        entry["arguments"] = filter_arguments(raw_arguments, drop_sycl=args.drop_sycl)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(compile_commands, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

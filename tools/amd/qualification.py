"""Keep the record of the last AMD worker that passed on a Radeon.

A release needs no Radeon while the worker's sources match qualification.json.
After a change to them, test on a card and record it again (see README.md).
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
RECORD = Path(__file__).with_name("qualification.json")
WORKER = "oku_read_amd_worker.exe"
MODELS = tuple(f"models/amd/{name}.bin" for name in ("det", "det_tiny", "rec", "rec_small"))
GPU_TESTS = ("amd_boxes", "amd_graph", "amd_hip_runtime", "amd_interop", "amd_layout_gpu", "amd_worker_protocol")
# These files run on the card or drive it. The other sources of the worker are
# shared text rules. They run on the CPU, the same in every worker, so tests
# with DirectML or CUDA cover them.
CARD = ("include/okuread/amd_", "src/amd", "src/cpu/model_pins.hpp", "src/directml/", "src/gpu/",
        "src/prototype/recognition_schedule.hpp", "src/prototype/word_appearance.hpp",
        "src/vulkan/shaders/", "tools/amd/", "tools/directml/")
# Of the shared build rules, only the settings of these targets and of the
# compiler matter here.
SHARED_CMAKE = ("CMakeLists.txt", "cmake/Native.cmake")
WHOLE_CMAKE = ("cmake/Amd.cmake", "cmake/Core.cmake", "cmake/DirectMLShaders.cmake", "cmake/WordKernels.cmake")
RELEVANT = re.compile(r"\w+ ?\( ?(?:oku_read_(?:amd|core|monitors|native_decoder|reading|warnings)\b|"
                      r"CMAKE_(?:CXX|MSVC|INTERPROCEDURAL))")


def load():
    return json.loads(RECORD.read_text(encoding="utf-8"))


def amd_assets():
    """Return the sizes and digests of the weights that passed on a card."""
    assets = {name: tuple(pin) for name, pin in load()["models"].items()}
    if assets.keys() != set(MODELS) or any(size <= 0 or not re.fullmatch("[0-9a-f]{64}", sha)
                                           for size, sha in assets.values()):
        raise ValueError("Invalid AMD weights in qualification.json.")
    return assets


def digest(data, name=""):
    # Git may check out text with CRLF.
    if not name.endswith(".bin"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def commands(text):
    """Split a CMake file into its commands, without comments."""
    text = re.sub(r'("(?:[^"\\]|\\.)*")|#[^\n]*', lambda match: match[1] or "", text)
    for match in re.finditer(r"^[ \t]*(\w+)[ \t]*\(", text, re.MULTILINE):
        depth, end = 1, match.end()
        while depth and end < len(text):
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        yield " ".join(text[match.start():end].split())


def cmake_digest(root=ROOT):
    rows = [f"{name} {digest((root / name).read_bytes())}" for name in WHOLE_CMAKE]
    for name in SHARED_CMAKE:
        rows += [f"{name} {command}" for command in commands((root / name).read_text(encoding="utf-8"))
                 if RELEVANT.match(command)]
    return digest("\n".join(rows).encode())


def changes(record, root=ROOT):
    """List what differs from the tested worker."""
    result = [name for name, sha in record["sources"].items()
              if not (root / name).is_file() or digest((root / name).read_bytes(), name) != sha]
    if cmake_digest(root) != record["cmake"]:
        result.append("CMake settings of the AMD worker")
    return result


def require_tested(root=ROOT):
    record = load()
    if changed := changes(record, root):
        raise ValueError("The AMD worker changed since its last test on a Radeon: " + ", ".join(changed) +
                         ". Test it on a card and update the record (tools/amd/README.md).")
    return record


def build_sources(build):
    """Ask Ninja for the worker's sources and return those that need a card."""
    def ninja(*args):
        return subprocess.run(["ninja", "-C", str(build), "-t", *args], check=True, capture_output=True, text=True).stdout
    inputs = ninja("inputs", WORKER).splitlines()
    objects = [name for name in inputs if name.endswith(".obj")]
    # Headers come from the compiler and follow each object's own line.
    lines = ninja("deps", *objects).splitlines()
    if sum("(VALID)" in line for line in lines) != len(objects):
        raise ValueError("Build the AMD worker first. Its header list is missing or out of date.")
    paths = inputs + [line.strip() for line in lines if line.startswith("    ")]
    # New source files can be compiled and qualified before they are staged.
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                           check=True, capture_output=True, text=True)
    tracked = set(files.stdout.splitlines())
    found = set()
    for path in paths:
        path = Path(path) if Path(path).is_absolute() else Path(build) / path
        path = path.resolve()
        if path.is_relative_to(ROOT):
            found.add(path.relative_to(ROOT).as_posix())
    return sorted(name for name in found & tracked if name.startswith(CARD))


def passed_tests(report):
    cases = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        passed = case.get("status") == "run" and case.find("failure") is None and case.find("skipped") is None
        cases[case.get("name")] = passed
    if missing := [name for name in GPU_TESTS if not cases.get(name)]:
        raise ValueError("These tests did not pass on a Radeon: " + ", ".join(missing))
    if failed := [name for name, passed in cases.items() if name.startswith("amd_") and not passed]:
        raise ValueError("These AMD tests failed or were skipped: " + ", ".join(failed))
    return sorted(name for name in cases if name.startswith("amd_"))


def record(build, results, card, target, driver):
    tests = passed_tests(results)
    models = {name: [(build / name).stat().st_size, digest((build / name).read_bytes(), name)] for name in MODELS}
    sources = {name: digest((ROOT / name).read_bytes(), name) for name in build_sources(build)}
    entry = dict(card=card, target=target, driver=driver, date=datetime.date.today().isoformat())
    new = dict(schema=1, cards=[entry], tests=tests, models=models, sources=sources, cmake=cmake_digest())
    # Another card can add its result while the worker stays the same.
    if RECORD.is_file():
        old = load()
        if all(old[key] == new[key] for key in ("models", "sources", "cmake")):
            new["cards"] = [row for row in old["cards"] if row["card"] != card] + [entry]
    RECORD.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8", newline="\n")
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="Fail if the AMD worker changed since its last test on a Radeon")
    save = actions.add_parser("record", help="Save a passing test on a Radeon")
    save.add_argument("--build", type=Path, required=True, help="The tested msvc-amd build folder")
    save.add_argument("--results", type=Path, required=True, help="JUnit report from ctest on the card")
    for name, example in (("card", "AMD Radeon RX 6400"), ("target", "gfx1034"), ("driver", "32.0.21013.9004")):
        save.add_argument("--" + name, required=True, help=f"For example {example}")
    args = parser.parse_args()
    try:
        if args.action == "record":
            data = record(args.build, args.results, args.card, args.target, args.driver)
        else:
            data = require_tested()
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    cards = ", ".join(row["card"] for row in data["cards"])
    print(f"The AMD worker matches the last test on {cards} ({len(data['sources'])} source files).")


if __name__ == "__main__":
    main()

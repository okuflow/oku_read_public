"""Build one Windows release package without starting an OCR worker or querying a GPU."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from build_msi import REPO_ROOT, STORAGE, amd, check_layout, local_output, release_architectures

PRESETS = {
    ("x64", "msi"): "msvc-hybrid",
    ("arm64", "msi"): "msvc-spark",
    ("x64", "zip"): "msvc-amd",
    ("arm64", "zip"): "msvc-arm64",
}


def configure(arch, kind, paths, build):
    preset = PRESETS[arch, kind]
    args = ["cmake", "--preset", preset, "-B", str(build), "-DOKUREAD_BUILD_TESTS=OFF",
            "-DOKUREAD_INSTALLED_LAYOUT=ON", f"-DOKUREAD_WORK_DIR={STORAGE.resolve().as_posix()}",
            f"-DPython3_EXECUTABLE={Path(sys.executable).as_posix()}"]
    if arch == "x64":
        args.append(f"-Dncnn_DIR={paths['ncnn'].as_posix()}")
    if kind == "msi":
        # Both cross builds need the selected toolkit, even on a machine with
        # a different system-wide CUDA installation. Never use "native" here.
        cuda = paths["cuda"].as_posix()
        targets = ";".join(release_architectures(spark=arch == "arm64"))
        args.extend(["-DOKUREAD_BUILD_INSTALLER=ON", f"-DCUDAToolkit_ROOT={cuda}",
                     f"-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc.exe",
                     f"-DCMAKE_CUDA_ARCHITECTURES={targets}",
                     f"-DOKUREAD_TENSORRT_DIR={paths['sdk'].as_posix()}"])
    return args


def verify_images(tool, worker, targets):
    """Inspect the linked worker, including the forward-compatible PTX image."""
    for option, suffix in (("--list-elf", "real"), ("--list-ptx", "virtual")):
        output = subprocess.check_output([tool, option, worker], text=True)
        actual = set(re.findall(r"\b(?:sm|compute)_(\d+)\b", output))
        required = {t.split("-")[0] for t in targets if t.endswith("-" + suffix)}
        if not required or not required.issubset(actual):
            raise ValueError(f"{worker.name}: expected {suffix} targets {sorted(required)}, got {sorted(actual)}")
        print(worker.name, suffix, sorted(actual), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("x64", "arm64"))
    parser.add_argument("--package", required=True, choices=("msi", "zip"))
    parser.add_argument("--inputs", type=Path, required=True, help="JSON paths for this target architecture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    arch, kind = args.arch, args.package
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = local_output(args.output)
    if output.exists():
        parser.error("Use a new package output directory")
    paths = {key: (args.inputs.resolve().parent / value).resolve()
             for key, value in json.loads(args.inputs.read_text(encoding="utf-8-sig")).items()}
    keys = ["crt", "crt-license", "model-license"]
    if arch == "x64":
        amd.require_tested()
        if "openmp" in paths:
            keys.append("openmp")
    if kind == "msi":
        keys.extend(("cuda", "sdk", "wix", "ui-extension", "trt-license", "dictionary"))
        if "pins" in paths:
            keys.append("pins")
    for key in keys + (["ncnn"] if arch == "x64" else []):
        if key not in paths or not paths[key].exists():
            parser.error(f"Missing input {key}")
    env = os.environ.copy()
    if kind == "msi":
        cuda = paths["cuda"]
        env["CUDA_PATH"] = str(cuda)
        env["PATH"] = os.pathsep.join((str(cuda / "bin/x64"), str(cuda / "bin"), env["PATH"]))
    # Keep the Ninja dependency database across releases. The four build
    # trees have different compiler, layout or backend settings.
    build = local_output(STORAGE / "build" / ("release-" + PRESETS[arch, kind]))
    subprocess.run(configure(arch, kind, paths, build), cwd=REPO_ROOT, env=env, check=True)
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    version = re.search(r"^CMAKE_PROJECT_VERSION:STATIC=(.+)$", cache, re.MULTILINE)[1]
    check_layout(cache, version, portable=kind == "zip", arch=arch)
    subprocess.run(["cmake", "--build", build, "--target", "oku_read_shipping", "--parallel", str(args.jobs)],
                   cwd=REPO_ROOT, env=env, check=True)
    if kind == "msi":
        targets = release_architectures(spark=arch == "arm64")
        verify_images(paths["cuda"] / "bin/cuobjdump.exe", build / "oku_read_worker.exe", targets)
    script = "build_msi.py" if kind == "msi" else "build_portable.py"
    command = [sys.executable, "-B", Path(__file__).with_name(script), "--arch", arch,
               "--version", version, "--build", build, "--output", output]
    for key in keys:
        command.extend(["--" + key, paths[key]])
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

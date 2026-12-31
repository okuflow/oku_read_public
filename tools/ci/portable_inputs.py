"""Fetch and verify build-only inputs for the portable Windows builds. No GPU is needed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

import zstandard

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/directml"))
from prepare import GRAPHS, PACKAGES  # noqa: E402
from stage_models import expected_assets, verify  # noqa: E402

NUGET = "https://api.nuget.org/v3-flatcontainer"
CONDA = "https://conda.anaconda.org/conda-forge"
PADDLE = "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/5cf92330404ea5860077b488557bdce2268e980e"


def fetch(url, path, sha256):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Downloading", path.name, flush=True)
        with urlopen(url, timeout=120) as response, path.open("xb") as output:
            shutil.copyfileobj(response, output, 1024 * 1024)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def unpack(package, output, names):
    # Only read the named binaries and notices. Never run package install scripts.
    wanted = set(names)
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(package) as archive:
        for name in archive.namelist():
            if not name.endswith(".tar.zst"):
                continue
            with archive.open(name) as entry, zstandard.ZstdDecompressor().stream_reader(entry) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as bundle:
                    for member in bundle:
                        if member.isfile() and member.name in wanted:
                            (output / Path(member.name).name).write_bytes(bundle.extractfile(member).read())
                            wanted.remove(member.name)
                            if not wanted:
                                return
    if wanted:
        raise ValueError(f"Missing files in {package}: {sorted(wanted)}")


def tools(work):
    downloads, host = work / "downloads", work / "host"
    for name, digest, files in (
        ("shaderc-2026.4-hef10606_1.conda", "d73088bb4b4fc388252d53c1aba4522891c131b7020815198776668e47616caa",
         ["glslc.exe", "shaderc.dll"]),
        ("spirv-tools-2026.4-h49e36cd_2.conda", "933e40fe9ca887a63ef742260f0ed801cda317354806504d864764a4ed9749e1",
         ["SPIRV-Tools.dll", "SPIRV-Tools-opt.dll"]),
        ("spirv-cross-1.4.363.0-h18f690b_1.conda", "919233b420236e56441579f7ed7a4d7ca0c2018236aeabf93dfe9ca8980de01b",
         ["spirv-cross.exe"]),
    ):
        package = fetch(f"{CONDA}/win-64/{name}", downloads / name, digest)
        unpack(package, host, ["Library/bin/" + file for file in files])

    name = "microsoft.direct3d.dxc.1.9.2609.5.nupkg"
    package = fetch(f"{NUGET}/microsoft.direct3d.dxc/1.9.2609.5/{name}", downloads / name,
                    "73cfa082245918c2cc1ec6740250eb7377e83a757b3b3a3e16e0d71535bfbfc3")
    with ZipFile(package) as archive:
        for binary in ("dxc.exe", "dxcompiler.dll", "dxil.dll"):
            (host / binary).write_bytes(archive.read("build/native/bin/x64/" + binary))

    # The ARM64 redist also contains x64 emulation files. Only stage native CRT imports.
    name = "vc14_runtime-14.44.35211-h8b6bdd8_46.conda"
    package = fetch(f"{CONDA}/win-arm64/{name}", downloads / name,
                    "7cff73a59582b24a7c71f8a3e4c1a1f4f98cd0e2407f705eb55297aeca241f84")
    unpack(package, work / "crt", ["info/licenses/LICENSE.RTF", "Library/bin/msvcp140.dll",
                                   "Library/bin/msvcp140_1.dll", "Library/bin/msvcp140_atomic_wait.dll",
                                   "Library/bin/vcruntime140.dll"])


def amd_compiler(work):
    # The LLVM project's own Windows installer has no AMDGPU backend. These
    # programs generate the same machine code as LLVM 21.1.8 on Linux.
    for name, digest, files in (
        ("clang-21-21.1.8-default_h60d8c9f_7.conda", "d3a9beb7a4808cf705493debea3de92569feb64f2179a6b31a1653ba8f2dfb62",
         ["clang-21.exe"]),
        ("lld-21.1.8-he13e66b_2.conda", "899e1e7e86f5df2e95a9bede6f79de7e2a4465c49bc68aca9fbc6893ef36db87",
         ["ld.lld.exe"]),
        ("llvm-tools-21.1.8-he5be12e_1.conda", "de8ea17ead9506c06136d1fc36f470df95fad2d39e8681e3e8d4ad0e6e2a909c",
         ["llvm-objdump.exe"]),
        ("zstd-1.5.7-h534d264_7.conda", "ca7daae4f218a11fab82cc2857f0ea518ec3f46acec60490485347a4c22c6b3e",
         ["zstd.dll"]),
        ("libzlib-1.3.2-hfd05255_3.conda", "0629c2cc0404d3bb29d6baa7b4ba62da80797015e86de050db81ea5a07050527",
         ["zlib.dll"]),
        ("libxml2-16-2.15.4-h8bf55de_2.conda", "1af34cd664a9c51875f6abc39b8cf51131f90572f704260a0c50e9e49c3e256d",
         ["libxml2.dll"]),
        ("libiconv-1.18-hc1393d2_3.conda", "35e04e3ddac7720fc7c550a1c9f998604299d6a7bd1f3ec9b2825d825061daa2",
         ["iconv.dll", "charset.dll"]),
    ):
        package = fetch(f"{CONDA}/win-64/{name}", work / "downloads" / name, digest)
        unpack(package, work / "host", ["Library/bin/" + file for file in files])


def dictionary(config):
    # Same pinned Paddle YAML subset and CTC blank/space order as tools/setup_local.py.
    entries = [""]
    for line in config.split("\n  character_dict:\n", 1)[1].splitlines():
        if not line.startswith("  - "):
            break
        value = line[4:]
        if value.startswith("'") and value.endswith("'"):
            value = value[1:-1].replace("''", "'")
        elif value.startswith('"'):
            value = json.loads(value)
        entries.append(value)
    entries.append(" ")
    data = bytearray(b"ORDICT01" + struct.pack("<I", len(entries)))
    for entry in entries:
        raw = entry.encode("utf-8")
        data.extend(struct.pack("<I", len(raw)) + raw)
    return data


def models(folder):
    pins = json.loads((ROOT / "third_party/okuflow/scripts/uct/pins.json").read_text(encoding="utf-8"))
    for task in GRAPHS:
        pin, = (p for p in pins["models"] if f"{p['kind']}/{p['tier']}" == task)
        url = f"https://huggingface.co/{pin['repository']}/resolve/{pin['revision']}"
        for name in (["inference.onnx", "inference.yml"] if task == "rec/medium" else ["inference.onnx"]):
            fetch(f"{url}/{name}", folder / task / name, pin["files"][name])
    rec = folder / "rec/medium"
    output = rec / "dictionary.bin"
    output.write_bytes(dictionary((rec / "inference.yml").read_text(encoding="utf-8")))
    verify(output, expected_assets()["models/rec/medium/dictionary.bin"])
    fetch(f"{PADDLE}/LICENSE", folder / "MODEL_LICENSES.txt",
          "3840c5c0c61c294264d2dd77b8777be6ddd90121ef4e0e64abcd22edea581d6e")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--amd", action="store_true", help="also fetch the compiler for the AMD kernels")
    args = parser.parse_args()
    work = args.work.resolve()
    tools(work)
    if args.amd:
        amd_compiler(work)
    models(work / "models")
    for name, version in (("microsoft.ml.onnxruntime.directml", "1.24.4"), ("microsoft.ai.directml", "1.15.4")):
        archive = fetch(f"{NUGET}/{name}/{version}/{name}.{version}.nupkg",
                        work / "deps/directml" / (name + ".zip"), PACKAGES[name])
        arm = work / "deps/directml-arm64" / archive.name
        arm.parent.mkdir(parents=True, exist_ok=True)
        if not arm.exists():
            arm.hardlink_to(archive)


if __name__ == "__main__":
    main()

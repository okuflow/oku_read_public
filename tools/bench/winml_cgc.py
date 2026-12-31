"""Offline setup and comparison for the experimental Windows ML CGC benchmark on x64."""

import argparse
from collections import Counter
import hashlib
import io
import json
import mmap
import re
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile

import compare_winml as bench
from accuracy_common import MODELS, WORK, digest, probe, provenance
from ocr_fixtures import local_file
from ocr_paired import ARMS, PairedError, utc
from stage_models import expected_assets, ordinary

WINML = "microsoft.windows.ai.machinelearning.2.9.42-experimental.nupkg"
D3D12 = "microsoft.direct3d.d3d12.1.620.1.nupkg"
PINS = {
    WINML: "00cdbb6bbd25a8aadf645fc59a182948a228d3dc55890bb14ff23faac4401a11",
    D3D12: "a8a494c3e5f687d9be0a465ec8248da70781ab689d888db8806b600422722be6",
}
DLLS = ("WinMLRuntimeCore.dll", "FoundryToolbox.dll", "cgc_ir.dll", "cgc_ref.dll", "dxcgc.dll",
        "DirectML.dll", "onnxruntime.dll", "Microsoft.Windows.AI.MachineLearning.dll", "WinMLTokenizer.dll")
SDK = WORK / "deps" / "winml-cgc-2.9.42"
EXE = "oku_read_winml_cgc_accuracy.exe"
SLOT_BYTES = 96 << 20  # kSlotBytes in winml_cgc_engine.cpp
STAGES = ("det-tiny", "det", "rec-small", "rec")


def package(folder, filename):
    path = folder / filename
    ordinary(path)
    payload = local_file(path, WORK, 160 << 20).read_bytes()
    if hashlib.sha256(payload).hexdigest() != PINS[filename]:
        raise PairedError(f"Unexpected package {filename}")
    return zipfile.ZipFile(io.BytesIO(payload))


def prepare_sdk(folder):
    """Extract build inputs only. No DLLs go in an application build directory."""
    with package(folder, WINML) as archive:
        files = [name for name in archive.namelist() if name.startswith("include/winml/") and name.endswith(".h")]
        files.append("lib/native/x64/WinMLRuntimeCore.lib")
        for name in files:
            path = SDK / name
            data = archive.read(name)
            if ordinary(path, destination=True):
                if path.read_bytes() != data:
                    raise PairedError(f"Unexpected SDK file {name}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    output.write(data)
    print(f"Windows ML build inputs in {SDK}")


def adapt_model(model, stem):
    """Lower only the patterns present in the four verified OkuRead graphs."""
    from onnx import helper

    graph = model.graph
    # The FP16 converter can put the input Cast after its consumers.
    pending = list(graph.node)
    ready = {v.name for v in (*graph.input, *graph.initializer)} | {""}
    del graph.node[:]
    while pending:
        index = next((i for i, n in enumerate(pending) if ready.issuperset(n.input)), None)
        if index is None:
            raise PairedError("Unresolved model dependency")
        node = pending.pop(index)
        graph.node.append(node)
        ready.update(node.output)

    constants = {v.name: v for v in graph.initializer}
    sources = {output: n for n in graph.node for output in n.output}
    uses = Counter(value for n in graph.node for value in n.input)
    pads = biases = 0
    keep = []
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("auto_pad") == b"SAME_UPPER":
            if (node.op_type not in ("Conv", "MaxPool") or attrs.get("kernel_shape") != [2, 2]
                    or attrs.get("strides") != [1, 1] or attrs.get("dilations", [1, 1]) != [1, 1]
                    or "pads" in attrs):
                raise PairedError("Unexpected SAME_UPPER operation")
            # A 2x2 stride-one kernel adds one cell on the bottom and right.
            node.attribute.remove(next(a for a in node.attribute if a.name == "auto_pad"))
            node.attribute.append(helper.make_attribute("pads", [0, 0, 1, 1]))
            pads += 1
        # CGC cannot lower the implicit squeeze of these broadcast biases.
        # The exact same channels fit the convolution's optional bias input.
        if node.op_type == "Add" and node.input[1] in constants:
            bias = constants[node.input[1]]
            if len(bias.dims) == 4:
                conv = sources[node.input[0]]
                channels = bias.dims[1]
                if (conv.op_type not in ("Conv", "ConvTranspose") or len(conv.input) != 2
                        or uses[node.input[0]] != 1 or uses[bias.name] != 1
                        or list(bias.dims) != [1, channels, 1, 1]):
                    raise PairedError("Unexpected convolution bias")
                bias.dims[:] = [channels]
                conv.input.append(bias.name)
                conv.output[0] = node.output[0]
                biases += 1
                continue
        keep.append(node)
    if pads != 3 or biases != {"det-tiny": 2, "det": 2, "rec-small": 54, "rec": 59}[stem]:
        raise PairedError("Unexpected model structure")
    del graph.node[:]
    graph.node.extend(keep)
    del graph.value_info[:]  # discard stale intermediate shapes
    return model


def stage(build, packages, folder, report):
    import onnx

    report["onnx"] = onnx.__version__
    pins = expected_assets("x64")
    report["model_sha256"] = dict(zip(MODELS, (pins[g][1] for g in bench.GRAPHS), strict=True))
    report["adapted_sha256"] = {}
    programs = {}
    for arm, exe in zip(ARMS, (bench.EXE, EXE), strict=True):
        environment = report["environment" if arm == "reference" else "candidate_environment"]
        programs[arm] = bench.stage_worker(build, build / exe, folder / arm, pins, environment["executable_sha256"])
    bench.stage_directml(build, programs["reference"].parent, pins)

    candidate = programs["candidate"].parent
    with package(packages, WINML) as winml, package(packages, D3D12) as d3d:
        for name in DLLS:
            (candidate / name).write_bytes(winml.read(f"runtimes/win-x64/native/{name}"))
        (candidate / "D3D12").mkdir()
        (candidate / "D3D12/D3D12Core.dll").write_bytes(d3d.read("build/native/bin/x64/D3D12Core.dll"))
    report["runtime_sha256"] = {
        a: {p.relative_to(exe.parent).as_posix(): digest(p) for p in exe.parent.rglob("*.dll")}
        for a, exe in programs.items()
    }
    models = candidate / "models/cgc"
    models.mkdir()
    for graph in bench.GRAPHS:
        source = candidate / graph
        model = adapt_model(onnx.load_model(source, load_external_data=False), source.stem)
        onnx.checker.check_model(model)
        output = models / source.name
        output.write_bytes(model.SerializeToString(deterministic=True))
        report["adapted_sha256"][source.stem] = digest(output)
    report["worker_sha256"] = {a: digest(p) for a, p in programs.items()}
    return programs


def stage_log(log):
    # Record placement and compilation even on failure. Never copy arbitrary
    # stderr or document text into a report.
    log.seek(0)
    records = []
    for line in log:
        if line.startswith(b'{"cgc":'):
            records.append(json.loads(line))
        elif line.startswith(b"error: Windows ML "):
            records.append({"error": line.decode("ascii", "replace").strip()[:180]})
    return records


def verify_stages(records, form):
    """Reject a wrong executable or missing evidence for a compiled graph."""
    current = None
    placed = False
    for entry in records:
        name = entry.get("cgc")
        shape = entry.get("shape")
        if name not in STAGES or not shape:
            raise PairedError("Invalid Windows ML stage diagnostics")
        if "compile_ms" in entry:
            if current and not placed:
                raise PairedError("Missing Windows ML placement")
            if entry.get("form") != form or entry.get("bytes", 0) < 1:
                raise PairedError("Unexpected Windows ML compiled program")
            current, placed = (name, shape), False
        else:
            # GPU implementations in WINML_STAGE_WORK_IMPLEMENTATION. The
            # native worker also checks full coverage and the adapter LUID.
            if (current != (name, shape) or entry.get("implementation") not in (2, 3, 4, 5, 6)
                    or entry.get("subgraphs", 0) < 1):
                raise PairedError("Invalid Windows ML placement")
            placed = True
    if not placed:
        raise PairedError("Missing Windows ML placement")


def program_pins(records, form, reused):
    """Only accept a program emitted by this run for exactly this shape."""
    verify_stages(records, form)
    pins = {}
    for row in records:
        if "compile_ms" not in row:
            continue
        name, shape = row["cgc"], row["shape"]
        if (name in pins or len(shape) != 3 or not all(type(x) is int and x > 0 for x in shape)
                or row["bytes"] > SLOT_BYTES or not re.fullmatch("[0-9a-f]{64}", row.get("program_sha256", ""))
                or row.get("reused") is not reused):
            raise PairedError("Expected one verified Windows ML program per model for this page")
        pins[name] = (tuple(shape), row["bytes"], row["program_sha256"])
    return pins


def candidate_options(rounds, *, form, sync, shared):
    env = {"OKUREAD_BENCH_WINML_FORM": form}
    if sync:
        env["OKUREAD_BENCH_WINML_SYNC"] = "1"
    if shared:
        env["OKUREAD_BENCH_WINML_SHARED"] = shared
        if rounds:
            env["OKUREAD_BENCH_WINML_REUSE"] = "1"
            pins = program_pins(rounds[0]["stages"], form, reused=False)
            for name, (shape, size, digest_hex) in pins.items():
                key = "_".join((name, *map(str, shape)))
                env["OKUREAD_BENCH_WINML_PIN_" + key] = digest_hex
                env["OKUREAD_BENCH_WINML_BYTES_" + key] = str(size)
    return env


def compare_page(args, report, programs, name, folder):
    with ExitStack() as stack:
        shared = None
        if args.reuse_programs:
            # One mapping per model keeps these programs in RAM just for this
            # comparison. There is no cache location to load from on disk.
            shared = "Local\\OkuRead.CGC." + uuid.uuid4().hex
            for model in STAGES:
                stack.enter_context(mmap.mmap(-1, SLOT_BYTES, tagname=shared + model))
        options = partial(candidate_options, form=args.form, sync=args.sync, shared=shared)
        bench.compare(report, programs, name, args.timing_runs, folder, case_index=args.case_index,
                      stage_log=stage_log, request_timeout=600, candidate_options=options)
        rounds = report["suites"][name]["rounds"]
        if shared:
            before = program_pins(rounds[0]["stages"], args.form, reused=False)
            after = program_pins(rounds[1]["stages"], args.form, reused=True)
            if before != after:
                raise PairedError("The worker did not reload the same compiled programs")
        else:
            for result in rounds:
                verify_stages(result["stages"], args.form)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=WORK / "deps/winml")
    parser.add_argument("--prepare-sdk", action="store_true", help="Stage headers and import library, then exit")
    parser.add_argument("--build", type=Path, default=WORK / "build/msvc-directml")
    parser.add_argument("--form", choices=("device", "durable"), default="device",
                        help="Device-targeted program or portable CGIR bytecode")
    parser.add_argument("--sync", action="store_true", help="Wait on the CPU after each inference")
    parser.add_argument("--reuse-programs", action="store_true",
                        help="Keep compiled programs in RAM for the second worker on one page per suite")
    parser.add_argument("--suite", nargs="+", default=["screens"], choices=bench.GENERATED)
    parser.add_argument("--case-index", type=int, help="Zero-based page in each selected generated suite")
    parser.add_argument("--timing-runs", type=int, default=0, help="Warm reads per page in each of two rounds")
    args = parser.parse_args()
    if args.prepare_sdk:
        prepare_sdk(args.packages)
        return
    if not 0 <= args.timing_runs <= 50 or (args.case_index is not None and args.case_index < 0):
        parser.error("Use 0 to 50 timing runs and a nonnegative page index")
    if args.reuse_programs and (args.case_index is None or not args.timing_runs):
        parser.error("--reuse-programs requires --case-index and at least one --timing-runs repeat")
    dest = WORK / "evidence" / ("winml-cgc-" + uuid.uuid4().hex)
    dest.mkdir(parents=True)
    print(f"Evidence in {dest}", flush=True)
    report = dict(benchmark="winml-cgc", started=utc(), complete=False, packages=PINS, arch="x64",
                  capture_used=False, images_saved=False, recognized_text_saved=False, case_index=args.case_index,
                  form=args.form, sync=args.sync, reuse_programs=args.reuse_programs,
                  repeats=args.timing_runs, suites={})
    try:
        reference = local_file(args.build / bench.EXE, WORK, 256 << 20)
        candidate = local_file(args.build / EXE, WORK, 256 << 20)
        report["environment"] = provenance(reference, gpu=False)
        report["candidate_environment"] = provenance(candidate, gpu=False)
        report["display_drivers"] = json.loads(probe(
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"))
        with tempfile.TemporaryDirectory(dir=WORK, prefix="winml-cgc-") as tmp:
            folder = Path(tmp)
            programs = stage(reference.parent, args.packages, folder, report)
            for name in dict.fromkeys(args.suite):
                compare_page(args, report, programs, name, folder)
                bench.save_report(dest, report)
        report["summary"] = bench.summarize(report["suites"].values(), args.timing_runs)
        print(json.dumps(report["summary"], indent=2))
        report["complete"] = True
    except Exception as error:
        report["failure"] = str(error) if isinstance(error, PairedError) else type(error).__name__
        raise SystemExit(f"CGC comparison failed ({report['failure']}). See the retained report.") from error
    finally:
        report["ended"] = utc()
        bench.save_report(dest, report)


if __name__ == "__main__":
    main()

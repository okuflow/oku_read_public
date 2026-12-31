"""Compare the shipped DirectML runtime with Windows ML's bundled DirectML, offline."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import uuid
import zipfile

from accuracy_cases import REFRESH_SIZES, suite
from accuracy_common import MODELS, NAMED_SUITES, ROOT, WORK, digest, probe, provenance
from accuracy_hard import require_user_cases
from ocr_accuracy import fixtures
from ocr_fixtures import local_file
from ocr_paired import ARMS, PairedError, paired_stats, run_round, utc

sys.path.insert(0, str(ROOT / "tools/directml"))
from stage_models import expected_assets, ordinary, verify

PACKAGE = "microsoft.windows.ai.machinelearning.2.6.93.nupkg"
PACKAGE_SHA256 = "219bd7862a617f63f95e598c1c7e3b7c21c1e0fa28bf54ff9e6484d72ff6eba6"
EXE = "oku_read_directml_accuracy.exe"
GRAPHS = tuple(f"models/directml/{name}.onnx" for name in ("det", "rec", "det-tiny", "rec-small"))
# Exclude the older challenges subset and the aggregate of the five stress sets.
GENERATED = ("core", "expanded", "screens", "desktop", "small-desktop", *REFRESH_SIZES,
             *(s for s in NAMED_SUITES if s not in ("user-hard", "challenges-83", "stress")))


def stage_worker(build, source, dest, pins, expected_sha256):
    """Install just the worker and its verified models in a new private directory."""
    dest.mkdir()
    ordinary(source)
    program = dest / source.name
    shutil.copyfile(source, program)
    if digest(program) != expected_sha256:
        raise PairedError("Benchmark executable changed during staging")
    for name in (*GRAPHS, "models/rec/medium/dictionary.bin"):
        ordinary(build / name)
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(build / name, dest / name)
        verify(dest / name, pins[name])
    return program


def stage_directml(build, dest, pins):
    for name in ("DirectML.dll", "onnxruntime.dll", "onnxruntime_providers_shared.dll"):
        ordinary(build / name)
        shutil.copyfile(build / name, dest / name)
        verify(dest / name, pins[name])


def stage(build, package, arch, folder, report, *, baseline=None, runtime=None):
    """Use clean directories so neither loader can pick up the other's DLLs."""
    if runtime != "directml":
        ordinary(package)
        archive = package.read_bytes()
        report["package_sha256"] = hashlib.sha256(archive).hexdigest()
        if report["package_sha256"] != PACKAGE_SHA256:
            raise PairedError("Unexpected Windows ML package")
    pins = expected_assets(arch)
    programs = {}
    report["model_sha256"] = dict(zip(MODELS, (pins[g][1] for g in GRAPHS), strict=True))
    report["runtime_sha256"] = {}
    for arm in ARMS:
        dest = folder / arm
        original = baseline is not None and arm == "reference"
        source = baseline if original else build / EXE
        identity = report["baseline_environment" if original else "environment"]
        programs[arm] = stage_worker(build, source, dest, pins, identity["executable_sha256"])
        if runtime == "directml" or (runtime is None and arm == "reference"):
            stage_directml(build, dest, pins)
        else:
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                for name in ("DirectML.dll", "onnxruntime.dll", "Microsoft.Windows.AI.MachineLearning.dll"):
                    (dest / name).write_bytes(z.read(f"runtimes/win-{arch}/native/{name}"))
        report["runtime_sha256"][arm] = {p.name: digest(p) for p in dest.glob("*.dll")}
    return programs


def measurements(log, count, report):
    log.seek(0)
    rows = [json.loads(line) for line in log if line.startswith((b'{"adapter_luid":', b'{"page":'))]
    if len(rows) != count + 1 or "adapter_luid" not in rows[0]:
        raise PairedError("Missing DirectML diagnostics. Rebuild the portable benchmark")
    device = {k: rows[0][k] for k in ("adapter_luid", "vendor_id", "device_id")}
    if report.setdefault("device", device) != device:
        raise PairedError("The workers used different graphics adapters")
    pages = rows[1:]
    if [p["page"] for p in pages] != list(range(count)) or any(p["different_repeats"] for p in pages):
        raise PairedError("Missing page or changed document during warm reads")
    return [{k: p[k] for k in ("cold_ms", "tiles", "crops", "resident_mib", "retained")} for p in pages]


def timed_pairs(data):
    # Drop both orders if either one did different work or lost its resident models.
    matched = []
    for index in range(data["frames"]):
        pairs = [r["pairs"][index] for r in data["rounds"]]
        pages = [r[a]["pages"][index] for r in data["rounds"] for a in ARMS]
        if (all(p["document_equal"] for p in pairs) and all(p["retained"] for p in pages)
                and len({(p["tiles"], p["crops"]) for p in pages}) == 1):
            matched.extend(pairs)
    return matched


def compare(report, programs, name, repeats, folder, *, case_index=None, stage_log=None, request_timeout=180,
            candidate_options=None):
    # The portable protocol reads every image afresh, even in a refresh sequence.
    cases = list(suite(name))
    if case_index is not None:
        if not 0 <= case_index < len(cases):
            raise PairedError(f"Page index out of range for {name}")
        cases = [cases[case_index]]
    payload, identity = fixtures(cases)
    data = report["suites"][name] = dict(corpus_sha256=identity, frames=len(cases), rounds=[], accuracy={})
    signatures = {}
    for i in range(2 if repeats else 1):
        with ExitStack() as stack:
            logs = {a: stack.enter_context(tempfile.TemporaryFile(dir=folder)) for a in ARMS}
            options = candidate_options(data["rounds"]) if candidate_options else None
            try:
                run_round(data, programs, cases, payload, i, repeats, refresh=False, reverse=False,
                          profile=False, identities=signatures, diagnostics=logs, request_timeout=request_timeout,
                          candidate_env=options)
            finally:
                if stage_log and data["rounds"]:
                    data["rounds"][-1]["stages"] = stage_log(logs["candidate"])
            if data["plans"] != report["model_sha256"]:
                raise PairedError("Worker loaded unexpected models")
            for arm, log in logs.items():
                result = data["rounds"][-1][arm]
                # The portable worker reports totals, not per-model launch counts.
                del result["engine_launches"]
                result["pages"] = measurements(log, len(cases), report)
    pairs = data["rounds"][0]["pairs"]
    data["changed"] = [p["index"] for p in pairs if not p["document_equal"]]
    timing = ""
    if repeats:
        matched = timed_pairs(data)
        timing = f", {len(matched)} matched pairs"
        if matched:
            stats = data["matched_document_timing"] = paired_stats(matched)
            timing += f", median speed ratio {stats['speedup']['median']:.3f}x"
    edits = [data["accuracy"][arm]["word_edits"] for arm in ARMS]
    print(f"{name} ({len(cases)} pages)  word edits {edits[0]} -> {edits[1]}, "
          f"{len(data['changed'])} changed documents{timing}", flush=True)


def summarize(suites, repeats):
    metrics = ("word_edits", "character_edits", "exact_text", "reference_words")
    summary = dict(frames=sum(s["frames"] for s in suites), changed=sum(len(s["changed"]) for s in suites))
    for arm in ARMS:
        summary[arm] = {k: sum(s["accuracy"][arm][k] for s in suites) for k in metrics}
    if repeats:
        matched = [pair for s in suites for pair in timed_pairs(s)]
        if matched:
            summary["matched_document_timing"] = paired_stats(matched)
    return summary


def save_report(dest, report):
    # Preserve completed suites if a later worker is interrupted. A partial
    # report always has complete=False and is never used as a finished run.
    pending = dest / "results.tmp"
    pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pending.replace(dest / "results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=WORK / "build/msvc-directml")
    parser.add_argument("--package", type=Path, default=WORK / "deps/winml" / PACKAGE)
    parser.add_argument("--baseline-exe", type=Path, help="Compare two workers using the same runtime")
    parser.add_argument("--worker-runtime", choices=("directml", "winml"),
                        help="Runtime for both workers when comparing builds")
    parser.add_argument("--arch", choices=("x64", "arm64"), default="x64")
    parser.add_argument("--suite", nargs="+", default=["desktop"], choices=(*GENERATED, "generated", "user-hard"))
    parser.add_argument("--timing-runs", type=int, default=0, help="Warm reads per page in each of two balanced rounds")
    args = parser.parse_args()
    if bool(args.baseline_exe) != bool(args.worker_runtime):
        parser.error("--baseline-exe and --worker-runtime must be used together")
    if not 0 <= args.timing_runs <= 50:
        parser.error("Use 0 to 50 timing runs")
    names = dict.fromkeys(s for n in args.suite for s in (GENERATED if n == "generated" else [n]))
    for name in names:
        require_user_cases(parser, name)
    dest = WORK / "evidence" / ("winml-" + uuid.uuid4().hex)
    dest.mkdir(parents=True)
    print(f"Evidence in {dest}", flush=True)
    report = dict(benchmark=f"{args.worker_runtime}-workers" if args.worker_runtime else "winml-directml",
                  started=utc(), complete=False, capture_used=False, images_saved=False,
                  recognized_text_saved=False, arch=args.arch, repeats=args.timing_runs, suites={})
    try:
        exe = local_file(args.build / EXE, WORK, 256 << 20)
        package = baseline = None
        if args.worker_runtime != "directml":
            report.update(expected_package=PACKAGE, expected_package_sha256=PACKAGE_SHA256)
            package = local_file(args.package, WORK, 64 << 20)
        if args.baseline_exe:
            baseline = local_file(args.baseline_exe, WORK, 256 << 20)
            # A saved reference binary need not have a CMake tree. Its
            # checkout and build flags may differ from the current worker.
            report["baseline_environment"] = {"executable_sha256": digest(baseline)}
        report["environment"] = provenance(exe, gpu=False)
        report["display_drivers"] = json.loads(probe(
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"))
        with tempfile.TemporaryDirectory(dir=WORK, prefix="winml-") as tmp:
            programs = stage(exe.parent, package, args.arch, Path(tmp), report,
                             baseline=baseline, runtime=args.worker_runtime)
            for name in names:
                compare(report, programs, name, args.timing_runs, Path(tmp))
                save_report(dest, report)
        report["summary"] = summarize(report["suites"].values(), args.timing_runs)
        print(json.dumps(report["summary"], indent=2))
        report["complete"] = True
    except Exception as error:
        report["failure"] = str(error) if isinstance(error, PairedError) else type(error).__name__
        raise SystemExit(f"Windows ML comparison failed ({report['failure']}). See the retained report.") from None
    finally:
        report["ended"] = utc()
        save_report(dest, report)


if __name__ == "__main__":
    main()

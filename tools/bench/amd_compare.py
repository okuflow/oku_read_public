r"""Compare trusted Windows HIP and portable accuracy workers on generated pages.

Example from the repo root, with both executables under OKUREAD_WORK_DIR

    python -B tools/bench/amd_compare.py --baseline .work/ref/oku_read_directml_accuracy.exe \
        --candidate .work/new/oku_read_amd_accuracy.exe --suite screens --timing-runs 5

Use --baseline-kind cpu, vulkan or amd for a CPU, ncnn or earlier HIP build.
Use --require-arch gfx1034 to require a particular HIP target. A local wrapper
may forward the four arguments, binary stdin/stdout and stderr to a private
Windows guest. Set WINDIR to a local directory with Fonts/segoeui.ttf and
Fonts/segoeuib.ttf for the screens suite. Supply guest provenance separately
with --machine-info. Reported launcher digests may be wrapper digests.

One worker process per page per arm keeps GPU memory use independent. The
first read includes any initial graph work. Setup and document times exclude
transport, fixture upload, capture and UI. Driver and OS caches are untouched.
In portable worker reports "crops" counts recognizer input rows. A row can
hold several labels. Current builds split the inputs by model, including
Tiny proposal tiles. Older portable totals can omit the proposal pass.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import uuid

import PIL

from accuracy_cases import suite
from accuracy_common import MODELS, ROOT, WORK, digest, latency

# The shared fixture modules resolve Windows fonts at import. A wrapper
# host can keep a local copy under the work directory.
if os.name != "nt":
    os.environ.setdefault("WINDIR", str(WORK / "windows"))

from ocr_accuracy import decode, fixtures
from ocr_fixtures import local_file
from ocr_metrics import rates
from ocr_paired import ARMS, HEADER, PairedError, order, paired_stats, utc


SUITES = ("screens", "desktop", "small-desktop", "core", "tables", "density",
          "recognition", "mixed-scale", "numeric", "colour")
HIP_ARCHES = tuple(f"gfx{n}" for n in (*range(1030, 1037), *range(1100, 1104),
                                      *range(1150, 1154), 1200, 1201))
SOURCES = ("det/medium", "rec/medium", "det/tiny", "rec/small")
STAGES = ("det_pre", "det_infer", "det_post", "rec_pre", "rec_infer", "rec_post", "total")
ADAPTER = ("vendor_id", "device_id", "adapter_luid")
IDENTITY = (*ADAPTER, "backend", "arch", "device", "driver", "hip_runtime", "fallback")
GPU_METRICS = ("local_mib", "nonlocal_mib", "peak_mib", "peak_local_mib", "peak_nonlocal_mib",
               "gpu_busy_percent", "warm_gpu_busy_percent")


def model_pins(kind):
    # HIP's model recipe identifies the verified, original ONNX sources.
    payload = json.loads((ROOT / "tools/directml/payload.json").read_text(encoding="utf-8"))
    if kind == "directml":
        paths = ["directml/" + name for name in ("det", "rec", "det-tiny", "rec-small")]
    else:
        paths = [name + "/inference" for name in SOURCES]
    pins = {key: payload["models/" + path + ".onnx"][1] for key, path in zip(MODELS, paths, strict=True)}
    if kind == "vulkan":
        # ORS2 reports ncnn binary hashes. Check the conversion source too.
        manifest = json.loads((ROOT / "installer/ncnn-manifest.json").read_text(encoding="utf-8"))
        for role, source in zip(MODELS, SOURCES, strict=True):
            if manifest[source]["source_onnx_sha256"] != pins[role]:
                raise PairedError("Vulkan conversion uses different model sources")
            pins[role] = manifest[source]["bin_sha256"]
    return pins


def machine_info(path):
    data = json.loads(local_file(path, WORK, 16384).read_text(encoding="utf-8-sig"))
    fields = {"os", "cpu", "driver", "build", "reference_sha256", "candidate_sha256", "revision"}
    if not isinstance(data, dict) or data.keys() - fields:
        raise PairedError("Unexpected machine metadata fields")
    for key, value in data.items():
        if (not isinstance(value, str) or not 0 < len(value) <= 512
                or key.endswith("_sha256") and not re.fullmatch("[a-fA-F0-9]{64}", value)):
            raise PairedError("Invalid machine metadata")
    return data


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def diagnostics(log, kind, size, require_arch=None):
    """Accept only the expected backend, hardware and one complete page."""
    records = [json.loads(line) for line in log.splitlines() if line.lstrip().startswith(b"{")]
    for row in records:
        if row.get("fallback", False) is not False or row.get("cpu_fallback", False) is not False:
            raise PairedError("Worker reported fallback")
        if "backend" in row and row["backend"] != ("hip" if kind == "amd" else kind):
            raise PairedError("Unexpected backend")
    devices = [r for r in records if "adapter_luid" in r or "arch" in r]
    if len(devices) != int(kind != "cpu"):
        raise PairedError("Unexpected or missing adapter diagnostics")
    device = {k: devices[0][k] for k in IDENTITY if k in devices[0]} if devices else {}
    if device:
        luid = device.get("adapter_luid")
        if (device.get("vendor_id") != 0x1002 or type(device.get("device_id")) is not int
                or not 0 < device["device_id"] < 0xffff
                or not isinstance(luid, list) or len(luid) != 2 or not any(luid)
                or not all(type(v) is int for v in luid)
                or not 0 <= luid[0] < 2**32 or not -(2**31) <= luid[1] < 2**31):
            raise PairedError("Expected a Radeon adapter and valid LUID")
        if any(type(device[k]) not in (str, int) or len(str(device[k])) > 256
               for k in ("device", "hip_runtime", "driver") if k in device):
            raise PairedError("Invalid device metadata")
    if kind == "amd":
        if device.get("backend") != "hip" or device.get("fallback") is not False:
            raise PairedError("Missing explicit HIP device or fallback status")
        # HIP may append target features such as :xnack- to the processor.
        arch = device.get("arch", "")
        if not isinstance(arch, str) or not re.fullmatch(r"gfx[0-9]{4}(?::(?:xnack|sramecc)[+-])*", arch):
            raise PairedError("Missing or malformed HIP architecture")
        processor = arch.partition(":")[0]
        if processor not in HIP_ARCHES or require_arch and processor != require_arch:
            raise PairedError("Unexpected HIP architecture")
    pages = [r for r in records if "page" in r]
    if len(pages) != 1 or pages[0]["page"] != 0 or (pages[0].get("width"), pages[0].get("height")) != size:
        raise PairedError("Worker did not measure the requested page")
    page = pages[0]
    if type(page.get("different_repeats")) is not int or page["different_repeats"] != 0:
        raise PairedError("Worker did not confirm stable warm documents")
    if kind == "amd" and (type(page.get("hip_kernels")) is not int or page["hip_kernels"] <= 0):
        raise PairedError("Missing native HIP kernel launches")
    counts = ("tiles", "crops", "tile_batches", "crop_batches", "resident_mib")
    if (any(type(page.get(k)) is not int or page[k] < 0 for k in counts)
            or not page["tiles"] or type(page.get("retained")) is not bool):
        raise PairedError("Invalid page counters")
    stages = page.get("last_ms")
    if not isinstance(stages, list) or len(stages) != len(STAGES) or not all(map(number, stages)):
        raise PairedError("Invalid last-read stage timings")
    if (not number(page.get("cold_ms")) or not page["cold_ms"]
            or "cold_document_ms" in page and (not number(page["cold_document_ms"])
                                               or page["cold_document_ms"] < page["cold_ms"])):
        raise PairedError("Invalid first-read timing")
    if "layout" in page and (kind != "amd" or page["layout"] not in
                             ("standard", "complex", "disagreement", "uncertain", "accepted")):
        raise PairedError("Invalid AMD layout decision")
    skipped = "uniform_tiles_skipped"
    if skipped in page and (kind != "amd" or type(page[skipped]) is not int or not 0 <= page[skipped] < 4096):
        raise PairedError(f"Invalid AMD {skipped} counter")
    keys = (*counts, "retained", "cold_ms", "cold_document_ms", "last_ms", "hip_kernels",
            "layout", skipped)
    result = {k: page[k] for k in keys if k in page}
    if "model_inputs" in page:
        values = page["model_inputs"]
        if (not isinstance(values, list) or len(values) != len(MODELS)
                or any(type(v) is not int or v < 0 for v in values)
                or sum(values[::2]) != page["tiles"] or sum(values[1::2]) != page["crops"]):
            raise PairedError("Invalid per-model input counters")
        result["model_inputs"] = dict(zip(MODELS, values, strict=True))
    for key in ("gpu_ms", *GPU_METRICS):
        if key in page:
            if not number(page[key]) or key.endswith("_percent") and page[key] > 100:
                raise PairedError("Invalid GPU measurement")
            result[key] = page[key]
    return device, result


def measure(program, kind, case, payload, repeats, timeout, result, report, arm):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("OKUREAD_TEST_", "OKUREAD_BENCH_"))}
    for key in ("OKUREAD_UI_IMAGES", "OKUREAD_OWNER_LATENCY_RUN", "OKUREAD_COMPACT_RETRIES"):
        env.pop(key, None)
    env["OKUREAD_WORK_DIR"] = str(WORK)
    command = [program, "extra", "fp16", str(repeats), "default"]
    worker = subprocess.run(command, cwd=program.parent, input=payload, capture_output=True, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=timeout)
    result["exit"] = worker.returncode
    if worker.returncode:
        raise PairedError("Accuracy worker failed")
    device, page = diagnostics(worker.stderr, kind, case.image.size, report["require_arch"])
    if device:
        adapter = {k: device[k] for k in ADAPTER}
        if report.setdefault("adapter", adapter) != adapter:
            raise PairedError("Different graphics adapters")
        if report["devices"].setdefault(arm, device) != device:
            raise PairedError("Device identity changed between runs")
        if kind == "amd":
            processor = device["arch"].partition(":")[0]
            if report.setdefault("hip_arch", processor) != processor:
                raise PairedError("Different HIP architectures")
    docs = []
    # The portable ORS2 fp16 marker is a protocol constant, including on
    # the FP32 CPU worker. It says nothing about internal arithmetic.
    data = decode(worker.stdout, [case], "extra", "fp16", repeats, docs)
    if data["plans"] != report["model_sha256"][arm]:
        raise PairedError("Unexpected model identities")
    # The portable RUN1 trailer counts total tiles and recognizer rows over
    # every read, while the page diagnostics contain only the final read.
    activity = data["engine_launches"]
    if any(v["replay"] for v in activity.values()):
        raise PairedError("Unexpected portable replay counters")
    totals = {name: activity[name]["plain"] for name in MODELS}
    tiles = totals["medium_detector"] + totals["tiny_detector"]
    crops = totals["medium_recognizer"] + totals["small_recognizer"]
    if tiles < repeats + 1 or docs[0] and crops < repeats + 1:
        raise PairedError("Incomplete inference activity counters")
    if "model_inputs" in page:
        if any(totals[k] < v or (not repeats and totals[k] != v) for k, v in page["model_inputs"].items()):
            raise PairedError("Inconsistent per-model input counters")
        if any(totals[k] != v * (repeats + 1) for k, v in page["model_inputs"].items()):
            result["varying_work"] = dict(total_inputs=totals)
    elif (tiles, crops) != (page["tiles"] * (repeats + 1), page["crops"] * (repeats + 1)):
        result["varying_work"] = dict(total_tiles=tiles, total_crops=crops)
    result.update(page, setup_ms=data["setup_ms"])
    if repeats:
        result["warm_ns"] = data["timing"]["cases"][case.name]["samples_ns"]
    # decode validated a single ORS2 record. Compare its verbatim UTF-16
    # as well as normalized text, keeping both only in memory. A change of
    # line breaks can affect reading order without changing the word score.
    raw = worker.stdout[HEADER + 28:-(16 * repeats + 68)]
    return (docs[0], raw), data["cases"][0]["counts"]


def summarize(pages, repeats):
    """Weight each page once for quality. Keep every timing observation."""
    summary = dict(pages=len(pages), changed=[], formatting_only=[], matched=[], excluded={})
    pairs = []
    same_document = []
    for page in pages:
        runs = page["rounds"]
        rows = [r[a] for r in runs for a in ARMS]
        reasons = []
        if not page["document_equal"]:
            summary["changed"].append(page["index"])
            reasons.append("document")
        elif not page["document_bytes_equal"]:
            summary["formatting_only"].append(page["index"])
            reasons.append("formatting")
        if any(p["reference_words"] and not p["output_words"] for p in page["counts"].values()):
            reasons.append("empty_read")
        if not all(p["retained"] for p in rows):
            reasons.append("retention")
        if not reasons:
            same_document.extend(runs)
        inputs = {tuple(p["model_inputs"][k] for k in MODELS) if "model_inputs" in p else None for p in rows}
        if (any("varying_work" in p for p in rows) or len({(p["tiles"], p["crops"]) for p in rows}) != 1
                or len(inputs) > 1):
            reasons.append("workload")
        if reasons:
            summary["excluded"][str(page["index"])] = reasons
        else:
            summary["matched"].append(page["index"])
            pairs.extend(runs)

    def ms(samples):
        return latency((round(t * 1e6) for t in samples), allow_zero=True)

    for arm in ARMS:
        counts = Counter()
        for page in pages:
            counts.update(page["counts"][arm])
        accuracy = rates(counts)
        rows = [r[arm] for page in pages for r in page["rounds"]]
        quality = ("reference_words", "output_words", "word_edits", "character_edits", "reference_characters",
                   "matched", "missing", "unexpected", "duplicates", "exact_text", "wer", "cer", "f1")
        stats = summary[arm] = dict(accuracy={k: accuracy[k] for k in quality},
                                    setup=ms(r["setup_ms"] for r in rows),
                                    cold_analysis=ms(r["cold_ms"] for r in rows),
                                    last_read_host={k: ms(r["last_ms"][i] for r in rows)
                                                    for i, k in enumerate(STAGES)})
        if all("cold_document_ms" in r for r in rows):
            stats["cold_document"] = ms(r["cold_document_ms"] for r in rows)
            stats["setup_plus_cold_document"] = ms(r["setup_ms"] + r["cold_document_ms"] for r in rows)
        if repeats:
            stats["warm_analysis"] = latency(a for r in rows for a, _ in r["warm_ns"])
            stats["warm_document"] = latency(d for r in rows for _, d in r["warm_ns"])
        if all("gpu_ms" in r for r in rows):
            stats["gpu"] = ms(r["gpu_ms"] for r in rows)
        if all("layout" in r for r in rows):
            stats["last_read_layout"] = dict(Counter(r["layout"] for r in rows))
        if all("model_inputs" in r for r in rows):
            stats["last_read_inputs"] = {k: sum(r["model_inputs"][k] for r in rows) for k in MODELS}
        if all("uniform_tiles_skipped" in r for r in rows):
            stats["uniform_tiles_skipped"] = sum(r["uniform_tiles_skipped"] for r in rows)
        for key in ("resident_mib", *GPU_METRICS):
            values = [r[key] for r in rows if key in r and (key != "resident_mib" or r[key])]
            if values:
                stats[key] = dict(samples=len(values), median=statistics.median(values), maximum=max(values))
    for label, cohort in (("same_document", same_document), ("matched", pairs)):
        if not cohort:
            continue
        if repeats:
            summary[label + "_warm_document"] = paired_stats([
                dict(first=r["first"], **{arm: [d for _, d in r[arm]["warm_ns"]] for arm in ARMS})
                for r in cohort])
        if all("cold_document_ms" in r[a] for r in cohort for a in ARMS):
            summary[label + "_setup_plus_cold_document"] = paired_stats([
                dict(first=r["first"], **{a: [round((r[a]["setup_ms"] + r[a]["cold_document_ms"]) * 1e6)]
                                            for a in ARMS}) for r in cohort])
    return summary


def save(dest, report):
    pending = dest / "results.tmp"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(dest / "results.json")


def compare(report, programs, cases, args, dest):
    for index, case in enumerate(cases):
        if args.case_index is not None and index != args.case_index:
            continue
        payload, identity = fixtures([case])
        page = dict(index=index, size=case.image.size, corpus_sha256=identity, rounds=[], counts={})
        report["pages"].append(page)
        documents = {}
        for i in range(args.rounds):
            arms = order(i, index)
            run = dict(first=arms[0], started=utc())
            page["rounds"].append(run)
            for arm in arms:
                run[arm] = {}
                doc, counts = measure(programs[arm], report["backends"][arm], case, payload,
                                      args.timing_runs, args.timeout, run[arm], report, arm)
                if documents.setdefault(arm, doc) != doc:
                    raise PairedError("Document changed across fresh processes")
                page["counts"][arm] = counts
                save(dest, report)
            run["ended"] = utc()
        page["document_equal"] = documents["candidate"][0] == documents["reference"][0]
        page["document_bytes_equal"] = documents["candidate"][1] == documents["reference"][1]
        save(dest, report)
        print(f"Page {index} {case.image.size}, equal normalized documents {page['document_equal']}", flush=True)
        if args.case_index is not None:
            break
    if not report["pages"]:
        raise PairedError("Page index out of range")
    report["summary"] = summarize(report["pages"], args.timing_runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-kind", choices=("cpu", "directml", "vulkan", "amd"), default="directml")
    parser.add_argument("--require-arch", choices=HIP_ARCHES, help="Require this HIP target on each native worker")
    parser.add_argument("--suite", choices=SUITES, default="screens")
    parser.add_argument("--case-index", type=int, help="Select one zero-based page")
    parser.add_argument("--rounds", type=int, default=2, help="Even number of balanced pairs per page")
    parser.add_argument("--timing-runs", type=int, default=5, help="Warm reads per process (0 to 50)")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per worker in seconds")
    parser.add_argument("--machine-info", type=Path,
                        help="Local JSON with os, cpu, driver, build, revision, reference_sha256, candidate_sha256")
    args = parser.parse_args()
    if (not 1 <= args.rounds <= 30 or args.rounds % 2 and (args.timing_runs or args.rounds != 1)
            or not 0 <= args.timing_runs <= 50 or args.timeout <= 0):
        parser.error("Use 2 to 30 even rounds (or one for accuracy only), 0 to 50 warm reads and a positive timeout")
    if args.case_index is not None and args.case_index < 0:
        parser.error("Use a nonnegative page index")
    dest = WORK / "evidence" / ("amd-compare-" + uuid.uuid4().hex)
    dest.mkdir(parents=True)
    print(f"Evidence in {dest}", flush=True)
    report = dict(schema=1, benchmark="amd-compare", complete=False, started=utc(), suite=args.suite,
                  capture_used=False, images_saved=False, recognized_text_saved=False, require_arch=args.require_arch,
                  rounds=args.rounds, timing_runs=args.timing_runs, devices={}, pages=[],
                  backends=dict(reference=args.baseline_kind, candidate="amd"),
                  harness=dict(os=platform.platform(), pillow=PIL.__version__, python=platform.python_version(),
                               sha256=digest(Path(__file__))),
                  scope="One fresh process per page, round and arm. Analysis to Read document excludes upload, "
                        "transport, capture and UI. Host stages sample only the last read. "
                        "Resident MiB is a post-read observation. P95 uses nearest rank. "
                        "same_document requires retained models and identical UTF-16. matched also "
                        "requires comparable and equal input counts. Legacy totals omit some proposals.")
    try:
        programs = dict(reference=local_file(args.baseline, WORK, 256 << 20),
                        candidate=local_file(args.candidate, WORK, 256 << 20))
        if args.machine_info:
            report["machine"] = machine_info(args.machine_info)
        report["model_sha256"] = {k: model_pins(v) for k, v in report["backends"].items()}
        report["launcher_sha256"] = {k: digest(p) for k, p in programs.items()}
        compare(report, programs, suite(args.suite), args, dest)
        if report["launcher_sha256"] != {k: digest(p) for k, p in programs.items()}:
            raise PairedError("Launcher changed during the comparison")
        report["complete"] = True
        print(json.dumps(report["summary"], indent=2))
    except Exception as error:
        report["failure"] = str(error) if isinstance(error, PairedError) else type(error).__name__
        raise SystemExit(f"AMD comparison failed ({report['failure']}). See the retained report.") from None
    finally:
        report["ended"] = utc()
        save(dest, report)


if __name__ == "__main__":
    main()

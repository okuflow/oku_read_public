"""Compare a trusted Windows network runner with the pinned FP32 ONNX models.

    python -B tools/bench/amd_numerics.py --runner .work/bin/amd-network.exe
    python -B tools/bench/amd_numerics.py --runner .work/bin/wrapper --thorough

The runner (or private wrapper) accepts MODEL N HEIGHT WIDTH [REPEATS].
Its stdin is contiguous little-endian FP32 NCHW and stdout is one FP32
probability tensor. Keep diagnostics on stderr. All files, including optional
--models and --output paths, must be under OKUREAD_WORK_DIR.

One generated batch per network and separate processes for each constituent
image test batch independence. --thorough adds shape boundaries, padding and
adversarial patterns. With OKUREAD_AMD_PROFILE set in the runner environment,
the report retains the batch profiles from the extra traced pass. These are
graph checks. They do not measure OCR latency or establish a word error rate.
--check-compact compares the worker's shortened rows and class scores against
the full-width HIP output. Combining it with --thorough also moves each
compact row through all four worker batch slots and checks exact equality.
Use --graph to check graph replay in the runner. --int8 selects the packed
projections that the worker uses for Medium recognition on RDNA 2.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import uuid

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image, ImageDraw, ImageFont

from accuracy_common import ROOT, WORK, digest
from ocr_fixtures import local_file


MODELS = {"det": "det/medium", "rec": "rec/medium", "det_tiny": "det/tiny", "rec_small": "rec/small"}
CLASSES = 18710
FLOAT = np.dtype("<f4")
# Regression ceilings for these fixed synthetic tensors only. FP16 storage,
# folded affine terms and the bounded GELU differ from the FP32 reference.
# Threshold decisions and CTC IDs are checked separately from error magnitude.
LIMITS = {"det": (.05, .0015), "det_tiny": (.21, .0015), "rec": (.015, .000001), "rec_small": (.015, .000001)}
# Eight-bit weights and rows move confidences more than FP16 storage does.
# Borderline steps can pass a character to a neighbour, so allow a few of them
# to change as long as the decoded text does not.
INT8_LIMITS = {"rec": (.15, .00001)}
INT8_STEPS = .02


def cases(detector, thorough):
    if detector:
        yield 96, 160, ("light", "dark")
        if thorough:
            yield 32, 32, ("edges",)
            yield 160, 96, ("noise", "white")
            yield 960, 960, ("light",)
    else:
        yield 48, 128, ("light", "dark")
        if thorough:
            yield 48, 8, ("edges",)
            yield 48, 256, ("padded", "noise", "white")
            yield 48, 512, ("dark",)
            yield 48, 1024, ("light",)


def fixture(detector, height, width, pattern):
    """BGR planes and normalization match src/cpu/kernels.cpp."""
    if pattern == "noise":
        rng = np.random.Generator(np.random.PCG64(12345))
        rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    else:
        dark = pattern == "dark"
        image = Image.new("RGB", (width, height), "#162a3d" if dark else "white")
        draw = ImageDraw.Draw(image)
        if pattern == "edges":
            draw.rectangle((0, 0, width - 1, height - 1), outline="#d01267")
            draw.line((0, height - 1, width - 1, 0), fill="#083cb2", width=2)
            draw.point((0, 0), fill="black")
        elif pattern != "white":
            font = ImageFont.load_default(size=23 if detector else 36)
            if detector:
                for y in range(8, height - 24, 40):
                    for x in range(4, width - 80, 164):
                        text = "Gate 53" if dark else "Read 27"
                        draw.text((x, y), text, font=font, anchor="lt", fill="#ffd580" if dark else "#192135")
            else:
                text = "Desk 4" if dark else "Read 7"
                if width >= 512:
                    text = "Open 12   Save 34   Next 56" if dark else "A12  B34  C56   " * 3
                draw.text((4, 24), text, anchor="lm", font=font, fill="#f1f8f9" if dark else "#131828")
        rgb = np.asarray(image)
    planes = np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1), dtype=FLOAT)
    if detector:
        planes /= 255
        planes -= np.array([.485, .456, .406], dtype=FLOAT)[:, None, None]
        planes /= np.array([.229, .224, .225], dtype=FLOAT)[:, None, None]
    else:
        planes /= 127.5
        planes -= 1
        if pattern == "padded":
            planes[:, :, width // 2:] = 0
    return planes


def source(models, model):
    name = MODELS[model] + "/inference.onnx"
    pins = json.loads((ROOT / "tools/directml/payload.json").read_text(encoding="utf-8"))
    size, sha = pins["models/" + name]
    raw = local_file(models / name, WORK, size).read_bytes()
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected source model for {model}")
    return raw, sha


def cpu_session(raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Unexpected reference provider")
    return session


def output_shape(detector, images):
    n, _, h, w = images.shape
    return (n, 1, h, w) if detector else (n, w // 8, CLASSES)


def diagnostics(log, repeats):
    """Check the HIP launch and guard reports from amd_inference.cpp."""
    lines = log.decode("utf-8", "replace").splitlines()
    devices = [m.groups() for line in lines if (m := re.fullmatch(
        r"device=(.{1,256}) arch=(gfx[0-9]{4}(?::(?:xnack|sramecc)[+-])*) hip=([1-9]\d*) arena=([1-9]\d*)", line))]
    counters = [int(m[1]) for line in lines if (m := re.fullmatch(r"launches=([1-9]\d*) guards=clean", line))]
    timings = [m.groups() for line in lines if (m := re.fullmatch(r"iteration=(\d+) ms=(\d+\.\d+)", line))]
    if len(devices) != 1 or len(counters) != 1 or counters[0] < repeats:
        raise ValueError("Missing HIP device, kernel launches or clean guards")
    if [int(i) for i, _ in timings] != list(range(repeats)) or not all(math.isfinite(float(v)) for _, v in timings):
        raise ValueError("Missing or invalid HIP iterations")
    name, arch, hip, arena = devices[0]
    return dict(device=dict(name=name, arch=arch, hip=int(hip)), arena_bytes=int(arena), launches=counters[0],
                guards="clean", iteration_ms=[float(v) for _, v in timings])


def profile(log):
    """Keep the extra traced pass separate from the regular iteration samples."""
    totals, layers = {}, []
    for line in log.splitlines():
        if not line.startswith(b"layer="):
            continue
        match = re.fullmatch(rb"layer=(\w+) h=(\d+) w=(\d+) c=(\d+) oc=(\d+) kh=(\d+) kw=(\d+) ms=(\d+\.\d+)", line)
        if not match or not math.isfinite(float(match[8])):
            raise ValueError("Invalid HIP layer measurement")
        name, ms = match[1].decode("ascii"), float(match[8])
        totals[name] = totals.get(name, 0.) + ms
        layers.append(dict(index=len(layers), kernel=name, ms=ms,
                           h=int(match[2]), w=int(match[3]), c=int(match[4]), oc=int(match[5]),
                           kh=int(match[6]), kw=int(match[7])))
    if layers:
        return dict(layers=len(layers), kernel_ms=totals, slowest=sorted(layers, key=lambda x: -x["ms"])[:8])


def candidate(args, model, images, shape, record, *options):
    n, _, h, w = images.shape
    command = [args.runner, model, str(n), str(h), str(w)]
    if args.repeats is not None:
        command.append(str(args.repeats))
    command.extend(options)
    if args.int8:
        command.append("--int8")
    if args.graph:
        command.append("--graph")
    payload = images.tobytes()
    record["input_sha256"] = hashlib.sha256(payload).hexdigest()
    try:
        worker = subprocess.run(command, input=payload, capture_output=True, timeout=args.timeout,
                                cwd=args.runner.parent, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        record["stderr"] = (error.stderr or b"")[-8192:].decode("utf-8", "replace")
        raise
    record.update(exit=worker.returncode, bytes=len(worker.stdout))
    try:
        if worker.returncode:
            raise ValueError(f"{model} runner exit {worker.returncode}")
        expected = math.prod(shape) * FLOAT.itemsize
        if len(worker.stdout) != expected:
            raise ValueError(f"Wrong {model} output length, expected {expected} bytes")
        record.update(diagnostics(worker.stderr, args.repeats or 1))
        if args.graph:
            graph = re.search(rb"graph_nodes=([1-9]\d*) capture_ms=(\d+\.\d+)", worker.stderr)
            if not graph or int(graph[1]) * (args.repeats or 1) != record["launches"]:
                raise ValueError("Missing HIP graph replay evidence")
            record.update(graph_nodes=int(graph[1]), capture_ms=float(graph[2]))
        if args.int8:
            packed = re.search(rb"^int8_projections=([1-9]\d*)\r?$", worker.stderr, re.M)
            if not packed:
                raise ValueError("Missing INT8 projections")
            record["int8_projections"] = int(packed[1])
        if "pattern" not in record and (trace := profile(worker.stderr)):
            record["profile"] = trace
    except ValueError:
        record["stderr"] = worker.stderr[-8192:].decode("utf-8", "replace")
        raise
    return np.frombuffer(worker.stdout, dtype=FLOAT).reshape(shape)


def decisions(reference, actual, threshold):
    # Both the proposal and postprocessing kernels use strict comparisons.
    a, b = reference > threshold, actual > threshold
    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return dict(reference=int(np.count_nonzero(a)), candidate=int(np.count_nonzero(b)),
                changed=union - intersection, iou=intersection / union if union else None)


def collapse(ids):
    # A blank separates adjacent repeats. ID zero is the CTC blank.
    return [value for i, value in enumerate(ids) if value and (not i or value != ids[i - 1])]


def recognition(reference, actual):
    a, b = reference.argmax(axis=-1), actual.argmax(axis=-1)
    ref, got = [list(map(collapse, x)) for x in (a, b)]
    peak_diff = np.abs(reference.max(axis=-1) - actual.max(axis=-1))
    return dict(steps=a.size, argmax_changed=int(np.count_nonzero(a != b)),
                nonblank_reference=int(np.count_nonzero(a)), nonblank_candidate=int(np.count_nonzero(b)),
                ctc_changed_rows=sum(x != y for x, y in zip(ref, got, strict=True)),
                reference_tokens=sum(map(len, ref)), candidate_tokens=sum(map(len, got)),
                max_confidence_error=float(peak_diff.max()), mean_confidence_error=float(peak_diff.mean()),
                max_space_error=float(np.abs(reference[..., -1] - actual[..., -1]).max()),
                max_row_sum_error=float(np.abs(actual.sum(axis=-1, dtype=np.float64) - 1).max()))


def difference(reference, actual):
    # FP64 subtraction also handles two finite FP32 extremes without overflow.
    delta = np.abs(np.subtract(reference, actual, dtype=np.float64))
    return dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                worst_index=list(map(int, np.unravel_index(delta.argmax(), delta.shape))))


def compare(reference, actual, detector):
    if reference.shape != actual.shape or reference.dtype != FLOAT or actual.dtype != FLOAT:
        raise ValueError("Unexpected tensor format")
    if not np.isfinite(reference).all():
        raise ValueError("Nonfinite CPU reference")
    result = dict(elements=actual.size, finite=int(np.isfinite(actual).sum()),
                  nan=int(np.isnan(actual).sum()), inf=int(np.isinf(actual).sum()))
    if result["finite"] != actual.size:
        return dict(result, valid=False)
    result.update(difference(reference, actual))
    invalid = int(np.count_nonzero((actual < 0) | (actual > 1.00001)))
    result.update(out_of_range=invalid, valid=not invalid)
    if detector:
        result["thresholds"] = {str(t): decisions(reference, actual, t) for t in (.1, .2)}
    elif not invalid:
        result["recognition"] = recognition(reference, actual)
        # FP32 softmax may round. A missing or corrupt row cannot pass.
        result["valid"] = result["recognition"]["max_row_sum_error"] <= .001
    return result


def batch_check(batched, single):
    changed = int(np.count_nonzero(batched.view("<u4") != single.view("<u4")))
    result = dict(bitwise_equal=not changed, changed=changed)
    if changed and np.isfinite(batched).all() and np.isfinite(single).all():
        result.update(difference(batched, single))
    return result


def within_limits(model, metrics, int8=False):
    if not metrics["valid"]:
        return False
    maximum, mean = (INT8_LIMITS if int8 else LIMITS)[model]
    if metrics["max_abs"] > maximum or metrics["mean_abs"] > mean:
        return False
    if model.startswith("rec"):
        steps = metrics["recognition"]
        return (steps["argmax_changed"] <= INT8_STEPS * steps["steps"] and steps["ctc_changed_rows"] == 0
                if int8 else steps["argmax_changed"] == 0)
    return all(row["changed"] <= .005 * metrics["elements"] for row in metrics["thresholds"].values())


def score_errors(reference, scores):
    if scores.shape != (*reference.shape[:2], 3) or not np.isfinite(scores).all():
        raise ValueError("Invalid compact scores")
    changed = int(np.count_nonzero(reference.argmax(axis=-1) != scores[:, :, 0]))
    winners = difference(reference.max(axis=-1), scores[:, :, 1])
    spaces = difference(reference[:, :, -1], scores[:, :, 2])
    return dict(changed=changed, winners=winners, spaces=spaces,
                valid=changed == 0 and max(winners["max_abs"], spaces["max_abs"]) <= .00001)


def rotate_slots(args, model, data, scores, options, case):
    # The last call can have three real rows. Compare that result to
    # every four-row slot while changing both the row and its neighbors.
    # Repeat one row to catch cross-slot writes within a single launch.
    rotations = case["rotations"] = []
    for shift in range(3):
        order = [(slot + shift) % 3 for slot in range(4)]
        row = dict(order=order)
        rotations.append(row)
        expected = scores[order]
        actual = candidate(args, model, data[order], expected.shape, row, *options, "--scores")
        if row["device"] != case["compact"]["device"]:
            raise ValueError("HIP device changed during the run")
        row["batch"] = batch_check(expected, actual)
    return all(row["batch"]["bitwise_equal"] for row in rotations)


def check_compact(args, model, width, case):
    # Exercise both sides of the support limit and the partial final step.
    valid = width - 144 if width < 1024 else width
    data = np.zeros((3, 3, 48, 1024), dtype=FLOAT)
    for i, pattern in enumerate(("noise", "dark", "edges")):
        data[i, :, :, :valid-i] = fixture(False, 48, valid-i, pattern)
    full = candidate(args, model, data, output_shape(False, data), case["full"])
    options = ()
    steps = 128
    if width < 1024:
        options = ("--restore-padding",)
        steps = (width - 128) // 8
        data = data[:, :, :, :width]
        case["restored"] = {}
        actual = candidate(args, model, data, (3, steps, CLASSES), case["restored"], *options)
        case["padding"] = batch_check(full[:, :steps], actual)
    case["compact"] = {}
    scores = candidate(args, model, data, (3, steps, 3), case["compact"], *options, "--scores")
    case["scores"] = score_errors(full[:, :steps], scores)
    case["valid"] = (case.get("padding", {}).get("bitwise_equal", True) and case["scores"]["valid"])
    if args.thorough:
        stable = rotate_slots(args, model, data, scores, options, case)
        case["valid"] = case["valid"] and stable
    print(f"{model} width={width} compact_valid={case['valid']} "
          f"winner_error={case['scores']['winners']['max_abs']} space_error={case['scores']['spaces']['max_abs']}",
          flush=True)


def run_case(args, model, session, case):
    detector = model.startswith("det")
    images = np.stack([fixture(detector, case["height"], case["width"], p) for p in case["patterns"]])

    def evaluate(data, row):
        shape = output_shape(detector, data)
        reference, = session.run(None, {session.get_inputs()[0].name: data})
        if reference.shape != shape or reference.dtype != FLOAT:
            raise ValueError("Unexpected reference output shape or precision")
        actual = candidate(args, model, data, shape, row)
        row["errors"] = compare(reference, actual, detector)
        row["errors"]["valid"] = within_limits(model, row["errors"], args.int8)
        return reference, actual

    batch = case["batch"] = {}
    reference, actual = evaluate(images, batch)
    valid = batch["errors"]["valid"]
    case["singles"] = []
    if len(images) > 1:
        for i, pattern in enumerate(case["patterns"]):
            row = dict(pattern=pattern)
            case["singles"].append(row)
            cpu, result = evaluate(images[i:i + 1], row)
            row["cpu_batch"] = batch_check(reference[i:i + 1], cpu)
            row["runner_batch"] = batch_check(actual[i:i + 1], result)
            valid &= row["errors"]["valid"] and row["runner_batch"]["bitwise_equal"]
    case["valid"] = valid
    metrics = batch["errors"]
    extra = ""
    if "recognition" in metrics:
        rec = metrics["recognition"]
        extra = f" argmax_changed={rec['argmax_changed']}/{rec['steps']} ctc_changed={rec['ctc_changed_rows']}"
    if "thresholds" in metrics:
        extra = " " + " ".join(f"changed>{t}={r['changed']}" for t, r in metrics["thresholds"].items())
    print(f"{model} {len(images)}x{case['height']}x{case['width']} valid={valid} "
          f"max_abs={metrics.get('max_abs')} mean_abs={metrics.get('mean_abs')}{extra}", flush=True)


def output_file(path):
    if (path.drive.startswith("\\\\") or ".." in path.parts or not path.absolute().is_relative_to(WORK)
            or not path.resolve().is_relative_to(WORK)):
        raise ValueError("Output must be under OKUREAD_WORK_DIR")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=WORK / "models")
    parser.add_argument("--model", choices=MODELS, help="Limit the run to one network")
    parser.add_argument("--repeats", type=int, help="Optional runner repeat count, one output tensor per call")
    parser.add_argument("--timeout", type=int, default=180, help="Per-process timeout in seconds")
    parser.add_argument("--output", type=Path, default=WORK / "evidence" / f"amd-numerics-{uuid.uuid4().hex}.json")
    parser.add_argument("--thorough", action="store_true")
    parser.add_argument("--check-compact", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--int8", action="store_true", help="check the packed projections on RDNA 2")
    args = parser.parse_args()
    if args.int8 and args.model not in INT8_LIMITS:
        parser.error("--int8 needs --model " + " or ".join(INT8_LIMITS))
    if args.timeout <= 0 or args.repeats is not None and not 1 <= args.repeats <= 1000:
        parser.error("Use a positive timeout and 1 to 1000 repeats")
    try:
        stream = output_file(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Evidence in {args.output}", flush=True)
    report = dict(schema=1, complete=False, started=datetime.now(timezone.utc).isoformat(),
                  onnxruntime=ort.__version__, numpy=np.__version__, pillow=PIL.__version__,
                  provider="CPUExecutionProvider", repeats=args.repeats, thorough=args.thorough,
                  scope="Generated network outputs only. Check tensor errors, detector threshold flips <= 0.5%, "
                        "unchanged recognizer argmax, valid probabilities and bitwise worker batch consistency.",
                  limits=INT8_LIMITS if args.int8 else LIMITS, int8=args.int8, graph=args.graph, sources={}, cases=[], compact=[])

    def save():
        stream.seek(0)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.truncate()
        stream.flush()

    with stream:
        try:
            if ort.__version__ != "1.24.4":
                raise ValueError("Use ONNX Runtime 1.24.4 for the reference")
            ort.disable_telemetry_events()
            args.runner = local_file(args.runner, WORK, 256 << 20)
            report.update(launcher_sha256=digest(args.runner), harness_sha256=digest(Path(__file__)))
            for model in ([args.model] if args.model else MODELS):
                raw, sha = source(args.models, model)
                report["sources"][model] = sha
                session = cpu_session(raw)
                del raw
                for height, width, patterns in cases(model.startswith("det"), args.thorough):
                    case = dict(model=model, height=height, width=width, patterns=patterns)
                    report["cases"].append(case)
                    run_case(args, model, session, case)
                    for row in (case["batch"], *case["singles"]):
                        if report.setdefault("device", row["device"]) != row["device"]:
                            raise ValueError("HIP device changed during the run")
                    save()
                del session
                if args.check_compact and model.startswith("rec"):
                    widths = range(192, 1025, 32) if args.thorough else (192, 256, 384, 512, 640, 768, 896, 992, 1024)
                    for width in widths:
                        case = dict(model=model, width=width, full={})
                        report["compact"].append(case)
                        check_compact(args, model, width, case)
                        for key in ("full", "restored", "compact"):
                            if key in case and case[key]["device"] != report["device"]:
                                raise ValueError("HIP device changed during the run")
                        save()
            if digest(args.runner) != report["launcher_sha256"]:
                raise ValueError("Launcher changed during the run")
            report["valid"] = all(case["valid"] for case in report["cases"] + report["compact"])
            report["complete"] = True
        except Exception as error:
            report["failure"] = str(error) if isinstance(error, ValueError) else type(error).__name__
            raise SystemExit(f"Comparison failed ({report['failure']}). See retained report.") from None
        finally:
            report["ended"] = datetime.now(timezone.utc).isoformat()
            save()
    if not report["valid"]:
        raise SystemExit("Invalid probabilities, accuracy drift or batch differences. See retained report.")


if __name__ == "__main__":
    main()

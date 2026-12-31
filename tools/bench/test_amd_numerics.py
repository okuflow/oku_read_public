"""Generated tensors and simulated runner replies. No models, GPU or desktop required."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import amd_numerics as bench


def log(repeats=1, arch="gfx1034"):
    return (f"device=AMD Test Device arch={arch} hip=70100000 arena=12800\r\n"
            + "".join(f"iteration={i} ms=2.50000\r\n" for i in range(repeats))
            + f"launches={125 * repeats} guards=clean\r\n").encode()


class Tensors(unittest.TestCase):
    def test_compact_scores_check_ties_space_and_normalization(self):
        ref = np.array([[[.45, .45, .1], [.5, .1, .4]]], dtype=bench.FLOAT)
        scores = np.array([[[0, .45, .1], [0, .5, .4]]], dtype=bench.FLOAT)
        self.assertTrue(bench.score_errors(ref, scores)["valid"])
        for index, new in ((0, 1), (1, .42), (2, .09)):
            changed = scores.copy()
            changed[0, 0, index] = new
            self.assertFalse(bench.score_errors(ref, changed)["valid"])
        with self.assertRaisesRegex(ValueError, "compact"):
            bench.score_errors(ref, scores[:, :, :2])
        scores[0, 1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "compact"):
            bench.score_errors(ref, scores)

    def test_limits_check_thresholds_and_class_decisions(self):
        ref = np.full(512, .1, dtype=bench.FLOAT)
        same = bench.compare(ref, ref, True)
        self.assertTrue(bench.within_limits("det", same))
        self.assertFalse(bench.within_limits("det", dict(same, max_abs=.06)))
        # The wider INT8 range never relaxes the default.
        self.assertEqual(set(bench.INT8_LIMITS), {"rec"})
        # A character may move to the next step, but never change.
        steps = np.zeros((1, 100, 3), dtype=bench.FLOAT)
        steps[0, :, 0], steps[0, 40, :2] = 1, (.45, .55)
        moved, lost = steps.copy(), steps.copy()
        moved[0, 41, :2] = .49, .51
        steps[0, 41, :2] = .51, .49
        lost[0, 40, :2] = .55, .45
        near = dict(max_abs=.1, mean_abs=.000001)
        for changed, expected in ((moved, True), (lost, False)):
            metrics = dict(bench.compare(steps, changed, False), **near)
            self.assertEqual(bench.within_limits("rec", metrics, int8=True), expected)
            self.assertFalse(bench.within_limits("rec", metrics))
        self.assertFalse(bench.within_limits("det_tiny", dict(same, mean_abs=.002)))
        perturbed = bench.compare(ref, ref + .00001, True)
        self.assertFalse(bench.within_limits("det", perturbed))
        a = np.array([[[.5, .5, 0]]], dtype=bench.FLOAT)
        b = np.array([[[.49999994, .50000006, 0]]], dtype=bench.FLOAT)
        self.assertFalse(bench.within_limits("rec", bench.compare(a, b, False)))

    def test_shapes_and_patterns(self):
        for detection in (True, False):
            fast = list(bench.cases(detection, False))
            cases = list(bench.cases(detection, True))
            self.assertEqual(fast, cases[:1])
            self.assertEqual(len(fast[0][2]), 2)
            for h, w, patterns in cases:
                self.assertTrue(1 <= len(patterns) <= (2 if detection else 16))
                if detection:
                    self.assertTrue(all(32 <= v <= 960 and v % 32 == 0 for v in (h, w)))
                else:
                    self.assertTrue(h == 48 and 8 <= w <= 1024 and w % 8 == 0)
                images = np.stack([bench.fixture(detection, h, w, p) for p in patterns])
                self.assertTrue(images.flags.c_contiguous)
                self.assertEqual(images.dtype, np.dtype("<f4"))
                self.assertEqual(images.shape, (len(patterns), 3, h, w))
                self.assertEqual(bench.output_shape(detection, images),
                                 (len(patterns), 1, h, w) if detection else (len(patterns), w // 8, 18710))
                self.assertEqual(len({i.tobytes() for i in images}), len(patterns))

    def test_pixel_normalization_and_neutral_padding(self):
        edges = bench.fixture(True, 32, 32, "edges")
        # The top edge was painted RGB #d01267. The worker consumes BGR.
        expected = (np.array([0x67, 0x12, 0xd0]) / 255 - [.485, .456, .406]) / [.229, .224, .225]
        np.testing.assert_allclose(edges[:, 0, 1], expected, atol=1e-6)
        padded = bench.fixture(False, 48, 256, "padded")
        self.assertTrue((padded[:, :, :128] == 1).any())
        self.assertFalse(padded[:, :, 128:].any())
        a = bench.fixture(False, 48, 256, "noise")
        self.assertTrue(np.array_equal(a, bench.fixture(False, 48, 256, "noise")))
        self.assertEqual((a.min(), a.max()), (-1, 1))

    def test_strict_thresholds_and_empty_masks(self):
        reference = np.array([0, .1, .2, .25, .75], dtype=bench.FLOAT)
        candidate = np.array([0, .11, .19, .2, .75], dtype=bench.FLOAT)
        errors = bench.compare(reference, candidate, True)
        self.assertAlmostEqual(errors["max_abs"], .05)
        self.assertAlmostEqual(errors["mean_abs"], .014)
        self.assertEqual(errors["worst_index"], [3])
        self.assertEqual(errors["thresholds"]["0.1"], dict(reference=3, candidate=4, changed=1, iou=.75))
        self.assertEqual(errors["thresholds"]["0.2"], dict(reference=2, candidate=1, changed=1, iou=.5))
        self.assertIsNone(bench.decisions(reference, reference, .8)["iou"])

    def test_ctc_separates_timing_from_changed_tokens(self):
        eye = np.eye(4, dtype=bench.FLOAT)
        a = eye[[[0, 1, 1, 0, 1], [2, 2, 0, 2, 0]]]
        b = eye[[[1, 1, 0, 0, 1], [2, 2, 0, 3, 0]]]
        rec = bench.compare(a, b, False)["recognition"]
        self.assertEqual((rec["steps"], rec["argmax_changed"], rec["ctc_changed_rows"]), (10, 3, 1))
        self.assertEqual((rec["reference_tokens"], rec["candidate_tokens"]), (4, 4))
        self.assertEqual((rec["max_space_error"], rec["max_confidence_error"]), (1, 0))
        self.assertEqual(bench.collapse([1, 1, 0, 1, 0, 2, 2]), [1, 1, 2])

    def test_nonfinite_out_of_range_and_corrupt_softmax(self):
        a = np.array([[[0, 0, 0, 1]]], dtype=bench.FLOAT)
        bad = np.array([[[np.inf, 0, -np.inf, np.nan]]], dtype=bench.FLOAT)
        result = bench.compare(a, bad, False)
        self.assertFalse(result["valid"])
        self.assertEqual((result["finite"], result["inf"], result["nan"]), (1, 2, 1))
        self.assertNotIn("recognition", result)
        json.dumps(result, allow_nan=False)
        self.assertFalse(bench.compare(a, a * 0, False)["valid"])
        self.assertFalse(bench.compare(a, a * -1, True)["valid"])
        self.assertFalse(bench.compare(a, a * 2, True)["valid"])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            bench.compare(bad, a, True)
        with self.assertRaisesRegex(ValueError, "format"):
            bench.compare(a, a.astype(np.float64), True)

    def test_bitwise_batch_identity_includes_signed_zero(self):
        a = np.array([0, 0, 1], dtype=bench.FLOAT)
        self.assertTrue(bench.batch_check(a, a)["bitwise_equal"])
        b = a.copy()
        b[0] = -0.
        result = bench.batch_check(a, b)
        self.assertEqual((result["bitwise_equal"], result["changed"], result["max_abs"]), (False, 1, 0))

    def test_compact_rotation_checks_every_slot_and_device(self):
        # The mock encodes the index of the source row in its input.
        data = np.broadcast_to(np.arange(3, dtype=bench.FLOAT)[:, None, None, None], (3, 3, 48, 192))
        scores = np.arange(3 * 8 * 3, dtype=bench.FLOAT).reshape(3, 8, 3)

        def rotate(mode):
            case = dict(compact=dict(device="same"))

            def evaluate(args, model, batch, shape, record, *options):
                self.assertEqual(options, ("--restore-padding", "--scores"))
                self.assertEqual(shape, (4, 8, 3))
                result = scores[batch[:, 0, 0, 0].astype(int)]
                record["device"] = "other" if mode == "device" else "same"
                if mode == "drift" and result[0, 0, 0] == scores[2, 0, 0]:
                    result[3, 1, 2] = np.nextafter(result[3, 1, 2], np.float32(0))
                return result

            with patch.object(bench, "candidate", side_effect=evaluate):
                valid = bench.rotate_slots(None, "rec_small", data, scores, ("--restore-padding",), case)
            return valid, case["rotations"]

        valid, rows = rotate("ok")
        self.assertTrue(valid)
        for slot in range(4):
            self.assertEqual(sorted(row["order"][slot] for row in rows), [0, 1, 2])
        valid, rows = rotate("drift")
        self.assertFalse(valid)
        self.assertEqual([row["batch"]["changed"] for row in rows], [0, 0, 1])
        with self.assertRaisesRegex(ValueError, "device changed"):
            rotate("device")


class Protocol(unittest.TestCase):
    def setUp(self):
        bench.WORK.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=bench.WORK)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.object(bench, "WORK", self.root))
        self.runner = self.root / "runner"
        self.runner.write_bytes(b"placeholder")
        self.output = self.root / "results.json"

    def test_source_verification_before_loading(self):
        raw = b"synthetic"
        sha = hashlib.sha256(raw).hexdigest()
        path = self.root / "models/rec/medium/inference.onnx"
        path.parent.mkdir(parents=True)
        pins = self.root / "tools/directml/payload.json"
        pins.parent.mkdir(parents=True)
        pins.write_text(json.dumps({"models/rec/medium/inference.onnx": [len(raw), sha]}), encoding="utf-8")
        with patch.object(bench, "ROOT", self.root):
            path.write_bytes(raw)
            self.assertEqual(bench.source(self.root / "models", "rec"), (raw, sha))
            for changed in (raw[::-1], raw + b"!", raw[:-1]):
                path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    bench.source(self.root / "models", "rec")

    def test_private_output_never_overwrites_or_escapes(self):
        with bench.output_file(self.output) as stream:
            stream.write("earlier evidence")
        with self.assertRaises(FileExistsError):
            bench.output_file(self.output)
        self.assertEqual(self.output.read_text(), "earlier evidence")
        for path in (self.root.parent / "escape.json", self.root / ".." / "escape.json"):
            with self.assertRaises(ValueError):
                bench.output_file(path)

    def test_diagnostics_require_complete_timing_launches_and_guards(self):
        data = log(2, "gfx1151:xnack-")
        result = bench.diagnostics(data, 2)
        self.assertEqual(result["device"]["arch"], "gfx1151:xnack-")
        self.assertEqual(result["iteration_ms"], [2.5, 2.5])
        for changed in (data * 2, b"", data.replace(b"clean", b"corrupt"), data.replace(b"=250", b"=0"),
                        data.replace(b"iteration=1", b"iteration=0"), data.replace(b"2.50000", b"nan")):
            with self.assertRaises(ValueError):
                bench.diagnostics(changed, 2)

    def test_profile_is_separate_from_regular_iterations(self):
        slow = b"layer=convolve h=96 w=160 c=4 oc=48 kh=3 kw=3 ms=1.20000\r\n"
        fast = b"layer=norm h=1 w=32 c=128 oc=128 kh=1 kw=1 ms=0.05000\r\n"
        data = log(2) + fast + slow * 2
        self.assertEqual(bench.diagnostics(data, 2), bench.diagnostics(log(2), 2))
        self.assertIsNone(bench.profile(log(2)))
        trace = bench.profile(data)
        self.assertEqual(trace["layers"], 3)
        self.assertEqual(trace["kernel_ms"], {"convolve": 2.4, "norm": .05})
        self.assertEqual([r["index"] for r in trace["slowest"]], [1, 2, 0])
        self.assertEqual(trace["slowest"][0]["w"], 160)
        with self.assertRaisesRegex(ValueError, "layer"):
            bench.profile(data.replace(b"1.20000", b"nan"))

    def invoke(self, mode="ok", *options, error=None):
        def detect(images):
            return (images[:, :1] + 3) / 6

        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="x")],
                                  run=lambda _, inputs: [detect(inputs["x"])])

        def run(command, **kwargs):
            _, name, n, h, w, *extra = command
            self.assertEqual(name, "det")
            shape = (int(n), 3, int(h), int(w))
            out = detect(np.frombuffer(kwargs["input"], dtype="<f4").reshape(shape))
            stderr = log(int(extra[0]) if extra else 1)
            if mode == "drift" and n == "1":
                out[0, 0, 0, 0] = np.nextafter(out[0, 0, 0, 0], np.float32(1))
            if mode == "device" and n == "1":
                stderr = log(1, "gfx1201")
            if mode == "failed":
                return subprocess.CompletedProcess(command, 23, b"", b"worker failure")
            if mode == "timeout":
                raise subprocess.TimeoutExpired(command, 1, stderr=b"partial")
            payload = out.tobytes()
            if mode == "short":
                payload = payload[:-1]
            if mode == "long":
                payload += b"!"
            return subprocess.CompletedProcess(command, 0, payload, stderr)

        args = ["prog", "--runner", str(self.runner), "--output", str(self.output), "--model", "det", *options]
        with (patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()),
              patch.object(bench, "source", return_value=(b"raw", "0" * 64)),
              patch.object(bench, "cpu_session", return_value=session),
              patch.object(bench.ort, "disable_telemetry_events"),
              patch.object(subprocess, "run", side_effect=run) as runner):
            if error:
                with self.assertRaisesRegex(SystemExit, error):
                    bench.main()
            else:
                bench.main()
        return json.loads(self.output.read_text(encoding="utf-8")), runner.call_args_list

    def test_binary_pipe_matches_batch_rows_and_forwards_repeats(self):
        report, calls = self.invoke("ok", "--repeats", "3", "--timeout", "60")
        self.assertTrue(report["complete"] and report["valid"])
        self.assertEqual([c.args[0] for c in calls],
                         [[self.runner, "det", n, "96", "160", "3"] for n in ("2", "1", "1")])
        self.assertEqual(calls[0].kwargs["input"], calls[1].kwargs["input"] + calls[2].kwargs["input"])
        self.assertEqual(calls[0].kwargs["timeout"], 60)
        self.assertEqual(report["cases"][0]["batch"]["errors"]["max_abs"], 0)
        self.assertTrue(all(r["runner_batch"]["bitwise_equal"] for r in report["cases"][0]["singles"]))

    def test_one_ulp_of_batch_drift_sets_a_failure(self):
        report, calls = self.invoke("drift", error="batch differences")
        self.assertTrue(report["complete"])
        self.assertFalse(report["valid"])
        self.assertEqual(len(calls[0].args[0]), 5)
        for row in report["cases"][0]["singles"]:
            self.assertTrue(row["cpu_batch"]["bitwise_equal"])
            self.assertEqual(row["runner_batch"]["changed"], 1)

    def test_rejects_mismatched_devices(self):
        report, _ = self.invoke("device", error="device changed")
        self.assertFalse(report["complete"])

    def test_runner_errors_are_retained_without_retry(self):
        for mode, error in (("short", "output length"), ("long", "output length"),
                            ("failed", "runner exit 23"), ("timeout", "TimeoutExpired")):
            self.output = self.root / f"{mode}.json"
            report, calls = self.invoke(mode, error=error)
            self.assertEqual(len(calls), 1)
            self.assertFalse(report["complete"])
            self.assertTrue(report["cases"][0]["batch"]["stderr"])


if __name__ == "__main__":
    unittest.main()

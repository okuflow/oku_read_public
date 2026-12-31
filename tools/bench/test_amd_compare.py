"""Generated, window-free checks of the AMD comparison. No accelerator required."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import amd_compare as bench
from ocr_fixtures import Case


DEVICE = dict(adapter_luid=[123, -1], vendor_id=0x1002, device_id=0x743f)
HIP = dict(DEVICE, backend="hip", fallback=False, arch="gfx1034", hip_runtime=70100000)
PAGE = dict(page=0, width=40, height=16, different_repeats=0, cold_ms=21, cold_document_ms=23,
            tiles=2, crops=4, tile_batches=1, crop_batches=1, resident_mib=800, retained=True,
            last_ms=[1.0, 2.0, 0.4, 0.5, 1.0, 0.1, 5.5])
TEXT = "Generated document"


def log(*rows):
    return b"worker preamble\r\n" + b"\r\n".join(json.dumps(row).encode() for row in rows)


def response(kind, repeats=2, text=TEXT, *, page=None, device=None, totals=None):
    pins = b"".join(p.encode() for p in bench.model_pins(kind).values())
    doc = ("Monitor 1\n" + text).encode("utf-16-le")
    header = b"ORS2" + struct.pack("<I", 1) + pins + struct.pack("<4BIQ", 2, 2, 2, 2, repeats, 10_000_000)
    record = struct.pack("<7I", 0, 2, 0, 2, 1, 0, len(doc) // 2) + doc
    unit = 1_000_000 if kind == "amd" else 2_000_000
    samples = b"".join(struct.pack("<2Q", (5 + i) * unit, (6 + i) * unit) for i in range(repeats))
    totals = totals or (2 * (repeats + 1), 4 * (repeats + 1), 0, 0)
    runs = b"RUN1" + b"".join(struct.pack("<2Q", count, 0) for count in totals)
    if kind == "amd":
        stderr = log(device or HIP, page or dict(PAGE, hip_kernels=7, gpu_ms=3, peak_mib=900))
    elif kind in ("directml", "vulkan"):
        stderr = log(device or DEVICE, page or PAGE)
    else:
        stderr = log(page or dict(PAGE, resident_mib=0))
    return subprocess.CompletedProcess([], 0, header + record + samples + runs, stderr)


class Comparison(unittest.TestCase):
    def setUp(self):
        bench.WORK.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=bench.WORK)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ref, self.candidate = self.root / "ref", self.root / "candidate"
        for file in self.ref, self.candidate:
            file.write_bytes(file.name.encode())
        self.cases = [Case("generated", "sample", Image.new("RGB", (40, 16), "white"), TEXT)]

    def run_test(self, responses, *options, failure=None):
        args = ["amd_compare.py", "--baseline", str(self.ref), "--candidate", str(self.candidate),
                "--timing-runs", "2", *options]
        with (patch.object(sys, "argv", args), patch.object(bench, "WORK", self.root),
              patch.object(bench, "suite", return_value=self.cases),
              patch.object(bench.platform, "platform", return_value="Harness"),
              patch.dict(os.environ, {"OKUREAD_TEST_EXAMPLE": "1", "OKUREAD_BENCH_BUDGET_MIB": "1024"}),
              patch.object(subprocess, "run", side_effect=responses) as worker,
              contextlib.redirect_stdout(io.StringIO())):
            if failure:
                with self.assertRaisesRegex(SystemExit, failure):
                    bench.main()
            else:
                bench.main()
        report_file, = self.root.glob("evidence/*/results.json")
        raw = report_file.read_text(encoding="utf-8")
        self.assertNotIn(TEXT, raw)
        self.assertNotIn("worker preamble", raw)
        report = json.loads(raw)
        self.assertEqual(report["complete"], failure is None)
        return report, worker.call_args_list

    def test_balanced_launches_and_per_page_counts(self):
        ref, amd = response("directml"), response("amd")
        report, calls = self.run_test([ref, amd, amd, ref])
        self.assertEqual([c.args[0][0] for c in calls], [self.ref, self.candidate, self.candidate, self.ref])
        payload, sha = bench.fixtures(self.cases)
        self.assertEqual(report["pages"][0]["corpus_sha256"], sha)
        for call in calls:
            self.assertEqual(call.args[0][1:], ["extra", "fp16", "2", "default"])
            self.assertEqual(call.kwargs["input"], payload)
            self.assertNotIn("OKUREAD_TEST_EXAMPLE", call.kwargs["env"])
            self.assertNotIn("OKUREAD_BENCH_BUDGET_MIB", call.kwargs["env"])
        summary = report["summary"]
        self.assertEqual(summary["matched"], [0])
        self.assertEqual(summary["matched_warm_document"]["speedup"]["median"], 2)
        self.assertEqual(summary["matched_setup_plus_cold_document"]["speedup"]["median"], 1)
        stats = summary["candidate"]
        self.assertEqual(stats["accuracy"]["reference_words"], 2)
        self.assertEqual(stats["accuracy"]["word_edits"], 0)
        self.assertEqual(stats["warm_document"], dict(samples=4, p50_ms=6.5, p95_ms=7, mean_ms=6.5))
        self.assertEqual(stats["warm_analysis"]["p50_ms"], 5.5)
        self.assertEqual(stats["setup_plus_cold_document"]["p50_ms"], 33)
        self.assertEqual(stats["cold_analysis"]["p50_ms"], 21)
        self.assertEqual(stats["cold_document"]["samples"], 2)
        self.assertEqual(stats["last_read_host"]["rec_infer"]["samples"], 2)
        self.assertEqual(stats["resident_mib"]["maximum"], 800)
        self.assertEqual(stats["peak_mib"]["maximum"], 900)
        self.assertEqual(stats["gpu"]["p50_ms"], 3)
        self.assertNotIn("gpu", summary["reference"])

    def test_repeated_cold_launches_do_not_need_warm_samples(self):
        ref, amd = response("directml", 0), response("amd", 0)
        report, _ = self.run_test([ref, amd, amd, ref], "--timing-runs", "0")
        self.assertEqual(report["summary"]["matched_setup_plus_cold_document"]["speedup"]["count"], 2)
        self.assertNotIn("matched_warm_document", report["summary"])

    def test_cpu_control_does_not_invent_cold_document_or_vram(self):
        cpu = dict(PAGE, resident_mib=0)
        del cpu["cold_document_ms"]
        report, _ = self.run_test([response("cpu", 0, page=cpu), response("amd", 0, "One error")],
                                  "--rounds", "1", "--timing-runs", "0", "--baseline-kind", "cpu")
        summary = report["summary"]
        self.assertNotIn("cold_document", summary["reference"])
        self.assertNotIn("resident_mib", summary["reference"])
        self.assertNotIn("warm_document", summary["candidate"])
        self.assertEqual(summary["candidate"]["accuracy"]["word_edits"], 2)
        self.assertEqual(summary["changed"], [0])
        self.assertNotIn("matched_warm_document", summary)

    def test_changed_work_or_unretained_model_excludes_both_orders(self):
        amd = response("amd")
        ref = response("amd", page=dict(PAGE, hip_kernels=10, tiles=3))
        report, _ = self.run_test([amd, amd, amd, ref], "--baseline-kind", "amd")
        self.assertEqual(report["summary"]["matched"], [])
        self.assertEqual(report["summary"]["excluded"], {"0": ["workload"]})
        self.assertNotIn("matched_warm_document", report["summary"])
        self.assertEqual(report["summary"]["candidate"]["warm_document"]["samples"], 4)
        page, = report["pages"]
        page["rounds"][1]["reference"].update(tiles=2, retained=False)
        del page["rounds"][1]["reference"]["varying_work"]
        self.assertEqual(bench.summarize([page], 2)["excluded"], {"0": ["retention"]})
        page["rounds"][1]["reference"]["retained"] = True
        page["document_equal"] = False
        self.assertEqual(bench.summarize([page], 2)["excluded"], {"0": ["document"]})
        page["document_equal"] = True
        page["counts"]["candidate"]["output_words"] = 0
        self.assertEqual(bench.summarize([page], 2)["excluded"], {"0": ["empty_read"]})

    def test_adapter_mismatch_stops_comparison_and_keeps_first_measurement(self):
        report, calls = self.run_test([response("directml"), response("amd", device=dict(HIP, adapter_luid=[1, 0]))],
                                      failure="Different graphics adapters")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("summary", report)
        self.assertIn("warm_ns", report["pages"][0]["rounds"][0]["reference"])

    def test_supported_rdna_architectures_and_optional_target_check(self):
        allowed = {"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
                   "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
                   "gfx1153", "gfx1200", "gfx1201"}
        self.assertEqual(set(bench.HIP_ARCHES), allowed)
        page = dict(PAGE, hip_kernels=5)
        for arch in allowed:
            with self.subTest(arch=arch):
                gpu = dict(HIP, arch=arch, device_id=0x7777)
                found, _ = bench.diagnostics(log(gpu, page), "amd", (40, 16))
                self.assertEqual(found["arch"], arch)
                qualified = dict(gpu, arch=arch + ":xnack-")
                bench.diagnostics(log(qualified, page), "amd", (40, 16), arch)
        for gpu in (dict(HIP, arch="gfx1037"), dict(HIP, arch="gfx900"), dict(HIP, arch="gfx1104"),
                    dict(HIP, arch="gfx1202"), dict(HIP, device_id=0)):
            with self.assertRaises(bench.PairedError):
                bench.diagnostics(log(gpu, page), "amd", (40, 16))
        self.run_test([response("directml"), response("amd", device=dict(HIP, arch="gfx1201"))],
                      "--require-arch", "gfx1034", failure="Unexpected HIP architecture")

    def test_per_model_inputs_include_tiny_and_small(self):
        ref = response("amd", page=dict(PAGE, hip_kernels=12, model_inputs=[1, 3, 1, 1]), totals=(3, 9, 3, 3))
        fast = response("amd", page=dict(PAGE, hip_kernels=7, model_inputs=[0, 0, 2, 4]), totals=(0, 0, 6, 12))
        report, _ = self.run_test([ref, fast, fast, ref], "--baseline-kind", "amd")
        self.assertEqual(report["summary"]["candidate"]["last_read_inputs"],
                         dict(medium_detector=0, medium_recognizer=0, tiny_detector=4, small_recognizer=8))
        self.assertEqual(report["summary"]["excluded"], {"0": ["workload"]})
        self.assertNotIn("varying_work", report["pages"][0]["rounds"][0]["candidate"])

    def test_inconsistent_per_model_counters(self):
        for inputs in ([], [1, 4, 0, 0], [2, 4, False, 0], [2, 5, 0, -1], [2, 4, 0, 1], None):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(bench.PairedError, "per-model"):
                bench.diagnostics(log(HIP, dict(PAGE, hip_kernels=7, model_inputs=inputs)), "amd", (40, 16))
        bad = response("amd", page=dict(PAGE, hip_kernels=7, model_inputs=[0, 0, 2, 4]))
        self.run_test([response("directml"), bad], failure="Inconsistent per-model")

    def test_same_totals_can_hide_changed_models(self):
        ref = response("amd")
        active = response("amd", page=dict(PAGE, hip_kernels=7, model_inputs=[0, 0, 2, 4]), totals=(1, 0, 5, 12))
        report, _ = self.run_test([ref, active, active, ref], "--baseline-kind", "amd")
        self.assertEqual(report["summary"]["excluded"], {"0": ["workload"]})
        self.assertIn("varying_work", report["pages"][0]["rounds"][1]["candidate"])

    def test_legacy_totals_do_not_prove_matching_new_inputs(self):
        ref = response("directml")
        fast = response("amd", page=dict(PAGE, hip_kernels=7, model_inputs=[0, 0, 2, 4]), totals=(0, 0, 6, 12))
        report, _ = self.run_test([ref, fast, fast, ref])
        self.assertEqual(report["summary"]["excluded"], {"0": ["workload"]})
        self.assertNotIn("matched_warm_document", report["summary"])
        self.assertEqual(report["summary"]["same_document_warm_document"]["speedup"]["median"], 2)

    def test_line_break_changes_are_separate_from_normalized_text(self):
        ref, amd = response("directml"), response("amd", text="Generated\ndocument")
        report, _ = self.run_test([ref, amd, amd, ref])
        self.assertTrue(report["pages"][0]["document_equal"])
        self.assertFalse(report["pages"][0]["document_bytes_equal"])
        self.assertEqual(report["summary"]["excluded"], {"0": ["formatting"]})
        self.assertEqual(report["summary"]["formatting_only"], [0])
        self.assertNotIn("same_document_warm_document", report["summary"])

    def test_matching_per_model_inputs_across_backends(self):
        page = dict(PAGE, model_inputs=[1, 3, 1, 1])
        counts = (3, 9, 3, 3)
        for kind in ("directml", "cpu", "vulkan"):
            with self.subTest(kind=kind):
                _, metrics = bench.diagnostics(log(*([] if kind == "cpu" else [DEVICE]), page), kind, (40, 16))
                self.assertEqual(metrics["model_inputs"]["tiny_detector"], 1)
        ref = response("directml", page=page, totals=counts)
        amd = response("amd", page=dict(page, hip_kernels=12), totals=counts)
        report, _ = self.run_test([ref, amd, amd, ref])
        self.assertEqual(report["summary"]["matched"], [0])

    def test_optional_amd_layout_decision(self):
        reference = response("amd")
        active = response("amd", page=dict(PAGE, hip_kernels=10, layout="complex",
                                           uniform_tiles_skipped=7))
        report, _ = self.run_test([reference, active, active, reference], "--baseline-kind", "amd")
        self.assertNotIn("last_read_layout", report["summary"]["reference"])
        self.assertEqual(report["summary"]["candidate"]["last_read_layout"], {"complex": 2})
        self.assertEqual(report["summary"]["candidate"]["uniform_tiles_skipped"], 14)
        for count in (-1, 4096, True, 2.5):
            with self.assertRaisesRegex(bench.PairedError, "uniform_tiles_skipped"):
                bench.diagnostics(log(HIP, dict(PAGE, hip_kernels=5, uniform_tiles_skipped=count)), "amd", (40, 16))
        for kind, layout in (("amd", "partial"), ("amd", None), ("directml", "accepted")):
            with self.assertRaisesRegex(bench.PairedError, "layout"):
                device = HIP if kind == "amd" else DEVICE
                bench.diagnostics(log(device, dict(PAGE, hip_kernels=5, layout=layout)), kind, (40, 16))

    def test_vulkan_model_receipts_and_separate_memory_observations(self):
        ref = response("vulkan")
        amd = response("amd", page=dict(PAGE, hip_kernels=10, local_mib=800, nonlocal_mib=0,
                                        peak_local_mib=920, peak_nonlocal_mib=10, warm_gpu_busy_percent=89.0))
        report, _ = self.run_test([ref, amd, amd, ref], "--baseline-kind", "vulkan", "--require-arch", "gfx1034")
        manifest = json.loads((bench.ROOT / "installer/ncnn-manifest.json").read_text(encoding="utf-8"))
        for role, key in zip(bench.MODELS, bench.SOURCES, strict=True):
            self.assertEqual(report["model_sha256"]["reference"][role], manifest[key]["bin_sha256"])
            self.assertEqual(report["model_sha256"]["candidate"][role], manifest[key]["source_onnx_sha256"])
        self.assertEqual(report["hip_arch"], "gfx1034")
        self.assertEqual(report["summary"]["candidate"]["local_mib"]["median"], 800)
        self.assertEqual(report["summary"]["candidate"]["nonlocal_mib"]["maximum"], 0)
        self.assertEqual(report["summary"]["candidate"]["peak_local_mib"]["maximum"], 920)
        self.assertEqual(report["summary"]["candidate"]["peak_nonlocal_mib"]["maximum"], 10)
        self.assertEqual(report["summary"]["candidate"]["warm_gpu_busy_percent"]["median"], 89)
        self.assertNotIn("local_mib", report["summary"]["reference"])

    def test_vulkan_rejects_unrelated_conversion(self):
        read_text = Path.read_text

        def other_source(path, **kwargs):
            data = read_text(path, **kwargs)
            if path.name != "ncnn-manifest.json":
                return data
            manifest = json.loads(data)
            manifest["det/tiny"]["source_onnx_sha256"] = "0" * 64
            return json.dumps(manifest)
        with patch.object(Path, "read_text", other_source), self.assertRaisesRegex(bench.PairedError, "sources"):
            bench.model_pins("vulkan")

    def test_worker_failure_records_exit_and_never_retries(self):
        failure = subprocess.CompletedProcess([], 77, b"", b"error: " + TEXT.encode())
        report, calls = self.run_test([response("directml"), failure], failure="worker failed")
        self.assertEqual(len(calls), 2)
        self.assertEqual(report["pages"][0]["rounds"][0]["candidate"]["exit"], 77)

    def test_rejects_changed_model(self):
        wrong = response("amd")
        wrong.stdout = wrong.stdout[:8] + b"0" * 64 + wrong.stdout[72:]
        self.run_test([response("directml"), wrong], failure="Unexpected model")

    def test_rejects_missing_inference_activity(self):
        bad = response("amd")
        bad.stdout = bad.stdout[:-64] + bytes(64)
        self.run_test([response("directml"), bad], failure="inference activity")

    def test_rejects_inconsistent_repeats(self):
        self.run_test([response("directml"), response("amd"), response("amd", text="Another document")],
                      failure="Document changed")

    def test_diagnostics_require_native_execution_and_bounded_metrics(self):
        page = dict(PAGE, hip_kernels=2)
        for changed in (dict(backend="vulkan"), dict(arch="sm_61"), dict(vendor_id=0x10de),
                        dict(adapter_luid=[0, 0]), dict(fallback=True), dict(cpu_fallback=True)):
            with self.subTest(device=changed), self.assertRaises(bench.PairedError):
                bench.diagnostics(log(dict(HIP, **changed), page), "amd", (40, 16))
        for changed in (dict(hip_kernels=0), dict(hip_kernels=True), dict(width=41), dict(page=1),
                        dict(different_repeats=1), dict(cold_document_ms=20), dict(gpu_ms=float("nan")),
                        dict(nonlocal_mib=-1), dict(local_mib=float("inf")), dict(last_ms=[-1] * 7),
                        dict(peak_nonlocal_mib=-1), dict(warm_gpu_busy_percent=101),
                        dict(gpu_busy_percent=101), dict(tiles=0), dict(fallback=True)):
            with self.subTest(page=changed), self.assertRaises(bench.PairedError):
                bench.diagnostics(log(HIP, dict(page, **changed)), "amd", (40, 16))
        for rows in ((page,), (HIP,), (HIP, PAGE), (HIP, page, page), (DEVICE, page)):
            with self.assertRaises(bench.PairedError):
                bench.diagnostics(log(*rows), "amd", (40, 16))

    def test_invalid_selection_starts_no_workers(self):
        _, calls = self.run_test([], "--case-index", "2", failure="out of range")
        self.assertFalse(calls)
        self.assertNotIn("user-hard", bench.SUITES)

    def test_machine_info_has_an_explicit_allowlist(self):
        path = self.root / "build.json"
        metadata = dict(os="Windows", build="Release", candidate_sha256="a" * 64)
        with patch.object(bench, "WORK", self.root):
            path.write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(bench.machine_info(path), metadata)
            for invalid in (dict(document=TEXT), dict(reference_sha256="abc"), dict(driver=1)):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(bench.PairedError):
                    bench.machine_info(path)


if __name__ == "__main__":
    unittest.main()

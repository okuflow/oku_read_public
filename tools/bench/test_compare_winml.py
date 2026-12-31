"""Window-free checks for the opt-in Windows ML comparison. No Windows SDK or GPU required."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import compare_winml as bench


class RuntimeComparison(unittest.TestCase):
    def test_interrupted_suite_keeps_previous_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            data = {"complete": False, "suites": {"screens": {"frames": 7}}}
            bench.save_report(dest, data)
            file = dest / "results.json"
            self.assertEqual(json.loads(file.read_text(encoding="utf-8")), data)
            with patch.object(Path, "replace", side_effect=OSError("interrupted write")):
                with self.assertRaises(OSError):
                    bench.save_report(dest, {"complete": True})
            self.assertEqual(json.loads(file.read_text(encoding="utf-8")), data)
            data["complete"] = True
            bench.save_report(dest, data)
            self.assertEqual(json.loads(file.read_text(encoding="utf-8")), data)
            self.assertFalse((dest / "results.tmp").exists())

    def test_generated_selection_does_not_include_private_or_aggregate_cases(self):
        self.assertEqual(len(set(bench.GENERATED)), len(bench.GENERATED))
        self.assertFalse({"stress", "user-hard", "challenges-83"}.intersection(bench.GENERATED))
        self.assertIn("stress-5", bench.GENERATED)
        self.assertIn("refresh-ultrawide", bench.GENERATED)

    def test_stage_rejects_unpinned_package_and_isolates_runtimes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "build"
            build.mkdir()
            (build / bench.EXE).write_bytes(b"benchmark")
            pins = {}
            for name in (*bench.GRAPHS, "models/rec/medium/dictionary.bin", "DirectML.dll",
                         "onnxruntime.dll", "onnxruntime_providers_shared.dll"):
                data = name.encode()
                (build / name).parent.mkdir(parents=True, exist_ok=True)
                (build / name).write_bytes(data)
                pins[name] = len(data), hashlib.sha256(data).hexdigest()
            package = root / "trial.nupkg"
            with zipfile.ZipFile(package, "w") as z:
                for name in ("DirectML.dll", "onnxruntime.dll", "Microsoft.Windows.AI.MachineLearning.dll",
                             "other.dll"):
                    z.writestr("runtimes/win-arm64/native/" + name, b"trial")
            report = {"environment": {"executable_sha256": bench.digest(build / bench.EXE)}}
            with self.assertRaisesRegex(bench.PairedError, "Unexpected Windows ML package"):
                bench.stage(build, package, "arm64", root, report)
            self.assertEqual(report["package_sha256"], bench.digest(package))
            self.assertFalse((root / "reference").exists())
            with (patch.object(bench, "PACKAGE_SHA256", bench.digest(package)),
                  patch.object(bench, "expected_assets", return_value=pins)):
                programs = bench.stage(build, package, "arm64", root, report)
            self.assertEqual({path.read_bytes() for path in programs.values()}, {b"benchmark"})
            self.assertEqual((root / "reference/onnxruntime.dll").read_bytes(), b"onnxruntime.dll")
            self.assertEqual((root / "candidate/onnxruntime.dll").read_bytes(), b"trial")
            self.assertFalse((root / "candidate/onnxruntime_providers_shared.dll").exists())
            self.assertFalse((root / "candidate/other.dll").exists())
            self.assertEqual(len(report["model_sha256"]), 4)
            baseline = root / "old.exe"
            baseline.write_bytes(b"earlier worker")
            for runtime in ("directml", "winml"):
                folder = root / runtime
                folder.mkdir()
                report["baseline_environment"] = {"executable_sha256": bench.digest(baseline)}
                with (patch.object(bench, "PACKAGE_SHA256", bench.digest(package)),
                      patch.object(bench, "expected_assets", return_value=pins)):
                    workers = bench.stage(build, package if runtime == "winml" else None, "arm64", folder,
                                          report, baseline=baseline, runtime=runtime)
                self.assertEqual(workers["reference"].read_bytes(), b"earlier worker")
                self.assertEqual(workers["candidate"].read_bytes(), b"benchmark")
                self.assertEqual(report["runtime_sha256"]["reference"], report["runtime_sha256"]["candidate"])
                self.assertEqual("Microsoft.Windows.AI.MachineLearning.dll" in report["runtime_sha256"]["reference"],
                                 runtime == "winml")
            with self.assertRaisesRegex(bench.PairedError, "executable changed"):
                bench.stage_worker(build, baseline, root / "bad", pins, bench.digest(build / bench.EXE))

    def test_page_selection_rejects_out_of_range_before_starting_workers(self):
        with patch.object(bench, "suite", return_value=[object()]):
            for index in (-1, 1):
                with self.assertRaisesRegex(bench.PairedError, "out of range"):
                    bench.compare({}, {}, "one", 0, None, case_index=index)

    def test_device_identity_and_repeatability_are_required(self):
        report = {}
        device = dict(adapter_luid=[123, 0], vendor_id=1, device_id=2)
        page = dict(page=0, different_repeats=0, cold_ms=9, tiles=1, crops=3, resident_mib=10, retained=True)

        def read(*rows):
            lines = [json.dumps(r, separators=(",", ":")) for r in rows]
            return bench.measurements(io.BytesIO("\n".join(lines).encode()), 1, report)

        self.assertEqual(read(device, page)[0]["tiles"], 1)
        for rows in ((page,), (device,), (device, dict(page, page=1)), (device, dict(page, different_repeats=1)),
                     (dict(device, adapter_luid=[124, 0]), page)):
            with self.assertRaises(bench.PairedError):
                read(*rows)

    def test_speed_excludes_both_orders_of_changed_or_unretained_pages(self):
        rounds = []
        for first in bench.ARMS:
            pairs = [dict(index=i, first=first, document_equal=i != 1, reference=[20], candidate=[10])
                     for i in range(4)]
            rows = {a: {"pages": [dict(tiles=2, crops=1, retained=True) for _ in pairs]} for a in bench.ARMS}
            rounds.append(dict(pairs=pairs, **rows))
        rounds[1]["candidate"]["pages"][2]["crops"] = 2
        rounds[0]["reference"]["pages"][3]["retained"] = False
        counts = dict(word_edits=1, character_edits=2, exact_text=3, reference_words=4)
        data = dict(frames=4, rounds=rounds, changed=[1], accuracy=dict.fromkeys(bench.ARMS, counts))
        summary = bench.summarize([data], repeats=1)
        self.assertEqual(summary["reference"]["word_edits"], 1)
        self.assertEqual(summary["changed"], 1)
        self.assertEqual(summary["matched_document_timing"]["speedup"]["count"], 2)
        self.assertEqual(summary["matched_document_timing"]["speedup"]["median"], 2)
        self.assertNotIn("matched_document_timing", bench.summarize([data], repeats=0))


if __name__ == "__main__":
    unittest.main()

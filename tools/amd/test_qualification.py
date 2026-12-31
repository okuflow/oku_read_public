"""Checks of the Radeon test record. No GPU, compiler or model files."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import qualification


def report(**changes):
    status = {name: "run" for name in (*qualification.GPU_TESTS, "amd_compile")} | changes
    cases = "".join(f'<testcase name="{name}" status="{value}"/>' for name, value in status.items())
    return f"<testsuite>{cases}</testsuite>"


class QualificationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in (*qualification.WHOLE_CMAKE, *qualification.SHARED_CMAKE):
            (self.root / name).parent.mkdir(exist_ok=True)
            shutil.copy(qualification.ROOT / name, self.root / name)
        self.source = self.root / "src/amd/engine.cpp"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"one\ntwo\n")
        self.record = dict(sources={"src/amd/engine.cpp": qualification.digest(b"one\ntwo\n")},
                           cmake=qualification.cmake_digest(self.root))

    def changes(self):
        return qualification.changes(self.record, self.root)

    def test_sources(self):
        self.assertEqual(self.changes(), [])
        self.source.write_bytes(b"one\r\ntwo\r\n")
        self.assertEqual(self.changes(), [])
        for change in (lambda: self.source.write_bytes(b"one\n"), self.source.unlink):
            change()
            self.assertEqual(self.changes(), ["src/amd/engine.cpp"])
        self.assertNotEqual(qualification.digest(b"\r\n", "means.bin"), qualification.digest(b"\n", "means.bin"))

    def test_build_rules(self):
        path = self.root / "CMakeLists.txt"
        text = path.read_text(encoding="utf-8")
        for unrelated in (text.replace("project(OkuRead VERSION ", "project(OkuRead VERSION 9"),
                          "# set(CMAKE_CXX_STANDARD 20)\n" + text,
                          text + "\nadd_executable(oku_read_other other.cpp)\n"):
            path.write_text(unrelated, encoding="utf-8")
            self.assertEqual(self.changes(), [])
        for relevant in (text.replace("CMAKE_CXX_STANDARD 23", "CMAKE_CXX_STANDARD 26"),
                         text + "\ntarget_compile_options(oku_read_warnings INTERFACE /fp:fast)\n"):
            path.write_text(relevant, encoding="utf-8")
            self.assertEqual(self.changes(), ["CMake settings of the AMD worker"])

    def test_report(self):
        path = self.root / "results.xml"
        path.write_text(report())
        self.assertIn("amd_boxes", qualification.passed_tests(path))
        for changes in (dict(amd_boxes="notrun"), dict(amd_interop="fail"), dict(amd_compile="fail")):
            path.write_text(report(**changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, next(iter(changes))):
                qualification.passed_tests(path)

    def test_record_keeps_other_cards_only_for_the_same_worker(self):
        path = self.root / "results.xml"
        path.write_text(report())
        for name in qualification.MODELS:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(b"weights")
        saved = self.root / "qualification.json"
        with patch.object(qualification, "RECORD", saved), patch.object(qualification, "ROOT", self.root), \
             patch.object(qualification, "build_sources", return_value=["src/amd/engine.cpp"]):
            def cards(name):
                qualification.record(self.root, path, name, "gfx1034", "1.0")
                return [row["card"] for row in json.loads(saved.read_text())["cards"]]
            self.assertEqual([cards("one"), cards("two"), cards("one")], [["one"], ["one", "two"], ["two", "one"]])
            self.assertEqual(qualification.require_tested(self.root)["schema"], 1)
            self.assertEqual(set(qualification.amd_assets()), set(qualification.MODELS))
            self.source.write_bytes(b"three\n")
            with self.assertRaisesRegex(ValueError, "src/amd/engine.cpp"):
                qualification.require_tested(self.root)
            self.assertEqual(cards("two"), ["two"])

    def test_committed_record(self):
        record = qualification.load()
        self.assertEqual(record["schema"], 1)
        self.assertTrue(record["cards"])
        self.assertLessEqual(set(qualification.GPU_TESTS), set(record["tests"]))
        self.assertEqual(len(qualification.amd_assets()), 4)
        self.assertIn("src/amd/kernels.cpp", record["sources"])


if __name__ == "__main__":
    unittest.main()

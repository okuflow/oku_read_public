"""Offline tests for the optional CGC benchmark. No Windows or GPU required."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import winml_cgc as cgc

try:
    import onnx
except ImportError:
    onnx = None


class WindowsMlCgc(unittest.TestCase):
    def test_sdk_extracts_only_verified_build_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory).resolve()
            sdk = work / "sdk"
            package = work / cgc.WINML
            header = "include/winml/runtime/WinMLRuntime.h"
            library = "lib/native/x64/WinMLRuntimeCore.lib"
            with zipfile.ZipFile(package, "w") as z:
                z.writestr(header, b"test header")
                z.writestr(library, b"test library")
                z.writestr("runtimes/win-x64/native/WinMLRuntimeCore.dll", b"runtime")
            with patch.object(cgc, "WORK", work), patch.object(cgc, "SDK", sdk):
                with self.assertRaises(cgc.PairedError):
                    cgc.prepare_sdk(work)
                self.assertFalse(sdk.exists())
                pin = hashlib.sha256(package.read_bytes()).hexdigest()
                with patch.dict(cgc.PINS, {cgc.WINML: pin}):
                    cgc.prepare_sdk(work)
                    cgc.prepare_sdk(work)
                    self.assertEqual((sdk / header).read_bytes(), b"test header")
                    self.assertEqual((sdk / library).read_bytes(), b"test library")
                    self.assertFalse(list(sdk.rglob("*.dll")))
                    (sdk / header).write_bytes(b"modified")
                    with self.assertRaises(cgc.PairedError):
                        cgc.prepare_sdk(work)

    def test_records_only_stage_diagnostics(self):
        stage = b'{"cgc":"rec-small","implementation":2,"subgraphs":66}'
        log = io.BytesIO(b"do not retain\n" + stage + b'\n{"page":0}\nerror: private\n')
        self.assertEqual(cgc.stage_log(log), [json.loads(stage)])

    def test_each_compiled_shape_needs_gpu_placement(self):
        shape = dict(cgc="rec", shape=[4, 48, 1024])
        compile_info = dict(shape, compile_ms=50, load_ms=5, form="durable", bytes=1024)
        driver = dict(shape, implementation=2, subgraphs=69, first_ms=1)
        dml = dict(driver, implementation=4, subgraphs=61)
        cgc.verify_stages([compile_info, driver, dml], "durable")
        with self.assertRaises(cgc.PairedError):
            cgc.verify_stages([compile_info, driver, dml], "device")
        for bad in ([], [compile_info], [driver], [compile_info, driver, compile_info],
                    [compile_info, dict(driver, shape=[1, 48, 1024])], [compile_info, dict(driver, subgraphs=0)],
                    [compile_info, dict(driver, implementation=1)], [compile_info, dict(driver, implementation=0)]):
            with self.assertRaises(cgc.PairedError):
                cgc.verify_stages(bad, "durable")

    def test_reuse_is_bound_to_the_compilation_and_shape(self):
        shape = dict(cgc="rec-small", shape=[4, 48, 1024])
        built = dict(shape, form="device", bytes=500, compile_ms=2, reused=False, program_sha256="b" * 64)
        driver = dict(shape, implementation=2, subgraphs=66)
        records = [built, driver]
        opts = dict(form="device", shared="Local\\test", sync=True)
        self.assertNotIn("OKUREAD_BENCH_WINML_REUSE", cgc.candidate_options([], **opts))
        second = cgc.candidate_options([dict(stages=records)], **opts)
        self.assertEqual(second["OKUREAD_BENCH_WINML_PIN_rec-small_4_48_1024"], "b" * 64)
        self.assertEqual(second["OKUREAD_BENCH_WINML_BYTES_rec-small_4_48_1024"], "500")
        self.assertEqual(second["OKUREAD_BENCH_WINML_REUSE"], "1")
        self.assertEqual(cgc.program_pins(records, "device", False),
                         cgc.program_pins([dict(built, reused=True), driver], "device", True))
        for row in (dict(built, program_sha256=""), dict(built, reused=True), dict(built, bytes=cgc.SLOT_BYTES + 1)):
            with self.assertRaises(cgc.PairedError):
                cgc.program_pins([row, driver], "device", False)
        with self.assertRaises(cgc.PairedError):
            cgc.program_pins(records * 2, "device", False)
        self.assertEqual(cgc.candidate_options([], form="durable", shared=None, sync=False),
                         {"OKUREAD_BENCH_WINML_FORM": "durable"})

    @unittest.skipUnless(onnx, "optional ONNX graph authoring dependency")
    def test_rewrites_only_single_use_bias_and_known_padding(self):
        h, f = onnx.helper, onnx.TensorProto.FLOAT16

        def tiny(stride=1, reuse=False):
            def op(kind, ins, out):
                return h.make_node(kind, ins, [out], kernel_shape=[2, 2], auto_pad="SAME_UPPER",
                                   strides=[stride, stride])

            nodes = [op("Conv", ["x", "w"], "conv"), h.make_node("Add", ["conv", "b"], ["a"]),
                     op("Conv", ["a", "w"], "delta"), h.make_node("Add", ["delta", "d"], ["y"]),
                     op("MaxPool", ["conv" if reuse else "y"], "z")]
            init = [h.make_tensor("w", f, [2, 2, 2, 2], [0.] * 16),
                    h.make_tensor("b", f, [1, 2, 1, 1], [.25, .75]), h.make_tensor("d", f, [1, 2, 1, 1], [0., 1.])]
            value = lambda n: h.make_tensor_value_info(n, f, [1, 2, 8, 8])
            graph = h.make_graph(nodes[::-1], "tiny", [value("x")], [value("z")], init)
            return h.make_model(graph, opset_imports=[h.make_opsetid("", 14)])

        source = tiny()
        weights = [v.SerializeToString() for v in source.graph.initializer]
        result = cgc.adapt_model(source, "det-tiny")
        onnx.checker.check_model(result)
        a, b, pool = result.graph.node
        self.assertEqual(list(a.input), ["x", "w", "b"])
        self.assertEqual(list(b.input), ["a", "w", "d"])
        self.assertEqual(list(pool.input), ["y"])
        for node in result.graph.node:
            attrs = {k.name: h.get_attribute_value(k) for k in node.attribute}
            self.assertEqual(attrs["pads"], [0, 0, 1, 1])
            self.assertNotIn("auto_pad", attrs)
        for index, v in enumerate(result.graph.initializer):
            if index:
                self.assertEqual(list(v.dims), [2])
                v.dims[:] = [1, 2, 1, 1]
            self.assertEqual(v.SerializeToString(), weights[index])
        for invalid in (tiny(stride=2), tiny(reuse=True)):
            with self.assertRaises(cgc.PairedError):
                cgc.adapt_model(invalid, "det-tiny")


if __name__ == "__main__":
    unittest.main()

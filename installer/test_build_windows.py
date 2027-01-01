"""Exercise the release recipe without CUDA, HIP, a Windows host or a GPU."""
from pathlib import Path
import unittest
from unittest.mock import patch

import build_windows as build


class ReleaseBuild(unittest.TestCase):
    def test_presets_are_separate_and_target_the_package(self):
        self.assertEqual(len(set(build.PRESETS.values())), 4)
        for (arch, kind), preset in build.PRESETS.items():
            with self.subTest(arch=arch, kind=kind):
                paths = {"cuda": Path("cuda"), "sdk": Path("sdk"), "ncnn": Path("ncnn")}
                args = build.configure(arch, kind, paths, Path("build"))
                self.assertIn(preset, args)
                self.assertIn("-DOKUREAD_INSTALLED_LAYOUT=ON", args)
                self.assertEqual("-Dncnn_DIR=ncnn" in args, arch == "x64")
                cuda = [arg for arg in args if arg.startswith("-DCMAKE_CUDA_ARCHITECTURES=")]
                if kind == "zip":
                    self.assertFalse(cuda)
                    self.assertFalse(any("CUDA" in arg for arg in args))
                else:
                    targets = build.release_architectures(spark=arch == "arm64")
                    self.assertNotIn("native", targets)
                    self.assertEqual(cuda, ["-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(targets)])

    @patch("build_windows.subprocess.check_output")
    def test_missing_native_or_ptx_image_stops_packaging(self, output):
        worker = Path("oku_read_worker.exe")
        images = ["ELF file 1: worker.1.sm_75.cubin\nELF file 2: worker.2.sm_120.cubin",
                  "PTX file 1: worker.1.sm_120.ptx"]
        targets = ["75-real", "120-real", "120-virtual"]
        output.side_effect = images
        build.verify_images("cuobjdump", worker, targets)
        for partial in (["worker.sm_75.cubin", images[1]], [images[0], "worker.sm_75.ptx"]):
            output.side_effect = partial
            with self.assertRaises(ValueError):
                build.verify_images("cuobjdump", worker, targets)


if __name__ == "__main__":
    unittest.main()

"""Window-free generated D3D11 texture -> GPU OCR -> ORP3 -> real app decoder."""
from __future__ import annotations

from functools import partial
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time


def require(value: bool, reason: str) -> None:
    if not value:
        raise RuntimeError(reason)


def send(worker, kind: int, token=(0, 0), parameter=0) -> None:
    worker.stdin.write(struct.pack("<IIIQQQI", 0x3350524F, 28, kind, *token, 0, parameter))
    worker.stdin.flush()


def receive(worker, kind: int, token=(0, 0), *, strict_startup: bool = False) -> bytes:
    while True:
        header = worker.stdout.read(12)
        if not header and kind == 101 and worker.wait(5) == 78 and not os.getenv("OKUREAD_DIRECTML_REQUIRE_EXECUTION"):
            raise SystemExit(77)
        require(len(header) == 12, f"Worker channel closed before reply {kind}")
        magic, length, reply = struct.unpack("<III", header)
        require(magic == 0x3350524F and 16 <= length <= 4 * 1024 * 1024, "Bad reply framing")
        payload = worker.stdout.read(length)
        require(len(payload) == length and struct.unpack_from("<QQ", payload) == token, "Bad authority")
        if reply == 102:
            require(not strict_startup or kind != 101, "Worker sent a status before READY")
            continue
        if reply == 104:
            message = payload[20:].decode("utf-8")
            if (not strict_startup and message == "No compatible graphics device is available."
                    and not os.getenv("OKUREAD_DIRECTML_REQUIRE_EXECUTION")):
                raise SystemExit(77)
            raise RuntimeError(message)
        require(reply == kind, f"Expected {kind}, received {reply}")
        return payload


def check(exe: Path, decoder: Path, source: Path) -> None:
    # This development-only mode has a fixed synthetic two-monitor inventory.
    # No argument used in this test can enter the live worker path.
    cpu = exe.name == "oku_read_cpu_worker.exe"
    amd = exe.name.lower() == "oku_read_amd_worker.exe"
    policy = (1536 << 8) | (3 if cpu else 1)
    worker = subprocess.Popen([exe, "--generated-bgra", source], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
    # Only silent pre-READY unavailability can skip an AMD protocol test.
    # A typed failure after readiness must fail even on an optional runner.
    reply = partial(receive, worker, strict_startup=amd)
    try:
        reply(101)
        send(worker, 4, parameter=policy)
        start = time.perf_counter_ns()
        send(worker, 6)
        reply(106)
        preload_ms = (time.perf_counter_ns() - start) / 1_000_000
        # Both the pending and the in-flight paths must terminate the request.
        send(worker, 1, (70, 9), 3)
        send(worker, 2, (70, 9))
        reply(105, (70, 9))
        send(worker, 4, (0, 2), policy)
        retained = reply(108, (0, 2))
        host_bytes, devices, memory_enabled = struct.unpack_from("<QII", retained, 16)
        if cpu:
            require(host_bytes and not devices and memory_enabled, "Expected CPU-only retention")
        else:
            require(devices == 1, "Cancellation evicted resident models")
        first_document = None
        for serial in (1, 2):
            token = (71, serial)
            send(worker, 1, token, 3)
            metrics = reply(107, token)
            monitors, detections, recognitions = struct.unpack_from("<III", metrics, 16 + 19 * 8)
            result = reply(103, token)
            require(monitors == 2 and detections and recognitions, "Incomplete OCR processing")
            require(struct.unpack_from("<Iiiii", result, 16) == (2, -640, 0, 640, 192), "Lost desktop origin")
            decoded = subprocess.run([decoder, "--native-app-stdout"], input=result, stdout=subprocess.PIPE,
                                     timeout=10, check=True, creationflags=subprocess.CREATE_NO_WINDOW).stdout
            magic, size, count, _, _, words, _, _, session, request = struct.unpack_from("<8IQQ", decoded)
            require(magic == 0x314E414F and (session, request) == token, "Bad app document authority")
            # The first line is upright black text on uniform paper. Read
            # its first palette and drawing state after the length-framed line.
            source = decoded[48:48 + size]
            version, lines, length = struct.unpack_from("<III", source)
            require(0x34534C4F <= version <= 0x36534C4F and lines >= 2, "Missing drawing metadata")
            flags, ink, paper, drawing = struct.unpack_from("<IIII", source, 12 + length)
            require(flags == 1 and ink < paper and drawing in (4, 5),
                    "Expected measured colors and approximate drawing without fill authority")
            text = decoded[48 + size:].decode("utf-16le")
            require(len(text) == count and words >= 8 and text.count("Open the calendar") == 2,
                    "Both screens must reach the Read document")
            if amd and serial == 1:
                # Expire the GPU timer while the worker is still alive.
                # Acknowledgement precedes any attempt to reload the models.
                first_document = text
                send(worker, 4, (0, 3), (1536 << 8) | 2)
                released = reply(108, (0, 3))
                require(struct.unpack_from("<QII", released, 16) == (0, 0, 1),
                        "AMD GPU model eviction not acknowledged")
                send(worker, 4, parameter=policy)
            elif amd:
                require(first_document == text, "AMD document changed after driver revalidation")
        send(worker, 4, (0, 1), 1536 << 8)
        state = reply(108, (0, 1))
        require(struct.unpack_from("<QII", state, 16) == (0, 0, 0), "Model release not acknowledged")
        send(worker, 5)
        require(worker.wait(10) == 0 and not worker.stdout.read(), "Unexpected terminal output")
        print(f"Preloading two generated monitors took {preload_ms:.2f} ms from request to acknowledgement.")
        print("Two generated monitors, two snapshots, verified Read text and model release passed.")
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


def main() -> None:
    from PIL import Image, ImageDraw, ImageFont
    exe, decoder = map(Path, sys.argv[1:])
    canvas = Image.new("RGB", (640, 192), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts/segoeui.ttf"), 28)
    for y, text in enumerate(("Open the calendar", "Read the next page", "Save this document")):
        draw.text((40, 14 + y * 54), text, font=font, fill="black")
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        path = Path(tmp) / "generated.bgra"
        path.write_bytes(canvas.convert("RGBA").tobytes("raw", "BGRA"))
        check(exe, decoder, path)


if __name__ == "__main__":
    main()

"""No drivers or subprocesses. Exercise the strict AMD test harness with fabricated ORP3 replies."""
import io
import os
import struct
import unittest
from unittest.mock import patch

from directml_worker_protocol import receive


def packet(kind, message=b"", token=(0, 0)):
    payload = struct.pack("<QQI", *token, len(message)) + message
    return struct.pack("<III", 0x3350524F, len(payload), kind) + payload


class Replies:
    def __init__(self, data=b"", code=78):
        self.stdout = io.BytesIO(data)
        self.code = code

    def wait(self, timeout):
        return self.code


class StartupTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("OKUREAD_DIRECTML_REQUIRE_EXECUTION", None)

    def test_only_silent_startup_decline_can_skip(self):
        with self.assertRaises(SystemExit) as stopped:
            receive(Replies(), 101, strict_startup=True)
        self.assertEqual(stopped.exception.code, 77)
        for replies in (Replies(code=1), Replies(b"x"), Replies(packet(102)), Replies(packet(104))):
            with self.assertRaises(RuntimeError):
                receive(replies, 101, strict_startup=True)
        os.environ["OKUREAD_DIRECTML_REQUIRE_EXECUTION"] = "1"
        with self.assertRaises(RuntimeError):
            receive(Replies(), 101, strict_startup=True)

    def test_failure_after_ready_is_never_a_skip(self):
        message = b"No compatible graphics device is available."
        for tail in (b"", packet(104, message), packet(102) + packet(104, message)):
            replies = Replies(packet(101) + tail)
            receive(replies, 101, strict_startup=True)
            with self.assertRaises(RuntimeError):
                receive(replies, 106, strict_startup=True)
        # Preserve the existing optional DirectML test policy.
        with self.assertRaises(SystemExit) as stopped:
            receive(Replies(packet(104, message)), 106)
        self.assertEqual(stopped.exception.code, 77)

    def test_status_requires_correct_request(self):
        token = (7, 11)
        ack = packet(106, token=token)
        self.assertEqual(receive(Replies(packet(102, token=token) + ack), 106, token,
                                 strict_startup=True), ack[12:])
        with self.assertRaisesRegex(RuntimeError, "authority"):
            receive(Replies(packet(102) + ack), 106, token, strict_startup=True)


if __name__ == "__main__":
    unittest.main()

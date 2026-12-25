"""Offline coverage for low-resource Local MTP preparation."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPO = Path(__file__).resolve().parents[3]
with mock.patch.dict(sys.modules), mock.patch.object(sys, "path", [
    str(REPO / "scripts/qwen_exo"), str(REPO / "local/terminal/tools"),
    str(REPO / "local/terminal"), *sys.path,
]):
    import local_draft
    from strata_control import tls

    with mock.patch.object(tls, "install"):
        import mtp_fetch


class LocalMtpTest(unittest.TestCase):
    def test_only_fetch_receives_low_resource(self):
        for low in (False, True):
            with self.subTest(low=low), tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                local_draft.subprocess, "run", side_effect=[None, RuntimeError("stop at verify")]
            ) as run:
                with self.assertRaisesRegex(RuntimeError, "stop at verify"):
                    local_draft.draft_args(Path(tmp), "mtp", prepare=True, plan=False, low_resource=low)
                fetch, verify = (c.args[0] for c in run.call_args_list)
                self.assertIn("fetch", fetch)
                self.assertEqual("--low-resource" in fetch, low)
                self.assertIn("verify", verify)
                self.assertNotIn("--low-resource", verify)

    def test_slow_transfer_and_idle_timeout(self):
        clock = mock.Mock(return_value=0)
        progress = mtp_fetch.Progress(5_214_301_696, out=io.StringIO(), clock=clock)
        clock.return_value = mtp_fetch.WINDOW_S
        progress.add(90_000_000)
        exit_fn = mock.Mock()
        low = mtp_fetch.Watchdog(progress, "test", exit_fn=exit_fn, out=io.StringIO(), low_resource=True)
        with mock.patch.dict(os.environ, {"STRATA_MTP_MAX_MIN": ""}):
            self.assertEqual(mtp_fetch.verdict(progress, "test", mtp_fetch.max_minutes())[0], "giveup")
            self.assertIsNone(low.check())
            exit_fn.assert_not_called()
            clock.return_value += mtp_fetch.GIVE_UP_IDLE_S
            self.assertEqual(low.check()[0], "giveup")
            exit_fn.assert_called_once_with(mtp_fetch.SLOW)
        for value in ("0", "15"):
            with mock.patch.dict(os.environ, {"STRATA_MTP_MAX_MIN": value}):
                self.assertEqual(mtp_fetch.max_minutes(low_resource=True), float(value))

    def test_bounded_ranges_and_resume(self):
        self.assertEqual(mtp_fetch.pick_chunk(1 << 30, 16), 64 << 20)
        for workers in (1, 8, 16, 32):
            self.assertEqual(mtp_fetch.pick_chunk(3 << 30, workers, low_resource=True), 16 << 20)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = {"name": "mtp.example", "bytes": 6, "start": 100, "end": 105, "shard": "part"}
            inventory = {"repo": mtp_fetch.REPO, "tensors": [row]}
            (folder / "mtp-inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
            (folder / "tensors").mkdir()
            raw = folder / "tensors/mtp.example.bin"
            raw.write_bytes(b"abc")
            pins = {"mtp.example": hashlib.sha256(b"abcdef").hexdigest()}
            with mock.patch.object(mtp_fetch, "Watchdog"), mock.patch.object(mtp_fetch, "_PROGRESS", [None]), \
                 mock.patch.object(mtp_fetch, "ranged", return_value=[b"def"]) as ranges:
                mtp_fetch.fetch(tmp, None, pins, low_resource=True)
                self.assertEqual(ranges.call_args.args[1:4], (103, 105, 16 << 20))
            self.assertEqual(mtp_fetch.verify(tmp, pins), [])
            raw.write_bytes(b"bad")
            self.assertEqual(mtp_fetch.verify(tmp, pins), ["mtp.example"])

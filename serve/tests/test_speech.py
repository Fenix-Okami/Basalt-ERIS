"""Exercise the actual router, pipes, cancellation and HTTP response framing without a GPU."""
import json
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

from serve.engine.errors import ClientGone
from serve.engine.speech import speech_config
from serve.service_speech import SpeechService
from serve.tests import test_router

ROUTE = "/v1/audio/speech"
WORKER = r"""
import json, sys
def send(data=b"", **fields):
    sys.stdout.buffer.write(json.dumps(dict(fields, size=len(data))).encode()+b"\n"+data)
    sys.stdout.buffer.flush()
assert "load" in json.loads(sys.stdin.buffer.readline())
send(ready=1)
for line in sys.stdin.buffer:
    req = json.loads(line)
    if req["input"] == "long":
        send(error="input", message="exceeds context")
        continue
    data = b"audio\n\x00\xff"
    if req["response_format"] == "pcm":
        send(data[:4], chunk=True)
        send(data[4:], chunk=True)
        data = b""
    send(data, done=True, stats={"frames": 2, "end": "eos"})
"""


class SpeechRouter(test_router.Base):
    NAMES = ("chat",)

    def make_router(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        worker = root / "worker.py"
        worker.write_text(WORKER, encoding="utf-8")
        self.manifest = root / "basalt-speech.json"
        self.config = {key: worker.name for key in ("worker", "pack", "library", "tower", "codec", "bridge")}
        self.config.update(python=sys.executable, voices={"demo": worker.name}, context=256)
        self.manifest.write_text(json.dumps(self.config), encoding="utf-8")
        self.args = SimpleNamespace(idle_unload=0, min_free_vram_mib=0, min_free_vram_wait=0, gpu="0",
                                    gpu_mode="", mock_engine=False, engine_bin=str(root / "basalt"),
                                    model=str(worker), alias="voice")
        self.voice = SpeechService(self.args, speech_config(self.args, [], []), None)
        self.addCleanup(self.voice.engine.close)
        self.svcs["voice"] = self.voice
        return super().make_router()

    def audio(self, **fields):
        conn = self.conn()
        try:
            body = {"model": "voice", "input": "Hello", "seed": 12, **fields}
            conn.request("POST", ROUTE, body=json.dumps(body), headers={"Content-Type": "application/json"})
            res = conn.getresponse()
            return res.status, res.read(), dict(res.getheaders())
        finally:
            conn.close()

    def test_swap_and_binary_responses(self):
        status, model, _ = self.get("/v1/models/voice")
        self.assertEqual(status, 200)
        self.assertEqual(model["architecture"]["output_modalities"], ["audio"])
        self.assertEqual(model["speech"]["voices"], ["auto", "demo"])
        for fmt, mime in (("mp3", "audio/mpeg"), ("pcm", "application/octet-stream"), ("wav", "audio/wav")):
            status, payload, headers = self.audio(voice="demo", response_format=fmt)
            self.assertEqual((status, payload), (200, b"audio\n\x00\xff"))
            self.assertEqual(headers["Content-Type"], mime)
            self.assertEqual(headers["X-Audio-Seed"], "12")
            if fmt != "pcm":
                self.assertEqual(headers["X-Audio-Frames"], "2")
            self.assertEqual(self.get("/v1/status")[1]["speech"]["last"]["frames"], 2)
        self.assertEqual(self.chat("chat")[0], 200)
        self.assertFalse(self.voice.engine.alive())
        self.assertEqual(self.audio()[0], 200)
        self.assertFalse(self.engines["chat"].alive())
        self.assertEqual(self.post("/v1/unload", {"model": "voice"})[0], 200)
        self.assertFalse(self.voice.engine.alive())

    def test_reject_before_eviction(self):
        self.assertEqual(self.chat("chat")[0], 200)
        for fields in (dict(voice="../voice"), dict(input=" "), dict(speed=True), dict(model="chat"),
                       dict(max_frames=256), dict(seed=-1), dict(response_format="x"), dict(worker="./a.py")):
            self.assertEqual(self.audio(**fields)[0], 400)
        self.assertEqual(self.chat("voice")[0], 400)
        self.assertEqual(self.audio(model="unknown")[0], 404)
        self.assertTrue(self.engines["chat"].alive())
        self.assertIsNone(self.voice.engine.proc)

    def test_worker_error_and_cancel_do_not_leak_data(self):
        self.assertEqual(self.audio(input="long")[0], 400)
        proc = self.voice.engine.proc
        self.assertEqual(self.audio()[0], 200)
        self.assertIs(self.voice.engine.proc, proc)
        cancel = threading.Event()
        with self.assertRaises(ClientGone):
            self.voice.engine.synthesize({"input": "ok", "response_format": "pcm"}, cancel, lambda _: cancel.set())
        self.assertFalse(self.voice.engine.alive())
        self.assertEqual(self.audio()[1], b"audio\n\x00\xff")

    def test_alternate_pack_requires_operator_registration(self):
        alternate = self.manifest.with_name("second.basalt")
        alternate.touch()
        self.args.model = str(alternate)
        with self.assertRaisesRegex(ValueError, "differs"):
            speech_config(self.args, [], [])
        for entry, message in ((alternate.name, "list"), (["absent.basalt"], "missing"), (["worker.py"], "differs")):
            self.config["additional_packs"] = entry
            self.manifest.write_text(json.dumps(self.config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                speech_config(self.args, [], [])
        self.config["additional_packs"] = [alternate.name]
        self.manifest.write_text(json.dumps(self.config), encoding="utf-8")
        self.assertEqual(speech_config(self.args, [], [])["speech"]["pack"], str(alternate.resolve()))
        self.args.model = self.manifest.with_name("worker.py")
        self.assertEqual(speech_config(self.args, [], [])["speech"]["pack"], str(self.args.model.resolve()))
        other = self.manifest.parent / "other"
        other.mkdir()
        (other / alternate.name).touch()
        self.config["additional_packs"] = ["other/" + alternate.name]
        self.manifest.write_text(json.dumps(self.config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "share the checkpoint"):
            speech_config(self.args, [], [])

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            speech_config(self.args, ["--kv", "fp8"], [])
        self.config["voices"] = {"auto": "worker.py"}
        self.manifest.write_text(json.dumps(self.config), encoding="utf-8")
        with self.assertRaises(ValueError):
            speech_config(self.args, [], [])

"""Exercise the actual router, pipes, cancellation and HTTP response framing without a GPU."""
import base64
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from serve.engine.errors import ClientGone
from serve.engine.speech import speech_config
from serve.service_speech import SpeechService
from serve.tests import test_router
from serve.voices import Voices

ROUTE = "/v1/audio/speech"
WORKER = r"""
import json, sys
def send(data=b"", **fields):
    sys.stdout.buffer.write(json.dumps(dict(fields, size=len(data))).encode()+b"\n"+data)
    sys.stdout.buffer.flush()
first = json.loads(sys.stdin.buffer.readline())
if "encode" in first:
    from pathlib import Path
    folder = Path(first["encode"]["folder"])
    if (folder / "recording").read_bytes() == b"noise":
        send(error="there is no speech in this recording")
    else:
        (folder / "sample.wav").write_bytes(b"RIFF")
        (folder / "voice.safetensors").write_bytes(b"codes")
        send(seconds=2.04)
    sys.exit()
send(load={"percent": 40})
send(ready=first["load"].get("context") == 255 and 1 or 2, info={"spill_total": 4, "cards": "0:1:0.0/4/-/512/-"})
send(map="XMAP experts 4 0000 5,0,0,1")
held = {}
def speak(req, together):
    data = b"audio\n\x00\xff"
    if req["response_format"] == "pcm":
        send(data[:4], id=req["id"], chunk=True)
        send(data[4:], id=req["id"], chunk=True)
        data = b""
    if req["input"] == "echo":
        data = json.dumps(req).encode()
    send(data, id=req["id"], stats={"frames": 2, "end": "eos", "batch_size": together, "first_pcm_s": .25,
                                    "prefill_s": .1, "decode_s": .2})
for line in sys.stdin.buffer:
    req = json.loads(line)
    if "cancel" in req:
        held.pop(req["cancel"], None)
        continue
    if req["input"] == "long":
        send(id=req["id"], error="exceeds context")
        continue
    if req["input"] == "die":
        sys.exit(1)
    send(id=req["id"], start=len(held), prompt_rows=7)
    send(id=req["id"], frames=1)
    if req["input"].startswith("together"):     # answered once two are there, the last first
        held[req["id"]] = req
        if len(held) == 2:
            for r in reversed(list(held.values())):
                speak(r, 2)
            held.clear()
    elif req["input"] == "hold":
        held[req["id"]] = req
    else:
        speak(req, 1)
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
        self.config.update(python=sys.executable, voices={"demo": worker.name}, context=256, batch_size=2)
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
            body = {k: v for k, v in {"model": "voice", "input": "Hello", "seed": 12, **fields}.items() if v is not None}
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
        for fmt, mime in (("mp3", "audio/mpeg"), ("pcm", "application/octet-stream"), ("wav", "audio/wav"),
                          ("flac", "audio/flac")):
            status, payload, headers = self.audio(voice="demo", response_format=fmt)
            self.assertEqual((status, payload), (200, b"audio\n\x00\xff"))
            self.assertEqual(headers["Content-Type"], mime)
            self.assertEqual(headers["X-Audio-Seed"], "12")
            if fmt != "pcm":
                self.assertEqual(headers["X-Audio-Frames"], "2")
                self.assertEqual(headers["X-Audio-Batch-Size"], "1")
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
                       dict(max_frames=256), dict(seed=-1), dict(response_format="x"), dict(worker="./a.py"),
                       dict(instructions="[calm]"), dict(instructions="x" * 201), dict(voice=[]), dict(voice=["demo", 3]),
                       dict(voice=["demo"] * 17)):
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
            self.voice.engine.synthesize({"input": "hold", "response_format": "pcm"}, cancel, lambda *_: cancel.set())
        self.assertIs(self.voice.engine.proc, proc)
        self.assertEqual(self.voice.engine.calls, {})
        self.assertEqual(self.audio()[1], b"audio\n\x00\xff")
        self.assertEqual(self.audio(input="die")[0], 503)
        self.assertEqual(self.audio()[0], 200)
        self.assertIsNot(self.voice.engine.proc, proc)

    def test_requests_are_spoken_together(self):
        got = {}
        threads = [threading.Thread(target=lambda n=n: got.update({n: self.audio(input=f"together {n}", seed=n)})) for n in (1, 2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        for n in (1, 2):
            self.assertEqual((got[n][0], got[n][2]["X-Audio-Batch-Size"], got[n][2]["X-Audio-Seed"]), (200, "2", str(n)))

    def test_a_full_batch_queues(self):
        cancel = threading.Event()
        request = {"input": "hold", "response_format": "wav", "max_frames": 9}
        def hold():
            with self.assertRaises(ClientGone):
                self.voice.synthesize(request, cancel, None)
        threads = [threading.Thread(target=hold) for _ in range(3)]
        for t in threads:
            t.start()
        for _ in range(200):
            rows, queue = self.voice.slot_table()
            if len(queue) == 1 and sum(r["state"] != "idle" for r in rows) == 2:
                break
            time.sleep(.05)
        self.assertEqual([q["text"] for q in queue], ["hold"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.voice.unload(), "busy")
        cancel.set()
        for t in threads:
            t.join(20)
        self.assertEqual((self.voice.live_reqs, self.voice.waiting, self.voice.status["queued"]), ({}, {}, 0))

    def test_console_and_monitor(self):
        status, payload, _ = self.audio(model=None, input="echo", instructions=" icy   calm ", voice=["demo", {"id": "DEMO"}])
        self.assertEqual(status, 200)
        sent = json.loads(payload)
        self.assertEqual((sent["instructions"], len(sent["voices"])), ("icy calm", 2))
        metrics = self.voice.metrics()
        self.assertTrue(metrics["speech"])
        self.assertEqual(metrics["engine"]["expert_total"], 4)
        self.assertEqual(metrics["experts_map"]["total"], 4)
        self.assertEqual(metrics["requests"][0]["ttft_s"], .25)
        record = self.get("/api/monitor")[1]["requests"][0]
        self.assertEqual((record["state"], record["speech"], record["audio"]), ("completed", True, True))
        self.assertEqual(record["usage"]["completion_tokens"], 2)
        res = self.raw("GET", f"/api/monitor/audio?id={record['id']}")
        self.assertEqual(res[:2], (200, payload))
        self.assertEqual(self.raw("GET", "/api/monitor/audio?id=x")[0], 404)
        self.audio(input="long")
        record = self.get("/api/monitor")[1]["requests"][0]
        self.assertEqual((record["state"], record["error"]["message"]), ("error", "exceeds context"))

    def raw(self, method, path, body=None):
        conn = self.conn()
        try:
            conn.request(method, path, body=json.dumps(body) if body else None, headers={"Content-Type": "application/json"})
            res = conn.getresponse()
            return res.status, res.read(), dict(res.getheaders())
        finally:
            conn.close()

    def test_saved_voices(self):
        route = "/v1/audio/voices"
        sound = base64.b64encode(b"sound").decode()
        voice = {"name": " My  voice ", "text": "These words.", "audio": sound}
        self.assertEqual([v["name"] for v in self.get(route)[1]["data"]], ["demo"])
        status, made, _ = self.raw("POST", route, voice)
        self.assertEqual((status, json.loads(made)["name"], json.loads(made)["seconds"]), (201, "My voice", 2.0))
        self.assertIsNone(self.voice.engine.proc)
        self.assertEqual(self.raw("POST", route, voice)[0], 409)
        for bad in ({**voice, "name": "auto"}, {**voice, "name": "../x"}, {**voice, "name": "b", "text": " "},
                    {**voice, "name": "b", "audio": "?"}, {"name": "b"},
                    {**voice, "name": "b", "audio": base64.b64encode(b"noise").decode()}):
            self.assertEqual(self.raw("POST", route, bad)[0], 400)
        sent = json.loads(self.audio(input="echo", voice="my VOICE")[1])
        self.assertEqual(Path(sent["voices"][0]).read_bytes(), b"codes")
        folder = self.manifest.with_name("saved-voices")
        self.assertEqual(len(list(folder.iterdir())), 1)
        self.assertEqual(self.raw("GET", route + "/My%20voice/sample")[1], b"RIFF")
        self.assertEqual([v["name"] for v in Voices(self.voice.engine.config, None).list()], ["My voice", "demo"])
        for method, path, want in (("GET", "/demo/sample", 400), ("DELETE", "/demo", 400), ("GET", "/none/sample", 404),
                                   ("DELETE", "/none", 404), ("DELETE", "/My%20voice", 200)):
            self.assertEqual(self.raw(method, route + path)[0], want, path)
        self.assertEqual(list(folder.iterdir()), [])
        self.assertEqual(self.audio(voice="My voice")[0], 400)

    def test_an_old_worker_is_named(self):
        self.voice.engine.config["context"] = 255
        status, body, _ = self.audio()
        self.assertEqual(status, 503)
        self.assertIn(b"another version", body)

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
        for change in ({"voices": {"auto": "worker.py"}}, {"voices": {"a": "worker.py", "A": "worker.py"}}, {"batch_size": 1},
                       {"runtime": "absent"}):
            self.manifest.write_text(json.dumps({**self.config, **change}), encoding="utf-8")
            with self.assertRaises(ValueError):
                speech_config(self.args, [], [])

"""Audio-only model service. Admission, swapping and idle unload belong to Basalt."""
from __future__ import annotations

import collections
import io
import secrets
import threading
import time
import wave

from serve.engine.errors import ClientGone, EngineDied
from serve.engine.speech import SpeechEngine
from serve.service import Service
from serve.service_core import RATE_SAMPLES
from serve.voices import Voices

FORMATS = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac", "pcm": "application/octet-stream"}
RATE = 44100
DIRECTION = 200               # characters that say how to speak
VOICES = {}                   # by folder


class SpeechService(Service):
    def __init__(self, args, cfg, logs):
        super().__init__(SpeechEngine(cfg["speech"]), None, None, model_name=cfg["model_name"],
                         grammar=False, grammar_engine=False)
        self.logs = logs
        self.gpu_indices, self.gpu_index = [0], 0
        self.card = {"gpus": 1, "gpu_ids": [0], "slots": self.engine.batch}
        self.idle_unload_s = args.idle_unload or 0
        self.min_free_vram_mib = args.min_free_vram_mib or 0
        self.min_free_vram_wait_s = args.min_free_vram_wait or 0
        # one manifest serves every speech model, so a voice saved with one is there for all
        self.voices = VOICES.setdefault(cfg["speech"]["voice_folder"], Voices(cfg["speech"], self.engine.encode))
        self.admission = threading.Condition()

    def reasoning_entry(self):
        return {"supported_efforts": [], "default_effort": None}

    def model_entry(self):
        row = super().model_entry()
        row["architecture"]["output_modalities"] = ["audio"]
        row["speech"] = {"voices": self.voices.names(), "formats": list(FORMATS), "sample_rate": RATE,
                         "batch_size": self.engine.batch}
        return row

    def v1_status(self):
        status = super().v1_status()
        status["structured_output"] = {"formats": [], "constrained_decoding": False}
        status["speech"] = {"last": self.engine.last, "voices": self.voices.names()}
        return status

    def metrics(self, include_slots: bool = False) -> dict:
        return {**super().metrics(include_slots), "speech": True}

    def validate_speech(self, req):
        extra = set(req) - {"model", "input", "voice", "instructions", "response_format", "seed", "max_frames", "speed"}
        if extra:
            raise ValueError("unsupported speech fields: " + ", ".join(sorted(extra)))
        text = req.get("input")
        if not isinstance(text, str) or not text.strip() or len(text) > 8192:
            raise ValueError("input must contain 1..8192 characters")
        how = req.get("instructions") or ""
        if not isinstance(how, str) or len(how := " ".join(how.split())) > DIRECTION or set(how) & set("[]<>"):
            raise ValueError(f"instructions: at most {DIRECTION} characters that say how to speak, without [ ] < >")
        try:
            (text + how).encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid UTF-8 input") from None
        voice = req.get("voice")
        voices = self.voices.paths("auto" if voice is None else voice)
        fmt = req.get("response_format", "mp3")
        if not isinstance(fmt, str) or fmt not in FORMATS:
            raise ValueError("response_format must be mp3, wav, flac or pcm")
        if isinstance(req.get("speed"), bool) or req.get("speed", 1) != 1:
            raise ValueError("only speed 1 is supported")
        seed = req.get("seed", secrets.randbits(63))
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        limit = req.get("max_frames", self.engine.max_context - 1)
        if type(limit) is not int or not 1 <= limit < self.engine.max_context:
            raise ValueError("max_frames must be positive and below the model context")
        return dict(input=text, instructions=how, voices=voices, response_format=fmt, seed=seed, max_frames=limit)

    def _admit(self, st, rate, request, cancel, live, path):
        """Wait in order of arrival for one of the lanes that the worker speaks together."""
        key = object()
        with self.status_lock:
            self.status["queued"] += 1
            self.waiting[id(key)] = {"api": "speech", "model": self.model, "prompt_tokens": None, "live": live,
                                     "text": request["input"], "started": time.time()}
        with self.admission:
            while True:
                with self.status_lock:
                    if len(self.live_reqs) < self.engine.batch and next(iter(self.waiting)) == id(key):
                        break
                if cancel.is_set() or self.stopping.is_set():
                    self._unqueue(key)
                    self.admission.notify_all()
                    raise ClientGone
                self.admission.wait(.1)
            self._start_request(st, rate, True, key, path, (), request["max_frames"], live)
            st["api"] = "speech"
            self.admission.notify_all()

    def synthesize(self, request, cancel, sink, live=None, path="/v1/audio/speech"):
        """Speak with whatever else is spoken. Returns the audio and the worker's figures; `sink` gets PCM as it comes."""
        arrived = time.time()
        st, rate, rows, finish = {}, collections.deque(maxlen=RATE_SAMPLES), 0, "error"
        self._admit(st, rate, request, cancel, live, path)
        before, admitted = self.engine.last, time.time()

        def event(reply, data):
            nonlocal rows
            now = time.time()
            with self.status_lock:
                if "start" in reply:
                    rows = reply["prompt_rows"]
                    st.update(slot=reply["start"], prompt_tokens=rows, phase="speaking")
                elif "frames" in reply:
                    st["first_token"] = st["first_token"] or now    # until the worker says when the sound began
                    st["generated"] = reply["frames"]
                    rate.append((now, reply["frames"]))
            if "frames" in reply:
                self.monitor.first_sound()
            if data:
                sink(data)

        try:
            with self.fifo:
                self.ensure_loaded()
            with self.status_lock:
                st["started"] = time.time()         # a load is no part of the time to the first sound
            data, stats = self.engine.synthesize(request, cancel, event)
            finish = "stop" if stats["end"] == "eos" else "length"
            with self.status_lock:
                st["generated"] = stats["frames"]
                st["first_token"] = st["started"] + stats["first_pcm_s"]
                st["pass_counts"] = {"prompt_ms": stats["prefill_s"] * 1000, "decode_ms": stats["decode_s"] * 1000,
                                     "generated": stats["frames"], "reused": 0}
            return data, stats
        except (ClientGone, OSError):
            finish = "cancel"
            raise
        finally:
            timings = self._settle_request(
                st, True, path, ids=range(rows), n=st["generated"], finish=finish, cancel=cancel, before=before,
                reused0=None, prompt_ms0=None, arrived=arrived, admitted=admitted, kv_refused=None,
                cut_thinking=False, raw_ids=None)
            self.monitor.note_timings(timings)
            self.monitor.note(usage={"prompt_tokens": rows, "completion_tokens": st["generated"],
                                     "total_tokens": rows + st["generated"]})
            with self.admission:
                self.admission.notify_all()


def speech_service(router):
    """The speech model that a request without a model name means: the one shown, or else the first."""
    return next((s for s in (router.shown(), *router.services) if isinstance(s, SpeechService)), None)


def wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    return out.getvalue()


def speech_response(handler, req):
    """Stream raw s16le immediately. Encoded responses carry exact lengths and timings."""
    svc = handler.svc
    if not isinstance(svc, SpeechService):
        raise ValueError("this model does not produce speech")
    request = svc.validate_speech(req)
    svc.monitor.begin("/v1/audio/speech", req, speech=True)
    handler._open_live("speech-" + secrets.token_hex(12), req)
    handler._take_turn()
    fmt = request["response_format"]
    streamed = []                       # the PCM sent so far, for the page's player

    def headers(size=None, stats=None):
        handler.send_response(200)
        handler.send_header("Content-Type", FORMATS[fmt])
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Audio-Sample-Rate", str(RATE))
        handler.send_header("X-Audio-Seed", str(request["seed"]))
        if size is not None:
            handler.send_header("Content-Length", str(size))
            handler.send_header("X-Audio-Batch-Size", str(stats["batch_size"]))
            handler.send_header("X-Audio-Frames", str(stats["frames"]))
            handler.send_header("X-Audio-End", "eos" if stats["end"] == "eos" else "length")
        else:
            handler.close_connection = True
            handler.send_header("Connection", "close")
        handler.end_headers()

    def chunk(pcm):
        if not streamed:
            headers()
        streamed.append(pcm)
        handler.wfile.write(pcm)
        handler.wfile.flush()

    try:
        data, stats = svc.synthesize(request, handler._client_cancel(), chunk, handler.live)
        svc.monitor.audio(*((wav(b"".join(streamed)), FORMATS["wav"]) if fmt == "pcm" else (data, FORMATS[fmt])))
        if fmt != "pcm":
            headers(len(data), stats)
            handler.wfile.write(data)
    except (OSError, ClientGone):
        handler.close_connection = True
        svc.monitor.fail("the client left")
        raise ClientGone from None
    except (ValueError, EngineDied) as e:
        if not streamed:
            raise
        svc.monitor.fail(str(e))
        handler.close_connection = True  # never append a JSON error to PCM


def voices_response(handler, router, method, path, body=b""):
    """The saved voices of the speech model, under /v1/audio/voices."""
    svc = speech_service(router)
    if svc is None:
        return handler._unsupported("/v1/audio")
    try:
        status, out = svc.voices.answer(method, path, body)
    except ValueError as e:
        status, out = 400, {"error": {"type": "invalid_request_error", "message": str(e)}}
    except (EngineDied, OSError) as e:
        status, out = 503, {"error": {"type": "server_error", "message": str(e)}}
    handler._json(status, out) if isinstance(out, dict) else handler._bytes(out, "audio/wav")

"""Audio-only model service. Admission, swapping and idle unload belong to Basalt."""
from __future__ import annotations

import secrets
import time

from serve.engine.errors import ClientGone, EngineDied
from serve.engine.speech import SpeechEngine
from serve.service import Service

FORMATS = {"mp3": "audio/mpeg", "wav": "audio/wav", "pcm": "application/octet-stream"}


class SpeechService(Service):
    def __init__(self, args, cfg, logs):
        super().__init__(SpeechEngine(cfg["speech"]), None, None, model_name=cfg["model_name"],
                         grammar=False, grammar_engine=False)
        self.logs = logs
        self.gpu_indices, self.gpu_index = [0], 0
        self.card = {"gpus": 1, "gpu_ids": [0], "slots": 1}
        self.idle_unload_s = args.idle_unload or 0
        self.min_free_vram_mib = args.min_free_vram_mib or 0
        self.min_free_vram_wait_s = args.min_free_vram_wait or 0
        self.voices = ["auto", *self.engine.config["voices"]]

    def reasoning_entry(self):
        return {"supported_efforts": [], "default_effort": None}

    def model_entry(self):
        row = super().model_entry()
        row["architecture"]["output_modalities"] = ["audio"]
        row["speech"] = {"voices": self.voices, "formats": list(FORMATS), "sample_rate": 44100}
        return row

    def v1_status(self):
        status = super().v1_status()
        status["structured_output"] = {"formats": [], "constrained_decoding": False}
        status["speech"] = {"last": self.engine.last, "voices": self.voices}
        return status

    def validate_speech(self, req):
        extra = set(req) - {"model", "input", "voice", "response_format", "seed", "max_frames", "speed"}
        if extra:
            raise ValueError("unsupported speech fields: " + ", ".join(sorted(extra)))
        text = req.get("input")
        if not isinstance(text, str) or not text.strip() or len(text) > 8192:
            raise ValueError("input must contain 1..8192 characters")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid UTF-8 input") from None
        voice = req.get("voice", "auto")
        if voice not in self.voices:
            raise ValueError("unknown voice, see the speech entry in /v1/models")
        fmt = req.get("response_format", "mp3")
        if not isinstance(fmt, str) or fmt not in FORMATS:
            raise ValueError("response_format must be mp3, wav or pcm")
        if isinstance(req.get("speed"), bool) or req.get("speed", 1) != 1:
            raise ValueError("only speed 1 is supported")
        seed = req.get("seed", secrets.randbits(63))
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        limit = req.get("max_frames", self.engine.max_context - 1)
        if type(limit) is not int or not 1 <= limit < self.engine.max_context:
            raise ValueError("max_frames must be positive and below the model context")
        return dict(input=text, voice=voice, response_format=fmt, seed=seed, max_frames=limit)

    def synthesize(self, request, cancel, sink):
        with self.status_lock:
            self.status["queued"] += 1
        acquired = False
        try:
            while not cancel.is_set() and not self.stopping.is_set():
                if self.fifo.acquire(timeout=.1):
                    acquired = True
                    break
        finally:
            with self.status_lock:
                self.status["queued"] -= 1
        if not acquired:
            raise ClientGone
        try:
            self.ensure_loaded()
            if cancel.is_set():
                raise ClientGone
            with self.status_lock:
                self.status.update(busy=True, started=time.time())
            return self.engine.synthesize(request, cancel, sink)
        finally:
            with self.status_lock:
                self.status.update(busy=False)
                self.status.pop("started", None)
                self.last_request_at = time.time()
            self.fifo.release()


def speech_response(handler, req):
    """Stream raw s16le immediately. Encoded responses carry exact lengths and timings."""
    svc = handler.svc
    if not hasattr(svc, "synthesize"):
        raise ValueError("this model does not produce speech")
    request = svc.validate_speech(req)
    handler._open_live("speech-" + secrets.token_hex(12), req)
    handler._take_turn()
    fmt = request["response_format"]
    started = False

    def headers(size=None, stats=None):
        nonlocal started
        started = True
        handler.send_response(200)
        handler.send_header("Content-Type", FORMATS[fmt])
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Audio-Sample-Rate", "44100")
        handler.send_header("X-Audio-Seed", str(request["seed"]))
        if size is not None:
            handler.send_header("Content-Length", str(size))
            handler.send_header("X-Audio-Frames", str(int(stats["frames"])))
            handler.send_header("X-Audio-End", "eos" if stats["end"] == "eos" else "length")
        else:
            handler.close_connection = True
            handler.send_header("Connection", "close")
        handler.end_headers()

    def chunk(pcm):
        if not started:
            headers()
        handler.wfile.write(pcm)
        handler.wfile.flush()

    try:
        data, stats = svc.synthesize(request, handler._client_cancel(), chunk)
        if fmt != "pcm":
            headers(len(data), stats)
            handler.wfile.write(data)
    except (OSError, ClientGone):
        handler.close_connection = True
        raise ClientGone from None
    except (ValueError, EngineDied):
        if not started:
            raise
        handler.close_connection = True  # never append a JSON error to PCM

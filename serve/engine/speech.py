"""A process-owned, single-stream speech engine for the regular model router."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from serve.engine import lifeline
from serve.engine.errors import ClientGone, EngineDied, EngineStartError, EngineStuck
from serve.engine.vision import gpu_text


def speech_config(args, own, cli):
    """Only the operator-installed manifest can select the runtime, DLLs and voices."""
    if args.mock_engine:
        raise ValueError("speech needs the real engine")
    if gpu_text(args.gpu) not in ("", "0", "auto") or gpu_text(args.gpu_mode) in ("pool", "split"):
        raise ValueError("speech requires one local GPU, device 0")
    if own or cli:
        raise ValueError("configure speech context in basalt-speech.json and omit chat engine flags")
    manifest = Path(args.engine_bin).resolve().with_name("basalt-speech.json")
    raw = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("expected a speech runtime object")

    def path(name, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"invalid speech path for {name}")
        p = (manifest.parent / value).resolve()
        if not p.is_file():
            raise ValueError(f"missing speech {name} at {p}")
        return str(p)

    files = {k: path(k, raw.get(k)) for k in ("python", "worker", "pack", "library", "tower", "codec", "bridge")}
    # A shared tokenizer, embedding table, tower and codec can serve multiple backbone quantizations.
    extra = raw.get("additional_packs", [])
    if not isinstance(extra, list):
        raise ValueError("additional_packs must be a list of installed speech packs")
    packs = [Path(files["pack"]), *(Path(path("pack", value)) for value in extra)]
    if any(p.parent != packs[0].parent for p in packs[1:]):
        raise ValueError("additional speech packs must share the checkpoint directory")
    selected = Path(args.model).resolve()
    if selected not in packs:
        raise ValueError("speech model differs from the installed runtime pack")
    files["pack"] = str(selected)
    voices = raw.get("voices", {})
    if not isinstance(voices, dict) or any(not v.strip() or v == "auto" for v in voices):
        raise ValueError("voices must map names to saved voices, with auto reserved")
    files["voices"] = {v: path("voice", p) for v, p in voices.items()}
    context = raw.get("context", 4096)
    if type(context) is not int or not 64 <= context <= 4096:
        raise ValueError("speech context must be 64..4096")
    files["context"] = context
    if raw.get("cuda"):
        cuda = (manifest.parent / str(raw["cuda"])).resolve()
        if not cuda.is_dir():
            raise ValueError("invalid CUDA directory for speech")
        files["cuda"] = str(cuda)
    return {"speech": files, "model_name": args.alias or Path(args.model).stem, "items": [], "start_lines": []}


def read_replies(pipe, replies):
    """One reader per process. Retired processes can never reply to a new request."""
    try:
        while line := pipe.readline(65537):
            if len(line) > 65536 or not line.endswith(b"\n"):
                break
            header = json.loads(line)
            if not isinstance(header, dict):
                break
            n = header.get("size", 0)
            if type(n) is not int or not 0 <= n <= 32 * 1024 * 1024:
                break
            data = pipe.read(n) if n else b""
            if len(data) != n:
                break
            replies.put((header, data))
    except (ValueError, OSError):
        pass
    finally:
        replies.put(None)


class SpeechEngine:
    batch = 0
    unloaded = True

    def __init__(self, config):
        self.config = config
        self.max_context = config["context"]
        self.model_path = config["pack"]
        self.info = {}
        self.proc = None
        self.lock = threading.Lock()
        self.last = {}

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _reply(self, cancel, deadline):
        while True:
            if cancel is not None and cancel.is_set():
                raise ClientGone
            if time.monotonic() > deadline:
                raise EngineDied("speech worker timeout")
            try:
                reply = self.replies.get(timeout=.1)
            except queue.Empty:
                continue
            if reply is None:
                raise EngineDied("speech worker exited or sent an invalid reply")
            return reply

    def _send(self, message):
        try:
            self.proc.stdin.write(json.dumps(message, ensure_ascii=True).encode() + b"\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise EngineDied("speech worker pipe closed") from exc

    def restart(self, tries=None):
        with self.lock:
            self._stop()
            cfg = self.config
            env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUTF8="1")
            if "cuda" in cfg:
                base = Path(cfg["cuda"]) / "bin"
                env.update(CUDA_PATH=cfg["cuda"], PATH=os.pathsep.join([str(base / "x64"), str(base), env["PATH"]]))
            try:
                self.proc = lifeline.popen([cfg["python"], "-B", "-s", "-u", cfg["worker"]],
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
                self.replies = queue.SimpleQueue()
                self.reader = threading.Thread(target=read_replies, args=(self.proc.stdout, self.replies), daemon=True)
                self.reader.start()
                self._send({"load": cfg})
                hello, _ = self._reply(None, time.monotonic() + 180)
                if hello.get("ready") != 1:
                    raise EngineDied("speech initialization failed, check the local worker log")
            except (OSError, EngineDied) as e:
                self._stop(abort=True)
                raise EngineStartError(str(e)) from e
            self.known_ctx = self.max_context
            self.unloaded = False

    def _stop(self, abort=False):
        proc = self.proc
        if proc is None:
            return
        if abort and proc.poll() is None:
            proc.kill()
        try:
            proc.stdin.close()  # EOF asks the worker to free its model and exit
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired as exc:
                raise EngineStuck("the speech worker has not exited") from exc
        self.reader.join(timeout=2)
        proc.stdout.close()
        self.proc = None
        self.unloaded = True

    def unload(self):
        with self.lock:
            self._stop()

    def close(self):
        # Server shutdown can interrupt a request or a load, unlike a drained swap.
        proc = self.proc
        if proc and proc.poll() is None and self.lock.locked():
            proc.terminate()
        self.unload()

    def synthesize(self, request, cancel, sink):
        with self.lock:
            complete = False
            try:
                if not self.alive():
                    raise EngineDied("speech engine is not running")
                self._send(request)
                deadline = time.monotonic() + 180
                while True:
                    reply, data = self._reply(cancel, deadline)
                    if reply.get("error") == "input":
                        complete = True
                        raise ValueError(reply.get("message", "invalid speech input"))
                    if reply.get("chunk") and data and request["response_format"] == "pcm":
                        sink(data)
                    elif reply.get("done") and isinstance(reply.get("stats"), dict):
                        if bool(data) == (request["response_format"] == "pcm"):
                            raise EngineDied("unexpected speech payload")
                        complete = True
                        self.last = reply["stats"]
                        return data, self.last
                    else:
                        raise EngineDied("speech synthesis failed, check the local worker log")
            finally:
                if not complete:
                    # A cancelled or corrupt stream must never leave unread audio for the next caller.
                    self._stop(abort=True)

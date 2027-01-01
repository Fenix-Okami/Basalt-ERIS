"""A process-owned speech engine for the regular model router."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from serve.engine import lifeline
from serve.engine.console import ConsoleLines
from serve.engine.errors import ClientGone, EngineDied, EngineStartError, EngineStuck
from serve.engine.vision import gpu_text
from serve.voices import OWN

PROTOCOL = 2         # the messages that this server and its worker exchange
START_S = 180        # the longest load, or encoding of a voice
SILENCE_S = 180      # a request without a word from the worker for this long ends it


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
    if not isinstance(voices, dict) or any(not v.strip() or v.casefold() in OWN for v in voices):
        raise ValueError("voices must map names to saved voices, with auto and default reserved")
    if len({v.casefold() for v in voices}) != len(voices):
        raise ValueError("two voices have the same name")
    files["voices"] = {v: path("voice", p) for v, p in voices.items()}
    runtime = (manifest.parent / raw["runtime"]).resolve() if "runtime" in raw else Path(files["worker"]).parent
    if not runtime.is_dir():
        raise ValueError(f"missing speech runtime at {runtime}")
    files["runtime"] = str(runtime)
    files["voice_folder"] = str((manifest.parent / raw.get("voice_folder", "saved-voices")).resolve())
    width = raw.get("batch_size", 8)
    if type(width) is not int or width not in (2, 4, 8, 12, 16):
        raise ValueError("speech batch_size must be 2, 4, 8, 12 or 16")
    files["batch_size"] = width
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


def replies(pipe):
    """The worker's messages, each a JSON line and its bytes, until the pipe ends or breaks."""
    try:
        while line := pipe.readline(65537):
            if len(line) > 65536 or not line.endswith(b"\n"):
                return
            header = json.loads(line)
            n = header.pop("size")
            if type(n) is not int or not 0 <= n <= 32 * 1024 * 1024:
                return
            data = pipe.read(n) if n else b""
            if len(data) != n:
                return
            yield header, data
    except (ValueError, KeyError, AttributeError, OSError):
        return


def start_worker(cfg, **extra):
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUTF8="1", **extra)
    if "cuda" in cfg:
        base = Path(cfg["cuda"]) / "bin"
        env.update(CUDA_PATH=cfg["cuda"], PATH=os.pathsep.join([str(base / "x64"), str(base), env["PATH"]]))
    return lifeline.popen([cfg["python"], "-B", "-s", "-u", cfg["worker"]],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)


class SpeechEngine:
    """The worker process, which speaks up to `batch` requests together. Every message names its request."""
    unloaded = True

    def __init__(self, config):
        self.config = config
        self.batch = config["batch_size"]
        self.max_context = config["context"]
        self.model_path = config["pack"]
        self.info = {}
        self.load_status = {}
        self.console = ConsoleLines()
        self.proc = None
        self.lock = threading.Lock()        # starting and stopping the process
        self.pipe = threading.Lock()        # one message at a time, and the replies' queues
        self.calls = {}                     # request number -> its replies, None once the process is gone
        self.count = 0
        self.last = {}

    def alive(self):
        return self.proc is not None and self.calls is not None and self.proc.poll() is None

    def _send(self, message):
        try:
            with self.pipe:
                self.proc.stdin.write(json.dumps(message, ensure_ascii=True).encode() + b"\n")
                self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise EngineDied("speech worker pipe closed") from exc

    def _read(self, pipe, started):
        """One reader per process: a retired process can never reply to a new request."""
        try:
            for reply, data in replies(pipe):
                if "id" in reply:
                    with self.pipe:
                        call = self.calls.get(reply["id"])
                    if call is not None:            # a request whose client left has none
                        call.put((reply, data))
                elif "load" in reply:
                    self.load_status = reply["load"]
                elif "map" in reply:
                    self.console.feed(reply["map"])
                else:
                    started.put(reply)
        finally:
            with self.pipe:
                calls, self.calls = self.calls, None
            for call in (started, *calls.values()):
                call.put(None)

    def restart(self, tries=None):
        with self.lock:
            self._stop()
            self.load_status, self.console, started = {}, ConsoleLines(), queue.SimpleQueue()
            try:
                self.proc = start_worker(self.config)
                self.calls = {}
                self.reader = threading.Thread(target=self._read, args=(self.proc.stdout, started), daemon=True)
                self.reader.start()
                self._send({"load": self.config})
                try:
                    hello = started.get(timeout=START_S)
                except queue.Empty:
                    hello = None
                if hello is None or hello.get("ready") != PROTOCOL:
                    raise EngineDied("speech initialization failed, check the local worker log" if hello is None else
                                     "the speech worker of basalt-speech.json is from another version of this server")
            except (OSError, EngineDied) as e:
                self._stop(abort=True)
                raise EngineStartError(str(e)) from e
            self.info = hello["info"]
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
        # Server shutdown can interrupt requests or a load, unlike a drained swap.
        proc = self.proc
        if proc and proc.poll() is None and (self.calls or self.lock.locked()):
            proc.terminate()
        self.unload()

    def synthesize(self, request, cancel, event):
        """Have `request` spoken with the others. event(reply, data) gets what the worker says of it on the way.
        Returns the audio (none for pcm, which came as chunks) and its figures."""
        call = queue.SimpleQueue()
        with self.pipe:
            if self.proc is None or self.calls is None:
                raise EngineDied("speech engine is not running")
            self.count += 1
            number, proc = self.count, self.proc
            self.calls[number] = call
        done = False
        try:
            self._send({"id": number, **request})
            heard = time.monotonic()
            while True:
                if cancel.is_set():
                    raise ClientGone
                try:
                    got = call.get(timeout=.1)
                except queue.Empty:
                    if time.monotonic() - heard > SILENCE_S:
                        proc.kill()                 # nothing it says later can be trusted, the others hear of it too
                        raise EngineDied("speech worker timeout") from None
                    continue
                if got is None:
                    done = True
                    raise EngineDied("speech worker exited or sent an invalid reply")
                heard = time.monotonic()
                reply, data = got
                if "error" in reply:
                    done = True
                    raise ValueError(reply["error"])
                if "stats" in reply:
                    done = True
                    self.last = reply["stats"]
                    return data, self.last
                event(reply, data)
        finally:
            with self.pipe:
                if self.calls is not None:
                    self.calls.pop(number, None)
            if not done:
                try:
                    self._send({"cancel": number})
                except EngineDied:
                    pass

    def encode(self, recording, folder, text):
        """Make `folder` a voice from the bytes of a recording of `text`: sample.wav and voice.safetensors. Returns its
        seconds. Runs in a process of its own on the processor, whether the model is loaded or not."""
        proc = start_worker(self.config, CUDA_VISIBLE_DEVICES="-1")
        try:
            (folder / "recording").write_bytes(recording)
            message = {"encode": {"folder": str(folder), "text": text, **self.config}}
            out, _ = proc.communicate(json.dumps(message).encode() + b"\n", timeout=START_S)
            reply = next((r for r, _ in replies(io.BytesIO(out))), None)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise EngineDied("the voice encoder did not finish") from e
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            (folder / "recording").unlink(missing_ok=True)
        if reply is None:
            raise EngineDied("the voice encoder failed, check the local worker log")
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["seconds"]

"""The voices of a speech model: those its manifest names, and the saved ones, which the HTTP routes add and delete."""
from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from urllib.parse import quote, unquote

ROUTE = "/v1/audio/voices"
BODY_MAX = 30 << 20           # a minute of 24-bit stereo at 48 kHz in base64 is 23 MB
NAME = re.compile(r"[^\W_][\w .'-]{0,39}")
OWN = frozenset({"", "auto", "default"})        # the model picks a voice by itself
FRAMES_PER_S = 44100 / 2048


def codes_header(path) -> dict:
    """The transcript and the length of a .safetensors voice, from the file's JSON header."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(min(n, 1 << 20)))
    return {"text": header["__metadata__"]["transcript"].strip(),
            "seconds": round(header["codes"]["shape"][-1] / FRAMES_PER_S, 1)}


class Voices:
    """A saved voice is a folder with voice.json, sample.wav and voice.safetensors, what the codec makes of the sample."""

    def __init__(self, config, encode):
        self.folder, self.encode = Path(config["voice_folder"]), encode
        self.lock, self.saving = threading.Lock(), threading.Lock()
        self.voices = {}      # by case-folded name
        for name, path in config["voices"].items():
            try:
                about = codes_header(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                about = {"text": "", "seconds": None}        # the worker says what is wrong with it once it is used
            self.voices[name.casefold()] = {"name": name, **about, "built_in": True, "path": path}
        for path in sorted(self.folder.glob("*/voice.json")):
            try:
                self._add(path.parent)
            except (OSError, ValueError, KeyError, TypeError) as e:
                print(f"[server] warning: skipped the voice in {path.parent}: {e}", flush=True)

    def _add(self, folder):
        info = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
        voice = {**{k: info[k] for k in ("name", "text", "seconds", "created")}, "built_in": False,
                 "path": str(folder / "voice.safetensors")}
        with self.lock:
            if self.voices.setdefault(voice["name"].casefold(), voice) is not voice:
                raise ValueError(f"there is another voice named {voice['name']}")
        return self._shown(voice)

    @staticmethod
    def _shown(voice):
        return {k: v for k, v in voice.items() if k != "path"}

    def _find(self, name):
        with self.lock:
            voice = self.voices.get(name.casefold())
        if voice is None:
            raise KeyError(name)
        return voice

    def _saved(self, name):
        voice = self._find(name)
        if voice["built_in"]:
            raise ValueError(f"{voice['name']} belongs to the server's configuration: it has no sample and can't be deleted")
        return voice

    def names(self):
        with self.lock:
            return ["auto", *(v["name"] for v in self.voices.values())]

    def list(self):
        with self.lock:
            voices = sorted(self.voices.values(), key=lambda v: (v["built_in"], v["name"].casefold()))
        return [self._shown(v) for v in voices]

    def paths(self, voice) -> list[str]:
        """The files of a request's `voice`: a name, {"id": name}, or a list with one of these for each speaker."""
        if isinstance(voice, list) and not 1 <= len(voice) <= 16:
            raise ValueError("voice: 1 to 16 names, one for each speaker")
        names = [v.get("id") if isinstance(v, dict) else v for v in (voice if isinstance(voice, list) else [voice])]
        if not all(isinstance(v, str) for v in names):
            raise ValueError('voice: a name, {"id": name} or a list of them')
        if len(names) == 1 and names[0].casefold() in OWN:
            return []
        try:
            return [self._find(name)["path"] for name in names]
        except KeyError as e:
            raise ValueError(f"there is no voice named {e.args[0]}, see GET {ROUTE}") from None

    def save(self, name, text, recording):
        """Add a voice from the bytes of a sound file. ValueError says what is wrong with it."""
        name, text = " ".join(name.split()), " ".join(text.split())
        if not NAME.fullmatch(name):
            raise ValueError("a name has 1 to 40 letters, digits, spaces or . ' - _ and starts with a letter or digit")
        if name.casefold() in OWN | {"none"}:
            raise ValueError(f"{name} can't be used as a name")
        if not text:
            raise ValueError("send the words of the recording as text")
        with self.saving:     # one at a time: the encoder takes several GB of RAM
            with self.lock:
                if name.casefold() in self.voices:
                    raise FileExistsError(name)
            folder = self.folder / secrets.token_hex(6)
            folder.mkdir(parents=True)
            try:
                seconds = self.encode(recording, folder, text)
                info = {"name": name, "text": text, "seconds": round(seconds, 1), "created": int(time.time())}
                # last, as a folder without it is no voice. Windows may refuse to rename a folder with new files
                (folder / "voice.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
                return self._add(folder)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise

    def delete(self, name):
        voice = self._saved(name)
        folder = Path(voice["path"]).parent
        (folder / "voice.json").unlink(missing_ok=True)        # first, as a folder without it is no voice
        with self.lock:
            self.voices.pop(voice["name"].casefold(), None)
        shutil.rmtree(folder)

    def answer(self, method, path, body=b""):
        """(status, JSON object or WAV bytes) for a request under ROUTE."""
        name, _, part = path[len(ROUTE) + 1:].partition("/")
        name = unquote(name)
        try:
            match method, bool(name), part:
                case "GET", False, "":
                    return 200, {"object": "list", "data": self.list()}
                case "POST", False, "":
                    return 201, self.save(*self._sent(body))
                case "GET", True, "sample":
                    return 200, Path(self._saved(name)["path"]).with_name("sample.wav").read_bytes()
                case "DELETE", True, "":
                    self.delete(name)
                    return 200, {"name": name, "deleted": True}
            return 404, self._error(f"no such route: {method} {quote(path)}")
        except KeyError as e:
            return 404, self._error(f"there is no voice named {e.args[0]}")
        except FileExistsError as e:
            return 409, self._error(f"there is already a voice named {e.args[0]}")

    @staticmethod
    def _error(message):
        return {"error": {"type": "invalid_request_error", "message": message}}

    @staticmethod
    def _sent(body):
        try:
            sent = json.loads(body)
            name, text, audio = (sent[k] for k in ("name", "text", "audio"))
            if not all(isinstance(v, str) for v in (name, text, audio)):
                raise TypeError
            return name, text, base64.b64decode(audio, validate=True)
        except (KeyError, TypeError, binascii.Error, ValueError):
            raise ValueError('send {"name": ..., "text": ..., "audio": BASE64} as JSON') from None

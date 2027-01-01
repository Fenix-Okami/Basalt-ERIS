"""The Drama 3 process of serve/engine/speech.py. It speaks up to `batch_size` requests together on one card.

The server sends JSON lines: {"load": configuration} first, then {"id": n, **request} and {"cancel": n}. It gets JSON
lines, each followed by `size` bytes, and a request's replies name its id: `start` (its lane), `frames` (so far),
`chunk` (PCM of a streamed request), then `stats` with the audio, or `error`. Given {"encode": configuration}
instead, the process makes one saved voice on the processor and ends.

Fish's prompt builder, the audio tower and the codec are not part of this repository: they are imported from the
configuration's `runtime` folder.
"""
import ctypes as ct
import io
import json
import os
import queue
import re
import sys
import threading
import traceback
import weakref
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np

PROTOCOL = 2                                    # as in serve/engine/speech.py
RATE = 44100
EOS, SEMANTIC, CODES, RESIDUALS = 248046, 248099, 4096, 1024
BLOCK = 4                                       # frames between two looks at the lanes
EXPERTS, CELLS = 40 * 256, 576                  # the routed experts, and the cells of the page's map
SECONDS = 1, 60                                 # of a saved voice's recording


class Take:
    """One request on its way from the prompt to the audio."""

    def __init__(self, request, prompt, context):
        self.id, self.prompt = request["id"], prompt
        self.format, self.seed = request["response_format"], request["seed"]
        self.limit = min(context - len(prompt), request["max_frames"])
        if self.limit < 1:
            raise ValueError("the text and the voices are longer than the speech context")
        self.arrived = perf_counter()
        self.rows = queue.SimpleQueue()         # its frames for the decoder, None after the last
        self.frames, self.end, self.together, self.cancelled = 0, "length", 1, False


class Lanes:
    """The batch's lanes. A request takes a free one as soon as there is one, whatever the others are doing."""

    def __init__(self, batch, width, context, send, decoder, watch=lambda: None):
        self.batch, self.context, self.send, self.decoder, self.watch = batch, context, send, decoder, watch
        self.takes = [None] * width
        self.room = [0] * width                 # steps until a lane's context is full
        self.at = [0] * width                   # steps since its prompt

    def run(self, inbox):
        while True:
            for i, take in enumerate(self.takes):
                if take is not None and take.cancelled:
                    self._end(i)
            while None in self.takes:
                try:
                    take = inbox.get(block=not any(self.takes))
                except queue.Empty:
                    break
                if take is None:
                    return
                if not take.cancelled:
                    self._begin(self.takes.index(None), take)
            self._block()
            self.watch()

    def _prefill(self, i, prompt, seed):
        self.batch.prefill(i, prompt, seed)
        self.room[i], self.at[i] = self.context - len(prompt), 0

    def _begin(self, i, take):
        started = perf_counter()
        self._prefill(i, take.prompt, take.seed)
        take.begun = perf_counter()
        take.prefill_s = take.begun - started
        self.takes[i], self.pad = take, take.prompt[-1:]
        self.send(id=take.id, start=i, prompt_rows=len(take.prompt))
        if take.format == "pcm":
            self.decoder.put(take)

    def _end(self, i):
        take, self.takes[i] = self.takes[i], None
        take.decode_s = perf_counter() - take.begun
        take.rows.put(None)
        if take.format != "pcm":
            self.decoder.put(take)

    def _block(self):
        busy = [i for i, take in enumerate(self.takes) if take is not None]
        # a take alone steps by itself. Between busy lanes, one without a request steps along, its output is dropped
        lanes = busy if len(busy) == 1 else range(next(n for n in self.batch.graphs if n > busy[-1]))
        for i in lanes:
            if not self.room[i]:
                self._prefill(i, self.pad, 0)
        left = max(self.takes[i].limit - self.takes[i].frames for i in busy)
        count = min(BLOCK, left, *(self.room[i] for i in lanes))
        rows = self.batch.advance(lanes, busy, self.at, count)
        for i in lanes:
            self.room[i] -= count
            self.at[i] += count
        for i in busy:
            take = self.takes[i]
            take.together = max(take.together, len(busy))
            for row in rows[i][:take.limit - take.frames]:
                if row[0] == EOS:
                    take.end = "eos"
                    break
                if row[0] != row[1] + SEMANTIC or not 0 <= row[1] < CODES or row[2:].min() < 0 or row[2:].max() >= RESIDUALS:
                    raise RuntimeError("invalid speech code")
                take.rows.put(row.copy())
                take.frames += 1
            self.send(id=take.id, frames=take.frames)
            if take.end == "eos" or take.frames == take.limit:
                self._end(i)


class Decoder(threading.Thread):
    """Turns frames into sound, one take after another: a streamed one while it is spoken, others once complete."""
    # shortcut: one codec, so a streamed take holds back those after it until its last frame. Give each stream a codec
    # of its own when several clients stream at once.

    def __init__(self, worker, memory, send):
        super().__init__(daemon=True)
        self.worker, self.memory, self.send = worker, memory, send
        self.takes = queue.SimpleQueue()
        self.put = self.takes.put

    def run(self):
        try:
            while True:
                self._speak(self.takes.get())
        except BaseException:
            traceback.print_exc()
            os._exit(1)         # the codec's state is unknown, and the lanes would wait for ever

    def _speak(self, take):
        if take.cancelled:
            return

        def chunk(pcm):
            if not take.cancelled:
                self.send(np.rint(pcm * 32767).clip(-32768, 32767).astype("<i2").tobytes(), id=take.id, chunk=True)

        audio = self.memory("wav" if take.format == "flac" else take.format)
        self.worker.begin(audio, take.arrived, chunk if take.format == "pcm" else None)
        while (row := take.rows.get()) is not None:
            self.worker.feed(row)
        problem = None if take.frames else "the model did not speak, try another seed"
        if not take.cancelled and not problem:
            try:
                stats = self.worker.finish(take.frames)
            except RuntimeError:
                if self.worker.failed:
                    raise
                problem = "the model spoke only silence, try another seed"
        if take.cancelled or problem:
            while self.worker.tasks:
                self.worker.tasks.popleft().result()
            self.worker.writer = None
            if problem:
                self.send(id=take.id, error=problem)
            return
        stats.update(batch_size=take.together, seed=take.seed, prompt_rows=len(take.prompt), frames=take.frames,
                     end=take.end, prefill_s=take.prefill_s, decode_s=take.decode_s, worker_s=perf_counter() - take.arrived)
        self.send(flac(audio.data) if take.format == "flac" else audio.data, id=take.id, stats=stats)


def flac(wav):
    import soundfile
    samples, rate = soundfile.read(io.BytesIO(wav), dtype="int16")
    out = io.BytesIO()
    soundfile.write(out, samples, rate, format="FLAC", subtype="PCM_16")
    return out.getvalue()


def directed(text, how):
    """`text` with the direction `how` where Drama 3 reads it: first, after a leading speaker tag."""
    tag = re.match(r"\s*<\|speaker:\d+\|>\s*", text)
    at = tag.end() if tag else 0
    return f"{text[:at]}[{how}] {text[at:]}" if how else text


def listen(lines, make, inbox, send):
    """Put the requests of `lines` in `inbox`, as takes, and mark those that the server cancels."""
    takes = weakref.WeakValueDictionary()
    for line in lines:
        message = json.loads(line)
        if "cancel" in message:
            take = takes.get(message["cancel"])
            if take is not None:
                take.cancelled = True
            continue
        try:
            take = make(message)
        except OSError:
            send(id=message["id"], error="the file of this voice can't be read")
        except (ValueError, TypeError, KeyError) as e:
            send(id=message["id"], error=str(e)[:500])
        else:
            takes[take.id] = take
            inbox.put(take)
    inbox.put(None)


def serve(cfg, lines, send):
    import torch
    from basalt_speech import BasaltBackbone, build_drama3_prompt, prompt_for, read_voice
    from gpu_speech import table_for
    from speech_batch import Batch
    from stream_codec import CodecWorker, MemoryAudio, RustCodec

    class CardBatch(Batch):
        def advance(self, lanes, busy, at, count):
            """Step `lanes` `count` times: one, or the first few. Returns the new frames, of the `busy` lanes only."""
            width = len(lanes)
            if width == 1:
                graph, selection = self.lanes[lanes[0]].graph, (ct.c_int * 1)(*lanes)
                hidden, scores, rows = (v[lanes[0]:lanes[0] + 1] for v in self.io)
            else:
                graph, _, selection = self.graphs[width]
                hidden, scores, rows = self.io
            for _ in range(count):
                graph.replay()
                if self.native.lib.drama3_step_selected(
                        self.native.handle, selection, width, rows.data_ptr(), hidden.data_ptr(),
                        scores.data_ptr(), self.lanes[0].st):
                    raise self.native.error()
            for i in busy:
                self.host[i, :count].copy_(self.lanes[i].hist[at[i]:at[i] + count], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            if not torch.isfinite(scores[:width]).all():
                raise RuntimeError("nonfinite speech output")
            return self.host.numpy()[:, :count]

    torch.set_num_threads(8)
    pack, context, width = Path(cfg["pack"]), cfg["context"], cfg["batch_size"]
    model, tokenizer, _ = prompt_for(pack.parent, "Example.", [])
    table = table_for(pack.parent)
    if context > model.text.max_position_embeddings:
        raise ValueError("speech context too large")

    def make(request):
        voices = [read_voice(Path(path)) for path in request["voices"]]
        texts = [t if t.lstrip().startswith("<|speaker:") else f"<|speaker:{i}|> {t}" for i, (t, _) in enumerate(voices)]
        text = directed(request["input"], request["instructions"])
        return Take(request, build_drama3_prompt(text, tokenizer, model, texts, [c for _, c in voices]), context)

    with (torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()),
          closing(BasaltBackbone(Path(cfg["library"]), pack, table, model)) as native):
        lib = native.lib
        lib.drama3_load_progress.argtypes = [ct.POINTER(ct.c_uint64)] * 2
        lib.drama3_expert_uses.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        lib.drama3_expert_bytes.argtypes, lib.drama3_expert_bytes.restype = [ct.c_void_p], ct.c_uint64
        opened = threading.Event()

        def progress():
            done, total = ct.c_uint64(), ct.c_uint64()
            while not opened.wait(.25):
                lib.drama3_load_progress(done, total)
                if total.value:
                    send(load={"percent": 100 * done.value // total.value})

        threading.Thread(target=progress, daemon=True).start()
        try:
            batch = CardBatch(cfg, table, native)
        finally:
            opened.set()
        uses = np.zeros(EXPERTS, np.uint32)
        edges = np.arange(CELLS) * EXPERTS // CELLS
        mapped = 0.0

        def watch():
            nonlocal uses, mapped
            if perf_counter() - mapped < 1:
                return
            now = np.empty_like(uses)
            if lib.drama3_expert_uses(native.handle, now.ctypes.data, EXPERTS):
                raise native.error()
            cells = np.add.reduceat(now - uses, edges)        # the counters wrap, and so does their difference
            send(map=f"XMAP experts {EXPERTS} {'0' * CELLS} {','.join(map(str, cells))}")
            uses, mapped = now, perf_counter()

        card = torch.cuda.get_device_properties(0)
        bus = f"{card.pci_domain_id:x}:{card.pci_bus_id:x}:{card.pci_device_id:x}.0"
        mib = lib.drama3_expert_bytes(native.handle) >> 20
        with CodecWorker(lambda: RustCodec(Path(cfg["bridge"]), Path(cfg["codec"]), 16)) as worker:
            decoder = Decoder(worker, MemoryAudio, send)
            decoder.start()
            inbox = queue.SimpleQueue()
            threading.Thread(target=listen, args=(lines, make, inbox, send), daemon=True).start()
            send(ready=PROTOCOL, info={"spill_total": EXPERTS, "cards": f"{bus}/{EXPERTS}/-/{mib}/-"})
            Lanes(batch, width, context, send, decoder, watch).run(inbox)


def encode(cfg):
    """Write sample.wav and voice.safetensors beside the `recording` in cfg["folder"]. Returns its seconds."""
    import soundfile
    import torch
    import torchaudio
    import basalt_speech        # noqa: F401 - it finds Fish's package
    import drama3_dac
    drama3_dac.stand_in()
    from fish_speech.models.dac import modded_dac
    from fish_speech.models.text2semantic.fish_omni.generate import SPEAKER_TAG_PATTERN, validate_drama3_text
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from safetensors.torch import save_file

    folder, text = Path(cfg["folder"]), cfg["text"]
    if SPEAKER_TAG_PATTERN.search(text):
        raise ValueError("the words of a voice can't hold speaker tags")
    validate_drama3_text(text, "words")
    try:
        with soundfile.SoundFile(folder / "recording") as f:
            seconds = f.frames / f.samplerate
            if not SECONDS[0] <= seconds <= SECONDS[1]:
                raise ValueError(f"a recording lasts {SECONDS[0]} to {SECONDS[1]} s, this one {seconds:.1f} s")
            sound = f.read(dtype="float32", always_2d=True).mean(1)
            sound = torchaudio.functional.resample(torch.from_numpy(sound), f.samplerate, RATE)
    except soundfile.SoundFileError:
        raise ValueError("this recording can't be read, use WAV, FLAC or MP3") from None
    if not sound.numel() or not sound.abs().max() >= 1e-2:
        raise ValueError("there is no speech in this recording")
    soundfile.write(folder / "sample.wav", sound.numpy(), RATE, subtype="PCM_16")

    weights = torch.load(Path(cfg["pack"]).with_name("codec.pth"), map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        codec = instantiate(OmegaConf.load(Path(modded_dac.__file__).parents[2] / "configs/modded_dac_vq.yaml")).eval()
    result = codec.load_state_dict(weights, strict=False, assign=True)
    if result.missing_keys or any(not k.endswith((".freqs_cis", ".causal_mask")) for k in result.unexpected_keys):
        raise RuntimeError(f"codec.pth does not match the installed Fish Speech: {result}")
    frames = -(-len(sound) // codec.frame_length)
    for module in codec.modules():
        if isinstance(module, modded_dac.WindowLimitedTransformer):
            # these layers make their own window masks, only the rotary tables are needed
            module.causal_mask = None
            if module.freqs_cis is not None:
                module.freqs_cis = modded_dac.precompute_freqs_cis(
                    frames * 4, module.config.head_dim, module.config.rope_base)
    with torch.inference_mode():
        codes = codec.encode(sound[None])[0][0]
    save_file({"codes": codes.long().contiguous().clone()}, folder / "voice.safetensors", metadata={"transcript": text})
    return len(sound) / RATE


def main():
    # what C, CUDA and Python print must never enter the channel to the server
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    lock = threading.Lock()

    def send(payload=b"", **fields):
        line = json.dumps(dict(fields, size=len(payload)), allow_nan=False).encode() + b"\n"
        with lock:
            output.write(line)
            output.write(payload)
            output.flush()

    message = json.loads(sys.stdin.buffer.readline())
    cfg = message.get("encode") or message["load"]
    sys.path[:0] = [cfg["runtime"], str(Path(__file__).resolve().parent)]     # an embedded Python adds neither
    if "encode" not in message:
        return serve(cfg, sys.stdin.buffer, send)
    try:
        send(seconds=encode(cfg))
    except ValueError as e:
        send(error=str(e)[:500])


if __name__ == "__main__":
    main()

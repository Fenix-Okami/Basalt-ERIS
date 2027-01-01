"""The Drama 3 worker's scheduling, with a batch and a codec that only count: no GPU and no speech."""
import json
import queue
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from src.models.qwen35 import drama3_worker as worker

CONTEXT = 32


class Batch:
    """A request's frame k is (seed, k), and it ends after `len(prompt)` frames more than its seed."""
    graphs = {2: None, 4: None}

    def __init__(self):
        self.lanes, self.widths, self.gate = {}, [], threading.Event()
        self.gate.set()

    def prefill(self, i, prompt, seed):
        self.lanes[i] = [len(prompt), seed, 0]

    def advance(self, lanes, busy, at, count):
        self.gate.wait(10)
        self.widths.append(len(lanes))
        out = np.full((4, count, 11), -1, np.int32)
        for i in lanes:
            rows, seed, done = self.lanes[i]
            assert done == at[i] and rows + done + count <= CONTEXT, "a lane left its context"
            for k in range(count):
                out[i, k] = 0
                out[i, k, 1:3] = seed, done + k
                out[i, k, 0] = worker.EOS if done + k == seed + rows else seed + worker.SEMANTIC
            self.lanes[i][2] += count
        return out


class Codec:
    """In place of stream_codec.CodecWorker: the "audio" is the frames."""
    failed = False

    def __init__(self):
        self.tasks, self.writer = [], None

    def begin(self, audio, started, sink):
        assert self.writer is None, "two takes at once"
        self.writer, self.sink, self.rows = audio, sink, []

    def feed(self, row):
        self.rows.append((int(row[1]), int(row[2])))
        if self.sink:
            self.sink(np.array([row[2] / 32767], np.float32))

    def finish(self, frames):
        if self.rows[0][0] == 9:
            raise RuntimeError("Empty or invalid waveform")
        assert frames == len(self.rows)
        self.writer.data, self.writer = json.dumps(self.rows).encode(), None
        return {"first_pcm_s": 0.0}


class Worker(unittest.TestCase):
    def setUp(self):
        self.batch, self.inbox, self.sent = Batch(), queue.SimpleQueue(), {}
        self.news = threading.Condition()
        decoder = worker.Decoder(Codec(), lambda fmt: SimpleNamespace(format=fmt, data=b""), self.send)
        decoder.start()
        self.lines = queue.SimpleQueue()
        threading.Thread(target=worker.listen, args=(iter(self.lines.get, None), self.make, self.inbox, self.send)).start()
        self.lanes = worker.Lanes(self.batch, 4, CONTEXT, self.send, decoder)
        self.thread = threading.Thread(target=self.lanes.run, args=(self.inbox,))
        self.thread.start()
        self.addCleanup(self.thread.join, 10)
        self.addCleanup(self.lines.put, None)
        self.addCleanup(self.batch.gate.set)

    def make(self, request):
        return worker.Take(request, [0] * request["rows"], CONTEXT)

    def send(self, payload=b"", **fields):
        with self.news:
            self.sent.setdefault(fields.pop("id"), []).append((fields, payload))
            self.news.notify_all()

    def ask(self, number, seed, rows=3, fmt="wav", limit=99):
        self.lines.put(json.dumps({"id": number, "seed": seed, "rows": rows, "response_format": fmt, "max_frames": limit}))

    def until(self, number, *keys):
        with self.news:
            self.assertTrue(self.news.wait_for(
                lambda: any(k in f for f, _ in self.sent.get(number, []) for k in keys), 10), (number, self.sent))
            return next((f, p) for f, p in self.sent[number] if any(k in f for k in keys))

    def test_each_request_gets_its_own_frames(self):
        for n in range(12):         # three times the lanes, of different lengths
            self.ask(n, seed=n % 7, rows=1 + n % 5, fmt="pcm" if n % 3 == 0 else "wav", limit=6 if n == 5 else 99)
        for n in range(12):
            fields, data = self.until(n, "stats")
            want = 6 if n == 5 else n % 7 + 1 + n % 5
            self.assertEqual((fields["stats"]["frames"], fields["stats"]["end"]), (want, "length" if n == 5 else "eos"))
            if n % 3:
                self.assertEqual(json.loads(data), [[n % 7, k] for k in range(want)])
            else:
                chunks = [p for f, p in self.sent[n] if "chunk" in f]
                self.assertEqual([int.from_bytes(c, "little") for c in chunks], list(range(want)))

    def test_a_request_joins_those_that_speak(self):
        self.batch.gate.clear()
        self.ask(1, seed=20, rows=2)
        self.until(1, "start")
        self.ask(2, seed=1, rows=2)
        self.ask(3, seed=1, rows=CONTEXT)
        self.until(3, "error")      # so the second one is there
        self.batch.gate.set()
        self.until(2, "stats")
        self.assertEqual(self.until(1, "stats")[0]["stats"]["batch_size"], 2)
        self.assertEqual(self.until(2, "start")[0]["start"], 1)

    def test_a_long_rest_keeps_the_idle_lane_in_its_context(self):
        for n in range(0, 12, 3):   # the fourth lane is never used and must be read anew
            self.batch.gate.clear()
            for k in range(n, n + 3):
                self.ask(k, seed=20, rows=2)
            self.ask(100 + n, seed=1, rows=CONTEXT)
            self.until(100 + n, "error")      # so all three are there
            self.batch.gate.set()
            for k in range(n, n + 3):
                self.until(k, "stats")
        self.assertGreater(4 * self.batch.widths.count(4), CONTEXT)

    def test_a_request_alone_steps_by_itself(self):
        self.ask(1, seed=20, rows=2)
        self.until(1, "stats")
        self.assertEqual(set(self.batch.widths), {1})

    def test_cancelled_and_refused_requests_leave_the_rest_alone(self):
        self.batch.gate.clear()
        self.ask(1, seed=20, fmt="pcm")
        self.ask(2, seed=5)
        self.ask(3, seed=5, rows=CONTEXT)
        self.ask(4, seed=9)
        self.assertIn("longer", self.until(3, "error")[0]["error"])
        self.until(1, "start")
        self.lines.put(json.dumps({"cancel": 1}))
        self.lines.put(json.dumps({"cancel": 77}))
        self.ask(5, seed=2)
        self.ask(6, seed=2, rows=CONTEXT)
        self.until(6, "error")      # read after the cancel
        self.batch.gate.set()
        self.until(2, "stats")
        self.until(5, "stats")
        self.assertIn("silence", self.until(4, "error")[0]["error"])
        self.assertFalse(any("stats" in f for f, _ in self.sent[1]))

    def test_direction(self):
        self.assertEqual(worker.directed("Hello", "calm"), "[calm] Hello")
        self.assertEqual(worker.directed("<|speaker:1|> Hello", "calm"), "<|speaker:1|> [calm] Hello")
        self.assertEqual(worker.directed("Hello", ""), "Hello")


if __name__ == "__main__":
    unittest.main()

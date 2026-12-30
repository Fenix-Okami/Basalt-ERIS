"""CPU checks for the Drama 3 backbone using miniature block-FP8 and INT4 releases."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint as C  # noqa: E402
import checkpoint_drama3 as D  # noqa: E402
from convert_job import Job, ModelFile, die, fingerprint  # noqa: E402
from test_checkpoint import basalt_values, bf16, needs_regex, write_safetensors  # noqa: E402


def fixture(d, int4=False):
    # Retain the real GDN head layout, full semantic range and one 3:1 layer group.
    tc = dict(D.TEXT, layer_types=["linear_attention"] * 3 + ["full_attention"],
              mlp_layer_types=["moe"] * 4, rope_parameters={
                  "rope_type": "default", "partial_rotary_factor": 0.25, "rope_theta": 10000000})
    cfg = dict(model_type="fish_omni", fish_schema_version=1, text_config=tc,
               speech_template_version="reference-bracket-v1", semantic_start_token_id=4,
               semantic_end_token_id=4099, eos_token_id=1, pad_token_id=2, audio_pad_token_id=3,
               audio_decoder_config=dict(decoder_type="codebook_mtp_shared", num_codebooks=10,
                                         vocab_size=4096, vq_backbone_codebooks=1),
               quantization_config=dict(quant_method="bsgemm-moe", weight_block_size=[128, 128]))
    if int4:
        group = dict(bits=4, group_size=128, sym=True)
        cfg["quantization_config"] = dict(group, quant_method="drama3-int4", desc_act=False,
                                          experts=dict(group, quant_method="gptq"),
                                          dense=dict(group, quant_method="gptq_marlin", desc_act=False,
                                                     targets=list(D.TARGETS)))
    (d / "config.json").write_text(json.dumps(cfg))
    special = ["<|im_end|>", "<|endoftext|>", "<|audio_pad|>"] + [f"<|semantic:{i}|>" for i in range(4096)]
    (d / "tokenizer_config.json").write_text(json.dumps(dict(eos_token=special[0], pad_token=special[1])))
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": ["a a"]},
        "pre_tokenizer": {"pretokenizers": [{"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}]},
        "added_tokens": [dict(id=i + 1, content=t, special=True) for i, t in enumerate(special)]}))
    tensors = {}

    def add(key, *shape):
        tensors[key] = ("BF16", shape, bytes(2 * int(np.prod(shape))))

    add("model.language_model.embed_tokens.weight", 4100, 256)
    add("model.language_model.norm.weight", 256)
    add("lm_head.weight", 4100, 256)
    for tower in D.TOWER:
        add(tower + "placeholder", 1)
    for i in range(4):
        p = f"model.language_model.layers.{i}."
        add(p + "input_layernorm.weight", 256)
        add(p + "post_attention_layernorm.weight", 256)
        add(p + "mlp.gate.weight", 2, 256)
        add(p + "mlp.shared_expert_gate.weight", 1, 256)
        for j, role in enumerate(("gate_proj", "up_proj", "down_proj")):
            add(p + f"mlp.shared_expert.{role}.weight", 256, 256)
            for e in range(2):
                k = p + f"mlp.experts.{e}.{role}.weight"
                tensors[k] = ("F8_E4M3", (256, 256), bytes([0x38]) * 65536)  # 1.0
                # Powers of two relative to amax have exact E4M3 group scales.
                scales = np.array([1, 2, 4, 8], dtype="<f4") * (1 + 6 * i + 3 * e + j)
                tensors[k + "_scale_inv"] = ("F32", (2, 2), scales.tobytes())
        if i < 3:
            p += "linear_attn."
            for k, rows in (("a", 32), ("b", 32), ("qkv", 8192), ("z", 4096)):
                add(p + f"in_proj_{k}.weight", rows, 256)
            add(p + "out_proj.weight", 256, 4096)
            add(p + "conv1d.weight", 8192, 1, 4)
            add(p + "A_log", 32)
            add(p + "norm.weight", 128)
            tensors[p + "dt_bias"] = ("BF16", (32,), bf16(np.arange(32)).tobytes())
        else:
            p += "self_attn."
            for k, rows in (("q", 1024), ("k", 256), ("v", 256)):
                add(p + f"{k}_proj.weight", rows, 256)
            add(p + "o_proj.weight", 256, 512)
            add(p + "q_norm.weight", 256)
            add(p + "k_norm.weight", 256)
    if int4:
        for key in list(tensors):
            expert = ".mlp.experts." in key
            if not key.endswith(".weight") or not (expert or key.endswith(tuple(x + ".weight" for x in D.TARGETS))):
                continue
            _, (n, k), _ = tensors.pop(key)
            base = key[:-7]
            if expert:
                tensors.pop(key + "_scale_inv")
            else:
                tensors[base + ".qzeros"] = ("I32", (k // 128, n // 8), bytes([0x88]) * (k * n // 256))
                tensors[base + ".g_idx"] = ("I32", (k,), (np.arange(k, dtype="<i4") // 128).tobytes())
            # Vary the output row and the group so a lost transpose or head permutation is visible.
            w = np.arange(k // 8 * n, dtype="<u4").reshape(k // 8, n)
            scale = (1 + np.arange(k // 128 * n) % 997).astype("<f2").reshape(k // 128, n)
            tensors[base + ".qweight"] = ("I32", w.shape, w.tobytes())
            tensors[base + ".scales"] = ("F16", scale.shape, scale.tobytes())
    write_safetensors(d / "model-00001-of-00001.safetensors", tensors)


class DramaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = Path(tmp.name)
        small = patch.dict(D.TEXT, hidden_size=256, num_hidden_layers=4, num_attention_heads=2,
                           num_key_value_heads=1, num_experts=2, num_experts_per_tok=1, vocab_size=4100,
                           moe_intermediate_size=256, shared_expert_intermediate_size=256)
        small.start()
        cls.addClassCleanup(small.stop)
        fixture(cls.d)

    def test_int4_pack(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fixture(d, int4=True)
            a = SimpleNamespace(checkpoint=d, out=d / "test.basalt", name=None, workers=2, force=False, dry_run=False)
            D.build(a, Job, fingerprint, die)
            f = ModelFile(str(a.out))
            meta = json.loads(f.read("meta"))
            self.assertEqual(meta["gguf_kv"]["qwen35moe.expert_weight_format"], "INT4_G128")
            self.assertEqual(meta["experts"]["format"], "int4_g128")
            stride = 3 * 256 * 2 * 66
            self.assertEqual(meta["experts"]["blob_bytes"], stride)
            self.assertEqual(len(f.read("experts")), 8 * stride)
            self.assertEqual(f.read("experts.layout").splitlines()[1], f"0 47 47 0 {stride}".encode())
            self.assertEqual(sum(t["type_id"] == 47 for t in meta["tensors"].values()), 13)
            data = f.read("gguf")

            def check_group(buf, pos, n, row, group):
                words = np.frombuffer(buf, "<u4", 16, pos)
                np.testing.assert_array_equal(words, row + n * (np.arange(16) + group * 16))
                self.assertEqual(np.frombuffer(buf, "<f2", 1, pos + 64)[0], 1 + (group * n + row) % 997)

            check_group(f.read("experts"), 7 * stride + 66 * 19, 256, 9, 1)
            for name, row, g, original_row, original_group in (
                    ("attn_qkv", 4224, 1, 4352, 1), ("attn_gate", 128, 0, 256, 0), ("ssm_out", 3, 1, 3, 2)):
                t = meta["tensors"]["blk.0." + name + ".weight"]
                k, n = t["shape"]
                check_group(data, t["offset"] + 66 * (row * (k // 128) + g), n, original_row, original_group)
            ck = C.Checkpoint(d)
            ck.config["quantization_config"]["group_size"] = 64
            with self.assertRaisesRegex(D.S.ConvertError, "group_size"):
                D.DramaPlan(ck)
            for suffix in ("g_idx", "qzeros"):
                ck = C.Checkpoint(d)
                original = ck.raw
                ck.raw = lambda key: np.zeros(1, "u4") if key.endswith(suffix) else original(key)
                with self.assertRaisesRegex(D.S.ConvertError, "offset 8"):
                    D.DramaPlan(ck)
            ck = C.Checkpoint(d)
            del ck.t["model.language_model.layers.0.mlp.experts.1.up_proj.scales"]
            with self.assertRaisesRegex(D.S.ConvertError, "up_proj.scales"):
                D.DramaPlan(ck)

    def test_rejects_incompatible_inputs(self):
        for key, value in (("rotary_interleaved", True), ("num_experts_per_tok", 2),
                           ("layer_types", ["full_attention"] * 4), ("mtp_num_hidden_layers", 1)):
            ck = C.Checkpoint(self.d)
            ck.text[key] = value
            with self.subTest(key=key), self.assertRaises(D.S.ConvertError):
                D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        ck.config["quantization_config"]["quant_method"] = "gptq"
        with self.assertRaisesRegex(D.S.ConvertError, "quant_method"):
            D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        key = "model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale_inv"
        ck.t[key][3][:] = [1, 4]
        with self.assertRaisesRegex(D.S.ConvertError, "block scale"):
            D.DramaPlan(ck)
        del ck.t[key]
        with self.assertRaisesRegex(D.S.ConvertError, "every routed expert"):
            D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        ck.t["model.language_model.layers.3.self_attn.q_proj.weight"][3].reverse()
        with self.assertRaisesRegex(D.S.ConvertError, "q_proj"):
            D.DramaPlan(ck)

    def test_position_norm_and_tokens(self):
        ck = C.Checkpoint(self.d)
        p = D.DramaPlan(ck)
        kv = p.make_kv("test")
        self.assertEqual(kv["qwen35moe.rope.dimension_sections"], [32, 0, 0, 0])
        self.assertNotIn("mrope_section", ck.text["rope_parameters"])
        self.assertEqual(kv["qwen35moe.attention.recurrent_layers"], [True] * 3 + [False])
        self.assertEqual(kv["qwen35moe.nextn_predict_layers"], 0)
        self.assertNotIn("qwen35moe.image_token_id", kv)
        self.assertEqual(kv["tokenizer.ggml.tokens"][4099], "<|semantic:4095|>")
        np.testing.assert_array_equal(p.values("blk.0.ssm_dt.bias"), np.arange(32).reshape(16, 2).T.flatten())
        np.testing.assert_array_equal(p.values("blk.0.ssm_norm.weight"), 0)
        np.testing.assert_array_equal(p.values("blk.3.attn_q_norm.weight"), 1)
        ck.config["semantic_start_token_id"] = 5
        with self.assertRaisesRegex(D.S.ConvertError, "semantic token"):
            p.make_kv("test")

    @needs_regex
    def test_pack_round_trip(self):
        path = self.d / "test.basalt"
        a = SimpleNamespace(checkpoint=self.d, out=path, name=None, workers=2, force=False, dry_run=True)
        D.build(a, Job, fingerprint, die)
        self.assertFalse(path.exists())
        a.dry_run = False
        D.build(a, Job, fingerprint, die)
        f = ModelFile(str(path))
        self.assertTrue(all(f.verify(n) for n in f.names()))
        self.assertFalse(any(n.startswith(("mtp/", "vision/")) for n in f.names()))
        meta = json.loads(f.read("meta"))
        self.assertEqual(meta["arch"], "qwen35moe")
        self.assertTrue(meta["fish_omni"]["backbone_only"])
        self.assertNotIn("mtp", meta)
        self.assertNotIn("vision", meta)
        self.assertEqual(meta["tensors"]["output.scale"]["shape"], [4100])
        self.assertEqual(meta["tensors"]["output.weight"]["type"], "F8_E4M3")
        self.assertEqual(len(meta["tensors"]), 65)
        stride = meta["experts"]["blob_bytes"]
        self.assertEqual(stride % 144, 0)
        raw = f.read("experts")
        self.assertEqual(len(raw), 8 * stride)
        n = 256 * 256 // 64 * 36
        for i in (0, 1, 7):
            blob = raw[i * stride:(i + 1) * stride]
            tail = np.frombuffer(blob, "<f4", 4, 3 * n)
            self.assertEqual(tail[-1], 0)
            self.assertFalse(any(blob[3 * n + 16:]))
            for r in range(3):
                x = basalt_values(np.frombuffer(blob, np.uint8, n, r * n), 256) * tail[r]
                expected = np.array([[1, 2], [4, 8]]) * (1 + 3 * i + r)
                np.testing.assert_allclose(x[::128, ::128], expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

"""Fish Audio Drama 3 release -> a qwen35moe backbone for offline validation.

Keep the original semantic token ids and full output head. Audio frames still
need the codebook tower and DAC, which are not part of this pack.
"""
from __future__ import annotations

import copy
import json
import math
import pathlib

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

NAME = "Fish Audio Drama 3 NVFP4 (backbone only)"
INT4 = "INT4_G128"
TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
TOWER = ("audio_decoder.", "audio_decoder_mtp_shared.", "audio_decoder_mtp.")
TEXT = {
    "model_type": "fish_omni_text", "num_hidden_layers": 40, "hidden_size": 2048,
    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    "linear_conv_kernel_dim": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512, "shared_expert_gate": True,
    "attn_output_gate": True, "rotary_interleaved": False, "use_qk_norm": True,
    "layernorm_zero_centered_gamma": True, "attention_bias": False, "hidden_act": "silu",
    "vocab_size": 252288, "rms_norm_eps": 1e-6, "max_position_embeddings": 262144,
}


def _require(cfg, expected, where):
    for k, v in expected.items():
        if cfg.get(k) != v:
            raise S.ConvertError(f"config.json: expected {where}{k} = {v!r}, got {cfg.get(k)!r}")


def _backbone(ck):
    c, tc = ck.config, ck.text
    _require(c, {"model_type": "fish_omni", "fish_schema_version": 1,
                 "speech_template_version": "reference-bracket-v1"}, "")
    quant = c.get("quantization_config") or {}
    if quant.get("quant_method") == "drama3-int4":
        group = {"bits": 4, "group_size": 128, "sym": True}
        _require(quant, dict(group, desc_act=False), "quantization_config.")
        _require(quant.get("experts") or {}, dict(group, quant_method="gptq"), "quantization_config.experts.")
        _require(quant.get("dense") or {}, dict(group, quant_method="gptq_marlin", desc_act=False), "quantization_config.dense.")
        if sorted(quant["dense"].get("targets", [])) != sorted(TARGETS) or quant["experts"].get("desc_act", False):
            raise S.ConvertError("expected Drama 3's seven INT4 projection types and contiguous expert groups")
    else:
        _require(quant, {"quant_method": "bsgemm-moe", "weight_block_size": [128, 128]}, "quantization_config.")
    _require(tc, TEXT, "text_config.")
    _require(tc.get("rope_parameters") or {}, {"rope_type": "default", "partial_rotary_factor": 0.25,
                                              "rope_theta": 10000000}, "text_config.rope_parameters.")
    _require(c.get("audio_decoder_config") or {}, {"decoder_type": "codebook_mtp_shared", "num_codebooks": 10,
                                                 "vocab_size": 4096, "vq_backbone_codebooks": 1}, "audio_decoder_config.")
    n = tc["num_hidden_layers"]
    if (tc.get("layer_types") != (["linear_attention"] * 3 + ["full_attention"]) * (n // 4)
            or tc.get("mlp_layer_types") != ["moe"] * n or not tc.get("norm_topk_prob", True)
            or tc.get("mtp_num_hidden_layers", 0)):
        raise S.ConvertError("config.json: expected Drama 3's 3:1 hybrid layers, normalized routed experts and no text MTP")
    # All rotary pairs use the sequence position. The engine requires a partition
    # even for one-dimensional RoPE, and checks the sum against the rotary width.
    adapted = copy.copy(ck)
    adapted.text = dict(tc, full_attention_interval=4,
                        rope_parameters=dict(tc["rope_parameters"], mrope_section=[32, 0, 0]))
    return adapted


def _int4_matrix(ck, base, rows, cols, keys, dense):
    def need(part, dtype, shape):
        name = base + "." + part
        ck.need(name, dtype, shape)
        if ck.t[name][4] != math.prod(shape) * (2 if dtype == "F16" else 4):
            raise S.ConvertError(f"{name}: invalid tensor byte count")
        keys.add(name)
        return name

    need("qweight", "I32", (cols // 8, rows))
    need("scales", "F16", (cols // 128, rows))
    if dense:
        z = need("qzeros", "I32", (cols // 128, rows // 8))
        g = need("g_idx", "I32", (cols,))
        if not np.all(ck.raw(z) == 0x88) or not np.array_equal(ck.raw(g).view("<i4"), np.arange(cols) // 128):
            raise S.ConvertError(f"{base}: expected INT4 offset 8 and consecutive 128-value groups")


def _int4_pack(src, how="id"):
    """From [K/8,N] words and [K/128,N] scales to rows of 64 code bytes, one FP16 scale per group."""
    def read(t, dt):
        path, off, _, shape, _ = t
        return np.fromfile(path, dtype=dt, count=math.prod(shape), offset=off).reshape(shape).T

    w = read(src[0], "<u4")
    scales = read(src[1], "<u2")
    if not np.isfinite(scales.view("<f2")).all() or (scales.view("<f2") < 0).any():
        raise S.ConvertError("invalid INT4 group scale")
    n, groups = scales.shape
    out = np.empty((n, groups, 66), dtype=np.uint8)
    out[:, :, :64].view("<u4")[:] = w.reshape(n, groups, 16)
    out[:, :, 64:].view("<u2")[:, :, 0] = scales
    if how in ("vrows", "zrows"):
        out = out[S.gdn_index(n, S.GDN_QK_ROWS if how == "vrows" else 0, 32)]
    elif how == "vcols":
        out = out[:, S.gdn_block_source(32)]
    return out.tobytes()


def _int4_job(matrices):
    return b"".join(_int4_pack(src) for src in matrices)


class DramaPlan(M.MoePlan):
    TEXT_TYPE = "fish_omni_text"
    GLOBALS = {k: v for k, v in Q.GLOBAL.items() if not k.startswith("mtp.")}
    HAS_VISION = False
    SOURCE_FORMATS = {"fp8": "expert E4M3 codes multiplied by F32 weight_scale_inv per 128x128 block before rounding"}

    def __init__(self, ck, head=None):
        ck = _backbone(ck)
        self.int4 = ck.config["quantization_config"]["quant_method"] == "drama3-int4"
        if self.int4:
            self.EXPERT_TYPE = Q.TYPE_ID[INT4]
            self.SOURCE_FORMATS = {"int4": "symmetric offset 8, consecutive groups of 128, FP16 scales, repacked losslessly"}
            self.RULES = dict(M.MOE_RULES)
            for base in TARGETS:
                name, _, how = self.RULES.pop(base + ".weight")
                self.RULES[base + ".qweight"] = name, INT4, how
        self._check_shapes(ck)
        super().__init__(ck, head)
        if self.int4:
            self.blob, self.pad = 3 * self.ff * self.hidden // 128 * 66, 0

    @staticmethod
    def _check_shapes(ck):
        # Reject mismatched rows before reading the head or starting any quantization.
        tc = ck.text
        h, v, ff = tc["hidden_size"], tc["vocab_size"], tc["moe_intermediate_size"]
        q, kv = tc["num_attention_heads"] * tc["head_dim"], tc["num_key_value_heads"] * tc["head_dim"]
        vh, d = tc["linear_num_value_heads"], tc["linear_value_head_dim"]
        channels = S.GDN_QK_ROWS + vh * d
        shapes = {"model.language_model.embed_tokens.weight": (v, h), "lm_head.weight": (v, h),
                  "model.language_model.norm.weight": (h,)}
        common = {"input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
                  "mlp.gate.weight": (tc["num_experts"], h), "mlp.shared_expert_gate.weight": (1, h),
                  "mlp.shared_expert.gate_proj.weight": (ff, h), "mlp.shared_expert.up_proj.weight": (ff, h),
                  "mlp.shared_expert.down_proj.weight": (h, ff)}
        linear = {"in_proj_qkv.weight": (channels, h), "in_proj_z.weight": (vh * d, h),
                  "in_proj_a.weight": (vh, h), "in_proj_b.weight": (vh, h), "dt_bias": (vh,), "A_log": (vh,),
                  "conv1d.weight": (channels, 1, tc["linear_conv_kernel_dim"]), "norm.weight": (d,),
                  "out_proj.weight": (h, vh * d)}
        full = {"q_proj.weight": (2 * q, h), "k_proj.weight": (kv, h), "v_proj.weight": (kv, h),
                "o_proj.weight": (h, q), "q_norm.weight": (tc["head_dim"],), "k_norm.weight": (tc["head_dim"],)}
        for i, kind in enumerate(tc["layer_types"]):
            p = f"{M.LAYER_PREFIX}{i}."
            shapes.update({p + k: sh for k, sh in common.items()})
            prefix, mixer = ("linear_attn.", linear) if kind == "linear_attention" else ("self_attn.", full)
            shapes.update({p + prefix + k: sh for k, sh in mixer.items()})
        if ck.config["quantization_config"]["quant_method"] == "drama3-int4":
            keys = set()
            for key, shape in shapes.items():
                if key.endswith(tuple("." + base + ".weight" for base in TARGETS)):
                    _int4_matrix(ck, key[:-7], *shape, keys, True)
                else:
                    ck.need(key, "BF16", shape)
                    if ck.t[key][4] != 2 * math.prod(shape):
                        raise S.ConvertError(f"{key}: invalid tensor byte count")
                    keys.add(key)
            for layer in range(tc["num_hidden_layers"]):
                for expert in range(tc["num_experts"]):
                    p = f"{M.LAYER_PREFIX}{layer}.mlp.experts.{expert}."
                    for proj, rows, cols in (("gate", ff, h), ("up", ff, h), ("down", h, ff)):
                        _int4_matrix(ck, p + proj + "_proj", rows, cols, keys, False)
            for key in ck.t:
                if key not in keys and not key.startswith(TOWER):
                    raise S.ConvertError(f"unexpected backbone tensor {key}")
            return
        for key, shape in shapes.items():
            ck.need(key, "BF16", shape)
        count = 0
        for key, (_, _, dtype, shape, size) in ck.t.items():
            if key.startswith(TOWER):
                continue
            if key not in shapes:
                if ".mlp.experts." not in key or not key.endswith((".weight", ".weight_scale_inv")):
                    raise S.ConvertError(f"unexpected backbone tensor {key}")
                count += 1
                if dtype != ("F32" if key.endswith("_inv") else "F8_E4M3"):
                    raise S.ConvertError(f"{key}: expected block-FP8 weights and F32 scales")
            if math.prod(shape) * {"BF16": 2, "F32": 4, "F8_E4M3": 1}[dtype] != size:
                raise S.ConvertError(f"{key}: invalid tensor byte count")
        if count != tc["num_hidden_layers"] * tc["num_experts"] * 6:
            raise S.ConvertError("expected gate, up and down weights and block scales for every routed expert")

    def keys(self, ck):
        return [k for k in super().keys(ck) if not k.startswith(TOWER)
                and not (self.int4 and k.endswith((".g_idx", ".qzeros", ".scales")))]

    def _int4_source(self, base):
        return self.ck.t[base + ".qweight"], self.ck.t[base + ".scales"]

    def chunks(self, name, pool, depth=64):
        t = self.tensors[name]
        if t.form == INT4:
            yield _int4_pack(self._int4_source(t.src[:-8]), t.how)
        else:
            yield from super().chunks(name, pool, depth)

    def _read_experts(self, ck):
        if self.int4:
            return
        self.bank = C.CheckpointExperts(ck)
        if self.bank.source_form != "fp8":
            raise S.ConvertError("expected block-FP8 experts")

    def _chunks(self, pool, layers):
        if self.int4:
            def jobs():
                for layer in layers:
                    p = f"{M.LAYER_PREFIX}{layer}.mlp.experts."
                    for first in range(0, self.n_expert, M.EXPERTS_PER_JOB):
                        yield [self._int4_source(f"{p}{e}.{proj}_proj")
                               for e in range(first, min(first + M.EXPERTS_PER_JOB, self.n_expert))
                               for proj in ("gate", "up", "down")]
            yield from S.bounded_imap(pool, _int4_job, jobs(), 16)
            return
        # The shared converter writes a 16-byte scale trailer. The qwen35moe
        # kernels additionally stride by a whole number of aligned 36-byte blocks.
        if layers != list(range(self.n_layers)) or self.bank.blob + self.pad != self.blob:
            raise S.ConvertError("unexpected Drama 3 expert layout")
        pad = bytes(self.pad)
        for batch in self.bank.chunks(pool, group=M.EXPERTS_PER_JOB):
            for off in range(0, len(batch), self.bank.blob):
                yield batch[off:off + self.bank.blob] + pad

    def expert_source(self):
        if self.int4:
            return self.SOURCE_FORMATS["int4"]
        return "128x128 block FP8, " + self.bank.repack_text()

    def make_kv(self, name):
        kv = super().make_kv(name)
        if self.int4:
            kv["qwen35moe.expert_weight_format"] = INT4
        kv["general.license"] = "fish-audio-community-license"
        c = self.ck.config
        start, end = c.get("semantic_start_token_id"), c.get("semantic_end_token_id")
        tokens = kv["tokenizer.ggml.tokens"]
        if (not isinstance(start, int) or not isinstance(end, int) or end - start != 4095
                or not 0 <= start <= end < len(tokens)
                or any(tokens[start + i] != f"<|semantic:{i}|>" for i in range(4096))):
            raise S.ConvertError("tokenizer.json: invalid Drama 3 semantic token range")
        for key, token in (("eos_token_id", "<|im_end|>"), ("pad_token_id", "<|endoftext|>"),
                           ("audio_pad_token_id", "<|audio_pad|>")):
            pos = c.get(key)
            if not isinstance(pos, int) or not 0 <= pos < len(tokens) or tokens[pos] != token:
                raise S.ConvertError(f"tokenizer.json: {key} does not identify {token}")
        if (kv.get("tokenizer.ggml.eos_token_id") != c["eos_token_id"]
                or kv.get("tokenizer.ggml.padding_token_id") != c["pad_token_id"]):
            raise S.ConvertError("tokenizer_config.json: unexpected EOS or padding token")
        return kv

    def write_sections(self, job, w, pool):
        meta = super().write_sections(job, w, pool)
        if self.int4:
            meta["experts"]["format"] = "int4_g128"
        license_file = self.ck.dir / "LICENSE"
        if license_file.is_file():
            job.file("license/LICENSE", license_file)
        weights = "INT4_G128 experts and attention projections" if self.int4 else "NVFP4 experts"
        job.bytes("license/Notice", (
            "These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.0. "
            "Copyright © 39 AI, INC. All Rights Reserved.\n"
            f"Built with Fish Audio. Modified for Basalt: converted the backbone to {weights}, "
            "Q8_0 projections and an FP8 output head. The audio decoder and codec are omitted.\n"
        ).encode("utf-8"))
        c = self.ck.config
        meta["fish_omni"] = {"backbone_only": True, **{k: c[k] for k in (
            "speech_template_version", "semantic_start_token_id", "semantic_end_token_id",
            "audio_pad_token_id", "eos_token_id")}}
        return meta


def build(a, Job, fingerprint, die):
    quant = json.loads((pathlib.Path(a.checkpoint) / "config.json").read_text(encoding="utf-8")).get("quantization_config")
    fmt = INT4 if (quant or {}).get("quant_method") == "drama3-int4" else "NVFP4"
    a.name = a.name or NAME.replace("NVFP4", fmt)
    if not a.dry_run:
        Q.build(a, Job, fingerprint, die, DramaPlan)
        return
    try:
        plan = DramaPlan(C.Checkpoint(a.checkpoint))
        plan.make_kv(a.name)
        size, _ = plan._layout(range(plan.n_layers))
        dense = sum(t.expected_bytes() for t in plan.tensors.values()) + sum(s.nbytes for s in plan.row_scale.values())
        print(f"{a.name}: {plan.n_layers} qwen35moe layers, {len(plan.tensors)} tensors plus head scales, "
              f"{plan.n_expert * plan.n_layers} {fmt} experts ({size} bytes). "
              f"Weight payload {(size + dense) / 2**30:.3f} GiB. No codebook decoder or codec.")
    except S.ConvertError as err:
        die(str(err))

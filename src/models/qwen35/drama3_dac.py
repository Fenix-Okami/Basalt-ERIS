"""What Fish Speech's codec takes from the descript-audio-codec and audiotools packages to encode a recording.

ERIS runs Drama 3 on ComfyUI's Python, which has neither, and their dependencies could break ComfyUI. `stand_in()` offers
the few layers that the encoder uses under the packages' names. The parameter names are those of codec.pth.
"""
import sys
from types import ModuleType

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return x + (self.alpha * x).sin().square() / (self.alpha + 1e-9)


class VectorQuantize(nn.Module):
    """The nearest entry of a codebook by cosine."""

    def __init__(self, input_dim, codebook_size, codebook_dim):
        super().__init__()
        self.in_proj = weight_norm(nn.Conv1d(input_dim, codebook_dim, 1))
        self.out_proj = weight_norm(nn.Conv1d(codebook_dim, input_dim, 1))
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def forward(self, z):
        latents = self.in_proj(z)
        codes = (F.normalize(latents.mT, dim=-1) @ F.normalize(self.codebook.weight).T).argmax(-1)
        return self.out_proj(self.codebook(codes).mT), codes, latents


class ResidualVectorQuantize(nn.Module):
    def __init__(self, input_dim, n_codebooks, codebook_size, codebook_dim, quantizer_dropout=0.0):
        super().__init__()
        self.codebook_size = codebook_size
        self.quantizers = nn.ModuleList(VectorQuantize(input_dim, codebook_size, codebook_dim) for _ in range(n_codebooks))

    def forward(self, z, n_quantizers=None):
        total, codes, latents = torch.zeros_like(z), [], []
        for quantizer in self.quantizers:
            near, index, latent = quantizer(z - total)
            total = total + near
            codes.append(index)
            latents.append(latent)
        return total, torch.stack(codes, 1), torch.cat(latents, 1), 0.0, 0.0        # without the two training losses


class CodecMixin:
    def get_delay(self):
        return 0                # only the chunked inference of the original package needs it


def stand_in():
    def module(name, **names):
        sys.modules[name] = made = ModuleType(name)
        made.__path__ = []
        vars(made).update(names)

    module("audiotools", AudioSignal=None)
    module("audiotools.ml", BaseModel=nn.Module)
    for name in ("dac", "dac.model", "dac.nn"):
        module(name)
    module("dac.model.base", CodecMixin=CodecMixin)
    module("dac.nn.layers", Snake1d=Snake1d, WNConv1d=lambda *a, **k: weight_norm(nn.Conv1d(*a, **k)),
           WNConvTranspose1d=lambda *a, **k: weight_norm(nn.ConvTranspose1d(*a, **k)))
    module("dac.nn.quantize", ResidualVectorQuantize=ResidualVectorQuantize)

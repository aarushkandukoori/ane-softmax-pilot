"""SmolVLM2-500M vision encoder (SigLIP-style ViT + pixel-shuffle connector), written out in plain PyTorch.

Same network as transformers' SmolVLMVisionTransformer + SmolVLMConnector (an earlier pilot checked it against
transformers: max abs diff 0.0 with the same position ids). Shapes are static (one image size per exported model)
and the attention softmax is written out, so each way of computing it can be swapped in.

softmax_mode (how the attention probabilities are computed):
  "softmax" - the real model: matmul -> scale -> softmax -> matmul (Core ML's softmax op).
  "exp2"    - the real model, softmax written out by hand with a base-2 exponential:
              s2 = QK^T * (scale * log2 e); p = exp2(s2 - max) / sum. Folding log2 e into the score scale follows
              Hao et al. (arXiv 2509.23324, Sec. 5.2.1). On the Neural Engine exp2 is evaluated by the engine's
              own activation lookup table (Bryngelson, arXiv 2606.22283, Sec. 3.5).
  "lut"     - the real model, with the exponential read from an explicit lookup table:
              index = round((max - s2) * LUT_STEPS), clamped to the table; table[i] = 2^(-i / LUT_STEPS);
              p = table[index] / sum. This is the public-op version of a table-lookup softmax (Core ML gather).
  "scale"   - ABLATION: softmax(S) replaced by S * (1/N). Outputs meaningless; only attributes time to softmax.

Moving softmax (or the whole attention core) off the Neural Engine is done at conversion time, not here: see
export_variant.py --fp32.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the pilot folder
WEIGHTS = os.environ.get("SMOLVLM_WEIGHTS",
                         os.path.join(PILOT, "weights", "smolvlm2_500m_vision_connector_fp32.safetensors"))

HIDDEN = 768        # vision hidden size
HEADS = 12          # attention heads (head_dim 64)
LAYERS = 12         # encoder layers
MLP = 3072          # MLP hidden size
PATCH = 16          # patch size (pixels)
IMG = 512           # native tile size (pixels); 32 x 32 = 1024 patches
SCALE = 4           # pixel-shuffle factor in the connector (1024 patches -> 64 tokens)
TEXT_HIDDEN = 960   # language-model hidden size (connector output width)
EPS = 1e-6

LOG2E = 1.0 / math.log(2.0)
LUT_STEPS = 256     # table entries per unit of base-2 exponent (index error <= 1/512 -> <= 0.14% relative)
LUT_SIZE = 4096     # covers exponents 0 to -16; the last entry is 0, so anything below 2^-16 counts as 0


def lut_table():
    """fp32 table of 2^(-i / LUT_STEPS), i = 0 .. LUT_SIZE-1, last entry 0 (Core ML stores it as fp16)."""
    t = torch.pow(2.0, -torch.arange(LUT_SIZE, dtype=torch.float64) / LUT_STEPS).float()
    t[-1] = 0.0
    return t


def original_position_ids(h, w):
    """Position ids for an h x w image with every patch valid (original Idefics3/SmolVLM formula). For a
    512 x 512 tile this is simply 0..1023."""
    n = IMG // PATCH
    nh, nw = h // PATCH, w // PATCH
    boundaries = torch.arange(1 / n, 1.0, 1 / n)
    bh = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / nh), boundaries, right=True)
    bw = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / nw), boundaries, right=True)
    return (bh[:, None] * n + bw).flatten()


class Attention(nn.Module):
    def __init__(self, softmax_mode, n_tokens):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN)
        self.k_proj = nn.Linear(HIDDEN, HIDDEN)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN)
        self.out_proj = nn.Linear(HIDDEN, HIDDEN)
        self.softmax_mode = softmax_mode
        self.head_dim = HIDDEN // HEADS
        self.scale = self.head_dim ** -0.5
        self.stand_in = 1.0 / n_tokens
        self.n_tokens = n_tokens
        if softmax_mode == "lut":
            self.register_buffer("lut", lut_table(), persistent=False)

    def probs(self, q, k):
        m = self.softmax_mode
        if m == "softmax":
            return torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        if m == "scale":
            return torch.matmul(q, k.transpose(-1, -2)) * self.scale * self.stand_in   # ABLATION stand-in
        if m in ("exp2", "lut"):
            s2 = torch.matmul(q, k.transpose(-1, -2)) * (self.scale * LOG2E)        # scores in base-2 units
            d = s2 - s2.amax(dim=-1, keepdim=True)                                   # <= 0
            if m == "exp2":
                e = torch.exp2(d)
            else:
                idx = torch.clamp(torch.round(d * -float(LUT_STEPS)), 0, LUT_SIZE - 1).long()
                e = F.embedding(idx, self.lut.view(-1, 1)).squeeze(-1)               # table lookup (gather)
            return e / e.sum(dim=-1, keepdim=True)
        raise ValueError(m)

    def forward(self, x):
        b, n, c = 1, self.n_tokens, HIDDEN   # static shapes (batch 1), so the traced graph has no shape ops
        q = self.q_proj(x).view(b, n, HEADS, self.head_dim).transpose(1, 2)   # (b, heads, n, d)
        k = self.k_proj(x).view(b, n, HEADS, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, HEADS, self.head_dim).transpose(1, 2)
        o = torch.matmul(self.probs(q, k), v).transpose(1, 2).reshape(b, n, c)
        return self.out_proj(o)


class Layer(nn.Module):
    def __init__(self, softmax_mode, n_tokens):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(HIDDEN, eps=EPS)
        self.self_attn = Attention(softmax_mode, n_tokens)
        self.layer_norm2 = nn.LayerNorm(HIDDEN, eps=EPS)
        self.fc1 = nn.Linear(HIDDEN, MLP)
        self.fc2 = nn.Linear(MLP, HIDDEN)

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.layer_norm2(x)), approximate="tanh"))
        return x


class SmolVLMVisionEncoder(nn.Module):
    """pixel_values (B, 3, H, W), already normalized -> image features (B, (H/64)*(W/64), 960)."""

    def __init__(self, h=IMG, w=IMG, softmax_mode="softmax"):
        super().__init__()
        assert h % (PATCH * SCALE) == 0 and w % (PATCH * SCALE) == 0 and h == w
        self.h, self.w = h, w
        n_tokens = (h // PATCH) * (w // PATCH)
        self.patch_embedding = nn.Conv2d(3, HIDDEN, kernel_size=PATCH, stride=PATCH)
        self.position_embedding = nn.Embedding((IMG // PATCH) ** 2, HIDDEN)
        self.register_buffer("position_ids", original_position_ids(h, w), persistent=False)
        self.layers = nn.ModuleList([Layer(softmax_mode, n_tokens) for _ in range(LAYERS)])
        self.post_layernorm = nn.LayerNorm(HIDDEN, eps=EPS)
        self.proj = nn.Linear(HIDDEN * SCALE * SCALE, TEXT_HIDDEN, bias=False)  # connector projection

    def pixel_shuffle(self, x):
        # same reshapes as transformers' SmolVLMConnector.pixel_shuffle (scale 4), with static Python ints
        b, n, c = 1, (self.h // PATCH) * (self.w // PATCH), HIDDEN
        s = self.h // PATCH
        x = x.view(b, s, s, c)
        x = x.view(b, s, s // SCALE, c * SCALE)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(b, s // SCALE, s // SCALE, c * SCALE * SCALE)
        x = x.permute(0, 2, 1, 3)
        return x.reshape(b, n // (SCALE * SCALE), c * SCALE * SCALE)

    def forward(self, pixel_values):
        x = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)    # (B, N, 768)
        x = x + self.position_embedding(self.position_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.post_layernorm(x)
        return self.proj(self.pixel_shuffle(x))


def hf_to_local(sd):
    """Map checkpoint tensor names (model.vision_model.*, model.connector.*) to this module's names."""
    out = {}
    for k, v in sd.items():
        if k.startswith("model.connector.modality_projection.proj."):
            out["proj." + k.split(".")[-1]] = v
            continue
        k2 = k.replace("model.vision_model.", "")
        k2 = k2.replace("embeddings.patch_embedding", "patch_embedding")
        k2 = k2.replace("embeddings.position_embedding", "position_embedding")
        k2 = k2.replace("encoder.layers.", "layers.")
        k2 = k2.replace(".mlp.fc1", ".fc1").replace(".mlp.fc2", ".fc2")
        out[k2] = v
    return out


def build(h=IMG, softmax_mode="softmax"):
    """Build the encoder for an h x h input and load the real SmolVLM2-500M weights (fp32)."""
    m = SmolVLMVisionEncoder(h, h, softmax_mode)
    sd = hf_to_local(load_file(WEIGHTS))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k not in ("position_ids",) and not k.endswith(".lut")]
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
    return m.eval()

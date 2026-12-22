"""Frozen visual paths with the released checkpoints. All expose patch tokens before task heads."""
import sys
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

import download as sources
from protocol import require
from download import META_SHA, digest

STANDARD = ([.485, .456, .406], [.229, .224, .225])
RAW = ([0., 0., 0.], [1., 1., 1.])


def hf_model(name, folder):
    import transformers
    from transformers import VideoMAEForPreTraining, VideoPrismVisionModel, VJEPA2Model
    cls, size, batch, grid = {
        "vjepa2-l": (VJEPA2Model, 256, 4, (2048, 1024)),
        "videomae-b": (VideoMAEForPreTraining, 224, 8, (1568, 768)),
        "videoprism-b": (VideoPrismVisionModel, 288, 4, (4096, 768)),
    }[name]
    full, loading = cls.from_pretrained(str(folder), local_files_only=True, output_loading_info=True)
    require(not any(loading.values()), f"Incomplete {name} weights {str(loading)[:500]}")
    if name == "vjepa2-l":
        model = full.encoder
    elif name == "videomae-b":
        model = full.videomae
    else:
        model = full

    def features(x):
        y = model(x).last_hidden_state
        require(tuple(y.shape[1:]) == grid, f"Unexpected {name} patches {y.shape}")
        return y

    return model, features, RAW if name == "videoprism-b" else STANDARD, size, batch, transformers.__version__


def jepa21(folder):
    version = sources.prepare("vj")
    sys.path.insert(0, str((sources.ROOT/"vj").resolve()))
    from app.vjepa_2_1.models.vision_transformer import vit_base
    model = vit_base(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
                     use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
                     use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
    path = folder/"encoder.pt"
    require(digest(path) == META_SHA, "Incorrect Meta encoder")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["ema_encoder"]
    model.load_state_dict({k.removeprefix("module.").removeprefix("backbone."): v
                           for k, v in state.items()}, strict=True)

    def features(x):
        y = model(x.transpose(1, 2).contiguous())
        require(tuple(y.shape[1:]) == (1568, 768), f"Unexpected V-JEPA 2.1 output {y.shape}")
        return y

    # Preserve the 384 checkpoint's RoPE reference grid. The forward pass uses its variable grid.
    return model, features, STANDARD, 224, 8, version


def sdpa(self, x):
    """Evaluation-only equivalent of the two upstream eager attention paths, using PyTorch SDPA."""
    batch, n, width = x.shape
    if hasattr(self, "q_bias"):
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        q, k, v = F.linear(x, self.qkv.weight, bias).chunk(3, dim=-1)
    else:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.qk_normalization:
            q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)

    def heads(t):
        return t.view(batch, n, self.num_heads, -1).transpose(1, 2)

    out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), scale=self.scale, dropout_p=0.)
    return self.proj(out.transpose(1, 2).reshape(batch, n, width))


class PatchTrunk(nn.Module):
    """Keep the trained visual transformer and discard every classifier, pooler and projector."""

    def __init__(self, base, iv):
        super().__init__()
        self.patch_embed = base.patch_embed
        self.blocks = base.blocks
        self.iv = iv
        if iv:
            self.cls_token = base.cls_token
            self.pos_embed = base.pos_embed
        else:
            self.register_buffer("pos_embed", base.pos_embed.detach(), persistent=False)

    def use_sdpa(self):
        for block in self.blocks:
            block.attn.forward = MethodType(sdpa, block.attn)

    def forward(self, x):
        b = len(x)
        if self.iv:
            # The learned positional grid supports 8 frames. Preserve all 16 in two ordered clips.
            x = x.reshape(2*b, 8, 3, 224, 224)
        x = self.patch_embed(x.transpose(1, 2).contiguous())
        if self.iv:
            x = torch.cat((self.cls_token.expand(2*b, -1, -1), x.flatten(1, 2)), dim=1) + self.pos_embed
        else:
            x = x + self.pos_embed.to(x)
        for block in self.blocks:
            x = block(x)
        return x[:, 1:].reshape(b, 4096, 768) if self.iv else x


def opengvlab(name, folder, optimized=True):
    iv = name == "internvideo2-b"
    version = sources.prepare("iv" if iv else "vm")
    sys.path.insert(0, str(sources.ROOT.resolve()))
    if iv:
        from iv_cpu.internvideo2 import internvideo2_base_patch14_224
        base = internvideo2_base_patch14_224(use_flash_attn=False, use_fused_mlp=False,
                                             use_fused_rmsnorm=False, num_frames=8)
        state = torch.load(folder/"pytorch_model.bin", map_location="cpu", weights_only=True)
    else:
        from vm.models.modeling_finetune import vit_base_patch16_224
        base = vit_base_patch16_224(num_classes=710)
        state = torch.load(folder/"vit_b_k710_dl_from_giant.pth", map_location="cpu",
                           weights_only=True)["module"]
    trunk = PatchTrunk(base, iv)
    trunk.load_state_dict({k: v for k, v in state.items()
                           if k.startswith(("blocks.", "patch_embed.")) or k in {"pos_embed", "cls_token"}},
                          strict=True)
    if optimized:
        trunk.use_sdpa()
    return trunk, trunk, STANDARD, 224, 4 if iv else 8, version+" pytorch-sdpa"


def build_video(name, folder):
    if name in {"vjepa-l", "vjepa21-b"}:
        # The two released implementations share initialization and mask helpers.
        version = sources.prepare("jepa")
        sys.path.insert(0, str((sources.ROOT/"jepa").resolve()))
    if name == "vjepa-l":
        from src.models.vision_transformer import vit_large
        state = torch.load(folder/"vitl16.pth.tar", map_location="cpu", weights_only=True,
                           mmap=True)["target_encoder"]
        with torch.device("meta"):
            model = vit_large(img_size=224, patch_size=16, num_frames=16, tubelet_size=2,
                              uniform_power=True)
        model.load_state_dict({k.removeprefix("module.").removeprefix("backbone."): v
                               for k, v in state.items()}, strict=True, assign=True)
        return model, lambda x: model(x.transpose(1, 2).contiguous()), STANDARD, 224, 4, version
    if name == "vjepa21-b":
        return jepa21(folder)
    if name in {"videomaev2-b", "internvideo2-b"}:
        return opengvlab(name, folder)
    return hf_model(name, folder)

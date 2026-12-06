"""Two-pass six-stem inference from a packed safetensors checkpoint."""
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

from ..model import STEMS_6
from .fast import FastGaborformer

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp8": "fp8"}


def is_amalgam(path):
    if not os.fspath(path).endswith(".safetensors"):
        return False
    with safe_open(path, framework="pt") as bundle:
        return (bundle.metadata() or {}).get("format") == "gaborformer-amalgam-v1"


class AmalgamSeparator:
    """Separate six stems with a second pass dedicated to guitar, piano, and other."""

    stems = STEMS_6
    n_stems = len(stems)

    def __init__(self, bundle_path, device="cuda", precision="fp16", compile_trunk=False):
        self.device = torch.device(device)
        self.precision = precision
        with safe_open(bundle_path, framework="pt") as bundle:
            meta = bundle.metadata() or {}
            if meta.get("format") != "gaborformer-amalgam-v1":
                raise ValueError("Expected a packed Amalgam checkpoint.")
            tier = json.loads(meta["tiers"]).get("2p")
            if tier is None or tuple(json.loads(meta["stems"])) != self.stems:
                raise ValueError("Expected an Amalgam 2P checkpoint with six stems.")
            self.weights = tier["weights"]
            model_configs = json.loads(meta["models"])
            keys = tuple(bundle.keys())
            self.models = []
            for name, kept in zip(tier["models_used"], (tuple(range(6)), (3, 4, 5)), strict=True):
                config = model_configs[name]
                if tuple(config["kept_stems"]) != kept:
                    raise ValueError("Unexpected stem layout in the Amalgam checkpoint.")
                model = FastGaborformer(config["cfg"], kept_stems=kept)
                prefix = name + "."
                state = {k[len(prefix):]: bundle.get_tensor(k) for k in keys if k.startswith(prefix)}
                model.load_state_dict(state, strict=True)
                del state
                self.models.append(model.prepare(self.device, dtype=DTYPES[precision], compile_trunk=compile_trunk))
        self.length = self.models[0].length
        self.window = torch.hann_window(4096, device=self.device, dtype=torch.float32)

    @staticmethod
    def _run_pass(model, mix, overlap, batch_size):
        length = model.length
        hop = max(1, int(round(length * (1.0 - overlap))))
        pad = length - hop
        samples = mix.shape[-1]
        total = max(length, pad + samples + pad)
        total += (-(total - length)) % hop
        padded = F.pad(mix, (pad, total - samples - pad))
        starts = range(0, total - length + 1, hop)
        window = 1.0 - torch.linspace(-1.0, 1.0, length + 2, device=mix.device, dtype=torch.float32)[1:-1].abs()
        output = mix.new_zeros(len(model.kept_stems), 2, total)
        norm = mix.new_zeros(total)
        for i in range(0, len(starts), batch_size):
            offsets = starts[i:i + batch_size]
            chunks = torch.stack([padded[:, offset:offset + length] for offset in offsets])
            # Keep one graph shape even when the final batch is incomplete.
            if model._compiled_trunk is not None and len(offsets) < batch_size:
                chunks = F.pad(chunks, (0, 0, 0, 0, 0, batch_size - len(offsets)))
            for offset, stems in zip(offsets, model(chunks)):
                output[..., offset:offset + length] += stems * window
                norm[offset:offset + length] += window
        return (output / norm.clamp_min(1e-8))[..., pad:pad + samples]

    def _stft(self, wav):
        if wav.shape[-1] < 2049:
            wav = F.pad(wav, (0, 2049 - wav.shape[-1]))
        return torch.stft(wav, n_fft=4096, hop_length=1024, window=self.window, return_complex=True)

    @torch.inference_mode()
    def separate(self, mix, batch_size=4, overlap=0.5, fast=False):
        if mix.ndim != 2 or mix.shape[0] not in (1, 2) or mix.shape[-1] == 0:
            raise ValueError("Expected nonempty mono or stereo audio.")
        if not 0 <= overlap < 1 or batch_size < 1:
            raise ValueError("Overlap must be in [0, 1) and batch size must be positive.")
        mix = mix.to(device=self.device, dtype=torch.float32).expand(2, -1)
        matmul = torch.backends.cuda.matmul
        use_fp16_accum = (
            self.device.type == "cuda" and self.models[0]._compute_dtype == torch.float16
            and hasattr(matmul, "allow_fp16_accumulation")
        )
        if use_fp16_accum:
            previous_accum = matmul.allow_fp16_accumulation
            matmul.allow_fp16_accumulation = True
        try:
            first = self._run_pass(self.models[0], mix, overlap, batch_size)
            residual = mix - (first[0] + first[1] + first[2])
            second = self._run_pass(self.models[1], residual, 0.25 if fast else overlap, batch_size)
        finally:
            if use_fp16_accum:
                matmul.allow_fp16_accumulation = previous_accum

        # Reflect padding in the STFT needs more than half a window of audio.
        samples = mix.shape[-1]
        blended = []
        for index, name in enumerate(self.stems[3:]):
            weights = self.weights[name]
            a = self._stft(first[index + 3])
            b = self._stft(second[index])
            magnitude = weights["p1"] * a.abs().clamp_min(1e-8) + weights["p2"] * b.abs().clamp_min(1e-8)
            phase = torch.angle(weights["p1"] * a + weights["p2"] * b)
            blended.append(torch.polar(magnitude.clamp_min(1e-12), phase))

        gpo = torch.stack(blended)
        power = (gpo.abs() ** 2).sum(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
        power[1] = 0  # Keep the piano estimate fixed during mixture consistency.
        difference = self._stft(residual) - gpo.sum(dim=0)
        gpo = gpo + (power / (power.sum(dim=0, keepdim=True) + 1e-12)) * difference[None]
        harmonic = [torch.istft(z, n_fft=4096, hop_length=1024, window=self.window, length=max(samples, 2049))[..., :samples]
                    for z in gpo]
        return torch.stack([*first[:3], *harmonic])

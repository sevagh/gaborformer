# CLI usage

Install from the repository root with `python -m pip install -e .` (Python 3.10+ and PyTorch 2.4+). Use a CUDA-enabled PyTorch build for GPU inference. With uv, use `uv run gaborformer` in place of `gaborformer`.

```bash
gaborformer song.wav --out separated
gaborformer song.wav --model 6s --out separated-6s
gaborformer song.wav --model amalgam-2p --out separated-2p
```

The CLI downloads and verifies the selected checkpoint on first use. Use `--offline` for cached weights or `--weights /path/to/checkpoint` to load a local file. See the [weight downloads](../weights/README.md).

Inputs can be mono or stereo and are resampled to 44.1 kHz with SoXR. Install FFmpeg for M4A/AAC. The CLI writes 44.1 kHz stereo float WAVs under `<out>/<track>/`.

## 6-stem model

Both six-stem variants write vocals, drums, bass, guitar, piano and other. The single-pass model uses BF16 on CUDA by default. Amalgam 2P uses FP16, including native FP16 accumulation when supported.

```bash
gaborformer song.wav --model amalgam-2p --compile
gaborformer song.wav --model amalgam-2p --fast
```

`--compile` compiles the transformer trunk and caches kernels under `~/.cache/gaborformer/inductor` by default. `--fast` uses 25% overlap on the second pass. For FP8 trunk inference use `--precision fp8` with CUDA PyTorch 2.8 and a compatible Ada, Hopper or Blackwell GPU. The engine probes support and falls back to FP16 on unsupported CUDA devices. The reported SDR uses FP16.

Use `--batch-size 1` to reduce GPU memory usage. CPU inference uses FP32. Run `gaborformer --help` for all options.

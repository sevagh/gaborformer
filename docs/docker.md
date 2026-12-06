# Docker and listening comparisons

Build from the repository root. GPU inference requires the NVIDIA Container Toolkit. The image includes FFmpeg.

```bash
docker build -t gaborformer .
TRACK="/absolute/path/to/your-track.m4a"

docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -v "$(dirname "$TRACK"):/input:ro" \
  -v "$PWD:/work" \
  -v gaborformer-cache:/cache \
  gaborformer "/input/$(basename "$TRACK")" \
  --out /work/separated --include-competitors
```

The command creates `separated/<track>/` with outputs from Gaborformer, DiCoSe and BS-RoFormer-SW. All three receive the same 44.1 kHz stereo input. The listening runner sums guitar and piano into other for six-stem models. Use `--model amalgam-2p` to compare Amalgam, or override the entry point with `--entrypoint gaborformer` to run the [native CLI](usage.md) and write all six stems.

Remove `--include-competitors` to run Gaborformer alone. Use `--download-only` in place of the audio path to populate the cache, and `--offline` to reuse it without downloads.

If Docker reports an NVIDIA device or NVML error on Linux, add `--device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm` before the image name. For CPU inference, omit the GPU and device flags and pass `--cpu` after the image name. For FP8 and native FP16 accumulation, use the native CLI with PyTorch 2.8 on supported hardware.

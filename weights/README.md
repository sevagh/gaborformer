# Pretrained weights

Download the checkpoints from [Hugging Face](https://huggingface.co/sevagh/gaborformer) or the R2 mirror:

## 4-stem (vocals, drums, bass, other — MUSDB18-HQ only)

| File | Size | Hugging Face | R2 mirror |
|---|---:|---|---|
| `gaborformer-fp16.safetensors` | 533 MB | [Download](https://huggingface.co/sevagh/gaborformer/resolve/v1.0.0/gaborformer-fp16.safetensors) | [Download](https://gaborformer.sevag.xyz/gaborformer-fp16.safetensors) |
| `gaborformer-fp32.safetensors` | 1.07 GB | [Download](https://huggingface.co/sevagh/gaborformer/resolve/v1.0.0/gaborformer-fp32.safetensors) | [Download](https://gaborformer.sevag.xyz/gaborformer-fp32.safetensors) |
| `gaborformer.pt` | 1.07 GB | [Download](https://huggingface.co/sevagh/gaborformer/resolve/v1.0.0/gaborformer.pt) | [Download](https://gaborformer.sevag.xyz/gaborformer.pt) |

## 6-stem (vocals, drums, bass, guitar, piano, other)

| File | Size | Status |
|---|---:|---|
| `gaborformer-6s-fp16.safetensors` | 696 MB | Staged locally (pending Hugging Face upload) |
| `gaborformer-6s-fp32.safetensors` | 1.39 GB | Staged locally (pending Hugging Face upload) |
| `gaborformer-6s.pt` | 1.39 GB | Staged locally (pending Hugging Face upload) |

Use FP16 for inference, or FP32 / `.pt` for further training. Verify downloads against [SHA256SUMS](SHA256SUMS). All weights use the [non-commercial license](LICENSE).

The CLI downloads the 4-stem checkpoint from Hugging Face by default, and detects 4-stem vs. 6-stem checkpoints automatically from metadata when passed with `--weights`:

```bash
gaborformer song.wav --weights weights/gaborformer-fp16.safetensors
gaborformer song.wav --weights weights/gaborformer-6s-fp16.safetensors
```

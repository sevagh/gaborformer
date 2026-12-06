# Architecture and training

## Architecture

Gaborformer uses the [nonstationary Gabor transform](https://doi.org/10.1016/j.cam.2011.09.011) for spectral masking, continuing [xumx-sliCQ](https://arxiv.org/abs/2112.05509) and the [sliCQ framework](https://doi.org/10.1109/TASL.2012.2234114). The front end uses linear bands below 4 kHz, constant-Q bands above 4 kHz and extra analysis-only bass bins below 500 Hz. The [BS-RoFormer](https://doi.org/10.1109/ICASSP48485.2024.10446843) trunk attends across time and bands. Inverse NSGT reconstructs the masked stems. Eight-second chunks are joined with triangular overlap-add.

Amalgam 2P first separates six stems from the mixture. It subtracts vocals, drums and bass, then applies a three-head specialist to the residual. It blends the two guitar, piano and other estimates in the STFT domain. A mixture-consistency correction distributes the final residual across guitar and other while preserving the piano estimate. The packed engine groups linear projections for batched matrix multiplication, precomputes rotary embeddings and selects CUDA attention kernels per axis.

## Training

The four-stem model uses the standard 86 training and 14 validation tracks from MUSDB18-HQ. Training uses stem remixing, waveform and multi-resolution STFT L1 losses, AdamW, BF16 and EMA. It progresses from 84 to 115 to 131 band tokens by initializing finer bands from trained weights. Reproducing the recipe on A100 or H100 Spot instances is estimated to cost a few thousand US dollars, depending on rates and interruptions.

The released single-pass six-stem model is warm-started from the four-stem model and trained with MUSDB18-HQ, MoisesDB, MedleyDB and additional multitrack and solo-instrument corpora. Amalgam 2P uses updated six-stem weights trained with additional MedleyDB 2.0 material and a second-pass model whose piano head comes from a piano specialist.

## Fine-tuning

Use the [single-model FP32 `.pt` weights](../weights/README.md) to start a new training run. They contain model weights and configuration. The bundled trainer supports four stems. Six-stem fine-tuning requires a six-stem trainer. The packed Amalgam bundle is for inference.

```bash
python -m gaborformer.train --musdb /path/to/musdb18hq --run-dir runs/finetune \
    --init-from weights/gaborformer.pt --steps 60000 --lr 1e-4
```

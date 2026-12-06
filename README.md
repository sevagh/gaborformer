# Gaborformer

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-sevagh%2Fgaborformer-yellow)](https://huggingface.co/sevagh/gaborformer)

Gaborformer is my music stem separation model. It pairs an invertible nonstationary Gabor transform ([NSGT][nsgt-paper], [sliCQ][slicq-paper]) with a [band-split RoPE transformer][bsrf-paper], building on [xumx-sliCQ][xumx-paper] and [Phil Wang’s BS-RoFormer implementation][lucidrains]. I developed it with substantial [AI coding assistance](#ai-assistance).

I trained the 4-stem model on the standard 86-track MUSDB18-HQ training split. It scores **11.46 dB cSDR** on the test set. **Amalgam 2P** is the two-pass 6-stem model. It scores **9.06 dB uSDR** on MoisesDB-30 and raises piano from **4.14 to 5.19 dB** over my single-pass release. BS-RoFormer-SW scores **9.39 dB** overall on the same split.

```bash
git clone https://github.com/sevagh/gaborformer.git
cd gaborformer
python -m pip install -e .
gaborformer song.wav
gaborformer song.wav --model 6s --out separated-6s
gaborformer song.wav --model amalgam-2p --out separated-2p
```

Weights download automatically. [CLI](docs/usage.md) · [Docker](docs/docker.md) · [Weights](weights/README.md) · [Architecture and training](docs/research.md)

Tables A and B use cSDR in dB on the 50-track MUSDB18-HQ test set. [Sources and evaluation protocol](docs/results.md#a-trained-on-musdb18-hq-only).

## A. Trained on MUSDB18-HQ only

| System | Parameters | Training songs | Avg | Vocals | Drums | Bass | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gaborformer** | **266.6M** | **86** | **11.46** | **12.05** | **12.18** | **12.27** | **9.34** |
| [DiCoSe (T=1)][dicose] | 131M + 180M | 100‡ | 10.41 | 11.02 | 12.15 | 10.20 | 8.27 |
| [BS-RoFormer L=9][mel] | 82.8M reported§ | HQ train† | 10.02 | 11.02 | 9.66 | 11.58 | 7.80 |
| [Moises-Light][moises] | 4 × 5M | 86 | 9.96 | 10.92 | 10.93 | 10.04 | 7.95 |
| [SFC-Locoformer Medium][sfc] | 16.0M | 86 | 9.95 | 9.94 | 11.25 | 10.85 | 7.77 |

† Validation split unspecified. ‡ DiCoSe backbone data inferred from its upstream listing. § Combined parameter count unspecified.

## B. Additional or undisclosed training data

| System | Parameters | Training data | Avg | Vocals | Drums | Bass | Other |
|---|---:|---|---:|---:|---:|---:|---:|
| [BS-RoFormer L=12, SDX'23 winner][bsrf] | 3 × 93.4M | HQ + 450 train / 50 validation | 11.99 | 12.72 | 12.91 | 13.32 | 9.01 |
| [BS-RoFormer-SW](tests/results/bs-roformer-sw.json) | 174.7M | Not disclosed | 11.80 | 11.98 | 13.28 | 12.24 | 9.72 |
| *Gaborformer* | *266.6M* | *86 HQ songs only* | *11.46* | *12.05* | *12.18* | *12.27* | *9.34* |
| [Moises-Light + MoisesDB][moises-extra] | 4 × 5M | 86 HQ + 235 MoisesDB | 10.31 | 11.10 | 11.10 | 10.77 | 8.28 |
| [SCNet-large + MoisesDB][scnet] | 41.2M | 100 HQ + 235 MoisesDB | 9.92 | 11.10 | 11.23 | 9.86 | 7.51 |

BS-RoFormer-SW was evaluated by us, folding guitar and piano into other.

## C. MoisesDB-30 · six stems

Whole-track uSDR in dB on the same 30 tracks for all systems. We average each stem over tracks where it is present.

| System | Parameters | Avg | Vocals | Drums | Bass | Guitar | Piano | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BS-RoFormer-SW | 174.7M | **9.39** | 11.53 | 13.93 | **12.96** | **7.57** | **6.69** | **3.69** |
| **Gaborformer Amalgam 2P** | **541.8M** | **9.06** | **11.85** | **14.22** | 12.88 | 6.92 | 5.19 | 3.32 |
| **Gaborformer 6-stem** | **347.7M** | 8.76 | **11.85** | **14.22** | 12.90 | 6.84 | 4.14 | 2.61 |
| `htdemucs_6s` | 27.4M | 6.06 | 9.09 | 11.19 | 10.34 | 4.05 | 1.42 | 0.25 |

[Evaluation protocol and benchmark files](docs/results.md#6-stem-evaluation-moisesdb-30).

To keep training or fine-tune, use the single-model `.pt` checkpoint from the [weights page](weights/README.md).

## AI assistance

This project was developed with substantial AI coding assistance, including Anthropic Claude, OpenAI Codex, and Google Gemini. It was driven by the author's longstanding interest in bringing the nonstationary Gabor transform to music source separation, continuing the idea explored in the 2021 master's thesis project [xumx-sliCQ](https://github.com/sevagh/xumx-sliCQ). The author directed the research and is responsible for the released code and reported results.

## License

Code is [MIT](LICENSE). Weights are for [non-commercial use](weights/LICENSE).

[dicose]: https://arxiv.org/html/2412.06965v2#S5.T2.4.1
[bsrf]: https://arxiv.org/html/2309.02612
[mel]: https://arxiv.org/html/2310.01809#S1.T1.2
[moises]: https://arxiv.org/html/2510.06785v1#S5.T4.2.1
[moises-extra]: https://arxiv.org/html/2510.06785v1#S5.T5
[sfc]: https://arxiv.org/html/2602.08671#S5.T1.9.1
[scnet]: https://arxiv.org/html/2401.13276#S4.T2.1
[xumx-paper]: https://arxiv.org/abs/2112.05509
[nsgt-paper]: https://doi.org/10.1016/j.cam.2011.09.011
[slicq-paper]: https://doi.org/10.1109/TASL.2012.2234114
[bsrf-paper]: https://doi.org/10.1109/ICASSP48485.2024.10446843
[lucidrains]: https://github.com/lucidrains/BS-RoFormer

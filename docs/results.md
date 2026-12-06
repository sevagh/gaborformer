# Evaluation

The [README](../README.md) contains the SDR tables. Higher scores are better.

## A. Trained on MUSDB18-HQ only

Tables A and B use the same 50-track MUSDB18-HQ test set. Gaborformer uses BSSEval v4 cSDR, aggregated as the median of 1-second windows within each track, then the median across tracks per stem. The overall score is the mean of the four stem scores.

Gaborformer uses the standard 86 training / 14 validation split. The DiCoSe paper reports MUSDB18-HQ training. Its backbone data are inferred from the [matching upstream listing](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/pretrained_models.md). The BS-RoFormer L=9 paper reports 82.8M parameters and leaves both the validation split and combined system size unspecified.

## B. Additional or undisclosed training data

Published comparison scores are linked from the README. We measured [BS-RoFormer-SW](../tests/results/bs-roformer-sw.json) with FP16, 588,800-sample chunks and 50% overlap, summing guitar and piano into other. The SDX'23 winner uses three stem-specific models and obtains other by subtraction.

[Gaborformer 6-stem](../tests/results/gaborformer-6s-musdb18hq.json) and [Amalgam 2P](../tests/results/gaborformer-amalgam-2p-musdb18hq.json) use the same 50 tracks and the same fold into other. The single-pass model uses BF16 with batch size 8. Amalgam 2P uses FP16 with batch size 4. Both use 8-second chunks at 50% overlap.

## Released-checkpoint validation

Each linked run covers all 50 tracks. The default is BF16 compute with FP16-stored weights, 8-second chunks, 50% overlap and batch size 8.

| Setting | Avg cSDR |
|---|---:|
| [Default BF16](../tests/results/gaborformer-default.json) | 11.46 |
| [BF16 compiled](../tests/results/gaborformer-compile.json) | 11.46 |
| [FP16](../tests/results/gaborformer-fp16.json) | 11.46 |
| [FP32](../tests/results/gaborformer-fp32.json) | 11.46 |

[Original FP32-checkpoint evaluation](../tests/results/gaborformer.json).

## 6-stem evaluation (MoisesDB-30)

We evaluated all systems on the same 30 artist-disjoint MoisesDB tracks held out from Gaborformer training. Competitor training overlap is unknown. We compute whole-track uSDR (MDX new SDR) and average over tracks where the stem is present: 30 each for vocals, drums, bass and guitar, 15 for piano, and 22 for other. The overall average weights the six stem means equally.

- [Amalgam 2P](../tests/results/gaborformer-amalgam-2p-moisesdb.json) uses the optimized FP16 engine and 50% overlap. The JSON also records the 25% second-pass overlap variant.
- [Gaborformer 6-stem](../tests/results/gaborformer-6s-moisesdb.json) uses BF16 autocast, 50% overlap and batch size 8.
- [BS-RoFormer-SW](../tests/results/bs-roformer-sw-moisesdb.json) and [htdemucs_6s](../tests/results/htdemucs-6s-moisesdb.json) are the comparison runs.

# AutoVLA results

Last verified: 2026-09-21.

This page records the accepted AutoVLA results currently available in
CWMDriveVLA. It separates paper numbers, evaluation of the released checkpoint
through the framework, and checkpoints trained with the framework. All NAVSIM
framework rows use the same 11,929-sample `navtest` split and report PDMS and
its components on a 0–100 scale.

## Headline result

The best accepted CWMDriveVLA-trained result is the H20 mixed-CoT SFT
checkpoint: **77.9452 PDMS** on all 11,929 NAVSIM test samples. It improves
PDMS by **2.1994** over the framework-trained no-CoT checkpoint, while remaining
**2.5948** below the paper's one-shot SFT result and **11.1648** below the
paper's Post-RFT result.

The released `AutoVLA_PDMS_89.ckpt` reaches **89.5715 PDMS** through
CWMDriveVLA, **0.4615** above the paper's 89.11 Post-RFT result.
This establishes paper-level framework evaluation of the released checkpoint;
it does not establish that a framework-trained checkpoint has reproduced the
paper result.

## NAVSIM full-split results

| Source | Samples | PDMS &uarr; | Collision &uarr; | Area &uarr; | Direction &uarr; | Progress &uarr; | TTC &uarr; | Comfort &uarr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper, one-shot SFT | paper test set | 80.5400 | 96.8900 | 92.4200 | 94.4300 | 75.8200 | 88.0600 | 99.9400 |
| Paper, Post-RFT | paper test set | **89.1100** | 98.4100 | 95.6400 | 95.4000 | 81.8700 | **98.0400** | 99.9400 |
| Paper, Best-of-N | paper test set | 92.1200 | 99.1400 | 97.0800 | 95.5100 | 87.5500 | 97.1200 | 99.9800 |
| Released `AutoVLA_PDMS_89.ckpt`, evaluated by CWMDriveVLA | 11,929 | **89.5715** | **99.3964** | **96.0013** | **98.1055** | **82.7275** | 97.5941 | 99.8910 |
| CWMDriveVLA-trained L20 one-epoch engineering baseline | 11,929 | 48.2281 | 85.4011 | 69.5197 | 87.0274 | 42.0404 | 75.3709 | 99.7988 |
| CWMDriveVLA-trained H20 no-CoT SFT | 11,929 | 75.7459 | 95.8463 | 85.7909 | 95.1798 | 70.5651 | 90.1920 | **100.0000** |
| CWMDriveVLA-trained H20 mixed-CoT SFT | 11,929 | **77.9452** | **96.2193** | **87.7609** | **95.6032** | **73.2107** | **90.4435** | 99.9832 |

The paper's Best-of-N result is not a single-trajectory deployment result. It
uses an oracle scorer to select the best trajectory from six generated
candidates. The framework rows above each evaluate one generated trajectory
per sample.

Official AutoVLA inference uses stochastic generation. A framework result that
is slightly above the paper number should therefore be read as agreement at the
reported-metric level, not as evidence that the released checkpoint exceeds
the paper model.

### CWMDriveVLA-trained deltas

| Comparison | PDMS | Collision | Area | Direction | Progress | TTC | Comfort |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed-CoT minus no-CoT | **+2.1994** | +0.3730 | **+1.9700** | +0.4233 | **+2.6456** | +0.2515 | -0.0168 |
| Mixed-CoT minus paper one-shot SFT | -2.5948 | -0.6707 | -4.6591 | +1.1732 | -2.6093 | +2.3835 | +0.0432 |
| Mixed-CoT minus paper Post-RFT | -11.1648 | -2.1907 | -7.8791 | +0.2032 | -8.6593 | -7.5965 | +0.0432 |
| Released checkpoint minus paper Post-RFT | **+0.4615** | +0.9864 | +0.3613 | +2.7055 | +0.8575 | -0.4459 | -0.0490 |

## Framework training record

| Run | Training samples | Supervision | Per-GPU batch | Accumulation | Global batch | Epochs | Updates | Initialization |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| L20 engineering baseline | 103,288 NAVSIM | trajectory only | 1 | 4 | 32 | 1 | 3,228 | Qwen2.5-VL-3B-Instruct |
| H20 no-CoT SFT | 103,288 NAVSIM | trajectory only | 6 | 4 | 192 | 5 | 2,690 | Qwen2.5-VL-3B-Instruct |
| H20 mixed-CoT SFT | 103,288 NAVSIM + 12,286 nuScenes | trajectory + reasoning | 6 | 4 | 192 | 5 | 3,010 | completed H20 no-CoT checkpoint, model weights only |

The L20 one-epoch run is retained as an engineering baseline because it proves
the earlier end-to-end training and full-split evaluation path. It is not a
complete SFT reproduction.

The mixed-CoT run contains 103,288 teacher-generated NAVSIM reasoning records
and 1,859 DriveLM-derived nuScenes reasoning records. Approximately 90.98% of
its 115,574 training samples therefore have reasoning supervision. The NAVSIM
reasoning was generated independently with a pinned Qwen2.5-VL-72B-Instruct-AWQ
teacher and is not the authors' unreleased reasoning annotation set.

The paper SFT recipe uses eight L40S GPUs, per-GPU batch 1, accumulation 4,
global batch 32, five epochs, and learning rate `1e-5`. It reports approximately
185k mixed nuPlan and nuScenes samples. The H20 framework runs use fewer samples,
global batch 192, and learning rate `2e-5`, so equal epoch counts do not make
the recipes equivalent.

## RFT status

A formal 6,000-update RFT run was active on eight H20 GPUs at the last check.
It starts from the completed mixed-CoT SFT checkpoint and uses LoRA with
`r=8`, `alpha=8`, `dropout=0.1`, learning rate `3e-5`, and KL weight `0.04`.
It has no accepted final checkpoint or NAVSIM PDMS yet and is therefore not
included as a result in the tables above. Training reward and short-run gates
must not be reported as final evaluation metrics.

## Released-checkpoint parity boundary

The released `AutoVLA_PDMS_89.ckpt` has also passed a fixed 100-sample
framework/upstream comparison. Correcting the NAVSIM side-camera selection from
CAM_L0/R0 to the upstream CAM_L1/R1 contract made all 100 inputs agree. The
fixed framework run scored 89.5866 PDMS; two upstream runner executions scored
88.6150 and 88.5935 on the same subset.

The same framework predictions produce identical aggregate metrics through the
CWMDriveVLA scorer and the upstream NAVSIM `pdm_score` implementation. Remaining
prediction variation is consistent with upstream `do_sample=True` generation
without a fixed sampling seed. The 100-sample numbers are parity evidence and
must not be compared directly with full-split or paper results.

## Paper-only results on other benchmarks

The values in this section are paper references. They have not been rerun by
CWMDriveVLA in the accepted AutoVLA result set.

### nuScenes planning

| Paper setting | ST-P3 L2 1/2/3 s, avg (m) &darr; | ST-P3 collision 1/2/3 s, avg (%) &darr; | UniAD L2 1/2/3 s, avg (m) &darr; | UniAD collision 1/2/3 s, avg (%) &darr; |
| --- | --- | --- | --- | --- |
| Action only | 0.22 / 0.39 / 0.61, 0.41 | 0.10 / 0.17 / 0.28, 0.18 | 0.29 / 0.67 / 1.17, 0.71 | 0.15 / 0.34 / 0.56, 0.35 |
| With CoT | **0.21 / 0.38 / 0.60, 0.40** | 0.13 / 0.18 / 0.28, 0.20 | **0.28 / 0.66 / 1.16, 0.70** | **0.14 / 0.25 / 0.53, 0.31** |

### Waymo E2E

| RFS overall &uarr; | ADE at 5 s &darr; | ADE at 3 s &darr; | RFS spotlight &uarr; |
| ---: | ---: | ---: | ---: |
| **7.5566** | **2.9580 m** | **1.3507 m** | **6.9436** |

The paper's preceding multi-camera, nuX-pretrained, CoT-enhanced SFT ablation
reports RFS 7.447 and ADE at 5 s of 3.115 m; its Post-RFT row reports RFS 7.557
and ADE at 5 s of 2.958 m.

### Bench2Drive closed loop

| Driving Score &uarr; | Success Rate &uarr; | Efficiency &uarr; | Comfortness &uarr; |
| ---: | ---: | ---: | ---: |
| **78.84** | **57.73%** | **146.93** | **39.33** |

### Paper runtime

The paper reports average generation times of 1.072 s for Fast Thinking and
10.518 s for Slow Thinking. On 500 NAVSIM scenarios, it reports that RFT raises
PDMS by 10.6% and reduces average runtime by 66.8%.

## Interpretation boundary

These results establish that CWMDriveVLA can train AutoVLA with trajectory-only
and mixed reasoning supervision, evaluate both framework-trained and released
weights on the complete NAVSIM split, and reproduce the released checkpoint at
the paper-reported metric level. They do not yet establish an exact paper
training reproduction because:

1. the authors' nuPlan reasoning annotations have not been released;
2. the framework training data size, batch size, and learning rate differ from
   the paper recipe;
3. the formal framework RFT run has not completed or produced an accepted PDMS;
4. stochastic decoding prevents a bitwise comparison with unseeded upstream
   runs;
5. Best-of-N uses oracle selection and is not directly comparable to a
   single-trajectory framework row.

## Public sources

- [AutoVLA paper, arXiv v3](https://arxiv.org/html/2506.13757v3)
- [Official AutoVLA repository](https://github.com/ucla-mobility/AutoVLA)
- [Framework/upstream 100-sample parity record](../experiments/AUTOVLA_NAVSIM_100_PARITY_20260829.md)

Raw datasets, generated reasoning records, checkpoints, caches, machine
addresses, and private filesystem paths are intentionally excluded from this
public record.

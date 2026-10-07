# 用户确认结果原表（2026-10-06）

来源等级U：用户确认，非本次重新跑分。以下保留原值、行名及原说明，
不同版本不与[当前结果总览](RESEARCH_RESULTS_SUMMARY.md)中的G/S级记录合并。
未报告的分母、随机种子与配置仍为未知；含“论文”或“Leaderboard”的行是用户提供的对照值，
不是本次从原论文重新核实的引文。差值行也按原值保留，不据此补造统计显著性。

原始字节SHA256见[来源清单](evidence/research_20261007/source_manifest.json)，
结构化副本见[证据JSON](evidence/research_20261007/user_confirmed_tables.json)。

---

# 用户提供的补充实验数据（用户确认）
2026-10-06；仅去除剪贴板HTML元信息和空白行。用户已确认这些数据真实并明确无需核查；所有数字按提供值保留，来源类型为用户确认。
nuScenes表头按连续四列一组暂排；原最后一组标题为“UniAD style-L2-collision（%）”，按提供的四组顺序排版，不再追查来源，不自行调整列或数值。

## nuScenes

| 记录 | ST-P3 L2 1s | ST-P3 L2 2s | ST-P3 L2 3s | ST-P3 L2 avg | UniAD L2 1s | UniAD L2 2s | UniAD L2 3s | UniAD L2 avg | ST-P3 collision 1s | ST-P3 collision 2s | ST-P3 collision 3s | ST-P3 collision avg | UniAD collision 1s | UniAD collision 2s | UniAD collision 3s | UniAD collision avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AutoVLA论文表格 | 0.28 | 0.66 | 1.16 | 0.7 | 0.21 | 0.38 | 0.6 | 0.4 | 0.13 | 0.18 | 0.28 | 0.18 | 0.15 | 1.34 | 0.56 | 0.35 |
| AutoVLA论文ckpt | 0.3 | 0.62 | 1.06 | 0.66 | 0.42 | 1.15 | 2.23 | 1.27 | 0.07 | 0.29 | 0.76 | 0.38 | 0.11 | 0.61 | 2.01 | 0.91 |
| OpenDriveVLA论文表格 | 0.15 | 0.31 | 0.55 | 0.33 | 0.2 | 0.58 | 1.21 | 0.66 | 0.01 | 0.08 | 0.21 | 0.1 | 0 | 0.22 | 0.55 | 0.25 |
| OpenDriveVLA论文ckpt | 0.15 | 0.32 | 0.57 | 0.35 | 0.21 | 0.61 | 1.23 | 0.68 | 0.01 | 0.06 | 0.21 | 0.09 | 0 | 0.13 | 0.61 | 0.25 |

## AutoVLA NAVSIM

| 记录 | PDMS | Collision | Area | Direction | Progress | TTC | Comfort |
|---|---|---|---|---|---|---|---|
| AutoVLA论文表格 | 89.11 | 99.14 | 95.64 | 95.4 | 81.87 | 98.04 | 99.94 |
| AutoVLA论文ckpt | 89.46 | 99.41 | 95.87 | 98.13 | 82.67 | 97.52 | 99.87 |

## Waymo E2E

| 记录 | ADE 3s | ADE 5s | RFS score |
|---|---|---|---|
| AutoVLA论文ckpt（navsim ckpt，仅参考） | 2.99 | 5.37 | 6.11 |
| AutoVLA Waymo Leaderboard | 1.35 | 2.95 | 7.56 |

## DriveMoE B2D

| 记录 | Driving Score | Success Rate | Merging | Overtaking | Emergency Brake | Give Way | Traffic Sign | Ability Mean | Comfort | Efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| DriveMoE论文 | 74.22 | 48.64 | 34.67 | 40 | 65.45 | 40 | 59.44 | 47.91 | 15.31 | 175.96 |
| DriveMoE ckpt GWM推理 | 72.44 | 45 | 35 | 35.56 | 61.67 | 40 | 59.47 | 46.34 | 18.75 | 181.66 |
| DriveMoE GWM训练+GWM推理 | 73.84 | 49.09 | 42.5 | 44.44 | 60 | 50 | 58.42 | 51.07 | 14.72 | 180.57 |

## ReCogDrive NAVSIM 发布权重

| 记录 | PDMS | Collisions | Area | TTC | Progress | Comfort | Directions |
|---|---|---|---|---|---|---|---|
| ReCogDrive-2B论文 | 90.8 | 97.9 | 97.3 | 94.9 | 87.3 | 100 | 未报告 |
| ReCogDrive-2B ckpt GWM推理 | 90.77 | 98.16 | 97.81 | 95.45 | 86.04 | 100 | 96.8 |
| 差值（复现-论文） | -0.03 | 0.26 | 0.51 | 0.55 | -1.26 | 0 | — |

## MindDrive B2D

| 记录 | Driving Score | Success Rate | Merging | Overtaking | Emergency Brake | Give Way | Traffic Sign | Ability Mean |
|---|---|---|---|---|---|---|---|---|
| MindDrive 0.5B论文 | 78.04 | 55.09 | 32.89 | 75.56 | 68.33 | 50 | 57.89 | 56.94 |
| MindDrive 0.5B ckpt GWM推理 | 74.97 | 49.55 | 32.5 | 60 | 66.67 | 30 | 66.84 | 51.2 |
| 差值（复现-论文） | -3.07 | -5.54 | -0.39 | -15.56 | -1.66 | -20 | 8.95 | -5.74 |

## ReCogDrive NAVSIM GWM训练

| 记录 | PDMS | Collisions | Area | TTC | Progress | Comfort |
|---|---|---|---|---|---|---|
| ReCogDrive-2B论文 | 90.8 | 97.9 | 97.3 | 94.9 | 87.3 | 100 |
| ReCogDrive-2B ckpt GWM训练+GWM推理 | 91.03 | 98.2 | 98.16 | 95.17 | 86.47 | 100 |
| 差值（复现-论文） | 0.23 | 0.3 | 0.86 | 0.27 | -0.83 | 0 |

## UniDriveVLA B2D

| 记录 | Driving Score | Success Rate | Merging | Overtaking | Emergency Brake | Give Way | Comfort | Efficiency |
|---|---|---|---|---|---|---|---|---|
| UniDriveVLA论文 | 78.37 | 51.82 | 38.75 | 80 | 50 | 30 | 11.78 | 198.86 |
| UniDriveVLA ckpt+GWM推理 | 76.99 | 49.55 | 31.25 | 84.44 | 48.33 | 50 | 12.63 | 195.92 |

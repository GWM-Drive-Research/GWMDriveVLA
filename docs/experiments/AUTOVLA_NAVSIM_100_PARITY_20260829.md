# AutoVLA + NAVSIM 100 样本多卡一致性实验

实验日期：2026-08-29（Asia/Shanghai）

## 1. 结论

本次盘点后，四模型中目前唯一同时满足“官方论文/代码支持、官方权重可用、数据与官方评分资产齐全”的组合是 **AutoVLA + NAVSIM navtest / PDMS**。因此只对这一组合进行了有效的框架—官方对照；没有把工程上可拼接但官方未支持的组合计入“可运行”。

新框架的两卡链路可以正常完成：100/100 个样本均推理成功，`world_size=2`，预测文件和运行清单完整，统一评测也完成 100/100 个样本。

原始新框架得到 PDMS `0.9088441412`，官方 `third_party/AutoVLA` 得到 `0.8861497221`，差值为 `+0.0226944192`。根因检查发现：

1. 官方 AutoVLA 在 nuPlan/NAVSIM 中明确使用 `left_camera_paths` / `right_camera_paths`，即 `CAM_L1` / `CAM_R1`。
2. 当前新框架通过通用别名优先选择了 `front_left_camera_paths` / `front_right_camera_paths`，即 `CAM_L0` / `CAM_R0`。
3. 100/100 个样本都存在这两路相机输入差异；前视、速度、加速度和指令一致。

未修改生产代码的 throwaway 输入探针把新框架输入临时改成官方视角后：

- 输入契约由 100/100 不一致变为 100/100 一致；
- 与官方逐样本 PDMS 完全一致率由 80/100 提升到 94/100（对官方第一次运行）或 95/100（对官方第二次运行）；
- PDMS 变为 `0.8958658796`，与官方第一次运行差 `+0.0097161575`；该均值差几乎完全由单个样本 `01b9125ad835592f` 的 `1.0` 对 `0.0` 主导。

生产修复已于提交 `b7a6f939431dd6a8d2c78558c2d4885f8e477b7c` 落地。修复后用原始 100 条 JSON 再次进行两卡推理，得到的 `predictions.jsonl` 与上述官方相机探针逐字节相同，SHA-256 均为 `61943aca7a2006216859df79c2f6deea82e6009695933f615bc9105937fc4a14`；统一评分仍为 PDMS `0.8958658796`。静态输入检查为 100/100 与官方相机选择一致。

剩余少量差异符合官方随机生成行为：`AutoVLA.predict()` 使用 `do_sample=True`，但没有固定随机种子。官方代码自身复跑时 99/100 个样本相同、1 个样本不同，PDMS 从 `0.8861497221` 变为 `0.8859349633`。因此：

- **评分一致性：可以确认。** 同一份新框架轨迹经统一评测和官方 NAVSIM `pdm_score` 逐样本复评分，所有汇总指标完全相同。
- **相机输入一致性：已经修复并确认。** nuPlan/NAVSIM 现在使用官方的 `CAM_L1` / `CAM_R1`，非 nuPlan 数据保持原映射。
- **端到端复现边界：默认随机采样仍不保证逐位相同。** 应以固定种子的补充对照或全量指标的统计容差判断复现，不应要求默认官方脚本每次逐样本 bitwise 相等。

## 2. 测试范围与未运行组合

| 模型 | 官方支持组合 | 本次状态 | 原因 |
|---|---|---|---|
| AutoVLA | NAVSIM navtest / PDMS | 已完成两卡 100 样本框架—官方对照 | 权重、JSON、传感器数据、metric cache 和环境齐全 |
| OpenDriveVLA | nuScenes val / open-loop | 未运行 | 缺官方要求的 `uniad_results_for_vlm/val/{sample_id}.pth` |
| UniDriveVLA 2B | nuScenes val / planning + perception | 未运行 | 缺官方 info、VAD temporal info、K-means anchors 和评测 GT 配置 |
| DriveMoE | Bench2Drive / open-loop | 未运行 | 原始包未解压，缺 camera/scenario labels 和官方预处理结果 |

OpenDriveVLA + NAVSIM 虽有旧 UniAD cache，但它是工程适配，不是 OpenDriveVLA 论文/官方仓库给出的 NAVSIM 官方指标组合，因此按本次约束排除。

## 3. 代码、环境与权重

### 3.1 代码版本

- 新框架：`/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA`
- 分支：`codex/fix-release-readiness`
- 初始实验提交：`2edc8d0708b252419b0716e07246c46525f47072`
- 映射修复提交：`b7a6f939431dd6a8d2c78558c2d4885f8e477b7c`
- AutoVLA 官方代码：`third_party/AutoVLA`
- AutoVLA 官方提交：`ba34eed74ce6729e7986592d0e66cbaca397b4fa`

新框架工作区在初始实验时不是 clean 状态；当时已有但未提交的分布式初始化、NAVSIM cache 兼容修正也被纳入了实际测试。这些修改随后与相机映射修复一起同步到目标分支。最终框架测试结果为：`13 passed, 1 warning in 4.15s`。

### 3.2 运行环境

- Conda 环境：`/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-autovla`
- Python：3.10.19
- PyTorch：2.6.0+cu124
- CUDA runtime：12.4
- Transformers：4.51.3
- NumPy：1.26.4
- Pandas：2.3.3
- Hydra：1.3.3
- GPU：NVIDIA H20，GPU 6、7，各 97,871 MiB
- Driver：570.158.01
- 精度：框架配置为 bfloat16；官方模型构造同样加载 bfloat16 Qwen2.5-VL

### 3.3 官方权重

```text
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/AutoVLA/AutoVLA_PDMS_89.ckpt
```

- 大小：16,292,664,780 bytes
- SHA-256：`58246773393da45678a3f35d354fd969eed6833ecc8ee596edc5e283d1a87473`

Qwen 与 codebook：

```text
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/AutoVLA/Qwen2.5-VL-3B-Instruct
/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/AutoVLA/codebook_cache/agent_vocab.pkl
```

## 4. 数据与固定样本

实验根目录：

```text
/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/output/official_parity/autovla_navsim_100_20260829_011958
```

资产：

```text
官方 JSON:
/file_system/goosefsx/whu/users/ruijie.luo/code/CWMDriveVLA/CWMDriveVLA-feat-autovla/third_party/AutoVLA/dataset/nuplan/navtest_nocot

NAVSIM metric cache:
/file_system/goosefsx/whu/users/ruijie.luo/code/CWMDriveVLA/navsim_autovla_official_cot_eval/full_sharded_metric_cache_v2

navtest logs:
/file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_navsim_logs/test

navtest sensor blobs:
/file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_sensor_blobs/test

nuPlan maps:
/file_system/goosefsx/public_data/dataset/nuplan/dataset/maps
```

`sample_manifest.tsv` 是 JSON 与 metric cache 的 token 交集排序后前 100 个 token；100 个 JSON 均成功解析，token 唯一且两边集合完全相同。

- manifest SHA-256：`36b3ae1c6fb328eed71e4c8ea6d4e8d9522e3d3fc265431f0e0545c14d122320`
- 框架 overlay SHA-256：`6380f1f0c8ad2eb12988457eb61c698d05e6020fd860bb2778496161cf777481`
- 官方 config SHA-256：`db8b5ac688aeb8aa138db177aebb96e66a61121bdc8b14ad6c6ab6fc6c8e4fb3`

## 5. 多卡方法

### 5.1 新框架

使用一个真正的 `torchrun` 进程组，两张卡共同分片 100 个样本：

```bash
CUDA_VISIBLE_DEVICES=6,7 \
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-autovla/bin/torchrun \
  --standalone --nproc_per_node=2 \
  tools/inference.py \
  --config cfgs/autovla/navsim_sft_train.yaml \
  --config output/autovla_navsim_framework_server.yaml \
  --config "$PARITY_ROOT/framework_100.yaml" \
  --output-dir "$PARITY_ROOT/framework"
```

运行清单确认：`distributed.enabled=true`、`backend=nccl`、`world_size=2`、`sample_count=100`。原始框架推理耗时约 301 秒。

评分命令：

```bash
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-autovla/bin/python \
  tools/eval.py \
  --config output/navsim_planning_pdms_v1_server.yaml \
  --predictions "$PARITY_ROOT/framework/predictions.jsonl" \
  --output "$PARITY_ROOT/framework_eval/metrics.json"
```

100 个样本评分约 15 秒。

### 5.2 `third_party` 官方代码

官方 `run_pdm_score_cot.py` 本身是单 GPU 顺序执行。为满足两卡同时评测且不修改官方代码，把固定 100-token metric metadata 拆成两个 50-token shard，同时启动两个官方进程：

```bash
PYTHONPATH="$AUTOVLA_ROOT:$AUTOVLA_ROOT/navsim" \
NUPLAN_MAPS_ROOT="$MAP_ROOT" \
OPENSCENE_DATA_ROOT=/file_system/goosefsx/public_data/navsim_test/navsim-main/download \
NAVSIM_EXP_ROOT="$PARITY_ROOT/official" \
CUDA_VISIBLE_DEVICES=6 \
python "$AUTOVLA_ROOT/navsim/navsim/planning/script/run_pdm_score_cot.py" \
  train_test_split=navtest \
  agent=autovla_agent \
  agent.config_path="$PARITY_ROOT/official_config.yaml" \
  agent.checkpoint_path="$OFFICIAL_CKPT" \
  agent.sensor_data_path="$SENSOR_ROOT" \
  agent.lora_conf.use_lora=false \
  metric_cache_path="$PARITY_ROOT/official/cache_shard_0" \
  navsim_log_path="$LOG_ROOT" \
  sensor_blobs_path="$SENSOR_ROOT" \
  json_data_path="$PARITY_ROOT/source_100" \
  output_dir="$PARITY_ROOT/official/shard_0"
```

GPU 7 使用完全相同命令，仅把 `cache_shard_0` / `shard_0` 改为 `cache_shard_1` / `shard_1`。两个分片均为 50 成功、0 失败。第一次官方运行约 175 秒。

## 6. 结果

### 6.1 原始新框架与官方第一次运行

| 指标 | 新框架 | 官方 | 框架 - 官方 |
|---|---:|---:|---:|
| PDMS | 0.9088441412 | 0.8861497221 | +0.0226944192 |
| No at-fault collisions | 1.0000000000 | 1.0000000000 | 0 |
| Drivable area compliance | 0.9700000000 | 0.9500000000 | +0.0200000000 |
| Ego progress | 0.8332259390 | 0.8067593330 | +0.0264666060 |
| TTC within bound | 0.9900000000 | 0.9900000000 | 0 |
| Comfort | 1.0000000000 | 1.0000000000 | 0 |
| Driving direction compliance | 1.0000000000 | 1.0000000000 | 0 |

逐样本：

- 80/100 个 PDMS 完全相同；
- 20/100 个存在非零差异；
- 18/100 个绝对差值大于 `1e-3`；
- 最大绝对差值为 `1.0`。

### 6.2 官方代码自复跑

| 项目 | 官方运行 1 | 官方运行 2 | 运行 2 - 运行 1 |
|---|---:|---:|---:|
| PDMS | 0.8861497221 | 0.8859349633 | -0.0002147588 |
| Ego progress | 0.8067593330 | 0.8062439120 | -0.0005154210 |

- 99/100 个样本 PDMS 完全相同；
- 1/100 个样本不同；
- 最大绝对差值 `0.0214758767`。

这验证了官方默认 `do_sample=True` 的确会产生小规模非确定性，但其波动远小于原始框架—官方差距，不能用随机性解释原始差距。

### 6.3 官方相机输入 throwaway 探针

该探针只复制实验 JSON，不修改新框架或官方源代码：对 `dataset_name=nuplan` 的样本，把 `front_left_camera_paths` 指向 `left_camera_paths`，把 `front_right_camera_paths` 指向 `right_camera_paths`。

| 指标 | 相机探针 | 官方运行 1 | 探针 - 官方 |
|---|---:|---:|---:|
| PDMS | 0.8958658796 | 0.8861497221 | +0.0097161575 |
| Drivable area compliance | 0.9600000000 | 0.9500000000 | +0.0100000000 |
| Ego progress | 0.8160781111 | 0.8067593330 | +0.0093187781 |

- 对官方运行 1：94/100 完全相同，6 个非零差异；
- 对官方运行 2：95/100 完全相同，5 个非零差异；
- 对官方运行 1 的 6 个差异中，一个样本贡献 `+1.0`，其余最大为约 `0.0215`；
- 静态模型输入契约检查为 100/100 一致。

这足以确认相机映射是主要集成错误。由于默认采样没有按 token 固定随机数，100 样本平均值仍会被单个离散失效样本明显放大。

### 6.4 评分边界

对新框架原始 100 条预测：

- 统一 `tools/eval.py` 的 PDMS：`0.9088441412396445`；
- 逐样本直接调用官方 NAVSIM `pdm_score` 后的 PDMS：`0.9088441412396445`；
- 所有组件均完全一致。

对相机探针 100 条预测也得到完全相同的两种汇总：`0.8958658796106778`。

因此 `eval` 不是差异来源；差异发生在推理输入/随机生成阶段。

## 7. 根因证据

1. `third_party/AutoVLA/navsim/navsim/agents/autovla_agent.py` 在 `dataset_name == 'nuplan'` 时选择 `left_camera_paths` 和 `right_camera_paths`。
2. 新框架 `cwmdrivevla/datasets/navsim/readers/_shared.py` 同时把 `front_left_camera_paths` 保存为 `cam_l0`、把 `left_camera_paths` 保存为 `cam_l1`；右侧同理。
3. 新框架 `cwmdrivevla/models/autovla/processor.py` 的 AutoVLA 相机别名优先取 `cam_l0` / `cam_r0`，没有执行官方的 nuPlan 特例。
4. 示例 token `0000548db87959c2` 中，当前框架选的是 `CAM_L0` / `CAM_R0`，官方选的是 `CAM_L1` / `CAM_R1`。
5. 对官方与框架 `AutoVLA` 类做 AST 比较，`__init__`、`predict`、`get_prompt` 三个方法完全一致，说明模型函数复制本身不是本次差异源。

## 8. 已实施的生产修复

这是一个有界修复：

1. 只在 `NAVSIMAutoVLAJsonReader` 中按原始 `dataset_name` 暴露官方模型所需的相机视角。
2. nuPlan/NAVSIM 使用 `left_camera_paths` / `right_camera_paths`；其他数据集继续使用 `front_left_camera_paths` / `front_right_camera_paths`。
3. `AutoVLAProcessor` 继续优先读取明确的官方相机名，不全局改变 `cam_l0/cam_l1` 语义。
4. 增加两条回归测试：nuPlan 同时含两组相机时必须选侧向相机；非 nuPlan 必须保留前斜相机。
5. 修复后重跑本文件中的同一 100-token 两卡对照。

上述五项均已完成。回归测试先在旧实现上得到 `1 failed, 1 passed`，确认能捕获 nuPlan 错误映射；实施后得到 `2 passed`，框架 `tests/` 总计 `13 passed`。修复后的 100 条两卡输出与一次性输入探针完全一致，证明生产实现准确复现了探针验证过的映射。

## 9. 产物索引

```text
$PARITY_ROOT/sample_manifest.tsv
$PARITY_ROOT/provenance.txt
$PARITY_ROOT/checkpoint.sha256
$PARITY_ROOT/model_ast_comparison.json
$PARITY_ROOT/input_contract_comparison.json
$PARITY_ROOT/input_contract_probe_comparison.json

$PARITY_ROOT/framework/predictions.jsonl
$PARITY_ROOT/framework/run_manifest.json
$PARITY_ROOT/framework_eval/metrics.json
$PARITY_ROOT/framework_eval/per_sample_official_rescore.csv

$PARITY_ROOT/official/combined_100.csv
$PARITY_ROOT/official_repeat/combined_100.csv
$PARITY_ROOT/comparison.json
$PARITY_ROOT/official_self_repeat_comparison.json

$PARITY_ROOT/framework_camera_probe/predictions.jsonl
$PARITY_ROOT/framework_camera_probe/run_manifest.json
$PARITY_ROOT/framework_camera_probe_eval/metrics.json
$PARITY_ROOT/framework_camera_probe_eval/per_sample_official_rescore.csv
$PARITY_ROOT/camera_probe_comparison.json

$PARITY_ROOT/input_contract_after_fix.json
$PARITY_ROOT/framework_after_fix/predictions.jsonl
$PARITY_ROOT/framework_after_fix/run_manifest.json
$PARITY_ROOT/framework_after_fix_eval/metrics.json
$PARITY_ROOT/framework_after_fix_eval/per_sample_official_rescore.csv

$PARITY_ROOT/logs/
```

所有认证信息均未写入实验记录或产物。

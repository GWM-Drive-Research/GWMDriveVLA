# Pinhan 研究问题卡：区分视觉陈旧与联合上下文陈旧

日期：2026-09-14。状态：源码审查与诊断设计，不是方法或实验结果。
源码基准：`283a072`；本文未修改模型、共享数据集或训练逻辑。
上层安排见 [两周执行计划](../CVPR2027_EXECUTION_PLAN.md)。

## 一页结论

**候选问题：复用过去时刻的 VLM 表征时，规划变化有多少来自旧图像，
有多少来自表征内的旧历史轨迹和导航指令与当前数值状态不一致？**

ReCogDrive 的 `last_hidden_state` 不是纯图像特征。当前代码把前视图像与
包含历史轨迹、导航指令的文本一起编码，规划器还独立接收当前历史轨迹和状态。
所以直接替换成过去的 hidden state 不能称作“只施加视觉延迟”。

这是输入依赖关系所揭示的潜在实验混杂，不是已观测的性能退化、物理因果结论，
也不证明现有平台有缓存错误。当前离线缓存模式不等于跨时刻复用策略。

可证伪假设：固定当前数值条件、目标和扩散随机数后，旧图像搭配旧 prompt
与旧图像搭配当前 prompt 的成对规划误差存在稳定差异。
若差异不超过重复运行噪声，或由 token 长度/坐标/实现偏差解释，则不推进该假设。
即使差异存在，也必须先判断是否已被最近工作覆盖，不能直接命名一个新模块。

## 源码依据

以下行号对应 `283a072`，链接指向仓库文件，后续版本需重新核对。

| 位置 | 关键事实 | 对实验的约束 |
|---|---|---|
| [processor.py](../../cwmdrivevla/models/recogdrive/processor.py)，27–45、139–148 行 | `build_question(history, command)`；最新 `cam_f0` | 文本含四个历史位姿和导航指令，不是固定模板常量 |
| 同文件，93–124 行 | 历史为当前自车坐标；`status_feature` 拼接 command、velocity、acceleration | 在 canonical sample 中改 command 会同时改变文本和数值条件，不能叫语言单变量消融 |
| 同文件，126–137 行 | 缓存检查 `[tokens,1536]` 与有限值 | 张量形状正确不代表 token、时间、prompt 或权重来源匹配，实验需另附来源清单 |
| [recogdrive_backbone.py](../../cwmdrivevla/models/recogdrive/native/recogdrive_backbone.py)，95–137 行 | 图像 token 与 question 一起送入模型，`output_hidden_states=True` | 联合上下文最终隐状态，不是逐层 KV cache；当前推理路径不生成 CoT 文本 |
| [recogdrive.py](../../cwmdrivevla/models/recogdrive/recogdrive.py)，131–155 行 | 在线取 `hidden_states[-1]`，或读取缓存；另传当前 history/status | 隐状态干预与数值条件干预必须分离 |
| [recogdrive_diffusion_planner.py](../../cwmdrivevla/models/recogdrive/native/recogdrive_diffusion_planner.py)，369–392、532–537 行 | 融合 history、VLM 和 action；状态参与条件化 | 不可把全部轨迹变化归因于视觉分支 |

新增 `test_online_processor_conditioning_dependencies` 的三个 CPU 用例检查：
图像修改不改变 prompt/数值条件；历史修改同时影响 prompt 与数值历史；
指令修改同时影响 prompt 与数值状态。测试使用图像变换替身，**不验证真实 VLM 表征或规划质量**。

本轮本地验证：`tests/test_recogdrive_integration.py` 与
`tests/test_public_documentation_contract.py` 共 25 passed、2 skipped；两项跳过为
缺少可选原生依赖的独立进程测试。新增三个输入依赖用例均通过，修改的测试文件通过
Ruff 与 Black 检查。这不是全仓库或真实 GPU 算法验证。

## 最近工作与重叠

阅读记录是指定章节的定向核对，不代表完整读完全部论文或穷尽相关工作。

| 工作 / 已核对范围 | 已覆盖内容 | 我们需要避免的重复与下一步 |
|---|---|---|
| [ReCogDrive v2](https://arxiv.org/html/2506.08052v2)，§4.2、附录 C 的 guidance modes | VLM 隐状态条件化扩散规划，已有不同指导形式的消融 | 不能把“隐状态指导规划”或“加入 CoT”当新贡献；我们的 2B IL 权重不能冒充论文最佳 RL 配方 |
| [Think at 5 Hz, Act at 20 Hz](https://arxiv.org/html/2607.15621v1)，§3.1–3.3 | 异步快慢系统、缓存 KV、当前视觉与状态、陈旧条件训练及指令变化时缓存失效 | “异步缓存 + 陈旧训练/指令刷新”已高度重叠；若进入方法阶段须比较适用的简单刷新与陈旧训练对照 |
| [Lost in Fog](https://arxiv.org/html/2605.21446v2)，§3、§4.3、§5 | 视觉退化下推理与规划的稳定性研究，并限制因果解释 | 不能仅用退化曲线声称新颖；我们的包装器无 CoT 输出，不直接套其文本指标 |
| [FlashDrive](https://arxiv.org/html/2608.12932v1)，引言及方法概述 | 流式视觉/KV 复用、适应分布变化的微调及多阶段推理加速 | 通用缓存加速不是空白；KV 复用与我们的最终 hidden-state 缓存要分清，继续核对完整方法和代码 |

**当前差异只是待验证的诊断对象，不是创新性结论。** 上述工作使用的底座、数据和
模拟环境不同，不能把论文分数与本平台 NAVSIM v1 数字放在同一排名表中。

## 最小诊断矩阵（待实现、待运行）

固定锚点 t。I 为前视图像，P 为由历史轨迹与导航构造的 prompt，
E_t 为当前数值历史和状态，z 为匹配的扩散随机数，F 为冻结 VLM。
四种条件均调用同一规划器 `D(F(I, P), E_t, z)`，不改变当前目标轨迹。

| 条件 | 图像 | prompt | 含义 |
|---|---|---|---|
| C00 | I_t | P_t | 当前输入参考 |
| C10 | I_(t-d) | P_t | 仅图像陈旧 |
| C01 | I_t | P_(t-d) | 仅文本上下文陈旧的机制诊断 |
| C11 | I_(t-d) | P_(t-d) | 过去完整联合上下文 |

- d 先取 0.5 秒、1 秒，按真实时间戳选同 log 的过去帧，不能跨场景或取未来。
- 主分析限制导航指令未变化的样本；指令变化单独分桶，保留数量，不能混入后归因于图像。
- 过去 prompt 的历史位姿保留其原锚点语义；重新对齐坐标是另一个条件，不能暗中执行。
- C01/C11 是人为控制输入，不是合法的新导航标签或可直接部署的策略。不要通过修改
  canonical history/command 构造“文本单变量”；干预位置应在 processor 输出之后，独立替换 question。
- 首先使用 batch size 1，记录实际 prompt、token 长度和 patch 数；不以伪 padding 掩盖差异。
- 在规划器入口捕获/恢复 Torch CPU/CUDA RNG，确保各条件采样噪声相同，且保留官方采样器。
  当前 `RUN.SEED` 只保证已声明的运行级策略，不自动保证跨条件、跨样本的噪声匹配。
- 增加 C00 重复运行、相同 token 在线/离线 hidden-state 等价检查；核对序列长度、精度和来源。
  旧 hidden state 必须由对应过去图像和 prompt 产生，不能用零张量或任意缓存替代。

## 数据、指标与退出条件

1. 前置门槛：先完成官方/平台 100-token 推理对齐；目前只有两个测试样本的真实推理
   与重复运行证据，见 [验证记录](../experiments/2026-09-14-research-readiness.md)。
2. 诊断从官方 navtrain 的[按原始录制隔离的候选开发子集](../experiments/2026-09-14-navsim-research-split.md)中选取，复核划分后冻结不超过 100 个锚点及顺序。该子集不能视为已发布 checkpoint 从未见过的数据。
   两个延迟条件取共同有效集合，写明排除原因。不能用 navtest 调参或按模型误差挑样本。
3. 记录逐 token 轨迹偏移及相对当前 GT 的 ADE/FDE；有完整评分资产才计算 NAVSIM v1 PDMS
   及其分项。轨迹发生变化本身既不代表质量下降，也不代表闭环安全性变化。
4. 主要对比 C11–C10，辅助报告 C01–C00 及完整矩阵；先看重复运行噪声，再按 log 做成对
   bootstrap 区间。100 token 仅用于发现线索，独立 log 太少时不做总体显著性结论。
5. 数值阈值和最小有意义效应需在首次读取干预结果前登记；未登记则报告探索性分析。
   成功信号必须在新增 log 上复核，并对照简单按年龄刷新、指令刷新，而非只比原始模型。
6. 若仅导航变化桶有效、来源不匹配、或简单刷新已解决问题，先接受这个解释，停止叠加复杂模块。
   若视觉与文本影响可稳定区分，再讨论条件一致性检查/更新策略，并单独评估额外计算成本。

## 下一次实际交付

- 先交官方对齐用的 token/输入/权重清单及差异报告；与诊断开发集清单分开保存。
- 诊断产物至少包含 log、锚点及来源 token、真实时间戳、图像/prompt 哈希、权重/代码哈希、
  条件、随机种子及 RNG 对齐方式、预测、GT 指标、评分协议、失败原因、时延和 GPU 小时。
- 目前没有新增诊断运行器、真实四条件输出或新方法分数。本轮不启动 GPU 作业、不修改同事代码。

# 研究交接入口

文档快照：2026-10-07（北京时间）。本页是共享服务器接续说明的仓库版，
用于帮助协作者找到结果、理解实验边界并安全接续；不是自动刷新的运行看板，
也不是启动训练、升级代码或占用 GPU 的授权。

## 当前结果与论文入口

不连接服务器也可在本分支直接阅读：

- [结果与结论总览](../results/RESEARCH_RESULTS_SUMMARY.md)：七公开方法、RSVLA、AlpaSim，区分版本、协议、分母、负结果和未完成项。
- [完整因素消融附表](../results/FACTOR_ABLATION_20261007.md)：选择集区间、全部navtest水平和三条件结果。
- [用户确认的8张结果表](../results/USER_CONFIRMED_RESULTS_20261006.md)：保留提供值，不覆盖已有版本。
- [论文框架与证据边界](../research/PAPER_FRAMEWORK.md)：motivation、架构、贡献、章节/表图、可否证问题及剩余验证。
- [数值证据与来源说明](../results/evidence/research_20261007/README.md)：完整分项、seed、来源SHA256及脱敏范围。

这些是2026-10-07的文档快照。当前没有稳定超基线的新方法结论；结果总览中的GRPO进度也只是注明时间的共享文件状态。

共享科研根目录由项目负责人提供，记为 `$RESEARCH_ROOT`。不要将机器地址、
账号、凭据或个人绝对路径写入仓库。下文标注“仅服务器”的文件不随本页发布，
必须在已获授权的共享存储上读取；不需要复制权重、数据或训练缓存。

## 1. 接续时先读什么

以下路径均相对于 `$RESEARCH_ROOT`，**仅服务器可读**：

1. `docs/handoff/PROJECT_STATE.md`：项目状态摘要，先看更新时间。
2. `docs/handoff/DELIVERY_STANDARD.md`：交付格式，不改变实验设计或授权。
3. `docs/handoff/SYNC_STATUS.json`：带时间戳的核验快照，不是后台实时状态。
4. `docs/research/model-results-ledger.md`：各版本结果、分母与协议的对应关系。
5. `output/research/reproduction_ledger_checks_v1/user_tables_20261006/provided_tables.md`：
   用户确认的结果版本；与上游历史原件分别保留，不继承未知的分母或 seed。
6. `docs/research/2026-10-05-post-matrix-ruling.md`：裁定2及后续裁定3，
   接续当前实验前须读完整修订，不能仅凭旧任务摘要执行。

## 2. 仓库中的结果

本页对应的结果快照为 `results@b0edfa1a63cee68d3b667670a16cfd90f10a2dce`，
包含6份结果文档与4份证据 JSON。下列链接在本分支内可直接读取：

| 文档 | 记录范围及主要边界 |
|---|---|
| [AutoVLA](../results/autovla_results.md) | NAVSIM 发布权重评测与不同 SFT 配方；不等于完整 Post-RFT 训练复现 |
| [OpenDriveVLA](../results/opendrivevla_results.md) | nuScenes 评测及发布权重续训；不是完整论文多阶段训练 |
| [UniDriveVLA](../results/unidrivevla_results.md) | nuScenes 训测及另一个发布 checkpoint 的 AlpaSim 子集评测 |
| [DriveMoE](../results/drivemoe_results.md) | Bench2Drive 训测及 AlpaSim 子集；归一化 L1/MSE 不得标成物理 Avg L2 |
| [RSVLA](../results/rsvla_results.md) | 两个分别训练的最终 checkpoint：nuScenes 与 Bench2Drive；最终评测完成不等于驾驶质量通过 |
| [AlpaSim](../results/alpasim_results.md) | 修正 XYZ 适配后的100场景子集、参考模型及单独标注的旧适配器历史结果 |

证据 JSON：[OpenDriveVLA](../results/evidence/opendrivevla_results.json)、
[UniDriveVLA](../results/evidence/unidrivevla_results.json)、
[RSVLA](../results/evidence/rsvla_results.json)、
[AlpaSim](../results/evidence/alpasim_results.json)。副本校验和摘要内部重算不等于
重新训练、重新仿真或核验全部私有原始预测。

截至本快照，RSVLA 最终 Bench2Drive 闭环覆盖220条路线，DS为14.2404、
严格成功率为0%；应写“流程完成、驾驶质量不足”，不能写“达到论文性能”。
AlpaSim 已发布的修正 XYZ 结果只覆盖100/1,485场景（6.73%），全量尚未验收；
不同模型的输入和历史预热条件不同，不能据此构造严格的公平排行榜。
ReCogDrive、MindDrive、WAM-Flow 的共享结果与用户确认表现已补入上方总览及附表；
它们与这6份仓库原件采用不同证据来源，不合并成一份未经区分的排行榜。

服务器中的 `output/research/upstream_results_b0edfa1_originals/` 保存本快照原件、
`SHA256SUMS` 和导入收据；`upstream_results_ead40be_originals/` 保留旧版本。
两者都是仅服务器的历史资产，不应以新记录覆盖旧分母、checkpoint 或协议。

AlpaSim 集成代码已在
[`v2@f18c747`](https://github.com/GWM-Drive-Research/GWM-Drive-VLA/tree/f18c7470841441133b0db29220cfe02b877b1b7c/cwmdrivevla/simulation/alpasim)
中。本页和结果文档的同步**不代表该代码已部署到冻结科研目录**。

## 3. 如何确认实时进度

当前续行任务的服务器入口为：

```text
$RESEARCH_ROOT/output/research/post_matrix_continuation_v1/executor_state.json
$RESEARCH_ROOT/output/research/post_matrix_continuation_v1/runs/r0_grpo17/progress.json
$RESEARCH_ROOT/output/research/post_matrix_continuation_v1/runs/r0_grpo23/progress.json
```

交叉核对文件更新时间、执行器心跳、日志、checkpoint 提交标记，以及任务所在
主机的 PID、启动身份和 boot ID。仅有 PID、`running` 字段或一次 GPU 利用率
快照，不能证明训练完成或进程健康。若只具备共享存储访问权限，应明确注明
“文件进度已读取，任务主机进程未独立核验”，不要把旧机进程当作另一主机的进程。
历史失败 reason 也不能脱离当前任务状态和日志单独解释。

## 4. 当前实验边界（按2026-10-07裁定记录）

- 因素矩阵进入情形 B：未选出有效改进，不训练组合 Base，续行 R0 GRPO。
- 全部 GRPO 使用同步评分；异步路径因逐样本奖励不一致已弃用。
- 运行 manifest 中两组 GRPO 训练 seed 均为2027；17/23指不同 IL 起点。
  与裁定3文字存在差异，须报告，不能称为两个独立 GRPO 随机种子重复。
- 只评最终 checkpoint，评测 seed 为8101；起点17的最终 navtest clean
  PDMS 门槛为90.0。seed29已因预算预测跳过，不据本页自行恢复。
- GRPO及评测预算上限为600 GPU·小时，截止2026-10-20 23:59（北京时间）。
  具体停止和预算裁减规则以服务器上的完整裁定为准；本页不新增执行授权。

## 5. 接续与发布约束

先核查已有执行器、锁和进程，避免重复启动。不要覆盖冻结实验、恢复已关闭路线、
合并整个结果分支到运行目录，或修改他人代码与共享数据。任何新实验、代码部署、
大容量下载或 GPU 使用均须符合该任务已有授权；启动前核实资源占用和归属。

动态日志、进程身份、权重、数据、缓存及私有运行收据保留在服务器；仓库只发布
经过核验和脱敏的结果、证据摘要与接续说明。任务结论保留失败项、协议差异及
统计不确定性，不把开发集探索写成独立验证，不把特征损失下降写成驾驶改善。
未经另行授权，不提交/推送其他研究文件或向其他对话发送消息。

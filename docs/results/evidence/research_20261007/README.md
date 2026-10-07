# 2026-10-07研究数值证据包

[结果总览](../../RESEARCH_RESULTS_SUMMARY.md) · [消融附表](../../FACTOR_ABLATION_20261007.md) ·
[论文框架](../../../research/PAPER_FRAMEWORK.md)

## 文件

| 文件 | 保存内容 |
|---|---|
| [factor_matrix.json](factor_matrix.json) | 冻结summary：选择集/navtest全部对比、七分项、CI、选择规则、资源跳过、共同日程；另附294条每seed指标 |
| [robustness_front_camera.json](robustness_front_camera.json) | 四模型版本、八个扰动对比、匹配clean、分项CI与范围限制 |
| [robustness_all_camera.json](robustness_all_camera.json) | AutoVLA全12帧与前视1帧扰动配对比较 |
| [navsim_denominator_alignment.json](navsim_denominator_alignment.json) | 11929/12146两个分母的完整模型指标；217样本补齐状态 |
| [nuscenes_collision_alignment.json](nuscenes_collision_alignment.json) | 相同预测/GT/代码，两种占用类别、两协议重评分 |
| [user_confirmed_tables.json](user_confirmed_tables.json) | 用户确认8表22行原值、未知字段和原始列标题说明 |
| [source_manifest.json](source_manifest.json) | 33份源文件的相对路径、字节数、原始SHA256；Git版本及脏树说明 |

## 变换与可复核范围

原始来源通过已授权旧机读取，逐文件SHA256匹配后才生成本包。JSON经解析后保留数值，
私人绝对路径转为`$RESEARCH_ROOT`或`<server-path-redacted>`，主机地址脱敏。
脱敏JSON的字节哈希**不会等于原件哈希**；外层`source_sha256`指变换前的源文件。
factor_matrix另外合并结构化解析的seed_metrics.csv；该CSV也列在来源清单中。
用户提供的字符串数值保留为字符串，不擅自修正原表或推断单位。

原始文件路径仅作为服务器定位信息，不保证在Git仓库中存在。来源清单中包含未全文发布的历史报告；
负结果总表按这些报告归纳。数据、模型权重、逐token大文件、实际进程身份、凭据及运行锁没有上传。
本包证明副本来源和所引用摘要，不替代原始预测重评分、冻结代码审计、全过程恢复测试或新的独立实验。

## 解释约束

- 状态字段来自历史生成时点；不能用`completed`推断其他实验或今天的运行状态。
- 矩阵残余类别“无可分辨差异”包含小于实用阈值但区间不跨0的结果；不是通用显著性判断。
- F5资源跳过与组合Base未训练，均不属于性能负结果。
- 各来源的尺度和单位独立解释；PDMS 0–100、原始0–1、碰撞百分比不得混用。
- 同分母、同代码重评分仍不消除模型输入、权重训练阶段、曝光数据、seed差异。
- 论文引用具体结论时同时注明协议、分母、seed角色、数据重复使用和证据等级。

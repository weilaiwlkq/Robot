# 来源与修改说明

本仓库的 `source/` 取自 [BodyGen](https://github.com/Josh00-Lu/BodyGen/tree/de414ae974f9110e2ce00f0f0bf12a9965c0207a) 的 `design_opt/`、`khrylib/` 和 `assets/`。上游论文为 [BodyGen: Advancing Towards Efficient Embodiment Co-Design](https://openreview.net/pdf?id=cTR17xl89h)。上游保留的许可证见 [LICENSE](LICENSE)。

本实验在 `source/design_opt/envs/ant.py` 中增加目标速度奖励与跟踪指标，并加入 `crawler_speed*.yml` 任务。外层代码提供单卡训练、批处理加速、断点续训、固定种子评估、负载测试和统计分析。公开版把设备选择交给执行者，移除了特定机器的调度与日志同步，统一相对路径和 FFmpeg 查找方式，重新生成了公开版源文件校验清单。原始训练归档有自己的校验清单，两者不能混用来续训。

# AI 接手指南

本文件适用于整个仓库。面向用户的实验说明、汇报和结论默认使用中文。先看 [README](README.md) 和 [实验报告](docs/REPORT.md)，再检查 `git status --short`，保留用户尚未提交的工作。

## 当前进度

- 课题是实验二方向二「任务与搜索空间」。已经完成 2、5、8 m/s × original、narrow × seed 4 的六个空载训练，均达到 6,000 万训练环境步。控制和形态联合优化。历史自由速度 baseline、0.5 和 1.5 m/s 只作前期参考。
- 已完成固定策略补测，包括 0%、25%、50%、100% 相对载重、统一 1 kg、初始身体迁移。还没有做带载训练、多训练种子对照、越障或专门重训固定初始身体。不要把重置种子写成训练种子。
- 本仓库是公开版。这里不包含模型权重、SSH 配置、私有目录、外部实验平台凭据或调度任务。默认可从随仓库数据复算所有报告主表。训练、推理另需相应运行环境与本地可信检查点。没有必要为复算报告启动训练。

## 从哪里开始

| 要做的事 | 先读哪里 | 需要留意 |
|---|---|---|
| 复算或改指标 | `data/README.md`、`analysis/summarize.py` | 输入为归档 CSV、XML，结果写到 `results/`。先跑摘要验证数据。 |
| 解释运动或失败 | `data/traces/`、`data/videos.csv`、`results/motion.csv` | 批量与单独录像有数值漂移。录像不增加测试次数。 |
| 调整速度或尺寸 | `experiment.py`、`configs/`、`source/design_opt/cfg/crawler_speed*.yml` | 两层配置都要检查。目标与奖励宽度配套，现有宽度为目标的 0.5 倍。 |
| 修改形态或策略 | `source/design_opt/envs/ant.py`、`source/khrylib/robot/xml_robot.py`、`source/design_opt/models/bodygen_policy.py` | 检查阶段切换、每节点五维设计参数、关节动作维度，以及 `backend/next_ops.py` 对网络结构的假设。 |
| 训练或续训 | `runner.py`、`backend/base_agent.py`、`metrics_logger.py` | 导入后端会切换工作目录至 `source/`。优先用绝对路径。每个运行目录只允许一个写入进程。 |
| 新增负载测试 | `payload_eval.py` 的 `apply_load` 和 `start_control` | 在设计完成、执行初始状态加噪前重编译中心球质量，检查质量、惯量、几何、关节与重置摘要。 |
| 改报告与展示 | `docs/REPORT.md`、`analysis/plot.py`、`analysis/build_html.py` | Markdown 为正文来源，重新生成 `docs/index.html`。改动节标题时检查播放器锚点。 |

## 数据与评估约定

1. 任务名为 `speed{2,5,8}_{original,narrow}`。正式空载每模型 50 次，种子 20000–20049。补测每条件 20 次，种子 20000–20019。跨负载差值使用同批 0% 对照，先按模型与种子配对。身体自由度不同，跨模型不能假设初始状态逐元素相等。
2. 保留失败样例与提前终止。回合 MAE 用实际执行步，按回合等权平均。有效跟速时间以 1,000 步为分母。严格达标要求跑满且相对 MAE 不超过 10%。同时报告 5%、15% 和连续指标。区间按整回合重采样，禁止把每个时间步当作独立重复。
3. `data/` 是本次归档。新实验使用单独目录，记录任务、代码版本、配置、训练种子、模型摘要、重置种子、负载单位与终止原因。先验证新旧协议是否可比，再新增对应统计和图表。不要直接把新数据拼进原六组。历史 baseline 的回报尺度不同。
4. 原始 `data/bodies/*.xml` 的内容摘要和试验行相关联，格式化 XML 也会影响校验。固定质量行的 `load_pct` 为折算比例，不能四舍五入后并入相对载重分组。
5. 报告里的数值表是人工编排的。修改分析后逐项对照 `results/summary.csv`、`results/paired.csv` 和 `results/body.csv`，特别检查分母、单位、舍入、空载批次和失败案例。

## 最小验证

在仓库根目录执行。完整分析环境安装说明见 README。单改文字时可省略绘图。

```bash
python -c 'from experiment import verify_source; verify_source()'
python analysis/summarize.py
python analysis/plot.py
python analysis/build_html.py
python analysis/check.py
git diff --check
git status --short
```

预期 7,026 轮、1,020 条评估记录、42 行汇总、19 段视频。检查 HTML 第 6 节的切换与失败片段。快速核对点包括 8 m/s 窄空间空载严格达标 32/50，加 50% 自重跑满 4/20，加 100% 时种子 20000 在第 178 步倾角越界。固定 1 kg 下 2 m/s 原空间严格达标 19/20。

## 训练代码修改与恢复

- `source-manifest.json` 锁定公开版训练、评估、后端、模型文件与配置。若校验失败，先查差异。确认变更符合本次实验目的后，用 `python freeze.py` 更新清单并审阅差异。不要通过关闭校验或改写检查点身份来恢复旧实验。
- 训练需要 Linux、兼容的 MuJoCo 2.1、单张可见 GPU 和由 `backend/gae_scan.c` 编译的本地动态库。只做 CPU 评估时隐藏 GPU。小规模验证使用独立目录和 `--stop-after-epochs 1`。先验证一次采样和保存，再检查 `--resume` 恢复。若仅改离线分析，不需要启动 GPU。
- `training_state_latest.pt` 含优化器、归一化和随机状态，`final.p` 用于推理。恢复前检查训练身份、步数预算和最后一轮记录。目录中的 `STOP_AFTER_EPOCH` 会使作业在轮末停止。运行时间较长，启动新批次前先核对用户指定的机器和可用设备。
- 旧集群快照和公开版校验清单不同，旧训练状态应由原版本续训。只使用来源可信的模型文件。发布前检查暂存文件和差异，排除私有路径、连接信息、日志、编译产物、课程原件与权重。

## 建议的后续实验

优先验证 5 m/s 时两种载重口径造成的排序反转。可让训练阶段真正加入 0 或 1 kg，与两套尺寸范围交叉，用至少三个训练种子，最终对每个模型做空载和 1 kg 交叉测试。当前 `payload_eval.py` 仅在评估阶段修改质心处球体质量。若做带载训练，应把一致的物理修改接入训练环境，确保设计重新编译后每回合只加一次质量，并保存实际附加质量。种子 4 在当前任务定义、路径和评估脚本中多处固定，扩展多种子时要一起参数化。此段为研究建议，尚未运行。

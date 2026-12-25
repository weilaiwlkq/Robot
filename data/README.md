# 数据字典

单位为 m、s、kg、度。速度均指根节点沿世界坐标 x 方向的速度。文件中的 original 与 narrow 分别对应原始尺寸范围和较窄范围。

| 文件 | 来源与含义 |
|---|---|
| `budget.csv` | 每组训练轮数、环境步、训练小时、50 次测试导出的不同身体数和 XML 内容摘要。 |
| `training.csv` | 从六组逐轮指标抽取的 7,026 行。`eval/` 前缀指训练期间按确定性动作采样的统计，与固定种子终测分开。 |
| `episodes/*.csv` | 每组 50 个正式空载回合，保留原字段。`return_value` 为累计奖励，`relative_mae` 为相对误差比例。`video_frames` 仅指当时录制的旧视频。 |
| `bodies/*.xml` | 五节点初始身体和六个最终身体。每组正式评估导出的 50 份 XML 在组内完全相同，保留一份。 |
| `payload.csv` | 六个模型分别以 0、25、50、100% 自重评估，每档 20 个回合，共 480 行。 |
| `fixed_kg.csv` | 六个模型各携带 1 kg，120 行。 |
| `initial.csv` | 六个控制策略直接驱动初始五节点身体，120 行，未重新训练。 |
| `traces/*.trace.csv` | 相对负载及初始身体在重置种子 20000 的 30 条轨迹。第 n 步的时间等于 n × 0.04 秒。 |
| `videos.csv` | 19 段单独录制的 MP4 对照表，包含帧数、均速、最大倾角。录像记录不计入批量统计。 |
| `history/` | 早期自由速度种子 4、0.5 和 1.5 m/s 跟踪的历史评估，排除在正式统计之外。 |

## 新增评估行

- `task, body, seed` 为任务名、身体来源和重置种子。`target` 为目标速度。训练种子固定为 4。
- `mass_kg, extra_kg, load_pct` 为裸机质量、附加质量、附加质量除以裸机质量再乘 100。`load_pct=100` 表示总质量为原来的两倍。
- `steps, full, reason` 为执行步数、是否正常跑满和终止原因。`height` 是高度越界，`tilt` 是倾角越界，同时越界时先记录高度。`success` 是完整且相对 MAE ≤ 10%。
- `speed, mae, rel_mae` 为回合平均速度、逐步绝对误差均值和相对误差。`in20_fixed` 为处于目标 ±20% 的步数除以 1,000。比例使用小数表示。相对误差可能大于 1。
- `ret, max_tilt, final_height, ctrl_cost` 为累计回报、最大倾角、结束高度和平均控制惩罚。`ctrl_cost` 不等同能耗。
- `design_hash, reset_hash, model_hash` 分别对应加重前的身体 XML、执行初始状态和模型文件的 SHA-256。`delta_reference` 记录配对空载 MAE 减同种子历史正式空载 MAE，其余为空。
- `results/summary.csv` 中 `condition` 依次区分 official、0、25、50、100、1kg、initial。`full`、`pass5`、`pass10`、`pass15` 是计数，除以 `n` 得比例。`results/paired.csv` 的差值方向均为加重减本批空载。

## 更新数据时

`analysis/summarize.py` 固定校验本次实验的完整分组。新实验应留存原始运行目录，在新的归档目录中按任务与种子有序合并 `payload_eval.py` 输出的回合 CSV。不要把 `*.trace.csv`、录像回放或试跑混入回合表。新增运行批次若要生成同类报告，先更新任务和种子校验，再核对所有图表和正文。

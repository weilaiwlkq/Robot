# Robot · BodyGen 速度与负载实验

[阅读完整实验报告](docs/REPORT.md) · [按条件查询指标](results/summary.csv) · [视频目录](docs/video/) · [AI 接手指南](AGENTS.md) · [来源与修改](NOTICE.md)

改变目标速度与身体尺寸范围后，机器人会形成什么结构？背上同一件货物还能否跟住目标速度？

训练阶段使用 BodyGen 的 Transformer 策略和 PPO，在 MuJoCo 中从同一个五节点身体出发，完成 **2、5、8 m/s × 原空间与窄空间 × 训练种子 4** 共六次空载训练。随后冻结各自的身体与控制器，测试不同载重。仓库包含训练与评估代码、任务配置、逐轮和逐回合数据、七个身体 XML、分析脚本和 19 段 MP4。模型权重与机器运行环境未发布。

![相对负载与固定重量比较](docs/figures/payload.png)

**值得先看的一组结果**　5 m/s 按自重增加 50% 时，窄空间 MAE 较低，约为 0.634 对 0.874 m/s。统一增加 1 kg，原空间 MAE 较低，约为 0.750 对 1.026 m/s。窄空间机器人自重仅 1.727 kg，原空间为 2.204 kg。同一自重比例对应不同实际货重。

## 看报告与视频

GitHub 上可直接读 [Markdown 报告](docs/REPORT.md)。在本地下载并解压[完整项目](https://github.com/weilaiwlkq/Robot/archive/refs/heads/main.zip)，用浏览器打开 `docs/index.html`。在第 6 节切换速度与尺寸范围，可同步播放初始身体、最终空载与带载动作。8 m/s 窄空间另有[第 178 步失稳视频](docs/video/speed8_narrow_100_20000.mp4)。保留 `docs/video` 与 `docs/figures` 的相对位置。

## 在普通电脑上复算统计

从仓库根目录执行。只复算 CSV 需要 NumPy。绘图需要中文字体，建议安装 Noto Sans CJK SC。构建 HTML 和校验视频使用下列分析依赖。

```bash
git clone https://github.com/weilaiwlkq/Robot.git
cd Robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/summarize.py
python analysis/plot.py
python analysis/build_html.py
python analysis/check.py
```

预期核对 7,026 轮、300 条正式空载评估、480 条配对负载评估、120 条固定质量评估和 120 条初始身体评估。脚本默认复算本仓库的归档数据。新的训练与测试输出保存在其他目录，不会自动纳入旧报告。

| 入口 | 用途 |
|---|---|
| [数据说明](data/README.md) | 字段、单位、重复次数、数据来源 |
| [完整结果](results/summary.csv) | 42 行，含均值、回合波动、置信区间和三档达标数 |
| [负载配对差值](results/paired.csv) | 相对同批空载的变化，按重置种子配对 |
| [身体统计](results/body.csv) | 枝长、节点、几何参数、传动比与质量 |
| [回放漂移](results/replay_drift.csv) | 两批空载数据的差异 |
| [动作统计](results/motion.csv) | 种子 20000 的速度波动与倾角 |

## 在 Linux 上重新训练与评估

### 环境准备

与离线分析分开建环境。实验环境使用 Python 3.9、PyTorch 2.0.1、MuJoCo 2.1.0、mujoco-py 2.1.2.14。训练需要一张可见的 CUDA GPU。准备与驱动兼容的 PyTorch、C 编译器、OSMesa、GL 和 GLFW 开发库、patchelf、FFmpeg。将 MuJoCo 2.1.0 安装在 `$HOME/.mujoco/mujoco210` 或按实际位置设置变量。推荐用已有的兼容环境。完整训练依赖列在 [requirements.txt](requirements.txt)，公开版已在原有 Linux 环境完成评估验证，尚未在全新机器重跑全部训练。

```bash
python3.9 -m venv env
source env/bin/activate
python -m pip install "pip==24.0" "setuptools==65.5.0" "wheel<0.40" "Cython==0.29.37" "numpy==1.22.4"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pip install -r requirements.txt
cc -O3 -ffp-contract=off -fPIC -shared -o backend/gae_scan.so backend/gae_scan.c
python -c 'from experiment import verify_source; verify_source()'
python runner.py --help
```

`MUJOCO_PY_FORCE_CPU` 控制 MuJoCo 的无界面渲染后端，策略优化仍使用 CUDA。请按可用设备设置 `CUDA_VISIBLE_DEVICES`。示例假定已分配设备 0。输入的相对实验路径按仓库根目录解析。

### 训练一个模型

```bash
export CUDA_VISIBLE_DEVICES=0
task=speed5_original
python runner.py --task "$task" --run-dir "runs/$task-seed4" --epochs 1200 --train-steps 60000000
```

其余任务名为 `speed2_original`、`speed2_narrow`、`speed5_narrow`、`speed8_original`、`speed8_narrow`。每组独立运行。只想试跑一轮，可在独立目录使用 `--stop-after-epochs 1`，这时尚无 `final.p`。完整实验每组约 21–26 小时，实际时间取决于采样 CPU 和 GPU。

训练每轮记录 `metrics.jsonl`、`status.json` 以及 `results/crawler_<task>/models/training_state_latest.pt`。中断后检查无同任务进程、配置和预算与原运行一致，再对原命令附加 `--resume`。若是手工放置 `STOP_AFTER_EPOCH` 停止，需先将该标记移出运行目录。仅达到环境步预算才会生成 `final.p`。公开版源码清单与原始训练集群清单不同，不能用它强行续接旧版训练状态。

### 评估、固定货重与录制

以下命令接续上面的 `task` 变量。只加载自己训练或来自可信归档的权重，Python pickle 反序列化可执行代码。

```bash
export CUDA_VISIBLE_DEVICES=""
python evaluate.py --task "$task" --episodes 50 --seed 20000
python payload_eval.py "$task" --loads 0 25 50 100 --count 20 --out test_runs/relative
python payload_eval.py "$task" --kg 1 --count 20 --out test_runs/fixed
python payload_eval.py "$task" --initial --loads 0 --count 20 --out test_runs/initial
python payload_eval.py "$task" --loads 0 50 --count 1 --video --out test_runs/video
python payload_eval.py "$task" --initial --loads 0 --count 1 --video --out test_runs/initial_video
```

评估需要该组的 `runs/<task>-seed4/.hydra/config.yaml` 与 `runs/<task>-seed4/results/crawler_<task>/models/final.p`。正式评估写入 `runs/<task>-seed4/evaluation/final/`。负载评估默认记录种子 20000 的逐步轨迹和 XML，`--video` 附加 MP4。每个任务在同一输出目录只写一次，重复实验换新目录。复现失稳案例时选择已训练的 `speed8_narrow` 并设 `--loads 100 --count 1 --video`。

## 核心实现

| 文件 | 主要职责 |
|---|---|
| [runner.py](runner.py) | 训练预算、PPO 更新、检查点和恢复 |
| [configs/](configs/) 与 [任务定义](source/design_opt/cfg/) | 分别定义训练参数和物理任务 |
| [ant.py](source/design_opt/envs/ant.py) | 增删连杆、设置尺寸、执行动作、速度奖励与终止 |
| [bodygen_policy.py](source/design_opt/models/bodygen_policy.py) | 骨架、属性和控制策略 |
| [backend/](backend/) | 并行采样、批处理、GAE、无界面环境 |
| [evaluate.py](evaluate.py) 与 [payload_eval.py](payload_eval.py) | 正式空载、相对负载、固定质量和初始身体测试 |
| [analysis/](analysis/) | 统计复算、绘图、HTML 和交付检查 |

上游 BodyGen 版本、论文和修改范围见 [NOTICE.md](NOTICE.md)。保留原 [Apache 2.0 许可证](LICENSE)。

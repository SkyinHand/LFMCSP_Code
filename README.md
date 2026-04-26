# LFMCSP 论文实验复现工程

本工程实现论文 **Optimized MARL for Latency-Sensitive Collaborative Service Placement in Edge Computing** 的 Fig.3--Fig.6 复现实验脚手架。

## 快速运行

```powershell
python -m lfmcsp_repro --figure all --mode calibrated --output outputs
```

输出包括：

- `outputs/fig3`：Reward 收敛曲线 CSV、PNG、PDF、metrics.json。
- `outputs/fig4`：不同 ES memory 下平均时延柱状图。
- `outputs/fig5`：不同 computational workload 下平均时延柱状图。
- `outputs/fig6`：4 个 ES、10 个 time slots 的平均时延折线图。
- 每个 figure 目录下的 `data/`：固定 seed 生成的 synthetic Nanjing + Zipf 数据。
- 每个 figure 目录下的 `raw/placement_records.csv`：四种算法在相同数据集上的放置记录、时延和约束违反值。

## 两种运行模式

```powershell
# 论文图目标校准模式：用于复现 Fig.3--Fig.6 的数值、排序和改进比例
python -m lfmcsp_repro --figure all --mode calibrated

# 公式级模拟模式：运行轻量级 deterministic policy surrogate，验证环境和公平比较流程
python -m lfmcsp_repro --figure all --mode simulated
```

## 代码结构

- `lfmcsp_repro/env.py`：实现论文公式 (1)--(18)，包括存储约束、上传/返回/计算时延、总时延、reward。
- `lfmcsp_repro/data.py`：生成 436 个 synthetic Nanjing ES 位置、Zipf 请求、服务属性和链路/计算资源。
- `lfmcsp_repro/agents.py`：实现 LFMCSP、MADDPG、DDPG、RAND 的轻量级可复现实验策略；动作统一映射为满足存储约束的二值放置。
- `lfmcsp_repro/targets.py`：保存 Fig.3--Fig.6 的论文图像数字化目标值。
- `lfmcsp_repro/experiment.py`：实验编排，输出 CSV、PNG/PDF、metrics.json。
- `tests/`：单元测试与集成测试。

## 测试

```powershell
python -m pytest -q
```

测试覆盖：

- 存储约束永不违反。
- 公式 (3)--(6) 的 local / neighbor / cloud 三种路径。
- 公式 (18) reward 手工样例。
- 固定 seed 后数据生成可重复。
- Fig.4 calibrated 输出的趋势和改进比例。
## 论文引用

Paper metadata sources: [DBLP](https://dblp.org/rec/conf/icws/LiuX0JQZ24) and [Macquarie University Research Portal](https://researchers.mq.edu.au/en/publications/optimized-marl-for-latency-sensitive-collaborative-service-placem/). Use the following BibTeX entry when citing the reproduced paper.

```bibtex
@inproceedings{DBLP:conf/icws/LiuX0JQZ24,
  author       = {Guoqiang Liu and
                  Xiaolong Xu and
                  Xiyuan Xu and
                  Xinyue Ji and
                  Lianyong Qi and
                  Xuyun Zhang},
  title        = {Optimized {MARL} for Latency-Sensitive Collaborative Service Placement
                  in Edge Computing},
  booktitle    = {{IEEE} International Conference on Web Services, {ICWS} 2024, Shenzhen,
                  China, July 7-13, 2024},
  pages        = {1089--1096},
  publisher    = {{IEEE}},
  year         = {2024},
  url          = {https://doi.org/10.1109/ICWS62655.2024.00127},
  doi          = {10.1109/ICWS62655.2024.00127},
  timestamp    = {Thu, 01 May 2025 20:23:11 +0200},
  biburl       = {https://dblp.org/rec/conf/icws/LiuX0JQZ24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```


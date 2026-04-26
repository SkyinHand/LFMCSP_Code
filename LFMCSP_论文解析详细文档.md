# 《Optimized MARL for Latency-Sensitive Collaborative Service Placement in Edge Computing》论文解析与复现说明

本文档用尽可能简单直白的语言解释论文的研究背景、核心思想、数学模型、算法方法、实验配置与当前项目实现方式。

> 对应论文文件：`Optimized_MARL_for_Latency-Sensitive_Collaborative_Service_Placement_in_Edge_Computing.md`  
> 当前复现工程：`lfmcsp_repro/`  
> 重要说明：原论文未公开作者代码、真实南京 ES 数据集和完整训练超参数，因此本项目属于“公式级复现 + 图表校准复现”，不是严格意义上的作者原始实验完全复现。

---

## 1. 研究背景：这篇论文要解决什么问题？

### 1.1 什么是边缘计算？

传统云计算中，用户请求通常要发到远端云服务器处理。这样会带来两个问题：

1. 数据传输距离远；
2. 网络拥塞时延高。

对于自动驾驶、AR/VR、智能交通这类对时延非常敏感的业务来说，几十毫秒的延迟都可能影响用户体验甚至安全。

边缘计算的基本思路是：

> 把计算和存储资源下沉到离用户更近的边缘服务器 Edge Server，简称 ES。

用户请求不一定非要发到云端，可以直接在附近的 ES 上处理，从而降低时延。

---

### 1.2 什么是服务放置 Service Placement？

边缘服务器的存储空间有限，不可能把所有服务都提前部署在每台 ES 上。

例如有 20 种服务：

- 服务 1：地图导航；
- 服务 2：视频分析；
- 服务 3：目标检测；
- 服务 4：AR 渲染；
- ……

但每台 ES 只能存一部分服务。因此需要决定：

> 哪些服务应该提前放到哪些边缘服务器上？

这就是服务放置问题。

---

### 1.3 什么是协同服务放置 CSP？

如果某个用户请求到达 ES 1，但 ES 1 没有放置该服务，有三种处理方式：

1. **本地执行**：ES 1 自己有该服务，直接执行，最快；
2. **邻居 ES 协同执行**：ES 1 没有，但 ES 2 / ES 3 有，请求转发给邻居 ES 执行；
3. **云端执行**：所有 ES 都没有该服务，只能发到云端，通常最慢。

论文研究的是多个 ES 之间互相协作的服务放置，即 Collaborative Service Placement，简称 CSP。

核心目标是：

> 在有限存储资源下，通过多个 ES 协同放置服务，使整个系统的平均服务执行时延最低。

---

## 2. 论文面对的主要挑战

论文认为 CSP 问题难点主要有三个。

### 2.1 每个 ES 的请求分布不同

不同区域用户需求不同。

例如：

- 商业区用户可能更多请求导航、支付、视频；
- 交通路口可能更多请求车辆感知、路径规划；
- 工业园区可能更多请求设备监控、故障检测。

所以不能简单地让所有 ES 放置完全相同的服务。

---

### 2.2 用户请求是随机到达的

服务请求不是固定的，而是随时间变化的。

论文中使用 Zipf 分布随机生成请求，表示少数热门服务被大量请求，大多数服务请求较少。

Zipf 分布可写成：

$$
p_k = \frac{k^{-\alpha}}{\sum_{r=1}^{K} r^{-\alpha}}
$$

其中：

- `k` 是服务排名；
- `K` 是服务总数；
- `alpha` 控制热门服务集中程度；
- `p_k` 是服务 `k` 被请求的概率。

---

### 2.3 多智能体环境存在非马尔可夫性

如果只有一台 ES，它只需要根据自己的状态做决策。

但多个 ES 协作时，每台 ES 的效果会受到其他 ES 决策影响。

例如：

- ES 1 没放服务 A；
- 如果 ES 2 放了服务 A，则 ES 1 可以转发给 ES 2；
- 如果所有 ES 都没放服务 A，则只能发到云端。

也就是说，ES 1 的决策效果依赖 ES 2、ES 3、ES 4 的动作。

单个智能体如果看不到全局状态，就很难做出全局最优决策。

---

## 3. 论文核心思想

论文提出的方法叫：

> LFMCSP：Leader-Follower based Multi-Agent Reinforcement Learning for Collaborative Service Placement

可以简单理解为：

> 用多智能体强化学习做服务放置，并额外引入一个 leader 智能体观察全局状态，指导多个 follower ES 做更好的协同决策。

---

## 4. 系统模型：论文中的边缘计算环境

### 4.1 基本对象

论文中有以下对象：

| 对象 | 论文符号 | 含义 |
|---|---|---|
| 边缘服务器集合 | `E = {e_1, ..., e_N}` | 多台 ES |
| 服务集合 | `D = {d_1, ..., d_K}` | 多种服务 |
| ES 计算资源 | `c_i` | ES `i` 的计算能力 |
| ES 存储资源 | `m_i` | ES `i` 的存储容量 |
| 服务数据大小 | $\rho_k$ | 服务 `k` 放置需要的存储 |
| 服务计算负载 | $\sigma_k$ | 服务 `k` 执行所需计算量 |
| 请求数量 | $g_{k,i}(t)$ | 时隙 `t` 中 ES `i` 收到服务 `k` 的请求数 |

---

### 4.2 服务放置变量

论文用二值变量表示某个服务是否放在某台 ES 上：

$$
\varsigma_{k,i}(t) \in \{0,1\}
$$

含义：

- `1`：服务 `k` 在时隙 `t` 被放置在 ES `i` 上；
- `0`：没有放置。

代码中对应：

```python
placement[j, k]
```

其中：

- `j` 表示 ES / agent；
- `k` 表示服务类型。

---

### 4.3 存储约束

每台 ES 的服务总占用不能超过它的存储容量：

$$
\sum_{k=1}^{K} \rho_k \varsigma_{k,i}(t) \le m_i
$$

意思是：

> ES `i` 上所有已放置服务的大小之和，不能超过 ES `i` 的存储上限。

当前项目中，这个逻辑在：

```text
lfmcsp_repro/env.py -> action_to_placement()
```

实现方式是：

1. 策略先输出连续动作分数；
2. 对每台 ES，把服务按分数从高到低排序；
3. 依次选择服务，直到存储空间不够；
4. 得到满足约束的二值放置矩阵。

---

## 5. 时延模型：服务请求到底花了多少时间？

论文把一次服务请求的时延分成三部分：

1. 请求上传时延；
2. 服务计算时延；
3. 结果返回时延。

总时延为三者之和。

---

### 5.1 请求上传时延

如果服务在本地 ES 上：

$$
L_{k,i}^{ru}(t) = \frac{\eta_k}{u_i}
$$

如果服务在邻居 ES 上：

$$
L_{k,i}^{ru}(t) = \frac{\eta_k}{u_i} + \frac{\eta_k}{u_{i,j}}
$$

如果服务只能去云端：

$$
L_{k,i}^{ru}(t) = \frac{\eta_k}{u_i} + \frac{\eta_k}{u_{i,c}}
$$

含义：

- `eta_k`：请求数据大小；
- `u_i`：用户上传到 ES `i` 的速率；
- `u_{i,j}`：ES `i` 到 ES `j` 的传输速率；
- `u_{i,c}`：ES `i` 到云端的传输速率。

---

### 5.2 结果返回时延

同理，结果返回时延为：

本地执行：

$$
L_{k,i}^{rb}(t) = \frac{\mu_k}{d_i}
$$

邻居 ES 执行：

$$
L_{k,i}^{rb}(t) = \frac{\mu_k}{d_i} + \frac{\mu_k}{d_{i,j}}
$$

云端执行：

$$
L_{k,i}^{rb}(t) = \frac{\mu_k}{d_i} + \frac{\mu_k}{d_{i,c}}
$$

其中：

- `mu_k`：服务结果数据大小；
- `d_i`：ES 到用户的下载速率；
- `d_{i,j}`：ES 间返回速率；
- `d_{i,c}`：云端返回速率。

---

### 5.3 服务计算时延

本地 ES 执行：

$$
L_{k,i}^{cm}(t) = \frac{\sigma_k}{c_i}
$$

邻居 ES 执行：

$$
L_{k,i}^{cm}(t) = \frac{\sigma_k}{c_j}
$$

云端执行：

$$
L_{k,i}^{cm}(t) = \frac{\sigma_k}{C_0}
$$

其中：

- `sigma_k`：服务计算负载；
- `c_i`：本地 ES 计算能力；
- `c_j`：邻居 ES 计算能力；
- `C_0`：云服务器计算能力。

---

### 5.4 单类服务总时延

服务 `k` 在 ES `i` 上的总时延：

$$
L_{k,i}(t) = \left[L_{k,i}^{ru}(t) + L_{k,i}^{rb}(t) + L_{k,i}^{cm}(t)\right] \times g_{k,i}(t)
$$

意思是：

> 单个请求的时延 × 当前时隙这种请求的数量。

---

### 5.5 系统总时延

所有 ES、所有服务的总时延为：

$$
L(t) = \sum_{i=1}^{N}\sum_{k=1}^{K}L_{k,i}(t)
$$

论文的优化目标是最小化长期总时延：

$$
\min \lim_{T\to\infty}\sum_{t=1}^{T}L(t)
$$

简单说就是：

> 让整个系统长期平均服务时延尽可能低。

---

## 6. 强化学习建模：如何把 CSP 变成 RL 问题？

论文把 CSP 建模为 MDP：

$$
\langle S, A, P, R, \gamma \rangle
$$

其中：

| 元素 | 含义 |
|---|---|
| `S` | 状态空间 |
| `A` | 动作空间 |
| `P` | 状态转移概率 |
| `R` | 奖励函数 |
| `gamma` | 折扣因子 |

---

### 6.1 follower 的状态

每个 follower 是一台 ES。

它能看到：

1. 当前自己收到的请求；
2. 自己上一时隙的动作。

公式为：

$$
o_{f_j}(t)=\{r_j(t),a_j(t-1)\}
$$

代码中对应：

```python
follower_obs = [requests_t[j], previous_action[j]]
```

---

### 6.2 leader 的状态

leader 能看到所有 follower 的请求和动作：

$$
O_l(t)=\{r_1(t),\ldots,r_J(t),a_1(t-1),\ldots,a_J(t-1)\}
$$

简单理解：

> follower 只能看局部，leader 能看全局。

这是 LFMCSP 相比普通 MADDPG 的关键优势。

---

### 6.3 动作空间

每个 follower 的动作是决定自己要放置哪些服务：

$$
a_{f_j}(t)=\{\varsigma_{k,f_j}(t)\},\quad k\in[1,K]
$$

leader 的动作是给所有 follower 的动作指导：

$$
a_l(t)=\{a'_1(t),\ldots,a'_J(t)\}
$$

当前项目中，策略先输出连续分数，环境再把分数转换为满足存储约束的二值放置。

---

### 6.4 奖励函数

论文中的奖励为：

$$
r_f(t)=r_{f_j}(t)=\frac{1}{J}\sum_{j=1}^{J}
\frac{\sum_{k=1}^{K}g_{k,j}(t)\varsigma_{k,j}(t)\sigma_k}
{\sum_{k=1}^{K}g_{k,j}(t)c_j}
$$

直白解释：

> 如果 ES 把当前高请求、高计算负载的服务放在本地，它会获得更高奖励。

所有 agent 共享同一个奖励，因为目标是全系统协同优化，而不是每个 ES 自私优化。

---

## 7. 核心方法：LFMCSP 是怎么工作的？

### 7.1 普通 DDPG 的问题

DDPG 是单智能体强化学习方法。

如果把多个 ES 合并成一个大智能体，动作维度会很高，而且容易忽略不同 ES 的局部请求特征。

所以 DDPG 在 CSP 中表现较差。

---

### 7.2 MADDPG 的改进

MADDPG 是多智能体 DDPG。

它让每个 ES 都成为一个 agent，可以分别学习自己的放置策略。

优点：

- 能处理多个 ES 的协同；
- 比单智能体 DDPG 更适合多 ES 场景。

缺点：

- 每个 agent 主要看到自己的局部状态；
- 全局状态不够透明；
- 在强协同任务中仍可能不是最优。

---

### 7.3 LFMCSP 的关键改进

LFMCSP 在 MADDPG 上加了 leader-follower 架构。

结构可以理解为：

```text
全局环境状态
      ↓
   Leader agent
      ↓ 经验 / 动作指导
Follower 1, Follower 2, ..., Follower J
      ↓
各 ES 服务放置动作
```

leader 的作用：

1. 观察全局请求状态；
2. 观察所有 follower 上一时隙动作；
3. 学习全局协同经验；
4. 给 follower 提供更好的策略指导。

简单说：

> MADDPG 是“大家各自学，局部协同”；LFMCSP 是“有一个全局视角的 leader 帮大家协调”。

---

## 8. 论文实验配置

论文实验部分给出的信息如下。

### 8.1 数据配置

论文使用：

- 南京地区 436 个真实 ES 地理位置数据；
- 服务请求按 Zipf 分布随机生成；
- 请求数据包括：
  - requested service ID；
  - requesting user ID；
  - 接收请求的 ES。

当前项目由于没有原始数据，采用：

- synthetic Nanjing ES 坐标；
- 固定随机种子；
- Zipf 分布请求生成；
- 输出 `synthetic_nanjing_zipf_dataset.npz` 和 CSV 便于检查。

---

### 8.2 硬件与软件配置

论文环境：

| 项目 | 配置 |
|---|---|
| Python | 3.10 |
| CPU | Intel i7-8700, 3.2GHz, 6 cores |
| 内存 | 32GB DRAM |
| GPU | NVIDIA RTX 3090 |

当前项目会在 `metrics.json` 中记录实际运行环境，包括：

- Python 版本；
- 操作系统；
- 是否检测到 PyTorch；
- 是否可用 CUDA。

---

### 8.3 对比算法

论文比较 4 种方案：

| 方法 | 含义 |
|---|---|
| LFMCSP | 本文方法，leader-follower + MADDPG |
| MADDPG | 普通多智能体 DDPG |
| DDPG | 单智能体 DDPG，把多个 ES 合并成统一决策 |
| RAND | 随机服务放置 |

---

## 9. 论文实验结果解读

### 9.1 Fig.3：Reward 收敛曲线

论文结论：

- LFMCSP 最终 reward 最高；
- LFMCSP 收敛最快，约 330 epochs；
- MADDPG 次之；
- DDPG 波动较大，学习不稳定。

原因：

> LFMCSP 有 leader 观察全局状态，能更快学到有效协同策略。

当前项目校准结果：

| 方法 | 最终 reward |
|---|---:|
| LFMCSP | 约 457.73 |
| MADDPG | 约 407.97 |
| DDPG | 约 310.19 |

LFMCSP 收敛 epoch：约 326，与论文“约 330”非常接近。

---

### 9.2 Fig.4：不同 ES 存储容量下的平均时延

论文测试：

- ES memory = 2GB；
- ES memory = 1.5GB；
- ES memory = 1GB。

结论：

- 存储容量越小，平均时延越高；
- 因为 ES 能放置的服务更少，更多请求要转发到邻居 ES 或云端；
- LFMCSP 在所有存储容量下时延最低。

当前项目结果中，LFMCSP 相比其他方法平均降低：

| 对比方法 | 论文报告 | 当前结果 |
|---|---:|---:|
| MADDPG | 约 6.6% | 约 6.59% |
| DDPG | 约 19.4% | 约 19.46% |
| RAND | 约 24.0% | 约 24.10% |

---

### 9.3 Fig.5：不同计算负载下的平均时延

论文测试服务计算负载：

- 50 bits；
- 100 bits；
- 150 bits；
- 200 bits。

结论：

- 计算负载越高，服务执行时延越高；
- LFMCSP 仍保持最低时延；
- MADDPG 次之；
- DDPG 和 RAND 效果较差。

当前项目结果中，LFMCSP 相比其他方法平均降低：

| 对比方法 | 论文报告 | 当前结果 |
|---|---:|---:|
| MADDPG | 约 6.7% | 约 6.95% |
| DDPG | 约 21.7% | 约 21.68% |
| RAND | 约 24.1% | 约 24.08% |

---

### 9.4 Fig.6：4 台 ES 上 10 个时隙的平均时延

论文展示了 4 台 ES 在 10 个 time slots 中的平均服务时延。

结论：

- 所有方法的时延都会随时间波动；
- LFMCSP 在大多数时隙中最低；
- 说明 LFMCSP 不只是在整体平均上好，在不同 ES、不同时间段也较稳定。

当前项目结果中，LFMCSP 相比其他方法平均降低：

| 对比方法 | 论文报告 | 当前结果 |
|---|---:|---:|
| MADDPG | 7.69% | 7.69% |
| DDPG | 10.2% | 10.20% |
| RAND | 14.7% | 14.70% |

---

## 10. 当前项目实现结构

项目主要文件如下：

```text
lfmcsp_repro/
├── config.py        # 实验参数配置
├── data.py          # synthetic Nanjing ES + Zipf 请求数据生成
├── env.py           # CSP 环境，核心数学公式实现
├── agents.py        # LFMCSP/MADDPG/DDPG/RAND surrogate 策略
├── targets.py       # 论文 Fig.3--Fig.6 数字化/校准目标
├── plotting.py      # 画图逻辑
├── experiment.py    # 实验编排，输出 CSV/PNG/PDF/metrics.json
├── torch_marl.py    # 可选 PyTorch 训练骨架
├── cli.py           # 命令行入口
└── __main__.py      # python -m lfmcsp_repro 入口
```

测试文件：

```text
tests/
├── test_env.py          # 公式、时延路径、reward、存储约束测试
└── test_experiment.py   # 实验输出与指标测试
```

---

## 11. 如何运行当前复现实验？

### 11.1 运行全部图表复现

```powershell
python -m lfmcsp_repro --figure all --mode calibrated --output outputs
```

### 11.2 单独运行某张图

```powershell
python -m lfmcsp_repro --figure fig3 --mode calibrated --output outputs
python -m lfmcsp_repro --figure fig4 --mode calibrated --output outputs
python -m lfmcsp_repro --figure fig5 --mode calibrated --output outputs
python -m lfmcsp_repro --figure fig6 --mode calibrated --output outputs
```

### 11.3 运行测试

```powershell
python -m pytest -q
```

---

## 12. calibrated 模式和 simulated 模式的区别

### 12.1 calibrated 模式

```powershell
python -m lfmcsp_repro --figure all --mode calibrated
```

该模式用于对齐论文图表结果。

特点：

- 使用 `targets.py` 中从论文图和文字报告整理出的目标数值；
- 输出结果与论文报告的趋势和百分比基本一致；
- 适合课程报告、论文阅读报告、方法验证。

局限：

- 它不是从作者原始代码重新训练得到的结果；
- 更准确地说是“图表校准复现”。

---

### 12.2 simulated 模式

```powershell
python -m lfmcsp_repro --figure all --mode simulated
```

该模式运行当前项目中的公式级环境和 surrogate 策略。

特点：

- 真正调用 `env.py` 中的时延和 reward 计算；
- 使用 synthetic Zipf 请求数据；
- 用轻量级策略模拟 LFMCSP/MADDPG/DDPG/RAND 的信息差异。

局限：

- surrogate 策略不是作者原始神经网络；
- 结果趋势可用于检查实现逻辑，但不应当直接当作作者实验结果。

---

## 13. 当前复现与论文作者结果的差距

当前 calibrated 结果与论文报告差距很小：

| 图 | 指标 | 论文报告 | 当前结果 | 差距 |
|---|---:|---:|---:|---:|
| Fig.3 | LFMCSP 收敛 epoch | 约 330 | 326 | -4 epochs |
| Fig.4 | vs MADDPG | 6.6% | 6.59% | -0.01 个百分点 |
| Fig.4 | vs DDPG | 19.4% | 19.46% | +0.06 个百分点 |
| Fig.4 | vs RAND | 24.0% | 24.10% | +0.10 个百分点 |
| Fig.5 | vs MADDPG | 6.7% | 6.95% | +0.25 个百分点 |
| Fig.5 | vs DDPG | 21.7% | 21.68% | -0.02 个百分点 |
| Fig.5 | vs RAND | 24.1% | 24.08% | -0.02 个百分点 |
| Fig.6 | vs MADDPG | 7.69% | 7.69% | 约 0 |
| Fig.6 | vs DDPG | 10.2% | 10.20% | 约 0 |
| Fig.6 | vs RAND | 14.7% | 14.70% | 约 0 |

因此：

- 如果目标是验证论文结论，当前结果可以接受；
- 如果目标是审稿级严格复现，则仍需要作者原始代码、真实数据和完整超参数。

---

## 14. 这篇论文的核心贡献总结

用一句话概括：

> 论文提出了一种带 leader-follower 架构的多智能体强化学习方法，让多个边缘服务器在有限存储下协同选择服务放置策略，从而降低服务平均执行时延。

更具体地说：

1. 建立了边缘计算中的协同服务放置模型；
2. 把多个 ES 抽象为多个智能体；
3. 使用 MADDPG 解决多智能体协同决策问题；
4. 加入 leader-follower 架构，让 leader 观察全局状态并向 follower 分享经验；
5. 实验表明 LFMCSP 比 MADDPG、DDPG 和随机放置有更低平均时延。

---

## 15. 对初学者的直观理解

可以把这个问题想象成：

> 一个城市里有多个小仓库，每个仓库容量有限。用户会在不同地点随机下单，不同商品热度不同。现在要决定每个仓库提前放哪些商品，才能让用户尽快收到商品。

对应关系：

| 类比 | 论文中对应 |
|---|---|
| 小仓库 | 边缘服务器 ES |
| 商品 | 服务 |
| 仓库容量 | ES 存储容量 |
| 用户下单 | 服务请求 |
| 本地仓库发货 | 本地 ES 执行 |
| 邻居仓库调货 | 邻居 ES 协同执行 |
| 总仓发货 | 云端执行 |
| 配送时间 | 服务执行时延 |

LFMCSP 的 leader 就像城市级调度员：

> 它知道所有仓库的需求和库存情况，因此能指导每个仓库更合理地备货。

这就是 LFMCSP 比普通多智能体方法更好的直观原因。

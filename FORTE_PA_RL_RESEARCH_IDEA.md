# FORTE + PA-RL：构型相关力可行动作表示

> 研究构想 | 2026-12-01 | Status: Proposed — 未验证，不代表已完成的原创贡献

## 1. 研究背景与核心问题

本研究以本分支的两篇论文为出发点：
- FORTE：[2609.21497v1.pdf](2609.21497v1.pdf)
- PA-RL：[2609.21609v1.pdf](2609.21609v1.pdf)

FORTE 关注任务力需求与机器人动态剩余力能力的匹配；PA-RL 关注利用势场参数化强化学习的接触操作动作。两者互补，但简单地把力裕度加到奖励中，或在策略后面加一个力约束过滤器，并不足以构成有说服力的独立贡献。

**核心科学问题：机器人能否在学习接触操作策略的同时，根据未来任务力需求主动调整自己的物理施力能力？**

建议论文主题：

**Learning Contact-Rich Manipulation through Configuration-Dependent Force-Feasible Action Representations**

## 2. 候选创新点

### C1. 动态力多面体驱动的结构化动作表示（主贡献）

将机器人构型和动力学相关的力可行域嵌入 PA-RL 的势场参数化动作生成，而非仅作为 reward shaping 或执行阶段的过滤器。

采用机器人主动施力的符号约定，给定名义运动力矩：
 
$$
\tau_{\mathrm{nom}}=M(q)\ddot q_{\mathrm{nom}}+C(q,\dot q)\dot q+g(q)
$$

定义简化的剩余力可行域：

$$
\mathcal P(s)=\{f\in\mathbb R^3: \tau_{\min}\le\tau_{\mathrm{nom}}+J(q)^Tf\le\tau_{\max}\}.
$$

该表达式假设单末端纯力、已知名义运动及执行器限制；全身系统、力矩/六维 wrench、接触约束、底盘稳定性等需另行建模。令 $\mathcal P(s)=\{f:A(s)f\le b(s)\}$。

针对预测任务力 $\hat f$ 和不确定性球 $\|\delta\|_2\le\epsilon$，可定义鲁棒裕度：

$$
m(s,\hat f)=\min_{i:\|A_i\|_2>0}\left(\frac{b_i-A_i\hat f}{\|A_i\|_2}-\epsilon\right).
$$

在约束模型成立的前提下，$m\ge0$ 等价于该不确定性球被包含在力可行域中。对零行需单独检查可行性。鲁棒裕度不是接触安全或闭环稳定性的充分条件。

候选动作映射：令 $\mathcal P_r(s)=\{f:A(s)f\le b_r(s)\}$，其中 $b_{r,i}=b_i-\epsilon\|A_i\|_2$。若存在严格内部点 $c(s)$，且集合有界，则对单位方向 $u$ 定义

$$
\rho_s(u)=\min_{i:A_i u>0}\frac{b_{r,i}-A_i c}{A_i u}.
$$

对归一化潜在动作 $z$（$\|z\|_2\le1$），构造

$$
T_s(z)=c(s)+\|z\|_2\rho_s\left(\frac{z}{\|z\|_2}\right)\frac{z}{\|z\|_2},
\qquad T_s(0)=c(s).
$$

由此 $T_s(z)\in\mathcal P_r(s)$。该映射只是候选可行力参数化，不是原创性声明；已有约束 RL 动作映射研究 [2]。若多面体无界、退化或为空，应使用任务相关限幅、降维或明确的不可行回退策略。

**关键尚待解决：** PA-RL 输出势场参数 $\theta$，而非直接输出力。需从原论文的运动参考生成器和阻抗控制律推导 $\theta\mapsto f_{\rm cmd}$，将映射施加到实际动作参数的可行集合上；不能直接将可行力映射称为可行势场。如果映射为非线性、不可逆或依赖名义加速度，应分析可行性、连续性、策略探索和梯度行为。可比较径向参数化与优化投影。

### C2. 预测式力能力与冗余构型联合决策（扩展贡献）

从力/力矩传感、关节状态、接触历史与候选动作估计未来力需求及其不确定性：

$$
\widehat{\mathcal F}_{t+k}=g_\psi(h_t,s_t,a_{t:t+k}),\qquad
\widehat{\mathcal F}_{t+k}\subseteq\mathcal P(s_{t+k}).
$$

利用冗余自由度，在保持主要任务执行的同时，提前调整构型以避免未来力矩饱和。一种局部运动学基线：

$$
\dot q=J^\#v_{\rm task}+k_f(I-J^\#J)\nabla_q m.
$$

需要处理非光滑裕度、奇异性、动力学耦合、关节限制及接触模式变化。上述零空间控制是候选基线，不是独立创新；相关冗余度动作偏置与分层控制已有研究 [3,4]。

研究重点是对比预测式能力调整与反应式过滤器：在执行接触前，策略是否能选择更有利的构型、动作方向和接触时机。

### C3. 可选后续方向：Flow Matching over Dynamic Force Polytopes

可利用条件 Flow Matching 学习可行域中的多模态动作分布，再映射到动态可行域。该方向可单独展开；Flow Matching 本身不等于 RL，需额外的模仿学习或策略优化机制。不建议初版同时引入 C1、C2 与复杂生成模型，避免贡献分散。

## 3. 拟议系统

```mermaid
flowchart TD
    S[Robot state and contact history] --> P[Dynamic residual force polytope]
    S --> F[Predicted task force and uncertainty]
    P --> M[Robust force margin]
    F --> M
    S --> RL[RL policy: latent action]
    M --> T[Force-feasible potential-field parameterization]
    RL --> T
    T --> C[Task-space and redundancy controller]
    C --> R[Robot-environment interaction]
    R --> S
```

需区分三项性质：执行器可行性、接触力安全性、闭环稳定性。力多面体仅直接刻画所建模的执行器能力；后两项需要独立约束、理论或实验验证。

## 4. 研究假设与实验计划

| 问题 | 假设 | 验证方式 |
| --- | --- | --- |
| RQ1 | 动态可行域动作表示优于固定笛卡尔动作或事后投影 | 同等训练预算下比较学习曲线、成功率和不可行动作率 |
| RQ2 | 预测式能力调整可减少高负载任务失败 | 相同末端位姿、不同初始冗余构型；变化接触阻力、摩擦与负载 |
| RQ3 | 物理先验改善未见任务条件的泛化 | 测试未见负载、构型、摩擦及接触方向；仿真与真机 |

优先实验：高阻力 peg-in-hole；其次选择变阻力抽屉开启或表面接触跟踪。先证实力能力瓶颈确实存在，再训练复杂策略。确保任务需求可行且不超过硬件和环境安全限制。

基线：原 PA-RL、PA-RL + 力裕度奖励、PA-RL + 力矩/RFP 投影、PA-RL + 零空间优化、纯模型控制、FORGE 类力阈值条件策略（可复现时）。消融：无 RFP、静态与动态多面体、无预测、无不确定性、无冗余调整。保持观测、策略算法、控制频率和训练预算尽量一致；多随机种子报告均值及置信区间。

指标：任务成功率、样本效率、完成时间、最小鲁棒力裕度、力矩饱和率、峰值接触力、力约束违反率、运动平滑性、在线计算时延（mean/P99）。

## 5. 最相关的五篇外部参考文献

以下五篇按对主创新及查重的相关性选择，区别于上述两篇出发论文。已核对出版商或会议页面的题名、出版信息与摘要；未声称逐篇精读全文。

1. **Ferrolho, H., Merkt, W., Tiseo, C., & Vijayakumar, S. (2021).** *Residual force polytope: Admissible task-space forces of dynamic trajectories.* Robotics and Autonomous Systems, 142, 103814. [DOI](https://doi.org/10.1016/j.robot.2021.103814).  
   相关性：RFP、动态力矩余量与力不确定性的基础。其轨迹优化范式不能直接等同于 RL 动作表示；实时计算成本值得重点研究。
2. **Theile, M., Dirnberger, L., Trumpp, R., Caccamo, M., & Sangiovanni-Vincentelli, A. (2025).** *Action Mapping for Reinforcement Learning in Continuous Environments with Constraints.* Reinforcement Learning Journal, 6, 343–363 (RLC 2025). [论文](https://rlj.org/papers/theile2025action).  
   相关性：把可行动作学习与策略优化分离。直接关系到 C1 的创新性查重；不能把状态相关动作映射本身作为新贡献。
3. **Al-Hafez, F., & Steil, J. J. (2022).** *Redundancy Resolution as Action Bias in Policy Search for Robotic Manipulation.* Proceedings of the 5th Conference on Robot Learning (CoRL 2021), PMLR 164, 981–990. [论文](https://proceedings.mlr.press/v164/al-hafez22a.html).  
   相关性：将冗余度优化融入策略搜索并验证于七自由度机械臂。C2 必须超越常规次级目标动作偏置。
4. **Zeng, C., Yang, C., Jin, Z., & Zhang, J. (2025).** *Hierarchical Impedance, Force, and Manipulability Control for Robot Learning of Skills.* IEEE/ASME Transactions on Mechatronics, 30(3), 1807–1818 (online 2024). [DOI](https://doi.org/10.1109/TMECH.2024.3419852).  
   相关性：结合阻抗、力与可操作度控制的示教学习框架；与本构想的底层控制关系密切。区别应建立在动态 RFP、在线预测及策略动作表示上。
5. **FORGE: Force-Guided Exploration for Robust Contact-Rich Manipulation Under Uncertainty (2025).** IEEE Robotics and Automation Letters, 10(5), 4436–4443. [DOI](https://doi.org/10.1109/LRA.2025.3551637).  
   相关性：接触力阈值条件策略、动力学随机化及真机装配。与其比较应检验各向异性、构型相关的力可行域是否带来超越标量力阈值的收益。

## 6. 投稿定位与下一步

ICRA：以 C1 为主，C2 做有限范围的扩展，配合严谨对比及真机实验。RSS：若希望形成更强的理论贡献，需要进一步建立动态可行域与势场/阻抗动作之间的一致映射、必要条件或可证明的性质，并验证预测式构型适应的价值。会议录用无法保证。

第一步：精读 FORTE 与 PA-RL 的 Method，核对实际控制律与符号；随后构造最小仿真实验，验证原 PA-RL 是否确实在任务相关的施力能力不足时失败。若无可重复的性能瓶颈，应重新定义问题而非继续堆叠模块。

**限制与状态：** 本文为候选研究方案，尚未验证数学耦合、实验结果及完整创新性；此前 GitHub 连接器未返回两篇 PDF 的正文，需补充完整论文精读。本笔记仅引用可核对的公开参考文献，不包含未验证的实验数据。

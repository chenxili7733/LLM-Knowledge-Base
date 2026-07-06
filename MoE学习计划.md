# MoE 学习计划

如果你说的 MoE 是 **Mixture of Experts**，建议按“概念 -> 论文 -> 代码 -> 训练技巧 -> 工程落地”这条线学习。

## 1. 先补基础

先把下面几块看懂：

- Transformer 基础
- softmax、top-k、路由（routing）
- 稀疏激活、条件计算（conditional computation）
- 负载均衡、训练不稳定问题

如果这些概念不熟，直接看 MoE 论文会比较吃力。

## 2. 先建立直觉

MoE 的核心思想是：

- 不是让所有参数对每个 token 都生效
- 而是让一个“路由器”决定当前输入该交给哪些“专家”
- 这样可以在计算量相对可控的情况下扩大模型容量

可以先把它理解成：

- `router` 负责“分流”
- `experts` 负责“专长化”
- `load balancing` 负责避免少数专家被挤爆、其他专家闲置

## 3. 推荐阅读顺序

按这个顺序学，理解会比较顺：

- 早期经典：
  - Mixture of Experts 基础论文
  - Conditional Computation 相关工作
- 深度学习 MoE：
  - Sparsely-Gated MoE
- 大模型 MoE：
  - Switch Transformer
  - GShard
  - DeepSpeed-MoE
  - Mixtral 这类开源实现思路
- 进阶方向：
  - expert parallelism
  - token routing
  - top-1 / top-2 routing
  - capacity factor
  - auxiliary loss

如果你只想快速入门，优先看：

- **Sparsely-Gated MoE**
- **Switch Transformer**
- 一个开源 MoE 实现

## 4. 学习时重点抓这几个问题

看每篇论文时，重点回答这些问题：

- 路由器怎么选专家？
- 是 top-1 还是 top-2？
- token 是怎么分发和回收的？
- 专家容量不够时怎么办？
- 为什么需要辅助损失？
- MoE 的收益来自参数规模还是计算效率？
- 训练和推理的瓶颈在哪里？

## 5. 最好亲手做一个小实验

建议你自己实现一个小型 MoE 层，哪怕只在 MLP 位置替换：

- 一个 router
- 4 到 8 个 experts
- top-1 routing
- auxiliary load balancing loss

这样你会真正理解：

- 稀疏路由怎么写
- 为什么会有 expert collapse
- 为什么训练会抖
- 为什么通信成本很重要

## 6. 实战学习路线

可以按 4 个阶段推进：

1. **入门**
   - 了解 MoE 的基本定义和动机
   - 搞清楚 dense vs sparse 的区别

2. **论文阅读**
   - 看早期 MoE 和大模型 MoE 代表作
   - 重点提炼路由、负载均衡、通信设计

3. **代码实践**
   - 跑一个开源 MoE 模型或实现
   - 改 routing 方式、expert 数量、capacity factor

4. **工程理解**
   - 分布式训练
   - expert parallel / tensor parallel / data parallel
   - 通信开销和吞吐优化
   - 推理部署成本

## 7. 适合的学习资料类型

你可以搭配三类材料：

- 论文：建立理论框架
- 博客：补直觉
- 代码：理解工程实现

尤其是 MoE，**只看论文不够**，因为工程细节很关键。

## 8. 如果你想高效入门

我建议你这样学：

- 第 1 天：看一篇综述/博客，搞懂 MoE 基本概念
- 第 2-3 天：读 Switch Transformer
- 第 4 天：读一个开源实现
- 第 5-7 天：自己写一个 toy MoE
- 后面：看分布式训练和推理优化

## 9. 学习资料清单

### 基础概念

- [Mixtures of Experts Models](https://arxiv.org/abs/1806.08200)
  - 经典综述，适合建立 MoE 的总框架
- [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432)
  - 早期条件计算思路
- [Learning Factored Representations in a Deep Mixture of Experts](https://arxiv.org/abs/1312.4314)
  - 早期深层 MoE 代表作

### 经典稀疏 MoE

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
  - 现代稀疏 MoE 的关键起点
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
  - 理解大规模训练时 MoE 怎么和分布式系统结合
- [Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)
  - 另一种路由思路

### Transformer MoE 主线

- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
  - 理解 top-1 routing、稳定训练和简化设计
- [GLaM: Efficient Scaling of Language Models with Mixture-of-Experts](https://arxiv.org/abs/2112.06905)
  - 看 MoE 怎么支持更大规模的语言模型
- [Mixture-of-Experts Meets Instruction Tuning: A Winning Combination for Large Language Models](https://arxiv.org/abs/2305.14705)
  - 看 MoE 和 instruction tuning 的配合效果

### 系统和工程

- [DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale](https://arxiv.org/abs/2201.05596)
  - 看工程系统怎么支撑 MoE
- [A Hybrid Tensor-Expert-Data Parallelism Approach to Optimize Mixture-of-Experts Training](https://arxiv.org/abs/2303.06318)
  - 重点是 expert parallel、tensor parallel、data parallel 怎么混合
- [DeepSpeed GitHub](https://github.com/microsoft/DeepSpeed)
  - 官方实现和相关模块

### 前沿和开源路线

- [Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055)
  - 看怎么从 dense checkpoint 继续长出 MoE
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
  - 很好的开源 MoE 案例
- [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)
  - 看完整开源 MoE 的训练和分析
- [OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2402.01739)
  - 适合看开源 MoE 的路线和 routing 分析

## 10. 推荐学习顺序

1. [Mixtures of Experts Models](https://arxiv.org/abs/1806.08200)
2. [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
3. [Switch Transformers](https://arxiv.org/abs/2101.03961)
4. [GShard](https://arxiv.org/abs/2006.16668)
5. [Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)
6. [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596)
7. [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
8. [OLMoE](https://arxiv.org/abs/2409.02060)

## 11. 最有价值的实践任务

- 实现一个最小 MoE 层，支持 `top-1` routing
- 加上 load balancing loss
- 观察每个 expert 的 token 分布
- 把 `top-1` 改成 `top-2`，比较效果和开销
- 试着把一个 dense MLP 替换成 MoE MLP

## 12. 如果你想继续细化

下一步可以继续做两种版本：

1. 两周速成版 MoE 学习计划
2. 按论文阅读顺序排好的详细清单，每篇附阅读重点

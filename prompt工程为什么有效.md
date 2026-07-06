# Prompt 工程为什么有效

## 核心结论

Prompt 工程之所以有效，本质上是因为大模型是条件生成模型。

给定 prompt `c`，模型输出的是：

```math
p_\theta(y \mid c) = \prod_{t=1}^{|y|} p_\theta(y_t \mid c, y_{<t})
```

因此不同 prompt 会改变条件变量 `c`，从而改变输出分布。更进一步，prompt 还会改变模型内部的 hidden states、注意力路由和隐式任务推断过程，所以它不只是“改几个词”，而是在改模型这次运行时执行的计算路径。

---

## 最小数学模型

LLM 的自回归形式是：

```math
p_\theta(x_{1:T}) = \prod_{t=1}^T p_\theta(x_t \mid x_{<t})
```

如果输入是 prompt `c`，那么回答 `y` 的分布就是：

```math
p_\theta(y \mid c) = \prod_{t=1}^{|y|} p_\theta(y_t \mid c, y_{<t})
```

在每一层，prompt 都会影响表示：

```math
h_t^{(L)} = F_\theta(c, y_{<t})
```

最终 logits 和概率是：

```math
z_t = W h_t^{(L)}, \quad p_\theta(y_t \mid c, y_{<t}) = \mathrm{softmax}(z_t)
```

所以更准确的说法是：

- 狭义上，prompt 改变了输出 token 的条件分布
- 广义上，prompt 改变了模型内部执行的“程序”

---

## Few-shot Prompt 的形式化

如果 prompt 里包含示例集：

```math
D = \{(x_1, y_1), \dots, (x_k, y_k)\}
```

对于新输入 `x*`，模型做的是：

```math
p_\theta(y^* \mid D, x^*)
```

争论的核心在于：模型如何利用上下文 `D`。目前最常见的三种解释是：

1. 隐式贝叶斯推断
2. 隐式学习算法或梯度下降
3. 具体 attention 电路机制

这三种并不互斥，更像是不同层次的解释。

---

## 三种主流理论框架

### 1. Bayesian 视角

这类解释认为，模型在上下文中对“当前任务属于哪个潜在函数”做后验推断：

```math
p(f \mid D) \propto p(D \mid f) p(f)
```

然后对新样本预测：

```math
p(y^* \mid x^*, D) = \int p(y^* \mid x^*, f)\, p(f \mid D)\, df
```

直觉上，prompt 中的示例是在帮助模型缩小对任务的后验分布。

代表论文：

- Xie et al., *An Explanation of In-context Learning as Implicit Bayesian Inference*
  - https://arxiv.org/abs/2111.02080

### 2. 隐式学习算法 / 梯度下降视角

这类解释认为，transformer 在前向传播时并不只是“识别任务”，而是在上下文里构造一个临时求解器：

```math
\hat y = g_{\phi(D)}(x^*)
```

其中 `\phi(D)` 是由上下文临时算出来的“隐式参数”。

在线性问题上，已有工作表明 transformer 可以近似实现：

- ridge regression
- least squares
- gradient descent
- 某些情况下接近 Bayesian estimator

相关论文：

- Akyürek et al., *What learning algorithm is in-context learning? Investigations with linear models*
  - https://openreview.net/forum?id=0g0X4H8yN4I
- von Oswald et al., *Transformers Learn In-Context by Gradient Descent*
  - https://proceedings.mlr.press/v202/von-oswald23a.html

这类工作说明，prompt 工程不仅是在“提示”，更像是在给模型提供一次现场学习的数据。

### 3. 机制可解释性 / 电路视角

这类研究关注具体 attention head 如何完成 pattern completion。

典型结果是 induction heads：模型会学会类似下面的模式延续：

```text
[A][B] ... [A] -> [B]
```

也就是说，它会在上下文中找到重复模式，然后复用后面的延续。

相关工作：

- Olsson et al., *In-context Learning and Induction Heads*
  - https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html

这类解释更偏机制层面，说明 prompt 为什么能触发模板跟随、模式复制和局部规则归纳。

---

## Chain-of-Thought 为什么有效

CoT prompt 的关键不只是“让模型多写几句”，而是把答案生成改写成“先生成推理轨迹，再生成最终答案”。

可以写成：

```math
p(a \mid q) = \sum_r p(a, r \mid q)
```

其中 `r` 表示中间推理轨迹。CoT 的作用是把复杂任务分解成更容易预测的中间步骤，从而改变搜索路径。

Self-consistency 则是在多个推理轨迹上做聚合：

```math
p(a \mid q) \approx \sum_r p(a \mid r, q)\, p(r \mid q)
```

相关论文：

- Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*
  - https://openreview.net/forum?id=_VjQlMeSB_J
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*
  - https://openreview.net/forum?id=1PL1NIMMrw&noteId=Xmahv9YzhQX
- Madaan et al., *What Makes Chain-of-Thought Prompting Effective? A Counterfactual Study*
  - https://openreview.net/forum?id=va7nzRsbA4

更保守地说，CoT 并不一定证明模型在做人类式推理，但它确实改变了中间表示和解码轨迹，所以会显著影响输出分布。

---

## 哪些结论比较可信

- `prompt` 会改变输出分布，这一点是定义级别成立的
- few-shot、格式、角色设定、约束条件会显著影响模型行为，这一点经验上很稳
- in-context learning 可以近似某种隐式学习过程，这一点已有较强理论和实验支持
- induction heads 提供了明确的机制证据，说明模型内部确实存在可复用的 pattern completion 电路

---

## 哪些地方要谨慎外推

- 很多严格证明只在 linear regression、合成数据或 attention-only transformer 上成立
- “真实大模型就是贝叶斯机器”并不是已被严格证明的普适结论
- “真实大模型就是在做梯度下降”也更多是有力类比，不是对所有任务都成立的定理
- induction heads 能解释很多 ICL 现象，但不能覆盖全部高级推理行为

更稳妥的表述是：

> 在一些可分析设定下，LLM 的 in-context behavior 可以被 Bayesian inference、优化过程或特定 attention 电路很好近似。

---

## 一句话总结

Prompt 工程有效，是因为大模型不是静态知识库，而是一个条件程序。Prompt 改变上下文表示，触发不同的内部电路或隐式算法，从而改变输出分布。


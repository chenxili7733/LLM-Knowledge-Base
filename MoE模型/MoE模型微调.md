# MoE 模型微调整理笔记

这份笔记整理的是原 HTML 里关于“MoE 模型怎么微调”的全部讨论，重点保留微调策略、负载均衡、代码框架、工具链、以及“哪些参数该训练、哪些参数冻结”的细节。

---

## 1. MoE 微调的总体思路

微调 MoE（Mixture of Experts）模型与微调传统稠密模型在原理上相似，但 MoE 有几个额外敏感点：

- 特殊的路由机制（Router）
- 庞大的参数量，但激活参数量小
- 专家并行带来的通信开销
- 路由容易不稳定
- 专家容易出现“饿死”或塌陷

所以，微调 MoE 时真正需要先想清楚的是：

- 你要不要全量微调
- 你要不要只做 PEFT / LoRA / QLoRA
- 你要不要连 Router 一起调
- 你要不要只做 router-tuning
- 你的算力和显存是否足够支撑专家并行

---

## 2. MoE 的微调策略

### 2.1 全量微调（Full Fine-Tuning）

做法：

- 更新模型的所有参数
- 包括 Attention 层
- 包括 Router（路由层）
- 包括所有 Expert（专家层）

优点：

- 效果通常最好
- 最能拟合下游任务

缺点：

- 显存和算力要求极高
- 前向时虽然只激活部分专家
- 但反向传播时仍然要维护所有专家的梯度和状态

这类方案一般适合：

- 工业级多卡集群
- 对效果要求极高的场景

### 2.2 参数高效微调（PEFT / LoRA / QLoRA）

这是目前最推荐、最常用的方法。

基本思路是：

- 冻结 MoE 模型的大部分参数
- 只在特定层插入少量可训练参数

#### 方案 A：只在 Attention 层加 LoRA

冻结：

- 所有专家网络
- Router 模块

只微调：

- Attention 的 `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`

优点：

- 最省显存
- 完全不触碰专家层
- 训练最稳
- 适合单卡或少量卡

缺点：

- 对专家能力本身改动有限

#### 方案 B：Attention + Expert 层都加 LoRA

如果想让模型适配能力更强，可以：

- 在 Attention 层上加 LoRA
- 在每个专家内部的 MLP 层上也加 LoRA
- 通常同时允许 Router 也可训练

在 Mixtral 这类模型里，专家 MLP 常见模块名可能是：

- `w1`
- `w2`
- `w3`

优点：

- 效果通常比只改 Attention 更好
- 更接近全量微调的表现

缺点：

- 显存占用会随着专家数增加
- 训练更容易不稳定

### 2.3 专家冻结 / 针对性微调

做法可以更细：

- 只微调 Router 和 Attention，完全冻结所有 Expert
- 或者只微调某几个特定专家

这类方案比较小众，但在特定场景有价值，比如：

- 领域迁移
- 希望模型把某些 token 更精准地路由到已有专家

### 2.4 Router-tuning

这是极小化微调：

- 完全冻结所有 Self-Attention
- 冻结所有 Expert
- 只微调 Router 的参数 `W_g`

适用场景：

- 你已经有一个很强的通用 MoE
- 你只想让它更偏向某个领域，例如代码
- 你希望模型重新学会“把 token 分给谁”

直觉上：

- 专家能力基本保留
- 只改路由策略

---

## 3. MoE 微调时常见的两个问题

### 3.1 路由不平衡问题（Routing Instability）

现象是：

- 微调初期，某些专家被过度调用
- 其他专家被“饿死”
- 很多 token 都被丢给一个表现较好的专家
- 最终模型容量退化得像普通 Dense 模型

这在 MoE 里非常常见，尤其是在学习率偏大时。

#### 常见应对方法

##### 调整辅助损失权重

MoE 在预训练时一般会有一个辅助损失（Load Balancing Loss），专门用于让专家负载均衡。

如果微调时专家调用严重不均，就要适当调大这个损失权重。

##### 使用更小的学习率

MoE 微调时的学习率通常要比同体量 Dense 模型更小，原文里给出的经验是：

- 小 2 到 5 倍

原因是：

- Router 参数很小
- 对任务损失极其敏感
- 学习率太大会导致路由剧烈震荡

### 3.2 显存与通信开销

MoE 模型总参数量通常非常大。

在分布式训练里，专家往往会被切到不同 GPU 上，这会导致：

- Expert Parallelism
- GPU 间频繁 All-to-All 通信
- 通信成为严重瓶颈

#### 常见应对方法

- 使用 DeepSpeed ZeRO-3
- 使用 FSDP
- 使用 QLoRA，以 4-bit 或 8-bit 加载基础模型

---

## 4. MoE 的 Loss 怎么算

### 4.1 总损失的组成

MoE 在微调或预训练时，总损失通常由两部分构成：

```math
Total\ Loss = Task\ Loss + \alpha \times Auxiliary\ Loss
```

### 4.2 Task Loss：主任务损失

含义：

- 模型原本要优化的目标
- 如果是语言模型，就是交叉熵损失（Cross-Entropy Loss）

这一部分的计算方式和普通稠密模型完全一样。

### 4.3 Auxiliary Loss：辅助损失 / 负载均衡损失

为什么需要它：

- 如果没有约束，Router 很容易把所有 token 都扔给少数几个专家
- 这样会导致专家“饿死”
- MoE 会退化

#### 辅助损失的直觉

它想同时让两件事尽量平均：

- 每个专家实际接收到的 token 数量
- Router 分配给每个专家的平均概率

常用写法是：

```math
L_{aux} = N \sum_{i=1}^{N} f_i \cdot P_i
```

其中：

- `N` 是专家总数
- `f_i` 是第 `i` 个专家实际被选中的 token 比例
- `P_i` 是第 `i` 个专家的平均路由概率

对话里还特别强调了：

- `f_i` 是实际被选中的比例
- `P_i` 是 softmax 概率的 batch 平均
- softmax 用的是**未经过 Top-K 裁剪的原始门控概率**

### 4.4 Auxiliary Loss 怎么求导

关键困难在于：

- `f_i` 里面包含离散的指示函数 `I(·)`
- Top-K 选择本身不可导

所以实际反向传播时的处理是：

- 把 `f_i` 视为常数
- 梯度只通过可导的 `P_i` 回传

这样：

- `f_i` 负责约束“实际分配”
- `P_i` 负责提供连续可导的梯度通道

这就是为什么 Auxiliary Loss 能一边做均衡约束，一边还能顺利回传到 Router 的参数。

### 4.5 α 应该多大

辅助损失的权重 `α` 一般非常小，常见范围：

- `0.01`
- `0.001`

原因是：

- 它只是辅助项
- 不能为了平均分配而严重损害主任务效果

如果 `α` 过大，模型为了均衡会被强迫把 token 分给不合适的专家，主 Loss 会变差。

---

## 5. 路由网络和专家网络在 Loss 里的贡献一样吗

答案是不一样。

它们的角色完全不同。

### 5.1 从主任务 Loss 的梯度看

MoE 的输出是专家输出的加权求和：

```math
Y = \sum_i W_i \cdot Expert_i(X)
```

因此：

- 专家网络会直接接收到梯度
- 没有被激活的专家，在当前 step 里拿不到 Task Loss 梯度
- Router 也会收到梯度，学习“哪些 token 分给哪些专家能让主 Loss 更低”

结论：

- 主任务上，两者目标一致
- 但职责不同
- 专家负责建模
- Router 负责分发

### 5.2 从辅助损失的控制看

`α` 是控制辅助损失贡献的超参数。

一般来说：

- 辅助损失数值占比通常很小，可能 `< 1%`
- 但它对 MoE 的结构稳定性非常关键

如果没有辅助损失，MoE 很容易塌陷。

---

## 6. 一个大模型里有很多层 MoE 吗

### 6.1 不是每一层都一定是 MoE

在标准稀疏 MoE 模型里，很多层确实是：

- Attention + Router + Experts

但也存在混合层设计（Hybrid MoE），例如：

- 一层 Dense
- 一层 MoE
- 再一层 Dense

这样做是为了在效果和计算效率之间折中。

### 6.2 不同层的 Router / Experts 共享吗

不共享。

每一层都有自己独立的 Router 和 Experts。

原因是：

- 低层学低阶特征
- 高层学高阶特征
- 不同层的路由标准不一样

如果共享参数，模型就失去了层级递进学习的能力。

### 6.3 Expert 的参数量为什么会这么大

因为每一层里有多个独立专家。

例如：

- 32 层
- 每层 8 个专家

那么总共就是：

- 32 × 8 = 256 个独立专家网络

这就是 MoE 总参数量会非常庞大的重要原因。

---

## 7. 路由网络和专家网络的结构是什么

### 7.1 Expert 是 FFN / MLP

专家网络本质上就是 FFN。

主流 LLM 里常用的是 SwiGLU 形式。

对话里的表述是：

- 多个结构完全一样的 FFN 块并排放着
- 它们唯一的区别是训练后参数不同
- 于是各自分化成不同领域的专家

### 7.2 Router 不是 FFN，而是很小的线性投影层

Router 的结构非常简单：

- 一个没有 bias 的线性层
- 后面接 Softmax
- 再接 Top-K 稀疏化

输入维度通常是：

- `hidden_dim`，比如 4096

Router 权重矩阵形状大概是：

- `[hidden_dim, num_experts]`

例如：

- `[4096, 8]`

这说明 Router 只是把一个高维 token 向量投影到“专家得分空间”里。

### 7.3 Router 的参数量为什么微不足道

因为它太小了。

例如一个 4096 × 8 的矩阵只有 32768 个参数。

相对于动辄上亿参数的专家 FFN 来说，这几乎可以忽略。

所以 Router 计算速度非常快。

---

## 8. 微调时到底改哪些参数

### 8.1 并不是必须微调所有参数

这要看：

- 算力预算
- 应用场景
- 效果要求

### 8.2 主流策略一：全量微调

更新：

- Self-Attention
- Router 线性层
- 所有专家参数

特点：

- 效果最好
- 但显存开销极高
- 往往需要 DeepSpeed ZeRO-3 或 Megatron 专家并行

### 8.3 主流策略二：PEFT / LoRA

这是最主流的方案。

#### 仅 Attention LoRA

更新：

- Attention 的 Q/K/V/O

冻结：

- Router
- 所有 Experts

适合：

- 算力非常有限
- 单卡或轻量多卡

#### Attention + Expert LoRA

更新：

- Attention 层
- 每个专家内部的 MLP 层
- 通常也开放 Router 参数

适合：

- 想要更好的效果
- 又不想承担全量微调的代价

### 8.4 主流策略三：只微调 Router

更新：

- Router 的参数 `W_g`

冻结：

- Self-Attention
- 所有 Expert

适合：

- 领域迁移
- 想把同一个基础 MoE 模型路由到更合适的专家上

---

## 9. 微调建议总结

原文给出的建议可以直接整理成下面这样：

- 如果算力极其有限：用 4-bit 量化 + 只做 Attention 层 LoRA
- 如果有一定多卡资源：Attention 和 Expert 都加 LoRA，并放开 Router
- 如果有工业级集群：可以考虑全量微调，但要配合更小学习率和更强的路由平衡约束

同时要记住：

- 微调时务必监控路由分布
- 如果发现某些专家不再被激活，要立刻降低学习率或者调大路由平衡损失

---

## 10. 实战步骤：Hugging Face + DeepSpeed + LoRA

### 10.1 适用工具

原文给出的推荐组合是：

- Hugging Face
- DeepSpeed
- LoRA / QLoRA

对于 Mixtral 8x7B，推荐使用：

- TRL（Transformer Reinforcement Learning）
- 或 Hugging Face 的 `SFTTrainer`

### 10.2 环境准备

安装依赖：

```bash
pip install transformers datasets accelerate peft trl bitsandbytes deepspeed
```

### 10.3 LoRA 配置关键点

如果只改 Attention：

```python
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
```

如果想改整个模型，包括专家：

```python
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"]
```

这里：

- `w1/w2/w3` 是 Mixtral 专家内部的 MLP 层

### 10.4 核心微调代码框架

下面是整理后的代码框架，保留了原文思路：

```python
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

model_id = "mistralai/Mixtral-8x7B-v0.1"

# 1. 量化配置（QLoRA）用于降低显存
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# 2. 加载模型
# MoE 模型很大，通常需要 device_map="auto" 或配合 DeepSpeed
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    # 如果使用 DeepSpeed ZeRO-3，则设为 None 并通过 DeepSpeed 管理
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# 3. 准备 K-bit 训练并配置 LoRA
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    # 也可以加入专家层
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)

# 4. 训练参数设置
# 强调：学习率要低，开启梯度检查点
training_args = TrainingArguments(
    output_dir="./moe_finetuned",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,  # MoE 建议使用较小的学习率
    bf16=True,
    logging_steps=10,
    warmup_ratio=0.03,
    gradient_checkpointing=True,  # 必须开启，用时间换空间
    lr_scheduler_type="cosine",
)

# 5. 使用 SFTTrainer 开始微调
dataset = load_dataset("your_dataset", split="train")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=training_args,
)

trainer.train()
```

### 10.5 这段代码的关键点

- 4-bit 量化降低显存占用
- `device_map="auto"` 方便单机多卡或显存受限场景
- `prepare_model_for_kbit_training` 是 QLoRA 常规步骤
- LoRA 先挂在 Attention 层最稳
- MoE 建议较小学习率
- 开启 `gradient_checkpointing` 用时间换空间

---

## 11. 推荐的开源工具链

### 11.1 LLaMA-Factory

原文里是高度推荐的。

优点：

- 中文支持很好
- WebUI 友好
- 对 Mixtral、DeepSeek 等 MoE 模型支持好

特点：

- 内置 ZeRO-3 + QLoRA
- 配置文件修改后可以直接一键微调 MoE

### 11.2 Megatron-LM / Megatron-DeepSpeed

适合：

- 大厂
- 超大规模集群

特点：

- 支持专家并行（Expert Parallelism）
- 可以把不同专家切到不同节点
- 千亿级 MoE 全量微调常用

### 11.3 Axolotl

优点：

- 国外很流行
- Hugging Face 生态支持好

特点：

- 对 Mixtral 8x7B 的多卡 FSDP / DeepSpeed 配置成熟

---

## 12. 最后总结成一句话

如果把原文观点压成一句面试回答，可以这样说：

- MoE 微调优先考虑参数高效方案，最稳的是只调 Attention 的 LoRA/QLoRA，进阶时可同时开放 Expert 和 Router；训练时必须关注路由平衡、学习率和辅助损失，否则很容易出现专家塌陷或路由不稳定。

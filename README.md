# Transformer 情感分类：从数学原理到可运行实现

这个仓库用一个小型、可读的 PyTorch Transformer 解释文本情感分类的完整计算路径。代码没有直接调用 `nn.TransformerEncoder`，而是显式写出位置编码、多头注意力、归一化、SwiGLU、残差连接和分类池化，方便逐层追踪张量形状与梯度。

当前版本采用：

```text
Token IDs
  → Embedding × √d_model
  → prepend learned [CLS]
  → sinusoidal positional encoding
  → N × [Pre-RMSNorm Attention + Pre-RMSNorm SwiGLU]
  → final RMSNorm
  → [CLS] pooling + masked mean pooling
  → SiLU classification head
  → raw logits
```

这里的“现代”并不表示旧方法错误。Post-LN、ReLU、LayerNorm 都在特定历史条件下非常成功；本 README 的重点是解释它们解决了什么问题、后来又为什么出现 Pre-LN、RMSNorm、GELU 和 SwiGLU。

> 本项目目前提供模型与随机数据 smoke test，不包含真实 tokenizer、词表和情感数据集。随机标签只能验证计算图，不能证明情感分类准确率。

## 1. 快速运行

要求 Python 3.10+ 和 PyTorch 2.3+：

```bash
python -m pip install -r requirements.txt
python transformer_classifier.py
```

默认主配置为 6 层、`d_model=512`。直接运行脚本时会改用一个更小的 2 层配置，以快速验证：

- padding mask 能否正确广播；
- `[CLS]` 与 masked mean pooling 的形状是否正确；
- 前向传播、反向传播、AdamW、warmup 和 cosine decay 能否连通。

## 2. 为什么这样设计情感分类器

情感并不总由一个关键词决定。“非常精彩”主要依赖局部词语，而“我本来很期待，但看完只觉得浪费时间”需要模型综合转折、否定和长距离上下文。因此分类器同时使用两种摘要：

$$
h_{\mathrm{cls}} = H_{:,0,:}
$$

$$
h_{\mathrm{mean}}
=
\frac{\sum_{i=1}^{L}m_iH_i}
     {\max\left(1,\sum_{i=1}^{L}m_i\right)}
$$

其中 $m_i\in\{0,1\}$ 是 padding mask。最后拼接：

$$
h_{\mathrm{pool}}
=
[h_{\mathrm{cls}};h_{\mathrm{mean}}]
$$

`[CLS]` 可以在多层注意力中学习收集全局证据；masked mean 则保留分散在各个真实 token 上的平均信号。原代码直接读取 `x[:, 0, :]`，却没有真正加入 `[CLS]`，因此第一个普通词被误当成全局摘要。新版显式定义可学习的 `cls_token`，并为它补上一位位置编码和始终有效的 mask。

模型返回 logits，而不是概率：

$$
z = W_2\operatorname{SiLU}(W_1h_{\mathrm{pool}}+b_1)+b_2
$$

`CrossEntropyLoss` 会在内部完成 `log_softmax`。二分类且标签互斥时，不应在模型内额外调用 Sigmoid；只有多标签分类才通常使用逐类 Sigmoid 与 `BCEWithLogitsLoss`。

## 3. Transformer Block：从 Post-LN 到 Pre-RMSNorm

### 3.1 三种容易混淆的概念

归一化讨论包含两个相互独立的问题：

1. **放在哪里**：Post-Norm 还是 Pre-Norm；
2. **怎么算**：LayerNorm 还是 RMSNorm。

因此 `Pre-RMSNorm` 表示“归一化位于子层之前，并且归一化公式采用 RMSNorm”。它不是与 Pre-LN 完全平行的第三种位置，而是“位置选择 + 归一化算子”的组合。

### 3.2 Post-LN：原始 Transformer 的选择

设 $F_l$ 是第 $l$ 层的注意力或 FFN，Post-LN 写作：

$$
x_{l+1}
=
\operatorname{LN}\left(x_l+F_l(x_l)\right)
$$

对应顺序：

```text
x → sublayer → dropout → residual add → LayerNorm
```

2017 年原始 Transformer 使用 Post-LN。当时主要目标是用 6 层左右的编码器—解码器完成机器翻译，而不是训练今天这种几十层、数十亿参数的语言模型。Post-LN 的前向直觉很自然：每次残差相加后立即重新控制均值和方差，使下一层总能看到尺度稳定的表示。

它的困难主要发生在深层优化。其局部雅可比可写成：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=
J_{\mathrm{LN}}
\left(I+J_{F_l}\right)
$$

即使残差分支提供了单位矩阵 $I$，反向信号仍要经过外侧的 $J_{\mathrm{LN}}$。Xiong 等人的均值场分析指出，Post-LN 在初始化时靠近输出层的梯度可能较大，解释了为什么原始训练配方依赖学习率 warmup。这里不应简单写成“Post-LN 必然梯度消失或爆炸”；准确说法是它对深度、初始化、学习率和 warmup 更敏感。

### 3.3 Pre-LN：把归一化移入残差分支

Pre-LN 写作：

$$
x_{l+1}
=
x_l+F_l\left(\operatorname{LN}(x_l)\right)
$$

对应顺序：

```text
x → LayerNorm → sublayer → dropout → residual add
```

其局部雅可比为：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=
I
+
J_{F_l}J_{\mathrm{LN}}
$$

单位路径不再被归一化包在外面，因此梯度拥有一条更直接的恒等通道。这通常让深层训练更稳定、超参数更宽容，并减弱对长 warmup 的依赖。

但“更直接”不等于“梯度完美无损”。总雅可比仍是多个 $I+J_l$ 的乘积，注意力、FFN、dropout、参数尺度和损失函数仍会影响梯度。Pre-LN 也不一定在所有任务上取得更好的最终精度；它最明确的优势是**优化稳定性**。

还需要纠正一个常见的历史误解：原始 BERT 使用的是 Post-LN，而 GPT-2 把 LayerNorm 移到每个子块输入端，采用了 Pre-LN 风格。不能把 GPT、BERT、LLaMA 全部笼统称为同一种归一化布局。

### 3.4 LayerNorm 与 RMSNorm

对一个 token 的特征向量 $x\in\mathbb{R}^d$，LayerNorm 为：

$$
\mu=\frac{1}{d}\sum_{i=1}^{d}x_i,
\qquad
\sigma^2=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
$$

$$
\operatorname{LN}(x)
=
\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\beta
$$

它同时完成重新中心化和重新缩放。

RMSNorm 去掉均值减法，只控制向量的均方根尺度：

$$
\operatorname{RMS}(x)
=
\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}
$$

$$
\operatorname{RMSNorm}(x)
=
\gamma\odot\frac{x}{\operatorname{RMS}(x)}
$$

RMSNorm 的假设是：许多深层网络真正需要的是对尺度的控制，而不一定需要每层都强制均值为零。它少计算均值和偏置，结构更简单，已被多种现代语言模型采用。但这仍然是经验与工程折中，不应理解为 RMSNorm 在每个数据集上都严格优于 LayerNorm。

### 3.5 为什么本项目选择 Pre-RMSNorm

| 结构 | 主要优点 | 主要代价 | 适合本项目吗 |
| --- | --- | --- | --- |
| Post-LayerNorm | 每个 block 输出立即标准化；历史基线清晰 | 深层训练更依赖初始化与 warmup | 可用，但不是本实现首选 |
| Pre-LayerNorm | 恒等残差路径更直接；训练稳定 | 表示尺度会沿残差流累积；最终通常要再归一化 | 很适合 |
| Pre-RMSNorm | 保留 Pre-Norm 稳定性；计算更简单 | 不做均值中心化 | **当前选择** |
| DeepNorm 等改进 | 尝试兼顾深层 Post-LN 的稳定性和表示质量 | 配方更复杂，超出入门代码目标 | 适合超深模型研究 |

当前 block 的两步是：

$$
h_l
=
x_l
+
\operatorname{Dropout}
\left(
\operatorname{Attention}
\left(\operatorname{RMSNorm}(x_l)\right)
\right)
$$

$$
x_{l+1}
=
h_l
+
\operatorname{Dropout}
\left(
\operatorname{SwiGLU}
\left(\operatorname{RMSNorm}(h_l)\right)
\right)
$$

两个 RMSNorm 不共享参数，因为注意力和 FFN 接收的特征分布、学习目标不同。编码器堆叠完成后再使用一次 `final_norm`，将累积的残差流整理到稳定尺度后再池化。

## 4. 激活函数的发展：Sigmoid、ReLU、GELU 与 SwiGLU

下图左侧比较函数值，右侧比较导数。导数直接决定反向传播时局部梯度被放大、保留还是衰减。

![Sigmoid、ReLU、GELU 与 SiLU 的函数及导数](assets/activation_functions.svg)

图可以通过以下命令重新生成：

```bash
python scripts/generate_activation_plot.py
```

### 4.1 Sigmoid：适合概率和门，不适合反复堆叠的隐藏层

$$
\sigma(x)=\frac{1}{1+e^{-x}},
\qquad
\sigma'(x)=\sigma(x)\left(1-\sigma(x)\right)
$$

Sigmoid 把输出限制在 $(0,1)$。这是表示概率和门控比例的优点，却是深层隐藏层的缺点：当 $|x|$ 很大时，曲线趋于水平，$\sigma'(x)\to0$，多层链式乘法容易让梯度消失。

对于情感二分类，本模型仍不直接使用 Sigmoid，因为两个标签互斥，`CrossEntropyLoss` 需要两个原始 logits。若任务改成“同一句话可以同时包含喜悦、讽刺和愤怒”的多标签问题，才更适合逐类 Sigmoid。

### 4.2 ReLU：正半轴不饱和，但负半轴被硬截断

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

$$
\operatorname{ReLU}'(x)
=
\begin{cases}
0,&x<0\\
1,&x>0
\end{cases}
$$

ReLU 的历史贡献非常重要：正值越大，输出仍线性增长，正半轴导数恒为 1，避免了 Sigmoid/Tanh 的正向饱和；同时计算只需比较和截断。

它的代价是所有负值都映射为 0。例如 $-0.1$、$-2$ 和 $-100$ 在激活后无法区分，而且负半轴局部梯度为 0。这个“硬开关”有利于产生稀疏特征，但可能造成 dying ReLU。负值本身并不是坏信息；在隐藏向量中，它常代表某个语义方向的反证或抑制。

### 4.3 GELU：根据数值大小进行平滑软门控

$$
\operatorname{GELU}(x)=x\Phi(x)
$$

其中 $\Phi(x)$ 是标准正态分布的累积分布函数。ReLU 相当于依据符号做硬门控 $x\mathbf{1}_{x>0}$；GELU 则根据输入大小决定保留比例。

当 $x\to+\infty$ 时，$\Phi(x)\to1$，所以 GELU 渐近于 $x$，不会像 Sigmoid 那样把强正特征压到上限。当 $x<0$ 时，它允许一小部分负信号通过。需要注意：GELU 是非单调函数，其导数并非在全实数域都大于 0；旧 README 中“GELU 导数始终为正”的说法是不正确的。

GELU 对 Transformer 很有效，BERT 等模型推动了它在 NLP 中的普及。但“GELU 一定强于 ReLU”仍然过于绝对，结果依赖任务、模型规模和训练配方。

### 4.4 SiLU/Swish：输入为自己生成连续门控

$$
\operatorname{SiLU}(x)
=
x\sigma(x)
$$

SiLU 通常也称作参数固定为 1 的 Swish。它与 GELU 形状相近：正半轴渐近于线性，负半轴允许小幅信息通过，并且在零点附近光滑。

单独的 SiLU 仍然是“一条支路自己控制自己”。SwiGLU 则把内容和门控拆成两条可学习投影：

$$
g=W_{gate}x,
\qquad
u=W_{up}x
$$

$$
\operatorname{SwiGLU}(x)
=
W_{down}
\left[
\operatorname{SiLU}(g)\odot u
\right]
$$

`up_proj` 生成候选内容，`gate_proj` 根据同一个 token 的上下文表示决定每一维应该通过多少。它比普通

$$
W_2\operatorname{GELU}(W_1x)
$$

多一个投影矩阵，因此门控更灵活，但参数和计算也更多。

### 4.5 为什么本项目在 FFN 中选择 SwiGLU

情感判断经常依赖条件性特征。例如“好”通常是正向信号，但在“好一个浪费时间的晚上”中可能是反讽。门控 FFN 可以让内容分支提出候选语义，让 gate 分支结合当前隐藏状态决定是否通过。

为公平比较参数量，经典两矩阵 FFN 若使用 $d_{ff}=4d$，主要参数量约为：

$$
2d\cdot4d=8d^2
$$

SwiGLU 有三个主要矩阵。令其隐藏维度约为 $\frac{8}{3}d$：

$$
3d\cdot\frac{8}{3}d=8d^2
$$

因此代码在 $d=512$ 时使用 `d_ff=1408`，它是接近 $8d/3\approx1365.3$ 的 64 倍数。若仍把 SwiGLU 设为 2048，就会比原来的 GELU FFN 增加约 50% 的主要矩阵参数，性能提升将无法公平归因于激活结构。

分类头使用 `nn.SiLU()`，因为这里只需要一个轻量的平滑非线性，不需要再增加两路门控投影。

## 5. 多头注意力实现中的现代化改动

输入形状为 $(B,L,D)$。合并后的 QKV 投影为：

$$
[Q;K;V]=XW_{qkv}
$$

然后重排为：

$$
Q,K,V\in\mathbb{R}^{B\times H\times L\times D_h},
\qquad
D_h=\frac{D}{H}
$$

注意力仍然遵循：

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\top}{\sqrt{D_h}}+M
\right)V
$$

新版使用 `torch.nn.functional.scaled_dot_product_attention`。在支持的硬件和数据类型上，PyTorch 可以自动选择融合或内存高效内核；否则仍有数学等价的回退实现。相比手写 `scores → masked_fill → softmax → matmul`，SDPA 更容易获得数值稳定性和现代加速路径。

Padding mask 从 $(B,L)$ 扩展为 $(B,1,1,L)$，其中 `True` 表示该 key 可以被关注。学习到的 `[CLS]` 永远有效，因此即使某条异常样本全部由 padding 构成，注意力也至少存在一个合法 key。

## 6. 初始化、残差尺度与优化器

所有线性层和 embedding 使用均值 0、标准差 0.02 的正态初始化。每个 block 中把信息写回残差流的两个输出矩阵使用更小的标准差：

$$
\sigma_{residual}
=
\frac{0.02}{\sqrt{2N}}
$$

其中 $N$ 是层数，$2N$ 来自每层注意力和 FFN 两条残差分支。它不是训练稳定性的唯一正确方法，而是一种简单的深度感知初始化，用来减缓多层残差相加时的方差累积。

AdamW 的简化更新形式为：

$$
\theta_{t+1}
=
\theta_t
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
-\eta_t\lambda\theta_t
$$

“解耦”指权重衰减不先混入自适应梯度统计，而是作为独立收缩步骤。它不等于 AdamW 在所有任务上永远优于 Adam，也不等于 warmup 的作用是“让模型无正则化自由生长”。Warmup 更稳妥的解释是：在参数、激活以及 Adam 矩估计尚未稳定的训练早期，限制有效更新步长。

代码只对矩阵权重施加 weight decay，不对 bias、RMSNorm scale 以及一维参数衰减。这是常用配方，不是不可违反的定律。

学习率倍率为：

$$
s(t)
=
\begin{cases}
\frac{t}{W},&0\le t<W\\[6pt]
\frac{1}{2}
\left[
1+\cos\left(
\pi\frac{t-W}{T-W}
\right)
\right],&W\le t\le T
\end{cases}
$$

这里使用 `LambdaLR` 实现线性 warmup 加单次半余弦衰减。`CosineAnnealingLR` 本身不提供热重启；需要重启时应使用 `CosineAnnealingWarmRestarts`。旧 README 将这两个类混淆了。

## 7. 张量形状总览

设 batch 为 $B$，原始文本长度为 $L$，隐藏维度为 $D$，注意力头数为 $H$：

| 阶段 | 形状 |
| --- | --- |
| `input_ids` | $(B,L)$ |
| token embedding | $(B,L,D)$ |
| prepend `[CLS]` | $(B,L+1,D)$ |
| Q/K/V | $(B,H,L+1,D/H)$ |
| encoder output | $(B,L+1,D)$ |
| CLS pooling | $(B,D)$ |
| masked mean pooling | $(B,D)$ |
| concatenated pooling | $(B,2D)$ |
| logits | $(B,C)$ |

其中 $C$ 是情感类别数。所有 padding token 都可拥有中间隐藏状态，但不能作为注意力 key，也不会进入 masked mean。这样既保持批处理的规则形状，又避免 padding 污染句子表示。

## 8. 从 smoke test 走向真实情感分类

接入真实任务还需要：

1. 用同一个 tokenizer 构造训练集、验证集和推理输入；
2. 固定 `PAD=0`，保证真实 token ID 不与 padding 冲突；
3. 只在训练集建立词表，或使用固定的子词 tokenizer；
4. 按长度截断和 padding 到 `max_seq_len`；
5. 用 macro-F1、accuracy、混淆矩阵共同评价，类别不平衡时不要只看 accuracy；
6. 训练时保存验证集指标最佳的 checkpoint，而不是默认最后一个 epoch 最好。

从零训练 6 层 Transformer 需要足够的数据。若真实数据集较小，预训练编码器微调通常比从零训练更有效。本仓库的价值主要是把每个组件的数学与工程联系展示出来，而不是声称随机初始化模型可以自动达到 SOTA。

## 9. 代码中被修正的重要误区

- Pre-LN 改善恒等梯度路径，但不能保证梯度“完美无损”。
- 原始 BERT 是 Post-LN；不能把所有现代模型都归入 Pre-LN。
- GELU 的导数并非在整个实数域恒为正。
- GELU 在 $x=-2$ 时约为 $-0.0455$，不是 $-0.15$。
- 负激活不天然等于“反向投票”，它只是隐藏空间中的有符号坐标；语义由训练共同决定。
- 多头并不保证每个头自动学习完全不同的职责，也不存在必然的“头间一致性正则项”。
- `CosineAnnealingLR` 不会自动热重启。
- AdamW 的 weight decay 是与自适应梯度更新解耦，而不是“真正 L2、Adam 假 L2”的简单二分。
- `.item()` 在 autocast 区域并非禁止，只是可能触发 CPU/GPU 同步，不应在高频内循环滥用。
- Dummy data 只能验证代码运行，不能证明模型具有情感理解能力。

## 10. 参考文献

1. Vaswani, A. et al. (2017). [Attention Is All You Need](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html).
2. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450).
3. Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html).
4. Zhang, B., & Sennrich, R. (2019). [Root Mean Square Layer Normalization](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html).
5. Devlin, J. et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).
6. Radford, A. et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
7. Hendrycks, D., & Gimpel, K. (2016). [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415).
8. Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for Activation Functions](https://arxiv.org/abs/1710.05941).
9. Shazeer, N. (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
10. Wang, H. et al. (2022). [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555).


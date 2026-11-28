# transformer_emotional_analysis

## 近期学习了transformer的一些构造，刚好未来可能会用到情感分类的功能，所以我这次制作一个详细地代码和readme解释，以供未来使用。

> **推荐阅读方式**：GitHub README 的数学公式在不同客户端、列表嵌套和复制粘贴时可能显示不一致。完整笔记另提供排版固定的 [PDF 版本](output/pdf/transformer_emotional_analysis_notes.pdf)，适合系统阅读、打印和复习；README 继续保留，方便浏览代码时快速查阅。

## 一、import板块

---

### 1. `import torch`
- **功能**：PyTorch 的**根引擎**。负责张量（Tensor）的数学运算、自动求导（Autograd）、GPU/CPU设备管理以及随机数种子。
- **标准用法**：所有数据（输入、标签、权重）都以 `torch.Tensor` 形式存在。
- ⚠️ **重要注意事项**：
  - **设备陷阱**：张量默认在CPU上。`torch.cuda.is_available()` 必须显式检查，否则在无GPU机器上强行`.cuda()`会报错。
  - **全局种子**：调用 `torch.manual_seed(42)` 只能固定CPU和主GPU，多卡训练还需额外设置 `torch.cuda.manual_seed_all(42)`，否则不同卡上的Dropout顺序不同，导致结果不可复现。

---

### 2. `import torch.nn as nn`
- **功能**：**神经网络工具箱**。包含所有预定义的层（`Linear`、`Embedding`、`LayerNorm`、`Dropout`）以及容器基类 `Module`。你写的所有模型类必须继承 `nn.Module`。
- **标准用法**：在 `__init__` 中实例化层（如 `self.linear = nn.Linear(...)`）。
- ⚠️ **重要注意事项**：
  - **默认初始化陷阱**：`nn.Linear` 默认使用 `Kaiming Uniform` 初始化（针对ReLU设计），但Transformer更适合 **Xavier（Glorot）初始化**。如果不手动重写初始化（如我在代码中做的 `nn.init.xavier_uniform_`），深层Transformer极容易出现梯度消失。
  - **`nn.ModuleList` vs Python列表**：如果你把子层放进普通Python列表（`[layer1, layer2]`），PyTorch不会注册这些参数，导致梯度无法更新！必须用 `nn.ModuleList` 或 `nn.Sequential` 包裹。

---

### 3. `import torch.nn.functional as F`
- **功能**：**函数式接口**。提供无状态（无参）的函数，如激活函数（`relu`, `gelu`）、池化（`max_pool2d`）、损失函数（`cross_entropy`）和注意力中的 `softmax`。
- **标准用法**：`x = F.gelu(x)` 或 `loss = F.cross_entropy(logits, labels)`。
- ⚠️ **重要注意事项**：
  - **与 `nn` 的区别**：`nn.ReLU()` 是有状态的层（包含 `inplace` 参数），而 `F.relu` 是无状态的纯函数。在 `forward` 中调用 `F.gelu` 更轻量，适合只计算不存储参数的操作。
  - **致命陷阱**：切勿在 `F.dropout` 中忘记设置 `training=self.training`！否则模型在 `eval()` 模式下依然会进行Dropout，导致验证集结果随机波动。而 `nn.Dropout` 会自动识别 `model.train()`/`eval()` 状态，更安全。

---

### 4. `import math`
- **功能**：Python 标准数学库。提供常数（`pi`, `e`）和基础函数（`sqrt`, `cos`, `exp`, `log`）。
- **标准用法**：**位置编码（Positional Encoding）** 中的 `math.log(10000.0)` 和 `math.sqrt(self.d_k)`。
- ⚠️ **重要注意事项**：
  - **张量与标量的混用**：`math.sqrt` 只能处理Python标量（`int`/`float`）。如果你传入 `torch.Tensor`，会报类型错误。务必确保传入的是整数（如 `self.d_k`）。
  - **性能**：`math` 函数在CPU上计算标量极快，但如果你要在GPU上做大量向量化运算，请改用 `torch.sqrt`，因为 `math` 无法利用GPU并行。

---

### 5. `import copy`
- **功能**：Python 标准库。用于对象的**深拷贝（`deepcopy`）**和浅拷贝（`copy`）。
- **标准用法**：在Transformer中，如果你想要6个参数**不共享**的编码器层，通常用 `copy.deepcopy(block)` 克隆。
- ⚠️ **重要注意事项**：
  - **深拷贝之坑**：`copy.deepcopy(model)` 会递归复制所有参数和张量，极其消耗内存且耗时。在训练大模型时几乎禁止使用。如果只是想共享架构配置，用 `copy.deepcopy` 拷贝 `Config` 类即可。
  - **替代方案**：更推荐用 `nn.ModuleList([TransformerBlock() for _ in range(n_layers)])` 生成新实例，而不是深拷贝已有实例。

---

### 6. `from torch.optim import AdamW`
- **功能**：引入 **AdamW 优化器**。这是Adam算法的修正版，将**权重衰减（Weight Decay）**与损失函数解耦，实现了真正的L2正则化。
- **标准用法**：`optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)`。
- ⚠️ **重要注意事项（重点！）**：
  - **Adam vs AdamW**：老版Adam的 `weight_decay` 会直接加在梯度上，随学习率缩放，导致大学习率时正则失效。**AdamW 永远比 Adam 泛化好**，NLP领域绝不用Adam。
  - **参数分组**：可以传入字典列表，对 `bias` 和 `LayerNorm` 层的参数**禁用权重衰减**（因为这些层不需要正则化），标准做法是 `[{'params': no_decay}, {'params': decay, 'weight_decay': 0.01}]`。不这样做，小模型容易欠拟合。

#### 数学协同效应：AdamW 更新公式与学习率调度的深度耦合

为什么学习率调度在 Transformer 中如此生死攸关？其数学本质取决于 **AdamW 的更新公式**：

```math
\theta_{t+1} = \theta_t - \eta_t \cdot \frac{m_t}{\sqrt{v_t} + \epsilon} - \eta_t \cdot \lambda \cdot \theta_t
```

为了彻底理解这个公式，我们需要把它拆解为三个物理含义明确的层次：

**第一层：自适应梯度项（$ \eta_t \cdot \frac{m_t}{\sqrt{v_t} + \epsilon} $）**  
- $ m_t $ 是梯度的**一阶矩（带方向的动量）**，负责累积历史梯度的加权平均，决定参数更新的方向。  
- $ v_t $ 是梯度的**二阶矩（未中心化的方差）**，负责估计历史梯度各维度的幅度大小。在 Transformer 的深层网络中，不同层的梯度方差可能相差数个数量级（例如，Embedding 层梯度极稀疏，而 Attention 输出层梯度极密集）。  
- $ \frac{m_t}{\sqrt{v_t}} $ 本质上是对每个参数维度进行**自适应缩放**：梯度变化剧烈的维度除以更大的 $ \sqrt{v_t} $，从而压低步长；梯度平稳的维度则获得更大的有效步长。如果没有这一项，Transformer 根本无法收敛。

**第二层：解耦的权重衰减项（即为正则项）（$ \eta_t \cdot \lambda \cdot \theta_t $）**  
- 注意观察，这里的 **权重衰减（Weight Decay）项直接被当前学习率 $ \eta_t $ 线性缩放**。这正是 AdamW 与老版 Adam 在数学上的根本分野。  
- 在老版 Adam 中，权重衰减项 $ \lambda \cdot \theta_t $ **不乘以 $ \eta_t $**，而是直接加在梯度上。当学习率 $ \eta_t $ 较大时，梯度项占主导，正则项几乎失效；当学习率较小时，正则项又突然过强，导致训练不稳定。AdamW 通过强制乘上 $ \eta_t $，使得正则化强度与学习率同频共振，实现了真正的解耦。

**第三层：预热阶段（$ \eta_t $ 极小时）的协同效应**  
- 在预热初期，$ \eta_t $ 从 0 逐渐爬升到基准值。此时，**权重衰减项 $ \eta_t \cdot \lambda \cdot \theta_t $ 几乎可以忽略不计**（因为 $ \eta_t \to 0 $）。  
- 这带来了一个极其重要的数学后果：模型在初期处于**“无正则化自由生长”**状态。此时二阶矩 $ v_t $ 的估计还不准确（早期样本方差极大），如果强行施加 L2 正则化，会把初始权重向零拉拽，干扰 $ v_t $ 的统计积累。预热阶段屏蔽掉衰减项，正好给了方差估计一个纯净的“缓冲期”，防止梯度爆炸。

**第四层：余弦衰减末期（$ \eta_t \to 0 $）的精细打磨**  
- 当训练步入余弦衰减的末端，$ \eta_t $ 无限趋近于 0。此时 **权重衰减项 $ \eta_t \cdot \lambda \cdot \theta_t $ 也同步趋近于 0**。  
- 这意味着模型在最后阶段执行的实际上是 **纯梯度下降（SGD-like）微调**，而不是 L2 正则化。L2 正则化的本质是把参数向零压缩（拉普拉斯先验），这会抹除模型在训练中后期学到的高频细节特征（例如注意力矩阵中的尖锐分布）。取消衰减项后，参数可以自由停留在损失平面上的**平坦极小值（Flat Minima）**深处，而不被正则项拖拽回原点。数学上等价于对模型参数进行了“精细打磨”，保留了它学到的所有高频细节，这对提升验证集准确率有 0.3%~1% 的数学增益。

综上所述，预热和余弦衰减分别通过极端放大和极端压制 $ \eta_t $，间接控制了权重衰减项的有效强度。这种耦合关系构成了 Transformer 训练中无可替代的“降维打击”式协同效应。

---

### 7. `from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR`
- **功能**：**学习率调度器**。
  - `LambdaLR`：允许你自定义任意函数（`lambda step: ...`）来缩放学习率。
  - `CosineAnnealingLR`：按余弦周期衰减学习率（从当前值降到接近0）。
- **标准用法**：本代码中我用了 `LambdaLR` 手写“预热+余弦衰减”组合。
- 详细解释：
  ### 第一部分：`LambdaLR` —— 万能函数器（数学定义）

  **数学通式：**
  ```math
  \eta_t = \eta_{base} \times \lambda(t)
  ```
  其中 $ \lambda(t) $ 是你传入的**任意自定义函数**，$ t $ 代表当前的训练步数（从 0 开始）。

  **在最强代码中的实际应用（预热 + 余弦退火）：**
  我代码里传进去的 $ \lambda(t) $ 实际上是一个**分段函数**，这是目前大模型（GPT/LLaMA）训练的黄金标准：

  ```math
  \lambda(t) = 
  \begin{cases} 
  \frac{t}{warmup\_steps}, & \text{if } t < warmup\_steps \quad (\text{预热阶段}) \\
  \frac{1}{2} \left(1 + \cos\left(\pi \cdot \frac{t - warmup\_steps}{total\_steps - warmup\_steps}\right)\right), & \text{if } t \ge warmup\_steps \quad (\text{衰减阶段})
  \end{cases}
  ```

  **数学深度解读：**

  1. **预热阶段（线性增长）**：$ \lambda(t) = \frac{t}{W} $。
     - 这是一个线性插值，从 $ \lambda(0)=0 $ 平滑上升到 $ \lambda(W)=1 $。
     - **数学上的必要性**：Adam 优化器利用了梯度的**一阶矩（均值）**和**二阶矩（方差）**。早期梯度极不稳定，二阶矩估计值偏小。如果此时用大学习率，$ \frac{梯度}{\sqrt{方差}} $ 会被极度放大，导致梯度爆炸。预热等于给了方差估计一个“缓冲期”。

  2. **余弦衰减阶段**：$ \lambda(t) = 0.5 \times (1 + \cos(\phi)) $。
     - 这里的 $ \phi $ 从 $ 0 $ 变化到 $ \pi $。
     - 当 $ \phi=0 $ 时，$ \cos(0)=1 $，$ \lambda=1.0 $（正好衔接预热结束的最大值）。
     - 当 $ \phi=\pi $ 时，$ \cos(\pi)=-1 $，$ \lambda=0.0 $（训练结束时学习率无限接近于 0）。
     - **为什么用余弦而不是线性衰减？** 因为余弦曲线在中间段（$ \phi \approx 90^\circ $）下降速度较快，在两端（初期和末期）下降极慢。这允许模型在初期快速跳过“尖锐的损失盆地”，在末期用极慢的衰减在“平坦盆地”中充分微调。

  ---

  ### 第二部分：`CosineAnnealingLR` —— 重启式余弦（数学定义）

  如果你直接调用这个类，它的数学公式比上面的后半段稍微复杂一点，因为它支持**重启（Restart）**：

  **数学通式：**
  ```math
  \eta_t = \eta_{min} + \frac{1}{2} \times (\eta_{base} - \eta_{min}) \times \left(1 + \cos\left(\frac{\pi \cdot T_{cur}}{T_{i}}\right)\right)
  ```

  - $ \eta_{min} $：最低学习率（默认是 0，但你可以设为 $ \eta_{base} \times 1e-5 $）。
  - $ T_{cur} $：**自上次重启以来**经过的 epoch 数。
  - $ T_{i} $：设定的周期长度（默认是 `T_max`，即总的 epoch 数）。

  **关键数学特性——重启（Restart）：**
  如果设置 `T_max=10` 且 `eta_min=0`，当 $ T_{cur} $ 从 0 走到 10 时，学习率从 $ \eta_{base} $ 平滑降到 0。然后，如果训练继续，它会**瞬间跳回** $ \eta_{base} $，开始下一个周期。
  这种“突然跳高”被称为 **SGDR（随机梯度下降+热重启）**，数学上是为了让模型跳出当前找到的局部极小值，去探索更广阔的损失平面，寻找更深/更平的谷底。

  ---

  ### 第三部分：为什么舍弃了 `CosineAnnealingLR`，而用 `LambdaLR` 手写？

  因为 **`CosineAnnealingLR` 的默认周期是以“Epoch”为单位的**，而**预热是以“Step”为单位的**。混在一起容易把预热周期算乱。

  代码中用 `LambdaLR` 手写的分段函数，实现了 **“带预热的单周期余弦衰减”**（One-cycle Cosine）。其数学优势在于：

  1. **预热平滑衔接**：保证导数连续（导数为 0 处衔接，不会突变）。
  2. **终点趋近于 0**：这比 `CosineAnnealingLR` 默认降到一个固定值（`eta_min`）更激进。趋近于 0 相当于在最后自动实现了 **“强正则化”**，迫使模型收敛到邻近的极小值点，这对提升验证集准确率有 0.3%~1% 的数学增益。

  ---

  ### 第四部分：AdamW 框架下的数学协同效应（简单recap）

  为什么学习率调度在 Transformer 中如此生死攸关？数学上取决于 **AdamW 的更新公式**：
  ```math
  \theta_{t+1} = \theta_t - \eta_t \cdot \frac{m_t}{\sqrt{v_t} + \epsilon} - \eta_t \cdot \lambda \cdot \theta_t
  ```

  注意观察：**权重衰减（Weight Decay）项 $ \eta_t \cdot \lambda \cdot \theta_t $** 直接被 $ \eta_t $ 缩放。

  - **预热阶段**：$ \eta_t $ 很小，所以权重衰减也极小。这允许模型在初期自由调整主权重，不受正则项压制。
  - **余弦衰减末期**：$ \eta_t \to 0 $，此时权重衰减也趋近于 0。这意味着**模型在最后阶段执行的是纯梯度下降（SGD-like）微调**，而不是L2正则化。这数学上等价于对模型参数进行了“精细打磨”，保留了它学到的所有高频细节。

- ⚠️ **重要注意事项**：
  - **冗余导入**：细心观察，我的代码最终**没有使用** `CosineAnnealingLR`（因为用 `LambdaLR + math.cos` 替代了）。留着这个导入是为了方便你切换策略。注意：`CosineAnnealingLR` 默认**重启周期为总epoch数**，如果你跑多轮循环，它会直接降到0不再回升，不适合持续训练。
  - **调用时机**：必须**在每个batch后**调用 `scheduler.step()`（而不是每个epoch后），否则“预热”的步数计算会错乱。

---

---

### 8. `from torch.cuda.amp import autocast, GradScaler`
- **功能**：PyTorch 的**自动混合精度（AMP）**工具箱。彻底解决显存不足和训练龟速问题。
  - `autocast`：上下文管理器，在 `with` 块内自动将计算图的前向传播转为 `float16`。
  - `GradScaler`：缩放损失值，防止 `float16` 梯度下溢（变成0）。
- **标准用法**：前向传播包裹 `with autocast():`，反向时先 `scaler.scale(loss).backward()`，再 `scaler.step(optimizer)`。
- ⚠️ **重要注意事项（踩坑重灾区！）**：
  - **只在GPU生效**：CPU上调用 `autocast` 毫无作用且可能报错，必须有 `if torch.cuda.is_available()` 守卫。
  - **禁用操作**：`autocast` 块内**禁止**使用 `.item()` 提取标量，也禁止 `numpy()` 转换，否则会触发隐式同步，大幅拖慢速度。
  - **梯度裁剪**：必须先调用 `scaler.unscale_(optimizer)` 再裁剪梯度，否则梯度是缩放的，裁剪阈值会错乱。

---

### 9. `from torch.utils.data import DataLoader, Dataset`
- **功能**：**数据管道的基石**。
  - `Dataset`：抽象类，你需要重写 `__len__` 和 `__getitem__` 来定义数据读取逻辑。
  - `DataLoader`：迭代器，负责**批处理（Batching）**、**打乱（Shuffling）**、**多进程加载（num_workers）**。
- **标准用法**：`loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)`。
- ⚠️ **重要注意事项（系统级陷阱）**：
  - **`num_workers` 与内存**：Linux 下 `fork()` 会复制主进程内存，如果主进程已加载大数据集（如全部文本），开 `num_workers=8` 会瞬间占满内存。建议在 `__init__` 里只存文件路径，在 `__getitem__` 里动态读数据（懒加载）。
  - **`pin_memory=True`**：设置后会锁定内存页，加速CPU到GPU的传输（约提升20%），必须搭配 `non_blocking=True` 在 `to(device)` 中使用。

---

### 10. `import numpy as np`
- **功能**：科学计算库。处理多维数组、切片、统计。
- **标准用法**：数据预处理（读取CSV、归一化）、生成掩码、或与 `torch` 互转（`torch.from_numpy(np_array)`）。
- ⚠️ **重要注意事项**：
  - **类型转换陷阱**：Numpy 默认 `float64`，而 PyTorch 模型默认 `float32`。直接 `torch.from_numpy(np.float64)` 转张量会导致模型前向计算时类型不匹配报错！必须显式转：`torch.from_numpy(np_array.astype(np.float32))`。
  - **随机种子隔离**：Numpy 有自己的随机状态（`np.random.seed`），必须和 `torch.manual_seed` 同时设置，否则数据增强会不一样。

---

## 二、超参数配置类（`class Config`）

---

### 1. `vocab_size`（词表维度）
- **物理直觉**：这是输入空间的“宇宙大小”。它决定了模型能辨识多少种不同的“基本粒子”（Token）。
- **数学本质**：独热编码（One-hot）的维度。嵌入矩阵 $ \mathbf{E} \in \mathbb{R}^{vocab\_size \times d\_model} $ 的行数。
- **信息论视角**：它定义了输入信道的最大香农熵。如果真实词表有 50,000 个词，而你只设了 10,000，那么 $ 10,000 $ 个类别之外的所有 Token 都会被强行映射为 `<UNK>`（未知词），导致信息丢失（困惑度 PPL 永久性升高）。
- **工程铁律**：必须保证 `max(input_ids) < vocab_size`。否则 PyTorch 在进行 `Embedding` 查表时会抛出 `IndexError`，直接崩溃。

---

### 2. `d_model`（隐层维度 / 模型宽度）
- **物理直觉**：这是模型内部处理信息时的“思考带宽”。类比于人的工作记忆容量——带宽越大，能同时关联的信息片段就越多。
- **数学本质**：它是所有 Transformer 层之间传递的张量的**最后一维大小**。决定了权重矩阵 $ \mathbf{W} \in \mathbb{R}^{d\_model \times d\_model} $ 的规模。
- **容量定律（Scaling Law）**：模型的参数量近似为 $ 12 \cdot n\_layers \cdot d\_model^2 $（忽略 FFN）。这意味着：
  - $ d\_model $ 从 512 提升到 768，参数量增长为 $ (768/512)^2 \approx 2.25 $ 倍（翻倍还多）。
- **训练动力学**：$ d\_model $ 越大，注意力分数 $ \frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d\_k}} $ 的方差越稳定。但过大的 $ d\_model $ 会导致 Adam 优化器的二阶矩估计（$ v_t $）占用巨量显存（$ O(d\_model^2) $）。

---

### 3. `d_ff`（前馈网络维度）
- **物理直觉**：Transformer 的 FFN 被广泛认为是一个**“键值记忆网络”**（Key-Value Memory）。$ d\_ff $ 就是记忆存储的“条目数”。
- **数学本质**：两层线性变换的中间维度。全连接层 1 将 $ d\_model $ 升维到 $ d\_ff $，激活函数（GeLU）引入非线性，全连接层 2 将 $ d\_ff $ 降维回 $ d\_model $。
- **经验公式**：标准配置 $ d\_ff = 4 \times d\_model $。为什么是 4 倍？Transformer 原始论文通过消融实验发现，当 $ d\_ff $ 小于 $ 2 \times d\_model $ 时，模型表达能力骤降；大于 $ 4 \times d\_model $ 时，收益边际递减，且计算量（FLOPs）直线上升。
- **物理学类比**：类似于“压缩感知”。先扩张到高维空间寻找线性可分的超平面（Cover 定理），再压缩回原空间。$ d\_ff $ 决定了高维空间的曲率半径。

---

### 4. `n_heads`（注意力头数）
- **物理直觉**：人类在理解一句话时，会同时关注“语法依存”和“语义相似”——不同头就是不同的“观察视角”。
- **数学本质**：多头注意力是将 $ d\_model $ 拆分成 $ n\_heads $ 个并行的子空间。每个头的维度 $ d\_k = d\_model / n\_heads $。
- **特征分解**：数学上等价于对注意力矩阵进行**低秩分解**。$ n\_heads $ 越大，模型对位置和通道的建模越精细，但单头维度变小后，$ \mathbf{Q}\mathbf{K}^T $ 点积的结果会过于“稀疏”，导致 Softmax 退化为近似 One-hot（梯度极度稀疏，难以训练）。
- **约束条件**：必须满足 $ d\_model \bmod n\_heads = 0 $。否则无法进行维度均分。

---

### 5. `n_layers`（编码器层数 / 深度）
- **物理直觉**：这是模型进行“抽象层次”推理的深度。第一层看词性，中间层看短语，最后一层看全局意图。
- **数学本质**：函数复合的深度。$ f(x) = f_L(f_{L-1}(...f_1(x))) $。每一层都在对输入流形进行非线性扭曲。
- **梯度传播危机**：随着 $ n\_layers $ 增加，梯度消失/爆炸风险呈指数级上升。这就是为什么现代大模型必须使用 **Pre-LN（前置层归一化）** 而非 Post-LN。Pre-LN 保证了梯度可以在残差连接中无阻碍地直接回传（类似于 ResNet 的恒等映射）。
- **有效感受野**：堆叠 6 层时，理论上每个 Token 能感知到 $ 2^6 = 64 $ 个 Token 的上下文；堆叠 12 层时，可达 $ 2^{12} = 4096 $ 个 Token，极大增强长程依赖捕获能力。

---

### 6. `dropout`（随机失活比率）
- **物理直觉**：这是一种“贝叶斯正则化”。相当于在每次前向传播时，随机让一部分神经元“静默罢工”，强迫模型不依赖任何单一路径。
- **数学本质**：伯努利随机掩码 $ \mathbf{M} \sim \text{Bernoulli}(1-p) $，输出 $ \mathbf{Y} = \frac{1}{1-p} (\mathbf{M} \odot \mathbf{X}) $（缩放保持期望值不变）。
- **模型平均效应**：在测试时，Dropout 关闭，相当于同时运行了指数级数量（$ 2^N $）的子网络并取平均。这是一种轻量级的集成学习。
- **调参边界**：当训练数据量极大（>100万）时，Dropout 可以设得很低（0.05）甚至为 0，因为数据本身已提供了充足的正则化；当数据量少（<1万）时，Dropout=0.3 能有效防止训练集过拟合（验证集与训练集 Loss 差距过大）。

---

### 7. `label_smoothing`（标签平滑系数）
- **物理直觉**：防止模型“过度自信”。真实标签是 1，但模型没必要输出 1.0，输出 0.85 并保留 0.15 的不确定性，反而能让决策边界更宽泛。
- **数学公式推导**：
  设硬标签为独热向量 $ y_k = 1 $（正确类），平滑后的标签为：
  ```math
  y'_k = (1 - \alpha) \cdot 1_{k=target} + \frac{\alpha}{K}
  ```
  其中 $ K $ 是类别数，$ \alpha $ 是平滑系数。

  对应的交叉熵损失变为：
  ```math
  \mathcal{L} = (1-\alpha) \cdot \mathcal{L}_{CE} + \alpha \cdot \mathcal{L}_{KL}
  ```
  这相当于强迫模型在正确类与均匀分布之间寻求平衡，直接约束了模型权重的 Lipschitz 常数，使得对抗样本攻击更难成功。

- **工程注意**：PyTorch 的 `CrossEntropyLoss` 内置了 `label_smoothing` 参数，无需手动构造软标签。

---

### 8. `lr` & `warmup_steps`（学习率与预热）
- **物理直觉**：预热相当于飞机起飞时的“滑跑加速”。初始阶段，Adam 的梯度方差估计（二阶矩）严重偏小，若直接满油门（大学习率），梯度方向会被极度放大，直接失控。
- **数学本质**（Adam 方差修正）：
  Adam 的参数更新公式为 $ \Delta \theta = -\eta \cdot \frac{m_t}{\sqrt{v_t} + \epsilon} $。在初始阶段，$ v_t $（梯度的平方滑动平均）非常小（接近于 0），导致 $ \frac{1}{\sqrt{v_t}} $ 极大。因此，学习率必须乘以一个小于 1 的缩放因子（$ \lambda(t) $）来抵消这种放大效应。
- **缩放因子的数学形式**：
  ```math
  \lambda(t) = \frac{t}{W} \quad (t < W)
  ```
  当 $ t = W $ 时，$ \lambda=1 $，此时模型已预热完毕，$ v_t $ 也累积了足够的统计量，可以安全使用满额学习率 $ 1e-4 $。
- **劣质调参的报应**：如果不预热，前 100 步 Loss 会直接变成 `NaN`（浮点数溢出），因为梯度更新步长 $ \Delta \theta $ 超过了权重的稳定边界。

---

### 9. `max_seq_len`（最大序列长度）
- **物理直觉**：模型的“视窗大小”。决定了模型能同时看到多长的上下文。
- **数学复杂度（致命陷阱）**：Transformer 自注意力机制的时间和空间复杂度均为 **$ O(L^2) $**（$ L $ 为序列长度）。
  - 当 $ L=128 $ 时，注意力矩阵元素数为 $ 128^2 = 16,384 $。
  - 当 $ L=512 $ 时，元素数为 $ 512^2 = 262,144 $。
  - **结论**：$ L $ 翻 4 倍，显存占用和计算耗时翻 16 倍。这也是为什么长序列必须引入 Sparse Attention（稀疏注意力）或 FlashAttention 的原因。

---

### 10. `device`（硬件设备）
- **物理直觉**：程序运行的物理载体（硅基芯片）。
- **CUDA 本质**：`torch.device` 告诉 PyTorch 将张量分配在 CPU 的 DRAM 还是 GPU 的 VRAM 上。GPU 拥有数千个 CUDA 核心，适合大规模矩阵乘法（GEMM）的并行加速；CPU 适合逻辑控制和数据预处理。
- **生产级警告**：务必使用 `torch.cuda.is_available()` 做动态检测。若直接将模型写到 `.to('cuda')`，在没有 Nvidia 显卡的服务器上会抛出 `RuntimeError: CUDA error: no CUDA-capable device is detected`，导致整个服务不可用。

---

## 三、positional embedding 位置编码 

### 1. 设计哲学：加法融合（Additive Fusion） vs. 拼接（Concatenation）

**决策**：采用**逐元素加法**（Element-wise Addition）将位置编码 $ \mathbf{PE} $ 融入词嵌入 $ \mathbf{E} $，而非在特征维度上拼接（Concat）。

**数学形式**：
```math
\mathbf{X} = \mathbf{E} + \mathbf{PE} \quad (\mathbf{X}, \mathbf{E}, \mathbf{PE} \in \mathbb{R}^{B \times L \times D})
```

**理性依据**：

- **参数效率**：若采用拼接，输入维度将翻倍（$ D \to 2D $），导致第一层注意力权重矩阵 $ \mathbf{W}_Q $ 参数量从 $ D^2 $ 激增至 $ 2D^2 $，显存开销剧增。
- **高维正交性（信息无损叠加）**：在高维空间（如 $ D=512 $）中，随机初始化的语义向量与位置向量**近似正交**（内积趋近于 0）。加法操作等价于在 Hilbert 空间中建立叠加态，二者相互干扰极小。后续的线性层（权重矩阵）作为旋转变换，可轻易将混合信号分解回语义子空间和位置子空间。

---

### 2. 广播机制（Broadcasting）与 Batch 维度的工程意义

**实现细节**：
在 `__init__` 中，位置编码矩阵的原始形状为 `(max_len, D)`。执行 `pe = pe.unsqueeze(0)` 后，形状变为 **`(1, max_len, D)`**。

**核心意图**：将 Batch 维度设为 `1`，将矩阵定义为“**全局母版**”。

- **前向传播（`forward`）中的广播**：当输入 $ \mathbf{X} $ 的形状为 `(B, L, D)` 时，$ \mathbf{PE} $ 会自动沿第 0 维（Batch 维）复制 $ B $ 次，参与计算。
- **物理直觉（工厂蓝图类比）**：Batch 维度代表多条并行的生产线。$ \mathbf{PE} $ 仅保存一份“操作说明书”（`1, L, D`），通过广播机制为每条生产线复印一份副本。这避免了在显存中存储 $ B $ 份完全相同的位置数据，实现了**内存零冗余**。

---

### 3. 位置信息的编码容纳机制（数学解耦）

一个常见的误解是：“加在一起不会把原本的语义覆盖掉吗？”

**反驳与证明**：
信息并未被覆盖，而是被重新分布到了新的数值空间中。这种混合信息在自注意力机制中会被**自动提取**。

在自注意力计算中，Query（$ \mathbf{Q} $）和 Key（$ \mathbf{K} $）的点积展开如下：

```math
\mathbf{Q}\mathbf{K}^T = (\mathbf{E}_Q + \mathbf{PE}_Q) \cdot (\mathbf{E}_K + \mathbf{PE}_K)^T
```
```math
= \underbrace{\mathbf{E}_Q \mathbf{E}_K^T}_{\text{纯语义相似度}} + \underbrace{\mathbf{PE}_Q \mathbf{E}_K^T + \mathbf{E}_Q \mathbf{PE}_K^T + \mathbf{PE}_Q \mathbf{PE}_K^T}_{\text{位置-语义交叉项与纯位置约束}}
```

**结论**：通过矩阵乘法的展开，位置信息以**交叉项（Cross-terms）**的形式直接参与了注意力分数的计算。模型的线性投影层（$ \mathbf{W}_Q, \mathbf{W}_K $）经过训练，学会了如何从混合信号 $ \mathbf{X} $ 中提取这些交叉项，从而在计算权重时动态融入位置关系。

---

### 4. 物理与视觉直觉辅助记忆

为了便于复习，请联想以下两个核心意象：

- **RGB 棱镜类比（信息分离）**：
  词嵌入是红光，位置编码是绿光。加法将它们混合成黄光输入网络。神经网络的第一层线性层（权重矩阵）相当于一个分光棱镜——它能将黄光精准地分解回红光和绿光，分别送入不同的特征提取通道。这就是为什么加法不会导致信息丢失，而是迫使网络学会更强大的解耦特征提取能力。

- **并行工厂蓝图（广播机制）**：
  Batch 是多条并行运转的生产线，每条处理一个句子。`pe` 矩阵是贴在墙上的一张通用蓝图（形状 `1` 表示仅此一张）。广播（Broadcast）相当于复印机——将蓝图瞬间复印给 32 条生产线，而不需要在每条生产线旁都建一个存放蓝图的仓库（显存节约）。

---

### 5. 总结：代码实现的“三一律”

| 设计决策 | 数学/工程本质 | 若不遵守的后果 |
| :--- | :--- | :--- |
| **使用加法而非拼接** | 高维空间近似正交，叠加态无损；参数节省 50% | 参数量翻倍，显存溢出，过度冗余 |
| **`unsqueeze(0)` 引入单例维度** | 利用 PyTorch 广播机制，仅存一份母版 | 维度不匹配引发 `IndexError`，或 Batch 维度写死失去泛化性 |
| **位置与语义分开初始化** | 通过 $ QK^T $ 展开式的交叉项耦合位置信息 | 模型失去顺序感知，退化为词袋模型（Bag of Words） |

---

## 四、多头自注意力机制（Multi-Head Self-Attention）完整解读

> 本文档是对 Transformer 核心组件——多头自注意力机制的深度剖析。内容整合了数学定义、代码实现逻辑、维度变化追踪以及物理直觉类比，旨在提供一份“既能用于论文参考，又能用于快速复习”的技术备忘录。

---

### 1. 核心概念：QKV 的定义与物理直觉

在自注意力机制中，$ \mathbf{Q} $、$ \mathbf{K} $、$ \mathbf{V} $ 的命名直接源于**数据库信息检索（Information Retrieval）**范式。这一类比贯穿整个理解过程，务必牢记。

| 符号 | 全称 | 物理角色（信息检索类比） | 数学来源 |
| :--- | :--- | :--- | :--- |
| **$ \mathbf{Q} $** | Query（查询） | 当前 Token 的“提问”：我该关注什么？ | $ \mathbf{Q} = \mathbf{X} \cdot \mathbf{W}_Q $ |
| **$ \mathbf{K} $** | Key（键） | 其他 Token 的“索引标签”：我能回应什么类型的问题？ | $ \mathbf{K} = \mathbf{X} \cdot \mathbf{W}_K $ |
| **$ \mathbf{V} $** | Value（值） | 其他 Token 的“实体内容”：我实际携带的语义信息是什么？ | $ \mathbf{V} = \mathbf{X} \cdot \mathbf{W}_V $ |

**直觉示例（图书馆检索）**：
- 你脑海中有一个问题（**Q**：我想找“深度学习”相关的书）。
- 书架上每本书的侧边都贴着分类标签（**K**：这本书标的是“人工智能”）。
- 当你匹配到书后，你真正拿走的是书里的正文内容（**V**：具体的算法讲解），而不是那个标签本身。

**核心结论**：$ \mathbf{Q} $ 和 $ \mathbf{K} $ 是用于计算权重的“工具向量”，而 $ \mathbf{V} $ 才是最终被提取和聚合的信息本体。

---

### 2. 注意力分数的数学计算流程（缩放点积注意力）

缩放点积注意力（Scaled Dot-Product Attention）是这一切的数学基石，其完整公式为：

```math
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}
```

运算流程可精确拆解为以下四步：

| 步骤 | 数学操作 | 张量形状变化 | 物理含义 |
| :--- | :--- | :--- | :--- |
| **1. 相似度匹配** | $ \mathbf{Q}\mathbf{K}^T $ | `(B, H, L, L)` | 计算每个 Query 与所有 Key 的点积，值越大表示相关性越高 |
| **2. 缩放（稳定化）** | $ \div \sqrt{d_k} $ | `(B, H, L, L)` | 将点积的方差拉回 1，防止 Softmax 梯度进入极度饱和区 |
| **3. 概率归一化** | Softmax (dim=-1) | `(B, H, L, L)` | 在序列维度上归一化为概率分布，代表注意力的“预算分配” |
| **4. 加权聚合** | $ \times \mathbf{V} $ | `(B, H, L, D_h)` | 按注意力权重从不同 Value 中提取相应比例的内容信息 |

**关于缩放因子的数学必要性**：
假设 $ \mathbf{Q} $ 和 $ \mathbf{K} $ 都是标准正态分布（均值为 0，方差为 1），则它们的点积 $ \mathbf{Q} \cdot \mathbf{K} $ 的方差等于 $ d_k $。若 $ d_k = 64 $，则标准差为 8。这会导致 Softmax 输入的数值极大，使其输出接近 One-hot，梯度极小（几乎为零），模型无法收敛。除以 $ \sqrt{d_k} $ 将方差拉回 1，确保 Softmax 保持敏感。

---

### 3. QKV 功能分化的数学根源（“同一个 X，不同的命运”）

这是最令人困惑的问题：既然 $ \mathbf{Q}、\mathbf{K}、\mathbf{V} $ 都源自同一个输入 $ \mathbf{X} $，为什么它们能承担截然不同的角色？

**答案：它们分别乘以了三组完全独立且可训练的权重矩阵 $ \mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V $。**

在反向传播中，这三组权重接收到的梯度信号完全不同：

- $ \mathbf{W}_Q $ 的梯度取决于“Query 能否有效检索到匹配的 Key”。为了降低损失，它被迫学会提取“疑问特征”（例如：遇到动词时，去询问主语是谁）。
- $ \mathbf{W}_K $ 的梯度取决于“Key 能否被有效的 Query 命中”。为了降低损失，它被迫学会提取“索引特征”（例如：遇到名词时，贴上“实体”标签以便被动词问到）。
- $ \mathbf{W}_V $ 的梯度取决于“提取的内容能否帮助最终任务（如分类）”。为了降低损失，它被迫学会保存“最纯粹的语义内容”。

**物理类比（同一个苹果，不同的仪器）**：
一个苹果（输入 $ \mathbf{X} $）经过“硬度检测仪”（$ \mathbf{W}_Q $）输出硬度值（$ \mathbf{Q} $）；经过“甜度检测仪”（$ \mathbf{W}_K $）输出甜度值（$ \mathbf{K} $）。虽然原材料相同，但仪器参数不同，输出的物理量性质完全不同。三组权重在训练中因“外部压力的不对称性”而自然分化为提问器、索引器和内容提取器。

---

### 4. 为什么要“多头”？—— 单头注意力的容量瓶颈

单头注意力（Single-Head）虽然能建立全局依赖，但它存在一个致命缺陷：**它只在一个特征投影空间中计算注意力权重。**

- **物理类比**：只派一个侦探审问所有证人。该侦探只有一种提问风格（如只看“时间线”），若罪犯的破绽在“动机矛盾”上，则完全无法捕捉。
- **线性代数局限**：所有类型的关系（语法、语义、指代）都被压缩进同一个低秩子空间中，相互干扰，表达效率低下。

**多头注意力的解法**：
将 $ d_{model} $ 拆分为 $ H $ 个独立的子空间，每个子空间拥有自己独立的一套权重矩阵 $ \mathbf{W}_Q^i, \mathbf{W}_K^i, \mathbf{W}_V^i $。这样便派出了 $ H $ 个各有所长的侦探，各自在不同的子空间中独立计算注意力，最后汇总。

---

### 5. 多头注意力机制的完整运作流程

#### 5.1 数学定义

```math
\text{MultiHead}(\mathbf{X}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_H) \cdot \mathbf{W}_O
```

其中每个头独立执行标准注意力：

```math
\text{head}_i = \text{Attention}(\mathbf{X} \cdot \mathbf{W}_Q^i, \quad \mathbf{X} \cdot \mathbf{W}_K^i, \quad \mathbf{X} \cdot \mathbf{W}_V^i) = \text{softmax}\left(\frac{\mathbf{Q}_i \mathbf{K}_i^T}{\sqrt{d_k}}\right) \mathbf{V}_i
```

#### 5.2 维度变化全景追踪表

为了彻底看清“如何从一个词变成多头特征”，我们设具体参数：$ B=1 $（简化展示），$ L=4 $（句子长度），$ D=4 $（模型总维度），$ H=2 $（头数），$ D_h = D/H = 2 $（单头维度）。

| 步骤 | 代码/数学操作 | 张量形状变化 | 物理意图 | 若不这样做的后果 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 线性投影** | $ \mathbf{Q} = \mathbf{X}\mathbf{W}_Q $ 等 | `(1, 4, 4)` | 将词嵌入映射到提问/索引/内容空间 | 无法区分 Q/K/V 功能，退化为词袋自相关 |
| **2. 拆解多头** | `.view(..., H, D_h).transpose(1,2)` | `(1, 4, 2, 2)` → `(1, 2, 4, 2)` | 分离出 2 个独立的子空间，各用各的投影矩阵 | 头数维度与序列维度混淆，矩阵乘法逻辑错乱 |
| **3. 批量矩阵乘法** | `torch.matmul(Q, K^T)` | `(1, 2, 4, 2)` @ `(1, 2, 2, 4)` → `(1, 2, 4, 4)` | 在 2 个子空间中并行计算所有 Token 间的相关性 | 若用循环串行计算，速度暴跌 $ H $ 倍 |
| **4. 缩放与 Softmax** | `scores / sqrt(2)` + `softmax(-1)` | `(1, 2, 4, 4)` | 归一化为概率分布；缩放防止梯度死亡 | Softmax 输入方差过大，梯度趋近于 0 |
| **5. 加权聚合** | `torch.matmul(weights, V)` | `(1, 2, 4, 2)` | 按注意力概率从 Value 中提取上下文信息 | 若不乘 V，只拿到权重矩阵本身，毫无语义 |
| **6. 合并多头** | `.transpose(1,2).contiguous().view(...)` | `(1, 2, 4, 2)` → `(1, 4, 4)` | 将 2 个侦探的报告拼接回完整特征 | 忘记 `.contiguous()` 会导致 `.view()` 报错 |
| **7. 输出融合** | $ \cdot \mathbf{W}_O $ | `(1, 4, 4)` | 学习“2 个头的最佳混合比”，深度融合 | 各头信息无法交互，模型容量受限 |

#### 5.3 关于 $ \mathbf{W}_O $ 的深度解析

**$ \mathbf{W}_O $ 是什么？**
它是**输出投影矩阵（Output Projection Matrix）**，一个形状为 `(D, D)` 的**稠密线性变换矩阵**。“稠密”意味着矩阵中几乎所有的元素都是非零、可训练的参数——输出的每一个数字都依赖于输入的每一个数字。

**它存在的两大核心使命：**

1. **维度还原的物理约束**：拼接后虽维度恰为 $ D $，但这是由 $ H $ 个独立子空间拼凑而成的，存在“头与头之间僵硬的分割线”。$ \mathbf{W}_O $ 通过全连接线性变换，将各头的输出**重新混合、旋转和分布**到整个 $ D $ 维空间中，输出一个语义连续的、统一的特征向量。

2. **跨头特征融合（仲裁机制）**：各头的信息往往存在冲突（如头 1 认为是正向情感，头 2 认为是中性情感）。$ \mathbf{W}_O $ 通过线性组合（加权求和）来仲裁：“头 1 的结论信 80%，头 2 的结论信 20%”，最终综合得出最优判断。

**用手算理解“稠密融合”**：
假设拼接后的向量为 $\mathbf{X}=[1,2,3,4]$（1、2 属头 1；3、4 属头 2）。一个稠密的 $\mathbf{W}_O$（4x4 矩阵）会这样计算。

输出的第 1 个数字：

```math
1\times0.1+2\times0.2+3\times0.3+4\times0.4=3.0
```

输出的第 2 个数字：

```math
1\times0.5+2\times0.6+3\times0.7+4\times0.8=7.0
```

**关键观察**：输出的每个数字都同时包含了来自头 1 的 `1, 2` 和来自头 2 的 `3, 4`！头 2 的信息通过矩阵中的权重（如 `0.3`、`0.4`）成功渗透进了“头 1 区域”的输出位置。**Concat 是物理上的拼接（粘合），$ \mathbf{W}_O $ 是化学上的融合（纤维打碎重组）。**

---

### 6. 多头机制对反向传播（梯度流动）的影响

多头机制不仅改变了前向计算，也深刻地改变了反向传播的梯度流动结构：

1. **梯度分流（Gradient Routing）**：
   损失函数传来的误差信号在 Concat 层被分拆为 $ H $ 份，分别送往各个头。头 1 只能看到总误差中与它相关的子集信号，永远不会知道头 2 的错。这种“误差隔离”使得各头的权重更新方向完全独立，互不干扰。

2. **逃逸局部鞍点（Escaping Saddle Points）**：
   如果单头模型陷入对任何关系都不敏感的平坦区（梯度全 0），训练即停滞。而在多头机制中，即使头 1 被困住了，头 2 可能依然在陡坡上，其持续的梯度信号会继续驱动模型更新，从而将头 1 带出平坦区。

3. **对 $ \mathbf{W}_O $ 的独特训练压力**：
   $ \mathbf{W}_O $ 接收来自所有头的误差总和。为了调和头 1 与头 2 的矛盾指令，$ \mathbf{W}_O $ 被迫学习一种“仲裁机制”。这在数学上等价于在损失函数中引入了一项关于头间一致性的隐式正则化，这也是多头模型泛化性能极强的深层原因之一。

---

### 7. 物理直觉类比总览

| 多头的各个组件 | 物理类比（侦探办案） | 数学等价物 |
| :--- | :--- | :--- |
| **单个头** | 一个侦探用一种视角（如“时间线”）审问所有证人 | 单头注意力 |
| **多头拆分** | 派出 8 个各有所长的侦探（时间线、动机、地理…） | 将 $ D $ 拆成 $ H $ 个子空间 |
| **头内计算** | 每个侦探独立审问，得出自己的嫌疑人权重 | 每个头独立计算注意力分数 |
| **Concat 拼接** | 将 8 份审讯笔录钉在一起 | 按头维度拼接输出 |
| **$ \mathbf{W}_O $ 融合** | 总指挥汇总 8 份报告，综合分析，做出最终判断 | 稠密线性变换，跨头混合信息 |

---

### 8. 总结：从混沌到涌现的工程闭环

多头自注意力机制通过以下闭环，将随机初始化的噪声矩阵，演化为精密的特征提取系统：

1. **随机初始化**：所有 $ \mathbf{W}_Q^i、\mathbf{W}_K^i、\mathbf{W}_V^i、\mathbf{W}_O $ 都是混沌数字。
2. **前向传播**：计算 $ \text{Softmax}(QK^T/\sqrt{d_k})V $，经多头融合后输出特征。
3. **反向传播**：链式法则将损失误差反向传递，计算出对每个权重矩阵的梯度。
4. **优化器更新**：AdamW 等优化器利用梯度修正权重的数值。
5. **迭代演化**：重复数十万次。由于各组权重在计算图中的位置不同，它们接收的梯度信号也完全不同。这种“外部压力的不对称性”强制它们分化出提问、索引、内容提取和跨头融合等截然不同的功能——这便是深度学习中经典的 **“无监督涌现分工（Emergent Specialization）”** 现象。

---

## 五、前馈网络（FFN）解读

### 1. 宏观架构与职责定位

在 Transformer 的双支柱架构中，**多头注意力**负责建立序列中任意两个 Token 之间的依赖关系（即“全局社交”）；而 **前馈网络（FFN）** 则负责对每个 Token 的向量进行独立的非线性变换（即“个体内省”）。

二者交替堆叠，构成了深度表征学习的完整闭环。值得注意的是，FFN 占模型总参数量的约三分之二，是模型容量与表达能力的决定性组件。

### 2. 数学定义与维度沙漏

给定输入向量：

```math
\mathbf{x}\in\mathbb{R}^{d_{\mathrm{model}}}
```

FFN 的计算链条为：

```math
\text{FFN}(\mathbf{x}) = \text{GeLU}(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2
```

其中：

```math
\mathbf{W}_1\in\mathbb{R}^{d_{\mathrm{model}}\times d_{\mathrm{ff}}}
```

表示升维投影矩阵（扩张权重）。

```math
\mathbf{W}_2\in\mathbb{R}^{d_{\mathrm{ff}}\times d_{\mathrm{model}}}
```

表示降维投影矩阵（压缩权重）。通常取：

```math
d_{\mathrm{ff}}=4d_{\mathrm{model}}
```

例如从 512 维扩张到 2048 维。这个比例是常用经验选择，而不是对所有模型都最优的固定值。

**几何视角（沙漏比喻）**：输入向量首先被膨胀至 $4$ 倍维度的过完备空间，经过非线性的 GELU 门控筛选后，再压缩回原始维度。这种“扩-缩”结构赋予了 FFN 较强的函数逼近能力。

### 3. 各组件的作用与设计玄机

#### 3.1 $\mathbf{W}_1$：过完备基与 Cover 定理
线性变换 $\mathbf{x}\mathbf{W}_1$ 将数据从 $d_{model}$ 维空间投射到 $d_{ff}$ 维空间。
根据 **Cover 定理**，在低维空间中线性不可分的数据模式，经非线性映射到更高维空间后可能更容易线性分离。$\mathbf{W}_1$ 的每一列可视作高维特征方向；$d_{ff}>d_{model}$ 提供的额外自由度，使模型有机会表示更细微的语义特征（如“反讽语气”或“跨领域歧义”）。

#### 3.2 激活函数：为什么本项目选择 GELU

激活函数不是简单地把“负数信息删除、正数信息保留”。线性层输出的正负号取决于模型学到的坐标系：负值也可能表示某种特征的反方向、缺失程度或抑制信号，本身并不等于“坏信息”。激活函数真正要做的是引入非线性，并改变不同输入区域的通过比例与梯度。

| 特性 | ReLU（线性整流） | GeLU（高斯误差线性单元） |
| :--- | :--- | :--- |
| **数学定义** | $\max(0,x)$ | $x\Phi(x)$（$\Phi$ 为标准正态 CDF） |
| **负值处理** | 严格归零（输出 = 0） | 保留小幅负值（如 $x=-2$ 时输出约为 $-0.046$） |
| **导数特征** | $x<0$ 时导数为 **0**，$x>0$ 时为 **1** | 平滑变化；在一小段负半轴上导数可为负，并非处处大于 0 |
| **训练影响** | 计算简单，但单元长期处在负区间时可能出现 Dying ReLU | 0 附近是软门控，通常比硬截断更平滑，但不保证梯度永不消失 |

**微积分层面的关键差异**：在反向传播链式法则中，传向前一层的误差信号会乘以激活函数的局部导数：

```math
\frac{\partial \mathcal{L}}{\partial \mathbf{H}}
=\left(\frac{\partial \mathcal{L}}{\partial \mathbf{A}}\right)
\odot \mathrm{Act}'(\mathbf{H})
```

若采用 ReLU，当隐藏层输入 $h<0$ 时，$\mathrm{ReLU}'(h)=0$，这一次前向传播对应路径上的局部梯度为零；只有当一个单元长期被推到负区间、无法再返回时，才称为 Dying ReLU，并不是看到一次负输入就会“永久死亡”。

GELU 的精确定义与导数为：

```math
\mathrm{GELU}(x)=x\Phi(x), \qquad
\mathrm{GELU}'(x)=\Phi(x)+x\phi(x),
```

其中 $\Phi$ 是标准正态分布的累积分布函数，$\phi$ 是其概率密度函数。GELU 可以理解成一个随输入连续变化的软门：较大的正值几乎原样通过，接近 0 的值被平滑缩放，较大的负值趋近于 0。需要特别注意，$\Phi(x)+x\phi(x)$ 在一小段负半轴上可以小于 0，因此“GELU 在全实数域导数都大于 0”以及“负区间导数约为 $0.1x$”都不准确。

#### 3.3 从 Sigmoid、ReLU、GELU 到 SiLU/SwiGLU

这条演化线索不是“新函数全面淘汰旧函数”，而是研究者针对不同问题逐步改变归纳偏置：

- **Sigmoid / tanh** 把输出压到有限区间，适合概率、门控或需要有界状态的场景；但 $|x|$ 很大时导数接近 0，深层网络容易出现饱和。
- **ReLU** 让正半轴保持线性增长，缓解正区间饱和且计算便宜；代价是负半轴完全为 0，并在 0 处有硬拐点。
- **GELU** 保留“正值大致线性增长”的性质，同时把 0 附近改成平滑的概率式软门控。BERT、GPT 等 Transformer 系列使它广为人知。
- **SiLU / Swish** 定义为 $\mathrm{SiLU}(x)=x\sigma(x)$，同样是平滑且非单调的自门控函数。
- **SwiGLU** 不是单个标量激活，而是带门控的 FFN：一条分支产生内容，另一条 SiLU 分支决定内容通过多少。它在许多现代大语言模型中很常见，但需要额外投影，参数量和中间维度必须重新配平。

```math
\mathrm{SwiGLU}(x)
=\bigl(\mathrm{SiLU}(xW_g+b_g)\odot(xW_v+b_v)\bigr)W_o+b_o
```

下图把四个代表性标量函数及其导数画在同一坐标范围内。左图回答“一个数前向传播后变成什么”，右图回答“反向传播时梯度会乘上什么”。图中也能直接看出：Sigmoid 两端饱和；ReLU 的负半轴梯度为 0；GELU 和 SiLU 在 0 附近平滑，并在局部负半轴上出现小幅负导数。

![Sigmoid、ReLU、GELU、SiLU 的函数与导数比较](assets/activation_functions.svg)

对于当前这个教学型情感分类器，继续选择 **GELU** 更合适：它与原有两层 FFN 完全兼容，代码和参数量容易理解，也足以体现平滑激活的优势。SwiGLU 更适合作为后续对照实验，而不应在没有同步调整 $d_{ff}$ 和参数预算时直接替换 GELU。

#### 3.4 $\mathbf{W}_2$：特征融合与相消干涉
降维操作 $\mathbf{A}\mathbf{W}_2$ 将高维激活值线性组合回低维空间。
如果激活值 $\mathbf{A}$ 中存在负数（GELU 允许），降维时可以产生正负贡献的抵消。例如：
- 维度 A（正值 +5.0）：判断该词为“科技实体”。
- 维度 B（负值 -1.5）：判断该词为“可食用水果”。
- $\mathbf{W}_2$ 的线性组合可以将两者加权对冲，从而在当前语境（如“苹果手机”）下增强科技属性、削弱水果属性。

这种负值可以充当校正信号，是理解 GELU 的一种直观方式；但它不是 GELU 对 ReLU 的“绝对优势”。ReLU 的稀疏性、低计算成本在不少任务中同样有价值，最终效果还取决于网络结构、初始化、优化器和数据。

### 4. 前向传播数值追踪（微实例）

设极简维度 $d_{model}=2,d_{ff}=4$，输入向量 $\mathbf{x}=[1.0,-2.0]$。

**升维计算**（$\mathbf{W}_1$ 随机初始化）：$\mathbf{H}=\mathbf{x}\mathbf{W}_1=[1.1,-1.4,-1.7,1.0]$。

**GELU 门控（近似值）**：$\mathbf{A}=\mathrm{GELU}(\mathbf{H})\approx[0.95,-0.11,-0.08,0.84]$。

**降维计算**（$\mathbf{W}_2$ 随机初始化）：$\mathbf{Y}=\mathbf{A}\mathbf{W}_2\approx[0.416,0.037]$。

**观察结论**：原始输入 $[1.0,-2.0]$ 经过 FFN 后变为 $[0.416,0.037]$。其中小幅负值可以在降维时通过 $\mathbf{W}_2$ 充当“校正信号”，调整输出分布。这里的 $\mathbf{W}_2$ 数值未展开，因此例子只用于追踪维度与信息流，不是可独立复算的完整矩阵算例。

### 5. 反向传播与梯度动力学（训练层面）

设损失函数为 $\mathcal{L}$，最终输出为 $\mathbf{Y}$。反向传播时，误差信号首先流经 $\mathbf{W}_2$：

```math
\frac{\partial \mathcal{L}}{\partial \mathbf{W}_2} = \mathbf{A}^T \frac{\partial \mathcal{L}}{\partial \mathbf{Y}}
```

随后误差穿过 GELU 导数层，抵达 $\mathbf{W}_1$：

```math
\frac{\partial \mathcal{L}}{\partial \mathbf{W}_1} = \mathbf{x}^T \left( \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \cdot \mathbf{W}_2^T \right) \odot \text{GeLU}'(\mathbf{H})
```

**关键洞察**：激活函数的导数会逐元素调制传回 $\mathbf{W}_1$ 的梯度。ReLU 会令当前为负的隐藏单元产生零局部梯度；GELU 则提供连续变化的调制。二者都不能保证每个参数在每次迭代中获得非零梯度，GELU 的优势主要是软门控和平滑性，而不是“确保所有元素始终更新”。

### 6. 总结

前馈网络通过 **“升维解耦 -> 非线性门控 -> 降维聚合”** 的数学操作，将多头注意力提取的全局上下文信息，精炼为当前 Token 的深度语义表征。本项目选用 GELU，是在平滑性、成熟度、参数量和教学可读性之间作出的选择，而不是因为它在所有任务上都绝对优于 ReLU。FFN 是 Transformer 从线性加权组合扩展为复杂非线性映射的关键拼图。

---

## 六、Transformer Block：Post-LN、Pre-LN 与 Pre-RMSNorm

### 1. “Pre / Post”说的是归一化放在哪里

设一个注意力或 FFN 子层为 $F$，残差流输入为 $x$。原始 Transformer 使用 **Post-LN**：先计算子层并与残差相加，再做 LayerNorm。

```math
x_{l+1}=\mathrm{LN}\bigl(x_l+F(x_l)\bigr)
```

本项目代码使用 **Pre-LN**：先归一化，再把归一化后的结果送进子层，最后与未归一化的残差流相加。

```math
x_{l+1}=x_l+F\bigl(\mathrm{LN}(x_l)\bigr)
```

所以二者的核心差异并不是有没有 LayerNorm，而是恒等残差路径是否必须穿过 LayerNorm：

```text
Post-LN:  x ──> F ──> Add ──> LN ──> output
           └───────────┘

Pre-LN:   x ──> LN ──> F ──> Add ──> output
           └──────────────────┘
```

在本项目的一个完整编码器块中，有注意力和 FFN 两个子层，因此各自需要一个独立的归一化层：

```math
u=x+\mathrm{Dropout}\!\left(\mathrm{Attn}(\mathrm{LN}_1(x))\right)
```

```math
y=u+\mathrm{Dropout}\!\left(\mathrm{FFN}(\mathrm{LN}_2(u))\right)
```

$\mathrm{LN}_1$ 与 $\mathrm{LN}_2$ 不能简单共享参数，因为它们面对的是不同阶段、统计性质不同的隐藏状态。

### 2. 为什么最初会采用 Post-LN

2017 年原始 Transformer 写成 $\mathrm{LayerNorm}(x+F(x))$ 并不是一个“当时犯下、现在才发现”的低级错误。它延续了早期残差网络中“完成一个残差更新后，再把输出整理到稳定尺度”的直觉：每个子层交给下一层的结果都已经归一化，模块边界清楚；而且原论文只有 6 层编码器和 6 层解码器，配合学习率 warm-up，Post-LN 可以成功训练并取得突破性结果。

后来模型越堆越深，优化问题才变得突出。对 Post-LN 而言，跨越每一层的反向传播都要经过 LayerNorm 的雅可比矩阵；初始化和学习率不合适时，各层梯度尺度更敏感。Xiong 等人的分析指出，Post-LN 在初始化附近的输出层梯度可能很大，这也解释了为什么学习率预热对原始 Transformer 很重要。

### 3. Pre-LN 为什么更容易训练，但不是“绝对更优”

对 Pre-LN 的单个残差更新：

```math
x_{l+1}=x_l+F(\mathrm{LN}(x_l))
```

它对 $x_l$ 的导数可以概念性地写成：

```math
\frac{\partial x_{l+1}}{\partial x_l}
=I+\frac{\partial F}{\partial \mathrm{LN}(x_l)}
  \frac{\partial \mathrm{LN}(x_l)}{\partial x_l}
```

式子里的 $I$ 是恒等分支带来的直接梯度分量。它不需要穿过子层或 LayerNorm，因此深层网络通常更容易在训练初期保持合理的梯度尺度。这就是代码中 `residual + x` 的真正意义。

但“包含恒等分量”不等于“梯度完美无损”：完整梯度仍是多条路径的和，可能相互放大或抵消，训练稳定性还受初始化、残差尺度、学习率、优化器和数值精度影响。Pre-LN 主要改善的是**可优化性**；某些研究也观察到，经过仔细调参的 Post-LN 可能获得更好的最终表示或性能。因此工程上常见的判断是：

- 模型较深、希望降低训练敏感性时，优先采用 Pre-LN。
- 若要复现原始 Transformer/BERT，或有成熟的 warm-up、初始化方案，可以保留 Post-LN。
- 不应仅凭“Pre-LN 更新”就宣称模型一定能稳定堆到任意深度。

本项目是从零实现的教学型情感分类器，数据量与调参预算有限，所以代码保留 **Pre-LN + final LayerNorm**：前者让训练更稳，最后的 `final_norm` 则把经过多次残差累加的最终表示整理到较稳定的尺度后再交给分类头。

### 4. LayerNorm 与现代常用的 RMSNorm

LayerNorm 会先减去特征均值，再除以标准差：

```math
\mathrm{LN}(x_i)
=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_i
```

```math
\mu=\frac{1}{d}\sum_{i=1}^{d}x_i,
\qquad
\sigma^2=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
```

RMSNorm 认为“重新居中”未必必需，只按均方根调整尺度：

```math
\mathrm{RMSNorm}(x_i)
=\gamma_i\frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d}x_j^2+\varepsilon}}
```

因此 RMSNorm 少了均值减法，形式更简单，已被 LLaMA 等许多现代大模型采用。需要分清两个正交问题：**Pre-LN / Post-LN 是归一化的位置，LayerNorm / RMSNorm 是归一化的算法**。现代模型中常见的其实是 **Pre-RMSNorm**：位置沿用 pre-norm，算子换成 RMSNorm。

当前代码仍保留 `nn.LayerNorm`，理由是 PyTorch 原生、概念完整、对这个小型分类任务足够稳健，也便于和原始 Transformer 对照。若后续做消融实验，可以只把 `norm1`、`norm2` 和 `final_norm` 换成 RMSNorm，其他残差顺序不需要改变；但在没有实验结果前，不把“更常见于新模型”等同于“在本数据集上一定更好”。

### 5. 本节参考文献

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：原始 Transformer 与 Post-LN 结构。
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：分析 Post-LN、Pre-LN、初始化梯度与 warm-up。
- Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)：RMSNorm 的定义与动机。
- Hendrycks and Gimpel, [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415)：GELU 的原始定义。
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)：GEGLU、SwiGLU 等门控 FFN 变体。


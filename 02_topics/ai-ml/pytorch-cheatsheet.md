
# task 1 
**学习内容**：张量维度变换、Embedding、前反向传播、RMSNorm

**学习心得**：有了codex的帮助之后，很久没有自己来写代码了。回到大模型基础算法，感觉非常生疏，permute和reshape的使用、矩阵转置transpose、索引与布尔索引的原理。甚至是线性层求梯度，都有点卡顿的感觉。做完题，分析参考答案和自己答案的异同，学到了一些不一样的东西。最后再把那些东西回顾一遍，感觉对这些知识点多了一分掌控感、也感觉自己又进步了一点。
# PyTorch 

> 根据今天用到的pytorch函数，回顾了之前学过的知识。把一些函数捡起来，贴出常见用法。

---

## 目录

1. [形状操作](#1-形状操作)
2. [索引](#2-索引)
3. [数学运算](#3-数学运算)
4. [初始化](#4-初始化)
5. [数据类型](#5-数据类型)
6. [模型组件](#6-模型组件)
7. [自动求导](#7-自动求导)

---

## 1. 形状操作

### `reshape` — 重新排列形状

> 把同一堆数据，按新的行×列摆整齐。总元素数必须相等。

```python
x = torch.arange(12).reshape(3, 4)    # (12,) → (3, 4)
x = x.reshape(-1, 512)                 # 自动推算某一维
```

**Transformer 里**：把 `(B, S, D)` 压成 `(B*S, D)` 过全连接层。

### `permute` — 交换轴

> 不改变数据本身，只改变"从哪个方向看"。

```python
x = torch.randn(2, 3, 4)
x.permute(1, 0, 2)                    # (2, 3, 4) → (3, 2, 4)
```

**Transformer 里**：Multi-Head Attention 拆完头后把 head 维度提到前面——`(B, S, H, d) → (B, H, S, d)`。然后算完 attention 再 permute 回去。

### `transpose` / `.T` — 交换两个轴

> `transpose` 是 `permute` 的特例，只换两个轴。

```python
x = torch.randn(2, 3)
x.T                                   # (2, 3) → (3, 2)，仅限二维
x.transpose(-2, -1)                   # 交换最后两维，高维也适用
```

**Transformer 里**：`K.transpose(-2, -1)` ——把 `(S, D)` 变成 `(D, S)`，为 `Q @ K^T` 做铺垫。

### `.shape` / `.size()` — 获取维度

```python
x = torch.randn(2, 3, 4)
x.shape          # torch.Size([2, 3, 4])
x.shape[-1]      # 4 — 最后一维大小
len(x.shape)     # 3 — 张量是几维的
```

---

## 2. 索引

### 基础索引

```python
x[0]              # 第 0 行
x[0, 2]           # 第 0 行第 2 列
x[:, -1, :]       # 所有 batch 的最后一行
x[:3]             # 前 3 行
```

### 布尔索引

```python
x[x < 0] = 0      # 所有负数置零（手写 ReLU）
x[x > 0]          # 选出所有正数
```

### 用张量做索引 — `(V, D)` → `(B, S, D)`

> **核心规则**：`source[indices]` 的结果形状 = `indices.shape + source[1:]`。PyTorch 底层把索引形状替换掉 `source` 的第 0 维。

```python
vocab = torch.randn(50000, 512)         # 词表 (V, D)
ids = torch.randint(0, 50000, (2, 10))  # (B, S)

x = vocab[ids]                          # (2, 10, 512)
# 每个 token id 去查表里对应的 512 维向量
```

**这就是 `nn.Embedding` 的底层实现。**

---

## 3. 数学运算

### 矩阵乘法 `@` / `matmul`

> 规则：`(..., m, n) @ (..., n, p) → (..., m, p)`。前面维度自动广播，最后两维做矩阵乘。

```python
a @ b                     # 最推荐写法
torch.matmul(a, b)        # 函数形式

# 限制版本（一般不用）
torch.mm(a, b)            # 必须严格二维
torch.bmm(a, b)           # 必须严格三维
```

**Transformer 里**：
```python
scores = Q @ K.transpose(-2, -1)    # (B, H, S, d) @ (B, H, d, S) → (B, H, S, S)
out = attn @ V                       # (B, H, S, S) @ (B, H, S, d) → (B, H, S, d)
out = out @ W_o                      # 输出投影
```

| 公式部分 | 代码 |
|---|---|
| $QK^T$ | `Q @ K.transpose(-2, -1)` |
| $\frac{1}{\sqrt{d_k}}$ | `/ math.sqrt(d_k)` 或 `* torch.rsqrt(torch.tensor(d_k))` |
| softmax | `torch.softmax(..., dim=-1)` |
| $\times V$ | `@ V` |

——**一行 Attention 公式全部凑齐。**

### `sum` — 求和

> `dim` = 沿着哪一维压扁。`keepdim=True` = 压了但保留占位维度。

```python
x.sum(dim=1)                       # (2, 3) → (2,)
x.sum(dim=1, keepdim=True)         # (2, 3) → (2, 1)
x.sum(dim=-1)                      # 最后一维求和
```

### `mean` — 求均值

> 和 `sum` 规则完全一样，只是加完除以个数。

```python
x.mean()                           # 全张量均值
x.mean(dim=-1, keepdim=True)       # 沿最后一维取均值

# LayerNorm 内部
mean = x.mean(dim=-1, keepdim=True)
x = x - mean                        # 零中心化
```

### `sqrt` / `rsqrt` — 开根号 / 倒数开根号

```python
torch.sqrt(x)       # √x
torch.rsqrt(x)      # 1/√x（比 sqrt 再取倒数更快更稳）
math.sqrt(d_k)      # 标量用 math
```

### 平方

```python
x ** 2               # 最直接
x.pow(2)
torch.square(x)
```

---

## 4. 初始化

### 全 1 / 全 0 / 全填

```python
torch.ones(2, 3)
torch.zeros(2, 3)
torch.full((2, 3), 42.0)

torch.ones_like(x)       # 和 x 同形状的全 1
torch.zeros_like(x)
```

### 权重正态初始化

```python
embed.weight.data.normal_(mean=0.0, std=0.02)
```

| 部分 | 含义 |
|---|---|
| `weight` | Embedding 或 Linear 的权重张量 |
| `.data` | 绕过 autograd 记录（初始化不是学习） |
| `.normal_()` | 原地正态分布填充（下划线 = in-place） |

Transformer / nanoGPT 里标准写法：`std=0.02`。

其他常见初始化：
```python
embed.weight.data.uniform_(-0.1, 0.1)
nn.init.xavier_uniform_(linear.weight)
nn.init.kaiming_normal_(linear.weight)
```

---

## 5. 数据类型

```python
x.float()                # → float32（半精度转全精度的标准方式）
x.half()                 # → float16
x.bfloat16()             # → bfloat16
x.double()               # → float64
x.to(torch.float32)      # 等价写法
```

---

## 6. 模型组件

### `nn.Embedding(num_embeddings, embedding_dim)`

> 把 "第几个 token" 变成 "这个 token 是什么意思"。**没有矩阵乘法——就是查表。**

```python
embed = nn.Embedding(50000, 512)          # 5 万词表，每词 512 维
x = embed(input_ids)                       # (B, S) → (B, S, 512)
```

底层等价于 `vocab[input_ids]`（见 [§2 索引用法](#用张量做索引--vd--bsd)）。参数 `padding_idx=0` 让第 0 号 token 永远全零、不参与梯度更新。

### `nn.Parameter(tensor)`

> 把普通张量**注册成可学习参数**——告诉 optimizer "训练的时候更新它"。

```python
x = torch.randn(512, 512)                       # 普通张量，optimizer 不管
x = nn.Parameter(torch.randn(512, 512))          # 可学习，optimizer 会自动找到并更新它
```

`nn.Linear` 和 `nn.Embedding` 里的 `weight` / `bias` 底层全是 `nn.Parameter`。

---

## 7. 自动求导

### `ctx.save_for_backward` — 自定义算子传参

> `torch.autograd.Function` 的 `forward` 和 `backward` 是两个独立函数，**唯一合法的传话方式**。

```python
class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        mask = (x > 0)
        ctx.save_for_backward(mask)          # 存起来
        return x * mask

    @staticmethod
    def backward(ctx, grad_output):
        mask, = ctx.saved_tensors             # 取出来（注意逗号解包）
        return grad_output * mask
```

规则：只能存张量；非张量挂 `ctx.xxx = value`；取回来是 tuple 需要解包。


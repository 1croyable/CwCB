# SphBind

[English](../README.md)

SphBind 是一个 PyTorch 循环序列模型。它把历史值保存在固定大小的记忆中，序列变长时记忆的大小保持不变。我们想解决的问题是，同一个注意力头里的各个值通道能否共用一个地址，同时从记忆中读出不同的信息？

每层先对输入做 Q/K/V 线性投影，再接宽度为 4 的因果卷积。线性层和 softmax 生成每个头共享的基础地址，各 value 通道用自己的球面绑定向量细化地址。查询先从旧记忆读出内容，键和值再用门控 Delta 规则更新记忆。记忆读出和 SwiGLU 的输出分别通过残差连接加回当前 token。

## 安装与使用

在仓库根目录运行 `pip install .`。如需 CUDA 加速，请安装支持 CUDA 的 PyTorch。

```python
import torch
from sphbind import SphBindModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SphBindModel(64, heads=4, layers=2, ffn_dim=128).to(device)
features = model(torch.randn(8, 12, 64, device=device))
```

模型接受 `[批量, 时间, 特征]` 的序列，也接受 `[批量, 特征]` 的单步输入。需要预测时可以在输出特征后接任务头。流式运行时，把 `model.forward_with_state(segment, state)` 返回的状态传给下一段。显卡和模型配置满足条件时会自动使用 CUDA 加速，循环记忆默认采用 FP32。

基础地址和球面码维数分别用 `address_dim` 和 `binding_dim` 配置。只需生成球面码时可用 `SphericalBinding(heads, head_dim, binding_dim)`，需要接入完整记忆层时可用 `SphBind(d_model, heads=heads)`，两者都可从 `sphbind` 导入。在支持的显卡上，原生 CUDA 扫描会按配置维数编译。其他环境在输入所在设备上使用 PyTorch 实现。

## 在 PyTorch 中独立使用 SphBind

可以直接传入各个维度。该层返回与输入同形状的特征，每次普通调用都从空记忆开始。

```python
import torch
from torch import nn
from sphbind import SphBind

model = nn.Sequential(
    nn.Linear(128, 64),
    SphBind(64, heads=4, address_dim=8, binding_dim=8),
    nn.LayerNorm(64),
    nn.Linear(64, 10),
)
outputs = model(torch.randn(8, 12, 128))
```

流式处理时显式传递状态。把模块和输入移到支持的 CUDA 设备后，会自动使用原生 CUDA 实现。

```python
import torch
from sphbind import SphBind

layer = SphBind(64, heads=4)
first_segment = torch.randn(8, 6, 64)
next_segment = torch.randn(8, 6, 64)
first_output, state = layer.forward_with_state(first_segment)
next_output, state = layer.forward_with_state(next_segment, state)
```

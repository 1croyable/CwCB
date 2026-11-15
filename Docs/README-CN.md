# RayBind

[English](../README.md)

RayBind 是一个 PyTorch 循环序列模型。它把历史值保存在固定大小的记忆中，序列变长时记忆的大小保持不变。我们想解决的问题是，同一个注意力头里的各个值通道能否共用一个地址，同时从记忆中读出不同的信息？

在每个头中，键和查询都会对一组可学习的参考方向计算权重，这些方向称为射线。头内的通道共享这组权重，但各自把地址和自己的单位绑定向量组合起来，因此可以在同一地址上使用不同的方式读写。每一层先读取旧记忆，将读出结果以残差形式加到当前 token 上，再更新记忆供后续 token 使用。

## 安装与使用

在仓库根目录运行 `pip install .`。如需 CUDA 加速，先安装支持 CUDA 的 PyTorch，再运行 `pip install ".[cuda]"`。

```python
import torch
from raybind import RayBind, RayBindConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = RayBindConfig(d_model=64, heads=4, layers=2, ffn_dim=128)
model = RayBind(config).to(device)
features = model(torch.randn(8, 12, 64, device=device))
```

模型接受 `[批量, 时间, 特征]` 的序列，也接受 `[批量, 特征]` 的单步输入。需要预测时可以在输出特征后接任务头。流式运行时，把 `model.forward_with_state(segment, state)` 返回的状态传给下一段。显卡和模型配置满足条件时会自动使用 CUDA 加速，循环记忆默认采用 FP32。

## MNIST 示例

安装与 PyTorch 版本匹配的 `torchvision`，然后运行：

```sh
python examples/mnist/train.py
```

示例把展平后的整张图直接输入四层 RayBind，再用线性层分类。在 RTX 3060 上训练 8 轮后，完整 MNIST 测试集准确率为 **98.34%**。下图从测试集为 0 到 9 各取一张，首行为原图，下面四行依次为各层的输出。每张图都是从空记忆开始的单步输入，图中的变化来自前馈残差更新。脚本将生成的图片保存到 `_runs/mnist/layer_outputs.png`。

![MNIST 原图与 RayBind 四层的输出](Imgs/mnist_layers.png)

## 复现论文实验

完整复现使用 Linux、支持 BF16 的显卡、PyTorch 2.12 和 CUDA 13。

```sh
pip install ".[cuda]" -r examples/paper/requirements.txt
python examples/paper/reproduce.py
```

单独复现某项实验时，可运行 `python examples/paper/reproduce.py --experiment pg19`，把 `pg19` 换成下表中的实验名。

| 实验名 | 内容 |
| --- | --- |
| `wikitext` | WikiText-103 主实验、身份参数化对照与流式评估 |
| `context64` | 长度为 64 的 WikiText-103 对照实验，包括 Gated Delta 基线 |
| `small-generation` | 小模型的首 token 延迟和生成延迟 |
| `recall` | 关联检索、容量、延迟、覆盖及训练设置检查 |
| `binding` | 共享绑定与通道绑定、静态读取与几何读取的对照 |
| `injection` | 内容写入旋转消融 |
| `two-key` | 双键检索与 WikiText-103 对照 |
| `pg19` | 四个约 3 亿参数模型的对照、匹配后缀长度外推与生成测时 |

脚本会解包实验代码，并将输出保存在 `_runs/`。论文中已报告的数据可直接查看 [结果表和 CSV](../examples/paper/reported/)。

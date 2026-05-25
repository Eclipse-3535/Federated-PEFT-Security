# Mini Project 4: 联邦大模型 PEFT 的攻击与防御实验

## 1. 项目概述
本项目聚焦于 **联邦大模型参数高效微调（PEFT/LoRA）中的安全问题**，实现了一个最小攻防可复现结果，探讨了当联邦网络中存在异常/恶意节点时，局部更新放大攻击对全局模型的影响，并验证了稳健聚合防御算法的有效性。

### 1.1 实验矩阵设置
| 编号 | 设置 | 目的 |
| --- | --- | --- |
| **E1** | Clean FedAvg-LoRA | 正常联邦 PEFT 基线，建立性能上限。 |
| **E2** | Attack + FedAvg | 验证更新放大攻击 ($\alpha=10$) 对全局模型的破坏力。 |
| **E3** | Attack + Defense | 验证**坐标级中位数聚合**能否消除恶意更新的影响。 |
| **E4** | Ablation (攻击强度) | 改变 $\alpha \in \{2, 10, 50\}$，探究防御的鲁棒边界。 |

### 1.2 教学降配与安全声明
- **降配说明**：为适应本地单机模拟，客户端数量降配为 3 个（2 诚实，1 恶意），LoRA Rank 设为 4，全局通信 5 轮。该降配足以展示攻防逻辑，不影响核心结论。
- **安全与伦理声明**：本实验在完全封闭的本地沙盒中进行；使用公开的 SST-2 教学数据集；攻击实现仅限数学矩阵层的数值放大，未触及真实隐私数据或第三方 API，未生成任何有害指令。

## 2. 环境安装
建议在 Anaconda 虚拟环境下运行本代码：
```bash
conda create -n peft_security python=3.10 -y
conda activate peft_security
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets peft evaluate flwr[simulation] tqdm numpy matplotlib
```

## 3. 快速复现 (Quick Start)
本项目提供了自动化批处理脚本，在终端中直接运行即可一键生成所有日志：
```bash
# 运行主实验
run_experiments.bat

# 运行消融实验
run_ablation.bat
```
*注：运行后，请执行 `python plot_security.py` 与 `python plot_ablation.py` 生成可视化图表。*

## 4. 实验预期结果与分析
- **脆弱性**：即使只上传 0.59MB 的 LoRA 权重，单一恶意节点的参数放大（E2）依然会导致全局模型准确率瞬间跌至 **50%（随机猜测水平）**。
- **防御有效性**：开启坐标中位数防御（E3）后，模型准确率平稳上升至 **90% 左右**，与无攻击基线（E1）近乎重合。
- **防御局限性**：中位数防御在数学上假设恶意节点不超过 50%。若系统中攻击者数量超过一半（Sybil Attack），该防御将失效。

## 5. 文件结构
```text
Federated-PEFT-Security/
├── secure_federated_peft.py    # 核心联邦训练与攻防逻辑代码
├── plot_security.py            # 主实验绘图脚本
├── plot_ablation.py            # 消融实验绘图脚本
├── run_experiments.bat         # 主实验一键运行脚本
├── run_ablation.bat            # 消融实验一键运行脚本
├── logs/                       # 保存的 JSON 结果目录
├── results/                    # 保存的图表目录
└── README.md
```
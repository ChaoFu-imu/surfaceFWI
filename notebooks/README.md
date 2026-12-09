# Notebooks

本文件夹提供 SurfFWI 的训练与测试评估流程参考 notebook。

## 文件说明

| Notebook | 内容 | 依赖 |
| :--- | :--- | :--- |
| `train.ipynb` | SurfFWI 训练流程：配置参数 → 测试 1 个 epoch 确认能训通 → 正式训练 | `seisinvnet_train.py`（未公开） |
| `test_3000.ipynb` | 3000 个测试样本反演评估：输出 MAE / MSE / SSIM / MSSIM | `test_3000.py`（未公开） |

## 说明

- 这两个 notebook 引用的训练/评估脚本（`seisinvnet_train.py`、`test_3000.py`）**不随本仓库公开**，notebook 仅作流程参考，不可直接运行。
- 可复现的部分（数据加载、正演）请使用本仓库根目录的 `forward.py`。
- 数据集统一使用 `shield_15000.npy`（15000 个 Vs 速度模型，8 个地质家族）。

# 本机环境检查记录

检查时间：2026-07-14

## 已发现工具

| 工具 | 状态 |
| --- | --- |
| Python | 3.14.3 |
| pip | 已安装 |
| Git | 2.54.0.windows.1 |
| Kaggle CLI | 已安装，可通过 `python -m kaggle` 使用 |
| Kaggle 认证 | 已配置并验证 |
| GitHub CLI `gh` | 未发现 |
| Conda | 未发现 |
| uv | 未发现 |
| VS Code `code` 命令 | 未发现 |
| NVIDIA GPU | RTX 5060 Laptop GPU, 8 GB VRAM |

## 已发现 Python 包

| 包 | 状态 |
| --- | --- |
| numpy | 2.4.3 |
| pandas | 3.0.1 |
| scikit-learn | 1.8.0 |
| scipy | 1.17.1 |
| matplotlib | 3.10.8 |
| seaborn | 0.13.2 |
| jupyterlab | 4.5.6 |
| torch | 2.11.0+cpu |
| lightning | 2.6.1 |

## 当前缺口

- PyTorch 是 CPU 版，暂不能直接使用本机 GPU 训练深度学习模型；
- `xgboost`、`lightgbm`、`catboost`、`optuna`、`shap` 等竞赛常用库未安装；
- 只有 Python 3.14，部分机器学习包可能仍对 Python 3.12/3.13 支持更稳。

## 建议

第一阶段先用已有 `pandas` + `scikit-learn` 跑通 baseline。若选择结构化数据比赛，再安装 advanced stack。若选择图像/NLP 比赛，建议单独配置 CUDA 版 PyTorch 或使用 Kaggle Notebook GPU。

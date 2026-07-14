# Kaggle 参赛与 GitHub 项目总策略

> 历史初版规划。当前执行状态和止损线以 `docs/05_next_actions_zh.md` 与 `docs/07_competition_reaudit_2026-07-14_zh.md` 为准。

当前日期：2026-06-20  
目标：在 2026 年 9 月申请理工科港硕前，形成一个能写进 CV、能放进 GitHub、能在面试中讲清楚的 Kaggle 项目。

## 总原则

这个项目的目标不是单纯追求一次很高的排行榜名次，而是展示你具备以下能力：

- 把真实数据问题拆解成可执行任务；
- 建立可靠的验证方案，而不是只追 Public Leaderboard；
- 用实验记录说明模型为什么提升或失败；
- 写出可复现代码和清晰文档；
- 将技术结果转化为申请材料中的可信项目经历。

## 推荐赛题类型

优先级从高到低：

1. Tabular / structured data competition
   - 适合用 `scikit-learn`、LightGBM、CatBoost、XGBoost 做强 baseline；
   - 训练成本低，能快速迭代；
   - 最容易展示特征工程、交叉验证、误差分析。

2. Time series / forecasting competition
   - 适合申请数据科学、金融工程、工业工程、运筹优化方向；
   - 需要更强的验证设计，项目含金量高；
   - 风险是周期略长，必须控制范围。

3. Computer vision competition
   - 本机有 8 GB 显存 GPU，可以做小模型微调；
   - GitHub 展示效果强；
   - 风险是训练、调参、数据处理更耗时。

4. NLP / multimodal competition
   - 适合 AI 方向；
   - 需要谨慎选择数据规模，避免被算力卡住；
   - 可以使用 Kaggle Notebook 或云端 GPU 补充训练。

## 不建议选的赛题

- 截止时间早于 2026-07-10，除非只是练手；
- 数据极大且本地无法快速迭代；
- 需要复杂领域知识但你无法在 1-2 周内补齐；
- 评价指标不透明，难以写出清晰验证方案；
- 讨论区已有高度成熟 solution，自己只能照抄。

## 推荐时间线

### 第 0 阶段：今天到 2026-06-23

- 配置 Kaggle API token；
- 筛选 3-5 个候选赛题；
- 用评分表选择一个主赛题，一个备用赛题；
- 建立 GitHub 仓库和项目看板；
- 完成 README、COMPETITION、环境报告初版。

### 第 1 阶段：2026-06-24 到 2026-07-03

- 下载数据；
- 做 EDA notebook；
- 实现可复现 baseline；
- 提交第一版 Kaggle submission；
- 写第一篇实验记录。

输出物：

- `notebooks/01_eda.ipynb`
- `outputs/submissions/baseline.csv`
- `reports/experiments.md`
- GitHub 第一个可展示版本

### 第 2 阶段：2026-07-04 到 2026-07-17

- 优化验证方案；
- 做缺失值、异常值、泄漏检查；
- 建立特征工程 pipeline；
- 引入更强模型或集成；
- 每 2-3 天提交一次 Kaggle 结果。

输出物：

- 稳定的 CV/LB 对照表；
- 至少 5 个实验版本；
- 一份错误分析或分群分析。

### 第 3 阶段：2026-07-18 到 2026-08-07

- 进行系统调参；
- 评估模型融合；
- 做可解释性分析；
- 固化最终训练脚本；
- 保留 1-2 个干净 notebooks 用于展示。

输出物：

- `src/` 中的可复用 pipeline；
- `reports/final_analysis.md`;
- 最终或接近最终提交文件。

### 第 4 阶段：2026-08-08 到 2026-08-24

- 整理 GitHub README；
- 补充架构图、实验表、结果图；
- 写 CV bullet 和项目介绍；
- 准备面试问答；
- 如果比赛仍未结束，冻结一个稳定版本作为申请版。

输出物：

- GitHub release/tag：`application-ready-v1`
- CV 项目描述；
- 2 分钟英文项目 pitch；
- 5-8 个常见面试问题答案。

### 第 5 阶段：2026-08-25 到 2026-09-10

- 根据申请项目方向微调叙述；
- 如果排行榜更新，补充最终成绩；
- 准备申请材料中的项目链接；
- 检查仓库是否无敏感文件、无大数据文件、无无关草稿。

## 每周节奏

- 周一：确定本周实验目标；
- 周二到周四：实现、训练、提交；
- 周五：整理实验记录和结果图；
- 周六：复盘并更新 README；
- 周日：轻量补文档，不建议重构大代码。

## 申请材料中的最终表达

目标表达不是“参加 Kaggle 比赛”，而是：

> Built a reproducible machine learning pipeline for a real-world Kaggle competition, including validation design, feature engineering, model comparison, error analysis, and leaderboard submission; packaged the project as a clean GitHub portfolio for graduate application review.

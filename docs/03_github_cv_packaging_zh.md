# GitHub 与 CV 包装指南

## GitHub README 应该回答的问题

1. 这个比赛解决什么问题？
2. 数据是什么形态？
3. 评价指标是什么，为什么适合？
4. 你如何设计验证方案？
5. baseline 是什么？
6. 哪些改动带来了提升？
7. 最终结果是什么？
8. 如何复现？
9. 项目还有哪些可以继续改进？

## README 推荐结构

```text
# Project title

## Overview
## Competition and Metric
## Data
## Method
## Validation Strategy
## Experiments
## Results
## Reproducibility
## What I Learned
## Next Steps
```

## CV Bullet 模板

英文版本：

```text
Built a reproducible machine learning pipeline for a Kaggle competition, covering EDA, validation design, feature engineering, model comparison, and leaderboard submission; documented experiments and packaged the project as a GitHub portfolio for graduate application review.
```

如果最终成绩较好：

```text
Achieved top X% / rank X of Y teams in a Kaggle competition by developing a reproducible ML pipeline with robust cross-validation, feature engineering, model ensembling, and error analysis.
```

如果最终排名一般但项目质量高：

```text
Developed an end-to-end Kaggle ML project emphasizing reproducibility and analytical rigor, including baseline modeling, cross-validation, experiment tracking, failure analysis, and clear GitHub documentation.
```

中文版本：

```text
完成一个端到端 Kaggle 机器学习项目，覆盖数据探索、验证方案设计、特征工程、模型对比、排行榜提交与误差分析，并将实验过程整理为可复现 GitHub 项目，用于展示数据建模和工程化能力。
```

## 面试中要能讲清的 8 个问题

1. 为什么选择这个比赛？
2. 评价指标是什么，它和业务目标有什么关系？
3. 你如何避免过拟合 Public Leaderboard？
4. baseline 为什么这样设计？
5. 哪个特征或模型改动最有效？
6. 哪些实验失败了，原因是什么？
7. 你的最终 pipeline 如何复现？
8. 如果再多两周，你会怎么继续改进？

## 不要在 GitHub 上出现的内容

- `kaggle.json`；
- API token；
- 未授权数据；
- 大型原始数据；
- 大量无解释的临时 notebooks；
- 只复制公开方案但没有个人分析；
- 没有结论的排行榜截图。


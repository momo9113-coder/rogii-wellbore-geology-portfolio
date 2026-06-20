# 赛题选择报告

当前日期：2026-06-20  
目标：服务 2026 年 9 月理工科港硕申请，形成可展示的 Kaggle + GitHub 项目。

## 结论

主赛题选择：

> ROGII Wellbore Geology Prediction  
> https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction

备用赛题：

> AI Agent Security: Multi-Step Tool Attacks  
> https://www.kaggle.com/competitions/ai-agent-security-multi-step-tool-attacks

## 为什么选 ROGII

ROGII 是 Featured 赛题，奖金 50,000 USD，截止时间为 2026-08-05 23:59 UTC。这个时间点很适合 9 月申请：7 月完成主要建模，8 月前半段提交和复盘，8 月后半段整理 GitHub、CV bullet 和面试故事。

官方任务是根据水平井轨迹、地质层面、测井数据和垂直参考井，预测水平井评价区的 `TVT`。评价指标是 RMSE，提交格式为 `id,tvt`。

这个赛题比入门赛更适合作为申请项目，因为它可以展示：

- 工程数据建模能力，而不是只在标准教学数据上训练模型；
- 对物理意义和业务背景的理解；
- 分组验证和防止数据泄漏的意识；
- 特征工程、模型比较、误差分析、不确定性评估；
- 把复杂数据结构整理成可复现 pipeline 的工程能力。

## 候选赛题对比

| 赛题 | 截止时间 | 类型 | 优点 | 风险 | 结论 |
| --- | --- | --- | --- | --- | --- |
| ROGII Wellbore Geology Prediction | 2026-08-05 | Featured / Engineering ML | 工程叙事强，指标清楚，可解释性好，适合 CV | 数据结构较复杂，需要先理解井级文件 | 主赛题 |
| AI Agent Security: Multi-Step Tool Attacks | 2026-09-01 | Featured / AI Security | 热门、AI 方向强、差异化高 | 任务不确定性更高，可能更偏 agent 工程与安全评测 | 备用 |
| Pokemon TCG AI Battle | 2026-08-16 | Featured / Simulation | 有趣，可展示策略与模拟 | 与理工科港硕通用叙事较弱，游戏背景解释成本高 | 暂不选 |
| ARC Prize 2026 | 2026-11 | Featured / AGI Reasoning | 含金量高，前沿 | 周期过长，不适合 9 月前稳定产出 | 暂不选 |
| Getting Started 系列 | 2030 | 入门练习 | 容易完成 | 含金量不足，竞争力弱 | 仅用于练手 |

## 当前阻塞

Kaggle CLI 已经认证成功，也可以读取比赛列表和公开页面。但下载 ROGII 数据时返回 403。原因很可能是账号还没有在网页上点击 Join Competition / Accept Rules。

需要在浏览器打开：

https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction

然后点击加入比赛并接受规则。完成后，本项目可以继续执行：

```powershell
cd C:\Users\w\Desktop\kaggle
powershell -ExecutionPolicy Bypass -File scripts/download_rogii.ps1
```

## 首周工作计划

### Day 1

- 接受 Kaggle 规则；
- 下载任务说明、sample submission 和全部数据；
- 检查每口井的文件结构；
- 生成数据清单和基本统计。

### Day 2

- 建立井级 EDA notebook；
- 理解 `TVT_input` 的缺失区间；
- 明确 train/test 中可用特征；
- 实现 naive baseline：插值、前后填充或参考井映射。

### Day 3

- 实现 grouped validation；
- 确保按 well 分组切分，避免同一口井泄漏；
- 记录 baseline RMSE。

### Day 4-5

- 增加轨迹特征：`MD` 差分、空间坐标差分、局部斜率、曲率、与地层面的相对位置；
- 增加测井特征：`GR` 滚动统计、局部梯度；
- 比较线性模型、随机森林/梯度提升模型。

### Day 6-7

- 生成第一版 Kaggle submission；
- 更新 README、实验表和 CV 草稿；
- 提交 Git 版本。


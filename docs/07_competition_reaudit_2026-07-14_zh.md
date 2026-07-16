# ROGII 选赛方向复审

复审日期：2026-07-14

## 结论

继续 ROGII Wellbore Geology Prediction，不更换主赛题。

这不是因为已经投入很多，而是因为它仍然最符合当前作品集目标：Featured 工程问题、可量化结果、真实数据结构、能展示验证设计和物理合理性。相较普通 Playground 表格赛，这种项目更能展示从数学建模到工程交付的完整能力。

## 当前事实

- 比赛截止：2026-08-05 23:59 UTC；
- 当前队伍数：4,986；
- 首次提交分数：15.883；
- 当前 v006 分数：9.927；
- 当前排名：2,739 / 4,986，约为前 54.9%；
- 前 50% 门槛：9.533；
- 前 30% 门槛：7.540；
- 前 20% 门槛：7.224；
- 榜首：4.859。

当前成绩仍不能写成 `top 50%`，但已经能作为工程项目的量化证据：Public RMSE 从 15.883 降至 9.927，累计下降 37.5%，并有固定 discovery/holdout、五折 OOF、失败实验和 notebook-only 部署证据。

## 2026-07-16 检查点更新

- v006 的五折 OOF 为 10.8834，冻结 579 井 holdout 为 11.1830；
- v006 Public LB 为 9.927，方向与冻结 holdout 一致；
- 距前 50% 还差 0.394 RMSE 和 246 个名次；
- 原检查点中的“有清晰证据表明空间/对齐信号能持续降低逐井误差”已经满足；
- 因此保留最多一轮 v007，但必须引入独立信号，不能继续针对已解封 holdout 调整 v006 gate。

## 为什么不换到 Playground S6E7

Playground S6E7 是健康状态三分类，数据规模适中、balanced accuracy 指标清楚，确实更容易在 7 月底前做出完整表格项目。但它的弱点也明显：教学型、同质化高、工程背景较薄。若完全切换，短期排名可能更好，但对港校就业导向授课硕士的差异化帮助未必高于一个做扎实的 Featured 工程项目。

## 为什么不换到 Agent 类比赛

- Autonomous Agent Prediction Beta 是实验性新赛制，需要提交 agent 配置、prompt、tools 和 skills，评价波动与平台风险都较高；
- AI Agent Security 截止到 2026-09-01，几乎和申请时间重合，不利于形成稳定的最终结果；
- 两者题材新，但会把时间消耗在赛制和 agent 工程上，不一定能体现数学建模优势。

## ROGII 仍然可做的理由

公开讨论显示：

- 普通 tabular 方法经过正确输入处理可以达到约 7 分；
- 非表格的信号对齐方法也能达到约 7.1；
- CV 在 6 分以上时与 Public LB 有一定相关性；
- 关键更像是井级验证、输入特征构造、坏井处理和 typewell 对齐，而不是纯粹堆大模型。

这与数学专业的信号处理、函数对齐、误差分析和优化能力相匹配。

## 继续投入的止损线

### 2026-07-21 检查点

满足至少一项：

- 可信井级 CV <= 9.5；
- Public LB <= 9.533，即进入前 50%；
- 有清晰证据表明 typewell/GR 对齐能持续降低逐井误差。

若全部未达到，不再追求排行榜名次。保留 ROGII，转为强调严谨验证、失败分析和工程实现的 case study，并把时间投入其他 GitHub 项目。

### 2026-07-27 检查点

- 目标：Public LB <= 7.540，约前 30%；
- 可接受：Public LB 接近 9.533，且仓库有强验证、误差分析和可复现 pipeline；
- 不建议为了榜单继续做无解释的大规模 blend。

## 对申请的正确表述

在达到可引用排名前，不写 `top X%`。当前可以写：

> Developed a reproducible engineering-ML pipeline for a Featured Kaggle competition, reducing Public RMSE by 37.5% through leakage-controlled well-level validation, physics-informed filtering, spatial formation transfer, and notebook-only deployment.

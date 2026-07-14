# 执行清单

> 当前状态：环境、Kaggle 认证、主赛题、数据下载、baseline 和首次提交已经完成。后续执行以 `docs/05_next_actions_zh.md` 为准。

## A. 环境与账号

- [x] 配置 Kaggle 认证；
- [x] 安装 `kaggle` CLI；
- [ ] 确认 GitHub 仓库已创建；
- [x] 确认本地 Git 用户名和邮箱；
- [x] 运行 `python scripts/check_environment.py`；
- [x] 将环境报告提交到 Git。

## B. 选赛

- [ ] 列出 3-5 个候选赛题；
- [ ] 使用 `docs/01_competition_selection_zh.md` 打分；
- [x] 选出主赛题和备用赛题；
- [x] 填写 `COMPETITION.md`；
- [x] 阅读比赛规则，确认允许代码公开；
- [x] 确认截止时间、提交次数、评价指标。

## C. 数据理解

- [ ] 下载数据到 `data/raw/<competition-slug>/`；
- [ ] 不把原始数据提交到 Git；
- [ ] 写 `notebooks/01_eda.ipynb`；
- [ ] 检查训练/测试字段差异；
- [ ] 检查缺失值、异常值、类别分布；
- [ ] 写 5-8 条初步观察。

## D. Baseline

- [ ] 跑通 `src/kaggle_portfolio/baseline_tabular.py`；
- [ ] 生成第一版 `outputs/submissions/baseline.csv`；
- [ ] 完成第一次 Kaggle 提交；
- [ ] 记录本地验证分数和 Public LB 分数；
- [ ] 写 baseline 的局限性。

## E. 提升

- [ ] 建立可靠交叉验证；
- [ ] 增加特征工程；
- [ ] 比较至少 3 类模型；
- [ ] 做超参数搜索；
- [ ] 尝试模型融合；
- [ ] 做错误分析；
- [ ] 保存实验表。

## F. GitHub 展示

- [ ] README 有问题背景、方法、结果、复现步骤；
- [ ] 不包含 token、隐私文件、大数据文件；
- [ ] 有清晰目录结构；
- [ ] 有 1-2 张结果图；
- [ ] 有实验表；
- [ ] 有最终结论和未来工作；
- [ ] 创建 `application-ready-v1` tag。

## G. CV 与面试

- [ ] 写中文项目介绍；
- [ ] 写英文 CV bullet；
- [ ] 写 2 分钟英文 pitch；
- [ ] 准备交叉验证、指标、特征工程、失败实验的解释；
- [ ] 准备“为什么这个项目适合目标专业”的回答。

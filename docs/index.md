---
hide:
  - navigation
  - toc
---

# 共享单车数据分析

> 基于华盛顿 Capital Bikeshare 2011-2012 年租赁数据的深度分析与机器学习预测

---

## 🎯 项目概述

本项目对 **17,379 条小时级租赁记录** 和 **731 条日级记录** 进行全面分析，揭示共享单车运营规律并构建精准预测模型。

<div class="grid cards" markdown>

- **📊 探索分析**
  : 时间模式、天气影响、用户分层、趋势变化

- **🤖 机器学习**
  : 随机森林回归 + 卡尔曼滤波增强

- **🌐 可视化仪表盘**
  : Flask + ECharts 交互式展示

</div>

---

## ✨ 核心发现

| 维度 | 关键洞察 |
|:---|:---|
| **时间模式** | 双峰通勤（早8点+晚5-6点），秋季为旺季 |
| **天气影响** | 大雨天需求量下降64%，温度相关系数+0.405 |
| **用户分层** | 注册用户占81.2%，周末活跃度翻倍 |
| **预测能力** | RF+卡尔曼增强 R²=0.9195，RMSE=53.32 |

---

## 📚 文档导航

### 详细分析
- [EDA 探索分析](detail/part1_eda.md) - 时间/天气/用户/异常分析
- [模型预测](detail/part2_model.md) - 随机森林 + 卡尔曼滤波
- [应用层](detail/part3_application.md) - 可视化与 Web 仪表盘
- [函数索引](detail/index.md) - 41个函数的详细说明

### 分析成果
- [分析发现](findings.md) - 核心结论与业务建议
- [流程图](flowcharts.md) - 5模块41函数可视化
- [代码解析](code_explanation.md) - 核心算法详解

---

## 📈 关键指标

```mermaid
pie title 模型性能对比
    "随机森林" : 85.29
    "卡尔曼增强" : 91.95
    "梯度提升" : 72.09
    "线性回归" : 28.22
```

---

## 🚀 快速开始

```bash
# 安装依赖
cd /home/lijiajia/项目/analysis
uv install

# 启动 Web 仪表盘
uv run python webapp/app.py

# 启动文档预览
uv run mkdocs serve
```

---

## 📁 项目结构

```
analysis/
├── src/                 # 核心模块
│   ├── analysis.py      # EDA分析与预测模型
│   ├── visualization.py # 可视化工具
│   ├── data_loader.py   # 数据加载
│   └── data_cleaner.py  # 数据清洗
├── webapp/              # Flask Web应用
├── notebooks/           # Jupyter分析报告
├── docs/                # MkDocs文档
└── dataset/             # 原始数据
```

---

*Built with MkDocs Material • Washington Capital Bikeshare Dataset*

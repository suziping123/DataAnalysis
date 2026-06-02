
# 共享单车数据分析项目

&gt; 对华盛顿Capital Bikeshare共享单车系统2011-2012年租赁数据的分析项目

---

## 项目概述

本项目通过分析共享单车租赁数据，深入理解用户行为模式、天气影响、季节性趋势，并利用机器学习建立租赁量预测模型，为业务决策提供数据支持。

---

## 目录结构

```
analysis/
├── dataset/              # 原始数据集
│   ├── day.csv          # 按天粒度数据
│   ├── hour.csv         # 按小时粒度数据
│   └── Readme.md        # 数据集说明
├── src/                  # 源代码模块
│   ├── __init__.py      # 包初始化
│   ├── data_loader.py   # 数据加载与预处理
│   ├── analysis.py      # 分析（包含机器学习）
│   └── visualization.py # 可视化
├── docs/                 # 文档
│   ├── analysis_approach.md  # 分析思路（重要！）
│   └── findings.md      # 分析发现
├── notebooks/            # Jupyter notebooks
├── reports/              # 报告和图表
├── README.md             # 本文件
└── pyproject.toml        # 项目配置
```

---

## 环境设置

### 1. 虚拟环境

项目使用名为`DataAnalysis`的虚拟环境，由`uv`管理。

### 2. 安装依赖

```bash
# 激活虚拟环境
DataAnalysis\Scripts\activate

# 安装依赖
uv pip install -e .
```

或者手动安装：
```bash
uv pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel
```

---

## 快速开始

### 1. 加载数据

```python
from src.data_loader import BikeShareDataLoader

loader = BikeShareDataLoader()
hour_df, day_df = loader.load_all()
```

### 2. 进行分析

```python
from src.analysis import BikeShareAnalyzer

analyzer = BikeShareAnalyzer()

# 时间模式分析
hourly_pattern = analyzer.time_pattern_analysis(hour_df)

# 用户类型分析
user_analysis = analyzer.user_type_analysis(hour_df)
```

### 3. 生成可视化

```python
from src.visualization import BikeShareVisualizer

visualizer = BikeShareVisualizer()

# 绘制小时模式图
fig1 = visualizer.plot_hourly_pattern(hour_df)

# 绘制天气影响图
fig2 = visualizer.plot_weather_impact(hour_df)
```

### 4. 机器学习预测

```python
from src.analysis import BikeSharePredictor

# 时间序列划分（重要！不要随机划分）
train_df, val_df, test_df = loader.split_time_series(
    hour_df,
    train_ratio=0.8,
    validation_ratio=0.1
)

# 训练模型
predictor = BikeSharePredictor(model_type='random_forest')
X_train, _ = predictor.prepare_features(train_df)
y_train = train_df['cnt']
predictor.train(X_train, y_train)

# 评估
X_test, _ = predictor.prepare_features(test_df)
y_test = test_df['cnt']
metrics = predictor.evaluate(X_test, y_test)
print(metrics)
```

---

## 文档

- **[docs/analysis_approach.md](docs/analysis_approach.md)**: 详细的分析思路（必读！）
- **[docs/findings.md](docs/findings.md)**: 分析发现记录
- **[dataset/Readme.md](dataset/Readme.md)**: 数据集原始说明

---

## 重要提醒

⚠️ **给后续AI助手的提醒**：
- 请先阅读 [docs/analysis_approach.md](docs/analysis_approach.md)
- 不要修改 `dataset/` 目录下的文件
- 时间序列数据必须按时间顺序划分，不能随机划分
- 使用 `src/` 下的模块进行分析

---

## 分析维度

1. **时间维度**: 小时、日、周、月、季节模式
2. **天气影响**: 温度、湿度、风速、天气状况
3. **用户类型**: 临时用户 vs 注册用户
4. **趋势与异常**: 长期趋势、特殊事件（如飓风桑迪）
5. **机器学习**: 租赁量预测模型

---

## 技术栈

- Python 3.11+
- pandas: 数据处理
- numpy: 数值计算
- matplotlib/seaborn: 数据可视化
- scikit-learn: 机器学习

---

## 许可证

本项目仅用于数据分析学习目的。


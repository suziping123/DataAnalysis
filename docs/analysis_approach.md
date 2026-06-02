
# 共享单车数据分析思路

&gt; **重要说明**: 本文档是给后续AI助手看的，确保大家按照一致的思路进行分析。请仔细阅读，不要随意改变分析流程。

---

## 1. 项目概述

本项目旨在通过分析华盛顿Capital Bikeshare共享单车2011-2012年的租赁数据，深入理解市场规律，发现问题，并提供业务洞察。

### 1.1 项目目标
- 理解用户使用模式
- 识别影响租赁量的关键因素
- 建立租赁量预测模型
- 提供数据驱动的业务建议

---

## 2. 数据集信息

### 2.1 数据文件
- `day.csv`: 按天粒度的租赁数据（731条记录）
- `hour.csv`: 按小时粒度的租赁数据（17,379条记录）

### 2.2 数据字段说明

**时间相关字段**:
- `instant`: 记录索引
- `dteday`: 日期
- `season`: 季节（1:春季，2:夏季，3:秋季，4:冬季）
- `yr`: 年份（0:2011，1:2012）
- `mnth`: 月份（1-12）
- `hr`: 小时（0-23，仅在hour.csv中）
- `holiday`: 是否为节假日（0/1）
- `weekday`: 星期几（0-6）
- `workingday`: 是否为工作日（0/1）

**天气相关字段**:
- `weathersit`: 天气状况
  - 1: 晴朗/少云
  - 2: 薄雾/多云
  - 3: 小雪/小雨
  - 4: 大雨/冰雹
- `temp`: 温度（归一化，最大值41℃）
- `atemp`: 体感温度（归一化，最大值50℃）
- `hum`: 湿度（归一化）
- `windspeed`: 风速（归一化）

**租赁相关字段**:
- `casual`: 临时用户租赁数
- `registered`: 注册用户租赁数
- `cnt`: 总租赁数（casual + registered）

---

## 3. 分析框架

### 3.1 分析维度

#### 3.1.1 时间维度分析
**分析内容**:
1. 按小时的租赁模式（使用hour.csv）
   - 识别早高峰、晚高峰
   - 理解一天内的需求变化
2. 按星期的租赁模式
   - 工作日 vs 周末对比
3. 按月份的租赁模式
   - 识别旺季和淡季
4. 按季节的租赁模式
   - 理解季节影响
5. 年度增长趋势
   - 2011 vs 2012对比

**关键问题**:
- 一天中哪些时段需求最高？
- 周末的使用模式与工作日有何不同？
- 哪些月份是租赁高峰期？

#### 3.1.2 天气影响分析
**分析内容**:
1. 温度与租赁量的关系
2. 湿度与租赁量的关系
3. 风速与租赁量的关系
4. 不同天气状况下的租赁量对比

**关键问题**:
- 最适宜骑行的温度范围是什么？
- 雨天对租赁量影响有多大？
- 哪些天气因素最重要？

#### 3.1.3 用户类型分析
**分析内容**:
1. 临时用户 vs 注册用户的比例
2. 不同时间段的用户类型偏好
3. 工作日/周末的用户类型差异
4. 不同季节的用户类型差异

**关键问题**:
- 主要用户群体是临时用户还是注册用户？
- 周末临时用户是否更多？
- 如何针对不同用户群体制定策略？

#### 3.1.4 趋势与异常分析
**分析内容**:
1. 长期趋势分析
2. 异常事件识别
   - 特别注意：2012年10月底的飓风桑迪事件
3. 移动平均分析

**关键问题**:
- 业务增长趋势如何？
- 有没有特殊事件显著影响租赁量？

#### 3.1.5 机器学习预测分析（新增！）
**分析内容**:
1. 特征工程
   - 使用所有可用特征
   - 不需要复杂的特征组合
2. 模型选择
   - 随机森林（Random Forest）- 默认首选
   - 梯度提升（Gradient Boosting）- 备选
   - 线性回归（Linear Regression）- 基准
3. 模型评估
   - RMSE（均方根误差）
   - MAE（平均绝对误差）
   - R²（决定系数）
4. 特征重要性分析

**关键问题**:
- 哪些特征对预测最重要？
- 模型的预测准确度如何？

#### 3.1.6 时间序列特殊划分（新增！）
**重要：时间序列数据不能随机划分！**

对于时间序列数据，**绝对不能**使用`train_test_split`进行随机划分，这会导致数据泄露！

**正确的划分方法**:
- 按时间顺序划分：前80%作为训练集，中间10%作为验证集，最后10%作为测试集
- 训练集：最早的数据
- 验证集：中间时间段
- 测试集：最新的数据

**原因**:
- 模拟真实场景：用过去预测未来
- 避免未来信息泄露
- 确保模型泛化能力

---

## 4. 实施步骤

### 4.1 步骤1：数据加载与探索
```python
from src.data_loader import BikeShareDataLoader

loader = BikeShareDataLoader()
hour_df, day_df = loader.load_all()

# 查看基本信息
print(hour_df.info())
print(hour_df.describe())
```

### 4.2 步骤2：数据预处理
```python
# 解码特征为可读形式
hour_df_decoded = loader.decode_features(hour_df)
day_df_decoded = loader.decode_features(day_df)
```

### 4.3 步骤3：探索性数据分析（EDA）
使用`src.analysis.BikeShareAnalyzer`进行各个维度的分析。

### 4.4 步骤4：可视化
使用`src.visualization.BikeShareVisualizer`生成各种图表。

### 4.5 步骤5：机器学习预测
```python
from src.analysis import BikeSharePredictor
from src.data_loader import BikeShareDataLoader

# 1. 准备数据
loader = BikeShareDataLoader()
hour_df, _ = loader.load_all()

# 2. 时间序列划分（重要！）
train_df, val_df, test_df = loader.split_time_series(
    hour_df,
    train_ratio=0.8,
    validation_ratio=0.1
)

# 3. 初始化预测器
predictor = BikeSharePredictor(model_type='random_forest')

# 4. 准备特征
X_train, feature_names = predictor.prepare_features(train_df)
y_train = train_df['cnt']

X_test, _ = predictor.prepare_features(test_df)
y_test = test_df['cnt']

# 5. 训练模型
predictor.train(X_train, y_train)

# 6. 评估
metrics = predictor.evaluate(X_test, y_test)
print(metrics)

# 7. 查看特征重要性
importance_df = predictor.get_feature_importance()
print(importance_df)
```

### 4.6 步骤6：总结与建议
基于分析结果，提出业务建议。

---

## 5. 代码结构说明

```
analysis/
├── dataset/              # 原始数据集（不动！）
├── src/                  # 源代码模块
│   ├── __init__.py       # 包初始化
│   ├── data_loader.py    # 数据加载与预处理
│   ├── analysis.py       # 分析（包含机器学习）
│   └── visualization.py  # 可视化
├── docs/                 # 文档
│   ├── analysis_approach.md  # 本文档
│   └── findings.md       # 分析发现（待填充）
├── notebooks/            # Jupyter notebooks
├── reports/              # 报告和图表
├── README.md             # 项目说明
└── pyproject.toml        # 项目配置
```

---

## 6. 给后续AI的具体指导

### 6.1 绝对不要做的事
- ❌ 不要修改`dataset/`目录下的任何文件
- ❌ 不要使用随机划分来处理时间序列数据
- ❌ 不要删除已有的代码模块
- ❌ 不要改变项目的整体结构

### 6.2 应该做的事
- ✅ 使用`src/`下的模块进行分析
- ✅ 在`notebooks/`目录下创建分析notebook
- ✅ 将图表保存到`reports/`目录
- ✅ 将发现记录到`docs/findings.md`
- ✅ 遵循本文档的分析思路

### 6.3 如果要添加新功能
1. 在`src/`相应模块中添加方法
2. 在notebook中演示使用
3. 更新相关文档

---

## 7. 预期的关键发现（供参考）

基于历史经验，可能会发现以下模式：
1. **时间模式**: 早晚通勤高峰明显
2. **用户差异**: 工作日注册用户多，周末临时用户多
3. **天气影响**: 温度在20-25℃时租赁量最高
4. **季节模式**: 秋季是高峰期，冬季是低谷
5. **增长趋势**: 2012年比2011年有显著增长
6. **重要特征**: 小时、温度、年份是最重要的预测因子

---

## 8. 环境设置

### 8.1 虚拟环境
使用名为`DataAnalysis`的虚拟环境

### 8.2 依赖安装
```bash
# 激活虚拟环境
DataAnalysis\Scripts\activate

# 安装依赖
uv pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel
```

或者直接从`pyproject.toml`安装：
```bash
uv pip install -e .
```

---

**文档结束。请严格按照此思路执行分析！**


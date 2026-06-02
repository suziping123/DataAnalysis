
# 代码说明文档

> 本文档详细解释项目所有 Python 源代码。代码文件本身不包含注释，请对照本文档理解每段代码的职责与实现原理。

---

## 目录

- [项目结构概览](#项目结构概览)
- [src/data_loader.py — 数据加载与预处理](#srcdataloaderpy--数据加载与预处理)
- [src/data_cleaner.py — 数据清洗与质检](#srcdatacleanerpy--数据清洗与质检)
- [src/analysis.py — 分析与机器学习](#srcanalysispy--分析与机器学习)
- [src/visualization.py — 可视化](#srcvisualizationpy--可视化)
- [src/\_\_init\_\_.py — 包初始化](#srcinitpy--包初始化)
- [main.py — 入口文件](#mainpy--入口文件)
- [notebooks/bike_share_analysis.ipynb — 分析Notebook](#notebooksbike_share_analysisipynb--分析notebook)
- [webapp/ — 交互式工作台](#webapp--交互式工作台)

---

## 项目结构概览

```
analysis/
├── dataset/              # 原始CSV数据（只读，不要修改）
│   ├── hour.csv          # 17,379条 × 17列，按小时粒度
│   └── day.csv           # 731条 × 16列，按天粒度
├── src/                  # 核心源代码模块
│   ├── __init__.py       # 包初始化，声明版本号
│   ├── data_loader.py    # BikeShareDataLoader 类
│   ├── data_cleaner.py   # BikeShareDataCleaner 类
│   ├── analysis.py       # BikeShareAnalyzer + BikeSharePredictor 类
│   └── visualization.py  # BikeShareVisualizer 类
├── docs/                 # 文档
│   ├── analysis_approach.md   # 分析思路框架
│   ├── findings.md            # 分析发现记录
│   └── code_explanation.md    # 本文件
├── notebooks/            # Jupyter Notebook
│   ├── bike_share_analysis.ipynb  # 主分析Notebook
│   └── reports/                  # 生成的图表(10张PNG)
├── webapp/               # 交互式可视化工作台
│   ├── app.py            # Flask 主程序
│   ├── templates/        # Jinja2 模板
│   └── static/           # CSS/JS 资源
├── main.py               # 程序入口
├── pyproject.toml        # 项目配置与依赖声明
└── README.md             # 项目说明
```

**数据流向**:
```
dataset/CSV → data_loader(加载+解码) → analysis(统计+ML) → visualization(出图)
                                              ↓
                                    notebooks/bike_share_analysis.ipynb
                                    (串联全部流程)
```

---

## src/data_loader.py — 数据加载与预处理

### 设计目的

将 CSV 原始数据加载为 pandas DataFrame，并完成以下工作：
1. 文件路径管理
2. 日期列解析为 datetime 类型
3. 数值编码字段解码为人类可读的中文标签
4. 时间序列专用的按时间顺序划分（避免数据泄露）

### BikeShareDataLoader 类

#### `__init__(self, dataset_path=None)`
- **作用**: 初始化数据加载器，确定数据集目录
- **逻辑**: 
  - 如果未传入 `dataset_path`，则自动推断：从当前文件路径向上找到项目根目录，拼接 `dataset/` 子目录
  - 使用 `Path.resolve()` 将路径转为绝对路径
  - 校验路径是否存在，不存在则抛 `FileNotFoundError`
  - 初始化 `self.hour_df` 和 `self.day_df` 为 `None`（懒加载占位）

#### `load_hour_data(self)`
- **作用**: 加载 `hour.csv` 文件
- **逻辑**:
  - 拼接 `dataset/hour.csv` 路径并校验存在性
  - `pd.read_csv()` 读取全量数据
  - `pd.to_datetime()` 将 `dteday` 列从字符串转为 datetime 对象
  - 存入 `self.hour_df` 并返回

#### `load_day_data(self)`
- **作用**: 加载 `day.csv` 文件
- **逻辑**: 与 `load_hour_data()` 完全一致，只是目标文件不同

#### `load_all(self)`
- **作用**: 一次性加载两个数据集
- **逻辑**: 依次调用 `load_hour_data()` 和 `load_day_data()`，返回 `(hour_df, day_df)` 元组

#### `decode_features(df)` — 静态方法
- **作用**: 将 DataFrame 中的数值编码字段解码为可读标签，并还原归一化数值
- **解码映射表**:

| 原始列 | 新列 | 映射关系 |
|--------|------|----------|
| `season` | `season_name` | 1→春季, 2→夏季, 3→秋季, 4→冬季 |
| `yr` | `year` | 0→2011, 1→2012 |
| `weathersit` | `weather_name` | 1→晴朗/少云, 2→薄雾/多云, 3→小雪/小雨, 4→大雨/冰雹 |
| `weekday` | `weekday_name` | 0→周日, 1→周一, ... 6→周六 |

- **还原归一化数值**:

| 原始列 | 新列 | 公式 |
|--------|------|------|
| `temp` | `temp_celsius` | temp × 41 |
| `atemp` | `atemp_celsius` | atemp × 50 |
| `hum` | `humidity_pct` | hum × 100 |
| `windspeed` | `windspeed_norm` | windspeed × 67 |

- **注意**: 不会修改传入的原始 DataFrame（先执行 `df.copy()`）

#### `split_time_series(df, train_ratio=0.8, validation_ratio=0.1)` — 静态方法
- **作用**: 按时间顺序划分训练集/验证集/测试集
- **为什么不能随机划分**: 对于时间序列数据，用过去的数据预测未来才是真实场景。随机划分会导致"未来"信息泄露到"训练集"中（即数据泄露），使得模型评估结果虚假偏高
- **逻辑**:
  ```
  总行数 n → train_end = n × 0.8
           → val_end   = n × 0.8 + n × 0.1
  训练集 = 前 80%
  验证集 = 中间 10%
  测试集 = 最后 10%
  ```
- **返回**: `(train_df, val_df, test_df)` 三元组

---

## src/data_cleaner.py — 数据清洗与质检

### 设计目的

对原始数据集进行五重质量检查，确保数据合格后再进入分析和建模流程。虽然是针对 UCI 经典数据集（本身很干净），但作为完整数据项目的标准流程，需具备质检能力。

### BikeShareDataCleaner 类

#### `__init__(self, dataset_path)`
- **作用**: 初始化清洗器，记录数据集路径和检测报告
- `self.report`: 字典，存储每个数据集的检测结果

#### `run_all_checks(df, df_name="dataset")`
- **作用**: 对一份 DataFrame 依次执行五重检查
- **返回**: 汇总的检测报告字典（嵌套五类）
- **执行顺序**: 缺失值 → 重复值 → 值域 → 一致性 → 异常值

#### `check_missing(df)` — 静态方法
- **检查项**: `df.isnull().sum()` 统计每列缺失值
- **返回**: `{"count": 总缺失数, "details": {列名: 缺失数}}`
- **通过标准**: count == 0

#### `check_duplicates(df)` — 静态方法
- **检查项**: `df.duplicated().sum()` 统计完全重复的行
- **返回**: `{"duplicate_rows": 重复行数}`
- **通过标准**: duplicate_rows == 0

#### `check_value_range(df)` — 静态方法
- **检查项**: 每列的值是否落在合法范围
  - `season ∈ [1,4]`, `yr ∈ [0,1]`, `hr ∈ [0,23]`, `weathersit ∈ [1,4]`
  - `temp/atemp/hum/windspeed ∈ [0,1]`（归一化值）
  - `casual/registered/cnt ≥ 0`
- **返回**: 每列的 "expected 范围 / actual 范围 / valid 是否通过 / issues 问题列表"
- **容忍策略**: 只报告不修正（合法范围外的数据需人工判断）

#### `check_consistency(df)` — 静态方法
- **检查项**:
  1. `casual + registered` 是否等于 `cnt`（允许浮点误差 0.01）
  2. `holiday == 1` 时 `workingday` 是否必然为 0（节假日不可能是工作日）
  3. `dteday` 列是否已按时间升序排列
- **通过标准**: 三项全 True

#### `check_outliers(df)` — 静态方法
- **IQR 法则**: Q1 - 1.5×IQR 到 Q3 + 1.5×IQR 之外的值为离群点
- **Z-score 法则**: |(x - μ) / σ| > 3 为极端离群点
- **注意**: `casual/registered/cnt` 的 IQR 高值是需求高峰（如下班高峰期的峰值租赁），不是数据错误
- **返回**: 每列的 IQR 上下界、IQR 离群数、Z 离群数

#### `clean(df)` — 静态方法
- **作用**: 执行最基本的清洗操作
- **操作链**: `drop_duplicates()` → `dropna()` → `copy()`
- **设计哲学**: 在不确定数据问题来源时，只做最安全、最通用的清洗

#### `save_cleaned(hour_df, day_df)`
- **作用**: 将清洗后的数据保存到 `dataset/cleaned/` 目录
- **输出**: `hour_cleaned.csv`, `day_cleaned.csv`

#### `print_report()`
- **作用**: 将 `self.report` 格式化打印到控制台
- **用途**: Notebook 中直观查看质检结果

### 数据质检结果（本项目）

| 检查项 | hour.csv | day.csv | 结论 |
|:-------|:--------:|:-------:|:-----|
| 缺失值 | 0 | 0 | ✅ |
| 重复行 | 0 | 0 | ✅ |
| 值域 | 全部合法 | 全部合法 | ✅ |
| cnt = casual + registered | 全部一致 | 全部一致 | ✅ |
| holiday/workday 逻辑 | 无冲突 | 无冲突 | ✅ |
| 异常值(天气) | hum:22, wind:107/342 | hum:2, wind:2/13 | 正常波动 |
| 异常值(租赁量) | IQR高点(需求峰值) | IQR高点(需求峰值) | 可接受的业务峰值 |

UCI 数据集经过清洗后确认可直接用于分析和建模。

---

## src/analysis.py — 分析与机器学习

### 设计目的

分为两部分：
1. **BikeShareAnalyzer** — 统计分析（纯 pandas/numpy，无模型依赖）
2. **BikeSharePredictor** — 机器学习预测（依赖 scikit-learn）

---

### BikeShareAnalyzer 类

#### `time_pattern_analysis(df, time_col='hr')` — 静态方法
- **作用**: 按指定时间维度聚合统计
- **实现**: `df.groupby(time_col).agg()` 计算均值、中位数、标准差、最小值、最大值
- **聚合列**: `cnt`(total + sub-stats), `casual`, `registered`
- **列重命名**: 将多层索引展开为扁平列名（如 `cnt_mean` → `total_mean`）
- **适用场景**: `time_col='hr'` 分析小时模式；也可传 `'weekday'` 分析星期模式

#### `weather_impact_analysis(df)` — 静态方法
- **作用**: 分析天气因素与租赁量的关系
- **返回值**: 字典包含两个键
  - `weather_stats`: 按 `weathersit` 分组统计 `cnt` 的均值和标准差
  - `correlations`: 温度/湿度/风速/体感温度 与 `cnt`/`casual`/`registered` 的皮尔逊相关系数矩阵

#### `user_type_analysis(df)` — 静态方法
- **作用**: 分析临时用户 vs 注册用户的行为模式
- **返回值**: 字典包含
  - `total_stats`: 总量（casual_total, registered_total）和占比（casual_ratio, registered_ratio）
  - `by_workingday`: 按 `workingday` 分组，统计 casual 和 registered 的均值
  - `by_season`: 按 `season` 分组（若数据包含该列）

#### `trend_analysis(df, date_col='dteday')` — 静态方法
- **作用**: 计算时间序列趋势指标
- **实现**:
  1. 按日期排序
  2. 计算 7 天移动平均 `cnt_7d_ma`（使用 `rolling(window=7).mean()`）
  3. 计算环比变化率 `cnt_pct_change`（使用 `pct_change()`）

#### `detect_anomalies(df, threshold=3.0)` — 静态方法
- **作用**: 基于 Z-score 检测异常记录
- **实现**:
  1. Z-score = |cnt - mean(cnt)| / std(cnt)
  2. 标记 Z-score > threshold 的行（默认阈值 3.0，即 3 个标准差）
  3. 新增布尔列 `is_anomaly`
- **统计学含义**: 正态分布下，Z>3 的概率约为 0.27%

#### `feature_combination_comparison(df, train_ratio=0.8, validation_ratio=0.1)` — 静态方法
- **作用**: 对比不同特征子集的模型预测效果（特征消融实验）
- **四组特征组合**:

| 组合名 | 包含特征 | 目的 |
|:-------|:---------|:-----|
| 全部特征 | 12个全量 | 上界基准 |
| 仅时间特征 | season, yr, mnth, holiday, weekday, workingday + hr(若有) | 排除天气，测纯时序预测力 |
| 仅天气特征 | temp, atemp, hum, windspeed, weathersit | 排除时间，测纯天气预测力 |
| Top5重要性 | hr, atemp, temp, yr, workingday | 验证特征重要性可信度 |

- **执行流程**:
  1. 调用 `split_time_series()` 按时间顺序划分数据
  2. 对每组特征组合: 提取列 → StandardScaler → RandomForest(n=100) → 预测 → 计算 RMSE/MAE/R²
  3. 返回对比 DataFrame
- **内部导入**: sklearn 和 RandomForestRegressor 通过方法内 `import` 引入，避免模块级循环依赖
- **为什么用方法内 import**: 该方法是 `BikeShareAnalyzer` 的静态方法，但它需要使用 `BikeSharePredictor` 中的模型逻辑。为避免循环引用，直接在方法内临时导入 sklearn 模块

---

### BikeSharePredictor 类

#### `__init__(self, model_type='random_forest')`
- **作用**: 初始化预测器
- **支持模型**: `random_forest`（默认）, `gradient_boosting`, `linear_regression`
- **成员变量**:
  - `self.model`: 模型实例（训练后才创建）
  - `self.scaler`: `StandardScaler` 标准化器
  - `self.feature_names`: 特征名列表

#### `_get_model(self)` — 私有方法
- **作用**: 根据 `model_type` 创建对应的 sklearn 模型
- **模型参数**:
  - RandomForest: `n_estimators=100, random_state=42`
  - GradientBoosting: `n_estimators=100, random_state=42`
  - LinearRegression: 默认参数（需配合 StandardScaler）

#### `prepare_features(df)`
- **作用**: 从 DataFrame 中提取特征矩阵
- **特征列表**: `season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed`
- **特殊处理**: 如果数据包含 `hr` 列（hour.csv），则追加该特征
- **容错**: 只选择实际存在的列（`day.csv` 不含 `hr`），不存在的列静默跳过
- **返回值**: `(X, feature_names)` — 特征矩阵和列名列表

#### `train(self, X_train, y_train)`
- **作用**: 训练模型
- **流程**:
  1. `_get_model()` 创建模型实例
  2. 记录 `feature_names`
  3. **标准化**: `StandardScaler.fit_transform()` 将特征缩放到零均值单位方差
  4. `model.fit()` 训练
- **为什么需要标准化**: 线性回归和梯度提升对特征尺度敏感；随机森林虽然对尺度不敏感，但统一标准化有利于后续使用

#### `predict(self, X)`
- **作用**: 使用已训练模型进行预测
- **流程**:
  1. 校验模型已训练（`self.model` 不为 `None`），否则抛异常
  2. 标准化输入 `X`（使用训练时的 scaler，保证一致的尺度变换）
  3. 调用 `model.predict()` 返回预测值数组

#### `evaluate(self, X_test, y_test)`
- **作用**: 评估模型性能
- **返回三个指标**:
  - **RMSE** (均方根误差): `sqrt(mean_squared_error(y_true, y_pred))` — 与目标同单位，越小越好
  - **MAE** (平均绝对误差): `mean_absolute_error(y_true, y_pred)` — 对异常值不敏感
  - **R²** (决定系数): `r2_score(y_true, y_pred)` — 1.0 为完美拟合，0 为均值预测，负数表示模型无效

#### `get_feature_importance(self)`
- **作用**: 获取特征重要性排序
- **实现**:
  - 树模型: 使用 `feature_importances_` 属性（基尼重要性）
  - 线性模型: 使用 `abs(coef_)` 的绝对值
  - 不支持的模型: 抛出 `ValueError`
- **返回**: 按重要性降序排列的 DataFrame（列: `feature`, `importance`）

---

## src/visualization.py — 可视化

### 设计目的

将所有图表生成逻辑封装为一个类，统一管理样式、保存路径和中文支持。

### 字体设置

#### `setup_chinese_font()`
- **作用**: 配置 matplotlib 支持中文显示
- **字体回退链**: SimHei → Microsoft YaHei → Arial Unicode MS → DejaVu Sans
- **负数号**: 设置 `axes.unicode_minus = False` 防止负号显示为方框

### BikeShareVisualizer 类

#### `__init__(self, save_dir="reports")`
- **作用**: 初始化可视化器
- `self.save_dir`: 图表保存目录（默认为 `reports/`），自动创建

#### `save_figure(self, fig, filename, dpi=300, tight_layout=True)`
- **作用**: 保存图表到文件
- `tight_layout=True`: 自动调整子图间距，避免标签重叠
- `bbox_inches='tight'`: 裁剪空白边距
- DPI=300: 适合印刷/报告的高分辨率

#### `plot_hourly_pattern(df, save=True)`
- **图表**: 折线图 + 标准差填充带
- **X 轴**: 小时 (0-23)
- **Y 轴**: 平均租赁量
- **元素**: 折线(marker='o') + 填充带(std 上下界)
- **保存文件**: `hourly_pattern.png`

#### `plot_daily_pattern(df, save=True)`
- **图表**: 柱状图（带误差线）
- **X 轴**: 星期（周日→周六）
- **Y 轴**: 平均租赁量
- **误差线**: 标准差（capsize=5）
- **保存文件**: `daily_pattern.png`

#### `plot_seasonal_pattern(df, save=True)`
- **图表**: 柱状图（带误差线 + 季节配色）
- **颜色映射**: 春绿(#90EE90)、夏金(#FFD700)、秋橙(#FF8C00)、冬蓝(#87CEEB)
- **保存文件**: `seasonal_pattern.png`

#### `plot_weather_impact(df, save=True)`
- **图表**: 2×2 子图网格
  1. 左上: 温度-租赁量散点图（X=℃, Y=cnt, alpha=0.3散点）
  2. 右上: 湿度-租赁量散点图（橙色点）
  3. 左下: 风速-租赁量散点图（绿色点）
  4. 右下: 天气状况-平均租赁量柱状图（四种天气颜色编码）
- **还原单位**: temp×41, hum×100, windspeed×67
- **保存文件**: `weather_impact.png`

#### `plot_user_type_comparison(df, save=True)`
- **图表**: 1×2 子图
  1. 左: 饼图 — 临时用户(红#FF6B6B) vs 注册用户(青#4ECDC4) 占比
  2. 右: 折线图 — 按小时的两类用户租赁量对比（仅当数据包含 `hr` 列时绘制）
- **保存文件**: `user_type_comparison.png`

#### `plot_trend(df, date_col='dteday', save=True)`
- **图表**: 时间序列折线图
- **两条线**:
  - 浅色线: 每日实际租赁量（alpha=0.5, linewidth=0.5）
  - 红色线: 7 天移动平均（linewidth=2）
- **X 轴**: 日期（自动旋转标签 `fig.autofmt_xdate()`）
- **保存文件**: `time_trend.png`

#### `plot_hour_weekday_heatmap(df, save=True)`
- **图表**: 7×24 热力图
- **数据处理**: `df.pivot_table(values='cnt', index='weekday', columns='hr', aggfunc='mean')` — 按(星期, 小时)双维聚合
- **Y 轴**: 星期（周日→周六），共 7 行
- **X 轴**: 小时（0→23），共 24 列
- **颜色**: `YlOrRd`（黄→橙→红），越深表示该时段租赁需求越高
- **数值标注**: `annot=True, fmt='.0f'` 在每个格子标注平均租赁量
- **业务价值**: 一张图看清 168 个时段的完整需求画像，早8点竖带、晚17点竖带、周末午后团状热点一目了然
- **保存文件**: `hour_weekday_heatmap.png`

#### `plot_correlation_heatmap(df, save=True)`
- **图表**: 相关性热力图
- **数据**: 12-14 列数值特征的相关性矩阵
- **样式**: `cmap='coolwarm'`, `center=0`（红=正相关, 蓝=负相关）
- **数字**: `annot=True` 在格内显示相关系数值
- **保存文件**: `correlation_heatmap.png`

#### `plot_feature_importance(importance_df, save=True)`
- **图表**: 水平柱状图
- **数据源**: `BikeSharePredictor.get_feature_importance()` 的返回结果
- **颜色**: `plt.cm.viridis` 渐变色
- **Y 轴反转**: `ax.invert_yaxis()` 使最重要的特征排在最上方
- **保存文件**: `feature_importance.png`

#### `plot_model_performance(y_true, y_pred, save=True)`
- **图表**: 1×2 子图
  1. 左: 预测值 vs 真实值散点图 + 完美预测参考线（红色虚线 y=x）
  2. 右: 残差分布直方图（50个箱）+ 零线（红色虚线）
- **残差**: `y_true - y_pred`，正值表示模型低估，负值表示高估
- **保存文件**: `model_performance.png`

---

## src/\_\_init\_\_.py — 包初始化

- 仅声明 `__version__ = "1.0.0"`
- 使 `src/` 目录成为可导入的 Python 包

---

## main.py — 入口文件

- 当前为占位文件，打印 "Hello from bike-share-analysis!"
- 实际分析工作由 `notebooks/bike_share_analysis.ipynb` 完成

---

## notebooks/bike_share_analysis.ipynb — 分析Notebook

### 整体流程

| 章节 | 内容 | 使用的模块 |
|:-----|:-----|:-----------|
| 1. 初始化与数据加载 | 导入库 → 配置中文字体 → 加载CSV → **数据质量检查** → 解码特征 | `data_loader` + `data_cleaner` |
| 2. 时间维度分析 | 小时/星期/季节模式 + 趋势图 + **小时-星期热力图** | `analyzer` + `visualizer` |
| 3. 天气影响分析 | 天气散点图 + 柱状图 + 相关热力图 | `analyzer` + `visualizer` |
| 4. 用户类型分析 | 饼图 + 按小时对比线图 + 统计数字 | `analyzer` + `visualizer` |
| 5. 机器学习预测 | 时间序列划分 → 训练 → 评估 → 特征重要性 → 残差分析 → **特征组合消融实验** | `data_loader` + `predictor` + `visualizer` + `analyzer` |
| 6. 总结与发现 | 核心发现摘要 + 交互式工作台入口 | — |

### Notebook 中每个 Cell 的职责

1. **导入 + 中文字体配置**: 设置 matplotlib 字体回退链
2. **加载数据**: 调用 `BikeShareDataLoader.load_all()`
3. **预览数据**: `head()` + `describe()`
4. **数据质检**: 调用 `BikeShareDataCleaner.run_all_checks()` + `print_report()`
5. **解码特征**: `decode_features()` 生成可读标签列
6. **创建分析器**: 实例化 `BikeShareAnalyzer` 和 `BikeShareVisualizer`
7-10. **四类时间可视化**: `plot_hourly_pattern` / `plot_daily_pattern` / `plot_seasonal_pattern` / `plot_trend`
11. **小时-星期热力图**: `plot_hour_weekday_heatmap()` ← 新增
12-13. **天气分析**: `plot_weather_impact` + `plot_correlation_heatmap`
14-15. **用户分析**: `plot_user_type_comparison` + `user_type_analysis()`
16-22. **机器学习**: 划分数据 → 准备特征 → 训练 → 评估 → 特征重要性 → 模型性能图
23. **特征组合消融实验**: `feature_combination_comparison()` ← 新增

---

## webapp/ — 交互式工作台

### 设计目的

基于 Flask + pyecharts 构建一个带有 5 个 Tab 的交互式分析页面，用于答辩演示和数据探索。

### 技术栈

| 组件 | 技术 | 用途 |
|:-----|:-----|:-----|
| 后端框架 | Flask | 路由、模板渲染、API 端点 |
| 图表库 | pyecharts | 生成 ECharts option，hover/zoom/导出 |
| 前端样式 | Bootstrap 5 CDN | 响应式布局、KPI 卡片、Tab 导航 |
| 模型加载 | joblib | 持久化 Random Forest 模型，启动时加载 |

### 页面结构

```
/                  → 重定向到 /overview
/overview          → Tab 1: 总览 (KPI卡片 + 季节趋势 + 用户饼图 + 年度对比)
/time              → Tab 2: 时间分析 (热力图 + 小时折线，切换用户类型)
/weather           → Tab 3: 天气影响 (散点图 + 箱线图 + 相关热力图)
/compare           → Tab 4: 模型对比 (RMSE柱状图 + 特征重要性 + 消融实验表)
/predict           → Tab 5: 预测模拟器 (表单输入 → 实时预测)
/api/predict       → POST API: 接收JSON参数 → 返回预测值
```

### Tab 1 — 总览 (overview)
- **KPI 指标卡**: 4 个 Bootstrap Card，CSS 渐变背景动画，显示总租赁量、注册占比、年增长率、模型 R²
- **图表**: 
  - 季节趋势折线图（pyecharts Line，带 areaStyle）
  - 用户类型饼图（pyecharts Pie，roseType='area'）
  - 年度对比柱状图（pyecharts Bar，并排柱子）

### Tab 2 — 时间分析 (time)
- **小时-星期热力图**: pyecharts Heatmap，7×24 格子，hover 显示具体数值
- **小时折线图**: pyecharts Line，三条线（casual / registered / total）
- **交互**: 下拉菜单切换数据视图（temp/atemp/hum/cnt），折线图动态重绘

### Tab 3 — 天气影响 (weather)
- **温度-租赁量散点图**: pyecharts Scatter，支持 dataZoom 缩放
- **天气状况箱线图**: pyecharts Boxplot，四种天气 + 两个异常值标记
- **相关热力图**: pyecharts Heatmap（12×12 矩阵）

### Tab 4 — 模型对比 (compare)
- **模型性能柱状图**: pyecharts Bar，三个模型 RMSE/R² 对比
- **特征重要性图**: pyecharts Bar（横向），viridis 渐变色
- **消融实验表格**: HTML Table，4 组特征组合的 RMSE/R² 数据

### Tab 5 — 预测模拟器 (predict)
- **输入表单**: 11 个字段
  - 滑块: hr(0-23), temp(0-41℃), hum(0-100%), windspeed(0-67)
  - 下拉: season(四季), weather(四种), weekday(周日→周六)
  - 单选: workingday(是/否), holiday(是/否)
- **提交 → Flask POST `/api/predict`**:
  1. 接收 JSON 格式的输入参数
  2. 构造特征向量，StandardScaler 标准化
  3. 加载 `model_rf.joblib` 模型 → predict
  4. 返回 JSON: `{"prediction": 342, "confidence": "high"}`
- **结果展示**: 大号数字显示预测值 + 相似历史案例（同小时+同天气的历史均值）

### 启动方式

```bash
uv run python webapp/app.py
```

浏览器访问 `http://127.0.0.1:5000`

---

## 关键技术决策说明

### 为什么用 StandardScaler 而不是 MinMaxScaler
StandardScaler 将特征缩放到零均值单位方差，对异常值的敏感度低于 MinMaxScaler。风速和温度数据可能存在极端值，使用 StandardScaler 更稳健。

### 为什么默认用 Random Forest
1. 自动捕获非线性关系（需求与时间/温度的关系高度非线性）
2. 自带特征重要性评估
3. 对特征尺度不敏感
4. 超参数少，默认值即可获得良好效果

### 为什么不使用 train_test_split
`sklearn.model_selection.train_test_split` 会随机打乱数据，而我们的数据是时间序列。随机划分会导致模型"看到"未来的样本，造成评估结果虚高（数据泄露）。本项目使用严格按时间顺序的划分方式。

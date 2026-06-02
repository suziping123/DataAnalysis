# Part 1 · 探索分析（EDA）

> 责任人：A · 范围：6 个 EDA 静态方法 + 1 模块概览图
> 模块：`BikeShareAnalyzer`（`src/analysis.py:12-155`）
> 输入：清洗后的 `hour_df` / `day_df`（无需再清洗）
> 输出：聚合 DataFrame / Dict 报告

## 1. 模块概览

![BikeShareAnalyzer 模块概览](pic/part1/part1_module_overview.png)

**模块特性**：
- 全部 6 个方法是 `@staticmethod` —— 无状态工具集
- 输入均为 `pd.DataFrame`，输出 `DataFrame` 或 `Dict`
- 互不依赖（除 `feature_combination_comparison` 复用 `split_time_series`）
- 不修改原 df（其中 4 个内部 `.copy()` / `sort_values().copy()`）

## 2. 6 个函数详解

### 2.1 `time_pattern_analysis`

**位置**：`src/analysis.py:16-27`  
**签名**：`@staticmethod def time_pattern_analysis(df: pd.DataFrame, time_col: str = 'hr') -> pd.DataFrame`

**用途**：按时间列聚合租赁量，输出 5 统计量 + 两类用户均值，用于发现"早晚高峰"模式。

**参数 / 返回**：
| 参数 | 类型 | 默认 | 说明 |
|:---|:---|:---|:---|
| `df` | `pd.DataFrame` | — | 含 `cnt`/`casual`/`registered` 列 |
| `time_col` | `str` | `'hr'` | 时间分组键（通常用 `hr`，也可用 `weekday`） |

返回 `DataFrame`，列名扁平化后：
- `total_mean / total_median / total_std / total_min / total_max`
- `casual_mean / registered_mean`

**关键逻辑**：
1. `groupby(time_col).agg({...})` 一次性算 5 统计量 + 用户均值
2. 列名扁平化（pandas 默认会变成 MultiIndex）
3. `.round(2)` 保留 2 位小数

**关键代码**（`src/analysis.py:16-27`）：
```python
@staticmethod
def time_pattern_analysis(df: pd.DataFrame,
                          time_col: str = 'hr') -> pd.DataFrame:
    # 按时间列分组，同时对 cnt 算 5 个统计量、对 casual/registered 算均值
    agg_df = df.groupby(time_col).agg({
        'cnt': ['mean', 'median', 'std', 'min', 'max'],   # cnt 列的均值/中位数/标准差/最小值/最大值
        'casual': 'mean',                                  # 临时用户均值
        'registered': 'mean'                               # 注册用户均值
    }).round(2)                                            # 统一保留 2 位小数
    # 扁平化多级列名 → 单层易读列名
    agg_df.columns = ['total_mean', 'total_median',
                      'total_std', 'total_min', 'total_max',
                      'casual_mean', 'registered_mean']
    return agg_df                                          # 返回含 7 列的聚合 DataFrame
```

**流程图**：

![time_pattern_analysis](pic/part1/time_pattern_analysis.png)

<details><summary>dot 源码</summary>

```dot
digraph time_pattern {
  rankdir=TB;
  node [shape=box, style="rounded,filled", fillcolor="#E0F2FE"];
  start [label="df, time_col='hr'", shape=ellipse, fillcolor="#FEF3C7"];
  group [label="df.groupby(time_col)\n聚合 cnt 5 统计量 + casual/registered 均值"];
  rename [label="扁平化列名"];
  round [label=".round(2)"];
  end [label="agg_df (DataFrame)", shape=ellipse, fillcolor="#D1FAE5"];
  start -> group -> rename -> round -> end;
}
```
</details>

---

### 2.2 `weather_impact_analysis`

**位置**：`src/analysis.py:29-42`  
**签名**：`@staticmethod def weather_impact_analysis(df: pd.DataFrame) -> Dict`

**用途**：评估天气对租赁量的影响，返回天气分组统计 + 7 列相关矩阵。

**参数 / 返回**：
| 参数 | 类型 | 说明 |
|:---|:---|:---|
| `df` | `pd.DataFrame` | 必须含 `weathersit`/`temp`/`atemp`/`hum`/`windspeed`/`cnt`/`casual`/`registered` |

返回 `Dict`：
```python
{
    'weather_stats': DataFrame(weather_idx, [mean, std]),  # 4 天气类别
    'correlations':   DataFrame(7×7),                       # temp/atemp/hum/windspeed/cnt/casual/registered
}
```

**关键逻辑**：
1. 一次 groupby 出 4 类别均值+标准差
2. 7 列相关矩阵（不画散点，仅算相关系数）
3. 用 Dict 而非 DataFrame 返回，因为两个返回结构维度不同

**关键代码**（`src/analysis.py:29-42`）：
```python
@staticmethod
def weather_impact_analysis(df: pd.DataFrame) -> Dict:
    results = {}                                           # 初始化空 dict，用于装两个异构结果
    # 按天气类型分组，计算 cnt 的均值和标准差
    weather_stats = df.groupby('weathersit').agg({
        'cnt': ['mean', 'std']
    })
    results['weather_stats'] = weather_stats               # ① 天气分组统计
    # 选取 7 个数值列计算皮尔逊相关矩阵
    temp_corr = df[['temp', 'atemp', 'hum', 'windspeed',
                    'cnt', 'casual', 'registered']].corr()
    results['correlations'] = temp_corr                    # ② 7×7 相关矩阵
    return results                                         # 返回包含两个 key 的 Dict
```

**数学公式**（皮尔逊相关系数）：
$$r = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}
         {\sqrt{\sum_{i=1}^n (x_i - \bar{x})^2}\sqrt{\sum_{i=1}^n (y_i - \bar{y})^2}}$$

**流程图**：

![weather_impact_analysis](pic/part1/weather_impact_analysis.png)

<details><summary>dot 源码</summary>

```dot
digraph weather_impact {
  rankdir=TB;
  start [label="df"];
  g1 [label="groupby('weathersit')\n→ cnt mean+std"];
  g2 [label="取 7 列 → .corr()"];
  dict [label="results = {weather_stats, correlations}"];
  start -> g1 -> dict;
  start -> g2 -> dict;
}
```
</details>

---

### 2.3 `user_type_analysis`

**位置**：`src/analysis.py:44-66`  
**签名**：`@staticmethod def user_type_analysis(df: pd.DataFrame) -> Dict`

**用途**：对比临时用户（casual）vs 注册用户（registered）的总量、占比、按 workingday/season 分组。

**参数 / 返回**：
返回 `Dict`，含 3 个键：
| 键 | 类型 | 内容 |
|:---|:---|:---|
| `total_stats` | `dict` | casual_total / registered_total / casual_ratio / registered_ratio |
| `by_workingday` | `DataFrame` | workingday 0/1 各自的 casual/registered 均值 |
| `by_season` | `DataFrame` | season 1-4 各自的 casual/registered 均值（**仅当** df 含 season 列） |

**关键逻辑**：
1. **除零保护**：`if df['cnt'].sum() != 0 else 0.0`
2. **条件包含**：`if 'season' in df.columns` 才加 by_season
3. 用 Dict 装配 3 个独立分析块

**关键代码**（`src/analysis.py:44-66`）：
```python
@staticmethod
def user_type_analysis(df: pd.DataFrame) -> Dict:
    results = {}                                           # 初始化空 dict
    # ① 总量统计：两类用户的总量及占比（含除零保护）
    results['total_stats'] = {
        'casual_total': df['casual'].sum(),                # 临时用户总租赁量
        'registered_total': df['registered'].sum(),        # 注册用户总租赁量
        'casual_ratio': df['casual'].sum() / df['cnt'].sum() if df['cnt'].sum() != 0 else 0.0,    # 临时用户占比
        'registered_ratio': df['registered'].sum() / df['cnt'].sum() if df['cnt'].sum() != 0 else 0.0,  # 注册用户占比
    }
    # ② 按工作日分组，对比两类用户均值
    results['by_workingday'] = df.groupby('workingday').agg({
        'casual': 'mean',                                  # 工作日/周末的临时用户均值
        'registered': 'mean'                               # 工作日/周末的注册用户均值
    })
    # ③ 按季节分组（仅当 season 列存在时）
    if 'season' in df.columns:                             # 季节信息并非所有数据集都有
        results['by_season'] = df.groupby('season').agg({
            'casual': 'mean',                              # 四季的临时用户均值
            'registered': 'mean'                           # 四季的注册用户均值
        })
    return results                                         # 返回包含 2~3 个 key 的 Dict
```

**流程图**：

![user_type_analysis](pic/part1/user_type_analysis.png)

---

### 2.4 `trend_analysis`

**位置**：`src/analysis.py:68-80`  
**签名**：`@staticmethod def trend_analysis(df: pd.DataFrame, date_col: str = 'dteday') -> pd.DataFrame`

**用途**：按日期排序后计算 7 日移动平均 + 每日环比百分比变化，用于发现长期趋势。

**参数 / 返回**：
返回**原 df 的扩展**（新增 2 列，不删除原列）：
- `cnt_7d_ma`：7 日滚动均值（前 6 行为 NaN）
- `cnt_pct_change`：每日环比（首行 NaN）

**关键逻辑**：
1. `sort_values(date_col).copy()` —— 内部排序，不改原 df
2. `rolling(window=7).mean()` —— pandas 自带移动平均
3. `pct_change()` —— pandas 自带百分比变化
4. **注意**：源码中 `'hr' in df` 判断后做的事和 else 一致（都是 `cnt.rolling(7).mean()`），等价于无意义分支

**关键代码**（`src/analysis.py:68-80`）：
```python
@staticmethod
def trend_analysis(df: pd.DataFrame,
                    date_col: str = 'dteday') -> pd.DataFrame:
    # 按日期排序后 .copy()，避免修改原始 DataFrame
    df_sorted = df.sort_values(date_col).copy()
    # if/else 分支冗余（两端代码相同），属于历史遗留
    if 'hr' in df_sorted.columns:
        df_sorted['cnt_7d_ma'] = df_sorted['cnt'].rolling(window=7).mean()   # 7 日移动平均
    else:
        df_sorted['cnt_7d_ma'] = df_sorted['cnt'].rolling(window=7).mean()   # 同上，分支无实质差异
    # 每日环比变化率：（当天 - 前一天）/ 前一天
    df_sorted['cnt_pct_change'] = df_sorted['cnt'].pct_change()
    return df_sorted                                     # 返回扩展了两列的 DataFrame 副本
```

**数学公式**（7 日移动平均 + 环比变化率）：
$$\text{MA}_7(t) = \frac{1}{7}\sum_{i=t-6}^{t} x_i$$
$$\Delta\%_t = \frac{x_t - x_{t-1}}{x_{t-1}}$$

**流程图**：

![trend_analysis](pic/part1/trend_analysis.png)

---

### 2.5 `detect_anomalies`

**位置**：`src/analysis.py:82-92`  
**签名**：`@staticmethod def detect_anomalies(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame`

**用途**：基于 Z-score 标记 `cnt` 列的异常点（默认 |z| > 3）。

**参数 / 返回**：
| 参数 | 类型 | 默认 | 说明 |
|:---|:---|:---|:---|
| `df` | `pd.DataFrame` | — | 必须含 `cnt` 列 |
| `threshold` | `float` | `3.0` | Z-score 阈值，越大越宽松 |

返回 df 的副本，新增 `is_anomaly` 列（`bool`）。

**关键逻辑**：
1. `df.copy()` 不修改原数据
2. **除零保护**：`if std == 0` 直接全 False 返回（避免 NaN 传播）
3. `np.abs(...) > threshold` 一次性布尔化
4. Z-score 用 pandas 聚合函数，未手动算 mean/std，效率高

**关键代码**（`src/analysis.py:82-92`）：
```python
@staticmethod
def detect_anomalies(df: pd.DataFrame,
                     threshold: float = 3.0) -> pd.DataFrame:
    df = df.copy()                                       # 先复制，不修改原始数据
    std = df['cnt'].std()                                # 计算 cnt 列的标准差
    if std == 0:                                         # 除零保护：标准差为 0 时全部标记为非异常
        df['is_anomaly'] = False                         # 所有行都不是异常点
        return df                                        # 提前返回
    # 计算每个样本的 Z-score 绝对值
    z_scores = np.abs((df['cnt'] - df['cnt'].mean()) / std)
    df['is_anomaly'] = z_scores > threshold              # 标记 Z-score 超过阈值的行
    return df                                            # 返回包含 is_anomaly 列的副本
```

**数学公式**（Z-score 异常检测）：
$$z_i = \left|\frac{x_i - \mu}{\sigma}\right|$$
$$\text{is\_anomaly} = z_i > \text{threshold} \quad (\text{阈值默认为 } 3.0)$$

**流程图**：

![detect_anomalies](pic/part1/detect_anomalies.png)

---

### 2.6 `feature_combination_comparison`

**位置**：`src/analysis.py:94-155`  
**签名**：`@staticmethod def feature_combination_comparison(df, train_ratio=0.8, validation_ratio=0.1) -> pd.DataFrame`

**用途**：4 种特征组合的消融实验 —— 用同一 RF 模型分别训练，比较 RMSE/MAE/R²/特征数。

**参数 / 返回**：
返回 `DataFrame`（4 行 × 5 列）：
| 特征组合 | RMSE | MAE | R² | 特征数 |
|:---|---:|---:|---:|---:|
| 全部特征(12个) | ... | ... | ... | 12 |
| 仅时间特征(7个) | ... | ... | ... | 7 |
| 仅天气特征(5个) | ... | ... | ... | 5 |
| Top5重要性(5个) | ... | ... | ... | 5 |

**关键逻辑**：
1. 4 种特征组合在 dict 中声明
2. **每个组合独立 train/val/test 划分**（实际只用了 train/test）
3. 每次独立建 `StandardScaler` + `RandomForestRegressor(n_estimators=100, random_state=42)` —— 公平对比
4. 内部用 `BikeShareDataLoader.split_time_series` 复用切分逻辑
5. 注意 `random_state=42` 保证可复现

**关键代码**（`src/analysis.py:94-155`）：
```python
@staticmethod
def feature_combination_comparison(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1
) -> pd.DataFrame:
    from src.data_loader import BikeShareDataLoader
    # 时间序列切分：按时间顺序 80% 训练 / 10% 验证 / 10% 测试
    train_df, val_df, test_df = BikeShareDataLoader.split_time_series(
        df, train_ratio=train_ratio, validation_ratio=validation_ratio
    )
    # 定义「时间特征」子集（除 hr 外都是 datetime 衍生列）
    time_features = ['season', 'yr', 'mnth', 'holiday',
                     'weekday', 'workingday']
    if 'hr' in df.columns:
        time_features.append('hr')                       # 小时级数据才含 hr 列
    # 4 种特征组合定义：None 表示使用全部特征
    combos = {
        '全部特征(12个)': None,                           # 使用下方 all_features
        '仅时间特征(7个)': time_features,                  # 仅时间相关列
        '仅天气特征(5个)': ['temp', 'atemp', 'hum', 'windspeed', 'weathersit'],
        'Top5重要性(5个)': ['hr', 'atemp', 'temp', 'yr', 'workingday'],  # 预实验 Top5
    }
    results = []                                         # 收集每种组合的评测结果
    for name, features in combos.items():
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

        # 全部特征列表（完整基线）
        all_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                        'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                        'windspeed']
        if 'hr' in df.columns:
            all_features.append('hr')
        selected = features if features is not None else all_features   # None → 全部特征
        available = [f for f in selected if f in df.columns]            # 仅取实际存在的列
        X_tr = train_df[available].values                # 训练特征矩阵
        y_tr = train_df['cnt'].values                    # 训练目标
        X_te = test_df[available].values                 # 测试特征矩阵
        y_te = test_df['cnt'].values                     # 测试目标
        scaler = StandardScaler()                        # Z-score 标准化
        X_tr_s = scaler.fit_transform(X_tr)              # 拟合训练集并转换
        X_te_s = scaler.transform(X_te)                  # 用训练集的参数转换测试集
        model = RandomForestRegressor(n_estimators=100, random_state=42)  # 固定随机种子
        model.fit(X_tr_s, y_tr)                          # 训练随机森林
        y_pred = model.predict(X_te_s)                   # 在测试集上预测
        results.append({                                 # 记录本组合的 4 项指标
            '特征组合': name,
            'RMSE': round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
            'MAE': round(float(mean_absolute_error(y_te, y_pred)), 2),
            'R²': round(float(r2_score(y_te, y_pred)), 4),
            '特征数': len(available),
        })
    return pd.DataFrame(results)                         # 4 行 × 5 列的对比表
```

**数学公式**（消融对比指标，同 Part 2）：
$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$$
$$\text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$$
$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

**流程图**：

![feature_combination_comparison](pic/part1/feature_combination_comparison.png)

---

## 3. Part 1 流程图索引

| # | 类型 | 文件 |
|:--:|:---:|:---|
| M1 | 模块概览 | [part1_module_overview.png](pic/part1/part1_module_overview.png) |
| F1 | 函数 | [time_pattern_analysis.png](pic/part1/time_pattern_analysis.png) |
| F2 | 函数 | [weather_impact_analysis.png](pic/part1/weather_impact_analysis.png) |
| F3 | 函数 | [user_type_analysis.png](pic/part1/user_type_analysis.png) |
| F4 | 函数 | [trend_analysis.png](pic/part1/trend_analysis.png) |
| F5 | 函数 | [detect_anomalies.png](pic/part1/detect_anomalies.png) |
| F6 | 函数 | [feature_combination_comparison.png](pic/part1/feature_combination_comparison.png) |

## 4. 调用与被调用关系

```
Hour DataFrame / Day DataFrame
        ↓
┌───────┴───────┐
↓               ↓
time_pattern    weather_impact
user_type       trend
detect_anomalies
       ↓
feature_combination_comparison
   (内部调用 split_time_series)
```

## 5. 注意事项

- `feature_combination_comparison` 内部用 `from src.data_loader import BikeShareDataLoader` —— 函数级 import，依赖 src 包结构
- `weather_impact_analysis` 假定 df 已含 7 个目标列；缺列会 KeyError
- `trend_analysis` 的 if/else 分支冗余（两端代码相同），是历史遗留
- 6 个方法均不修改入参 df（除 `trend_analysis` 内部用 `sort_values().copy()`，原 df 不变）

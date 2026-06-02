# Part 2 · 模型预测（核心）

> 责任人：B · 范围：**2 个核心模块 + 1 个端到端演示**
> 模块 A：`BikeSharePredictor`（通用回归器，6 方法）
> 模块 B：`KalmanFilter1D`（一维卡尔曼滤波器，3 方法 + 1 静态工厂）
> 演示：`demo_kalman_enhancement.main`（端到端 A/B 对比）
> 输出：训练好的模型 + 性能指标 + 特征重要性 DataFrame

## 🌟 核心成果

| 模型 | RMSE | MAE | R² | 较基础 RF 改进 |
|:---|---:|---:|---:|:---:|
| Linear Regression | 159.17 | — | 0.2822 | -54% |
| Gradient Boosting | 99.26 | — | 0.7209 | -16% |
| **基础 RF**（12 特征） | **72.05** | — | **0.8529** | 基准 |
| **🔥 RF + 卡尔曼增强** | **53.32** | — | **0.9195** | **+45% 解释力** |

**关键发现**：卡尔曼滤波提取的"长期趋势"作为新特征，使模型对小时级噪声鲁棒，并贡献 **30.46%** 的特征重要性（仅次于 `hr` 的 53.50%）。

---

## 1. 模块 A：`BikeSharePredictor`

### 1.1 模块概览

![BikeSharePredictor 模块概览](pic/part2/part2_module_predictor.png)

**设计模式**：通用训练-预测-评估器，model_type 工厂切换

**核心思想**：

- 用 `self.model = None` + `self.scaler = StandardScaler()` 封装数据预处理
- `_get_model()` 是工厂方法，支持 3 种算法
- `feature_names` 记录训练时的列顺序，`get_feature_importance` 需要它

### 1.2 `_get_model`

**位置**：`10-林以诺.py:264-271`  
**签名**：`def _get_model(self)`

**用途**：根据 `self.model_type` 返回具体模型实例（RF / GB / Linear）。

**关键逻辑**：

1. `if/elif/elif/else` 简单分支
2. RF 和 GB 用 `n_estimators=100, random_state=42` 保证可复现
3. 未知类型抛 `ValueError`

**关键代码**（`10-林以诺.py:264-271`）：
```python
def _get_model(self):
    if self.model_type == 'random_forest':
        return RandomForestRegressor(n_estimators=100, random_state=42)     # RF：100 棵树，固定种子
    elif self.model_type == 'gradient_boosting':
        return GradientBoostingRegressor(n_estimators=100, random_state=42) # GB：100 轮迭代，固定种子
    elif self.model_type == 'linear_regression':
        return LinearRegression()                                           # 线性回归：无超参数
    else:
        raise ValueError(f"Unknown model type: {self.model_type}")          # 未知类型报错
```

**流程图**：

![_get_model](pic/part2/_get_model.png)

### 1.3 `prepare_features`

**位置**：`10-林以诺.py:273-279`  
**签名**：`def prepare_features(self, df)`

**用途**：从原始 df 中提取 11 基础特征（+hr），返回 X 与列名列表。

**关键逻辑**：

1. `df.copy()` 不修改原数据
2. **基础特征硬编码 11 列**：`season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed`
3. `'hr' in df` 时追加 `hr`（兼容 day 和 hour 数据集）
4. `available = [f for f in base if f in df]` —— 防御缺失列
5. 返回 `(X, features)` 元组

**关键代码**（`10-林以诺.py:273-279`）：
```python
def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    df = df.copy()                                                          # 不修改原始 df
    features = []                                                           # 初始化特征名列表
    base_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',          # 11 个基础特征
                     'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                     'windspeed']
    if 'hr' in df.columns:                                                  # 小时级数据附加 hr
        base_features.append('hr')
    available_features = [f for f in base_features if f in df.columns]      # 防御性过滤缺失列
    X = df[available_features].copy()                                       # 提取特征矩阵
    features = available_features                                           # 保存特征名供后续使用
    return X, features                                                      # 返回 (特征矩阵, 特征名列表)
```

**流程图**：

![prepare_features](pic/part2/prepare_features.png)

### 1.4 `train`

**位置**：`10-林以诺.py:281-284`  
**签名**：`def train(self, X_train, y_train)`

**用途**：fit_transform 标准化 + fit 模型，记录特征名。

**关键逻辑**：

1. `self.model = self._get_model()` 工厂实例化
2. `self.feature_names = X_train.columns.tolist()` **关键**：importance 需要列名
3. `scaler.fit_transform(X_train)` —— 在 train 上 fit，不能在 test 上 fit（防泄漏）
4. `model.fit(X_train_scaled, y_train)` 实际训练

**关键代码**（`10-林以诺.py:281-284`）：
```python
def train(self, X_train: pd.DataFrame, y_train: pd.Series):
    self.model = self._get_model()                                          # 工厂创建模型实例
    self.feature_names = X_train.columns.tolist()                           # 保存特征列名（importance 用）
    X_train_scaled = self.scaler.fit_transform(X_train)                     # 在训练集上拟合标准化参数并转换
    self.model.fit(X_train_scaled, y_train)                                 # 训练模型
```

**数学公式**（Z-score 标准化）：

$$X_{\text{scaled}} = \frac{X - \bar{X}}{\sigma_X}$$

**流程图**：

![train](pic/part2/train.png)

### 1.5 `predict`

**位置**：`10-林以诺.py:286-289`  
**签名**：`def predict(self, X)`

**用途**：用已训练模型预测。

**关键逻辑**：

1. **状态检查**：`if self.model is None: raise ValueError("Model not trained yet!")`
2. `scaler.transform(X)` —— 用 train 时 fit 的 scaler
3. `model.predict(X_scaled)` 返回 ndarray

**关键代码**（`10-林以诺.py:286-289`）：
```python
def predict(self, X: pd.DataFrame) -> np.ndarray:
    if self.model is None:                                                  # 先检查是否已训练
        raise ValueError("Model not trained yet!")
    X_scaled = self.scaler.transform(X)                                     # 用训练时的标准化参数转换（不重新 fit）
    return self.model.predict(X_scaled)                                     # 返回 ndarray 预测值
```

**流程图**：

![predict](pic/part2/predict.png)

### 1.6 `evaluate`

**位置**：`10-林以诺.py:291-295`  
**签名**：`def evaluate(self, X_test, y_test)`

**用途**：算 3 个回归指标。

**关键逻辑**：

1. `y_pred = self.predict(X_test)` 内部调用 predict
2. 三指标并行
3. 返回 `{'rmse': ..., 'mae': ..., 'r2': ...}`

**关键代码**（`10-林以诺.py:291-295`）：
```python
def evaluate(self, X_test: pd.DataFrame,
              y_test: pd.Series) -> Dict[str, float]:
    y_pred = self.predict(X_test)                                           # 先调用 predict 方法获取预测值
    metrics = {                                                             # 同时计算三个回归指标
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),               # 均方根误差（越小越好）
        'mae': mean_absolute_error(y_test, y_pred),                        # 平均绝对误差（越小越好）
        'r2': r2_score(y_test, y_pred)                                     # 决定系数（越接近 1 越好）
    }
    return metrics                                                          # 返回指标字典
```

**数学公式**（回归评估三指标）：

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$$

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$$

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

**流程图**：

![evaluate](pic/part2/evaluate.png)

### 1.7 `get_feature_importance`

**位置**：`10-林以诺.py:297-306`  
**签名**：`def get_feature_importance(self)`

**用途**：取模型特征重要性，按降序返回。

**关键逻辑**：

1. 三级降级：`feature_importances_` → `coef_` → 报错
   - RF/GB 用 `feature_importances_`（Gini 重要性）
   - LinearRegression 用 `np.abs(coef_)`（系数绝对值）
2. 构造 DataFrame 并 `sort_values('importance', ascending=False)` 降序
3. **必须先 train**，否则 `feature_names` 为 None

**关键代码**（`10-林以诺.py:297-306`）：
```python
def get_feature_importance(self) -> pd.DataFrame:
    if self.model is None:                                                  # 必须先训练
        raise ValueError("Model not trained yet!")
    if hasattr(self.model, 'feature_importances_'):                         # RF / GB → Gini 重要性
        importance = self.model.feature_importances_
    elif hasattr(self.model, 'coef_'):                                      # 线性回归 → 系数绝对值
        importance = np.abs(self.model.coef_)
    else:
        raise ValueError("This model does not support feature importance")  # 其他模型不支持
    importance_df = pd.DataFrame({
        'feature': self.feature_names,                                      # 列名为特征名
        'importance': importance                                            # 对应的重要性数值
    }).sort_values('importance', ascending=False)                           # 降序排列，最重要在最前
    return importance_df                                                    # 返回排序后的 DataFrame
```

**输出**：

![特征重要性](../reports/feature_importance.png)

**流程图**：

![get_feature_importance](pic/part2/get_feature_importance.png)

---

## 2. 模块 B：`KalmanFilter1D`（⭐ 核心算法）

### 2.1 模块概览

![KalmanFilter1D 模块概览](pic/part2/part2_module_kalman.png)

**为什么需要卡尔曼**：

- 原始 `cnt` 时序含大量小时级噪声
- 卡尔曼滤波器把"测量值"和"模型预测"融合，输出更平滑的"长期趋势"
- 把这个趋势作为新特征喂给树模型，相当于给模型一个"看透噪声"的眼睛

### 2.2 `KalmanFilter1D.filter`（⭐ 核心 5 步公式）

**位置**：`10-林以诺.py:317-328`  
**签名**：`def filter(self, measurement)`

**用途**：单步卡尔曼滤波 —— 输入一个测量值，返回滤波后的估计值。

**参数 / 返回**：

| 参数 | 类型 | 默认 | 说明 |
|:---|:---|:---|:---|
| `self.process_variance` | `float` | `1e-5` | 过程方差 Q（系统演化噪声） |
| `self.measurement_variance` | `float` | `0.1**2` | 测量方差 R（传感器噪声） |
| `measurement` | `float` | — | 当前时刻的观测值 |

返回：滤波后的状态估计（后验均值）

**5 步公式**（LaTeX 渲染）：

| 步骤 | 公式 | 含义 |
|:---:|:---|:---|
| ① 先验预测 | $x_k^- = x_{k-1}$ | 上次后验即本次先验 |
| ② 先验协方差 | $P_k^- = P_{k-1} + Q$ | 系统噪声叠加 |
| ③ 卡尔曼增益 | $K_k = \dfrac{P_k^-}{P_k^- + R}$ | 信任测量的权重 |
| ④ 后验估计 | $x_k = x_k^- + K_k(z_k - x_k^-)$ | 加权融合 |
| ⑤ 后验协方差 | $P_k = (1 - K_k) P_k^-$ | 更新不确定性 |

**关键逻辑**：

1. 首次调用时 `initialized=False` —— 用测量值初始化
2. 后续按 5 步更新
3. 状态保存在 `self.posterior_estimate` 与 `self.posterior_error_estimate`，跨调用累积

**关键代码**（`10-林以诺.py:317-328`）：
```python
def filter(self, measurement: float) -> float:
    if not self.initialized:                                                # 首次调用：用测量值初始化
        self.posterior_estimate = measurement                               # 后验估计 ← 首个测量值
        self.posterior_error_estimate = self.measurement_variance           # 后验误差 ← 测量方差 R
        self.initialized = True                                             # 标记已初始化
        return self.posterior_estimate                                      # 返回首个估计值

    # ① 先验预测：当前后验直接作为下一时刻先验
    prior_estimate = self.posterior_estimate
    # ② 先验协方差：后验误差 + 过程噪声 Q
    prior_error_estimate = self.posterior_error_estimate + self.process_variance

    # ③ 卡尔曼增益：权衡测量与先验的置信度
    kalman_gain = prior_error_estimate / (prior_error_estimate + self.measurement_variance)
    # ④ 后验估计：先验 + 增益 × (测量 - 先验)
    self.posterior_estimate = prior_estimate + kalman_gain * (measurement - prior_estimate)
    # ⑤ 后验协方差：更新不确定性
    self.posterior_error_estimate = (1 - kalman_gain) * prior_error_estimate

    return self.posterior_estimate                                          # 返回滤波后的平滑值
```

**数学公式**（5 步完整推导）：

$$x_k^- = x_{k-1}$$

$$P_k^- = P_{k-1} + Q$$

$$K_k = \frac{P_k^-}{P_k^- + R}$$

$$x_k = x_k^- + K_k(z_k - x_k^-)$$

$$P_k = (1 - K_k) P_k^-$$

**流程图**：

![kalman_filter](pic/part2/kalman_filter.png)

### 2.3 `KalmanFilter1D.filter_batch`

**位置**：`10-林以诺.py:330-334`  
**签名**：`def filter_batch(self, measurements)`

**用途**：对整个时序数组逐元素调用 `filter`，返回同形状估计数组。

**关键逻辑**：

1. `np.zeros_like(measurements)` 预分配
2. `for i, z in enumerate(...)` Python 循环
3. `estimates[i] = self.filter(z)` —— **状态在 self 内累积**，因此按时间顺序遍历很重要

**注意**：必须**先按时间排序**（用 `add_kalman_feature` 自动处理）

**关键代码**（`10-林以诺.py:330-334`）：
```python
def filter_batch(self, measurements: np.ndarray) -> np.ndarray:
    estimates = np.zeros_like(measurements)                                 # 预分配与输入同形状的数组
    for i, z in enumerate(measurements):                                    # 按时间顺序逐元素滤波
        estimates[i] = self.filter(z)                                       # 每次 filter 更新 self 内部状态
    return estimates                                                        # 返回完整的平滑估计序列
```

**流程图**：

![filter_batch](pic/part2/kalman_filter_batch.png)

### 2.4 `KalmanFilter1D.add_kalman_feature`（静态工厂）

**位置**：`10-林以诺.py:336-347`  
**签名**：`@staticmethod def add_kalman_feature(df, column='cnt', process_variance=1e-5, measurement_variance=0.5**2)`

**用途**：在 DataFrame 上**一行调用**完成"排序 + 批量滤波 + 新增列"。

**参数 / 返回**：

| 参数 | 类型 | 默认 | 说明 |
|:---|:---|:---|:---|
| `df` | `pd.DataFrame` | — | 必须含 `column` 列 |
| `column` | `str` | `'cnt'` | 要滤波的目标列 |
| `process_variance` | `float` | `1e-5` | Q |
| `measurement_variance` | `float` | `0.5**2` | R（**注意**这里默认 0.25，比 filter() 的 0.01 大） |

返回 df 副本，新增 `{column}_kalman_trend` 列。

**关键逻辑**：

1. `df.copy()` 不修改原数据
2. **列存在性检查**：`if column not in df: raise ValueError`
3. **智能排序**：
   - 有 `dteday` + `hr` → 按两者排
   - 仅有 `dteday` → 按日期排
   - 都没有 → 假定已排好
4. `KalmanFilter1D(Q, R)` 实例化
5. `kf.filter_batch(df[column].values.astype(float))`
6. 新列名 `f'{column}_kalman_trend'`

**关键代码**（`10-林以诺.py:336-347`）：
```python
@staticmethod
def add_kalman_feature(df: pd.DataFrame,
                      column: str = 'cnt',
                      process_variance: float = 1e-5,
                      measurement_variance: float = 0.5**2) -> pd.DataFrame:
    df_copy = df.copy()                                                     # 不修改原始 DataFrame
    if column not in df_copy.columns:                                       # 防御：目标列必须存在
        raise ValueError(f"Column '{column}' not found in dataframe")
    # 智能排序：同时有日期和小时 → 双键排序
    if 'dteday' in df_copy.columns and 'hr' in df_copy.columns:
        df_copy = df_copy.sort_values(['dteday', 'hr']).reset_index(drop=True)
    elif 'dteday' in df_copy.columns:                                       # 仅有日期 → 单键排序
        df_copy = df_copy.sort_values('dteday').reset_index(drop=True)
    # 实例化卡尔曼滤波器（Q 和 R 在此传入）
    kf = KalmanFilter1D(process_variance=process_variance,
                       measurement_variance=measurement_variance)
    kalman_smoothed = kf.filter_batch(df_copy[column].values.astype(float)) # 批量滤波获取平滑趋势
    feature_name = f'{column}_kalman_trend'                                 # 新特征列名
    df_copy[feature_name] = kalman_smoothed                                 # 将趋势列加入 DataFrame
    return df_copy                                                          # 返回包含新特征的副本
```

**流程图**：

![add_kalman_feature](pic/part2/add_kalman_feature.png)

### 2.5 超参数 Q 与 R 的调参经验

| 参数 | 含义 | 调大效果 | 调小效果 |
|:---|:---|:---|:---|
| Q (process_variance) | 系统演化噪声 | 更信任最新测量，趋势更跳动 | 更信任历史估计，趋势更平滑 |
| R (measurement_variance) | 测量噪声 | 更信任历史估计，趋势更平滑 | 更信任最新测量，跟踪更紧 |

**项目实测**：
- `demo_kalman_enhancement.py` 用 `Q=10, R=50**2`（较激进，跟踪快）
- `webapp/app.py` 用 `Q=1e-5, R=0.5**2`（保守，平滑）
- notebook 5.2 节展示两次

---

## 3. 端到端演示：`demo_kalman_enhancement.main`

**位置**：`10-林以诺.py:537-661`（`__main__` 入口）  
**签名**：`def main()`

**用途**：完整演示"基础 vs 增强"模型对比，9 步输出全部指标。

**9 步流程**：

| 步 | 动作 | 关键参数 |
|:--:|:---|:---|
| 1 | 加载数据 | `BikeShareDataLoader().load_hour_data()` |
| 2 | 时序划分 | `split_time_series` (8:1:1) |
| 3 | 准备基础特征 | `prepare_features` → 12 特征 |
| 4 | 训练 + 评估基础模型 | 记录 RMSE/MAE/R² |
| 5 | 生成卡尔曼特征 | `add_kalman_feature(Q=10, R=50²)` |
| 6 | 合并 13 特征 | 基础 + cnt_kalman_trend |
| 7 | 训练 + 评估增强模型 | 同 4 步 |
| 8 | 计算 3 指标改进率 | RMSE/MAE/R² % |
| 9 | 输出特征重要性 Top10 | `get_feature_importance().head(10)` |

**关键代码**（`demo_kalman_enhancement.py:6-86`）：
```python
def main():
    print("=== 卡尔曼滤波特征增强演示 ===\n")

    loader = BikeShareDataLoader()                                          # 数据加载器
    hour_df = loader.load_hour_data()                                       # 加载小时级数据

    train_df, val_df, test_df = BikeShareDataLoader.split_time_series(hour_df)  # 8:1:1 时序划分

    # === 第一部分：基础模型（仅 12 个原始特征）===
    base_predictor = BikeSharePredictor(model_type='random_forest')          # 随机森林预测器
    X_train_base, base_features = base_predictor.prepare_features(train_df)  # 提取训练特征
    X_test_base, _ = base_predictor.prepare_features(test_df)               # 提取测试特征
    y_train = train_df['cnt']                                               # 训练目标
    y_test = test_df['cnt']                                                 # 测试目标

    base_predictor.train(X_train_base, y_train)                             # 训练基础模型
    base_metrics = base_predictor.evaluate(X_test_base, y_test)             # 评估基础模型

    # === 第二部分：增强模型（基础 + 卡尔曼趋势特征）===
    train_enhanced = KalmanFilter1D.add_kalman_feature(                     # 对训练集加卡尔曼趋势
        train_df, column='cnt',
        process_variance=10.0, measurement_variance=50.0**2)
    test_enhanced = KalmanFilter1D.add_kalman_feature(                      # 对测试集加卡尔曼趋势
        test_df, column='cnt',
        process_variance=10.0, measurement_variance=50.0**2)

    enhanced_predictor = BikeSharePredictor(model_type='random_forest')     # 第二个独立预测器
    all_features = base_features + ['cnt_kalman_trend']                     # 合并 13 个特征
    available_features = [f for f in all_features if f in train_enhanced.columns]
    X_train_enhanced = train_enhanced[available_features]                   # 增强训练集
    X_test_enhanced = test_enhanced[available_features]                     # 增强测试集

    enhanced_predictor.train(X_train_enhanced, y_train)                     # 训练增强模型
    enhanced_metrics = enhanced_predictor.evaluate(X_test_enhanced, y_test) # 评估增强模型

    # 计算改进率：RMSE 下降百分比、R² 相对剩余方差的提升
    rmse_imp = (base_metrics['rmse'] - enhanced_metrics['rmse']) / base_metrics['rmse'] * 100
    r2_imp = (enhanced_metrics['r2'] - base_metrics['r2']) / (1 - base_metrics['r2']) * 100

    importance_df = enhanced_predictor.get_feature_importance()             # 查看增强模型特征重要性
    print(importance_df.head(10))                                           # 打印 Top10
```

**输出**：

![模型性能](../reports/model_performance.png)

![预测散点对比](../reports/prediction_scatter_compare.png)

**实测结果**（来自 notebook 5.2 节）：

| 指标 | 基础模型 | 增强模型 | 改进率 |
|:---|---:|---:|---:|
| RMSE | 72.05 | 53.32 | **-26.0%** |
| MAE | ~55 | ~40 | **~-27%** |
| R² | 0.8529 | 0.9195 | **+45.23%**（相对剩余方差） |

**增强模型 Top 5 特征重要性**：
1. `hr` —— **53.50%**（较基础 60.59% 略降）
2. `cnt_kalman_trend` —— **30.46%**（新特征，直接占据第二）
3. `workingday` —— 9.87%
4. `weathersit` —— 1.11%
5. `hum` —— 1.05%

**流程图**：

![demo_kalman_main](pic/part2/demo_kalman_main.dot.svg)

---

## 4. Part 2 流程图索引

| # | 类型 | 文件 |
|:--:|:---:|:---|
| M2A | 模块 A 概览 | [part2_module_predictor.png](pic/part2/part2_module_predictor.png) |
| M2B | 模块 B 概览 | [part2_module_kalman.png](pic/part2/part2_module_kalman.png) |
| F7  | `_get_model` | [_get_model.png](pic/part2/_get_model.png) |
| F8  | `prepare_features` | [prepare_features.png](pic/part2/prepare_features.png) |
| F9  | `train` | [train.png](pic/part2/train.png) |
| F10 | `predict` | [predict.png](pic/part2/predict.png) |
| F11 | `evaluate` | [evaluate.png](pic/part2/evaluate.png) |
| F12 | `get_feature_importance` | [get_feature_importance.png](pic/part2/get_feature_importance.png) |
| F13 | `kalman_filter` ⭐ | [kalman_filter.png](pic/part2/kalman_filter.png) |
| F14 | `filter_batch` | [kalman_filter_batch.png](pic/part2/kalman_filter_batch.png) |
| F15 | `add_kalman_feature` | [add_kalman_feature.png](pic/part2/add_kalman_feature.png) |
| F16 | `demo_kalman_main` | [demo_kalman_main.png](pic/part2/demo_kalman_main.png) |

## 5. 注意事项

- **train/test 划分前不要 fit scaler** —— `train()` 内部用 `fit_transform`，`predict()` 用 `transform`
- **卡尔曼的状态跨调用累积** —— `filter_batch` 必须按时间顺序遍历
- **`add_kalman_feature` 的 R 默认 0.25**，而 `filter()` 默认 0.01 —— 工厂的 R 更大，趋势更平滑
- **特征重要性 RF vs LR 不同源**：RF 用 `feature_importances_`，LR 用 `|coef_`，注意 `get_feature_importance` 内的 hasattr 降级
- **demo_kalman_enhancement.main 是教学脚本** —— 打印详细过程，不适合生产
- **webapp/app.py 中两处独立的 Kalman 调用** —— `make_prediction_compare_scatter` 与 `generate_prediction_residual_plot_base64`，Q=1e-5 R=0.5²

## 6. 运行结果

### 6.1 核心指标表

| 模型 | RMSE | R² | 特征重要性 Top1 |
|:---|---:|---:|:---|
| 基础 RF | 72.05 | 0.8529 | hr（60.59%） |
| RF + Kalman | 53.32 | 0.9195 | hr（53.50%）+ kalman_trend（30.46%） |

### 6.2 输出图片

| 图表 | 文件 |
|:---|:---|
| 特征重要性 | `notebooks/reports/feature_importance.png` |
| 特征重要性对比 | `notebooks/reports/feature_importance_compare.png` |
| 模型性能 | `notebooks/reports/model_performance.png` |
| 预测散点对比 | `notebooks/reports/prediction_scatter_compare.png` |

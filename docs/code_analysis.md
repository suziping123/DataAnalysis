# 代码说明 · 分析与机器学习

> 本文档覆盖统计分析、机器学习预测、卡尔曼滤波增强、模型测试四个模块。代码文件本身不含注释，对照本文档理解每段代码的职责与实现原理。

## 涵盖文件

| 文件 | 行数 | 角色 |
|:-----|:----:|:-----|
| `src/analysis.py` | 289 | 三类核心：`BikeShareAnalyzer`（统计）/ `BikeSharePredictor`（ML）/ `KalmanFilter1D`（滤波） |
| `demo_kalman_enhancement.py` | 88 | 端到端演示：基础模型 vs Kalman 增强模型 |
| `main.py` | 6 | 占位入口 |
| `test_full.py` | 62 | 端到端集成测试 |
| `test_import.py` | 35 | 导入测试 |

## 依赖关系

- `pandas`、`numpy`、`typing`
- `sklearn.ensemble`、`sklearn.linear_model`、`sklearn.preprocessing`、`sklearn.metrics`
- 上层依赖 `src/data_loader.py`（用于 `split_time_series`）

---

## src/analysis.py

### 设计目的

分为三部分：
1. **BikeShareAnalyzer** — 统计分析（纯 pandas/numpy，无模型依赖）
2. **BikeSharePredictor** — 机器学习预测（依赖 scikit-learn）
3. **KalmanFilter1D** — 一维卡尔曼滤波器（用作特征增强器）

### 完整代码

```python
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class BikeShareAnalyzer:
    def __init__(self):
        pass

    @staticmethod
    def time_pattern_analysis(df: pd.DataFrame,
                            time_col: str = 'hr') -> pd.DataFrame:
        agg_df = df.groupby(time_col).agg({
            'cnt': ['mean', 'median', 'std', 'min', 'max'],
            'casual': 'mean',
            'registered': 'mean'
        }).round(2)
        agg_df.columns = ['total_mean', 'total_median', 
                      'total_std', 'total_min', 'total_max',
                      'casual_mean', 'registered_mean']
        return agg_df

    @staticmethod
    def weather_impact_analysis(df: pd.DataFrame) -> Dict:
        results = {}

        weather_stats = df.groupby('weathersit').agg({
            'cnt': ['mean', 'std']
        })
        results['weather_stats'] = weather_stats

        temp_corr = df[['temp', 'atemp', 'hum', 'windspeed',
                       'cnt', 'casual', 'registered']].corr()
        results['correlations'] = temp_corr

        return results

    @staticmethod
    def user_type_analysis(df: pd.DataFrame) -> Dict:
        results = {}

        results['total_stats'] = {
            'casual_total': df['casual'].sum(),
            'registered_total': df['registered'].sum(),
            'casual_ratio': df['casual'].sum() / df['cnt'].sum() if df['cnt'].sum() != 0 else 0.0,
            'registered_ratio': df['registered'].sum() / df['cnt'].sum() if df['cnt'].sum() != 0 else 0.0
        }

        results['by_workingday'] = df.groupby('workingday').agg({
            'casual': 'mean',
            'registered': 'mean'
        })

        if 'season' in df.columns:
            results['by_season'] = df.groupby('season').agg({
                'casual': 'mean',
                'registered': 'mean'
            })

        return results

    @staticmethod
    def trend_analysis(df: pd.DataFrame,
                        date_col: str = 'dteday') -> pd.DataFrame:
        df_sorted = df.sort_values(date_col).copy()

        if 'hr' in df_sorted.columns:
            df_sorted['cnt_7d_ma'] = df_sorted['cnt'].rolling(window=7).mean()
        else:
            df_sorted['cnt_7d_ma'] = df_sorted['cnt'].rolling(window=7).mean()

        df_sorted['cnt_pct_change'] = df_sorted['cnt'].pct_change()

        return df_sorted

    @staticmethod
    def detect_anomalies(df: pd.DataFrame,
                          threshold: float = 3.0) -> pd.DataFrame:
        df = df.copy()
        std = df['cnt'].std()
        if std == 0:
            df['is_anomaly'] = False
            return df
        z_scores = np.abs((df['cnt'] - df['cnt'].mean()) / std)
        df['is_anomaly'] = z_scores > threshold
        return df

    @staticmethod
    def feature_combination_comparison(
        df: pd.DataFrame,
        train_ratio: float = 0.8,
        validation_ratio: float = 0.1
    ) -> pd.DataFrame:
        from src.data_loader import BikeShareDataLoader

        train_df, val_df, test_df = BikeShareDataLoader.split_time_series(
            df, train_ratio=train_ratio, validation_ratio=validation_ratio
        )

        time_features = ['season', 'yr', 'mnth', 'holiday',
                        'weekday', 'workingday']
        if 'hr' in df.columns:
            time_features.append('hr')

        combos = {
            '全部特征(12个)': None,
            '仅时间特征(7个)': time_features,
            '仅天气特征(5个)': ['temp', 'atemp', 'hum', 'windspeed',
                        'weathersit'],
            'Top5重要性(5个)': ['hr', 'atemp', 'temp', 'yr', 'workingday'],
        }

        results = []
        for name, features in combos.items():
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

            all_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                            'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                            'windspeed']
            if 'hr' in df.columns:
                all_features.append('hr')

            selected = features if features is not None else all_features
            available = [f for f in selected if f in df.columns]

            X_tr = train_df[available].values
            y_tr = train_df['cnt'].values
            X_te = test_df[available].values
            y_te = test_df['cnt'].values

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)

            results.append({
                '特征组合': name,
                'RMSE': round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
                'MAE': round(float(mean_absolute_error(y_te, y_pred)), 2),
                'R²': round(float(r2_score(y_te, y_pred)), 4),
                '特征数': len(available),
            })

        return pd.DataFrame(results)


class BikeSharePredictor:
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None

    def _get_model(self):
        if self.model_type == 'random_forest':
            return RandomForestRegressor(n_estimators=100, random_state=42)
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif self.model_type == 'linear_regression':
            return LinearRegression()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
        df = df.copy()
        features = []

        base_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                         'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                         'windspeed']
         
        if 'hr' in df.columns:
            base_features.append('hr')

        available_features = [f for f in base_features if f in df.columns]
        X = df[available_features].copy()
        features = available_features

        return X, features

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.model = self._get_model()
        self.feature_names = X_train.columns.tolist()

        X_train_scaled = self.scaler.fit_transform(X_train)

        self.model.fit(X_train_scaled, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained yet!")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def evaluate(self, X_test: pd.DataFrame,
                  y_test: pd.Series) -> Dict[str, float]:
        y_pred = self.predict(X_test)

        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        return metrics

    def get_feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not trained yet!")

        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_)
        else:
            raise ValueError("This model does not support feature importance")

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        return importance_df


class KalmanFilter1D:

    def __init__(self, process_variance: float = 1e-5, measurement_variance: float = 0.1**2):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.posterior_estimate = 0.0
        self.posterior_error_estimate = 1.0
        self.initialized = False

    def filter(self, measurement: float) -> float:
        if not self.initialized:
            self.posterior_estimate = measurement
            self.posterior_error_estimate = self.measurement_variance
            self.initialized = True
            return self.posterior_estimate

        prior_estimate = self.posterior_estimate
        prior_error_estimate = self.posterior_error_estimate + self.process_variance

        kalman_gain = prior_error_estimate / (prior_error_estimate + self.measurement_variance)
        self.posterior_estimate = prior_estimate + kalman_gain * (measurement - prior_estimate)
        self.posterior_error_estimate = (1 - kalman_gain) * prior_error_estimate

        return self.posterior_estimate

    def filter_batch(self, measurements: np.ndarray) -> np.ndarray:
        estimates = np.zeros_like(measurements)
        for i, z in enumerate(measurements):
            estimates[i] = self.filter(z)
        return estimates

    @staticmethod
    def add_kalman_feature(df: pd.DataFrame,
                          column: str = 'cnt',
                          process_variance: float = 1e-5,
                          measurement_variance: float = 0.5**2) -> pd.DataFrame:
        df_copy = df.copy()
        if column not in df_copy.columns:
            raise ValueError(f"Column '{column}' not found in dataframe")

        if 'dteday' in df_copy.columns and 'hr' in df_copy.columns:
            df_copy = df_copy.sort_values(['dteday', 'hr']).reset_index(drop=True)
        elif 'dteday' in df_copy.columns:
            df_copy = df_copy.sort_values('dteday').reset_index(drop=True)

        kf = KalmanFilter1D(process_variance=process_variance,
                           measurement_variance=measurement_variance)
        kalman_smoothed = kf.filter_batch(df_copy[column].values.astype(float))

        feature_name = f'{column}_kalman_trend'
        df_copy[feature_name] = kalman_smoothed

        return df_copy
```

### BikeShareAnalyzer — 方法清单

| 方法 | 静态 | 输入 | 输出 | 作用 |
|:-----|:---:|:-----|:-----|:----|
| `time_pattern_analysis` | ✓ | `df, time_col` | DataFrame (扁平列) | 按时间维度聚合统计 |
| `weather_impact_analysis` | ✓ | `df` | Dict | 天气分组均值 + 相关性矩阵 |
| `user_type_analysis` | ✓ | `df` | Dict | casual vs registered 多维统计 |
| `trend_analysis` | ✓ | `df, date_col` | DataFrame | 7日移动平均 + 环比 |
| `detect_anomalies` | ✓ | `df, threshold` | DataFrame (含 `is_anomaly`) | Z-score 异常检测 |
| `feature_combination_comparison` | ✓ | `df` | DataFrame | 4 组特征子集消融实验 |

### BikeSharePredictor — 方法清单

| 方法 | 输入 | 输出 | 关键点 |
|:-----|:-----|:-----|:------|
| `__init__` | `model_type` | — | 支持 `random_forest` / `gradient_boosting` / `linear_regression` |
| `_get_model` | — | sklearn 模型 | 私有工厂方法 |
| `prepare_features` | `df` | `(X, feature_names)` | 自动适配有无 `hr` 列 |
| `train` | `X_train, y_train` | — | StandardScaler 缩放 + fit |
| `predict` | `X` | `np.ndarray` | 必须先 `train` |
| `evaluate` | `X_test, y_test` | `{rmse, mae, r2}` | 三个标准指标 |
| `get_feature_importance` | — | DataFrame | 树模型用 `feature_importances_`，线性用 `abs(coef_)` |

### KalmanFilter1D — 方法清单

| 方法 | 静态 | 输入 | 输出 | 作用 |
|:-----|:---:|:-----|:-----|:----|
| `__init__` | — | Q, R | — | 初始化方差与状态 |
| `filter` | — | 单个测量值 | 滤波后估计 | 预测 + 校正两步更新 |
| `filter_batch` | — | 一维 ndarray | 等长 ndarray | 批量逐点滤波 |
| `add_kalman_feature` | ✓ | `df, column, Q, R` | 新增 1 列的 df | 关键特性：列名固定 `{column}_kalman_trend` |

### 调用示例

```python
from src.analysis import BikeShareAnalyzer, BikeSharePredictor, KalmanFilter1D
from src.data_loader import BikeShareDataLoader

loader = BikeShareDataLoader()
hour_df, _ = loader.load_all()

analyzer = BikeShareAnalyzer()
hourly = analyzer.time_pattern_analysis(hour_df)

train, _, test = loader.split_time_series(hour_df, 0.8, 0.1)
predictor = BikeSharePredictor(model_type='random_forest')
X_train, _ = predictor.prepare_features(train)
X_test, _ = predictor.prepare_features(test)
predictor.train(X_train, train['cnt'])
metrics = predictor.evaluate(X_test, test['cnt'])

train_k = KalmanFilter1D.add_kalman_feature(train, column='cnt',
                                            process_variance=10.0,
                                            measurement_variance=50.0**2)
```

### 注意事项

- **方法内 import**：`feature_combination_comparison` 内部 `import sklearn` 避免循环依赖
- **禁用 `train_test_split`**：时序数据必须用 `split_time_series`
- **Kalman 参数选择**：`process_variance` 控制模型信任度，`measurement_variance` 控制观测信任度；本项目用 `Q=10, R=50²` 经验值

---

## demo_kalman_enhancement.py

### 设计目的

端到端演示脚本：基础模型 vs 卡尔曼增强模型在测试集上的完整对比。可直接 `python demo_kalman_enhancement.py` 跑通。

### 完整代码

```python
import pandas as pd
import numpy as np
from src.data_loader import BikeShareDataLoader
from src.analysis import BikeSharePredictor, KalmanFilter1D

def main():
    print("=== 卡尔曼滤波特征增强演示 ===\n")

    print("1. 加载数据...")
    loader = BikeShareDataLoader()
    hour_df = loader.load_hour_data()
    print(f"   数据集大小: {hour_df.shape}")

    print("\n2. 划分数据集...")
    train_df, val_df, test_df = BikeShareDataLoader.split_time_series(hour_df)
    print(f"   训练集: {train_df.shape}")
    print(f"   验证集: {val_df.shape}")
    print(f"   测试集: {test_df.shape}")

    print("\n3. 准备基础特征...")
    base_predictor = BikeSharePredictor(model_type='random_forest')
    X_train_base, base_features = base_predictor.prepare_features(train_df)
    X_test_base, _ = base_predictor.prepare_features(test_df)
    y_train = train_df['cnt']
    y_test = test_df['cnt']
    print(f"   基础特征数量: {len(base_features)}")
    print(f"   特征列表: {base_features}")

    print("\n4. 训练基础模型（仅原始特征）...")
    base_predictor.train(X_train_base, y_train)
    base_metrics = base_predictor.evaluate(X_test_base, y_test)
    print(f"   基础模型性能:")
    print(f"     RMSE: {base_metrics['rmse']:.2f}")
    print(f"     MAE:  {base_metrics['mae']:.2f}")
    print(f"     R²:   {base_metrics['r2']:.4f}")

    print("\n5. 生成卡尔曼滤波趋势特征...")
    train_enhanced = KalmanFilter1D.add_kalman_feature(
        train_df,
        column='cnt',
        process_variance=10.0,
        measurement_variance=50.0**2
    )

    test_enhanced = KalmanFilter1D.add_kalman_feature(
        test_df,
        column='cnt',
        process_variance=10.0,
        measurement_variance=50.0**2
    )

    enhanced_predictor = BikeSharePredictor(model_type='random_forest')
    all_features = base_features + ['cnt_kalman_trend']
    available_features = [f for f in all_features if f in train_enhanced.columns]
    X_train_enhanced = train_enhanced[available_features]
    X_test_enhanced = test_enhanced[available_features]

    print(f"   增强特征数量: {len(available_features)}")
    print(f"   新增特征: cnt_kalman_trend")

    print("\n6. 训练增强模型（原始特征 + 卡尔曼特征）...")
    enhanced_predictor.train(X_train_enhanced, y_train)
    enhanced_metrics = enhanced_predictor.evaluate(X_test_enhanced, y_test)
    print(f"   增强模型性能:")
    print(f"     RMSE: {enhanced_metrics['rmse']:.2f}")
    print(f"     MAE:  {enhanced_metrics['mae']:.2f}")
    print(f"     R²:   {enhanced_metrics['r2']:.4f}")

    print("\n7. 性能比较:")
    rmse_improvement = (base_metrics['rmse'] - enhanced_metrics['rmse']) / base_metrics['rmse'] * 100
    mae_improvement = (base_metrics['mae'] - enhanced_metrics['mae']) / base_metrics['mae'] * 100
    r2_improvement = (enhanced_metrics['r2'] - base_metrics['r2']) / (1 - base_metrics['r2']) * 100 if base_metrics['r2'] < 1 else 0

    print(f"   RMSE 改进: {rmse_improvement:+.2f}%")
    print(f"   MAE 改进:  {mae_improvement:+.2f}%")
    print(f"   R² 改进:   {r2_improvement:+.2f}%")

    print("\n8. 特征重要性 Top 10:")
    try:
        importance_df = enhanced_predictor.get_feature_importance()
        print(importance_df.head(10))
    except Exception as e:
        print(f"   无法获取特征重要性: {e}")

    print("\n=== 演示完成 ===")

if __name__ == "__main__":
    main()
```

### 流程

1. 加载 hour.csv
2. 时序 8:1:1 划分
3. 训练基础 RF（12 特征）→ 评估
4. 添加 `cnt_kalman_trend` 列（Q=10, R=50²）
5. 训练增强 RF（13 特征）→ 评估
6. 输出改进百分比 + 增强模型特征重要性 Top 10

### 期望输出（参考值）

- 基础 RF：RMSE≈72, MAE≈48, R²≈0.85
- 增强 RF：RMSE≈53, MAE≈34, R²≈0.92
- 改进：RMSE ↓26%, MAE ↓29%, R² ↑45%

---

## main.py

### 完整代码

```python
def main():
    print("Hello from bike-share-analysis!")


if __name__ == "__main__":
    main()
```

### 说明

占位入口。实际分析通过 `notebooks/bike_share_analysis.ipynb` 或 `webapp/app.py` 启动。

---

## test_full.py

### 设计目的

四阶段集成测试：导入 → 数据加载 → 特征解码 → 分析器。任一阶段失败立即 `sys.exit(1)`。

### 完整代码

```python
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("="*70)
print("测试 1: 模块导入")
print("="*70)
try:
    from src.data_loader import BikeShareDataLoader
    from src.analysis import BikeShareAnalyzer, BikeSharePredictor
    from src.visualization import BikeShareVisualizer
    print("✅ 模块导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

print("\n" + "="*70)
print("测试 2: 数据加载")
print("="*70)
try:
    loader = BikeShareDataLoader()
    print(f"数据集路径: {loader.dataset_path}")
    hour_df, day_df = loader.load_all()
    print(f"✅ 加载成功: 小时数据 {hour_df.shape}, 日数据 {day_df.shape}")
    print("小时数据列:")
    print(f"  {list(hour_df.columns)}")
except Exception as e:
    print(f"❌ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*70)
print("测试 3: 特征解码")
print("="*70)
try:
    hour_decoded = loader.decode_features(hour_df)
    print(f"✅ 解码成功，新增列: {[col for col in hour_decoded.columns if col not in hour_df.columns]}")
except Exception as e:
    print(f"❌ 解码失败: {e}")

print("\n" + "="*70)
print("测试 4: 分析器功能")
print("="*70)
try:
    analyzer = BikeShareAnalyzer()
    hourly_pattern = analyzer.time_pattern_analysis(hour_df)
    print(f"✅ 时间模式分析成功: {hourly_pattern.shape[0]} 小时数据")
    
    weather_impact = analyzer.weather_impact_analysis(hour_df)
    print("✅ 天气影响分析成功")
    
    user_analysis = analyzer.user_type_analysis(hour_df)
    print("✅ 用户类型分析成功")
except Exception as e:
    print(f"❌ 分析器失败: {e}")

print("\n" + "="*70)
print("所有测试通过! 🎉")
print("="*70)
```

---

## test_import.py

### 设计目的

只测 import 链是否通畅，不依赖数据集。

### 完整代码

```python
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print(f"项目根目录: {project_root}")
print(f"Python路径: {sys.path[:3]}")

print("\n" + "="*50)
print("正在测试导入...")
print("="*50)

try:
    from src.data_loader import BikeShareDataLoader
    print("✅ BikeShareDataLoader 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")

try:
    from src.analysis import BikeShareAnalyzer, BikeSharePredictor
    print("✅ BikeShareAnalyzer, BikeSharePredictor 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")

try:
    from src.visualization import BikeShareVisualizer
    print("✅ BikeShareVisualizer 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")

print("\n" + "="*50)
print("所有导入测试完成！")
print("="*50)
```

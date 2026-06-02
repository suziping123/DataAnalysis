# 代码说明 · 数据层

> 本文档覆盖数据加载、路径管理、特征解码、数据质检两个模块。代码文件本身不含注释，对照本文档理解每段代码的职责与实现原理。

## 涵盖文件

| 文件 | 行数 | 角色 |
|:-----|:----:|:-----|
| `src/data_loader.py` | 86 | CSV 加载、路径推断、特征解码、时序划分 |
| `src/data_cleaner.py` | 144 | 数据五重质量检查、清洗、保存 |

## 依赖关系

- `pandas`、`numpy`、`pathlib`、`typing`
- `data_cleaner` 独立于 `data_loader`
- 上层 `analysis.py` 与 `webapp/app.py` 都会调用 `BikeShareDataLoader`

---

## src/data_loader.py

### 设计目的

将 CSV 原始数据加载为 pandas DataFrame，并完成：
1. 文件路径管理（自动推断项目根）
2. 日期列解析为 datetime 类型
3. 数值编码字段解码为人类可读的中文标签
4. 时间序列专用的按时间顺序划分（避免数据泄露）

### 完整代码

```python
import pandas as pd
import numpy as np
from pathlib import Path


class BikeShareDataLoader:
    def __init__(self, dataset_path: str | None = None):
        if dataset_path is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent
            self.dataset_path = project_root / "dataset"
        else:
            self.dataset_path = Path(dataset_path)

        self.dataset_path = self.dataset_path.resolve()

        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Cannot find dataset folder: {self.dataset_path}")

        self.hour_df = None
        self.day_df = None

    def load_hour_data(self) -> pd.DataFrame:
        hour_path = self.dataset_path / "hour.csv"
        if not hour_path.exists():
            raise FileNotFoundError(f"Cannot find file: {hour_path}")

        self.hour_df = pd.read_csv(hour_path)
        self.hour_df['dteday'] = pd.to_datetime(self.hour_df['dteday'])
        return self.hour_df

    def load_day_data(self) -> pd.DataFrame:
        day_path = self.dataset_path / "day.csv"
        if not day_path.exists():
            raise FileNotFoundError(f"Cannot find file: {day_path}")

        self.day_df = pd.read_csv(day_path)
        self.day_df['dteday'] = pd.to_datetime(self.day_df['dteday'])
        return self.day_df

    def load_all(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        self.load_hour_data()
        self.load_day_data()
        return self.hour_df, self.day_df

    @staticmethod
    def decode_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        season_map = {1: "春季", 2: "夏季", 3: "秋季", 4: "冬季"}
        df['season_name'] = df['season'].map(season_map)

        df['year'] = df['yr'].map({0: 2011, 1: 2012})

        weather_map = {
            1: "晴朗/少云",
            2: "薄雾/多云",
            3: "小雪/小雨",
            4: "大雨/冰雹"
        }
        df['weather_name'] = df['weathersit'].map(weather_map)

        weekday_map = {0: "周日", 1: "周一", 2: "周二", 3: "周三",
                       4: "周四", 5: "周五", 6: "周六"}
        df['weekday_name'] = df['weekday'].map(weekday_map)

        df['temp_celsius'] = df['temp'] * 41
        df['atemp_celsius'] = df['atemp'] * 50
        df['humidity_pct'] = df['hum'] * 100
        df['windspeed_norm'] = df['windspeed'] * 67

        return df

    @staticmethod
    def split_time_series(df: pd.DataFrame, train_ratio: float = 0.8,
                          validation_ratio: float = 0.1) -> tuple:
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * validation_ratio)

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        return train_df, val_df, test_df
```

### 类与方法清单

| 名称 | 静态/实例 | 输入 | 输出 | 关键说明 |
|:-----|:---------|:-----|:-----|:---------|
| `__init__` | 实例 | `dataset_path` 可选 | — | 路径推断、解析、存在性校验 |
| `load_hour_data` | 实例 | — | `DataFrame (17379×17)` | 解析 `dteday` 为 datetime |
| `load_day_data` | 实例 | — | `DataFrame (731×16)` | 同上 |
| `load_all` | 实例 | — | `(hour_df, day_df)` | 一次性加载两份数据 |
| `decode_features` | 静态 | `df` | 新增 8 列的 df | 数值编码→中文标签 + 归一化值还原 |
| `split_time_series` | 静态 | `df, 比例参数` | `(train, val, test)` | **禁止**随机划分 |

### 解码映射表

| 原始列 | 新列 | 映射 / 公式 |
|:-------|:-----|:-----------|
| `season` | `season_name` | 1→春季, 2→夏季, 3→秋季, 4→冬季 |
| `yr` | `year` | 0→2011, 1→2012 |
| `weathersit` | `weather_name` | 1→晴朗/少云, 2→薄雾/多云, 3→小雪/小雨, 4→大雨/冰雹 |
| `weekday` | `weekday_name` | 0→周日 … 6→周六 |
| `temp` | `temp_celsius` | temp × 41 |
| `atemp` | `atemp_celsius` | atemp × 50 |
| `hum` | `humidity_pct` | hum × 100 |
| `windspeed` | `windspeed_norm` | windspeed × 67 |

### 调用示例

```python
from src.data_loader import BikeShareDataLoader

loader = BikeShareDataLoader()
hour_df, day_df = loader.load_all()

decoded = BikeShareDataLoader.decode_features(hour_df)
train, val, test = BikeShareDataLoader.split_time_series(hour_df, 0.8, 0.1)
```

### 注意事项

- **路径推断**：从 `src/data_loader.py` 向上找两级到项目根，再拼 `dataset/`，所以无论从哪调用都能正确寻路
- **不要用** `train_test_split` 随机划分，会导致时间序列数据泄露
- `decode_features` 不修改原 df，先 `copy()` 一次

---

## src/data_cleaner.py

### 设计目的

对原始数据集进行五重质量检查：缺失值、重复值、值域、一致性、异常值。虽 UCI 数据本身已干净，但作为完整数据项目的标准流程，仍具备质检能力。

### 完整代码

```python
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict


class BikeShareDataCleaner:

    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.report = {}

    def run_all_checks(self, df: pd.DataFrame,
                       df_name: str = "dataset") -> Dict:
        self.report[df_name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "missing": self.check_missing(df),
            "duplicates": self.check_duplicates(df),
            "value_range": self.check_value_range(df),
            "consistency": self.check_consistency(df),
            "outliers": self.check_outliers(df),
        }
        return self.report[df_name]

    @staticmethod
    def check_missing(df: pd.DataFrame) -> dict:
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        return {"count": int(missing.sum()), "details": missing.to_dict()}

    @staticmethod
    def check_duplicates(df: pd.DataFrame) -> dict:
        n_dup = int(df.duplicated().sum())
        return {"duplicate_rows": n_dup}

    @staticmethod
    def check_value_range(df: pd.DataFrame) -> dict:
        ranges = {
            'season': (1, 4), 'yr': (0, 1), 'mnth': (1, 12),
            'holiday': (0, 1), 'weekday': (0, 6), 'workingday': (0, 1),
            'weathersit': (1, 4),
            'temp': (0.0, 1.0), 'atemp': (0.0, 1.0),
            'hum': (0.0, 1.0), 'windspeed': (0.0, 1.0),
            'casual': (0, None), 'registered': (0, None), 'cnt': (0, None),
        }
        if 'hr' in df.columns:
            ranges['hr'] = (0, 23)
        results = {}
        for col, (lo, hi) in ranges.items():
            if col not in df.columns:
                continue
            col_min, col_max = float(df[col].min()), float(df[col].max())
            issues = []
            if lo is not None and col_min < lo:
                below = int((df[col] < lo).sum())
                issues.append(f"{below} below {lo}")
            if hi is not None and col_max > hi:
                above = int((df[col] > hi).sum())
                issues.append(f"{above} above {hi}")
            results[col] = {
                "expected": [lo, hi],
                "actual": [col_min, col_max],
                "valid": len(issues) == 0,
                "issues": issues
            }
        return results

    @staticmethod
    def check_consistency(df: pd.DataFrame) -> dict:
        cnt_diff = (df['casual'] + df['registered'] - df['cnt']).abs()
        cnt_ok = int((cnt_diff > 0.01).sum()) == 0
        holiday_work = df[(df['holiday'] == 1) &
                          (df['workingday'] == 1)]
        hw_ok = len(holiday_work) == 0
        date_sorted = df['dteday'].is_monotonic_increasing
        return {
            "cnt_equals_casual_plus_registered": cnt_ok,
            "holiday_not_workingday": hw_ok,
            "date_sorted": bool(date_sorted),
        }

    @staticmethod
    def check_outliers(df: pd.DataFrame) -> dict:
        numeric_cols = ['temp', 'atemp', 'hum', 'windspeed',
                        'casual', 'registered', 'cnt']
        results = {}
        for col in numeric_cols:
            if col not in df.columns:
                continue
            q1 = float(df[col].quantile(0.25))
            q3 = float(df[col].quantile(0.75))
            iqr = q3 - q1
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            iqr_count = int(((df[col] < lo) | (df[col] > hi)).sum())
            z = np.abs((df[col] - df[col].mean()) / df[col].std())
            z_count = int((z > 3).sum())
            results[col] = {
                "IQR_range": [round(lo, 4), round(hi, 4)],
                "IQR_outliers": iqr_count,
                "Z_outliers": z_count,
            }
        return results

    @staticmethod
    def clean(df: pd.DataFrame) -> pd.DataFrame:
        return (df
                .drop_duplicates()
                .dropna()
                .copy())

    def save_cleaned(self, hour_df: pd.DataFrame,
                     day_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        cleaned_dir = self.dataset_path / "cleaned"
        cleaned_dir.mkdir(exist_ok=True)
        hour_clean = self.clean(hour_df)
        day_clean = self.clean(day_df)
        hour_clean.to_csv(cleaned_dir / "hour_cleaned.csv", index=False)
        day_clean.to_csv(cleaned_dir / "day_cleaned.csv", index=False)
        return hour_clean, day_clean

    def print_report(self):
        for df_name, result in self.report.items():
            print(f"\n{'=' * 50}")
            print(f"  Report: {df_name} ({result['rows']} rows)")
            print(f"{'=' * 50}")
            m = result['missing']
            print(f"\n[Missing] count={m['count']}"
                  f" {'OK' if m['count'] == 0 else m['details']}")
            d = result['duplicates']
            print(f"[Duplicates] {d['duplicate_rows']}"
                  f" {'OK' if d['duplicate_rows'] == 0 else ''}")
            print(f"\n[Value Range]")
            for col, v in result['value_range'].items():
                status = "OK" if v['valid'] else f"ISSUES: {v['issues']}"
                print(f"  {col:12s} {v['actual']}  {status}")
            print(f"\n[Consistency]")
            for k, v in result['consistency'].items():
                print(f"  {k}: {'OK' if v else 'FAIL'}")
            print(f"\n[Outliers]")
            for col, v in result['outliers'].items():
                print(f"  {col:12s} IQR_out={v['IQR_outliers']},"
                      f" Z_out={v['Z_outliers']}")
```

### 类与方法清单

| 名称 | 静态/实例 | 作用 | 关键点 |
|:-----|:---------|:-----|:-------|
| `__init__` | 实例 | 记录路径，初始化 `self.report = {}` | — |
| `run_all_checks` | 实例 | 一次跑完 5 类检查 | 返回嵌套字典报告 |
| `check_missing` | 静态 | 统计每列缺失值 | `isnull().sum()` |
| `check_duplicates` | 静态 | 统计完全重复行 | `duplicated().sum()` |
| `check_value_range` | 静态 | 检查每列值域 | 自动适配有无 `hr` 列 |
| `check_consistency` | 静态 | 三项业务一致性 | cnt=casual+reg、holiday≠workingday、时间单调 |
| `check_outliers` | 静态 | IQR + Z-score 两种离群点 | 租赁量高点是业务峰值非异常 |
| `clean` | 静态 | 最小清洗：去重 + 去空 | 不主动改值 |
| `save_cleaned` | 实例 | 存到 `dataset/cleaned/` | 写两份 csv |
| `print_report` | 实例 | 终端格式化输出 | notebook 中直观查看 |

### 调用示例

```python
from src.data_cleaner import BikeShareDataCleaner

cleaner = BikeShareDataCleaner('dataset')
cleaner.run_all_checks(hour_df, 'hour.csv')
cleaner.print_report()
```

### 注意事项

- **不要主动改值**：`clean()` 只做最安全操作；具体业务修正需人工
- **租赁量 IQR 离群点是业务高峰**（如下班高峰），不是数据错误
- 五类检查全部通过 = 数据可直接进入建模

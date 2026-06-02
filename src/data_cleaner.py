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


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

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
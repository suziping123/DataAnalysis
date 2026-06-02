import sys, os, warnings
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
warnings.filterwarnings('ignore')

_script_dir = Path(__file__).resolve().parent


def _setup_font():
    for fp in ['/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
               'C:/Windows/Fonts/simhei.ttf',
               'C:/Windows/Fonts/msyh.ttc',
               '/System/Library/Fonts/PingFang.ttc']:
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
            break
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'SimHei',
                                        'Microsoft YaHei', 'PingFang SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.family'] = 'sans-serif'


_setup_font()
sns.set_style("whitegrid")


class BikeShareDataLoader:
    def __init__(self, dataset_path=None):
        if dataset_path is None:
            for cand in [_script_dir / 'dataset', _script_dir.parent / 'dataset',
                         Path.cwd() / 'dataset']:
                if cand.exists():
                    self.dataset_path = cand.resolve()
                    break
            else:
                raise FileNotFoundError('dataset/ not found')
        else:
            self.dataset_path = Path(dataset_path).resolve()
        if not self.dataset_path.exists():
            raise FileNotFoundError(f'Cannot find dataset folder: {self.dataset_path}')
        self.hour_df = None
        self.day_df = None

    def load_hour_data(self):
        fp = self.dataset_path / 'hour.csv'
        if not fp.exists():
            raise FileNotFoundError(f'Cannot find file: {fp}')
        self.hour_df = pd.read_csv(fp)
        self.hour_df['dteday'] = pd.to_datetime(self.hour_df['dteday'])
        return self.hour_df

    def load_day_data(self):
        fp = self.dataset_path / 'day.csv'
        if not fp.exists():
            raise FileNotFoundError(f'Cannot find file: {fp}')
        self.day_df = pd.read_csv(fp)
        self.day_df['dteday'] = pd.to_datetime(self.day_df['dteday'])
        return self.day_df

    def load_all(self):
        self.load_hour_data()
        self.load_day_data()
        return self.hour_df, self.day_df

    @staticmethod
    def decode_features(df):
        df = df.copy()
        df['season_name'] = df['season'].map({1: '春季', 2: '夏季', 3: '秋季', 4: '冬季'})
        df['year'] = df['yr'].map({0: 2011, 1: 2012})
        df['weather_name'] = df['weathersit'].map({1: '晴朗/少云', 2: '薄雾/多云', 3: '小雪/小雨', 4: '大雨/冰雹'})
        df['weekday_name'] = df['weekday'].map(dict(zip(range(7), ['周日', '周一', '周二', '周三', '周四', '周五', '周六'])))
        df['temp_celsius'] = df['temp'] * 41
        df['atemp_celsius'] = df['atemp'] * 50
        df['humidity_pct'] = df['hum'] * 100
        df['windspeed_norm'] = df['windspeed'] * 67
        return df

    @staticmethod
    def split_time_series(df, train_ratio=0.8, validation_ratio=0.1):
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * validation_ratio)
        return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


class BikeShareDataCleaner:
    def __init__(self, dataset_path=''):
        self.dataset_path = Path(dataset_path) if dataset_path else _script_dir / 'dataset'
        self.report = {}

    def run_all_checks(self, df, df_name='dataset'):
        self.report[df_name] = {
            'rows': len(df), 'columns': len(df.columns),
            'missing': self.check_missing(df),
            'duplicates': self.check_duplicates(df),
            'value_range': self.check_value_range(df),
            'consistency': self.check_consistency(df),
            'outliers': self.check_outliers(df),
        }
        return self.report[df_name]

    @staticmethod
    def check_missing(df):
        m = df.isnull().sum()
        m = m[m > 0]
        return {'count': int(m.sum()), 'details': m.to_dict()}

    @staticmethod
    def check_duplicates(df):
        return {'duplicate_rows': int(df.duplicated().sum())}

    @staticmethod
    def check_value_range(df):
        ranges = {'season': (1, 4), 'yr': (0, 1), 'mnth': (1, 12), 'holiday': (0, 1),
                  'weekday': (0, 6), 'workingday': (0, 1), 'weathersit': (1, 4),
                  'temp': (0.0, 1.0), 'atemp': (0.0, 1.0), 'hum': (0.0, 1.0),
                  'windspeed': (0.0, 1.0), 'casual': (0, None), 'registered': (0, None), 'cnt': (0, None)}
        if 'hr' in df.columns:
            ranges['hr'] = (0, 23)
        results = {}
        for col, (lo, hi) in ranges.items():
            if col not in df.columns:
                continue
            cmin, cmax = float(df[col].min()), float(df[col].max())
            issues = []
            if lo is not None and cmin < lo:
                issues.append(f'{int((df[col] < lo).sum())} below {lo}')
            if hi is not None and cmax > hi:
                issues.append(f'{int((df[col] > hi).sum())} above {hi}')
            results[col] = {'expected': [lo, hi], 'actual': [cmin, cmax],
                            'valid': len(issues) == 0, 'issues': issues}
        return results

    @staticmethod
    def check_consistency(df):
        cnt_ok = int(((df['casual'] + df['registered'] - df['cnt']).abs() > 0.01).sum()) == 0
        hw_ok = len(df[(df['holiday'] == 1) & (df['workingday'] == 1)]) == 0
        return {'cnt_equals_casual_plus_registered': cnt_ok,
                'holiday_not_workingday': hw_ok,
                'date_sorted': bool(df['dteday'].is_monotonic_increasing)}

    @staticmethod
    def check_outliers(df):
        results = {}
        for col in ['temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']:
            if col not in df.columns:
                continue
            q1, q3 = float(df[col].quantile(0.25)), float(df[col].quantile(0.75))
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            iqr_cnt = int(((df[col] < lo) | (df[col] > hi)).sum())
            z_cnt = int((np.abs((df[col] - df[col].mean()) / df[col].std()) > 3).sum())
            results[col] = {'IQR_range': [round(lo, 4), round(hi, 4)],
                            'IQR_outliers': iqr_cnt, 'Z_outliers': z_cnt}
        return results

    def print_report(self):
        for name, r in self.report.items():
            print("\n" + "=" * 50)
            print(f"  Report: {name} ({r['rows']} rows)")
            print("=" * 50)
            m = r['missing']
            print(f"\n[Missing] count={m['count']}", end='')
            print(' OK' if m['count'] == 0 else f' {m["details"]}')
            dup = r['duplicates']['duplicate_rows']
            print(f'[Duplicates] {dup}', end='')
            print(' OK' if dup == 0 else '')
            print('\n[Value Range]')
            for col, v in r['value_range'].items():
                status = 'OK' if v['valid'] else f"ISSUES: {v['issues']}"
                print(f'  {col:12s} {v["actual"]}  {status}')
            print('\n[Consistency]')
            for k, v in r['consistency'].items():
                print(f'  {k}: {"OK" if v else "FAIL"}')
            print('\n[Outliers]')
            for col, v in r['outliers'].items():
                print(f'  {col:12s} IQR_out={v["IQR_outliers"]}, Z_out={v["Z_outliers"]}')


class BikeShareAnalyzer:
    @staticmethod
    def time_pattern_analysis(df, time_col='hr'):
        agg = df.groupby(time_col).agg({'cnt': ['mean', 'median', 'std', 'min', 'max'],
                                         'casual': 'mean', 'registered': 'mean'}).round(2)
        agg.columns = ['total_mean', 'total_median', 'total_std', 'total_min', 'total_max',
                       'casual_mean', 'registered_mean']
        return agg

    @staticmethod
    def weather_impact_analysis(df):
        ws = df.groupby('weathersit').agg({'cnt': ['mean', 'std']})
        corr = df[['temp', 'atemp', 'hum', 'windspeed', 'cnt', 'casual', 'registered']].corr()
        return {'weather_stats': ws, 'correlations': corr}

    @staticmethod
    def user_type_analysis(df):
        total = df['cnt'].sum()
        return {'total_stats': {'casual_total': df['casual'].sum(), 'registered_total': df['registered'].sum(),
                                'casual_ratio': df['casual'].sum() / total if total else 0,
                                'registered_ratio': df['registered'].sum() / total if total else 0},
                'by_workingday': df.groupby('workingday').agg({'casual': 'mean', 'registered': 'mean'}),
                'by_season': df.groupby('season').agg({'casual': 'mean', 'registered': 'mean'}) if 'season' in df.columns else None}

    @staticmethod
    def trend_analysis(df, date_col='dteday'):
        d = df.sort_values(date_col).copy()
        d['cnt_7d_ma'] = d['cnt'].rolling(window=7).mean()
        d['cnt_pct_change'] = d['cnt'].pct_change()
        return d

    @staticmethod
    def detect_anomalies(df, threshold=3.0):
        d = df.copy()
        s = d['cnt'].std()
        if s == 0:
            d['is_anomaly'] = False
        else:
            d['is_anomaly'] = np.abs((d['cnt'] - d['cnt'].mean()) / s) > threshold
        return d

    @staticmethod
    def feature_combination_comparison(df, train_ratio=0.8, validation_ratio=0.1):
        train_df, val_df, test_df = BikeShareDataLoader.split_time_series(df, train_ratio, validation_ratio)
        all_f = ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday', 'weathersit',
                 'temp', 'atemp', 'hum', 'windspeed']
        if 'hr' in df.columns:
            all_f.append('hr')
        combos = {'全部特征(12个)': None, '仅时间特征(7个)': ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday'] + (['hr'] if 'hr' in df.columns else []),
                  '仅天气特征(5个)': ['temp', 'atemp', 'hum', 'windspeed', 'weathersit'],
                  'Top5重要性(5个)': ['hr', 'atemp', 'temp', 'yr', 'workingday']}
        results = []
        for name, feats in combos.items():
            sel = feats if feats is not None else all_f
            avail = [f for f in sel if f in df.columns]
            Xtr, ytr = train_df[avail].values, train_df['cnt'].values
            Xte, yte = test_df[avail].values, test_df['cnt'].values
            scaler = StandardScaler()
            Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
            m = RandomForestRegressor(n_estimators=100, random_state=42)
            m.fit(Xtr_s, ytr)
            yp = m.predict(Xte_s)
            results.append({'特征组合': name, 'RMSE': round(float(np.sqrt(mean_squared_error(yte, yp))), 2),
                            'MAE': round(float(mean_absolute_error(yte, yp)), 2),
                            'R²': round(float(r2_score(yte, yp)), 4), '特征数': len(avail)})
        return pd.DataFrame(results)


class BikeSharePredictor:
    def __init__(self, model_type='random_forest'):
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
        raise ValueError(f'Unknown model type: {self.model_type}')

    def prepare_features(self, df):
        base = ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday',
                'weathersit', 'temp', 'atemp', 'hum', 'windspeed']
        if 'hr' in df.columns:
            base.append('hr')
        avail = [f for f in base if f in df.columns]
        return df[avail].copy(), avail

    def train(self, X_train, y_train):
        self.model = self._get_model()
        self.feature_names = X_train.columns.tolist()
        self.model.fit(self.scaler.fit_transform(X_train), y_train)

    def predict(self, X):
        if self.model is None:
            raise ValueError('Model not trained yet!')
        return self.model.predict(self.scaler.transform(X))

    def evaluate(self, X_test, y_test):
        yp = self.predict(X_test)
        return {'rmse': np.sqrt(mean_squared_error(y_test, yp)),
                'mae': mean_absolute_error(y_test, yp),
                'r2': r2_score(y_test, yp)}

    def get_feature_importance(self):
        if self.model is None:
            raise ValueError('Model not trained yet!')
        if hasattr(self.model, 'feature_importances_'):
            imp = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            imp = np.abs(self.model.coef_)
        else:
            raise ValueError('This model does not support feature importance')
        return pd.DataFrame({'feature': self.feature_names, 'importance': imp}).sort_values('importance', ascending=False)


class KalmanFilter1D:
    def __init__(self, process_variance=1e-5, measurement_variance=0.1 ** 2):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.posterior_estimate = 0.0
        self.posterior_error_estimate = 1.0
        self.initialized = False

    def filter(self, measurement):
        if not self.initialized:
            self.posterior_estimate = measurement
            self.posterior_error_estimate = self.measurement_variance
            self.initialized = True
            return self.posterior_estimate
        prior_e = self.posterior_estimate
        prior_pe = self.posterior_error_estimate + self.process_variance
        kg = prior_pe / (prior_pe + self.measurement_variance)
        self.posterior_estimate = prior_e + kg * (measurement - prior_e)
        self.posterior_error_estimate = (1 - kg) * prior_pe
        return self.posterior_estimate

    def filter_batch(self, measurements):
        est = np.zeros_like(measurements)
        for i, z in enumerate(measurements):
            est[i] = self.filter(z)
        return est

    @staticmethod
    def add_kalman_feature(df, column='cnt', process_variance=1e-5, measurement_variance=0.5 ** 2):
        d = df.copy()
        if column not in d.columns:
            raise ValueError(f"Column '{column}' not found")
        if 'dteday' in d.columns and 'hr' in d.columns:
            d = d.sort_values(['dteday', 'hr']).reset_index(drop=True)
        elif 'dteday' in d.columns:
            d = d.sort_values('dteday').reset_index(drop=True)
        kf = KalmanFilter1D(process_variance, measurement_variance)
        d[f'{column}_kalman_trend'] = kf.filter_batch(d[column].values.astype(float))
        return d


class BikeShareVisualizer:
    def __init__(self, save_dir='reports'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)

    def save_figure(self, fig, filename, dpi=300, tight_layout=True):
        if tight_layout:
            fig.tight_layout()
        fig.savefig(self.save_dir / filename, dpi=dpi, bbox_inches='tight')

    def plot_hourly_pattern(self, df, save=True):
        _setup_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        hs = df.groupby('hr')['cnt'].agg(['mean', 'std']).reset_index()
        ax.plot(hs['hr'], hs['mean'], marker='o', linewidth=2, label='平均租赁量')
        ax.fill_between(hs['hr'], hs['mean'] - hs['std'], hs['mean'] + hs['std'], alpha=0.3)
        ax.set_xlabel('小时', fontsize=12)
        ax.set_ylabel('平均租赁量', fontsize=12)
        ax.set_title('按小时的租赁模式', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        if save:
            self.save_figure(fig, 'hourly_pattern.png')
        return fig

    def plot_daily_pattern(self, df, save=True):
        _setup_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        ds = df.groupby('weekday')['cnt'].agg(['mean', 'std']).reset_index()
        ds['weekday_name'] = ds['weekday'].map(dict(zip(range(7), ['周日', '周一', '周二', '周三', '周四', '周五', '周六'])))
        ax.bar(ds['weekday_name'], ds['mean'], yerr=ds['std'], capsize=5, alpha=0.7)
        ax.set_xlabel('星期', fontsize=12)
        ax.set_ylabel('平均租赁量', fontsize=12)
        ax.set_title('按星期的租赁模式', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        if save:
            self.save_figure(fig, 'daily_pattern.png')
        return fig

    def plot_seasonal_pattern(self, df, save=True):
        _setup_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        ss = df.groupby('season')['cnt'].agg(['mean', 'std']).reset_index()
        ss['season_name'] = ss['season'].map(dict(zip(range(1, 5), ['春季', '夏季', '秋季', '冬季'])))
        ax.bar(ss['season_name'], ss['mean'], yerr=ss['std'], capsize=5, alpha=0.7,
               color=['#A7F3D0', '#FDE68A', '#FCA5A5', '#93C5FD'])
        ax.set_xlabel('季节', fontsize=12)
        ax.set_ylabel('平均租赁量', fontsize=12)
        ax.set_title('按季节的租赁模式', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        if save:
            self.save_figure(fig, 'seasonal_pattern.png')
        return fig

    def plot_weather_impact(self, df, save=True):
        _setup_font()
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('天气因素对租赁量的影响', fontsize=16, fontweight='bold')
        sample = df.sample(n=min(800, len(df)), random_state=42)
        axes[0, 0].scatter(sample['temp'] * 41, sample['cnt'], alpha=0.4, s=8)
        axes[0, 0].set_xlabel('温度 (℃)')
        axes[0, 0].set_ylabel('租赁量')
        axes[0, 0].set_title('温度 vs 租赁量')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].scatter(sample['hum'] * 100, sample['cnt'], alpha=0.4, s=8, c='orange')
        axes[0, 1].set_xlabel('湿度 (%)')
        axes[0, 1].set_ylabel('租赁量')
        axes[0, 1].set_title('湿度 vs 租赁量')
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].scatter(sample['windspeed'] * 67, sample['cnt'], alpha=0.4, s=8, c='green')
        axes[1, 0].set_xlabel('风速')
        axes[1, 0].set_ylabel('租赁量')
        axes[1, 0].set_title('风速 vs 租赁量')
        axes[1, 0].grid(True, alpha=0.3)
        ws = df.groupby('weathersit')['cnt'].mean().reset_index()
        ws['weather_name'] = ws['weathersit'].map(dict(zip(range(1, 5), ['晴朗/少云', '薄雾/多云', '小雪/小雨', '大雨/冰雹'])))
        axes[1, 1].bar(ws['weather_name'], ws['cnt'], alpha=0.7, color=['#5E6AD2', '#6366F1', '#8B5CF6', '#A78BFA'])
        axes[1, 1].set_xlabel('天气状况')
        axes[1, 1].set_ylabel('平均租赁量')
        axes[1, 1].set_title('天气状况 vs 平均租赁量')
        axes[1, 1].tick_params(axis='x', rotation=15)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        if save:
            self.save_figure(fig, 'weather_impact.png')
        return fig

    def plot_user_type_comparison(self, df, save=True):
        _setup_font()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].pie([df['casual'].sum(), df['registered'].sum()], labels=['临时用户', '注册用户'],
                    colors=['#5E6AD2', '#0EA95B'], autopct='%1.1f%%', startangle=90, shadow=True)
        axes[0].set_title('临时用户 vs 注册用户占比', fontsize=12, fontweight='bold')
        if 'hr' in df.columns:
            h = df.groupby('hr')[['casual', 'registered']].mean().reset_index()
            axes[1].plot(h['hr'], h['casual'], marker='o', label='临时用户', color='#5E6AD2')
            axes[1].plot(h['hr'], h['registered'], marker='s', label='注册用户', color='#0EA95B')
            axes[1].set_xlabel('小时')
            axes[1].set_ylabel('平均租赁量')
            axes[1].set_title('按小时的用户类型对比', fontsize=12, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        if save:
            self.save_figure(fig, 'user_type_comparison.png')
        return fig

    def plot_trend(self, df, date_col='dteday', save=True):
        _setup_font()
        fig, ax = plt.subplots(figsize=(14, 6))
        d = df.sort_values(date_col).copy()
        ax.plot(d[date_col], d['cnt'], alpha=0.5, label='每日租赁量', linewidth=0.5)
        if len(d) >= 7:
            d['cnt_7d_ma'] = d['cnt'].rolling(window=7).mean()
            ax.plot(d[date_col], d['cnt_7d_ma'], label='7天移动平均', linewidth=2, color='red')
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('租赁量', fontsize=12)
        ax.set_title('租赁量时间趋势', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        if save:
            self.save_figure(fig, 'time_trend.png')
        return fig

    def plot_hour_weekday_heatmap(self, df, save=True):
        _setup_font()
        pivot = df.pivot_table(values='cnt', index='weekday', columns='hr', aggfunc='mean')
        pivot.index = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']
        fig, ax = plt.subplots(figsize=(18, 7))
        sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd', linewidths=0.5, linecolor='white',
                    cbar_kws={'label': '平均租赁量', 'shrink': 0.92}, ax=ax, vmin=0)
        ax.set_xlabel('小时', fontsize=12)
        ax.set_ylabel('星期', fontsize=12)
        ax.set_title('小时-星期租赁量热力图', fontsize=14, fontweight='bold')
        if save:
            self.save_figure(fig, 'hour_weekday_heatmap.png')
        return fig

    def plot_correlation_heatmap(self, df, save=True):
        _setup_font()
        cols = [c for c in ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday',
                             'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']
                if c in df.columns]
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm', center=0, square=True,
                    linewidths=1, cbar_kws={'shrink': 0.8}, ax=ax)
        ax.set_title('特征相关性热力图', fontsize=14, fontweight='bold')
        if save:
            self.save_figure(fig, 'correlation_heatmap.png')
        return fig

    def plot_feature_importance(self, importance_df, save=True):
        _setup_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
        ax.barh(importance_df['feature'], importance_df['importance'], color=colors, alpha=0.8)
        ax.set_xlabel('重要性', fontsize=12)
        ax.set_ylabel('特征', fontsize=12)
        ax.set_title('特征重要性排序', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        if save:
            self.save_figure(fig, 'feature_importance.png')
        return fig

    def plot_model_performance(self, y_true, y_pred, save=True):
        _setup_font()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        axes[0].plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='完美预测')
        axes[0].set_xlabel('真实值', fontsize=12)
        axes[0].set_ylabel('预测值', fontsize=12)
        axes[0].set_title('预测值 vs 真实值', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        residuals = y_true - y_pred
        axes[1].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('残差 (真实值 - 预测值)', fontsize=12)
        axes[1].set_ylabel('频数', fontsize=12)
        axes[1].set_title('残差分布', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
        if save:
            self.save_figure(fig, 'model_performance.png')
        return fig


if __name__ == '__main__':
    print('=== 共享单车数据分析 Pipeline ===')
    print(f'脚本目录: {_script_dir}')

    loader = BikeShareDataLoader()
    hour_df, day_df = loader.load_all()
    print(f'\n数据加载成功!')
    print(f'小时数据: {hour_df.shape}, 日数据: {day_df.shape}')

    cleaner = BikeShareDataCleaner()
    cleaner.run_all_checks(hour_df, 'hour.csv')
    cleaner.print_report()

    analyzer = BikeShareAnalyzer()
    visualizer = BikeShareVisualizer()

    print('\n--- 生成可视化图表 ---')
    visualizer.plot_hourly_pattern(hour_df)
    print('  hourly_pattern.png ✓')
    visualizer.plot_daily_pattern(hour_df)
    print('  daily_pattern.png ✓')
    visualizer.plot_seasonal_pattern(day_df)
    print('  seasonal_pattern.png ✓')
    visualizer.plot_trend(day_df)
    print('  time_trend.png ✓')
    visualizer.plot_hour_weekday_heatmap(hour_df)
    print('  hour_weekday_heatmap.png ✓')
    visualizer.plot_weather_impact(hour_df)
    print('  weather_impact.png ✓')
    visualizer.plot_correlation_heatmap(hour_df)
    print('  correlation_heatmap.png ✓')
    visualizer.plot_user_type_comparison(hour_df)
    print('  user_type_comparison.png ✓')

    ua = analyzer.user_type_analysis(hour_df)
    print('\n--- 用户类型分析 ---')
    print(f'注册用户占比: {ua["total_stats"]["registered_ratio"] * 100:.1f}%')
    print(f'临时用户占比: {ua["total_stats"]["casual_ratio"] * 100:.1f}%')

    print('\n--- 机器学习预测 ---')
    train_df, val_df, test_df = BikeShareDataLoader.split_time_series(hour_df, 0.8, 0.1)
    predictor = BikeSharePredictor(model_type='random_forest')
    X_train, fnames = predictor.prepare_features(train_df)
    y_train = train_df['cnt']
    X_test, _ = predictor.prepare_features(test_df)
    y_test = test_df['cnt']
    predictor.train(X_train, y_train)
    metrics = predictor.evaluate(X_test, y_test)
    print(f'RMSE: {metrics["rmse"]:.2f}, MAE: {metrics["mae"]:.2f}, R²: {metrics["r2"]:.4f}')

    imp = predictor.get_feature_importance()
    print('\n特征重要性排序:')
    print(imp)
    visualizer.plot_feature_importance(imp)
    print('  feature_importance.png ✓')

    y_pred = predictor.predict(X_test)
    visualizer.plot_model_performance(y_test.values, y_pred)
    print('  model_performance.png ✓')

    print('\n--- 特征组合消融实验 ---')
    compare_df = analyzer.feature_combination_comparison(hour_df)
    print(compare_df.to_string(index=False))

    print('\n--- 卡尔曼滤波特征增强对比 ---')
    sorted_hour = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)
    tr, va, te = BikeShareDataLoader.split_time_series(sorted_hour, 0.8, 0.1)
    ytr, yte = tr['cnt'], te['cnt']

    base = BikeSharePredictor(model_type='random_forest')
    Xtr_b, bf = base.prepare_features(tr)
    Xte_b, _ = base.prepare_features(te)
    base.train(Xtr_b, ytr)
    bm = base.evaluate(Xte_b, yte)

    tr_enh = KalmanFilter1D.add_kalman_feature(tr, 'cnt', 10.0, 50.0 ** 2)
    te_enh = KalmanFilter1D.add_kalman_feature(te, 'cnt', 10.0, 50.0 ** 2)
    ef = bf + ['cnt_kalman_trend']
    enh = BikeSharePredictor(model_type='random_forest')
    enh.train(tr_enh[ef], ytr)
    em = enh.evaluate(te_enh[ef], yte)

    rmse_imp = (bm['rmse'] - em['rmse']) / bm['rmse'] * 100
    mae_imp = (bm['mae'] - em['mae']) / bm['mae'] * 100
    r2_imp = (em['r2'] - bm['r2']) / (1 - bm['r2']) * 100 if bm['r2'] < 1 else 0
    print(pd.DataFrame([
        {'模型': '基础模型', 'RMSE': round(bm['rmse'], 2), 'MAE': round(bm['mae'], 2), 'R²': round(bm['r2'], 4)},
        {'模型': 'Kalman增强', 'RMSE': round(em['rmse'], 2), 'MAE': round(em['mae'], 2), 'R²': round(em['r2'], 4)},
    ]).to_string(index=False))
    print(f'\n改进: RMSE {rmse_imp:+.2f}%, MAE {mae_imp:+.2f}%, R² {r2_imp:+.2f}%')

    base_imp = base.get_feature_importance()
    enh_imp = enh.get_feature_importance()
    _setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].barh(base_imp['feature'], base_imp['importance'], color=plt.cm.Blues(np.linspace(0.4, 0.9, len(base_imp))))
    axes[0].set_xlabel('重要性'); axes[0].set_title('基础模型特征重要性', fontsize=13, fontweight='bold')
    axes[0].invert_yaxis(); axes[0].grid(True, alpha=0.3, axis='x')
    axes[1].barh(enh_imp['feature'], enh_imp['importance'], color=plt.cm.Greens(np.linspace(0.4, 0.9, len(enh_imp))))
    axes[1].set_xlabel('重要性'); axes[1].set_title('Kalman增强模型特征重要性', fontsize=13, fontweight='bold')
    axes[1].invert_yaxis(); axes[1].grid(True, alpha=0.3, axis='x')
    fig.suptitle('基础 vs Kalman增强 特征重要性对比', fontsize=15, fontweight='bold')
    fig.tight_layout()
    fig.savefig(_script_dir / 'notebooks/reports/feature_importance_compare.png', dpi=150, bbox_inches='tight')
    print('  feature_importance_compare.png ✓')

    ypb = base.predict(Xte_b)
    ype = enh.predict(te_enh[ef])
    _setup_font()
    sn = min(300, len(yte))
    idx = np.random.RandomState(42).choice(len(yte), size=sn, replace=False)
    ya = yte.values
    mx, mn = max(ya.max(), ypb.max(), ype.max()), min(ya.min(), ypb.min(), ype.min())
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(ya[idx], ypb[idx], alpha=0.5, s=25, label='基础模型', color='#5E6AD2')
    ax.scatter(ya[idx], ype[idx], alpha=0.5, s=25, label='Kalman增强', color='#0EA95B')
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='完美预测')
    ax.set_xlabel('真实值', fontsize=12); ax.set_ylabel('预测值', fontsize=12)
    ax.set_title('基础 vs Kalman增强 预测值对比 (采样300点)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(_script_dir / 'notebooks/reports/prediction_scatter_compare.png', dpi=150, bbox_inches='tight')
    print('  prediction_scatter_compare.png ✓')

    print('\n=== 分析完成 ===')

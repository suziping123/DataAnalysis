import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Tuple
def setup_chinese_font():
    import os

    # ==================== Windows 版（已注释，备查） ====================
    # plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    # plt.rcParams['axes.unicode_minus'] = False
    # plt.rcParams['font.family'] = 'sans-serif'
    # ===================================================================

    # ==================== Arch Linux 版（当前生效） ====================
    font_path = '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc'
    if os.path.exists(font_path):
        from matplotlib import font_manager as fm
        fm.fontManager.addfont(font_path)
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.family'] = 'sans-serif'
    # ===================================================================
sns.set_style("whitegrid")
class BikeShareVisualizer:
    def __init__(self, save_dir: str = "reports"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
    def save_figure(self, fig: plt.Figure, filename: str,
                    dpi: int = 300, tight_layout: bool = True):
        if tight_layout:
            fig.tight_layout()
        save_path = self.save_dir / filename
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        return save_path
    def plot_hourly_pattern(self, df: pd.DataFrame,
                             save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        hourly_stats = df.groupby('hr')['cnt'].agg(['mean', 'std']).reset_index()
        ax.plot(hourly_stats['hr'], hourly_stats['mean'], marker='o',
                linewidth=2, label='平均租赁量')
        ax.fill_between(hourly_stats['hr'],
                       hourly_stats['mean'] - hourly_stats['std'],
                       hourly_stats['mean'] + hourly_stats['std'],
                       alpha=0.3)
        ax.set_xlabel('小时', fontsize=12)
        ax.set_ylabel('平均租赁量', fontsize=12)
        ax.set_title('按小时的租赁模式', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        if save:
            self.save_figure(fig, 'hourly_pattern.png')
        return fig
    def plot_daily_pattern(self, df: pd.DataFrame,
                            save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        daily_stats = df.groupby('weekday')['cnt'].agg(['mean', 'std']).reset_index()
        weekdays = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']
        daily_stats['weekday_name'] = daily_stats['weekday'].map(
            dict(zip(range(7), weekdays))
        )
        ax.bar(daily_stats['weekday_name'], daily_stats['mean'],
              yerr=daily_stats['std'], capsize=5, alpha=0.7)
        ax.set_xlabel('星期', fontsize=12)
        ax.set_ylabel('平均租赁量', fontsize=12)
        ax.set_title('按星期的租赁模式', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        if save:
            self.save_figure(fig, 'daily_pattern.png')
        return fig
    def plot_seasonal_pattern(self, df: pd.DataFrame,
                               save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        season_stats = df.groupby('season')['cnt'].agg(['mean', 'std']).reset_index()
        season_names = ['春季', '夏季', '秋季', '冬季']
        season_stats['season_name'] = season_stats['season'].map(
            dict(zip(range(1, 5), season_names))
        )
        colors = ['#A7F3D0', '#FDE68A', '#FCA5A5', '#93C5FD']
        ax.bar(season_stats['season_name'], season_stats['mean'],
              yerr=season_stats['std'], capsize=5, alpha=0.7,
              color=colors)
        ax.set_xlabel('季节', fontsize=12)
        ax.set_ylabel('平均租赁量', fontsize=12)
        ax.set_title('按季节的租赁模式', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        if save:
            self.save_figure(fig, 'seasonal_pattern.png')
        return fig
    def plot_weather_impact(self, df: pd.DataFrame,
                             save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('天气因素对租赁量的影响', fontsize=16, fontweight='bold')
        sample = df.sample(n=min(800, len(df)), random_state=42)
        axes[0, 0].scatter(sample['temp'] * 41, sample['cnt'], alpha=0.4, s=8)
        axes[0, 0].set_xlabel('温度 (℃)', fontsize=11)
        axes[0, 0].set_ylabel('租赁量', fontsize=11)
        axes[0, 0].set_title('温度 vs 租赁量', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].scatter(sample['hum'] * 100, sample['cnt'], alpha=0.4, s=8, c='orange')
        axes[0, 1].set_xlabel('湿度 (%)', fontsize=11)
        axes[0, 1].set_ylabel('租赁量', fontsize=11)
        axes[0, 1].set_title('湿度 vs 租赁量', fontsize=12)
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].scatter(sample['windspeed'] * 67, sample['cnt'], alpha=0.4, s=8, c='green')
        axes[1, 0].set_xlabel('风速', fontsize=11)
        axes[1, 0].set_ylabel('租赁量', fontsize=11)
        axes[1, 0].set_title('风速 vs 租赁量', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3)
        weather_stats = df.groupby('weathersit')['cnt'].mean().reset_index()
        weather_names = ['晴朗/少云', '薄雾/多云', '小雪/小雨', '大雨/冰雹']
        weather_stats['weather_name'] = weather_stats['weathersit'].map(
            dict(zip(range(1, 5), weather_names))
        )
        weather_colors = ['#5E6AD2', '#6366F1', '#8B5CF6', '#A78BFA']
        axes[1, 1].bar(weather_stats['weather_name'], weather_stats['cnt'],
                      alpha=0.7, color=weather_colors)
        axes[1, 1].set_xlabel('天气状况', fontsize=11)
        axes[1, 1].set_ylabel('平均租赁量', fontsize=11)
        axes[1, 1].set_title('天气状况 vs 平均租赁量', fontsize=12)
        axes[1, 1].tick_params(axis='x', rotation=15)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        if save:
            self.save_figure(fig, 'weather_impact.png')
        return fig
    def plot_user_type_comparison(self, df: pd.DataFrame,
                                   save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        total_casual = df['casual'].sum()
        total_registered = df['registered'].sum()
        labels = ['临时用户', '注册用户']
        sizes = [total_casual, total_registered]
        colors = ['#5E6AD2', '#0EA95B']
        axes[0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                   startangle=90, shadow=True)
        axes[0].set_title('临时用户 vs 注册用户占比', fontsize=12, fontweight='bold')
        if 'hr' in df.columns:
            hourly = df.groupby('hr')[['casual', 'registered']].mean().reset_index()
            axes[1].plot(hourly['hr'], hourly['casual'], marker='o',
                        label='临时用户', color='#5E6AD2')
            axes[1].plot(hourly['hr'], hourly['registered'], marker='s',
                        label='注册用户', color='#0EA95B')
            axes[1].set_xlabel('小时', fontsize=11)
            axes[1].set_ylabel('平均租赁量', fontsize=11)
            axes[1].set_title('按小时的用户类型对比', fontsize=12, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        if save:
            self.save_figure(fig, 'user_type_comparison.png')
        return fig
    def plot_trend(self, df: pd.DataFrame,
                    date_col: str = 'dteday',
                    save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, ax = plt.subplots(figsize=(14, 6))
        df_sorted = df.sort_values(date_col).copy()
        ax.plot(df_sorted[date_col], df_sorted['cnt'],
                alpha=0.5, label='每日租赁量', linewidth=0.5)
        if len(df_sorted) >= 7:
            df_sorted['cnt_7d_ma'] = df_sorted['cnt'].rolling(window=7).mean()
            ax.plot(df_sorted[date_col], df_sorted['cnt_7d_ma'],
                   label='7天移动平均', linewidth=2, color='red')
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('租赁量', fontsize=12)
        ax.set_title('租赁量时间趋势', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        if save:
            self.save_figure(fig, 'time_trend.png')
        return fig
    def plot_hour_weekday_heatmap(self, df: pd.DataFrame,
                                    save: bool = True) -> plt.Figure:
        setup_chinese_font()
        pivot = df.pivot_table(
            values='cnt', index='weekday', columns='hr', aggfunc='mean'
        )
        weekdays = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']
        pivot.index = weekdays
        fig, ax = plt.subplots(figsize=(18, 7))
        sns.heatmap(
            pivot, annot=True, fmt='.0f', cmap='YlOrRd',
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': '平均租赁量', 'shrink': 0.92},
            ax=ax, vmin=0
        )
        ax.set_xlabel('小时', fontsize=12)
        ax.set_ylabel('星期', fontsize=12)
        ax.set_title('小时-星期租赁量热力图', fontsize=14, fontweight='bold')
        if save:
            self.save_figure(fig, 'hour_weekday_heatmap.png')
        return fig
    def plot_correlation_heatmap(self, df: pd.DataFrame,
                                  save: bool = True) -> plt.Figure:
        setup_chinese_font()
        numeric_cols = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                       'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                       'windspeed', 'casual', 'registered', 'cnt']
        available_cols = [col for col in numeric_cols if col in df.columns]
        fig, ax = plt.subplots(figsize=(12, 10))
        corr_matrix = df[available_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title('特征相关性热力图', fontsize=14, fontweight='bold')
        if save:
            self.save_figure(fig, 'correlation_heatmap.png')
        return fig
    def plot_feature_importance(self, importance_df: pd.DataFrame,
                                 save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
        ax.barh(importance_df['feature'], importance_df['importance'],
               color=colors, alpha=0.8)
        ax.set_xlabel('重要性', fontsize=12)
        ax.set_ylabel('特征', fontsize=12)
        ax.set_title('特征重要性排序', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        if save:
            self.save_figure(fig, 'feature_importance.png')
        return fig
    def plot_model_performance(self, y_true: np.ndarray, y_pred: np.ndarray,
                                save: bool = True) -> plt.Figure:
        setup_chinese_font()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        axes[0].plot([min_val, max_val], [min_val, max_val],
                    'r--', linewidth=2, label='完美预测')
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

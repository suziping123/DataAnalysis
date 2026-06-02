# 代码说明 · 可视化与 Web

> 本文档覆盖 matplotlib 可视化类、Flask Web 工作台、Jupyter Notebook 编排三个模块。代码文件本身不含注释，对照本文档理解每段代码的职责与实现原理。

## 涵盖文件

| 文件 | 行数 | 角色 |
|:-----|:----:|:-----|
| `src/visualization.py` | 259 | matplotlib + seaborn 静态图表生成器 |
| `webapp/app.py` | 670 | Flask + pyecharts 交互式工作台 |
| `notebooks/bike_share_analysis.ipynb` | 39 cells | 端到端分析编排 + 5.2 节卡尔曼增强演示 |

## 依赖关系

- `pandas`、`numpy`、`matplotlib`、`seaborn`、`pathlib`、`typing`
- Web：Flask、pyecharts、joblib
- `visualization` 与 `webapp/app` 都依赖 `data_loader` / `analysis`
- `webapp/app` 自身加载并缓存所有图表，启动时一次性预计算

---

## src/visualization.py

### 设计目的

将所有图表生成逻辑封装为一个类，统一管理样式、保存路径和中文字体。

### 完整代码

```python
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
        axes[0, 0].scatter(df['temp'] * 41, df['cnt'], alpha=0.3, s=10)
        axes[0, 0].set_xlabel('温度 (℃)', fontsize=11)
        axes[0, 0].set_ylabel('租赁量', fontsize=11)
        axes[0, 0].set_title('温度 vs 租赁量', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].scatter(df['hum'] * 100, df['cnt'], alpha=0.3, s=10, c='orange')
        axes[0, 1].set_xlabel('湿度 (%)', fontsize=11)
        axes[0, 1].set_ylabel('租赁量', fontsize=11)
        axes[0, 1].set_title('湿度 vs 租赁量', fontsize=12)
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].scatter(df['windspeed'] * 67, df['cnt'], alpha=0.3, s=10, c='green')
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
```

### 字体设置

#### `setup_chinese_font()`
- **作用**：配置 matplotlib 支持中文显示
- **Win 版（已注释，备查）**：SimHei → Microsoft YaHei → Arial Unicode MS → DejaVu Sans
- **Arch Linux 版（当前生效）**：通过 `font_manager.addfont()` 注册 `/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc`，字体名优先 `Noto Sans CJK SC`，回退 `Noto Sans CJK JP`
- **负数号**：`axes.unicode_minus = False`

### BikeShareVisualizer 方法清单

| 方法 | 图表类型 | 输出文件 | 关键参数 |
|:-----|:---------|:---------|:--------|
| `plot_hourly_pattern` | 折线 + std 填充 | `hourly_pattern.png` | 12×6 英寸 |
| `plot_daily_pattern` | 柱状 + 误差线 | `daily_pattern.png` | 7 个星期标签 |
| `plot_seasonal_pattern` | 柱状 + 误差线 + 配色 | `seasonal_pattern.png` | 春绿/夏金/秋橙/冬蓝 |
| `plot_weather_impact` | 2×2 子图 | `weather_impact.png` | 温度/湿度/风速/天气状况 |
| `plot_user_type_comparison` | 饼图 + 折线 | `user_type_comparison.png` | casual vs registered |
| `plot_trend` | 时间序列折线 | `time_trend.png` | 含 7 天移动平均 |
| `plot_hour_weekday_heatmap` | 7×24 热力图 | `hour_weekday_heatmap.png` | YlOrRd 色系 |
| `plot_correlation_heatmap` | 相关性热力图 | `correlation_heatmap.png` | coolwarm 色系 |
| `plot_feature_importance` | 横向柱状 | `feature_importance.png` | viridis 渐变 |
| `plot_model_performance` | 散点 + 残差直方 | `model_performance.png` | 含 y=x 完美预测线 |

### 调用示例

```python
from src.visualization import BikeShareVisualizer

visualizer = BikeShareVisualizer(save_dir='notebooks/reports')
fig1 = visualizer.plot_hourly_pattern(hour_df)
fig2 = visualizer.plot_hour_weekday_heatmap(hour_df)
plt.show()
```

### 注意事项

- 每个 plot 方法内部都调用 `setup_chinese_font()`，所以可以单独 import 用，无需预先设置
- `save=True` 时会同时保存到 `save_dir` + 返回 Figure 对象

---

## webapp/app.py

### 设计目的

基于 Flask + pyecharts 构建一个 5 Tab 交互式工作台，用于演示和数据探索。后端预计算 12 张图，启动时缓存到 `CHART_CACHE` 全局字典。

### 完整代码

```python
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory, make_response
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from pyecharts import options as opts
from pyecharts.charts import HeatMap, Line, Bar, Scatter, Pie, Boxplot
from pyecharts.globals import ThemeType
from pyecharts.commons.utils import JsCode

import matplotlib.pyplot as plt
import io
import base64
from src.data_loader import BikeShareDataLoader
from src.analysis import BikeShareAnalyzer, KalmanFilter1D

app = Flask(__name__)

loader = BikeShareDataLoader(str(project_root / "dataset"))
hour_df, day_df = loader.load_all()
analyzer = BikeShareAnalyzer()

MODEL_PATH = project_root / "webapp" / "model_rf.joblib"
SCALER_PATH = project_root / "webapp" / "scaler.joblib"
REPORTS_DIR = project_root / "notebooks" / "reports"

model = None
scaler = None
SAMPLE_N = 800
CHART_CACHE = {}


def _chart_meta(chart):
    return {
        "id": chart.chart_id,
        "width": chart.width,
        "height": chart.height,
        "options": chart.dump_options_with_quotes()
    }


def init_model():
    global model, scaler
    import joblib
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except FileNotFoundError:
        print("Training new model...")
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler as SS
        train_df, _, _ = loader.split_time_series(hour_df, 0.8, 0.1)
        features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                    'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                    'windspeed', 'hr']
        X = train_df[features].values
        y = train_df['cnt'].values
        scaler = SS()
        X_s = scaler.fit_transform(X)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_s, y)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        print(f"Model saved to {MODEL_PATH}")


def _make_scatter(x_series, y_series, title, x_name, color, chart_id):
    df_sample = pd.DataFrame({'x': x_series, 'y': y_series}).sample(
        n=min(SAMPLE_N, len(x_series)), random_state=42
    )
    data_pair = [[float(r['x']), float(r['y'])] for _, r in df_sample.iterrows()]
    c = (
        Scatter(init_opts=opts.InitOpts(chart_id=chart_id, width="600px", height="340px"))
        .add_xaxis([])
        .add_yaxis(x_name, data_pair,
                   symbol_size=5,
                   itemstyle_opts=opts.ItemStyleOpts(color=color, opacity=0.5),
                   )
        .set_global_opts(
            title_opts=opts.TitleOpts(title=title, pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name=x_name, type_="value"),
            yaxis_opts=opts.AxisOpts(name="租赁量"),
            legend_opts=opts.LegendOpts(is_show=False),
            datazoom_opts=[opts.DataZoomOpts(type_="inside"),
                           opts.DataZoomOpts(type_="slider")],
        )
    )
    return _chart_meta(c)


def make_heatmap():
    pivot = hour_df.pivot_table(
        values='cnt', index='weekday', columns='hr', aggfunc='mean'
    ).fillna(0).round(0)
    weekdays = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']
    x_labels = [f"{h}:00" for h in range(24)]
    data = []
    for wi in range(7):
        for h in range(24):
            v = float(pivot.loc[wi, h]) if wi in pivot.index and h in pivot.columns else 0
            data.append([h, wi, v])
    c = (
        HeatMap(init_opts=opts.InitOpts(chart_id="heatmap_main", width="880px", height="440px"))
        .add_xaxis(x_labels)
        .add_yaxis("租赁量", weekdays, data,
                   label_opts=opts.LabelOpts(is_show=True, position="inside", font_size=9),
                   )
        .set_global_opts(
            title_opts=opts.TitleOpts(title="小时-星期需求热力图 (hover查看详情)",
                                      pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=14)),
            visualmap_opts=opts.VisualMapOpts(min_=0, max_=500, orient="horizontal",
                                              pos_bottom="0%", pos_left="center"),
            xaxis_opts=opts.AxisOpts(name="小时", axislabel_opts=opts.LabelOpts(font_size=10, margin=8)),
            yaxis_opts=opts.AxisOpts(name="星期", axislabel_opts=opts.LabelOpts(font_size=10, margin=8)),
            legend_opts=opts.LegendOpts(orient="vertical", pos_right="0%", pos_top="0%", item_gap=10),
        )
    )
    return _chart_meta(c)


def make_hourly_line():
    hourly = hour_df.groupby('hr').agg(
        casual=('casual', 'mean'), registered=('registered', 'mean'),
        total=('cnt', 'mean')
    ).round(0)
    hrs = [f"{h}:00" for h in range(24)]
    c = (
        Line(init_opts=opts.InitOpts(chart_id="line_hourly", width="720px", height="380px"))
        .add_xaxis(hrs)
        .add_yaxis("临时用户", hourly['casual'].tolist(),
                   is_smooth=True, linestyle_opts=opts.LineStyleOpts(width=2),
                   areastyle_opts=opts.AreaStyleOpts(opacity=0.06))
        .add_yaxis("注册用户", hourly['registered'].tolist(),
                   is_smooth=True, linestyle_opts=opts.LineStyleOpts(width=2),
                   areastyle_opts=opts.AreaStyleOpts(opacity=0.06))
        .add_yaxis("总量", hourly['total'].tolist(),
                   is_smooth=True, linestyle_opts=opts.LineStyleOpts(width=3))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="按小时租赁模式", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name="小时"),
            yaxis_opts=opts.AxisOpts(name="平均租赁量"),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
            legend_opts=opts.LegendOpts(orient="vertical", pos_right="0%", pos_top="0%", item_gap=10),
        )
    )
    return _chart_meta(c)


def make_season_trend():
    season_map = {1: '春季', 2: '夏季', 3: '秋季', 4: '冬季'}
    daily = day_df.copy()
    daily['season_name'] = daily['season'].map(season_map)
    seasonal = daily.groupby('season_name')['cnt'].mean().round(0)
    orders = ['春季', '夏季', '秋季', '冬季']
    vals = [float(seasonal[s]) for s in orders]
    colors = ["#A7F3D0", "#FDE68A", "#FCA5A5", "#93C5FD"]
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_season", width="550px", height="380px"))
        .add_xaxis(orders)
        .add_yaxis("日均租赁量", vals)
        .set_global_opts(
            title_opts=opts.TitleOpts(title="季节趋势", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            yaxis_opts=opts.AxisOpts(name="日均租赁量"),
            legend_opts=opts.LegendOpts(is_show=False),
        )
    )
    import json
    meta = _chart_meta(c)
    opts_dict = json.loads(meta['options'])
    if 'series' in opts_dict and opts_dict['series']:
        opts_dict['series'][0]['itemStyle'] = {
            'color': 'function(params) { return ["#A7F3D0","#FDE68A","#FCA5A5","#93C5FD"][params.dataIndex]; }'
        }
        opts_dict['series'][0]['barWidth'] = 60
    meta['options'] = json.dumps(opts_dict)
    return meta


def make_user_pie():
    casual_t = float(hour_df['casual'].sum())
    reg_t = float(hour_df['registered'].sum())
    c = (
        Pie(init_opts=opts.InitOpts(chart_id="pie_user", width="550px", height="380px"))
        .add("", [("临时用户", casual_t), ("注册用户", reg_t)],
             radius=["40%", "72%"],
             label_opts=opts.LabelOpts(formatter="{b}: {d}%", font_size=12))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="用户类型占比", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            legend_opts=opts.LegendOpts(pos_bottom="3%"),
        )
    )
    return _chart_meta(c)


def make_year_bar():
    yr_stats = hour_df.groupby('yr')['cnt'].agg(['sum', 'mean']).round(0)
    categories = ['2011', '2012']
    totals = [float(yr_stats.loc[0, 'sum']) / 10000, float(yr_stats.loc[1, 'sum']) / 10000]
    avgs = [float(yr_stats.loc[0, 'mean']), float(yr_stats.loc[1, 'mean'])]
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_year", width="550px", height="380px"))
        .add_xaxis(categories)
        .add_yaxis("总租赁量(万次)", totals,
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2"))
        .extend_axis(yaxis=opts.AxisOpts(name="日均", position="right"))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="年度对比", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
            yaxis_opts=opts.AxisOpts(name="万次"),
            legend_opts=opts.LegendOpts(orient="vertical", pos_right="10%", pos_top="0%", item_gap=10),
        )
    )
    line = (
        Line()
        .add_xaxis(categories)
        .add_yaxis("日均", avgs, yaxis_index=1,
                   linestyle_opts=opts.LineStyleOpts(width=3, color="#E5484D"),
                   symbol="circle", symbol_size=10)
    )
    c.overlap(line)
    return _chart_meta(c)


def make_weather_scatter():
    xs = (hour_df['temp'] * 41).round(1)
    ys = hour_df['cnt']
    return _make_scatter(xs, ys, "温度 vs 租赁量", "温度 (°C)", "#5E6AD2", "scatter_temp")


def make_hum_scatter():
    xs = (hour_df['hum'] * 100).round(1)
    ys = hour_df['cnt']
    return _make_scatter(xs, ys, "湿度 vs 租赁量", "湿度 (%)", "#E5484D", "scatter_hum")


def make_weather_box():
    weather_names = {1: '晴朗', 2: '薄雾/多云', 3: '小雪/小雨', 4: '大雨/冰雹'}
    box_data = {}
    for ws_id in [1, 2, 3, 4]:
        df_sub = hour_df[hour_df['weathersit'] == ws_id]
        sample_n = min(800, len(df_sub))
        vals = df_sub['cnt'].sample(n=sample_n, random_state=42).tolist()
        box_data[weather_names[ws_id]] = vals

    boxplot = Boxplot(init_opts=opts.InitOpts(chart_id="box_weather", width="700px", height="400px"))
    c = (
        boxplot
        .add_xaxis(list(box_data.keys()))
        .add_yaxis("", boxplot.prepare_data([box_data[k] for k in box_data.keys()]))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="天气状况-租赁量分布", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            yaxis_opts=opts.AxisOpts(name="租赁量"),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
        )
    )
    return _chart_meta(c)


def make_model_bar():
    models = ['RF', 'RF+Kalman', 'Gradient\nBoosting', 'Linear\nRegression']
    rmse = [72.05, 53.32, 99.26, 159.17]
    r2 = [0.8529, 0.9195, 0.7209, 0.2822]
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_model", width="550px", height="420px"))
        .add_xaxis(models)
        .add_yaxis("RMSE", rmse,
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2"))
        .extend_axis(yaxis=opts.AxisOpts(name="R²", position="right", min_=0, max_=1))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="模型性能对比", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
            yaxis_opts=opts.AxisOpts(name="RMSE"),
            legend_opts=opts.LegendOpts(orient="vertical", pos_right="10%", pos_top="0%", item_gap=10),
        )
    )
    line = (
        Line()
        .add_xaxis(models)
        .add_yaxis("R²", r2, yaxis_index=1,
                   linestyle_opts=opts.LineStyleOpts(width=3, color="#E5484D"),
                   symbol="circle", symbol_size=10)
    )
    c.overlap(line)
    return _chart_meta(c)


def make_feature_bar():
    features = ['hr', 'atemp', 'temp', 'yr', 'workingday', 'hum',
                'weathersit', 'mnth', 'season', 'weekday', 'windspeed', 'holiday']
    importance = [0.6059, 0.0860, 0.0816, 0.0685, 0.0572, 0.0278,
                  0.0192, 0.0139, 0.0133, 0.0131, 0.0110, 0.0025]
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_feature", width="650px", height="460px"))
        .add_xaxis(features)
        .add_yaxis("重要性", importance,
                   label_opts=opts.LabelOpts(
                       is_show=True, position="right",
                       formatter=JsCode(
                           "function(p){return (p.value*100).toFixed(1)+'%';}")),
                   itemstyle_opts=opts.ItemStyleOpts(
                       color="function(p){"
                             "var c=['#5E6AD2','#6366F1','#4F46E5','#818CF8',"
                             "'#A78BFA','#C4B5FD','#DDD6FE','#EDE9FE',"
                             "'#93C5FD','#60A5FA','#3B82F6','#2563EB'];"
                             "return c[p.dataIndex];}"))
        .reversal_axis()
        .set_global_opts(
            title_opts=opts.TitleOpts(title="特征重要性排序", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(
                name="重要性",
                max_=0.7,
                axislabel_opts=opts.LabelOpts(font_size=11)),
            yaxis_opts=opts.AxisOpts(
                axislabel_opts=opts.LabelOpts(font_size=11, margin=8)),
            tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
            legend_opts=opts.LegendOpts(is_show=False),
        )
    )
    meta = _chart_meta(c)
    opts_dict = json.loads(meta['options'])
    opts_dict['grid'] = {'left': '22%', 'right': '12%', 'top': '10%', 'bottom': '10%'}
    meta['options'] = json.dumps(opts_dict)
    return meta


def make_feature_compare_bar():
    features = ['hr', 'cnt_kalman_trend', 'workingday', 'weathersit', 'hum',
                'weekday', 'atemp', 'temp', 'windspeed', 'mnth']

    base_importance = [0.6059, 0, 0.0572, 0.0192, 0.0278,
                       0.0131, 0.0860, 0.0816, 0.0110, 0.0139]

    enhanced_importance = [0.5350, 0.3046, 0.0987, 0.0111, 0.0105,
                           0.0090, 0.0088, 0.0068, 0.0059, 0.0044]

    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_feature_compare", width="650px", height="460px"))
        .add_xaxis(features)
        .add_yaxis("基础模型", base_importance,
                   label_opts=opts.LabelOpts(
                       is_show=True, position="right",
                       formatter=JsCode(
                           "function(p){return p.value>0?(p.value*100).toFixed(1)+'%':'';}")),
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2"))
        .add_yaxis("增强模型", enhanced_importance,
                   label_opts=opts.LabelOpts(
                       is_show=True, position="right",
                       formatter=JsCode(
                           "function(p){return (p.value*100).toFixed(1)+'%';}")),
                   itemstyle_opts=opts.ItemStyleOpts(color="#0EA95B"))
        .reversal_axis()
        .set_global_opts(
            title_opts=opts.TitleOpts(title="特征重要性对比", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(
                name="重要性",
                max_=0.7,
                axislabel_opts=opts.LabelOpts(font_size=11)),
            yaxis_opts=opts.AxisOpts(
                axislabel_opts=opts.LabelOpts(font_size=11, margin=8)),
            tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
            legend_opts=opts.LegendOpts(pos_bottom="0%"),
        )
    )
    meta = _chart_meta(c)
    opts_dict = json.loads(meta['options'])
    opts_dict['grid'] = {'left': '22%', 'right': '12%', 'top': '10%', 'bottom': '10%'}
    meta['options'] = json.dumps(opts_dict)
    return meta

def make_prediction_compare_scatter():
    global model, scaler
    if model is None or scaler is None:
        init_model()

    sorted_hour_df = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)
    train_df, _, test_df = loader.split_time_series(sorted_hour_df, 0.8, 0.1)

    base_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                    'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'hr']

    X_test_base = test_df[base_features].values
    X_test_base_scaled = scaler.transform(X_test_base)
    y_test = test_df['cnt'].values
    y_pred_base = model.predict(X_test_base_scaled)

    kf = KalmanFilter1D(process_variance=1e-5, measurement_variance=0.5**2)
    train_df_kalman = train_df.copy()
    test_df_kalman = test_df.copy()
    train_trend = kf.filter_batch(train_df_kalman['cnt'].values.astype(float))
    train_df_kalman['cnt_kalman_trend'] = train_trend
    test_trend = kf.filter_batch(test_df_kalman['cnt'].values.astype(float))
    test_df_kalman['cnt_kalman_trend'] = test_trend

    kalman_features = base_features + ['cnt_kalman_trend']
    X_train_kalman = train_df_kalman[kalman_features].values
    X_test_kalman = test_df_kalman[kalman_features].values
    y_train_kalman = train_df_kalman['cnt'].values

    kalman_model = RandomForestRegressor(n_estimators=100, random_state=42)
    kalman_model.fit(X_train_kalman, y_train_kalman)
    y_pred_kalman = kalman_model.predict(X_test_kalman)

    sample_idx = np.random.RandomState(42).choice(len(y_test), size=min(100, len(y_test)), replace=False)
    data_base = [[float(y_test[i]), float(y_pred_base[i])] for i in sample_idx]
    data_kalman = [[float(y_test[i]), float(y_pred_kalman[i])] for i in sample_idx]

    max_val = float(max(y_test.max(), y_pred_base.max(), y_pred_kalman.max()))
    min_val = float(min(y_test.min(), y_pred_base.min(), y_pred_kalman.min()))

    scatter = (
        Scatter(init_opts=opts.InitOpts(chart_id="scatter_pred_compare", width="500px", height="380px"))
        .add_xaxis([])
        .add_yaxis("基础模型", data_base,
                   symbol_size=5,
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2", opacity=0.6))
        .add_yaxis("增强模型", data_kalman,
                   symbol_size=5,
                   itemstyle_opts=opts.ItemStyleOpts(color="#0EA95B", opacity=0.6))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="预测值 vs 真实值 (采样100点)", pos_left="center",
                                     title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name="真实值", type_="value", min_=min_val, max_=max_val),
            yaxis_opts=opts.AxisOpts(name="预测值", type_="value", min_=min_val, max_=max_val),
            legend_opts=opts.LegendOpts(pos_bottom="3%"),
            tooltip_opts=opts.TooltipOpts(trigger="item", formatter="({c0}, {c1})")
        )
    )

    import json
    meta = _chart_meta(scatter)
    opts_dict = json.loads(meta['options'])
    opts_dict['series'].append({
        'name': '完美预测',
        'type': 'line',
        'data': [[min_val, min_val], [max_val, max_val]],
        'symbol': 'none',
        'lineStyle': {
            'color': '#E5484D',
            'width': 2,
            'type': 'dashed'
        }
    })
    meta['options'] = json.dumps(opts_dict)
    return meta


def kpi_data():
    total = float(hour_df['cnt'].sum())
    reg_pct = round(float(hour_df['registered'].sum() / total * 100), 1)
    yr0_avg = float(hour_df[hour_df['yr'] == 0]['cnt'].mean())
    yr1_avg = float(hour_df[hour_df['yr'] == 1]['cnt'].mean())
    growth = round((yr1_avg - yr0_avg) / yr0_avg * 100, 1) if yr0_avg != 0 else 0.0
    return {
        'total': f"{total / 10000:.1f}万",
        'reg_pct': f"{reg_pct}%",
        'growth': f"+{growth}%",
        'r2': "0.9195",
    }


def init_cache():
    global CHART_CACHE
    print("Precomputing charts (one-time startup)...")
    CHART_CACHE['heatmap'] = make_heatmap()
    CHART_CACHE['hourly'] = make_hourly_line()
    CHART_CACHE['season'] = make_season_trend()
    CHART_CACHE['pie'] = make_user_pie()
    CHART_CACHE['year'] = make_year_bar()
    CHART_CACHE['weather_temp'] = make_weather_scatter()
    CHART_CACHE['weather_hum'] = make_hum_scatter()
    CHART_CACHE['weather_box'] = make_weather_box()
    CHART_CACHE['model_bar'] = make_model_bar()
    CHART_CACHE['feature_bar'] = make_feature_bar()
    CHART_CACHE['feature_compare'] = make_feature_compare_bar()
    CHART_CACHE['pred_compare'] = make_prediction_compare_scatter()
    for k, v in CHART_CACHE.items():
        print(f"  {k}: {v['id']} ({v['width']}x{v['height']}, {len(v['options'])} chars)")
    print("All charts cached.")


def generate_prediction_residual_plot_base64():
    global model, scaler
    if model is None or scaler is None:
        init_model()

    sorted_hour_df = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)

    train_df, val_df, test_df = loader.split_time_series(sorted_hour_df, 0.8, 0.1)

    base_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                     'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                     'windspeed', 'hr']

    X_test_base = test_df[base_features].values
    X_test_base_scaled = scaler.transform(X_test_base)
    y_test = test_df['cnt'].values
    y_pred_base = model.predict(X_test_base_scaled)

    kf = KalmanFilter1D(process_variance=1e-5, measurement_variance=0.5**2)

    train_df_kalman = train_df.copy()
    test_df_kalman = test_df.copy()

    train_trend = kf.filter_batch(train_df_kalman['cnt'].values.astype(float))
    train_df_kalman['cnt_kalman_trend'] = train_trend

    test_trend = kf.filter_batch(test_df_kalman['cnt'].values.astype(float))
    test_df_kalman['cnt_kalman_trend'] = test_trend

    kalman_features = base_features + ['cnt_kalman_trend']

    X_train_kalman = train_df_kalman[kalman_features].values
    X_test_kalman = test_df_kalman[kalman_features].values
    y_train_kalman = train_df_kalman['cnt'].values

    kalman_model = RandomForestRegressor(n_estimators=100, random_state=42)
    kalman_model.fit(X_train_kalman, y_train_kalman)
    y_pred_kalman = kalman_model.predict(X_test_kalman)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.scatter(y_test, y_pred_base, alpha=0.5, label='Base Model', s=10)
    ax1.scatter(y_test, y_pred_kalman, alpha=0.5, label='Kalman Enhanced', s=10)
    max_val = max(y_test.max(), y_pred_base.max(), y_pred_kalman.max())
    min_val = min(y_test.min(), y_pred_base.min(), y_pred_kalman.min())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    ax1.set_xlabel('True Values')
    ax1.set_ylabel('Predicted Values')
    ax1.set_title('Prediction vs True Values')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    residuals_base = y_test - y_pred_base
    residuals_kalman = y_test - y_pred_kalman
    ax2.hist(residuals_base, bins=30, alpha=0.7, label='Base Model', density=True)
    ax2.hist(residuals_kalman, bins=30, alpha=0.7, label='Kalman Enhanced', density=True)
    ax2.set_xlabel('Residuals (True - Predicted)')
    ax2.set_ylabel('Density')
    ax2.set_title('Residual Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    return img_base64


init_model()
init_cache()


@app.route('/reports/<path:filename>')
def serve_report(filename):
    return send_from_directory(REPORTS_DIR, filename)


@app.route('/')
@app.route('/overview')
def overview():
    return render_template('overview.html', active='overview',
                           kpis=kpi_data(),
                           charts={'season': CHART_CACHE['season'],
                                   'year': CHART_CACHE['year']})


@app.route('/time')
def time_analysis():
    return render_template('time.html', active='time',
                           charts={'heatmap': CHART_CACHE['heatmap'],
                                   'hourly': CHART_CACHE['hourly']})


@app.route('/weather')
def weather_analysis():
    return render_template('weather.html', active='weather',
                           charts={'temp': CHART_CACHE['weather_temp'],
                                   'hum': CHART_CACHE['weather_hum'],
                                   'box': CHART_CACHE['weather_box']})


@app.route('/user_season')
def user_season():
    return render_template('user_season.html', active='user_season',
                           charts={'season': CHART_CACHE['season'],
                                   'pie': CHART_CACHE['pie']})


@app.route('/compare')
def model_compare():
    return render_template('compare.html', active='compare',
                           charts={'model': CHART_CACHE['model_bar'],
                                   'feature': CHART_CACHE['feature_bar'],
                                   'feature_compare': CHART_CACHE['feature_compare'],
                                   'pred_compare': CHART_CACHE['pred_compare']})


@app.route('/predict')
def predict_page():
    return render_template('predict.html', active='predict')


@app.route('/report')
def full_report():
    return render_template('report.html', active='report')


@app.route('/model_comparison_plot')
def model_comparison_plot():
    try:
        img_base64 = generate_prediction_residual_plot_base64()
        return f"data:image/png;base64,{img_base64}"
    except Exception as e:
        print(f"Error generating plot: {e}")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, f'Error generating plot:\n{str(e)}',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Plot Generation Error')
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return f"data:image/png;base64,{img_base64}"


@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    features = ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday',
                'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'hr']
    try:
        row = [data.get(f, 0) for f in features]
        row_scaled = scaler.transform([row])
        pred = model.predict(row_scaled)[0]
        if np.isnan(pred):
            return jsonify({"prediction": None, "status": "error", "message": "预测结果为无效值"}), 400
        pred_int = max(0, int(round(pred)))
        return jsonify({"prediction": pred_int, "status": "ok"})
    except Exception as e:
        return jsonify({"prediction": None, "status": "error", "message": str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

### 函数清单

| 名称 | 类型 | 作用 |
|:-----|:----:|:-----|
| `_chart_meta` | 工具 | 提取 pyecharts chart 的 id/width/height/options |
| `init_model` | 启动 | 加载 joblib 模型；缺失则重新训练并保存 |
| `_make_scatter` | 工具 | 生成带 dataZoom 的散点图 |
| `make_heatmap` | 图表 | 7×24 需求热力图 |
| `make_hourly_line` | 图表 | 三线（casual/registered/total） |
| `make_season_trend` | 图表 | 四季柱状图（自定义渐变色） |
| `make_user_pie` | 图表 | 用户类型环形饼图 |
| `make_year_bar` | 图表 | 2011 vs 2012 柱+线叠加 |
| `make_weather_scatter` | 图表 | 温度散点 |
| `make_hum_scatter` | 图表 | 湿度散点 |
| `make_weather_box` | 图表 | 天气箱线图 |
| `make_model_bar` | 图表 | 模型 RMSE/R² 对比 |
| `make_feature_bar` | 图表 | 基础模型特征重要性 |
| `make_feature_compare_bar` | 图表 | 基础 vs 增强特征重要性对比 |
| `make_prediction_compare_scatter` | 图表 | 基础 vs 增强预测散点对比 |
| `kpi_data` | 数据 | 4 个 KPI 卡片数据 |
| `init_cache` | 启动 | 一次性预计算 12 张图 |
| `generate_prediction_residual_plot_base64` | 图表 | matplotlib 双子图 base64 |

### 路由清单

| 路径 | 方法 | 模板 | 关键图表 |
|:-----|:-----|:-----|:---------|
| `/` 或 `/overview` | GET | `overview.html` | 季节趋势 + 年度对比 + KPI |
| `/time` | GET | `time.html` | 热力图 + 小时折线 |
| `/weather` | GET | `weather.html` | 温度/湿度散点 + 箱线图 |
| `/user_season` | GET | `user_season.html` | 季节柱 + 用户饼图 |
| `/compare` | GET | `compare.html` | 模型对比 4 图 |
| `/predict` | GET | `predict.html` | 表单 |
| `/report` | GET | `report.html` | 静态报告 |
| `/model_comparison_plot` | GET | 直接返回 PNG base64 | 残差分布图 |
| `/api/predict` | POST | 返回 JSON | 单行预测 |

### 启动方式

```bash
uv run python webapp/app.py
```

浏览器访问 `http://127.0.0.1:5000`，初次启动会自动训练 Random Forest 模型（约 5-10 秒）并缓存到 `webapp/model_rf.joblib`。

### 注意事项

- 模型/scaler 持久化到 `webapp/model_rf.joblib` 和 `scaler.joblib`，首次启动会创建
- `CHART_CACHE` 启动时一次性预计算，所有页面直接读缓存
- `make_season_trend` 用 `json.dumps`/`loads` 二次修改 ECharts options 实现自定义颜色

---

## notebooks/bike_share_analysis.ipynb

### 设计目的

端到端分析编排，从数据加载到机器学习 + 卡尔曼增强演示，所有章节在浏览器/Jupyter 中可逐步执行。

### 章节结构

| 章节 | 内容 | 使用模块 |
|:-----|:-----|:--------|
| 1. 初始化与数据加载 | 中文字体设置 + 库导入 + 加载 + 质量检查 + 解码 | data_loader + data_cleaner |
| 2. 时间维度分析 | 小时/星期/季节模式 + 趋势 + 7×24 热力图 | analyzer + visualizer |
| 3. 天气影响分析 | 天气散点 + 柱状 + 相关性热力图 | analyzer + visualizer |
| 4. 用户类型分析 | 饼图 + 按小时对比 + 统计数字 | analyzer + visualizer |
| 5. 机器学习预测 | 时序划分 → 训练 → 评估 → 特征重要性 → 残差 | data_loader + predictor + visualizer |
| 5.1 特征组合消融实验 | 4 组特征子集对比 | analyzer |
| **5.2 卡尔曼滤波特征增强** | 基础 vs Kalman 增强完整对比 + 重要性对比图 + 预测散点对比图 | analyzer + KalmanFilter1D |
| 6. 总结与发现 | 核心发现摘要 + 交互式工作台入口 | — |

### 5.2 节新增 Cell 清单

| Cell | 类型 | 内容 | 产物 |
|:-----|:-----|:-----|:-----|
| 1 | md | 标题"### 5.2 卡尔曼滤波特征增强" | — |
| 2 | code | 加载 + 时序划分 + 准备 y | — |
| 3 | code | 训练基础 RF (12 特征) + 评估 | RMSE/MAE/R² |
| 4 | code | 生成卡尔曼特征 + 训练增强 RF (13 特征) + 评估 | RMSE/MAE/R² |
| 5 | code | 性能对比表 + 改进百分比 | 打印 DataFrame |
| 6 | code | 特征重要性对比图 (1×2 子图) | `feature_importance_compare.png` |
| 7 | code | 预测值散点对比图 (300 点采样) | `prediction_scatter_compare.png` |

### 关键 Cell 代码片段

#### 中文字体设置（cell 3，索引 2）

```python
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
import os

# ==================== Windows 版（已注释，备查） ====================
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans', 'WenQuanYi Micro Hei']
# plt.rcParams['axes.unicode_minus'] = False
# ===================================================================

# ==================== Arch Linux 版（当前生效） ====================
_font_path = '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc'
if os.path.exists(_font_path):
    font_manager.fontManager.addfont(_font_path)
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# ===================================================================
```

#### 5.2 节 卡尔曼增强核心逻辑

```python
from src.analysis import KalmanFilter1D

sorted_hour_df = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)
train_df, val_df, test_df = loader.split_time_series(sorted_hour_df, 0.8, 0.1)
y_train, y_test = train_df['cnt'], test_df['cnt']

base_predictor = BikeSharePredictor(model_type='random_forest')
X_train_base, base_features = base_predictor.prepare_features(train_df)
X_test_base, _ = base_predictor.prepare_features(test_df)
base_predictor.train(X_train_base, y_train)
base_metrics = base_predictor.evaluate(X_test_base, y_test)

train_enhanced = KalmanFilter1D.add_kalman_feature(
    train_df, column='cnt', process_variance=10.0, measurement_variance=50.0**2
)
test_enhanced = KalmanFilter1D.add_kalman_feature(
    test_df, column='cnt', process_variance=10.0, measurement_variance=50.0**2
)
enhanced_features = base_features + ['cnt_kalman_trend']
X_train_enh = train_enhanced[enhanced_features]
X_test_enh = test_enhanced[enhanced_features]

enhanced_predictor = BikeSharePredictor(model_type='random_forest')
enhanced_predictor.train(X_train_enh, y_train)
enhanced_metrics = enhanced_predictor.evaluate(X_test_enh, y_test)
```

### 执行流程图

```
[1. 初始化]
   ↓ 字体 + 库导入
[2. 加载 hour.csv + day.csv]
   ↓ BikeShareDataLoader
[3. 质量检查]
   ↓ BikeShareDataCleaner
[4. 特征解码]
   ↓ 8 个新列
[5. 时间/天气/用户分析]
   ↓ 10+ 张 matplotlib 图
[6. 时序划分 + 训练基础模型]
   ↓ RF (12 特征) → R²≈0.85
[7. 5.1 特征消融]
   ↓ 4 组对比
[8. 5.2 卡尔曼增强]  ← 新增
   ↓ KalmanFilter1D + RF (13 特征) → R²≈0.92
[9. 总结 + 工作台入口]
```

### 输出图表

| 图表文件 | 来源 |
|:---------|:-----|
| `hourly_pattern.png` | visualizer |
| `daily_pattern.png` | visualizer |
| `seasonal_pattern.png` | visualizer |
| `weather_impact.png` | visualizer |
| `user_type_comparison.png` | visualizer |
| `time_trend.png` | visualizer |
| `hour_weekday_heatmap.png` | visualizer |
| `correlation_heatmap.png` | visualizer |
| `model_performance.png` | visualizer |
| `feature_importance.png` | visualizer |
| **`feature_importance_compare.png`** | **5.2 新增** |
| **`prediction_scatter_compare.png`** | **5.2 新增** |

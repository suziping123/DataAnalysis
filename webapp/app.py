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
        .add_yaxis("", boxplot.prepare_data([box_data[k] for k in box_data.keys()]),
                   itemstyle_opts=opts.ItemStyleOpts(
                       color="function(p){var c=['#5E6AD2','#F5A623','#E5484D','#A78BFA'];return c[p.dataIndex];}",
                       border_color="#1A202C"))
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
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2", opacity=0.6),
                   label_opts=opts.LabelOpts(is_show=False))
        .add_yaxis("增强模型", data_kalman,
                   symbol_size=5,
                   itemstyle_opts=opts.ItemStyleOpts(color="#0EA95B", opacity=0.6),
                   label_opts=opts.LabelOpts(is_show=False))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="预测值 vs 真实值 (采样100点)", pos_left="center",
                                     title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name="真实值", type_="value", min_=min_val, max_=max_val),
            yaxis_opts=opts.AxisOpts(name="预测值", type_="value", min_=min_val, max_=max_val),
            legend_opts=opts.LegendOpts(pos_bottom="3%"),
            tooltip_opts=opts.TooltipOpts(
                trigger="item",
                formatter=JsCode(
                    "function(params){return params.seriesName+'<br/>真实值: '+params.value[0]+'<br/>预测值: '+params.value[1];}")
            )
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
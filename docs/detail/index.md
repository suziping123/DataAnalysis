# 函数级细节文档 · 索引

> 项目：`bike-share-analysis` · 共享单车数据分析与建模
> 本目录以**函数为单位**拆解每个非平凡函数，并配套 Graphviz 流程图。
> 旧的文件级文档（`code_data.md` / `code_analysis.md` / `code_visual.md` / `flowcharts.md`）保留不动，本目录是更细一层。

---

## 1. 三人分工

| 角色 | 文档 | 范围 | 函数数 | 模块数 |
|:---:|:---|:---|:---:|:---:|
| **A** | [`part1_eda.md`](./part1_eda.md) | 探索分析（EDA）：时间/天气/用户/趋势/异常/消融 | **6** | 1 |
| **B** | [`part2_model.md`](./part2_model.md) | **模型预测**（独立成节）：通用回归器 + 卡尔曼滤波增强 | **10** | 2 |
| **C** | [`part3_application.md`](./part3_application.md) | 应用层：可视化（11 画法）+ Web 仪表盘（11 接口）+ 入口 | **25** | 2 |
| **总计** | — | — | **41** | **5** |

> 模型预测被独立为 Part 2，方便算法同学专注讲解（含卡尔曼滤波 5 步公式专项）。

## 2. 文档结构

```
docs/detail/
├── index.md              ← 本文件（总览 + 索引表 + 分工说明）
├── part1_eda.md          ← Part 1 详细
├── part2_model.md        ← Part 2 详细
├── part3_application.md  ← Part 3 详细
└── pic/
    ├── part1/  (7 张 .dot + 7 张 .png)
    ├── part2/  (12 张 .dot + 12 张 .png)
    └── part3/  (27 张 .dot + 27 张 .png)
```

每张图保留**两套文件**：`.dot` 源码（可二次编辑）+ `.png` 渲染图（直接嵌入 md）。

## 3. 流程图索引（5 模块 + 41 函数 = 46 张）

| 层级 | 数量 | 位置 |
|:---:|:---:|:---|
| 模块概览 | 5 | `pic/part1/part1_module_overview.png`<br>`pic/part2/part2_module_predictor.png`<br>`pic/part2/part2_module_kalman.png`<br>`pic/part3/part3_module_visualizer.png`<br>`pic/part3/part3_module_webapp.png` |
| 函数级 | 41 | 见下方 41 函数索引表，每行带"流程图"列 |

## 4. 41 个非平凡函数索引表

### 4.1 Part 1 · 探索分析（6 函数）

| # | 函数 | 位置 | 一句话 | 流程图 |
|:--:|:---|:---|:---|:---:|
| 1 | `time_pattern_analysis` | `src/analysis.py:16-27` | 按小时聚合 cnt 的 5 统计量 + 用户类型均值 | [png](pic/part1/time_pattern_analysis.png) |
| 2 | `weather_impact_analysis` | `src/analysis.py:29-42` | weathersit 分组 + 7 列相关矩阵 | [png](pic/part1/weather_impact_analysis.png) |
| 3 | `user_type_analysis` | `src/analysis.py:44-66` | casual/registered 占比 + workingday/season 分组 | [png](pic/part1/user_type_analysis.png) |
| 4 | `trend_analysis` | `src/analysis.py:68-80` | 7 日移动平均 + 百分比变化 | [png](pic/part1/trend_analysis.png) |
| 5 | `detect_anomalies` | `src/analysis.py:82-92` | Z-score 异常检测，新增 is_anomaly 列 | [png](pic/part1/detect_anomalies.png) |
| 6 | `feature_combination_comparison` | `src/analysis.py:94-155` | 4 种特征组合消融实验，返回 RMSE/MAE/R²/特征数 | [png](pic/part1/feature_combination_comparison.png) |

### 4.2 Part 2 · 模型预测（10 函数，核心）

| # | 函数 | 位置 | 一句话 | 流程图 |
|:--:|:---|:---|:---|:---:|
| 7 | `_get_model` | `src/analysis.py:165-173` | 工厂方法：返回 RF/GB/Linear 实例 | [png](pic/part2/_get_model.png) |
| 8 | `prepare_features` | `src/analysis.py:175-190` | 选 11 基础特征（+hr），返回 X 与列名 | [png](pic/part2/prepare_features.png) |
| 9 | `train` | `src/analysis.py:192-198` | fit_transform + fit，记录 feature_names | [png](pic/part2/train.png) |
| 10 | `predict` | `src/analysis.py:200-205` | transform + predict，模型未训则报错 | [png](pic/part2/predict.png) |
| 11 | `evaluate` | `src/analysis.py:207-216` | 输出 RMSE/MAE/R² 三指标 | [png](pic/part2/evaluate.png) |
| 12 | `get_feature_importance` | `src/analysis.py:218-234` | 取 feature_importances_ 或 coef_，降序返回 | [png](pic/part2/get_feature_importance.png) |
| 13 | `kalman_filter` | `src/analysis.py:246-260` | **卡尔曼 5 步公式**：先验/增益/后验/误差更新 | [png](pic/part2/kalman_filter.png) |
| 14 | `filter_batch` | `src/analysis.py:262-266` | 批量调用 filter，状态在 self 内累积 | [png](pic/part2/kalman_filter_batch.png) |
| 15 | `add_kalman_feature` | `src/analysis.py:268-289` | 静态工厂：排序+批量+新增 cnt_kalman_trend 列 | [png](pic/part2/add_kalman_feature.png) |
| 16 | `demo_kalman_enhancement.main` | `demo_kalman_enhancement.py:6-86` | 端到端演示：基础 vs 增强性能对比 | [png](pic/part2/demo_kalman_main.png) |

### 4.3 Part 3 · 应用层（25 函数）

| # | 函数 | 位置 | 一句话 | 流程图 |
|:--:|:---|:---|:---|:---:|
| 17 | `setup_chinese_font` | `src/visualization.py:7-25` | 注册 Noto CJK 字体，解决中文乱码 | [png](pic/part3/setup_chinese_font.png) |
| 18 | `plot_hourly_pattern` | `src/visualization.py:37-55` | 折线+阴影：按 0-23 小时租赁量 | [png](pic/part3/plot_hourly_pattern.png) |
| 19 | `plot_daily_pattern` | `src/visualization.py:56-73` | 柱状+误差棒：按周中日均 | [png](pic/part3/plot_daily_pattern.png) |
| 20 | `plot_seasonal_pattern` | `src/visualization.py:74-93` | 4 季色柱状（春绿/夏黄/秋红/冬蓝） | [png](pic/part3/plot_seasonal_pattern.png) |
| 21 | `plot_weather_impact` | `src/visualization.py:94-129` | 2×2 子图：温度/湿度/风速散点 + 天气柱状 | [png](pic/part3/plot_weather_impact.png) |
| 22 | `plot_user_type_comparison` | `src/visualization.py:130-155` | 饼图（占比）+ 折线（按时段对比） | [png](pic/part3/plot_user_type_comparison.png) |
| 23 | `plot_trend` | `src/visualization.py:156-176` | 日租赁量 + 7 日移动平均线 | [png](pic/part3/plot_trend.png) |
| 24 | `plot_hour_weekday_heatmap` | `src/visualization.py:177-197` | 星期 × 24 小时热力图（YlOrRd） | [png](pic/part3/plot_hour_weekday_heatmap.png) |
| 25 | `plot_correlation_heatmap` | `src/visualization.py:198-212` | 14 列特征相关矩阵热力图（coolwarm） | [png](pic/part3/plot_correlation_heatmap.png) |
| 26 | `plot_feature_importance` | `src/visualization.py:213-227` | 横向条形，viridis 渐变 | [png](pic/part3/plot_feature_importance.png) |
| 27 | `plot_model_performance` | `src/visualization.py:228-251` | 散点（y_true vs y_pred）+ 残差直方图 | [png](pic/part3/plot_model_performance.png) |
| 28 | `init_model` | `webapp/app.py:51-75` | 加载 joblib；不存在则 RF(100) 训练并保存 | [png](pic/part3/init_model.png) |
| 29 | `_make_scatter` | `webapp/app.py:77-99` | 散点工厂：SAMPLE_N=800 采样 + datazoom | [png](pic/part3/_make_scatter.png) |
| 30 | `make_heatmap` | `webapp/app.py:102-130` | 880×440 星期×小时热力图（pyecharts） | [png](pic/part3/make_heatmap.png) |
| 31 | `make_hourly_line` | `webapp/app.py:133-159` | 24h 折线：casual/registered/total 三线 | [png](pic/part3/make_hourly_line.png) |
| 32 | `make_season_trend` | `webapp/app.py:162-190` | 四季日均柱状 + JS 注入颜色函数 | [png](pic/part3/make_season_trend.png) |
| 33 | `make_user_pie` | `webapp/app.py:193-207` | 环形饼图：临时 vs 注册占比 | [png](pic/part3/make_user_pie.png) |
| 34 | `make_year_bar` | `webapp/app.py:210-237` | 双 Y 轴：2011/2012 总租赁量柱+日均线 | [png](pic/part3/make_year_bar.png) |
| 35 | `make_weather_box` | `webapp/app.py:252-273` | 4 类天气箱线图分布（每类采样 800） | [png](pic/part3/make_weather_box.png) |
| 36 | `make_model_bar` | `webapp/app.py:276-302` | 4 模型 RMSE 柱 + R² 线（实测硬编码值） | [png](pic/part3/make_model_bar.png) |
| 37 | `make_feature_bar` | `webapp/app.py:305-342` | 12 特征横向条形 + JS 渐变 + 百分比标签 | [png](pic/part3/make_feature_bar.png) |
| 38 | `make_feature_compare_bar` | `webapp/app.py:345-388` | 双柱对比：基础 vs 增强的 Top10 重要性 | [png](pic/part3/make_feature_compare_bar.png) |
| 39 | `make_prediction_compare_scatter` | `webapp/app.py:390-464` | 100 点散点：基础+增强模型 + 完美线注入 | [png](pic/part3/make_prediction_compare_scatter.png) |
| 40 | `generate_prediction_residual_plot_base64` | `webapp/app.py:501-571` | matplotlib 双图 + base64 编码 PNG | [png](pic/part3/generate_prediction_residual_plot_base64.png) |
| 41 | `api_predict` | `webapp/app.py:652-666` | POST /api/predict：取 12 特征→scaler→model→JSON | [png](pic/part3/api_predict.png) |

## 5. 模块概览（5 张大图）

| # | 模块 | 包含的函数 | 流程图 |
|:--:|:---|:---|:---:|
| M1 | **BikeShareAnalyzer** | 6 个 EDA 静态方法 | [png](pic/part1/part1_module_overview.png) |
| M2 | **BikeSharePredictor** | 6 个预测器方法 | [png](pic/part2/part2_module_predictor.png) |
| M3 | **KalmanFilter1D** | 3 个卡尔曼方法 + add_kalman_feature | [png](pic/part2/part2_module_kalman.png) |
| M4 | **BikeShareVisualizer** | 1 字体 + 11 画法 | [png](pic/part3/part3_module_visualizer.png) |
| M5 | **Web 应用** | 14 图表工厂 + 路由 + KPI + 缓存 | [png](pic/part3/part3_module_webapp.png) |

## 6. 跳过的"非平凡判定"说明

按"非平凡 = >5 行 / 含分支循环 / 有清晰数据流"原则，以下函数**有源码但不单独建流程图**：

| 函数 | 原因 |
|:---|:---|
| `BikeShareAnalyzer.__init__` | 1 行 `pass` |
| `BikeSharePredictor.__init__` | 4 行纯赋值 |
| `KalmanFilter1D.__init__` | 6 行纯赋值 |
| `BikeShareVisualizer.__init__` | 3 行建目录 |
| `BikeShareVisualizer.save_figure` | 6 行 tight_layout + savefig |
| `_chart_meta` | 1 行字典构造 |
| `init_cache` | 13 行函数调用列表，无控制流 |
| `kpi_data` | 6 行 4 个 KPI 字符串 |
| 10 个 Flask 路由 | 1-3 行 `return render_template(...)` |
| `test_full.py` / `test_import.py` | 脚本式测试，无 def |

## 7. 跨文档对照

| 本目录（细观） | 对应旧文档（大观） |
|:---|:---|
| `part1_eda.md` | `docs/code_analysis.md` 中的 `BikeShareAnalyzer` 节 |
| `part2_model.md` | `docs/code_analysis.md` 中的 `BikeSharePredictor` / `KalmanFilter1D` 节<br>+ `docs/code_data.md` 中的 `demo_kalman_enhancement` 节 |
| `part3_application.md` | `docs/code_visual.md`（可视化 + Web 完整代码） |
| 全部 pic/ | `docs/flowcharts.md`（11 张文件级流程图） |
| 全部 5 个 part*_module_*.png | `docs/flowcharts.md` 中的 analysis.png / app.png / data_*.png 等 |

## 8. 渲染与重编辑

```bash
# 重渲染单张图
dot -Tpng -Gdpi=100 docs/detail/pic/part1/time_pattern_analysis.dot \
  -o docs/detail/pic/part1/time_pattern_analysis.png

# 批量重渲染（按 part）
for f in docs/detail/pic/part1/*.dot; do
  dot -Tpng -Gdpi=100 "$f" -o "${f%.dot}.png"
done
```

## 9. 关键成果数字（用于汇报）

- 实测最优模型：**RF + 卡尔曼增强**（R²=0.9195, RMSE=53.32）
- 较基础 RF（R²=0.8529, RMSE=72.05）改进 **+45% 解释力**
- 较 GradientBoost（R²=0.7209）改进 **+27% 解释力**
- 较 LinearRegression（R²=0.2822）改进 **+89% 解释力**
- 头号特征 `hr`（小时）单独贡献 60.59% 重要性
- 卡尔曼趋势特征单独贡献 **30.46%** 重要性（增强模型）

> 详细对比见 [notebooks/reports/feature_importance_compare.png](../../notebooks/reports/feature_importance_compare.png)

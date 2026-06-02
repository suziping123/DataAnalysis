# 代码流程图

> 本文档使用 Graphviz DOT 语法描述项目中所有 Python 文件的执行流程。每个流程图都附带 PNG 渲染图，可直接查看。

## 如何本地渲染

如需重新渲染所有 PNG：

```bash
cd docs/flowcharts
for f in *.dot; do
  dot -Tpng -Gdpi=120 "$f" -o "${f%.dot}.png"
done
```

> 系统需安装 graphviz（`sudo pacman -S graphviz`），本项目环境已就绪。

## 流程图清单

| # | 文件 | 节点规模 | PNG |
|:-:|:-----|:---------|:----|
| 1 | `main.py` | 3 | [main.png](flowcharts/main.png) |
| 2 | `src/__init__.py` | 1 | [__init__.png](flowcharts/__init__.png) |
| 3 | `src/data_loader.py` | 6 | [data_loader.png](flowcharts/data_loader.png) |
| 4 | `src/data_cleaner.py` | 9 | [data_cleaner.png](flowcharts/data_cleaner.png) |
| 5 | `src/analysis.py` | 17（3 簇） | [analysis.png](flowcharts/analysis.png) |
| 6 | `src/visualization.py` | 12 | [visualization.png](flowcharts/visualization.png) |
| 7 | `webapp/app.py` | 22（2 簇） | [app.png](flowcharts/app.png) |
| 8 | `demo_kalman_enhancement.py` | 9 | [demo_kalman.png](flowcharts/demo_kalman.png) |
| 9 | `test_full.py` | 7 | [test_full.png](flowcharts/test_full.png) |
| 10 | `test_import.py` | 5 | [test_import.png](flowcharts/test_import.png) |
| 11 | `notebooks/bike_share_analysis.ipynb` | 8 | [notebook.png](flowcharts/notebook.png) |

---

## 1. main.py

最简占位入口。

### DOT 源码

```dot
digraph main {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    start [label="程序入口\n__main__", shape=ellipse, fillcolor="#86EFAC"];
    main_call [label="调用 main()"];
    print_call [label="print(\"Hello from\nbike-share-analysis!\")"];
    end_node [label="程序结束", shape=ellipse, fillcolor="#FCA5A5"];

    start -> main_call;
    main_call -> print_call;
    print_call -> end_node;
}
```

### 渲染图

![main](flowcharts/main.png)

---

## 2. src/__init__.py

包初始化，仅声明版本号。

### DOT 源码

```dot
digraph src_init {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    start [label="包导入\nimport src", shape=ellipse, fillcolor="#86EFAC"];
    version [label="__version__ = \"1.0.0\""];
    end_node [label="包初始化完成", shape=ellipse, fillcolor="#FCA5A5"];

    start -> version;
    version -> end_node;
}
```

### 渲染图

![__init__](flowcharts/__init__.png)

---

## 3. src/data_loader.py

数据加载核心：`__init__` 推断路径 → `load_*` 读取 → `decode_features` 中文解码 → `split_time_series` 时序划分。

### DOT 源码

```dot
digraph data_loader {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    init [label="__init__\n推断 dataset/ 路径\n校验存在性", fillcolor="#A7F3D0"];
    load_hour [label="load_hour_data()\n读 hour.csv\ndteday→datetime"];
    load_day [label="load_day_data()\n读 day.csv\ndteday→datetime"];
    load_all [label="load_all()", fillcolor="#FDE68A"];
    decode [label="decode_features()\nseason/weathersit/weekday→中文\ntemp×41, hum×100 ..."];
    split [label="split_time_series()\n8:1:1 时序划分", fillcolor="#FDE68A"];

    init -> load_hour;
    init -> load_day;
    init -> load_all;
    load_all -> load_hour [style=dashed, label="内部调用"];
    load_all -> load_day [style=dashed, label="内部调用"];
    load_hour -> decode;
    load_day -> decode;
    decode -> split;
}
```

### 渲染图

![data_loader](flowcharts/data_loader.png)

---

## 4. src/data_cleaner.py

数据质检：5 类检查（缺失/重复/值域/一致性/异常值）+ 清洗 + 报告。

### DOT 源码

```dot
digraph data_cleaner {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    init [label="__init__\n记录路径, report={}", fillcolor="#A7F3D0"];
    run_all [label="run_all_checks()\n聚合 5 类检查", fillcolor="#FDE68A"];
    chk_missing [label="check_missing\nisnull().sum()"];
    chk_dup [label="check_duplicates\nduplicated().sum()"];
    chk_range [label="check_value_range\n13 列值域检查"];
    chk_cons [label="check_consistency\ncnt=casual+reg, holiday≠work"];
    chk_outlier [label="check_outliers\nIQR + Z-score"];
    clean_fn [label="clean()\ndrop_duplicates + dropna"];
    save [label="save_cleaned()\n写 cleaned/*.csv"];
    print_rpt [label="print_report()\n终端格式化输出", fillcolor="#FDE68A"];

    init -> run_all;
    run_all -> chk_missing;
    run_all -> chk_dup;
    run_all -> chk_range;
    run_all -> chk_cons;
    run_all -> chk_outlier;
    chk_missing -> clean_fn [style=dotted];
    chk_dup -> clean_fn [style=dotted];
    clean_fn -> save;
    run_all -> print_rpt;
}
```

### 渲染图

![data_cleaner](flowcharts/data_cleaner.png)

---

## 5. src/analysis.py

三大类：`BikeShareAnalyzer`（6 个统计方法）/ `BikeSharePredictor`（5 个 ML 方法）/ `KalmanFilter1D`（3 个滤波方法）。

### DOT 源码

```dot
digraph analysis {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    subgraph cluster_analyzer {
        label="BikeShareAnalyzer";
        style="rounded,filled";
        fillcolor="#F0FDF4";
        a_init [label="__init__()"];
        a_time [label="time_pattern\n按 hr 聚合"];
        a_weather [label="weather_impact\n分组+相关"];
        a_user [label="user_type\n占比+分组"];
        a_trend [label="trend\n7d MA + pct_change"];
        a_anom [label="detect_anomalies\nZ-score"];
        a_combo [label="feature_combo\n消融实验", fillcolor="#FDE68A"];
        a_init -> a_time;
        a_init -> a_weather;
        a_init -> a_user;
        a_init -> a_trend;
        a_init -> a_anom;
        a_init -> a_combo;
    }

    subgraph cluster_predictor {
        label="BikeSharePredictor";
        style="rounded,filled";
        fillcolor="#FEF3C7";
        p_init [label="__init__(model_type)"];
        p_get [label="_get_model\nRF/GB/Linear"];
        p_prep [label="prepare_features\n11+1 列"];
        p_train [label="train\nScaler + fit"];
        p_pred [label="predict\nScaler + predict"];
        p_eval [label="evaluate\nRMSE/MAE/R²"];
        p_imp [label="get_feature_importance"];
        p_init -> p_get;
        p_init -> p_prep;
        p_prep -> p_train;
        p_train -> p_pred;
        p_train -> p_eval;
        p_train -> p_imp;
        p_pred -> p_eval;
    }

    subgraph cluster_kalman {
        label="KalmanFilter1D";
        style="rounded,filled";
        fillcolor="#FCE7F3";
        k_init [label="__init__(Q, R)"];
        k_filter [label="filter(z)\n预测+校正"];
        k_batch [label="filter_batch\n逐点调用"];
        k_add [label="add_kalman_feature\n生成趋势列", fillcolor="#FDE68A"];
        k_init -> k_filter;
        k_filter -> k_batch;
        k_batch -> k_add;
    }

    p_prep -> a_combo [style=dashed, label="split_time_series"];
    k_add -> p_train [style=dashed, label="新特征列"];
}
```

### 渲染图

![analysis](flowcharts/analysis.png)

---

## 6. src/visualization.py

`setup_chinese_font` 字体设置 + 10 个 plot 方法（共享 `save_figure`）。

### DOT 源码

```dot
digraph visualization {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    setup [label="setup_chinese_font()\nWin/Linux 双版字体配置", fillcolor="#A7F3D0"];
    init_v [label="BikeShareVisualizer()\nsave_dir=reports/"];
    sns_set [label="sns.set_style(\"whitegrid\")"];

    p_hourly [label="plot_hourly_pattern\n折线+std 填充"];
    p_daily [label="plot_daily_pattern\n柱状+误差"];
    p_seasonal [label="plot_seasonal_pattern\n四季配色"];
    p_weather [label="plot_weather_impact\n2×2 子图"];
    p_user [label="plot_user_type_comparison\n饼图+折线"];
    p_trend [label="plot_trend\n时间序列+7d MA"];
    p_heatmap [label="plot_hour_weekday_heatmap\n7×24"];
    p_corr [label="plot_correlation_heatmap\ncoolwarm"];
    p_feat [label="plot_feature_importance\nviridis"];
    p_perf [label="plot_model_performance\n散点+残差"];

    save_fig [label="save_figure()\ntight_layout + bbox_inches", fillcolor="#FDE68A"];

    setup -> init_v;
    sns_set -> init_v;
    init_v -> p_hourly;
    init_v -> p_daily;
    init_v -> p_seasonal;
    init_v -> p_weather;
    init_v -> p_user;
    init_v -> p_trend;
    init_v -> p_heatmap;
    init_v -> p_corr;
    init_v -> p_feat;
    init_v -> p_perf;

    p_hourly -> save_fig [style=dashed];
    p_daily -> save_fig [style=dashed];
    p_seasonal -> save_fig [style=dashed];
    p_weather -> save_fig [style=dashed];
    p_user -> save_fig [style=dashed];
    p_trend -> save_fig [style=dashed];
    p_heatmap -> save_fig [style=dashed];
    p_corr -> save_fig [style=dashed];
    p_feat -> save_fig [style=dashed];
    p_perf -> save_fig [style=dashed];
}
```

### 渲染图

![visualization](flowcharts/visualization.png)

---

## 7. webapp/app.py

启动时初始化 + 12 个图表工厂 + 9 个路由。

### DOT 源码

```dot
digraph app {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    startup [label="启动\nloader.load_all()\ninit_model()\ninit_cache()", shape=ellipse, fillcolor="#86EFAC"];

    subgraph cluster_charts {
        label="make_xxx() 12 个图表工厂";
        style="rounded,filled";
        fillcolor="#F0F9FF";
        c1 [label="make_heatmap"];
        c2 [label="make_hourly_line"];
        c3 [label="make_season_trend"];
        c4 [label="make_user_pie"];
        c5 [label="make_year_bar"];
        c6 [label="make_weather_scatter"];
        c7 [label="make_hum_scatter"];
        c8 [label="make_weather_box"];
        c9 [label="make_model_bar"];
        c10 [label="make_feature_bar"];
        c11 [label="make_feature_compare_bar"];
        c12 [label="make_prediction_compare_scatter"];
    }

    subgraph cluster_routes {
        label="9 个路由";
        style="rounded,filled";
        fillcolor="#FEF3C7";
        r_overview [label="/  /overview"];
        r_time [label="/time"];
        r_weather [label="/weather"];
        r_user [label="/user_season"];
        r_compare [label="/compare"];
        r_predict [label="/predict"];
        r_report [label="/report"];
        r_plot [label="/model_comparison_plot"];
        r_api [label="/api/predict", fillcolor="#FCA5A5"];
    }

    startup -> c1 [style=dashed];
    startup -> c2 [style=dashed];
    startup -> c3 [style=dashed];
    startup -> c4 [style=dashed];
    startup -> c5 [style=dashed];
    startup -> c6 [style=dashed];
    startup -> c7 [style=dashed];
    startup -> c8 [style=dashed];
    startup -> c9 [style=dashed];
    startup -> c10 [style=dashed];
    startup -> c11 [style=dashed];
    startup -> c12 [style=dashed];

    c1 -> r_time;
    c2 -> r_time;
    c3 -> r_overview;
    c3 -> r_user;
    c4 -> r_user;
    c5 -> r_overview;
    c6 -> r_weather;
    c7 -> r_weather;
    c8 -> r_weather;
    c9 -> r_compare;
    c10 -> r_compare;
    c11 -> r_compare;
    c12 -> r_compare;
}
```

### 渲染图

![app](flowcharts/app.png)

---

## 8. demo_kalman_enhancement.py

8 步端到端演示：加载 → 划分 → 基础训练 → Kalman 生成 → 增强训练 → 对比 → 重要性。

### DOT 源码

```dot
digraph demo_kalman {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    start [label="main()", shape=ellipse, fillcolor="#86EFAC"];
    load [label="1. 加载 hour.csv"];
    split [label="2. 时序 8:1:1 划分"];
    prep_base [label="3. 准备 12 特征\nprepare_features"];
    train_base [label="4. 训练基础 RF\n12 特征 → 评估", fillcolor="#A7F3D0"];
    add_kalman [label="5. add_kalman_feature\nQ=10, R=50² → cnt_kalman_trend", fillcolor="#FDE68A"];
    train_enh [label="6. 训练增强 RF\n13 特征 → 评估", fillcolor="#A7F3D0"];
    compare [label="7. 性能对比\nRMSE↓26%, R²↑45%", fillcolor="#86EFAC"];
    importance [label="8. 增强模型特征\n重要性 Top 10"];
    end_node [label="演示完成", shape=ellipse, fillcolor="#FCA5A5"];

    start -> load -> split -> prep_base -> train_base;
    train_base -> add_kalman;
    add_kalman -> train_enh;
    train_enh -> compare;
    compare -> importance -> end_node;
}
```

### 渲染图

![demo_kalman](flowcharts/demo_kalman.png)

---

## 9. test_full.py

4 阶段串行测试，任一失败立即 `sys.exit(1)`。

### DOT 源码

```dot
digraph test_full {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    start [label="脚本入口", shape=ellipse, fillcolor="#86EFAC"];
    t1 [label="测试 1: 模块导入\nBikeShareDataLoader/Analyzer/Predictor/Visualizer", fillcolor="#A7F3D0"];
    t2 [label="测试 2: 数据加载\nload_all() → (17379,17) & (731,16)", fillcolor="#A7F3D0"];
    t3 [label="测试 3: 特征解码\ndecode_features() → 8 新列", fillcolor="#A7F3D0"];
    t4 [label="测试 4: 分析器\ntime/weather/user 3 类分析", fillcolor="#A7F3D0"];
    fail [label="sys.exit(1)", shape=ellipse, fillcolor="#FCA5A5"];
    ok [label="所有测试通过 🎉", shape=ellipse, fillcolor="#86EFAC"];

    start -> t1;
    t1 -> fail [label="失败", style=dashed];
    t1 -> t2 [label="成功"];
    t2 -> fail [label="失败", style=dashed];
    t2 -> t3 [label="成功"];
    t3 -> t4;
    t4 -> ok;
}
```

### 渲染图

![test_full](flowcharts/test_full.png)

---

## 10. test_import.py

3 个独立 import 测试，无依赖关系。

### DOT 源码

```dot
digraph test_import {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    start [label="脚本入口", shape=ellipse, fillcolor="#86EFAC"];
    setup [label="项目根 + sys.path"];
    t1 [label="导入 BikeShareDataLoader", fillcolor="#A7F3D0"];
    t2 [label="导入 Analyzer, Predictor", fillcolor="#A7F3D0"];
    t3 [label="导入 Visualizer", fillcolor="#A7F3D0"];
    end_node [label="导入测试完成", shape=ellipse, fillcolor="#FCA5A5"];

    start -> setup;
    setup -> t1 -> t2 -> t3 -> end_node;
}
```

### 渲染图

![test_import](flowcharts/test_import.png)

---

## 11. notebooks/bike_share_analysis.ipynb

8 章节线性流程，重点突出 5.2 节卡尔曼增强（红色高亮）。

### DOT 源码

```dot
digraph notebook {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E0E7FF", fontname="Noto Sans CJK SC"];
    bgcolor="white";

    sec1 [label="1. 初始化与数据加载\n字体 + 库 + 加载 + 质检", fillcolor="#A7F3D0"];
    sec2 [label="2. 时间维度分析\n6 张 matplotlib 图", fillcolor="#FDE68A"];
    sec3 [label="3. 天气影响分析\n散点 + 相关性热力图", fillcolor="#FDE68A"];
    sec4 [label="4. 用户类型分析\n饼图 + 折线 + 统计", fillcolor="#FDE68A"];
    sec5 [label="5. 机器学习预测\nRF(12 特征) → R²=0.85", fillcolor="#86EFAC"];
    sec5_1 [label="5.1 特征组合消融\n4 组对比", fillcolor="#A7F3D0"];
    sec5_2 [label="5.2 卡尔曼增强 ← 新增\n基础 vs RF+Kalman 对比\nR²=0.85 → 0.92", fillcolor="#FCA5A5"];
    sec6 [label="6. 总结与发现\n+ 交互式工作台入口", shape=ellipse, fillcolor="#FDE68A"];

    sec1 -> sec2 -> sec3 -> sec4 -> sec5;
    sec5 -> sec5_1;
    sec5_1 -> sec5_2;
    sec5_2 -> sec6;
}
```

### 渲染图

![notebook](flowcharts/notebook.png)

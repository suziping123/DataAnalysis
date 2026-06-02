# Part 3 · 应用层

> 责任人：C · 范围：可视化（1 字体 + 10 画法）+ Web 应用（14 接口）+ 入口
> 模块 A：`BikeShareVisualizer`（matplotlib + seaborn，`10-林以诺.py:350-534`）
> 模块 B：Web 仪表盘（pyecharts + flask，`webapp/app.py`）
> 输入：清洗后的 `hour_df` / `day_df` + trainer/analysis 模块
> 输出：PNG 图片 / pyecharts 图元 / Flask HTML 页面 / Base64 PNG / JSON API

***

## 1. 模块 A：`BikeShareVisualizer`

### 1.1 模块概览

![BikeShareVisualizer 模块概览](pic/part3/part3_module_visualizer.png)

**设计特点**：

- 类级 `save_dir`，所有图片保存到同一目录
- 每个 `plot_*` 方法独立调用 `setup_chinese_font()`（冗余但安全）
- 支持 `save=True/False` 切换（用于 notebook 直接显示 vs 写入磁盘）
- 背后使用 seaborn + matplotlib，输出 `Figure` 对象

### 1.2 `setup_chinese_font`

**位置**：`10-林以诺.py:13-26`（内联于 `BikeShareVisualizer` 类前）
**签名**：`def setup_chinese_font()`

**用途**：为 matplotlib 注册 Noto CJK 等宽字体，解决中文乱码。

**双驱策略**：

| 分支                                |   状态  |                          方式                         |
| :-------------------------------- | :---: | :-------------------------------------------------: |
| Windows 版（SimHei/Microsoft YaHei） | 已注释备查 |          `rcParams['font.sans-serif']` 直接指定         |
| **Arch Linux 版（当前生效）**            | ✅ 运行中 | `fontManager.addfont(NotoSansCJK.ttc)` + `rcParams` |

**预期效果**：所有中文 label 正常显示，负号用 Unicode minus

**关键代码**（`10-林以诺.py:13-26`）：
```python
def setup_chinese_font():
    import os
    # 指定 Arch Linux 上安装的 Noto CJK 字形文件路径
    font_path = '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc'
    if os.path.exists(font_path):                    # 文件存在则注册到 matplotlib 字体管理器
        from matplotlib import font_manager as fm
        fm.fontManager.addfont(font_path)
    # 设置中文字体回退链：Noto SC → Noto JP → DejaVu
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False       # 防止负号显示为方框
    plt.rcParams['font.family'] = 'sans-serif'       # 使用 sans-serif 字体系列
```

**流程图**：

![setup\_chinese\_font](pic/part3/setup_chinese_font.png)

### 1.3 10 个 `plot_*` 方法（矩阵）

|  #  | 方法                          |   图表类型   | 核心 pandas 操作                         | 关键参数                    |                       流程图                      |
| :-: | :-------------------------- | :------: | :----------------------------------- | :---------------------- | :--------------------------------------------: |
|  1  | `plot_hourly_pattern`       |   折线+阴影  | `groupby('hr')['cnt'].agg(mean,std)` | marker=o, fill\_between |    [png](pic/part3/plot_hourly_pattern.png)    |
|  2  | `plot_daily_pattern`        |  柱状+误差棒  | `groupby('weekday')` + map 中文字       | yerr=std, capsize=5     |     [png](pic/part3/plot_daily_pattern.png)    |
|  3  | `plot_seasonal_pattern`     |   4 色柱状  | `groupby('season')` + 四季颜色映射         | 春绿/夏黄/秋红/冬蓝             |   [png](pic/part3/plot_seasonal_pattern.png)   |
|  4  | `plot_weather_impact`       | 2×2 子图 ⭐ | 温/湿/风散点 + weathersit 柱状              | 4 色柱状                   |    [png](pic/part3/plot_weather_impact.png)    |
|  5  | `plot_user_type_comparison` |   饼图+折线  | `sum()` + `groupby('hr')` 双折线        | 饼+线双图                   | [png](pic/part3/plot_user_type_comparison.png) |
|  6  | `plot_trend`                |   日线+MA  | `rolling(7).mean()`                  | 红标 MA, 半透明度日线           |         [png](pic/part3/plot_trend.png)        |
|  7  | `plot_hour_weekday_heatmap` |    热力图   | `pivot_table(index=weekday, col=hr)` | YlOrRd, annot=True      | [png](pic/part3/plot_hour_weekday_heatmap.png) |
|  8  | `plot_correlation_heatmap`  |   相关矩阵   | `df[14cols].corr()`                  | coolwarm, center=0      |  [png](pic/part3/plot_correlation_heatmap.png) |
|  9  | `plot_feature_importance`   |   横向条形   | `barh(feature, importance)`          | viridis 渐变              |  [png](pic/part3/plot_feature_importance.png)  |
|  10 | `plot_model_performance`    |   散点+残差  | `y_true - y_pred`                    | red-- y=x 参考线           |   [png](pic/part3/plot_model_performance.png)  |

**各方法流程图（10 张，按详细程度排列）**：

#### 1.3a `plot_weather_impact`

**位置**：`10-林以诺.py:404-434`\
**签名**：`def plot_weather_impact(self, df: pd.DataFrame, save: bool = True) -> plt.Figure`

**用途**：2×2 子图综合分析天气因素——温度/湿度/风速散点图 + 天气状况柱状图，展示各天气维度与租赁量的关系。

**关键代码**：
```python
def plot_user_type_comparison(self, df: pd.DataFrame,
                               save: bool = True) -> plt.Figure:
    setup_chinese_font()                              # 配置中文字体
    fig, axes = plt.subplots(1, 2, figsize=(14, 6)) # 一行两列子图
    # 左图：饼图——计算两类用户总量和占比
    total_casual = df['casual'].sum()                # 临时用户总租赁量
    total_registered = df['registered'].sum()        # 注册用户总租赁量
    labels = ['临时用户', '注册用户']
    sizes = [total_casual, total_registered]
    colors = ['#5E6AD2', '#0EA95B']                  # 蓝 / 绿
    axes[0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
               startangle=90, shadow=True)           # 显示百分比，带阴影
    axes[0].set_title('临时用户 vs 注册用户占比', fontsize=12, fontweight='bold')
    # 右图：双折线——按小时对比两类用户均值（仅当有 hr 列时）
    if 'hr' in df.columns:
        hourly = df.groupby('hr')[['casual', 'registered']].mean().reset_index()
        axes[1].plot(hourly['hr'], hourly['casual'], marker='o',     # 临时用户折线
                    label='临时用户', color='#5E6AD2')
        axes[1].plot(hourly['hr'], hourly['registered'], marker='s', # 注册用户折线
                    label='注册用户', color='#0EA95B')
        axes[1].set_xlabel('小时', fontsize=11)
        axes[1].set_ylabel('平均租赁量', fontsize=11)
        axes[1].set_title('按小时的用户类型对比', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    if save:
        self.save_figure(fig, 'user_type_comparison.png')
    return fig
```

**输出**：

![天气影响](../reports/weather_impact.png)

**注意**：`temp` / `hum` / `windspeed` 被原始数据隐式缩放在 0-1 之间，绘图时手动还原：`temp*41`, `hum*100`, `windspeed*67`。

**流程图**：

![plot\_weather\_impact](pic/part3/plot_weather_impact.png)

#### 1.3b `plot_user_type_comparison`

**位置**：`10-林以诺.py:436-453`\
**签名**：`def plot_user_type_comparison(self, df, save=True)`

**用途**：左饼图展示临时/注册用户总量占比，右折线图对比两类用户按小时的均值差异，直观显示用户行为模式。

**关键代码**：

```python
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
```

**输出**：

![用户类型对比](../reports/user_type_comparison.png)

**流程图**：

![plot\_user\_type\_comparison](pic/part3/plot_user_type_comparison.png)

#### 1.3c `plot_trend`

**位置**：`10-林以诺.py:455-471`\
**签名**：`def plot_trend(self, df, date_col='dteday', save=True)`

**用途**：按日期排序绘制租赁量日线 + 7 日移动平均（红宽线），用于发现长期增长/下降趋势。

**关键代码**：

```python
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
```

**输出**：

![时间趋势](../reports/time_trend.png)

**数学公式**（7 日移动平均）：

$$\text{MA}_7(t) = \frac{1}{7}\sum_{i=t-6}^{t} x\_i$$

**流程图**：

![plot\_trend](pic/part3/plot_trend.png)

#### 1.3d `plot_hourly_pattern`

**位置**：`10-林以诺.py:360-373`\
**签名**：`def plot_hourly_pattern(self, df, save=True)`

**用途**：按小时聚合 `cnt` 的均值与标准差，绘制折线 + 半透明标准差阴影，展示早（8 点）晚（17-18 点）双高峰模式。

**关键代码**：
```python
def plot_trend(self, df: pd.DataFrame,
                date_col: str = 'dteday',
                save: bool = True) -> plt.Figure:
    setup_chinese_font()
    fig, ax = plt.subplots(figsize=(14, 6))           # 宽画布适合时间序列
    df_sorted = df.sort_values(date_col).copy()       # 按日期排序，不修改原 df
    # 画每日租赁量细线（半透明，降低噪声视觉权重）
    ax.plot(df_sorted[date_col], df_sorted['cnt'],
            alpha=0.5, label='每日租赁量', linewidth=0.5)
    if len(df_sorted) >= 7:                            # 数据够 7 天以上才画移动平均
        df_sorted['cnt_7d_ma'] = df_sorted['cnt'].rolling(window=7).mean()  # 7 日滑动平均
        ax.plot(df_sorted[date_col], df_sorted['cnt_7d_ma'],
               label='7天移动平均', linewidth=2, color='red')  # 红色粗线突出趋势
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('租赁量', fontsize=12)
    ax.set_title('租赁量时间趋势', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()                               # 自动旋转 X 轴日期标签
    if save:
        self.save_figure(fig, 'time_trend.png')
    return fig
```

**输出**：

![小时模式](../reports/hourly_pattern.png)

**流程图**：![plot\_hourly\_pattern](pic/part3/plot_hourly_pattern.png)

#### 1.3e `plot_daily_pattern`

**位置**：`10-林以诺.py:375-387`\
**签名**：`def plot_daily_pattern(self, df, save=True)`

**用途**：按星期分组（0=周日…6=周六），柱状图展示周末和工作日的日均租赁差异，误差棒表示标准差。

**关键代码**：
```python
def plot_model_performance(self, y_true: np.ndarray, y_pred: np.ndarray,
                            save: bool = True) -> plt.Figure:
    setup_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))   # 左右双子图
    # 左图：预测值 vs 真实值散点
    axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
    min_val = min(y_true.min(), y_pred.min())          # 确定 y=x 参考线的端点
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val],  # 红色虚线 y=x
                'r--', linewidth=2, label='完美预测')
    axes[0].set_xlabel('真实值', fontsize=12)
    axes[0].set_ylabel('预测值', fontsize=12)
    axes[0].set_title('预测值 vs 真实值', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    # 右图：残差分布直方图
    residuals = y_true - y_pred                         # 计算残差
    axes[1].hist(residuals, bins=50, alpha=0.7, edgecolor='black')  # 50 个直方柱
    axes[1].set_xlabel('残差 (真实值 - 预测值)', fontsize=12)
    axes[1].set_ylabel('频数', fontsize=12)
    axes[1].set_title('残差分布', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)  # 标记零误差线
    if save:
        self.save_figure(fig, 'model_performance.png')
    return fig
```

**输出**：

![日模式](../reports/daily_pattern.png)

**流程图**：![plot\_daily\_pattern](pic/part3/plot_daily_pattern.png)

#### 1.3f `plot_seasonal_pattern`

**位置**：`10-林以诺.py:389-402`\
**签名**：`def plot_seasonal_pattern(self, df, save=True)`

**用途**：按春/夏/秋/冬四色柱状图，展示季节性租赁差异，误差棒表示标准差。

**关键代码**：

```python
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
```

**输出**：

![季节模式](../reports/seasonal_pattern.png)

**流程图**：![plot\_seasonal\_pattern](pic/part3/plot_seasonal_pattern.png)

#### 1.3g `plot_hour_weekday_heatmap`

**位置**：`10-林以诺.py:473-485`\
**签名**：`def plot_hour_weekday_heatmap(self, df, save=True)`

**用途**：用 `pivot_table` 将 weekday × hr 交叉为矩阵，seaborn 热力图展示一周各天×各小时的租赁密度分布。

**关键代码**：

```python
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
```

**输出**：

![小时-星期热力图](../reports/hour_weekday_heatmap.png)

**流程图**：![plot\_hour\_weekday\_heatmap](pic/part3/plot_hour_weekday_heatmap.png)

#### 1.3h `plot_correlation_heatmap`

**位置**：`10-林以诺.py:487-498`\
**签名**：`def plot_correlation_heatmap(self, df, save=True)`

**用途**：选取 14 个数值列计算皮尔逊相关矩阵，用 coolwarm 热力图可视化特征间的线性相关性。

**关键代码**：

```python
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
```

**输出**：

![相关性热力图](../reports/correlation_heatmap.png)

**数学公式**（皮尔逊相关系数）：

$$r = \frac{\sum\_{i=1}^n (x\_i - \bar{x})(y\_i - \bar{y})}
{\sqrt{\sum\_{i=1}^n (x\_i - \bar{x})^2}\sqrt{\sum\_{i=1}^n (y\_i - \bar{y})^2}}$$

**流程图**：![plot\_correlation\_heatmap](pic/part3/plot_correlation_heatmap.png)

#### 1.3i `plot_feature_importance`

**位置**：`10-林以诺.py:500-512`\
**签名**：`def plot_feature_importance(self, importance_df, save=True)`

**用途**：接收模型特征重要性 DataFrame（列：feature / importance），用 viridis 渐变色横向条形图展示，倒序排列使最高重要性特征位于顶部。

**关键代码**：

```python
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
```

**输出**：

![特征重要性](../reports/feature_importance.png)

**流程图**：![plot\_feature\_importance](pic/part3/plot_feature_importance.png)

#### 1.3j `plot_model_performance`

**位置**：`10-林以诺.py:514-534`\
**签名**：`def plot_model_performance(self, y_true, y_pred, save=True)`

**用途**：双子图——左为预测值 vs 真实值散点 + y=x 参考线，右为残差频数直方图 + 零线标记，直观评估预测偏差与误差分布。

**关键代码**：

```python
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

**输出**：

![模型性能](../reports/model_performance.png)

**数学公式**（残差 = 真实值 - 预测值）：

$$e\_i = y\_i - \hat{y}\_i$$

**流程图**：![plot\_model\_performance](pic/part3/plot_model_performance.png)

***

## 2. 模块 B：Web 应用

### 2.1 模块概览

![Web 应用模块概览](pic/part3/part3_module_webapp.png)

**启动流程**：

1. `app.py` 加载 → `loader.load_all()` + `analyzer = BikeShareAnalyzer()`
2. `init_model()` → 加载/训练 joblib RF 模型
3. `init_cache()` → 预生成 12 张 pyecharts 图表 → `CHART_CACHE` 全局 dict
4. 启动 `Flask(debug=True, port=5000)`

**数据流**：

```
浏览器 ← HTML ← render_template → CHART_CACHE[chart_name] → make_* → _chart_meta
                                                                            ↑
                                                               _make_scatter (工厂)
```

### 2.2 启动入口

**位置**：`webapp/app.py:574-575`\
**签名**：全局执行 `init_model(); init_cache()`

**用途**：在 Flask app.run 前预加载模型和图表。

| 步骤                   |    耗时   | 说明                                 |
| :------------------- | :-----: | :--------------------------------- |
| `init_model()`       | \~5-10s | 或从 joblib 瞬时加载，或 RF 重新训练           |
| `init_cache()`       |  \~3-5s | 序列调用 12 个 make\_\* → \_chart\_meta |
| `app.run(port=5000)` |    瞬时   | Flask debug mode                   |

### 2.3 `init_model`

**位置**：`webapp/app.py:51-75`\
**签名**：`def init_model()`

**用途**：加载 joblib 序列化的 RF 模型和 StandardScaler，若文件不存在则重新训练并保存。

**关键代码**：

```python
def init_model():
    global model, scaler                              # 全局变量：模块级 model 和 scaler
    import joblib
    try:
        model = joblib.load(MODEL_PATH)               # 尝试从 joblib 文件加载已保存模型
        scaler = joblib.load(SCALER_PATH)             # 同时加载 StandardScaler
        print(f"Model loaded from {MODEL_PATH}")
    except FileNotFoundError:                          # 文件不存在则重新训练
        print("Training new model...")
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler as SS
        train_df, _, _ = loader.split_time_series(hour_df, 0.8, 0.1)  # 时序切分
        features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                    'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                    'windspeed', 'hr']
        X = train_df[features].values                  # 特征矩阵
        y = train_df['cnt'].values                     # 目标变量
        scaler = SS()                                  # 新建标准化器
        X_s = scaler.fit_transform(X)                  # 拟合标准化参数并转换
        model = RandomForestRegressor(n_estimators=100, random_state=42)  # 固定种子
        model.fit(X_s, y)                              # 训练随机森林
        joblib.dump(model, MODEL_PATH)                 # 保存模型供下次直接加载
        joblib.dump(scaler, SCALER_PATH)               # 保存标准化器
        print(f"Model saved to {MODEL_PATH}")
```

**流程图**：

![init\_model](pic/part3/init_model.png)

### 2.4 `_make_scatter`（散点工厂）

**位置**：`webapp/app.py:77-99`\
**签名**：`def _make_scatter(x_series, y_series, title, x_name, color, chart_id)`

**用途**：采样 + pyecharts Scatter 图表封装。

**关键逻辑**：

1. `pd.DataFrame({'x':..., 'y':...}).sample(n=min(SAMPLE_N, len), random_state=42)` —— 统一采样 800 点
2. `data_pair = [[float(x), float(y)] for ...]` —— 浮点化
3. Scatter chart + `datazoom_opts`（内部 + slider 滑块）

**关键代码**（`webapp/app.py:77-99`）：

```python
def _make_scatter(x_series, y_series, title, x_name, color, chart_id):
    # 对数据采样最多 SAMPLE_N=800 点（防止 pyecharts 渲染卡顿）
    df_sample = pd.DataFrame({'x': x_series, 'y': y_series}).sample(
        n=min(SAMPLE_N, len(x_series)), random_state=42
    )
    # 转换为 pyecharts 所需的 [[x, y], ...] 格式
    data_pair = [[float(r['x']), float(r['y'])] for _, r in df_sample.iterrows()]
    c = (
        Scatter(init_opts=opts.InitOpts(chart_id=chart_id, width="600px", height="340px"))
        .add_xaxis([])                                 # 散点图不需要分类 X 轴
        .add_yaxis(x_name, data_pair,
                   symbol_size=5,
                   itemstyle_opts=opts.ItemStyleOpts(color=color, opacity=0.5))
        .set_global_opts(
            title_opts=opts.TitleOpts(title=title, pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name=x_name, type_="value"),
            yaxis_opts=opts.AxisOpts(name="租赁量"),
            legend_opts=opts.LegendOpts(is_show=False),
            datazoom_opts=[opts.DataZoomOpts(type_="inside"),    # 鼠标滚动缩放
                           opts.DataZoomOpts(type_="slider")],   # 底部滑块缩放
        )
    )
    return _chart_meta(c)                              # 返回 {id, width, height, options}
```

**调用方**：`make_weather_scatter()` 和 `make_hum_scatter()`。

### 2.5 10 个 `make_*` 图表工厂

|  #  | 函数                                |     图表类型     | 输入数据                       | 特点                              |                          流程图                         |
| :-: | :-------------------------------- | :----------: | :------------------------- | :------------------------------ | :--------------------------------------------------: |
|  1  | `make_heatmap`                    |    HeatMap   | hour\_df pivot(weekday×hr) | 880×440, max=500                |           [png](pic/part3/make_heatmap.png)          |
|  2  | `make_hourly_line`                |     Line     | groupby('hr') 三线           | casual/registered/total, smooth |         [png](pic/part3/make_hourly_line.png)        |
|  3  | `make_season_trend`               |      Bar     | day\_df groupby('season')  | **JS 注入** 4 色 + barWidth=60     |        [png](pic/part3/make_season_trend.png)        |
|  4  | `make_user_pie`                   |      Pie     | sum(casual)/sum(reg)       | 环形饼图, `{b}: {d}%`               |          [png](pic/part3/make_user_pie.png)          |
|  5  | `make_year_bar`                   |   Bar+Line   | groupby('yr') sum/mean     | **双 Y 轴** 柱+线                   |          [png](pic/part3/make_year_bar.png)          |
|  6  | `make_weather_box`                |    Boxplot   | 4 类 weathersit 采样 800      | `prepare_data()`                |         [png](pic/part3/make_weather_box.png)        |
|  7  | `make_model_bar`                  |   Bar+Line   | 硬编码 4 模型实测值                | **双 Y 轴** RMSE+R²               |          [png](pic/part3/make_model_bar.png)         |
|  8  | `make_feature_bar`                |      Bar     | 硬编码 12 特征重要性               | **JS 12 色渐变** + 百分比标签           |         [png](pic/part3/make_feature_bar.png)        |
|  9  | `make_feature_compare_bar`        |      Bar     | 硬编码 10 特征双模型               | 蓝(基础) vs 绿(增强)                  |     [png](pic/part3/make_feature_compare_bar.png)    |
|  10 | `make_prediction_compare_scatter` | Scatter+Line | **实时计算** RF+Kalman         | 100 采样 + **注入 y=x 线**           | [png](pic/part3/make_prediction_compare_scatter.png) |

#### 2.5a `make_feature_bar`（最复杂的 pyecharts 图）

**位置**：`webapp/app.py:305-342`\
**签名**：`def make_feature_bar()`

**用途**：硬编码 12 个特征重要性数值，pyecharts 横向柱状图 + JS 12 色渐变 + 百分比格式化标签。

**关键代码**：

```python
def make_feature_bar():
    # 硬编码 12 个特征的名称与重要性（来自之前训练的 RF 模型）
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
                       formatter=JsCode(                   # JS 代码：将 0.6059 格式化为 "60.6%"
                           "function(p){return (p.value*100).toFixed(1)+'%';}")),
                   itemstyle_opts=opts.ItemStyleOpts(
                       color="function(p){"                # JS 函数：12 色循环着色
                             "var c=['#5E6AD2','#6366F1','#4F46E5','#818CF8',"
                             "'#A78BFA','#C4B5FD','#DDD6FE','#EDE9FE',"
                             "'#93C5FD','#60A5FA','#3B82F6','#2563EB'];"
                             "return c[p.dataIndex];}"))
        .reversal_axis()                                   # 横向排列，重要性最高的在最上
        .set_global_opts(
            title_opts=opts.TitleOpts(title="特征重要性排序", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name="重要性", max_=0.7,
                                     axislabel_opts=opts.LabelOpts(font_size=11)),
            yaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(font_size=11, margin=8)),
            tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
            legend_opts=opts.LegendOpts(is_show=False),
        )
    )
    meta = _chart_meta(c)                                  # 获取序列化后的 chart 元信息
    opts_dict = json.loads(meta['options'])                # 反序列化微调 grid 布局
    opts_dict['grid'] = {'left': '22%', 'right': '12%', 'top': '10%', 'bottom': '10%'}
    meta['options'] = json.dumps(opts_dict)                # 重新序列化
    return meta
```

**流程图**：

![make\_feature\_bar](pic/part3/make_feature_bar.png)

关键技巧：`reversal_axis()` 横排 + `JsCode` 百分比标签 + `json.dumps` 注入 `grid` 微调边框。

#### 2.5b `make_prediction_compare_scatter`（唯一实时计算）

**位置**：`webapp/app.py:390-464`\
**签名**：`def make_prediction_compare_scatter()`

**用途**：实时运行完整 RF+Kalman 增强流水线，pyecharts 散点图对比基础模型 vs 增强模型预测，注入 y=x 虚线参考线。

**关键代码**：

```python
def make_prediction_compare_scatter():
    global model, scaler
    if model is None or scaler is None:                # 确保模型已加载
        init_model()
    # 按日期+小时排序（卡尔曼要求时序有序）
    sorted_hour_df = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)
    train_df, _, test_df = loader.split_time_series(sorted_hour_df, 0.8, 0.1)
    # 基础模型预测（12 个原始特征）
    base_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                    'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'hr']
    X_test_base = test_df[base_features].values
    X_test_base_scaled = scaler.transform(X_test_base)  # 标准化
    y_test = test_df['cnt'].values
    y_pred_base = model.predict(X_test_base_scaled)     # 基础 RF 预测
    # 卡尔曼滤波提取趋势特征
    kf = KalmanFilter1D(process_variance=1e-5, measurement_variance=0.5**2)
    train_df_kalman = train_df.copy()
    test_df_kalman = test_df.copy()
    train_trend = kf.filter_batch(train_df_kalman['cnt'].values.astype(float))
    train_df_kalman['cnt_kalman_trend'] = train_trend    # 训练集趋势列
    test_trend = kf.filter_batch(test_df_kalman['cnt'].values.astype(float))
    test_df_kalman['cnt_kalman_trend'] = test_trend      # 测试集趋势列
    # 增强模型：13 特征（基础 + cnt_kalman_trend）
    kalman_features = base_features + ['cnt_kalman_trend']
    X_train_kalman = train_df_kalman[kalman_features].values
    X_test_kalman = test_df_kalman[kalman_features].values
    y_train_kalman = train_df_kalman['cnt'].values
    kalman_model = RandomForestRegressor(n_estimators=100, random_state=42)
    kalman_model.fit(X_train_kalman, y_train_kalman)
    y_pred_kalman = kalman_model.predict(X_test_kalman)  # 增强模型预测
    # 采样 100 个点用于散点图显示
    sample_idx = np.random.RandomState(42).choice(len(y_test), size=min(100, len(y_test)), replace=False)
    data_base = [[float(y_test[i]), float(y_pred_base[i])] for i in sample_idx]
    data_kalman = [[float(y_test[i]), float(y_pred_kalman[i])] for i in sample_idx]
    max_val = float(max(y_test.max(), y_pred_base.max(), y_pred_kalman.max()))
    min_val = float(min(y_test.min(), y_pred_base.min(), y_pred_kalman.min()))
    scatter = (
        Scatter(init_opts=opts.InitOpts(chart_id="scatter_pred_compare", width="500px", height="380px"))
        .add_xaxis([])
        .add_yaxis("基础模型", data_base, symbol_size=5,    # 蓝色散点
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2", opacity=0.6),
                   label_opts=opts.LabelOpts(is_show=False))  # 默认不显示数值，保持图表干净
        .add_yaxis("增强模型", data_kalman, symbol_size=5,  # 绿色散点
                   itemstyle_opts=opts.ItemStyleOpts(color="#0EA95B", opacity=0.6),
                   label_opts=opts.LabelOpts(is_show=False))  # 同上
        .set_global_opts(
            title_opts=opts.TitleOpts(title="预测值 vs 真实值 (采样100点)", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name="真实值", type_="value", min_=min_val, max_=max_val),
            yaxis_opts=opts.AxisOpts(name="预测值", type_="value", min_=min_val, max_=max_val),
            legend_opts=opts.LegendOpts(pos_bottom="3%"),
            # 悬浮后才显示：系列名(颜色区分模型) + 真实值 + 预测值，{c0}=真实值, {c1}=预测值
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
    # 在序列化后的 series 中追加 y=x 红色虚线（完美预测参考线）
    opts_dict['series'].append({
        'name': '完美预测', 'type': 'line',
        'data': [[min_val, min_val], [max_val, max_val]],
        'symbol': 'none',
        'lineStyle': {'color': '#E5484D', 'width': 2, 'type': 'dashed'}
    })
    meta['options'] = json.dumps(opts_dict)
    return meta
```

**流程图**：

![make\_prediction\_compare\_scatter](pic/part3/make_prediction_compare_scatter.png)

**特殊注入**：序列化后追加 `series.push('完美预测', type:'line', y=x)` 红色虚线。

#### 2.5c `make_season_trend`（唯一 JS 颜色注入）

**位置**：`webapp/app.py:162-190`\
**签名**：`def make_season_trend()`

**用途**：按四季分组计算日均租赁量，柱状图 + 反序列化注入 JS 颜色函数实现每根柱子独立着色。

**关键代码**：

```python
def make_season_trend():
    season_map = {1: '春季', 2: '夏季', 3: '秋季', 4: '冬季'}
    daily = day_df.copy()                               # 复制 day 级数据
    daily['season_name'] = daily['season'].map(season_map)  # 数字 → 中文季节名
    seasonal = daily.groupby('season_name')['cnt'].mean().round(0)  # 四季均值
    orders = ['春季', '夏季', '秋季', '冬季']                   # 强制排序（防止 pandas 随机序）
    vals = [float(seasonal[s]) for s in orders]
    colors = ["#A7F3D0", "#FDE68A", "#FCA5A5", "#93C5FD"]  # 春绿/夏黄/秋红/冬蓝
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
    meta = _chart_meta(c)                                # 先获取标准序列化
    opts_dict = json.loads(meta['options'])               # 反序列化修改
    if 'series' in opts_dict and opts_dict['series']:
        # 注入 JS 颜色函数 —— 每根柱子取 colors 数组中对应位置的颜色
        opts_dict['series'][0]['itemStyle'] = {
            'color': 'function(params) { return ["#A7F3D0","#FDE68A","#FCA5A5","#93C5FD"][params.dataIndex]; }'
        }
        opts_dict['series'][0]['barWidth'] = 60            # 柱宽 60px
    meta['options'] = json.dumps(opts_dict)                # 重新序列化
    return meta
```

**流程图**：

![make\_season\_trend](pic/part3/make_season_trend.png)

#### 2.5d `make_heatmap`

**位置**：`webapp/app.py:102-130`\
**签名**：`def make_heatmap()`

**用途**：用 `pivot_table` 生成 weekday × hr 租赁量矩阵，pyecharts HeatMap 展示一周各天×各小时的热力分布。

**关键代码**：

```python
def make_heatmap():
    # 数据透视：行 = 星期 (0-6)，列 = 小时 (0-23)，值 = cnt 均值
    pivot = hour_df.pivot_table(
        values='cnt', index='weekday', columns='hr', aggfunc='mean'
    ).fillna(0).round(0)
    weekdays = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']
    x_labels = [f"{h}:00" for h in range(24)]           # X 轴标签 "0:00"~"23:00"
    data = []
    for wi in range(7):                                  # 遍历所有单元格
        for h in range(24):
            v = float(pivot.loc[wi, h]) if wi in pivot.index and h in pivot.columns else 0
            data.append([h, wi, v])                      # HeatMap 格式：[x, y, value]
    c = (
        HeatMap(init_opts=opts.InitOpts(chart_id="heatmap_main", width="880px", height="440px"))
        .add_xaxis(x_labels)
        .add_yaxis("租赁量", weekdays, data,
                   label_opts=opts.LabelOpts(is_show=True, position="inside", font_size=9))
        .set_global_opts(
            title_opts=opts.TitleOpts(title="小时-星期需求热力图 (hover查看详情)", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=14)),
            visualmap_opts=opts.VisualMapOpts(min_=0, max_=500, orient="horizontal",
                                              pos_bottom="0%", pos_left="center"),
            xaxis_opts=opts.AxisOpts(name="小时", axislabel_opts=opts.LabelOpts(font_size=10, margin=8)),
            yaxis_opts=opts.AxisOpts(name="星期", axislabel_opts=opts.LabelOpts(font_size=10, margin=8)),
            legend_opts=opts.LegendOpts(orient="vertical", pos_right="0%", pos_top="0%", item_gap=10),
        )
    )
    return _chart_meta(c)
```

**流程图**：![make\_heatmap](pic/part3/make_heatmap.png)

#### 2.5e `make_hourly_line`

**位置**：`webapp/app.py:133-159`\
**签名**：`def make_hourly_line()`

**用途**：按小时分组聚合 casual/registered/total 三线折线图，展示用户类型随小时的分布模式。

**关键代码**：

```python
def make_hourly_line():
    # 按小时聚合三类用户的均值
    hourly = hour_df.groupby('hr').agg(
        casual=('casual', 'mean'), registered=('registered', 'mean'),
        total=('cnt', 'mean')
    ).round(0)
    hrs = [f"{h}:00" for h in range(24)]                 # 24 小时标签
    c = (
        Line(init_opts=opts.InitOpts(chart_id="line_hourly", width="720px", height="380px"))
        .add_xaxis(hrs)
        .add_yaxis("临时用户", hourly['casual'].tolist(),   # 临时用户：蓝色平滑线
                   is_smooth=True, linestyle_opts=opts.LineStyleOpts(width=2),
                   areastyle_opts=opts.AreaStyleOpts(opacity=0.06))
        .add_yaxis("注册用户", hourly['registered'].tolist(),  # 注册用户：绿色平滑线
                   is_smooth=True, linestyle_opts=opts.LineStyleOpts(width=2),
                   areastyle_opts=opts.AreaStyleOpts(opacity=0.06))
        .add_yaxis("总量", hourly['total'].tolist(),          # 总量：粗线无填充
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
```

**流程图**：![make\_hourly\_line](pic/part3/make_hourly_line.png)

#### 2.5f `make_user_pie`

**位置**：`webapp/app.py:193-207`\
**签名**：`def make_user_pie()`

**用途**：环形饼图展示临时用户 vs 注册用户的租赁总量占比，百分比格式化标签。

**关键代码**：

```python
def make_user_pie():
    casual_t = float(hour_df['casual'].sum())            # 临时用户租赁总量
    reg_t = float(hour_df['registered'].sum())           # 注册用户租赁总量
    c = (
        Pie(init_opts=opts.InitOpts(chart_id="pie_user", width="550px", height="380px"))
        .add("", [("临时用户", casual_t), ("注册用户", reg_t)],
             radius=["40%", "72%"],                       # 环形饼图（内径 40%，外径 72%）
             label_opts=opts.LabelOpts(formatter="{b}: {d}%", font_size=12))  # 显示 "类型: 百分比"
        .set_global_opts(
            title_opts=opts.TitleOpts(title="用户类型占比", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            legend_opts=opts.LegendOpts(pos_bottom="3%"),
        )
    )
    return _chart_meta(c)
```

**流程图**：![make\_user\_pie](pic/part3/make_user_pie.png)

#### 2.5g `make_year_bar`

**位置**：`webapp/app.py:210-237`\
**签名**：`def make_year_bar()`

**用途**：双 Y 轴柱+线图——左 Y 轴柱状图表示年总租赁量（万次），右 Y 轴折线表示日均租赁量，对比 2011 vs 2012。

**关键代码**：

```python
def make_year_bar():
    yr_stats = hour_df.groupby('yr')['cnt'].agg(['sum', 'mean']).round(0)  # 年聚合
    categories = ['2011', '2012']
    totals = [float(yr_stats.loc[0, 'sum']) / 10000, float(yr_stats.loc[1, 'sum']) / 10000]  # 万次
    avgs = [float(yr_stats.loc[0, 'mean']), float(yr_stats.loc[1, 'mean'])]                  # 日均
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_year", width="550px", height="380px"))
        .add_xaxis(categories)
        .add_yaxis("总租赁量(万次)", totals,               # 柱状图：左 Y 轴
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2"))
        .extend_axis(yaxis=opts.AxisOpts(name="日均", position="right"))  # 追加右 Y 轴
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
        .add_yaxis("日均", avgs, yaxis_index=1,           # yaxis_index=1 → 绑定右 Y 轴
                   linestyle_opts=opts.LineStyleOpts(width=3, color="#E5484D"),
                   symbol="circle", symbol_size=10)
    )
    c.overlap(line)                                      # 折线叠加到柱状图上
    return _chart_meta(c)
```

**流程图**：![make\_year\_bar](pic/part3/make_year_bar.png)

#### 2.5h `make_weather_box`

**位置**：`webapp/app.py:252-273`\
**签名**：`def make_weather_box()`

**用途**：按 4 种天气状况分组，对每组采样 800 点绘制箱线图，展示不同天气下租赁量的分布差异。

**关键代码**：

```python
def make_weather_box():
    weather_names = {1: '晴朗', 2: '薄雾/多云', 3: '小雪/小雨', 4: '大雨/冰雹'}
    box_data = {}
    for ws_id in [1, 2, 3, 4]:                            # 遍历 4 种天气类型
        df_sub = hour_df[hour_df['weathersit'] == ws_id]  # 筛选该类型所有样本
        sample_n = min(800, len(df_sub))                   # 每组最多采样 800 点
        vals = df_sub['cnt'].sample(n=sample_n, random_state=42).tolist()
        box_data[weather_names[ws_id]] = vals              # {天气名: [租赁量列表]}
    boxplot = Boxplot(init_opts=opts.InitOpts(chart_id="box_weather", width="700px", height="400px"))
    c = (
        boxplot
        .add_xaxis(list(box_data.keys()))
        .add_yaxis("", boxplot.prepare_data([box_data[k] for k in box_data.keys()]))  # 自动计算 5 数概括
        .set_global_opts(
            title_opts=opts.TitleOpts(title="天气状况-租赁量分布", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            yaxis_opts=opts.AxisOpts(name="租赁量"),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
        )
    )
    return _chart_meta(c)
```

**流程图**：![make\_weather\_box](pic/part3/make_weather_box.png)

**箱线图解读方法**：
```
• 箱子 = Q1~Q3（25%~75% 分位），箱高 = IQR（四分位距）
• 中线 = Q2（中位数，50% 分位）= 典型租赁量
• 须线：延伸至 1.5×IQR 范围内的最远点（上须 = Q3+1.5IQR，下须 = Q1−1.5IQR，截断到数据边界）
• 圆点：异常值（outliers），超出须线范围的极端值
```

**各天气实际参数**（采样 800 点/组，random_state=42）：

| 天气类型 | 样本数 | Q1 | Q2(中位数) | Q3 | IQR | 须线下沿 | 须线上沿 | 异常点数 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ① 晴朗/少云 | 800 | 48 | **164** | 304 | 256 | 1 | 688 | 24 |
| ② 薄雾/多云 | 800 | 34 | **120** | 268 | 234 | 1 | 619 | 14 |
| ③ 小雪/小雨 | 800 | 20 | **63** | 159 | 139 | 1 | 368 | 53 |
| ④ 大雨/冰雹 | **3** | 30 | **36** | 100 | 70 | 23 | 164 | 0 |

**关键发现**：晴朗→薄雾→小雪/雨，中位数递减（164→120→63），离散度同步收窄（IQR 256→234→139）；大雨样本仅 3 条，阴雨天气租赁量为晴朗的 22~38%。

#### 2.5i `make_model_bar`

**位置**：`webapp/app.py:276-302`\
**签名**：`def make_model_bar()`

**用途**：双 Y 轴柱+线图——左 Y 轴柱状图表示 4 个模型的 RMSE，右 Y 轴折线表示 R²，硬编码 4 组实测性能对比值。

**关键代码**：

```python
def make_model_bar():
    models = ['RF', 'RF+Kalman', 'Gradient\nBoosting', 'Linear\nRegression']  # 4 个模型名
    rmse = [72.05, 53.32, 99.26, 159.17]                # 硬编码 RMSE 实测值
    r2 = [0.8529, 0.9195, 0.7209, 0.2822]                # 硬编码 R² 实测值
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_model", width="550px", height="420px"))
        .add_xaxis(models)
        .add_yaxis("RMSE", rmse,                          # 柱状图：左 Y 轴 RMSE
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2"))
        .extend_axis(yaxis=opts.AxisOpts(name="R²", position="right", min_=0, max_=1))  # 右 Y 轴 R²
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
        .add_yaxis("R²", r2, yaxis_index=1,              # 折线：绑定右 Y 轴
                   linestyle_opts=opts.LineStyleOpts(width=3, color="#E5484D"),
                   symbol="circle", symbol_size=10)
    )
    c.overlap(line)                                       # 柱+线叠加
    return _chart_meta(c)
```

**流程图**：![make\_model\_bar](pic/part3/make_model_bar.png)

**数学公式**（模型对比指标）：

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum\_{i=1}^n (y\_i - \hat{y}\_i)^2}$$
$$R^2 = 1 - \frac{\sum\_i (y\_i - \hat{y}\_i)^2}{\sum\_i (y\_i - \bar{y})^2}$$

#### 2.5j `make_feature_compare_bar`

**位置**：`webapp/app.py:345-388`\
**签名**：`def make_feature_compare_bar()`

**用途**：横向分组柱状图对比基础模型 vs 增强模型（含 Kalman 趋势特征）的特征重要性，硬编码 10 个特征的双模型实测值。

**关键代码**：

```python
def make_feature_compare_bar():
    # 10 个特征（含 cnt_kalman_trend），硬编码基础模型与增强模型的重要性
    features = ['hr', 'cnt_kalman_trend', 'workingday', 'weathersit', 'hum',
                'weekday', 'atemp', 'temp', 'windspeed', 'mnth']
    base_importance = [0.6059, 0, 0.0572, 0.0192, 0.0278,                    # 基础模型重要性
                       0.0131, 0.0860, 0.0816, 0.0110, 0.0139]
    enhanced_importance = [0.5350, 0.3046, 0.0987, 0.0111, 0.0105,            # 增强模型重要性
                           0.0090, 0.0088, 0.0068, 0.0059, 0.0044]
    c = (
        Bar(init_opts=opts.InitOpts(chart_id="bar_feature_compare", width="650px", height="460px"))
        .add_xaxis(features)
        .add_yaxis("基础模型", base_importance,              # 蓝色柱：基础 RF
                   label_opts=opts.LabelOpts(
                       is_show=True, position="right",
                       formatter=JsCode(
                           "function(p){return p.value>0?(p.value*100).toFixed(1)+'%':'';}")),
                   itemstyle_opts=opts.ItemStyleOpts(color="#5E6AD2"))
        .add_yaxis("增强模型", enhanced_importance,          # 绿色柱：RF+Kalman
                   label_opts=opts.LabelOpts(
                       is_show=True, position="right",
                       formatter=JsCode(
                           "function(p){return (p.value*100).toFixed(1)+'%';}")),
                   itemstyle_opts=opts.ItemStyleOpts(color="#0EA95B"))
        .reversal_axis()                                   # 横向排列
        .set_global_opts(
            title_opts=opts.TitleOpts(title="特征重要性对比", pos_left="center",
                                      title_textstyle_opts=opts.TextStyleOpts(font_size=13)),
            xaxis_opts=opts.AxisOpts(name="重要性", max_=0.7,
                                     axislabel_opts=opts.LabelOpts(font_size=11)),
            yaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(font_size=11, margin=8)),
            tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
            legend_opts=opts.LegendOpts(pos_bottom="0%"),
        )
    )
    meta = _chart_meta(c)
    opts_dict = json.loads(meta['options'])                # 反序列化微调 grid
    opts_dict['grid'] = {'left': '22%', 'right': '12%', 'top': '10%', 'bottom': '10%'}
    meta['options'] = json.dumps(opts_dict)                # 重新序列化
    return meta
```

**流程图**：![make\_feature\_compare\_bar](pic/part3/make_feature_compare_bar.png)

### 2.6 `generate_prediction_residual_plot_base64`

**位置**：`webapp/app.py:501-571`\
**签名**：`def generate_prediction_residual_plot_base64()`

**用途**：生成 matplotlib 双图 → base64 编码 → 响应返回（`/model_comparison_plot` 路由使用）。

**逻辑**（与 `make_prediction_compare_scatter` 几乎相同的模型计算）：

1. 若 model/scaler 未加载则 `init_model()`
2. 排序 → 划分 → 基础预测
3. KalmanFilter1D(1e-5, 0.5²) → 批量滤波 → 增强模型训练+预测
4. matplotlib 双图：
   - 左：散点（蓝基础 + 绿增强 + 红虚参考线）
   - 右：双直方图（残差分布，密度归一化）
5. `BytesIO` → `savefig` → `base64.b64encode`

**关键代码**（`webapp/app.py:501-571`）：

```python
def generate_prediction_residual_plot_base64():
    global model, scaler
    if model is None or scaler is None:                # 确保模型已加载
        init_model()
    sorted_hour_df = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)  # 时序有序化
    train_df, val_df, test_df = loader.split_time_series(sorted_hour_df, 0.8, 0.1)
    # 基础模型预测
    base_features = ['season', 'yr', 'mnth', 'holiday', 'weekday',
                     'workingday', 'weathersit', 'temp', 'atemp', 'hum',
                     'windspeed', 'hr']
    X_test_base = test_df[base_features].values
    X_test_base_scaled = scaler.transform(X_test_base)
    y_test = test_df['cnt'].values
    y_pred_base = model.predict(X_test_base_scaled)
    # 卡尔曼滤波 → 增强模型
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
    # matplotlib 双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # 左：散点图（基础蓝 + 增强绿 + 红色 y=x）
    ax1.scatter(y_test, y_pred_base, alpha=0.5, label='Base Model', s=10)
    ax1.scatter(y_test, y_pred_kalman, alpha=0.5, label='Kalman Enhanced', s=10)
    max_val = max(y_test.max(), y_pred_base.max(), y_pred_kalman.max())
    min_val = min(y_test.min(), y_pred_base.min(), y_pred_kalman.min())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    ax1.set_xlabel('True Values'); ax1.set_ylabel('Predicted Values')
    ax1.set_title('Prediction vs True Values'); ax1.legend(); ax1.grid(True, alpha=0.3)
    # 右：残差分布直方图（密度归一化）
    residuals_base = y_test - y_pred_base
    residuals_kalman = y_test - y_pred_kalman
    ax2.hist(residuals_base, bins=30, alpha=0.7, label='Base Model', density=True)
    ax2.hist(residuals_kalman, bins=30, alpha=0.7, label='Kalman Enhanced', density=True)
    ax2.set_xlabel('Residuals (True - Predicted)'); ax2.set_ylabel('Density')
    ax2.set_title('Residual Distribution'); ax2.legend(); ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    # 编码为 base64 PNG
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)                                       # 关闭 figure 释放内存
    return img_base64                                    # 返回 base64 字符串
```

**流程图**：

![generate\_prediction\_residual\_plot\_base64](pic/part3/generate_prediction_residual_plot_base64.png)

### 2.7 `api_predict`

**位置**：`webapp/app.py:652-666`\
**签名**：`@app.route('/api/predict', methods=['POST']) def api_predict()`

**用途**：接收 POST JSON → scaler.transform → model.predict → 返回整数预测。

**请求示例**：

```json
{
  "season": 1, "yr": 0, "mnth": 6, "holiday": 0,
  "weekday": 3, "workingday": 1, "weathersit": 1,
  "temp": 0.34, "atemp": 0.32, "hum": 0.63,
  "windspeed": 0.18, "hr": 17
}
```

**响应示例**：

```json
{"prediction": 367, "status": "ok"}
```

**异常**：np.isnan → 400, 其他异常 → 400

**注意**：`scaler` 和 `model` 是模块级全局变量，由 `init_model()` 初始化。

**关键代码**（`webapp/app.py:652-666`）：

```python
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()                           # 解析 POST JSON 请求体
    features = ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday',
                'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'hr']
    try:
        row = [data.get(f, 0) for f in features]       # 提取 12 个特征值（缺省填 0）
        row_scaled = scaler.transform([row])            # 标准化
        pred = model.predict(row_scaled)[0]             # 模型推理
        if np.isnan(pred):                              # NaN 保护
            return jsonify({"prediction": None, "status": "error", "message": "预测结果为无效值"}), 400
        pred_int = max(0, int(round(pred)))             # 取整并截断到非负
        return jsonify({"prediction": pred_int, "status": "ok"})
    except Exception as e:                              # 所有异常统一返回 400
        return jsonify({"prediction": None, "status": "error", "message": str(e)}), 400
```

**流程图**：

![api\_predict](pic/part3/api_predict.png)

### 2.8 `init_cache`

**位置**：`webapp/app.py:481-498`\
**签名**：`def init_cache()`

**用途**：一次性预生成 12 张图表写入 `CHART_CACHE` 字典。

```python
CHART_CACHE = {
    'heatmap': ..., 'hourly': ..., 'season': ..., 'pie': ..., 'year': ...,
    'weather_temp': ..., 'weather_hum': ..., 'weather_box': ..., 'model_bar': ...,
    'feature_bar': ..., 'feature_compare': ..., 'pred_compare': ...,
}
```

### 2.9 10 个 Flask 路由（速览）

| 路由                       | 模板                 | 使用的图表                                                           |
| :----------------------- | :----------------- | :-------------------------------------------------------------- |
| `/` + `/overview`        | `overview.html`    | season, year                                                    |
| `/time`                  | `time.html`        | heatmap, hourly                                                 |
| `/weather`               | `weather.html`     | weather\_temp, weather\_hum, weather\_box                       |
| `/user_season`           | `user_season.html` | season, pie                                                     |
| `/compare`               | `compare.html`     | model\_bar, feature\_bar, feature\_compare, pred\_compare       |
| `/predict`               | `predict.html`     | —                                                               |
| `/report`                | `report.html`      | —                                                               |
| `/model_comparison_plot` | —                  | 返回 base64 PNG (通过 generate\_prediction\_residual\_plot\_base64) |
| `/reports/<filename>`    | —                  | 静态文件服务                                                          |
| `/api/predict`           | POST JSON          | 实时推理                                                            |

所有 `make_*` 在 `init_cache()` 时已执行完毕，路由层仅从 `CHART_CACHE` 读数据。

### 2.10 `kpi_data`

**位置**：`webapp/app.py:467-478`\
**签名**：`def kpi_data()`

**用途**：4 个 KPI 字符串（总租赁量 / 注册占比 / 年同比增长 / 模型 R²）。

```python
{
    'total': '329.3万',       # hour_df.cnt.sum() / 10000
    'reg_pct': '81.2%',      # registred.sum() / total * 100
    'growth': '+62.7%',       # (yr1_avg - yr0_avg) / yr0_avg
    'r2': '0.9195'            # 硬编码（RF+Kalman 最优值）
}
```

***

## 3. Part 3 完整流程图索引

### 3.1 模块概览（2 张）

|  #  |       类型      | 文件                                                                     |
| :-: | :-----------: | :--------------------------------------------------------------------- |
|  M4 | Visualizer 模块 | [part3\_module\_visualizer.png](pic/part3/part3_module_visualizer.png) |
|  M5 |    Web 应用模块   | [part3\_module\_webapp.png](pic/part3/part3_module_webapp.png)         |

### 3.2 函数级（25 张）

|  #  | 函数                                         | 文件                                                                                                         |
| :-: | :----------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| F17 | `setup_chinese_font`                       | [setup\_chinese\_font.png](pic/part3/setup_chinese_font.png)                                               |
| F18 | `plot_hourly_pattern`                      | [plot\_hourly\_pattern.png](pic/part3/plot_hourly_pattern.png)                                             |
| F19 | `plot_daily_pattern`                       | [plot\_daily\_pattern.png](pic/part3/plot_daily_pattern.png)                                               |
| F20 | `plot_seasonal_pattern`                    | [plot\_seasonal\_pattern.png](pic/part3/plot_seasonal_pattern.png)                                         |
| F21 | `plot_weather_impact`                      | [plot\_weather\_impact.png](pic/part3/plot_weather_impact.png)                                             |
| F22 | `plot_user_type_comparison`                | [plot\_user\_type\_comparison.png](pic/part3/plot_user_type_comparison.png)                                |
| F23 | `plot_trend`                               | [plot\_trend.png](pic/part3/plot_trend.png)                                                                |
| F24 | `plot_hour_weekday_heatmap`                | [plot\_hour\_weekday\_heatmap.png](pic/part3/plot_hour_weekday_heatmap.png)                                |
| F25 | `plot_correlation_heatmap`                 | [plot\_correlation\_heatmap.png](pic/part3/plot_correlation_heatmap.png)                                   |
| F26 | `plot_feature_importance`                  | [plot\_feature\_importance.png](pic/part3/plot_feature_importance.png)                                     |
| F27 | `plot_model_performance`                   | [plot\_model\_performance.png](pic/part3/plot_model_performance.png)                                       |
| F28 | `init_model`                               | [init\_model.png](pic/part3/init_model.png)                                                                |
| F29 | `_make_scatter`                            | [\_make\_scatter.png](pic/part3/_make_scatter.png)                                                         |
| F30 | `make_heatmap`                             | [make\_heatmap.png](pic/part3/make_heatmap.png)                                                            |
| F31 | `make_hourly_line`                         | [make\_hourly\_line.png](pic/part3/make_hourly_line.png)                                                   |
| F32 | `make_season_trend`                        | [make\_season\_trend.png](pic/part3/make_season_trend.png)                                                 |
| F33 | `make_user_pie`                            | [make\_user\_pie.png](pic/part3/make_user_pie.png)                                                         |
| F34 | `make_year_bar`                            | [make\_year\_bar.png](pic/part3/make_year_bar.png)                                                         |
| F35 | `make_weather_box`                         | [make\_weather\_box.png](pic/part3/make_weather_box.png)                                                   |
| F36 | `make_model_bar`                           | [make\_model\_bar.png](pic/part3/make_model_bar.png)                                                       |
| F37 | `make_feature_bar`                         | [make\_feature\_bar.png](pic/part3/make_feature_bar.png)                                                   |
| F38 | `make_feature_compare_bar`                 | [make\_feature\_compare\_bar.png](pic/part3/make_feature_compare_bar.png)                                  |
| F39 | `make_prediction_compare_scatter`          | [make\_prediction\_compare\_scatter.png](pic/part3/make_prediction_compare_scatter.png)                    |
| F40 | `generate_prediction_residual_plot_base64` | [generate\_prediction\_residual\_plot\_base64.png](pic/part3/generate_prediction_residual_plot_base64.png) |
| F41 | `api_predict`                              | [api\_predict.png](pic/part3/api_predict.png)                                                              |

### 3.3 跳过的函数清单

| 函数                                | 位置               | 原因                            |
| :-------------------------------- | :--------------- | :---------------------------- |
| `BikeShareVisualizer.__init__`    | `vis.py:27-29`   | 3 行建目录                        |
| `BikeShareVisualizer.save_figure` | `vis.py:30-36`   | 6 行 tight\_layout + savefig   |
| `_chart_meta`                     | `app.py:42-48`   | 1 行字典构造                       |
| `init_cache`                      | `app.py:481-498` | 13 行函数调用列表                    |
| `kpi_data`                        | `app.py:467-478` | 4 行算术 + dict                  |
| 10 个 Flask 路由                     | `app.py:578-670` | 1-3 行 render\_template 或 JSON |
| `make_weather_scatter`            | `app.py:240-243` | 3 行调用 `_make_scatter`         |
| `make_hum_scatter`                | `app.py:246-249` | 3 行调用 `_make_scatter`         |
| `serve_report`                    | `app.py:578-580` | 1 行 `send_from_directory`     |

## 4. 注意事项

- **`setup_chinese_font`** **被每个** **`plot_*`** **重复调用** —— 每次添加字体文件是幂等的，无性能开销，但冗余设计
- **`make_model_bar`** **/** **`make_feature_bar`** **/** **`make_feature_compare_bar`** **大量硬编码数值** —— 如果模型重新训练，这些图不会自动更新
- **`CHART_CACHE`** **只在启动时计算一次** —— 运行时不会刷新，适合演示不适合生产
- **`model_comparison_plot`** **路由每次请求都实时计算 RF+Kalman** —— 存在性能风险（\~200ms/次）
- **make\_prediction\_compare\_scatter 与 generate\_prediction\_residual\_plot\_base64 代码高度重复** —— 前者 pyecharts 后者 matplotlib，但 RF+Kalman 计算逻辑完全一致 —— 未共用是重构机会
- **Web 应用目前无模板文件**（`render_template` 调用的 `.html` 文件未包含在仓库中）

## 5. 运行结果

### 5.1 静态图片

运行 `python 10-林以诺.py` 后，所有 matplotlib 图表输出至 `notebooks/reports/`：

| 图表 | 文件 |
|:---|:---|
| 小时模式 | `notebooks/reports/hourly_pattern.png` |
| 日模式 | `notebooks/reports/daily_pattern.png` |
| 季节模式 | `notebooks/reports/seasonal_pattern.png` |
| 天气影响 | `notebooks/reports/weather_impact.png` |
| 用户类型对比 | `notebooks/reports/user_type_comparison.png` |
| 时间趋势 | `notebooks/reports/time_trend.png` |
| 小时-星期热力图 | `notebooks/reports/hour_weekday_heatmap.png` |
| 相关性热力图 | `notebooks/reports/correlation_heatmap.png` |
| 特征重要性 | `notebooks/reports/feature_importance.png` |
| 特征重要性对比 | `notebooks/reports/feature_importance_compare.png` |
| 模型性能 | `notebooks/reports/model_performance.png` |
| 预测散点对比 | `notebooks/reports/prediction_scatter_compare.png` |

### 5.2 Web 截图

以下为 Web 仪表盘页面的运行截图，请自行粘贴：

- **总览页**（`/overview`）：【此处粘贴截图】
- **时间分析页**（`/time`）：【此处粘贴截图】
- **天气影响页**（`/weather`）：【此处粘贴截图】
- **用户与季节页**（`/user_season`）：【此处粘贴截图】
- **模型对比页**（`/compare`）：【此处粘贴截图】
- **实时预测页**（`/predict`）：【此处粘贴截图】
- **分析报告页**（`/report`）：【此处粘贴截图】


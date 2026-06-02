import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
import os

_font_path = '/usr/share/fonts/noto-cjk/NotoSansCJK-DemiLight.ttc'
if os.path.exists(_font_path):
    font_manager.fontManager.addfont(_font_path)
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

notebook_dir = Path.cwd()
project_root = notebook_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

sns.set_style("whitegrid")

from src.data_loader import BikeShareDataLoader
from src.analysis import BikeShareAnalyzer, BikeSharePredictor
from src.visualization import BikeShareVisualizer

dataset_path = project_root / "dataset"
loader = BikeShareDataLoader(str(dataset_path))
hour_df, day_df = loader.load_all()

from src.data_cleaner import BikeShareDataCleaner
cleaner = BikeShareDataCleaner(str(dataset_path))
hour_report = cleaner.run_all_checks(hour_df, 'hour.csv')

analyzer = BikeShareAnalyzer()
visualizer = BikeShareVisualizer()

fig = visualizer.plot_hourly_pattern(hour_df)
plt.show()

fig = visualizer.plot_daily_pattern(hour_df)
plt.show()

fig = visualizer.plot_seasonal_pattern(day_df)
plt.show()

fig = visualizer.plot_trend(day_df)
plt.show()

fig = visualizer.plot_hour_weekday_heatmap(hour_df)
plt.show()

fig = visualizer.plot_weather_impact(hour_df)
plt.show()

fig = visualizer.plot_correlation_heatmap(hour_df)
plt.show()

fig = visualizer.plot_user_type_comparison(hour_df)
plt.show()

user_analysis = analyzer.user_type_analysis(hour_df)
print("总体统计:")
print(user_analysis['total_stats'])
print("\n按工作日:")
print(user_analysis['by_workingday'])

train_df, val_df, test_df = loader.split_time_series(
    hour_df,
    train_ratio=0.8,
    validation_ratio=0.1
)

predictor = BikeSharePredictor(model_type='random_forest')
X_train, feature_names = predictor.prepare_features(train_df)
y_train = train_df['cnt']
X_test, _ = predictor.prepare_features(test_df)
y_test = test_df['cnt']

predictor.train(X_train, y_train)

metrics = predictor.evaluate(X_test, y_test)
print("模型评估结果:")
print(f"RMSE: {metrics['rmse']:.2f}")
print(f"MAE: {metrics['mae']:.2f}")
print(f"R²: {metrics['r2']:.4f}")

importance_df = predictor.get_feature_importance()
print("特征重要性排序:")
print(importance_df)

fig = visualizer.plot_feature_importance(importance_df)
plt.show()

y_pred = predictor.predict(X_test)
fig = visualizer.plot_model_performance(y_test.values, y_pred)
plt.show()

compare_df = analyzer.feature_combination_comparison(hour_df)
print('不同特征组合的模型效果对比:')
print(compare_df.to_string(index=False))

from src.analysis import KalmanFilter1D

sorted_hour_df = hour_df.sort_values(['dteday', 'hr']).reset_index(drop=True)
train_df, val_df, test_df = loader.split_time_series(sorted_hour_df, train_ratio=0.8, validation_ratio=0.1)
y_train = train_df['cnt']
y_test = test_df['cnt']

base_predictor = BikeSharePredictor(model_type='random_forest')
X_train_base, base_features = base_predictor.prepare_features(train_df)
X_test_base, _ = base_predictor.prepare_features(test_df)
base_predictor.train(X_train_base, y_train)
base_metrics = base_predictor.evaluate(X_test_base, y_test)

train_enhanced = KalmanFilter1D.add_kalman_feature(
    train_df, column='cnt',
    process_variance=10.0, measurement_variance=50.0**2
)
test_enhanced = KalmanFilter1D.add_kalman_feature(
    test_df, column='cnt',
    process_variance=10.0, measurement_variance=50.0**2
)
enhanced_features = base_features + ['cnt_kalman_trend']
X_train_enh = train_enhanced[enhanced_features]
X_test_enh = test_enhanced[enhanced_features]

enhanced_predictor = BikeSharePredictor(model_type='random_forest')
enhanced_predictor.train(X_train_enh, y_train)
enhanced_metrics = enhanced_predictor.evaluate(X_test_enh, y_test)

rmse_imp = (base_metrics['rmse'] - enhanced_metrics['rmse']) / base_metrics['rmse'] * 100
mae_imp = (base_metrics['mae'] - enhanced_metrics['mae']) / base_metrics['mae'] * 100
r2_imp = (enhanced_metrics['r2'] - base_metrics['r2']) / (1 - base_metrics['r2']) * 100 if base_metrics['r2'] < 1 else 0
compare_kalman_df = pd.DataFrame([
    {'模型': '基础模型', 'RMSE': base_metrics['rmse'], 'MAE': base_metrics['mae'], 'R²': base_metrics['r2']},
    {'模型': 'Kalman 增强', 'RMSE': enhanced_metrics['rmse'], 'MAE': enhanced_metrics['mae'], 'R²': enhanced_metrics['r2']},
])
print(compare_kalman_df.round(4).to_string(index=False))
print(f"\n改进幅度: RMSE {rmse_imp:+.2f}%, MAE {mae_imp:+.2f}%, R² {r2_imp:+.2f}%")

base_importance = base_predictor.get_feature_importance()
enhanced_importance = enhanced_predictor.get_feature_importance()
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
colors_base = plt.cm.Blues(np.linspace(0.4, 0.9, len(base_importance)))
axes[0].barh(base_importance['feature'], base_importance['importance'], color=colors_base)
axes[0].set_xlabel('重要性', fontsize=12)
axes[0].set_title('基础模型特征重要性', fontsize=13, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(True, alpha=0.3, axis='x')
colors_enh = plt.cm.Greens(np.linspace(0.4, 0.9, len(enhanced_importance)))
axes[1].barh(enhanced_importance['feature'], enhanced_importance['importance'], color=colors_enh)
axes[1].set_xlabel('重要性', fontsize=12)
axes[1].set_title('Kalman 增强模型特征重要性', fontsize=13, fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(True, alpha=0.3, axis='x')
fig.suptitle('基础 vs Kalman 增强 特征重要性对比', fontsize=15, fontweight='bold')
fig.tight_layout()
plt.savefig('notebooks/reports/feature_importance_compare.png', dpi=150, bbox_inches='tight')
plt.show()

y_pred_base = base_predictor.predict(X_test_base)
y_pred_enh = enhanced_predictor.predict(X_test_enh)
sample_n = min(300, len(y_test))
rng = np.random.RandomState(42)
idx = rng.choice(len(y_test), size=sample_n, replace=False)
y_test_arr = y_test.values
max_val = float(max(y_test_arr.max(), y_pred_base.max(), y_pred_enh.max()))
min_val = float(min(y_test_arr.min(), y_pred_base.min(), y_pred_enh.min()))
fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(y_test_arr[idx], y_pred_base[idx], alpha=0.5, s=25, label='基础模型', color='#5E6AD2')
ax.scatter(y_test_arr[idx], y_pred_enh[idx], alpha=0.5, s=25, label='Kalman 增强', color='#0EA95B')
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')
ax.set_xlabel('真实值', fontsize=12)
ax.set_ylabel('预测值', fontsize=12)
ax.set_title('基础 vs Kalman 增强 预测值对比 (采样 300 点)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.savefig('notebooks/reports/prediction_scatter_compare.png', dpi=150, bbox_inches='tight')
plt.show()

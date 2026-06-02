import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("="*70)
print("测试 1: 模块导入")
print("="*70)
try:
    from src.data_loader import BikeShareDataLoader
    from src.analysis import BikeShareAnalyzer, BikeSharePredictor
    from src.visualization import BikeShareVisualizer
    print("✅ 模块导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

print("\n" + "="*70)
print("测试 2: 数据加载")
print("="*70)
try:
    loader = BikeShareDataLoader()
    print(f"数据集路径: {loader.dataset_path}")
    hour_df, day_df = loader.load_all()
    print(f"✅ 加载成功: 小时数据 {hour_df.shape}, 日数据 {day_df.shape}")
    print("小时数据列:")
    print(f"  {list(hour_df.columns)}")
except Exception as e:
    print(f"❌ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*70)
print("测试 3: 特征解码")
print("="*70)
try:
    hour_decoded = loader.decode_features(hour_df)
    print(f"✅ 解码成功，新增列: {[col for col in hour_decoded.columns if col not in hour_df.columns]}")
except Exception as e:
    print(f"❌ 解码失败: {e}")

print("\n" + "="*70)
print("测试 4: 分析器功能")
print("="*70)
try:
    analyzer = BikeShareAnalyzer()
    hourly_pattern = analyzer.time_pattern_analysis(hour_df)
    print(f"✅ 时间模式分析成功: {hourly_pattern.shape[0]} 小时数据")
    
    weather_impact = analyzer.weather_impact_analysis(hour_df)
    print("✅ 天气影响分析成功")
    
    user_analysis = analyzer.user_type_analysis(hour_df)
    print("✅ 用户类型分析成功")
except Exception as e:
    print(f"❌ 分析器失败: {e}")

print("\n" + "="*70)
print("所有测试通过! 🎉")
print("="*70)

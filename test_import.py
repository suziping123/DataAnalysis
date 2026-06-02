import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print(f"项目根目录: {project_root}")
print(f"Python路径: {sys.path[:3]}")

print("\n" + "="*50)
print("正在测试导入...")
print("="*50)

try:
    from src.data_loader import BikeShareDataLoader
    print("✅ BikeShareDataLoader 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")

try:
    from src.analysis import BikeShareAnalyzer, BikeSharePredictor
    print("✅ BikeShareAnalyzer, BikeSharePredictor 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")

try:
    from src.visualization import BikeShareVisualizer
    print("✅ BikeShareVisualizer 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")

print("\n" + "="*50)
print("所有导入测试完成！")
print("="*50)


import pandas as pd
import numpy as np
from src.data_loader import BikeShareDataLoader
from src.analysis import BikeSharePredictor, KalmanFilter1D

def main():
    print("=== 卡尔曼滤波特征增强演示 ===\n")

    print("1. 加载数据...")
    loader = BikeShareDataLoader()
    hour_df = loader.load_hour_data()
    print(f"   数据集大小: {hour_df.shape}")

    print("\n2. 划分数据集...")
    train_df, val_df, test_df = BikeShareDataLoader.split_time_series(hour_df)
    print(f"   训练集: {train_df.shape}")
    print(f"   验证集: {val_df.shape}")
    print(f"   测试集: {test_df.shape}")

    print("\n3. 准备基础特征...")
    base_predictor = BikeSharePredictor(model_type='random_forest')
    X_train_base, base_features = base_predictor.prepare_features(train_df)
    X_test_base, _ = base_predictor.prepare_features(test_df)
    y_train = train_df['cnt']
    y_test = test_df['cnt']
    print(f"   基础特征数量: {len(base_features)}")
    print(f"   特征列表: {base_features}")

    print("\n4. 训练基础模型（仅原始特征）...")
    base_predictor.train(X_train_base, y_train)
    base_metrics = base_predictor.evaluate(X_test_base, y_test)
    print(f"   基础模型性能:")
    print(f"     RMSE: {base_metrics['rmse']:.2f}")
    print(f"     MAE:  {base_metrics['mae']:.2f}")
    print(f"     R²:   {base_metrics['r2']:.4f}")

    print("\n5. 生成卡尔曼滤波趋势特征...")
    train_enhanced = KalmanFilter1D.add_kalman_feature(
        train_df,
        column='cnt',
        process_variance=10.0,
        measurement_variance=50.0**2
    )

    test_enhanced = KalmanFilter1D.add_kalman_feature(
        test_df,
        column='cnt',
        process_variance=10.0,
        measurement_variance=50.0**2
    )

    enhanced_predictor = BikeSharePredictor(model_type='random_forest')
    all_features = base_features + ['cnt_kalman_trend']
    available_features = [f for f in all_features if f in train_enhanced.columns]
    X_train_enhanced = train_enhanced[available_features]
    X_test_enhanced = test_enhanced[available_features]

    print(f"   增强特征数量: {len(available_features)}")
    print(f"   新增特征: cnt_kalman_trend")

    print("\n6. 训练增强模型（原始特征 + 卡尔曼特征）...")
    enhanced_predictor.train(X_train_enhanced, y_train)
    enhanced_metrics = enhanced_predictor.evaluate(X_test_enhanced, y_test)
    print(f"   增强模型性能:")
    print(f"     RMSE: {enhanced_metrics['rmse']:.2f}")
    print(f"     MAE:  {enhanced_metrics['mae']:.2f}")
    print(f"     R²:   {enhanced_metrics['r2']:.4f}")

    print("\n7. 性能比较:")
    rmse_improvement = (base_metrics['rmse'] - enhanced_metrics['rmse']) / base_metrics['rmse'] * 100
    mae_improvement = (base_metrics['mae'] - enhanced_metrics['mae']) / base_metrics['mae'] * 100
    r2_improvement = (enhanced_metrics['r2'] - base_metrics['r2']) / (1 - base_metrics['r2']) * 100 if base_metrics['r2'] < 1 else 0

    print(f"   RMSE 改进: {rmse_improvement:+.2f}%")
    print(f"   MAE 改进:  {mae_improvement:+.2f}%")
    print(f"   R² 改进:   {r2_improvement:+.2f}%")

    print("\n8. 特征重要性 Top 10:")
    try:
        importance_df = enhanced_predictor.get_feature_importance()
        print(importance_df.head(10))
    except Exception as e:
        print(f"   无法获取特征重要性: {e}")

    print("\n=== 演示完成 ===")

if __name__ == "__main__":
    main()

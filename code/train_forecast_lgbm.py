import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import joblib
import os

def main():
    # File paths
    base_dir = "C:/Users/Admin/Desktop/HUST/data_science/final_project/code"
    train_path = os.path.join(base_dir, "EV_train.csv")
    val_path = os.path.join(base_dir, "EV_val.csv")
    test_path = os.path.join(base_dir, "EV_test.csv")
    
    eval_report_path = os.path.join(base_dir, "forecasting_evaluation.md")
    plot_path = os.path.join(base_dir, "forecast_plot.png")
    model_path = os.path.join(base_dir, "lightgbm_forecasting.pkl")
    
    # 1. Đọc 3 tệp dữ liệu đã được cắt
    print("Reading data from train, val, test...")
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    
    # 2. Ghi nhớ độ dài (len) của 3 tập
    len_train = len(df_train)
    len_val = len(df_val)
    len_test = len(df_test)
    
    # Dùng pd.concat nối 3 tập lại thành 1 DataFrame duy nhất
    df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
    
    # 3. Xử lý ép kiểu timestamp sang datetime, dùng LabelEncoder xử lý biến categorical
    if 'timestamp' in df_all.columns:
        df_all['timestamp'] = pd.to_datetime(df_all['timestamp'])
        df_all = df_all.sort_values('timestamp').reset_index(drop=True)
    
    le_dict = {}
    for col in df_all.columns:
        if col != 'timestamp' and not pd.api.types.is_numeric_dtype(df_all[col]) and not pd.api.types.is_datetime64_any_dtype(df_all[col]):
            le = LabelEncoder()
            df_all[col] = le.fit_transform(df_all[col].astype(str))
            le_dict[col] = le
            
    # 4. Tính utilization_rate_lag1, utilization_rate_lag48, và utilization_rate_rolling_mean48
    print("Performing Feature Engineering...")
    if 'utilization_rate' in df_all.columns:
        df_all['utilization_rate_lag1'] = df_all['utilization_rate'].shift(1)
        df_all['utilization_rate_lag48'] = df_all['utilization_rate'].shift(48)
        df_all['utilization_rate_rolling_mean48'] = df_all['utilization_rate'].rolling(window=48).mean()
        
    # Sau đó gọi dropna()
    df_all = df_all.dropna().reset_index(drop=True)
    
    # 5. Tách cái DataFrame tổng đó ra lại thành 3 tập: Train, Val, Test.
    # Dùng len(df_val) và len(df_test) đếm ngược từ dưới lên để cắt lấy tập Val và Test cho chuẩn xác
    print("Splitting data back to Train, Val, Test...")
    
    test_df = df_all.iloc[-len_test:]
    val_df = df_all.iloc[-(len_test + len_val):-len_test]
    train_df = df_all.iloc[:-(len_test + len_val)]
    
    # Feature variables
    features = [col for col in df_all.columns if col not in ['timestamp', 'utilization_rate']]
    target = 'utilization_rate'
    
    X_train, y_train = train_df[features], train_df[target]
    X_val, y_val = val_df[features], val_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    # 6. Khởi tạo và Train LGBMRegressor với early_stopping_rounds=50 trên tập Val.
    print("Training LightGBM model...")
    model = lgb.LGBMRegressor(
        learning_rate=0.05,
        n_estimators=2000,
        num_leaves=63,
        max_depth=7,
        random_state=42
    )
    
    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=True)]
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=callbacks
    )
    
    # 7. Đánh giá trên tập Test (MAE, RMSE, MAPE), lưu báo cáo
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    report = f"""# Forecasting Evaluation Report
    
## Model Metrics
- **MAE:** {mae:.4f}
- **RMSE:** {rmse:.4f}
- **MAPE:** {mape:.4f}

## Model Hyperparameters
- learning_rate: 0.05
- n_estimators: 2000
- num_leaves: 63
- max_depth: 7
"""
    with open(eval_report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Evaluation report saved to {eval_report_path}")
    
    # 8. Vẽ đồ thị và lưu mô hình
    print("Generating visualization and saving model...")
    plt.figure(figsize=(15, 6))
    plot_len = min(300, len(y_test))
    plt.plot(range(plot_len), y_test.values[:plot_len], label='Actual', marker='.')
    plt.plot(range(plot_len), y_pred[:plot_len], label='Predicted', marker='.', alpha=0.7)
    plt.title('Actual vs Predicted Utilization Rate (First 300 Test Points)')
    plt.xlabel('Time Steps')
    plt.ylabel('Utilization Rate')
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path)
    plt.close()
    
    joblib.dump(model, model_path)
    print("Model saved to", model_path)
    print("All tasks completed successfully.")

if __name__ == '__main__':
    main()

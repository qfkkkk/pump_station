"""
压力模型训练
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from models.biLSTM import BidirectionalLSTMModel
from models.LSTM import LSTMModel
from models.GRU import GRUModel

class TimeSeriesDataset(Dataset):
    """时间序列数据集类"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def create_sequences_pytorch(data, target_col_index, sequence_length=24, forecast_horizon=24):
    """
    创建PyTorch所需的序列数据
    """
    X, y = [], []
    
    for i in range(len(data) - sequence_length - forecast_horizon + 1):
        # 输入序列：过去24小时的所有特征
        X_seq = data[i:(i + sequence_length)]
        
        # 输出序列：未来24小时的目标变量
        y_seq = data[i + sequence_length:i + sequence_length + forecast_horizon, target_col_index]
        
        X.append(X_seq)
        y.append(y_seq)
    
    return np.array(X), np.array(y)

def prepare_pytorch_data(df, target_col='flowout', sequence_length=24, \
    forecast_horizon=24, test_size=0.2, batch_size=32):
    """
    准备PyTorch模型数据，保持时间顺序
    """
    print("准备PyTorch数据...")
    
    # 数据聚合为小时级
    hourly_df = prepare_hourly_data_pytorch(df, target_col)
    
    # 特征工程
    feature_df = create_features_pytorch(hourly_df, target_col)
    
    # 选择特征列（排除目标列用于输入）
    feature_cols = [col for col in feature_df.columns if col != target_col]
    
    # 数据标准化
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(feature_df[feature_cols + [target_col]])
    scaled_df = pd.DataFrame(scaled_data, columns=feature_cols + [target_col], index=feature_df.index)
    
    # 创建序列
    target_col_index = len(feature_cols)  # 目标列在标准化后的索引
    X, y = create_sequences_pytorch(scaled_df.values, target_col_index, 
                                   sequence_length, forecast_horizon)
    
    print(f"序列数据形状: X {X.shape}, y {y.shape}")
    
    # 按时间顺序分割训练集和测试集
    split_index = int(len(X) * (1 - test_size))
    
    X_train = X[:split_index]
    y_train = y[:split_index]
    X_test = X[split_index:]
    y_test = y[split_index:]
    
    print(f"训练集: {X_train.shape}, {y_train.shape}")
    print(f"测试集: {X_test.shape}, {y_test.shape}")
    
    # 创建数据加载器
    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)  # 时间序列不shuffle
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return {
        'train_loader': train_loader,
        'test_loader': test_loader,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'feature_df': feature_df,
        'target_col': target_col,
        'X_train': X_train, 'y_train': y_train,
        'X_test': X_test, 'y_test': y_test
    }

def prepare_hourly_data_pytorch(df, target_col='flowout'):
    """
    为PyTorch准备小时级数据
    """
    print("聚合数据到小时级...")
    
    # if 'Timestamp' not in df.columns:
    #     raise ValueError("数据中必须包含'Timestamp'列")
    
    df = df.copy()
    # df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    # df = df.set_index('Timestamp').sort_index()
    
    # 小时级聚合
    aggregation_rules = {
        'SSBF_ZO_Press_P_102A_Press': 'mean',
        'SSBF_ZO_Press_P_102B_Press': 'mean', 
        'SSBF_ZO_Press_P_102C_Press': 'mean',
        'SSBF_ZO_Flow_ChuShui_FT102A_Instant': 'mean',
        'SSBF_ZO_Flow_ChuShui_FT102A_Total': 'last',
        'SSBF_ZO_Flow_ChuShui_FT102A_Total_FX': 'last',
        'SSBF_ZO_Flow_ChuShui_FT102B_Instant': 'mean',
        'SSBF_ZO_Flow_ChuShui_FT102B_Total': 'last',
        'SSBF_ZO_Flow_ChuShui_FT102C_Instant': 'mean',
        'SSBF_ZO_Flow_ChuShui_FT102C_Total': 'last',
        'SSBF_ZO_Temperature_WenDu_1_Temp': 'mean',
        'SSBF_ZO_Temperature_WenDu_2_Temp': 'mean',
        'SSBF_ZO_Temperature_WenDu_3_Temp': 'mean',
        target_col: 'mean'
    }
    
    # 只选择存在的列
    available_cols = {k: v for k, v in aggregation_rules.items() if k in df.columns}
    hourly_df = df.resample('H').agg(available_cols)
    
    # 处理缺失值
    hourly_df = hourly_df.ffill().bfill()
    hourly_df = hourly_df.interpolate(method='linear')
    hourly_df = hourly_df.dropna()
    
    print(f"小时级数据形状: {hourly_df.shape}")
    return hourly_df

def create_features_pytorch(df, target_col='flowout'):
    """
    为PyTorch创建特征
    """
    print("创建时间序列特征...")
    
    df_features = df.copy()
    
    # 时间特征
    df_features['hour'] = df_features.index.hour
    df_features['day_of_week'] = df_features.index.dayofweek
    df_features['month'] = df_features.index.month
    
    # 周期性特征
    df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
    df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
    df_features['day_sin'] = np.sin(2 * np.pi * df_features['day_of_week'] / 7)
    df_features['day_cos'] = np.cos(2 * np.pi * df_features['day_of_week'] / 7)
    
    # 滞后特征
    lags = [1, 2, 3, 6, 12, 24]
    for lag in lags:
        df_features[f'{target_col}_lag_{lag}'] = df_features[target_col].shift(lag)
    
    # 滚动特征
    windows = [6, 12, 24]
    for window in windows:
        df_features[f'{target_col}_roll_mean_{window}'] = df_features[target_col].rolling(window, min_periods=1).mean()
        df_features[f'{target_col}_roll_std_{window}'] = df_features[target_col].rolling(window, min_periods=1).std()
    
    # 删除NaN行
    df_features = df_features.dropna()
    
    print(f"特征工程后数据形状: {df_features.shape}")
    return df_features

class EarlyStopping:
    """早停类"""
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_pytorch_model(data_dict, model_type='lstm', hidden_size=100, num_layers=3, 
                       learning_rate=0.001, epochs=100, patience=15):
    """
    训练PyTorch模型
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    train_loader = data_dict['train_loader']
    test_loader = data_dict['test_loader']
    
    # 获取输入维度
    input_size = data_dict['X_train'].shape[2]  # 特征数量
    output_size = 24  # 预测24小时
    
    # 选择模型
    if model_type == 'lstm':
        model = LSTMModel(input_size, hidden_size, num_layers, output_size)
    elif model_type == 'bilstm':
        model = BidirectionalLSTMModel(input_size, hidden_size, num_layers, output_size)
    elif model_type == 'gru':
        model = GRUModel(input_size, hidden_size, num_layers, output_size)
    else:
        raise ValueError("不支持的模型类型")
    
    model.to(device)
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # 早停
    early_stopping = EarlyStopping(patience=patience)
    
    # 训练历史记录
    train_losses = []
    val_losses = []
    
    print(f"\n开始训练{model_type.upper()}模型...")
    print(f"输入维度: {input_size}, 隐藏层: {hidden_size}, 层数: {num_layers}")
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        
        val_loss /= len(test_loader.dataset)
        val_losses.append(val_loss)
        
        # 学习率调整
        scheduler.step(val_loss)
        
        # 早停检查
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"早停在第 {epoch+1} 轮")
            break
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
    
    # 最终评估
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())
    
    y_test_pred = np.vstack(all_preds)
    y_test = np.vstack(all_targets)
    
    # 计算每个预测时间点的指标
    scores = {}
    for i in range(y_test.shape[1]):
        mae = mean_absolute_error(y_test[:, i], y_test_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_test[:, i], y_test_pred[:, i]))
        r2 = r2_score(y_test[:, i], y_test_pred[:, i])
        scores[i + 1] = {'mae': mae, 'rmse': rmse, 'r2': r2}
    
    # 整体指标
    overall_mae = mean_absolute_error(y_test.flatten(), y_test_pred.flatten())
    overall_rmse = np.sqrt(mean_squared_error(y_test.flatten(), y_test_pred.flatten()))
    overall_r2 = r2_score(y_test.flatten(), y_test_pred.flatten())
    
    print(f"\n整体测试集性能:")
    print(f"MAE: {overall_mae:.4f}, RMSE: {overall_rmse:.4f}, R2: {overall_r2:.4f}")
    
    return {
        'model': model,
        'device': device,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'y_test_pred': y_test_pred,
        'y_test': y_test,
        'scores': scores,
        'overall_metrics': {
            'mae': overall_mae,
            'rmse': overall_rmse,
            'r2': overall_r2
        }
    }

def plot_training_history_pytorch(train_losses, val_losses):
    """
    绘制训练历史
    """
    plt.figure(figsize=(12, 5))
    
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('模型训练历史')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def visualize_predictions_pytorch(data_dict, results, n_examples=3):
    """
    可视化PyTorch预测结果
    """
    y_test = results['y_test']
    y_test_pred = results['y_test_pred']
    scaler = data_dict['scaler']
    feature_cols = data_dict['feature_cols']
    target_col = data_dict['target_col']
    
    # 反标准化预测结果
    target_index = len(feature_cols)
    
    # 创建用于反标准化的临时数组
    temp_array = np.zeros((len(y_test_pred.flatten()), len(feature_cols) + 1))
    temp_array[:, target_index] = y_test_pred.flatten()
    y_test_pred_original = scaler.inverse_transform(temp_array)[:, target_index]
    y_test_pred_original = y_test_pred_original.reshape(y_test_pred.shape)
    
    temp_array[:, target_index] = y_test.flatten()
    y_test_original = scaler.inverse_transform(temp_array)[:, target_index]
    y_test_original = y_test_original.reshape(y_test.shape)
    
    # 选择几个示例进行可视化
    example_indices = np.random.choice(len(y_test), min(n_examples, len(y_test)), replace=False)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for i, idx in enumerate(example_indices):
        if i >= len(axes) - 1:
            break
            
        ax = axes[i]
        hours = range(1, 25)
        
        # 绘制预测 vs 实际
        ax.plot(hours, y_test_original[idx], 'bo-', linewidth=2, label='实际值', markersize=4)
        ax.plot(hours, y_test_pred_original[idx], 'ro-', linewidth=2, label='预测值', markersize=4)
        
        ax.set_title(f'预测示例 {i+1}')
        ax.set_xlabel('预测小时')
        ax.set_ylabel('press')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 计算这个示例的误差
        mae = mean_absolute_error(y_test_original[idx], y_test_pred_original[idx])
        ax.text(0.05, 0.95, f'MAE: {mae:.2f}', transform=ax.transAxes, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 绘制各时间点的误差
    ax = axes[-1]
    hours = range(1, 25)
    mae_by_hour = [results['scores'][h]['mae'] for h in hours]
    
    ax.plot(hours, mae_by_hour, 'g-', linewidth=2, marker='o')
    ax.set_title('各预测时间点的标准化MAE')
    ax.set_xlabel('预测小时')
    ax.set_ylabel('MAE')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return y_test_original, y_test_pred_original

def plot_error_distribution_pytorch(y_true, y_pred):
    """
    绘制误差分布
    """
    errors = y_pred - y_true
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 误差直方图
    ax1.hist(errors.flatten(), bins=50, alpha=0.7, edgecolor='black')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax1.set_title('预测误差分布')
    ax1.set_xlabel('误差')
    ax1.set_ylabel('频次')
    ax1.grid(True, alpha=0.3)
    
    # 误差统计
    error_stats = {
        'Mean': np.mean(errors),
        'Std': np.std(errors),
        'MAE': np.mean(np.abs(errors)),
        'RMSE': np.sqrt(np.mean(errors**2))
    }
    
    ax2.axis('off')
    text_content = '\n'.join([f'{k}: {v:.4f}' for k, v in error_stats.items()])
    ax2.text(0.1, 0.9, text_content, transform=ax2.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    ax2.set_title('误差统计')
    
    plt.tight_layout()
    plt.show()

def predict_future_pytorch(model, data_dict, last_sequence, device, forecast_horizon=24):
    """
    使用训练好的PyTorch模型预测未来
    """
    scaler = data_dict['scaler']
    feature_cols = data_dict['feature_cols']
    
    # 确保输入形状正确
    if len(last_sequence.shape) == 2:
        last_sequence = last_sequence.reshape(1, last_sequence.shape[0], last_sequence.shape[1])
    
    # 转换为tensor
    sequence_tensor = torch.FloatTensor(last_sequence).to(device)
    
    # 预测
    model.eval()
    with torch.no_grad():
        predictions = model(sequence_tensor).cpu().numpy()[0]
    
    # 反标准化
    temp_array = np.zeros((len(predictions), len(feature_cols) + 1))
    temp_array[:, len(feature_cols)] = predictions
    predictions_original = scaler.inverse_transform(temp_array)[:, len(feature_cols)]
    
    return predictions_original

def get_latest_sequence_pytorch(data_dict, n_sequences=5):
    """
    获取最新的序列用于预测
    """
    X_test = data_dict['X_test']
    feature_df = data_dict['feature_df']
    
    # 返回最新的几个序列
    return X_test[-n_sequences:]

def create_future_forecast_pytorch(data_dict, results, n_forecasts=3):
    """
    创建未来预测
    """
    model = results['model']
    device = results['device']
    latest_sequences = get_latest_sequence_pytorch(data_dict, n_forecasts)
    
    future_predictions = []
    
    for i, sequence in enumerate(latest_sequences):
        prediction = predict_future_pytorch(model, data_dict, sequence, device)
        
        # 创建时间戳
        last_timestamp = data_dict['feature_df'].index[-len(latest_sequences) + i]
        future_timestamps = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=24,
            freq='H'
        )
        
        future_df = pd.DataFrame({
            'Timestamp': future_timestamps,
            f'Prediction_{i+1}': prediction
        })
        
        future_predictions.append(future_df)
    
    return future_predictions

def complete_pytorch_workflow(df, target_col='press', sequence_length=24, forecast_horizon=24, 
                            test_size=0.2, model_type='lstm', hidden_size=100, num_layers=3,
                            batch_size=32, learning_rate=0.001, epochs=100, patience=15):
    """
    完整的PyTorch工作流程
    """
    print("开始PyTorch时间序列预测工作流...")
    print("=" * 60)
    
    # 1. 数据准备
    data_dict = prepare_pytorch_data(
        df, target_col, sequence_length, forecast_horizon, test_size, batch_size
    )
    
    # 2. 模型训练
    results = train_pytorch_model(
        data_dict, 
        model_type=model_type,
        hidden_size=hidden_size,
        num_layers=num_layers,
        learning_rate=learning_rate,
        epochs=epochs,
        patience=patience
    )
    
    # 3. 训练历史可视化
    plot_training_history_pytorch(results['train_losses'], results['val_losses'])
    
    # 4. 预测结果可视化
    y_true, y_pred = visualize_predictions_pytorch(data_dict, results)
    
    # 5. 误差分析
    plot_error_distribution_pytorch(y_true, y_pred)
    
    # 6. 未来预测
    future_predictions = create_future_forecast_pytorch(data_dict, results)
    
    print("\n未来预测示例:")
    for i, pred_df in enumerate(future_predictions[:2]):  # 只显示前2个
        print(f"\n预测序列 {i+1}:")
        print(pred_df.head(6))  # 只显示前6小时
    
    # 整合结果
    final_results = {
        'data_dict': data_dict,
        'training_results': results,
        'future_predictions': future_predictions,
        'metrics': results['overall_metrics']
    }
    
    return final_results

def save_pytorch_model(final_results, model_path='pytorch_pressure_model.pth', \
    model_info_path='pytorch_pressure_model_info.pkl'):
    """
    保存训练好的PyTorch模型和相关数据
    """
    import joblib
    
    # 保存模型
    torch.save({
        'model_state_dict': final_results['training_results']['model'].state_dict(),
        'model_type': type(final_results['training_results']['model']).__name__,
        'input_size': final_results['data_dict']['X_train'].shape[2],
        'hidden_size': final_results['training_results']['model'].hidden_size,
        'num_layers': final_results['training_results']['model'].num_layers,
        'output_size': 24
    }, model_path)
    
    # 保存scaler和其他信息
    model_info = {
        'scaler': final_results['data_dict']['scaler'],
        'feature_cols': final_results['data_dict']['feature_cols'],
        'sequence_length': final_results['data_dict']['X_train'].shape[1],
        'metrics': final_results['metrics']
    }
    
    joblib.dump(model_info, model_info_path)
    print(f"模型已保存为: {model_path}")
    print(f"模型信息已保存为: {model_info_path}")

def load_pytorch_model(model_path='pytorch_pressure_model.pth', info_path='pytorch_pressure_model_info.pkl'):
    """
    加载训练好的PyTorch模型
    """
    import joblib
    
    # 加载模型信息
    checkpoint = torch.load(model_path)
    model_info = joblib.load(info_path)
    
    # 重新创建模型
    if checkpoint['model_type'] == 'LSTMModel':
        model = LSTMModel(checkpoint['input_size'], checkpoint['hidden_size'], 
                        checkpoint['num_layers'], checkpoint['output_size'])
    elif checkpoint['model_type'] == 'BidirectionalLSTMModel':
        model = BidirectionalLSTMModel(checkpoint['input_size'], checkpoint['hidden_size'],
                        checkpoint['num_layers'], checkpoint['output_size'])
    elif checkpoint['model_type'] == 'GRUModel':
        model = GRUModel(checkpoint['input_size'], checkpoint['hidden_size'],
                        checkpoint['num_layers'], checkpoint['output_size'])
    else:
        raise ValueError("不支持的模型类型")
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, model_info

def detailed_nonzero_analysis(df, columns):
    """
    详细的非零值分析，提供更多统计信息
    """
    # 确保输入的列存在
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"列 '{col}' 不存在于DataFrame中")
    
    # 选择指定的列
    selected_cols = df[columns].copy()
    
    # 计算各种统计量
    results = {}
    
    # 基础统计
    results['nonzero_count'] = (selected_cols != 0).sum(axis=1)
    results['zero_count'] = (selected_cols == 0).sum(axis=1)
    results['total_count'] = len(columns)
    
    # 求和相关
    results['nonzero_sum'] = selected_cols.where(selected_cols != 0, 0).sum(axis=1)
    results['total_sum'] = selected_cols.sum(axis=1)
    
    # 均值相关
    results['nonzero_mean'] = results['nonzero_sum'] / results['nonzero_count']
    results['nonzero_mean'] = results['nonzero_mean'].fillna(0)  # 处理除零情况
    
    results['overall_mean'] = selected_cols.mean(axis=1)
    
    # 比例相关
    results['nonzero_ratio'] = results['nonzero_count'] / results['total_count']
    results['sum_ratio'] = results['nonzero_sum'] / results['total_sum']
    results['sum_ratio'] = results['sum_ratio'].fillna(0)  # 处理除零情况
    
    # 创建结果DataFrame
    result_df = pd.DataFrame(results)
    
    # 添加一些整体统计
    # print("整体统计信息:")
    # print(f"总行数: {len(df)}")
    # print(f"平均非零值数量: {results['nonzero_count'].mean():.2f}")
    # print(f"平均非零值均值: {results['nonzero_mean'].mean():.2f}")
    # print(f"非零值比例: {results['nonzero_ratio'].mean():.2%}")
    
    return result_df

def press_out_data_process(test=None):
    """
    数据处理函数
    """
    press_index = pd.read_csv('config/广水点位明细.csv')
    press_index = press_index[press_index['sheet_name'] == 'pressoutput_pre']
    press_index_list = press_index['tagname']
    data = pd.read_csv('../../data/data_need/data_pump_all.csv')
    if test:
        data = data[2000:]

    data['datetime'] = pd.to_datetime(data['datetime'])
    data.set_index('datetime', inplace=True, drop=True)

    data = data[press_index_list]
    detailed_result = detailed_nonzero_analysis(data, \
        ['SSBF_ZO_Press_P_102B_Press'])
    data['press'] = detailed_result['nonzero_mean']
      
    return data


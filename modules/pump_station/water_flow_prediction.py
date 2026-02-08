"""
流量预测
"""
from utils.water_flow_train import complete_pytorch_workflow, save_pytorch_model
from models.GRU import GRUModel
from models.LSTM import LSTMModel
from models.biLSTM import BidirectionalLSTMModel
from utils.water_flow_data_selector import WaterFlowDataSelector
from utils.data_filter import DataFilter
from calendar import c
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
import warnings
import joblib
from typing import Dict, List, Union, Optional
from pathlib import Path
warnings.filterwarnings('ignore')


# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)


class WaterPredictor:
    """出水流量预测器，封装预测模型的加载和使用"""

    def __init__(self, model_path: str = None, info_path: str = None):
        """
        初始化预测器，自动加载预训练模型

        Args:
            model_path: 模型权重文件路径，默认使用项目中的预训练模型
            info_path: 模型信息文件路径，默认使用项目中的预训练模型信息
        """
        self.model = None
        self.scaler = None
        self.feature_cols = None
        self.sequence_length = None
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # 设置默认模型路径
        if model_path is None:
            model_path = str(Path(__file__).parent.parent /
                             'model_save' / 'pytorch_flowout_model.pth')
        if info_path is None:
            info_path = str(Path(__file__).parent.parent /
                            'model_save' / 'pytorch_flowout_model_info.pkl')

        self.load_model(model_path, info_path)

    def load_model(self, model_path: str, info_path: str) -> None:
        """
        加载预训练模型和相关配置信息

        Args:
            model_path: 模型权重文件路径
            info_path: 模型信息文件路径
        """
        try:
            # 加载模型信息
            print('loading...')
            checkpoint = torch.load(model_path)
            print('model OK')
            print(info_path)
            model_info = joblib.load(info_path)
            print('info OK')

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
            model.to(self.device)
            model.eval()

            # 保存模型和相关信息
            self.model = model
            self.scaler = model_info['scaler']
            self.feature_cols = model_info['feature_cols']
            self.sequence_length = model_info['sequence_length']

            print(f"成功加载预训练模型: {model_path}")

        except Exception as e:
            raise RuntimeError(f"加载模型失败: {str(e)}")

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        对输入数据进行预测，返回未来24小时的预测结果

        Args:
            data: 包含必要特征的DataFrame，需要有Timestamp索引

        Returns:
            包含预测结果的DataFrame，包含Timestamp和Prediction列
        """
        if self.model is None:
            raise RuntimeError("预测器未初始化，请先加载模型")

        try:
            # 准备数据
            hourly_df = self._prepare_hourly_data(data)
            feature_df = self._create_features(hourly_df)

            # 标准化数据
            scaled_data = self.scaler.transform(
                feature_df[self.feature_cols + ['flowout']])
            scaled_df = pd.DataFrame(
                scaled_data, columns=self.feature_cols + ['flowout'], index=feature_df.index)

            # 创建输入序列
            target_col_index = len(self.feature_cols)
            last_sequence = scaled_df.values[0 - self.sequence_length:]

            # 预测
            predictions = self._predict_sequence(last_sequence)

            # 创建结果DataFrame
            last_timestamp = feature_df.index[-1]
            future_timestamps = pd.date_range(
                start=last_timestamp + pd.Timedelta(hours=1),
                periods=24,
                freq='H'
            )

            return pd.DataFrame({
                'Timestamp': future_timestamps,
                'Prediction': predictions
            })

        except Exception as e:
            raise RuntimeError(f"预测失败: {str(e)}")

    def _prepare_hourly_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """准备小时级数据"""
        df = df.copy()
        hourly_df = df.resample('H').mean()
        hourly_df = hourly_df.ffill().bfill().interpolate().dropna()
        return hourly_df

    def _create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建特征"""
        df_features = df.copy()

        # 时间特征
        df_features['hour'] = df_features.index.hour
        df_features['day_of_week'] = df_features.index.dayofweek
        df_features['month'] = df_features.index.month

        # 周期性特征
        df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
        df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
        df_features['day_sin'] = np.sin(
            2 * np.pi * df_features['day_of_week'] / 7)
        df_features['day_cos'] = np.cos(
            2 * np.pi * df_features['day_of_week'] / 7)

        # 滞后特征
        for lag in [1, 2, 3, 6, 12, 24]:
            df_features[f'flowout_lag_{lag}'] = df_features['flowout'].shift(
                lag)

        # 滚动特征
        for window in [6, 12, 24]:
            df_features[f'flowout_roll_mean_{window}'] = df_features['flowout'].rolling(
                window, min_periods=1).mean()
            df_features[f'flowout_roll_std_{window}'] = df_features['flowout'].rolling(
                window, min_periods=1).std()

        return df_features.dropna()

    def _predict_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """预测单个序列"""
        if len(sequence.shape) == 2:
            sequence = sequence.reshape(
                1, sequence.shape[0], sequence.shape[1])

        sequence_tensor = torch.FloatTensor(sequence).to(self.device)

        with torch.no_grad():
            predictions = self.model(sequence_tensor).cpu().numpy()[0]

        # 反标准化
        temp_array = np.zeros((len(predictions), len(self.feature_cols) + 1))
        temp_array[:, len(self.feature_cols)] = predictions
        predictions_original = self.scaler.inverse_transform(
            temp_array)[:, len(self.feature_cols)]

        return predictions_original


class TimeSeriesDataset(Dataset):
    """时间序列数据集类"""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def main(df: pd.DataFrame = None):
    """
    示例函数，可以直接调用
    """
    path = Path(__file__)
    model_path = path.parent / 'model_save' / 'pytorch_flowout_model.pth'
    model_info_path = path.parent / 'model_save' / 'pytorch_flowout_model_info.pth'
    # 示例1: 使用自定义模型路径
    # custom_predictor = WaterPredictor(
    #     model_path=model_path,
    #     info_path=model_info_path
    # )
    # custom_predictions = custom_predictor.predict(data=df)
    # print(custom_predictions)
    # return custom_predictions
    # 示例3: 完整训练流程 (保留原有功能)
    final_results = complete_pytorch_workflow(
        data_flow,
        target_col='flowout',
        sequence_length=24,
        forecast_horizon=24,
        test_size=0.2,
        model_type='bilstm',
        hidden_size=100,
        num_layers=3,
        batch_size=32,
        learning_rate=0.001,
        epochs=100,
        patience=15
    )

    print("PyTorch时间序列预测完成!")
    save_pytorch_model(
        final_results=final_results,
        model_path=model_path,
        model_info_path=model_info_path
    )


# 使用示例
if __name__ == "__main__":

    # data_flow = water_out_data_process(test = True)

    predictor = WaterFlowDataSelector()
    result = predictor.run()
    data_flow = result['combined_data']
    data_flow['flowout'] = data_flow['P_102A'] + data_flow['P_102B'] +data_flow['P_102C']
    # data_flow.rename(columns={'total_flow': 'flowout'}, inplace=True)
    data_flow['datetime'] = pd.to_datetime(data_flow['datetime'])
    data_flow.set_index('datetime', inplace=True, drop=True)
    # data_flow_test = data_flow[data_flow.index >= '2025-07-01']
    # data_flow_test = data_flow_test[data_flow_test.index < '2025-07-04']
    main(data_flow)
    # print(data_flow.tail())
    # predict = main(data_flow)
    # data_flow = data_flow.resample('1H').mean()
    # true_value = data_flow[data_flow.index >= '2025-07-04']
    # true_value = true_value[true_value.index < '2025-07-05']

    # plt.plot(predict['Timestamp'], predict['Prediction'], label='Pred')
    # plt.plot(predict['Timestamp'], true_value['flowout'], label='True')
    # plt.legend()
    # plt.show()

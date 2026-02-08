#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@File    :   abnormality_identification.py
@License :   (C)Copyright Baidu2022, bce-iot

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2025/09/03        nanyuze      1.0       异常识别基础算子
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from statsmodels.tsa.seasonal import STL
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体和图形样式
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('ggplot')


def detect_anomaly_3sigma(data_series, n_points, window_size=1000, sigma_level=3):
    """
    3-Sigma (Z-Score) 异常检测

    参数:
    data_series: pd.Series, 时间序列数据
    n_points: int, 需要检测的最近N个点
    window_size: int, 用于计算统计量的历史数据窗口大小
    sigma_level: float, 标准差倍数阈值（通常取2.5-3.5）

    返回:
    tuple: (是否异常, 异常点序列, 阈值信息)
    """
    recent_data = data_series.tail(n_points)

    # 获取历史数据（排除最近N个点）
    historical_data = data_series.iloc[-(window_size + n_points):-n_points]

    if len(historical_data) < 50:
        historical_data = data_series.iloc[:-n_points]

    # 计算统计量
    mean_val = historical_data.mean()
    std_val = historical_data.std()

    # 计算阈值
    upper_threshold = mean_val + sigma_level * std_val
    lower_threshold = mean_val - sigma_level * std_val

    # 检测异常
    anomalies = recent_data[(recent_data > upper_threshold) | (recent_data < lower_threshold)]
    is_anomalous = len(anomalies) > 0

    threshold_info = {
        'lower': lower_threshold,
        'upper': upper_threshold,
        'mean': mean_val,
        'std': std_val
    }

    return is_anomalous, anomalies, threshold_info


def detect_anomaly_moving_avg(data_series, n_points, window_size=1440, sigma_level=3):
    """
    移动平均 + 残差异常检测

    参数:
    data_series: pd.Series, 时间序列数据
    n_points: int, 需要检测的最近N个点
    window_size: int, 移动平均窗口大小
    sigma_level: float, 标准差倍数阈值

    返回:
    tuple: (是否异常, 异常点序列, 阈值信息)
    """
    recent_data = data_series.tail(n_points)

    # 计算移动平均
    moving_avg = data_series.rolling(window=window_size, min_periods=1, center=True).mean()

    # 计算残差
    residuals = data_series - moving_avg

    # 基于历史残差计算阈值
    historical_residuals = residuals.iloc[-(window_size + n_points):-n_points]
    residual_std = historical_residuals.std()
    threshold = sigma_level * residual_std

    # 检测异常
    recent_residuals = residuals.tail(n_points)
    anomalies = recent_residuals[abs(recent_residuals) > threshold]
    is_anomalous = len(anomalies) > 0

    threshold_info = {
        'threshold': threshold,
        'residual_std': residual_std,
        'moving_avg_values': moving_avg.tail(n_points)
    }

    return is_anomalous, anomalies, threshold_info


def detect_anomaly_isolation_forest(data_series, n_points, window_size=100, contamination=0.05):
    """
    孤立森林异常检测

    参数:
    data_series: pd.Series, 时间序列数据
    n_points: int, 需要检测的最近N个点
    window_size: int, 滑动窗口大小
    contamination: float, 预期异常比例（0-1之间）

    返回:
    tuple: (是否异常, 异常点序列, 模型信息)
    """
    # 创建滑动窗口特征
    sequences = []
    for i in range(len(data_series) - window_size + 1):
        sequences.append(data_series.iloc[i:i + window_size].values)

    sequences = np.array(sequences)

    # 训练模型（使用历史数据）
    clf = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100
    )

    train_data = sequences[:-n_points]
    if len(train_data) > 0:
        clf.fit(train_data)
    else:
        return False, pd.Series(), {'error': '训练数据不足'}

    # 检测最近的序列
    recent_sequences = sequences[-n_points:]
    predictions = clf.predict(recent_sequences)
    anomaly_scores = clf.decision_function(recent_sequences)

    # -1表示异常，1表示正常
    is_anomalous = any(predictions == -1)
    anomaly_indices = np.where(predictions == -1)[0]

    anomaly_info = {
        'predictions': predictions,
        'scores': anomaly_scores,
        'model': clf
    }

    return is_anomalous, pd.Series(anomaly_scores, index=data_series.tail(n_points).index), anomaly_info


def detect_anomaly_lof(data_series, n_points, window_size=50, n_neighbors=20, contamination=0.05):
    """
    局部离群因子（LOF）异常检测

    参数:
    data_series: pd.Series, 时间序列数据
    n_points: int, 需要检测的最近N个点
    window_size: int, 滑动窗口大小
    n_neighbors: int, 邻居数量
    contamination: float, 预期异常比例

    返回:
    tuple: (是否异常, 异常点序列, 模型信息)
    """
    # 创建滑动窗口特征
    sequences = []
    for i in range(len(data_series) - window_size + 1):
        sequences.append(data_series.iloc[i:i + window_size].values)

    sequences = np.array(sequences)

    # 训练模型
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=True
    )

    train_data = sequences[:-n_points]
    if len(train_data) > 0:
        lof.fit(train_data)
    else:
        return False, pd.Series(), {'error': '训练数据不足'}

    # 检测最近的序列
    recent_sequences = sequences[-n_points:]
    predictions = lof.predict(recent_sequences)
    anomaly_scores = lof.decision_function(recent_sequences)

    is_anomalous = any(predictions == -1)
    anomaly_info = {
        'predictions': predictions,
        'scores': anomaly_scores,
        'model': lof
    }

    return is_anomalous, pd.Series(anomaly_scores, index=data_series.tail(n_points).index), anomaly_info


def detect_anomaly_stl(data_series, n_points, period=1440, sigma_level=3):
    """
    STL分解异常检测

    参数:
    data_series: pd.Series, 时间序列数据
    n_points: int, 需要检测的最近N个点
    period: int, 周期长度（分钟数）
    sigma_level: float, 标准差倍数阈值

    返回:
    tuple: (是否异常, 异常点序列, 分解信息)
    """
    # 确保有足够的数据进行分解
    if len(data_series) < 2 * period:
        return False, pd.Series(), {'error': '数据长度不足于STL分解'}

    # 执行STL分解
    stl = STL(data_series, period=period, robust=True)
    result = stl.fit()

    # 获取残差分量
    residuals = result.resid

    # 计算残差的统计量
    residual_std = residuals.std()
    threshold = sigma_level * residual_std

    # 检测最近N个点的残差
    recent_residuals = residuals.tail(n_points)
    anomalies = recent_residuals[abs(recent_residuals) > threshold]
    is_anomalous = len(anomalies) > 0

    decomposition_info = {
        'seasonal': result.seasonal,
        'trend': result.trend,
        'residual': residuals,
        'threshold': threshold
    }

    return is_anomalous, anomalies, decomposition_info


def generate_current_data(n_days=10, noise_level=0.2, anomaly_density=0.01):
    """
    生成模拟电流时间序列测试数据
    参数:
    n_days: int, 生成数据的天数
    noise_level: float, 噪声水平
    anomaly_density: float, 异常点密度 (0-1之间)

    返回:
    pd.DataFrame: 包含时间和电流值的数据框
    """
    # 生成时间索引（每分钟一个数据点）
    n_points = n_days * 24 * 60
    end_time = datetime.now()
    start_time = end_time - timedelta(days=n_days)
    timestamps = pd.date_range(start=start_time, periods=n_points, freq='T')

    # 生成基础电流模式
    t = np.arange(n_points)

    # 日周期（24小时）
    daily_seasonality = 2 * np.sin(2 * np.pi * t / (24 * 60))

    # 周周期（7天）
    weekly_seasonality = 1 * np.sin(2 * np.pi * t / (7 * 24 * 60))

    # 趋势成分
    trend = 0.0005 * t

    # 工作日/周末效应
    weekday_effect = np.zeros(n_points)
    for i in range(n_points):
        hour = (i // 60) % 24
        if 9 <= hour <= 18:  # 工作时间
            weekday_effect[i] = 1.5
        elif 19 <= hour <= 23:  # 晚间用电高峰
            weekday_effect[i] = 0.8

    # 合成基础信号
    base_current = 50 + daily_seasonality + weekly_seasonality + trend + weekday_effect

    # 添加随机噪声
    noise = noise_level * np.random.randn(n_points)
    current_data = base_current + noise

    # 生成异常点
    n_anomalies = int(n_points * anomaly_density)
    anomaly_indices = np.random.choice(n_points, n_anomalies, replace=False)

    # 创建不同类型的异常
    for idx in anomaly_indices:
        anomaly_type = np.random.choice(['spike', 'dip', 'level_shift'], p=[0.4, 0.4, 0.2])

        if anomaly_type == 'spike':
            # 突增异常（+3到+6倍标准差）
            current_data[idx] += np.random.uniform(3, 6) * noise_level
        elif anomaly_type == 'dip':
            # 突降异常（-3到-6倍标准差）
            current_data[idx] -= np.random.uniform(3, 6) * noise_level
        elif anomaly_type == 'level_shift':
            # 水平偏移（持续几个点的异常）
            duration = np.random.randint(3, 10)
            shift = np.random.uniform(2, 4) * noise_level
            for j in range(duration):
                if idx + j < n_points:
                    current_data[idx + j] += shift

    # 创建DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'current': current_data,
        'is_anomaly': False
    })

    # 标记异常点
    df.loc[anomaly_indices, 'is_anomaly'] = True

    # 设置时间为索引
    df.set_index('timestamp', inplace=True)

    print(f"生成完成！数据形状: {df.shape}")
    print(f"时间范围: {df.index.min()} 到 {df.index.max()}")
    print(f"异常点数量: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean() * 100:.2f}%)")

    return df


if __name__ == '__main__':
    # 生成测试数据
    print("生成电流测试数据...")
    current_df = generate_current_data(n_days=7, noise_level=0.5, anomaly_density=0.02)
    # 可视化数据
    plt.figure(figsize=(15, 10))
    # 原始数据
    plt.subplot(2, 1, 1)
    plt.plot(current_df.index, current_df['current'], label='电流值', alpha=0.7)
    anomaly_points = current_df[current_df['is_anomaly']]
    plt.scatter(anomaly_points.index, anomaly_points['current'],
                color='red', s=30, label='真实异常点', alpha=0.6)
    plt.title('电流时间序列数据（含异常点）')
    plt.xlabel('时间')
    plt.ylabel('电流值')
    plt.legend()
    plt.xticks(rotation=45)

    # 最近4小时的数据
    plt.subplot(2, 1, 2)
    recent_data = current_df.last('4H')
    plt.plot(recent_data.index, recent_data['current'], label='电流值', alpha=0.7)
    recent_anomalies = recent_data[recent_data['is_anomaly']]
    plt.scatter(recent_anomalies.index, recent_anomalies['current'],
                color='red', s=50, label='真实异常点', alpha=0.8)
    plt.title('最近4小时数据（放大查看）')
    plt.xlabel('时间')
    plt.ylabel('电流值')
    plt.legend()
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

    # 测试各个检测函数
    print("\n开始测试各个异常检测算法...")
    n_points_to_check = 60  # 检测最近60个点（1小时）

    methods = [
        ('3-Sigma', detect_anomaly_3sigma),
        ('Moving Average', detect_anomaly_moving_avg),
        ('Isolation Forest', detect_anomaly_isolation_forest),
        ('LOF', detect_anomaly_lof),
        ('STL', detect_anomaly_stl)
    ]

    results = {}
    for method_name, detector in methods:
        try:
            is_anomalous, anomalies, info = detector(current_df['current'], n_points_to_check)
            results[method_name] = {
                'is_anomalous': is_anomalous,
                'anomaly_count': len(anomalies),
                'anomalies': anomalies,
                'info': info
            }
            status = "发现异常" if is_anomalous else "正常"
            print(f"{method_name}: {status} (异常点数量: {len(anomalies)})")
        except Exception as e:
            print(f"{method_name}: 错误 - {str(e)}")
            results[method_name] = {'error': str(e)}

    # 显示详细结果
    print(f"\n详细检测结果（最近{n_points_to_check}个点）:")
    for method, result in results.items():
        if 'error' not in result:
            print(f"\n{method}:")
            print(f"  是否异常: {result['is_anomalous']}")
            print(f"  异常点数量: {result['anomaly_count']}")
            if result['anomaly_count'] > 0:
                print(f"  异常点时间: {result['anomalies'].index.tolist()[:3]}")  # 显示前3个异常点时间
        else:
            print(f"\n{method}: 错误 - {result['error']}")

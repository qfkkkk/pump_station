# -*- encoding: utf-8 -*-
"""
@File    :   chinese_calendar_features.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2026/1/5         Zulu         1.0        中国节假日特征处理工具
"""
import pandas as pd
import datetime
import chinese_calendar as calendar
from chinese_calendar import is_holiday, is_workday, is_in_lieu


def add_chinese_calendar_features(df, date_column='datetime'):
    """
    为DataFrame添加中国节假日相关特征
    
    Parameters:
    -----------
    df : pd.DataFrame
        包含日期时间列的DataFrame
    date_column : str
        日期时间列的名称，默认为'datetime'
    
    Returns:
    --------
    pd.DataFrame
        添加了节假日特征的DataFrame
    """
    # 确保日期列是datetime类型
    df_copy = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_copy[date_column]):
        df_copy[date_column] = pd.to_datetime(df_copy[date_column])
    
    # 添加节假日特征
    df_copy['is_holiday'] = df_copy[date_column].apply(lambda x: is_holiday(x))
    df_copy['is_workday'] = df_copy[date_column].apply(lambda x: is_workday(x))
    df_copy['is_in_lieu'] = df_copy[date_column].apply(lambda x: is_in_lieu(x))
    
    # 获取节日名称和详情
    holiday_details = df_copy[date_column].apply(get_holiday_detail_info)
    df_copy['holiday_name'] = holiday_details.apply(lambda x: x['holiday_name'])
    df_copy['is_official_holiday'] = holiday_details.apply(lambda x: x['is_official_holiday'])
    
    # 添加星期和月份特征
    df_copy['day_of_week'] = df_copy[date_column].dt.dayofweek
    df_copy['is_weekend'] = df_copy['day_of_week'].isin([5, 6])  # 周六周日
    df_copy['month'] = df_copy[date_column].dt.month
    df_copy['day'] = df_copy[date_column].dt.day
    
    # 添加节假日前后标记
    df_copy['days_to_holiday'] = df_copy[date_column].apply(calculate_days_to_nearest_holiday)
    df_copy['days_after_holiday'] = df_copy[date_column].apply(calculate_days_after_holiday)
    
    return df_copy


def get_holiday_detail_info(date):
    """
    获取节假日的详细信息
    
    Parameters:
    -----------
    date : datetime.date or pd.Timestamp
        要查询的日期
    
    Returns:
    --------
    dict
        包含节假日信息的字典
    """
    if isinstance(date, pd.Timestamp):
        date = date.date()
    
    on_holiday, holiday_name = calendar.get_holiday_detail(date)
    
    return {
        'holiday_name': holiday_name.value if holiday_name else '非节假日',
        'is_official_holiday': on_holiday
    }


def calculate_days_to_nearest_holiday(date, lookahead_days=30):
    """
    计算距离最近节假日的天数（未来）
    
    Parameters:
    -----------
    date : datetime.date or pd.Timestamp
        当前日期
    lookahead_days : int
        向前查找的天数，默认30天
    
    Returns:
    --------
    int
        距离最近节假日的天数，如果没有找到返回-1
    """
    if isinstance(date, pd.Timestamp):
        date = date.date()
    
    for i in range(1, lookahead_days + 1):
        future_date = date + datetime.timedelta(days=i)
        if is_holiday(future_date):
            return i
    
    return -1


def calculate_days_after_holiday(date, lookback_days=30):
    """
    计算距离最近节假日的天数（过去）
    
    Parameters:
    -----------
    date : datetime.date or pd.Timestamp
        当前日期
    lookback_days : int
        向后查找的天数，默认30天
    
    Returns:
    --------
    int
        距离最近节假日的天数，如果没有找到返回-1
    """
    if isinstance(date, pd.Timestamp):
        date = date.date()
    
    for i in range(1, lookback_days + 1):
        past_date = date - datetime.timedelta(days=i)
        if is_holiday(past_date):
            return i
    
    return -1


def get_holiday_features_single_date(date):
    """
    获取单个日期的所有节假日特征
    
    Parameters:
    -----------
    date : datetime.date, pd.Timestamp, or str
        要查询的日期
    
    Returns:
    --------
    dict
        包含所有节假日特征的字典
    """
    if isinstance(date, str):
        date = pd.to_datetime(date).date()
    elif isinstance(date, pd.Timestamp):
        date = date.date()
    
    features = {
        'date': date,
        'is_holiday': is_holiday(date),
        'is_workday': is_workday(date),
        'is_in_lieu': is_in_lieu(date),
        'day_of_week': date.weekday(),
        'is_weekend': date.weekday() in [5, 6],
        'month': date.month,
        'day': date.day
    }
    
    # 节假日详情
    holiday_detail = get_holiday_detail_info(date)
    features.update(holiday_detail)
    
    # 节假日前后天数
    features['days_to_holiday'] = calculate_days_to_nearest_holiday(date)
    features['days_after_holiday'] = calculate_days_after_holiday(date)
    
    return features


# 使用示例
if __name__ == '__main__':
    # 示例1: 测试单个日期
    test_date = datetime.date(2018, 4, 30)
    features = get_holiday_features_single_date(test_date)
    print("单个日期测试:")
    for key, value in features.items():
        print(f"{key}: {value}")
    
    print("\n" + "="*50)
    
    # 示例2: 测试DataFrame
    dates = pd.date_range('2018-04-28', '2018-05-03', freq='D')
    test_df = pd.DataFrame({'datetime': dates})
    
    df_with_features = add_chinese_calendar_features(test_df)
    print("DataFrame测试:")
    print(df_with_features)
    
    # 验证案例中的断言
    april_last = datetime.date(2018, 4, 30)
    assert is_workday(april_last) is False
    assert is_holiday(april_last) is True
    
    on_holiday, holiday_name = calendar.get_holiday_detail(april_last)
    assert on_holiday is True
    assert holiday_name == calendar.Holiday.labour_day.value
    
    assert is_in_lieu(datetime.date(2006, 2, 1)) is False
    assert is_in_lieu(datetime.date(2006, 2, 2)) is True
    
    print("\n所有断言测试通过!")
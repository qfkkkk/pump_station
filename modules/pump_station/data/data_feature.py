# -*- encoding: utf-8 -*-
"""
@File    :   data_feature.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2025/5/2         nanyuze       1.0        data feature
"""
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# import requests
# import json
import joblib
# from datetime import datetime
from models.weather_map import wather_models_predict
from data.data_factory import *
# from utils.delay_analysis import delay_corr, delay_time
# from utils.silo_info import silo_info, silo_info_dict
# from utils.weather_forecast import get_weather_data
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

time_format = '%Y-%m-%d %H:%M:%S'


def weather_data(start, end, data, sign=''):
    start = pd.to_datetime(start, format=time_format)
    end = pd.to_datetime(end, format=time_format)
    delta_time = seconds_diff(start, end)
    try:
        # 室外天气预测
        if isinstance(data, str) and data == 'forecast':
            # latitude = 25.01  # 纬度
            # longitude = 101.54  # 经度
            # start_ = start.strftime(time_format).split()[0]
            # end_ = end.strftime(time_format).split()[0]
            # mode = 'forecast'
            # 1）调用函数预测天气
            # data = get_weather_data(latitude, longitude, start_, end_, data)
            # 2）调用接口预测天气
            # url = "http://127.0.0.1:5002/weather/forecast"
            # headers = {"Content-Type": "application/json"}
            # post_data = {
            #     "start": start_,
            #     "end": end_,
            #     "mode": mode
            # }
            # response = requests.post(url, headers=headers, json=post_data)
            # if response.status_code == 200:
            #     data = json.loads(response.json()['data'])
            #     data = pd.DataFrame(data)
            #     # 室内-室外温湿度映射
            #     data = wather_models_predict(data, sign)
            #
            # else:
            #     raise ValueError("天气预测失败")
            # 3) 数据库获取天气预报数据
            table = 'model_weather_data'
            #outer_data = read_data(f"select * from {table} where time>={start} and time<={end}")
            query = f"SELECT * FROM {table} WHERE time >= %s AND time <= %s"
            outer_data = read_data(query, params=[start, end])
            # 室内-室外温湿度映射
            data = wather_models_predict(outer_data, sign)

        else:
            data['hum'], data['tem'] = data['humidity'], data['temperature']

        data['time'] = pd.to_datetime(data['time'])
        data1 = data[(data['time'] >= pd.to_datetime(start).floor('H')) &
                     (data['time'] <= pd.to_datetime(end).ceil('H'))]

        # 温湿度计算
        humidity = data1['hum'].mean() if not data1.empty else data['hum'].mean()
        temperature = data1['tem'].mean() if not data1.empty else data['tem'].mean()
        return temperature, humidity, delta_time
    except Exception as e:
        print(f"天气预测发生错误: {e}")
        try:
            # 获取最新数据作为温湿度
            models = joblib.load('./models/weather_map/weather_mapping_model.pkl')
            attrs = models[sign][2]
            data = load_agg_data(attrs, 5, interval='5S')
            column_names = ['time'] + [f'{var}{i + 1}' for i in range(round(len(attrs) / 2)) for var in ['hum', 'tem']]
            data.columns = column_names
            if len(column_names) > 3:  # 有多个传感器
                hum_cols = [col for col in column_names if col.startswith('hum') and col != 'hum']
                tem_cols = [col for col in column_names if col.startswith('tem') and col != 'tem']
                if hum_cols:
                    data['hum'] = data[hum_cols].mean(axis=1)
                if tem_cols:
                    data['tem'] = data[tem_cols].mean(axis=1)
            elif len(column_names) == 3:
                data.columns = ['time', 'hum', 'tem']
            data['time'] = pd.to_datetime(data['time'])
            data.fillna(0, inplace=True)
            final_data = data[data['hum'] > 0]
            humidity = final_data['hum'].mean()
            temperature = final_data['tem'].mean()
            return temperature, humidity, delta_time
        except Exception as e:
            print(f"温湿度统计发生错误: {e}")
            # 发生此错误模型判断不可用，统计一个默认值返回
            return 25, 60, delta_time


def ame_label(ame):
    ame_dict = {"红塔山(大经典1956)烟丝": 1,
                "红塔山(硬新势力)烟丝": 2,
                "红塔山(经典)烟丝": 3,
                "红塔山(硬经典)烟丝": 4,
                "红梅(黄)烟丝": 5,
                "试制烟丝": 6,
                "玉溪(初心)烟丝": 7,
                "玉溪(高配版)烟丝": 8,
                "玉溪(软)烟丝": 9,
                "玉溪(软阿诗玛)烟丝": 10,
                "玉溪(软尚善)烟丝": 11
                }
    return ame_dict.get(ame, -1)


def ame_target(ame):
    ame_dict = {"红塔山(大经典1956)烟丝": 12.2,
                "红塔山(硬新势力)烟丝": 12.2,
                "红塔山(经典)烟丝": 12.2,
                "红塔山(硬经典)烟丝": 12.2,
                "红梅(黄)烟丝": 12.4,
                "试制烟丝": 12.2,
                "玉溪(初心)烟丝": 12.4,
                "玉溪(高配版)烟丝": 12.2,
                "玉溪(软)烟丝": 12.4,
                "玉溪(软阿诗玛)烟丝": 12.4,
                "玉溪(软尚善)烟丝": 12.2
                }
    return ame_dict.get(ame, -1)


def seconds_diff(time1, time2, time_format='%Y-%m-%d %H:%M:%S'):
    if isinstance(time1, str):
        dt1 = datetime.strptime(time1, time_format)
    elif isinstance(time1, datetime):
        dt1 = time1
    else:
        raise TypeError("time1 必须是字符串或 datetime 对象")

    if isinstance(time2, str):
        dt2 = datetime.strptime(time2, time_format)
    elif isinstance(time2, datetime):
        dt2 = time2
    else:
        raise TypeError("time2 必须是字符串或 datetime 对象")

    return (dt2 - dt1).total_seconds()


if __name__ == '__main__':
    ...
    # data1 = pd.read_csv(r"../dataset/test_data/润叶主线.csv")
    # data1 = pd.read_csv(r"../dataset/test_data/烘丝主线.csv")
    # data1 = pd.read_csv(r"../dataset/test_data/超回辅线.csv")

    # data1.columns = data1.columns = [col.split('.')[-1] for col in data1.columns]
    # batchs = data1['Batch'].dropna().unique()
    # data2 = data1[data1['Batch'] == batchs[1]]
    # print(runye_data(data2))

    # data1 = pd.read_csv(r"./dataset/test_data/加香.csv")
    # data1.columns = data1.columns = [col.split('.')[-1] for col in data1.columns]
    # batchs = data1['Batch'].dropna().unique()
    # data2 = data1[data1['Batch'] == batchs[2]]
    # data3 = jiaxiang_data(data2)
    # print(data3)

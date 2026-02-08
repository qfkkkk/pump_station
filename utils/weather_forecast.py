# -*- coding: utf-8 -*-
"""
@File    :   weather_forecast.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2025/3/20         nanyuze       1.0        weather forecast
"""
import pandas as pd
import requests
from datetime import datetime, timedelta
# from data.data_mysql import write_data

time_format = '%Y-%m-%d %H:%M:%S'


def get_weather_data(latitude, longitude, start_date, end_date, mode='forecast'):
    # 解析日期
    # date_obj = datetime.strptime(date, "%Y-%m-%d")
    # # 计算前后6小时的时间点
    # start_date = (date_obj - timedelta(days=6)).strftime("%Y-%m-%d")
    # end_date = (date_obj + timedelta(days=6)).strftime("%Y-%m-%d")
    today = datetime.now().strftime("%Y-%m-%d")
    # 预测未来天气
    if (mode == 'forecast') & (start_date >= today):
        # 构建请求URL（包含温度、湿度、降水等参数）
        url = f"https://api.open-meteo.com/v1/forecast?"
        url += f"latitude={latitude}&longitude={longitude}"
        url += f"&hourly=temperature_2m,relativehumidity_2m,precipitation"
        url += f"&start_date={start_date}&end_date={end_date}"
        url += "&timezone=auto"  # 自动时区

        try:
            response = requests.get(url)
            data = response.json()

            # 提取小时数据
            hourly = data["hourly"]
            df = pd.DataFrame({
                "time": hourly["time"],
                "temperature": hourly["temperature_2m"],  # 温度
                "humidity": hourly["relativehumidity_2m"],  # 湿度
                # "precipitation": hourly["precipitation"]  # 降水量
            })
            # 转换时间列为datetime类型
            df["time"] = pd.to_datetime(df["time"])

            return df

        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    # 获取历史天气
    else:
        url = f"https://archive-api.open-meteo.com/v1/era5?"
        url += f"latitude={latitude}&longitude={longitude}"
        url += f"&start_date={start_date}&end_date={end_date}"
        url += "&hourly=temperature_2m,relativehumidity_2m"

        try:
            response = requests.get(url)
            data = response.json()
            df = pd.DataFrame(data["hourly"])
            df.columns = ["time", "temperature", "humidity"]
            return df
        except Exception as e:
            print(f"Historical data error: {e}")
            return None


if __name__ == '__main__':
    latitude = 25.01  # 纬度
    longitude = 101.54  # 经度
    start = "2025-10-29"
    end = "2025-10-29"
    mode = 'historical'  # forecast  historical
    weather_data = get_weather_data(latitude, longitude, start, end, mode)
    weather_data.dropna(inplace=True)
    # sql = "INSERT INTO model_weather_data (time, temperature, humidity) VALUES (%s, %s, %s)"
    # write_data(sql, weather_data)
    print(weather_data)

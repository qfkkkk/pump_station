#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@File    :   data_filter.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2025/12/14        Zulu       1.0        数据过滤器
"""

import pandas as pd
from pathlib import Path


class DataFilter:
    """
    数据过滤器类，用于根据配置过滤和读取数据
    """
    
    def __init__(self, file_name, config_name, type='history', model_name=None):
        """
        初始化数据过滤器
        
        参数:
            file_name: 数据文件路径
            config_name: 配置文件路径
            type: 数据类型，默认为'history'
            model_name: 模型名称
        """
        self.file_name = file_name
        self.config_name = config_name
        self.type = type
        self.model_name = model_name
        
    def run(self):
        """
        执行数据过滤
        
        返回:
            过滤后的数据DataFrame
        """
        # 直接读取CSV文件，模拟DataFilter的功能
        data_path = Path(self.file_name)
        
        if not data_path.exists():
            print(f"数据文件不存在: {data_path}")
            return None
        
        try:
            # 读取数据文件
            data = pd.read_csv(data_path)
            print(f"成功读取数据文件: {data_path}")
            print(f"数据形状: {data.shape}")
            
            # 模拟根据配置选择列
            if self.model_name == 'water_flow_predict':
                # 如果是水流预测模型，选择相关列
                flow_columns = [
                    'datetime',
                    'SSBF_ZO_Flow_ChuShui_FT102A_Instant',
                    'SSBF_ZO_Flow_ChuShui_FT102B_Instant',
                    'SSBF_ZO_Flow_ChuShui_FT102C_Instant',
                    'SSBF_ZO_Press_P_102A_Press',
                    'SSBF_ZO_Press_P_102B_Press',
                    'SSBF_ZO_Press_P_102C_Press',
                    'SSBF_ZO_Temperature_WenDu_1_Temp',
                    'SSBF_ZO_Temperature_WenDu_2_Temp',
                    'SSBF_ZO_Temperature_WenDu_3_Temp',
                    'SSBF_ZO_Flow_ChuShui_FT102A_Total',
                    'SSBF_ZO_Flow_ChuShui_FT102A_Total_FX',
                    'SSBF_ZO_Flow_ChuShui_FT102B_Total',
                    'SSBF_ZO_Flow_ChuShui_FT102C_Total'
                ]
                
                # 只保留存在的列
                available_columns = [col for col in flow_columns if col in data.columns]
                if available_columns:
                    data = data[available_columns]
                    print(f"筛选后列数: {len(available_columns)}")
            
            return data
            
        except Exception as e:
            print(f"读取数据文件失败: {e}")
            return None


# 使用示例
if __name__ == '__main__':
    # 示例用法
    filter = DataFilter(
        file_name="../dateset/data_pump_all.csv",
        config_name="../conf/pump_station.yaml",
        type="history",
        model_name="water_flow_predict"
    )
    data = filter.run()
    
    if data is not None:
        print(f"数据读取成功，共{len(data)}行，{len(data.columns)}列")
    else:
        print("数据读取失败")
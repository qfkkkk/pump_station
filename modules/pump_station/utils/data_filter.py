"""
数据筛选
"""
import pandas as pd
import numpy as np
import sys
import os
import yaml
from pathlib import Path
from .read_config import get_config

class DataFilter:
    """泵数据筛选器"""
    def __init__(self,file_name, config_name, type = 'history',model_name = 'pump_flow_head'):
        self.project_root = Path(__file__).parent.parent.parent.parent
        self.data_file = self.project_root / "dataset" / file_name
        self.config_file = self.project_root / "conf" / config_name
        self.type = type
        self.model_name = model_name
        try:
            self.points, _ = get_config(type = self.type, file_path = self.config_file, model_name=self.model_name)
            print(self.points)
        except Exception as e:
            print(f"获取点位失败: {e}")
    
    
    def read_and_filter_data(self):
        """读取CSV数据并筛选匹配的点位"""
        try:
            # 检查文件是否存在
            if not self.data_file.exists():
                raise FileNotFoundError(f"数据文件不存在: {self.data_file}")
            
            print(f"读取数据文件: {self.data_file}")
            
            # 只读取第一行来获取列名
            df_sample = pd.read_csv(self.data_file, nrows=1)
            all_columns = df_sample.columns.tolist()
            
            # 找出匹配的列
            matching_columns = []
            for point in self.points:
                # 检查点位是否在列名中
                if point in all_columns:
                    matching_columns.append(point)
                else:
                    # 使用模糊匹配（列名可能包含额外信息）
                    matching_cols = [col for col in all_columns if point in col]
                    if matching_cols:
                        matching_columns.extend(matching_cols)
            
            # 去重
            matching_columns = list(set(matching_columns))
            
            if not matching_columns:
                print("警告: 没有找到匹配的列")
                return None
            
            # 只读取需要的列和部分数据用于测试（避免内存问题）
            usecols = matching_columns
            
            # 添加时间列（如果有）
            time_columns = ['时间', 'time', 'timestamp', 'Time', 'TIME','datetime']
            for time_col in time_columns:
                if time_col in all_columns and time_col not in usecols:
                    usecols.append(time_col)
            
            # 读取数据（限制行数以测试）
            df = pd.read_csv(self.data_file, usecols=usecols)
            print(f"成功读取 {len(df)} 行数据")
            
            return df
            
        except Exception as e:
            print(f"读取数据失败: {e}")
            return None
    

    def run(self):
        """运行主流程"""
        print("开始泵数据筛选流程")
        print("="*50)
        
        # 任务1: 读取并筛选数据
        print("\n 读取并筛选数据...")
        filtered_data = self.read_and_filter_data()
        
        return filtered_data

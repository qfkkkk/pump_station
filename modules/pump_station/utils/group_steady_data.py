"""
泵组稳态数据筛选
"""
import pandas as pd
import numpy as np
import sys
import os
import yaml
from pathlib import Path
from read_config import get_config

class PumpGroupSteadyStateSelector:
    """泵组稳态数据挑选类"""
    
    def __init__(self, data):
        """
        初始化泵组稳态数据选择器
        
        Args:
            data: 包含泵组数据的DataFrame
        """
        self.data = data.copy()
        self.pump_ids = [1, 3, 5, 7, 9, 11]
        self.pump_config = {
            1: {'behind_pressure': 'SSBF_Zi_1_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_1_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_1_Instant'},
            3: {'behind_pressure': 'SSBF_Zi_3_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_3_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_3_Instant'},
            5: {'behind_pressure': 'SSBF_Zi_5_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_5_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_5_Instant'},
            7: {'behind_pressure': 'SSBF_Zi_7_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_7_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_7_Instant'},
            9: {'behind_pressure': 'SSBF_Zi_9_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_9_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_9_Instant'},
            11: {'behind_pressure': 'SSBF_Zi_11_Press_Pump_Behind_Press',
                 'front_pressure': 'SSBF_Zi_11_Press_Pump_Front_Press',
                 'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_11_Instant'}
        }
    
    def calculate_pump_heads(self):
        """计算所有泵的扬程数据"""

        for pump_id in self.pump_ids:
            config = self.pump_config[pump_id]
            behind_col = config['behind_pressure']
            front_col = config['front_pressure']
            
            if behind_col not in self.data.columns or front_col not in self.data.columns:
                print(f" 泵{pump_id}压力列不存在，跳过")
                continue
            
            # 计算扬程：H = |P_behind - P_front| × 1e6 / (1000 × 9.80665)
            pressure_diff = self.data[behind_col] - self.data[front_col]
            head = abs(pressure_diff) * 1e6 / (1000 * 9.80665)
            
            # 添加到数据中
            head_col = f'H_{pump_id}'
            self.data[head_col] = head
            
            print(f" 泵{pump_id}扬程计算完成: H = |{behind_col} - {front_col}|")
        
        return self.data
    
    def filter_single_pump_data(self):
        """过滤掉单泵运行数据"""
        print("\n 过滤单泵运行数据...")
        
        # 获取所有流量列
        flow_columns = []
        for pump_id in self.pump_ids:
            flow_col = self.pump_config[pump_id]['instant_flow']
            if flow_col in self.data.columns:
                flow_columns.append(flow_col)
        
        if not flow_columns:
            print(" 未找到流量列，跳过单泵过滤")
            return self.data
        
        # 计算运行的泵数量（流量 > 0 的泵）
        self.data['active_pumps'] = (self.data[flow_columns] > 0).sum(axis=1)
        
        # 过滤掉单泵运行的数据（active_pumps == 1）
        before_filter = len(self.data)
        multi_pump_data = self.data[self.data['active_pumps'] > 1].copy()
        after_filter = len(multi_pump_data)
        
        return multi_pump_data
    
    def calculate_group_metrics(self):
        """计算泵组总流量和平均扬程"""
        print("\n 计算泵组总流量和平均扬程...")
        
        flow_cols = [self.pump_config[pump_id]['instant_flow'] for pump_id in self.pump_ids 
                    if self.pump_config[pump_id]['instant_flow'] in self.data.columns]
        head_cols = [f'H_{pump_id}' for pump_id in self.pump_ids if f'H_{pump_id}' in self.data.columns]
        
        # 计算总流量
        self.data['total_flow'] = self.data[flow_cols].sum(axis=1)
        
        # 计算平均扬程（只计算运行泵的扬程）
        head_data = self.data[head_cols].copy()
        flow_mask = self.data[flow_cols] > 0
        
        # 将未运行泵的扬程设为NaN
        for i, flow_col in enumerate(flow_cols):
            head_col = head_cols[i]
            head_data.loc[~flow_mask[flow_col], head_col] = np.nan
        
        self.data['avg_head'] = head_data.mean(axis=1)
        
        return self.data
    
    def identify_pump_combinations(self):
        """识别不同的泵组运行组合"""
        print("\n 识别泵组运行组合...")
        
        # 获取所有流量列
        flow_cols = [self.pump_config[pump_id]['instant_flow'] for pump_id in self.pump_ids 
                    if self.pump_config[pump_id]['instant_flow'] in self.data.columns]
        
        # 创建泵组组合标识(格式如"1+3")
        self.data['pump_combination'] = ''
        for pump_id in self.pump_ids:
            flow_col = self.pump_config[pump_id]['instant_flow']
            if flow_col in self.data.columns and (self.data[flow_col] > 0).any():
                mask = self.data[flow_col] > 0
                self.data.loc[mask, 'pump_combination'] = self.data.loc[mask, 'pump_combination'] + f"{pump_id}+"
        
        # 去除末尾的"+"号
        self.data['pump_combination'] = self.data['pump_combination'].str.rstrip('+')
        
        # 处理空字符串(无泵运行的情况)
        self.data['pump_combination'] = self.data['pump_combination'].replace('', '无泵运行')
        
        # 统计组合分布
        combo_stats = self.data['pump_combination'].value_counts()
        print(f" 泵组组合分布:")
        for combo, count in combo_stats.items():
            print(f"  组合 {combo}: {count} 行")
        
        return self.data
    
    def remove_outliers_by_flow_bins(self, num_bins=20):
        """按流量分箱并去除扬程异常值(3σ原则)"""
        print(f"\n 按流量分箱({num_bins}箱)去除扬程异常值...")
        
        # 按泵组组合分组
        grouped = self.data.groupby('pump_combination')
        cleaned_data = []
        
        # 先统计各组合数量
        combo_counts = grouped.size()
        valid_combos = combo_counts[combo_counts >= 12].index
        
        # 只处理样本量足够的组合
        for combo in valid_combos:
            group = grouped.get_group(combo)
            
            # 按流量分箱（避免SettingWithCopyWarning）
            group = group.copy()
            group['flow_bin'] = pd.qcut(group['total_flow'], q=num_bins, duplicates='drop')
            
            # 在每个箱内应用3σ原则
            bin_grouped = group.groupby('flow_bin', observed=False)
            for bin_name, bin_data in bin_grouped:
                if len(bin_data) < 5:  # 小样本不处理
                    cleaned_data.append(bin_data)
                    continue
                
                # 计算扬程的均值和标准差
                mean_h = bin_data['avg_head'].mean()
                std_h = bin_data['avg_head'].std()
                
                # 定义正常范围(μ ± 3σ)
                lower_bound = mean_h - 3 * std_h
                upper_bound = mean_h + 3 * std_h
                
                # 过滤异常值
                normal_data = bin_data[
                    (bin_data['avg_head'] >= lower_bound) & 
                    (bin_data['avg_head'] <= upper_bound)
                ]
                
                cleaned_data.append(normal_data)
                
                # 打印异常值信息
                outliers = len(bin_data) - len(normal_data)
                if outliers > 0:
                    print(f"  组合 {combo} 流量箱 {bin_name}: 移除 {outliers} 个扬程异常值")
        
        # 统计被过滤的组合
        removed_combos = combo_counts[combo_counts < 12]
        if len(removed_combos) > 0:
            print(f"\n 过滤样本量不足的组合(<12行):")
            for combo, count in removed_combos.items():
                print(f"  组合 {combo}: {count} 行")
        
        # 合并所有清洗后的数据
        cleaned_df = pd.concat(cleaned_data)
        removed = len(self.data) - len(cleaned_df)
        print(f" 共移除异常数据: {removed} 行 ({removed / len(self.data) * 100:.2f}%)")
        
        return cleaned_df
    
    def select_steady_state(self, window_size='5min', min_flow=1, flow_std_thresh=0.03, head_std_thresh=0.5):
        """挑选泵组稳态数据"""
        print(f"\n 挑选泵组稳态数据 (窗口: {window_size})...")
        
        # 确保有时间列
        time_col = next((col for col in ['时间', 'time', 'timestamp', 'Time', 'TIME', 'datetime'] 
                        if col in self.data.columns), None)
        
        if not time_col:
            print("未找到时间列")
            return pd.DataFrame()
        
        # 设置时间索引
        data_time = self.data.copy()
        data_time[time_col] = pd.to_datetime(data_time[time_col])
        data_time = data_time.set_index(time_col).sort_index()
        
        # 筛选满足最小流量的数据
        pump_on_data = data_time[data_time['total_flow'] >= min_flow].copy()
        
        if len(pump_on_data) == 0:
            print(f"没有满足最小流量({min_flow} m³/h)的数据")
            return pd.DataFrame()
        
        # 计算滚动统计
        rolling = pump_on_data.rolling(window_size)
        pump_on_data['flow_mean'] = rolling['total_flow'].mean()
        pump_on_data['flow_std'] = rolling['total_flow'].std()
        pump_on_data['head_mean'] = rolling['avg_head'].mean()
        pump_on_data['head_std'] = rolling['avg_head'].std()
        
        # 应用稳态条件
        flow_steady = pump_on_data['flow_std'] <= np.maximum(flow_std_thresh * np.abs(pump_on_data['flow_mean']), 2)
        head_steady = pump_on_data['head_std'] <= np.maximum(flow_std_thresh * np.abs(pump_on_data['head_mean']), head_std_thresh)
        valid_window = ~pump_on_data['flow_std'].isna() & ~pump_on_data['head_std'].isna()
        
        steady_mask = flow_steady & head_steady & valid_window
        steady_data = pump_on_data[steady_mask].copy()
        
        # 识别泵组组合
        steady_data = self.identify_pump_combinations()
        
        # 去除异常值
        steady_data = self.remove_outliers_by_flow_bins(num_bins=20)
        
        print(f"找到泵组稳态数据: {len(steady_data)} 行")
        return steady_data
    
    def run(self, window_size='5min'):
        """执行完整的泵组稳态数据挑选流程""" 
        # 1. 计算各泵扬程
        self.calculate_pump_heads()
        
        # 2. 过滤单泵运行数据
        self.data = self.filter_single_pump_data()
        
        # 3. 计算泵组指标
        self.calculate_group_metrics()
        
        # 4. 挑选稳态数据
        steady_data = self.select_steady_state(window_size=window_size)
        
        if len(steady_data) > 0:
            # 保存结果
            output_path = Path(__file__).parent.parent.parent.parent / "dataset" / "pump_group_steady_data.csv"
            steady_data.reset_index().to_csv(output_path, index=False)
            print(f"\n 泵组稳态数据已保存到: {output_path}")
        
        return steady_data



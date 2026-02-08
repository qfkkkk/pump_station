"""
流量稳态数据
"""
import pandas as pd
import numpy as np
import sys
import os
import yaml
import json
from pathlib import Path
# from read_config import get_config


class PumpGroupPowerSteadySelector:
    """泵组功耗稳态数据挑选类"""
    
    def __init__(self, data):
        """
        初始化泵组功耗稳态数据选择器
        
        Args:
            data: 包含泵组数据的DataFrame
        """
        self.data = data.copy()
        self.pump_ids = [1, 3, 5, 7, 9, 11]
        self.power_config = {
            1: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_1_Instant',
                'power': 'CanShu_DSC_YC_YC_6204_P'},
            3: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_3_Instant',
                'power': 'CanShu_DSC_YC_YC_6206_P'},
            5: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_5_Instant',
                'power': 'CanShu_DSC_YC_YC_6107_P'},
            7: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_7_Instant',
                'power': 'CanShu_DSC_YC_YC_6109_P'},
            9: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_9_Instant',
                'power': 'CanShu_DSC_YC_YC_6208_P'},
            11: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_11_Instant',
                 'power': 'CanShu_DSC_YC_YC_6111_P'}
        }
    
    def calculate_group_power_and_flow(self):
        """计算泵组总功耗和总流量"""
        print("\n 计算泵组总功耗和总流量...")
        
        # 获取所有流量和功耗列
        flow_cols = []
        power_cols = []
        
        for pump_id in self.pump_ids:
            config = self.power_config[pump_id]
            if config['instant_flow'] in self.data.columns:
                flow_cols.append(config['instant_flow'])
            if config['power'] in self.data.columns:
                power_cols.append(config['power'])
        
        # 计算总流量（所有泵的流量和）
        self.data['total_flow'] = self.data[flow_cols].sum(axis=1)
        
        # 计算总功耗（所有泵的功耗和）
        self.data['total_power'] = self.data[power_cols].sum(axis=1)

        return self.data
    
    def filter_single_pump_operation(self, min_flow_threshold=1):
        """过滤掉单泵运行数据"""
        # 获取所有流量列
        flow_cols = []
        for pump_id in self.pump_ids:
            flow_col = self.power_config[pump_id]['instant_flow']
            if flow_col in self.data.columns:
                flow_cols.append(flow_col)
        
        if not flow_cols:
            print(" 未找到流量列，跳过单泵过滤")
            return self.data
        
        # 计算运行的泵数量（流量 > min_flow_threshold 的泵）
        self.data['active_pumps'] = (self.data[flow_cols] > min_flow_threshold).sum(axis=1)
        
        # 过滤掉单泵运行的数据（active_pumps == 1）
        before_filter = len(self.data)
        multi_pump_data = self.data[self.data['active_pumps'] > 1].copy()
        after_filter = len(multi_pump_data)
        
        return multi_pump_data
    
    def identify_pump_combinations(self):
        """识别不同的泵组运行组合"""
        
        # 获取所有流量列
        flow_cols = []
        for pump_id in self.pump_ids:
            flow_col = self.power_config[pump_id]['instant_flow']
            if flow_col in self.data.columns:
                flow_cols.append(flow_col)
        
        # 创建泵组组合标识(格式如"1+3")
        self.data['pump_combination'] = ''
        for pump_id in self.pump_ids:
            flow_col = self.power_config[pump_id]['instant_flow']
            if flow_col in self.data.columns and (self.data[flow_col] > 0).any():
                mask = self.data[flow_col] > 0
                self.data.loc[mask, 'pump_combination'] = self.data.loc[mask, 'pump_combination'] + f"{pump_id}+"
        
        # 去除末尾的"+"号
        self.data['pump_combination'] = self.data['pump_combination'].str.rstrip('+')
        
        # 统计组合分布
        combo_stats = self.data['pump_combination'].value_counts()
        print(f" 泵组组合分布:")
        for combo, count in combo_stats.items():
            print(f"  组合 {combo}: {count} 行")
        
        return self.data
    
    def select_steady_state(self, window_size='5min', min_flow=1, 
                          flow_std_thresh=0.03, power_std_thresh=0.5):
        """挑选泵组稳态数据"""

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
        pump_on_data['power_mean'] = rolling['total_power'].mean()
        pump_on_data['power_std'] = rolling['total_power'].std()
        
        # 计算稳态条件
        abs_flow_mean = np.abs(pump_on_data['flow_mean'])
        abs_power_mean = np.abs(pump_on_data['power_mean'])
        
        # 流量稳态条件
        flow_std_threshold_value = np.maximum(flow_std_thresh * abs_flow_mean, 2)
        flow_steady = pump_on_data['flow_std'] <= flow_std_threshold_value
        
        # 功耗稳态条件
        power_std_threshold_value = np.maximum(flow_std_thresh * abs_power_mean, power_std_thresh)
        power_steady = pump_on_data['power_std'] <= power_std_threshold_value
        
        # 窗口有效条件
        window_valid = ~pump_on_data['flow_std'].isna() & ~pump_on_data['power_std'].isna()
        
        # 组合所有条件
        steady_mask = flow_steady & power_steady & window_valid
        steady_data = pump_on_data[steady_mask].copy()
        
        print(f"找到泵组稳态数据: {len(steady_data)} 行")
        return steady_data
    
    def remove_outliers_by_flow_bins(self, steady_data, num_bins=20):
        """按流量分箱并去除功耗异常值(3σ原则)"""
        
        # 按泵组组合分组
        grouped = steady_data.groupby('pump_combination')
        cleaned_data = []
        
        # 先统计各组合数量
        combo_counts = grouped.size()
        valid_combos = combo_counts[combo_counts >= 12].index
        
        # 只处理样本量足够的组合
        for combo in valid_combos:
            group = grouped.get_group(combo)
            
            # 按流量分箱
            group = group.copy()
            group['flow_bin'] = pd.qcut(group['total_flow'], q=num_bins, duplicates='drop')
            
            # 在每个箱内应用3σ原则
            bin_grouped = group.groupby('flow_bin', observed=False)
            for bin_name, bin_data in bin_grouped:
                if len(bin_data) < 5:  # 小样本不处理
                    cleaned_data.append(bin_data)
                    continue
                
                # 计算功耗的均值和标准差
                mean_p = bin_data['total_power'].mean()
                std_p = bin_data['total_power'].std()
                
                # 定义正常范围(μ ± 3σ)
                lower_bound = mean_p - 3 * std_p
                upper_bound = mean_p + 3 * std_p
                
                # 过滤异常值
                normal_data = bin_data[
                    (bin_data['total_power'] >= lower_bound) & 
                    (bin_data['total_power'] <= upper_bound)
                ]
                
                cleaned_data.append(normal_data)
                
                # 打印异常值信息
                outliers = len(bin_data) - len(normal_data)
                if outliers > 0:
                    print(f"  组合 {combo} 流量箱 {bin_name}: 移除 {outliers} 个功耗异常值")
        
        # 统计被过滤的组合
        removed_combos = combo_counts[combo_counts < 12]
        if len(removed_combos) > 0:
            print(f"\n 过滤样本量不足的组合(<12行):")
            for combo, count in removed_combos.items():
                print(f"  组合 {combo}: {count} 行")
        
        # 合并所有清洗后的数据
        cleaned_df = pd.concat(cleaned_data)
        removed = len(steady_data) - len(cleaned_df)
        print(f"共移除功耗异常数据: {removed} 行 ({removed / len(steady_data) * 100:.2f}%)")
        
        return cleaned_df
    
    def run(self, window_size='5min'):
        """执行完整的泵组功耗稳态数据挑选流程"""
        
        # 1. 计算总功耗和总流量
        self.calculate_group_power_and_flow()
        
        # 2. 过滤单泵运行数据
        self.data = self.filter_single_pump_operation()
        
        # 3. 识别泵组组合
        self.identify_pump_combinations()
        
        # 4. 挑选稳态数据
        steady_data = self.select_steady_state(window_size=window_size)
        
        if len(steady_data) == 0:
            print("未找到稳态数据")
            return pd.DataFrame()
        
        # 5. 去除异常值
        steady_data = self.remove_outliers_by_flow_bins(steady_data, num_bins=20)
        
        if len(steady_data) > 0:
            # 保存结果
            output_path = Path(__file__).parent.parent.parent.parent / "dataset" / "pump_group_power_steady_data.csv"
            steady_data.reset_index().to_csv(output_path, index=False)
            print(f"\n 泵组功耗稳态数据已保存到: {output_path}")
            
            print(f"\n 最终稳态数据统计:")
            print(f"  总数据行数: {len(steady_data)}")
            print(f"  各组合数据分布:")
            combo_counts = steady_data['pump_combination'].value_counts()
            for combo, count in combo_counts.items():
                avg_power = steady_data[steady_data['pump_combination'] == combo]['total_power'].mean()
                print(f"    组合 {combo}: {count} 行, 平均总功耗: {avg_power:.2f}")
        
        return steady_data

class SinglePumpPowerSteadySelector:
    """单泵功耗稳态数据挑选类"""
    
    def __init__(self, data):
        """
        初始化单泵功耗稳态数据选择器
        
        Args:
            data: 包含泵组数据的DataFrame
        """
        self.data = data.copy()
        self.pump_ids = [1, 3, 5, 7, 9, 11]
        self.power_config = {
            1: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_1_Instant',
                'power': 'CanShu_DSC_YC_YC_6204_P'},
            3: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_3_Instant',
                'power': 'CanShu_DSC_YC_YC_6206_P'},
            5: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_5_Instant',
                'power': 'CanShu_DSC_YC_YC_6107_P'},
            7: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_7_Instant',
                'power': 'CanShu_DSC_YC_YC_6109_P'},
            9: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_9_Instant',
                'power': 'CanShu_DSC_YC_YC_6208_P'},
            11: {'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_11_Instant',
                 'power': 'CanShu_DSC_YC_YC_6111_P'}
        }
    
    def identify_single_pump_operation(self, min_flow_threshold=1):
        """识别单泵运行数据"""
        print("\n 识别单泵运行数据...")
        
        # 检查必要列是否存在
        missing_columns = []
        for pump_id in self.pump_ids:
            config = self.power_config[pump_id]
            for col in ['instant_flow', 'power']:
                if config[col] not in self.data.columns:
                    missing_columns.append(config[col])
        
        if missing_columns:
            print(f"缺失列: {set(missing_columns)}")
            return self.data
        
        # 为每个泵创建运行状态列
        for pump_id in self.pump_ids:
            config = self.power_config[pump_id]
            flow_col = config['instant_flow']
            running_col = f'pump_{pump_id}_running'
            self.data[running_col] = self.data[flow_col] > min_flow_threshold
        
        # 识别单泵运行状态
        single_pump_results = []
        
        for pump_id in self.pump_ids:
            # 构建条件：当前泵运行，其他泵都不运行
            conditions = [f"pump_{pump_id}_running == True"]
            
            for other_id in self.pump_ids:
                if other_id != pump_id:
                    conditions.append(f"pump_{other_id}_running == False")
            
            # 合并条件
            condition_str = ' & '.join(conditions)
            
            try:
                pump_mask = self.data.eval(condition_str)
                single_pump_stats = pump_mask.sum()
                
                if single_pump_stats > 0:
                    print(f"泵{pump_id}单泵运行数据: {single_pump_stats} 条")
                    pump_data = self.data[pump_mask].copy()
                    pump_data['pump_id'] = pump_id
                    single_pump_results.append(pump_data)
                else:
                    print(f"泵{pump_id}无单泵运行数据")
                    
            except Exception as e:
                print(f"泵{pump_id}条件评估失败: {e}")
        
        # 合并所有单泵数据
        if single_pump_results:
            all_single_data = pd.concat(single_pump_results, ignore_index=True)
            print(f"总单泵运行数据: {len(all_single_data)} 条")
            return all_single_data
        else:
            print("未找到单泵运行数据")
            return pd.DataFrame()
    
    def select_steady_state_data(self, window_size='5min', min_flow=1, 
                               flow_std_thresh=0.03, power_std_thresh=0.5):
        """挑选单泵稳态数据"""
        print(f"\n 挑选单泵稳态数据 (窗口: {window_size})...")
        
        # 识别单泵运行数据
        single_pump_data = self.identify_single_pump_operation(min_flow)
        
        if len(single_pump_data) == 0:
            print("没有单泵运行数据")
            return pd.DataFrame()
        
        # 确保有时间列
        time_col = next((col for col in ['时间', 'time', 'timestamp', 'Time', 'TIME', 'datetime'] 
                        if col in single_pump_data.columns), None)
        
        if not time_col:
            print("未找到时间列")
            return pd.DataFrame()
        
        # 设置时间索引
        data_with_time = single_pump_data.copy()
        data_with_time[time_col] = pd.to_datetime(data_with_time[time_col])
        data_with_time = data_with_time.set_index(time_col).sort_index()
        
        steady_state_results = []
        
        for pump_id in self.pump_ids:
            print(f"\n 分析泵{pump_id}稳态数据...")
            
            # 筛选该泵的单泵运行数据
            pump_data = data_with_time[data_with_time['pump_id'] == pump_id].copy()
            
            if len(pump_data) == 0:
                print(f"泵{pump_id}无单泵运行数据")
                continue
            
            # 获取对应列名
            config = self.power_config[pump_id]
            flow_col = config['instant_flow']
            power_col = config['power']
            
            # 计算滚动统计量
            flow_rolling = pump_data[flow_col].rolling(window_size, min_periods=1)
            power_rolling = pump_data[power_col].rolling(window_size, min_periods=1)
            
            pump_data['flow_mean'] = flow_rolling.mean()
            pump_data['flow_std'] = flow_rolling.std()
            pump_data['power_mean'] = power_rolling.mean()
            pump_data['power_std'] = power_rolling.std()
            
            # 计算稳态条件
            abs_flow_mean = np.abs(pump_data['flow_mean'])
            abs_power_mean = np.abs(pump_data['power_mean'])
            
            # 流量稳态条件：std(q) ≤ max(0.03 × mean(|q|), 2)
            flow_std_threshold_value = np.maximum(flow_std_thresh * abs_flow_mean, 2)
            flow_steady = pump_data['flow_std'] <= flow_std_threshold_value
            
            # 功耗稳态条件：std(P) ≤ max(0.03 × mean(|P|), 0.5)
            power_std_threshold_value = np.maximum(flow_std_thresh * abs_power_mean, power_std_thresh)
            power_steady = pump_data['power_std'] <= power_std_threshold_value
            
            # 泵开启条件
            pump_on = pump_data[flow_col] >= min_flow
            
            # 窗口有效条件
            window_valid = ~pump_data['flow_std'].isna() & ~pump_data['power_std'].isna()
            
            # 组合所有条件
            steady_state_mask = flow_steady & power_steady & pump_on & window_valid
            
            steady_count = steady_state_mask.sum()
            print(f"泵{pump_id}稳态数据: {steady_count} 条")
            
            if steady_count > 0:
                steady_data = pump_data[steady_state_mask].copy()
                steady_data['pump_id'] = pump_id
                steady_state_results.append(steady_data)
        
        # 合并所有泵的稳态数据
        if steady_state_results:
            all_steady_data = pd.concat(steady_state_results, ignore_index=True)
            total_steady = len(all_steady_data)
            print(f"\n 单泵稳态数据挑选完成! 共选出 {total_steady} 条稳态数据")
            
            # 分析稳态数据分布
            print("\n 稳态数据分布:")
            steady_counts = all_steady_data['pump_id'].value_counts().sort_index()
            for pump_id, count in steady_counts.items():
                print(f"  泵{pump_id}: {count} 条")
            
            return all_steady_data
        else:
            print("未找到符合条件的稳态数据")
            return pd.DataFrame()
    
    def remove_power_outliers_by_flow_bins(self, steady_data, num_bins=20):
        """按流量分箱并去除功耗异常值(3σ原则)"""
        print(f"\n 按流量分箱({num_bins}箱)去除功耗异常值...")
        
        cleaned_data = []
        
        # 按泵号分组
        grouped = steady_data.groupby('pump_id')
        
        for pump_id, group in grouped:
            if len(group) < 10:  # 样本量过小不处理
                cleaned_data.append(group)
                continue
            
            # 获取对应列名
            config = self.power_config[pump_id]
            flow_col = config['instant_flow']
            power_col = config['power']
            
            # 按流量分箱
            group = group.copy()
            group['flow_bin'] = pd.qcut(group[flow_col], q=num_bins, duplicates='drop')
            
            # 在每个箱内应用3σ原则
            bin_grouped = group.groupby('flow_bin', observed=False)
            for bin_name, bin_data in bin_grouped:
                if len(bin_data) < 5:  # 小样本不处理
                    cleaned_data.append(bin_data)
                    continue
                
                # 计算功耗的均值和标准差
                mean_p = bin_data[power_col].mean()
                std_p = bin_data[power_col].std()
                
                # 定义正常范围(μ ± 3σ)
                lower_bound = mean_p - 3 * std_p
                upper_bound = mean_p + 3 * std_p
                
                # 过滤异常值
                normal_data = bin_data[
                    (bin_data[power_col] >= lower_bound) & 
                    (bin_data[power_col] <= upper_bound)
                ]
                
                cleaned_data.append(normal_data)
                
                # 打印异常值信息
                outliers = len(bin_data) - len(normal_data)
                if outliers > 0:
                    print(f"  泵{pump_id} 流量箱 {bin_name}: 移除 {outliers} 个功耗异常值")
        
        # 合并所有清洗后的数据
        cleaned_df = pd.concat(cleaned_data)
        removed = len(steady_data) - len(cleaned_df)
        print(f"共移除功耗异常数据: {removed} 行 ({removed/len(steady_data)*100:.2f}%)")
        
        return cleaned_df
    
    def run(self, window_size='5min'):
        """执行完整的单泵功耗稳态数据挑选流程"""

        # 1. 挑选稳态数据
        steady_data = self.select_steady_state_data(window_size=window_size)
        
        if len(steady_data) == 0:
            print("未找到稳态数据")
            return pd.DataFrame()
        
        # 2. 去除功耗异常值
        steady_data = self.remove_power_outliers_by_flow_bins(steady_data, num_bins=20)
        
        if len(steady_data) > 0:
            # 保存结果
            output_path = Path(__file__).parent.parent.parent.parent / "dataset" / "single_pump_power_steady_data.csv"
            steady_data.to_csv(output_path, index=False)
            print(f"\n 单泵功耗稳态数据已保存到: {output_path}")
            
            print(f"\n 最终稳态数据统计:")
            print(f"  总数据行数: {len(steady_data)}")
            print(f"  各泵数据分布:")
            pump_counts = steady_data['pump_id'].value_counts().sort_index()
            for pump_id, count in pump_counts.items():
                config = self.power_config[pump_id]
                avg_power = steady_data[steady_data['pump_id'] == pump_id][config['power']].mean()
                print(f"    泵{pump_id}: {count} 行, 平均功耗: {avg_power:.2f}")
        
        return steady_data

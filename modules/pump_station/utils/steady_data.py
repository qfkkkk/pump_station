"""
稳态数据挑选
"""
import pandas as pd
import numpy as np
import sys
import os
import yaml
from pathlib import Path
# from read_config import get_config


class SteadyStateDataSelector:
    """稳态数据挑选类"""
    
    def __init__(self, data):
        """
        初始化稳态数据选择器
        
        Args:
            data: 包含泵组数据的DataFrame
        """
        self.data = data.copy()
        self.pump_ids = [1, 3, 5, 7, 9, 11]
        self.pump_config = {
            1: {
                'behind_pressure': 'SSBF_Zi_1_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_1_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_1_Instant'
            },
            3: {
                'behind_pressure': 'SSBF_Zi_3_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_3_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_3_Instant'
            },
            5: {
                'behind_pressure': 'SSBF_Zi_5_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_5_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_5_Instant'
            },
            7: {
                'behind_pressure': 'SSBF_Zi_7_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_7_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_7_Instant'
            },
            9: {
                'behind_pressure': 'SSBF_Zi_9_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_9_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_9_Instant'
            },
            11: {
                'behind_pressure': 'SSBF_Zi_11_Press_Pump_Behind_Press',
                'front_pressure': 'SSBF_Zi_11_Press_Pump_Front_Press',
                'instant_flow': 'SSBF_ZO_Flow_ChuShuiGuan_11_Instant'
            }
        }
    
    def calculate_head_for_all_pumps(self):
        """计算所有泵的扬程数据"""
        print(" 计算各泵扬程数据...")
        
        for pump_id in self.pump_ids:
            config = self.pump_config[pump_id]
            behind_col = config['behind_pressure']
            front_col = config['front_pressure']
            
            # 检查列是否存在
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
    
    def identify_single_pump_operation(self, min_flow_threshold=1):
        """
        识别单泵运行数据
        
        Args:
            min_flow_threshold: 泵开启的最小流量阈值 (m³/h)
        """
        print("\n 识别单泵运行数据...")
        
        # 为每个泵创建运行状态列
        for pump_id in self.pump_ids:
            config = self.pump_config[pump_id]
            flow_col = config['instant_flow']
            
            if flow_col not in self.data.columns:
                continue
            
            # 判断泵是否运行
            running_col = f'pump_{pump_id}_running'
            self.data[running_col] = self.data[flow_col] > min_flow_threshold
        
        # 识别单泵运行状态
        single_pump_mask = self.data.index.isin([])  # 空索引
        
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
                    print(f" 泵{pump_id}单泵运行数据: {single_pump_stats} 条")
                    single_pump_mask = single_pump_mask | pump_mask
                else:
                    print(f" 泵{pump_id}无单泵运行数据")
                    
            except Exception as e:
                print(f" 泵{pump_id}条件评估失败: {e}")
        
        # 标记单泵运行数据
        self.data['single_pump_operation'] = single_pump_mask
        total_single_pump = single_pump_mask.sum()
        print(f" 总单泵运行数据: {total_single_pump} 条")
        
        return self.data
    
    def select_steady_state_data(self, window_size='5min', 
                               flow_std_threshold=0.03, head_std_threshold=0.5,
                               min_flow_threshold=1):
        """
        挑选稳态数据
        
        Args:
            window_size: 滚动窗口大小
            flow_std_threshold: 流量标准差阈值系数
            head_std_threshold: 扬程标准差阈值基数
            min_flow_threshold: 最小流量阈值
        """
        print(f"\n 挑选稳态数据 (窗口大小: {window_size})...")
        
        # 确保有时间列
        time_columns = ['时间', 'time', 'timestamp', 'Time', 'TIME', 'datetime']
        time_col = None
        for col in time_columns:
            if col in self.data.columns:
                time_col = col
                break
        
        if time_col is None:
            print(" 未找到时间列，检查数据质量")
            return self.data
        
        # 将时间列设为索引
        data_with_time = self.data.copy()
        try:
            data_with_time[time_col] = pd.to_datetime(data_with_time[time_col])
            data_with_time = data_with_time.set_index(time_col).sort_index()
        except Exception as e:
            print(f" 时间列处理失败: {e}")
            return self.data
        
        # 筛选单泵运行数据
        single_pump_data = data_with_time[data_with_time['single_pump_operation']].copy()
        
        steady_state_results = []
        
        for pump_id in self.pump_ids:
            print(f"\n 分析泵{pump_id}稳态数据...")
            
            # 获取泵相关列
            config = self.pump_config[pump_id]
            flow_col = config['instant_flow']
            head_col = f'H_{pump_id}'
            running_col = f'pump_{pump_id}_running'
            
            if flow_col not in single_pump_data.columns or head_col not in single_pump_data.columns:
                print(f" 泵{pump_id}数据列不完整，跳过")
                continue
            
            # 筛选该泵的单泵运行数据
            pump_data = single_pump_data[single_pump_data[running_col]].copy()
            
            if len(pump_data) == 0:
                print(f" 泵{pump_id}无单泵运行数据")
                continue
            
            # 计算滚动统计量
            flow_rolling = pump_data[flow_col].rolling(window_size, min_periods=1)
            head_rolling = pump_data[head_col].rolling(window_size, min_periods=1)
            
            pump_data['flow_mean'] = flow_rolling.mean()
            pump_data['flow_std'] = flow_rolling.std()
            pump_data['head_mean'] = head_rolling.mean()
            pump_data['head_std'] = head_rolling.std()
            
            # 计算稳态条件
            abs_flow_mean = np.abs(pump_data['flow_mean'])
            abs_head_mean = np.abs(pump_data['head_mean'])
            
            # 流量稳态条件
            flow_std_threshold_value = np.maximum(flow_std_threshold * abs_flow_mean, flow_std_threshold * 2)
            flow_steady = pump_data['flow_std'] <= flow_std_threshold_value
            
            # 扬程稳态条件
            head_std_threshold_value = np.maximum(flow_std_threshold * abs_head_mean, head_std_threshold)
            head_steady = pump_data['head_std'] <= head_std_threshold_value
            
            # 泵开启条件
            pump_on = pump_data[flow_col] >= min_flow_threshold
            
            # 窗口有效条件（至少有数据）
            window_valid = ~pump_data['flow_std'].isna() & ~pump_data['head_std'].isna()
            
            # 组合所有条件
            steady_state_mask = flow_steady & head_steady & pump_on & window_valid
            
            steady_count = steady_state_mask.sum()
            print(f" 泵{pump_id}稳态数据: {steady_count} 条")
            
            if steady_count > 0:
                steady_data = pump_data[steady_state_mask].copy()
                steady_data['pump_id'] = pump_id
                steady_state_results.append(steady_data)
        
        # 合并所有泵的稳态数据
        if steady_state_results:
            all_steady_data = pd.concat(steady_state_results, ignore_index=True)
            total_steady = len(all_steady_data)
            print(f"\n 稳态数据挑选完成! 共选出 {total_steady} 条稳态数据")
            
            # 分析稳态数据分布
            print("\n 稳态数据分布:")
            steady_counts = all_steady_data['pump_id'].value_counts().sort_index()
            for pump_id, count in steady_counts.items():
                print(f"  泵{pump_id}: {count} 条")
            
            return all_steady_data
        else:
            print(" 未找到符合条件的稳态数据")
            return pd.DataFrame()
    
    def remove_outliers_by_q_binning(self, steady_data, num_bins=20, sigma_threshold=3):
        """
        基于Q分箱和3西格玛原则去除异常数据
        
        Args:
            steady_data: 稳态数据DataFrame
            num_bins: 分箱数量，默认为20
            sigma_threshold: 西格玛阈值，默认为3
            
        Returns:
            去除异常后的数据
        """
        print(f"\n 基于Q分箱和{sigma_threshold}西格玛原则去除异常数据...")
        
        if len(steady_data) == 0:
            print(" 稳态数据为空，跳过异常数据去除")
            return steady_data
        
        cleaned_data_list = []
        total_removed = 0
        
        # 按照泵ID分组处理
        pump_ids = steady_data['pump_id'].unique()
        
        for pump_id in pump_ids:
            print(f"\n 处理泵{pump_id}的数据...")
            pump_data = steady_data[steady_data['pump_id'] == pump_id].copy()
            
            # 获取该泵的流量列名
            config = self.pump_config.get(pump_id, {})
            flow_col = config.get('instant_flow', 'instant_flow')
            head_col = f'H_{pump_id}'
            
            if flow_col not in pump_data.columns or head_col not in pump_data.columns:
                print(f" 泵{pump_id}缺少必要数据列: {flow_col} 或 {head_col}")
                cleaned_data_list.append(pump_data)
                continue
            
            # 按照Q值进行分箱
            try:
                # 使用pd.qcut进行等频分箱
                pump_data['q_bin'] = pd.qcut(pump_data[flow_col], num_bins, duplicates='drop')
                
                # 如果分箱数量少于预期，调整分箱策略
                actual_bins = len(pump_data['q_bin'].cat.categories)
                if actual_bins < num_bins:
                    print(f" 泵{pump_id}可用数据较少，实际分箱数: {actual_bins}")
                
                print(f" 泵{pump_id}成功创建 {actual_bins} 个分箱")
                
            except Exception as e:
                print(f" 泵{pump_id}分箱失败: {e}")
                cleaned_data_list.append(pump_data)
                continue
            
            # 在每个分箱内去除H值的异常数据
            pump_cleaned_data = pd.DataFrame()
            bins_removed_count = 0
            
            for bin_category in pump_data['q_bin'].cat.categories:
                bin_data = pump_data[pump_data['q_bin'] == bin_category].copy()
                
                if len(bin_data) < 3:  # 至少需要3个数据点才能计算标准差
                    print(f"   分箱 {bin_category}: 数据点过少({len(bin_data)})，跳过异常检测")
                    pump_cleaned_data = pd.concat([pump_cleaned_data, bin_data], ignore_index=True)
                    continue
                
                # 计算该分箱内H值的统计量
                h_values = bin_data[head_col].values
                h_mean = np.mean(h_values)
                h_std = np.std(h_values)
                
                # 3西格玛异常检测
                lower_bound = h_mean - sigma_threshold * h_std
                upper_bound = h_mean + sigma_threshold * h_std
                
                # 标记异常值
                outlier_mask = (h_values < lower_bound) | (h_values > upper_bound)
                normal_mask = ~outlier_mask
                
                outliers_count = np.sum(outlier_mask)
                normal_count = np.sum(normal_mask)
                
                if outliers_count > 0:
                    print(f"   分箱 {bin_category}: 去除 {outliers_count} 个异常值")
                    bins_removed_count += outliers_count
                    
                    # 只保留正常数据
                    normal_data = bin_data[normal_mask].copy()
                    pump_cleaned_data = pd.concat([pump_cleaned_data, normal_data], ignore_index=True)
                else:
                    print(f"   分箱 {bin_category}: 无异常值")
                    pump_cleaned_data = pd.concat([pump_cleaned_data, bin_data], ignore_index=True)
            
            # 移除临时列
            if 'q_bin' in pump_cleaned_data.columns:
                pump_cleaned_data = pump_cleaned_data.drop('q_bin', axis=1)
            
            print(f" 泵{pump_id}去除异常完成: 移除了 {bins_removed_count} 个异常数据点")
            print(f" 泵{pump_id}处理前数据量: {len(pump_data)}")
            print(f" 泵{pump_id}处理后数据量: {len(pump_cleaned_data)}")
            
            total_removed += bins_removed_count
            cleaned_data_list.append(pump_cleaned_data)
        
        # 合并所有泵的清洗后数据
        cleaned_data = pd.concat(cleaned_data_list, ignore_index=True)
        
        print(f"\n 异常数据去除完成!")
        print(f"总去除异常数据点: {total_removed}")
        print(f"清洗前数据总量: {len(steady_data)}")
        print(f"清洗后数据总量: {len(cleaned_data)}")
        print(f"去除比例: {total_removed/len(steady_data)*100:.2f}%")
        
        # 分析各泵数据分布变化
        print("\n 各泵数据分布变化:")
        original_counts = steady_data['pump_id'].value_counts().sort_index()
        cleaned_counts = cleaned_data['pump_id'].value_counts().sort_index()
        
        for pump_id in original_counts.index:
            original_count = original_counts[pump_id]
            cleaned_count = cleaned_counts.get(pump_id, 0)
            removed_count = original_count - cleaned_count
            removal_rate = removed_count / original_count * 100 if original_count > 0 else 0
            
            print(f"  泵{pump_id}: {original_count} → {cleaned_count} (去除 {removed_count}, {removal_rate:.2f}%)")
        
        return cleaned_data
    
    def run_steady_state_selection(self, window_size='5min', remove_outliers=False, num_bins=20, sigma_threshold=3):
        """运行完整的稳态数据挑选流程"""
        from pathlib import Path
        
        print("="*60)
        print("稳态数据挑选流程开始")
        print("="*60)
        
        # 步骤1: 计算扬程
        self.calculate_head_for_all_pumps()
        
        # 步骤2: 识别单泵运行数据
        self.identify_single_pump_operation()
        
        # 步骤3: 挑选稳态数据
        steady_data = self.select_steady_state_data(window_size=window_size)
        
        if len(steady_data) > 0:
            # 步骤4: 可选的异常数据去除
            if remove_outliers:
                print("\n" + "="*60)
                print("启动异常数据去除流程")
                print("="*60)
                steady_data = self.remove_outliers_by_q_binning(
                    steady_data, 
                    num_bins=num_bins, 
                    sigma_threshold=sigma_threshold
                )
            
            # 保存稳态数据
            project_root = Path(__file__).parent.parent.parent.parent
            output_file = project_root / "dataset" / "steady_state_pump_data.csv"
            steady_data.to_csv(output_file, index=False)
            print(f"\n 稳态数据已保存到: {output_file}")
        
        return steady_data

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
        print("\n 计算各泵扬程数据...")
        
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
        
        print(f" 过滤前数据: {before_filter} 行")
        print(f" 过滤后数据: {after_filter} 行")
        print(f" 移除单泵运行数据: {before_filter - after_filter} 行")
        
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
        print(f" 共移除异常数据: {removed} 行 ({removed/len(self.data)*100:.2f}%)")
        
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
        print("="*60)
        print("开始泵组稳态数据挑选流程")
        print("="*60)
        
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


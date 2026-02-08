"""
流量数据读取与处理
"""
import pandas as pd
import numpy as np
import sys
import os
import yaml
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams['font.sans-serif'] = ['STFangsong']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('ggplot')

from .data_filter import DataFilter

class WaterFlowDataSelector:
    """
    水流数据选择器类
    封装数据读取、分析、插补等数据预处理功能
    """
    
    def __init__(self, data_file=None, config_file=None, model_name='water_flow_predict'):
        """
        初始化水流数据选择器
        
        参数:
            data_file: 数据文件路径
            config_file: 配置文件路径
            model_name: 模型名称
        """
        self.data_file = data_file
        self.config_file = config_file
        self.model_name = model_name
        self.raw_data = None
        self.total_flow = None
        self.filled_flow = None
        self.analysis_results = None
        
        # 设置默认文件路径
        project_root = Path(__file__).parent.parent.parent.parent
        
        if self.data_file is None:
            self.data_file = project_root / "dataset" / "data_pump_all.csv"
        
        if self.config_file is None:
            self.config_file = project_root / "conf" / "pump_station.yaml"
        
        # 设置中文字体和图形样式
        plt.rcParams['font.sans-serif'] = ['STFangsong']
        plt.rcParams['axes.unicode_minus'] = False
        plt.style.use('ggplot')
    
    def load_data(self):
        """
        加载水流预测数据
        
        返回:
            bool: 数据加载是否成功
        """
        print("=" * 60)
        print("加载水流预测数据")
        print("=" * 60)
        
        # 检查文件是否存在
        if not Path(self.data_file).exists():
            print(f"警告: 数据文件不存在: {self.data_file}")
            # 尝试查找其他可用数据文件
            dataset_dir = Path(self.data_file).parent
            if dataset_dir.exists():
                csv_files = list(dataset_dir.glob("*.csv"))
                if csv_files:
                    self.data_file = csv_files[0]
                    print(f"使用其他数据文件: {self.data_file}")
                else:
                    print("错误: 未找到任何数据文件")
                    return False
            else:
                print("错误: 数据集目录不存在")
                return False
        
        if not Path(self.config_file).exists():
            print(f"警告: 配置文件不存在: {self.config_file}")
            return False
        
        print(f"数据文件: {self.data_file}")
        print(f"配置文件: {self.config_file}")
        print(f"模型名称: {self.model_name}")
        print(f"数据类型: history")
        
        # 创建 DataFilter 实例
        filter = DataFilter(
            file_name=str(self.data_file),
            config_name=str(self.config_file),
            type='history',
            model_name=self.model_name
        )
        
        # 读取数据
        self.raw_data = filter.run()
        
        if self.raw_data is not None:
            print(f"数据加载成功!")
            print(f"数据形状: {self.raw_data.shape}")
            
            # 显示相关信息
            flow_columns = [col for col in self.raw_data.columns if 'flow' in col.lower()]
            print(f"流量相关列数量: {len(flow_columns)}")
            if flow_columns:
                print("流量相关列示例:")
                for col in flow_columns[:5]:
                    print(f"  - {col}")
            
            return True
        else:
            print("数据加载失败")
            return False
    
    def calculate_total_flow(self):
        """
        计算总流量
        """
        # 检查必要的列是否存在
        required_columns = [
            'SSBF_ZO_Flow_ChuShui_FT102A_Instant',
            'SSBF_ZO_Flow_ChuShui_FT102B_Instant', 
            'SSBF_ZO_Flow_ChuShui_FT102C_Instant'
        ]
        
        missing_columns = [col for col in required_columns if col not in self.raw_data.columns]
        if missing_columns:
            print(f"缺少必要的列: {missing_columns}")
            return False
        
        # 计算总流量，并保留时间索引
        self.total_flow = (
            self.raw_data['SSBF_ZO_Flow_ChuShui_FT102A_Instant'] + 
            self.raw_data['SSBF_ZO_Flow_ChuShui_FT102B_Instant'] + 
            self.raw_data['SSBF_ZO_Flow_ChuShui_FT102C_Instant']
        )
        
        # 设置名称和索引
        self.total_flow.name = 'total_flow'
        if 'datetime' in self.raw_data.columns:
            self.total_flow.index = pd.to_datetime(self.raw_data['datetime'])
            self.total_flow.index.name = 'datetime'
        
        return True
    
    def fill_zero_values(self):
        """
        使用历史数据中相同时间（时分相同，年月日不同）的均值补全0值
        """

        if self.total_flow is None:
            print("错误: 请先计算总流量")
            return False
        
        if self.total_flow.index.name != 'datetime':
            print("错误: 数据必须包含时间索引")
            return False
        
        # 创建副本
        self.filled_flow = self.total_flow.copy()
        
        # 识别0值
        zero_indices = self.filled_flow[self.filled_flow == 0].index
        
        if len(zero_indices) == 0:
            print("没有发现0值，无需插补")
            return True
        
        # 提取时分信息作为分组键
        time_patterns = self.filled_flow.index.strftime('%H:%M')
        
        # 创建时间段分组
        time_groups = self.filled_flow.groupby(time_patterns)
        
        # 计算每个时间段的历史均值（排除0值）
        time_means = {}
        for time_pattern, group in time_groups:
            # 排除0值计算均值
            non_zero_values = group[group > 1]  # 使用>1而不是>0，避免小数点误差
            if len(non_zero_values) > 0:
                time_means[time_pattern] = non_zero_values.mean()
            else:
                # 如果没有非0值，使用全体数据的均值
                time_means[time_pattern] = self.filled_flow[self.filled_flow > 1].mean()
        
        # 插补0值
        filled_count = 0
        for zero_time in zero_indices:
            time_pattern = zero_time.strftime('%H:%M')
            if time_pattern in time_means and not pd.isna(time_means[time_pattern]):
                self.filled_flow.loc[zero_time] = time_means[time_pattern]
                filled_count += 1  
        
        return True
    
    def detect_and_fill_data_interruption(self, column_names=None):
        """
        检测并填补数据中断问题
        
        参数:
            column_names: 列名列表，如果为None则使用默认的流量列
            
        返回:
            pandas.DataFrame: 处理后的数据
        """
        if self.raw_data is None:
            print("错误: 请先加载数据")
            return None
        
        # 如果未指定列名，使用默认的流量列
        if column_names is None:
            column_names = [
                'SSBF_ZO_Flow_ChuShui_FT102A_Instant',
                'SSBF_ZO_Flow_ChuShui_FT102B_Instant'
            ]
        
        # 确保datetime列存在
        if 'datetime' not in self.raw_data.columns:
            print("错误: 数据中缺少datetime列")
            return None
        
        # 创建数据副本
        processed_data = self.raw_data.copy()
        processed_data['datetime'] = pd.to_datetime(processed_data['datetime'])
        
        print(f"开始检测和填补数据中断，处理列: {column_names}")
        
        for column_name in column_names:
            if column_name not in processed_data.columns:
                print(f"警告: 列 {column_name} 不存在，跳过处理")
                continue
                
            print(f"\n处理列: {column_name}")
            
            # 设置时间索引
            temp_df = processed_data[['datetime', column_name]].copy()
            temp_df = temp_df.set_index('datetime').sort_index()
            
            # 检测数据中断
            interruptions = self._detect_interruptions(temp_df[column_name])
            print(f"检测到 {len(interruptions)} 个数据中断段")
            
            # 填补数据中断
            filled_data = self._fill_interruptions(temp_df[column_name], interruptions)
            processed_data[column_name] = filled_data.values
            
            # 统计填补情况
            original_nan_count = temp_df[column_name].isna().sum()
            filled_nan_count = filled_data.isna().sum()
            filled_count = original_nan_count - filled_nan_count
            
            print(f"填补了 {filled_count} 个数据点")
        
        return processed_data
    
    def _detect_interruptions(self, time_series, max_gap_minutes=5):
        """
        检测数据中断段
        
        参数:
            time_series: 时间序列数据
            max_gap_minutes: 最大允许间隔时间（分钟）
            
        返回:
            list: 中断段的起止时间列表
        """
        interruptions = []
        
        # 确保数据按时间排序
        time_series = time_series.sort_index()
        
        # 计算时间间隔
        time_diffs = time_series.index.to_series().diff()
        
        # 找出大于5分钟的间隔
        gap_threshold = pd.Timedelta(minutes=max_gap_minutes)
        gap_indices = time_diffs[time_diffs > gap_threshold].index
        
        for gap_time in gap_indices:
            # 获取间隔前后的时间
            prev_time = time_series.index[time_series.index.get_loc(gap_time) - 1]
            next_time = gap_time
            
            # 记录中断段信息
            gap_duration = time_diffs[gap_time].total_seconds() / 60  # 转换为分钟
            
            # 如果间隔时间大于5分钟，则记录为中断
            if gap_duration > max_gap_minutes:
                interruption = {
                    'start_time': prev_time,
                    'end_time': next_time,
                    'duration_minutes': gap_duration,
                    'interruption_type': 'long_gap' if gap_duration > 5 else 'short_gap'
                }
                interruptions.append(interruption)
        
        return interruptions
    
    def _fill_interruptions(self, time_series, interruptions):
        """
        使用插值法填补数据中断
        
        参数:
            time_series: 时间序列数据
            interruptions: 中断段列表
            
        返回:
            pandas.Series: 填补后的数据
        """
        filled_series = time_series.copy()
        
        for interruption in interruptions:
            start_time = interruption['start_time']
            end_time = interruption['end_time']
            duration = interruption['duration_minutes']
            interruption_type = interruption['interruption_type']
            
            # 获取中断时间段内的数据点
            interruption_period = filled_series.loc[start_time:end_time]
            
            if interruption_type == 'short_gap' and duration <= 5:
                # 短间隔（≤5分钟）：使用线性插值
                print(f"短间隔中断（{duration:.1f}分钟），使用线性插值")
                filled_series = filled_series.interpolate(method='linear')
            
            elif interruption_type == 'long_gap' and duration > 5:
                # 长间隔（>5分钟）：保持为0值或NaN
                print(f"长间隔中断（{duration:.1f}分钟），保持为0值")
                # 将中断期间的数据设置为0
                mask = (filled_series.index > start_time) & (filled_series.index < end_time)
                filled_series.loc[mask] = 0
        
        return filled_series

    def analyze_data(self):
        """
        分析数据并返回结果
        """
        # print("\n" + "=" * 40)
        # print("数据分析")
        # print("=" * 40)
        
        if self.filled_flow is None:
            print("错误: 请先完成数据插补")
            return None
        
        # 将填充后的流量数据转换为DataFrame
        filled_data = self.filled_flow.to_frame()
        
        # 基本统计信息
        analysis = {}
        analysis['shape'] = filled_data.shape
        analysis['columns'] = filled_data.columns.tolist()
        analysis['data_types'] = filled_data.dtypes.to_dict()
        
        # 数值列的统计
        numeric_columns = filled_data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            analysis['numeric_stats'] = filled_data[numeric_columns].describe().to_dict()
        
        # 时间信息
        if 'datetime' in filled_data.index.names:
            analysis['time_range'] = {
                'start': filled_data.index.min(),
                'end': filled_data.index.max()
            }
        
        self.analysis_results = analysis
        
        print(f"数据分析完成:")
        print(f"- 数据形状: {analysis['shape']}")
        print(f"- 时间范围: {analysis['time_range']['start']} 到 {analysis['time_range']['end']}")
        
        return analysis
    
    def plot_comparison(self, save_path=None):
        """
        绘制插补前后的对比图
        """
        if self.total_flow is None or self.filled_flow is None:
            print("错误: 请先完成数据插补")
            return None
        
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
            
            # 原始数据
            ax1.plot(self.total_flow.index, self.total_flow, linewidth=0.5, alpha=0.7, label='原始总流量')
            zero_points = self.total_flow[self.total_flow == 0]
            if len(zero_points) > 0:
                ax1.scatter(zero_points.index, zero_points.values, 
                          color='red', s=20, label='0值点', alpha=0.8)
            ax1.set_title('原始总流量（红色点为0值）', fontsize=14, fontweight='bold')
            ax1.set_ylabel('流量', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            
            # 插补后数据
            ax2.plot(self.filled_flow.index, self.filled_flow, linewidth=0.5, alpha=0.7, color='green', label='插补后总流量')
            remaining_zeros = self.filled_flow[self.filled_flow == 0]
            if len(remaining_zeros) > 0:
                ax2.scatter(remaining_zeros.index, remaining_zeros.values, 
                          color='orange', s=20, label='剩余0值点', alpha=0.8)
            ax2.set_title('插补后总流量（橙色点为剩余0值）', fontsize=14, fontweight='bold')
            ax2.set_ylabel('流量', fontsize=12)
            ax2.set_xlabel('时间', fontsize=12)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            
            plt.tight_layout()
            
            # 保存图片
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"插补对比图已保存至: {save_path}")
            
            plt.show()
            
            return fig
            
        except ImportError:
            print("警告: matplotlib 未安装，无法绘制对比图")
            return None
    def run(self, save_plot_path="total_flow_fill_comparison.png"):
        """
        运行完整的数据处理流程
        
        修改说明:
        1. 先处理单个流量列的中断问题
        2. 再计算总流量
        3. 最后对总流量进行0值填补
        4. 确保填补前后特征数量和名称不变
        
        返回:
            dict: 包含完整数据集的字典，包括：
                - 'raw_data': 原始读取的数据集 (DataFrame)
                - 'total_flow': 计算的总流量数据 (Series)  
                - 'filled_flow': 插补后的总流量数据 (Series)
                - 'combined_data': 合并的完整数据集 (DataFrame)
        """
        # print("=" * 60)
        # print("水流预测数据处理流程")
        # print("=" * 60)
        
        # 1. 加载数据
        if not self.load_data():
            return None
            
        # 2. 处理单个流量列的中断问题
        print("\n处理单个流量列的中断...")
        flow_columns = [
            'SSBF_ZO_Flow_ChuShui_FT102A_Instant',
            'SSBF_ZO_Flow_ChuShui_FT102B_Instant',
            'SSBF_ZO_Flow_ChuShui_FT102C_Instant'
        ]
        
        # 创建数据副本，保留原始数据
        processed_data = self.raw_data.copy()
        
        print(processed_data.info())
        # 处理每个流量列的中断
        for col in flow_columns:
            if col in processed_data.columns:
                # 临时设置时间索引
                temp_df = processed_data[['datetime', col]].copy()
                temp_df = temp_df.set_index('datetime').sort_index()
                
                # 检测中断
                try:
                    interruptions = self._detect_interruptions(temp_df[col])
                    if interruptions:
                        print(f"{col}: 检测到 {len(interruptions)} 个中断段")
                except:
                    print(col)
                # 填补中断
                filled_col = self._fill_interruptions(temp_df[col], interruptions)
                processed_data[col] = filled_col.values
        
        # 3. 计算总流量
        print("\n计算总流量...")
        self.raw_data = processed_data  # 使用处理后的数据
        if not self.calculate_total_flow():
            return None
        
        # 3. 插补0值
        if not self.fill_zero_values():
            return None
        
        # 4. 分析数据
        self.analyze_data()
        
        # 5. 绘制对比图
        # self.plot_comparison(save_plot_path)
        
        # print("\n" + "=" * 60)
        # print("数据处理完成!")
        # print("=" * 60)
        # print(f"原始数据集: {self.raw_data.shape}")
        # print(f"插补后的总流量数据: {len(self.filled_flow)} 个数据点")
        # print(f"时间范围: {self.filled_flow.index.min()} 到 {self.filled_flow.index.max()}")
        
        # 创建合并的完整数据集
        combined_data = self.raw_data.copy()
        
        # 添加总流量列到原始数据中
        if 'total_flow' in combined_data.columns:
            # 如果已有total_flow列，先删除
            combined_data = combined_data.drop('total_flow', axis=1, errors='ignore')
        
        # 将总流量数据添加到原始数据中
        combined_data['total_flow'] = self.filled_flow.values
        
        # 确保特征数量和名称不变
        original_columns = set(self.raw_data.columns)
        processed_columns = set(combined_data.columns)
        if original_columns != processed_columns:
            print(f"警告: 特征数量或名称发生变化!")
            print(f"原始特征: {original_columns - processed_columns}")
            print(f"新增特征: {processed_columns - original_columns}")
        else:
            print("\n数据处理完成，特征数量和名称保持不变")
        
        print(f"合并后的完整数据集: {combined_data.shape}")
        
        # 返回完整的字典数据集
        result = {
            'raw_data': self.raw_data,
            'total_flow': self.total_flow,
            'filled_flow': self.filled_flow,
            'combined_data': combined_data,
            'analysis': self.analysis_results
        }
        
        return result

    def test_data_interruption_detection(self, save_interruption_path=None):
        """
        测试数据中断检测功能
        
        参数:
            save_interruption_path: 中断分析图保存路径
            
        返回:
            dict: 中断检测结果统计
        """
        print("=" * 60)
        print("测试数据中断检测功能")
        print("=" * 60)
        
        # 先加载数据
        if not self.load_data():
            return None
        
        # 指定要检测的流量列
        flow_columns = [
            'SSBF_ZO_Flow_ChuShui_FT102A_Instant',
            'SSBF_ZO_Flow_ChuShui_FT102B_Instant'
        ]
        
        # 调用中断检测和填补函数
        processed_data = self.detect_and_fill_data_interruption(flow_columns)
        
        if processed_data is None:
            print("数据处理失败")
            return None
        
        # 分析处理结果
        result_stats = {}
        
        for column_name in flow_columns:
            if column_name in processed_data.columns:
                # 计算统计数据
                col_data = processed_data[column_name]
                result_stats[column_name] = {
                    'total_points': len(col_data),
                    'zero_count': (col_data == 0).sum(),
                    'nan_count': col_data.isna().sum(),
                    'mean_value': col_data.mean(),
                    'std_value': col_data.std()
                }
        
        print(f"\n中断检测完成!")
        for col_name, stats in result_stats.items():
            print(f"\n{col_name}:")
            print(f"  总数据点: {stats['total_points']}")
            print(f"  零值数量: {stats['zero_count']}")
            print(f"  NaN值数量: {stats['nan_count']}")
            print(f"  平均值: {stats['mean_value']:.2f}")
            print(f"  标准差: {stats['std_value']:.2f}")
        
        # 如果指定了保存路径，绘制中断分析图
        if save_interruption_path:
            self._plot_interruption_analysis(processed_data, flow_columns, save_interruption_path)
        
        return result_stats
    
    def _plot_interruption_analysis(self, processed_data, column_names, save_path):
        """
        绘制数据中断分析图
        """
        try:
            fig, axes = plt.subplots(len(column_names), 1, figsize=(15, 4 * len(column_names)))
            if len(column_names) == 1:
                axes = [axes]
            
            for i, column_name in enumerate(column_names):
                if column_name in processed_data.columns:
                    # 设置时间索引
                    temp_df = processed_data[['datetime', column_name]].copy()
                    temp_df = temp_df.set_index('datetime').sort_index()
                    
                    # 绘制数据
                    axes[i].plot(temp_df.index, temp_df[column_name], linewidth=1, alpha=0.7, label=column_name)
                    
                    # 标记中断区域
                    interruptions = self._detect_interruptions(temp_df[column_name])
                    for interruption in interruptions:
                        start_time = interruption['start_time']
                        end_time = interruption['end_time']
                        duration = interruption['duration_minutes']
                        
                        axes[i].axvspan(start_time, end_time, alpha=0.3, color='red', 
                                      label=f'中断 ({duration:.1f} min)' if i == 0 else "")
                    
                    axes[i].set_title(f'{column_name} - 数据中断分析', fontsize=12, fontweight='bold')
                    axes[i].set_ylabel('流量值', fontsize=10)
                    axes[i].legend()
                    axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"中断分析图已保存至: {save_path}")
            plt.close()
            
        except Exception as e:
            print(f"绘制中断分析图失败: {e}")

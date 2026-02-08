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

class WaterPressureDataSelector:
    """
    水压数据选择器类
    封装数据读取、分析、插补等数据预处理功能
    """
    
    def __init__(self, data_file=None, config_file=None, model_name='pressure_predict'):
        """
        初始化水压数据选择器
        
        参数:
            data_file: 数据文件路径
            config_file: 配置文件路径
            model_name: 模型名称
        """
        self.data_file = data_file
        self.config_file = config_file
        self.model_name = model_name
        self.raw_data = None
        self.pressure = None
        self.filled_pressure = None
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
        加载水压预测数据
        
        返回:
            bool: 数据加载是否成功
        """
        print("=" * 60)
        print("加载水压预测数据")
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
            flow_columns = [col for col in self.raw_data.columns if 'press' in col.lower()]
            print(f"压力相关列数量: {len(flow_columns)}")
            if flow_columns:
                print("压力相关列示例:")
                for col in flow_columns[:5]:
                    print(f"  - {col}")
            
            return True
        else:
            print("数据加载失败")
            return False
    
    def calculate_pressures(self):
        """
        计算出水压力
        """
        print("\n" + "=" * 40)
        print("计算出水压力")
        print("=" * 40)
        
        # 检查必要的列是否存在
        required_columns = [
            'SSBF_ZO_Press_P_102A_Press',
            'SSBF_ZO_Press_P_102B_Press', 
            'SSBF_ZO_Press_P_102C_Press'
        ]
        
        missing_columns = [col for col in required_columns if col not in self.raw_data.columns]
        if missing_columns:
            print(f"缺少必要的列: {missing_columns}")
            return False
        
        # 获取三个压力特征
        pressure_a = self.raw_data['SSBF_ZO_Press_P_102A_Press']
        pressure_b = self.raw_data['SSBF_ZO_Press_P_102B_Press'] 
        pressure_c = self.raw_data['SSBF_ZO_Press_P_102C_Press']
        
        # 创建一个包含所有压力值的DataFrame
        pressure_df = pd.DataFrame({
            'press_a': pressure_a,
            'press_b': pressure_b,
            'press_c': pressure_c
        })
        
        # 计算每行的非零平均值
        def calculate_non_zero_mean(row):
            non_zero_values = row[row != 0]
            if len(non_zero_values) > 0:
                return non_zero_values.mean()
            else:
                return 0
        
        self.pressure = pressure_df.apply(calculate_non_zero_mean, axis=1)
        
        self.pressure.name = 'pressure'
        if 'datetime' in self.raw_data.columns:
            self.pressure.index = pd.to_datetime(self.raw_data['datetime'])
            self.pressure.index.name = 'datetime'
        
        print(f"压力计算完成")
        print(f"压力统计:")
        print(f"- 平均值: {self.pressure.mean():.2f}")
        print(f"- 最大值: {self.pressure.max():.2f}") 
        print(f"- 最小值: {self.pressure.min():.2f}")
        print(f"- 标准差: {self.pressure.std():.2f}")
        
        return True
    
    def fill_zero_values(self):
        """
        使用历史数据中相同时间（时分相同，年月日不同）的均值补全0值
        """
        print("\n" + "=" * 40)
        print("0值插补处理")
        print("=" * 40)
        
        if self.pressure is None:
            print("错误: 请先计算压力")
            return False
        
        if self.pressure.index.name != 'datetime':
            print("错误: 数据必须包含时间索引")
            return False
        
        # 创建副本
        self.filled_pressure = self.pressure.copy()
        
        # 识别0值
        zero_indices = self.filled_pressure[self.filled_pressure == 0].index
        print(f"发现 {len(zero_indices)} 个0值需要进行插补")
        
        if len(zero_indices) == 0:
            print("没有发现0值，无需插补")
            return True
        
        # 提取时分信息作为分组键
        time_patterns = self.filled_pressure.index.strftime('%H:%M')
        
        # 创建时间段分组
        time_groups = self.filled_pressure.groupby(time_patterns)
        
        # 计算每个时间段的历史均值（排除0值）
        time_means = {}
        for time_pattern, group in time_groups:
            # 排除0值计算均值
            non_zero_values = group[group > 1]  # 使用>1而不是>0，避免小数点误差
            if len(non_zero_values) > 0:
                time_means[time_pattern] = non_zero_values.mean()
            else:
                # 如果没有非0值，使用全体数据的均值
                time_means[time_pattern] = self.filled_pressure[self.filled_pressure > 1].mean()
        
        # 插补0值
        filled_count = 0
        for zero_time in zero_indices:
            time_pattern = zero_time.strftime('%H:%M')
            if time_pattern in time_means and not pd.isna(time_means[time_pattern]):
                self.filled_pressure.loc[zero_time] = time_means[time_pattern]
                filled_count += 1
        
        print(f"成功插补 {filled_count} 个0值")
        
        # 计算插补效果
        remaining_zeros = len(self.filled_pressure[self.filled_pressure == 0])
        print(f"插补后剩余0值: {remaining_zeros} 个")
        print(f"插补成功率: {(1 - remaining_zeros / max(len(zero_indices), 1)) * 100:.1f}%")
        
        # 统计插补数值的范围
        replaced_values = self.filled_pressure.loc[zero_indices]
        if len(replaced_values) > 0:
            print(f"插补值统计:")
            print(f"- 最小值: {replaced_values.min():.2f}")
            print(f"- 最大值: {replaced_values.max():.2f}")
            print(f"- 平均值: {replaced_values.mean():.2f}")
        
        return True
    
    def analyze_data(self):
        """
        分析数据并返回结果
        """
        print("\n" + "=" * 40)
        print("数据分析")
        print("=" * 40)
        
        if self.filled_pressure is None:
            print("错误: 请先完成数据插补")
            return None
        
        # 将填充后的流量数据转换为DataFrame
        filled_data = self.filled_pressure.to_frame()
        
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
        if self.pressure is None or self.filled_pressure is None:
            print("错误: 请先完成数据插补")
            return None
        
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
            
            # 原始数据
            ax1.plot(self.pressure.index, self.pressure, linewidth=0.5, alpha=0.7, label='原始总流量')
            zero_points = self.pressure[self.pressure == 0]
            if len(zero_points) > 0:
                ax1.scatter(zero_points.index, zero_points.values, 
                          color='red', s=20, label='0值点', alpha=0.8)
            ax1.set_title('原始总流量（红色点为0值）', fontsize=14, fontweight='bold')
            ax1.set_ylabel('流量', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            
            # 插补后数据
            ax2.plot(self.filled_pressure.index, self.filled_pressure, linewidth=0.5, alpha=0.7, color='green', label='插补后总流量')
            remaining_zeros = self.filled_pressure[self.filled_pressure == 0]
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
    def run(self, save_plot_path="pressure_fill_comparison.png"):
        """
        运行完整的数据处理流程
        
        返回:
            dict: 包含完整数据集的字典，包括：
                - 'raw_data': 原始读取的数据集 (DataFrame)
                - 'pressure': 计算的压力数据 (Series)  
                - 'filled_pressure': 插补后的压力数据 (Series)
                - 'combined_data': 合并的完整数据集 (DataFrame)
        """
        print("=" * 60)
        print("水压数据处理流程")
        print("=" * 60)
        
        # 1. 加载数据
        if not self.load_data():
            return None
        
        # 2. 计算压力
        if not self.calculate_pressures():
            return None
        
        # 3. 插补0值
        if not self.fill_zero_values():
            return None
        
        # 4. 分析数据
        self.analyze_data()
        
        # 5. 绘制对比图
        # self.plot_comparison(save_plot_path)
        
        print("\n" + "=" * 60)
        print("数据处理完成!")
        print("=" * 60)
        print(f"原始数据集: {self.raw_data.shape}")
        print(f"插补后的压力数据: {len(self.filled_pressure)} 个数据点")
        print(f"时间范围: {self.filled_pressure.index.min()} 到 {self.filled_pressure.index.max()}")
        
        # 创建合并的完整数据集
        combined_data = self.raw_data.copy()
        
        # 添加压力列到原始数据中
        if 'pressure' in combined_data.columns:
            # 如果已有pressure列，先删除
            combined_data = combined_data.drop('pressure', axis=1, errors='ignore')
        
        # 将压力数据添加到原始数据中
        combined_data['pressure'] = self.filled_pressure.values
        
        print(f"合并后的完整数据集: {combined_data.shape}")
        
        # 返回完整的字典数据集
        result = {
            'raw_data': self.raw_data,
            'pressure': self.pressure,
            'filled_pressure': self.filled_pressure,
            'combined_data': combined_data,
            'analysis': self.analysis_results
        }
        
        return result

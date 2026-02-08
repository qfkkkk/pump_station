"""
曲线矫正
"""
import pandas as pd
import numpy as np
import sys
import os
import yaml
import json
from pathlib import Path


class PumpGroupCurveFitter:
    """泵组曲线拟合类"""
    
    def __init__(self, single_pump_config_path):
        """
        初始化拟合器
        
        Args:
            single_pump_config_path: 单泵曲线配置文件路径
        """
        self.single_pump_config_path = single_pump_config_path
        self.single_pump_coefficients = {}
        self.group_combinations = set()  # 存储所有出现过的泵组组合
        self.group_corrected_coefficients = {}
    
    def load_single_pump_curves(self):
        """加载单泵曲线系数"""
        try:
            with open(self.single_pump_config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            if 'coefficients' in config_data:
                self.single_pump_coefficients = config_data['coefficients']
                return True
            else:
                print(" 配置文件中未找到coefficients字段")
                return False
                
        except Exception as e:
            print(f" 加载单泵曲线系数失败: {e}")
            return False
    
    def extract_group_combinations(self, steady_data):
        """
        从稳态数据中提取所有出现过的泵组组合
        
        Args:
            steady_data: 稳态数据DataFrame
        """
        if 'pump_combination' not in steady_data.columns:
            print(" 稳态数据中未找到pump_combination列")
            return False
        
        # 获取所有唯一的泵组组合
        self.group_combinations = set(steady_data['pump_combination'].unique())
        return True
    
    def combine_pump_curves_parallel(self, pump_ids):
        """
        合成泵组曲线（扬程不变时流量相加）
        简化实现：直接相加流量系数
        
        Args:
            pump_ids: 泵ID列表
            
        Returns:
            合成后的曲线系数字典
        """
        # 获取所有单泵曲线
        single_curves = []
        for pid in pump_ids:
            pump_key = f'pump_{pid}'
            if pump_key in self.single_pump_coefficients:
                single_curves.append(self.single_pump_coefficients[pump_key])
            else:
                print(f" 警告：泵{pump_key}的系数不存在")
                return None
        
        # 计算并联曲线系数（扬程相同，流量相加）
        # 简化方法：直接相加系数（适用于小流量范围）
        combined = {
            'quadratic': 0,
            'linear': 0,
            'intercept': 0,
            'pump_ids': pump_ids
        }
        
        # 直接相加各泵系数
        for coeff in single_curves:
            combined['quadratic'] += coeff.get('quadratic', 0)
            combined['linear'] += coeff.get('linear', 0)
            combined['intercept'] += coeff.get('intercept', 0)
        
        return combined
    
    def extract_group_data(self, steady_data, group_id):
        """
        提取泵组稳态数据
        
        Args:
            steady_data: 稳态数据DataFrame
            group_id: 泵组ID
            
        Returns:
            Q_real: 实际流量数组
            H_real: 实际扬程数组
        """
        try:
            # 筛选该泵组的稳态数据
            group_data = steady_data[steady_data['pump_combination'] == group_id].copy()
            
            if len(group_data) == 0:
                print(f" 泵组{group_id}无稳态数据")
                return None, None
            
            # 获取流量和扬程数据
            flow_col = 'total_flow'
            head_col = 'avg_head'
            
            if flow_col not in group_data.columns or head_col not in group_data.columns:
                print(f" 泵组{group_id}缺少流量或扬程数据列")
                return None, None
            
            # 提取数据并去除可能的异常值
            group_data = group_data.dropna(subset=[flow_col, head_col])
            
            Q_real = group_data[flow_col].values
            H_real = group_data[head_col].values
            
            return Q_real, H_real
            
        except Exception as e:
            print(f" 提取泵组{group_id}数据失败: {e}")
            return None, None
    
    def residual_correction(self, Q_real, H_real, original_coefficients):
        """
        基于残差的系数修正
        
        Args:
            Q_real: 实际流量数组
            H_real: 实际扬程数组
            original_coefficients: 原始曲线系数
            
        Returns:
            corrected_coefficients: 修正后的系数
        """
        if len(Q_real) < 3:
            print(" 数据点过少，无法进行系数修正")
            return original_coefficients.copy()
        
        # 计算理论扬程
        H_predicted = np.array([self.theoretical_head_calculation(Q, original_coefficients) for Q in Q_real])
        
        # 计算残差
        residuals = H_real - H_predicted
        
        # 使用最小二乘法拟合残差函数 ΔH = αQ + β
        try:
            # 构建设计矩阵
            X = np.column_stack([Q_real, np.ones(len(Q_real))])
            
            # 最小二乘解
            alpha_beta, _, _, _ = np.linalg.lstsq(X, residuals, rcond=None)
            alpha, beta = alpha_beta
            
            print(f" 残差函数拟合结果: α = {alpha:.6e}, β = {beta:.6f}")
            
            # 计算修正后的系数
            corrected_coefficients = original_coefficients.copy()
            corrected_coefficients['linear'] = original_coefficients.get('linear', 0) + alpha
            corrected_coefficients['intercept'] = original_coefficients.get('intercept', 0) + beta
            
            # 保存残差拟合参数
            corrected_coefficients['residual_alpha'] = float(alpha)
            corrected_coefficients['residual_beta'] = float(beta)
            corrected_coefficients['correction_applied'] = True
            
            return corrected_coefficients
            
        except Exception as e:
            print(f" 残差拟合失败: {e}")
            return original_coefficients.copy()
    
    def theoretical_head_calculation(self, Q, coefficients):
        """
        计算理论扬程
        
        Args:
            Q: 流量
            coefficients: 曲线系数
            
        Returns:
            H_predicted: 理论扬程
        """
        A = coefficients.get('quadratic', 0)
        B = coefficients.get('linear', 0)
        C = coefficients.get('intercept', 0)
        
        return A * Q**2 + B * Q + C
    
    def run_correction(self, steady_data):
        """运行完整的泵组曲线修正流程"""
        # 加载单泵曲线
        if not self.load_single_pump_curves():
            print(" 修正流程终止")
            return False
        
        # 提取泵组组合
        if not self.extract_group_combinations(steady_data):
            print(" 无法提取泵组组合")
            return False
        
        # 对每个泵组进行修正
        for group_id in self.group_combinations:
            try:
                group_key = f'group_{group_id}'
                print(f"\n处理泵组{group_id}...")
                
                # 解析泵组中的泵ID
                pump_ids = [int(x) for x in str(group_id).split('+') if x.isdigit()]
                
                # 合成理论曲线
                combined_coeffs = self.combine_pump_curves_parallel(pump_ids)
                if combined_coeffs is None:
                    print(f" 泵组{group_id}无法合成曲线")
                    continue
                
                # 提取实际运行数据
                Q_real, H_real = self.extract_group_data(steady_data, group_id)
                if Q_real is None or H_real is None or len(Q_real) < 3:
                    print(f" 泵组{group_id}无有效数据，使用合成曲线")
                    self.group_corrected_coefficients[group_key] = combined_coeffs
                    self.group_corrected_coefficients[group_key]['correction_applied'] = False
                    continue
                
                # 执行残差修正
                corrected_coeffs = self.residual_correction(Q_real, H_real, combined_coeffs)
                self.group_corrected_coefficients[group_key] = corrected_coeffs
                
                # 打印结果
                print(f" 泵组{group_id}修正完成:")
                print(f"   合成系数: A={combined_coeffs.get('quadratic', 0):.6e}, "
                      f"B={combined_coeffs.get('linear', 0):.6f}, "
                      f"C={combined_coeffs.get('intercept', 0):.6f}")
                print(f"   修正系数: A={corrected_coeffs.get('quadratic', 0):.6e}, "
                      f"B={corrected_coeffs.get('linear', 0):.6f}, "
                      f"C={corrected_coeffs.get('intercept', 0):.6f}")
                
            except Exception as e:
                print(f" 泵组{group_id}修正失败: {e}")
                continue
        
        return True
    
    def save_group_curves(self, output_path):
        """保存泵组曲线系数"""
        try:
            output_dir = output_path.parent
            if not output_dir.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
            
            config = {
                'curve_type': 'group_head_curve',
                'equation_format': 'head = AQ² + BQ + C',
                'generation_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'source_config': str(self.single_pump_config_path),
                'coefficients': self.group_corrected_coefficients
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            
            print(f"\n泵组曲线已保存到: {output_path}")
            return True
            
        except Exception as e:
            print(f" 保存失败: {e}")
            return False


class CurveCoefficientCorrection:
    """曲线系数修正类（支持单泵和泵组）"""
    
    def __init__(self, config_path):
        """
        初始化系数修正器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.original_coefficients = {}
        self.corrected_coefficients = {}
        self.group_combinations = {}  # 存储泵组组合配置
        self.group_corrected_coefficients = {}  # 存储泵组修正结果
    
    def load_group_config(self, group_config_path):
        """加载泵组组合配置"""
        try:
            with open(group_config_path, 'r', encoding='utf-8') as f:
                self.group_combinations = json.load(f)
            print(f" 成功加载 {len(self.group_combinations)} 个泵组组合配置")
            return True
        except Exception as e:
            print(f" 加载泵组配置失败: {e}")
            return False
    
    def combine_pump_curves(self, pump_ids):
        """
        合成泵组曲线（流量相等时扬程相加）
        
        Args:
            pump_ids: 泵ID列表
            
        Returns:
            合成后的曲线系数字典
        """
        combined = {
            'quadratic': 0,
            'linear': 0,
            'intercept': 0,
            'pump_ids': pump_ids  # 记录组成泵组的泵ID
        }
        
        for pid in pump_ids:
            pump_key = f'pump_{pid}'
            if pump_key in self.original_coefficients:
                coeff = self.original_coefficients[pump_key]
                combined['quadratic'] += coeff.get('quadratic', 0)
                combined['linear'] += coeff.get('linear', 0)
                combined['intercept'] += coeff.get('intercept', 0)
            else:
                print(f" 警告：泵{pump_key}的系数不存在")
        
        return combined
    
    def extract_group_data(self, steady_data, group_id):
        """
        提取泵组稳态数据
        
        Args:
            steady_data: 稳态数据DataFrame
            group_id: 泵组ID
            
        Returns:
            Q_real: 实际流量数组
            H_real: 实际扬程数组
        """
        try:
            # 获取该泵组的泵列表
            pump_ids = self.group_combinations.get(str(group_id), [])
            
            if not pump_ids:
                print(f" 泵组{group_id}配置不存在")
                return None, None
            
            # 筛选该泵组的稳态数据
            group_data = steady_data[steady_data['group_id'] == group_id].copy()
            
            if len(group_data) == 0:
                print(f" 泵组{group_id}无稳态数据")
                return None, None
            
            # 获取流量和扬程数据
            flow_col = f'Q_group_{group_id}'
            head_col = f'H_group_{group_id}'
            
            if flow_col not in group_data.columns or head_col not in group_data.columns:
                print(f" 泵组{group_id}缺少流量或扬程数据列")
                return None, None
            
            # 提取数据并去除可能的异常值
            group_data = group_data.dropna(subset=[flow_col, head_col])
            
            Q_real = group_data[flow_col].values
            H_real = group_data[head_col].values
            
            return Q_real, H_real
            
        except Exception as e:
            print(f" 提取泵组{group_id}数据失败: {e}")
            return None, None
    
    def load_original_curves(self):
        """读取原始曲线系数"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            if 'coefficients' in config_data:
                self.original_coefficients = config_data['coefficients']
                return True
            else:
                print(" 配置文件中未找到coefficients字段")
                return False
                
        except Exception as e:
            print(f" 加载原始曲线系数失败: {e}")
            return False
    
    def extract_flow_head_data(self, steady_data, pump_id):
        """
        从稳态数据中提取泵的流量-扬程数据
        
        Args:
            steady_data: 稳态数据DataFrame
            pump_id: 泵ID
            
        Returns:
            Q_real: 实际流量数组
            H_real: 实际扬程数组
        """
        try:
            # 筛选该泵的稳态数据
            pump_data = steady_data[steady_data['pump_id'] == pump_id].copy()
            
            if len(pump_data) == 0:
                print(f" 泵{pump_id}无稳态数据")
                return None, None
            
            # 获取流量和扬程数据
            flow_col = None
            head_col = f'H_{pump_id}'
            
            # 尝试找到流量列
            possible_flow_cols = [
                f'SSBF_ZO_Flow_ChuShuiGuan_{pump_id}_Instant',
                f'SSBF_Zi_{pump_id}_Press_Pump_Behind_Press',  # 作为备用
                f'flow_pump_{pump_id}'
            ]
            
            for col in possible_flow_cols:
                if col in pump_data.columns:
                    flow_col = col
                    break
            
            if flow_col is None:
                # 如果没找到特定列，尝试通用的流量列
                for col in pump_data.columns:
                    if 'flow' in col.lower() and 'instant' in col.lower():
                        flow_col = col
                        break
            
            if flow_col is None or head_col not in pump_data.columns:
                print(f" 泵{pump_id}缺少流量或扬程数据列")
                return None, None
            
            # 提取数据并去除可能的异常值
            pump_data = pump_data.dropna(subset=[flow_col, head_col])
            
            Q_real = pump_data[flow_col].values
            H_real = pump_data[head_col].values
            
            return Q_real, H_real
            
        except Exception as e:
            print(f" 提取泵{pump_id}流量-扬程数据失败: {e}")
            return None, None
    
    def theoretical_head_calculation(self, Q, coefficients):
        """
        计算理论扬程
        
        Args:
            Q: 流量
            coefficients: 原始曲线系数
            
        Returns:
            H_predicted: 理论扬程
        """
        A = coefficients.get('quadratic', 0)
        B = coefficients.get('linear', 0)
        C = coefficients.get('intercept', 0)
        
        return A * Q**2 + B * Q + C
    
    def residual_correction(self, Q_real, H_real, original_coefficients):
        """
        基于残差的系数修正
        
        Args:
            Q_real: 实际流量数组
            H_real: 实际扬程数组
            original_coefficients: 原始曲线系数
            
        Returns:
            corrected_coefficients: 修正后的系数
        """
        if len(Q_real) < 3:
            print(" 数据点过少，无法进行系数修正")
            return original_coefficients.copy()
        
        # 计算理论扬程
        H_predicted = np.array([self.theoretical_head_calculation(Q,  \
            original_coefficients) for Q in Q_real])
        
        # 计算残差
        residuals = H_real - H_predicted
        
        # 使用最小二乘法拟合残差函数 ΔH = αQ + β
        try:
            # 构建设计矩阵
            X = np.column_stack([Q_real, np.ones(len(Q_real))])
            
            # 最小二乘解
            alpha_beta, _, _, _ = np.linalg.lstsq(X, residuals, rcond=None)
            alpha, beta = alpha_beta
            
            print(f" 残差函数拟合结果: α = {alpha:.6e}, β = {beta:.6f}")
            
            # 计算修正后的系数
            corrected_coefficients = original_coefficients.copy()
            corrected_coefficients['linear'] = original_coefficients.get('linear', 0) + alpha
            corrected_coefficients['intercept'] = original_coefficients.get('intercept', 0) + beta
            
            # 保存残差拟合参数
            corrected_coefficients['residual_alpha'] = float(alpha)
            corrected_coefficients['residual_beta'] = float(beta)
            corrected_coefficients['correction_applied'] = True
            
            return corrected_coefficients
            
        except Exception as e:
            print(f" 残差拟合失败: {e}")
            return original_coefficients.copy()
    
    def run_correction(self, steady_data, group_config_path=None):
        """运行完整的系数修正流程（支持单泵和泵组）"""
        print("\n" + "="*60)
        print("系数修正流程开始")
        print("="*60)
        
        # 加载原始曲线系数
        if not self.load_original_curves():
            print(" 系数修正流程终止")
            return False
        
        # 加载泵组配置（如果提供）
        if group_config_path and os.path.exists(group_config_path):
            self.load_group_config(group_config_path)
        
        corrected_results = {}
        
        # 1. 先修正单泵曲线
        print("\n单泵曲线修正:")
        
        # 对每个泵进行系数修正
        for pump_id_str, original_coeffs in self.original_coefficients.items():
            try:
                if not pump_id_str.startswith('pump_'):
                    continue  # 跳过非单泵配置
                    
                pump_id = int(pump_id_str.split('_')[-1])  # 从"pump_1"中提取1
                print(f"\n 处理泵{pump_id}的系数修正...")
                
                # 检查稳态数据中是否存在该泵的数据
                pump_in_steady_data = steady_data['pump_id'].isin([pump_id]).any() if 'pump_id' in steady_data.columns else False
                
                if not pump_in_steady_data:
                    print(f" 泵{pump_id}在稳态数据中不存在，保留原始系数")
                    corrected_results[pump_id_str] = original_coeffs.copy()
                    corrected_results[pump_id_str]['correction_applied'] = False
                    continue
                
                # 提取流量-扬程数据
                Q_real, H_real = self.extract_flow_head_data(steady_data, pump_id)
                
                if Q_real is None or H_real is None or len(Q_real) < 3:
                    print(f" 泵{pump_id}无有效运行数据或数据点过少，保留原始系数")
                    corrected_results[pump_id_str] = original_coeffs.copy()
                    corrected_results[pump_id_str]['correction_applied'] = False
                    continue
                
                # 执行系数修正
                corrected_coeffs = self.residual_correction(Q_real, H_real, original_coeffs)
                corrected_results[pump_id_str] = corrected_coeffs
                
                # 打印修正信息
                print(f" 泵{pump_id}修正完成:")
                print(f"   原始系数: A={original_coeffs.get('quadratic', 0):.6e}, "
                      f"B={original_coeffs.get('linear', 0):.6f}, "
                      f"C={original_coeffs.get('intercept', 0):.6f}")
                print(f"   修正系数: A={corrected_coeffs.get('quadratic', 0):.6e}, "
                      f"B={corrected_coeffs.get('linear', 0):.6f}, "
                      f"C={corrected_coeffs.get('intercept', 0):.6f}")
                
            except Exception as e:
                print(f" 泵{pump_id}系数修正失败: {e}")
                corrected_results[pump_id_str] = original_coeffs.copy()
                corrected_results[pump_id_str]['correction_applied'] = False
        
        self.corrected_coefficients = corrected_results
        
        # 2. 修正泵组曲线（如果配置存在）
        if self.group_combinations:
            print("\n泵组曲线修正:")
            
            for group_id, pump_ids in self.group_combinations.items():
                try:
                    group_key = f'group_{group_id}'
                    print(f"\n 处理泵组{group_id}(包含泵{pump_ids})...")
                    
                    # 合成理论曲线
                    combined_coeffs = self.combine_pump_curves(pump_ids)
                    
                    # 提取泵组实际运行数据
                    Q_real, H_real = self.extract_group_data(steady_data, group_id)
                    
                    if Q_real is None or H_real is None or len(Q_real) < 3:
                        print(f" 泵组{group_id}无有效运行数据，使用合成曲线")
                        self.group_corrected_coefficients[group_key] = combined_coeffs
                        self.group_corrected_coefficients[group_key]['correction_applied'] = False
                        continue
                    
                    # 执行系数修正
                    corrected_coeffs = self.residual_correction(Q_real, H_real, combined_coeffs)
                    self.group_corrected_coefficients[group_key] = corrected_coeffs
                    
                    # 打印修正信息
                    print(f" 泵组{group_id}修正完成:")
                    print(f"   合成系数: A={combined_coeffs.get('quadratic', 0):.6e}, "
                          f"B={combined_coeffs.get('linear', 0):.6f}, "
                          f"C={combined_coeffs.get('intercept', 0):.6f}")
                    print(f"   修正系数: A={corrected_coeffs.get('quadratic', 0):.6e}, "
                          f"B={corrected_coeffs.get('linear', 0):.6f}, "
                          f"C={corrected_coeffs.get('intercept', 0):.6f}")
                    
                except Exception as e:
                    print(f" 泵组{group_id}系数修正失败: {e}")
                    self.group_corrected_coefficients[group_key] = combined_coeffs.copy()
                    self.group_corrected_coefficients[group_key]['correction_applied'] = False
        
        return True
    
    def save_group_corrected_curves(self, output_path):
        """保存修正后的泵组曲线系数"""
        try:
            # 确保输出目录存在
            output_dir = output_path.parent
            if not output_dir.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f" 创建输出目录: {output_dir}")
            
            # 创建修正后的配置
            corrected_config = {
                'curve_type': 'group_head_curve',
                'equation_format': 'head = AQ² + BQ + C (corrected)',
                'correction_method': 'residual_based',
                'correction_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'coefficients': self.group_corrected_coefficients
            }
            
            # 保存修正后的配置
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(corrected_config, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"\n 泵组修正曲线已保存到: {output_path}")
            return True
            
        except Exception as e:
            print(f" 保存泵组修正曲线失败: {e}")
            return False
    
    def save_corrected_curves(self, output_path):
        """保存修正后的曲线系数"""
        try:
            # 确保输出目录存在
            output_dir = output_path.parent
            if not output_dir.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f" 创建输出目录: {output_dir}")
            
            # 加载原始配置文件结构
            with open(self.config_path, 'r', encoding='utf-8') as f:
                original_config = json.load(f)
            
            # 创建修正后的配置
            corrected_config = {}
            
            # 保留原始配置的基本结构
            for key in ['curve_type', 'fitted_pumps', 'total_pumps', 'units']:
                if key in original_config:
                    corrected_config[key] = original_config[key]
            
            # 确保系数数据完整
            if not self.corrected_coefficients:
                print(" 警告：修正系数为空，使用原始系数")
                corrected_config['coefficients'] = self.original_coefficients
            else:
                corrected_config['coefficients'] = self.corrected_coefficients
            
            # 添加修正信息
            corrected_config['equation_format'] = 'head = AQ² + BQ + C (corrected)'
            corrected_config['correction_info'] = {
                'correction_method': 'residual_based', 
                'correction_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'original_config': str(self.config_path)
            }
            
            # 保存修正后的配置
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(corrected_config, f, indent=2, ensure_ascii=False, default=str)
            
            # 验证文件是否成功写入
            if output_path.exists():
                file_size = output_path.stat().st_size
                print(f"\n 修正后的曲线系数已成功保存到: {output_path}")
                
                # 验证文件内容完整性
                try:
                    with open(output_path, 'r', encoding='utf-8') as f:
                        saved_content = json.load(f)
                    print(f"   验证结果: 文件内容完整，包含 {len(saved_content.get('coefficients', {}))} 个泵的数据")
                except Exception as e:
                    print(f"   验证警告: 文件保存成功但内容读取失败: {e}")
                return True
            else:
                print(" 文件保存失败：输出文件不存在")
                return False
            
        except Exception as e:
            print(f" 保存修正曲线失败: {e}")
            import traceback
            print(f" 详细错误: {traceback.format_exc()}")
            return False



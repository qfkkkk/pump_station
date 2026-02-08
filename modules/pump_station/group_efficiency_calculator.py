#!/usr/bin/env python3
"""
泵组效率计算器
根据泵组流量扬程关系和单泵效率特性，计算泵组流量效率函数参数
"""

import json
import numpy as np
from typing import Dict, List, Tuple
import os


class GroupEfficiencyCalculator:
    """泵组效率计算器"""
    
    def __init__(self, flow_head_file: str, group_flow_head_file: str, flow_efficiency_file: str):
        """
        初始化计算器
        
        Args:
            flow_head_file: 单泵流量扬程函数参数文件路径
            group_flow_head_file: 泵组流量扬程函数参数文件路径  
            flow_efficiency_file: 单泵流量效率函数参数文件路径
        """
        self.flow_head_data = self._load_json(flow_head_file)
        self.group_flow_head_data = self._load_json(group_flow_head_file)
        self.flow_efficiency_data = self._load_json(flow_efficiency_file)
        
        # 水密度 (kg/m³)
        self.water_density = 1000
        # 重力加速度 (m/s²)
        self.gravity = 9.81
        
    def _load_json(self, file_path: str) -> Dict:
        """加载JSON文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def calculate_pump_hydraulic_power(self, pump_id: str, flow_rate: float) -> Tuple[float, float]:
        """
        计算单个水泵在指定流量下的水力功率和输入功耗
        
        Args:
            pump_id: 水泵ID (如 "pump_1")
            flow_rate: 流量 (m³/h)
            
        Returns:
            Tuple[float, float]: (水力功率_W, 输入功耗_W)
        """
        # 获取该泵的流量扬程参数
        flow_head_coeffs = self.flow_head_data['coefficients'][pump_id]
        
        # 计算扬程 H = AQ² + BQ + C
        quadratic = flow_head_coeffs['quadratic']
        linear = flow_head_coeffs['linear']
        intercept = flow_head_coeffs['intercept']
        head = quadratic * (flow_rate**2) + linear * flow_rate + intercept
        
        # 获取该泵的效率参数
        efficiency_coeffs = self.flow_efficiency_data['coefficients'][pump_id]
        
        # 计算效率 η = aQ² + bQ + c (效率单位为%，需要转换为小数)
        eff_quadratic = efficiency_coeffs['quadratic']
        eff_linear = efficiency_coeffs['linear']
        eff_intercept = efficiency_coeffs['intercept']
        efficiency = (eff_quadratic * (flow_rate**2) + eff_linear * flow_rate + eff_intercept) / 100.0
        
        # 确保效率在合理范围内 [0, 1]
        efficiency = max(0.0, min(1.0, efficiency))
        
        # 流量单位转换 m³/h -> m³/s
        flow_rate_m3s = flow_rate / 3600.0
        
        # 计算水力功率 P_w = ρgQH (W)
        hydraulic_power = self.water_density * self.gravity * flow_rate_m3s * head
        
        # 计算输入功耗 P_in = P_w / η
        if efficiency > 0:
            input_power = hydraulic_power / efficiency
        else:
            input_power = float('inf') if hydraulic_power > 0 else 0.0
        
        return hydraulic_power, input_power
    
    def calculate_group_efficiency_coefficients(self, group_id: str) -> Dict:
        """
        计算泵组流量效率函数参数
        
        Args:
            group_id: 泵组ID (如 "group_1+3+5")
            
        Returns:
            Dict: 包含效率函数参数的字典
        """
        # 获取泵组的流量扬程参数
        group_coeffs = self.group_flow_head_data['coefficients'][group_id]
        pump_ids = group_coeffs['pump_ids']
        
        # 生成流量采样点 (从100到2000 m³/h，步长为50 m³/h)
        flow_rates = np.arange(100, 2001, 50)
        
        group_efficiencies = []
        
        for flow_rate in flow_rates:
            total_hydraulic_power = 0.0
            total_input_power = 0.0
            
            # 对于泵组中的每个水泵，等分流量
            individual_flow_rate = flow_rate / len(pump_ids)
            
            valid_pumps = 0
            for pump_id_num in pump_ids:
                pump_id = f"pump_{pump_id_num}"
                try:
                    hydraulic_power, input_power = self.calculate_pump_hydraulic_power(pump_id, individual_flow_rate)
                    
                    # 检查是否有效功率
                    if not np.isnan(hydraulic_power) and not np.isnan(input_power) and input_power > 0:
                        total_hydraulic_power += hydraulic_power
                        total_input_power += input_power
                        valid_pumps += 1
                except Exception:
                    # 如果某个泵计算失败，跳过
                    continue
            
            # 计算泵组效率 (至少需要一个有效泵)
            if valid_pumps > 0 and total_input_power > 0:
                group_efficiency = total_hydraulic_power / total_input_power
            else:
                group_efficiency = 0.0
            
            group_efficiencies.append(group_efficiency)
        
        # 检查是否有有效的效率数据
        valid_efficiencies = [eff for eff in group_efficiencies if eff > 0 and not np.isnan(eff)]
        
        if len(valid_efficiencies) < 5:  # 如果有效数据点过少
            # 更智能的处理方式：使用单泵效率的加权平均
            avg_efficiency = 0.0
            valid_pumps = 0
            
            for pump_id_num in pump_ids:
                pump_id = f"pump_{pump_id_num}"
                try:
                    # 取单泵在50%额定流量下的效率作为参考
                    _, input_power = self.calculate_pump_hydraulic_power(pump_id, 1000/len(pump_ids))
                    if input_power > 0:
                        eff_coeff = self.flow_efficiency_data['coefficients'][pump_id]
                        pump_eff = (eff_coeff['quadratic']*(1000**2) + eff_coeff['linear']*1000 + eff_coeff['intercept'])/100
                        avg_efficiency += pump_eff
                        valid_pumps += 1
                except:
                    continue
            
            avg_efficiency = (avg_efficiency/valid_pumps)*100 if valid_pumps > 0 else 0.0
            
            return {
                'quadratic': 0.0,
                'linear': 0.0,
                'intercept': float(avg_efficiency * 100),  # 转换为百分比
                'r_squared': 0.0,
                'rmse': 0.0,
                'pump_ids': pump_ids,
                'flow_range': {
                    'min': int(min(flow_rates)),
                    'max': int(max(flow_rates)),
                    'step': 50
                },
                'calculation_note': '简化处理：有效数据点不足，使用平均值'
            }
        
        # 将效率转换为百分比，用于多项式拟合
        group_efficiencies_pct = [eff * 100 for eff in group_efficiencies]
        
        try:
            # 使用多项式拟合效率曲线 (二次多项式)
            coefficients = np.polyfit(flow_rates, group_efficiencies_pct, 2)
            
            # 计算拟合优度指标
            fitted_values = np.polyval(coefficients, flow_rates)
            residuals = np.array(group_efficiencies_pct) - fitted_values
            
            # 检查分母是否为0 (当所有效率值相同时会发生)
            total_variance = np.sum((np.array(group_efficiencies_pct) - np.mean(group_efficiencies_pct))**2)
            
            if total_variance == 0:
                r_squared = 1.0  # 所有点都在一条水平线上，完美拟合
            else:
                r_squared = 1 - np.sum(residuals**2) / total_variance
            
            rmse = np.sqrt(np.mean(residuals**2))
            
            return {
                'quadratic': float(coefficients[0]),
                'linear': float(coefficients[1]),
                'intercept': float(coefficients[2]),
                'r_squared': float(r_squared),
                'rmse': float(rmse),
                'pump_ids': pump_ids,
                'flow_range': {
                    'min': int(min(flow_rates)),
                    'max': int(max(flow_rates)),
                    'step': 50
                },
                'calculation_note': '二次多项式拟合'
            }
            
        except Exception as e:
            # 如果拟合失败，使用线性拟合或平均值
            try:
                # 尝试线性拟合
                coefficients = np.polyfit(flow_rates, group_efficiencies_pct, 1)
                fitted_values = np.polyval(coefficients, flow_rates)
                residuals = np.array(group_efficiencies_pct) - fitted_values
                
                total_variance = np.sum((np.array(group_efficiencies_pct) - np.mean(group_efficiencies_pct))**2)
                r_squared = 1 - (np.sum(residuals**2) / total_variance) if total_variance > 0 else 0.0
                rmse = np.sqrt(np.mean(residuals**2))
                
                return {
                    'quadratic': 0.0,
                    'linear': float(coefficients[0]),
                    'intercept': float(coefficients[1]),
                    'r_squared': float(r_squared),
                    'rmse': float(rmse),
                    'pump_ids': pump_ids,
                    'flow_range': {
                        'min': int(min(flow_rates)),
                        'max': int(max(flow_rates)),
                        'step': 50
                    },
                    'calculation_note': '线性拟合（二次拟合失败）'
                }
            except:
                # 如果线性拟合也失败，使用平均值
                avg_efficiency = np.mean(group_efficiencies_pct)
                
                return {
                    'quadratic': 0.0,
                    'linear': 0.0,
                    'intercept': float(avg_efficiency),
                    'r_squared': 0.0,
                    'rmse': 0.0,
                    'pump_ids': pump_ids,
                    'flow_range': {
                        'min': int(min(flow_rates)),
                        'max': int(max(flow_rates)),
                        'step': 50
                    },
                    'calculation_note': '使用平均值（拟合失败）'
                }
    
    def generate_all_group_efficiency_curves(self) -> Dict:
        """
        为所有泵组生成效率曲线参数
        
        Returns:
            Dict: 包含所有泵组效率参数的字典
        """
        results = {}
        
        for group_id in self.group_flow_head_data['coefficients'].keys():
            print(f"正在计算泵组 {group_id} 的效率参数...")
            
            try:
                coefficients = self.calculate_group_efficiency_coefficients(group_id)
                results[group_id] = coefficients
                
                print(f"泵组 {group_id} 计算完成: R² = {coefficients['r_squared']:.4f}, RMSE = {coefficients['rmse']:.4f}")
                
            except Exception as e:
                print(f"计算泵组 {group_id} 时出错: {e}")
                results[group_id] = {'error': str(e)}
        
        return results
    
    def save_to_json(self, data: Dict, output_file: str):
        """
        将结果保存为JSON文件
        
        Args:
            data: 要保存的数据
            output_file: 输出文件路径
        """
        output_dir = os.path.dirname(output_file)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        output_data = {
            'curve_type': 'group_efficiency_curve',
            'equation_format': 'efficiency = aQ² + bQ + c',
            'generation_date': '2025-12-16',
            'source_configs': {
                'flow_head': os.path.abspath('modules/pump_station/config/flow_head.json'),
                'group_flow_head': os.path.abspath('modules/pump_station/config/group_flow_head.json'),
                'flow_efficiency': os.path.abspath('modules/pump_station/config/flow_efficiency_mechanism.json')
            },
            'units': {
                'flow': 'm³/h',
                'efficiency': '%'
            },
            'calculation_method': '基于水力功率叠加原理计算泵组效率',
            'coefficients': data
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"泵组效率参数已保存至: {output_file}")


def main():
    """主函数"""
    # 文件路径配置
    flow_head_file = 'modules/pump_station/config/flow_head.json'
    group_flow_head_file = 'modules/pump_station/config/group_flow_head.json'
    flow_efficiency_file = 'modules/pump_station/config/flow_efficiency_mechanism.json'
    output_file = 'modules/pump_station/config/flow_efficiency.json'
    
    # 创建计算器实例
    calculator = GroupEfficiencyCalculator(flow_head_file, group_flow_head_file, flow_efficiency_file)
    
    # 生成所有泵组的效率曲线参数
    print("开始计算泵组效率参数...")
    efficiency_data = calculator.generate_all_group_efficiency_curves()
    
    # 保存结果
    calculator.save_to_json(efficiency_data, output_file)
    
    print("泵组效率参数计算完成！")


if __name__ == '__main__':
    main()
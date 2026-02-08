#!/usr/bin/env python3
"""
流量-功耗函数校准模块
功能：
1. 加载机理模型参数
2. 基于稳态数据校准函数系数
3. 保存校准后的参数
"""

import json
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares


class PowerFunctionCalibrator:
    """流量-功耗函数校准器"""
    
    def __init__(self):
        self.config_path = Path(__file__).parent.parent / "config"
        self.mechanism_params = None
        self.calibrated_params = {
            "curve_type": "flow_power_calibrated",
            "equation_format": "power = aQ² + bQ + c",
            "units": {
                "flow": "m³/h",
                "power": "kW"
            },
            "coefficients": {}
        }
    
    def load_mechanism_params(self):
        """加载机理模型参数"""
        try:
            with open(self.config_path / "flow_power_mechanism.json", 'r') as f:
                self.mechanism_params = json.load(f)
            print("成功加载机理参数")
            return True
        except Exception as e:
            print(f"加载机理参数失败: {e}")
            return False
    
    def calibrate(self, steady_data):
        """基于稳态数据校准函数"""
        if not self.mechanism_params:
            print("请先加载机理参数")
            return False
        
        print("\n 开始校准流量-功耗函数...")
        
        # 检查数据列
        print("可用数据列:", list(steady_data.columns))  # 显示前10列确认列名
        
        # 功率列映射
        power_col_mapping = {
            1: "CanShu_DSC_YC_YC_6204_P",
            3: "CanShu_DSC_YC_YC_6206_P", 
            5: "CanShu_DSC_YC_YC_6107_P",
            7: "CanShu_DSC_YC_YC_6109_P",
            9: "CanShu_DSC_YC_YC_6208_P",
            11: "CanShu_DSC_YC_YC_6111_P"
        }
        
        for pump_id in [1, 3, 5, 7, 9, 11]:
            # 准备数据列名
            flow_col = f"SSBF_ZO_Flow_ChuShuiGuan_{pump_id}_Instant"
            power_col = power_col_mapping[pump_id]
            
            # 检查列是否存在
            if flow_col not in steady_data.columns:
                print(f"泵{pump_id}流量列{flow_col}缺失，跳过")
                continue
            if power_col not in steady_data.columns:
                print(f"泵{pump_id}功耗列{power_col}缺失，跳过")
                continue
                
            pump_data = steady_data[[flow_col, power_col]].dropna()
            if len(pump_data) < 50:
                print(f"泵{pump_id}数据不足({len(pump_data)}行)，跳过")
                continue
            
            # 获取初始参数
            try:
                init_params = self.mechanism_params['coefficients'][f'pump_{pump_id}']
                p0 = [init_params['quadratic'], init_params['linear'], init_params['intercept']]
                
                # 调整参数范围以避免边界冲突
                # 对于负参数，确保下限<上限
                bounds_lower = []
                bounds_upper = []
                for p in p0:
                    if p < 0:
                        lower = 1.2 * p  # 扩大负面参数的范围  
                        upper = 0.8 * p
                    else:
                        lower = 0.8 * p
                        upper = 1.2 * p
                    
                    # 确保lower < upper
                    if lower > upper:
                        lower, upper = upper, lower
                    
                    bounds_lower.append(lower)
                    bounds_upper.append(upper)
                
            except KeyError:
                print(f"泵{pump_id}机理参数缺失，跳过")
                continue
            
            # 定义残差函数
            def residuals(params, Q, P):
                a, b, c = params
                return P - (a * Q**2 + b * Q + c)
            
            # 参数校准
            try:
                result = least_squares(
                    residuals,
                    p0,
                    args=(pump_data[flow_col], pump_data[power_col]),
                    bounds=(bounds_lower, bounds_upper)
                )
                
                # 保存结果
                self.calibrated_params['coefficients'][f'pump_{pump_id}'] = {
                    'quadratic': result.x[0],
                    'linear': result.x[1],
                    'intercept': result.x[2],
                    'rmse': np.sqrt(np.mean(residuals(result.x, pump_data[flow_col], pump_data[power_col])**2)),
                    'samples': len(pump_data),
                    'initial_rmse': np.sqrt(np.mean(residuals(p0, pump_data[flow_col], pump_data[power_col])**2))
                }
                print(f"泵{pump_id}校准完成 - RMSE: \
                    {self.calibrated_params['coefficients'][f'pump_{pump_id}']['rmse']:.2f} \
                    (初始: {self.calibrated_params['coefficients'][f'pump_{pump_id}']['initial_rmse']:.2f})")
                
            except Exception as e:
                print(f"泵{pump_id}校准失败: {e}")
        
        return len(self.calibrated_params['coefficients']) > 0
    
    def save_calibrated_params(self):
        """保存校准后的参数"""
        try:
            output_path = self.config_path / "flow_power.json"
            with open(output_path, 'w') as f:
                json.dump(self.calibrated_params, f, indent=4)
            print(f"\n 校准参数已保存到: {output_path}")
            return True
        except Exception as e:
            print(f"保存校准参数失败: {e}")
            return False


def calibrate_power_function(steady_data):
    """执行完整的校准流程"""
    calibrator = PowerFunctionCalibrator()
    if calibrator.load_mechanism_params():
        if calibrator.calibrate(steady_data):
            calibrator.save_calibrated_params()
            return True
    return False
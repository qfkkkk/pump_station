#!/usr/bin/env python3
"""
泵组流量-功耗函数校准模块
功能：
1. 基于单泵工况曲线合成泵组理论曲线
2. 利用泵组稳态数据修正曲线参数
3. 保存校准后的泵组曲线
"""

import json
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares


class GroupPowerFunctionCalibrator:
    """泵组流量-功耗函数校准器"""
    
    def __init__(self):
        self.config_path = Path(__file__).parent.parent / "config"
        self.head_params = None
        self.power_params = None
        self.group_params = {
            "curve_type": "group_flow_power_calibrated",
            "equation_format": "power = aQ² + bQ + c",
            "units": {
                "flow": "m³/h",
                "power": "kW"
            },
            "coefficients": {}
        }
    
    def load_single_pump_curves(self):
        """加载单泵流量-扬程和流量-功耗参数"""
        
        try:
            with open(self.config_path / "flow_head_mechanism.json", 'r') as f:
                self.head_params = json.load(f)
            with open(self.config_path / "flow_power_mechanism.json", 'r') as f:
                self.power_params = json.load(f)
            
            return True
            
        except Exception as e:
            print(f"加载单泵曲线失败: {e}")
            return False
    
    def find_unique_combinations(self, group_steady_data):
        """从稳态数据中发现所有唯一泵组组合"""
        if 'pump_combination' not in group_steady_data.columns:
            print("数据中缺少泵组组合列")
            return []
        
        # 过滤有效组合（至少包含两个泵）
        valid_combos = []
        for combo in group_steady_data['pump_combination'].unique():
            pumps = combo.split('+')
            if len(pumps) >= 2 and all(p.isdigit() for p in pumps):
                valid_combos.append(combo)
        
        print(f"发现 {len(valid_combos)} 个有效泵组组合")
        return valid_combos

    def synthesize_group_curve(self, group_steady_data=None):
        """基于单泵曲线合成泵组理论曲线"""
        if not self.head_params or not self.power_params:
            print("请先加载单泵曲线参数")
            return None
        
        # 获取需要处理的泵组组合
        if group_steady_data is not None:
            pump_combination = self.find_unique_combinations(group_steady_data)
        else:
            # 默认处理常见组合
            pump_combination = ["3+11", "3+7", "1+7", "9+11", "1+5", "5+9", "3+5"]
        
        for combo in pump_combination:
            # 解析泵组组合
            pump_ids = [int(x) for x in combo.split('+')]
            
            # 生成测试流量范围
            Q_range = np.linspace(5000, 30000, 100)
            total_flow = Q_range.copy()
            total_power = np.zeros_like(Q_range)
            
            # 对于每个流量点，计算对应扬程下各泵的流量和功耗
            for i, Q_total in enumerate(Q_range):
                # 初始化变量
                current_power = 0
                target_head = 0
                
                # 第一次迭代：估计目标扬程
                for pump_id in pump_ids:
                    head_coef = self.head_params['coefficients'][f'pump_{pump_id}']
                    power_coef = self.power_params['coefficients'][f'pump_{pump_id}']
                    
                    # 假设等流量分配
                    Q_single = Q_total / len(pump_ids)
                    H_estimate = head_coef['quadratic'] * Q_single**2 + \
                        head_coef['linear'] * Q_single + head_coef['intercept']
                    target_head += H_estimate
                
                target_head /= len(pump_ids)  # 平均扬程作为目标
                
                # 迭代调整各泵流量以满足扬程相等
                max_iter = 10
                for iter in range(max_iter):
                    total_power_i = 0
                    total_flow_i = 0
                    
                    for pump_id in pump_ids:
                        head_coef = self.head_params['coefficients'][f'pump_{pump_id}']
                        power_coef = self.power_params['coefficients'][f'pump_{pump_id}']
                        
                        # 求解在目标扬程下的单泵流量
                        # H = aQ² + bQ + c => aQ² + bQ + (c - H) = 0
                        a = head_coef['quadratic']
                        b = head_coef['linear']
                        c = head_coef['intercept'] - target_head
                        
                        # 解二次方程，取正根
                        discriminant = b**2 - 4 * a * c
                        if discriminant >= 0:
                            Q_single = (-b + np.sqrt(discriminant)) / (2 * a)
                            if Q_single > 0:
                                P_single = power_coef['quadratic'] * Q_single**2 + \
                                    power_coef['linear'] * Q_single + power_coef['intercept']
                                total_power_i += P_single
                                total_flow_i += Q_single
                    
                    # 更新目标扬程
                    if abs(total_flow_i - Q_total) < 1:  # 流量收敛
                        total_power[i] = total_power_i
                        total_flow[i] = total_flow_i
                        break
                    else:
                        # 调整目标扬程
                        target_head *= Q_total / total_flow_i
                
            # 拟合泵组二次曲线
            if len(total_flow) > 3:
                try:
                    coefficients = np.polyfit(total_flow, total_power, 2)
                    self.group_params['coefficients'][combo] = {
                        'quadratic': coefficients[0],
                        'linear': coefficients[1],
                        'intercept': coefficients[2],
                        'samples': len(total_flow),
                        'flow_range': [min(total_flow), max(total_flow)]
                    }
                    print(f"组合 {combo} 理论曲线拟合完成")
                    
                except Exception as e:
                    print(f"组合 {combo} 理论曲线拟合失败: {e}")


        return self.group_params
    
    def calibrate_with_group_data(self, group_steady_data):
        """利用泵组稳态数据修正曲线"""
        if not self.group_params['coefficients']:
            print("请先合成理论曲线")
            return False
        
        # 按泵组组合处理
        combinations = group_steady_data['pump_combination'].unique()
        
        for combo in combinations:
            if combo not in self.group_params['coefficients']:
                print(f"组合 {combo} 无理论曲线，跳过")
                continue
            
            # 获取该组合的稳态数据
            combo_data = group_steady_data[group_steady_data['pump_combination'] == combo]
            if len(combo_data) < 10:
                print(f"组合 {combo} 数据不足({len(combo_data)}行)，跳过")
                continue
            
            # 提取流量和功耗数据
            Q_data = combo_data['total_flow'].values
            P_data = combo_data['total_power'].values
            
            # 获取理论参数
            theoretical_params = self.group_params['coefficients'][combo]
            p0 = [theoretical_params['quadratic'], theoretical_params['linear'], theoretical_params['intercept']]
            
            # 定义残差函数
            def residuals(params, Q, P):
                a, b, c = params
                return P - (a * Q**2 + b * Q + c)
            
            # 参数校准
            try:
                # 智能边界设置（处理负参数）
                bounds_lower = []
                bounds_upper = []
                for p in p0:
                    if p < 0:
                        lower = 1.2 * p  # 更负
                        upper = 0.8 * p  # 较不負
                    else:
                        lower = 0.8 * p
                        upper = 1.2 * p
                    
                    # 确保严格满足 lower < upper
                    if abs(lower - upper) < 1e-10:  # 防止浮点误差
                        lower -= 1e-10
                    
                    bounds_lower.append(lower)
                    bounds_upper.append(upper)
                
                result = least_squares(residuals, p0, args=(Q_data, P_data), 
                                     bounds=(bounds_lower, bounds_upper))
                
                # 更新参数
                self.group_params['coefficients'][combo].update({
                    'quadratic': result.x[0],
                    'linear': result.x[1],
                    'intercept': result.x[2],
                    'rmse': np.sqrt(np.mean(residuals(result.x, Q_data, P_data)**2)),
                    'samples': len(Q_data),
                    'calibrated': True
                })
                
                print(f"组合 {combo} 校准完成 - RMSE: {self.group_params['coefficients'][combo]['rmse']:.2f}")
                
            except Exception as e:
                print(f"组合 {combo} 校准失败: {e}")
        
        return len([c for c in self.group_params['coefficients'].values() if c.get('calibrated', False)]) > 0
    
    def save_calibrated_params(self):
        """保存校准后的参数"""
        try:
            output_path = self.config_path / "group_flow_power.json"
            with open(output_path, 'w') as f:
                json.dump(self.group_params, f, indent=4)
            print(f"\n 泵组校准参数已保存到: {output_path}")
            return True
        except Exception as e:
            print(f"保存泵组校准参数失败: {e}")
            return False


def calibrate_group_power_function(group_steady_data):
    """执行完整的泵组校准流程"""
    calibrator = GroupPowerFunctionCalibrator()
    return calibrator  # 返回校准器实例，让调用方控制流程


# 测试函数
def test_group_calibration():
    """测试泵组校准功能"""
    # 创建虚拟数据用于测试
    dummy_data = {
        'pump_combination': ['3+11', '3+11', '3+7'],
        'total_flow': [15000, 18000, 20000],
        'total_power': [2500, 3000, 3500]
    }
    
    import pandas as pd
    dummy_df = pd.DataFrame(dummy_data)
    
    calibrator = GroupPowerFunctionCalibrator()
    if calibrator.load_single_pump_curves():
        calibrator.synthesize_group_curve()
        calibrator.calibrate_with_group_data(dummy_df)
        calibrator.save_calibrated_params()


if __name__ == "__main__":
    test_group_calibration()
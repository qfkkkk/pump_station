#!/usr/bin/env python3
"""
泵机理曲线拟合脚本
功能：
1. 读取pump_test.csv文件
2. 为每个泵拟合三种机理曲线：
   - 流量-扬程关系 (Q-H)
   - 扬程-功耗关系 (H-P)
   - 扬程-效率关系 (H-η)
3. 保存系数到JSON配置文件
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline


class PumpMechanismFitter:
    """泵机理曲线拟合器"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.test_data_file = self.project_root / "dataset" / "pump_test.csv"
        self.config_dir = self.project_root / "modules" / "pump_station" / "config"
        
        # 确保配置目录存在
        self.config_dir.mkdir(exist_ok=True)
        
        # 定义输出文件路径
        self.flow_head_file = self.config_dir / "flow_head_mechanism.json"
        self.flow_power_file = self.config_dir / "flow_power_mechanism.json"
        self.flow_efficiency_file = self.config_dir / "flow_efficiency_mechanism.json"
    
    def load_test_data(self):
        """加载测试数据"""
        try:
            if not self.test_data_file.exists():
                raise FileNotFoundError(f"测试数据文件不存在: {self.test_data_file}")
            
            test_data = pd.read_csv(self.test_data_file)
            print(f"✅ 成功读取测试数据，共 {len(test_data)} 行")
            print(f"数据列: {test_data.columns.tolist()}")
            print(f"泵编号: {sorted(test_data['label'].unique())}")
            
            return test_data
            
        except Exception as e:
            print(f"✗ 读取测试数据失败: {e}")
            return None
    
    def fit_curve(self, X, y, curve_name):
        """拟合二次曲线"""
        try:
            # 创建多项式回归模型 (二次)
            model = make_pipeline(
                PolynomialFeatures(degree=2),
                LinearRegression()
            )
            
            # 拟合模型
            model.fit(X, y)
            
            # 获取系数 (格式: [常量项, 一次项系数, 二次项系数])
            coeffs = model.named_steps['linearregression'].coef_
            intercept = model.named_steps['linearregression'].intercept_
            
            # 调整系数顺序为 [二次项, 一次项, 常数项]
            full_coeffs = {
                'quadratic': float(coeffs[2]), 
                'linear': float(coeffs[1]), 
                'intercept': float(intercept)
            }
            
            # 计算拟合效果
            y_pred = model.predict(X)
            r_squared = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
            rmse = np.sqrt(np.mean((y_pred - y) ** 2))
            
            return full_coeffs, r_squared, rmse
            
        except Exception as e:
            print(f"✗ 拟合 {curve_name} 曲线失败: {e}")
            return None, 0, 0
    
    def fit_flow_head_curve(self, group):
        """拟合流量-扬程曲线 (Q-H)"""
        print("拟合流量-扬程关系...")
        X = group[['流量 Q (m3/h)']].values  # 流量作为自变量
        y = group['扬程 H (m)'].values      # 扬程作为因变量
        
        coeffs, r2, rmse = self.fit_curve(X, y, "流量-扬程")
        
        if coeffs:
            print(f"  方程: H = {coeffs['quadratic']:.8f}Q² + {coeffs['linear']:.6f}Q + {coeffs['intercept']:.4f}")
            print(f"  拟合效果: R² = {r2:.4f}, RMSE = {rmse:.4f}")
        
        return coeffs, r2, rmse
    
    def fit_flow_power_curve(self, group):
        """拟合流量-功耗曲线 (Q-P)"""
        print("拟合流量-功耗关系...")
        X = group[['流量 Q (m3/h)']].values      # 流量作为自变量
        y = group['电机平均输入功率 P (kW)'].values  # 功耗作为因变量
        
        coeffs, r2, rmse = self.fit_curve(X, y, "流量-功耗")
        
        if coeffs:
            print(f"  方程: P = {coeffs['quadratic']:.8f}Q² + {coeffs['linear']:.6f}Q + {coeffs['intercept']:.4f}")
            print(f"  拟合效果: R² = {r2:.4f}, RMSE = {rmse:.4f}")
        
        return coeffs, r2, rmse
    
    def fit_flow_efficiency_curve(self, group):
        """拟合流量-效率曲线 (Q-η)"""
        print("拟合流量-效率关系...")
        X = group[['流量 Q (m3/h)']].values  # 流量作为自变量
        y = group['水泵效率 (%)'].values      # 效率作为因变量
        
        coeffs, r2, rmse = self.fit_curve(X, y, "流量-效率")
        
        if coeffs:
            print(f"  方程: η = {coeffs['quadratic']:.8f}Q² + {coeffs['linear']:.6f}Q + {coeffs['intercept']:.4f}")
            print(f"  拟合效果: R² = {r2:.4f}, RMSE = {rmse:.4f}")
        
        return coeffs, r2, rmse
    
    def save_coeffs_to_json(self, coeffs_dict, output_file, curve_type):
        """保存系数到JSON文件"""
        try:
            output_data = {
                "curve_type": curve_type,
                "fitted_pumps": list(coeffs_dict.keys()),
                "total_pumps": len(coeffs_dict),
                "equation_format": f"{curve_type.split('_')[1]} = aQ² + bQ + c",
                "units": {
                    "flow": "m³/h",
                    "head": "m" if "head" in curve_type else "",
                    "power": "kW" if "power" in curve_type else "", 
                    "efficiency": "%" if "efficiency" in curve_type else ""
                },
                "coefficients": coeffs_dict
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            print(f"💾 {curve_type} 系数已保存到: {output_file}")
            return True
            
        except Exception as e:
            print(f"✗ 保存 {curve_type} 系数失败: {e}")
            return False
    
    def fit_all_mechanism_curves(self):
        """拟合所有泵的机理曲线"""
        print("🚀 开始拟合泵的机理曲线")
        print("="*60)
        
        # 读取数据
        test_data = self.load_test_data()
        if test_data is None:
            return False
        
        # 按泵号分组
        pump_groups = test_data.groupby('label')
        
        # 初始化结果字典
        flow_head_coeffs = {}
        flow_power_coeffs = {}
        flow_efficiency_coeffs = {}
        
        for pump_id, group in pump_groups:
            print(f"\n🔧 正在处理泵 {pump_id} (共 {len(group)} 个数据点)")
            print("-" * 40)
            
            # 拟合流量-扬程曲线
            head_coeffs, head_r2, head_rmse = self.fit_flow_head_curve(group)
            if head_coeffs:
                head_coeffs['r_squared'] = head_r2
                head_coeffs['rmse'] = head_rmse
                flow_head_coeffs[f"pump_{pump_id}"] = head_coeffs
            
            # 拟合流量-功耗曲线
            power_coeffs, power_r2, power_rmse = self.fit_flow_power_curve(group)
            if power_coeffs:
                power_coeffs['r_squared'] = power_r2
                power_coeffs['rmse'] = power_rmse
                flow_power_coeffs[f"pump_{pump_id}"] = power_coeffs
            
            # 拟合流量-效率曲线
            efficiency_coeffs, efficiency_r2, efficiency_rmse = self.fit_flow_efficiency_curve(group)
            if efficiency_coeffs:
                efficiency_coeffs['r_squared'] = efficiency_r2
                efficiency_coeffs['rmse'] = efficiency_rmse
                flow_efficiency_coeffs[f"pump_{pump_id}"] = efficiency_coeffs
        
        print("\n" + "="*60)
        print("💾 保存机理曲线系数")
        print("="*60)
        
        # 保存所有系数
        success_count = 0
        
        if flow_head_coeffs:
            if self.save_coeffs_to_json(flow_head_coeffs, self.flow_head_file, "flow_head_mechanism"):
                success_count += 1
                print(f"📊 流量-扬程: 拟合 {len(flow_head_coeffs)} 个泵")
        
        if flow_power_coeffs:
            if self.save_coeffs_to_json(flow_power_coeffs, self.flow_power_file, "flow_power_mechanism"):
                success_count += 1
                print(f"📊 流量-功耗: 拟合 {len(flow_power_coeffs)} 个泵")
        
        if flow_efficiency_coeffs:
            if self.save_coeffs_to_json(flow_efficiency_coeffs, self.flow_efficiency_file, "flow_efficiency_mechanism"):
                success_count += 1
                print(f"📊 流量-效率: 拟合 {len(flow_efficiency_coeffs)} 个泵")
        
        print(f"\n✅ 完成! 成功保存 {success_count}/3 个机理曲线文件")
        
        return success_count == 3
    
    def load_mechanism_curves(self, curve_type="all"):
        """加载已保存的机理曲线系数"""
        files_to_load = []
        
        if curve_type == "all" or curve_type == "flow_head":
            files_to_load.append(("流量-扬程", self.flow_head_file))
        if curve_type == "all" or curve_type == "flow_power":
            files_to_load.append(("流量-功耗", self.flow_power_file))
        if curve_type == "all" or curve_type == "flow_efficiency":
            files_to_load.append(("流量-效率", self.flow_efficiency_file))
        
        results = {}
        for name, file_path in files_to_load:
            try:
                if not file_path.exists():
                    print(f"⚠️ {name} 机理曲线文件不存在: {file_path}")
                    continue
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                results[name] = data
                print(f"✅ 已加载 {name} 机理曲线数据")
                print(f"   包含泵数: {data['total_pumps']}")
                
            except Exception as e:
                print(f"✗ 加载 {name} 机理曲线失败: {e}")
        
        return results


def main():
    """主函数"""
    print("="*60)
    print("🤖 泵机理曲线拟合系统")
    print("="*60)
    
    fitter = PumpMechanismFitter()
    
    # 执行拟合
    success = fitter.fit_all_mechanism_curves()
    
    if success:
        print("\n📁 验证加载机理曲线文件")
        print("-" * 40)
        
        # 验证文件加载
        loaded_data = fitter.load_mechanism_curves("all")
        
        print(f"\n🎉 泵机理曲线拟合完成!")
        print(f"配置文件保存在: {fitter.config_dir}")
        print(f"✅ flow_head_mechanism.json")
        print(f"✅ flow_power_mechanism.json") 
        print(f"✅ flow_efficiency_mechanism.json")
    else:
        print("\n❌ 泵机理曲线拟合失败，请检查错误信息")


if __name__ == "__main__":
    main()
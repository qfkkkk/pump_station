#!/usr/bin/env python3
"""
泵组功率评估脚本
功能：
1. 读取 pump_flow_energy 的所有点位
2. 从数据集中筛选出匹配的点位数据
3. 功率相关数据处理和评估
"""

import pandas as pd
import numpy as np
import sys
import os
import yaml
import json
from pathlib import Path
# from read_config import get_config

from utils.data_filter import DataFilter
from utils.pump_steady_data import SinglePumpPowerSteadySelector, PumpGroupPowerSteadySelector
from utils.power_calibrator import calibrate_power_function
from utils.group_power_calibrator import calibrate_group_power_function

def main(file_name=None, config_name=None, run_steady_state=False, 
        window_size='5min', analyze_mode='group'):
    """主函数
    Args:
        analyze_mode: 'single' 或 'group'，分别对应单泵或泵组分析
    """
    # 构建配置文件路径
    project_root = Path(__file__).parent.parent.parent
    
    if config_name is None:
        config_name = "pump_station.yaml"
    
    if file_name is None:
        file_name = "data_pump_all.csv"
    
    config_path = project_root / "conf" / config_name
    data_path = project_root / "dataset" / file_name
    
    print("="*60)
    print("泵功率评估脚本开始")
    print("="*60)
    
    # 检查文件是否存在
    if not config_path.exists():
        print(f"配置文件不存在: {config_path}")
        return None, None
    
    if not data_path.exists():
        print(f"数据文件不存在: {data_path}")
        return None, None
    
    print(f"配置文件: {config_path}")
    print(f"数据文件: {data_path}")
    
    # 创建配置读取器并获取点位
    filter = DataFilter(data_path, config_path, type='history', model_name='pump_flow_energy')
    data = filter.run()

    if run_steady_state and data is not None:
        print("\n" + "="*60)
        if analyze_mode == 'single':
            print("⚡ 启动单泵功耗稳态数据挑选")
            selector = SinglePumpPowerSteadySelector(data)
        elif analyze_mode == 'group':
            print("🔌 启动泵组功耗稳态数据挑选")
            selector = PumpGroupPowerSteadySelector(data)
        else:
            print(f"⚠️ 未知分析模式: {analyze_mode}")
            print("="*60)
            return data, None
        
        print("="*60)
        steady_data = selector.run(window_size=window_size)
        return data, steady_data
    
    return data, None

if __name__ == "__main__":
    # 运行单泵功耗稳态数据挑选(用于校准)
    raw_data, steady_data = main(
        file_name="data_pump_all.csv",
        config_name="pump_station.yaml",
        run_steady_state=True,
        window_size='5min',
        analyze_mode='single'  # 使用单泵数据进行校准
    )
    
    if steady_data is not None and len(steady_data) > 0:
        print(f"\n🎉 单泵功耗稳态数据挑选完成!")
        print(f"原始数据: {len(raw_data)} 行")
        print(f"稳态数据: {len(steady_data)} 行 ({len(steady_data)/len(raw_data)*100:.2f}%)")
        
        # 执行单泵流量-功耗函数校准
        print("\n" + "="*60)
        print("🔧 开始单泵流量-功耗函数校准")
        print("="*60)
        
        
        if calibrate_power_function(steady_data):
            print("\n✅ 单泵流量-功耗函数校准完成！")
        else:
            print("\n❌ 单泵流量-功耗函数校准失败")
        
        # 运行泵组数据分析（用于泵组校准）
        print("\n" + "="*60)
        print("🔌 开始泵组功耗稳态数据挑选")
        print("="*60)
        
        _, group_steady_data = main(
            file_name="data_pump_all.csv",
            config_name="pump_station.yaml", 
            run_steady_state=True,
            window_size='5min',
            analyze_mode='group'
        )
        
        if group_steady_data is not None and len(group_steady_data) > 0:
            print(f"📊 泵组稳态数据: {len(group_steady_data)} 行")
            
            # 执行泵组流量-功耗函数校准
            print("\n" + "="*60)
            print("🔧 开始泵组流量-功耗函数校准")
            print("="*60)
            

            calibrator = calibrate_group_power_function(group_steady_data)
            
            if calibrator is not None:
                if calibrator.load_single_pump_curves():
                    # 先合成理论曲线（传入泵组数据自动发现所有组合）
                    if calibrator.synthesize_group_curve(group_steady_data):
                        # 再用实测数据修正
                        if calibrator.calibrate_with_group_data(group_steady_data):
                            calibrator.save_calibrated_params()
                            print("\n✅ 泵组流量-功耗函数校准完成！")
                        else:
                            print("\n❌ 泵组曲线修正失败")
                    else:
                        print("\n❌ 泵组理论曲线合成失败")
                else:
                    print("\n❌ 单泵曲线加载失败")
            else:
                print("\n❌ 泵组校准器初始化失败")
        else:
            print("\n⚠️ 没有泵组稳态数据，跳过泵组校准")
    else:
        print("\n❌ 单泵功耗稳态数据挑选失败！")
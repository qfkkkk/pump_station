#!/usr/bin/env python3
"""
多泵评估脚本
功能：
1. 读取 pump_flow_head 的所有点位（history模式）
2. 从数据集中筛选出匹配的点位数据
3. 泵组稳态数据挑选
4. 系数修正
"""

import pandas as pd
import numpy as np
import sys
import os
import yaml
import json
from pathlib import Path
# from utils.read_config import get_config

from utils.data_filter import DataFilter
from utils.steady_data import SteadyStateDataSelector,PumpGroupSteadyStateSelector
from utils.head_curve_coffcient_correction import CurveCoefficientCorrection, PumpGroupCurveFitter



def main(file_name=None, config_name=None, run_steady_state=False, window_size='5min', 
         remove_outliers=False, num_bins=20, sigma_threshold=3, run_correction=False):
    """主函数"""
    filter = DataFilter(file_name, config_name)
    filtered_data = filter.run()
    
    single_steady_data = None
    group_steady_data = None
    
    if run_steady_state and filtered_data is not None:
        print("\n" + "="*60)
        print("单泵稳态数据挑选")
        print("="*60)
        
        single_selector = SteadyStateDataSelector(filtered_data)
        single_steady_data = single_selector.run_steady_state_selection(
            window_size=window_size, 
            remove_outliers=remove_outliers,
            num_bins=num_bins,
            sigma_threshold=sigma_threshold
        )
        
        print("\n" + "="*60)
        print("泵组稳态数据挑选")
        print("="*60)
        
        group_selector = PumpGroupSteadyStateSelector(filtered_data)
        group_steady_data = group_selector.run(
            window_size=window_size
        )
    
    # 运行系数修正
        if run_correction and single_steady_data is not None and len(single_steady_data) > 0:
            print("\n" + "="*60)
            print("单泵系数修正")
            print("="*60)
            
            # 构建配置文件路径
            config_dir = Path(__file__).parent / "config"
            original_config_path = config_dir / "flow_head_mechanism.json"
            output_config_path = config_dir / "flow_head.json"
            
            if original_config_path.exists():
                # 单泵修正
                single_corrector = CurveCoefficientCorrection(original_config_path)
                if single_corrector.run_correction(single_steady_data):
                    single_corrector.save_corrected_curves(output_config_path)
                
                # 泵组修正
                if group_steady_data is not None and len(group_steady_data) > 0:
                    print("\n" + "="*60)
                    print("泵组曲线拟合")
                    print("="*60)
                    
                    group_fitter = PumpGroupCurveFitter(original_config_path)
                    if group_fitter.run_correction(group_steady_data):
                        group_output_path = config_dir / "group_flow_head.json"
                        group_fitter.save_group_curves(group_output_path)
            else:
                print(f" 原始配置文件不存在: {original_config_path}")
    
    
    return filtered_data, single_steady_data, group_steady_data


if __name__ == "__main__":
    # 检查文件路径
    project_root = Path(__file__).parent.parent.parent
    config_name = "pump_station.yaml"
    file_name = "data_pump_all.csv"
    
    # 运行泵组稳态数据挑选并启用异常数据去除和系数修正
    main_data, single_steady_data, group_steady_data = main(
        file_name=file_name, 
        config_name=config_name, 
        run_steady_state=True,
        window_size='5min',
        remove_outliers=True,  # 启用异常数据去除
        num_bins=20,          # Q值分箱数量
        sigma_threshold=3,    # 3西格玛原则
        run_correction=True   # 启用系数修正
    )
    
    # if single_steady_data is not None and len(single_steady_data) > 0:
    #     print(f"\n 单泵稳态数据挑选完成!")
    #     print(f"原始数据: {len(main_data)} 行")
    #     print(f"稳态数据: {len(single_steady_data)} 行 ({len(single_steady_data)/len(main_data)*100:.2f}%)")
    
    # if group_steady_data is not None and len(group_steady_data) > 0:
    #     print(f"\n 泵组稳态数据挑选完成!")
    #     print(f"原始数据: {len(main_data)} 行")
    #     print(f"稳态数据: {len(group_steady_data)} 行 ({len(group_steady_data)/len(main_data)*100:.2f}%)")

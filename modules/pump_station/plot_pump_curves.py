#!/usr/bin/env python3
"""
单泵流量-功耗曲线可视化工具
从flow_power_mechanism.json读取参数并绘制曲线
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.font_manager as fm
import platform

def plot_pump_curves():
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'SimHei', 'SimSun', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 加载参数文件
    config_path = Path(__file__).parent / "config" / "flow_power_mechanism.json"
    with open(config_path, 'r') as f:
        params = json.load(f)
    
    print("📊 各泵参数分析:")
    for pump_id in [1, 3, 5, 7, 9, 11]:
        coeff = params['coefficients'][f'pump_{pump_id}']
        print(f"泵{pump_id}: a={coeff['quadratic']:.2e}, b={coeff['linear']:.4f}, c={coeff['intercept']:.2f}")
    
    # 创建图形
    plt.figure(figsize=(14, 9))
    
    # 为每个泵生成曲线
    for pump_id in [1, 3, 5, 7, 9, 11]:
        coeff = params['coefficients'][f'pump_{pump_id}']
        
        # 检查二次项系数是否接近0
        if abs(coeff['quadratic']) < 1e-10:
            print(f"⚡ 泵{pump_id}二次项接近0，近似线性关系")
            Q_max = 30000  # 设置较大的流量范围
        else:
            # 计算顶点流量 Q_vertex = -b/(2a)
            Q_vertex = -coeff['linear'] / (2 * coeff['quadratic'])
            
            # 确定合理的流量范围
            if coeff['quadratic'] < 0:  # 凹函数（典型泵特性）
                Q_max = min(max(Q_vertex * 1.5, 20000), 40000)  # 扩展到顶点1.5倍，但不超4万
            else:  # 凸函数
                Q_max = 15000  # 保守范围
        
        # 生成流量点
        Q = np.linspace(0, Q_max, 300)
        
        # 计算功耗 P = aQ² + bQ + c
        P = coeff['quadratic'] * Q**2 + coeff['linear'] * Q + coeff['intercept']
        
        # 过滤有效数据（功耗为正且流量非负）
        valid_mask = (P > 0) & (Q >= 0)
        
        if np.sum(valid_mask) > 10:  # 确保有足够的数据点
            Q_valid = Q[valid_mask]
            P_valid = P[valid_mask]
            
            plt.plot(Q_valid, P_valid, 
                    label=f'泵{pump_id} (P={coeff["quadratic"]:.2e}Q²{coeff["linear"]:+.4f}Q{coeff["intercept"]:+.2f})',
                    linewidth=2.5)
            print(f"✅ 泵{pump_id}: {len(Q_valid)}个点, 流量 {Q_valid[0]:.0f}-{Q_valid[-1]:.0f} m³/h")
        else:
            print(f"⚠️ 泵{pump_id}有效数据不足，仅{np.sum(valid_mask)}个点")
    
    # 图表装饰
    plt.title('单泵流量-功耗特性曲线\n$P = aQ^2 + bQ + c$', fontsize=16, pad=20)
    plt.xlabel('流量 Q (m³/h)', fontsize=14)
    plt.ylabel('功耗 P (kW)', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.tight_layout()
    
    # 设置坐标轴范围
    plt.xlim(0, 30000)
    
    # 保存和显示
    output_path = Path(__file__).parent / "pump_power_curves.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n 曲线图已保存到: {output_path}")
    
    # 创建详细参数表格
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    
    # 创建参数表格
    table_data = []
    headers = ['泵号', '二次项(a)', '线性项(b)', '常数项(c)', 'RMSE', 'R²']
    
    for pump_id in [1, 3, 5, 7, 9, 11]:
        coeff = params['coefficients'][f'pump_{pump_id}']
        table_data.append([
            f'泵{pump_id}',
            f"{coeff['quadratic']:.2e}",
            f"{coeff['linear']:.6f}",
            f"{coeff['intercept']:.4f}",
            f"{coeff['rmse']:.2f}",
            f"{coeff['r_squared']:.4f}"
        ])
    
    table = ax.table(cellText=table_data, colLabels=headers, 
                    loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    ax.set_title('单泵流量-功耗函数参数表', fontsize=14, pad=20)
    
    # 保存参数表
    table_path = Path(__file__).parent / "pump_parameters_table.png"
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    print(f"💾 参数表已保存到: {table_path}")
    
    plt.show()

if __name__ == "__main__":
    plot_pump_curves()
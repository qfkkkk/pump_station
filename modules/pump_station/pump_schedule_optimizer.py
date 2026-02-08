"""
24小时泵组组合输出
"""
import json
import random
from typing import Dict, List, Tuple, Optional, Any
import math
from datetime import datetime

try:
    from .pump_group_optimizer_final import PumpGroupOptimizer
except ImportError:
    from pump_group_optimizer_final import PumpGroupOptimizer

class PumpGroupScheduler:
    def __init__(self, verbose: bool = False):
        """初始化泵组调度器"""
        self.optimizer = PumpGroupOptimizer(verbose)
        self.current_pump_group = []
        self.switch_cost_weight = 0.4  # 进一步提高切换成本权重到0.4，显著减少不必要切换
        self.verbose = verbose

    def set_current_pumps(self, pump_ids: List[str]):
        """设置当前运行的泵组"""
        self.current_pump_group = [f'pump_{pid}' for pid in pump_ids]

    def calculate_switch_cost(self, current: List[str], next_group: List[str]) -> float:
        """计算泵组切换成本"""
        on = set(next_group) - set(current)
        off = set(current) - set(next_group)
        # 大幅增加切换成本基础值，显著减少不必要切换
        base_cost = 30.0  # 从10.0提升到30.0
        per_pump_cost = 8.0  # 从5.0提升到8.0
        return base_cost + per_pump_cost * (len(on) + len(off))

    def is_pump_combination_allowed(self, combination: List[str]) -> bool:
        """检查泵组组合是否允许（与优化器保持一致的约束检查）
        禁止的组合规则：
        1. 1、3、9 这三台泵不能同时出现开两台或者开三台
        2. 5、7、11这三台泵不能出现开两台或者开三台
        具体禁止组合：[1,3],[1,9],[3,9],[1,3,9],[5,11],[5,7],[7,11],[5,7,11]
        注意：跨组组合允许，如[1,7,9]允许（虽然组1有2台，但跨组是允许的）
        """
        # 转换为数字ID列表便于比较
        pump_ids = sorted([int(p.replace('pump_', '')) for p in combination])
        
        # 检查所有可能的禁止组合
        pump_set = set(pump_ids)
        
        # 检查组1的禁止组合
        group1_pumps = [1, 3, 9]
        group1_in_combo = [p for p in pump_ids if p in group1_pumps]
        if len(group1_in_combo) >= 2:
            # 检查是否属于禁止组合
            if pump_set.issuperset({1, 3}) or pump_set.issuperset({1, 9}) or pump_set.issuperset({3, 9}) or pump_set.issuperset({1, 3, 9}):
                return False
        
        # 检查组2的禁止组合
        group2_pumps = [5, 7, 11]
        group2_in_combo = [p for p in pump_ids if p in group2_pumps]
        if len(group2_in_combo) >= 2:
            # 检查是否属于禁止组合
            if pump_set.issuperset({5, 11}) or pump_set.issuperset({5, 7}) or pump_set.issuperset({7, 11}) or pump_set.issuperset({5, 7, 11}):
                return False
        
        return True

    def get_hourly_recommendations(self, flow: float, pressure: float) -> List[Dict]:
        """获取当前小时最优的5个方案"""
        pressure_kpa = pressure * 1000  # MPa转kPa
        solutions = self.optimizer.find_optimal_pump_groups(flow, pressure_kpa)[:5]
        
        filtered_solutions = []
        for sol in solutions:
            # 额外检查是否满足禁止组合约束（双重保障）
            if self.is_pump_combination_allowed(sol['pump_group']):
                sol['switch_cost'] = self.calculate_switch_cost(self.current_pump_group, sol['pump_group'])
                
                # 增强切换惩罚：引入最小效率提升阈值
                current_efficiency = self._estimate_current_pump_efficiency(flow, pressure_kpa)
                efficiency_gain = sol['group_efficiency'] - current_efficiency
                
                # 只有效率提升显著超过阈值时，才考虑切换
                min_efficiency_gain_threshold = 1.5  # 提高阈值到1.5%，进一步减少小额切换
                if efficiency_gain < min_efficiency_gain_threshold:
                    # 对于效率提升很小的方案，大幅增加切换成本
                    adjusted_switch_cost = sol['switch_cost'] * 3.0  # 提高到3倍惩罚
                else:
                    adjusted_switch_cost = sol['switch_cost']
                
                sol['composite_score'] = sol['group_efficiency'] - self.switch_cost_weight * adjusted_switch_cost
                sol['efficiency_gain'] = efficiency_gain
                filtered_solutions.append(sol)
            else:
                if self.verbose:
                    print(f"警告：方案 {sol['pump_group']} 不符合禁止组合约束，已过滤")
        
        # 如果没有符合约束的方案，尝试使用当前泵组（如果允许）
        if not filtered_solutions and self.is_pump_combination_allowed(self.current_pump_group):
            try:
                result = self.optimizer.evaluate_pump_group_configuration(
                    self.current_pump_group, flow, pressure_kpa)
                
                backup_solution = {
                    'pump_group': self.current_pump_group.copy(),
                    'group_efficiency': result['group_efficiency'],
                    'total_power': result['total_power'],
                    'switch_cost': 0,
                    'composite_score': result['group_efficiency'],
                    'constraint_satisfied': result['constraint_satisfied'],
                    'constraint_description': result['constraint_description'],
                    'all_in_normal_range': result['all_in_normal_range']
                }
                filtered_solutions.append(backup_solution)
            except Exception as e:
                if self.verbose:
                    print(f"当前泵组评估失败: {e}")
        
        return sorted(filtered_solutions, key=lambda x: x['composite_score'], reverse=True)

    def _estimate_current_pump_efficiency(self, flow: float, pressure_kpa: float) -> float:
        """估算当前泵组在当前流量压力下的效率"""
        try:
            result = self.optimizer.evaluate_pump_group_configuration(
                self.current_pump_group, flow, pressure_kpa)
            return result['group_efficiency']
        except Exception:
            # 使用默认值作为备用
            return 85.0  # 假设当前泵组效率为85%

    def optimize_24h_schedule(self, hourly_demands: List[Dict]) -> Dict:
        """24小时优化调度
        返回包含24小时调度方案和下一个小时详细方案的完整结果
        Args:
            hourly_demands: 每小时的需求列表，每个元素包含flow和pressure
        Returns:
            {
                'daily_schedule': 24小时调度方案,
                'next_hour_recommendations': 下一个小时的5个最优方案,
                'summary': 汇总信息
            }
        """
        schedule = []
        total_switches = 0
        total_power = 0
        total_efficiency = 0
        
        # 保存下一个小时的详细方案
        next_hour_solutions = None
        
        for hour, demand in enumerate(hourly_demands):
            solutions = self.get_hourly_recommendations(demand['flow'], demand['pressure'])
            
            if not solutions:
                print(f"警告：小时 {hour+1} 未找到满足效率阈值的方案，尝试使用当前泵组评估")
                
                # 使用当前泵组直接评估，获取实际效率而不是设为0
                try:
                    pressure_kpa = demand['pressure'] * 1000
                    # 确保泵组名称格式正确
                    current_pump_ids = [p.replace('pump_', '').replace('pump_', '') for p in self.current_pump_group]
                    pump_ids_for_eval = ['pump_' + p if not p.startswith('pump_') else p for p in current_pump_ids]
                    
                    result = self.optimizer.evaluate_pump_group_configuration(
                        pump_ids_for_eval, demand['flow'], pressure_kpa)
                    
                    # 使用实际的评估结果，而不是设为0
                    best = {
                        'pump_group': self.current_pump_group.copy(),
                        'group_efficiency': result['group_efficiency'],
                        'total_power': result['total_power'],
                        'specific_power_consumption': result['specific_power_consumption'],
                        'switch_cost': 0,  # 保持当前泵组，切换成本为0
                        'composite_score': result['group_efficiency']  # 仅考虑效率，无切换成本
                    }
                    print(f"  -> 当前泵组评估结果: 效率={result['group_efficiency']:.2f}%, 功率={result['total_power']:.1f}kW")
                except Exception as e:
                    print(f"  -> 当前泵组评估失败: {e}, 使用默认值")
                    # 备用方案：仍使用0值但不影响其他计算
                    best = {
                        'pump_group': self.current_pump_group.copy(),
                        'group_efficiency': 0.1,  # 设为最小值而不是0，避免除0
                        'total_power': 0.1,
                        'switch_cost': 0,
                        'composite_score': 0.1
                    }
            else:
                best = solutions[0]
                
                # 如果是第一个小时，保存详细方案
                if hour == 0:
                    next_hour_solutions = solutions[:5]
                
            switches = len(set(best['pump_group']) ^ set(self.current_pump_group))
            
            schedule.append({
                'hour': hour+1,
                'flow': demand['flow'],
                'pressure': demand['pressure'],
                'recommendations': solutions,
                'selected': best,
                'switches': switches
            })
            
            total_switches += switches
            total_power += best['total_power']
            total_efficiency += best['group_efficiency']
            self.current_pump_group = best['pump_group'].copy()
        
        avg_efficiency = total_efficiency / len(schedule) if schedule else 0
        
        return {
            'daily_schedule': schedule,
            'next_hour_recommendations': next_hour_solutions or [],
            'summary': {
                'total_hours': len(schedule),
                'total_switches': total_switches,
                'average_efficiency': avg_efficiency,
                'total_power_consumption': total_power,
                'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        }

    def get_next_hour_top5_solutions(self, flow: float, pressure: float) -> Dict:
        """获取下一个小时的最优五个方案
        返回PumpGroupOptimizer直接返回的top5方案，不经过切换成本调整
        Args:
            flow: 目标流量 (m³/h)
            pressure: 目标压力 (MPa)
        Returns:
            包含最优五个方案的字典，每个方案包含PumpGroupOptimizer返回的完整信息
        """
        pressure_kpa = pressure * 1000  # MPa转kPa
        
        if self.verbose:
            print(f"\n 获取下一个小时的最优三个方案:")
            print(f"   目标流量: {flow} m³/h")
            print(f"   目标压力: {pressure} MPa ({pressure_kpa} kPa)")
            print(f"   当前泵组: {self.current_pump_group}")
        
        try:
            # 直接调用优化器获取前3个最优方案
            raw_solutions = self.optimizer.find_optimal_pump_groups(flow, pressure_kpa)
            
            if not raw_solutions:
                if self.verbose:
                    print(" PumpGroupOptimizer未返回任何方案")
                return {
                    'flow': flow,
                    'pressure': pressure,
                    'solutions': [],
                    'current_pump_group': self.current_pump_group.copy(),
                    'status': 'no_solution'
                }
            
            # 限制为5个最优方案
            top5_solutions = raw_solutions[:5]
            
            if self.verbose:
                print(f" 成功获取 {len(top5_solutions)} 个方案")
                for i, sol in enumerate(top5_solutions, 1):
                    status = "满足流量范围" if sol.get('all_in_normal_range', True) else "超出流量范围"
                    print(f"   方案{i}: {sol['pump_group']} | 效率={sol['group_efficiency']:.1f}% | {status}")
            
            return {
                'flow': flow,
                'pressure': pressure,
                'solutions': top5_solutions,
                'current_pump_group': self.current_pump_group.copy(),
                'status': 'success',
                'generated_at': __import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
        except Exception as e:
            if self.verbose:
                print(f"获取方案失败: {e}")
            return {
                'flow': flow,
                'pressure': pressure,
                'solutions': [],
                'current_pump_group': self.current_pump_group.copy(),
                'status': 'error',
                'error_message': str(e),
                'generated_at': __import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

    def print_next_hour_recommendations(self, flow: float, pressure: float):
        """打印下一个小时最优五个方案的详细信息"""
        result = self.get_next_hour_top5_solutions(flow, pressure)
        
        print(f"\n" + "="*80)
        print(f"下一个小时泵组优化方案 (流量={flow:.0f}m³/h, 压力={pressure:.3f}MPa)")
        print("="*80)
        
        if result['status'] == 'success' and result['solutions']:
            print(f"当前运行泵组: {result['current_pump_group']}")
            print(f"生成时间: {result['generated_at']}")
            print(f"\n最优三个方案:")
            
            for i, solution in enumerate(result['solutions'], 1):
                print(f"\n 方案 {i}:")
                print(f"   泵组组合: {solution['pump_group']}")
                print(f"   泵组效率: {solution['group_efficiency']:.2f}%")
                print(f"   总功耗: {solution['total_power']:.1f} kW")
                print(f"   电单耗: {solution.get('specific_power_consumption', 0):.4f} kW·h/m³")
                
                # 显示流量范围约束状态
                if solution.get('all_in_normal_range', True):
                    print(f"   流量范围:  所有泵均在正常范围内")
                else:
                    print(f"   流量范围:  {len(solution.get('flow_violations', []))}个泵超出范围")
                    for violation in solution.get('flow_violations', []):
                        print(f"     {violation}")
                
                # 显示各泵详细信息
                if solution.get('individual_pumps'):
                    print(f"   各泵详情:")
                    for pump in solution['individual_pumps']:
                        range_status = "GOOD" if pump.get('in_normal_range', True) else "BED"
                        print(f"     {pump['pump_id']}: {pump['flow']:.0f}m³/h, "
                              f"{pump['power']:.1f}kW, 效率{pump['efficiency']:.1f}% {range_status}")
                        
        elif result['status'] == 'no_solution':
            print("未找到满足条件的泵组方案")
        else:
            print(f"优化失败: {result.get('error_message', '未知错误')}")
        
        print("="*80)

def demo_24h_schedule():
    """24小时调度演示（包含下一个小时详细方案）"""
    print("="*80)
    print("24小时调度优化演示（包含下一个小时详细方案）")
    print("="*80)
    
    scheduler = PumpGroupScheduler(verbose=True)
    scheduler.set_current_pumps(['11', '3'])  # 当前运行1号和3号泵
    
    # 示例：未来24小时需求（每小时流量m³/h和压力MPa）
    # 生成更真实的波动数据（流量12000-22000，压力0.4-0.6MPa）
    hourly_demands = []
    base_flow = 17000  # 基准流量
    base_pressure = 0.5  # 基准压力(MPa)
    
    # 根据图片提取的真实数据
    real_hourly_data = [
        [0, 16220.449410829999, 0.5049005824136983], [1, 16542.3939358167, 0.5192991317878307], [2, 17303.450275707044, 0.5241689805069715], [3,  18058.077380453462, 0.5154228412892962],
        [4, 18509.40602830365, 0.4965424192370298], [5, 18104.608587125804, 0.47353755293359723], [6, 16915.65930364281, 0.45510783727737886], [7, 15156.01979862221, 0.44483724337441716],
        [8, 13587.466125437388, 0.439493404051277], [9, 12440.502060744268, 0.4390105992523545], [10, 11812.084405115955, 0.44552511546990625], [11, 11799.83097963893, 0.4604262340249766],
        [12, 12484.344984484716, 0.48084175113609195], [13, 13810.740794086467, 0.4976794693151531], [14, 15277.139942298314, 0.5088930529859111], [15, 16658.820136415958, 0.5102005762376254],
        [16, 17445.373137094568, 0.5040771944378983], [17, 17621.908184683627, 0.49130216434639484], [18, 17468.73456938431, 0.4783570603965166], [19, 17118.840416009552, 0.46902887794276227],
        [20, 16626.80348376214, 0.4675192667679263], [21, 16377.24767930885, 0.47327463140271137], [22, 16239.001823780593, 0.47969655640450715], [23, 16212.512545315414, 0.492]
    ]
    
    for hour, flow, pressure in real_hourly_data:
        hourly_demands.append({
            'flow': flow,
            'pressure': pressure
        })
    
    # 生成24小时调度方案（包含下一个小时详细方案）
    result = scheduler.optimize_24h_schedule(hourly_demands)
    
    # 打印下一个小时详细方案
    print("\n" + "="*80)
    print("下一个小时最优三个方案:")
    print("="*80)
    if result['next_hour_recommendations']:
        for i, solution in enumerate(result['next_hour_recommendations'], 1):
            print(f"\n方案 {i}:")
            print(f"  泵组组合: {solution['pump_group']}")
            print(f"  效率: {solution['group_efficiency']:.2f}%")
            print(f"  功耗: {solution['total_power']:.1f}kW")
            print(f"  综合得分: {solution['composite_score']:.2f}")
            print(f"  切换成本: {solution['switch_cost']:.1f}")
    else:
        print("未找到满足条件的泵组方案")
    
    # 打印24小时调度摘要
    print("\n" + "="*80)
    print("24小时调度结果:")
    print("="*80)
    print(f"总运行小时: {result['summary']['total_hours']}")
    print(f"平均效率: {result['summary']['average_efficiency']:.1f}%")
    print(f"总功耗: {result['summary']['total_power_consumption']:.0f} kW")
    print(f"切换操作次数: {result['summary']['total_switches']}")
    
    # 显示完整24小时调度表
    print("\n完整24小时泵组排班表:")
    print("="*140)
    print("小时 | 流量(m³/h) | 压力(MPa) | 泵组组合 | 效率(%) | 功耗(kW) | 电单耗(kW·h/m³) | 切换操作")
    print("-"*140)
    
    prev_pumps = []  # 记录上一个小时的泵组
    
    for hour_data in result['daily_schedule']:
        selected = hour_data['selected']
        flow = hour_data['flow']
        pressure = hour_data['pressure']
        
        # 计算切换操作
        switches = ""
        if hour_data['switches'] > 0:
            current_pumps = selected['pump_group']
            pumps_on = list(set(current_pumps) - set(prev_pumps))
            pumps_off = list(set(prev_pumps) - set(current_pumps))
            
            if pumps_on:
                switches += f"开:{','.join(pumps_on)} "
            if pumps_off:
                switches += f"关:{','.join(pumps_off)}"
        
        # 计算电单耗
        specific_power = selected['total_power'] / flow if flow > 0 else 0
        
        print(f"{hour_data['hour']:2d} | {flow:8.0f} | {pressure:8.3f} | "
              f"{','.join(selected['pump_group']):15} | "
              f"{selected['group_efficiency']:6.1f}% | {selected['total_power']:7.1f} | "
              f"{specific_power:10.4f} | {switches}")
        
        prev_pumps = selected['pump_group']  # 更新上一个小时的泵组
    
    # 显示每小时的详细配置
    print(f"\n每小时泵组详细配置:")
    print("="*120)
    for hour_data in result['daily_schedule']:
        selected = hour_data['selected']
        print(f"\n小时 {hour_data['hour']:2d}: 流量={hour_data['flow']:6.0f}m³/h, 压力={hour_data['pressure']:.3f}MPa")
        print(f"  选定泵组: {selected['pump_group']}")
        print(f"  泵组效率: {selected['group_efficiency']:.1f}%")
        print(f"  总功耗: {selected['total_power']:.1f}kW")
        print(f"  电单耗: {selected['total_power']/hour_data['flow']:.4f}kW·h/m³" if hour_data['flow'] > 0 else "  电单耗: N/A")
        
        # 显示切换信息
        if hour_data['switches'] > 0:
            print(f"  切换操作: {hour_data['switches']}台泵")
    
    # 显示切换统计
    switch_hours = sum(1 for h in result['daily_schedule'] if h['switches'] > 0)
    print(f"\n切换统计:")
    print(f"总切换次数: {result['summary']['total_switches']}")
    print(f"涉及切换的小时数: {switch_hours}")
    print(f"平均效率: {result['summary']['average_efficiency']:.1f}%")
    print(f"总功耗: {result['summary']['total_power_consumption']:.0f}kW")

def demo_next_hour_solutions():
    """下一个小时方案演示"""
    print("\n" + "="*80)
    print("下一个小时最优三个方案演示")
    print("="*80)
    
    scheduler = PumpGroupScheduler(verbose=True)
    scheduler.set_current_pumps(['1', '3'])  # 当前运行1号和3号泵
    
    # 演示不同的流量和压力组合
    test_cases = [
        (15000, 0.50),   # 中等流量，正常压力
        (8000, 0.45),    # 小流量，较低压力
        (22000, 0.55),   # 大流量，较高压力
    ]
    
    for flow, pressure in test_cases:
        scheduler.print_next_hour_recommendations(flow, pressure)

def demo_next_hour_raw_solutions():
    """获取下一个小时的原始方案数据（程序化使用）"""
    print("\n" + "="*80)
    print("获取下一个小时原始方案数据（API演示）")
    print("="*80)
    
    scheduler = PumpGroupScheduler(verbose=False)
    scheduler.set_current_pumps(['1', '3'])
    
    # 获取下一个小时的原始方案
    flow = 15000
    pressure = 0.5
    result = scheduler.get_next_hour_top5_solutions(flow, pressure)
    
    print(f"目标条件: 流量={flow}m³/h, 压力={pressure}MPa")
    print(f"返回结果状态: {result['status']}")
    print(f"方案数量: {len(result['solutions'])}")
    
    if result['status'] == 'success':
        for i, solution in enumerate(result['solutions'], 1):
            print(f"\n方案 {i}:")
            print(f"  泵组组合: {solution['pump_group']}")
            print(f"  效率: {solution['group_efficiency']:.2f}%")
            print(f"  功耗: {solution['total_power']:.1f}kW")
            print(f"  是否满足流量范围: {solution.get('all_in_normal_range', True)}")

def main():
    """主函数示例"""
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == 'next_hour':
            demo_next_hour_solutions()
        elif mode == 'raw_data':
            demo_next_hour_raw_solutions()
        # elif mode == 'json':
        #     demo_24h_schedule_json()
        else:
            demo_24h_schedule()
    else:
        # 默认执行完整的演示
        demo_24h_schedule()

if __name__ == "__main__":
    main()
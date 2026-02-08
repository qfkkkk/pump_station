"""
泵组组合优化
"""
import json
import random
from typing import Dict, List, Tuple, Optional
import math


class PumpGroupOptimizer:
    """
    泵组优化器
    """

    def __init__(self, verbose: bool = False, available_pumps: list = \
        ['pump_1', 'pump_3', 'pump_5', 'pump_7', 'pump_9', 'pump_11']):
        """初始化泵组优化器"""
        self.verbose = verbose
        self.available_pumps = available_pumps

        # 泵的正常工况流量范围 (m³/h)
        self.normal_flow_ranges = {
            'pump_1': (3500, 5500),    # 1号泵正常流量范围
            'pump_11': (3500, 5500),   # 11号泵正常流量范围
            'pump_3': (6000, 12000),   # 3号泵正常流量范围
            'pump_5': (6000, 12000),   # 5号泵正常流量范围
            'pump_7': (6000, 12000),   # 7号泵正常流量范围
            'pump_9': (6000, 12000)    # 9号泵正常流量范围
        }

        # 加载所有配置文件
        self.load_configs()

        # 常数定义
        self.WATER_DENSITY = 1000  # 水密度 kg/m³
        self.GRAVITY = 9.80665     # 重力加速度 m/s²
        self.KPA_TO_PA = 1000      # kPa到Pa的转换
        
        # 流量-泵组对应关系约束
        self.flow_to_pump_constraints = {
            # 小于12500 m³/h：一台大泵
            'single_large_pump': {'max_flow': 12500, 'pump_count': 1, 'pump_type': 'large'},
            # 12500-17500 m³/h：一大一小两台泵  
            'large_small_combination': {'min_flow': 12500, 'max_flow': 17500, 'pump_count': 2, 'types': ['large', 'small']},
            # 17500-20000 m³/h：推荐两台大泵
            'recommend_double_large': {'min_flow': 17500, 'max_flow': 20000, 'pump_count': 2, 'preferred_type': 'large'},
            # 大于20000 m³/h：强制两台大泵
            'force_double_large': {'min_flow': 20000, 'pump_count': 2, 'required_type': 'large'}
        }
        
        # 泵类型定义（基于流量范围）
        # 大泵：pump_3, pump_5, pump_7, pump_9（流量范围6000-12000m³/h）
        # 小泵：pump_1, pump_11（流量范围3500-5500m³/h）
        self.large_pumps = ['pump_3', 'pump_5', 'pump_7', 'pump_9']  # 大泵
        self.small_pumps = ['pump_1', 'pump_11']  # 小泵

    def load_configs(self):
        """加载所有配置文件"""
        import os
        config_files = {
            'flow_head': 'flow_head.json',
            'flow_power': 'flow_power.json',
            'flow_efficiency': 'flow_efficiency_mechanism.json',
            'group_flow_power': 'group_flow_power.json',
            'group_flow_head': 'group_flow_head.json'
        }

        self.configs = {}
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_dir = os.path.join(current_dir, 'config')
        
        for name, filename in config_files.items():
            path = os.path.join(config_dir, filename)
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.configs[name] = json.load(f)
                if self.verbose:
                    print(f"成功加载配置文件: {filename}")
            except Exception as e:
                print(f"Error loading {path}: {e}")

    def calculate_quadratic_value(self, coefficients: Dict, x: float) -> float:
        """根据二次方程系数计算值 y = ax² + bx + c"""
        a = coefficients.get('quadratic', 0)
        b = coefficients.get('linear', 0)
        c = coefficients.get('intercept', 0)
        return a * x**2 + b * x + c

    def pressure_to_head(self, pressure_kpa: float) -> float:
        """将压力(kPa)转换为扬程(m)"""
        pressure_pa = pressure_kpa * self.KPA_TO_PA
        return pressure_pa / (self.WATER_DENSITY * self.GRAVITY)

    def solve_flow_for_head(self, pump_id: str, target_head: float) -> Optional[float]:
        """根据目标扬程计算泵的流量"""
        coefficients = self.configs['flow_head']['coefficients'].get(
            f'pump_{pump_id}')
        if not coefficients:
            return None

        a = coefficients['quadratic']
        b = coefficients['linear']
        c = coefficients['intercept'] - target_head

        # 如果是线性方程
        if abs(a) < 1e-15:
            if abs(b) < 1e-15:
                return None
            flow = -c / b
            return flow if flow > 0 and flow <= 30000 else None

        # 二次方程解
        discriminant = b**2 - 4 * a * c
        if discriminant < 0:
            return None

        sqrt_discriminant = math.sqrt(discriminant)
        q1 = (-b + sqrt_discriminant) / (2 * a)
        q2 = (-b - sqrt_discriminant) / (2 * a)

        # 选择正的实际解
        valid_flows = [q for q in [q1, q2] if q > 0 and q <= 30000]
        return min(valid_flows) if valid_flows else None

    def calculate_pump_power(self, pump_id: str, flow: float) -> float:
        """计算单泵功率"""
        coefficients = self.configs['flow_power']['coefficients'].get(pump_id)
        if coefficients:
            power = self.calculate_quadratic_value(coefficients, flow)
            # 添加保护：功率不能为负，也不能无限大
            power = max(0.1, power)  # 最小功率0.1kW，避免除0
            power = min(power, 10000)  # 最大功率限制
            return power
        return 0.0

    def calculate_pump_efficiency(self, pump_id: str, flow: float) -> float:
        """计算单泵效率"""
        coefficients = self.configs['flow_efficiency']['coefficients'].get(
            pump_id)
        if coefficients:
            efficiency = self.calculate_quadratic_value(coefficients, flow)
            # 严格限制效率范围，避免0%和100%的极端值
            efficiency = max(1.0, min(99.9, efficiency))  # 限制在1-99.9%
            return efficiency
        return 0.0

    def calculate_group_power(self, pump_group: List[str], flows: List[float]) -> float:
        """计算泵组总功率"""
        group_key = '+'.join(sorted([p.replace('pump_', '')
                             for p in pump_group]))
        group_coeff = self.configs['group_flow_power']['coefficients'].get(
            group_key)

        # 如果有组功率数据，验证系数是否合理
        if group_coeff:
            # 检查系数是否过于接近0（可能是校准问题）
            a, b, c = group_coeff['quadratic'], group_coeff['linear'], group_coeff['intercept']
            
            # 如果系数绝对值都小于1e-10，认为有问题，使用单泵求和作为后备方案
            if abs(a) < 1e-10 and abs(b) < 1e-10 and abs(c) < 1e-10:
                if self.verbose:
                    print(f"警告：泵组{group_key}的功率系数过于接近0，使用单泵功率求和")
                return sum(self.calculate_pump_power(pump, flow)
                           for pump, flow in zip(pump_group, flows))
            
            total_flow = sum(flows)
            calculated_power = self.calculate_quadratic_value(group_coeff, total_flow)
            
            # 二次验证计算结果是否合理
            if calculated_power <= 0.1:  # 功率应该大于0.1kW
                if self.verbose:
                    print(f"警告：泵组{group_key}的功率计算结果异常({calculated_power:.2e}kW)，使用单泵功率求和")
                return sum(self.calculate_pump_power(pump, flow)
                           for pump, flow in zip(pump_group, flows))
            
            return max(0.1, calculated_power)  # 确保功率不为0
        else:
            # 如果没有泵组数据，使用单泵求和
            return sum(self.calculate_pump_power(pump, flow)
                       for pump, flow in zip(pump_group, flows))

    def calculate_hydraulic_power(self, flow: float, head: float) -> float:
        """计算水力功率 (kW)"""
        # 公式: P = ρgQH / 1000
        # Q: m³/s, H: m, ρ: kg/m³, g: m/s², P: kW
        # 需要将m³/h转换为m³/s: ÷3600
        flow_m3s = flow / 3600.0
        hydraulic_power_kw = (self.WATER_DENSITY *
                              self.GRAVITY * flow_m3s * head) / 1000.0
        return hydraulic_power_kw

    def calculate_group_efficiency(self, pump_group: List[str], flows: List[float],
                                   head: float) -> Tuple[float, float]:
        """计算泵组效率和总功率"""
        total_flow = sum(flows)
        
        # 计算泵组总功率（使用单泵功率求和，避免重复计算）
        total_power = sum(self.calculate_pump_power(pump, flow) 
                         for pump, flow in zip(pump_group, flows))

        # 严格的边界检查
        if total_power <= 0.1 or total_flow <= 0.1:  # 避免除0
            return 0.0, total_power
        
        # 计算总水力功率（基于总流量）
        total_hydraulic_power = self.calculate_hydraulic_power(total_flow, head)
        
        # 计算效率：水力功率/电机功率
        efficiency = (total_hydraulic_power / total_power) * 100
        
        # 基于实际泵效率特性，设置合理的效率范围
        efficiency = max(60.0, min(92.0, efficiency))  # 实际泵效率通常在60-92%之间
        
        return efficiency, total_power

    def distribute_flow_proportional(self, pump_group: List[str], target_flow: float,
                                     head: float) -> List[float]:
        """按泵的正常工况范围分配流量，基于泵的实际能力进行合理分配"""
        # 首先检查每台泵的最大可行流量（基于扬程约束）
        max_feasible_flows = []
        for pump_id in pump_group:
            # 求解该泵在目标扬程下的最大可行流量
            pump_max_flow = self.solve_flow_for_head(pump_id.split('_')[1], head)
            if pump_max_flow is None:
                # 使用正常范围上限作为备用
                pump_max_flow = self.normal_flow_ranges[pump_id][1]
            else:
                # 限制不超过正常范围上限，避免过度分配
                pump_max_flow = min(pump_max_flow, self.normal_flow_ranges[pump_id][1])
            max_feasible_flows.append(pump_max_flow)
        
        total_max_flow = sum(max_feasible_flows)
        
        # 如果所有泵的最大总流量都无法满足目标流量，使用最大可行流量
        if total_max_flow < target_flow:
            return max_feasible_flows
        
        # 计算最小可行总流量
        min_total_flow = sum([self.normal_flow_ranges[pump_id][0]
                             for pump_id in pump_group])

        if min_total_flow > target_flow:
            # 如果最小总流量已经超过目标，按各泵最小流量运行
            return [self.normal_flow_ranges[pump_id][0] for pump_id in pump_group]

        # 两阶段分配：先保证最小流量，再按比例分配剩余
        flows = []
        remaining_flow = target_flow
        
        # 第一阶段：分配最小流量
        for i, pump_id in enumerate(pump_group):
            min_flow = self.normal_flow_ranges[pump_id][0]
            # 确保分配流量不超过该泵的最大可行流量
            assigned_flow = min(min_flow, remaining_flow, max_feasible_flows[i])
            flows.append(assigned_flow)
            remaining_flow -= assigned_flow

        # 第二阶段：按比例分配剩余流量（基于剩余容量）
        if remaining_flow > 0:
            total_remaining_capacity = sum(
                max_feasible_flows[i] - flows[i] for i in range(len(pump_group))
                if max_feasible_flows[i] > flows[i]
            )
            
            if total_remaining_capacity > 0:
                for i in range(len(pump_group)):
                    if max_feasible_flows[i] > flows[i]:
                        capacity = max_feasible_flows[i] - flows[i]
                        additional = remaining_flow * (capacity / total_remaining_capacity)
                        # 确保新增流量不超过该泵最大可行流量
                        new_flow = min(max_feasible_flows[i], flows[i] + additional)
                        flows[i] = new_flow

        # 最终验证和调整
        total_assigned = sum(flows)
        if abs(total_assigned - target_flow) > 0.1:
            # 按比例调整到目标流量，但不超过各泵最大可行流量
            scale = target_flow / total_assigned
            flows = [min(max_feasible_flows[i], flows[i] * scale) 
                    for i in range(len(pump_group))]

        return flows

    def evaluate_pump_group_configuration(self, pump_group: List[str], target_flow: float,
                                          target_pressure: float) -> Dict:
        """评估泵组配置"""
        head = self.pressure_to_head(target_pressure)

        # 首先检查是否有泵组的扬程数据
        group_key = '+'.join(sorted([p.replace('pump_', '')
                             for p in pump_group]))
        group_head_coeff = self.configs.get('group_flow_head', {}).get(
            'coefficients', {}).get(f'group_{group_key}')

        if group_head_coeff:
            # 使用泵组扬程曲线计算更精确的总流量
            # 解二次方程 AQ² + BQ + C - H = 0 得到总流量
            a = group_head_coeff['quadratic']
            b = group_head_coeff['linear']
            c = group_head_coeff['intercept'] - head

            # 计算判别式
            discriminant = b**2 - 4 * a * c
            if discriminant >= 0:
                sqrt_discriminant = math.sqrt(discriminant)
                q1 = (-b + sqrt_discriminant) / (2 * a)
                q2 = (-b - sqrt_discriminant) / (2 * a)

                # 选择合理的流量解
                valid_flows = [q for q in [q1, q2] if q > 0 and q <= 30000]
                if valid_flows:
                    # 使用泵组扬程曲线计算的流量
                    target_flow_from_group = min(valid_flows)
                    # if self.verbose:
                    #     print(f"使用泵组扬程曲线计算流量: {target_flow_from_group:.1f} m³/h")

        # 分配流量
        flows = self.distribute_flow_proportional(
            pump_group, target_flow, head)

        # 验证流量是否在正常范围内
        flow_violations = []
        for i, pump_id in enumerate(pump_group):
            flow_i = flows[i]
            min_flow, max_flow = self.normal_flow_ranges[pump_id]
            if flow_i < min_flow or flow_i > max_flow:
                flow_violations.append(
                    f"{pump_id}: {flow_i:.1f} m³/h (范围: {min_flow}-{max_flow})")

        # 计算效率
        efficiency, total_power = self.calculate_group_efficiency(
            pump_group, flows, head)

        # 计算各泵详细信息
        individual_data = []
        for i, pump_id in enumerate(pump_group):
            flow_i = flows[i]
            power_i = self.calculate_pump_power(pump_id, flow_i)
            efficiency_i = self.calculate_pump_efficiency(pump_id, flow_i)
            individual_data.append({
                'pump_id': pump_id,
                'flow': flow_i,
                'power': power_i,
                'efficiency': efficiency_i,
                'in_normal_range': (flow_i >= self.normal_flow_ranges[pump_id][0] and
                                    flow_i <= self.normal_flow_ranges[pump_id][1])
            })

        # 计算电单耗
        specific_power = total_power / \
            target_flow if target_flow > 0 else float('inf')

        # 检查是否满足流量约束
        constraint_satisfied = self.apply_flow_constraints(pump_group, target_flow)
        
        return {
            'pump_group': pump_group,
            'total_flow': target_flow,
            'target_pressure': target_pressure,
            'target_head': head,
            'total_power': total_power,
            'group_efficiency': efficiency,
            'specific_power_consumption': specific_power,
            'individual_pumps': individual_data,
            'flow_violations': flow_violations,
            'all_in_normal_range': len(flow_violations) == 0,
            'constraint_satisfied': constraint_satisfied,
            'constraint_description': self.get_recommended_pump_count_and_type(target_flow)['description']
        }

    def generate_random_combination(self, min_pumps: int = 1, max_pumps: int = 6) -> List[str]:
        """生成随机泵组组合（确保符合禁止组合规则）"""
        max_attempts = 20  # 最大尝试次数，防止无限循环
        for attempt in range(max_attempts):
            num_pumps = random.randint(min_pumps, max_pumps)
            combination = random.sample(self.available_pumps, num_pumps)
            if self.is_pump_combination_allowed(combination):
                return combination
        # 如果多次尝试都失败，返回空组合
        return []

    def generate_compliant_combination(self, target_flow: float, constraint_info: Dict) -> Optional[List[str]]:
        """根据流量约束生成符合约束条件的泵组组合（确保符合禁止组合规则）"""
        pump_count = constraint_info['count']
        max_attempts = 20  # 最大尝试次数
        
        for attempt in range(max_attempts):
            # 根据约束条件生成合适的泵组
            if target_flow < 12500:  # 一台大泵
                if pump_count == 1:
                    combination = [random.choice(self.large_pumps)]
                    if self.is_pump_combination_allowed(combination):
                        return combination
            
            elif 12500 <= target_flow < 17500:  # 一大一小两台泵
                if pump_count == 2:
                    # 尝试生成符合条件的组合
                    large_pump = random.choice(self.large_pumps)
                    small_pump = random.choice(self.small_pumps)
                    combination = [large_pump, small_pump]
                    if self.is_pump_combination_allowed(combination):
                        return combination
            
            elif 17500 <= target_flow < 20000:  # 推荐两台大泵，但允许其他组合
                if pump_count == 2:
                    # 优先生成两台大泵
                    if random.random() < 0.7:  # 70%概率生成两台大泵
                        if len(self.large_pumps) >= 2:
                            large_combination = random.sample(self.large_pumps, 2)
                            if self.is_pump_combination_allowed(large_combination):
                                return large_combination
                    else:  # 30%概率生成其他组合
                        combination = random.sample(self.available_pumps, 2)
                        if self.is_pump_combination_allowed(combination):
                            return combination
            
            else:  # >= 20000 m³/h：强制两台大泵
                if pump_count == 2:
                    if len(self.large_pumps) >= 2:
                        combination = random.sample(self.large_pumps, 2)
                        if self.is_pump_combination_allowed(combination):
                            return combination
        
        # 多次尝试都失败，返回None
        return None

    def mutate_combination(self, combination: List[str]) -> List[str]:
        """变异操作（确保符合禁止组合规则）"""
        max_attempts = 10  # 最大尝试次数
        
        for attempt in range(max_attempts):
            new_combination = combination.copy()

            if random.random() < 0.3 and len(new_combination) > 1:
                # 移除一个泵
                new_combination.pop(random.randint(0, len(new_combination) - 1))

            if random.random() < 0.3 and len(new_combination) < len(self.available_pumps):
                # 添加一个泵
                available = [
                    p for p in self.available_pumps if p not in new_combination]
                if available:
                    new_combination.append(random.choice(available))

            if random.random() < 0.2 and len(new_combination) > 1:
                # 替换一个泵
                available = [
                    p for p in self.available_pumps if p not in new_combination]
                if available:
                    idx = random.randint(0, len(new_combination) - 1)
                    new_combination[idx] = random.choice(available)

            # 检查新组合是否允许
            if self.is_pump_combination_allowed(new_combination):
                return new_combination
        
        # 多次尝试都失败，返回原组合（因为原组合应该已经是允许的）
        return combination.copy()

    def crossover_combinations(self, parent1: List[str], parent2: List[str]) -> List[str]:
        """交叉操作"""
        # 合并并去重
        combined = list(set(parent1 + parent2))
        # 随机选择子代大小
        child_size = random.randint(min(len(parent1), len(parent2)),
                                    max(len(parent1), len(parent2)))
        return random.sample(combined, min(child_size, len(combined)))

    def is_pump_combination_allowed(self, combination: List[str]) -> bool:
        """检查泵组组合是否允许
        禁止的组合规则：
        1. 1、3、9 这三台泵不能同时出现开两台或者开三台（即组1内不能同时开启2台或以上）
        2. 5、7、11这三台泵不能出现开两台或者开三台（即组2内不能同时开启2台或以上）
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

    def apply_flow_constraints(self, combination: List[str], target_flow: float) -> bool:
        """应用流量-泵组约束，判断组合是否符合约束条件"""
        # 首先检查泵组组合是否允许（新的约束条件）
        if not self.is_pump_combination_allowed(combination):
            return False
            
        # 识别泵类型
        large_pumps_in_combo = [p for p in combination if p in self.large_pumps]
        small_pumps_in_combo = [p for p in combination if p in self.small_pumps]
        total_pumps = len(combination)
        
        # 判断组合是否符合约束条件
        pump_constraint = None
        
        # 小于12500 m³/h：一台大泵
        if target_flow < 12500:
            return total_pumps == 1 and len(large_pumps_in_combo) == 1
        
        # 12500-17500 m³/h：一大一小两台泵
        elif 12500 <= target_flow < 17500:
            if total_pumps != 2:
                return False
            return len(large_pumps_in_combo) >= 1 and len(small_pumps_in_combo) >= 1
        
        # 17500-20000 m³/h：推荐两台大泵（柔性约束，优先选择两台大泵）
        elif 17500 <= target_flow < 20000:
            if total_pumps != 2:
                return False
            # 如果是两台大泵，返回True（完全满足约束）
            if len(large_pumps_in_combo) == 2:
                return True
            # 如果是其他组合，返回False（不完全满足约束，但考虑效率优先）
            return False
        
        # 大于20000 m³/h：强制两台大泵
        else:  # target_flow >= 20000
            if total_pumps != 2:
                return False
            return len(large_pumps_in_combo) == 2
        
        return False

    def get_recommended_pump_count_and_type(self, target_flow: float) -> Dict:
        """根据目标流量获取推荐的泵数和类型"""
        if target_flow < 12500:
            return {'count': 1, 'type': 'large', 'description': '一台大泵'}
        elif 12500 <= target_flow < 17500:
            return {'count': 2, 'types': ['large', 'small'], 'description': '一大一小两台泵'}
        elif 17500 <= target_flow < 20000:
            return {'count': 2, 'preferred_type': 'large', 'description': '推荐两台大泵'}
        else:  # >= 20000
            return {'count': 2, 'required_type': 'large', 'description': '强制两台大泵'}

    def genetic_algorithm_optimization(self, target_flow: float, target_pressure: float,
                                       population_size: int = 30, generations: int = 50,
                                       efficiency_threshold: float = 80.0) -> List[Dict]:
        """遗传算法优化主函数"""
        print(f"目标流量: {target_flow} m³/h")
        print(f"目标压力: {target_pressure} kPa")
        print(f"对应扬程: {self.pressure_to_head(target_pressure):.2f} m")
        print(f"效率阈值: {efficiency_threshold}%")
        print("流量-泵组约束:", self.get_recommended_pump_count_and_type(target_flow)['description'])
        print("-" * 60)

        # 初始化种群，但要排除不合理的单泵组合
        population = []
        max_single_pump_flow = 12000  # 大泵最大流量12000m³/h
        
        # 智能生成初始种群：基于流量约束和泵容量约束
        constraint_info = self.get_recommended_pump_count_and_type(target_flow)
        
        for _ in range(population_size):
            # 以80%概率生成符合约束的组合，20%概率生成随机组合（保持多样性）
            if random.random() < 0.8:
                # 尝试生成符合约束的组合
                combination = self.generate_compliant_combination(target_flow, constraint_info)
                if combination:
                    population.append(combination)
                    continue
            
            # 后备方案：生成随机组合，但要确保合理性
            # 检查是否需要多泵
            require_multi_pump = False
            max_possible_single_pump_flow = 0
            
            for pump_id in self.available_pumps:
                pump_max_flow = self.normal_flow_ranges[pump_id][1]
                max_possible_single_pump_flow = max(max_possible_single_pump_flow, pump_max_flow)
            
            if target_flow > max_possible_single_pump_flow:
                require_multi_pump = True
            
            # 决定泵数
            if require_multi_pump:
                # 必须用多泵
                if target_flow <= max_possible_single_pump_flow * 2:
                    num_pumps = 2
                elif target_flow <= max_possible_single_pump_flow * 3:
                    num_pumps = random.choices([2, 3], weights=[0.3, 0.7])[0]
                else:
                    num_pumps = random.choices([3, 4], weights=[0.6, 0.4])[0]
            else:
                # 可以选择单泵或多泵
                if target_flow <= 6000:
                    num_pumps = random.choices([1, 2], weights=[0.7, 0.3])[0]
                elif target_flow <= 9000:
                    num_pumps = random.choices([1, 2], weights=[0.5, 0.5])[0]
                else:
                    num_pumps = random.choices([1, 2, 3], weights=[0.4, 0.5, 0.1])[0]
            
            combination = self.generate_random_combination(num_pumps, num_pumps)
            
            # 检查单泵组合的合理性
            if len(combination) == 1:
                pump_id = combination[0]
                pump_max_capacity = self.normal_flow_ranges[pump_id][1]
                if target_flow > pump_max_capacity:
                    # 改用多泵
                    num_pumps = 2
                    combination = self.generate_random_combination(num_pumps, num_pumps)
            
            population.append(combination)
        
        best_solutions = []

        for generation in range(generations):
            # 评估种群，但要过滤掉明显不合理的组合
            evaluated = []
            for combination in population:
                # 前置检查：单泵组合必须满足流量限制
                if len(combination) == 1:
                    pump_id = combination[0]
                    max_capacity = self.normal_flow_ranges[pump_id][1]
                    if target_flow > max_capacity:
                        continue  # 跳过这个不合理的单泵组合
                
                try:
                    result = self.evaluate_pump_group_configuration(
                        combination, target_flow, target_pressure)
                    evaluated.append(result)
                except Exception as e:
                    if self.verbose:
                        print(f"评估组合{combination}时出错: {e}")
                    continue

            # 优先选择完全满足流量范围约束的解
            in_range_solutions = [
                sol for sol in evaluated if sol['all_in_normal_range']]
            out_of_range_solutions = [
                sol for sol in evaluated if not sol['all_in_normal_range']]

            # 排序：首先按是否满足范围约束，然后按效率
            valid_solutions = []
            if in_range_solutions:
                in_range_solutions.sort(
                    key=lambda x: x['group_efficiency'], reverse=True)
                valid_solutions.extend(in_range_solutions)
            if out_of_range_solutions:
                out_of_range_solutions.sort(
                    key=lambda x: x['group_efficiency'], reverse=True)
                valid_solutions.extend(out_of_range_solutions)

            # 保存最优解（优先保存满足范围约束的解）
            best_solutions.extend(valid_solutions[:5])

            # 去重
            unique_solutions = {}
            for sol in best_solutions:
                key = '+'.join(sorted(sol['pump_group']))
                if key not in unique_solutions:
                    unique_solutions[key] = sol
                else:
                    # 优先选择满足范围约束的解
                    if sol['all_in_normal_range'] and not unique_solutions[key]['all_in_normal_range']:
                        unique_solutions[key] = sol
                    elif sol['all_in_normal_range'] == unique_solutions[key]['all_in_normal_range']:
                        # 如果范围约束相同，选择效率更高的
                        if sol['group_efficiency'] > unique_solutions[key]['group_efficiency']:
                            unique_solutions[key] = sol

            best_solutions = sorted(unique_solutions.values(),
                                    key=lambda x: (-x['all_in_normal_range'], -x['group_efficiency']))[:10]

            if generation % 20 == 0 and best_solutions:
                best_sol = best_solutions[0]
                status = "✅ 满足流量范围" if best_sol['all_in_normal_range'] else "⚠️ 超出流量范围"
                # print(f"Generation {generation}: {status}, Best efficiency = {best_sol['group_efficiency']:.2f}%")

            # 选择、交叉、变异
            if len(evaluated) >= 2:
                # 适应度选择：优先选择满足范围约束和解流量约束的解
                fitness_scores = []
                for sol in evaluated:
                    base_fitness = sol['group_efficiency']
                    
                    # 满足流量范围约束的个体有更高的适应度
                    if sol['all_in_normal_range']:
                        base_fitness *= 1.5  # 增加50%的适应度奖励
                    
                    # 检查是否满足流量-泵组约束
                    constraint_satisfied = self.apply_flow_constraints(sol['pump_group'], target_flow)
                    if constraint_satisfied:
                        if target_flow >= 20000:  # 强制约束，给予最高奖励
                            base_fitness *= 2.0  # 强制约束增加100%奖励
                        elif target_flow >= 17500:  # 推荐约束
                            base_fitness *= 1.8  # 推荐约束增加80%奖励
                        else:  # 其他约束
                            base_fitness *= 1.3  # 其他约束增加30%奖励
                    
                    fitness_scores.append(max(0.1, base_fitness))

                total_fitness = sum(fitness_scores)

                if total_fitness > 0:
                    probabilities = [
                        score / total_fitness for score in fitness_scores]
                    selected_indices = self.weighted_random_choice(range(len(evaluated)),
                                                                   probabilities, population_size)

                    new_population = []
                    for idx in selected_indices:
                        if idx < len(population):
                            parent = population[idx]

                            # 交叉
                            if random.random() < 0.7:
                                other_idx = random.randint(
                                    0, len(evaluated) - 1)
                                if other_idx < len(population):
                                    child = self.crossover_combinations(
                                        parent, population[other_idx])
                                else:
                                    child = parent.copy()
                            else:
                                child = parent.copy()

                            # 变异
                            if random.random() < 0.3:
                                child = self.mutate_combination(child)

                            new_population.append(child)
                        else:
                            # 如果索引超出范围，添加新的随机组合
                            new_population.append(
                                self.generate_random_combination())

                    population = new_population

        # 最终结果：优先选择满足约束条件的解
        # 首先选择满足所有约束（流量约束+范围约束）的方案
        fully_constrained_solutions = [sol for sol in best_solutions 
                                     if sol['constraint_satisfied'] and sol['all_in_normal_range']
                                     and sol['group_efficiency'] >= efficiency_threshold]
        
        # 然后选择满足流量约束但不满足范围约束的方案
        constraint_only_solutions = [sol for sol in best_solutions 
                                   if sol['constraint_satisfied'] and not sol['all_in_normal_range']
                                   and sol['group_efficiency'] >= efficiency_threshold]
        
        # 最后选择不满足约束但效率高的方案
        unconstrained_solutions = [sol for sol in best_solutions 
                                 if not sol['constraint_satisfied'] and sol['group_efficiency'] >= efficiency_threshold]

        # 合并结果，优先显示满足约束的方案
        final_solutions = (fully_constrained_solutions + 
                          constraint_only_solutions + 
                          unconstrained_solutions)
        final_solutions = final_solutions[:5]  # 返回最优的5个方案

        return final_solutions

    def weighted_random_choice(self, options: List, probabilities: List[float], num_choices: int) -> List[int]:
        """加权随机选择（替代numpy.random.choice）"""
        if len(options) != len(probabilities):
            raise ValueError("选项和概率列表长度必须相同")

        # 验证概率和为1（允许微小误差）
        prob_sum = sum(probabilities)
        if abs(prob_sum - 1.0) > 1e-10:
            probabilities = [p / prob_sum for p in probabilities]

        # 累积概率
        cumulative_probs = []
        total = 0.0
        for p in probabilities:
            total += p
            cumulative_probs.append(total)

        # 进行随机选择
        selected_indices = []
        for _ in range(num_choices):
            rand_val = random.random()
            for i, cum_prob in enumerate(cumulative_probs):
                if rand_val <= cum_prob:
                    selected_indices.append(options[i])
                    break

        return selected_indices

    def find_optimal_pump_groups(self, target_flow: float, target_pressure: float) -> List[Dict]:
        """公开接口：寻找最优泵组组合"""
        return self.genetic_algorithm_optimization(target_flow, target_pressure)


def main():
    """主函数示例"""
    optimizer = PumpGroupOptimizer(verbose=True)

    # 示例参数
    target_flow = 15000  # m³/h
    target_pressure = 500  # kPa

    print("开始泵组优化搜索...")
    print("=" * 60)

    results = optimizer.find_optimal_pump_groups(target_flow, target_pressure)

    print("\n优化结果:")
    print("=" * 60)

    if not results:
        print("未找到满足效率要求的泵组组合")
        return

    for i, result in enumerate(results, 1):
        constraint_status = "✅ 满足约束" if result['constraint_satisfied'] else "⚠️ 不符合约束"
        range_status = "✅ 正常范围" if result['all_in_normal_range'] else "⚠️ 超出范围"
        
        print(f"\n 最优方案 {i}:")
        print(f"  泵组组合: {result['pump_group']}")
        print(f"  总流量: {result['total_flow']:.0f} m³/h")
        print(f"  目标压力: {result['target_pressure']} kPa")
        print(f"  对应扬程: {result['target_head']:.2f} m")
        print(f"  总功耗: {result['total_power']:.1f} kW")
        print(f"  泵组效率: {result['group_efficiency']:.2f}%")
        print(f"  电单耗: {result['specific_power_consumption']:.4f} kW·h/m³")
        print(f"  约束状态: {result['constraint_description']} - {constraint_status}")
        print(f"  流量范围: {range_status}")

        print(f"\n  各泵运行参数:")
        for pump_data in result['individual_pumps']:
            pump_range_status = "✅" if pump_data['in_normal_range'] else "⚠️"
            print(f"    {pump_data['pump_id']}: "
                  f"流量={pump_data['flow']:.1f}m³/h {pump_range_status}, "
                  f"功耗={pump_data['power']:.1f}kW, "
                  f"效率={pump_data['efficiency']:.1f}%")


if __name__ == "__main__":
    main()

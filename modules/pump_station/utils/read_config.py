#!/usr/bin/env python3
"""
泵站配置文件读取脚本
用于读取和解析 conf/pump_station.yaml 配置文件
"""

import yaml
import os
from typing import Dict, Any, Optional, List, Union
from pathlib import Path

class ConfigReader:
    """泵站配置读取器"""
    
    def __init__(self, config_file: str = "conf/pump_station.yaml"):
        """
        初始化配置读取器
        
        Args:
            config_file: YAML配置文件路径
        """
        self.config_file = config_file
        self.config_data = None
    
    def load_config(self) -> Dict[str, Any]:
        """
        加载YAML配置文件
        
        Returns:
            Dict[str, Any]: 配置数据字典
            
        Raises:
            FileNotFoundError: 配置文件不存在
            yaml.YAMLError: YAML格式错误
        """
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(f"配置文件不存在: {self.config_file}")
        
        with open(self.config_file, 'r', encoding='utf-8') as file:
            self.config_data = yaml.safe_load(file)
        return self.config_data
    
    def get_all_config(self) -> Dict[str, Any]:
        """获取所有配置"""
        if self.config_data is None:
            self.load_config()
        return self.config_data
    
    def get_config(self, config_type: str = 'local', file_path: str = None, 
                  model_name: str = None, station_key: str = None) -> Union[List[str], Dict[str, Any]]:
        """
        获取配置数据的标准化接口
        
        Args:
            config_type: 配置类型 ('local'/'history' 或 'real'/'platform')
            file_path: 配置文件路径（可选，默认使用初始化路径）
            model_name: 模型名称（如 'water_flow_predict', 'pressure_predict' 等）
            station_key: 泵站键名（可选，仅real模式需要）
            
        Returns:
            Union[List[str], Dict[str, Any]]: 
                - local模式: 返回所有值的列表
                - real模式: 返回字典结构
            
        Raises:
            ValueError: 参数错误或不支持的配置类型
            KeyError: 指定的模型或泵站不存在
        """
        # 参数验证
        if file_path:
            self.config_file = file_path
        
        if self.config_data is None:
            self.load_config()
        
        # 确定配置类型
        if config_type in ['local', 'history']:
            return self._get_local_config(model_name)
        elif config_type in ['real', 'platform']:
            return self._get_real_config(model_name, station_key)
        else:
            raise ValueError(f"不支持的配置类型: {config_type}。支持的类型: 'local'/'history', 'real'/'platform'")
    
    def _get_local_config(self, model_name: str) -> List[str]:
        """
        获取local/history模式的配置（返回所有值的列表）
        
        Args:
            model_name: 模型名称
            
        Returns:
            List[str]: 所有配置值的列表
        """
        if not model_name:
            raise ValueError("local模式必须指定model_name")
        
        # 获取指定模型的配置
        model_config = self._get_model_config(model_name)
        
        # 递归收集所有值
        values = self._collect_all_values(model_config)
        
        # 去重并过滤None值
        unique_values = list(set(filter(None, values)))
        
        return sorted(unique_values)
    
    def _get_real_config(self, model_name: str, station_key: str = None) -> Dict[str, Any]:
        """
        获取real/platform模式的配置（返回字典结构）
        
        Args:
            model_name: 模型名称
            station_key: 泵站键名
            
        Returns:
            Dict[str, Any]: 配置字典结构
        """
        if not model_name:
            raise ValueError("real模式必须指定model_name")
        
        model_config = self._get_model_config(model_name)
        
        if station_key:
            # 返回指定泵站的配置
            if station_key not in model_config:
                available_stations = list(model_config.keys())
                raise KeyError(f"泵站 '{station_key}' 不存在。可用泵站: {available_stations}")
            return model_config[station_key]
        else:
            # 返回整个模型的配置：泵站名 -> 该泵站的所有点位键列表
            result = {}
            for station_name, station_config in model_config.items():
                result[station_name] = list(station_config.keys())
            return result
    
    def _get_model_config(self, model_name: str) -> Dict[str, Any]:
        """获取指定模型的配置"""
        if 'input_point' not in self.config_data:
            raise KeyError("配置文件中缺少 'input_point' 部分")
        
        if model_name not in self.config_data['input_point']:
            available_models = list(self.config_data['input_point'].keys())
            raise KeyError(f"模型 '{model_name}' 不存在。可用模型: {available_models}")
        
        return self.config_data['input_point'][model_name]
    
    def _collect_all_values(self, data: Any) -> List[str]:
        """递归收集字典中的所有值"""
        values = []
        
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str):
                    # 提取值（去除注释）
                    clean_value = value.split('#')[0].strip()
                    if clean_value:
                        values.append(clean_value)
                elif isinstance(value, dict):
                    values.extend(self._collect_all_values(value))
        elif isinstance(data, list):
            for item in data:
                values.extend(self._collect_all_values(item))
        elif isinstance(data, str):
            clean_value = data.split('#')[0].strip()
            if clean_value:
                values.append(clean_value)
        
        return values
    
    def get_available_models(self) -> List[str]:
        """获取所有可用的模型名称"""
        if self.config_data is None:
            self.load_config()
        
        if 'input_point' not in self.config_data:
            return []
        
        return list(self.config_data['input_point'].keys())
    
    def get_model_stations(self, model_name: str) -> List[str]:
        """获取指定模型下的所有泵站"""
        model_config = self._get_model_config(model_name)
        return list(model_config.keys())
    
    def get_rename_dict(self, model_name: str, station_key: str = None) -> Dict[str, str]:
        """
        获取重命名字典（station_key_point_key -> local_value）
        
        Args:
            model_name: 模型名称
            station_key: 泵站键名（可选，不指定则返回所有泵站的映射）
            
        Returns:
            Dict[str, str]: key格式为"{station_key}_{point_key}"，value为对应的点位值
            
        Raises:
            ValueError: 参数错误
            KeyError: 指定的模型或泵站不存在
        """
        if not model_name:
            raise ValueError("必须指定model_name")
        
        # 获取模型配置
        model_config = self._get_model_config(model_name)
        
        # 创建重命名字典
        rename_dict = {}
        
        if station_key:
            # 单泵站模式 - 直接创建station_key_point_key -> value的映射
            if station_key not in model_config:
                available_stations = list(model_config.keys())
                raise KeyError(f"泵站 '{station_key}' 不存在。可用泵站: {available_stations}")
            
            station_config = model_config[station_key]
            for point_key, value in station_config.items():
                # 生成新的key：station_key_point_key
                new_key = f"{station_key}_{point_key}"
                # 清理值（去除注释）
                clean_value = str(value).split('#')[0].strip()
                rename_dict[new_key] = clean_value
        else:
            # 多泵站模式 - 遍历所有泵站
            for station_name, station_config in model_config.items():
                for point_key, value in station_config.items():
                    # 生成新的key：station_key_point_key
                    new_key = f"{station_name}_{point_key}"
                    # 清理值（去除注释）
                    clean_value = str(value).split('#')[0].strip()
                    rename_dict[new_key] = clean_value
        
        return rename_dict

    def print_config_summary(self):
        """打印配置摘要"""
        config = self.get_all_config()
        
        print("=== 泵站配置摘要 ===")
        print(f"配置文件: {self.config_file}")
        print()


def get_config(type: str = 'local', file_path: str = 'conf/pump_station.yaml', 
               model_name: str = None, station_key: str = None) -> Union[List[str], Dict[str, Any]]:
    """
    便捷函数：获取配置数据的标准化接口
    
    示例用法：
    1. local模式获取所有点位值：
       get_config('local', 'conf/pump_station.yaml', 'water_flow_predict')
    
    2. real模式获取指定泵站配置：
       get_config('real', 'conf/pump_station.yaml', 'water_flow_predict', 'SSBF_ZZ')
    
    Args:
        config_type: 配置类型 ('local'/'history' 或 'real'/'platform')
        file_path: 配置文件路径
        model_name: 模型名称
        station_key: 泵站键名（可选，仅real模式需要）
        
    Returns:
        Union[List[str], Dict[str, Any]]: 配置数据
    """
    path = Path(__file__)
    file_path = path.parent.parent.parent.parent / file_path
    reader = ConfigReader(file_path)
    return reader.get_config(type, file_path, model_name, station_key),reader.get_rename_dict(model_name)


def main():
    """主函数"""
    try:
        reader = ConfigReader()
        
        # 测试新功能
        print("=== 新功能测试 ===")
        
        # 测试local模式（返回列表）
        print("1. local模式测试:")
        local_config = get_config('local', 'conf/pump_station.yaml', 'water_flow_predict')
        print(f"water_flow_predict 所有点位值 (共 {len(local_config)} 个):")
        for i, value in enumerate(local_config[:5], 1):
            print(f"    {i}. {value}")
        if len(local_config) > 5:
            print(f"    ... (总共 {len(local_config)} 个)")
        print()
        
        # 测试real模式（返回字典）
        print("2. real模式测试:")
        real_config = get_config('real', 'conf/pump_station.yaml', 'pump_flow_energy')
        print(f"water_flow_predict - SSBF_ZZ 配置 (共 {len(real_config)} 个点位):")
        for key, value in list(real_config.items())[:3]:
            print(f"    {key}: {value}")
        if len(real_config) > 3:
            print(f"    ... (总共 {len(real_config)} 个)")
        print()
        
        # 查看可用模型
        print("3. 可用模型:")
        models = reader.get_available_models()
        for model in models:
            stations = reader.get_model_stations(model)
            print(f"   {model}: {len(stations)} 个表格")
        print()
        
        # 原有的配置摘要
        print("=== 原有功能测试 ===")
        reader.print_config_summary()
        
    except Exception as e:
        print(f"错误: {e}")


if __name__ == "__main__":
    main()
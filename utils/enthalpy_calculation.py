#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@File    :   enthalpy_calculation.py
@License :   (C)Copyright Baidu2022, bce-iot

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2025/09/03        nanyuze      1.0       介质焓值计算
"""
import CoolProp.CoolProp as CP
from iapws import IAPWS97


def calculate_enthalpy(temperature, pressure, fluid='Water'):
    """
    根据温度和压力计算工质的比焓值
    Parameters:
        temperature (float): 温度 (K 或 °C)
        pressure (float): 压力 (Pa)
        fluid (str): 工质名称，默认为 'Water'
    Returns:
        float: 比焓值 (kJ/kg)
    """
    # 注意：CoolProp 默认使用开尔文温度(K)和帕斯卡压力(Pa)
    # 如果输入是摄氏度，需要转换为开尔文
    if temperature < 100:  # 简单判断，假设小于100的是摄氏度
        temperature_k = temperature + 273.15
    else:
        temperature_k = temperature

    try:
        # 计算比焓值 (J/kg)
        enthalpy_j_per_kg = CP.PropsSI('H', 'T', temperature_k, 'P', pressure, fluid)
        # 转换为 kJ/kg
        enthalpy_kj_per_kg = enthalpy_j_per_kg / 1000
        return enthalpy_kj_per_kg
    except Exception as e:
        print(f"计算焓值时出错: {e}")
        return None


def calculate_enthalpy_iapws(temperature, pressure, fluid='Water'):
    """
    使用IAPWS97根据温度和压力计算工质的比焓值
    Parameters:
        temperature (float): 温度 (°C)
        pressure (float): 压力 (MPa)
    Returns:
        float: 比焓值 (kJ/kg)
    """
    try:
        # IAPWS97 使用 MPa 和 K
        state = IAPWS97(P=pressure, T=temperature + 273.15)
        return state.h  # 直接返回 kJ/kg
    except Exception as e:
        print(f"计算焓值时出错: {e}")
        return None


if __name__ == '__main__':
    print("工质比焓计算测试")
    # 标准大气压下的水 (100°C, 101325 Pa)
    t1 = 60  # °C
    p1 = 101325  # Pa
    p1_mpa = p1 / 1e6  # 转换为MPa

    h1_cp = calculate_enthalpy(t1, p1, 'Water')
    h1_iapws = calculate_enthalpy_iapws(t1, p1_mpa, 'Water')
    print(f"CoolProp: {h1_cp:.2f} kJ/kg")
    print(f"IAPWS97: {h1_iapws:.2f} kJ/kg")

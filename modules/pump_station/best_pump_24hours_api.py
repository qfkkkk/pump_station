"""
压力预测 api服务
"""
import os
import joblib
from calendar import c
import numpy as np
import pandas as pd
from torch.optim import optimizer
from utils.logger import Logger

import torch
from typing import Dict, List, Union, Optional
from pathlib import Path
from flask import Flask, jsonify, request

from datetime import datetime
from data.data_factory import load_agg_data
import requests
import warnings
from pump_group_optimizer_final import PumpGroupOptimizer
from pump_schedule_optimizer import PumpGroupScheduler
from water_flow_prediction import WaterPredictor
from water_pressure_prediction import PressPredictor

import traceback
from utils.read_config import get_config

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
warnings.filterwarnings("ignore")
time_format = '%Y-%m-%d %H:%M:%S'
logger = Logger()
app = Flask(__name__)


def data_read(model_name='pressure_predict'):
    """数据读取"""
    try:
        # 使用真实的模型名称 'water_flow_predict'
        config = get_config(type='real', model_name=model_name)

        # 自动生成 attributes 列表
        attributes = []
        for station_name, point_names in config.items():
            for point_name in point_names:
                attributes.append({
                    "AssetCode": station_name,
                    "AttributeCode": point_name
                })

        data1 = load_agg_data(attributes, minutes=60 * 24 * 30, interval="1H")

        # 动态生成列名：datetime + 所有点位对应的真实值
        column_names = ['datetime']
        for attribute in attributes:
            # 这里需要根据配置文件中点位名到真实值的映射来设置列名
            # 暂时使用点位名作为列名，实际使用时可能需要更复杂的映射
            station_name = attribute['AssetCode']
            point_name = attribute['AttributeCode']
            column_names.append(f"{station_name}_{point_name}")

        # 确保列名数量与数据列数匹配
        if len(data1.columns) != len(column_names):
            # 如果列数不匹配，使用默认列名
            print(f"警告：数据列数({len(data1.columns)})与属性数({len(column_names)})不匹配")
            # 保持原列名或进行其他处理
        else:
            data1.columns = column_names

        return data1
    except Exception:
        error_msg = traceback.format_exc()
        print(f"数据读取异常：\n{error_msg}")
        return {'error': str(error_msg)}


def run_flask_app():
    """运行Flask API服务"""
    try:
        logger.info("\n\n\n启动24小时最优泵组API服务\n\n\n")
        app.run(host='0.0.0.0', port=5001, debug=False, use_reloader=False)
    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"Flask服务运行异常：\n{error_msg}")


@app.route('/pump_station/next_day_pump', methods=['POST'])
def next_day_pump_api():
    """
    压力预测API,三种模式
    onlone: 在线模型，输入变量为'mode', 'pump_list', 'init_pump', 'scheduling_pressure'(调度压力) 流量、压力数据来源为实时点位
    mulitsim: 在线模型，输入变量为'mode', 'pump_list', 'init_pump', 'scheduling_pressure'(调度压力) 流量压力数据来源于仿真点位
    agent: 离线模型，输入变量为'mode', 'pump_list', 'init_pump', 'flow', 'pressure' 流量、压力来源于输入
    """
    try:
        request_data = request.get_json()
        # 2. 验证参数是否存在`
        if not request_data:
            return {'error': '请求数据不能为空'}

        required_fields = ['mode', 'pump_list', 'init_pump']
        missing_fields = [
            field for field in required_fields if field not in request_data]
        if missing_fields:
            return {'error': f'缺少必要参数: {", ".join(missing_fields)}'}, 400

        # 3. 提取参数
        mode = request_data['mode']
        pump_list = request_data['pump_list']
        init_pump = request_data['init_pump']

        # 4. 类型检查
        if not isinstance(mode, str) or (mode not in ['onlone', 'mulitsim', 'agent']):
            return {'error': 'mode 必须是字符串,且必须是"onlone","mulitsim","agent"中的一个'}, 400
        if not isinstance(pump_list, list) or len(pump_list) < 1:
            return {'error': 'pump_list 必须是列表,且泵组个数要大于等于1'}, 400
        if not isinstance(init_pump, list) or len(init_pump) < 1:
            return {'error': 'init_pump 必须是列表,且泵组个数要大于等于1'}, 400

        if mode in ['onlone', 'mulitsim']:
            scheduling_pressure = request_data['scheduling_pressure']
            if not isinstance(scheduling_pressure, list):
                return {'error': 'Scheduling pressure 必须是列表'}, 400
            print(
                f"API请求数据:  mode: {mode}, pump_list: {pump_list}, \
                    init_pump: {init_pump}, scheduling_pressure: {scheduling_pressure}")

        if mode == 'agent':
            data = request_data['data']
            if not isinstance(data, list):
                return {'error': 'data 必须是list'}, 400
            print(
                f"API请求数据:  mode: {mode}, pump_list: {pump_list}, init_pump: {init_pump}, data: {data}")

        # 类型转换
        if mode in ['onlone', 'mulitsim']:
            scheduling_pressure = [
                [float(y) for y in x] if isinstance(x, list) else float(x)
                for x in scheduling_pressure
            ]
        if mode == 'agent':
            data = [
                [float(y) for y in x] if isinstance(x, list) else float(x)
                for x in data
            ]

        hourly_demands = []

        if mode == 'online':
            data_pressure = data_read('pressure_predict')
            data_flow = data_read('water_flow_predict')

            # 流量预测
            path = Path(__file__)
            flow_model_path = path.parent / 'model_save' / 'pytorch_flowout_model.pth'
            flow_model_info_path = path.parent / \
                'model_save' / 'pytorch_flowout_model_info.pth'
            # 示例1: 使用自定义模型路径
            flow_predictor = WaterPredictor(
                model_path=flow_model_path,
                info_path=flow_model_info_path
            )
            flow_predictions = flow_predictor.predict(data=data_flow)

            # 压力预测
            pressure_model_path = path.parent / 'model_save' / 'pytorch_pressure_model.pth'
            pressure_model_info_path = path.parent / \
                'model_save' / 'pytorch_pressure_model_info.pth'
            # 示例1: 使用自定义模型路径
            pressure_predictor = PressPredictor(
                model_path=pressure_model_path,
                info_path=pressure_model_info_path
            )
            pressure_predictions = pressure_predictor.predict(
                data=data_pressure)

            for flow, pressure, pressure_sch in zip(flow_predictions, pressure_predictions, scheduling_pressure):
                hourly_demands.append({
                    'flow': flow,
                    'pressure': max(pressure, pressure_sch)
                })
        else:
            for flow, pressure in zip(data[0], data[1]):
                hourly_demands.append({
                    'flow': flow,
                    'pressure': pressure
                })

        scheduler = PumpGroupScheduler(verbose=True)
        scheduler.set_current_pumps(pump_list)

        result = scheduler.optimize_24h_schedule(hourly_demands)

        print(result)

        return jsonify({
            'status': 'success',
            'results': result
        })

    except Exception:
        error_msg = traceback.format_exc()
        print(f"API请求异常：\n{error_msg}")
        return {'error': str(error_msg)}


if __name__ == "__main__":
    run_flask_app()

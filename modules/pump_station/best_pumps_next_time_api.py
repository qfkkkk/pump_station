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

import traceback
from utils.read_config import get_config

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
warnings.filterwarnings("ignore")
time_format = '%Y-%m-%d %H:%M:%S'
logger = Logger()
app = Flask(__name__)


def run_flask_app():
    """运行Flask API服务"""
    try:
        logger.info("\n\n\n启动单次泵组最优API服务\n\n\n")
        app.run(host='0.0.0.0', port=5001, debug=False, use_reloader=False)
    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"Flask服务运行异常：\n{error_msg}")


@app.route('/pump_station/next_pump', methods=['POST'])
def next_hour_api():
    """单次最优泵组API"""
    try:
        request_data = request.get_json()
        # 2. 验证参数是否存在`
        if not request_data:
            return {'error': '请求数据不能为空'}

        required_fields = ['flow', 'pressure', 'pump_list']
        missing_fields = [
            field for field in required_fields if field not in request_data]
        if missing_fields:
            return {'error': f'缺少必要参数: {", ".join(missing_fields)}'}, 400
        # 3. 提取参数
        flow = request_data['flow']
        pressure = request_data['pressure']
        pump_list = request_data['pump_list']
        print(
            f"API请求数据: flow: {flow}, pressure: {pressure}, pump_list:{pump_list}")
        # 4. 类型检查
        if not isinstance(flow, float):
            return {'error': 'flow 必须是浮点数'}, 400
        if not isinstance(pressure, float):
            return {'error': 'pressure 必须是浮点数'}, 400
        if not isinstance(pump_list, list):
            return {'error': 'pump_list 必须是列表'}, 400

        target_flow = flow
        target_pressure = pressure
        optimizer = PumpGroupOptimizer(verbose=True, pump_list=pump_list)

        results = optimizer.find_optimal_pump_groups(flow, pressure)

        print(results)

        return jsonify({
            'status': 'success',
            'results': results
        })

    except Exception:
        error_msg = traceback.format_exc()
        print(f"API请求异常：\n{error_msg}")
        return {'error': str(error_msg)}


if __name__ == "__main__":
    run_flask_app()

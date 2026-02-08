"""
压力预测 api服务
"""
import os
import joblib
from calendar import c
import numpy as np
import pandas as pd
from utils.logger import Logger

import torch
from typing import Dict, List, Union, Optional
from pathlib import Path
from flask import Flask, jsonify, request

from datetime import datetime
from data.data_factory import load_agg_data
import requests
import warnings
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


def run_flask_app():
    """运行Flask API服务"""
    try:
        logger.info("\n\n\n启动压力预测API服务\n\n\n")
        app.run(host='0.0.0.0', port=5001, debug=False, use_reloader=False)
    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"Flask服务运行异常：\n{error_msg}")

def data_read():
    """数据读取"""
    try:
        # 使用真实的模型名称 'water_flow_predict'
        config, rename_dict = get_config(type='real', model_name='pressure_predict')
        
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
        data1.rename(columns = rename_dict,inplace=True)

        return data1
        
    except Exception:
        error_msg = traceback.format_exc()
        print(f"数据读取异常：\n{error_msg}")
        return {'error': str(error_msg)}


@app.route('/pump_station/pressure_prediction', methods=['POST'])
def pressure_prediction_api():
    """压力预测API"""
    try:
        request_data = request.get_json()
        # 2. 验证参数是否存在`
        if not request_data:
            return {'error': '请求数据不能为空'}

        required_fields = ['mode', 'data']
        missing_fields = [field for field in required_fields if field not in request_data]
        if missing_fields:
            return {'error': f'缺少必要参数: {", ".join(missing_fields)}'}
        # 3. 提取参数
        mode = request_data['mode']

        if mode == 'mulitsim':
            data = request_data['data']
            print(f"API请求数据:  mode: {mode}, data: {data}")

        if mode == 'agent':
            data = request_data['data']
            print(f"API请求数据:  mode: {mode}, data: {data}")

        if mode == 'online':
            print(f"API请求数据:  mode: {mode}")
            data = data_read()

        path = Path(__file__)
        model_path = path.parent / 'model_save' / 'pytorch_pressure_model.pth'
        model_info_path = path.parent / 'model_save' / 'pytorch_pressure_model_info.pth'
        # 示例1: 使用自定义模型路径
        custom_predictor = PressPredictor(
            model_path=model_path,
            info_path=model_info_path
        )

        data['datetime'] = pd.to_datetime(data['datetime'])
        data.set_index('datetime',inplace=True)
        cols = ['SSBF_ZO_Press_P_102A_Press', 'SSBF_ZO_Press_P_102B_Press', 'SSBF_ZO_Press_P_102C_Press']
        data['pressure'] = data[cols].replace(0, np.nan).mean(axis=1)
        data['pressure'] = data['pressure'].fillna(0)

        custom_predictions = custom_predictor.predict(data=data)
        print(custom_predictions)
        custom_predictions.to_json()
        return jsonify({
            'status': 'success',
            'mode': mode,
            'data': custom_predictions.to_json(orient="records", force_ascii=False)
        })
    
    except Exception:
        error_msg = traceback.format_exc()
        print(f"API请求异常：\n{error_msg}")
        return {'error': str(error_msg)}
    
if __name__ == "__main__":
    run_flask_app()
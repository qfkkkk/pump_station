#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@File    :   data_api.py
@License :   (C)Copyright Baidu2022, bce-iot

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2025/12/11        loushunjie      1.0      web api
"""
import os
from readline import get_history_item

from flask import Flask, jsonify, request
from datetime import datetime
from data.data_factory import load_agg_data, upload_recommend_message
import pandas as pd
import requests
import warnings
import traceback
import time
warnings.filterwarnings("ignore")
time_format = '%Y-%m-%d %H:%M:%S'
app = Flask(__name__)


def run_flask_app():
    """运行Flask API服务"""
    try:
        print("\n\n\n数据读取测试API服务\n\n\n")
        app.run(host='0.0.0.0', port=5001, debug=True, use_reloader=False)
    except Exception:
        error_msg = traceback.format_exc()
        print(f"Flask服务运行异常：\n{error_msg}")


@app.route('/dataread', methods=['POST'])
def data_read_api():
    try:
        # 1. 获取请求数据
        request_data = request.get_json()
        print('request_data', request_data)
        # 2. 验证参数是否存在
        if not request_data:
            return jsonify({'error': '请求数据不能为空'}), 400
        required_fields = ['mode']
        missing_fields = [field for field in required_fields if field not in request_data]
        if missing_fields:
            return jsonify({'error': f'缺少必要参数: {", ".join(missing_fields)}'}), 400
        # 3. 提取参数
        # start = request_data['start']
        # end = request_data['end']
        mode = request_data['mode']
        print(f"API请求数据: mode: {mode}")
        # # 4. 类型检查
        # if not isinstance(start, str) or len(start) != 10:
        #     return jsonify({'error': 'start_date 必须是“%Y-%m-%d”形式的字符串'}), 400
        # if not isinstance(end, str) or len(end) != 10:
        #     return jsonify({'error': 'end_date 必须是“%Y-%m-%d”形式的字符串'}), 400
        # model_data_map = {'WSPS_ALG_OUT': {'Flow_Forecast': "100"}}
        # upload_recommend_message(model_data_map)

        # 5. 调用取历史数据函数
        attributes = [
            # {"AssetCode": "SSBF_ZZ", "AttributeCode": "P_102A"},
            {"AssetCode": "WSPS_ALG_OUT", "AttributeCode": "Flow_Forecast"},
            ]
        print('attributes',attributes)
        data1 = load_agg_data(attributes, minutes=60, interval="1H")
        data1.columns = ['datetime',
                        'Flow_Forecast']
        # print(data1.tail())
        print('done')
        return jsonify({
            'status': 'success',
            'mode': mode,
            'data': data1.to_json(orient="records", force_ascii=False)
        })
    except Exception:
        error_msg = traceback.format_exc()
        print(f"API请求异常：\n{error_msg}")
        return jsonify({'error': str(error_msg)}), 500

if __name__ == "__main__":
    run_flask_app()
    
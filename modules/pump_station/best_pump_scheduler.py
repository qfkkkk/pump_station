"""
最佳水泵24小时调度API服务与定时调度器
同时提供触发式API服务和定时调度功能
"""
import os
import joblib
import numpy as np
import pandas as pd
import torch
import warnings
import traceback
import threading
import time
from typing import Dict, List, Union, Optional
from pathlib import Path
from datetime import datetime
from flask import Flask, jsonify, request
from pump_group_optimizer_final import PumpGroupOptimizer
from pump_schedule_optimizer import PumpGroupScheduler
from water_flow_prediction import WaterPredictor
from water_pressure_prediction import PressPredictor
from data.data_factory import load_agg_data, upload_recommend_message
from utils.logger import Logger
from utils.read_config import get_config
import schedule

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
warnings.filterwarnings("ignore")

# 全局变量
time_format = '%Y-%m-%d %H:%M:%S'
logger = Logger()
app = Flask(__name__)

# 定时任务相关变量
scheduler_running = False
scheduler_thread = None
latest_schedule = None
schedule_lock = threading.Lock()

def run_flask_app():
    """运行Flask API服务"""
    try:
        logger.info("\n\n\n启动最佳水泵24小时调度API服务\n\n\n")
        app.run(host='0.0.0.0', port=5001, debug=False, use_reloader=False)
    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"Flask服务运行异常：\n{error_msg}")

def run_flask_app_non_blocking():
    """在单独的线程中运行Flask API服务（非阻塞模式）"""
    def flask_thread_func():
        try:
            logger.info("启动Flask API服务线程")
            app.run(host='0.0.0.0', port=5001, debug=False, use_reloader=False)
        except Exception as e:
            logger.error(f"Flask服务线程异常：{str(e)}")
    
    flask_thread = threading.Thread(target=flask_thread_func, daemon=True)
    flask_thread.start()
    logger.info("Flask API服务线程已启动")
    return flask_thread

def data_read(model_name='pressure_predict'):
    """数据读取"""
    try:
        config,rename_dict = get_config(type='real', model_name=model_name)
        
        attributes = []
        for station_name, point_names in config.items():
            for point_name in point_names:
                attributes.append({
                    "AssetCode": station_name,
                    "AttributeCode": point_name
                })
        
        data1 = load_agg_data(attributes, minutes=60 * 24 * 30, interval="1H")
        
        column_names = ['datetime']
        for attribute in attributes:
            station_name = attribute['AssetCode']
            point_name = attribute['AttributeCode']
            column_names.append(f"{station_name}_{point_name}")
        
        if len(data1.columns) != len(column_names):
            logger.warning(f"数据列数({len(data1.columns)})与属性数({len(column_names)})不匹配")
        else:
            data1.columns = column_names
        data1.rename(columns = rename_dict, inplace=True)

        return data1
    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"数据读取异常：\n{error_msg}")
        return None

def scheduled_scheduling_job():
    """定时调度任务"""
    global latest_schedule
    
    try:
        logger.info(f"[定时任务] 执行24小时最优泵组调度 - {datetime.now().strftime(time_format)}")
        
        # 读取压力数据
        data_pressure = data_read(model_name='pressure_predict')
        if data_pressure is None or data_pressure.empty:
            logger.error("[定时任务] 压力数据读取失败，跳过本次调度")
            return
        
        # 读取流量数据
        data_flow = data_read(model_name='water_flow_predict') 
        if data_flow is None or data_flow.empty:
            logger.error("[定时任务] 流量数据读取失败，跳过本次调度")
            return
            
        logger.info(f"[定时任务] 成功读取数据，压力数据形状: {data_pressure.shape}, 流量数据形状: {data_flow.shape}")
        
        # 加载预测器
        path = Path(__file__)
        
        # 流量预测
        flow_model_path = path.parent / 'model_save' / 'pytorch_flowout_model.pth'
        flow_model_info_path = path.parent / 'model_save' / 'pytorch_flowout_model_info.pth'
        flow_predictor = WaterPredictor(
            model_path=flow_model_path,
            info_path=flow_model_info_path
        )
        
        # 压力预测
        pressure_model_path = path.parent / 'model_save' / 'pytorch_pressure_model.pth'
        pressure_model_info_path = path.parent / 'model_save' / 'pytorch_pressure_model_info.pth'
        pressure_predictor = PressPredictor(
            model_path=pressure_model_path,
            info_path=pressure_model_info_path
        )
        
        data_flow['datetime'] = pd.to_datetime(data_flow['datetime'])
        data_flow.set_index('datetime',inplace=True)
        data_flow['flowout'] = data_flow['SSBF_ZO_Flow_ChuShui_FT102A_Instant'] + data_flow['SSBF_ZO_Flow_ChuShui_FT102B_Instant'] +data_flow['SSBF_ZO_Flow_ChuShui_FT102C_Instant']

        data_pressure['datetime'] = pd.to_datetime(data_pressure['datetime'])
        data_pressure.set_index('datetime',inplace=True)
        cols = ['SSBF_ZO_Press_P_102A_Press', 'SSBF_ZO_Press_P_102B_Press', 'SSBF_ZO_Press_P_102C_Press']
        data_pressure['pressure'] = data_pressure[cols].replace(0, np.nan).mean(axis=1)
        data_pressure['pressure'] = data_pressure['pressure'].fillna(0)

        # 执行预测
        flow_predictions = flow_predictor.predict(data=data_flow)
        pressure_predictions = pressure_predictor.predict(data=data_pressure)
        
        logger.info(f"[定时任务] 预测完成，流量预测形状: {flow_predictions.shape}, 压力预测形状: {pressure_predictions.shape}")
        
        # 准备调度需求数据
        hourly_demands = []
        for flow, pressure in zip(flow_predictions['Prediction'], pressure_predictions['Prediction']):
            hourly_demands.append({
                'flow': float(flow),
                'pressure': float(pressure)
            })
        
        # 获取默认泵组配置
        pump_config = get_config(type='real', model_name='pump_config')
        pump_data = data_read(model_name='pump_info')

        pump_list = ['1','3','5','7','9','11']
        init_pump = []
        for i in range(1,12,2):
            if pump_data[f'SSBF_ZO_Flow_ChuShuiGuan_{}_Instant'][-1]>100:
                init_pump.append(i)
        
        if not pump_list or not init_pump:
            logger.error("[定时任务] 缺少泵组配置，跳过本次调度")
            return
            
        # 执行调度优化
        scheduler = PumpGroupScheduler(verbose=True)
        scheduler.set_current_pumps(pump_list)
        result = scheduler.optimize_24h_schedule(hourly_demands)
        
        upload_recommend_message(
            {
                "WSPS_ALG_OUT":{
                    "Pump_Group_Plan": '{}'.format(result)
            }
            }
        )

        # 保存最新调度结果
        with schedule_lock:
            latest_schedule = result
        
        # 保存结果到文件
        save_schedule_to_file(result)
        
        logger.info("[定时任务] 24小时泵组调度完成")
        
    except Exception as e:
        error_msg = traceback.format_exc()
        logger.error(f"[定时任务] 执行失败: {str(e)}\n{error_msg}")

def save_schedule_to_file(schedule_result: dict):
    """保存调度结果到文件"""
    try:
        schedule_dir = Path(__file__).parent / 'pump_schedules'
        schedule_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = schedule_dir / f"pump_schedule_{timestamp}.json"
        
        import json
        with open(filename, 'w') as f:
            json.dump(schedule_result, f, indent=2)
            
        logger.info(f"[定时任务] 调度结果已保存到: {filename}")
        
    except Exception as e:
        logger.error(f"[定时任务] 保存调度结果失败: {str(e)}")

def start_scheduler():
    """启动定时调度器"""
    global scheduler_running, scheduler_thread
    
    if scheduler_running:
        logger.warning("[定时调度器] 调度器已在运行中")
        return
    
    try:
        # 配置定时任务
        schedule.every().hour.at(":00").do(scheduled_scheduling_job)  # 每天0点执行
        logger.info("[定时调度器] 配置定时任务：每天0点执行24小时泵组调度")
        
        # 启动调度器线程
        scheduler_running = True
        scheduler_thread = threading.Thread(target=run_scheduler_loop, daemon=True)
        scheduler_thread.start()
        logger.info("[定时调度器] 定时调度器已启动")
        
    except Exception as e:
        logger.error(f"[定时调度器] 启动失败: {str(e)}")

def run_scheduler_loop():
    """调度器主循环"""
    global scheduler_running
    
    logger.info("[定时调度器] 开始调度循环")
    
    while scheduler_running:
        try:
            schedule.run_pending()
            time.sleep(60)  # 每分钟检查一次任务
        except Exception as e:
            logger.error(f"[定时调度器] 调度循环异常: {str(e)}")
            time.sleep(300)  # 异常时等待5分钟

def stop_scheduler():
    """停止定时调度器"""
    global scheduler_running, scheduler_thread
    
    if not scheduler_running:
        logger.warning("[定时调度器] 调度器未在运行")
        return
    
    scheduler_running = False
    if scheduler_thread and scheduler_thread.is_alive():
        scheduler_thread.join(timeout=10)
    
    logger.info("[定时调度器] 定时调度器已停止")

@app.route('/pump_station/next_day_pump', methods=['POST'])
def next_day_pump_api():
    """
    最佳泵组24小时调度API
    模式:
    online: 在线模型，输入变量为'mode', 'pump_list', 'init_pump'
    mulitsim: 仿真模型，输入变量为'mode', 'pump_list', 'init_pump', 'data'
    agent: 离线模型，输入变量为'mode', 'pump_list', 'init_pump', 'data'
    """
    try:
        request_data = request.get_json()
        
        if not request_data:
            return jsonify({'error': '请求数据不能为空'}), 400

        required_fields = ['mode', 'pump_list', 'init_pump']
        missing_fields = [field for field in required_fields if field not in request_data]
        if missing_fields:
            return jsonify({'error': f'缺少必要参数: {", ".join(missing_fields)}'}), 400
        
        mode = request_data['mode']
        pump_list = request_data['pump_list']
        init_pump = request_data['init_pump']
        
        logger.info(f"[API] 收到调度请求，模式: {mode}")

        # 验证参数类型
        if mode not in ['online', 'mulitsim', 'agent']:
            return jsonify({'error': 'mode必须是"online","mulitsim","agent"中的一个'}), 400
        if not isinstance(pump_list, list) or len(pump_list) < 1:
            return jsonify({'error': 'pump_list必须是列表,且泵组个数要大于等于1'}), 400
        if not isinstance(init_pump, list) or len(init_pump) < 1:
            return jsonify({'error': 'init_pump必须是列表,且泵组个数要大于等于1'}), 400

        hourly_demands = []
        
        if mode == 'online':
            # 在线模式 - 从实时数据预测
            data_pressure = data_read('pressure_predict')
            data_flow = data_read('water_flow_predict')
            
            if data_pressure is None or data_flow is None:
                return jsonify({'error': '数据读取失败'}), 500
                
            # 流量预测
            path = Path(__file__)
            flow_model_path = path.parent / 'model_save' / 'pytorch_flowout_model.pth'
            flow_model_info_path = path.parent / 'model_save' / 'pytorch_flowout_model_info.pth'
            flow_predictor = WaterPredictor(
                model_path=flow_model_path,
                info_path=flow_model_info_path
            )
            
            # 压力预测
            pressure_model_path = path.parent / 'model_save' / 'pytorch_pressure_model.pth'
            pressure_model_info_path = path.parent / 'model_save' / 'pytorch_pressure_model_info.pth'
            pressure_predictor = PressPredictor(
                model_path=pressure_model_path,
                info_path=pressure_model_info_path
            )

            data_flow['datetime'] = pd.to_datetime(data_flow['datetime'])
            data_flow.set_index('datetime',inplace=True)
            data_flow['flowout'] = data_flow['SSBF_ZO_Flow_ChuShui_FT102A_Instant'] + data_flow['SSBF_ZO_Flow_ChuShui_FT102B_Instant'] +data_flow['SSBF_ZO_Flow_ChuShui_FT102C_Instant']

            data_pressure['datetime'] = pd.to_datetime(data_pressure['datetime'])
            data_pressure.set_index('datetime',inplace=True)
            cols = ['SSBF_ZO_Press_P_102A_Press', 'SSBF_ZO_Press_P_102B_Press', 'SSBF_ZO_Press_P_102C_Press']
            data_pressure['pressure'] = data_pressure[cols].replace(0, np.nan).mean(axis=1)
            data_pressure['pressure'] = data_pressure['pressure'].fillna(0)

            flow_predictions = flow_predictor.predict(data=data_flow)
            pressure_predictions = pressure_predictor.predict(data=data_pressure)
            
            for flow, pressure in zip(flow_predictions['Prediction'], pressure_predictions['Prediction']):
                hourly_demands.append({
                    'flow': float(flow),
                    'pressure': float(pressure)
                })
                
        else:
            # 仿真/离线模式 - 使用输入数据
            if 'data' not in request_data:
                return jsonify({'error': 'data参数缺失'}), 400
                
            data = request_data['data']
            if not isinstance(data, list) or len(data) != 2:
                return jsonify({'error': 'data必须是包含[flow, pressure]的列表'}), 400
                
            for flow, pressure in zip(data[0], data[1]):
                hourly_demands.append({
                    'flow': float(flow),
                    'pressure': float(pressure)
                })
        
        # 执行调度优化
        scheduler = PumpGroupScheduler(verbose=True)
        scheduler.set_current_pumps(pump_list)
        result = scheduler.optimize_24h_schedule(hourly_demands)
        
        logger.info("[API] 24小时泵组调度完成")
        
        return jsonify({
            'status': 'success',
            'timestamp': datetime.now().strftime(time_format),
            'results': result
        })
    
    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"API请求异常：\n{error_msg}")
        return jsonify({'error': str(error_msg)}), 500

@app.route('/pump_station/scheduler/status', methods=['GET'])
def scheduler_status():
    """获取调度器状态"""
    status_info = {
        'scheduler_running': scheduler_running,
        'last_update': datetime.now().strftime(time_format)
    }
    
    with schedule_lock:
        if latest_schedule is not None:
            status_info['has_latest_schedule'] = True
            status_info['schedule_time'] = latest_schedule.get('timestamp', 'N/A')
        else:
            status_info['has_latest_schedule'] = False
    
    return jsonify(status_info)

@app.route('/pump_station/scheduler/start', methods=['POST'])
def start_scheduler_api():
    """启动定时调度器API"""
    try:
        start_scheduler()
        return jsonify({
            'status': 'success',
            'message': '定时调度器已启动',
            'timestamp': datetime.now().strftime(time_format)
        })
    except Exception as e:
        return jsonify({'error': f'启动调度器失败: {str(e)}'}), 500

@app.route('/pump_station/scheduler/stop', methods=['POST'])
def stop_scheduler_api():
    """停止定时调度器API"""
    try:
        stop_scheduler()
        return jsonify({
            'status': 'success', 
            'message': '定时调度器已停止',
            'timestamp': datetime.now().strftime(time_format)
        })
    except Exception as e:
        return jsonify({'error': f'停止调度器失败: {str(e)}'}), 500

@app.route('/pump_station/latest_schedule', methods=['GET'])
def get_latest_schedule():
    """获取最新定时调度结果"""
    with schedule_lock:
        if latest_schedule is None:
            return jsonify({'error': '暂无定时调度结果'}), 404
        
        return jsonify({
            'status': 'success',
            'timestamp': datetime.now().strftime(time_format),
            'data': latest_schedule
        })

def main():
    """主函数：启动API服务和定时调度器"""
    try:
        logger.info("=" * 60)
        logger.info("最佳水泵24小时调度服务启动")
        logger.info("服务模式：触发式API + 定时任务")
        logger.info(f"启动时间：{datetime.now().strftime(time_format)}")
        logger.info("=" * 60)
        
        # 启动定时调度器
        logger.info("正在启动定时调度器...")
        start_scheduler()
        
        # 启动Flask API服务（非阻塞模式）
        logger.info("正在启动API服务...")
        flask_thread = run_flask_app_non_blocking()
        
        # 主线程保持运行，等待中断信号
        try:
            while True:
                # 检查Flask线程是否还活着
                if not flask_thread.is_alive():
                    logger.error("Flask API服务线程已停止，准备退出")
                    break
                time.sleep(5)  # 每5秒检查一次
        except KeyboardInterrupt:
            logger.info("收到中断信号，正在停止服务...")
            stop_scheduler()
            if flask_thread.is_alive():
                logger.info("等待Flask线程结束...")
                flask_thread.join(timeout=10)
            logger.info("服务已停止")
        
    except Exception as e:
        logger.error(f"服务启动失败: {str(e)}")
        stop_scheduler()

if __name__ == "__main__":
    main()

"""
data_flow['datetime'] = pd.to_datetime(data_flow['datetime'])
data_flow.set_index('datetime',inplace=True)
data_flow['flowout'] = data_flow['SSBF_ZO_Flow_ChuShui_FT102A_Instant'] + data_flow['SSBF_ZO_Flow_ChuShui_FT102B_Instant'] +data_flow['SSBF_ZO_Flow_ChuShui_FT102C_Instant']

data_pressure['datetime'] = pd.to_datetime(data_pressure['datetime'])
data_pressure.set_index('datetime',inplace=True)
cols = ['SSBF_ZO_Press_P_102A_Press', 'SSBF_ZO_Press_P_102B_Press', 'SSBF_ZO_Press_P_102C_Press']
data_pressure['pressure'] = data_pressure[cols].replace(0, np.nan).mean(axis=1)
data_pressure['pressure'] = data_pressure['pressure'].fillna(0)
"""
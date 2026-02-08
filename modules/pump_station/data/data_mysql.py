# # -*- encoding: utf-8 -*-
# """
# @File    :   data_mysql.py
# @License :   (C)Copyright Baidu2024, bce-iot

# @Modify Time      @Author      @Version    @Desciption
# ------------      -------      --------    -----------
# 2025/06/16        nanyuze      1.0         data mysql
# """
# import pandas as pd
# import pymysql
# from utils.utils import config
# from utils.logger import Logger
# import traceback

# host = config["MYSQL CONFIG"]["host"]
# port = config["MYSQL CONFIG"]["port"]
# database = config["MYSQL CONFIG"]["database"]
# username = config["MYSQL CONFIG"]["username"]
# password = config["MYSQL CONFIG"]["shuxiaoshu"]


# # host =  "10.221.132.17"
# # port = 8406
# # database = "chuxiong"
# # username = "root"
# # password = "**********"


# def connect_to_mysql():
#     try:
#         # 创建数据库连接
#         connection = pymysql.connect(
#             host=host,  # 数据库服务器地址
#             port=int(port),
#             user=username,  # 用户名
#             password=password,  # 密码
#             database=database,  # 数据库名
#             # charset='utf8mb4',  # 字符集
#             # cursorclass=pymysql.cursors.DictCursor  # 返回字典格式的结果
#         )
#         print("成功连接到 MySQL 服务器")
#         return connection
#     except Exception:
#         error_msg = traceback.format_exc()
#         print(f"连接错误: \n{error_msg}")
#         return None


# def read_data(sql, params=None):
#     """
#     执行 SQL 查询并返回 DataFrame，支持参数化查询
#     :param sql: SQL 查询语句（可含 %s 占位符）
#     :param params: 参数列表或元组，用于替换 %s，防止 SQL 注入
#     :return: pandas.DataFrame
#     """
#     connection = None
#     try:
#         connection = connect_to_mysql()
#         # 使用 pandas 直接执行 SQL，并传入 params
#         data = pd.read_sql(sql, con=connection, params=params)
#         return data

#     except Exception as e:
#         error_msg = traceback.format_exc()
#         print(f"读取错误: \n{error_msg}")
#         raise
#     finally:
#         if connection and connection.open:
#             connection.close()


# def write_data(sql, data=None, params=None):
#     """
#     写入数据或执行 SQL
#     :param sql: SQL 语句
#     :param data: DataFrame，用于批量插入（INSERT）
#     :param params: list 或 tuple，用于执行单条带参 SQL（如 UPDATE/INSERT）
#                    如果是多条，可以用 params_list = [(), (), ...] 配合 executemany
#     """
#     connection = None
#     try:
#         connection = connect_to_mysql()
#         with connection.cursor() as cursor:
#             if data is not None:
#                 # 情况1: 批量插入 DataFrame
#                 records = [tuple(x) for x in data.to_records(index=False)]
#                 cursor.executemany(sql, records)
#                 print(f"批量插入成功，影响行数: {cursor.rowcount}")

#             elif params is not None:
#                 # 情况2: 执行带参数的 SQL（如 UPDATE）
#                 if isinstance(params, (list, tuple)) and not isinstance(params, str):
#                     # 单条 SQL，单组参数
#                     cursor.execute(sql, params)
#                 else:
#                     # 如果 params 是列表的列表，用 executemany
#                     cursor.executemany(sql, params)
#                 print(f"SQL 执行成功，影响行数: {cursor.rowcount}")

#             else:
#                 # 情况3: 无参数执行 SQL
#                 cursor.execute(sql)
#                 print(f"SQL 执行成功，影响行数: {cursor.rowcount}")

#         # 提交事务
#         connection.commit()

#     except Exception as e:
#         if connection:
#             connection.rollback()
#         error_msg = traceback.format_exc()
#         print(f"❌ 写入错误: \n{error_msg}")
#         raise  # 重新抛出异常，便于上层捕获

#     finally:
#         if connection:
#             connection.close()


# def insert_data(logger_name, data, logger):
#     """
#     向指定表插入一条记录：
#     - 如果 batch_code 已存在，则 UPDATE
#     - 如果不存在，则 INSERT
#     注意：不依赖数据库唯一索引
#     :param logger_name: 用于映射表名
#     :param data: dict，必须包含 'batch_code' 字段
#     :param logger: 日志记录器
#     """
#     try:
#         # --- 1. 参数校验 ---
#         if not isinstance(data, dict):
#             raise TypeError(f"[insert_data] data 必须是 dict 类型，当前类型: {type(data)}")

#         if 'batch_code' not in data:
#             raise KeyError("[insert_data] data 中缺少 'batch_code' 字段，无法执行 upsert 操作")

#         batch_code = data['batch_code']
#         logger.info(f"[insert_data] 开始处理 batch_code: {batch_code}")

#         # --- 2. 获取表名 ---
#         table_name = LOGGER_TO_TABLE_MAP.get(logger_name)
#         if not table_name:
#             logger.error(f"[insert_data] 未找到 logger_name '{logger_name}' 对应的表名")
#             raise ValueError(f"未支持的 logger_name: {logger_name}")

#         # --- 3. 查询 batch_code 是否已存在 ---
#         check_sql = f"SELECT batch_code FROM {table_name} WHERE batch_code = %s LIMIT 1"
#         check_result = read_data(check_sql, params=[batch_code])

#         is_exists = not check_result.empty

#         # --- 4. 构建 SQL 并执行 ---
#         if is_exists:
#             # ========== 执行 UPDATE ==========
#             # 更新所有字段（除了 batch_code 本身）
#             update_fields = [col for col in data.keys() if col != 'batch_code']
#             if not update_fields:
#                 logger.warning(f"[insert_data] 无可更新字段（除 batch_code），跳过更新: {batch_code}")
#                 return

#             set_clause = ', '.join([f"{col} = %s" for col in update_fields])
#             update_sql = f"UPDATE {table_name} SET {set_clause} WHERE batch_code = %s"

#             # 参数顺序：先字段值，最后是 batch_code
#             update_params = [data[col] for col in update_fields] + [batch_code]

#             logger.debug(f"[insert_data] 执行更新 SQL: {update_sql}")
#             logger.debug(f"[insert_data] 更新参数: {update_params}")

#             # 使用 write_data 执行更新（注意：write_data 需支持 UPDATE 语句）
#             write_data(update_sql, params=update_params)

#             logger.info(f"[insert_data] 成功更新 batch_code: '{batch_code}'")

#         else:
#             # ========== 执行 INSERT ==========
#             columns = ', '.join(data.keys())
#             placeholders = ', '.join(['%s'] * len(data))
#             insert_sql = f"INSERT INTO {table_name} ({columns}) VALUES ({placeholders})"

#             logger.debug(f"[insert_data] 执行插入 SQL: {insert_sql}")
#             logger.debug(f"[insert_data] 插入值: {tuple(data.values())}")

#             write_data(insert_sql, pd.DataFrame([data]))

#             logger.info(f"[insert_data] 成功插入 batch_code: '{batch_code}'")

#     except Exception as e:
#         logger.exception(f"[insert_data] UPSERT 失败 - batch_code: {data.get('batch_code', '未知')}, 错误: {str(e)}")
#         raise


# # 字典映射关系，用来映射logger.name与mysql表名
# LOGGER_TO_TABLE_MAP = {
#     'jiaxiang_material': 'business_ps_jx_weight_prediction',  # 加香重量预测表
#     'runye_material': 'business_ps_ry_weight_prediction',  # 润叶重量预测表 6251005202ZS20R2000000500012
#     'runye_hongsi_moisture': 'business_ps_hs_moisture_prediction',  # 烘丝水分预测表
#     'runye_huichao_moisture': 'business_ps_hs_moisture_prediction',  # 烘丝水分预测表
#     'hongsi_jiaxiang_moisture': 'business_ps_jx_moisture_prediction',  # 加香水分预测表
#     'moisture_optimization': 'business_ps_moisture_optimization'  # 整线水分寻优表 6251005201ZS20R2000000500015
# }

# if __name__ == '__main__':
#     # query_sql = "SELECT * FROM business_mes_batch "
#     # result_df = read_data(query_sql)
#     # df = pd.DataFrame({'product': ['A', 'B', 'C'], 'price': [10, 20, 30]})
#     # sql = "INSERT INTO tablename (product, price) VALUES (%s, %s)"
#     # write_data(sql, df)
#     # sql = "INSERT INTO tablename (product, price) VALUES ('xx', 10)"
#     # write_data(sql)

#     test_data_list = {
#         'proline_code': 'PL_001',
#         'batch_code': 'BATCH2025061799',
#         'brand_code': 'BRAND_A',
#         'brand_name': '红塔山(硬经典)烟丝_测试',
#         'cs_weight': 4800.25,
#         'cp_gs_weight': 550.00,
#         'cp_ps_weight': 800.75,
#         'cp_gs_moisture': 12.5,
#         'cp_ps_moisture': 13.5,
#         'cp_storage_time': 2.5,
#         'jx_in_weight_prediction': 6100.50,
#         'jx_ratio_prediction': 0.45,
#         'creator': 'admin',
#         'updater': 'admin'
#     }
#     logger = Logger(name='jiaxiang_material')
#     insert_data(logger.name, test_data_list, logger)
#     # insert_data(logger.name, test_df, logger)

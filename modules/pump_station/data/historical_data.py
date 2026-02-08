# -*- encoding: utf-8 -*-
"""
@File    :   historical_data.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2025/5/23         nanyuze       1.0        historical data
"""
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from data.data_feature import runye_data, jiaxiang_data
import warnings
import traceback

warnings.filterwarnings('ignore')

time_format = '%Y-%m-%d %H:%M:%S'


# %%
def batch_data(dirs):
    all_data = []
    files = [file for file in os.listdir(dirs) if file.endswith('.csv')]
    for filename in tqdm(files, desc="数据处理任务进度"):
        file_path = os.path.join(dirs, filename)
        data1 = pd.read_csv(file_path)

        if '烘丝\气流烘丝' in dirs:
            data1 = data1[
                ['DateTime', 'ZS1_P_QLHS_HCT_TB3_HC.RK_MaterialState', 'ZS1_P_QLHS_DZC_DB9_HC.RK_MaterialFlux',
                 'ZS1_P_QLHS_Product.Batch', 'ZS1_P_QLHS_Product.BatchCode', 'ZS1_P_QLHS_HCT_TB3_HC.CK_MoistureTemp',
                 'ZS1_P_QLHS_HCT_TB3_HC.CK_Moisture']]

            data1.columns = data1.columns = [col.split('.')[-1] for col in data1.columns]
            data1['RK_Moisture'] = data1['RK_MaterialState']
            data1['CK_Temp'] = data1['CK_MoistureTemp']

        data1.columns = data1.columns = [col.split('.')[-1] for col in data1.columns]
        # 批次号提取稽核
        batchs = data1['BatchCode'].dropna().unique()
        # BatchCode==11   Batch==14
        batchs = [batch for batch in batchs if len(str(batch)) == 11]

        # 按批次循环处理
        for i in range(len(batchs)):
            try:
                data2 = data1[data1['BatchCode'] == batchs[i]]

                if '加香\主线' in dirs:
                    data3 = jiaxiang_data(data2)
                else:
                    data3 = runye_data(data2)
                all_data.append(data3)
            except Exception:
                error_msg = traceback.format_exc()
                print(f"发生错误: \n{error_msg}")

    data = pd.concat([df for df in all_data if not df.empty], ignore_index=True) if all_data else None

    if '加香\主线' in dirs:
        aggregation = {
            'Batch': 'first',
            'BatchCode': 'first',
            'start_time': 'first',
            'end_time': 'last',
            'RK_MaterialFlux': 'sum',
            'TT_JXFlux': 'mean',
            'CK_Moisture': 'mean'
        }
    else:
        # 按照BatchCode进行分组聚合
        aggregation = {
            'Batch': 'first',
            'BatchCode': 'first',
            'start_time': 'first',
            'end_time': 'last',
            'RK_MaterialFlux': 'sum',
            'RK_Moisture': 'mean',
            'CK_Moisture': 'mean',
            'CK_Temp': 'mean'
        }

    data = data.groupby('BatchCode').agg(aggregation).reset_index(drop=True)

    return data


# %%

def chanpei_data(file_date):
    try:
        data11 = pd.read_csv(f"D:\项目\楚雄烟草\model_data\Exports\掺配\掺配\{file_date}")
        data11.columns = data11.columns = [col.split('.')[-1] for col in data11.columns]
        data11 = data11[['DateTime', 'Batch', 'BatchCode']]

        data12 = pd.read_csv(f"D:\项目\楚雄烟草\model_data\Exports\掺配\纯丝\{file_date}")
        data12.columns = data12.columns = [col.split('.')[-1] for col in data12.columns]

        data13 = pd.read_csv(f"D:\项目\楚雄烟草\model_data\Exports\掺配\梗丝\{file_date}")
        data13.columns = data13.columns = [col.split('.')[-1] for col in data13.columns]

        data13 = data13[['DateTime', 'GS_MaterialTotal', 'GS_Percent', 'GS_Moisture']]

        data14 = pd.read_csv(f"D:\项目\楚雄烟草\model_data\Exports\掺配\膨丝\{file_date}")
        data14.columns = data14.columns = [col.split('.')[-1] for col in data14.columns]
        data14 = data14[['DateTime', 'PS_MaterialFlux', 'PS_MaterialTotal', 'PS_Percent', 'PS_Moisture']]

        data15 = pd.read_csv(f"D:\项目\楚雄烟草\model_data\Exports\掺配\回收烟丝\{file_date}")
        data15.columns = data15.columns = [col.split('.')[-1] for col in data15.columns]
        data15 = data15[['DateTime', 'CS_MaterialFlux', 'CS_MaterialTotal', 'CS_Percent']]

        # 合并掺配段数据
        dfs = [data11, data12, data13, data14, data15]
        data1 = dfs[0]
        for df in dfs[1:]:
            data1 = pd.merge(data1, df, on='DateTime', how='outer')

        data1 = data1.sort_values(by='DateTime')

    except Exception:
        error_msg = traceback.format_exc()
        print(f"发生错误: \n{error_msg}")

    batchs = data1['Batch'].dropna().unique()
    batchs = [batch for batch in batchs if len(batch) == 14]

    # 1、加香特征预处理
    data_list = []
    for i in range(len(batchs)):
        try:
            temp_data = {}
            # 1、重量、含水量
            data11 = data1[data1['Batch'] == batchs[i]]
            BatchCode = data11['BatchCode'].dropna().unique()[0]
            temp_data['Batch'] = batchs[i]
            temp_data['BatchCode'] = BatchCode
            # 叶丝
            YS_MaterialTotal = data11[data11['YS_MaterialTotal'] != 0]['YS_MaterialTotal']
            temp_data['YS_MaterialTotal'] = YS_MaterialTotal.iloc[-1] if len(YS_MaterialTotal) > 0 else 0
            # 梗丝
            GS_MaterialTotal = data11[data11['GS_MaterialTotal'] != 0]['GS_MaterialTotal']
            temp_data['GS_MaterialTotal'] = GS_MaterialTotal.iloc[-1] if len(GS_MaterialTotal) > 0 else 0
            GS_Moisture = data11[data11['GS_Moisture'] != 0]['GS_Moisture']
            temp_data['GS_Moisture'] = GS_Moisture.mean() if len(GS_Moisture) > 0 else 0
            # 膨丝
            PS_MaterialTotal = data11[data11['PS_MaterialTotal'] != 0]['PS_MaterialTotal']
            temp_data['PS_MaterialTotal'] = PS_MaterialTotal.iloc[-1] if len(PS_MaterialTotal) > 0 else 0
            PS_Moisture = data11[data11['PS_Moisture'] != 0]['PS_Moisture']
            temp_data['PS_Moisture'] = PS_Moisture.mean() if len(PS_Moisture) > 0 else 0
            # 回收烟丝
            CS_MaterialTotal = data11[data11['CS_MaterialTotal'] != 0]['CS_MaterialTotal']
            temp_data['CS_MaterialTotal'] = CS_MaterialTotal.iloc[-1] if len(CS_MaterialTotal) > 0 else 0
        except Exception:
            error_msg = traceback.format_exc()
            print(f"发生错误: \n{error_msg}")

        data_list.append(temp_data)

    data = pd.DataFrame(data_list)

    return data


if __name__ == '__main__':
    # 1、超回辅线数据
    dirs = "D:\项目\楚雄烟草\model_data\Exports\超回松散\辅线"
    chaohui_minor = batch_data(dirs)
    # 保存结果到Excel文件
    chaohui_minor.to_excel("./dataset/chaohui_minor.xlsx", index=False)

    # 2、润叶主线数据
    dirs = "D:\项目\楚雄烟草\model_data\Exports\润叶加料\主线"
    runye_main = batch_data(dirs)
    # 保存结果到Excel文件
    runye_main.to_excel("./dataset/runye_main.xlsx", index=False)

    # 3、润叶辅线数据
    dirs = "D:\项目\楚雄烟草\model_data\Exports\润叶加料\辅线"
    runye_minor = batch_data(dirs)
    # 保存结果到Excel文件
    runye_minor.to_excel("./dataset/runye_minor.xlsx", index=False)

    # 4、烘丝主线数据
    dirs = "D:\项目\楚雄烟草\model_data\Exports\烘丝\滚筒烘丝"
    hongsi_main = batch_data(dirs)
    # 保存结果到Excel文件
    hongsi_main.to_excel("./dataset/hongsi_main.xlsx", index=False)

    # 5、烘丝辅线数据
    dirs = "D:\项目\楚雄烟草\model_data\Exports\烘丝\气流烘丝"
    hongsi_minor = batch_data(dirs)
    # 保存结果到Excel文件
    hongsi_minor.to_excel("./dataset/hongsi_minor.xlsx", index=False)

    # 6、加香数据
    dirs = "D:\项目\楚雄烟草\model_data\Exports\加香\主线"
    jiaxiang_main = batch_data(dirs)
    # 保存结果到Excel文件
    jiaxiang_main.to_excel("./dataset/jiaxiang_main.xlsx", index=False)

    # 7、掺配数据
    dirs = r"D:\项目\楚雄烟草\model_data\Exports\掺配\掺配"
    all_files = os.listdir(dirs)
    csv_files = [file for file in all_files if file.lower().endswith('.csv')]
    all_data = []
    for filename in tqdm(csv_files, desc="掺配工艺数据处理任务进度"):
        data1 = chanpei_data(filename)
        all_data.append(data1)
    chanpei_data = pd.concat([df for df in all_data if not df.empty], ignore_index=True) if all_data else None
    # 保存结果到Excel文件
    chanpei_data.to_excel("./dataset/chanpei_main.xlsx", index=False)

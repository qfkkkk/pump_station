"""
@File    :   silo_info.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2025/5/10         nanyuze       1.0        silo info
"""
import os
import time
import numpy as np
import pandas as pd


def silo_info(target_id):
    """
    从本地获取数据，利用批次号查询贮柜信息
    :param target_id: 批次号
    :return:
    """
    # 设定母文件夹路径
    parent_folder_path = 'D:\项目\楚雄烟草\model_data\Exports\贮叶贮丝'
    # 用于存储所有非空的筛选后数据
    all_filtered_dfs = []

    # 遍历子文件夹下的所有csv文件
    for root, dirs, files in os.walk(parent_folder_path):
        for file in files:
            try:
                if file.endswith('.csv'):
                    file_path = os.path.join(root, file)
                    df = pd.read_csv(file_path)
                    # 对列名用.分割选择最后一个
                    df.columns = [col.split('.')[-1] for col in df.columns]
                    # 重复时间列处理
                    cols = list(df.columns)
                    cols = [item if item not in cols[:i] else f"{item}_1" for i, item in enumerate(cols)]
                    df.columns = cols
                    # 时间数据有异常后缀，需处理
                    if set(['InEndTime_1', 'OutStartTime_1']).issubset(set(df.columns)):
                        df['InEndTime'] = np.where(df['InEndTime'].str.startswith('0000'), df['InEndTime_1'],
                                                   df['InEndTime'])
                        df['OutStartTime'] = np.where(df['OutStartTime'].str.startswith('0000'), df['OutStartTime_1'],
                                                      df['OutStartTime'])

                    new_cols = [item for item in cols if '_1' not in item]
                    df = df[new_cols]

                    df['InEndTime'] = df['InEndTime'].apply(lambda x: x[:19] if len(str(x)) > 19 else x)
                    df['OutStartTime'] = df['OutStartTime'].apply(lambda x: x[:19] if len(str(x)) > 19 else x)

                    # 删除异常
                    df = df.dropna(subset=['InEndTime', 'OutStartTime'])

                    df = df[~df['InEndTime'].str.startswith('0000')]  # endswith
                    df = df[~df['OutStartTime'].str.startswith('0000')]

                    # 筛选出列PC_ID为固定值的数据
                    filtered_df = df[df['PC_ID'] == target_id]
                    # 检查筛选后的数据集是否非空
                    if not filtered_df.empty:
                        # 获取子文件夹的名字
                        cabinet_number = os.path.basename(root)
                        # 新增一列“柜号”，其值为子文件夹的名字
                        filtered_df['柜号'] = cabinet_number
                        # 将非空的筛选后数据添加到列表中
                        all_filtered_dfs.append(filtered_df)
            except Exception as e:
                print(f"发生错误: {e}")
    # 拼接所有非空的筛选后数据
    if all_filtered_dfs:
        combined_df = pd.concat(all_filtered_dfs, ignore_index=True)
        # print(combined_df)
        return combined_df
    else:
        print("没有符合条件的数据。")
        return None


silo_info_dict = {
    '主线': {
        '预配贮叶': ['MB1', 'MB2', 'MB3', 'MB4', 'MB5', 'MB6'],
        '配叶贮叶': ['MB10', 'MB11', 'MB12', 'MB13', 'MB14', 'MB15'],
        '成品混合丝': ['MB28', 'MB29', 'MB30'],
        '成品丝柜': ['MB31', 'MB32', 'MB33', 'MB34', 'MB35', 'MB36', 'MB37', 'MB38',
                     'MB39', 'MB40', 'MB41', 'MB42', 'MB43', 'MB44', 'MB45', 'MB46', ]
    },
    '梗线': {
        '成品梗丝': ['PB10', 'PB11', 'PB12', 'PB13', 'PB14', 'PB15', 'PB16', 'PB17', 'PB18']
    },
    '辅线': {
        '预配贮叶': ['MB7', 'MB8', 'MB9'],
        '配叶贮叶': ['MB16', 'MB17', 'MB18', 'MB19', 'MB20', 'MB21'],
        '膨胀丝柜': ['MB22', 'MB23', 'MB24', 'MB25', 'MB26', 'MB27', 'MB51', 'MB52', 'MB53']
    }
}


def get_line_and_process(cabinet_number):
    # 贮柜产线及工序信息
    for line, processes in silo_info_dict.items():
        for process, cabinets in processes.items():
            if cabinet_number in cabinets:
                return [line, process]
    return None


if __name__ == '__main__':
    # 设定固定的PC_ID值
    target_id = '1FSZYS24070302'
    data = silo_info(target_id)
    print(data)
    # print(get_line_and_process('MB2'))

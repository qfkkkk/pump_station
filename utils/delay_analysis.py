# -*- coding: utf-8 -*-
"""
@File    :   delay_analysis.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2025/5/10         nanyuze       1.0        delay analysis
"""
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns

style = 'darkgrid'
sns.set_style(style)

def series_to_supervised(data, n_in=5, n_out=1, dropnan=True):
    data = pd.DataFrame(data)
    cols, names = list(), list()
    for i in range(n_in, 0, -1):
        cols.append(data.shift(i))
        names += [('%s(t-%d)' % (name, i)) for name in data.columns]
    for i in range(0, n_out):
        cols.append(data.shift(-i))
        if i == 0:
            names += [('%s(t)' % name) for name in data.columns]
        else:
            names += [('%s(t+%d)' % (name, i)) for name in data.columns]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    # drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def delay_corr(data, col1, col2, n):
    data1 = series_to_supervised(data[[col1, col2]], n_in=0, n_out=n, dropnan=True)
    corrs = data1.corr()
    corrs = corrs.drop([f'{col1}(t+{j})' for j in range(1, n, 1)], axis=0)
    cm = abs(corrs[f'{col1}(t)'][1:])

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.subplots(figsize=(12, 7), facecolor='white')
    x = range(len(cm))
    plt.plot(x, cm, marker='.', ms=5)
    plt.xlabel('time', fontsize=15)
    plt.ylabel('贡献度', fontsize=15)
    plt.title('滞后特性分析', fontsize=18)
    # plt.legend()
    plt.show()
    return cm


def delay_time(cm):
    df_time = cm.reset_index(drop=True)
    max_value = pd.DataFrame(df_time.sort_values(ascending=False)[0:3])
    max_value['w'] = max_value.iloc[:, 0] / sum(max_value.iloc[:, 0])
    delay_t = sum(max_value['w'] * max_value.index)
    return round(delay_t)


if __name__ == '__main__':
    data = pd.DataFrame({'col1': np.random.rand(100), 'col2': np.random.randint(1, 100, 100)})
    n = 10  # 先验最大时长
    cm = delay_corr(data, 'col1', 'col2', n)
    delay_t = delay_time(cm)

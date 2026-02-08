# -*- encoding: utf-8 -*-
"""
@File    :   data_ts_control.py
@License :   (C)Copyright Baidu2025, bce-iot

@Modify Time      @Author      @Version    @Desciption
------------      -------      --------    -----------
2025/6/1          nanyuze       1.0        data_ts_control
"""
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime
from utils.delay_analysis import series_to_supervised, delay_corr, delay_time

import warnings

warnings.filterwarnings('ignore')
time_format = '%Y-%m-%d %H:%M:%S'



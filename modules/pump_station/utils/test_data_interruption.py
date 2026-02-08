#!/usr/bin/env python3
"""
数据中断检测功能测试脚本
"""
import sys
import os
from pathlib import Path

# 添加父目录到路径，以便导入模块
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir.parent.parent.parent))

from water_flow_data_selector import WaterFlowDataSelector

def test_interruption_detection():
    """测试数据中断检测功能"""
    print("=" * 60)
    print("数据中断检测功能测试")
    print("=" * 60)
    
    # 创建数据选择器实例
    selector = WaterFlowDataSelector()
    
    # 测试中断检测功能
    print("\n1. 测试基本中断检测...")
    result = selector.test_data_interruption_detection(
        save_interruption_path="interruption_analysis.png"
    )
    
    if result is not None:
        print("\n✅ 中断检测测试成功完成!")
        return True
    else:
        print("\n❌ 中断检测测试失败!")
        return False

def test_custom_columns():
    """测试自定义列的中断检测"""
    print("\n" + "=" * 60)
    print("测试自定义列的中断检测")
    print("=" * 60)
    
    selector = WaterFlowDataSelector()
    
    # 加载数据
    if not selector.load_data():
        return False
    
    # 定义自定义流量列
    custom_flow_columns = [
        'SSBF_ZO_Flow_ChuShui_FT102A_Instant',
        'SSBF_ZO_Flow_ChuShui_FT102B_Instant'
    ]
    
    # 使用自定义列进行中断检测
    processed_data = selector.detect_and_fill_data_interruption(custom_flow_columns)
    
    if processed_data is not None:
        print(f"✅ 自定义列中断检测成功!")
        print(f"处理后的数据形状: {processed_data.shape}")
        return True
    else:
        print("❌ 自定义列中断检测失败!")
        return False

def main():
    """主测试函数"""
    print("开始数据中断检测功能测试...")
    
    # 测试基本功能
    test1_success = test_interruption_detection()
    
    # 测试自定义列功能
    test2_success = test_custom_columns()
    
    # 总结测试结果
    print("\n" + "=" * 60)
    print("测试结果总结:")
    print("=" * 60)
    print(f"基本中断检测: {'✅ 通过' if test1_success else '❌ 失败'}")
    print(f"自定义列检测: {'✅ 通过' if test2_success else '❌ 失败'}")
    
    if test1_success and test2_success:
        print("\n🎉 所有测试通过!")
        print("\n使用方法示例:")
        print("1. 基本使用: selector.detect_and_fill_data_interruption()")
        print("2. 自定义列: selector.detect_and_fill_data_interruption(['列1', '列2'])")
        print("3. 测试功能: selector.test_data_interruption_detection()")
    else:
        print("\n⚠️  部分测试失败，请检查数据文件或配置!")

if __name__ == "__main__":
    main()
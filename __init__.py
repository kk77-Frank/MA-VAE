"""
高血压患者分层与轨迹识别系统
"""

__version__ = '1.0.0'
__author__ = 'Your Name'

# 导入主要类
try:
    from . import data_preprocessing
    from . import feature_engineering
    from . import trajectory_modeling
    from . import clustering
    from . import visualization
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    pass

__all__ = [
    'data_preprocessing',
    'feature_engineering', 
    'trajectory_modeling',
    'clustering',
    'visualization'
]


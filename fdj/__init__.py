"""
BARGAIN

Guaranteed Accurate AI for Less
"""

__version__ = "0.1.0"
__author__ = 'Sepanta Zeighami'
from fdj.create_fd.get_join_features import get_featurized_decomposition, infer_with_featurized_decomposition
from fdj.utils.join_utils import JoinConfing
from fdj.utils.prep_data import get_train_test_data

__all__ = [
    'get_featurized_decomposition', 'infer_with_featurized_decomposition',
    'JoinConfing', 'get_train_test_data',
]

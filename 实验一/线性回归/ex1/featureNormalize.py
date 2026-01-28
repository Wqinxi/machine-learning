#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


def featureNormalize(X):
    """
    特征缩放
    :param X: 
    :return: 
    """
    # 你需要正确的返回变量X_norm，mu，sigma
    X_norm = X
    mu = np.zeros((1, X.shape[1]))
    sigma = np.zeros((1, X.shape[1]))

    # ================ YOUR CODE HERE ================
    # 1.计算X_norm的每一列的平均值，将平均值存储在mu中。
    # 2.计算X_norm的每一列的标准差，将平均值存储在sigma中。
    # 3.X_norm减去平均值再除以标准差得到最终的X_norm

    # 计算均值 mu（按列计算，即每个特征的均值）
    mu = np.mean(X, axis=0)
    # 计算标准差 sigma（按列计算，即每个特征的标准差）
    sigma = np.std(X, axis=0, ddof=0)  # ddof=0 表示无偏估计，默认即可
    X_norm = (X - mu) / sigma  # 执行标准化

    return X_norm, mu, sigma

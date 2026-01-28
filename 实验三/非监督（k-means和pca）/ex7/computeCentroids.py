#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
% Instructions: Go over every centroid and compute mean of all points that
%               belong to it. Concretely, the row vector centroids(i, :)
%               should contain the mean of the data points assigned to
%               centroid i.
"""

import numpy as np


def computeCentroids(X, idx, K):
    m, n = X.shape
    centroids = np.zeros((K, n))

    # ====================== YOUR CODE HERE ======================
    # You should change this
    # 提示ravel()函数将数据拉伸为一维数组

    for k in range(K):
        # 找出所有属于当前质心k的点的索引
        indices = np.where(idx.ravel() == k)[0]
        # 提取这些点
        points = X[indices, :]
        # 计算这些点的均值
        if len(points) > 0:  # 避免除以零的情况
            centroids[k, :] = np.mean(points, axis=0)

    # ======================END ======================
    return centroids


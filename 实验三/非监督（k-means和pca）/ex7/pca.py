#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
% Instructions: You should first compute the covariance matrix. Then, you
%               should use the "svd" function to compute the eigenvectors
%               and eigenvalues of the covariance matrix.
%
% Note: When computing the covariance matrix, remember to divide by m (the
%       number of examples).
"""

import numpy as np


def pca(X):
    m, n = X.shape
    U = np.zeros((n, n))
    S = np.zeros(n)

    # ====================== YOUR CODE HERE ======================
    # You should change this

    # 计算协方差矩阵
    Sigma = 1 / m * np.dot(X.T, X)
    # 运行奇异值分解
    U, S, V = np.linalg.svd(Sigma)

    # ======================END ======================
    return U, S


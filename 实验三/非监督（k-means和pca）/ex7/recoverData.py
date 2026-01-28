#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
% Instructions: Compute the approximation of the data by projecting back
%               onto the original space using the top K eigenvectors in U.
%
%               For the i-th example Z(i,:), the (approximate)
%               recovered data for dimension j is given as follows:
%                    v = Z(i, :)';
%                    recovered_j = v' * U(j, 1:K)';
%
%               Notice that U(j, 1:K) is a row vector.
"""

import numpy as np


def recoverData(Z, U, K):
    X_rec = np.zeros((Z.shape[0], U.shape[0]))

    # ====================== YOUR CODE HERE ======================
    # You should change this

    # 提取前 K 个主成分向量
    U_reduced = U[:, :K]
    # 通过矩阵乘法恢复数据
    X_rec = np.dot(Z, U_reduced.T)

    # ======================END ======================
    return X_rec

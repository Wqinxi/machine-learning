#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
% Instructions: Complete the following code to make predictions using
%               your learned logistic regression parameters.
%               You should set p to a vector of 0's and 1's
"""
import numpy as np

from sigmoid import sigmoid


def predict(theta, X):
    m = X.shape[0]
    p = np.zeros((m, 1))

    # ====================== YOUR CODE HERE ======================
    # You should change this

    # 计算逻辑回归的预测值 h(x) = sigmoid(X @ theta)
    h = sigmoid(X @ theta)

    # 根据阈值 0.5 进行分类
    p = (h >= 0.5).astype(int)
    # ========== END ==========
    return p

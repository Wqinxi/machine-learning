#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
% Instructions: Compute the cost of a particular choice of theta.
%               You should set J to the cost.
%               Compute the partial derivatives and set grad to the partial
%               derivatives of the cost w.r.t. each parameter in theta
"""
import numpy as np

from sigmoid import sigmoid


def costFunctionReg(theta, X, y, _lambda):
    theta = theta.reshape(1, -1)
    m = X.shape[0]
    J = 0
    grad = np.zeros(theta.shape)

    # ====================== YOUR CODE HERE ======================
    # You should change this

    m = len(y)  # 样本数量

    h = sigmoid(X @ theta.T)

    J = (-1 / m) * (y.T @ np.log(h) + (1 - y).T @ np.log(1 - h)) \
        + (_lambda / (2 * m)) * np.sum(theta[:, 1:] ** 2)

    grad = (1 / m) * ((h - y).T @ X)  # 计算梯度，形状保持 (1, n)
    grad[:, 1:] += (_lambda / m) * theta[:, 1:]

    # ========== END ==========
    return J, grad

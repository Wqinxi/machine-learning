#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
% Instructions: Plot the positive and negative examples on a
%               2D plot, using the option 'k+' for the positive
%               examples and 'ko' for the negative examples.
%
"""

import numpy as np
import matplotlib.pyplot as plt


def plotData(X, y):
    """
    绘制散点图
    绘图时必须加标签，至于便签叫啥无所谓，原因是不加标签获取不到句柄...，官方文档的解释如下
    '''
    And, get_legend_handles_labels() returns all artists in ax.lines,
    ax.patches and artists in ax.collection which are instance of LineCollection or RegularPolyCollection.
    The label attributes (returned by get_label() method) of collected artists are used as text labels.
    If label attribute is empty string or starts with “_”, those artists will be ignored.
    '''
    :param X:
    :param y:ex
    :return: ax

    参数:
        X (numpy.ndarray): (m, 2) 形状的数组，包含两个特征
        y (numpy.ndarray): (m, 1) 形状的数组，包含标签 (0 或 1)

    """

    fig, ax = plt.subplots(figsize=(12, 8))

    # ====================== YOUR CODE HERE ======================
    # You should change this

    # 找出正类和负类索引
    pos = y.flatten() == 1
    neg = y.flatten() == 0

    # 绘制正例
    ax.scatter(X[pos, 0], X[pos, 1], marker='+', c='k', s=100, label="Admitted")

    # 绘制负例
    ax.scatter(X[neg, 0], X[neg, 1], marker='o', c='y', edgecolors='k', s=100, label="Not Admitted")

    ax.set_xlabel('Exam 1 Score')
    ax.set_ylabel('Exam 2 Score')

    # ========== END ==========
    return ax

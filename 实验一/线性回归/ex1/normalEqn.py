import numpy as np


def normalEqn(X, y):
    """
    使用正规方程计算线性回归的最优参数 θ
    :param X: 特征矩阵 (m, n+1)，已经包含偏置项
    :param y: 目标值 (m, 1)
    :return: 计算得到的最优 θ (n+1, 1) 列向量
    """
    theta = np.zeros((X.shape[1], 1))

    # ================ YOUR CODE HERE ================
    #说明：利用正规方程组求解，并将结果放入theta。
    #提示python中np.linalg.inv()用来矩阵逆

    theta = np.linalg.inv(X.T @ X) @ X.T @ y  # 计算正规方程

    return theta

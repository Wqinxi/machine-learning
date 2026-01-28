from computeCostMulti import computeCostMulti
import numpy as np


def gradientDescentMulti(X, y, theta, alpha, num_iters):
    """
    同gradientDescent
    """
    theta = theta.reshape(1, -1)
    J_history = np.zeros(num_iters)
    m = X.shape[0]

    for i in range(num_iters):
        # ================ YOUR CODE HERE ================
        # 迭代更新theta，计算不同theta时对应的代价函数
        # 提示：在调试时，在这里打印成本函数（computeCostMulti）和梯度的值非常有用。
        # 利用梯度下降公式更新theta
        # 利用computeCostMulti函数计算J_history

        h = X @ theta.T

        gradient = (1 / m) * (X.T @ (h - y))
        theta -= alpha * gradient.T

        J_history[i] = computeCostMulti(X, y, theta.T)
        print(f"迭代 {i + 1}/{num_iters}: 代价 J = {J_history[i]:.6f}, 梯度 = {gradient.T}")

    return theta, J_history

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sigmoid函数
"""
import numpy as np


def sigmoid(z):

    z = np.clip(z, -500, 500)
    g = np.zeros(z.shape)

    # ====================== YOUR CODE HERE ======================
    # You should change this

    g = 1 / (1 + np.exp(-z))

    # ========== END ==========
    return g

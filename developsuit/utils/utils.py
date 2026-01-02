import numpy as np
from developsuit.utils.transform_utils import *


def random_point_in_cylinder(a, b, r, num_points=1):
    # 计算轴向量
    v = (b - a).reshape([-1])
    v_length = np.linalg.norm(v)

    # 归一化轴向量
    v_unit = v / v_length

    # 生成随机高度
    h = np.random.uniform(0, v_length, num_points)

    # 生成随机角度
    theta = np.random.uniform(0, 2 * np.pi, num_points)

    # 生成随机半径
    r_random = np.random.uniform(0, r, num_points)

    # 计算局部坐标系中的点
    x = r_random * np.cos(theta)
    y = r_random * np.sin(theta)
    z = h

    local_points = np.vstack((x, y, z))

    alpha1 = m.acos(v_unit[2])
    alpha2 = m.atan2(v_unit[1], v_unit[0])

    R = rotz(-alpha2) @ roty(-alpha1)

    global_points = (R @ local_points).T + a

    return global_points

    # # 构建局部坐标系到全局坐标系的旋转矩阵
    # # 假设局部坐标系的z轴与v_unit对齐
    # # 这里我们使用一个简单的旋转矩阵，假设v_unit与z轴的夹角不大
    # # 对于更一般的情况，可以使用更复杂的旋转矩阵计算方法
    # # 这里我们假设v_unit与z轴的夹角不大，直接使用v_unit作为新的z轴
    # # 并且假设x轴和y轴与v_unit垂直
    # # 这里我们使用一个简单的正交化方法
    # # 选择一个与v_unit不共线的向量
    # if np.allclose(v_unit, [0, 0, 1]):
    #     x_axis = np.array([1, 0, 0])
    # else:
    #     x_axis = np.array([1, 0, 0])
    #     x_axis = x_axis - np.dot(x_axis, v_unit) * v_unit
    #     x_axis = x_axis / np.linalg.norm(x_axis)
    #
    # y_axis = np.cross(v_unit, x_axis)
    #
    # # 构建旋转矩阵
    # R = np.vstack((x_axis, y_axis, v_unit)).T
    #
    # # 将局部坐标系中的点转换到全局坐标系
    # local_points = np.vstack((x, y, z)).T
    # global_points = np.dot(local_points, R) + a
    #
    # return global_points
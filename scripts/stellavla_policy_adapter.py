"""Released StellaVLA state/gripper conventions without its CLI-only dependencies.

Adapted from StellEdge-AI/StellaVLA e5634b3, eval_vla_arena.py (MIT).
Parity against those exact upstream function bodies is tested on allocated CPU.
"""
import math
import numpy as np


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _binarize_gripper_open(open_val):
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    return np.asarray([1.0 - 2.0 * (v < 0.5)], dtype=np.float32)

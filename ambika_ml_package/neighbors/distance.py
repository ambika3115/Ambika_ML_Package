import numpy as np

def city_block(a, b):
    return np.sum(np.abs(a - b))
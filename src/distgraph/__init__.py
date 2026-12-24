"""Combiner des distributions de probabilité, en blocs ou en Python."""
from .engine import (RV, complex_normal, complex_normal_vector, constant,
                     constant_modulus, detect, discrete, exponential, from_scipy, gamma, given, kth_largest,
                     kth_smallest, maximum, minimum, mixture, normal, normal_vector, prob, product,
                     sample, threshold, total, uniform, where)
from .graph import Graph
from .matrices import load_matrix
from .variables import variable


def die(sides=6):
    """Dé équilibré à `sides` faces."""
    return discrete(range(1, sides + 1))


__all__ = ["RV", "Graph", "complex_normal", "complex_normal_vector", "constant", "constant_modulus", "detect", "die", "discrete", "exponential",
           "from_scipy", "gamma", "given", "kth_largest", "kth_smallest", "load_matrix", "maximum", "minimum", "mixture",
           "normal", "normal_vector", "prob", "product", "sample", "threshold", "total", "uniform", "variable", "where"]

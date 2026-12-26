"""Combiner des distributions de probabilité, en blocs ou en Python."""
from .engine import (RV, complex_normal, complex_normal_vector, constant,
                     constant_modulus, dependence, detect, discrete, exponential, from_scipy, gamma, given, k_law, kth_largest,
                     kth_smallest, law_distance, likely_first, maximum, minimum, mixture, nakagami, normal, normal_vector, prob, product, quantile_match,
                     rayleigh, rice, roc_area,
                     sample, student, test_power, threshold, total, uniform, weibull, where)
from .graph import Graph
from .matrices import load_matrix
from .variables import variable


def die(sides=6):
    """Dé équilibré à `sides` faces."""
    return discrete(range(1, sides + 1))


__all__ = ["RV", "Graph", "complex_normal", "complex_normal_vector", "constant", "constant_modulus", "dependence", "detect", "die", "discrete", "exponential",
           "from_scipy", "gamma", "given", "k_law", "kth_largest", "kth_smallest", "law_distance", "likely_first", "load_matrix", "maximum", "minimum", "mixture",
           "nakagami", "normal", "normal_vector", "prob", "product", "quantile_match", "rayleigh", "rice", "roc_area", "sample", "student", "test_power", "threshold",
           "total", "uniform", "variable", "weibull", "where"]

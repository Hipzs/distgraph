"""Combiner des distributions de probabilité, en blocs ou en Python."""
from .engine import (RV, complex_normal, constant, discrete, exponential, from_scipy, gamma, kth_largest,
                     kth_smallest, maximum, minimum, mixture, normal, prob, product, sample, total,
                     where)
from .graph import Graph


def die(sides=6):
    """Dé équilibré à `sides` faces."""
    return discrete(range(1, sides + 1))


__all__ = ["RV", "Graph", "complex_normal", "constant", "die", "discrete", "exponential",
           "from_scipy", "gamma", "kth_largest", "kth_smallest", "maximum", "minimum", "mixture",
           "normal", "prob", "product", "sample", "total", "where"]

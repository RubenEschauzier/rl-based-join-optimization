"""src.pipeline.evaluate.ours: the counts of the stored index come from the query's own patterns."""
import numpy as np
import pytest

from src.pipeline.evaluate.ours import PatternCounts


def test_pattern_counts():
    c = PatternCounts(10)
    c.add(5, 3, -1, 70)                  # 5 p3 ?x
    c.add(-1, 3, 5, 8)                   # ?x p3 5
    c.add(6, 2, 7, 1)                    # two constants: says nothing about either one
    c.add(6, 2, -2, 1)                   # nor does a constant outside the graph
    c.add(6, -1, -1, 9)                  # variable predicate
    assert c(np.array([5, 5]), np.array([3, 13])).tolist() == [70, 8]
    with pytest.raises(KeyError, match="two constants"):
        c(np.array([6]), np.array([2]))

"""Verify the two n=4 examples: line-optimal and star-optimal weights."""

from gbt.report import describe

print("Example 1 (line). Weights x 1/12.")
describe([2, 3, 3, 2], denom=12, show_all=True)
print()
print("Example 2 (star). Weights x 1/6.")
describe([1, 3, 1, 1], denom=6, show_all=True)

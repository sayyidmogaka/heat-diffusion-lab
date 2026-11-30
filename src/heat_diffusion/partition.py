"""Uneven row decomposition; physical boundary rows are not owned unknowns."""


def row_partition(n, size, rank):
    if not 1 <= size <= n-2 or not 0 <= rank < size:
        raise ValueError("need 1 <= ranks <= interior rows, and a valid rank")
    base, remainder = divmod(n-2, size)
    count = base + int(rank < remainder)
    start = 1 + rank*base + min(rank, remainder)
    return start, start+count

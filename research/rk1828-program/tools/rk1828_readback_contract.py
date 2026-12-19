"""Assess three ordered snapshots against explicit reference regions.

Only the final two reads can qualify, and they must agree over the whole arena.
Reference coverage is reported separately: stability is not correctness, and
this assessment does not certify the caller's reference or absence of writes.
"""
import numpy as np


def assess(reads, regions):
    if len(reads) != 3:
        raise ValueError('requires exactly three ordered readbacks')
    if any(not isinstance(data, np.ndarray) or data.ndim != 1 or data.dtype.kind != 'u' or data.dtype.itemsize != 2 for data in reads):
        raise ValueError('readbacks must be flat uint16 bit patterns')
    if not reads[0].size or any(data.shape != reads[0].shape for data in reads):
        raise ValueError('readbacks must have the same complete nonempty shape')
    if not regions:
        raise ValueError('independent reference regions are required')
    coverage = np.zeros(reads[0].size, dtype=bool)
    qualified_regions = []
    for region in regions:
        start, expected = region['start_byte'], region['expected']
        if type(start) is not int or start < 0 or start % 2:
            raise ValueError('reference byte offset must be a nonnegative halfword boundary')
        if not isinstance(expected, np.ndarray) or expected.ndim != 1 or expected.dtype.kind != 'u' or expected.dtype.itemsize != 2 or not expected.size:
            raise ValueError('references must be complete flat uint16 bit patterns')
        begin, end = start // 2, start // 2 + expected.size
        if end > reads[0].size or np.any(coverage[begin:end]):
            raise ValueError('reference spans overlap or exceed the readback')
        coverage[begin:end] = True
        qualified_regions.append((region['name'], begin, end, expected))
    reports = []
    for index, actual in enumerate(reads):
        counts = {name: int(np.count_nonzero(actual[begin:end] != expected))
                  for name, begin, end, expected in qualified_regions}
        reports.append({'read_index': index, 'wrong_words': sum(counts.values()), 'region_wrong_words': counts})
    stable = bool(np.array_equal(reads[1], reads[2]))
    return {'passed': stable and reports[1]['wrong_words'] == reports[2]['wrong_words'] == 0,
            'final_two_identical': stable, 'reference_bytes': int(coverage.sum()) * 2,
            'arena_bytes': int(reads[0].size) * 2, 'full_reference_coverage': bool(coverage.all()),
            'first_read_matches_reference': reports[0]['wrong_words'] == 0, 'reads': reports,
            'scope': 'ordered snapshot/reference agreement, not a universal memory or no-write guarantee'}

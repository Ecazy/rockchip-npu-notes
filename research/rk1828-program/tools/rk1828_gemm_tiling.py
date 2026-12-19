"""Empirical FP16 compiler row-tiling policy; physical SRAM sizes are unproven.

The observed input budget is (6-ceil(K/1024))*32768 FP16 elements for
16-aligned K through 5120. A chosen tile may be smaller than the compiler maximum.
This policy does not certify other precisions, K splitting, or descriptor families.
"""


def max_rows(inner):
    if not isinstance(inner, int) or inner <= 0 or inner % 16 or inner > 5120:
        raise ValueError('requires 16-aligned K in [16,5120]')
    banks = (inner + 1023) // 1024
    return ((6 - banks) * 32768) // inner


def row_tiles(rows, inner, alignment=1):
    if not isinstance(rows, int) or rows <= 0:
        raise ValueError('row count must be a positive integer')
    if not isinstance(alignment, int) or alignment <= 0:
        raise ValueError('alignment must be a positive integer')
    limit = max_rows(inner)
    if rows <= limit:
        return [rows]
    block = (limit // alignment) * alignment
    if not block:
        raise ValueError('alignment exceeds the row budget')
    complete, tail = divmod(rows, block)
    return [block] * complete + ([tail] if tail else [])

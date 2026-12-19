"""Layout formulas measured on device (CLAIMS C-1674/C-1675/C-1685/C-1693).

Every entry is a closed form derived from single-point probes; the tests pin the
measured samples so a later change cannot silently break the model.
"""

PANEL = 4480          # io panel stride, in elements (280 rows x 16 columns)
PADDED = 4608         # padded panel stride (288 rows x 16 columns)
PANELS = 36           # 576 columns / 16
ROWS, COLS = 280, 576


def io_pos(r, c):
    """Position of element (r, c) inside the io buffer (panel layout)."""
    return (c // 16) * PANEL + r * 16 + (c % 16)


def pack1_pos(r, c):
    """Position after one pack segment: 16x16 tile transpose, tiles row-block major."""
    return ((r // 16) * PANELS + (c // 16)) * 256 + (c % 16) * 16 + (r % 16)


def three_pack_pos(r, c):
    """Position after the vendor three-pack chain (C-1684): padded panel layout."""
    f = pack1_pos(r, c)
    tile, rem = divmod(f, 256)
    col16, row16 = divmod(rem, 16)
    rb, p = divmod(tile, PANELS)
    return p * PADDED + (rb * 16 + row16) * 16 + col16


def compact_padded_pos(position):
    """Map the measured segment-4 input to its compact FP16 output (C-1709).

    This is the fourth, non-transposing submission after the three pack stages.
    Padding has no corresponding logical output element.
    """
    if not isinstance(position, int) or not 0 <= position < PANELS * PADDED:
        raise ValueError('position outside the padded input buffer')
    panel, within = divmod(position, PADDED)
    if within >= PANEL:
        raise ValueError('padding has no compact output position')
    return panel * PANEL + within


def gemm_output_row(r, c):
    """Unbounded output row the GEMM assigns to input element (r, c) (C-1685)."""
    return r + 8 * (c // 16)


def gemm_output_pos(r, c, j):
    """Buffer position written for input (r, c) and output column j (C-1695).

    The panel comes from the OUTPUT column j and the row is unbounded: once
    r + 8*(c//16) reaches 280 the write spills into the following panel, which is
    why (0,16) lands at 128 (panel 0, row 8) and (279,16) lands at 9072 for j in
    panel 1.  Residuals remain for multi-panel writes (C-1695).
    """
    row = gemm_output_row(r, c)
    return (j // 16) * PANEL + row * 16 + (j % 16)


def gemm_read_pos(i, c):
    """Position the GEMM reads for matrix element (i, c) - note the 4480 stride.

    The three-pack chain writes with a 4608 stride while the GEMM reads with 4480;
    that mismatch is what produced the per-panel 8-row shift and the +16 column
    offsets (C-1707).
    """
    return (c // 16) * PANEL + i * 16 + (c % 16)


def predict_gemm(x, weight):
    """Reproduce the authored read->pack->GEMM flow: returns (rows, cols) output.

    x is (280, 576); weight is (576, 576).  Verified exactly against three device
    runs (k=1, k=2, k=4 - all zero mismatching elements), see C-1707.
    """
    import numpy as _np
    size = 166000
    buf = _np.zeros(size, dtype=_np.float32)
    for r in range(ROWS):
        for c in range(COLS):
            if x[r, c]:
                buf[three_pack_pos(r, c)] += x[r, c]
    X = _np.zeros((ROWS, COLS), dtype=_np.float32)
    for i in range(ROWS):
        for c in range(COLS):
            X[i, c] = buf[gemm_read_pos(i, c)]
    return X @ weight

#!/usr/bin/env python3
"""Pack a float weight matrix into the vendor's rknn3 weight layout.

Derived from a white-box probe (CLAIMS C-1494): compile a MatMul whose weight is the
row index and read back the produced .weight file.

Layout
  for j0 in range(0, N, 16):          # column tile, outer
      for i0 in range(0, K, 32):      # row tile, inner
          emit W[i0:i0+32, j0:j0+16].T.reshape(-1)   # column-major inside the block

Evidence: a 576x576 matrix reconstructed this way matches the probe file's data region
exactly (offset 512 bytes, 331,776 halves).
"""
import numpy as np

COL_TILE = 16
ROW_TILE = 32


def pack_matrix(w, col_tile=COL_TILE, row_tile=ROW_TILE):
    w = np.asarray(w)
    K, N = w.shape
    assert K % row_tile == 0 and N % col_tile == 0, (K, N)
    h = w.astype(np.float16)
    out = []
    for j0 in range(0, N, col_tile):
        for i0 in range(0, K, row_tile):
            out.append(h[i0:i0 + row_tile, j0:j0 + col_tile].T.reshape(-1))
    return np.concatenate(out)


def unpack_matrix(flat, K, N, col_tile=COL_TILE, row_tile=ROW_TILE):
    a = np.asarray(flat, dtype=np.float16)
    w = np.zeros((K, N), dtype=np.float16)
    p = 0
    for j0 in range(0, N, col_tile):
        for i0 in range(0, K, row_tile):
            blk = a[p:p + row_tile * col_tile].reshape(col_tile, row_tile).T
            w[i0:i0 + row_tile, j0:j0 + col_tile] = blk
            p += row_tile * col_tile
    return w


def pack_act(a, col_tile=16):
    """Activation-style packing used for cos/sin (CLAIMS C-1504): column tiles of 16,
    rows in order inside each tile, no row sub-tiling."""
    a = np.asarray(a).astype(np.float16)
    K, N = a.shape
    return np.concatenate([a[:, j0:j0 + col_tile].reshape(-1)
                           for j0 in range(0, N, col_tile)])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = np.load(a.npy)
    pack_matrix(w).tofile(a.out)
    print("wrote", a.out, w.shape)


if __name__ == "__main__":
    main()

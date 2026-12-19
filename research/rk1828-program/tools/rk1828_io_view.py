"""Readback convention for composed conv -> elementwise programs (C-688).

A composed program that feeds a conv output into an elementwise instance runs as

    device_output_flat == conv_readback_flat * to_blocked(b)

so the host must view the result through to_planar().  Validated bit-exactly against the
device (C-688, max|d| = 0), after ten rounds of failures that were purely this convention.
"""
from __future__ import annotations

import numpy as np

CHANNELS_PER_BLOCK = 16


def to_blocked(mat: np.ndarray) -> np.ndarray:
    """[channel, token] -> flat order [block][token][channel-in-block] (the device layout)."""
    mat = np.asarray(mat)
    channels, tokens = mat.shape
    if channels % CHANNELS_PER_BLOCK:
        raise ValueError("channels must be a multiple of %d" % CHANNELS_PER_BLOCK)
    blocks = channels // CHANNELS_PER_BLOCK
    return mat.reshape(blocks, CHANNELS_PER_BLOCK, tokens).transpose(0, 2, 1).reshape(-1)


def to_planar(flat: np.ndarray, channels: int, tokens: int) -> np.ndarray:
    """Inverse of to_blocked: flat device order -> [channel, token]."""
    flat = np.asarray(flat)
    blocks = channels // CHANNELS_PER_BLOCK
    if flat.size != channels * tokens:
        raise ValueError("flat size %d != %d x %d" % (flat.size, channels, tokens))
    return flat.reshape(blocks, tokens, CHANNELS_PER_BLOCK).transpose(0, 2, 1).reshape(channels, tokens)


def compose_expect(conv_readback: np.ndarray, factor: np.ndarray, op: str = "mul") -> np.ndarray:
    """Expected host-visible output of conv -> elementwise(factor) for op in {mul, add}."""
    conv_readback = np.asarray(conv_readback)
    channels, tokens = np.asarray(factor).shape
    conv = np.float16(conv_readback).astype(np.float32)
    other = to_blocked(np.float16(factor).astype(np.float32))
    flat = conv.reshape(-1)
    if op == "mul":
        combined = flat * other
    elif op == "add":
        combined = flat + other
    else:
        raise ValueError("unsupported op %r" % (op,))
    combined = np.float16(combined).astype(np.float32)   # the device computes in fp16
    return to_planar(combined, channels, tokens)

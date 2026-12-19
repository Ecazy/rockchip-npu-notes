"""Fixed Layer-0 physical attention layout candidates and CPU references.

The logical score axes in ONNX are key/query. Hardware storage is queried as
query rows and 288 key columns, with 16-column panels per head. Qualification
of these mappings is recorded separately from the pure conversion functions.
"""
import numpy as np

from rk1828_weight_pack import pack_act, pack_matrix


TOKENS, HEADS, DIMENSION, PADDED = 280, 9, 64, 288
HEAD_BYTES = TOKENS * DIMENSION * 2
SCORE_HEAD_BYTES = TOKENS * PADDED * 2
PADDED_HEAD_BYTES = PADDED * DIMENSION * 2


def raw_words(raw, count):
    if not isinstance(raw, np.ndarray) or raw.ndim != 1 or raw.dtype.kind != 'u' or raw.dtype.itemsize != 2 or raw.size != count:
        raise ValueError('requires an exact flat uint16 physical tensor')
    return raw


def native_heads(raw):
    raw_words(raw, HEADS * TOKENS * DIMENSION)
    return raw.view(np.float16).astype(np.float32).reshape(HEADS, DIMENSION // 16, TOKENS, 16).transpose(0, 2, 1, 3).reshape(HEADS, TOKENS, DIMENSION)


def padded_scores(raw):
    raw_words(raw, HEADS * TOKENS * PADDED)
    return raw.view(np.float16).astype(np.float32).reshape(HEADS, PADDED // 16, TOKENS, 16).transpose(0, 2, 1, 3).reshape(HEADS, TOKENS, PADDED)


def scores(raw):
    return padded_scores(raw)[:, :, :TOKENS]


def key_weight_bits(native):
    heads = native_heads(native)
    result = []
    for head in heads:
        padded = np.zeros((DIMENSION, PADDED), dtype=np.float32)
        padded[:, :TOKENS] = head.T
        result.append(pack_matrix(padded).view(np.uint16))
    return np.concatenate(result)


def value_pad_bits(native):
    heads = native_heads(native)
    result = []
    for head in heads:
        padded = np.zeros((PADDED, DIMENSION), dtype=np.float32)
        padded[:TOKENS] = head
        result.append(pack_act(padded).view(np.uint16))
    return np.concatenate(result)


def softmax_reference(score):
    if score.shape != (HEADS, TOKENS, TOKENS) or not np.isfinite(score).all():
        raise ValueError('requires complete finite query/key score matrices')
    shifted = score.astype(np.float64) - np.max(score, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=-1, keepdims=True)


def affine_exp_bits(shifted, bias_word, slope_half):
    values = np.asarray(shifted, dtype=np.float32)
    if not np.isfinite(values).all() or np.any(values > 0) or np.any(values < -65504):
        raise ValueError('bit-affine exp reference is restricted to finite shifted FP16 logits in [-65504,0]')
    if not np.array_equal(values, values.astype(np.float16).astype(np.float32)):
        raise ValueError('bit-affine exp requires the actual rounded FP16 subtraction output')
    if type(bias_word) is not int or not 0 <= bias_word < 1 << 32 or type(slope_half) is not int or not 0 <= slope_half < 1 << 16:
        raise ValueError('coefficient encodings must be raw uint32/uint16 words')
    bias = np.array([bias_word], dtype='<u4').view('<f4')[0]
    slope = np.array([slope_half], dtype='<u2').view('<f2').astype(np.float32)[0]
    if not np.isfinite(bias) or not np.isfinite(slope) or slope <= 0:
        raise ValueError('coefficients must be finite with positive slope')
    affine = values * slope + bias
    return np.clip(np.rint(affine), 0, 65535).astype(np.uint16)


def affine_softmax_reference(score, bias_word, slope_half):
    if score.shape != (HEADS, TOKENS, PADDED) or not np.isfinite(score).all():
        raise ValueError('requires complete finite padded query/key scores')
    shifted = (score - np.max(score, axis=-1, keepdims=True)).astype(np.float16).astype(np.float32)
    numerator = affine_exp_bits(shifted, bias_word, slope_half).view(np.float16).astype(np.float64)
    if not np.isfinite(numerator).all() or np.any(numerator < 0) or np.any(np.sum(numerator, axis=-1) <= 0):
        raise ValueError('decoded exp coefficients do not define a finite positive normalization')
    return numerator / np.sum(numerator, axis=-1, keepdims=True)

#!/usr/bin/env python3
"""Generate a submission's RDMA descriptor group from its DPU descriptor group.

The RDMA group of a submission is a function of the DPU group of the *same* submission:
words 0..3 select the transfer kind, and every payload word is a constant of its encoding
family, a one-word expression over the DPU words, or a negative product of two geometry
components.  The rule table is derived offline by
results/2026-12-11-generator-gap/derive_rules.py and verified against the frozen plan by
tests/test_desc_rules.py.

One word of one family has no rule: it is reported as unknown instead of guessed.
"""
import json
import os

MASK = 0xFFFFFFFF
SELECTOR = 4
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rk1828_desc_rules.json")


class UnknownField(KeyError):
    """Raised when a payload word has no rule; the caller must treat it as not understood."""


def _part(words, j, kind):
    value = words[j] & MASK
    if kind == "w":
        return value
    if kind == "w1":
        return (value + 1) & MASK
    if kind == "lo":
        return value & 0xFFFF
    if kind == "lo1":
        return (value & 0xFFFF) + 1
    if kind == "hi":
        return (value >> 16) & 0xFFFF
    return ((value >> 16) & 0xFFFF) + 1


def _single(words, j, op):
    value = words[j] & MASK
    lo = value & 0xFFFF
    hi = (value >> 16) & 0xFFFF
    return {"id": value, "m1": (value - 1) & MASK, "p1": (value + 1) & MASK,
            "lo": lo, "hi": hi, "lo_m1": (lo - 1) & MASK, "hi_m1": (hi - 1) & MASK,
            "lo_hi": (lo - hi) & MASK, "twice_p1": (2 * value + 1) & MASK,
            "lo_p1_div8_m1": ((lo + 1) // 8 - 1) & MASK}[op]


def family_key(dpu_words, selector):
    return "%x:%x:%s" % (dpu_words[0], dpu_words[4] & 0xFFFF,
                         ",".join("%x" % value for value in selector))


def families():
    return json.load(open(TABLE))


def generate(dpu_words, selector, table=None):
    """Return the 28 RDMA words, or raise UnknownField naming the word with no rule."""
    table = table or families()
    key = family_key(dpu_words, selector)
    if key not in table:
        raise UnknownField("no rule family for %s" % key)
    words = list(selector)
    for index in range(SELECTOR, 28):
        rule = table[key]["rules"][str(index)]
        if rule.get("unknown"):
            raise UnknownField("%s word %d" % (key, index))
        if "c" in rule:
            words.append(rule["c"] & MASK)
        elif "w" in rule:
            j, op = rule["w"]
            words.append(_single(dpu_words, j, op))
        else:
            j, kind, k, kind2, divisor = rule["p"]
            product = _part(dpu_words, j, kind) * _part(dpu_words, k, kind2)
            words.append((-(product) // divisor) & MASK)
    return words


def container_fields(table=None):
    """List the (family, word) slots whose value is a property of the container, not geometry."""
    table = table or families()
    return [(key, int(word)) for key in sorted(table)
            for word, rule in sorted(table[key]["rules"].items(), key=lambda kv: int(kv[0]))
            if rule.get("class") == "container"]


def generate_partial(dpu_words, selector, table=None, container_values=None, use_defaults=True):
    """Like generate(), but a word with no rule is returned as None instead of raising.

    A word classified as "container" is a per-container parameter: with use_defaults it falls
    back to the value measured in the container the table came from, otherwise it is reported
    as missing unless container_values supplies it (keyed by (family, word)).
    """
    table = table or families()
    container_values = container_values or {}
    key = family_key(dpu_words, selector)
    if key not in table:
        raise UnknownField("no rule family for %s" % key)
    words = list(selector)
    missing = []
    for index in range(SELECTOR, 28):
        rule = table[key]["rules"][str(index)]
        if rule.get("unknown"):
            words.append(None)
            missing.append(index)
        elif rule.get("class") == "container" and not use_defaults:
            supplied = container_values.get((key, index))
            if supplied is None:
                words.append(None)
                missing.append(index)
            else:
                words.append(supplied & MASK)
        elif "c" in rule:
            words.append(rule["c"] & MASK)
        elif "w" in rule:
            j, op = rule["w"]
            words.append(_single(dpu_words, j, op))
        else:
            j, kind, k, kind2, divisor = rule["p"]
            product = _part(dpu_words, j, kind) * _part(dpu_words, k, kind2)
            words.append((-(product) // divisor) & MASK)
    return words, missing


def unknowns(table=None):
    """List the (family, word) pairs that have no rule."""
    table = table or families()
    return [(key, int(word)) for key in sorted(table)
            for word, rule in sorted(table[key]["rules"].items(), key=lambda kv: int(kv[0]))
            if rule.get("unknown")]

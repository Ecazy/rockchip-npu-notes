#!/usr/bin/env python3
"""Predict the DPU segment-class sequence of an elementwise-only ONNX graph.

Derived from white-box compiles with rknn3-toolkit 1.1.0 (see CLAIMS C-1453/C-1454/C-1456).
Scope: graphs whose ops are all elementwise (Add/Mul/Sub/Div); mixed graphs with MatMul are
recorded in results/.../block-patterns.json but not yet generated here.
"""
CLS = {'Add': '2215', 'Mul': '2215', 'Sub': '2211', 'Div': '2211'}
ELT = set(CLS)


def predict(n_in, ops, consumes):
    """consumes[i] = 1 if op i takes a graph input as an operand (not only the intermediate)."""
    if any(op not in ELT for op in ops):
        return None
    seq = ['2215', '4411']
    if n_in > 1:
        seq += ['2215', '4411']
    region = [CLS[op] for op, c in zip(ops, consumes) if c]
    if n_in == 1 and len(region) == 1 and len(ops) > 1 and not any(consumes[1:]):
        region = ['2211']
    return seq + region + ['4411', '2211', '2211', '2211', 'tail']


def main():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-in", type=int, required=True)
    ap.add_argument("--ops", required=True, help="comma separated, e.g. Add,Mul")
    ap.add_argument("--consumes", required=True, help="comma separated 0/1 per op")
    a = ap.parse_args()
    print(json.dumps(predict(a.n_in, a.ops.split(","), [int(x) for x in a.consumes.split(",")])))


if __name__ == "__main__":
    main()

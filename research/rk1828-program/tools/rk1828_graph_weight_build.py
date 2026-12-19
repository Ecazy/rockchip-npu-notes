"""Build admitted Layer-0 weights through semantic graph roles, not tensor names.

This is a graph-to-weight component. It does not bind kernels or emit a hardware
execution plan; changing unsupported in-command attributes fails closed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from rk1828_layer0_graph_ir import build_ir
from rk1828_weight_build import build_header, build_payload


def canonical_initializers(model):
    ir = build_ir(model)
    if not ir['target_profile_compatible']:
        raise ValueError('graph attributes are outside the admitted Layer-0 weight/profile interface')
    source = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    values = {role: source[name] for role, name in ir['constant_roles'].items()}
    maximum = np.finfo(np.float16).max
    for role, value in values.items():
        if not np.isfinite(value).all() or np.max(np.abs(value)) > maximum:
            raise ValueError('initializer %s is outside finite FP16 storage domain' % role)
    return values, ir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--json')
    parser.add_argument('--reference')
    arguments = parser.parse_args()
    path = Path(arguments.onnx)
    values, ir = canonical_initializers(onnx.load(path))
    payload = build_payload(values)
    blob = build_header(len(payload)) + payload
    if arguments.reference and blob != Path(arguments.reference).read_bytes():
        raise SystemExit('graph-derived weight does not match reference; nothing written')
    Path(arguments.out).write_bytes(blob)
    record = {'source_onnx_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'weight_sha256': hashlib.sha256(blob).hexdigest(), 'weight_bytes': len(blob),
              'constant_roles': ir['constant_roles'], 'graph_nodes_covered': len(ir['covered_graph_nodes']),
              'hardware_plan_emitted': False, 'arbitrary_weight_numerical_admission': False}
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()

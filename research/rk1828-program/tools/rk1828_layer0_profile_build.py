"""Offline trial build of layer0 WITH profile_mode (no device access).

Purpose: decide whether a profile-capable container can be produced locally, so
that rknn3_profile_ops / rknn3_dump_features (both layer-by-layer, see C-1035)
can ever be used on this model.  Nothing here touches the NPU.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / 'tools'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--profile-mode', action='store_true', default=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import rk1828_onboard as onboard
    home = onboard.ensure_home()
    from rknn.api import RKNN
    rec = {'home': home, 'onnx': a.onnx, 'onnx_sha256': onboard.sha256_file(a.onnx),
           'profile_mode': bool(a.profile_mode), 'python': sys.executable,
           'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
    t0 = time.time()
    try:
        r = RKNN(verbose=False)
        cfg = dict(mean_values=None, std_values=None, target_platform='rk1820',
                   quantized_algorithm='normal')
        if a.profile_mode:
            cfg['profile_mode'] = True
        ret = r.config(**cfg)
        rec['config_ret'] = int(ret)
        rec['config_kwargs'] = sorted(cfg)
        if ret != 0:
            raise SystemExit('config returned %d' % ret)
        if r.load_onnx(model=a.onnx) != 0:
            raise SystemExit('load_onnx failed')
        if r.build(do_quantization=False, dataset=None) != 0:
            raise SystemExit('build failed')
        prefix = str(out / 'model_profile')
        if r.export_rknn(prefix + '.rknn') != 0:
            raise SystemExit('export_rknn failed')
        rec['rknn_bytes'] = os.path.getsize(prefix + '.rknn')
        rec['weight_bytes'] = os.path.getsize(prefix + '.weight')
        rec['rknn_sha256'] = onboard.sha256_file(prefix + '.rknn')
        rec.update({'ok': True})
    except BaseException as e:
        rec.update({'ok': False, 'error': '%s: %s' % (type(e).__name__, e),
                    'traceback': traceback.format_exc()[-1500:]})
    rec['wall_s'] = round(time.time() - t0, 1)
    (out / 'build_profile.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != 'traceback'}, indent=1)[:1500])
    return 0 if rec.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())
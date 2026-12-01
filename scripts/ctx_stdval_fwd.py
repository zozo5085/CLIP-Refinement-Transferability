
import os
import sys

_CPU = "--cpu_smoke" in sys.argv
if _CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import hashlib
import json
import platform
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_paths

RT = pkg_paths.reclippp_root()
EXIT_COUNT, EXIT_INPUT, EXIT_NOCUDA, EXIT_REFUSE = 4, 6, 7, 13


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_ids(p):
    with open(p, "r", encoding="ascii") as f:
        return f.read().split()


def load_pkg_cfg(path):
    import yaml
    with open(path, "r") as f:
        y = yaml.load(f, Loader=yaml.FullLoader)
    vl = y.pop("VAL_LIST", None)
    y.pop("RUN", None)
    return y, vl


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--list_sha256", required=True)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--sidecar", default=None)
    ap.add_argument("--cpu_smoke", action="store_true")
    ap.add_argument("--save_dir", default=None)
    a, rest = ap.parse_known_args()
    if any(t == "--limit" or t.startswith("--limit=") for t in rest):
        print("[ctx_stdval_fwd] REFUSE: --limit is not allowed (use --subset)")
        return EXIT_REFUSE
    t0 = time.time()
    cfg_path = pkg_paths.render_config(os.path.abspath(a.cfg))
    y, val_list = load_pkg_cfg(cfg_path)
    if not val_list or not os.path.isfile(val_list):
        print(f"[ctx_stdval_fwd] INPUT GATE: VAL_LIST missing or not a file: {val_list}")
        return EXIT_INPUT
    if sha256(val_list) != a.list_sha256.lower():
        print(f"[ctx_stdval_fwd] INPUT GATE: sha256({val_list}) != {a.list_sha256}")
        return EXIT_INPUT
    ids = read_ids(val_list)
    if len(set(ids)) != len(ids):
        print("[ctx_stdval_fwd] INPUT GATE: duplicate ids in VAL_LIST")
        return EXIT_INPUT
    if a.subset:
        sub = read_ids(a.subset)
        missing = [i for i in sub if i not in set(ids)]
        if missing or len(set(sub)) != len(sub):
            print(f"[ctx_stdval_fwd] INPUT GATE: subset ids not in VAL_LIST / duplicated: {missing[:3]}")
            return EXIT_INPUT
        keep = set(sub)
        ids = [i for i in ids if i in keep]
    ds = y["DATASET"]
    if ds["NAME"] != "context":
        print(f"[ctx_stdval_fwd] INPUT GATE: DATASET.NAME {ds['NAME']} != context")
        return EXIT_INPUT
    root = ds["DATAROOT"]
    miss = [i for i in ids if not (os.path.isfile(root + "JPEGImages/" + i + ".jpg")
                                   and os.path.isfile(root + "SegmentationClassContext/" + i + ".png"))]
    if miss:
        print(f"[ctx_stdval_fwd] INPUT GATE: {len(miss)} ids without JPEG or GT PNG, first {miss[:3]}")
        return EXIT_INPUT
    save_dir = a.save_dir if a.save_dir else y["SAVE_DIR"]
    if not save_dir.endswith(("/", "\\")):
        save_dir += "/"
    if os.path.isdir(save_dir) and any(n.endswith(".pt") for n in os.listdir(save_dir)):
        print(f"[ctx_stdval_fwd] REFUSE: save dir already holds .pt files: {save_dir}")
        return EXIT_REFUSE

    import torch
    if _CPU:
        _orig_load = torch.load

        def _cpu_load(*x, **kw):
            kw.setdefault("map_location", "cpu")
            return _orig_load(*x, **kw)
        torch.load = _cpu_load
        assert not torch.cuda.is_available(), "GPU must be hidden for the CPU smoke"
    elif not torch.cuda.is_available():
        print("[ctx_stdval_fwd] NO CUDA: refusing to run the GPU job on CPU (exit 7)")
        return EXIT_NOCUDA

    os.chdir(RT)
    if RT not in sys.path:
        sys.path.insert(0, RT)
    import config.configs as C
    from easydict import EasyDict as edict
    import tools.test_tta as tt

    def cfg_from_file_pkg(filename):
        y2, _ = load_pkg_cfg(filename)
        C.merge_a_to_b(edict(y2), C.cfg)
        return C.cfg

    orig_rfl = tt.read_file_list

    def read_file_list_pkg(cfg):
        tr_f, va_f, tr_i, tr_l, va_i, va_l, out, pseudo = orig_rfl(cfg)
        r = cfg.DATASET.DATAROOT
        va_f = list(ids)
        va_i = [(r + 'JPEGImages/' + i + '.jpg') for i in va_f]
        va_l = [(r + 'SegmentationClassContext/' + i + '.png') for i in va_f]
        out = [(cfg.SAVE_DIR + i + '.pt') for i in va_f]
        print(f"[ctx_stdval_fwd] list substituted: {len(va_f)} ids from {val_list} (subset={a.subset}); "
              f"first3={va_f[:3]}; SAVE_DIR={cfg.SAVE_DIR}")
        return tr_f, va_f, tr_i, tr_l, va_i, va_l, out, pseudo

    tt.cfg_from_file = cfg_from_file_pkg
    tt.read_file_list = read_file_list_pkg
    extra = []
    if _CPU:
        _orig_build = tt.build_model

        def _cpu_build(model_cls, cfg, clip_model, rank, text_weight):
            return _orig_build(model_cls, cfg, clip_model, "cpu", text_weight)
        tt.build_model = _cpu_build
        extra = ["--nonstrict"]
    passthrough = ["--cfg", cfg_path] + (["--save_dir", a.save_dir] if a.save_dir else []) + rest + extra
    sys.argv = [tt.__file__] + passthrough
    print(f"[ctx_stdval_fwd] delegating to {tt.__file__} argv={passthrough}", flush=True)
    tt.test()

    n_pt = sum(1 for i in ids if os.path.isfile(save_dir + i + ".pt"))
    n_all = sum(1 for n in os.listdir(save_dir) if n.endswith(".pt"))
    rc = 0 if (n_pt == len(ids) and n_all == len(ids)) else EXIT_COUNT
    side = {"token": "CTX_STDVAL_20261107", "label": "SMOKE ONLY -- NOT A SCIENTIFIC RESULT" if _CPU else "GPU forward",
            "argv": sys.argv, "cfg": cfg_path, "cfg_sha256": sha256(cfg_path), "val_list": val_list,
            "val_list_sha256": sha256(val_list), "subset": a.subset, "n_ids": len(ids), "save_dir": save_dir,
            "n_pt_listed": n_pt, "n_pt_in_dir": n_all, "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "host": platform.node(), "seconds": round(time.time() - t0, 1), "exit": rc,
            "test_tta_console_miou_note": "the mIoU test_tta prints is alpha-order vs H1 GT (no remap): NOT a result"}
    if a.sidecar:
        os.makedirs(os.path.dirname(os.path.abspath(a.sidecar)), exist_ok=True)
        with open(a.sidecar, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(side, fh, indent=1)
    print(f"[ctx_stdval_fwd] saved {n_pt}/{len(ids)} listed .pt ({n_all} in dir) in {side['seconds']} s (exit {rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())

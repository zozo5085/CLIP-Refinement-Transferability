"""Thin wrapper around tools/test_tta.py of the patched upstream checkout (RECLIPPP_ROOT; test_tta.py is never modified by this wrapper).

Why it exists: utils/preprocess.py read_file_list (lines 368-397) hard-codes the VOC evaluation
list to ImageSets/Segmentation/val.txt, and Cityscapes labels to val.txt column 2 (gtCoarse).
This wrapper monkey-patches ONLY the list selection, then delegates to test_tta.test()
unchanged (same model build, load, PD prune, TTA loop, .pt saving, mIoU print).

Own flags (everything else is passed through to test_tta.py verbatim):
  --split {val,train}         train = VOC SOURCE-DEV (train.txt, 1464 ids); VOC only.
  --city_labels {default,gtFine}
                              gtFine: Cityscapes label path <root>/gtFine/val/<city>/<id>_gtFine_labelTrainIds.png
                              (the standard Cityscapes labelTrainIds naming).
  --dry_list                  build the (patched) list, print count + first 3 ids, exit.
                              Does NOT import tools.test_tta (which loads CLIP at import) and
                              builds no model.
  Journal variants (module journal_variants, NOT part of this package; only with --model_module journal_variants):
  --variant_mask {urd,global,random_matched}   (default urd = parent behaviour)
  --variant_reliable {mask,gate}               (default mask = parent behaviour)
  --variant_seed INT                           (default 20261001 = random-mask seed s=0)
  --stats_out PATH                             per-image JSON lines (n_tokens, n_gated, n_mask_urd,
                                               n_mask_used, n_proxy_available, key); truncated at start
  The module settings are set before the model is built and printed; the per-image key is the image id
  (taken from the label path the evaluator opens). Absent these flags and without
  --model_module journal_variants, behaviour is identical to before.
Guards: --split train requires DATASET.NAME == 'voc' and a SAVE_DIR containing '/voc_dev/';
a config whose SAVE_DIR contains '/voc_dev/' refuses --split val. Variant flags without
--model_module journal_variants are refused.

Release configs (configs/journal/*.yaml) may carry two package-only top-level keys:
  RUN: {MODEL_MODULE: ..., FLIP: true, CITY_LABELS: gtFine}
                              default command-line settings of the arm; removed from the rendered copy
                              before the evaluator reads it. Explicit command-line flags take precedence.
  VAL_LIST: <id file>         the run is delegated to scripts/ctx_stdval_fwd.py (PASCAL Context, official
                              5,105-id list), with the SHA-256 pinned in <id file stem>.sha256.
Neither key changes the model, the checkpoint load or the evaluation arithmetic.

Usage (any cwd; the wrapper chdirs to $RECLIPPP_ROOT as test_tta.py expects; env: RECLIPPP_ROOT DATA_ROOT OUT_ROOT):
  python scripts/run_eval.py --cfg configs/journal/voc_conf.yaml
"""
import argparse
import os
import subprocess
import sys

import pkg_paths  # release plumbing (scripts/pkg_paths.py)

RT = pkg_paths.reclippp_root()  # upstream checkout root (env RECLIPPP_ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))


def own_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--split", choices=["val", "train"], default="val")
    ap.add_argument("--city_labels", choices=["default", "gtFine"], default=None)  # None: RUN.CITY_LABELS, else 'default'
    ap.add_argument("--dry_list", action="store_true")
    ap.add_argument("--cpu_smoke", action="store_true", help="release test aid: hide the GPU (CUDA_VISIBLE_DEVICES=-1) and load checkpoints with map_location=cpu; SMOKE ONLY")
    ap.add_argument("--cfg", dest="cfg_file", default=None)
    ap.add_argument("--save_dir", default=None)
    ap.add_argument("--variant_mask", choices=["urd", "global", "random_matched"], default=None)
    ap.add_argument("--variant_reliable", choices=["mask", "gate"], default=None)
    ap.add_argument("--variant_seed", type=int, default=None)
    ap.add_argument("--stats_out", default=None)
    return ap.parse_known_args()


def model_module_of(rest):
    for i, t in enumerate(rest):
        if t == "--model_module" and i + 1 < len(rest):
            return rest[i + 1]
        if t.startswith("--model_module="):
            return t.split("=", 1)[1]
    return "model.model"


def check_variant_flags(a, rest):
    """True iff journal_variants is the model module; refuses variant flags with any other module."""
    given = [f for f in ("variant_mask", "variant_reliable", "variant_seed", "stats_out") if getattr(a, f) is not None]
    mm = model_module_of(rest)
    if mm != "journal_variants":
        if given:
            raise SystemExit(f"[run_eval] {given} require --model_module journal_variants (got {mm})")
        return False
    return True


def setup_variants(a, rest):
    """Set journal_variants module settings before the model is built. Returns the module or None."""
    if not check_variant_flags(a, rest):
        return None
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import journal_variants as jv
    if a.variant_mask is not None:
        jv.MASK_MODE = a.variant_mask
    if a.variant_reliable is not None:
        jv.RELIABLE_MODE = a.variant_reliable
    if a.variant_seed is not None:
        jv.MASK_SEED = a.variant_seed
    if a.stats_out is not None:
        p = os.path.abspath(a.stats_out)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").close()  # truncate: a re-run overwrites, as predictions do
        jv.STATS_OUT = p
    print(f"[run_eval] journal_variants settings: {jv.settings()} (module {jv.__file__})")
    return jv


class _KeyedImage:
    """Stand-in for tools.test_tta.Image: sets journal_variants.CURRENT_IMAGE_KEY from the label path
    the evaluator opens once per image (test_tta.py:162), then delegates to PIL.Image."""

    def __init__(self, pil_image, jv, label_to_id):
        self._pil, self._jv, self._map = pil_image, jv, label_to_id

    def open(self, path, *args, **kw):
        k = self._map.get(os.path.normcase(os.path.abspath(str(path))))
        self._jv.CURRENT_IMAGE_KEY = k if k is not None else os.path.splitext(os.path.basename(str(path)))[0]
        return self._pil.open(path, *args, **kw)

    def __getattr__(self, name):
        return getattr(self._pil, name)


def make_patched(orig, split, city_labels, sink=None):
    def patched(cfg):
        res = _patched(cfg)
        if sink is not None:
            sink.clear()
            sink.update({os.path.normcase(os.path.abspath(l)): i for i, l in zip(res[1], res[5])})
        return res

    def _patched(cfg):
        tr_f, va_f, tr_i, tr_l, va_i, va_l, out, pseudo = orig(cfg)
        name = cfg.DATASET.NAME
        sd = str(cfg.SAVE_DIR).replace("\\", "/")
        if split == "train":
            if name != "voc":
                raise SystemExit(f"[run_eval] --split train is only defined for VOC, got {name}")
            if "/voc_dev/" not in sd:
                raise SystemExit(f"[run_eval] --split train requires a voc_dev SAVE_DIR, got {sd}")
            va_f, va_i, va_l = list(tr_f), list(tr_i), list(tr_l)
            out = [cfg.SAVE_DIR + i + ".pt" for i in va_f]
            print(f"[run_eval] split=train: {len(va_f)} ids from ImageSets/Segmentation/train.txt")
        elif "/voc_dev/" in sd:
            raise SystemExit("[run_eval] voc_dev config must be run with --split train")
        if city_labels == "gtFine":
            if name != "cityscapes":
                raise SystemExit(f"[run_eval] --city_labels gtFine is only defined for cityscapes, got {name}")
            root = cfg.DATASET.DATAROOT
            va_l = [os.path.join(root, "gtFine", "val", i.split("_")[0], f"{i}_gtFine_labelTrainIds.png")
                    for i in va_f]
            missing = [p for p in va_l if not os.path.isfile(p)]
            if missing:
                raise SystemExit(f"[run_eval] {len(missing)} gtFine labels missing, first: {missing[0]}")
            print(f"[run_eval] city_labels=gtFine: {len(va_l)} label paths re-derived from ids")
        return tr_f, va_f, tr_i, tr_l, va_i, va_l, out, pseudo
    return patched


def strip_run_block(rendered, src):
    """Read the package-only keys (RUN, VAL_LIST) of a rendered config and return (path, RUN dict, VAL_LIST).
    RUN is a single-line flow mapping; it is removed from a copy, never from the source config."""
    import yaml
    with open(rendered, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    y = yaml.safe_load(text) or {}
    run = y.get("RUN") or {}
    if "RUN" in y:
        lines = text.split("\n")
        keep = [l for l in lines if not l.startswith("RUN:")]
        if len(keep) != len(lines) - 1:
            raise SystemExit(f"[run_eval] RUN must be one top-level line in {src}")
        if os.path.normcase(os.path.abspath(rendered)) == os.path.normcase(os.path.abspath(src)):
            d = os.path.join(os.environ.get("OUT_ROOT") or os.path.dirname(rendered), "_rendered_configs")
            os.makedirs(d, exist_ok=True)
            rendered = os.path.join(d, os.path.basename(src))
        with open(rendered, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(keep))
    return rendered, run, y.get("VAL_LIST")


def has_flag(rest, flag):
    return any(t == flag or t.startswith(flag + "=") for t in rest)


def run_official_list(a, rest, val_list):
    """VAL_LIST configs (PASCAL Context) run through ctx_stdval_fwd.py, which substitutes the id list and
    checks it against the SHA-256 pinned next to it."""
    if a.split != "val" or a.city_labels != "default" or check_variant_flags(a, rest):
        raise SystemExit("[run_eval] --split / --city_labels / variant flags do not apply to a VAL_LIST config")
    with open(os.path.splitext(val_list)[0] + ".sha256", "r", encoding="ascii") as f:
        pinned = f.read().split()[0]
    if a.dry_list:
        import hashlib
        with open(val_list, "rb") as f:
            raw = f.read()
        ids = raw.decode("ascii").split()
        ok = hashlib.sha256(raw).hexdigest() == pinned
        print(f"[dry_list] VAL_LIST={val_list} count={len(ids)} sha256_ok={ok} first3={ids[:3]} (forward via ctx_stdval_fwd.py)")
        if not ok:
            return 6
        return 0
    cmd = [sys.executable, os.path.join(HERE, "ctx_stdval_fwd.py"), "--cfg", a.cfg_file, "--list_sha256", pinned]
    cmd += (["--save_dir", a.save_dir] if a.save_dir else []) + (["--cpu_smoke"] if a.cpu_smoke else []) + rest
    print(f"[run_eval] VAL_LIST config, delegating: {' '.join(cmd[1:])}", flush=True)
    return subprocess.call(cmd)


def main():
    a, rest = own_args()
    if not a.cfg_file:
        raise SystemExit("[run_eval] --cfg is required")
    src_cfg = os.path.abspath(a.cfg_file)
    a.cfg_file = pkg_paths.render_config(src_cfg)  # fill ${DATA_ROOT}/${OUT_ROOT}/${PKG_ROOT} placeholders
    a.cfg_file, run, val_list = strip_run_block(a.cfg_file, src_cfg)
    if run.get("MODEL_MODULE") and not has_flag(rest, "--model_module"):
        rest += ["--model_module", str(run["MODEL_MODULE"])]
    if run.get("FLIP") and not has_flag(rest, "--flip"):
        rest.append("--flip")
    if a.city_labels is None:
        a.city_labels = str(run.get("CITY_LABELS", "default"))
    if val_list:
        sys.exit(run_official_list(a, rest, val_list))
    if a.stats_out:
        a.stats_out = os.path.abspath(a.stats_out)
    check_variant_flags(a, rest)
    os.chdir(RT)
    if RT not in sys.path:
        sys.path.insert(0, RT)
    if a.dry_list:
        from config.configs import cfg_from_file
        import utils.preprocess as pp
        cfg = cfg_from_file(a.cfg_file)
        if a.save_dir:
            cfg.SAVE_DIR = a.save_dir
        _, va_f, _, _, _, va_l, out, _ = make_patched(pp.read_file_list, a.split, a.city_labels)(cfg)
        print(f"[dry_list] dataset={cfg.DATASET.NAME} split={a.split} count={len(va_f)} first3={va_f[:3]}")
        print(f"[dry_list] first label={va_l[0]} exists={os.path.isfile(va_l[0])}")
        print(f"[dry_list] first output={out[0]}")
        return
    if a.cpu_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import torch
        _orig_load = torch.load

        def _cpu_load(*x, **kw):
            kw.setdefault("map_location", "cpu")
            return _orig_load(*x, **kw)
        torch.load = _cpu_load
        assert not torch.cuda.is_available(), "GPU must be hidden for --cpu_smoke"
        print("[run_eval] --cpu_smoke: SMOKE ONLY -- NOT A SCIENTIFIC RESULT")
    jv = setup_variants(a, rest)
    import tools.test_tta as tt  # loads CLIP ViT-B/16 at import (as when run directly)
    label_to_id = {} if jv is not None else None
    tt.read_file_list = make_patched(tt.read_file_list, a.split, a.city_labels, label_to_id)
    if a.cpu_smoke:  # the upstream model treats an int rank as a CUDA device index; build it on the CPU instead
        _orig_build = tt.build_model

        def _cpu_build(model_cls, cfg, clip_model, rank, text_weight):
            return _orig_build(model_cls, cfg, clip_model, "cpu", text_weight)
        tt.build_model = _cpu_build
    if jv is not None:
        tt.Image = _KeyedImage(tt.Image, jv, label_to_id)
    passthrough = ["--cfg", a.cfg_file] + (["--save_dir", a.save_dir] if a.save_dir else []) + rest
    sys.argv = [tt.__file__] + passthrough
    print(f"[run_eval] delegating to {tt.__file__} with split={a.split} city_labels={a.city_labels} argv={passthrough}")
    tt.test()


if __name__ == "__main__":
    main()

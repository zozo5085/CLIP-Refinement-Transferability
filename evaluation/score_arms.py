import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import ast
import csv
import datetime
import hashlib
import json
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import pkg_paths

RT = pkg_paths.reclippp_root()
HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(os.path.dirname(HERE), "data_lists")
H1_TXT = os.path.join(FIX, "official_59_labels.txt")
H0_CSV = os.path.join(FIX, "context_class_map_alpha_to_h0.csv")
DS_INDEX = {"voc": 0, "context": 1, "ade20k": 2, "coco27": 3, "cityscapes": 4}
def _data_root(sub):
    r = os.environ.get("DATA_ROOT")
    return os.path.join(r, *sub.split("/")) if r else None


DS_DEFAULT = {
    "voc": ("voc", 20, True, _data_root("VOC2012")),
    "context": ("context", 59, True, _data_root("VOC2010")),
    "ade20k": ("ade", 150, True, _data_root("ADEChallengeData2016")),
    "coco27": ("stuff", 27, False, _data_root("COCOStuff27")),
    "cityscapes": ("cityscapes", 19, False, _data_root("CityScapes")),
}
ALIASES_TO_H1 = {"airplane": "aeroplane", "potted plant": "pottedplant", "tv monitor": "tvmonitor"}
EVAL_FILES = ["tools/test_tta.py", "model/model.py", "model/model_sfp_dtlr.py", "config/configs.py",
              "utils/preprocess.py", "utils/test_mIoU.py", "tools/bootstrap_significance.py"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

PKG_ONLY_KEYS = ("RUN", "VAL_LIST")


def _read_cfg(path):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def defaults_from_cfg(args):
    if args.cfg:
        y = _read_cfg(args.cfg)
        name = (y.get("DATASET") or {}).get("NAME")
        by_name = {v[0]: k for k, v in DS_DEFAULT.items()}
        if not args.dataset:
            args.dataset = by_name.get(name)
        if not args.base:
            args.base = y.get("SAVE_DIR")
        if args.dataset == "context" and not args.id_list and y.get("VAL_LIST"):
            args.id_list = y["VAL_LIST"]
        if args.remap is None and args.dataset == "context" and \
                str((y.get("DATASET") or {}).get("TEXT_WEIGHT", "")).endswith("_alpha.pth"):
            args.remap = "context_alpha_to_h1"
    if args.remap is None:
        args.remap = "none"
    arms = []
    for spec in args.arm:
        n, d = spec.split("=", 1)
        if d.lower().endswith((".yaml", ".yml")) and os.path.isfile(d):
            d = _read_cfg(pkg_paths.render_config(d)).get("SAVE_DIR")
        arms.append(f"{n}={d}")
    args.arm = arms
    if not args.out and args.dataset and os.environ.get("OUT_ROOT"):
        args.out = os.path.join(os.environ["OUT_ROOT"], "score_" + args.dataset)
    print(f"[score] resolved: dataset={args.dataset} base={args.base} arms={args.arm} id_list={args.id_list} "
          f"remap={args.remap} out={args.out}", flush=True)

def resolve_dataset(args):
    cname, K, reduce, root = DS_DEFAULT[args.dataset]
    cfg_info = None
    if args.cfg:
        sys.path.insert(0, RT)
        import copy
        from easydict import EasyDict as edict
        import yaml
        import config.configs as C
        tgt = copy.deepcopy(C.cfg)
        with open(args.cfg, "r", encoding="utf-8") as f:
            y = yaml.load(f, Loader=yaml.FullLoader)
        for k in PKG_ONLY_KEYS:
            y.pop(k, None)
        C.merge_a_to_b(edict(y), tgt)
        assert tgt.DATASET.NAME == cname, (tgt.DATASET.NAME, cname)
        K, reduce = int(tgt.DATASET.NUM_CLASSES), bool(tgt.DATASET.REDUCE_ZERO_LABEL)
        root = tgt.DATASET.DATAROOT
        if not os.path.isabs(root):
            root = os.path.join(RT, root)
        cfg_info = {"path": os.path.abspath(args.cfg), "sha256": sha256(args.cfg)}
    if args.gt_root:
        root = args.gt_root
    if root is None:
        raise SystemExit("[score] set DATA_ROOT, or pass --cfg / --gt_root")
    root = os.path.normpath(root)
    split = args.split
    if split != "val" and args.dataset != "voc":
        raise SystemExit("--split train is defined for voc only")
    if args.dataset == "voc":
        with open(os.path.join(root, "ImageSets", "Segmentation", f"{split}.txt")) as f:
            ids = f.read().split()
        gts = [os.path.join(root, "SegmentationClass", i + ".png") for i in ids]
    elif args.dataset == "context":
        with open(args.id_list or os.path.join(root, "ImageSets", "SegmentationContext", "val.txt")) as f:
            ids = f.read().split()
        gts = [os.path.join(root, "SegmentationClassContext", i + ".png") for i in ids]
    elif args.dataset == "ade20k":
        d = os.path.join(root, "images", "validation")
        ids = sorted(nm[:-4] for nm in os.listdir(d) if nm[-3:] in ["jpg"])
        gts = [os.path.join(root, "annotations", "validation", i + ".png") for i in ids]
    elif args.dataset == "coco27":
        d = os.path.join(root, "images", "val2017")
        ids = sorted(nm[:-4] for nm in os.listdir(d) if nm[-3:] in ["jpg"])
        gts = [os.path.join(root, "annotations", "val2017", i + "_27labelTrainIds.png") for i in ids]
    else:
        with open(os.path.join(root, "val.txt")) as f:
            lines = [l.strip() for l in f if l.strip()]
        ids = [l.split()[0].split("/")[-1].replace("_leftImg8bit.png", "") for l in lines]
        ls = args.city_labels
        gts = [os.path.join(root, ls, "val", i.split("_")[0], f"{i}_{ls}_labelTrainIds.png") for i in ids]
    if args.limit:
        ids, gts = ids[:args.limit], gts[:args.limit]
    return dict(K=K, reduce=reduce, root=root, ids=ids, gts=gts, cfg=cfg_info, split=split)

def pascal_context_classes():
    src = open(os.path.join(RT, "utils", "preprocess.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "pascal_context_classes":
            return ast.literal_eval(node.value)
    raise RuntimeError("pascal_context_classes not found")


def context_luts():
    alpha = pascal_context_classes()
    assert len(alpha) == 59 and len(set(alpha)) == 59
    h1 = {}
    for line in open(H1_TXT, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n, name = line.split(":", 1)
        h1[name.strip()] = int(n) - 1
    assert sorted(h1.values()) == list(range(59)), "official_59_labels.txt is not ids 1..59"
    a2h1 = np.array([h1[ALIASES_TO_H1.get(n, n)] for n in alpha], dtype=np.int64)
    assert sorted(a2h1.tolist()) == list(range(59)), "alpha -> H1 is not a bijection"
    a2h0 = np.full(59, -1, np.int64)
    h0_name = {}
    with open(H0_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ai, gi = int(r["alpha_idx"]), int(r["gt_idx"])
            assert alpha[ai] == r["alpha_name"], (ai, alpha[ai], r["alpha_name"])
            a2h0[ai] = gi
            h0_name[gi] = r["alpha_name"]
    assert sorted(a2h0.tolist()) == list(range(59))
    h0_to_h1 = np.array([h1[ALIASES_TO_H1.get(h0_name[g], h0_name[g])] for g in range(59)], dtype=np.int64)
    assert np.array_equal(h0_to_h1[a2h0], a2h1), "composite (alpha->H0->H1) != direct (alpha->H1)"
    return {"context_alpha_to_h1": a2h1, "context_h0_to_h1": h0_to_h1}

def load_gt(path, reduce):
    lab = np.array(Image.open(path)).astype(np.int64)
    if lab.ndim == 3:
        raise ValueError(f"colour GT not supported: {path}")
    if reduce:
        lab[lab == 0] = 255
        lab = lab - 1
        lab[lab == 254] = 255
    return lab


def find_pred(d, iid, npz_key):
    for ext in (".pt", ".png", ".npz"):
        p = os.path.join(d, iid + ext)
        if os.path.isfile(p):
            if ext == ".pt":
                import torch
                return torch.load(p, map_location="cpu").numpy().astype(np.int64), ext
            if ext == ".png":
                return np.array(Image.open(p)).astype(np.int64), ext
            with np.load(p) as z:
                return np.asarray(z[npz_key]).astype(np.int64), ext
    raise FileNotFoundError(os.path.join(d, iid + ".{pt,png,npz}"))


def iu_record(pred, lab, K):
    valid = lab != 255
    p, t = pred[valid], lab[valid]
    inter = p[p == t]
    def hist(x):
        x = x[(x >= 0) & (x <= K)]
        return np.bincount(x, minlength=K + 1)[:K + 1]
    ai, ap, al = hist(inter), hist(p), hist(t)
    return ai, ap + al - ai, al, ap


def miou_rows(I, U, K):
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.nan_to_num(I / U, nan=0.0)
    return iou.sum(axis=-1) / K

def bootstrap(I_b, U_b, arms_IU, K, B, seed, chunk=500):
    N = I_b.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(B, N))
    base = np.empty(B)
    deltas = {a: np.empty(B) for a in arms_IU}
    for s in range(0, B, chunk):
        rows = idx[s:s + chunk]
        R = rows.shape[0]
        W = np.bincount((rows + (np.arange(R) * N)[:, None]).ravel(), minlength=R * N).reshape(R, N).astype(np.float64)
        base[s:s + R] = miou_rows(W @ I_b, W @ U_b, K)
        for a, (I_a, U_a) in arms_IU.items():
            deltas[a][s:s + R] = miou_rows(W @ I_a, W @ U_a, K) - base[s:s + R]
    return deltas


def randomization(I_b, U_b, I_a, U_a, K, P, seed, d_obs, chunk=500):
    N = I_b.shape[0]
    rng = np.random.default_rng(seed)
    dI, dU = I_a - I_b, U_a - U_b
    tIa, tUa, tIb, tUb = I_a.sum(0), U_a.sum(0), I_b.sum(0), U_b.sum(0)
    tol = 1e-12 * max(1.0, abs(d_obs))
    count = 0
    for s in range(0, P, chunk):
        R = min(chunk, P - s)
        S = (rng.random((R, N)) < 0.5).astype(np.float64)
        sI, sU = S @ dI, S @ dU
        d = miou_rows(tIa - sI, tUa - sU, K) - miou_rows(tIb + sI, tUb + sU, K)
        count += int((np.abs(d) >= abs(d_obs) - tol).sum())
    return count


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for j, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - j) * p))
        out[k] = run
    return out


def fmt_p(count, P):
    return f"< {1.0 / P:.0e}" if count == 0 else f"{count / P:.4f}"

def provenance_for(cfg_path):
    if not cfg_path:
        return None
    import yaml
    y = yaml.load(open(cfg_path, encoding="utf-8"), Loader=yaml.FullLoader)
    lp = y.get("LOAD_PATH", "")
    lp_abs = lp if os.path.isabs(lp) else os.path.join(RT, lp)
    return {"config": os.path.abspath(cfg_path), "config_sha256": sha256(cfg_path),
            "checkpoint": lp_abs, "checkpoint_sha256": sha256(lp_abs) if os.path.isfile(lp_abs) else "MISSING"}


def code_state():
    st = {"evaluator_sha256": {f: sha256(os.path.join(RT, f)) for f in EVAL_FILES if os.path.isfile(os.path.join(RT, f))},
          "evaluator_files_skipped_not_found": [f for f in EVAL_FILES if not os.path.isfile(os.path.join(RT, f))],
          "journal_scripts_sha256": {f: sha256(os.path.join(HERE, f)) for f in ("score_arms.py", "run_eval.py")
                                     if os.path.isfile(os.path.join(HERE, f))}}
    try:
        st["reclipp_test_git_head"] = subprocess.run(["git", "-C", RT, "rev-parse", "HEAD"], capture_output=True,
                                                     text=True).stdout.strip()
        st["reclipp_test_git_status_eval_files"] = subprocess.run(
            ["git", "-C", RT, "status", "--porcelain", "--"] + list(EVAL_FILES),
            capture_output=True, text=True).stdout.strip().splitlines()
    except OSError as e:
        st["git_error"] = str(e)
    return st

def holm_family(args):
    pv, src = {}, {}
    for i, spec in enumerate(args.holm_family):
        path, arm = spec.split("::")
        r = json.load(open(path, encoding="utf-8"))
        a = r["arms"][arm]
        key = f"{i}:{r['dataset']}:{arm}"
        pv[key] = max(a["perm_p"], 1.0 / r["P"])
        src[key] = {"result": os.path.abspath(path), "p_raw": a["perm_p"], "p_str": a["perm_p_str"],
                    "delta": a["delta"], "ci95": a["ci95"]}
    adj = holm(pv)
    out = {"family_members": src, "holm_adjusted_p": adj, "m": len(pv),
           "note": "p floored at 1/P before adjustment", "utc": datetime.datetime.utcnow().isoformat() + "Z"}
    with open(args.holm_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    for k in pv:
        print(f"[holm_family] {k}: p={src[k]['p_str']} holm={adj[k]:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DS_INDEX))
    ap.add_argument("--cfg", help="config to read DATAROOT / NUM_CLASSES / REDUCE_ZERO_LABEL from (configs.py merge)")
    ap.add_argument("--gt_root", help="override dataset root")
    ap.add_argument("--id_list", help="Context only: id file replacing ImageSets/SegmentationContext/val.txt (official 5,105-id val list: data_lists/context_stdval_5105.txt)")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--city_labels", default="gtFine", choices=["gtFine", "gtCoarse"])
    ap.add_argument("--base", help="Base prediction dir")
    ap.add_argument("--arm", action="append", default=[], help="NAME=DIR (repeatable)")
    ap.add_argument("--npz_key", default="baseline_prediction")
    ap.add_argument("--arm_npz_key", action="append", default=[], help="NAME=KEY for npz arms")
    ap.add_argument("--remap", default=None, choices=["none", "context_alpha_to_h1", "context_h0_to_h1"],
                    help="default: context_alpha_to_h1 when --cfg uses an *_alpha.pth Context text weight, else none")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--perm_seed", type=int, default=None)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--P", type=int, default=10000)
    ap.add_argument("--no_perm", action="store_true", help="skip the randomization test")
    ap.add_argument("--holm_arms", default="", help="comma list of arms for within-run Holm")
    ap.add_argument("--cfg_for", action="append", default=[], help="NAME=CFG provenance (base or arm)")
    ap.add_argument("--expect", action="append", default=[], help="NAME=mIoU parity gate (base or arm)")
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--holm_family", nargs="+", help="RESULT_JSON::ARM ... (cross-run Holm mode)")
    ap.add_argument("--holm_out")
    args = ap.parse_args()
    if args.cfg:
        args.cfg = pkg_paths.render_config(args.cfg)
    args.cfg_for = [n + "=" + pkg_paths.render_config(c) for n, c in (e.split("=", 1) for e in args.cfg_for)]
    if args.holm_family:
        return holm_family(args)
    defaults_from_cfg(args)
    assert args.dataset and args.base and args.out, "--dataset, --base, --out are required"
    t0 = time.time()
    seed = args.seed if args.seed is not None else 20261001 + DS_INDEX[args.dataset]
    perm_seed = args.perm_seed if args.perm_seed is not None else seed + 500000
    ds = resolve_dataset(args)
    K, N = ds["K"], len(ds["ids"])
    arms = dict(a.split("=", 1) for a in args.arm)
    arm_keys = dict(a.split("=", 1) for a in args.arm_npz_key)
    lut = None
    if args.remap != "none":
        assert args.dataset == "context", "--remap is Context-only"
        lut = context_luts()[args.remap]
    print(f"[score] dataset={args.dataset} split={ds['split']} N={N} K={K} reduce={ds['reduce']} "
          f"root={ds['root']} remap={args.remap} arms={list(arms)} seed={seed} perm_seed={perm_seed}", flush=True)

    names = ["base"] + list(arms)
    dirs = {"base": args.base, **arms}
    rec = {n: {k: np.zeros((N, K + 1), np.int64) for k in ("I", "U", "gt", "pred")} for n in names}
    trans_names = ["W2C", "C2W", "W2Wp", "C2C", "W2W_same", "changed_valid", "changed_all"]
    trans = {n: np.zeros((N, len(trans_names)), np.int64) for n in arms}
    fmt, shape_mm = {}, {n: 0 for n in names}
    for i, (iid, gp) in enumerate(zip(ds["ids"], ds["gts"])):
        lab = load_gt(gp, ds["reduce"])
        valid = lab != 255
        preds = {}
        for n in names:
            p, ext = find_pred(dirs[n], iid, arm_keys.get(n, args.npz_key))
            fmt[n] = ext
            if lut is not None:
                p = lut[p]
            if p.shape != lab.shape:
                shape_mm[n] += 1
                raise ValueError(f"shape mismatch {n} {iid}: pred {p.shape} gt {lab.shape}")
            preds[n] = p
            ai, au, al, apd = iu_record(p, lab, K)
            r = rec[n]
            r["I"][i], r["U"][i], r["gt"][i], r["pred"][i] = ai, au, al, apd
        pb = preds["base"]
        cb = (pb == lab) & valid
        wb = (pb != lab) & valid
        for n in arms:
            pa = preds[n]
            ca = (pa == lab) & valid
            wa = (pa != lab) & valid
            trans[n][i] = [int((wb & ca).sum()), int((cb & wa).sum()), int((wb & wa & (pa != pb)).sum()),
                           int((cb & ca).sum()), int((wb & wa & (pa == pb)).sum()),
                           int(((pa != pb) & valid).sum()), int((pa != pb).sum())]
        if (i + 1) % 1000 == 0 or i + 1 == N:
            print(f"[score] {i + 1}/{N} {time.time() - t0:.0f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    ids_arr = np.array(ds["ids"])
    for n in names:
        d = os.path.join(args.out, n)
        os.makedirs(d, exist_ok=True)
        extra = {"transitions": trans[n], "transition_names": np.array(trans_names)} if n in arms else {}
        np.savez_compressed(os.path.join(d, "per_image_counts.npz"), image_ids=ids_arr,
                            I=rec[n]["I"], U=rec[n]["U"], gt_count=rec[n]["gt"], pred_count=rec[n]["pred"], **extra)

    F = {n: (rec[n]["I"].astype(np.float64), rec[n]["U"].astype(np.float64)) for n in names}
    full = {n: float(miou_rows(F[n][0].sum(0), F[n][1].sum(0), K)) for n in names}
    def present_mean(n):
        I, U = rec[n]["I"].sum(0)[:K], rec[n]["U"].sum(0)[:K]
        return float((I[U > 0] / U[U > 0]).mean()), int((U > 0).sum())
    expects = dict(e.split("=", 1) for e in args.expect)
    gates = {}
    for n, v in expects.items():
        diff = abs(full[n] - float(v))
        gates[n] = {"expected": float(v), "got": full[n], "abs_diff": diff, "pass": diff <= args.tol}
        print(f"[parity] {n}: got {full[n]!r} expected {v} |diff|={diff:.3e} -> {'PASS' if diff <= args.tol else 'FAIL'}")

    arm_IU = {n: F[n] for n in arms}
    deltas = bootstrap(F["base"][0], F["base"][1], arm_IU, K, args.B, seed) if arms else {}
    res_arms, pvals = {}, {}
    for n in arms:
        d_obs = full[n] - full["base"]
        lo, hi = np.percentile(deltas[n], [2.5, 97.5])
        entry = {"pred_dir": os.path.abspath(dirs[n]), "pred_format": fmt[n], "miou": full[n], "delta": d_obs,
                 "ci95": [float(lo), float(hi)], "ci_method": "paired image bootstrap, percentile",
                 "boot_frac_gt0": float((deltas[n] > 0).mean()),
                 "transitions_total": dict(zip(trans_names, trans[n].sum(0).tolist()))}
        if not args.no_perm:
            c = randomization(F["base"][0], F["base"][1], F[n][0], F[n][1], K, args.P, perm_seed, d_obs)
            entry.update(perm_count=c, perm_p=c / args.P, perm_p_str=fmt_p(c, args.P))
            pvals[n] = max(c / args.P, 1.0 / args.P)
        res_arms[n] = entry
        print(f"[arm] {n}: mIoU={full[n]!r} delta={d_obs:+.6f} CI95=[{lo:+.4f}, {hi:+.4f}] "
              f"p_perm={entry.get('perm_p_str', 'skipped')} W2C={entry['transitions_total']['W2C']} "
              f"C2W={entry['transitions_total']['C2W']}", flush=True)
    holm_list = [a for a in args.holm_arms.split(",") if a]
    holm_adj = holm({a: pvals[a] for a in holm_list}) if holm_list else {}
    for a, v in holm_adj.items():
        res_arms[a]["holm_p"] = v
        print(f"[holm] {a}: {v:.4f} (m={len(holm_list)})")
    np.savez_compressed(os.path.join(args.out, "bootstrap_deltas.npz"), **{n: deltas[n] for n in arms})
    cfgs = dict(c.split("=", 1) for c in args.cfg_for)
    pm = {n: present_mean(n) for n in names}
    result = {
        "dataset": args.dataset, "split": ds["split"], "n_images": N, "num_classes": K,
        "reduce_zero_label": ds["reduce"], "gt_root": ds["root"],
        "city_labels": args.city_labels if args.dataset == "cityscapes" else None,
        "scorer_cfg": ds["cfg"], "remap": args.remap,
        "remap_lut": lut.tolist() if lut is not None else None,
        "remap_fixtures_sha256": {os.path.basename(p): sha256(p) for p in (H1_TXT, H0_CSV)} if lut is not None else None,
        "miou_rule": "sum_{c in 0..K} nan_to_num(I_c/U_c) / K (tools/test_tta.py:185-189)",
        "base": {"pred_dir": os.path.abspath(args.base), "pred_format": fmt["base"], "miou": full["base"]},
        "miou_mean_over_present_classes": {n: {"value": pm[n][0], "n_present": pm[n][1]} for n in names},
        "bin_K_union": {n: int(rec[n]["U"][:, K].sum()) for n in names},
        "arms": res_arms, "parity_gates": gates,
        "B": args.B, "seed": seed, "resampler": "np.random.default_rng(seed).integers(0,N,size=(B,N))",
        "P": args.P, "perm_seed": perm_seed, "holm_arms": holm_list,
        "provenance": {n: provenance_for(c) for n, c in cfgs.items()},
        "code_state": code_state(),
        "utc": datetime.datetime.utcnow().isoformat() + "Z", "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "result.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
    print(f"[score] base mIoU={full['base']!r}; wrote {os.path.join(args.out, 'result.json')} in {time.time() - t0:.0f}s")
    if gates and not all(g["pass"] for g in gates.values()):
        sys.exit(2)


if __name__ == "__main__":
    main()

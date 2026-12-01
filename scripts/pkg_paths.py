
import os
import re
import tempfile

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit("[pkg_paths] environment variable %s is not set (see README)" % name)
    return v.replace("\\", "/").rstrip("/")


def reclippp_root():
    p = os.environ.get("RECLIPPP_ROOT")
    if not p:
        raise SystemExit("[pkg_paths] environment variable RECLIPPP_ROOT is not set (patched upstream checkout; see README)")
    return os.path.abspath(p)


def render_config(cfg_path, out_dir=None):
    with open(cfg_path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    need = set(re.findall(r"\$\{([A-Z_]+)\}", text))
    if not need:
        return os.path.abspath(cfg_path)
    vals = {"PKG_ROOT": PKG_ROOT.replace("\\", "/")}
    for n in need - {"PKG_ROOT"}:
        vals[n] = _env(n)
    for n in need:
        text = text.replace("${%s}" % n, vals[n])
    if out_dir is None:
        base = os.environ.get("OUT_ROOT") or tempfile.gettempdir()
        out_dir = os.path.join(base, "_rendered_configs")
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, os.path.basename(cfg_path))
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return os.path.abspath(dst)

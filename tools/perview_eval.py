"""Per-view pose error vs per-view PSNR, for 3DGS models of the same scene.

Why: an average pose error (e.g. 0.31 deg) hides whether every view is slightly
off, or most views are fine and one or two are badly broken. This tool reports
per-image rotation/translation error against a reference model, next to the
per-image PSNR that the official metrics.py already wrote into per_view.json.

Usage:
    python perview_eval.py --ref /data/kitchen_r1_colmap \
        --model /data/b2/train --model /data/kitchen_r5_train

Each model dir must contain cameras.json (written by 3DGS train.py) and
optionally per_view.json (written by metrics.py). Poses are compared after a
global similarity alignment (Umeyama on camera centres), because each
reconstruction has its own world frame.
"""
import argparse
import json
import os

import numpy as np


def load_cams(model_dir):
    with open(os.path.join(model_dir, "cameras.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    # 3DGS writes rotation = camera-to-world (i.e. world2cam.T) and position =
    # camera centre. Flip it back to the COLMAP convention (world -> camera,
    # centre) so the two pose sets are compared in the same frame.
    cams = {}
    for c in raw:
        R = np.array(c["rotation"], dtype=np.float64).reshape(3, 3).T
        C = np.array(c["position"], dtype=np.float64).reshape(3)
        cams[c["img_name"]] = (R, C)
    return cams


def umeyama(src, dst):
    """Least-squares similarity so that dst ~= s * R @ src + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S = src - mu_s
    D = dst - mu_d
    cov = D.T @ S / len(src)
    U, sig, Vt = np.linalg.svd(cov)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1.0
    R = U @ E @ Vt
    var_s = (S ** 2).sum() / len(src)
    s = float((sig * np.diag(E)).sum() / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def rotation_deg(A, B):
    c = (np.trace(A @ B.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def load_psnr(model_dir):
    path = os.path.join(model_dir, "per_view.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        node = json.load(f)
    while isinstance(node, dict) and node and not isinstance(next(iter(node.values())), (int, float)):
        node = node[next(iter(node))]
    return {k: float(v) for k, v in node.items()} if isinstance(node, dict) else {}


def centres(cams):
    return np.stack([-R.T @ t for R, t in cams.values()]), list(cams.keys())


def evaluate(ref_dir, model_dir):
    ref = load_cams(ref_dir)
    mod = load_cams(model_dir)
    names = [n for n in mod if n in ref]
    if len(names) < 3:
        raise SystemExit("only %d shared images between %s and %s" % (len(names), ref_dir, model_dir))

    C_ref = np.stack([-ref[n][0].T @ ref[n][1] for n in names])
    C_mod = np.stack([-mod[n][0].T @ mod[n][1] for n in names])

    # map model frame onto ref frame
    s, R_m2r, t_m2r = umeyama(C_mod, C_ref)
    C_mod_aligned = s * C_mod @ R_m2r.T + t_m2r
    trans_err = np.linalg.norm(C_mod_aligned - C_ref, axis=1)

    # world_ref = Q @ world_mod, so R_ref = R_mod @ Q with Q = R_m2r.T
    Q = R_m2r.T
    psnr = load_psnr(model_dir)

    rows = []
    for i, n in enumerate(names):
        rot_err = rotation_deg(ref[n][0], mod[n][0] @ Q)
        rows.append({
            "image": n,
            "rot_deg": rot_err,
            "trans": float(trans_err[i]),
            "psnr": psnr.get(n),
        })
    return {"model": model_dir, "scale": s, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="model dir whose cameras.json is the reference pose set")
    ap.add_argument("--model", action="append", required=True, help="model dir to evaluate (repeatable)")
    ap.add_argument("--json", default=None, help="optional path to dump raw numbers")
    args = ap.parse_args()

    results = []
    for m in args.model:
        res = evaluate(args.ref, m)
        results.append(res)
        rows = res["rows"]
        rot = np.array([r["rot_deg"] for r in rows])
        tr = np.array([r["trans"] for r in rows])
        print("")
        print("== %s ==" % res["model"])
        print("   aligned scale %.4f   images %d" % (res["scale"], len(rows)))
        print("   rot  mean %.3f  median %.3f  max %.3f deg" % (rot.mean(), np.median(rot), rot.max()))
        print("   trans mean %.4f  max %.4f" % (tr.mean(), tr.max()))
        print("   %-14s %8s %9s %8s" % ("image", "rot_deg", "trans", "PSNR"))
        for r in sorted(rows, key=lambda x: x["image"]):
            p = "-" if r["psnr"] is None else ("%.3f" % r["psnr"])
            print("   %-14s %8.3f %9.4f %8s" % (r["image"], r["rot_deg"], r["trans"], p))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print("")
        print("wrote %s" % args.json)


if __name__ == "__main__":
    main()

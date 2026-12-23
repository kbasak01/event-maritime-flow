"""Draw the result figures, and the demo GIF from the data.

    python scripts/make_figures.py           # results/figures/*.png from the result files
    python scripts/make_figures.py --demo    # assets/demo.gif (needs MVSEC, v2e events, weights)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from evflow.eval import study  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "results" / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NEUTRAL, REAL, V2E = "#8a8985", "#2a78d6", "#eb6834"
ARMS = (("zero_flow", "zero flow"), ("cm_baseline", "contrast maximisation"),
        ("eraft_mvsec20", "E-RAFT (reference)"), ("real_sup", "real_sup"),
        ("v2e_fixed_sup", "v2e_fixed_sup"), ("v2e_rand_sup", "v2e_rand_sup"),
        ("real_selfsup", "real_selfsup"), ("v2e_selfsup", "v2e_selfsup"))
GAPS = (("gap_v2e_fixed_sup", "v2e_fixed_sup - real_sup"),
        ("gap_v2e_rand_sup", "v2e_rand_sup - real_sup"),
        ("gap_selfsup", "v2e_selfsup - real_selfsup"))
CLASS_STYLE = {"water": ("#2a78d6", "o"), "sky": ("#eb6834", "s"), "obstacle": ("#1baf7a", "^")}


def _load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


def _style(ax, axis: str = "x") -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> Path:
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    return FIG / name


def epe_figure() -> Path:
    """EPE per arm and sequence on real MVSEC test events."""
    agg = _load("results/eval/aggregate.json")
    rec = {(e["arm"], e["sequence"], e.get("dt")): (e["metrics"]["epe"], e["ci95"]["epe"])
           for e in agg["entries"] if e["tier"] == "T1" and e["dataset"] == "mvsec"
           and e["representation"] == study.MAIN_REP}
    rec.update({(u["arm"], u["sequence"], u["dt"]): (u["metrics"]["epe"], u["ci95"]["epe"])
                for u in agg["units"] if u["tier"] == "T1" and u["dataset"] == "mvsec"
                and u["arm"] in study.BASELINE_MODEL})
    fig, axes = plt.subplots(len(study.DTS), len(study.MVSEC_SEQS), figsize=(13, 6.4), sharey=True)
    y = np.arange(len(ARMS))[::-1]
    for i, dt in enumerate(study.DTS):
        for ax, seq in zip(axes[i], study.MVSEC_SEQS, strict=True):
            for (arm, _), yy in zip(ARMS, y, strict=True):
                colour = (NEUTRAL if arm in study.BASELINE_MODEL else
                          REAL if arm.startswith("real") else V2E)
                mean, ci = rec[(arm, seq, dt)]
                ax.plot(ci, [yy, yy], color=colour, lw=2, solid_capstyle="round")
                ax.plot([mean], [yy], "o", ms=6, color=colour, mec="white", mew=1.5)
            ax.axvline(rec[("zero_flow", seq, dt)][0], color=NEUTRAL, lw=1, ls=(0, (3, 3)),
                       zorder=0)
            ax.set_xlim(left=0)
            _style(ax)
            ax.set_title(f"{seq}, dt = {dt}", fontsize=9, color=INK, loc="left")
        axes[i, 0].set_yticks(y, [label for _, label in ARMS])
        axes[i, 0].tick_params(axis="y", labelcolor=INK)
    for ax in axes[-1]:
        ax.set_xlabel("EPE (px)", fontsize=8, color=INK2)
    return _save(fig, "epe_mvsec.png")


def gap_figure() -> Path:
    """Simulator gap on real MVSEC test events with intervals and the range over seeds."""
    pairs = {(e["comparison"], e["sequence"], e["dt"]): e
             for e in _load("results/eval/paired.json")["entries"]
             if e["table"] == "simulator_gap" and e["tier"] == "T1"}
    rows = [*study.MVSEC_SEQS, "pooled"]
    fig, axes = plt.subplots(len(study.DTS), len(GAPS), figsize=(12.5, 4.8), sharey=True,
                             sharex="row")
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.4
    for i, dt in enumerate(study.DTS):
        for ax, (comp, label) in zip(axes[i], GAPS, strict=True):
            for seq, yy in zip(rows, y, strict=True):
                e = pairs[(comp, seq, dt)]
                r = (e.get("seed_pairings") or {}).get("range")
                if r:
                    ax.plot(r, [yy, yy], color=V2E, alpha=0.25, lw=7, solid_capstyle="round")
                ax.plot(e["ci95"], [yy, yy], color=V2E, lw=2, solid_capstyle="round")
                ax.plot([e["estimate"]], [yy], "o", ms=7, color=V2E, mec="white", mew=1.5)
            ax.axvline(0, color=INK2, lw=1)
            _style(ax)
            ax.set_title(f"{label}, dt = {dt}", fontsize=9, color=INK, loc="left")
        axes[i, 0].set_yticks(y, [*study.MVSEC_SEQS, "mean of 4"])
        axes[i, 0].tick_params(axis="y", labelcolor=INK)
    for ax in axes[-1]:
        ax.set_xlabel("EPE difference (px); > 0: v2e training is worse", fontsize=8, color=INK2)
    return _save(fig, "simulator_gap.png")


def clutter_figure() -> Path:
    """Share of events and events per pixel by LaRS class against the contrast threshold."""
    rows = sorted(_load("results/maritime/clutter.json")["by_ct"].values(),
                  key=lambda d: d["ct_multiplier"])
    ct = [d["ct_multiplier"] for d in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, key, label in ((axes[0], "event_share", "share of events (dotted: share of pixels)"),
                           (axes[1], "events_per_px", "events per pixel per frame interval")):
        for cls, (colour, marker) in CLASS_STYLE.items():
            v = [d["pooled"][cls][key] for d in rows]
            ax.fill_between(ct, [x["ci95"][0] for x in v], [x["ci95"][1] for x in v],
                            color=colour, alpha=0.15, lw=0)
            ax.plot(ct, [x["mean"] for x in v], color=colour, lw=2, marker=marker, ms=8,
                    mec="white", mew=2)
            ax.annotate(cls, (ct[-1], v[-1]["mean"]), xytext=(9, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
            if key == "event_share":
                ax.axhline(rows[0]["pooled"][cls]["pixel_share"]["mean"], color=colour, lw=1.2,
                           ls=(0, (1, 2)))
        _style(ax, "y")
        ax.set_xticks(ct, [f"x{x:g}" for x in ct])
        ax.set_xlim(ct[0] - 0.05, ct[-1] + 0.22)
        ax.set_xlabel("contrast threshold (x calibrated)", fontsize=8, color=INK2)
        ax.set_title(label, fontsize=9, color=INK, loc="left")
    axes[1].set_yscale("log")
    return _save(fig, "sea_clutter.png")


def flow_rgb(flow: np.ndarray, scale: float, valid: np.ndarray | None = None) -> np.ndarray:
    """(2, H, W) flow -> RGB: hue = direction, brightness = |flow| / scale (clipped)."""
    u, v = flow
    hue = (np.arctan2(-v, -u) / np.pi + 1.0) / 2.0
    value = np.clip(np.hypot(u, v) / max(scale, 1e-6), 0, 1)
    rgb = matplotlib.colors.hsv_to_rgb(np.stack([hue, np.ones_like(hue), value], -1))
    if valid is not None:
        rgb[~valid] = 0.0
    return rgb


def _show_events(ax, ev: dict, h: int, w: int) -> None:
    img = np.zeros((h, w))
    np.add.at(img, (ev["y"].astype(int), ev["x"].astype(int)), np.where(ev["p"] > 0, 1.0, -1.0))
    lim = max(np.percentile(np.abs(img[img != 0]), 99), 1.0) if (img != 0).any() else 1.0
    ax.imshow(img, cmap="gray", vmin=-lim, vmax=lim)


def demo_gif() -> Path:
    """Real and v2e events, GT flow, and two networks' flow on the real events."""
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from run_eval import NetPredictor, load_run

    from evflow.eval.datasets import mvsec_unit
    from evflow.eval.windows import region_mask

    cfg = yaml.safe_load((REPO / "configs/evflow.yaml").read_text())["figures"]["demo"]
    ev_cfg = yaml.safe_load((REPO / "configs/eval_mvsec.yaml").read_text())
    paths = yaml.safe_load((REPO / "configs/paths.local.yaml").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seq = cfg["sequence"]
    region = ev_cfg["regions"][ev_cfg["sequences"][seq]["region"]]
    windows, real, _ = mvsec_unit(paths, seq, 1, split="mvsec_test", region=region)
    _, v2e, _ = mvsec_unit(paths, seq, 1, split="mvsec_test", region=region, events="v2e")
    k0 = int(round(cfg["position"] * (len(windows) - 1)))
    h, w = real.height, real.width
    inside = region_mask(region, h, w)
    nets = []
    for run_id in cfg["runs"]:
        model, info = load_run(Path(paths["outputs"]["runs"]) / "train" / run_id, device)
        nets.append((info["arm"], NetPredictor(model, info["representation"], h, w, device)))
    data = []
    for win in windows[k0:k0 + int(cfg["n_windows"])]:
        ev = real.slicer.get_events(win.t_start_us, win.t_end_us)
        sim = v2e.slicer.get_events(win.t_start_us, win.t_end_us)
        data.append((ev, sim, *real.gt(win), [(arm, net(win, ev)) for arm, net in nets]))
    scale = float(np.percentile(np.concatenate([np.hypot(*d[2])[d[3]] for d in data]), 99))
    yy, xx = np.mgrid[-1:1:121j, -1:1:121j]
    wheel = flow_rgb(np.stack([xx, yy]) * scale, scale, np.hypot(xx, yy) <= 1)
    frames = []
    for ev, sim, gt, valid, preds in data:
        fig, grid = plt.subplots(2, 3, figsize=(10.5, 5.5), facecolor="white")
        _show_events(grid[0, 0], ev, h, w)
        grid[0, 0].set_title("real DVS events", fontsize=9)
        _show_events(grid[0, 1], sim, h, w)
        grid[0, 1].set_title("v2e(APS) events, same window", fontsize=9)
        grid[0, 2].imshow(flow_rgb(gt, scale, valid))
        grid[0, 2].set_title("ground-truth flow (valid px)", fontsize=9)
        for ax, (arm, flow) in zip(grid[1], preds, strict=False):
            ax.imshow(flow_rgb(flow, scale, inside))
            ax.set_title(f"{arm} on real events", fontsize=9)
        grid[1, 2].imshow(wheel)
        grid[1, 2].set_title("flow colour key (hue = direction)", fontsize=9)
        for ax in grid.ravel():
            ax.set_axis_off()
        fig.tight_layout()
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        if im.width > cfg["max_width_px"]:
            im = im.resize((cfg["max_width_px"], round(im.height * cfg["max_width_px"]
                                                       / im.width)), Image.LANCZOS)
        frames.append(np.asarray(im))
    out = REPO / "assets" / "demo.gif"
    out.parent.mkdir(exist_ok=True)
    imageio.mimsave(out, frames, duration=1000 * float(cfg["frame_s"]), loop=0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", action="store_true", help="draw assets/demo.gif instead")
    args = ap.parse_args(argv)
    for f in ([demo_gif] if args.demo else [gap_figure, epe_figure, clutter_figure]):
        print(f"wrote {f().relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

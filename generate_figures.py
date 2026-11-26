"""
generate_figures.py
===================
Result figures of the paper (vector PDF, LaTeX fonts), saved to
figures_<campaign>/. They are computed only from the evaluation JSON files and
the training curves; no simulation is run.

    fig_v6_training.pdf        ENS of the intermediate checkpoints
    fig_v6_stability.pdf       KL divergence between successive policies
    fig_v6_main.pdf            ENS per scenario and critical load served, 33-bus feeder
    fig_v6_ablation.pdf        ablation of the physics-informed formulation
    fig_v6_generalization.pdf  zero-shot transfer to the 69-bus feeder and DER placements

Usage: python3 generate_figures.py      (paper: campaign v6, corrected greedy heuristic; requires LaTeX)
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "figures_v6")   # reset from --campaign in __main__
SEEDS10 = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
SEEDS5 = SEEDS10[:5]
SCEN = ["ALERT", "STORM", "HURRICANE"]
SCEN_LABEL = {"ALERT": "Alert", "STORM": "Storm", "HURRICANE": "Hurricane"}
TEXTW = 16.6 / 2.54          # text width (in), A4 with 2.2 cm margins

# Okabe-Ito (colour-blind safe)
C = {"hindsight_oracle": "#999999", "rolling_optimizer": "#56B4E9", "greedy_v2": "#E69F00",
     "mappo_gnn_pirl": "#0072B2", "mlp_mappo": "#009E73", "joint_ppo": "#CC79A7",
     "zs33_mappo_gnn_pirl": "#0072B2", "zs33_joint_ppo": "#CC79A7",
     "greedy_fixed": "#E69F00",
     "no_island_action": "#D55E00", "no_action_mask": "#F0E442", "no_physics": "#009E73"}
LABEL = {"hindsight_oracle": "Hindsight oracle", "rolling_optimizer": "Causal optimizer",
         "greedy_v2": "Greedy heuristic", "greedy_fixed": "Greedy heuristic", "mappo_gnn_pirl": "MAPPO-GNN-PIRL",
         "mlp_mappo": "MAPPO-MLP", "joint_ppo": "Joint PPO",
         "zs33_mappo_gnn_pirl": "MAPPO-GNN-PIRL (zero-shot)", "zs33_joint_ppo": "Joint PPO (zero-shot)",
         "no_island_action": "w/o island-deficit action", "no_action_mask": "w/o radiality mask",
         "no_physics": "w/o reward penalty"}
HATCH = {"hindsight_oracle": "//"}

# campaign and greedy heuristic (set by --campaign / --greedy)
CAMP, G = "v6", "greedy_fixed"

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def _alert100(raw_dir: str, scen: str) -> str:
    """In Alert, uses the evaluation with 100 events per seed (evaluation_results_<campaign>_alert100*)
    when it exists; 20 events per seed in the other scenarios."""
    if scen != "ALERT":
        return raw_dir
    rel = os.path.relpath(raw_dir, ROOT)
    for src, dst in ((f"evaluation_results_{CAMP}_ckpt", f"evaluation_results_{CAMP}_alert100_ckpt"),
                     (f"evaluation_results_{CAMP}" + os.sep, f"evaluation_results_{CAMP}_alert100" + os.sep)):
        if rel.startswith(src):
            cand = os.path.join(ROOT, dst + rel[len(src):])
            return cand if os.path.isdir(cand) else raw_dir
    return raw_dir


def _vals(raw_dir, method, scen, key="ens_mwh", seeds=SEEDS10):
    out = []
    for s in seeds:
        p = os.path.join(_alert100(raw_dir, scen), f"{method}_seed{s}.json")
        if os.path.exists(p):
            out.append(json.load(open(p))["results"][scen]["mean"][key])
        else:
            print(f"WARNING: missing {os.path.relpath(p, ROOT)} (figure averages fewer seeds)")
    return np.array(out)


def _ci(x, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(b, [2.5, 97.5])


def _bars(ax, raw, methods, scen, key="ens_mwh", seeds=SEEDS10, scale=1.0):
    for i, m in enumerate(methods):
        v = _vals(raw, m, scen, key, seeds) * scale
        mu = v.mean(); lo, hi = _ci(v)
        ax.bar(i, mu, color=C[m], edgecolor="black", linewidth=0.4, hatch=HATCH.get(m, ""), width=0.75)
        ax.errorbar(i, mu, yerr=[[mu - lo], [hi - mu]], color="black", lw=0.7, capsize=2)
    ax.set_xticks([])
    ax.set_title(SCEN_LABEL[scen])


def _legend(fig, methods, ncol, y=1.04):
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=C[m], edgecolor="black", linewidth=0.4, hatch=HATCH.get(m, ""))
         for m in methods]
    # legend below the panels (same in all result figures)
    fig.legend(h, [LABEL[m] for m in methods], loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.2)


def _tag_panels(axs):
    """Prefixes (a), (b), ... to the panel titles."""
    for ax, t in zip(axs, "abcdefgh"):
        ax.set_title(f"({t}) " + ax.get_title())


def fig_training():
    """Learning curves: ENS of deterministic evaluations of the checkpoints, per scenario."""
    steps = [0, 30000, 60000, 90000, 120000, 150000]
    raw33 = os.path.join(ROOT, f"evaluation_results_{CAMP}", "ieee33", "raw")
    fig, axs = plt.subplots(1, 3, figsize=(TEXTW, 2.25))
    for ax, sc, tag in zip(axs, SCEN, "abc"):
        for m, ls in ((G, (0, (5, 2))), ("rolling_optimizer", (0, (1.5, 1.5)))):
            ax.axhline(_vals(raw33, m, sc).mean(), color=C[m], ls=ls, lw=1.1)
        xs, mu, lo, hi = [], [], [], []
        for k in steps[1:]:
            raw = raw33 if k == 150000 else os.path.join(ROOT, f"evaluation_results_{CAMP}_ckpt", f"step{k}", "ieee33", "raw")
            v = _vals(raw, "mappo_gnn_pirl", sc); c = _ci(v)
            xs.append(k / 1000); mu.append(v.mean()); lo.append(c[0]); hi.append(c[1])
        ax.fill_between(xs, lo, hi, color=C["mappo_gnn_pirl"], alpha=0.18, lw=0)
        ax.plot(xs, mu, color=C["mappo_gnn_pirl"], lw=1.4, marker="o", ms=3.2, mec="white", mew=0.5)
        ax.set_title(f"({tag}) {SCEN_LABEL[sc]}")
        ax.set_xlabel(r"Training steps ($\times 10^3$)")
        ax.set_xlim(25, 155); ax.set_xticks([30, 60, 90, 120, 150])
        ax.grid(color="0.92", lw=0.5); ax.set_axisbelow(True)
        lo_all = min(min(lo), _vals(raw33, "rolling_optimizer", sc).mean())
        hi_all = max(max(hi), _vals(raw33, G, sc).mean())
        pad = 0.12 * (hi_all - lo_all)
        ax.set_ylim(max(0, lo_all - pad), hi_all + pad)
    axs[0].set_ylabel("ENS per event (MWh)")
    hl = [plt.Line2D([0], [0], color=C["mappo_gnn_pirl"], lw=1.4, marker="o", ms=3.2, mec="white", mew=0.5),
          plt.Line2D([0], [0], color=C[G], ls=(0, (5, 2)), lw=1.1),
          plt.Line2D([0], [0], color=C["rolling_optimizer"], ls=(0, (1.5, 1.5)), lw=1.1)]
    fig.legend(hl, [r"MAPPO-GNN-PIRL checkpoints (mean, 95\% CI)", "Greedy heuristic", "Causal optimizer"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, handlelength=2.4, columnspacing=2.0)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.10, 1, 1))
    fig.savefig(os.path.join(OUT, f"fig_{CAMP}_training.pdf")); plt.close(fig)


def fig_stability():
    """KL between successive policies, aggregated in blocks of 25 updates (all seeds)."""
    K, st = [], None
    for f in sorted(glob.glob(os.path.join(ROOT, f"training_results_{CAMP}", "ieee33", "mappo_gnn_pirl", "seed*_curve.json"))):
        u = json.load(open(f))["updates"]
        K.append([d["kl"] for d in u]); st = [d["step"] for d in u]
    L = min(len(k) for k in K)
    sx = np.array(st[:L]) / 1000
    B = 25; nb = L // B
    bx = sx[:nb * B].reshape(nb, B).mean(1)
    A = np.stack([k[:L] for k in K])
    blk = A[:, :nb * B].reshape(A.shape[0], nb, B).transpose(1, 0, 2).reshape(nb, -1)
    fig, ax = plt.subplots(figsize=(TEXTW * 0.55, 2.45))
    c_out, c_iqr = "#C6DBEF", "#6BAED6"                          # tons claramente distintos (escala Blues)
    ax.fill_between(bx, np.percentile(blk, 10, 1), np.percentile(blk, 90, 1), color=c_out, lw=0,
                    label="10th--90th percentile")
    ax.fill_between(bx, np.percentile(blk, 25, 1), np.percentile(blk, 75, 1), color=c_iqr, lw=0,
                    label="interquartile range")
    ax.plot(bx, np.median(blk, 1), color="#08306B", lw=1.3, label="median")
    ax.axhline(0.03, color="black", ls=(0, (5, 2)), lw=0.9, label=r"early-stopping threshold ($\delta_{\mathrm{KL}}=0.03$)")
    ax.set_xlabel(r"Training steps ($\times 10^3$)"); ax.set_ylabel("KL divergence")
    ax.set_xlim(0, 150); ax.set_xticks([0, 30, 60, 90, 120, 150]); ax.set_ylim(0, 0.035)
    ax.grid(color="0.92", lw=0.5); ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=6.5, columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(os.path.join(OUT, f"fig_{CAMP}_stability.pdf")); plt.close(fig)


def fig_main():
    raw = os.path.join(ROOT, f"evaluation_results_{CAMP}", "ieee33", "raw")
    methods = ["hindsight_oracle", "rolling_optimizer", "mappo_gnn_pirl", "mlp_mappo", "joint_ppo", G]
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 2.15), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for ax, sc in zip(axs[:3], SCEN):
        _bars(ax, raw, methods, sc)
    axs[0].set_ylabel("ENS per event (MWh)")
    # critical load served (Storm and Hurricane)
    ax = axs[3]; w = 0.13
    for j, sc in enumerate(["STORM", "HURRICANE"]):
        for i, m in enumerate(methods):
            v = _vals(raw, m, sc, "mean_critical_served_fraction") * 100
            mu = v.mean(); lo, hi = _ci(v)
            xx = j + (i - (len(methods) - 1) / 2) * w
            ax.bar(xx, mu, width=w, color=C[m], edgecolor="black", linewidth=0.4, hatch=HATCH.get(m, ""))
            ax.errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], color="black", lw=0.6, capsize=1.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Storm", "Hurricane"])
    ax.set_ylabel(r"Critical load served (\%)"); ax.set_ylim(30, 100); ax.set_title("Critical loads")
    _legend(fig, methods, ncol=6)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.10, 1, 1))
    _tag_panels(axs)
    fig.savefig(os.path.join(OUT, f"fig_{CAMP}_main.pdf")); plt.close(fig)


def fig_ablation():
    raw = os.path.join(ROOT, f"evaluation_results_{CAMP}", "ieee33", "raw")
    methods = ["mappo_gnn_pirl", "no_island_action", "no_action_mask", "no_physics"]
    fig, axs = plt.subplots(1, 3, figsize=(TEXTW * 0.82, 2.05))
    for ax, sc in zip(axs, SCEN):
        _bars(ax, raw, methods, sc, seeds=SEEDS5)
        g = _vals(raw, G, sc, seeds=SEEDS5).mean()
        ax.axhline(g, color=C[G], ls="--", lw=0.9)
    axs[0].set_ylabel("ENS per event (MWh)")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=C[m], edgecolor="black", linewidth=0.4) for m in methods]
    h.append(plt.Line2D([0], [0], color=C[G], ls="--", lw=0.9))
    fig.legend(h, [LABEL[m] for m in methods] + ["Greedy heuristic"], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.11, 1, 1))
    _tag_panels(axs)
    fig.savefig(os.path.join(OUT, f"fig_{CAMP}_ablation.pdf")); plt.close(fig)


def fig_generalization():
    """(a-c) IEEE 69-bus with policies trained on the 33-bus feeder; (d) Storm on the 33-bus feeder with other DG/EMES placements."""
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 2.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    raw69 = os.path.join(ROOT, f"evaluation_results_{CAMP}", "ieee69", "raw")
    m69 = ["hindsight_oracle", "rolling_optimizer", "zs33_mappo_gnn_pirl", "zs33_joint_ppo", G]
    for ax, sc in zip(axs[:3], SCEN):
        _bars(ax, raw69, m69, sc)
        ax.set_title(f"69-bus, {SCEN_LABEL[sc]}")
    axs[0].set_ylabel("ENS per event (MWh)")
    ax = axs[3]
    places = [("base", "Ref."), ("midpath", "Mid"), ("swapped", "Swap"), ("random", "Rand.")]
    mp = ["rolling_optimizer", "mappo_gnn_pirl", "mlp_mappo", G]; w = 0.19
    for j, (p, _) in enumerate(places):
        raw = (os.path.join(ROOT, f"evaluation_results_{CAMP}", "ieee33", "raw") if p == "base"
               else os.path.join(ROOT, f"evaluation_results_{CAMP}_placement_{p}", "ieee33", "raw"))
        for i, m in enumerate(mp):
            v = _vals(raw, m, "STORM"); mu = v.mean(); lo, hi = _ci(v)
            xx = j + (i - (len(mp) - 1) / 2) * w
            ax.bar(xx, mu, width=w, color=C[m], edgecolor="black", linewidth=0.4)
            ax.errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], color="black", lw=0.6, capsize=1.2)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in places])
    ax.set_title("33-bus, Storm, DER placements")
    allm = ["hindsight_oracle", "rolling_optimizer", "mappo_gnn_pirl", "mlp_mappo", "joint_ppo", G]
    _legend(fig, allm, ncol=6)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.10, 1, 1))
    _tag_panels(axs)
    fig.savefig(os.path.join(OUT, f"fig_{CAMP}_generalization.pdf")); plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", default=["training", "stability", "main", "ablation", "generalization"])
    ap.add_argument("--campaign", default="v6")
    ap.add_argument("--greedy", default="greedy_fixed", choices=["greedy_v2", "greedy_fixed"])
    a = ap.parse_args()
    CAMP, G = a.campaign, a.greedy
    OUT = os.path.join(ROOT, f"figures_{CAMP}")
    os.makedirs(OUT, exist_ok=True)
    for name in a.figs:
        globals()["fig_" + name]()
    print("figures saved to", os.path.relpath(OUT, ROOT))

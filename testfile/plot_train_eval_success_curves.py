import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "result"
OUTPUT_ROOT = RESULT_ROOT / "eval_success_rate"

DEDUPLICATE_EPISODES = True
SAVE_FIG = True
SHOW_MODE = "no_show"
LABEL_FONT_SIZE = 11
TICK_FONT_SIZE = 11
LEGEND_FONT_SIZE = 11
linewidth = 1.2
markersize = 2

CURVES = [
    {
        "label": "Ours",
        "path": RESULT_ROOT / "warp_train_fc" / "142_eval" / "eval_success.csv",
        "color": "#1f77b4",
        "marker": "o",
        "zorder": 10,
    },
    {
        "label": "Single Frame MLP",
        "path": RESULT_ROOT / "warp_train_baseline" / "mlp_single_frame_3_eval" / "eval_success.csv",
        "color": "#ff7f0e",
        "marker": "s",
        "zorder": 2,
    },
    {
        "label": "8 Frames MLP",
        "path": RESULT_ROOT / "warp_train_baseline" / "mlp_his_obs_2_eval" / "eval_success.csv",
        "color": "#2ca02c",
        "marker": "^",
        "zorder": 2,
    },
    {
        "label": "Force Only",
        "path": RESULT_ROOT / "warp_train_baseline" / "tcn_force_only_2_eval" / "eval_success.csv",
        "color": "#9467bd",
        "marker": "v",
        "zorder": 2,
    },
    {
        "label": "Single Scale",
        "path": RESULT_ROOT / "warp_train_baseline" / "single_scale_tcn_k3_2_eval" / "eval_success.csv",
        "color": "#d62728",
        "marker": "D",
        "zorder": 2,
    },
]


def choose_serif_font():
    preferred_fonts = ["Times New Roman", "Nimbus Roman", "Liberation Serif"]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            return font_name
    return "serif"


def _parse_success_rate(row):
    if row.get("avg_success_rate_percent"):
        return float(row["avg_success_rate_percent"])
    if row.get("avg_success_rate"):
        return float(row["avg_success_rate"]) * 100.0
    if row.get("success_rate"):
        return float(row["success_rate"]) * 100.0
    raise KeyError("CSV must contain avg_success_rate_percent, avg_success_rate, or success_rate")


def load_curve(csv_path, deduplicate_episodes=True):
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing eval CSV: {csv_path}")

    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("episode"):
                continue
            rows.append((int(row["episode"]), _parse_success_rate(row)))

    if not rows:
        raise ValueError(f"No valid eval rows in: {csv_path}")

    if deduplicate_episodes:
        latest_by_episode = {}
        for episode, success_rate in rows:
            latest_by_episode[episode] = success_rate
        rows = sorted(latest_by_episode.items(), key=lambda item: item[0])

    episodes = [episode for episode, _ in rows]
    success_rates = [success_rate for _, success_rate in rows]
    return episodes, success_rates


def plot_all_curves(curves, if_save=True, show_mode="no_show"):
    plt.rcParams["font.family"] = choose_serif_font()
    plt.rcParams["font.size"] = TICK_FONT_SIZE

    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=600)

    plotted = []
    for curve in curves:
        try:
            episodes, success_rates = load_curve(
                curve["path"],
                deduplicate_episodes=DEDUPLICATE_EPISODES,
            )
        except Exception as exc:
            print(f"Skip {curve['label']}: {exc}")
            continue

        plotted.append(curve["label"])
        ax.plot(
            episodes,
            success_rates,
            label=curve["label"],
            color=curve["color"],
            marker=curve["marker"],
            markersize=markersize,
            linewidth=linewidth,
            zorder=curve.get("zorder", 2),
        )

    if not plotted:
        raise RuntimeError("No eval success curves were plotted.")

    ax.set_xlabel("Training Iterations", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel("Evaluation Success Rate (%)", fontsize=LABEL_FONT_SIZE)
    # ax.set_title("Eval Success Rate During Training", fontsize=TITLE_FONT_SIZE)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=LEGEND_FONT_SIZE)
    fig.tight_layout()

    if if_save:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        png_path = OUTPUT_ROOT / f"train_eval_success_curves_{timestamp}.png"
        pdf_path = OUTPUT_ROOT / f"train_eval_success_curves_{timestamp}.pdf"
        fig.savefig(png_path, dpi=600)
        fig.savefig(pdf_path)
        print(f"Saved PNG: {png_path}")
        print(f"Saved PDF: {pdf_path}")

    if show_mode == "show":
        plt.show()
    else:
        plt.close(fig)

    return fig


if __name__ == "__main__":
    plot_all_curves(CURVES, if_save=SAVE_FIG, show_mode=SHOW_MODE)

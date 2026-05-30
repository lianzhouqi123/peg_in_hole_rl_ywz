import csv


def plot_eval_success_curve(save_dir, if_save=False, show_mode="no_show"):
    eval_csv_path = save_dir / "eval_success.csv"
    if not eval_csv_path.exists():
        raise FileNotFoundError(f"未找到评估成功率文件: {eval_csv_path}")

    episodes = []
    success_rates = []
    with open(eval_csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            if "avg_success_rate_percent" in row and row["avg_success_rate_percent"] != "":
                success_rates.append(float(row["avg_success_rate_percent"]))
            else:
                success_rates.append(float(row["avg_success_rate"]) * 100.0)

    if not episodes:
        raise ValueError(f"评估成功率文件为空: {eval_csv_path}")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(episodes, success_rates, marker="o", linewidth=2)
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Eval Success Rate (%)")
    ax.set_title("Warp Eval Success Rate")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()

    if if_save:
        fig.savefig(save_dir / "eval_success_curve.png", dpi=200)
    if show_mode == "show":
        plt.show()
    return fig

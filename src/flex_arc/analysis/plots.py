from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_metric_bar(csv_path: str | Path, output_path: str | Path, metric: str) -> None:
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    ax = df.plot.bar(x="variant", y=metric, legend=False)
    ax.set_ylabel(metric)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

"""Display tables and inline charts from notebook-ready research summaries."""

from html import escape
from math import ceil
from pathlib import Path


def html_table(title, headers, rows) -> str:
    head = "".join(f'<th style="text-align:left">{escape(str(value))}</th>' for value in headers)
    body = "".join("<tr>" + "".join(f'<td style="text-align:left">{escape(str(value))}</td>' for value in row) + "</tr>" for row in rows)
    return f'<table><caption>{escape(title)}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def chinese_font() -> str:
    """Choose a locally installed Chinese font for Matplotlib labels."""
    from matplotlib import font_manager

    for family in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
        try:
            path = Path(font_manager.findfont(family, fallback_to_default=False))
        except ValueError:
            continue
        if path.is_file():
            return family
    raise RuntimeError("Matplotlib 未找到可用于中文图表的字体。请检查本机字体库。")


def show_series(title, x_label, y_label, labels, values) -> None:
    """Render an ordered series using the notebook's inline Matplotlib backend."""
    from IPython.display import HTML, display
    from matplotlib import pyplot as plt

    if not labels:
        display(HTML(f'<p>{escape(title)}暂无可展示的观测。</p>'))
        return
    with plt.rc_context({"font.family": chinese_font(), "axes.unicode_minus": False}):
        figure, axis = plt.subplots(figsize=(9.6, 3.5), dpi=115)
        positions = list(range(len(labels)))
        if len(labels) > 26:
            axis.plot(positions, values, color="#145682", linewidth=1.4, label=y_label)
        else:
            axis.bar(positions, values, color="#145682", label=y_label)
        stride = max(1, ceil(len(labels) / 12))
        axis.set_xticks(positions[::stride], labels[::stride], rotation=32, ha="right")
        axis.set(title=title, xlabel=x_label, ylabel=y_label)
        axis.grid(axis="y", color="#d9e2e8", alpha=0.85)
        axis.set_axisbelow(True)
        axis.legend(loc="best")
        figure.tight_layout()
        plt.show()
        plt.close(figure)


def histogram_labels(bins) -> tuple[list[str], list[int]]:
    labels, counts = [], []
    previous = "-inf"
    for item in bins:
        end = item["upper_inclusive"]
        labels.append(f"({previous}, {end}]" if end is not None else f"({previous}, inf)")
        counts.append(item["count"])
        previous = end
    return labels, counts

"""Plot heart rate, motion and short signal excerpts of one subject."""

import sys

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import config
from src.dataset import load_subject

BLUE = "#2a78d6"
DARK = "#333333"
LIGHT = "#ececec"
EXCERPT_S = 15
EXCERPT_ACTIVITIES = {1: "Sitting", 2: "Stairs"}


def find_segments(activity):
    changes = np.flatnonzero(np.diff(activity)) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(activity)]
    return [
        (int(activity[start]), start / config.ACTIVITY_HZ, end / config.ACTIVITY_HZ)
        for start, end in zip(starts, ends)
    ]


def motion_level(magnitude):
    length = config.WINDOW_LENGTH_S * config.ACC_HZ
    shift = config.WINDOW_SHIFT_S * config.ACC_HZ
    return sliding_window_view(magnitude, length)[::shift].std(axis=1)


def shade_activities(axis, segments):
    for code, start, end in segments:
        if code != 0:
            axis.axvspan(start / 60, end / 60, color=LIGHT, linewidth=0)


def label_activities(axis, segments):
    for code, start, end in segments:
        if code != 0:
            name = config.ACTIVITIES[code].replace("_", "\n")
            axis.text((start + end) / 120, 1.02, name, fontsize=9, ha="center",
                      va="bottom", transform=axis.get_xaxis_transform())


def plot_excerpt(ppg_axis, acc_axis, data, magnitude, start):
    end = start + EXCERPT_S

    ppg_time = np.arange(len(data["ppg"])) / config.PPG_HZ
    use = (ppg_time >= start) & (ppg_time < end)
    ppg_axis.plot(ppg_time[use] - start, data["ppg"][use], color=BLUE, linewidth=1.5)

    # Dashed lines mark the heartbeats found on the chest ECG.
    peaks = data["rpeaks"] / config.ECG_HZ
    for peak in peaks[(peaks >= start) & (peaks < end)]:
        ppg_axis.axvline(peak - start, color="#888888", linewidth=0.8, linestyle="--")

    acc_time = np.arange(len(magnitude)) / config.ACC_HZ
    use = (acc_time >= start) & (acc_time < end)
    acc_axis.plot(acc_time[use] - start, magnitude[use], color=DARK, linewidth=1.2)
    acc_axis.set_xlabel("Time in the excerpt (s)")


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "S1"
    data = load_subject(subject)
    magnitude = np.linalg.norm(data["acc"], axis=1)
    motion = motion_level(magnitude)
    segments = find_segments(data["activity"])

    figure = plt.figure(figsize=(12, 10), layout="constrained")
    grid = figure.add_gridspec(4, 2)
    hr_axis = figure.add_subplot(grid[0, :])
    motion_axis = figure.add_subplot(grid[1, :], sharex=hr_axis)

    # Each window is drawn at its centre.
    shift, half = config.WINDOW_SHIFT_S, config.WINDOW_LENGTH_S / 2
    hr_axis.plot((np.arange(len(data["hr"])) * shift + half) / 60, data["hr"],
                 color=BLUE, linewidth=1)
    motion_axis.plot((np.arange(len(motion)) * shift + half) / 60, motion,
                     color=DARK, linewidth=0.8)
    for axis in (hr_axis, motion_axis):
        shade_activities(axis, segments)
    label_activities(hr_axis, segments)
    hr_axis.set_xlim(0, len(data["ppg"]) / config.PPG_HZ / 60)
    hr_axis.set_ylabel("Reference HR (bpm)")
    motion_axis.set_ylabel("Motion level (g)")
    motion_axis.set_xlabel("Time (min). White areas are transitions.")

    first_acc_axis = None
    for column, (code, title) in enumerate(EXCERPT_ACTIVITIES.items()):
        # The excerpt is taken from the middle of the first segment.
        _, start, end = next(item for item in segments if item[0] == code)
        excerpt_start = (start + end - EXCERPT_S) / 2
        ppg_axis = figure.add_subplot(grid[2, column])
        acc_axis = figure.add_subplot(grid[3, column], sharex=ppg_axis,
                                      sharey=first_acc_axis)
        first_acc_axis = first_acc_axis or acc_axis
        plot_excerpt(ppg_axis, acc_axis, data, magnitude, excerpt_start)
        ppg_axis.set_title(f"{title}, from minute {excerpt_start / 60:.1f}",
                           loc="left", fontsize=11)
        ppg_axis.set_ylabel("PPG (a.u.)\ndashed: ECG beats")
        acc_axis.set_ylabel("Acceleration\nmagnitude (g)")
        acc_axis.set_xlim(0, EXCERPT_S)

    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"PPG-DaLiA, subject {subject}", fontsize=13)

    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / f"overview_{subject}.png"
    figure.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
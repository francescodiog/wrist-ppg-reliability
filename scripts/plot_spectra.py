import sys

import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.preprocessing import clean_windows, power_spectrum
from src.windows import load_windows

BLUE = "#2a78d6"
DARK = "#555555"
ACTIVITY_CODES = [1, 2, 7, 4]  # sitting, stairs, walking, cycling


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "S1"
    windows = load_windows(subject)
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True,
                                layout="constrained")

    for axis, code in zip(axes.flat, ACTIVITY_CODES):
        of_activity = np.flatnonzero(windows["activity"] == code)
        i = of_activity[len(of_activity) // 2]
        ppg, acc = windows["ppg"][i: i + 1], windows["acc"][i: i + 1]

        bpm, ppg_power = power_spectrum(clean_windows(ppg, config.PPG_HZ), config.PPG_HZ)
        _, acc_power = power_spectrum(clean_windows(acc, config.ACC_HZ), config.ACC_HZ)
        ppg_power = ppg_power[0]
        acc_power = acc_power[0].sum(axis=1)  # sum of the three axes
        motion = np.linalg.norm(acc[0], axis=1).std()
        hr = windows["hr"][i]

        axis.plot(bpm, acc_power / acc_power.max(), color=DARK, linewidth=1.5,
                  label="Accelerometer")
        axis.plot(bpm, ppg_power / ppg_power.max(), color=BLUE, linewidth=2, label="PPG")
        axis.axvline(hr, color="black", linestyle="--", linewidth=1.2, label="Reference HR")
        axis.set_title(f"{config.ACTIVITIES[code].capitalize()}: HR {hr:.0f} bpm, "
                       f"motion {motion:.2f} g", loc="left", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
        print(f"{config.ACTIVITIES[code]:<9} minute {i * config.WINDOW_SHIFT_S / 60:6.1f}"
              f"  HR {hr:5.1f}  PPG peak {bpm[ppg_power.argmax()]:5.0f}"
              f"  accelerometer peak {bpm[acc_power.argmax()]:5.0f}"
              f"  motion {motion:.3f} g")

    axes[0, 0].set_xlim(bpm[0], bpm[-1])
    axes[0, 0].set_ylim(0, 1.05)
    for axis in axes[1]:
        axis.set_xlabel("Frequency (per minute)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Power (relative to maximum)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right",
                  ncols=3, frameon=False)
    figure.suptitle(f"Spectra of one 8 s window per activity, subject {subject}",
                    x=0.01, ha="left", fontsize=13)

    path = config.FIGURE_DIR / f"spectra_{subject}.png"
    figure.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
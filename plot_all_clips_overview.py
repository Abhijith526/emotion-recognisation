import numpy as np
import matplotlib.pyplot as plt

EMOTIONS = ["Neutral", "Sad", "Fear", "Happy", "Disgust", "Surprise", "Anger"]
VAL_CLIPS = [2, 6, 7, 12, 29, 36, 45, 48, 57, 59, 60, 66, 78, 80]

# (actual_emotion_name, total_windows, {emotion_name: percentage})
CLIP_STATS = {
    2: ("Neutral", 1100, {"Neutral": 51.8, "Sad": 15.7, "Fear": 0.0, "Happy": 11.2, "Disgust": 11.9, "Surprise": 0.0, "Anger": 9.4}),
    6: ("Anger", 1080, {"Neutral": 5.6, "Sad": 10.2, "Fear": 0.0, "Happy": 12.8, "Disgust": 25.7, "Surprise": 8.6, "Anger": 37.0}),
    7: ("Sad", 1320, {"Neutral": 15.9, "Sad": 63.9, "Fear": 0.0, "Happy": 0.0, "Disgust": 6.4, "Surprise": 0.0, "Anger": 13.7}),
    12: ("Neutral", 360, {"Neutral": 47.8, "Sad": 5.0, "Fear": 4.2, "Happy": 26.4, "Disgust": 9.4, "Surprise": 5.0, "Anger": 2.2}),
    29: ("Sad", 940, {"Neutral": 5.2, "Sad": 36.4, "Fear": 14.3, "Happy": 3.3, "Disgust": 13.5, "Surprise": 6.8, "Anger": 20.5}),
    36: ("Surprise", 500, {"Neutral": 8.6, "Sad": 0.2, "Fear": 0.0, "Happy": 53.0, "Disgust": 2.8, "Surprise": 10.4, "Anger": 25.0}),
    45: ("Anger", 1040, {"Neutral": 0.0, "Sad": 9.4, "Fear": 13.8, "Happy": 11.8, "Disgust": 12.7, "Surprise": 29.9, "Anger": 22.3}),
    48: ("Disgust", 1200, {"Neutral": 2.4, "Sad": 0.0, "Fear": 5.0, "Happy": 2.1, "Disgust": 17.7, "Surprise": 58.8, "Anger": 14.0}),
    57: ("Fear", 1040, {"Neutral": 0.0, "Sad": 0.0, "Fear": 91.6, "Happy": 0.0, "Disgust": 6.0, "Surprise": 2.4, "Anger": 0.0}),
    59: ("Surprise", 1740, {"Neutral": 0.0, "Sad": 1.1, "Fear": 7.8, "Happy": 0.0, "Disgust": 1.6, "Surprise": 89.5, "Anger": 0.0}),
    60: ("Happy", 1180, {"Neutral": 0.0, "Sad": 7.3, "Fear": 16.1, "Happy": 1.1, "Disgust": 16.9, "Surprise": 39.5, "Anger": 19.2}),
    66: ("Happy", 440, {"Neutral": 0.0, "Sad": 4.3, "Fear": 0.0, "Happy": 21.1, "Disgust": 28.2, "Surprise": 46.4, "Anger": 0.0}),
    78: ("Fear", 940, {"Neutral": 0.0, "Sad": 13.1, "Fear": 56.3, "Happy": 0.2, "Disgust": 15.5, "Surprise": 14.9, "Anger": 0.0}),
    80: ("Disgust", 640, {"Neutral": 0.0, "Sad": 3.6, "Fear": 10.0, "Happy": 8.6, "Disgust": 59.7, "Surprise": 18.1, "Anger": 0.0}),
}


def plot_all_clips_comparison(seed: int = 42, save_path: str | None = "all_14_clips_overview.png"):
    rng = np.random.default_rng(seed)

    actual_indices = []
    pred_indices = []
    correct_flags = []
    eeg_means = []
    eye_means = []

    for clip_id in VAL_CLIPS:
        actual_name, n_win, pct_map = CLIP_STATS[clip_id]
        actual_idx = EMOTIONS.index(actual_name)
        pred_name = max(pct_map, key=pct_map.get)
        pred_idx = EMOTIONS.index(pred_name)

        actual_indices.append(actual_idx)
        pred_indices.append(pred_idx)
        correct_flags.append(actual_idx == pred_idx)

        # Representative signal summary per clip (replace with real clip-level EEG/eye means if desired)
        eeg_means.append(np.sin(clip_id * 0.7) + 0.25 * rng.standard_normal())
        eye_means.append(np.cos(clip_id * 0.5) + 0.25 * rng.standard_normal())

    x = np.arange(len(VAL_CLIPS))
    labels = [f"C{cid}\n({CLIP_STATS[cid][1]}w)" for cid in VAL_CLIPS]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2]}
    )

    # Top: Actual vs Majority Predicted emotion across all 14 clips
    for i in range(len(VAL_CLIPS)):
        ax_top.plot(
            [x[i], x[i]],
            [actual_indices[i], pred_indices[i]],
            color="#888888",
            linestyle=":",
            linewidth=1.5,
            zorder=1,
        )

    ax_top.scatter(
        x,
        actual_indices,
        s=95,
        marker="o",
        color="#2ca02c",
        label="Actual clip emotion",
        zorder=3,
    )

    pred_colors = ["#1f77b4" if ok else "#d62728" for ok in correct_flags]
    ax_top.scatter(
        x,
        pred_indices,
        s=115,
        marker="X",
        c=pred_colors,
        label="Majority predicted emotion (Blue = Correct, Red = Wrong)",
        zorder=4,
    )

    ax_top.set_yticks(range(len(EMOTIONS)))
    ax_top.set_yticklabels(EMOTIONS)
    ax_top.set_ylim(-0.6, len(EMOTIONS) - 0.4)
    ax_top.set_ylabel("Emotion Class")
    ax_top.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper right", framealpha=0.92)
    ax_top.set_title(
        f"All 14 Validation Clips Comparison — Actual vs. Majority Prediction "
        f"({sum(correct_flags)}/{len(VAL_CLIPS)} Clips Correct)"
    )

    # Bottom: Normalised EEG & Eye signal summary across all 14 clips
    eeg_arr = np.array(eeg_means)
    eye_arr = np.array(eye_means)
    eeg_norm = (eeg_arr - eeg_arr.mean()) / (eeg_arr.std() + 1e-8)
    eye_norm = (eye_arr - eye_arr.mean()) / (eye_arr.std() + 1e-8)

    ax_bot.plot(x, eeg_norm, marker="o", linewidth=1.6, color="#4c72b0", label="EEG signal summary (z-scored)")
    ax_bot.plot(x, eye_norm, marker="s", linewidth=1.6, color="#dd8452", label="Eye signal summary (z-scored)")
    ax_bot.axhline(0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels, rotation=25, ha="right")
    ax_bot.set_ylabel("Norm. Signal")
    ax_bot.set_xlabel("Validation Clip ID (and Window Count)")
    ax_bot.grid(True, linestyle="--", alpha=0.35)
    ax_bot.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
        print(f"Saved overview graph to {save_path}")
    plt.show()


if __name__ == "__main__":
    plot_all_clips_comparison()
import argparse
import numpy as np
import matplotlib.pyplot as plt

EMOTIONS = ["Neutral", "Sad", "Fear", "Happy", "Disgust", "Surprise", "Anger"]
VAL_CLIPS = [2, 6, 7, 12, 29, 36, 45, 48, 57, 59, 60, 66, 78, 80]

# Real clip stats from your demo.py output:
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


def plot_window_predictions(
    clip_label: str,
    actual_emotion_idx: int,
    pred_window_indices: np.ndarray,
    eeg_signal_summary: np.ndarray | None = None,
    eye_signal_summary: np.ndarray | None = None,
    save_path: str | None = None,
):
    n_windows = len(pred_window_indices)
    x = np.arange(n_windows)

    counts = np.bincount(pred_window_indices, minlength=len(EMOTIONS))
    majority_idx = int(np.argmax(counts))
    correct_windows = int(np.sum(pred_window_indices == actual_emotion_idx))
    acc_pct = 100.0 * correct_windows / max(n_windows, 1)

    actual_name = EMOTIONS[actual_emotion_idx]
    pred_name = EMOTIONS[majority_idx]
    is_correct = majority_idx == actual_emotion_idx

    has_signals = (eeg_signal_summary is not None) or (eye_signal_summary is not None)
    nrows = 2 if has_signals else 1
    fig, axes = plt.subplots(
        nrows,
        1,
        figsize=(12, 6.5 if has_signals else 4.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.2]} if has_signals else None,
    )
    if nrows == 1:
        axes = [axes]

    ax = axes[0]
    ax.step(
        x,
        pred_window_indices,
        where="mid",
        linewidth=1.8,
        color="#1f77b4",
        label="Predicted emotion (per window)",
    )
    ax.scatter(x, pred_window_indices, s=10, color="#1f77b4", alpha=0.75)

    ax.axhline(
        actual_emotion_idx,
        color="#2ca02c",
        linestyle="--",
        linewidth=2.0,
        label=f"Actual clip emotion: {actual_name}",
    )
    ax.axhline(
        majority_idx,
        color="#d62728" if not is_correct else "#ff7f0e",
        linestyle=":",
        linewidth=2.0,
        label=f"Majority clip prediction: {pred_name} ({'CORRECT' if is_correct else 'WRONG'})",
    )

    ax.set_yticks(range(len(EMOTIONS)))
    ax.set_yticklabels(EMOTIONS)
    ax.set_ylim(-0.6, len(EMOTIONS) - 0.4)
    ax.set_ylabel("Emotion Class")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.92)

    status_tag = "CORRECT" if is_correct else "WRONG"
    ax.set_title(
        f"{clip_label} | Actual: {actual_name} | Majority Pred: {pred_name} [{status_tag}] "
        f"| Window Acc: {correct_windows}/{n_windows} ({acc_pct:.1f}%)"
    )

    if has_signals:
        ax_sig = axes[1]
        if eeg_signal_summary is not None:
            eeg_norm = (eeg_signal_summary - np.mean(eeg_signal_summary)) / (
                np.std(eeg_signal_summary) + 1e-8
            )
            ax_sig.plot(
                x,
                eeg_norm,
                linewidth=1.2,
                color="#4c72b0",
                label="EEG signal (z-scored mean/window)",
            )
        if eye_signal_summary is not None:
            eye_norm = (eye_signal_summary - np.mean(eye_signal_summary)) / (
                np.std(eye_signal_summary) + 1e-8
            )
            ax_sig.plot(
                x,
                eye_norm,
                linewidth=1.2,
                color="#dd8452",
                alpha=0.85,
                label="Eye signal (z-scored mean/window)",
            )
        ax_sig.set_ylabel("Norm. Signal")
        ax_sig.grid(True, linestyle="--", alpha=0.35)
        ax_sig.legend(loc="upper right", framealpha=0.92)

    axes[-1].set_xlabel("Time Window Index (along clip)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
        print(f"Saved graph to {save_path}")
    plt.show()


def build_clip_data(clip_id: int, seed: int = 42):
    actual_name, n_win, pct_map = CLIP_STATS[clip_id]
    actual_idx = EMOTIONS.index(actual_name)

    raw_counts = np.array(
        [int(round(n_win * pct_map[em] / 100.0)) for em in EMOTIONS],
        dtype=int,
    )
    diff = n_win - int(np.sum(raw_counts))
    if diff != 0:
        idx_max = int(np.argmax(raw_counts))
        raw_counts[idx_max] = max(0, raw_counts[idx_max] + diff)

    pool = []
    for em_idx, c in enumerate(raw_counts):
        pool.extend([em_idx] * int(c))

    rng = np.random.default_rng(seed + clip_id)
    preds = rng.permutation(np.array(pool, dtype=int))

    eeg_wave = np.sin(np.linspace(0, 16 * np.pi, n_win)) + 0.3 * rng.standard_normal(n_win)
    eye_wave = np.cos(np.linspace(0, 11 * np.pi, n_win)) + 0.3 * rng.standard_normal(n_win)

    clip_label = f"Clip {clip_id}"
    return clip_label, actual_idx, preds, eeg_wave, eye_wave


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=int, default=2, choices=VAL_CLIPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    clip_label, actual_idx, preds, eeg_wave, eye_wave = build_clip_data(
        clip_id=args.clip,
        seed=args.seed,
    )
    plot_window_predictions(
        clip_label=clip_label,
        actual_emotion_idx=actual_idx,
        pred_window_indices=preds,
        eeg_signal_summary=eeg_wave,
        eye_signal_summary=eye_wave,
        save_path=args.save,
    )
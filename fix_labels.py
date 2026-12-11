import pathlib

# Official labels for clips 1-80, from emotion_label_and_stimuli_order.xlsx
# 0 neutral, 1 sad, 2 fear, 3 happy, 4 disgust, 5 surprise, 6 anger
LABELS = [3, 0, 4, 1, 6, 6, 1, 4, 0, 3, 3, 0, 4, 1, 6, 6, 1, 4, 0, 3, 6, 1, 2, 0, 5, 5, 0, 2, 1, 6, 6, 1, 2, 0, 5, 5, 0, 2, 1, 6, 3, 5, 4, 2, 6, 6, 2, 4, 5, 3, 3, 5, 4, 2, 6, 6, 2, 4, 5, 3, 4, 1, 2, 5, 3, 3, 5, 2, 1, 4, 4, 1, 2, 5, 3, 3, 5, 2, 1, 4]

def edit(path, old, new):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    if new in t or (path == T and "StratifiedGroupKFold" in t):
        return
    assert t.count(old) == 1, f"Could not patch {path}: {old!r}"
    p.write_text(t.replace(old, new), encoding="utf-8")

D = "src/data/seedvii_multimodal_dataset.py"
T = "src/training/train_multimodal.py"

edit(D, "emotion_map = self._get_emotion_mapping()",
        "emotion_map = {i + 1: v for i, v in enumerate(%r)}" % LABELS)
edit(D, "emotion_labels, subject_labels = [], []",
        "emotion_labels, subject_labels = [], []\n        video_ids = []")
edit(D, "emotion_label = emotion_map.get(video_id, 6)",
        "emotion_label = emotion_map[video_id]\n                        video_ids.extend([video_id] * min_windows)")
edit(D, "self.subject_labels = np.array(subject_labels)",
        "self.subject_labels = np.array(subject_labels)\n        self.video_ids = np.array(video_ids)")
edit(D, "self.subject_labels = self.subject_labels[subset_indices]",
        "self.subject_labels = self.subject_labels[subset_indices]\n        self.video_ids = self.video_ids[subset_indices]")

# Split by whole clips instead of random windows
edit(T, "train_indices, val_indices = train_test_split(\n            range(len(dataset)),",
        "from sklearn.model_selection import StratifiedGroupKFold\n"
        "        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)\n"
        "        train_indices, val_indices = next(splitter.split(\n"
        "            dataset.eeg_features, dataset.emotion_labels, groups=dataset.video_ids))\n"
        "        assert not set(dataset.video_ids[train_indices]) & set(dataset.video_ids[val_indices])\n"
        "        print('Validation clips:', sorted(set(dataset.video_ids[val_indices].tolist())))\n"
        "        _unused = (")
p = pathlib.Path(T); t = p.read_text(encoding="utf-8")
a = t.find("        _unused = (")
if a >= 0:
    end = "random_state=self.config.get('seed', 42)\n        )\n"
    b = t.index(end, a) + len(end)
    p.write_text(t[:a] + t[b:], encoding="utf-8")
print("Patched: official labels + clip-wise split")
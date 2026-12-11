import pathlib

def edit(path, old, new):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    if new not in t:
        assert t.count(old) == 1, f"Could not patch {path}: {old!r}"
        p.write_text(t.replace(old, new), encoding="utf-8")

edit("src/data/seedvii_multimodal_dataset.py",
     "self.video_ids = np.array(video_ids)\n",
     "self.video_ids = np.array(video_ids)\n"
     "        for s in np.unique(self.subject_labels):\n"
     "            m = self.subject_labels == s\n"
     "            for X in (self.eeg_features, self.eye_features):\n"
     "                X[m] = (X[m] - X[m].mean(axis=0)) / (X[m].std(axis=0) + 1e-8)\n"
     "        print('Per-subject normalisation applied')\n")

edit("run.py",
     '"batch_size": 32, "num_workers": 0}',
     '"batch_size": 128, "num_workers": 0,\n'
     '           "learning_rate": 1e-4, "weight_decay": 0.05}')
print("Patched: normalisation + new training settings")

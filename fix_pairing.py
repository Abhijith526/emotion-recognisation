import pathlib

def edit(path, old, new):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    if new in t:
        return
    assert t.count(old) == 1, f"Could not patch {path}: {old!r}"
    p.write_text(t.replace(old, new), encoding="utf-8")

D = "src/data/seedvii_multimodal_dataset.py"
# match eye file by exact name (before: substring match paired EEG 2-9 with eye 12-19)
edit(D, "if subject_name in os.path.basename(eye_file):",
        "if os.path.splitext(os.path.basename(eye_file))[0] == subject_name:")
edit(D, "                if eye_file:\n                    eye_mat = sio.loadmat(eye_file)",
        "                if eye_file:\n"
        "                    print(f\"    EEG {os.path.basename(eeg_file)} <-> eye {os.path.basename(eye_file)}\")\n"
        "                    eye_mat = sio.loadmat(eye_file)")
print("Patched: EEG and eye files are now paired by exact name")
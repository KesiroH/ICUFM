"""Shared event encoding for compact pretraining caches built from canonical quads."""
from .dataloader import CAT_CLASSES

def _build_v3_split(x, indices, lab_bin_funcs, label_fn, window=48):
    """Build split from v3 format quads data."""
    data = []
    for idx in indices:
        for j in range(len(x[idx])):
            window_idx = None
            for k in range(len(x[idx][j])):
                if x[idx][j][k][0] < window:
                    window_idx = k
                else:
                    break
            if window_idx is None:
                continue

            labs = []
            cat_value_names = []
            binned_values = []
            times = []
            for k in range(window_idx + 1):
                evt = x[idx][j][k]
                times.append(evt[0])
                if evt[1] in CAT_CLASSES:
                    labs.append(evt[1])              # class name -> lab_embed
                    cat_value_names.append(evt[2])   # feature name -> cat_value_raw
                    binned_values.append(0)           # placeholder
                else:
                    lab_name = evt[1] + " " + evt[3] if evt[3] else evt[1]
                    labs.append(lab_name)
                    cat_value_names.append(None)
                    raw = evt[2]
                    fn = lab_bin_funcs.get(lab_name)
                    try:
                        v = fn(raw) if fn is not None else 0
                        binned_values.append(0 if v is None else int(v))
                    except Exception:
                        binned_values.append(0)

            label = label_fn(idx, j, window_idx)
            if label is None:
                continue
            data.append({
                "time": times,
                "lab": labs,
                "cat_value_name": cat_value_names,
                "value": binned_values,
                "labels": label,
            })
    return data


def _build_vocab_v3(x):
    vocab = set()
    for i in range(len(x)):
        for j in range(len(x[i])):
            for evt in x[i][j]:
                if evt[1] in CAT_CLASSES:
                    vocab.add(evt[1])   # "Diagnosis" etc.
                    vocab.add(evt[2])   # feature name
                else:
                    lab = evt[1] + " " + evt[3] if evt[3] else evt[1]
                    vocab.add(lab)
    return list(vocab)


def _build_lab_values_v3(x, indices):
    lab_values = {}
    for i in indices:
        for j in range(len(x[i])):
            for evt in x[i][j]:
                if evt[1] in CAT_CLASSES:
                    continue
                lab = evt[1] + " " + evt[3] if evt[3] else evt[1]
                lab_values.setdefault(lab, []).append(evt[2])
    return lab_values


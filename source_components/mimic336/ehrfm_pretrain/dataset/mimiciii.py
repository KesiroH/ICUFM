import os
import pickle
from dataset.dataloader import CustomDataset, get_lab_bin_funcs, get_bin_custom, CAT_CLASSES, release_host_memory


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


def load_mimiciii_mortality(training_ratio=0.8, window=48, few_shot_ratio=1.0, pretrain=False, data_dir=None):
    data_dir = data_dir or './data/MIMIC-III'
    data = pickle.load(open(os.path.join(data_dir, 'quads_data_v3.pkl'), 'rb'))
    patient_index = pickle.load(open(os.path.join(data_dir, 'data_index.pkl'), 'rb'))

    x, y = data['x'], data['y']
    train_num = int(len(x) * training_ratio)
    val_num = int(len(x) * ((1 - training_ratio) / 2))

    vocab = _build_vocab_v3(x)
    lab_values = _build_lab_values_v3(x, patient_index[:train_num])
    lab_bin_funcs = get_lab_bin_funcs(lab_values)
    del lab_values  # free large per-value lists once bin thresholds are built

    def label_fn(idx, j, window_idx):
        return y[idx][j][1]

    if few_shot_ratio is None or few_shot_ratio >= 1.0:
        few_shot_ratio = 1.0

    train = _build_v3_split(x, patient_index[:int(train_num * few_shot_ratio)], lab_bin_funcs, label_fn, window)
    val = _build_v3_split(x, patient_index[train_num:train_num + val_num], lab_bin_funcs, label_fn, window)
    test = _build_v3_split(x, patient_index[train_num + val_num:], lab_bin_funcs, label_fn, window)

    del data, x, y, patient_index, lab_bin_funcs  # release raw pkl structures before returning
    release_host_memory()
    return CustomDataset(train, pretrain), CustomDataset(val, pretrain), CustomDataset(test, pretrain), vocab


def load_mimiciii_los(training_ratio=0.8, window=48, few_shot_ratio=1.0):
    data = pickle.load(open('./data/MIMIC-III/quads_data_v3.pkl', 'rb'))
    patient_index = pickle.load(open('./data/MIMIC-III/data_index.pkl', 'rb'))

    x, y = data['x'], data['y']
    train_num = int(len(x) * training_ratio)
    val_num = int(len(x) * ((1 - training_ratio) / 2))

    vocab = _build_vocab_v3(x)
    lab_values = _build_lab_values_v3(x, patient_index[:train_num])
    lab_bin_funcs = get_lab_bin_funcs(lab_values)

    def label_fn(idx, j, window_idx):
        if window_idx == len(x[idx][j]) - 1:
            return None
        return get_bin_custom(y[idx][j][0] - window)

    if few_shot_ratio is None or few_shot_ratio >= 1.0:
        few_shot_ratio = 1.0

    train = _build_v3_split(x, patient_index[:int(train_num * few_shot_ratio)], lab_bin_funcs, label_fn, window)
    val = _build_v3_split(x, patient_index[train_num:train_num + val_num], lab_bin_funcs, label_fn, window)
    test = _build_v3_split(x, patient_index[train_num + val_num:], lab_bin_funcs, label_fn, window)

    return CustomDataset(train), CustomDataset(val), CustomDataset(test), vocab


def load_mimiciii_readmission(training_ratio=0.8, window=48, gap=30, few_shot_ratio=1.0):
    data = pickle.load(open('./data/MIMIC-III/quads_data_v3.pkl', 'rb'))
    patient_index = pickle.load(open('./data/MIMIC-III/data_index.pkl', 'rb'))

    gap_h = gap * 24
    x, y, offset = data['x'], data['y'], data['offsets']
    train_num = int(len(x) * training_ratio)
    val_num = int(len(x) * ((1 - training_ratio) / 2))

    vocab = _build_vocab_v3(x)
    lab_values = _build_lab_values_v3(x, patient_index[:train_num])
    lab_bin_funcs = get_lab_bin_funcs(lab_values)

    def label_fn(idx, j, window_idx):
        if y[idx][j][1] or y[idx][j][0] >= gap_h:
            return None
        return 1 if j < len(x[idx]) - 1 and offset[idx][j + 1] - offset[idx][j] <= gap_h else 0

    if few_shot_ratio is None or few_shot_ratio >= 1.0:
        few_shot_ratio = 1.0

    train = _build_v3_split(x, patient_index[:int(train_num * few_shot_ratio)], lab_bin_funcs, label_fn, window)
    val = _build_v3_split(x, patient_index[train_num:train_num + val_num], lab_bin_funcs, label_fn, window)
    test = _build_v3_split(x, patient_index[train_num + val_num:], lab_bin_funcs, label_fn, window)

    return CustomDataset(train), CustomDataset(val), CustomDataset(test), vocab

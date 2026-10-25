import os
import pickle
from dataset.mimiciii import _build_v3_split, _build_vocab_v3, _build_lab_values_v3
from dataset.dataloader import CustomDataset, get_lab_bin_funcs, get_bin_custom, release_host_memory


def load_mimiciv_mortality(training_ratio=0.8, window=48, few_shot_ratio=1.0, pretrain=False, data_dir=None):
    data_dir = data_dir or './data/MIMIC-IV'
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


def load_mimiciv_los(training_ratio=0.8, window=48, few_shot_ratio=1.0):
    data = pickle.load(open('./data/MIMIC-IV/quads_data_v3.pkl', 'rb'))
    patient_index = pickle.load(open('./data/MIMIC-IV/data_index.pkl', 'rb'))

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


def load_mimiciv_readmission(training_ratio=0.8, window=48, gap=30, few_shot_ratio=1.0):
    data = pickle.load(open('./data/MIMIC-IV/quads_data_v3.pkl', 'rb'))
    patient_index = pickle.load(open('./data/MIMIC-IV/data_index.pkl', 'rb'))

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

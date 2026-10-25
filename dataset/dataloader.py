import math
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from typing import Any, Dict, List


# Original category identities (surgery/diagnosis/medication); see docs/CHINESE_SCHEMA.md.
CAT_CLASSES = {
    "手术": 1, "诊断": 2, "药物": 3,
    "process": 1, "diagnose": 2, "drug": 3,
    "Diagnosis": 1, "Procedure": 2, "Drug": 3,
}


class CustomBins:
    inf = 1e18
    bins = [(-inf, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 14), (14, +inf)]
    nbins = len(bins)


def get_bin_custom(x, nbins, one_hot=False):
    for i in range(nbins):
        a = CustomBins.bins[i][0] * 24.0
        b = CustomBins.bins[i][1] * 24.0
        if a <= x < b:
            if one_hot:
                ret = np.zeros((CustomBins.nbins,))
                ret[i] = 1
                return ret
            return i
    return None


def get_lab_bin_funcs(lab_values):
    lab_bin_funcs = {}
    for lab, vals in lab_values.items():
        if not vals:
            continue
        sorted_vals = sorted(vals)
        n = len(sorted_vals)
        min_v = sorted_vals[0]
        max_v = sorted_vals[-1]
        if min_v == max_v:
            lab_bin_funcs[lab] = (lambda v, _min=min_v: 0 if v is not None else None)
        else:
            thresholds = []
            for k in range(1, 10):
                idx = int(math.ceil(k * n / 10.0)) - 1
                if idx < 0:
                    idx = 0
                if idx > n - 1:
                    idx = n - 1
                thresholds.append(sorted_vals[idx])

            for i in range(1, len(thresholds)):
                if thresholds[i] < thresholds[i - 1]:
                    thresholds[i] = thresholds[i - 1]

            def make_fn(ths):
                def fn(v):
                    for i, t in enumerate(ths):
                        if v <= t:
                            return i
                    return 9
                return fn

            lab_bin_funcs[lab] = make_fn(thresholds)
    return lab_bin_funcs


class CustomDataset(Dataset):
    def __init__(self, data, pretrain=False):
        self.data = data
        self.pretrain = pretrain

    def prepare(self, tokenizer=None, augment_ratio=None, max_length=None):
        self.tokenizer = tokenizer
        self.augment_ratio = augment_ratio
        self.max_length = max_length
        if self.pretrain and self.max_length is not None:
            new_data = []
            for i in range(len(self.data)):
                entry = self.data[i]
                length = len(entry["time"])
                num_chunks = (length + self.max_length - 1) // self.max_length
                for chunk_idx in range(num_chunks):
                    chunk = {}
                    for key in entry.keys():
                        if type(entry[key]) is list:
                            start = chunk_idx * self.max_length
                            end = min((chunk_idx + 1) * self.max_length, length)
                            chunk[key] = entry[key][start:end]
                        else:
                            chunk[key] = entry[key]
                    if "time" in chunk:
                        chunk["length"] = len(chunk["time"])
                        if "value" in chunk:
                            chunk["time"] = torch.tensor(chunk["time"])
                    new_data.append(chunk)
            self.data = new_data
        else:
            for i in range(len(self.data)):
                for key in self.data[i].keys():
                    if type(self.data[i][key]) is list:
                        if self.max_length is not None and len(self.data[i][key]) > self.max_length:
                            self.data[i][key] = self.data[i][key][:self.max_length]
                        # lab stays as list[str]; only time is converted to tensor here.
                        if key == "time":
                            self.data[i][key] = torch.tensor(self.data[i][key])
                        # value and cat_value_name stay as list[str/int] for __getitem__ to process.
                self.data[i]["length"] = len(self.data[i]["time"])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx].copy()
        raw_lab_names = self.data[idx]["lab"]

        # ---- Step 1: Encode lab names -> Qwen3 vectors -> lab_emb tensor ----
        sample["lab"] = torch.stack(self.tokenizer.encode(sample["lab"])).type(torch.float32)

        # ---- Step 2: Detect cat_type from lab names ----
        cat_type = torch.zeros(len(raw_lab_names), dtype=torch.long)
        for i, name in enumerate(raw_lab_names):
            if name in CAT_CLASSES:
                cat_type[i] = CAT_CLASSES[name]
        sample["cat_type"] = cat_type

        # ---- Step 3: Encode cat_value_name -> Qwen3 vectors -> cat_value_raw tensor ----
        embed_dim = self.tokenizer.embed_dim
        zero_vec = torch.zeros(embed_dim)
        cat_value_names = sample.get("cat_value_name", [None] * len(raw_lab_names))
        cat_value_raw_list = []
        for name in cat_value_names:
            if name is not None:
                emb = self.tokenizer.vocab_dict.get(name)
                if emb is not None:
                    if not isinstance(emb, torch.Tensor):
                        emb = torch.tensor(emb)
                    cat_value_raw_list.append(emb)
                else:
                    cat_value_raw_list.append(zero_vec)
            else:
                cat_value_raw_list.append(zero_vec)
        try:
            sample["cat_value_raw"] = torch.stack(cat_value_raw_list).float()
        except Exception as e:
            raise RuntimeError(
                f"[CustomDataset.__getitem__] Failed to stack cat_value_raw for sample idx={idx}. "
                f"cat_value_raw_list len={len(cat_value_raw_list)}, "
                f"embed_dim={embed_dim}, first non-zero item shape: "
                f"{next((v.shape for v in cat_value_raw_list if v.shape[-1] != embed_dim), 'all ok')}. "
                f"Error: {e}"
            )
        # ---- Align with pretrain: drop raw cat_value_name after encoding ----
        del sample["cat_value_name"]

        # ---- Step 4: value handling (placeholder 0 for events, bin index for numeric) ----
        value_ids = []
        is_event_list = []
        for v in sample["value"]:
            if isinstance(v, str):
                token_id = self.tokenizer.token_to_idx.get(v, -1)
                value_ids.append(token_id)
                is_event_list.append(1)
            else:
                value_ids.append(int(v))
                is_event_list.append(0)
        sample["value"] = torch.tensor(value_ids, dtype=torch.long)
        sample["is_event"] = torch.tensor(is_event_list, dtype=torch.bool)

        if self.augment_ratio is not None and self.augment_ratio > 0:
            sample["value_mask"] = torch.rand(len(sample["value"])) < self.augment_ratio
        return sample


class MergedDataLoaderIterator:
    def __init__(self, dataloaders, shuffle=False):
        self.dataloaders = dataloaders
        self.total_length = sum(len(dataloader) for dataloader in dataloaders)
        self.current_iteration = 0
        self.index = torch.cat([torch.full((len(dataloader),), i, dtype=torch.long) for i, dataloader in enumerate(dataloaders)])
        self.shuffle = shuffle

    def __iter__(self):
        self.iterators = [iter(dataloader) for dataloader in self.dataloaders]
        if not self.shuffle:
            self.iter = iter(self.index)
        else:
            self.iter = iter(self.index[torch.randperm(self.index.size(0))])
        self.current_iteration = 0
        return self

    def __next__(self):
        if self.current_iteration >= self.total_length:
            raise StopIteration
        return next(self.iterators[next(self.iter)])

    def __len__(self):
        return self.total_length


class BalancedDataLoaderIterator:
    def __init__(self, dataloaders):
        self.dataloaders = dataloaders
        self.num_dataloaders = len(dataloaders)
        max_length = max(len(dataloader) for dataloader in dataloaders)
        self.total_length = max_length * self.num_dataloaders
        self.current_iteration = 0
        self.probabilities = torch.ones(
            self.num_dataloaders, dtype=torch.float) / self.num_dataloaders

    def __iter__(self):
        self.iterators = [iter(dataloader) for dataloader in self.dataloaders]
        self.current_iteration = 0
        return self

    def __next__(self):
        if self.current_iteration >= self.total_length:
            raise StopIteration

        chosen_index = torch.multinomial(self.probabilities, 1).item()
        try:
            sample = next(self.iterators[chosen_index])
        except StopIteration:
            self.iterators[chosen_index] = iter(self.dataloaders[chosen_index])
            sample = next(self.iterators[chosen_index])

        self.current_iteration += 1
        return sample, chosen_index

    def __len__(self):
        return self.total_length


def collate_fn(features: List[Dict[str, Any]]):
    batch = {}
    for key in features[0].keys():
        vals = [f[key] for f in features]
        if key in ["time", "lab", "value", "is_event", "value_mask", "cat_type", "cat_value_raw"]:
            batch[key] = pad_sequence(vals, batch_first=True)
        elif not isinstance(features[0][key], str):
            batch[key] = torch.tensor(vals)
    return batch





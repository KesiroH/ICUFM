import math
import os
import torch
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils.rnn import pad_sequence
from typing import Any, Dict, List
import ctypes
import gc


def release_host_memory():
    """gc.collect() + malloc_trim: Python's pymalloc keeps freed arenas as RSS,
    so after building/discarding huge interim structures the RSS stays at its
    peak and can still trigger the OOM killer. malloc_trim returns them."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


CAT_CLASSES = {"Diagnosis": 1, "Procedure": 2, "Drug": 3}
MASK_STRATEGIES = frozenset({"grouped", "eventwise_matched"})


def select_grouped_targets(times, categorical_mask, ratio, rng):
    """Select whole timestamp groups until at least ceil(L * ratio) events are covered."""
    times = np.asarray(times)
    categorical_mask = np.asarray(categorical_mask, dtype=bool)
    if times.ndim != 1 or categorical_mask.shape != times.shape:
        raise ValueError("times and categorical_mask must be equally sized one-dimensional arrays")
    if not 0 < float(ratio) <= 1:
        raise ValueError("ratio must be in (0, 1]")
    selected = np.zeros(times.size, dtype=bool)
    if times.size:
        unique_times = np.unique(times)
        target = int(np.ceil(times.size * float(ratio)))
        for position in rng.permutation(len(unique_times)):
            if int(selected.sum()) >= target:
                break
            selected |= times == unique_times[position]
    return selected & ~categorical_mask, selected & categorical_mask


def select_matched_eventwise_targets(times, categorical_mask, ratio, rng):
    """Select individual events with exactly the numerical/categorical target counts of grouped masking."""
    times = np.asarray(times)
    categorical_mask = np.asarray(categorical_mask, dtype=bool)
    grouped_num, grouped_cat = select_grouped_targets(
        times, categorical_mask, ratio, rng
    )
    value_mask = np.zeros(times.size, dtype=bool)
    cat_mask = np.zeros(times.size, dtype=bool)
    n_numeric = int(grouped_num.sum())
    n_categorical = int(grouped_cat.sum())
    if n_numeric:
        positions = np.flatnonzero(~categorical_mask)
        value_mask[rng.choice(positions, size=n_numeric, replace=False)] = True
    if n_categorical:
        positions = np.flatnonzero(categorical_mask)
        cat_mask[rng.choice(positions, size=n_categorical, replace=False)] = True
    return value_mask, cat_mask


class ReferenceTruncatedDistributedSampler(DistributedSampler):
    """Truncate using the reference world size, then distribute evenly across current ranks."""

    def __init__(self, dataset, num_replicas, rank, reference_replicas=4,
                 shuffle=True, seed=0, drop_last=True):
        if not drop_last:
            raise ValueError("Reference truncation supports only drop_last=True")
        reference_total = (len(dataset) // reference_replicas) * reference_replicas
        if reference_total % num_replicas:
            raise ValueError("Reference truncation count must be divisible by the current world size")
        self.reference_total = reference_total
        super().__init__(dataset, num_replicas=num_replicas, rank=rank,
                         shuffle=shuffle, seed=seed, drop_last=drop_last)
        self.num_samples = reference_total // num_replicas
        self.total_size = reference_total

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(
                len(self.dataset), generator=generator
            ).tolist()
        else:
            indices = list(range(len(self.dataset)))
        indices = indices[:self.reference_total]
        return iter(indices[self.rank:self.reference_total:self.num_replicas])


class CustomBins:
    inf = 1e18
    bins = [(-inf, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 14), (14, +inf)]
    nbins = len(bins)


def get_bin_custom(x, nbins=CustomBins.nbins, one_hot=False):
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
                idx = max(0, min(idx, n - 1))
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
    """Dataset for v3 quad format with cosine-distance categorical MLM."""

    def __init__(self, data, pretrain=False):
        self.data = data
        self.pretrain = pretrain
        self.cat_mask_ratio = 0.0
        self.block_mask_ratio = 0.0
        self.mask_strategy = "grouped"
        self._codified = False

    def codify(self, max_length):
        """Convert raw split entries (lists of str/float objects) to coded numpy
        arrays + chunking. No tokenizer needed. For 336h builds this cuts the
        live set from ~50G of Python objects to ~13 bytes/event."""
        self.max_length = max_length
        all_lab_tokens, all_cat_tokens = set(), set()
        for entry in self.data:
            all_lab_tokens.update(entry["lab"])
            for name in entry["cat_value_name"]:
                if name is not None:
                    all_cat_tokens.add(name)
        self._lab_strings = sorted(all_lab_tokens)
        self._cat_strings = sorted(all_cat_tokens)
        lab_code = {s: i for i, s in enumerate(self._lab_strings)}
        cat_code = {s: i + 1 for i, s in enumerate(self._cat_strings)}

        new_data = []
        for entry in self.data:
            n = len(entry["lab"])
            coded = {
                "time": np.asarray(entry["time"], dtype=np.float32),
                "value": np.asarray(entry["value"], dtype=np.int64),
                "lab_code": np.fromiter((lab_code[s] for s in entry["lab"]),
                                        dtype=np.int32, count=n),
                "cat_code": np.fromiter((0 if s is None else cat_code[s]
                                         for s in entry["cat_value_name"]),
                                        dtype=np.int32, count=n),
                "labels": entry["labels"],
            }
            if self.pretrain and max_length is not None:
                for start in range(0, n, max_length):
                    end = min(start + max_length, n)
                    chunk = {k: (v[start:end] if isinstance(v, np.ndarray) else v)
                             for k, v in coded.items()}
                    chunk["length"] = end - start
                    new_data.append(chunk)
            else:
                if max_length is not None and n > max_length:
                    coded = {k: (v[:max_length] if isinstance(v, np.ndarray) else v)
                             for k, v in coded.items()}
                coded["length"] = min(n, max_length) if max_length is not None else n
                new_data.append(coded)
        self.data = new_data
        self._codified = True
        release_host_memory()  # drop interim split lists / return arenas to OS
        print(f"  Final dataset size: {len(self.data)}", flush=True)

    def prepare(self, tokenizer=None, augment_ratio=None, max_length=None,
                cat_mask_ratio=0.25, block_mask_ratio=0.25,
                mask_strategy=None):
        self.tokenizer = tokenizer
        self.augment_ratio = augment_ratio
        self.cat_mask_ratio = float(cat_mask_ratio) if cat_mask_ratio is not None else 0.0
        # Whole-timestamp block masking: when > 0, replaces independent value/cat masking
        self.block_mask_ratio = float(block_mask_ratio) if block_mask_ratio is not None else 0.0
        if mask_strategy is None:
            mask_strategy = "grouped"
        if mask_strategy not in MASK_STRATEGIES:
            raise ValueError(f"Unknown mask_strategy: {mask_strategy}")
        self.mask_strategy = mask_strategy

        if not self._codified:
            self.codify(max_length)

        # Ensure all table tokens are in the tokenizer cache (encodes missing once)
        all_tokens = set(self._lab_strings) | set(self._cat_strings)
        missing = [t for t in all_tokens if t not in self.tokenizer.vocab_dict]
        if missing:
            print(f"  Encoding {len(missing)} new tokens (one-time)...", flush=True)
            self.tokenizer.encode(missing)
            print(f"  Done. Vocab size: {len(self.tokenizer.vocab_dict)}", flush=True)
        else:
            print(f"  All {len(all_tokens)} tokens already cached.", flush=True)

        # Pre-stacked embedding matrices for code->embedding lookup at __getitem__
        embed_dim = self.tokenizer.embed_dim

        def _emb(s):
            e = self.tokenizer.vocab_dict.get(s)
            return e if e is not None else torch.zeros(embed_dim)

        self._lab_cattype = torch.tensor(
            [CAT_CLASSES.get(s, 0) for s in self._lab_strings], dtype=torch.long)
        self._lab_emb = torch.stack([_emb(s) for s in self._lab_strings]).float()
        # cat code 0 is reserved for None (numerical events) -> zero embedding
        self._cat_emb = torch.stack(
            [torch.zeros(embed_dim)] + [_emb(s) for s in self._cat_strings]).float()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx].copy()

        lab_codes = torch.from_numpy(sample.pop("lab_code")).long()
        cat_codes = torch.from_numpy(sample.pop("cat_code")).long()
        num_events = lab_codes.numel()

        # Embedding lookup via pre-stacked tables (no per-string dict access)
        cat_type = self._lab_cattype[lab_codes]
        sample["lab"] = self._lab_emb[lab_codes]
        sample["cat_value_raw"] = self._cat_emb[cat_codes]
        sample["time"] = torch.from_numpy(sample["time"])
        sample["value"] = torch.from_numpy(sample["value"])

        if (self.pretrain
                and self.mask_strategy in {"grouped", "eventwise_matched"}
                and num_events > 0):
            # Whole-timestamp block masking: pick entire timestamps, all events at a
            # chosen timestamp are masked together, until ~block_mask_ratio of events
            # are covered. Numerical -> value_mask, categorical -> cat_pred_mask.
            sample["value"] = sample["value"].clone()
            ratio = self.block_mask_ratio or self.augment_ratio
            selector = (select_grouped_targets
                        if self.mask_strategy == "grouped"
                        else select_matched_eventwise_targets)
            value_mask, cat_pred_mask = selector(
                sample["time"].numpy(), (cat_type != 0).numpy(), ratio,
                np.random,
            )
        else:
            value_mask = np.zeros(num_events, dtype=bool)
            cat_pred_mask = np.zeros(num_events, dtype=bool)

        sample["value_mask"] = torch.tensor(value_mask, dtype=torch.bool)
        sample["cat_type"] = cat_type
        sample["cat_pred_mask"] = torch.tensor(cat_pred_mask, dtype=torch.bool)
        return sample


def save_split_cache(path, datasets):
    """Persist codified (train, val, test) CustomDatasets as compact arrays."""
    payload = [{
        "data": ds.data,
        "pretrain": ds.pretrain,
        "max_length": ds.max_length,
        "lab_strings": ds._lab_strings,
        "cat_strings": ds._cat_strings,
    } for ds in datasets]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)


def load_split_cache(path):
    """Load codified datasets saved by save_split_cache (compact arrays only;
    per-rank RSS is just the raw array bytes, no Python object explosion)."""
    out = []
    for rec in torch.load(path, map_location="cpu", weights_only=False):
        ds = CustomDataset(rec["data"], rec["pretrain"])
        ds.max_length = rec["max_length"]
        ds._lab_strings = rec["lab_strings"]
        ds._cat_strings = rec["cat_strings"]
        ds._codified = True
        out.append(ds)
    return out


class MergedDataLoaderIterator:
    def __init__(self, dataloaders, shuffle=False):
        self.dataloaders = dataloaders
        self.total_length = sum(len(dl) for dl in dataloaders)
        self.index = torch.cat([
            torch.full((len(dl),), i, dtype=torch.long)
            for i, dl in enumerate(dataloaders)
        ])
        self.shuffle = shuffle

    def __iter__(self):
        self.iterators = [iter(dl) for dl in self.dataloaders]
        if self.shuffle:
            self.iter = iter(self.index[torch.randperm(self.index.size(0))])
        else:
            self.iter = iter(self.index)
        self.current = 0
        return self

    def __next__(self):
        if self.current >= self.total_length:
            raise StopIteration
        self.current += 1
        return next(self.iterators[next(self.iter)])

    def __len__(self):
        return self.total_length


def collate_fn(features: List[Dict[str, Any]]):
    batch = {}
    pad_keys = {"time", "lab", "value", "value_mask",
                "cat_type", "cat_pred_mask", "cat_value_raw"}
    for key in features[0].keys():
        if key in pad_keys:
            batch[key] = pad_sequence([f[key] for f in features], batch_first=True)
        elif not isinstance(features[0][key], str):
            batch[key] = torch.tensor([f[key] for f in features])
    return batch

import atexit
import os
import time
from pathlib import Path

import torch

from utils.qwen_embedding import Qwen3Embedding


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]


def _inside_experiment(path: Path) -> bool:
    try:
        path.resolve().relative_to(EXPERIMENT_ROOT)
        return True
    except Exception:
        return False


def _candidate_paths(model_path=None):
    candidates = []

    env_path = os.environ.get('EHRFM_EMBED_MODEL_PATH')
    if env_path:
        candidates.append(Path(env_path).expanduser())

    if model_path:
        mp = Path(model_path).expanduser()
        if not mp.is_absolute():
            mp = EXPERIMENT_ROOT / mp
        candidates.append(mp)

    candidates.append(EXPERIMENT_ROOT / 'Qwen3-Embedding-0.6B')
    candidates.append(EXPERIMENT_ROOT / 'models' / 'Qwen3-Embedding-0.6B')
    return candidates


def _resolve_embedding_model_path(model_path=None):
    for candidate in _candidate_paths(model_path):
        try:
            c = candidate.resolve()
        except Exception:
            continue
        if _inside_experiment(c) and c.exists():
            return str(c)

    fallback = (EXPERIMENT_ROOT / 'Qwen3-Embedding-0.6B').resolve()
    return str(fallback)


class Tokenizer:
    def __init__(self, vocab=None, vocab_path=None, model_path='./Qwen3-Embedding-0.6B'):
        self.vocab_path = vocab_path
        self.vocab_dict = {}
        self.embed_dim = 1024
        self._model = None
        self._dirty = False

        if self.vocab_path and os.path.exists(self.vocab_path):
            self.vocab_dict = self._safe_load_vocab(self.vocab_path)
            self.embed_dim = self._infer_embed_dim(default=1024)

        self.model_path = _resolve_embedding_model_path(model_path)
        atexit.register(self._flush_cache)

    def _safe_load_vocab(self, path):
        try:
            if os.path.getsize(path) <= 0:
                return {}
            with open(path, 'rb') as f:
                obj = torch.load(f, map_location='cpu')
            if isinstance(obj, dict):
                return obj
        except Exception:
            return {}
        return {}

    def _ensure_model(self):
        if self._model is None:
            self._model = Qwen3Embedding(self.model_path)

    def _flush_cache(self):
        if not (self._dirty and self.vocab_path):
            return

        parent = os.path.dirname(self.vocab_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        tmp_path = '{}.tmp.{}.{}'.format(self.vocab_path, os.getpid(), int(time.time() * 1000000))
        try:
            with open(tmp_path, 'wb') as f:
                torch.save(self.vocab_dict, f)
            os.replace(tmp_path, self.vocab_path)
            self._dirty = False
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def _infer_embed_dim(self, default=1024):
        for v in self.vocab_dict.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                return int(v.shape[-1])
        return int(default)

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]

        missing = []
        seen = set()
        for t in texts:
            if t not in self.vocab_dict and t not in seen:
                missing.append(t)
                seen.add(t)

        if missing:
            self._ensure_model()
            batch_size = 64
            for i in range(0, len(missing), batch_size):
                batch = missing[i : i + batch_size]
                emb = self._model.encode(batch).detach().cpu()
                for token, vec in zip(batch, emb):
                    self.vocab_dict[token] = vec
            self.embed_dim = self._infer_embed_dim(default=self.embed_dim)
            self._dirty = True
            self._flush_cache()

        encoded = []
        for text in texts:
            emb = self.vocab_dict.get(text, None)
            if emb is None:
                emb = torch.zeros(self.embed_dim, dtype=torch.float32)
            encoded.append(emb)
        return encoded

import atexit
import os
import time
from pathlib import Path
import torch
from utils.qwen_embedding import Qwen3Embedding


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]


def _candidate_paths(model_path=None):
    candidates = []
    env_path = os.environ.get('ICUFM_EMBED_MODEL_PATH') or os.environ.get('EHRFM_EMBED_MODEL_PATH')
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
        if c.exists():
            return str(c)
    fallback = (EXPERIMENT_ROOT / 'Qwen3-Embedding-0.6B').resolve()
    return str(fallback)


def _safe_load_vocab(path):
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


class Tokenizer:
    def __init__(self, vocab=None, vocab_path=None, model_path="./Qwen3-Embedding-0.6B"):
        self.vocab_path = vocab_path
        self.model_path = _resolve_embedding_model_path(model_path)
        self.vocab_dict = {}
        self._embed_dim = 1024
        self._model = None
        self._dirty = False

        if self.vocab_path and os.path.exists(self.vocab_path):
            self.vocab_dict = _safe_load_vocab(self.vocab_path)
            self._embed_dim = self._infer_embed_dim(default=1024)
            print(f"[Tokenizer] Loaded vocab from {self.vocab_path}, size: {len(self.vocab_dict)}, embed_dim: {self._embed_dim}")
        elif vocab is not None:
            self._build_from_vocab(vocab)

        self.token_to_idx = {token: i for i, token in enumerate(self.vocab_dict.keys())}
        atexit.register(self._flush_cache)

    def _build_from_vocab(self, vocab):
        self._ensure_model()
        vocab_list = list(vocab)
        batch_size = 256
        embeds_chunks = []
        print(f"[Tokenizer] Building vocab with {len(vocab_list)} tokens using Qwen3...", flush=True)
        for i in range(0, len(vocab_list), batch_size):
            batch = vocab_list[i:i+batch_size]
            emb = self._model.encode(batch).detach().cpu()
            embeds_chunks.append(emb)
        vocab_embeds = torch.cat(embeds_chunks, dim=0) if embeds_chunks else torch.empty((0,))
        self.vocab_dict = {token: embed for token, embed in zip(vocab, vocab_embeds)}
        self._embed_dim = self._infer_embed_dim(default=1024)
        self._dirty = True  
        self._flush_cache()
        print(f"[Tokenizer] Vocab built and cached to {self.vocab_path}, size: {len(self.vocab_dict)}, embed_dim: {self._embed_dim}")

    def _ensure_model(self):
        if self._model is None:
            print(f"[Tokenizer] Loading Qwen3 embedding model from {self.model_path}...")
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

        missing = [t for t in texts if t not in self.vocab_dict]
        if missing:
            self._ensure_model()
            batch_size = 64
            for i in range(0, len(missing), batch_size):
                batch = missing[i:i+batch_size]
                emb = self._model.encode(batch).detach().cpu()
                for token, vec in zip(batch, emb):
                    self.vocab_dict[token] = vec
            self._embed_dim = self._infer_embed_dim(default=self._embed_dim)
            self._dirty = True
            self._flush_cache()
            print(f"[Tokenizer] Auto-encoded {len(missing)} missing tokens, vocab size: {len(self.vocab_dict)}, embed_dim: {self._embed_dim}", flush=True)

        encoded = []
        for text in texts:
            emb = self.vocab_dict.get(text)
            if emb is None:
                emb = torch.zeros(self._embed_dim, dtype=torch.float32)
            encoded.append(emb)
        return encoded

    @property
    def embed_dim(self):
        return self._embed_dim

    @embed_dim.setter
    def embed_dim(self, value):
        self._embed_dim = value

    def encode_ids(self, texts):
        return [self.token_to_idx.get(text, -1) for text in texts]

    def encode_cat_value(self, texts):
        zero = torch.zeros(self._embed_dim)
        return [self.vocab_dict.get(t, zero) if t is not None else zero for t in texts]

import torch
import random
import pickle
import numpy as np
from pathlib import Path
from bisect import bisect_right
from dataclasses import dataclass
from collections import OrderedDict
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional, Callable, Any


def _paired_files_in_dir(dsdir: Path) -> List[Tuple[Path, Path]]:
    pairs = []
    for pkl_path in dsdir.glob("*.pkl"):
        metas_path = pkl_path.with_name(pkl_path.stem + "_metas.npy")
        if metas_path.is_file():
            pairs.append((pkl_path, metas_path))
    return pairs


def _memmap_write_permutation(length: int, perm_path: Path, seed: int = 42) -> None:
    perm = np.memmap(perm_path, mode="w+", dtype=np.int64, shape=(length,))
    perm[:] = np.arange(length, dtype=np.int64)
    perm.flush()
    rng = random.Random(seed)
    for i in range(length - 1, 0, -1):
        j = rng.randrange(i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    perm.flush()
    del perm


class LazySupervisedDatasetV2(Dataset):
    def __init__(
        self,
        dsdirlist: List[str | Path],
        *,
        seed: int = 42,
        perm_cache_path: Optional[str | Path] = None,
        build_perm: bool = True,
        shuffle: bool = True,
        max_open_files: int = 4,
        load_fn: Optional[Callable[[Any], Any]] = None,
    ):
        super().__init__()
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.load_fn = load_fn
        self.max_open_files = int(max_open_files)
        shards: List[Tuple[str, str, int]] = []
        total = 0
        for dsdir in dsdirlist:
            dsdir = Path(dsdir).expanduser().resolve()
            for pkl_path, metas_path in _paired_files_in_dir(dsdir):
                metas_arr = np.load(metas_path, mmap_mode="r")[0]
                cnt = len(metas_arr)
                shards.append((str(pkl_path), str(metas_path), cnt))
                total += cnt

        self.shards = shards
        self.length = total

        self.cumulative_counts = [0]
        running = 0
        for _, _, cnt in shards:
            running += cnt
            self.cumulative_counts.append(running)

        self.perm_cache_path = Path(perm_cache_path).expanduser().resolve() if perm_cache_path else None
        self._perm: Optional[np.ndarray]

        if not self.shuffle:
            self._perm = None
        else:
            if self.perm_cache_path and self.perm_cache_path.exists():
                arr = np.memmap(self.perm_cache_path, mode="r", dtype=np.int64)
                assert arr.shape[0] == self.length, "perm_cache 长度与数据集不符，请删除重建。"
                self._perm = arr
            elif self.perm_cache_path and build_perm:
                self.perm_cache_path.parent.mkdir(parents=True, exist_ok=True)
                _memmap_write_permutation(self.length, self.perm_cache_path, seed=self.seed)
                self._perm = np.memmap(self.perm_cache_path, mode="r", dtype=np.int64)
            else:
                raise NotImplementedError("What are you doing?")

        self._fh_cache: OrderedDict[str, Tuple[Any, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return self.length

    def _map_index(self, i: int) -> int:
        if not self.shuffle:
            return i
        return int(self._perm[i])

    def _locate(self, global_idx: int) -> Tuple[str, str, int]:
        shard_idx = bisect_right(self.cumulative_counts, global_idx) - 1
        pkl_path, metas_path, _ = self.shards[shard_idx]
        local_idx = global_idx - self.cumulative_counts[shard_idx]
        return pkl_path, metas_path, local_idx

    def _get_handles(self, pkl_path: str, metas_path: str):
        if pkl_path in self._fh_cache:
            fh, metas = self._fh_cache.pop(pkl_path)
            self._fh_cache[pkl_path] = (fh, metas)
            return fh, metas

        fh = open(pkl_path, "rb")
        metas = np.load(metas_path, mmap_mode="r")[0]
        self._fh_cache[pkl_path] = (fh, metas)

        if len(self._fh_cache) > self.max_open_files:
            _, (old_fh, _) = self._fh_cache.popitem(last=False)
            try:
                old_fh.close()
            except Exception:
                pass
        return fh, metas

    def __getitem__(self, idx: int):
        global_idx = self._map_index(idx)
        pkl_path, metas_path, local_idx = self._locate(global_idx)
        fh, metas = self._get_handles(pkl_path, metas_path)
        fh.seek(int(metas[local_idx]))
        sample = pickle.load(fh)
        if self.load_fn is not None:
            sample = self.load_fn(sample)
        return sample

    def close(self):
        if hasattr(self, "_fh_cache"):
            for _, (fh, _) in self._fh_cache.items():
                fh.close()
            self._fh_cache.clear()

    def __del__(self):
        self.close()
        

@dataclass
class DataCollatorForSupervisedDataset:
    pad_token_id: int
    max_length: int
    use_fp16: bool = False
    use_bf16: bool = False

    def __call__(self, instances: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        bs = len(instances)
        seq_lens = [len(x["input_ids"]) for x in instances]
        tgt_len = min(max(seq_lens), self.max_length)
        id_dtype = torch.long
        mask_dtype = torch.bool
        label_dtype = torch.long

        input_ids = torch.full((bs, tgt_len), self.pad_token_id, dtype=id_dtype)
        attention_mask = torch.zeros((bs, tgt_len), dtype=id_dtype)
        labels = torch.full((bs, tgt_len, 9), -100, dtype=label_dtype)
        whisper_mask = torch.zeros((bs, tgt_len), dtype=mask_dtype)
        codec_mask = torch.zeros((bs, tgt_len), dtype=mask_dtype)

        whisper_attn, input_feats, codec_in = [], [], []

        # 2️⃣ 填充
        for i, item in enumerate(instances):
            l = min(len(item["input_ids"]), tgt_len)
            input_ids[i, :l]      = torch.from_numpy(item["input_ids"][:l])
            attention_mask[i, :l] = torch.from_numpy(item["attention_mask"][:l])
            labels[i, :l]         = torch.from_numpy(item["labels"][:l])
            whisper_mask[i, :l]   = torch.from_numpy(item["whisper_mask"][:l])
            masku                 = torch.from_numpy(item["codec_mask"][:l])
            getu                  = masku.sum()
            codec_mask[i, :l]     = masku

            if item.get("whisper_attention") is not None:
                whisper_attn.append(item["whisper_attention"])
            if item.get("input_features") is not None:
                input_feats.append(item["input_features"])
            if item.get("codec_inputs") is not None and getu > 0:
                codec_in.append(torch.from_numpy(item["codec_inputs"][:getu]))

        # 3️⃣ 拼接可选字段
        whisper_attn = torch.cat(whisper_attn) if whisper_attn else None
        input_feats  = torch.cat(input_feats) if input_feats else None
        codec_in     = torch.cat(codec_in) if codec_in else None

        # 4️⃣ 特殊处理
        labels[:, :, 1:9] = torch.roll(labels[:, :, 1:9], shifts=-1, dims=1)
        labels[:, -1, 1:9] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "whisper_attention": whisper_attn,
            "input_features": input_feats,
            "codec_inputs": codec_in,
            "whisper_mask": whisper_mask,
            "codec_mask": codec_mask,
        }
        
        
def make_supervised_data_module(dsdirlist: List, cache_path: str, max_length: int, pad_token_id: int, build_perm=True) -> Dict:
    train_dataset = LazySupervisedDatasetV2(dsdirlist, perm_cache_path=cache_path, build_perm=build_perm)
    data_collator = DataCollatorForSupervisedDataset(pad_token_id, max_length)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)


if __name__ == "__main__":
    print(0)
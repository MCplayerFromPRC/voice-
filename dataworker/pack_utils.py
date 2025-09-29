import torch
import random
import pickle
import numpy as np
from pathlib import Path
import torch.distributed as dist
from bisect import bisect_right
from dataclasses import dataclass
from collections import OrderedDict
from torch.utils.data import IterableDataset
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
    
    
class PackingDataset(IterableDataset):
    def __init__(
        self,
        dsdirlist: List[str | Path],
        seq_length: int,
        pad_token_id: int,
        *,
        seed: int = 42,
        perm_cache_path: Optional[str | Path] = None,
        build_perm: bool = True,
        max_open_files: int = 4,
        load_fn: Optional[Callable[[Any], Any]] = None,
    ):
        super().__init__()
        self.seed = int(seed)
        self.load_fn = load_fn
        self.seq_length = seq_length
        self.pad_token_id = pad_token_id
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
        
    def _get_handles(self, pkl_path: str, metas_path: str):
        if pkl_path in self._fh_cache:
            fh, metas = self._fh_cache.pop(pkl_path)
            self._fh_cache[pkl_path] = (fh, metas)
            return fh, metas

        fh = open(pkl_path, "rb")
        metas = np.load(metas_path, mmap_mode="r")
        self._fh_cache[pkl_path] = (fh, metas)

        if len(self._fh_cache) > self.max_open_files:
            _, (old_fh, _) = self._fh_cache.popitem(last=False)
            try:
                old_fh.close()
            except Exception:
                pass
        return fh, metas

    def _locate(self, global_idx: int) -> Tuple[str, str, int]:
        shard_idx = bisect_right(self.cumulative_counts, global_idx) - 1
        pkl_path, metas_path, _ = self.shards[shard_idx]
        local_idx = global_idx - self.cumulative_counts[shard_idx]
        return pkl_path, metas_path, local_idx
    
    def _get_single_item_by_global_idx(self, global_idx: int) -> Dict:
        pkl_path, metas_path, local_idx = self._locate(global_idx)
        fh, metas = self._get_handles(pkl_path, metas_path)
        fh.seek(int(metas[0][local_idx]))
        sample = pickle.load(fh)
        if self.load_fn is not None:
            sample = self.load_fn(sample)
        return sample
    
    def process_batch(self, batch_of_candidates, oversize=False):
        full_samples, lengths = [], []
        for idx, length in batch_of_candidates:
            full_samples.append(self._get_single_item_by_global_idx(idx))
            lengths.append(length)
        
        if oversize:
            item, codec_inputs = full_samples[0], None
            labels_tensor = torch.from_numpy(item["labels"])
            labels_tensor[:, 1:9] = torch.roll(labels_tensor[:, 1:9], shifts=-1, dims=1)
            labels_tensor[-1, 1:9] = -100
            if item.get("codec_inputs") is not None:
                getl = torch.from_numpy(item["codec_mask"][:self.seq_length]).sum()
                if getl == 0: return None
                codec_inputs = torch.from_numpy(item["codec_inputs"])[:getl]
            return {
                "input_ids": torch.from_numpy(item["input_ids"])[:self.seq_length],
                "labels": labels_tensor[:self.seq_length],
                "whisper_attention": item.get("whisper_attention"),
                "input_features": item.get("input_features"),
                "codec_inputs": codec_inputs,
                "position_ids": torch.arange(self.seq_length, dtype=torch.long)
            } 
        
        all_input_ids, all_labels, all_codec_inputs, whisper_attn, input_feats = [], [], [], [], []
        
        for sample in full_samples:
            all_input_ids.append(torch.from_numpy(sample["input_ids"]))
            labels_tensor = torch.from_numpy(sample["labels"])
            labels_tensor[:, 1:9] = torch.roll(labels_tensor[:, 1:9], shifts=-1, dims=0)
            labels_tensor[-1, 1:9] = -100
            all_labels.append(labels_tensor)
            
            if sample.get("codec_inputs") is not None:
                all_codec_inputs.append(torch.from_numpy(sample["codec_inputs"]))
            if sample.get("whisper_attention") is not None:
                whisper_attn.append(sample["whisper_attention"])
            if sample.get("input_features") is not None:
                input_feats.append(sample["input_features"])
        
        concatenated_input_ids = torch.cat(all_input_ids)
        concatenated_labels = torch.cat(all_labels)
        concatenated_whisper_attn = torch.cat(whisper_attn) if whisper_attn else None
        concatenated_input_feats = torch.cat(input_feats) if input_feats else None
        concatenated_codec_inputs = torch.cat(all_codec_inputs) if all_codec_inputs else None
        
        return {
            "input_ids": concatenated_input_ids,
            "labels": concatenated_labels,
            "whisper_attention": concatenated_whisper_attn,
            "input_features": concatenated_input_feats,
            "codec_inputs": concatenated_codec_inputs,
            "position_ids": torch.cat([torch.arange(L, dtype=torch.long) for L in lengths])
        }    
    
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        (num_workers, worker_id) = (1, 0) if worker_info is None else (worker_info.num_workers, worker_info.id)
        (rank, world_size) = (dist.get_rank(), dist.get_world_size()) if dist.is_available() and dist.is_initialized() else (0, 1)

        total_workers, global_worker_id = num_workers * world_size, worker_id + rank * num_workers
        perm_slice = self._perm[global_worker_id::total_workers]
        
        while True:
            perm_iterator = iter(perm_slice)
            candidate_batch, tokens_in_batch = [], 0
            for global_idx in perm_iterator:
                global_idx = int(global_idx)
                
                pkl_path, metas_path, local_idx = self._locate(global_idx)
                _, metas = self._get_handles(pkl_path, metas_path)
                token_length = int(metas[1][local_idx])

                if token_length > self.seq_length:
                    if candidate_batch:
                        yield self.process_batch(candidate_batch)
                        candidate_batch, tokens_in_batch = [], 0
                    oversize = self.process_batch([(global_idx, token_length)], True)
                    if oversize is not None:
                        yield oversize
                    continue
                    
                if tokens_in_batch + token_length > self.seq_length:
                    yield self.process_batch(candidate_batch)
                    candidate_batch, tokens_in_batch = [], 0
                
                candidate_batch.append((global_idx, token_length))
                tokens_in_batch += token_length
            if candidate_batch:
                yield self.process_batch(candidate_batch)

    def close(self):
        if hasattr(self, "_fh_cache"):
            for _, (fh, _) in self._fh_cache.items():
                fh.close()
            self._fh_cache.clear()

    def __del__(self):
        self.close()


@dataclass
class DataCollatorForPackingDataset:
    def __call__(self, instances: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        x = instances[0]
        return {
            "input_ids": x["input_ids"].unsqueeze(0),
            "position_ids": x["position_ids"].unsqueeze(0),
            "labels": x["labels"].unsqueeze(0),
            "whisper_attention": x["whisper_attention"],
            "input_features": x["input_features"],
            "codec_inputs": x["codec_inputs"],
            "whisper_mask": (x["input_ids"] == 151654).unsqueeze(0),
            "codec_mask": (x["input_ids"] == 151656).unsqueeze(0),
        }
        
        
        
def make_supervised_data_module(dsdirlist: List, cache_path: str, max_length: int, pad_token_id: int, build_perm=True) -> Dict:
    train_dataset = PackingDataset(dsdirlist, perm_cache_path=cache_path, build_perm=build_perm, seq_length=max_length, pad_token_id=pad_token_id)
    data_collator = DataCollatorForPackingDataset()
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        
        
if __name__ == "__main__":
    prefix = "/inspire/hdd/project/embodied-multimodality/public"
    dataset = PackingDataset(
        dsdirlist = [f"{prefix}/TTSBackbone/data_path/omni/instruct/wesr", f"{prefix}/TTSBackbone/data_path/omni/dialog/pure"],
        seq_length = 6000,
        perm_cache_path = "/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/dataworker/mix.npy",
        build_perm = True,
        pad_token_id = 151643
    )
    iterator = iter(dataset)
    from tqdm import tqdm
    for i in tqdm(range(1000000), total=1000000):
        try:
            first_element = next(iterator)
        except:
            print(i)
    
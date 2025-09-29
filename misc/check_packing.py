import torch
import random
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Any


pkl_path = "/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/VoxboxCH/tts/bigchunk_0000.pkl"
npy_path = "/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/VoxboxCH/tts/bigchunk_0000_metas.npy"
f = open(pkl_path, "rb")
metas = np.load(npy_path)


import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from modeling_omni import AsteroidModel
ckpt_path = "/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/stagemid"
model = AsteroidModel.from_pretrained(ckpt_path, attn_implementation="flash_attention_2", torch_dtype=torch.bfloat16).to("cuda")


def test_pack(max_length):
    current_length, current_batch = 0, []
    for i in range(metas.shape[1]):
        pointer, length = metas[0][i], metas[1][i]
        if length >= max_length:
            continue
        if current_length + length > max_length:
            break
        current_length += length
        print(current_length)
        f.seek(pointer)
        current_batch.append((pickle.load(f), length))
    print(len(current_batch))
    full_samples, lengths = [], []
    for item, length in current_batch:
        full_samples.append(item)
        lengths.append(length)
        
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
    concatenated_whisper_attn = torch.cat(whisper_attn).to("cuda") if whisper_attn else None
    concatenated_input_feats = torch.cat(input_feats).to("cuda") if input_feats else None
    concatenated_codec_inputs = torch.cat(all_codec_inputs) if all_codec_inputs else None
    print(concatenated_labels[:, :2].tolist())
    inputs = {
        "input_ids": concatenated_input_ids.unsqueeze(0).to("cuda"),
        "labels": concatenated_labels.unsqueeze(0).to("cuda"),
        "whisper_attention": concatenated_whisper_attn,
        "input_features": concatenated_input_feats,
        "codec_inputs": concatenated_codec_inputs.to("cuda"),
        "position_ids": torch.cat([torch.arange(L, dtype=torch.long) for L in lengths]).unsqueeze(0).to("cuda"),
        # "attention_mask": torch.full((1, 90), 1).to("cuda"),
        "whisper_mask": (concatenated_input_ids == 151654).unsqueeze(0).to("cuda"),
        "codec_mask": (concatenated_input_ids == 151656).unsqueeze(0).to("cuda"),
    }
    for k, v in inputs.items():
        if v is not None:
            print(k, v.dtype)
    res = model(**inputs)
    print(res.loss)
    
    
    
def test_normal(max_length):
    instances = []
    for i in range(1):
        f.seek(metas[0][i])
        instances.append(pickle.load(f))
    bs = len(instances)
    seq_lens = [len(x["input_ids"]) for x in instances]
    tgt_len = min(max(seq_lens), max_length)
    id_dtype = torch.long
    mask_dtype = torch.bool
    label_dtype = torch.long

    input_ids = torch.full((bs, tgt_len), 151643, dtype=id_dtype)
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
        if item.get("codec_inputs") is not None:
            codec_in.append(torch.from_numpy(item["codec_inputs"][:getu]))

    # 3️⃣ 拼接可选字段
    whisper_attn = torch.cat(whisper_attn) if whisper_attn else None
    input_feats  = torch.cat(input_feats) if input_feats else None
    codec_in     = torch.cat(codec_in) if codec_in else None

    # 4️⃣ 特殊处理
    labels[:, :, 1:9] = torch.roll(labels[:, :, 1:9], shifts=-1, dims=1)
    labels[:, -1, 1:9] = -100

    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "whisper_attention": whisper_attn,
        "input_features": input_feats,
        "codec_inputs": codec_in,
        "whisper_mask": whisper_mask,
        "codec_mask": codec_mask,
    }
    for k, v in inputs.items():
        if v is not None:
            print(k, v.dtype)
    inputs = {k: v.to("cuda") for k, v in inputs.items() if v is not None}
    res = model(**inputs)
    print(res.loss)
    print()
    
    
# test_pack(4000)
test_pack(400)
test_normal(90)
# test_normal(90)
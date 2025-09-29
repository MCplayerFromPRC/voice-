import pickle
import random
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

prefix = "/inspire/hdd/project/embodied-multimodality/public/jwang/dataset/Infinity-Instruct/7M"
parquets = [os.path.join(prefix, each) for each in os.listdir(prefix)]

import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from train_processor import AsteroidTrainProcessor
processor = AsteroidTrainProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")

def process_item(item):
    conversations, message = item["conversations"], []
    if len(conversations) > 10:
        return None
    for turn in conversations:
        if turn["from"] == "system": continue
        elif turn["from"] == "human": role = "user"
        else: role = "assistant"
        message.append(dict(role=role, content=[dict(type="text", text=turn["value"])]))
    wavs, codes = processor.process_audio_info(message)
    res = processor(message, wavs, codes, "gen")
    return res

def process_parquet_file(filepath):
    df = pd.read_parquet(filepath)
    results = []
    for _, row in tqdm(df.iterrows()):
        res = process_item(row)
        if res is None: continue
        length = res["input_ids"].shape[0]
        if length > 8192: continue
        results.append((res, length))
    return results

output_dir = "/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/text/sft"
def process_file_group(file_group, chunk_id):
    train_data = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_parquet_file, f): f for f in file_group}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"🧩 分块 {chunk_id:04d}"):
            result = fut.result()
            train_data.extend(result)
            
    random.shuffle(train_data)
    out_pkl_path = os.path.join(output_dir, f"infinity_{chunk_id:02d}.pkl")
    out_npy_path = os.path.join(output_dir, f"infinity_{chunk_id:02d}_metas.npy")

    length_list, pointers = [], []
    with open(out_pkl_path, "wb") as f:
        for item, lens in train_data:
            start_pos = f.tell()
            pickle.dump(item, f)
            pointers.append(start_pos)
            length_list.append(lens)

    nnmetas = np.stack([np.array(pointers), np.array(length_list)])
    np.save(out_npy_path, nnmetas)
    print(f"✅ 分块 {chunk_id:04d} 保存完成，共 {len(train_data)} 条样本")
    

group_size = 25
total_chunks = (len(parquets) + group_size - 1) // group_size

for i in range(total_chunks):
    file_group = parquets[i * group_size: (i + 1) * group_size]
    process_file_group(file_group, chunk_id=i)
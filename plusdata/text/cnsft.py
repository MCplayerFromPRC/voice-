import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from train_processor import AsteroidTrainProcessor

import os
import json
import pickle
import random
import numpy as np
from tqdm import tqdm

data = []
with open("/inspire/ssd/project/embodied-multimodality/public/xjzhao/Stage2/data/dataset/text_sft_data/sft_text_data_zh.jsonl", "r") as f:
    for eachline in f:
        data.append(json.loads(eachline))
    
processor = AsteroidTrainProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")

def process_item(item):
    conversations, message = item["conversations"], []
    if len(conversations) > 10:
        return None
    if item["data_source"].count("openhermes2_5") == 0:
        return None
    flag = False
    for turn in conversations:
        if turn["from"] == "system": 
            continue
        elif turn["from"] == "human": 
            role = "user"
        else: 
            role, flag = "assistant", True
        message.append(dict(role=role, content=[dict(type="text", text=turn["value"])]))
    if flag is False:
        return None
    if message[-1]["role"] == "user":
        message = message[:-1]
    wavs, codes = processor.process_audio_info(message)
    res = processor(message, wavs, codes, "gen")
    return res


train_data = []
for each in tqdm(data):
    res = process_item(each)
    if res is None: continue
    length = res["input_ids"].shape[0]
    if length > 8192: continue
    train_data.append((res, length))

random.shuffle(train_data)
print(len(train_data))

prefix = "/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/text/sft"
out_pkl_path = os.path.join(prefix, "cnsft.pkl")
out_npy_path = os.path.join(prefix, "cnsft_metas.npy")

if os.path.isfile(out_pkl_path) or os.path.isfile(out_npy_path):
    raise ValueError

length_list, pointers = [], []
with open(out_pkl_path, "wb") as f:
    for item, lens in train_data:
        start_pos = f.tell()
        pickle.dump(item, f)
        pointers.append(start_pos)
        length_list.append(lens)
nnmetas = np.stack([np.array(pointers), np.array(length_list)])
np.save(out_npy_path, nnmetas)
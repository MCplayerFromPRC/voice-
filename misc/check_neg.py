import numpy
import pickle
from tqdm import tqdm
from transformers import AutoTokenizer

metas = numpy.load("/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/text/sft/cnsft_metas.npy")
pointer = metas[0]
f = open("/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/text/sft/cnsft.pkl", "rb")
tokenizer = AutoTokenizer.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")

for p in tqdm(pointer):
    f.seek(p)
    a = pickle.load(f)
    b = a["labels"][..., 0].tolist()
    flag = False
    for each in b:
        if each > 0:
            flag = True
    if flag is False:
        print(tokenizer.decode(a["input_ids"]))
        break


# import json
# from tqdm import tqdm

# with open("/inspire/ssd/project/embodied-multimodality/public/xjzhao/Stage2/data/dataset/text_sft_data/sft_text_data_zh.jsonl", "r") as f:
#     for eachline in tqdm(f):
#         if eachline.count("I want you to act like Princess Iron Fan. Your responses should reflect the way Princess Iron Fan would speak, including their unique style and word choice. You need to embody all the knowledge and experiences") > 0:
#             temp = json.loads(eachline)
#             print(1)
#             json.dump(temp, open("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/misc/t.json", "w"))


# import sys
# sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
# from train_processor import AsteroidTrainProcessor

# import json
# temp = json.load(open("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/misc/t.json", "r"))
# processor = AsteroidTrainProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")

# def process_item(item):
#     conversations, message = item["conversations"], []
#     if len(conversations) > 10:
#         return None
#     for turn in conversations:
#         if turn["from"] == "system": continue
#         elif turn["from"] == "human": role = "user"
#         else: role = "assistant"
#         message.append(dict(role=role, content=[dict(type="text", text=turn["value"])]))
#     wavs, codes = processor.process_audio_info(message)
#     res = processor(message, wavs, codes, "gen")
#     return res

# print(process_item(temp)["labels"][..., 0].tolist())
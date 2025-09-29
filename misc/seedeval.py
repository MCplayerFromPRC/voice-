import os
import torch
import torchaudio
from tqdm import tqdm
import multiprocessing as mp
from infer import AsteroidInference

import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from modeling_omni import AsteroidModel
from omni_processor import AsteroidProcessor


MAX_CHANNELS = 8
BASE_PATH = "/inspire/hdd/project/embodied-multimodality/public"
INFER_PATH = f"{BASE_PATH}/TTSBackbone/inference_path"
BENCHMARK_DIR = os.path.join(INFER_PATH, "benchmark")
RESULT_DIR = os.path.join(INFER_PATH, "stage16w_bestof10/1")
MODEL_PATH = f"/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/copyckpt/checkpoint-160000"


def get_data():
    zh_pairs, en_pairs = [], []
    
    # 处理中文数据
    zh_dir = os.path.join(BENCHMARK_DIR, "zh")
    for idx in os.listdir(zh_dir):
        prompt_path = os.path.join(zh_dir, idx, "prompt.wav")
        prompt_txt = open(os.path.join(zh_dir, idx, "prompt.txt"), "r").readlines()[0].strip()
        generate_txt = open(os.path.join(zh_dir, idx, "label.txt"), "r").readlines()[0].strip()
        zh_pairs.append(('zh', idx, prompt_path, prompt_txt, generate_txt))
        
    en_dir = os.path.join(BENCHMARK_DIR, "en")
    for idx in os.listdir(en_dir):
        prompt_path = os.path.join(en_dir, idx, "prompt.wav")
        prompt_txt = open(os.path.join(en_dir, idx, "prompt.txt"), "r").readlines()[0].strip()
        generate_txt = open(os.path.join(en_dir, idx, "label.txt"), "r").readlines()[0].strip()
        en_pairs.append(('en', idx, prompt_path, prompt_txt, generate_txt))
    
    return zh_pairs, en_pairs


def split_data(pairs, num_processes):
    splits, start = [], 0
    avg, remainder = len(pairs) // num_processes, len(pairs) % num_processes
    for i in range(num_processes):
        length = avg + (1 if i < remainder else 0)
        splits.append(pairs[start:start + length])
        start += length
    return splits


def process_data(pairs, i, lang):
    device = torch.device(f"cuda:{i}")
    model = AsteroidModel.from_pretrained(MODEL_PATH).to(device)
    processor = AsteroidProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")
    inferencer = AsteroidInference(model, processor, 200)

    os.makedirs(os.path.join(RESULT_DIR, lang), exist_ok=True)
    dataloaders = []
    print(device, len(pairs))
    
    for _, idx, prompt_path, _, generate_txt in tqdm(pairs):
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": f"Mimic the tone and speaking style of the following audio: <|AUDIO|>, and read the following text: {generate_txt}"}, 
                {"type": "audio", "audio_url": prompt_path}
            ],
        }]
        dataloaders.append((idx, messages[:]))
        
    batchsize = 8
    pbar = tqdm([ib for ib in range((len(dataloaders) - 1) // batchsize + 1)])
    for ib in pbar:
        batch = dataloaders[ib * batchsize : (ib + 1) * batchsize]
        idxs = [each[0] for each in batch]
        messages = [each[1] for each in batch]
        
        wavs, codes = processor.process_audio_info(messages)
        res = processor(messages, wavs, codes, for_generation=True)
        _, current_audio_tokens, current_audio_length = inferencer.generate(
            input_ids=res["input_ids"].to(device),
            attention_mask=res["attention_mask"].to(device),
            input_features=res["input_features"].to(device) if res["input_features"] is not None else None,
            whisper_attention=res["whisper_attention"].to(device) if res["whisper_attention"] is not None else None,
            temperature = 0.6,
            top_p = 0.8,
            do_sample = True,
            local_temperature = 0.8,
            local_top_p = 0.8,
            local_do_sample = True,
        )
        
        for i in range(current_audio_tokens.shape[0]):
            temp = current_audio_tokens[i][:current_audio_length[i]]
            a = model.rvq([temp])
            os.makedirs(os.path.join(RESULT_DIR, lang, idxs[i]), exist_ok=True)
            torchaudio.save(os.path.join(RESULT_DIR, lang, idxs[i], "pred.wav"), a[0].detach().cpu(), 24000)


def main():
    mp.set_start_method('spawn')
    zh_pairs, en_pairs = get_data()
    num_gpus = torch.cuda.device_count() 
    # print("Processing Chinese data...")
    # zh_splits = split_data(zh_pairs, num_gpus)
    # processes = []
    # for i, split in enumerate(zh_splits):
    #     p = mp.Process(target=process_data, args=(split, i, "zh"))
    #     processes.append(p)
    #     p.start()
    
    # for p in processes:
    #     p.join()
    # print("Chinese data processing completed.")
    
    print("Processing English data...")
    en_splits = split_data(en_pairs, num_gpus)
    processes = []
    for i, split in enumerate(en_splits):
        p = mp.Process(target=process_data, args=(split, i, "en"))
        processes.append(p)
        p.start()
    
    for p in processes:
        p.join()
    print("English data processing completed.")
    
if __name__ == "__main__":
    main()
import os
import json
import pickle
import random
import numpy as np
from tqdm import tqdm
from jinja2 import Template
from multiprocessing import Pool

import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from train_processor import AsteroidTrainProcessor


prefix = "/inspire/hdd/project/embodied-multimodality/public"
dataset = "haitian6"
version = "new"
source = f"{prefix}/jwang/tts/background_event/data_path_{version}"
save_path = f"{prefix}/TTSBackbone/data_path/omni/instruct/soundtag"
processor = AsteroidTrainProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")
files = [each for each in os.listdir(f"{source}/{dataset}") if each.endswith(".pkl")]

audio_metas = {}
with open(f"{source}/{dataset}_meta_{version}.jsonl", "r") as f:
    for eachline in tqdm(f):
        temp = json.loads(eachline)
        if temp["duration"] >= 25 and random.random() <= 0.5:
            continue
        wav_path = temp.pop("wav_path")
        audio_metas[wav_path] = temp
        

def level_volume(volume):
    if volume <= -30:
        return "inaudible"
    if volume <= -25:
        return "quiet"
    if volume <= -20:
        return "normal"
    if volume <= -15:
        return "loudish"
    return "blaring"


def level_quality(quality):
    if quality <= 5:
        return "poor"
    if quality <= 6:
        return "fair"
    if quality <= 7:
        return "good"
    if quality <= 7.6:
        return "great"
    return "excellent"


def make_prompt(duration, volume, quality, text):
    TEMPLATE_STR = """<core_principle>
You are an AI assistant, powered by Mosi Intelligence.
You are an expressive speech synthesis engine - please generate a single-channel audio clip that strictly follows user's query.
Your main goal is to follow the USER's instructions at each message, denoted by the <user_inst> tag.
</core_principle>

<field_definitions>
# Thinking Mode
A boolean to control the display of thought process.
- `true`: Explain your plan in `<think></think>` tags before generating.
- `false`: Generate the audio based on the instructions without any explanatory text.

# Speaker Count
An integer indicating the number of unique speakers to be generated.
- If the count is greater than 1, assign a distinct voice to each speaker tag (e.g., `[S1]`, `[S2]`) based on the `Voice Prompt`.

# Duration
Controls the total length of the final generated audio clip.
- `auto`: Use a natural speaking pace based on the `Text Prompt` and `Voice Prompt`.
- `[number]`: Adjust the speech rate to ensure the final audio's duration strictly matches this value.

# Volume
Controls the volume level of the final generated audio.
- `auto`: Use a natural volume level based on the `Text Prompt` and `Voice Prompt`.
- `[value]`: Set the output volume to that specified level.

# Quality
Controls the audio fidelity of the final generated output.
- `auto`: Use natural fidelity based on the `Text Prompt` and `Voice Prompt`.
- `[value]`: Generate using that specified quality.

# Sound Event
A boolean to control the processing of embedded sound event tags.
- `true`: Render the sound event tags within the `Text Prompt`.
  - `[event]` (e.g., `[laugh]`, `[cough]`): A momentary event, insert the corresponding sound effect or emotion at this point.
  - `<event></event>` (e.g., `<panting>...text...</panting>`): A sustained event, all enclosed text must be delivered in the state described by the event (e.g., while panting).
- `false`: Ignore all sound event tags.

# Ambient Sound
Defines the background audio environment.
- `none`: Generate clean voice audio only.
- `[description]`: A descriptive text string (e.g., `a quiet coffee shop with distant chatter`, `rain falling on a window`), the spoken voice should be generated with a background ambient track that matches this description.

# Text Prompt
The core text content that needs to be converted into speech. 
- This text may contain speaker tags `[Si]` and sound event tags.

# Voice Prompt
A list that defines the voice characteristics for each speaker. 
The number of items must equal `Speaker Count`. Each item is formatted as `[Si]: value`, where `value` can be one of three types.
- `auto`: Choose a suitable voice based on the text's context.
- `[text description]`: Create a voice matching the description.
- `[reference audio]`: Clone the voice from the provided audio source.
</field_definitions>

<user_inst>
- Thinking Mode: {{ enable_thinking }}
- Speaker Count: {{ speaker_count }}
- Duration: {{ duration }}
- Volume: {{ volume }}
- Quality: {{ quality }}
- Sound Event: {{ event }}
- Ambient Sound: {{ bgm }}
- Text Prompt: {{ text }}
- Voice Prompt:
{% for ref in reference %}
   {{ ref }}
{% endfor %}
</user_inst>"""
    template = Template(TEMPLATE_STR, trim_blocks=True, lstrip_blocks=True)
    prompt = template.render(
        enable_thinking = False,
        speaker_count = 1,
        duration = duration if random.random() < 0.8 else "auto",
        volume = volume if random.random() < 0.8 else "auto",
        quality = quality if random.random() < 0.8 else "auto",
        event = True,
        bgm = None,
        text = text,
        reference = ["[S1]: auto"]
    )
    return prompt


def make_template(prompt, audio_token):
    content1 = [dict(type="text", text=prompt)]
    content2 = [dict(type="text", text="<|AUDIO|>"), dict(type="audio", audio=audio_token)]
    messages = [dict(role="user", content=content1), dict(role="assistant", content=content2)]
    return messages
    

def process_file(onefile):
    f = open(f"{source}/{dataset}/{onefile}", "rb")
    metas = np.load(f"{source}/{dataset}/{onefile}".replace(".pkl", "_metas.npy"))
    train_data = []
    for pointer in metas[0]:
        f.seek(pointer)
        temp = pickle.load(f)
        object_name = temp["object_name"]
        if object_name not in audio_metas: 
            continue
        audio_info = audio_metas[object_name]
        quality = level_quality(audio_info["quality"])
        volume = level_volume(audio_info["volume"])
        duration = round(audio_info["duration"])
        text = processor.decode(temp["text"])
        prompt = make_prompt(duration, volume, quality, text)
        code = temp["audio"]
        code[..., 0] -= 151665
        message = make_template(prompt, code)
        wavs, codes = processor.process_audio_info(message)
        res = processor(message, wavs, codes)
        length = res["input_ids"].shape[0]
        train_data.append((res, length))
    f.close()
    return train_data


def writeinf(datalist, local_idx):
    pointers, length_list = [], []
    pkl_name = os.path.join(save_path, f"{dataset}_{version}_{local_idx:03d}.pkl")
    npy_name = os.path.join(save_path, f"{dataset}_{version}_{local_idx:03d}_metas.npy")
    with open(pkl_name, "wb") as f_pk:
        for item, lens in datalist:
            pointers.append(f_pk.tell())
            pickle.dump(item, f_pk)
            length_list.append(lens)

    nnmetas = np.stack([np.array(pointers), np.array(length_list)])
    np.save(npy_name, nnmetas)
    
curbatch, idx = [], 0
with Pool(processes=60) as pool:
    for result in tqdm(pool.imap_unordered(process_file, files), total=len(files), desc="Processing files"):
        curbatch.extend(result)
        while len(curbatch) > 10000:
            writeinf(curbatch[:10000], idx)
            curbatch = curbatch[10000:]
            idx += 1

if len(curbatch) > 0:
    writeinf(curbatch, idx)
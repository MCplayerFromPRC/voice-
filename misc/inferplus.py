import torch
import torchaudio
from tqdm import tqdm
from jinja2 import Template
import torch.nn.functional as F
from typing import Optional, List, Tuple

import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from modeling_omni import AsteroidModel
from omni_processor import AsteroidProcessor

class AsteroidInference:
    def __init__(self, model: AsteroidModel, tokenizer, max_length: int = 256):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.audio_bos_token_id = 151652
        self.audio_eos_token_id = 151653
        self.model.eval()
        
    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        whisper_attention: Optional[torch.Tensor] = None,
        codec_inputs: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        do_sample: bool = True,
        local_temperature: float = 1.0,
        local_top_p: float = 0.9,
        local_do_sample: bool = True,
    ) -> Tuple[torch.LongTensor, List[torch.LongTensor]]:
        device = input_ids.device
        batch_size = input_ids.shape[0]
        
        current_input_ids = input_ids
        past_key_values = None
        current_attention_mask = attention_mask
        
        generation_ids = input_ids[:]
        current_audio_tokens = torch.zeros(batch_size, 50000, 8, dtype=torch.long, device=device)
        current_audio_length = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        is_generating_audio = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        is_stopping = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        a, b = 0, 0
        for i in tqdm(range(self.max_length), total=self.max_length):
            with torch.no_grad():
                import time
                start = time.time()
                outputs = self.model(
                    input_ids=current_input_ids,
                    attention_mask=current_attention_mask,
                    past_key_values=past_key_values,
                    input_features=input_features if i == 0 else None,
                    whisper_attention=whisper_attention if i == 0 else None,
                    whisper_mask=(current_input_ids == 151654),
                    codec_inputs=codec_inputs,
                    codec_mask=(current_input_ids == 151656),
                    use_cache=True,
                    return_dict=True
                )
                b += time.time() - start
            
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :] / temperature
            next_token = self._sample_token(next_token_logits, top_p) if do_sample else torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            is_generating_audio = is_generating_audio & (~(next_token == self.audio_eos_token_id))
            next_token[is_generating_audio] = 151656
            next_token[is_stopping] = 151643
            next_token[(~is_generating_audio) & (next_token == 151656)] = 151645
            generation_ids = torch.cat([generation_ids, next_token], dim=-1)
            current_input_ids = next_token
            codec_inputs = None
            
            if is_generating_audio.sum() > 0:
                hidden_states = outputs.talker_hidden_state[:, -1:, :][is_generating_audio]
                import time
                start = time.time()
                idx, talker_tokens = 0, self._generate_audio_tokens(hidden_states, local_top_p, local_do_sample, local_temperature)
                a += time.time() - start
                for ib in range(batch_size):
                    if is_generating_audio[ib].any():
                        current_audio_tokens[ib, current_audio_length[ib]] = talker_tokens[idx]
                        idx += 1
                current_audio_length[is_generating_audio] += 1
                codec_inputs = talker_tokens
                
            is_generating_audio = is_generating_audio | (next_token == self.audio_bos_token_id)
            is_stopping = is_stopping | (next_token == 151645)
            current_attention_mask = torch.cat([current_attention_mask, ~is_stopping], dim=-1)
            
            if is_stopping.sum() == batch_size:
                break
        print(a, b)
        return generation_ids, current_audio_tokens, current_audio_length
            
    def _generate_audio_tokens(self, hidden_states: torch.Tensor, top_p: float, do_sample: bool, temperature: float) -> torch.Tensor:
        """使用talker模型生成8个音频tokens"""
        batch_size = hidden_states.shape[0]
        device = hidden_states.device
        talker_input = hidden_states.reshape(-1, 1, 2048)
        output_token = torch.zeros(batch_size, 8, dtype=torch.long, device=device)
        past_key_values = None
        for i in range(8):
            with torch.no_grad():
                talker_outputs = self.model.talker(inputs_embeds=talker_input, past_key_values=past_key_values, use_cache=True)
                talker_hidden_states = talker_outputs.last_hidden_state
                past_key_values = talker_outputs.past_key_values
                talker_logits = self.model.talker_head(talker_hidden_states[:, -1, :])
                if do_sample:
                    talker_token = self._sample_token(talker_logits / temperature, top_p)
                else:
                    talker_token = torch.argmax(talker_logits, dim=-1, keepdim=True)
                output_token[:, i] = talker_token.squeeze(-1)
                talker_input = self.model.talker.embed_tokens(talker_token)
        return output_token
    
    def _sample_token(self, logits: torch.Tensor, top_p: float = 1.0, top_k: int = 0) -> torch.Tensor:
        """应用 top-p + top-k 采样"""
        # 按 logits 从大到小排序
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # top-p: 保留累积概率 <= top_p 的 token
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # top-k: 保留前 k 个
        if top_k > 0:
            top_k_mask = torch.ones_like(sorted_indices_to_remove, dtype=torch.bool)
            top_k_mask[..., :top_k] = 0
            sorted_indices_to_remove |= top_k_mask

        # 将被移除的 tokens 的 logits 置为 -inf
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits = logits.masked_fill(indices_to_remove, float('-inf'))

        # 重新计算概率并采样
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, 1)

        return next_token
    
    
def make_message(text, reference, duration=10, volume="normal", quality="excellent", speaker_count=1, bgm=None, voice=[]):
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
        speaker_count = speaker_count,
        duration = duration,
        volume = volume,
        quality = quality,
        event = True,
        bgm = bgm,
        text = text,
        reference = reference
    )
    content = [dict(type="text", text=prompt)]
    for v in voice:
        content.append(dict(type="audio", audio_url=v))
    message = [dict(role="user", content=content)]
        
    return message


# 使用示例
def inference_example():
    # 假设已经加载了模型和tokenizer
    # model = AsteroidModel.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/VoicePlus1/checkpoint-16000", attn_implementation="flash_attention_2").to("cuda")
    model = AsteroidModel.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/VoicePlus2/checkpoint-2100", attn_implementation="flash_attention_2").to("cuda")
    processor = AsteroidProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")
    inferencer = AsteroidInference(model, processor, 3000)
    
    message1 = make_message(text="您的居家环境已自动优化，室温、湿度、照明均已调整至最舒适状态，祝您度过美好的一天。", reference=["[S1]: 带有明显机械感的声音，语速规律，每句话都像程序执行的反馈，简洁而无感情。"], duration=8, volume="inaudible", quality="great")

    message2 = make_message(text="各位旅客请注意，开往上海虹桥的G1234次列车，现在开始检票，请持票旅客前往A1检票口检票。", reference=["[S1]: 标准普通话女声，播报清晰，语速均匀，带有广播特有的机械感。"], duration=10, volume="blaring", quality="great")

    message3 = make_message(text="老李啊，你看看这颗白菜，新鲜着呢，早上刚从地里摘的，我跟你说，今天的价格绝对公道，比菜市场便宜两块钱一斤，不信你尝尝，保证甜脆可口！", reference=["[S1]: 热情推销的菜贩，语速快，语调高亢，带有浓厚的市井气息和熟络的攀谈。"], duration=10, volume="loudish", quality="great")

    message4 = make_message(text="快点！我们要迟到了！别磨蹭了！", reference=["[S1]: 儿童急切的普通话，快速含糊发音传递稚嫩焦躁。"], duration=3, volume="loudish", quality="great")
    
    message5 = make_message(text="As twilight descends, the city's pulse quickens. Neon signs bloom in the fading light, painting the streets in a vibrant, electric glow.", reference=["[S1]: <|AUDIO|>"], duration="auto", volume="loudish", quality="great", voice=["/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/tts_omni/lbw/prompt1.wav"])
    
    message6 = make_message(text="风之化身，听候您的差遣。", reference=["[S1]: <|AUDIO|>"], duration=5, volume="loudish", quality="great", voice=["/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/expys.wav"])
    
    message7 = make_message(text="GitHub Education opens doors to new skills, tools, and a collaborative community eager to drive innovation. Join us and build a foundation for your future in technology.", reference=["[S1]: auto"], duration=10, volume="blaring", quality="excellent")
    
    message8 = make_message(text="这个乐队的现场表演真的太棒了，整个氛围超级燃。我们来得正是时候，<|bgm_start|>赶上了他们最受欢迎的那首歌。这种大型音乐节就是有这样的魅力，几万人一起感受音乐的震撼。待会儿还有两个乐队要上台，听说压轴的那个组合特别有名。<|bgm_end|>今晚绝对是个难忘的夜晚。", reference=["[S1]: auto"], duration=25, volume="loudish", quality="auto", bgm="低音厚重，节奏明确，一段循环的鼓点音频。背景要比人声大声很多。")
    
    message9 = make_message(text="当我们踏入这片雪地时，<|bgm_start|>空气中弥漫着冰雪特有的清冽气息，整个世界仿佛都安静下来。<|bgm_end|>", reference=["[S1]: auto"], duration=8, volume="auto", quality="excellent", bgm="脚步踩在雪地上发出均匀的咯吱声。")
    
    message10 = make_message(text="At daybreak, birds on the branches stitch the quiet with bright, <|bgm_start|> eager calls as the first light slips through the leaves. <|bgm_end|>", reference=["[S1]: auto"], duration="auto", volume="loudish", quality="great", bgm="Birds chirp at dawn.")
    
    message11 = make_message(text="[S1]其实你，你发现他，他，你像他们都有一个特质，其实外界对他的干扰很小，相对而言。[S2]嗯，嗯，对。而且他很，我觉得他很笃定，他有他的追求，其实我是非常非常羡慕他的。<ins>[S1]嗯。</ins>[S2]因为就是，对，虽然就是他做的那些事情并不是我真正想做的，但是我很羡慕他的状态，跟他现在的这个结果。[S1]是，是，是，所以，所以我就觉得就好多时候做，你如果找到自己的一个目标和方向，或者说你想做一件事情，我觉得外在的东西就没那么重要，重要的是内在，是你自己，对吧？你怎么想的，怎么做的，这个才重要，对吧？", reference=["[S1]: <|AUDIO|>", "[S2]: <|AUDIO|>"], duration=40, volume="loudish", quality="great", speaker_count=2, voice=["/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/tts_omni/lbw/prompt1.wav", "/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/expys.wav"])
    
    message12 = make_message(text="[S1]其实你，你发现他，他，你像他们都有一个特质，其实外界对他的干扰很小，相对而言。[S2]嗯，嗯，对。而且他很，我觉得他很笃定，他有他的追求，其实我是非常非常羡慕他的。[S1]嗯。[S2]因为就是，对，虽然就是他做的那些事情并不是我真正想做的，但是我很羡慕他的状态，跟他现在的这个结果。[S1]是，是，是，所以，所以我就觉得就好多时候做，你如果找到自己的一个目标和方向，或者说你想做一件事情，我觉得外在的东西就没那么重要，重要的是内在，是你自己，对吧？你怎么想的，怎么做的，这个才重要，对吧？", reference=["[S1]: <|AUDIO|>", "[S2]: <|AUDIO|>"], duration=40, volume="loudish", quality="great", speaker_count=2, voice=["/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/tts_omni/lbw/prompt1.wav", "/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/expys.wav"])
    
    message13 = make_message(text="[S1]其实你，你发现他，他，你像他们都有一个特质，其实外界对他的干扰很小，相对而言。[S2]嗯，嗯，对。而且他很，我觉得他很笃定，他有他的追求，其实我是非常非常羡慕他的。[S1]嗯。[S2]因为就是，对，虽然就是他做的那些事情并不是我真正想做的，但是我很羡慕他的状态，跟他现在的这个结果。[S1]是，是，是，所以，所以我就觉得就好多时候做，你如果找到自己的一个目标和方向，或者说你想做一件事情，我觉得外在的东西就没那么重要，重要的是内在，是你自己，对吧？你怎么想的，怎么做的，这个才重要，对吧？", reference=["[S1]: An articulate host with a bright, clear voice guiding the discussion.", "[S2]: A knowledgeable expert with a calm, mellow voice providing thoughtful analysis."], duration=40, volume="loudish", quality="great", speaker_count=2)
    
    message14 = make_message(text="A cyclist signals a turn at the intersection, and a car's brake sound follows as the driver slows to let the bike pass, [braking noise] traffic lights changing to red ahead.", reference=["[S1]: auto"], duration="auto", volume="loudish", quality="great")
    
    message15 = make_message(text="一天漫长的工作后，疲惫感压在身上，但我刚踏进家门，一阵婴儿啼哭声突然打破了房子的宁静，[婴儿啼哭]立刻把我吸引到婴儿房。", reference=["[S1]: auto"], duration=10, volume="loudish", quality="great")
    
    message16 = make_message(text="在开放麦之夜唱完一首歌，吉他弦音渐渐消散，前排传来一声轻柔的拍手声，[鼓掌]像是一种安静的赞赏，温暖了我的心。", reference=["[S1]: auto"], duration=10, volume="loudish", quality="great")
    
    message17 = make_message(text="你皮夹子里得钞票够哇？", reference=["[S1]: speak in shanghai dialect"], duration="auto", volume="loudish", quality="great")
    
    message18 = make_message(text="快点吃饭吧，菜都凉了，一会儿还得去地里干活呢，磨磨蹭蹭的咋行", reference=["[S1]: speak in shanxi dialect"], duration="auto", volume="loudish", quality="great")
    
    message19 = make_message(text="师傅，我第一次来这地方，不太熟路，能不能告诉我去地铁站怎么走？", reference=["[S1]: speak in sichuan dialect"], duration=6, volume="loudish", quality="great")
    
    message20 = make_message(text="哇！真係？你中咗六合彩？发达喇！今晚一定要请客食大餐啊！", reference=["[S1]: speak in yue dialect"], duration=10, volume="loudish", quality="great")
    
    wavs, codes = processor.process_audio_info([message1, message2, message3, message4, message5, message6, message7, message8, message9, message10, message11, message12, message13, message14, message15, message16, message17, message18, message19, message20])
    res = processor([message1, message2, message3, message4, message5, message6, message7, message8, message9, message10, message11, message12, message13, message14, message15, message16, message17, message18, message19, message20], wavs, codes, for_generation=True)

    # 生成
    import time
    start = time.time()
    current_input_ids, current_audio_tokens, current_audio_length = inferencer.generate(
        input_ids=res["input_ids"].to("cuda"),
        attention_mask=res["attention_mask"].to("cuda"),
        input_features=res["input_features"].to("cuda") if res["input_features"] is not None else None,
        whisper_attention=res["whisper_attention"].to("cuda") if res["whisper_attention"] is not None else None,
        temperature = 0.7,
        top_p = 0.8,
        do_sample = True,
        local_temperature = 0.8,
        local_top_p = 0.95,
        local_do_sample = True,
    )
    print(time.time() - start)
    for each in current_input_ids:
        print(processor.decode(each))
    for i in range(current_audio_tokens.shape[0]):
        temp = current_audio_tokens[i][:current_audio_length[i]]
        print(temp.shape)
        if temp.shape[0] == 0: continue
        a = model.rvq([temp])
        torchaudio.save(f"/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/res-newinst-{i}.wav", a[0].detach().cpu(), 24000)
    
if __name__ == "__main__":
    inference_example()

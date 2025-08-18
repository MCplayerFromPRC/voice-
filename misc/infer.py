import torch
import torchaudio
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
        current_audio_tokens = torch.zeros(batch_size, 1000, 8, dtype=torch.long, device=device)
        current_audio_length = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        is_generating_audio = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        is_stopping = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        a, b = 0, 0
        for i in range(self.max_length):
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

# 使用示例
def inference_example():
    # 假设已经加载了模型和tokenizer
    model = AsteroidModel.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/stagemid/checkpoint-90000", attn_implementation="flash_attention_2").to("cuda")
    processor = AsteroidProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")
    inferencer = AsteroidInference(model, processor, 600)
    
    message1 = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Convert the following text into spoken audio: We spend our lives chasing what we think we want, only to realize the most valuable things were always around us — love, time, and peace of mind. Every choice we make shapes who we become. So pause, breathe, and choose wisely. Because this moment will never come again."}
            ],
        },
    ]
    
    message2 = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Convert the following text into spoken audio: 人要是行，干一行行一行，一行行，行行行。人要是不行，干一行不行一行，一行不行，行行不行。"}
            ],
        },
    ]
    
    # message2 = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {"type": "text", "text": "Mimic the tone and speaking style of the following audio: <|AUDIO|>, and read the following text: 郭麒麟你个逆子。"},
    #             {"type": "audio", "audio_url": "/inspire/hdd/project/embodied-multimodality/public/zxu/megatron_workspace/TTSeval/data/zh/prompt_speech/郭德纲.mp3"}
    #         ],
    #     },
    # ]
    
    message3 = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Mimic the tone and speaking style of the following audio: <|AUDIO|>, and read the following text: 大家好，欢迎收听你的月亮我的心，好男人就是我，我就是曾小贤。"},
                {"type": "audio", "audio_url": "/inspire/hdd/project/embodied-multimodality/public/zxu/megatron_workspace/TTSeval/data/zh/prompt_speech/曾小贤.mp3"}
            ],
        },
    ]
    
    message4 = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Mimic the tone and speaking style of the following audio: <|AUDIO|>, and read the following text: As twilight descends, the city's pulse quickens. Neon signs bloom in the fading light, painting the streets in a vibrant, electric glow."},
                {"type": "audio", "audio_url": "/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/tts_omni/lbw/prompt1.wav"}
            ],
        },
    ]
    
    # message5 = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {"type": "text", "text": "Please output the following audio: <|AUDIO|> exactly as it is, without any changes, modifications, transcription, or processing."},
    #             {"type": "audio", "audio_url": "/inspire/hdd/project/embodied-multimodality/public/ytgong/SpeechTokenizer3_Data_PrepProcess/data/0723_old_eval_dataset/airchat_4Psyk_xyBl0.wav"}
    #         ],
    #     },
    # ]
    
    message5 = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Mimic the tone and speaking style of the following audio: <|AUDIO|>, and read the following text: 在一无所知中，梦里的一天结束了。"},
                {"type": "audio", "audio_url": "/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/yuanshen.wav"}
            ],
        },
    ]
        
    # message6 = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {"type": "text", "text": "Can you tell me how many steps should I take to insert an elephant into a fridge?"},
    #         ],
    #     },
    # ]
    
    message6 = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Mimic the tone and speaking style of the following audio: <|AUDIO|>, and read the following text: 你孔捷有火，找旅长发去，找师长发去，跟我瞪什么眼。"},
                {"type": "audio", "audio_url": "/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/liyunlong.wav"}
            ],
        },
    ]
    
    wavs, codes = processor.process_audio_info([message1, message2, message3, message4, message5, message6])
    res = processor([message1, message2, message3, message4, message5, message6], wavs, codes, for_generation=True)

    # 生成
    import time
    start = time.time()
    current_input_ids, current_audio_tokens, current_audio_length = inferencer.generate(
        input_ids=res["input_ids"].to("cuda"),
        attention_mask=res["attention_mask"].to("cuda"),
        input_features=res["input_features"].to("cuda") if res["input_features"] is not None else None,
        whisper_attention=res["whisper_attention"].to("cuda") if res["whisper_attention"] is not None else None,
        temperature = 0.8,
        top_p = 0.95,
        do_sample = True,
        local_temperature = 0.7,
        local_top_p = 0.8,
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
        torchaudio.save(f"/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/result/mega-test{i}.wav", a[0].detach().cpu(), 24000)
    
if __name__ == "__main__":
    inference_example()

import torch
import torchaudio
import numpy as np
from transformers.processing_utils import ProcessorMixin


class AsteroidProcessor(ProcessorMixin):
    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "WhisperFeatureExtractor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        feature_extractor=None,
        tokenizer=None,
        chat_template=None,
        audio_token="<|audio_pad|>",
        audio_bos_token="<|audio_start|>",
        audio_eos_token="<|audio_end|>",
        gen_token="<|video_pad|>",
    ):
        if chat_template is None:
            chat_template = self.default_chat_template
        self.audio_token = tokenizer.audio_token if hasattr(tokenizer, "audio_token") else audio_token
        self.gen_token = gen_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)
        self.gen_token_id = tokenizer.convert_tokens_to_ids(self.gen_token)
        self.audio_bos_token = tokenizer.audio_bos_token if hasattr(tokenizer, "audio_bos_token") else audio_bos_token
        self.audio_eos_token = tokenizer.audio_eos_token if hasattr(tokenizer, "audio_eos_token") else audio_eos_token
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template)
        
    def process_audio_info(self, conversations, mode="und"):
        wavs, codes = [], []
        if isinstance(conversations[0], dict):
            conversations = [conversations]
        for conversation in conversations:
            for i, message in enumerate(conversation, start = 1):
                role, content = message["role"], message["content"]
                if role == "user" or (role == "assistant" and mode == "und" and i != len(conversation)):
                    for ele in content:
                        if ele["type"] == "audio" and "audio_url" in ele:
                            wav, sr = torchaudio.load(ele["audio_url"])
                            if wav.ndim == 1: wav = wav.unsqueeze(0)
                            wav = wav.mean(dim=0, keepdim=True)
                            wav = torchaudio.functional.resample(wav, sr, 16000).squeeze(0).numpy()
                            wavs.append(wav)
                        elif ele["type"] == "audio" and "audio" in ele:
                            wavs.append(ele["audio"])
                elif (role == "assistant" and mode == "gen") or (i == len(conversation)):
                    for ele in content:
                        if ele["type"] == "audio" and "audio" in ele:
                            codes.append(ele["audio"])
        return wavs, codes
    
    def make_batch(self, instances: dict) -> dict[str, torch.Tensor]:
        max_length, input_ids, attention_mask, temp = 0, [], [], []
        for idx, atm in zip(instances["input_ids"], instances["attention_mask"]):
            max_length = max(max_length, len(idx))
            temp.append((np.array(idx), np.array(atm)))
        for idx, atm in temp:
            input_ids.append(np.concatenate([np.full(max_length - len(idx), 151643), idx]))
            attention_mask.append(np.concatenate([np.full(max_length - len(atm), 0), atm]))
        input_ids = torch.from_numpy(np.stack(input_ids))
        attention_mask = torch.from_numpy(np.stack(attention_mask))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "whisper_attention": instances["whisper_attention"],
            "input_features": instances["input_features"],
            "codec_inputs": instances["codec_inputs"],
        }
                    
    def __call__(
        self,
        conversations: list[list] = None,
        wavs: list[np.ndarray] = None,
        codes: list[np.ndarray] = None,
        mode: str = "und",
        for_generation: bool = True
    ):
        audio_inputs, real_lengths, codec_inputs = {each: None for each in self.model_input_names}, None, None
        if wavs is not None and len(wavs) > 0:
            audio_feat = self.feature_extractor(wavs, padding="max_length", return_attention_mask=True, sampling_rate=16000)
            audio_inputs["whisper_attention"] = torch.from_numpy(audio_feat.pop("attention_mask"))
            audio_inputs["input_features"] = torch.from_numpy(audio_feat.pop("input_features"))
            audio_lengths = audio_inputs["whisper_attention"].sum(-1).tolist()
            real_lengths = [(lens - 7) // 8 + 1 for lens in audio_lengths]
                    
        if codes is not None and len(codes) > 0:
            codec_inputs = np.concatenate(codes)
            audio_inputs["codec_inputs"] = torch.from_numpy(codec_inputs)
        
        input_txts, widx, cidx = [], 0, 0
        for conv in conversations:
            txt__ = ""
            for i, message in enumerate(conv, start=1):
                role, content = message["role"], message["content"]
                content = [each["text"] for each in content if each["type"] == "text"][0]
                content = f"<|im_start|>{role}\n{content}<|im_end|>\n"
                parts = content.split("<|AUDIO|>")
                for part in parts[:-1]:
                    if role == "user" or (role == "assistant" and mode == "und" and i != len(conv)):
                        extr = self.audio_bos_token + self.audio_token * real_lengths[widx] + self.audio_eos_token
                        txt__, widx = txt__ + part + extr, widx + 1
                    elif (role == "assistant" and mode == "gen") or (i == len(conv)):
                        extr = self.audio_bos_token + self.gen_token * len(codes[cidx]) + self.audio_eos_token
                        txt__, cidx = txt__ + part + extr, cidx + 1
                txt__ = txt__ + parts[-1]
            if for_generation is True:
                input_txts.append(f"{txt__}<|im_start|>assistant\n")
            else:
                input_txts.append(txt__)
        temp = self.tokenizer(input_txts)
        audio_inputs["input_ids"] = temp["input_ids"]
        audio_inputs["attention_mask"] = temp["attention_mask"]
        return self.make_batch(audio_inputs)

        
    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        feature_extractor_input_names = self.feature_extractor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + feature_extractor_input_names + ["whisper_attention", "audio_metas", "codec_inputs"]))

    @property
    def default_chat_template(self):
        return (
            "{% for message in messages %}"  # start looping through messages
            "<|im_start|>{{ message['role'] }}\n"  # start message
            "{% if message['content'] is string %}"  # plain string
            "{{ message['content'] }}"
            "{% else %}"
            "{% for content in message['content'] %}"
            "{% if content.get('type') == 'text' %}"
            "{{ content['text'] }}"
            "{% endif %}"
            "{% endfor %}"
            "{% endif %}"
            "<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
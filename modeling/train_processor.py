import torch
import librosa
import numpy as np
from transformers.processing_utils import ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature


class AsteroidTrainProcessor(ProcessorMixin):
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
        
    def process_audio_info(self, conversation, mode="und"): 
        wavs, codes = [], []
        for i, message in enumerate(conversation, start = 1):
            role, content = message["role"], message["content"]
            if role == "user" or (role == "assistant" and mode == "und" and i != len(conversation)):
                for ele in content:
                    if ele["type"] == "audio" and "audio_url" in ele:
                        wavs.append(librosa.load(ele["audio_url"], sr=16000)[0])
                    elif ele["type"] == "audio" and "audio" in ele:
                        wavs.append(ele["audio"])
            elif (role == "assistant" and mode == "gen") or (i == len(conversation)):
                for ele in content:
                    if ele["type"] == "audio" and "audio" in ele:
                        codes.append(ele["audio"])
        return wavs, codes
                    
    def __call__(
        self,
        conversation: str = None,
        wavs: list[np.ndarray] = None,
        codes: list[np.ndarray] = None,
        mode: str = "und"
    ):
        audio_inputs, real_lengths, codec_inputs = {each: None for each in self.model_input_names}, None, None
        if wavs is not None and len(wavs) > 0:
            audio_feat = self.feature_extractor(wavs, padding="max_length", return_attention_mask=True, sampling_rate=16000)
            audio_inputs["whisper_attention"] = audio_feat.pop("attention_mask")
            audio_inputs["input_features"] = audio_feat.pop("input_features")
            audio_lengths = audio_inputs["whisper_attention"].sum(-1).tolist()
            real_lengths = [(lens - 7) // 8 + 1 for lens in audio_lengths]
            audio_inputs["input_features"] = torch.tensor(audio_inputs["input_features"]).to(torch.bfloat16)
            audio_inputs["whisper_attention"] = torch.tensor(audio_inputs["whisper_attention"]).bool()
                    
        if codes is not None and len(codes) > 0:
            codec_inputs = np.concatenate(codes)
            audio_inputs["codec_inputs"] = codec_inputs
            
        input_ids, labels, widx, cidx = [], [], 0, 0
        tosee = ""
        for i, message in enumerate(conversation, start=1):
            role, content = message["role"], message["content"]
            content = [each["text"] for each in content if each["type"] == "text"][0]
            content = f"<|im_start|>{role}\n{content}<|im_end|>\n"
            parts, final_txt = content.split("<|AUDIO|>"), ""
            for part in parts[:-1]:
                if role == "user" or (role == "assistant" and mode == "und" and i != len(conversation)):
                    extr = self.audio_bos_token + self.audio_token * real_lengths[widx] + self.audio_eos_token
                    final_txt, widx = final_txt + part + extr, widx + 1
                elif (role == "assistant" and mode == "gen") or (i == len(conversation)):
                    extr = self.audio_bos_token + self.gen_token * len(codes[cidx]) + self.audio_eos_token
                    final_txt, cidx = final_txt + part + extr, cidx + 1
            tosee = tosee + final_txt + parts[-1]
            iids = self.tokenizer.encode(final_txt + parts[-1])
            input_ids.append(np.array(iids))
            if role == "user" or (role == "assistant" and mode == "und" and i != len(conversation)):
                labels.append(np.full(len(iids), -100))
            else:
                temp_labels = np.full(len(iids), -100)
                temp_labels[3:] = np.array(iids)[3:]
                labels.append(temp_labels)
                        
        input_ids = np.concatenate(input_ids)
        temp_labels = np.concatenate(labels)
        attention_mask = np.ones(input_ids.shape, dtype=np.bool_)  
        whisper_mask = (input_ids == self.audio_token_id).astype(np.bool_)  
        codec_mask = (input_ids == self.gen_token_id).astype(np.bool_)
        
        labels = np.full((len(temp_labels), 8), -100)
        if codec_inputs is not None: 
            labels[temp_labels == self.gen_token_id] = codec_inputs
        labels = np.concatenate([temp_labels[:, None], labels], axis=1)
        return {**audio_inputs, **dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels, whisper_mask=whisper_mask, codec_mask=codec_mask)}
        
    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        feature_extractor_input_names = self.feature_extractor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + feature_extractor_input_names)) + ["whisper_attention", "codec_inputs", "whisper_mask", "codec_mask"]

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
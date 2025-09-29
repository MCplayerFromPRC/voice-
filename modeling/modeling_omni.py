import os
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Union, Optional
from transformers.cache_utils import Cache
from modeling_rvq import AsteroidRVQ, RVQConfig
from transformers.modeling_outputs import ModelOutput
from modeling_whisper import Whispering, WhisperConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.loss.loss_utils import ForCausalLMLoss
from modeling_talker import AsteroidSingleTalker, TalkerConfig
from transformers.configuration_utils import PretrainedConfig
from transformers.models.qwen3 import Qwen3Model, Qwen3Config



class AdaptorConfig(PretrainedConfig):
    model_type = "adaptor"
    def __init__(self, lm_dim=4096, whisper_dim=1280, codebook_dim=512, intermediate_dim=8192, **kwargs):
        super().__init__(**kwargs)
        self.lm_dim = lm_dim
        self.whisper_dim = whisper_dim
        self.codebook_dim = codebook_dim
        self.intermediate_dim = intermediate_dim


class AsteroidConfig(PretrainedConfig):
    model_type = "asteroid"

    def __init__(
        self,
        whisper_config: WhisperConfig = None,
        adaptor_config: AdaptorConfig = None,
        rvq_config: RVQConfig = None,
        language_config: Qwen3Config = None,
        talker_config: TalkerConfig = None,
        initializer_range=0.02,
        audio_token_id=151654,
        gen_token_id=151656,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if isinstance(whisper_config, dict):
            self.whisper_config = WhisperConfig(**whisper_config)
        else:
            self.whisper_config = WhisperConfig()
            
        if isinstance(adaptor_config, dict):
            self.adaptor_config = AdaptorConfig(**adaptor_config)
        else:
            self.adaptor_config = AdaptorConfig()
            
        if isinstance(rvq_config, dict):
            self.rvq_config = RVQConfig(**rvq_config)
        else:
            self.rvq_config = RVQConfig()
            
        if isinstance(language_config, dict):
            self.language_config = Qwen3Config(**language_config)
        else:
            self.language_config = Qwen3Config()
            
        if isinstance(talker_config, dict):
            self.talker_config = TalkerConfig(**talker_config)
        else:
            self.talker_config = TalkerConfig()
        self.initializer_range = initializer_range
        self.audio_token_id = audio_token_id
        self.gen_token_id = gen_token_id


class AsteroidPretrainedModel(PreTrainedModel):
    config_class = AsteroidConfig
    base_model_prefix = "asteroid"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
                
                
@dataclass
class AsteroidOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    talker_hidden_state: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
                

class AsteroidAdaptor(nn.Module):
    def __init__(self, config: AdaptorConfig, mode="und", bias=False):
        super().__init__()
        if mode == "und":
            self.gate_proj = nn.Linear(config.whisper_dim, config.intermediate_dim, bias=bias)
            self.up_proj = nn.Linear(config.whisper_dim, config.intermediate_dim, bias=bias)
        elif mode == "gen":
            self.gate_proj = nn.Linear(config.codebook_dim, config.intermediate_dim, bias=bias)
            self.up_proj = nn.Linear(config.codebook_dim, config.intermediate_dim, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_dim, config.lm_dim, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_state):
        gated = self.act_fn(self.gate_proj(hidden_state))
        up = self.up_proj(hidden_state)
        combined = gated * up
        return self.down_proj(combined)
    
                
class AsteroidModel(AsteroidPretrainedModel):
    def __init__(self, config: AsteroidConfig):
        super().__init__(config)
        self.config = config
        
        config.whisper_config.torch_dtype = config.torch_dtype
        self.whisper = Whispering._from_config(config.whisper_config)

        adaptor_config = config.adaptor_config
        self.und_adaptor = AsteroidAdaptor(adaptor_config, "und")
        self.gen_adaptor = AsteroidAdaptor(adaptor_config, "gen")

        rvq_config = config.rvq_config
        self.rvq = AsteroidRVQ._from_config(rvq_config)

        config.language_config.torch_dtype = config.torch_dtype
        self.language_model = Qwen3Model._from_config(config.language_config)
        
        talker_config = config.talker_config
        self.talker = AsteroidSingleTalker._from_config(talker_config)
                                                                    
        self.talker_head = nn.Linear(talker_config.hidden_size, talker_config.vocab_size, bias=False)
        self.lm_head = nn.Linear(config.language_config.hidden_size, config.language_config.vocab_size, bias=False)
        
        self.post_init()
        
    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()
        
    def get_audio_features(self, audio_wavs, whisper_attention, audio_codes, align_grad):
        bs, _, seq_len = audio_wavs.shape
        seq_len = seq_len // 2
        conv_out, pool_out = self.whisper._get_feat_extract_output_lengths(whisper_attention.sum(-1))
        seq_exp = torch.arange(0, seq_len, dtype=audio_wavs.dtype, device=audio_wavs.device).unsqueeze(0).expand(bs, seq_len)
        len_exp = conv_out.unsqueeze(1).expand(bs, seq_len)
        if not align_grad:
            whisper_indices = (seq_exp >= len_exp).view(bs, 1, 1, seq_len).expand(bs, 1, seq_len, seq_len)
            whisper_attention = whisper_indices.to(dtype=self.whisper.conv1.weight.dtype, device=self.whisper.conv1.weight.device)
            whisper_attention[whisper_indices] = float("-inf")
        else:
            whisper_attention = None
        whisper_embeds = self.whisper(audio_wavs, attention_mask=whisper_attention).last_hidden_state
        whisper_seq_len = self.config.whisper_config.max_source_positions // 4
        whisper_mask = torch.arange(whisper_seq_len, device=pool_out.device)[None, :] < pool_out[:, None]
        whisper_embeds_masked = whisper_embeds[whisper_mask]
        whisper_embeds = self.und_adaptor(whisper_embeds_masked)
            
        if audio_codes is not None:
            codec_embeds = self.gen_adaptor(self.rvq.get_embeds(audio_codes))

        return whisper_embeds if audio_wavs is not None else None, codec_embeds if audio_codes is not None else None
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[list[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        input_features: Optional[torch.FloatTensor] = None,
        whisper_attention: Optional[torch.Tensor] = None,
        codec_inputs: Optional[torch.Tensor] = None,
        whisper_mask: Optional[torch.Tensor] = None,
        codec_mask: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[tuple, AsteroidOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if input_features is not None or codec_inputs is not None:
                align_grad = False
                if input_features is None:
                    input_features = torch.randn(1, 128, 3000, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
                    whisper_attention = torch.zeros(1, 3000, dtype=torch.long, device=inputs_embeds.device)
                    align_grad = True
                wsp_embeds, cdc_embeds = self.get_audio_features(input_features, whisper_attention, codec_inputs, align_grad)
                if wsp_embeds is not None:
                    assert wsp_embeds.shape[0] == whisper_mask.sum(), f"shape A {wsp_embeds.shape[0]}, shape B {whisper_mask.sum()}"
                    whisper_mask = whisper_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                    wsp_embeds = wsp_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(whisper_mask, wsp_embeds)
                if cdc_embeds is not None:
                    assert cdc_embeds.shape[0] == codec_mask.sum(), f"shape A {cdc_embeds.shape[0]}, shape B {codec_mask.sum()}"
                    codec_mask = codec_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                    cdc_embeds = cdc_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(codec_mask, cdc_embeds)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )
        
        hidden_states = outputs.last_hidden_state
        text_logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            text_loss = ForCausalLMLoss(text_logits, labels[..., 0], self.config.language_config.vocab_size)
            if codec_inputs is not None:
                talker_input = outputs.hidden_states[-(self.config.talker_config.num_hidden_layers + 1)]
                talker_hidden = talker_input[labels[..., 1] != -100].reshape(-1, 1, self.config.talker_config.hidden_size)
                talker_input_hidden = torch.cat([talker_hidden, self.talker.embed_tokens(codec_inputs[..., :-1])], dim=1)
                talker_outputs = self.talker(inputs_embeds=talker_input_hidden)
                taker_out_hidden = talker_outputs[0]
                talker_logits = self.talker_head(taker_out_hidden)
                talker_loss = ForCausalLMLoss(talker_logits, None, self.config.talker_config.vocab_size, shift_labels=codec_inputs.contiguous())
                loss = talker_loss + text_loss
            else:
                loss = text_loss
             
        return AsteroidOutputWithPast(
            loss = loss,
            logits = text_logits,
            past_key_values = outputs.past_key_values,
            talker_hidden_state = outputs.hidden_states[-(self.config.talker_config.num_hidden_layers + 1)],
            last_hidden_state = outputs.last_hidden_state,
            attentions = outputs.attentions,
        )
            
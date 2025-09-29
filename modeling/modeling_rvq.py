import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from transformers.activations import ACT2FN
from transformers.modeling_utils import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig


class RVQConfig(PretrainedConfig):
    model_type = "rvq"
    def __init__(self, 
        rvq = 8,
        booksize = 1024,
        bookdim = 512,
        meldim = 3072,
        adaptor_dim = 768,
        adaptor_idim = 3072,
        adaptor_odim = 3072, 
        adaptor_fdim = 3072,
        adaptor_pos = 375,
        adaptor_layer = 4,
        adaptor_head = 12,
        up_dim = 768,
        up_stride = 4,
        melbin = 80,
        sr = 16000,
        hop_length = 160, 
        decoder_stride = 2,
        decoder_kernel = 3,
        decoder_dim = 768,
        decoder_scale = False,
        decoder_range = 30,
        decoder_layer = 12,
        decoder_head = 12,
        decoder_fdim = 3072,
        enhancer_idim = 80,
        enhancer_dim = 512,
        intermediate_dim = 4096,
        enhancer_layer = 30,
        n_fft = 960,
        hop_size = 240,
        padding = "same",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.rvq = rvq
        self.meldim = meldim
        self.bookdim = bookdim
        self.booksize = booksize
        self.adaptor_dim = adaptor_dim
        self.adaptor_idim = adaptor_idim
        self.adaptor_odim = adaptor_odim
        self.adaptor_fdim = adaptor_fdim
        self.adaptor_pos = adaptor_pos
        self.adaptor_layer = adaptor_layer
        self.adaptor_head = adaptor_head
        self.up_dim = up_dim
        self.up_stride = up_stride
        self.melbin = melbin
        self.sr = sr
        self.hop_length = hop_length
        self.decoder_stride = decoder_stride
        self.decoder_kernel = decoder_kernel
        self.decoder_dim = decoder_dim
        self.decoder_scale = decoder_scale
        self.decoder_range = decoder_range
        self.decoder_layer = decoder_layer
        self.decoder_head= decoder_head
        self.decoder_fdim = decoder_fdim
        self.enhancer_idim = enhancer_idim
        self.enhancer_dim = enhancer_dim
        self.intermediate_dim = intermediate_dim
        self.enhancer_layer = enhancer_layer
        self.n_fft = n_fft
        self.hop_size = hop_size
        self.padding = padding
        self.initializer_range = 0.02
        
        
def sinusoids(length, channels, max_timescale=10000):
    assert channels % 2 == 0
    log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


def get_sequence_mask(inputs, inputs_length):
    if inputs.dim() == 3:
        bsz, tgt_len, _ = inputs.size()
    else:
        bsz, tgt_len = inputs_length.shape[0], torch.max(inputs_length)
    sequence_mask = torch.arange(0, tgt_len).to(inputs.device)
    sequence_mask = torch.lt(sequence_mask, inputs_length.reshape(bsz, 1)).view(bsz, tgt_len, 1)
    return sequence_mask


class VarLenAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, causal=False, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.causal = causal
        self.dropout = nn.Dropout(dropout)
        self.scaling = self.head_dim ** -0.5
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def _create_attention_mask(self, seq_len, max_len, device, dtype):
        bsz = seq_len.size(0)
        mask = torch.ones(bsz, 1, max_len, max_len, device=device, dtype=dtype)
        seq_indices = torch.arange(max_len, device=device).unsqueeze(0)
        seq_len_expanded = seq_len.unsqueeze(1)
        valid_mask = seq_indices < seq_len_expanded.unsqueeze(-1)
        mask = mask * (valid_mask.unsqueeze(2) & valid_mask.unsqueeze(3)).to(dtype)
        if self.causal:
            causal_mask = torch.triu(torch.ones(max_len, max_len, device=device, dtype=torch.bool), diagonal=1)
            mask = mask * (~causal_mask.unsqueeze(0).unsqueeze(1)).to(dtype)
        mask = mask + (1.0 - mask) * torch.finfo(dtype).min
        return mask

    def forward(self, hidden_states: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        bsz, max_len, _ = hidden_states.size()
        query = self.q_proj(hidden_states) * self.scaling
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)
        query = query.view(bsz, max_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(bsz, max_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(bsz, max_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = torch.matmul(query, key.transpose(-1, -2))
        attn_mask = self._create_attention_mask(seq_len, max_len, hidden_states.device, attn_scores.dtype)
        attn_scores = attn_scores + attn_mask
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, value)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, max_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        return attn_output


class OmniWhisperTransformerLayer(nn.Module):
    def __init__(self, activation_function="gelu", d_model=1280, attention_heads=20, ffn_dim=5120, causal=False):
        super().__init__()
        self.embed_dim = d_model
        self.self_attn = VarLenAttention(self.embed_dim, attention_heads, causal)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = ACT2FN[activation_function]
        self.fc1 = nn.Linear(self.embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(self, hidden_states: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, seq_len)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states
        if (hidden_states.dtype == torch.float16 or hidden_states.dtype == torch.bfloat16) and \
           (torch.isinf(hidden_states).any() or torch.isnan(hidden_states).any()):
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)
        return hidden_states
        
        
class RVQTransformer(nn.Module):
    def __init__(
        self, 
        input_dim=1280,
        d_model=1280,
        output_dim=1280,
        max_source_positions=1500,
        encoder_layers=32,
        encoder_attention_heads=20,
        encoder_ffn_dim=5120,
        activation_function="gelu",
    ):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_source_positions = max_source_positions
        self.proj = nn.Linear(input_dim, d_model, bias=True)
        self.register_buffer("positional_embedding", sinusoids(self.max_source_positions, d_model))
        self.layers = nn.ModuleList([
            OmniWhisperTransformerLayer(activation_function, d_model, encoder_attention_heads, encoder_ffn_dim, False) 
            for _ in range(encoder_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, output_dim, bias=True)


    def forward(self, input_features: torch.Tensor, input_length: torch.Tensor, output_hidden_states: bool = False):
        output_length = input_length.long()
        hidden_states = self.proj(input_features.permute(0, 2, 1)).permute(0, 2, 1)
        hidden_states = hidden_states.permute(0, 2, 1)
        tgt_len = hidden_states.size()[1]
        if tgt_len < self.positional_embedding.shape[0]:
            current_positional_embedding = self.positional_embedding[:tgt_len]
        else:
            current_positional_embedding = self.positional_embedding
        hidden_states = (hidden_states.to(torch.float32) + current_positional_embedding).to(hidden_states.dtype)
        attention_mask = get_sequence_mask(hidden_states, output_length)
        hidden_states_all_layers = () if output_hidden_states else None
        for encoder_layer in self.layers:
            if output_hidden_states:
                hidden_states_all_layers = hidden_states_all_layers + (hidden_states,)
            hidden_states = encoder_layer(hidden_states, output_length)
        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            hidden_states_all_layers = hidden_states_all_layers + (hidden_states,)
        hidden_states = torch.where(attention_mask, hidden_states, 0)
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = self.out_proj(hidden_states.permute(0, 2, 1)).permute(0, 2, 1)
        if not output_hidden_states:
            return hidden_states, output_length
        else:
            return hidden_states, output_length, hidden_states_all_layers
        
        
class RVQUpsampler(nn.Module):
    def __init__(self, d_model=1280, stride=4):
        super().__init__()
        self.d_model = d_model
        self.stride = stride
        self.up_conv = nn.ConvTranspose1d(stride * d_model, d_model, stride, stride, bias=False)

    def forward(self, x, input_length):
        res = self.up_conv(x)
        output_length = input_length * self.stride
        return res, output_length
    

class RVQDecoder(nn.Module):
    def __init__(
        self, 
        num_mel_bins=128, 
        sampling_rate=16000, 
        hop_length=160, 
        stride_size=2, 
        kernel_size=3, 
        d_model=1280, 
        scale_embedding=True, 
        max_audio_seconds=30, 
        decoder_layers=32, 
        decoder_attention_heads=20, 
        decoder_ffn_dim=5120, 
        activation_function="gelu",
    ):
        super().__init__()
        self.max_source_positions = (max_audio_seconds * sampling_rate // hop_length) // stride_size
        self.embed_scale = math.sqrt(d_model) if scale_embedding else 1.0
        self.num_mel_bins = num_mel_bins
        self.d_model = d_model
        self.stride_size = stride_size
        self.deconv1 = nn.ConvTranspose1d(d_model, d_model, kernel_size, stride_size, 0, 0)
        self.deconv2 = nn.ConvTranspose1d(d_model, num_mel_bins, kernel_size, 1, 0)
        self.register_buffer("positional_embedding", sinusoids(self.max_source_positions, d_model))
        self.layers = nn.ModuleList([
            OmniWhisperTransformerLayer(activation_function, d_model, decoder_attention_heads, decoder_ffn_dim, False) 
            for _ in range(decoder_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)


    def forward(self, hidden_states, input_length):
        hidden_states = hidden_states.transpose(1, 2)
        tgt_len = hidden_states.size()[1]
        if tgt_len < self.positional_embedding.shape[0]:
            current_positional_embedding = self.positional_embedding[:tgt_len]
        else:
            current_positional_embedding = self.positional_embedding
        hidden_states = (hidden_states.to(torch.float32) + current_positional_embedding).to(hidden_states.dtype)
        attention_mask = get_sequence_mask(hidden_states, input_length)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, input_length)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = torch.where(attention_mask, hidden_states, 0)
        hidden_states = hidden_states.permute(0, 2, 1)
        output_features = nn.functional.gelu(self.deconv1(hidden_states))
        output_features = nn.functional.gelu(self.deconv2(output_features))
        expected_length = tgt_len * self.stride_size
        if output_features.size(2) > expected_length:
            output_features = output_features[:, :, :expected_length]
        output_length = input_length * self.stride_size
        return output_features, output_length
    
    
class AdaLayerNorm(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = embedding_dim
        self.scale = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        self.shift = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        torch.nn.init.ones_(self.scale.weight)
        torch.nn.init.zeros_(self.shift.weight)

    def forward(self, x: torch.Tensor, cond_embedding_id: torch.Tensor) -> torch.Tensor:
        scale = self.scale(cond_embedding_id)
        shift = self.shift(cond_embedding_id)
        x = nn.functional.layer_norm(x, (self.dim,), eps=self.eps)
        x = x * scale + shift
        return x
    
    
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int, layer_scale_init_value: float, adanorm_num_embeddings: Optional[int] = None,):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.adanorm = adanorm_num_embeddings is not None
        if adanorm_num_embeddings:
            self.norm = AdaLayerNorm(adanorm_num_embeddings, dim, eps=1e-6)
        else:
            self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)if layer_scale_init_value > 0 else None

    def forward(self, x: torch.Tensor, cond_embedding_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        if self.adanorm:
            assert cond_embedding_id is not None
            x = self.norm(x, cond_embedding_id)
        else:
            x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.transpose(1, 2)
        x = residual + x
        return x
    

class VocosBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int,
        dim: int,
        intermediate_dim: int,
        num_layers: int,
        layer_scale_init_value: Optional[float] = None,
        adanorm_num_embeddings: Optional[int] = None,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.adanorm = adanorm_num_embeddings is not None
        if adanorm_num_embeddings:
            self.norm = AdaLayerNorm(adanorm_num_embeddings, dim, eps=1e-6)
        else:
            self.norm = nn.LayerNorm(dim, eps=1e-6)
        layer_scale_init_value = layer_scale_init_value or 1 / num_layers
        self.convnext = nn.ModuleList([
            ConvNeXtBlock(dim, intermediate_dim, layer_scale_init_value, adanorm_num_embeddings) for _ in range(num_layers)
        ])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        bandwidth_id = kwargs.get("bandwidth_id", None)
        x = self.embed(x)
        if self.adanorm:
            assert bandwidth_id is not None
            x = self.norm(x.transpose(1, 2), cond_embedding_id=bandwidth_id)
        else:
            x = self.norm(x.transpose(1, 2))
        x = x.transpose(1, 2)
        for conv_block in self.convnext:
            x = conv_block(x, cond_embedding_id=bandwidth_id)
        x = self.final_layer_norm(x.transpose(1, 2))
        return x
    
    
class ISTFT(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int, padding: str = "same"):
        super().__init__()
        if padding not in ["center", "same"]:
            raise ValueError("Padding must be 'center' or 'same'.")
        self.padding = padding
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        window = torch.hann_window(win_length)
        self.register_buffer("window", window)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if self.padding == "center":
            return torch.istft(spec, self.n_fft, self.hop_length, self.win_length, self.window, center=True,)
        elif self.padding == "same":
            pad = (self.win_length - self.hop_length) // 2
        else:
            raise ValueError("Padding must be 'center' or 'same'.")

        assert spec.dim() == 3, "Expected a 3D tensor as input"
        T = spec.shape[-1]
        ifft = torch.fft.irfft(spec, self.n_fft, dim=1, norm="backward")
        ifft = ifft * self.window[None, :, None]
        output_size = (T - 1) * self.hop_length + self.win_length
        y = torch.nn.functional.fold(ifft, output_size=(1, output_size), kernel_size=(1, self.win_length), stride=(1, self.hop_length))[:, 0, 0, pad:-pad]
        window_sq = self.window.square().expand(1, T, -1).transpose(1, 2)
        window_envelope = torch.nn.functional.fold(window_sq, output_size=(1, output_size), kernel_size=(1, self.win_length), stride=(1, self.hop_length)).squeeze()[pad:-pad]
        assert (window_envelope > 1e-11).all()
        y = y / window_envelope
        return y
    
    
class ISTFTHead(nn.Module):
    def __init__(self, dim: int, n_fft: int, hop_length: int, padding: str = "same"):
        super().__init__()
        out_dim = n_fft + 2
        self.out = torch.nn.Linear(dim, out_dim)
        self.istft = ISTFT(n_fft=n_fft, hop_length=hop_length, win_length=n_fft, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.out(x).transpose(1, 2)
        mag, p = x.chunk(2, dim=1)
        mag = torch.exp(mag)
        mag = torch.clip(mag, max=1e2)
        x = torch.cos(p)
        y = torch.sin(p)
        original_dtype = x.dtype
        S = mag.float() * (x.float() + 1j * y.float())
        audio = self.istft(S)
        audio = audio.to(original_dtype)
        return audio
    
    
class RVQEnhancer(nn.Module):
    def __init__(
        self,
        input_channels: int = 128,
        dim: int = 512,
        intermediate_dim: int = 4096,
        num_layers: int = 30,
        n_fft: int = 640,
        hop_size: int = 160,
        padding: str = "same",
        adanorm_num_embeddings = None,
    ):
        super().__init__()

        self.backbone = VocosBackbone(
            input_channels=input_channels,
            dim=dim,
            intermediate_dim=intermediate_dim,
            num_layers=num_layers,
            adanorm_num_embeddings=adanorm_num_embeddings,
        )
        self.head = ISTFTHead(dim, n_fft, hop_size, padding)
        self.hop_size = hop_size

    def forward(self, x, input_length):
        x = self.backbone(x)
        x = self.head(x)
        output_length = input_length * self.hop_size
        return x[:, None, :], output_length
        

class AsteroidRVQ(PreTrainedModel):
    config_class = RVQConfig
    base_model_prefix = "rvq"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    
    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
                
    def __init__(self, config: RVQConfig):
        super().__init__(config)
        self.config = config
        self.register_buffer("codebook_shelf", torch.zeros(config.rvq, config.booksize, config.bookdim))
        self.o_proj = nn.Conv1d(in_channels=config.bookdim, out_channels=config.meldim, kernel_size=1)
        self.rvq_adaptor = RVQTransformer(config.adaptor_idim, config.adaptor_dim, config.adaptor_odim, config.adaptor_pos, config.adaptor_layer, config.adaptor_head, config.adaptor_fdim)
        self.upsampler = RVQUpsampler(d_model=config.up_dim, stride=config.up_stride)
        self.rvq_decoder = RVQDecoder(
            num_mel_bins=config.melbin, sampling_rate=config.sr, hop_length=config.hop_length, stride_size=config.decoder_stride, kernel_size=config.decoder_kernel, 
            d_model=config.decoder_dim, scale_embedding=config.decoder_scale, max_audio_seconds=config.decoder_range, decoder_layers=config.decoder_layer,
            decoder_attention_heads=config.decoder_head, decoder_ffn_dim=config.decoder_fdim
        )
        self.rvq_enhancer = RVQEnhancer(config.enhancer_idim, config.enhancer_dim, config.intermediate_dim, config.enhancer_layer, config.n_fft, config.hop_size, config.padding)
        self.post_init()
        
    @torch.no_grad()
    def get_embeds(self, codes: torch.Tensor):
        bs = codes.shape[0]
        codebook_expand = self.codebook_shelf.unsqueeze(0)
        codes_expand = codes.unsqueeze(-1).expand(-1, -1, self.config.bookdim)
        gathered = torch.gather(codebook_expand.expand(bs, -1, -1, -1), 2, codes_expand.unsqueeze(2))
        gathered = gathered.squeeze(2)
        return gathered.sum(dim=1)
    
    @torch.no_grad()   
    def decode_chunk(self, chunk_code, chunk_length):
        batch_size, seq_len = chunk_code.shape[:2]
        embeds = torch.zeros(batch_size, self.config.bookdim, seq_len, device=self.device, dtype=torch.float32)
        for i in range(self.config.rvq):
            code = chunk_code[..., i]
            embeds += F.embedding(code, self.codebook_shelf[i]).transpose(1, 2).float()
        embeds = self.o_proj(embeds)
        rvq_adapter_output, rvq_adapter_output_length = self.rvq_adaptor(embeds, chunk_length) 
        upsample_output, upsample_output_length = self.upsampler(rvq_adapter_output, rvq_adapter_output_length)
        acoustic_decoder_output, acoustic_decoder_output_length = self.rvq_decoder(upsample_output, upsample_output_length)
        wav, length = self.rvq_enhancer(acoustic_decoder_output, acoustic_decoder_output_length)
        return wav, length
    
    @torch.no_grad()
    def forward(self, input_ids: List[torch.Tensor]):
        chunk_code_length = 375
        duration_code_length = 250
        duration_wav_length = 480000
        max_code_length = max(codes.shape[0] for codes in input_ids)
        batch_size = len(input_ids)
        codes_tensor = torch.zeros(batch_size, max_code_length, self.config.rvq, device=self.device, dtype=torch.long)
        code_lengths = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        for i, codes in enumerate(input_ids):
            codes_tensor[i, :codes.shape[0], :] = codes.to(self.device)
            code_lengths[i] = codes.shape[0]

        max_chunks = (max_code_length + duration_code_length - 1) // duration_code_length
        wav_list = []

        for chunk_idx in range(max_chunks):
            start = chunk_idx * duration_code_length
            end = min(start + chunk_code_length, max_code_length)
            chunk_codes = codes_tensor[:, start:end, :]
            chunk_code_lengths = torch.clamp(code_lengths - start, 0, end - start)
            if chunk_code_lengths.max() == 0: continue
            chunk_wav, chunk_length = self.decode_chunk(chunk_codes, chunk_code_lengths)
            valid_wav_lengths = torch.clamp(chunk_length, 0, duration_wav_length)
            valid_chunk_wav = torch.zeros(batch_size, 1, duration_wav_length, device=self.device)
            for b in range(batch_size):
                if valid_wav_lengths[b] > 0:
                    valid_chunk_wav[b, :, :valid_wav_lengths[b]] = chunk_wav[b, :, :valid_wav_lengths[b]]
            wav_list.append(valid_chunk_wav)

        if wav_list:
            wav_tensor = torch.cat(wav_list, dim=-1)
            syn_wav_list = [wav_tensor[i, :, :code_lengths[i] * 1920] for i in range(batch_size)]
        else:
            syn_wav_list = [torch.zeros(0, device=self.device) for _ in range(batch_size)]
            
        return syn_wav_list
import sys
import torch
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/ytgong/XY_Tokenizer_0619")

import re
import torch.nn.functional as F
from collections import OrderedDict
from xy_tokenizer.model import XY_Tokenizer
from transformers import AutoModelForCausalLM
from modeling_omni import AsteroidModel, AsteroidConfig, WhisperConfig, Qwen3Config, TalkerConfig, AdaptorConfig, RVQConfig

BASE_PATH = "/inspire/hdd/project/embodied-multimodality/public"
SPT_CONFIG_PATH = f"{BASE_PATH}/"
SPT_CHECKPOINT_PATH = f"{BASE_PATH}/ytgong/XY_Tokenizer_0619/weights/xy_tokenizer.ckpt"
qwen3config = Qwen3Config.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/tts_omni/mositts/v1/qwen3")
qwen3config.torch_dtype = "float32"
talkerconfig = TalkerConfig(hidden_size=qwen3config.hidden_size, intermediate_size=qwen3config.intermediate_size)
whisperconfig = WhisperConfig()
adaptorconfig = AdaptorConfig(lm_dim=qwen3config.hidden_size)
rvqconfig = RVQConfig()
asteroidconfig = AsteroidConfig()

asteroidconfig.adaptor_config = adaptorconfig
asteroidconfig.rvq_config = rvqconfig
asteroidconfig.whisper_config = whisperconfig
asteroidconfig.talker_config = talkerconfig
asteroidconfig.language_config = qwen3config

model = AsteroidModel(asteroidconfig)

from transformers import AutoModelForSpeechSeq2Seq
whispers = AutoModelForSpeechSeq2Seq.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/checkpoint/Whisperv3", torch_dtype=torch.float32)
spt3 = XY_Tokenizer.load_from_checkpoint(config_path=SPT_CONFIG_PATH, ckpt_path=SPT_CHECKPOINT_PATH)
qwen3 = AutoModelForCausalLM.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/tts/checkpoint/Qwen3-1.7B-Base", torch_dtype=torch.float32)

def conver_whisper(bmodel, amodel):
    b_state = bmodel.state_dict()
    a_state = amodel.state_dict()
    converted_state = OrderedDict()
    matched, skipped = [], []
    
    def convert_name(name):
        name = name.replace("self_attn.out_proj", "self_attn.o_proj")
        name = name.replace("embed_positions", "embed_tokens")
        name = name.replace("layer_norm", "norm")
        name = name.replace("self_attn_norm", "input_layer_norm")
        name = name.replace("final_norm", "post_layer_norm")
        name = re.sub(r"(layers\.\d+)\.fc1", r"\1.mlp.fc1", name)
        name = re.sub(r"(layers\.\d+)\.fc2", r"\1.mlp.fc2", name)
        return name

    for aname in a_state.keys():
        if re.match(r".*k_proj.bias$", aname) and aname not in converted_state:
            converted_state[aname] = torch.zeros_like(a_state[aname])

    for bname, bparam in b_state.items():
        aname = convert_name(bname)
        if aname in a_state:
            if bparam.shape == a_state[aname].shape:
                converted_state[aname] = bparam
                matched.append((bname, aname))
            else:
                skipped.append((bname, aname, "shape mismatch"))
        else:
            skipped.append((bname, aname, "not found in target model"))

    print(f"\n✅ 成功加载 {len(matched)} 个权重参数")
    print(f"⚠️ 跳过 {len(skipped)} 个参数：\n")
    for bname, aname, reason in skipped:
        print(f"  ❌ {bname} → {aname}  -->  {reason}")

    return converted_state


def conver_rvq(bmodel, amodel):
    b_state = bmodel.state_dict()
    a_state = amodel.state_dict()
    converted_state = OrderedDict()
    matched, skipped = [], []
    
    def convert_name(name):
        name = name.replace("quantizer.output_proj.", "o_proj.")
        name = name.replace("post_rvq_adapter.", "rvq_adaptor.")
        name = name.replace("enhanced_vocos.", "rvq_enhancer.")
        name = name.replace("acoustic_decoder.", "rvq_decoder.")
        name = name.replace("upsample.", "upsampler.")
        return name
    codebooks = []
    for bname, bparam in b_state.items():
        aname = convert_name(bname)
        if aname in a_state:
            if bparam.shape == a_state[aname].shape:
                converted_state[aname] = bparam
                matched.append((bname, aname))
            else:
                skipped.append((bname, aname, "shape mismatch"))
        else:
            skipped.append((bname, aname, "not found in target model"))
            
    for i in range(8):
        codebooks.append(b_state[f"quantizer.quantizers.{i}.codebook"])
    codebooks = torch.stack(codebooks)
    converted_state["codebook_shelf"] = codebooks
    weight_v = b_state["quantizer.output_proj.weight_v"]
    weight_g = b_state["quantizer.output_proj.weight_g"]
    print(weight_v.shape)
    print(weight_g.shape)
    weight = F.normalize(weight_v, dim=1) * weight_g
    print(weight.shape)
    converted_state["o_proj.weight"] = weight
    print(f"\n✅ 成功加载 {len(matched)} 个权重参数")
    print(f"⚠️ 跳过 {len(skipped)} 个参数：\n")
    for bname, aname, reason in skipped:
        print(f"  ❌ {bname} → {aname}  -->  {reason}")

    return converted_state

def conver_qwen3(bmodel, amodel):
    b_state = bmodel.state_dict()
    a_state = amodel.state_dict()
    converted_state = OrderedDict()
    matched, skipped = [], []
    
    for bname, bparam in b_state.items():
        aname = bname
        if aname in a_state:
            if bparam.shape == a_state[aname].shape:
                converted_state[aname] = bparam
                matched.append((bname, aname))
            else:
                skipped.append((bname, aname, "shape mismatch"))
        else:
            skipped.append((bname, aname, "not found in target model"))

    print(f"\n✅ 成功加载 {len(matched)} 个权重参数")
    print(f"⚠️ 跳过 {len(skipped)} 个参数：\n")
    for bname, aname, reason in skipped:
        print(f"  ❌ {bname} → {aname}  -->  {reason}")

    return converted_state

def conver_talker(bmodel, amodel):
    b_layers = bmodel.layers[-4:]  # Qwen3 最后4层
    a_layers = amodel.layers  # Talker 的4层
    
    matched, skipped = [], []
    converted_state = OrderedDict()
    
    for i, (b_layer, a_layer) in enumerate(zip(b_layers, a_layers)):
        b_state = b_layer.state_dict()
        a_state = a_layer.state_dict()
        for bname, bparam in b_state.items():
            if bname in a_state:
                if bparam.shape == a_state[bname].shape:
                    converted_state[f"decoder.layers.{i}.{bname}"] = bparam
                    matched.append((f"qwen3.layers[-{4-i}].{bname}", f"decoder.layers.{i}.{bname}"))
                else:
                    skipped.append((f"qwen3.layers[-{4-i}].{bname}", f"decoder.layers.{i}.{bname}", "shape mismatch"))
            else:
                skipped.append((f"qwen3.layers[-{4-i}].{bname}", f"decoder.layers.{i}.{bname}", "not found in target model"))
    
    print(f"\n✅ Talker 成功加载 {len(matched)} 个权重参数")
    print(f"⚠️ 跳过 {len(skipped)} 个参数：\n")
    for bname, aname, reason in skipped:
        print(f"  ❌ {bname} → {aname}  -->  {reason}")
    
    return converted_state

converted_state = conver_whisper(whispers.model.encoder, model.whisper)
model.whisper.load_state_dict(converted_state, strict=True)
converted_state = conver_rvq(spt3, model.rvq)
model.rvq.load_state_dict(converted_state, strict=True)
converted_state = conver_qwen3(qwen3.model, model.language_model)
model.language_model.load_state_dict(converted_state, strict=True)
model.lm_head.load_state_dict(qwen3.lm_head.state_dict(), strict=True)
converted_state = conver_talker(qwen3.model, model.talker)
model.talker.load_state_dict(converted_state, strict=False)
model.save_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/v0-Base")

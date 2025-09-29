import sys
import torch
from transformers import Trainer, TrainingArguments
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/dataworker")
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from modeling_omni import AsteroidModel
from data_utils import make_supervised_data_module


def main():
    prefix = "/inspire/hdd/project/embodied-multimodality/public"
    model = AsteroidModel.from_pretrained(f"{prefix}/btjiang/OmniArch1/HFCKPT/VoicePlus1/checkpoint-22000", torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    print("初始化dataloader")
    
    cachedir = f"{prefix}/btjiang/OmniArch1/dataworker/voiceplus2urg.npy"
    dsdirlist = [
        f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/chtts",
        f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/chvc",
        f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/entts",
        f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/envc",
        f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/instts",
        f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/soundevent",
        # f"{prefix}/TTSBackbone/data_path/voice-plus-soft/stage2/text",
        f"{prefix}/TTSBackbone/data_path/omni/dialog/instruct",
        f"{prefix}/TTSBackbone/data_path/omni/dialog/pure",
        f"{prefix}/TTSBackbone/data_path/omni/dialog/voice_clone2",
        f"{prefix}/TTSBackbone/data_path/omni/instruct/soundtag",
        f"{prefix}/TTSBackbone/data_path/omni/dialect/shanxi",
        f"{prefix}/TTSBackbone/data_path/omni/dialect/realguangdong",
        f"{prefix}/TTSBackbone/data_path/omni/dialect/realshanghai",
        f"{prefix}/TTSBackbone/data_path/omni/dialect/realsichuan"
    ]
    data_module = make_supervised_data_module(dsdirlist, cachedir, 10240, 151643)
    output_dir = f"{prefix}/btjiang/OmniArch1/HFCKPT/VoicePlus2"
    
    print("冻结参数")
    for name, param in model.named_parameters():
        if name.startswith("rvq."):
            param.requires_grad = False

    training_args = TrainingArguments(
        output_dir=output_dir,                # 输出目录
        per_device_train_batch_size=3,        # 每设备批次大小，根据显存调整
        gradient_accumulation_steps=4,        # 梯度累积步数，适应大模型
        num_train_epochs=2,                   # 训练轮数
        learning_rate=5e-5,                   # 学习率
        bf16=True,                            # 使用 bfloat16 训练
        logging_steps=1,                      # 每多少步记录一次日志
        save_steps=300,                       # 每多少步保存一次模型
        save_total_limit=5,                   # 最多保存几个检查点
        dataloader_num_workers=8,             # DataLoader 的工作线程数
        warmup_ratio=0.01,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-15,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        deepspeed="/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFTrain/zero2_config.json"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        **data_module
    )

    trainer.train()
    torch.cuda.synchronize()
    trainer.save_model(output_dir)

if __name__ == "__main__":
    main()
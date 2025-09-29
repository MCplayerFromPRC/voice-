import sys
import torch
from transformers import TrainingArguments, Trainer
from transformers.trainer_pt_utils import AcceleratorConfig
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/dataworker")
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from modeling_omni import AsteroidModel
from pack_utils import make_supervised_data_module


def main():
    prefix = "/inspire/hdd/project/embodied-multimodality/public"
    model = AsteroidModel.from_pretrained(f"{prefix}/btjiang/OmniArch1/HFCKPT/stagemid", torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    print("初始化dataloader")
    
    cachedir = f"{prefix}/btjiang/OmniArch1/dataworker/ttsd.npy"
    dsdirlist = [
        f"{prefix}/TTSBackbone/data_path/omni/dialog/pure",
        f"{prefix}/TTSBackbone/data_path/omni/dialog/pure",
    ]
    data_module = make_supervised_data_module(dsdirlist, cachedir, 8192, 151643)
    output_dir = f"{prefix}/btjiang/OmniArch1/HFCKPT/ttsd"
    
    print("冻结参数")
    for name, param in model.named_parameters():
        if name.startswith("rvq.") or name.startswith("whisper."):
            param.requires_grad = False

    acceleration_config = AcceleratorConfig(dispatch_batches=False)
    training_args = TrainingArguments(
        output_dir=output_dir,                # 输出目录
        per_device_train_batch_size=2,
        dataloader_num_workers=16,        
        gradient_accumulation_steps=2,        # 梯度累积步数，适应大模型
        max_steps=30000,
        learning_rate=5e-5,                   # 学习率
        bf16=True,                            # 使用 bfloat16 训练
        logging_steps=1,                      # 每多少步记录一次日志
        save_steps=500,                       # 每多少步保存一次模型
        save_total_limit=5,                   # 最多保存几个检查点
        warmup_ratio=0.01,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-15,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        ddp_find_unused_parameters=False,
        accelerator_config=acceleration_config,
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
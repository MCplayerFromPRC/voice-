import random
import sys
import torch
from torch.utils.tensorboard import SummaryWriter
from transformers import Trainer, TrainingArguments
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/cchang/projects/OmniArch1/dataworker")
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/cchang/projects/OmniArch1/modeling")
from modeling_omni import AsteroidModel
from data_utils import make_supervised_data_module


def main():
    prefix = "/inspire/hdd/project/embodied-multimodality/public"
    model = AsteroidModel.from_pretrained(f"{prefix}/btjiang/OmniArch1/HFCKPT/stagemid", torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    writer = SummaryWriter('runs/moss-voice++')
    seq_length = random.range(32)
    writer.add_graph(model, (torch.LongTensor([[random.range(10000) for j in range(seq_length)] for i in range(random.range(8))])))
    writer.close()
    print(model)


if __name__ == "__main__":
    main()
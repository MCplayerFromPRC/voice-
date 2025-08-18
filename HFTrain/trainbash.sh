cd /inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFTrain
source /inspire/hdd/project/embodied-multimodality/public/btjiang/miniconda/bin/activate
conda activate codec
wandb offline

# 分布式设置
NNODES=${WORLD_SIZE:-1}
echo $NNODES
NODE_RANK=${RANK:-0}
echo $NODE_RANK
MASTER_ADDR=${MASTER_ADDR:-$(hostname -i)}
echo $MASTER_ADDR
MASTER_PORT=${MASTER_PORT:-12345}
echo $MASTER_PORT

NPROC_PER_NODE=8

torchrun \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --nproc_per_node $NPROC_PER_NODE \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
    train.py \
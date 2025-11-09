export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_ENDPOINT=https://hf-mirror.com

MODEL_NAME_OR_PATH="/data/qiaokangyu/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B"
BASE_MODEL="llama3_8B"
MODEL_TYPE="llama"
CLUSTER_DATA_DIR="results/main/cluster_data/fineweb_edu"
TARGET_SPARSITY=0.75
N_CLUSTERS=8
GRANU="block"

ROUTER_CONFIG_PATH=${CLUSTER_DATA_DIR}/cluster_${N_CLUSTERS}/${BASE_MODEL}/sparsity_${TARGET_SPARSITY}/${GRANU}


accelerate launch --main_process_port 29501 \
    lmeval.py \
    --model hf \
    --model_args pretrained=$MODEL_NAME_OR_PATH,dtype=bfloat16,low_cpu_mem_usage=False \
    --tasks piqa,openbookqa,winogrande,hellaswag,arc_easy,arc_challenge \
    --batch_size 16 \
    --router_config_path $ROUTER_CONFIG_PATH \
    --output_path $ROUTER_CONFIG_PATH \
    --convert_to_dsr \
    --model_type $MODEL_TYPE


#!/bin/bash
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NCCL_DEBUG=INFO
export NCCL_P2P_DISABLE=1
MODEL_NAME_OR_PATH="/data/qiaokangyu/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B"
BASE_MODEL="llama3_8B"
MODEL_TYPE="llama"
CLUSTER_DATA_DIR="results/main/cluster_data/fineweb_edu"
TARGET_SPARSITY=0.75
N_CLUSTERS=8
GRANU="block"
CONSECUTIVE="True"

DEEPSPEED_CONFIG="configs/accelerate/deepspeed_llama.yaml"

for CLUSTER_ID in $(seq 0 $((N_CLUSTERS-1)))
do
    accelerate launch --config_file $DEEPSPEED_CONFIG --main_process_port 29501 train_mask_l0.py \
        --model_name_or_path $MODEL_NAME_OR_PATH \
        --cluster_data_dir ${CLUSTER_DATA_DIR}/cluster_${N_CLUSTERS}/clusters/clustered_data \
        --process_clusters "all" \
        --output_dir ${CLUSTER_DATA_DIR}/cluster_${N_CLUSTERS}/${BASE_MODEL}/sparsity_${TARGET_SPARSITY}/${GRANU} \
        --max_samples_per_cluster "1000" \
        --max_seq_length "512" \
        --per_device_train_batch_size "1" \
        --gradient_accumulation_steps "1" \
        --learning_rate "2e-5" \
        --num_train_epochs "100" \
        --fp16 "True" \
        --logging_steps "10" \
        --eval_strategy "no" \
        --load_best_model_at_end "False" \
        --lag_lr "0.1" \
        --l0_lr "0.1" \
        --target_sparsity $TARGET_SPARSITY \
        --consecutive_two_layers $CONSECUTIVE \
        --model_type $MODEL_TYPE \
        --cluster_id $CLUSTER_ID
done

python merge_mask.py \
    --base_dir ${CLUSTER_DATA_DIR}/cluster_${N_CLUSTERS}/${BASE_MODEL}/sparsity_${TARGET_SPARSITY}/${GRANU} \
    --cluster_data_dir ${CLUSTER_DATA_DIR}/cluster_${N_CLUSTERS}/clusters \
    --model_path $MODEL_NAME_OR_PATH \


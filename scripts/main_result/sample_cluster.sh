export CUDA_VISIBLE_DEVICES="6"
export OMP_NUM_THREADS=1
export HF_ENDPOINT=https://hf-mirror.com

TRAIN_FILE="data/data.jsonl" 
OUTPUT_DIR="results/main/cluster_data/fineweb_edu"
N_CLUSTERS=8
SAMPLE_NUM=10000
SEQ_LEN=4096
# 执行聚类采样脚本
python cluster_samples.py \
    --model_name_or_path "/data/qiaokangyu/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B" \
    --use_fast_tokenizer "False" \
    --dataset_name "fineweb_edu" \
    --train_file $TRAIN_FILE \
    --n_clusters $N_CLUSTERS \
    --max_seq_length $SEQ_LEN \
    --preprocessing_num_workers "16" \
    --output_dir ${OUTPUT_DIR}/cluster_${N_CLUSTERS} 
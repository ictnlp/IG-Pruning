import os
import json
import torch
import random
import logging
import argparse
import numpy as np
from tqdm import tqdm, trange
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    HfArgumentParser,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    set_seed,
)
from torch.utils.data import DataLoader, Dataset

from src.models.l0_modeling_llama import LlamaForCausalLM
from src.models.l0_modeling_qwen3 import Qwen3ForCausalLM
from src.models.l0_module import L0Module
from src.trainer.l0_reg_trainer import L0_reg_Trainer

# 设置日志
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

@dataclass
class ModelArguments:
    model_name_or_path: str = None
    tokenizer_name: Optional[str] = None
    use_fast_tokenizer: bool = True
    use_auth_token: bool = False
    attn_implementation: Optional[str] = None
    torch_dtype: str = "float16"
    model_type: str = "qwen3"  # "llama" or "qwen3"
    

@dataclass
class DataArguments:
    cluster_data_dir: str = None  # 聚类数据目录
    process_clusters: str = "all"  # 要处理的聚类ID，'all'代表所有
    max_seq_length: int = 2048  # 序列最大长度
    max_samples_per_cluster: Optional[int] = None  # 每个聚类的最大样本数
    cluster_id: int = None

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    """
    训练相关参数，继承自transformers.TrainingArguments
    """
    output_dir: str = None
    overwrite_output_dir: bool = True
    do_train: bool = True
    do_eval: bool = True
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    num_train_epochs: float = 3.0
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    log_level: str = "info"
    logging_steps: int = 10
    save_strategy: str = "no"
    # save_steps: int = 500
    save_total_limit: Optional[int] = 3
    evaluation_strategy: str = "steps"
    eval_steps: int = 100
    bf16: bool = False
    fp16: bool = True
    dataloader_num_workers: int = 4
    group_by_length: bool = False
    report_to: str = "tensorboard"
    run_name: Optional[str] = None
    seed: int = 42
    target_sparsity: float = 0.75  # 目标稀疏度
    consecutive_two_layers: bool = False
    lag_lr: float = 0.1 
    l0_lr: float = 0.1
    
class ClusterDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=2048):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        
        # 对文本进行编码
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        
        # 添加标签，与输入ID相同
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        
        # 复制输入ID作为标签
        labels = input_ids.copy()
        # 将填充token的标签设为-100（在loss计算中忽略）
        for i, token_id in enumerate(labels):
            if token_id == self.tokenizer.pad_token_id:
                labels[i] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

def load_cluster_data(cluster_path, max_samples=None):
    """加载聚类数据"""
    with open(cluster_path, 'r', encoding='utf-8') as f:
        cluster_samples = json.load(f)
    
    # 如果指定了最大样本数，随机采样
    if max_samples is not None and max_samples < len(cluster_samples):
        random.shuffle(cluster_samples)
        cluster_samples = cluster_samples[:max_samples]
    
    return cluster_samples

def get_cluster_ids(cluster_data_dir, process_clusters):
    """获取要处理的聚类ID列表，并按升序排列"""
    if process_clusters == "all":
        # 检查聚类统计文件
        cluster_stats_path = os.path.join(cluster_data_dir, "cluster_stats.json")
        if os.path.exists(cluster_stats_path):
            with open(cluster_stats_path, 'r', encoding='utf-8') as f:
                stats = json.load(f)
            return sorted(list(range(len(stats))))
        else:
            # 如果没有统计文件，搜索所有cluster文件
            cluster_files = [f for f in os.listdir(cluster_data_dir) 
                          if f.startswith("cluster_") and f.endswith(".json")]
            cluster_ids = [int(f.split("_")[1].split(".")[0]) for f in cluster_files]
            return sorted(cluster_ids)
    else:
        # 解析指定的聚类ID列表并排序
        return sorted([int(cid.strip()) for cid in process_clusters.split(",")])

def train_on_cluster(model_args, data_args, training_args, tokenizer, cluster_id, output_dir):
    cluster_seed = random.randint(1, 100000) 
    random.seed(cluster_seed)
    set_seed(cluster_seed)

    cluster_output_dir = os.path.join(output_dir, f"cluster_{cluster_id}")
    training_args.output_dir = cluster_output_dir
    
    if training_args.run_name is None:
        training_args.run_name = f"cluster_{cluster_id}"
    else:
        training_args.run_name = f"{training_args.run_name}_cluster_{cluster_id}"
    
    cluster_data_path = os.path.join(data_args.cluster_data_dir, f"cluster_{cluster_id}.json")
    logger.info(f"Loading data from {cluster_data_path}")
    
    if not os.path.exists(cluster_data_path):
        logger.warning(f"Cluster data {cluster_data_path} not found, skipping.")
        return None
    
    cluster_samples = load_cluster_data(
        cluster_data_path, 
        max_samples=data_args.max_samples_per_cluster
    )
    
    if not cluster_samples:
        logger.warning(f"No samples in cluster {cluster_id}, skipping.")
        return None
    
    logger.info(f"Loaded {len(cluster_samples)} samples for cluster {cluster_id}")
    
    # 创建数据集
    dataset = ClusterDataset(cluster_samples, tokenizer, max_length=data_args.max_seq_length)
    
    # 划分训练集和验证集
    train_size = int(0.9 * len(dataset))
    eval_size = len(dataset) - train_size
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset, [train_size, eval_size]
    )
    
    logger.info(f"Training set: {len(train_dataset)} samples")
    logger.info(f"Validation set: {len(eval_dataset)} samples")
    
    # 加载预训练模型
    logger.info(f"Loading model: {model_args.model_name_or_path}")
    torch_dtype = getattr(torch, model_args.torch_dtype)
    
    # 在train_on_cluster函数中

    # 加载预训练模型
    logger.info(f"Loading model: {model_args.model_name_or_path}")
    torch_dtype = getattr(torch, model_args.torch_dtype)

    if model_args.model_type == "llama":
        model =  LlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path, 
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            attn_implementation=model_args.attn_implementation
        )
    elif model_args.model_type == "qwen3":
        model = Qwen3ForCausalLM.from_pretrained(
            model_args.model_name_or_path, 
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )
    else:
        raise ValueError(f"Unsupported model type: {model_args.model_type}")
    
    l0_module = L0Module(
        config=model.config,
        consecutive_two_layers=training_args.consecutive_two_layers
    )

    # 将L0模块应用到模型上
    model.model.l0_module = l0_module
    
    # 配置数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )
    
    # 初始化Trainer
    trainer = L0_reg_Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        target_sparsity=training_args.target_sparsity,
        lag_lr=training_args.lag_lr,
        l0_lr=training_args.l0_lr
    )
    
    # 开始训练
    logger.info(f"Starting training on cluster {cluster_id}")
    trainer.train()
    
    # # 保存最终模型
    # logger.info(f"Saving model for cluster {cluster_id}")
    # trainer.save_model()
    # tokenizer.save_pretrained(cluster_output_dir)
    
    # # 评估模型
    # if training_args.do_eval:
    #     logger.info(f"Evaluating model for cluster {cluster_id}")
    #     eval_results = trainer.evaluate()
    #     logger.info(f"Evaluation results for cluster {cluster_id}: {eval_results}")
        
    #     # 保存评估结果
    #     with open(os.path.join(cluster_output_dir, "eval_results.json"), "w") as f:
    #         json.dump(eval_results, f, indent=2)
    
    return training_args.output_dir

def main():
    # 解析命令行参数
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    # 设置随机种子
    set_seed(training_args.seed)
    
    # 加载分词器
    tokenizer_name = model_args.tokenizer_name or model_args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=model_args.use_fast_tokenizer,
        trust_remote_code=True,
    )
    
    # 确保有填充token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 获取要处理的聚类ID
    # cluster_ids = get_cluster_ids(data_args.cluster_data_dir, data_args.process_clusters)
    # logger.info(f"Will process the following clusters: {cluster_ids}")
    
    # # 创建输出目录
    output_dir = training_args.output_dir
    
    cluster_id = data_args.cluster_id
    
    output_path = train_on_cluster(
        model_args, 
        data_args, 
        training_args, 
        tokenizer, 
        cluster_id,
        output_dir=output_dir
    )
    
    if output_path:
        logger.info(f"Successfully trained model for cluster {cluster_id}. Model saved to {output_path}")
    # # 对每个聚类分别进行训练
    # for cluster_id in cluster_ids:
    #     logger.info(f"Processing cluster {cluster_id}")
        
    #     try:
    #         # 对当前聚类进行训练
    #         output_path = train_on_cluster(
    #             model_args, 
    #             data_args, 
    #             training_args, 
    #             tokenizer, 
    #             cluster_id,
    #             output_dir=output_dir
    #         )
            
    #         if output_path:
    #             logger.info(f"Successfully trained model for cluster {cluster_id}. Model saved to {output_path}")
    #     except Exception as e:
    #         logger.error(f"Error training on cluster {cluster_id}: {e}")
    #         continue
    
    logger.info("All clusters processed!")


if __name__ == "__main__":
    main()
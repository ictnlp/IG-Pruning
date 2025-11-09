#!/usr/bin/env python
# coding=utf-8
"""
This file is modified from the huggingface example for finetuning language models
[run_clm.py](https://github.com/huggingface/transformers/blob/main/examples/pytorch/language-modeling/run_clm.py)
"""

import logging
import os
from re import S
import sys
import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import List, Optional

import datasets
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser
import json
from tqdm import tqdm


import random
import pickle
from collections import Counter   
from sklearn.cluster import KMeans
from modelscope.msdatasets import MsDataset


logger = logging.getLogger(__name__)


def encode_with_prompt_completion_format(example, tokenizer, max_seq_length, encoder=None):
    '''
    Here we assume each example has 'prompt' and 'completion' fields.
    We concatenate prompt and completion and tokenize them together because otherwise prompt will be padded/trancated
    and it doesn't make sense to follow directly with the completion.
    '''
    # if prompt doesn't end with space and completion doesn't start with space, add space
    if not example['prompt'].endswith((' ', '\n', '\t')) and not example['completion'].startswith((' ', '\n', '\t')):
        example_text = example['prompt'] + ' ' + example['completion']
    else:
        example_text = example['prompt'] + example['completion']
    example_text = example_text + tokenizer.eos_token
    tokenized_example = tokenizer(example_text, return_tensors='pt', max_length=max_seq_length, truncation=True)
    input_ids = tokenized_example.input_ids
    labels = input_ids.clone()
    tokenized_prompt = tokenizer(example['prompt'], return_tensors='pt', max_length=max_seq_length, truncation=True)
    # mask the prompt part for avoiding loss
    labels[:, :tokenized_prompt.input_ids.shape[1]] = -100
    attention_mask = torch.ones_like(input_ids)
    
    result = {
        'input_ids': input_ids.flatten(),
        'labels': labels.flatten(),
        'attention_mask': attention_mask.flatten(),
        'raw_text': example_text,
    }
    return result
    


def encode_with_messages_format(example, tokenizer, max_seq_length, encoder=None):
    '''
    Here we assume each example has a 'messages' field Each message is a dict with 'role' and 'content' fields.
    We concatenate all messages with the roles as delimiters and tokenize them together.
    '''
    messages = example['messages']
    if len(messages) == 0:
        raise ValueError('messages field is empty.')

    def _concat_messages(messages):
        message_text = ""
        for message in messages:
            if message["role"] == "system":
                message_text += "<|system|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "user":
                message_text += "<|user|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "assistant":
                message_text += "<|assistant|>\n" + message["content"].strip() + tokenizer.eos_token + "\n"
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text

    example_text = _concat_messages(messages).strip()
    tokenized_example = tokenizer(example_text, return_tensors='pt', max_length=max_seq_length, truncation=True)
    input_ids = tokenized_example.input_ids
    labels = input_ids.clone()

    # mask the non-assistant part for avoiding loss
    for message_idx, message in enumerate(messages):
        if message["role"] != "assistant":
            if message_idx == 0:
                message_start_idx = 0
            else:
                message_start_idx = tokenizer(
                    _concat_messages(messages[:message_idx]), return_tensors='pt', max_length=max_seq_length, truncation=True
                ).input_ids.shape[1]
            if message_idx < len(messages) - 1 and messages[message_idx + 1]["role"] == "assistant":
                # here we also ignore the role of the assistant
                messages_so_far = _concat_messages(messages[:message_idx + 1]) + "<|assistant|>\n"
            else:
                messages_so_far = _concat_messages(messages[:message_idx + 1])
            message_end_idx = tokenizer(
                messages_so_far,
                return_tensors='pt',
                max_length=max_seq_length,
                truncation=True
            ).input_ids.shape[1]
            labels[:, message_start_idx:message_end_idx] = -100

            if message_end_idx >= max_seq_length:
                break

    attention_mask = torch.ones_like(input_ids)
    
    result = {
        'input_ids': input_ids.flatten(),
        'labels': labels.flatten(),
        'attention_mask': attention_mask.flatten(),
        'raw_text': example_text,
    }
    return result


def encode_with_text_format(example, lm_tokenizer, max_seq_length):
    example_text = example['text'] + lm_tokenizer.eos_token
    lm_tokenized_example = lm_tokenizer(example_text, return_tensors='pt', max_length=max_seq_length, truncation=True)
    input_ids = lm_tokenized_example.input_ids
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)
    return {
        'input_ids': input_ids.flatten(),
        'labels': labels.flatten(),
        'attention_mask': attention_mask.flatten(),
        'raw_text': example_text,
    }


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The model checkpoint for weights initialization. Don't set if you want to train a model from scratch."
            )
        },
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    use_flash_attn: bool = field(
        default=False,
        metadata={"help": "Whether to use flash attention in the model training"},
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=False,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_checkpointing: bool = field(
        default=False,
        metadata={
            "help": (
                "If passed, will use gradient checkpointing to train the model."
            )
        }
    )
    token: str = field(
        default=None,
        metadata={
            "help": (
                "The token to use as HTTP bearer authorization for remote files. If not specified, will use the token "
                "generated when running `huggingface-cli login` (stored in `~/.huggingface`)."
            )
        },
    )
    use_auth_token: bool = field(
        default=None,
        metadata={
            "help": "The `use_auth_token` argument is deprecated and will be removed in Transformers v4.34. Please use `token`."
        },
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether or not to allow for custom models defined on the Hub in their own modeling files. This option"
                "should only be set to `True` for repositories you trust and in which you have read the code, as it will "
                "execute code present on the Hub on your local machine."
            )
        },
    )
    torch_dtype: Optional[str] = field(
        default="auto",
        metadata={
            "help": (
                "Override the default `torch.dtype` and load the model under this dtype. If `auto` is passed, the "
                "dtype will be automatically derived from the model's weights."
            ),
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    low_cpu_mem_usage: bool = field(
        default=False,
        metadata={
            "help": (
                "It is an option to create the model as an empty shell, then only materialize its parameters when the pretrained weights are loaded. "
                "set True will benefit LLM loading time and RAM consumption."
            )
        },
    )


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """
    n_clusters: int = field(
        default=16,
        metadata={"help": "Number of clusters for K-means."}
    )
    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    train_file: Optional[str] = field(default=None, metadata={"help": "The input training data file (a json/jsonl file)."})
    max_samples: Optional[int] = field(
        default=30000,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    streaming: bool = field(default=False, metadata={"help": "Enable streaming mode"})
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    max_seq_length: Optional[int] = field(
        default=None,
        metadata={
            "help": ("The maximum total input sequence length after tokenization. Sequences longer than this will be truncated,")
        },
    )
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "The output directory where the model predictions and checkpoints will be written."}
    )

    def __post_init__(self):
        if self.dataset_name is None and self.train_file is None:
            raise ValueError("Need either a dataset name or a training file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["json", "jsonl"], "`train_file` should be a json or a jsonl file."


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args = parser.parse_args_into_dataclasses()
    if model_args.use_auth_token is not None:
        warnings.warn("The `use_auth_token` argument is deprecated and will be removed in Transformers v4.34.", FutureWarning)
        if model_args.token is not None:
            raise ValueError("`token` and `use_auth_token` are both specified. Please set only the argument `token`.")
        model_args.token = model_args.use_auth_token

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if data_args.dataset_name is not None and data_args.dataset_name == "fineweb_edu":
        raw_datasets = datasets.DatasetDict()
        raw_datasets["train"] = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train[:30000]")
        # raw_datasets["train"] = load_dataset(
        #     "parquet",
        #     data_files={"train": "/data/qiaokangyu/IG-Pruning/sample/10BT/000_00000.parquet"},
        #     split="train",
        # )        
        raw_datasets["train"] = raw_datasets["train"].select(range(min(len(raw_datasets["train"]), 30000)))
    elif data_args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            token=model_args.token,
            streaming=data_args.streaming,
        )
    else:
        data_files = {}
        dataset_args = {}
        if data_args.train_file is not None:
            data_files["train"] = data_args.train_file
        raw_datasets = load_dataset(
            "json",
            data_files=data_files,
            cache_dir=model_args.cache_dir,
            **dataset_args,
        )

    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
    elif model_args.model_name_or_path:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)
    else:
        raise ValueError(
            "You are instantiating a new config instance from scratch. This is not supported by this finetuning script."
        )

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    elif model_args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this finetuning script."
        )
    
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    # Preprocessing the datasets.
    if "prompt" in raw_datasets["train"].column_names and "completion" in raw_datasets["train"].column_names:
        encode_function = partial(
            encode_with_prompt_completion_format,
            tokenizer=tokenizer,
            max_seq_length=data_args.max_seq_length
        )
    elif "messages" in raw_datasets["train"].column_names:
        encode_function = partial(
            encode_with_messages_format,
            tokenizer=tokenizer,
            max_seq_length=data_args.max_seq_length
        )
    elif "text" in raw_datasets["train"].column_names:
        encode_function = partial(
            encode_with_text_format,
            lm_tokenizer=tokenizer,
            max_seq_length=data_args.max_seq_length,
    )
    else:
        raise ValueError("You need to have either 'prompt'&'completion' or 'messages' in your column names.")

    # To speed up this part, we use multiprocessing.
    # with training_args.main_process_first(desc="Processing instruction data"):
    if not data_args.streaming:
        lm_datasets = raw_datasets.map(
            encode_function,
            batched=False,
            num_proc=data_args.preprocessing_num_workers,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Tokenizing and reformatting instruction data",
        )
    else:
        lm_datasets = raw_datasets.map(
            encode_function,
            batched=False,
        )
    lm_datasets.set_format(type="pt")
    lm_datasets = lm_datasets.filter(lambda example: (example['labels'] != -100).any())

    # # Take 30000 data points from the training set for clustering
    # if training_args.do_train:
    train_dataset = lm_datasets["train"]
    if data_args.max_samples is not None:
        max_samples = min(len(train_dataset), data_args.max_samples)
        train_dataset = train_dataset.select(range(max_samples))
    sample_size = min(data_args.max_samples, len(train_dataset))
    train_dataset = train_dataset.select(range(sample_size))
    
    print(f"Extracting raw text from {sample_size} training samples...")
    
    embedding_cache_path = os.path.join(data_args.output_dir, "clusters", "embeddings.npy")
    embedding_texts_path = os.path.join(data_args.output_dir, "clusters", "embedding_texts.pkl")
    os.makedirs(os.path.join(data_args.output_dir, "clusters"), exist_ok=True)
    
    if os.path.exists(embedding_cache_path) and os.path.exists(embedding_texts_path):
        print(f"Loading cached embeddings from {embedding_cache_path}")
        embeddings = np.load(embedding_cache_path)
        with open(embedding_texts_path, 'rb') as f:
            texts = pickle.load(f)
        print(f"Loaded embeddings shape: {embeddings.shape}")
    else:
        texts = []
        if 'raw_text' in train_dataset.features:
            print("Extracting 'raw_text' field from dataset")
            texts = [example['raw_text'] for example in tqdm(train_dataset)]
        
        print(f"Encoding {len(texts)} texts with SentenceTransformer...")
        
        batch_size = 32
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i+batch_size]
            batch_embeddings = encoder.encode(batch_texts, show_progress_bar=False)
            all_embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(all_embeddings)
        print(f"Generated embeddings shape: {embeddings.shape}")
        
        print(f"Saving embeddings to {embedding_cache_path}")
        np.save(embedding_cache_path, embeddings)
        with open(embedding_texts_path, 'wb') as f:
            pickle.dump(texts, f)
    

    print("Performing K-means clustering...")
    
    n_clusters = data_args.n_clusters

    seed = 42

    kmeans = KMeans(
        n_clusters=n_clusters, 
        random_state=seed, 
        init='k-means++',
    )
    cluster_labels = kmeans.fit_predict(embeddings)
    
    cluster_centers = kmeans.cluster_centers_
    
    os.makedirs(os.path.join(data_args.output_dir, "clusters"), exist_ok=True)
    
    np.save(os.path.join(data_args.output_dir, "clusters", "cluster_centers.npy"), cluster_centers)
    
    cluster_counts = Counter(cluster_labels)
    print("Cluster distribution:")
    for cluster_id, count in sorted(cluster_counts.items()):
        print(f"  Cluster {cluster_id}: {count} samples ({count/len(cluster_labels)*100:.2f}%)")
    
    print("Saving representative samples for each cluster...")
    samples_per_cluster = 5 
    
    cluster_samples = {}
    for cluster_id in range(n_clusters):
        indices = [i for i, label in enumerate(cluster_labels) if label == cluster_id]
        
        n_samples = min(samples_per_cluster, len(indices))
        
        if n_samples > 0:
            sample_indices = random.sample(indices, n_samples)
            cluster_samples[cluster_id] = [texts[i] for i in sample_indices]
    
    with open(os.path.join(data_args.output_dir, "clusters", "cluster_samples.txt"), 'w', encoding='utf-8') as f:
        for cluster_id, samples in sorted(cluster_samples.items()):
            f.write(f"=== Cluster {cluster_id} ===\n")
            for i, sample in enumerate(samples):
                f.write(f"Sample {i+1}:\n{sample}\n\n")
            f.write("\n" + "="*50 + "\n\n")
    
    print(f"Cluster samples saved to {os.path.join(data_args.output_dir, 'clusters', 'cluster_samples.txt')}")
    
    router_config = {
        "hidden_size": embeddings.shape[1],  
        "mlp_bias": False,
        "out_size": n_clusters,
        "num_hidden_layers": config.num_hidden_layers,
    }
    
    with open(os.path.join(data_args.output_dir, "clusters", "router_config.json"), 'w') as f:
        json.dump(router_config, f, indent=2)
    
    print(f"Router config saved to {os.path.join(data_args.output_dir, 'clusters', 'router_config.json')}")
    
    print("Generating mask files based on cluster centers...")
    
    print("Saving all clustered raw data...")

    clustered_data_dir = os.path.join(data_args.output_dir, "clusters", "clustered_data")
    os.makedirs(clustered_data_dir, exist_ok=True)

    clustered_data = {cluster_id: [] for cluster_id in range(n_clusters)}
    for i, cluster_id in enumerate(cluster_labels):
        if i < len(texts): 
            clustered_data[cluster_id].append({
                "index": i,
                "text": texts[i],
            })

    for cluster_id, samples in clustered_data.items():
        cluster_file = os.path.join(clustered_data_dir, f"cluster_{cluster_id}.json")
        with open(cluster_file, 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)

    cluster_stats = {
        "num_clusters": n_clusters,
        "cluster_counts": {str(k): v for k, v in cluster_counts.items()},
        "cluster_percentages": {str(k): v/len(cluster_labels)*100 for k, v in cluster_counts.items()}
    }
    with open(os.path.join(data_args.output_dir, "clusters", "cluster_stats.json"), 'w') as f:
        json.dump(cluster_stats, f, indent=2)

    print(f"All clustered data saved to {clustered_data_dir}")

    if len(train_dataset) > 0 and hasattr(train_dataset, 'features') and len(train_dataset.features) > 1:
        print("Saving complete dataset with cluster labels...")
        try:
            enhanced_dataset = []
            for i, (example, cluster_id) in enumerate(zip(train_dataset, cluster_labels)):
                if i < len(cluster_labels):
                    item = dict(example)
                    item['cluster_id'] = int(cluster_id)
                    enhanced_dataset.append(item)
        except Exception as e:
            print(f"Error saving complete dataset with cluster labels: {e}")

if __name__ == "__main__":
    main()

from transformers import DataCollatorForSeq2Seq
import random
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from random import randint
from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union

import numpy as np
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.utils import PaddingStrategy

def pad_without_fast_tokenizer_warning(tokenizer, *pad_args, **pad_kwargs):
    """
    Pads without triggering the warning about how using the pad function is sub-optimal when using a fast tokenizer.
    """

    # To avoid errors when using Feature extractors
    if not hasattr(tokenizer, "deprecation_warnings"):
        return tokenizer.pad(*pad_args, **pad_kwargs)

    # Save the state of the warning, then disable it
    warning_state = tokenizer.deprecation_warnings.get("Asking-to-pad-a-fast-tokenizer", False)
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True

    try:
        padded = tokenizer.pad(*pad_args, **pad_kwargs)
    finally:
        # Restore the state of the warning.
        tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = warning_state

    return padded

@dataclass
class DataCollatorForSeq2Seq:
    """
    Data collator that will dynamically pad the inputs received, as well as the labels.
    增加了对st_input_ids的处理，使用另一个tokenizer进行处理
    """

    tokenizer: PreTrainedTokenizerBase
    st_tokenizer: Optional[PreTrainedTokenizerBase] = None  # 添加sentence transformer的tokenizer
    model: Optional[Any] = None
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"

    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors

        # 处理标签
        label_name = "label" if "label" in features[0].keys() else "labels"
        labels = [feature[label_name] for feature in features] if label_name in features[0].keys() else None
        
        # 重新转换list[None]为None(如果需要)
        if labels is not None and all(label is None for label in labels):
            labels = None
            
        # 提取st_input_ids字段以便单独处理
        st_input_ids = [feature.get("st_input_ids") for feature in features]
        has_st_input_ids = all(x is not None for x in st_input_ids)
            
        # 排除标签和st_input_ids，处理其他字段
        non_labels_features = [{k: v for k, v in feature.items() 
                              if k != label_name and k != "st_input_ids"} 
                             for feature in features]
        
        # 对常规字段进行padding
        batch = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            non_labels_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=return_tensors,
        )

        # 处理st_input_ids
        if has_st_input_ids and self.st_tokenizer is not None:
            # 决定对齐长度
            no_padding = self.padding is False or self.padding == PaddingStrategy.DO_NOT_PAD
            if no_padding:
                # 不进行padding
                batch["st_input_ids"] = st_input_ids
            else:
                # 确定最大长度
                max_padding = self.padding == PaddingStrategy.MAX_LENGTH and self.max_length is not None
                max_st_length = max(len(x) for x in st_input_ids) if not max_padding else self.max_length
                
                # 如果需要填充到特定倍数
                if self.pad_to_multiple_of is not None:
                    max_st_length = (
                        (max_st_length + self.pad_to_multiple_of - 1)
                        // self.pad_to_multiple_of
                        * self.pad_to_multiple_of
                    )
                
                # 获取padding token id
                padding_side = getattr(self.st_tokenizer, "padding_side", "right")
                pad_token_id = getattr(self.st_tokenizer, "pad_token_id", 0)
                
                # 进行padding
                if isinstance(st_input_ids[0], list):
                    padded_st_input_ids = [
                        ids + [pad_token_id] * (max_st_length - len(ids))
                        if padding_side == "right"
                        else [pad_token_id] * (max_st_length - len(ids)) + ids
                        for ids in st_input_ids
                    ]
                else:
                    padded_st_input_ids = [
                        np.concatenate(
                            [
                                ids,
                                np.array([pad_token_id] * (max_st_length - len(ids)), dtype=np.int64),
                            ]
                        )
                        if padding_side == "right"
                        else np.concatenate(
                            [
                                np.array([pad_token_id] * (max_st_length - len(ids)), dtype=np.int64),
                                ids,
                            ]
                        )
                        for ids in st_input_ids
                    ]
                
                # 转换为适当的张量类型
                if return_tensors == "pt":
                    import torch
                    batch["st_input_ids"] = torch.tensor(padded_st_input_ids, dtype=torch.int64)
                elif return_tensors == "tf":
                    import tensorflow as tf
                    batch["st_input_ids"] = tf.constant(padded_st_input_ids, dtype=tf.int64)
                else:
                    batch["st_input_ids"] = np.array(padded_st_input_ids, dtype=np.int64)
                
                # # 添加st_attention_mask
                # if return_tensors == "pt":
                #     import torch
                #     batch["st_attention_mask"] = torch.tensor(
                #         [[1] * len(ids) + [0] * (max_st_length - len(ids)) for ids in st_input_ids],
                #         dtype=torch.int64
                #     )
                # elif return_tensors == "tf":
                #     import tensorflow as tf
                #     batch["st_attention_mask"] = tf.constant(
                #         [[1] * len(ids) + [0] * (max_st_length - len(ids)) for ids in st_input_ids],
                #         dtype=tf.int64
                #     )
                # else:
                #     batch["st_attention_mask"] = np.array(
                #         [[1] * len(ids) + [0] * (max_st_length - len(ids)) for ids in st_input_ids],
                #         dtype=np.int64
                #     )
                    
        if labels is not None:
            if no_padding:
                if isinstance(features[0][label_name], list):
                    batch["labels"] = list(labels)
                else:
                    batch["labels"] = [np.concatenate([label, []]) for label in labels]
            else:
                max_padding = self.padding == PaddingStrategy.MAX_LENGTH and self.max_length is not None
                max_label_length = max(len(l) for l in labels) if not max_padding else self.max_length
                if self.pad_to_multiple_of is not None:
                    max_label_length = (
                        (max_label_length + self.pad_to_multiple_of - 1)
                        // self.pad_to_multiple_of
                        * self.pad_to_multiple_of
                    )

                padding_side = self.tokenizer.padding_side
                if isinstance(features[0][label_name], list):
                    batch["labels"] = [
                        label + [self.label_pad_token_id] * (max_label_length - len(label))
                        if padding_side == "right"
                        else [self.label_pad_token_id] * (max_label_length - len(label)) + label
                        for label in labels
                    ]
                else:
                    batch["labels"] = [
                        np.concatenate(
                            [
                                label,
                                np.array([self.label_pad_token_id] * (max_label_length - len(label)), dtype=np.int64),
                            ]
                        )
                        if padding_side == "right"
                        else np.concatenate(
                            [
                                np.array([self.label_pad_token_id] * (max_label_length - len(label)), dtype=np.int64),
                                label,
                            ]
                        )
                        for label in labels
                    ]

        # reintroduce side effects via tokenizer that return respective datatypes for the `return_tensors` argument
        if batch.get("labels", None) is not None:
            if return_tensors == "pt":
                import torch

                batch["labels"] = torch.tensor(batch["labels"], dtype=torch.int64)
            elif return_tensors == "tf":
                import tensorflow as tf

                batch["labels"] = tf.constant(batch["labels"], dtype=tf.int64)
            else:
                batch["labels"] = np.array(batch["labels"], dtype=np.int64)
        else:
            batch["labels"] = None

        # prepare decoder_input_ids
        if (
            labels is not None
            and self.model is not None
            and hasattr(self.model, "prepare_decoder_input_ids_from_labels")
        ):
            decoder_input_ids = self.model.prepare_decoder_input_ids_from_labels(labels=batch["labels"])
            batch["decoder_input_ids"] = decoder_input_ids
        
        
        return batch
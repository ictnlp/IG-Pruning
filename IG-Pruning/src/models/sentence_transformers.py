import copy
import math
from sentence_transformers import SentenceTransformer, quantize_embeddings
import numpy as np
from typing import Any, Callable, Literal, overload
from typing import List, Union, Dict, Any
from torch import Tensor, device, nn
from tqdm import trange
import logging
import torch
from sentence_transformers.util import (
    truncate_embeddings,
)


logger = logging.getLogger(__name__)

class DSRSentenceTransformer(SentenceTransformer):
    """
    自定义SentenceTransformer类，重写encode方法以处理token_ids输入
    """
    
    def __init__(self, model_name_or_path, *args, **kwargs):
        super().__init__(model_name_or_path, *args, **kwargs)
    
    def encode(
        self,
        input_ids,
        attention_mask=None,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: Literal["sentence_embedding", "token_embeddings"] | None = "sentence_embedding",
        precision: Literal["float32", "int8", "uint8", "binary", "ubinary"] = "float32",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        device: str | None = None,
        normalize_embeddings: bool = False,
        **kwargs,
    ) -> list[Tensor] | np.ndarray | Tensor | dict[str, Tensor] | list[dict[str, Tensor]]:
        self.eval()
        if show_progress_bar is None:
            show_progress_bar = logger.getEffectiveLevel() in (logging.INFO, logging.DEBUG)

        if convert_to_tensor:
            convert_to_numpy = False

        if output_value != "sentence_embedding":
            convert_to_tensor = False
            convert_to_numpy = False

        if device is None:
            device = self.device

        self.to(device)
        
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        
        input_ids = input_ids.to(device)
        
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
            input_was_single = True
        else:
            input_was_single = False
        
        if attention_mask is None:
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        else:
            if not isinstance(attention_mask, torch.Tensor):
                attention_mask = torch.tensor(attention_mask, dtype=torch.long)
            attention_mask = attention_mask.to(device)
            if attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)
        
        features = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
        
        with torch.no_grad():
            out_features = self.forward(features, **kwargs)
            
            if self.device.type == "hpu":
                out_features = copy.deepcopy(out_features)
            
            out_features["sentence_embedding"] = truncate_embeddings(
                out_features["sentence_embedding"], self.truncate_dim
            )
            
            if output_value == "token_embeddings":
                embeddings = []
                for token_emb, attention in zip(out_features[output_value], out_features["attention_mask"]):
                    last_mask_id = len(attention) - 1
                    while last_mask_id > 0 and attention[last_mask_id].item() == 0:
                        last_mask_id -= 1
                    
                    embeddings.append(token_emb[0 : last_mask_id + 1])
            elif output_value is None:
                embeddings = []
                for idx in range(len(out_features["sentence_embedding"])):
                    batch_item = {}
                    for name, value in out_features.items():
                        try:
                            batch_item[name] = value[idx]
                        except TypeError:
                            batch_item[name] = value
                    embeddings.append(batch_item)
            else:
                embeddings = out_features[output_value]
                embeddings = embeddings.detach()
                if normalize_embeddings:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                
                if convert_to_numpy:
                    embeddings = embeddings.cpu()
            
            all_embeddings = embeddings
        
        if precision and precision != "float32":
            all_embeddings = quantize_embeddings(all_embeddings, precision=precision)
        
        if convert_to_tensor:
            if isinstance(all_embeddings, list):
                if len(all_embeddings) > 0:
                    all_embeddings = torch.stack(all_embeddings)
                else:
                    all_embeddings = torch.Tensor()
        elif convert_to_numpy:
            if isinstance(all_embeddings, torch.Tensor):
                all_embeddings = all_embeddings.numpy()
            elif isinstance(all_embeddings, list) and all(isinstance(emb, torch.Tensor) for emb in all_embeddings):
                if all_embeddings and all_embeddings[0].dtype == torch.bfloat16:
                    all_embeddings = np.asarray([emb.float().numpy() for emb in all_embeddings])
                else:
                    all_embeddings = np.asarray([emb.numpy() for emb in all_embeddings])
        
        if input_was_single:
            if isinstance(all_embeddings, list) and len(all_embeddings) == 1:
                all_embeddings = all_embeddings[0]
            elif isinstance(all_embeddings, torch.Tensor) and all_embeddings.dim() > 1 and all_embeddings.size(0) == 1:
                all_embeddings = all_embeddings[0]
            elif isinstance(all_embeddings, np.ndarray) and all_embeddings.ndim > 1 and all_embeddings.shape[0] == 1:
                all_embeddings = all_embeddings[0]
        
        return all_embeddings
from ast import Raise
from calendar import c
from attr import has
from regex import R
from scipy import cluster
from scipy.special import softmax
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass
import json
import os
from transformers.configuration_utils import PretrainedConfig
from sentence_transformers import SentenceTransformer

class Router(nn.Module):
    def __init__(self, config, dtype=None):
        super().__init__()
        # self.config = config
        self.dtype = dtype if dtype is not None else torch.float32
        self.encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
        
        self.hidden_size = self.encoder.get_sentence_embedding_dimension()
        self.cluster_num = config.out_size
        self.cluster_embeddings = torch.nn.Parameter(torch.randn(self.cluster_num, self.hidden_size, dtype=self.dtype))
        self.out_size = config.out_size
        self.distance_mlp = nn.Sequential(
            nn.Linear(self.cluster_num, 4096, dtype=self.dtype),
            nn.SiLU(),
            nn.Linear(4096, self.cluster_num, dtype=self.dtype)
        )
        
        if hasattr(config, "cluster_centers_path") and config.cluster_centers_path is not None:
            try:
                import numpy as np
                cluster_centers_path = config.cluster_centers_path
                if os.path.isdir(cluster_centers_path):
                    cluster_centers_path = os.path.join(cluster_centers_path, "cluster_centers.npy")
                    
                cluster_centers = np.load(cluster_centers_path)
                
                if len(cluster_centers) != self.cluster_num:
                    print(f"Warning: Loaded {len(cluster_centers)} cluster centers, but config specifies {self.cluster_num}")
                    if len(cluster_centers) > self.cluster_num:
                        cluster_centers = cluster_centers[:self.cluster_num]
                    else:
                        padding = np.random.randn(self.cluster_num - len(cluster_centers), self.hidden_size)
                        cluster_centers = np.vstack([cluster_centers, padding])
                
                self.cluster_embeddings = torch.nn.Parameter(
                    torch.tensor(cluster_centers, dtype=self.dtype)
                )
                print(f"Successfully loaded {len(cluster_centers)} cluster centers from {cluster_centers_path}")
            
            except Exception as e:
                print(f"Error loading cluster centers: {e}")
                print(f"Falling back to random initialization")
                self.cluster_embeddings = torch.nn.Parameter(
                    torch.randn(self.cluster_num, self.hidden_size, dtype=self.dtype)
                )
        else:
            raise ValueError("RouterConfig must have cluster_centers_path attribute to load cluster centers")

        self.layer_num = config.num_hidden_layers
        self.mask_num = config.out_size
        self.mask_list = []

        
        if hasattr(config, "mask_path") and config.mask_path is not None:
            self.load_mask_from_file(config, config.mask_path)
        else:
            raise ValueError("RouterConfig must have mask_path attribute to load masks")
    
        self.reset_activation_stats()
         
    def reset_activation_stats(self):
        self.mask_activations = torch.zeros(self.mask_num)
        
    def get_activation_stats(self):
        total_samples = self.mask_activations.sum().item()
        activation_rates = (self.mask_activations / total_samples).tolist()
        return {
            "mask_activation_rates": activation_rates,
            "total_samples": total_samples
        }
        
    def load_mask_from_file(self, router_config, mask_path):
        """
        Load mask configurations from mask_path/router_mask.json
        
        Args:
            router_config: Router configuration object with num_hidden_layers and out_size
            mask_path (str): Path to the directory containing router_mask.json
        """        
        # Get dimensions from router_config
        expected_layer_num = router_config.num_hidden_layers
        expected_mask_num = router_config.out_size
        
        # Construct the full path to router_mask.json
        file_path = os.path.join(mask_path, "router_mask.json")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Mask configuration file '{file_path}' does not exist")
        
        try:
            with open(file_path, 'r') as f:
                mask_data = json.load(f)
            
            # Validate mask data format
            if not isinstance(mask_data, list) or len(mask_data) != expected_mask_num:
                raise ValueError(f"Invalid mask data format: Expected {expected_mask_num} masks, but got {len(mask_data) if isinstance(mask_data, list) else 'non-list data'}")
            
            # Reset mask list
            self.mask_list = []
            
            # Load mask data
            for mask_idx, mask_info in enumerate(mask_data):
                if "mlp" not in mask_info or "attn" not in mask_info:
                    raise ValueError(f"Mask {mask_idx} is missing 'mlp' or 'attn' fields")
                
                # Convert lists to tensors
                mlp_masks = torch.tensor(mask_info["mlp"], dtype=self.dtype)
                attn_masks = torch.tensor(mask_info["attn"], dtype=self.dtype)
                
                # Validate tensor dimensions
                if mlp_masks.size(0) != expected_layer_num or attn_masks.size(0) != expected_layer_num:
                    raise ValueError(f"Layer count mismatch for mask {mask_idx}: Expected {expected_layer_num} layers")
                
                self.mask_list.append({"mlp": mlp_masks, "attn": attn_masks})
            
            # Update internal dimensions to match router_config
            self.layer_num = expected_layer_num
            self.mask_num = expected_mask_num
            
            print(f"Successfully loaded {expected_mask_num} mask configurations from '{file_path}'")
        
        except json.JSONDecodeError:
            raise ValueError(f"File '{file_path}' is not valid JSON format")
        except Exception as e:
            raise RuntimeError(f"Error loading mask file: {str(e)}")
    

    
    
    def generate_mask(self, routing_logit, temp=1.0, training=False):
        device = routing_logit.device
        def gumbel_softmax(logits, temp=1.0, training=False):
            if training:
                gumbels = -torch.log(-torch.log(torch.rand_like(logits) + 1e-10) + 1e-10)
                gumbel_logits = (logits + gumbels) / temp
                y_soft = F.softmax(gumbel_logits, dim=-1)
            
            else:
                index = torch.argmax(logits)
                y_hard = torch.zeros_like(logits)
                y_hard[index] = 1.0
                self.mask_activations[index] += 1.0
                
                return y_hard
                 
            return y_soft
        
        routing_probs = gumbel_softmax(routing_logit, temp=temp, training=self.training)
        
        accumulated_mlp_mask = torch.zeros(self.layer_num, dtype=self.dtype, device=device)
        accumulated_attn_mask = torch.zeros(self.layer_num, dtype=self.dtype, device=device)
        
        for i in range(self.mask_num):
            mlp_mask_i = self.mask_list[i]['mlp'].to(device)
            attn_mask_i = self.mask_list[i]['attn'].to(device)
            
            weight = routing_probs[i]
            accumulated_mlp_mask += mlp_mask_i * weight
            accumulated_attn_mask += attn_mask_i * weight
        
        return accumulated_mlp_mask, accumulated_attn_mask, routing_probs
    
    
    def forward(self, x, temp=1.0):
        x = self.encoder.encode(x, convert_to_tensor=True).to(self.dtype)
        if x.dim() > 1:
            x = x.mean(dim=0)
        x_norm_squared = torch.sum(x * x)
        centers_norm_squared = torch.sum(self.cluster_embeddings * self.cluster_embeddings, dim=1)
        cross_term = -2 * torch.matmul(self.cluster_embeddings, x)
        distances = centers_norm_squared + x_norm_squared + cross_term
        logits=-distances
        mlp_mask, attn_mask, routing_probs = self.generate_mask(logits, 1.0, self.training)
        
        return mlp_mask, attn_mask, routing_probs

class RouterConfig(PretrainedConfig):
    model_type = "router"
    def __init__(self, hidden_size, mlp_bias, out_size, num_hidden_layers, mask_path=None, cluster_centers_path=None):
        self.hidden_size = hidden_size
        self.mlp_bias = mlp_bias
        self.out_size = out_size
        self.num_hidden_layers = num_hidden_layers
        self.mask_path = mask_path
        self.cluster_centers_path = cluster_centers_path
    
    @classmethod
    def from_pretrained(cls, router_config_path, mask_path=None, cluster_centers_path=None):
        """
        Load router configuration from a pretrained model
        
        Args:
            pretrained_model_name_or_path (str): Path to the pretrained model or model name
            mask_path (str, optional): Path to the mask configuration file
            
        Returns:
            RouterConfig: Configuration loaded from the pretrained model
            
        Raises:
            FileNotFoundError: If configuration file does not exist
        """
        if not os.path.exists(router_config_path):
            raise FileNotFoundError(f"Router configuration file not found at {router_config_path}")
        
        config_path = os.path.join(router_config_path, "router_config.json")
        
        try:
            with open(config_path, 'r') as f:
                config_data = json.load(f)
                
            config = cls(
                hidden_size=config_data["hidden_size"],
                mlp_bias=config_data["mlp_bias"],
                out_size=config_data["out_size"],
                num_hidden_layers=config_data["num_hidden_layers"],
                cluster_centers_path=config_data["cluster_centers_path"]
            )
            if mask_path is None:
                mask_path = router_config_path

            config.mask_path = mask_path
            print(f"Router configuration loaded from {config_path}")
            return config
            
        except json.JSONDecodeError:
            raise ValueError(f"File '{config_path}' is not valid JSON format")
        except KeyError as e:
            raise KeyError(f"Missing required key in configuration file: {str(e)}")

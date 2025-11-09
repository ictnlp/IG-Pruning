from transformers import LlamaConfig
import json
import os
from typing import Optional, Union, Dict, Any
from src.models.router_sentence_tf import RouterConfig
class DSRLlamaConfig(LlamaConfig):
    model_type = "dsr_llama"
    
    def __init__(
        self,
        vocab_size=32000,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=None,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        router_hidden_size=None,
        router_intermediate_size=None,
        router_mlp_bias=False,
        router_out_size=8,
        mask_path=None, 
        sparsity_target=0.5, 
        router_temp=1.0,
        **kwargs
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pretraining_tp=pretraining_tp,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            mlp_bias=mlp_bias,
            **kwargs,
        )
        if hasattr(self, "router_config"):
            self.convert_router_config() # convert dict
        
        self.sparsity_target = sparsity_target

        self.router_temp = router_temp
    
    def convert_router_config(self):
        router_config = RouterConfig(
            hidden_size=self.router_config["hidden_size"],
            mlp_bias=self.router_config["mlp_bias"],
            out_size=self.router_config["out_size"],
            num_hidden_layers= self.router_config["num_hidden_layers"],
            mask_path=self.router_config["mask_path"],
            cluster_centers_path=self.router_config["cluster_centers_path"],
        )
        self.router_config = router_config
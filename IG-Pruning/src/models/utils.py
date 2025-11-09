import os
import torch
import importlib
import types
from transformers import LlamaConfig
from src.models.dsr_modeling_llama import DSRLlamaForCausalLM, DSRLlamaModel, DSRLlamaDecoderLayer
from src.models.dsr_llama_config import DSRLlamaConfig
from src.models.router_sentence_tf import Router, RouterConfig
from src.models.dsr_qwen3_config import DSRQwen3Config
from src.models.dsr_modeling_qwen3 import DSRQwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from src.models.dsr_modeling_qwen3 import DSRQwen3ForCausalLM, DSRQwen3Model, DSRQwen3DecoderLayer

def convert_to_dsr_llama(model, router_path=None, router_config_path=None):
    """
    Convert a standard LlamaForCausalLM model to a DSRLlamaForCausalLM model by directly modifying the original model to reduce memory usage.
    
    Args:
        model: Original LlamaForCausalLM model
        router_path: Path to router weights
        router_config_path: Path to router configuration
        
    Returns:
        DSRLlamaForCausalLM: Converted model
    """


    # Ensure we are using a LlamaForCausalLM model
    if not hasattr(model, 'model') or not hasattr(model, 'lm_head'):
        raise ValueError("Input model is not a valid LlamaForCausalLM model")
    
    # 2. Convert configuration
    original_config = model.config
    dsr_config = DSRLlamaConfig(
        vocab_size=original_config.vocab_size,
        hidden_size=original_config.hidden_size,
        intermediate_size=original_config.intermediate_size,
        num_hidden_layers=original_config.num_hidden_layers,
        num_attention_heads=original_config.num_attention_heads,
        num_key_value_heads=getattr(original_config, "num_key_value_heads", original_config.num_attention_heads),
        hidden_act=original_config.hidden_act,
        max_position_embeddings=original_config.max_position_embeddings,
        initializer_range=original_config.initializer_range,
        rms_norm_eps=original_config.rms_norm_eps,
        use_cache=original_config.use_cache,
        pad_token_id=original_config.pad_token_id,
        bos_token_id=original_config.bos_token_id,
        eos_token_id=original_config.eos_token_id,
        # Other possible configuration parameters
        tie_word_embeddings=getattr(original_config, "tie_word_embeddings", False),
        rope_theta=getattr(original_config, "rope_theta", 10000.0),
        attention_bias=getattr(original_config, "attention_bias", False),
        # DSR-specific parameters, using default values
        sparsity_target=0.5,
        # sparsity_lambda=0.01,
        # sparsity_phi=0.1,
    )
    
    # 3. Change model type while keeping the object instance
    # Backup original model's key attributes and methods
    original_class = model.__class__
    original_dict = model.__dict__.copy()
    
    # Modify model class to DSRLlamaForCausalLM
    model.__class__ = DSRLlamaForCausalLM
    
    # Reset dict, keeping necessary attributes
    model.__dict__ = {}
    for key, value in original_dict.items():
        # Only keep non-method attributes
        if not isinstance(value, types.MethodType):
            model.__dict__[key] = value
    
    # 4. Modify configuration
    model.config = dsr_config
    
    # 5. Modify the model's model attribute to DSRLlamaModel
    original_model = model.model
    original_model_dict = original_model.__dict__.copy()
    original_model.__class__ = DSRLlamaModel
    
    # Reset model's dict, keeping original non-method attributes
    original_model.__dict__ = {}
    for key, value in original_model_dict.items():
        if not isinstance(value, types.MethodType):
            original_model.__dict__[key] = value
    
    # # 6. Add DSR-specific attributes
    # model.sparsity_lambda = torch.nn.Parameter(torch.tensor(dsr_config.sparsity_lambda, dtype=model.dtype))
    # model.sparsity_phi = torch.nn.Parameter(torch.tensor(dsr_config.sparsity_phi, dtype=model.dtype))
    model.sparsity_target = dsr_config.sparsity_target
    model.last_sparsity_info = None
    
    # 7. Set up router
    # If router path is provided, load pretrained router
    if router_path is not None:
        print(f"Loading router from {router_path}")
        # Determine if it's a file or directory
        if os.path.isdir(router_path):
            router_state_path = os.path.join(router_path, "router.bin")
            router_config_file = os.path.join(router_path, "router_config.json")
            
            # Try to load configuration
            if os.path.exists(router_config_file):
                router_config = RouterConfig.from_pretrained(router_config_file)
            else:
                # Use default configuration
                router_config = RouterConfig(
                    hidden_size=dsr_config.hidden_size,
                    intermediate_size=dsr_config.intermediate_size,
                    mlp_bias=getattr(dsr_config, "mlp_bias", False),
                    out_size=8,
                    num_hidden_layers=dsr_config.num_hidden_layers
                )
        else:
            router_state_path = router_path
            # Use default configuration
            router_config = RouterConfig(
                hidden_size=dsr_config.hidden_size,
                intermediate_size=dsr_config.intermediate_size,
                mlp_bias=getattr(dsr_config, "mlp_bias", False),
                out_size=8,
                num_hidden_layers=dsr_config.num_hidden_layers
            )
        
        # Initialize router
        router = Router(router_config, dtype=model.dtype)
        
        # Load pretrained weights
        if os.path.exists(router_state_path):
            router_state_dict = torch.load(router_state_path, map_location="cpu")
            router.load_state_dict(router_state_dict, strict=False)
        
        # Set router
        model.model.router = router
        # Update configuration
        model.config.router_config = router_config
        
    # If router configuration path is provided, initialize a new router
    elif router_config_path is not None:
        print(f"Loading router configuration from {router_config_path} and initializing router")
        # Load router configuration
        router_config = RouterConfig.from_pretrained(router_config_path)
        # Initialize router
        router = Router(router_config, dtype=model.dtype)
        # Set router
        model.model.router = router
        # Update configuration
        model.config.router_config = router_config
    
    else:
        raise ValueError("Either router_path or router_config_path must be provided to load the router.")
    
    # model.model.router = model.router
     # 8. Ensure the model correctly binds all DSR methods
    # This step is very important because we only changed the class, but Python's method binding might not update automatically
    # Especially for classes inheriting from nn.Module, we need to ensure methods like forward are correctly bound
    
    # Clear Python method cache, force rebinding for DSRLlamaForCausalLM
    for attr in dir(DSRLlamaForCausalLM):
        if attr.startswith('__') and attr.endswith('__'):
            continue
        if callable(getattr(DSRLlamaForCausalLM, attr)):
            # For class methods, no need to set __get__
            if isinstance(getattr(DSRLlamaForCausalLM, attr), classmethod):
                continue
            # Force method rebinding
            method = getattr(DSRLlamaForCausalLM, attr)
            try:
                if hasattr(method, '__get__'):
                    bound_method = method.__get__(model, DSRLlamaForCausalLM)
                    setattr(model, attr, bound_method)
            except (TypeError, AttributeError):
                pass
    
    # Do the same for model.model (DSRLlamaModel)
    for attr in dir(DSRLlamaModel):
        if attr.startswith('__') and attr.endswith('__'):
            continue
        if callable(getattr(DSRLlamaModel, attr)):
            if isinstance(getattr(DSRLlamaModel, attr), classmethod):
                continue
            method = getattr(DSRLlamaModel, attr)
            try:
                if hasattr(method, '__get__'):
                    bound_method = method.__get__(model.model, DSRLlamaModel)
                    setattr(model.model, attr, bound_method)
            except (TypeError, AttributeError):
                pass
    
    # NEW: Also rebind methods for each decoder layer (DSRLlamaDecoderLayer)
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    
    dsr_layer_methods = {attr: getattr(DSRLlamaDecoderLayer, attr) for attr in dir(DSRLlamaDecoderLayer)
                         if not attr.startswith('__') and callable(getattr(DSRLlamaDecoderLayer, attr)) 
                         and not isinstance(getattr(DSRLlamaDecoderLayer, attr), classmethod)}
    
    for i, layer in enumerate(model.model.layers):
        if isinstance(layer, LlamaDecoderLayer):
            layer_dict = layer.__dict__.copy()
            
            layer.__class__ = DSRLlamaDecoderLayer
            
            for attr, method in dsr_layer_methods.items():
                try:
                    if hasattr(method, '__get__'):
                        bound_method = method.__get__(layer, DSRLlamaDecoderLayer)
                        setattr(layer, attr, bound_method)
                except (TypeError, AttributeError):
                    pass
    
        elif isinstance(layer, DSRLlamaDecoderLayer):
            for attr, method in dsr_layer_methods.items():
                try:
                    if hasattr(method, '__get__'):
                        bound_method = method.__get__(layer, DSRLlamaDecoderLayer)
                        setattr(layer, attr, bound_method)
                except (TypeError, AttributeError):
                    pass
    
    print("Model conversion complete: Standard LlamaForCausalLM -> DSRLlamaForCausalLM (including decoder layers)")
    return model



def convert_to_dsr_qwen3(model, router_path=None, router_config_path=None):
    if not hasattr(model, 'model') or not hasattr(model, 'lm_head'):
        raise ValueError("Not a Qwen3ForCausalLM model")
    
    original_config = model.config
    dsr_config = DSRQwen3Config(
        vocab_size=original_config.vocab_size,
        hidden_size=original_config.hidden_size,
        intermediate_size=original_config.intermediate_size,
        num_hidden_layers=original_config.num_hidden_layers,
        num_attention_heads=original_config.num_attention_heads,
        num_key_value_heads=getattr(original_config, "num_key_value_heads", original_config.num_attention_heads),
        hidden_act=original_config.hidden_act,
        max_position_embeddings=original_config.max_position_embeddings,
        initializer_range=original_config.initializer_range,
        rms_norm_eps=original_config.rms_norm_eps,
        use_cache=original_config.use_cache,
        pad_token_id=original_config.pad_token_id,
        bos_token_id=original_config.bos_token_id,
        eos_token_id=original_config.eos_token_id,
        attention_bias=getattr(original_config, "attention_bias", False),
        sliding_window=getattr(original_config, "sliding_window", None),
        max_window_layers=getattr(original_config, "max_window_layers", None),
        attention_dropout=getattr(original_config, "attention_dropout", 0.0),
        use_sliding_window=getattr(original_config, "use_sliding_window", False),
        sparsity_target=0.5,
    )
    
    original_class = model.__class__
    original_dict = model.__dict__.copy()
    
    model.__class__ = DSRQwen3ForCausalLM
    
    model.__dict__ = {}
    for key, value in original_dict.items():
        if not isinstance(value, types.MethodType):
            model.__dict__[key] = value
    
    model.config = dsr_config
    
    original_model = model.model
    original_model_dict = original_model.__dict__.copy()
    original_model.__class__ = DSRQwen3Model
    
    original_model.__dict__ = {}
    for key, value in original_model_dict.items():
        if not isinstance(value, types.MethodType):
            original_model.__dict__[key] = value
    
    model.sparsity_target = dsr_config.sparsity_target
    model.last_sparsity_info = None
    

    if router_path is not None:
        if os.path.isdir(router_path):
            router_state_path = os.path.join(router_path, "router.bin")
            router_config_file = os.path.join(router_path, "router_config.json")
            
            if os.path.exists(router_config_file):
                router_config = RouterConfig.from_pretrained(router_config_file)
            else:
                router_config = RouterConfig(
                    hidden_size=dsr_config.hidden_size,
                    intermediate_size=dsr_config.intermediate_size,
                    mlp_bias=getattr(dsr_config, "mlp_bias", False),
                    out_size=8,
                    num_hidden_layers=dsr_config.num_hidden_layers
                )
        else:
            router_state_path = router_path
            router_config = RouterConfig(
                hidden_size=dsr_config.hidden_size,
                intermediate_size=dsr_config.intermediate_size,
                mlp_bias=getattr(dsr_config, "mlp_bias", False),
                out_size=8,
                num_hidden_layers=dsr_config.num_hidden_layers
            )
        
        router = Router(router_config, dtype=model.dtype)
        
        if os.path.exists(router_state_path):
            router_state_dict = torch.load(router_state_path, map_location="cpu")
            router.load_state_dict(router_state_dict, strict=False)
        
        model.model.router = router
        model.config.router_config = router_config
        
    elif router_config_path is not None:
        router_config = RouterConfig.from_pretrained(router_config_path)
        router = Router(router_config, dtype=model.dtype)
        model.model.router = router
        model.config.router_config = router_config
    
    else:
        raise ValueError("Must provide a router_path or router_config_path")
    

    for attr in dir(DSRQwen3ForCausalLM):
        if attr.startswith('__') and attr.endswith('__'):
            continue
        if callable(getattr(DSRQwen3ForCausalLM, attr)):
            if isinstance(getattr(DSRQwen3ForCausalLM, attr), classmethod):
                continue
            method = getattr(DSRQwen3ForCausalLM, attr)
            try:
                if hasattr(method, '__get__'):
                    bound_method = method.__get__(model, DSRQwen3ForCausalLM)
                    setattr(model, attr, bound_method)
            except (TypeError, AttributeError):
                pass
    
    for attr in dir(DSRQwen3Model):
        if attr.startswith('__') and attr.endswith('__'):
            continue
        if callable(getattr(DSRQwen3Model, attr)):
            if isinstance(getattr(DSRQwen3Model, attr), classmethod):
                continue
            method = getattr(DSRQwen3Model, attr)
            try:
                if hasattr(method, '__get__'):
                    bound_method = method.__get__(model.model, DSRQwen3Model)
                    setattr(model.model, attr, bound_method)
            except (TypeError, AttributeError):
                pass
    
    dsr_layer_methods = {attr: getattr(DSRQwen3DecoderLayer, attr) for attr in dir(DSRQwen3DecoderLayer)
                         if not attr.startswith('__') and callable(getattr(DSRQwen3DecoderLayer, attr)) 
                         and not isinstance(getattr(DSRQwen3DecoderLayer, attr), classmethod)}
    
    for i, layer in enumerate(model.model.layers):
        if isinstance(layer, Qwen3DecoderLayer):
            layer_dict = layer.__dict__.copy()
            
            layer.__class__ = DSRQwen3DecoderLayer
            
            for attr, method in dsr_layer_methods.items():
                try:
                    if hasattr(method, '__get__'):
                        bound_method = method.__get__(layer, DSRQwen3DecoderLayer)
                        setattr(layer, attr, bound_method)
                except (TypeError, AttributeError):
                    pass
    
        elif isinstance(layer, DSRQwen3DecoderLayer):
            for attr, method in dsr_layer_methods.items():
                try:
                    if hasattr(method, '__get__'):
                        bound_method = method.__get__(layer, DSRQwen3DecoderLayer)
                        setattr(layer, attr, bound_method)
                except (TypeError, AttributeError):
                    pass
    
    return model
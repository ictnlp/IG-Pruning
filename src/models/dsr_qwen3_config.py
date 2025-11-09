from transformers import Qwen3Config

class DSRQwen3Config(Qwen3Config):
    model_type = "dsr_qwen3"

    def __init__(self, router_config=None, sparsity_target=0.5, **kwargs):
        super().__init__(**kwargs)
        self.router_config = router_config
        self.sparsity_target = sparsity_target
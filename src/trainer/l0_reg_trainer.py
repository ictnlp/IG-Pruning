import os
import math
import time
import torch
import logging
from typing import Dict, List, Optional, Union, Any, Tuple, Callable
import json
from transformers import Trainer
from transformers.utils import logging
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.trainer_pt_utils import nested_detach
from transformers.modeling_utils import PreTrainedModel
from transformers.training_args import TrainingArguments
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.data.data_collator import DataCollator
from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import DataLoader
from transformers.trainer_utils import EvalPrediction
from transformers.optimization import get_linear_schedule_with_warmup, Adafactor
from transformers.utils import is_accelerate_available, is_apex_available, is_sagemaker_mp_enabled, is_torch_xla_available, logging
from transformers.trainer import get_scheduler



logger = logging.get_logger(__name__)

class L0_reg_Trainer(Trainer):
    """
    继承自 Transformers Trainer 的训练器，专门用于训练模型的 L0 模块
    - 只对 l0_module 参数进行优化
    - 添加拉格朗日正则化损失
    - 提供稀疏度监控和日志记录
    """
    def __init__(
        self,
        model: PreTrainedModel = None,
        args: TrainingArguments = None,
        data_collator: Optional[DataCollator] = None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        model_init: Callable[[], PreTrainedModel] = None,
        compute_metrics: Optional[Callable[[EvalPrediction], Dict]] = None,
        callbacks=None,
        optimizers=(None, None),
        # L0 特定参数
        l0_lambda: float = 0.001,
        target_sparsity: float = 0.75,
        lagrangian_warmup_steps: int = 100,
        sparsity_epsilon: float = 0.01,
        lag_lr: float = 0.1,
        l0_lr: float = 0.1,
    ):
        # 初始化父类
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        
        # L0 特定参数
        self.l0_lambda = l0_lambda
        self.target_sparsity = target_sparsity
        self.lagrangian_warmup_steps = lagrangian_warmup_steps
        self.sparsity_epsilon = sparsity_epsilon
        self.lag_lr = lag_lr
        self.l0_lr = l0_lr
        print("Initialize lag_lr and l0_lr:", lag_lr, l0_lr) 
        # 检查模型是否有 l0_module
        if not hasattr(self.model.model, "l0_module"):
            logger.error("模型缺少 l0_module 属性，无法进行 L0 训练")
            raise AttributeError("模型必须包含 model.model.l0_module 以使用 L0Trainer")
            
        # 获取 l0_module
        self.l0_module = self.model.model.l0_module
        
        # 设置 l0_module 参数
        self.l0_module.lambda_l0 = l0_lambda
        self.l0_module.target_sparsity = target_sparsity
        
        # 跟踪稀疏度和最佳模型
        self.best_eval_loss = float('inf')
        self.best_sparsity = 0.0
        self.start_saving_best = False
    
    def create_optimizer(self):
        """
        创建仅针对 L0 模块参数的优化器
        """
        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model
        
        # 首先冻结所有参数
        for name, param in opt_model.named_parameters():
            param.requires_grad = False
        
        # 解冻l0_module相关参数
        l0_params = []
        lagrangian_params = []

        # 获取l0_module中需要优化的参数
        for name, param in self.l0_module.named_parameters():
            if "lambda" in name:  # 拉格朗日乘子参数
                param.requires_grad = True
                lagrangian_params.append(param)
                logger.info(f"Unfreezing lagrangian parameter: {name}")
            elif "z_logas" in name:  # 门控参数
                param.requires_grad = True
                l0_params.append(param)
                logger.info(f"Unfreezing l0 module parameter: {name}")
        
        # 计算并记录参数统计
        l0_params_count = sum(p.numel() for p in l0_params)
        lagrangian_params_count = sum(p.numel() for p in lagrangian_params)
        total_trainable_params = l0_params_count + lagrangian_params_count
        total_params_count = sum(p.numel() for p in opt_model.parameters())
        
        # 打印详细的参数统计信息
        logger.info("=" * 60)
        logger.info("参数统计信息:")
        logger.info(f"总参数数量: {total_params_count:,}")
        logger.info(f"可训练参数数量: {total_trainable_params:,} ({total_trainable_params/total_params_count*100:.4f}% of total)")
        logger.info(f"- L0门控参数: {l0_params_count:,} ({l0_params_count/total_params_count*100:.4f}% of total)")
        logger.info(f"- 拉格朗日乘子参数: {lagrangian_params_count:,} ({lagrangian_params_count/total_params_count*100:.4f}% of total)")
        logger.info(f"冻结参数数量: {total_params_count - total_trainable_params:,} ({(total_params_count - total_trainable_params)/total_params_count*100:.4f}% of total)")
        logger.info("=" * 60)

        if self.optimizer is None:
            # 为不同参数组设置不同的学习率
            optimizer_grouped_parameters = [
                {
                    # l0_module的门控参数（带权重衰减）
                    "params": l0_params,
                    "weight_decay": 0.0,
                    "lr": self.l0_lr,
                },
                {
                    # 拉格朗日乘子参数（不带权重衰减）
                    "params": lagrangian_params,
                    "weight_decay": 0.0,
                    "lr": -self.lag_lr,  
                }
            ]

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            # 处理可能的特殊优化器情况
            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            # 使用分组参数创建优化器
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            # 打印分组参数信息
            logger.info("Optimizer parameter groups:")
            for i, group in enumerate(optimizer_grouped_parameters):
                param_count = sum(p.numel() for p in group["params"])
                logger.info(f"Group {i}: {len(group['params'])} parameters ({param_count} elements), lr={group['lr']}, weight_decay={group['weight_decay']}")

            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes
                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped/2**20}M params")

        if is_sagemaker_mp_enabled():
            self.optimizer = smp.DistributedOptimizer(self.optimizer)        
        
        return self.optimizer
    
    
    # def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
    #     """
    #     Setup the scheduler. The optimizer of the trainer must have been set up either before this method is called or
    #     passed as an argument.

    #     Args:
    #         num_training_steps (int): The number of training steps to do.
    #     """
        
    #     # if self.lr_scheduler is None:
    #     #     self.lr_scheduler = get_scheduler(
    #     #         self.args.lr_scheduler_type,
    #     #         optimizer=self.optimizer if optimizer is None else optimizer,
    #     #         # num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
    #     #         num_warmup_steps=0,
    #     #         num_training_steps=num_training_steps,
    #     #         scheduler_specific_kwargs=self.args.lr_scheduler_kwargs,
    #     #     )
    #     #     self._created_lr_scheduler = True
    #     self.lr_scheduler = None
    #     return self.lr_scheduler
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        计算损失：模型损失 + 拉格朗日正则化损失
        """        
        # 模型前向传播
        outputs = model(**inputs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        
        # 确保损失是标量 - 处理多元素张量的情况
        if isinstance(loss, torch.Tensor) and loss.numel() > 1:
            # 检查loss的形状
            logger.warning(f"Loss has shape {loss.shape} with {loss.numel()} elements, converting to scalar by mean")
            # 使用均值将多元素损失转换为标量
            loss = loss.mean()
        
        if model.training:
            # 添加拉格朗日正则化损失        
            lagrangian_loss, expected_sparsity, target_sparsity = self.l0_module.lagrangian_regularization(
                self.state.global_step
            )
            total_loss = loss + lagrangian_loss
            
            # 记录损失和稀疏度
            sparsity = self.l0_module.get_sparsity()
            self.log({
                "train_loss": loss.item(),
                "lagrangian_loss": lagrangian_loss.item(),
                "expected_sparsity": sparsity,
                "lambda_1": self.l0_module.lambda_1.item(),
                "lambda_2": self.l0_module.lambda_2.item(),
                "target_sparsity": target_sparsity,
            })
            
            # 检查是否达到目标稀疏度
            if sparsity < self.target_sparsity + self.sparsity_epsilon:
                self.start_saving_best = True
                
                # 保存mask为 JSON 格式
                with torch.no_grad():
                    z = self.l0_module(False)  # 使用评估模式获取硬掩码
                    num_layers = z.size()[0] // 2
                    if (self.l0_module.consecutive_two_layers):
                        mlp_mask = z
                        attn_mask = z
                    else:
                        mlp_mask = z[:num_layers]
                        attn_mask = z[num_layers:]
                    
                    # 转换为整数列表
                    mlp_mask_list = mlp_mask.detach().cpu().int().tolist()
                    attn_mask_list = attn_mask.detach().cpu().int().tolist()
                    
                    # 创建JSON格式的mask
                    mask_json = {
                        "mlp": mlp_mask_list,
                        "attn": attn_mask_list
                    }
                    
                    # 保存为JSON文件
                    mask_save_path = os.path.join(self.args.output_dir, "final_masks.json")
                    with open(mask_save_path, 'w') as f:
                        json.dump(mask_json, f, indent=2)
                    
                    # 同时保存为PyTorch格式以便兼容
                    torch_save_path = os.path.join(self.args.output_dir, "final_masks.pt")
                    torch.save({
                        "mlp_mask": mlp_mask.detach().cpu(),
                        "attn_mask": attn_mask.detach().cpu(),
                        "sparsity": sparsity,
                        "step": self.state.global_step
                    }, torch_save_path)
                    
                    logger.info(f"目标稀疏度已达到: {sparsity:.4f}, 保存掩码到 {mask_save_path} 和 {torch_save_path}")
                    
                self.control.should_training_stop=True
        else:
            total_loss = loss
            self.log({
                "eval_loss": loss.item(),
            })
        
        if return_outputs:
            return total_loss, outputs
        return total_loss
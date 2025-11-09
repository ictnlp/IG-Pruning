import math
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import scipy as sp
import torch
import torch.distributed as dist
from packaging import version
from torch import nn
from torch.utils.data import RandomSampler
from transformers import Trainer
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow
from transformers.integrations import hp_params
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.integrations.deepspeed import deepspeed_init, deepspeed_load_checkpoint
from transformers.integrations.tpu import tpu_spmd_dataloader
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer import _is_peft_model, TRAINER_STATE_NAME
from transformers.trainer_callback import TrainerState
from transformers.trainer_pt_utils import get_dataloader_sampler, get_model_param_count, get_parameter_names
from transformers.trainer_utils import HPSearchBackend, TrainOutput, has_length, speed_metrics
from transformers.training_args import ParallelMode
from transformers.utils import is_accelerate_available, is_apex_available, is_sagemaker_mp_enabled, is_torch_xla_available, logging
from transformers.trainer_callback import TrainerCallback

from torch.utils.data import DataLoader, Dataset, IterableDataset, RandomSampler, SequentialSampler


if is_apex_available():
    from apex import amp

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met

if is_sagemaker_mp_enabled():
    import smdistributed.modelparallel.torch as smp

if is_accelerate_available():
    from accelerate import skip_first_batches
    from accelerate import __version__ as accelerate_version
    from accelerate.utils import DistributedType

    if version.parse(accelerate_version) > version.parse("0.23.0"):
        from accelerate.data_loader import SeedableRandomSampler

logger = logging.get_logger(__name__)

class DSR_Trainer(Trainer):
    def __init__(
        self,
        model=None,
        args=None,
        data_collator=None,
        train_dataset=None,
        eval_dataset=None,
        tokenizer=None,
        model_init=None,
        compute_metrics=None,
        callbacks=None,
        optimizers=(None, None),
        preprocess_logits_for_metrics=None,
        use_lora=False,
        only_train_router=False, 
    ):         
        super().__init__(model, args, data_collator, train_dataset, eval_dataset, tokenizer, model_init, 
                        compute_metrics, callbacks, optimizers, preprocess_logits_for_metrics)
        self.use_lora = use_lora
        self.only_train_router = only_train_router

    def create_optimizer(self):
        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model
        
        if self.use_lora:
            for name, param in opt_model.named_parameters():
                if 'lora_' not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
                    
            for name, param in opt_model.named_parameters():
                if 'router' in name and 'router.encoder' not in name:
                    param.requires_grad = True
                    logger.info(f"Unfreezing router parameter: {name}")

            lora_params = [p for n, p in opt_model.named_parameters() if 'lora_' in n and p.requires_grad]
            router_params = [p for n, p in opt_model.named_parameters() if 'router' in n and 'router.encoder' not in n and p.requires_grad]
            
            lora_params_count = sum(p.numel() for p in lora_params)
            router_params_count = sum(p.numel() for p in router_params)
            total_params_count = sum(p.numel() for p in opt_model.parameters())
            total_trainable_params = lora_params_count + router_params_count
            
            logger.info("=" * 60)
            logger.info("LoRA参数高效微调模式已启用!")
            logger.info(f"总参数数量: {total_params_count:,}")
            logger.info(f"可训练参数数量: {total_trainable_params:,} ({total_trainable_params/total_params_count*100:.4f}% of total)")
            logger.info(f"- LoRA参数: {lora_params_count:,} ({lora_params_count/total_params_count*100:.4f}% of total)")
            logger.info(f"- Router参数: {router_params_count:,} ({router_params_count/total_params_count*100:.4f}% of total)")
            logger.info("=" * 60)
        elif self.only_train_router:
            for name, param in opt_model.named_parameters():
                param.requires_grad = False
            
            router_params = []
            encoder_params = []
        
            for name, param in opt_model.named_parameters():
                if 'router' in name:
                    if 'router.encoder' in name:
                        param.requires_grad = False
                        encoder_params.append(param)
                        logger.info(f"Keeping frozen router encoder parameter: {name}")
                    else:
                        param.requires_grad = True
                        router_params.append(param)
                        logger.info(f"Unfreezing router parameter: {name}")
            
            router_params_count = sum(p.numel() for p in router_params)
            encoder_params_count = sum(p.numel() for p in encoder_params)
            total_params_count = sum(p.numel() for p in opt_model.parameters())
            
            logger.info("=" * 60)
            logger.info("Router参数优化模式已启用!")
            logger.info(f"总参数数量: {total_params_count:,}")
            logger.info(f"可训练参数数量: {router_params_count:,} ({router_params_count/total_params_count*100:.4f}% of total)")
            logger.info(f"冻结参数数量: {total_params_count - router_params_count:,} ({(total_params_count - router_params_count)/total_params_count*100:.4f}% of total)")
            logger.info("=" * 60)
        else:
            logger.info("全参数微调模式已启用!")    
        

        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)
            
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in opt_model.named_parameters() 
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                    "lr": self.args.learning_rate,
                },
                {
                    "params": [
                        p for n, p in opt_model.named_parameters() 
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                    "lr": self.args.learning_rate,
                },
            ]

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            # 使用分组参数创建优化器
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            # 打印分组参数信息
            logger.info("优化器参数组:")
            for i, group in enumerate(optimizer_grouped_parameters):
                param_count = sum(p.numel() for p in group["params"])
                logger.info(f"组 {i}: {len(group['params'])} 参数 ({param_count:,} 元素), 学习率={group['lr']}, 权重衰减={group['weight_decay']}")

            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes
                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"跳过 {module}: {skipped/2**20}M 参数")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: 将以 fp32 优化 {module}")
                logger.info(f"总跳过: {skipped/2**20}M 参数")

        if is_sagemaker_mp_enabled():
            self.optimizer = smp.DistributedOptimizer(self.optimizer)

        return self.optimizer

    
    def log(self, logs: Dict[str, float]) -> None:
        """
        Log `logs` on the various objects watching training.

        Subclass and override this method to inject custom behavior.

        Args:
            logs (`Dict[str, float]`):
                The values to log.
        """
        if self.state.epoch is not None:
            logs["epoch"] = self.state.epoch
        if self.args.include_num_input_tokens_seen:
            logs["num_input_tokens_seen"] = self.state.num_input_tokens_seen

        output = {**logs, **{"step": self.state.global_step}}
        self.state.log_history.append(output)
        self.control = self.callback_handler.on_log(self.args, self.state, self.control, logs)
        
    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, Dict[str, Dataset]]] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        """
        Run evaluation and returns metrics.

        The calling script will be responsible for providing a method to compute metrics, as they are task-dependent
        (pass it to the init `compute_metrics` argument).

        You can also subclass and override this method to inject custom behavior.

        Args:
            eval_dataset (Union[`Dataset`, Dict[str, `Dataset`]), *optional*):
                Pass a dataset if you wish to override `self.eval_dataset`. If it is a [`~datasets.Dataset`], columns
                not accepted by the `model.forward()` method are automatically removed. If it is a dictionary, it will
                evaluate on each dataset, prepending the dictionary key to the metric name. Datasets must implement the
                `__len__` method.

                <Tip>

                If you pass a dictionary with names of datasets as keys and datasets as values, evaluate will run
                separate evaluations on each dataset. This can be useful to monitor how training affects other
                datasets or simply to get a more fine-grained evaluation.
                When used with `load_best_model_at_end`, make sure `metric_for_best_model` references exactly one
                of the datasets. If you, for example, pass in `{"data1": data1, "data2": data2}` for two datasets
                `data1` and `data2`, you could specify `metric_for_best_model="eval_data1_loss"` for using the
                loss on `data1` and `metric_for_best_model="eval_data2_loss"` for the loss on `data2`.

                </Tip>

            ignore_keys (`List[str]`, *optional*):
                A list of keys in the output of your model (if it is a dictionary) that should be ignored when
                gathering predictions.
            metric_key_prefix (`str`, *optional*, defaults to `"eval"`):
                An optional prefix to be used as the metrics key prefix. For example the metrics "bleu" will be named
                "eval_bleu" if the prefix is "eval" (default)

        Returns:
            A dictionary containing the evaluation loss and the potential metrics computed from the predictions. The
            dictionary also contains the epoch number which comes from the training state.
        """
        # handle multipe eval datasets
        override = eval_dataset is not None
        eval_dataset = eval_dataset if override else self.eval_dataset
        if isinstance(eval_dataset, dict):
            metrics = {}
            for eval_dataset_name, _eval_dataset in eval_dataset.items():
                dataset_metrics = self.evaluate(
                    eval_dataset=_eval_dataset if override else eval_dataset_name,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=f"{metric_key_prefix}_{eval_dataset_name}",
                )
                metrics.update(dataset_metrics)
            return metrics

        # memory metrics - must set up as early as possible
        self._memory_tracker.start()

        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        if self.is_fsdp_xla_v2_enabled:
            eval_dataloader = tpu_spmd_dataloader(eval_dataloader)

        start_time = time.time()

        eval_loop = self.prediction_loop if self.args.use_legacy_prediction_loop else self.evaluation_loop
        output = eval_loop(
            eval_dataloader,
            description="Evaluation",
            # No point gathering the predictions if there are no metrics, otherwise we defer to
            # self.args.prediction_loss_only
            prediction_loss_only=True if self.compute_metrics is None else None,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        # 计算困惑度 (perplexity)
        if f"{metric_key_prefix}_loss" in output.metrics:
            loss = output.metrics[f"{metric_key_prefix}_loss"]
            ppl = math.exp(loss)
            output.metrics[f"{metric_key_prefix}_perplexity"] = ppl
            logger.info(f"Perplexity: {ppl:.4f}")

        total_batch_size = self.args.eval_batch_size * self.args.world_size
        if f"{metric_key_prefix}_jit_compilation_time" in output.metrics:
            start_time += output.metrics[f"{metric_key_prefix}_jit_compilation_time"]
        if f"{metric_key_prefix}_model_preparation_time" in output.metrics:
            start_time += output.metrics[f"{metric_key_prefix}_model_preparation_time"]
        output.metrics.update(
            speed_metrics(
                metric_key_prefix,
                start_time,
                num_samples=output.num_samples,
                num_steps=math.ceil(output.num_samples / total_batch_size),
            )
        )

        self.log(output.metrics)

        if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
            # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
            xm.master_print(met.metrics_report())

        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, output.metrics)

        self._memory_tracker.stop_and_update_metrics(output.metrics)

        return output.metrics


    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"保存模型到 {output_dir}")
        
        if not isinstance(self.model, nn.Module):
            return super()._save(output_dir, state_dict)
        
        if self.use_lora or self.only_train_router:
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            
            if _is_peft_model(unwrapped_model):
                unwrapped_model.save_pretrained(output_dir)
                
                router_state_dict = {}
                
                for name, param in unwrapped_model.named_parameters():
                    if 'router' in name and param.requires_grad:
                        if 'base_model.model.' in name:
                            relative_name = name.split('base_model.model.', 1)[1]
                        else:
                            relative_name = name
                        
                        router_state_dict[relative_name] = param.data.cpu().clone()
                
                if router_state_dict:
                    router_save_path = os.path.join(output_dir, "router_params.bin")
                    logger.info(f"保存路由器参数到 {router_save_path}")
                    torch.save(router_state_dict, router_save_path)
                    
                    with open(os.path.join(output_dir, "contains_router_params.txt"), "w") as f:
                        f.write("此检查点包含额外的路由器参数.\n")
                        f.write(f"路由器参数数量: {len(router_state_dict)}\n")
                        for k in router_state_dict.keys():
                            f.write(f"- {k}\n")
                
                if self.tokenizer is not None:
                    self.tokenizer.save_pretrained(output_dir)
                
                return
        
        return super()._save(output_dir, state_dict)
    
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """
        重写加载检查点方法，确保路由器参数也被加载
        """
        ret = super()._load_from_checkpoint(resume_from_checkpoint, model)
        
        router_params_path = os.path.join(resume_from_checkpoint, "router_params.bin")
        if os.path.exists(router_params_path):
            logger.info(f"发现额外的路由器参数，从 {router_params_path} 加载")
            
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            
            router_state_dict = torch.load(router_params_path, map_location=self.args.device)
            
            if _is_peft_model(unwrapped_model):
                base_model = unwrapped_model.base_model.model
                missing, unexpected = base_model.load_state_dict(router_state_dict, strict=False)
                
                if missing:
                    logger.warning(f"加载路由器参数时，以下参数未找到: {missing}")
                if unexpected:
                    logger.warning(f"加载路由器参数时，发现意外参数: {unexpected}")
                
                logger.info(f"成功加载 {len(router_state_dict) - len(missing)} 个路由器参数")
            else:
                missing, unexpected = unwrapped_model.load_state_dict(router_state_dict, strict=False)
                
                if missing:
                    logger.warning(f"加载路由器参数时，以下参数未找到: {missing}")
                if unexpected:
                    logger.warning(f"加载路由器参数时，发现意外参数: {unexpected}")
                
                logger.info(f"成功加载 {len(router_state_dict) - len(missing)} 个路由器参数")
        
        return ret

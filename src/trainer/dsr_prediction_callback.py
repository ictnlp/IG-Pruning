import torch
import numpy as np
import os
import time
from transformers.utils import logging
from transformers.trainer_callback import TrainerCallback
import torch.distributed as dist

# 使用transformers的logger
logger = logging.get_logger("transformers")

class DSRPredictionCallback(TrainerCallback):

    def __init__(self, log_steps=1, train_save_path=None, eval_save_path=None):
        """
        初始化预测回调
        
        Args:
            log_steps (int): 每隔多少步记录一次日志
            save_path (str, optional): 保存路由概率信息的路径，如果为None则不保存
        """
        self.log_steps = log_steps
        self.train_save_path = train_save_path
        self.eval_save_path = eval_save_path
        self.prediction_steps = 0
        self.routing_probs_history = []
        self.token_routes = {}
        # 用于累加routing_probs
        self.accumulated_routing_probs = None
        self.routing_count = 0
        
        # 确保保存目录存在，仅在主进程执行
        if self.train_save_path is not None and self._is_main_process():
            os.makedirs(os.path.dirname(self.train_save_path), exist_ok=True)
                
        # 确保保存目录存在，仅在主进程执行
        if self.eval_save_path is not None and self._is_main_process():
            os.makedirs(os.path.dirname(self.eval_save_path), exist_ok=True)
    
    def _is_main_process(self):
        """检查当前是否为主进程（rank 0）"""
        # 检查分布式环境是否初始化
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
        # 如果未使用分布式，则此进程就是主进程
        return True
    
    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        """评估结束时调用"""
        # 计算最终的平均路由概率
        if self.accumulated_routing_probs is not None and self.routing_count > 0:
            final_avg_probs = self.accumulated_routing_probs / self.routing_count
            
            # 仅在主进程中记录日志
            if self._is_main_process():
                # 记录到日志
                probs_str = ", ".join([f"{p:.4f}" for p in final_avg_probs.flatten()])
                logger.info(f"预测完成，最终平均路由概率: [{probs_str}]")
                logger.info(f"共计 {self.routing_count} 个样本的路由概率被累加")
                
                # 如果需要保存结果
                if self.eval_save_path is not None:
                    # 将最终结果写入txt文件
                    with open(f"{self.eval_save_path}_routing_log.txt", "a") as f:
                        f.write("\n# ===== 最终评估结果 =====\n")
                        f.write(f"# 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"# 样本数: {self.routing_count}\n")
                        f.write(f"# 最终平均路由概率: {probs_str}\n\n")
                    
                    logger.info(f"路由概率信息已保存到 {self.eval_save_path}_routing_log.txt")
            
            # 如果有metrics，添加路由信息 (所有进程都需要更新，因为metrics会被同步)
            if metrics is not None:
                for i, prob in enumerate(final_avg_probs.flatten()):
                    metrics[f"route_{i}_avg_prob"] = float(prob)
    
    def on_prediction_step(self, args, state, control, model=None, inputs=None, **kwargs):
        """在每个预测步骤时调用"""
        self.prediction_steps += 1
        
        # 每log_steps步记录一次日志
        if model is not None and hasattr(model, 'model') and hasattr(model.model, 'routing_probs'):
            routing_probs = model.model.routing_probs
            
            # 累加routing_probs
            if isinstance(routing_probs, torch.Tensor):
                # 转换为numpy数组，先转为float32
                probs_numpy = routing_probs.detach().cpu().float().numpy()
                
                # 初始化累加器(如果是第一次)
                if self.accumulated_routing_probs is None:
                    self.accumulated_routing_probs = probs_numpy
                else:
                    # 如果形状相同，则直接累加
                    if self.accumulated_routing_probs.shape == probs_numpy.shape:
                        self.accumulated_routing_probs += probs_numpy
                        # 增加计数器，这样可以正确计算平均值
                        self.routing_count += 1
                    else:
                        # 只在主进程记录警告
                        if self._is_main_process():
                            logger.warning(
                                f"路由概率形状不一致: {self.accumulated_routing_probs.shape} vs {probs_numpy.shape}, "
                                f"跳过此步骤的累加"
                            )
                
                # 如果是第一个样本，也要增加计数
                if self.routing_count == 0:
                    self.routing_count = 1
                    
                # 记录预测步骤的路由概率到文件（仅在主进程）
                if self.prediction_steps % self.log_steps == 0 and self._is_main_process() and self.eval_save_path is not None:
                    probs_formatted = " ".join([f"{p:.6f}" for p in probs_numpy.flatten()])
                    with open(f"{self.eval_save_path}_routing_log.txt", "a") as f:
                        f.write(f"预测 {self.prediction_steps} 1 {probs_formatted}\n")
                
                            
    def on_step_end(self, args, state, control, model=None, **kwargs):
        """在训练步骤结束时调用"""
        # 获取当前步骤
        step = state.global_step if hasattr(state, 'global_step') else 0
        
        # 检查模型是否有routing_probs属性
        if model is not None and hasattr(model, 'model') and hasattr(model.model, 'routing_probs'):
            routing_probs = model.model.routing_probs
            
            if isinstance(routing_probs, torch.Tensor):
                # 先转换为float32，然后再转换为numpy数组
                # 这样可以避免BFloat16无法直接转换为numpy的问题
                probs_numpy = routing_probs.detach().cpu().float().numpy()
                
                # 每log_steps步记录一次 (仅在主进程)
                if step % self.log_steps == 0 and self._is_main_process():
                    # 记录到日志
                    probs_str = ", ".join([f"{p:.4f}" for p in probs_numpy.flatten()])
                    logger.info(f"训练步骤 {step} - 路由概率: [{probs_str}]")
                    
                    # 将当前步骤信息写入txt文件
                    if self.train_save_path is not None:
                        with open(f"{self.train_save_path}_routing_log.txt", "a") as f:
                            probs_formatted = " ".join([f"{p:.6f}" for p in probs_numpy.flatten()])
                            f.write(f"训练 {step} 1 {probs_formatted}\n")
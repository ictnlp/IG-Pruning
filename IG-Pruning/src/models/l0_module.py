import pdb

from re import L
import torch
import math
import numpy as np
import torch.nn.functional as F
from torch.nn.modules import Module
from torch.nn.parameter import Parameter
from torch.autograd import Variable
from transformers.utils import logging

limit_a, limit_b, epsilon = -.1, 1.1, 1e-6
logger = logging.get_logger(__name__)

class L0Module(Module):
    def __init__(self,
                 config, 
                 droprate_init=0.5,
                 temperature=2./3.,
                 lagrangian_warmup=0,
                 start_sparsity=0.0,
                 target_sparsity=0.0,
                 magical_number=0.8, # from Wang et al. 2020
                 consecutive_two_layers=False,
                 ):
        super(L0Module, self).__init__()

        self.prunable_model_size = 0

        self.temperature = temperature
        self.droprate_init = droprate_init if droprate_init != 0. else 0.5
        self.consecutive_two_layers = consecutive_two_layers
        if consecutive_two_layers:
            self.num_layers = config.num_hidden_layers
        else:
            self.num_layers = config.num_hidden_layers * 2 
        self.z_logas = torch.nn.Parameter(torch.zeros(self.num_layers))
        self.reset_loga(self.z_logas, mean=4.0)

        self.magical_number = magical_number

        self.lambda_1 = torch.nn.Parameter(torch.tensor(0.0))
        self.lambda_2 = torch.nn.Parameter(torch.tensor(0.0))

        self.lagrangian_warmup = lagrangian_warmup
        self.start_sparsity = start_sparsity
        self.target_sparsity = target_sparsity

        # logger.info("********** Initializing L0 Module **********")
        # logger.info(f"***** Head *****")
        # logger.info(f"z.shape", self.z_logas.shape)
        # logger.info(f"size", self.sizes)
        # logger.info(f"prunable model size: {self.prunable_model_size}")

    def set_lagrangian_warmup_steps(self, lagrangian_warmup):
        self.lagrangian_warmup = lagrangian_warmup

    def reset_loga(self, tensor, mean=None):
        if mean is None:
            mean = math.log(1 - self.droprate_init) - math.log(self.droprate_init)
        tensor.data.normal_(mean, 1e-2)

    def constrain_parameters(self):
        def _constrain(tensor):
            tensor.data.clamp_(min=math.log(1e-3), max=math.log(1e3))
        _constrain(self.z_logas)

    def cdf_qz(self, x, loga):
        """Implements the CDF of the 'stretched' concrete distribution"""
        xn = (x - limit_a) / (limit_b - limit_a)
        logits = math.log(xn) - math.log(1 - xn)
        return torch.sigmoid(logits * self.temperature - loga).clamp(min=epsilon, max=1 - epsilon)

    def quantile_concrete(self, x, loga):
        y = torch.sigmoid((torch.log(x) - torch.log(1 - x) + loga) / self.temperature)
        return y * (limit_b - limit_a) + limit_a

    def get_num_parameters_for_one(self, loga, parameter_size):
        return torch.sum(1 - self.cdf_qz(0, loga)) * parameter_size


    def get_target_sparsity(self, pruned_steps):
        target_sparsity = (self.target_sparsity - self.start_sparsity) * min(1, pruned_steps / self.lagrangian_warmup) + self.start_sparsity
        return target_sparsity

    def get_sparsity(self):
        layer_score = 1 - self.cdf_qz(0, self.z_logas)
        return sum(layer_score) / self.num_layers

    def lagrangian_regularization(self, pruned_steps):
        target_sparsity = self.target_sparsity
        # expected_size = self.get_num_parameters_and_constraint() #! calculate \bar s
        expected_sparsity = self.get_sparsity()
        # expected_sparsity = 1 - expected_size / self.prunable_model_size
        if self.lagrangian_warmup > 0:
            target_sparsity = self.get_target_sparsity(pruned_steps)
        lagrangian_loss = ( #! see appendix
                self.lambda_1 * (target_sparsity - expected_sparsity)
                + self.lambda_2 * (target_sparsity - expected_sparsity) ** 2 #! where is the lambda 1 and lambda 2 from
        )
        return lagrangian_loss, expected_sparsity, target_sparsity

    def get_eps(self, size):
        """Uniform random numbers for the concrete distribution"""
        eps = torch.FloatTensor(size).uniform_(epsilon, 1-epsilon)
        eps = Variable(eps)
        return eps

    # during training
    def _sample_z(self, loga):
        eps = self.get_eps(torch.FloatTensor(*loga.shape)).to(loga.device)
        z = self.quantile_concrete(eps, loga)
        z = F.hardtanh(z, min_val=0, max_val=1)
        return z

    # during inference
    def _deterministic_z(self, size, logas):
        # Following https://github.com/asappresearch/flop/blob/e80e47155de83abbe7d90190e00d30bfb85c18d5/flop/hardconcrete.py#L8 line 103
        # expected_num_nonzeros = 0
        # # for loga in logas:
        # #     expected_num_nonzeros += torch.sum(1 - self.cdf_qz(0, loga))
        # expected_num_zeros = size - expected_num_nonzeros.item()
        expected_num_zeros = self.num_layers * (1 - self.target_sparsity)
        try:
            num_zeros = round(expected_num_zeros)
        except:
            pdb.set_trace()
        soft_mask = torch.sigmoid(logas / self.temperature * self.magical_number)
        one_indices = torch.ones_like(soft_mask, dtype=torch.bool)
        if num_zeros > 0:
            _, zero_indices = torch.topk(soft_mask, k=num_zeros, largest=False)
            soft_mask[zero_indices] = 0.
            one_indices[zero_indices] = False
        soft_mask[one_indices] = 1.
        return soft_mask

    def get_mask(self):
        size = self.num_layers
        z = self._deterministic_z(size, self.z_logas)
        return z

    def forward(self, training=True,):
        self.constrain_parameters()
        if training:
            loga = self.z_logas
            z = self._sample_z(loga)
        else:
            size = self.num_layers
            z = self._deterministic_z(size, self.z_logas)
        return z

if __name__ == "__main__":
    # from transformers import AutoConfig
    # base_model = "pretrained_models/Llama-2-7b-ms"
    # config = AutoConfig.from_pretrained(base_model)
    l0_module = torch.load("tune_log/llama_2_7b_l0_reg_sparsity0.25/best/l0_module.pt")
    # l0_module.print_mask()
    # l0_module.forward(training=False)

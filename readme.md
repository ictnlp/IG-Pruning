# IG-Pruning: Input-Guided Block Pruning for Large Language Models

> [Kangyu Qiao](), [Shaolei Zhang](https://zhangshaolei1998.github.io/), [Yang Feng](https://people.ucas.edu.cn/~yangfeng?language=en)*

[![Paper](https://img.shields.io/badge/arXiv-2511.02213-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2511.02213)
[![code](https://img.shields.io/badge/Github-Code-keygen.svg?logo=github)](https://github.com/ictnlp/IG-Pruning)

Source code for paper "[IG-Pruning: Input-Guided Block Pruning for Large Language Models](https://arxiv.org/abs/2511.02213)".

If you find this project useful, feel free to ⭐️ it and give it a [citation](#citation)!


## Quick Start
```bash
conda env create igpruning python=3.10

git clone https://github.com/ictnlp/IG-Pruning.git
cd IG-Pruning
pip install -r requirements.txt
```


## Mask Candidate Discovery

A semantic clustering-based mask discovery stage that identifies diverse, high-quality mask candidates while capturing global information through rapidly converging trainable masks.
```bash
bash scripts/main_result/sample_cluster.sh
```


## Dynamic Routing at Inference

A lightweight inference-time routing mechanism that requires no additional training of the base model parameters, enabling efficient dynamic adaptation to varying inputs.

```bash
bash scripts/main_result/sample_cluster.sh
```

## Evaluation

To evaluate the performace, we use lm-evaluation-harness.


```bash
bash scripts/main_result/eval_mask.sh
```


## Licence
This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full license text.

## Citation

If this repository is useful for you, please cite as:

```
@article{qiao2025ig,
  title={IG-Pruning: Input-Guided Block Pruning for Large Language Models},
  author={Qiao, Kangyu and Zhang, Shaolei and Feng, Yang},
  journal={arXiv preprint arXiv:2511.02213},
  year={2025}
}
```

If you have any questions, feel free to contact `qiaokangyu24s@ict.ac.cn`.
# AIAA AVIATION initial research summary

## 1. Literature gap

Quantized policy learning, importance-weighted distillation, uncertainty-aware distillation, and belief-space control already exist. [QuaRL](https://research.google/pubs/quantized-reinforcement-learning-quarl/) and [SQIL](https://openaccess.thecvf.com/content/ICCV2025/papers/Park_Saliency-Aware_Quantized_Imitation_Learning_for_Efficient_Robotic_Control_ICCV_2025_paper.pdf) motivate comparison to quantization and policy-saliency weighting. We question whether uncertainty/innovation signals from a physical navigation estimator identify compression-critical samples and improve low-bit control beyond generic weighting. 

## 2. Research question

Does the association between physical estimator information and individual training timesteps provide useful compression-training importance for an independently deployed neural UAV controller?

## 3. H1 and H2



---
library_name: transformers
license: other
base_model: ./sft/outputs_cgh/qwen15_sft_with_signature
tags:
- llama-factory
- full
- generated_from_trainer
- dpo
- trl
model-index:
- name: train_full_dpo_400_s50
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# train_full_dpo_400_s50

This model is a fine-tuned version of [./sft/outputs_cgh/qwen15_sft_with_signature](https://huggingface.co/./sft/outputs_cgh/qwen15_sft_with_signature) on the code_dpo_train dataset.

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 5e-06
- train_batch_size: 1
- eval_batch_size: 8
- seed: 42
- gradient_accumulation_steps: 8
- total_train_batch_size: 8
- optimizer: Use OptimizerNames.ADAMW_TORCH with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_steps: 0.1
- training_steps: 400
- mixed_precision_training: Native AMP

### Training results



### Framework versions

- Transformers 5.6.0
- Pytorch 2.5.1+cu124
- Datasets 4.0.0
- Tokenizers 0.22.2

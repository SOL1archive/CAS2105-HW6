from typing import Literal, Dict, List
from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    math_original_dataset_path: str = 'nvidia/OpenMathReasoning'
    personality_original_dataset_path: str = 'wenkai-li/big5_chat'
    math_dataset_path: str = '/scratch2/thesol1/CAS2105/dataset/math'
    personality_dataset_path: str = '/scratch2/thesol1/CAS2105/dataset/personality'

    math_train_dataset_size: int = 100_000
    personality_train_dataset_size: int = 100_000
    math_val_dataset_size: int = 10_000
    personality_val_dataset_size: int = 10_000
    math_test_dataset_size: int = 10_000
    personality_test_dataset_size: int = 10_000
    dataset_rand_seed: int = 42

    model_ckpt: str = 'meta-llama/Llama-3.2-1B-Instruct'
    personality_trait_type: List[str] = field(default_factory=lambda: [
        'neuroticism=high',
        'extraversion=high',
        'openness=high',
        'agreeableness=high',
        'conscientiousness=high',
    ])
    # personality_trait_level: Literal['high', 'low'] = 'high'
    output_path: str = '/scratch2/thesol1/CAS2105/models/nvidia-nemotron'

    do_personality_train: bool = True
    do_math_train: bool = True

    make_reflection_type_prompt: bool = True

    finetuning_type: Literal['full', 'lora', 'qlora'] = 'lora' # Global default/fallback
    personality_finetuning_type: Literal['full', 'lora', 'qlora'] = 'full'
    math_finetuning_type: Literal['full', 'lora', 'qlora'] = 'lora'
    lora_rank: int = 24
    max_prompt_length: int = 1024
    max_completion_length: int = 1024

    learning_rate: float = 1e-4
    train_batch_size: int = 1
    num_epochs: float = 1.
    eval_batch_size: int = 1
    lr_scheduler_type: str = 'linear'
    warmup_ratio: float = 0.05

    bf16: bool = True
    gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = 16

    logging_steps: int = 10
    save_steps: int = 8000
    run_name: str = 'Openness 1b no detach'

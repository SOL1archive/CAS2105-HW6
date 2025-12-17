from simple_parsing import ArgumentParser
from typing import Optional, Tuple

from datasets import load_dataset, Dataset, DatasetDict
from ..train.train_config import TrainConfig


def split_and_make_dataset(save: bool = False, config: Optional[TrainConfig]=None) -> Tuple[DatasetDict, DatasetDict]:
    if config is None:
        config = TrainConfig()

    try:
        math_ds = load_dataset(config.math_original_dataset_path, split='cot')
    except:
        math_ds = load_dataset(config.math_original_dataset_path)
    
    if 'cot' in math_ds:
        math_ds = math_ds['cot']
    elif 'train' in math_ds:
        math_ds = math_ds['train']

    personality_ds = load_dataset(config.personality_original_dataset_path)
    if 'train' in personality_ds:
        personality_ds = personality_ds['train']

    math_ds = math_ds.shuffle(seed=config.dataset_rand_seed)
    personality_ds = personality_ds.shuffle(seed=config.dataset_rand_seed)

    math_train_size = min(len(math_ds), config.math_train_dataset_size)
    math_train_ds = math_ds.select(range(math_train_size))
    
    if config.personality_trait_type:
        personality_ds = personality_ds.filter(lambda x: x['trait'] == config.personality_trait_type and x['level'] == config.personality_trait_level)
    
    personality_train_size = min(len(personality_ds), config.personality_train_dataset_size)
    personality_train_ds = personality_ds.select(range(personality_train_size))

    math_ds_dict = DatasetDict({
        'train': math_train_ds,
    })
    personality_ds_dict = DatasetDict({
        'train': personality_train_ds,
    })

    if save:
        import os
        print(f"Saving math dataset to {config.math_dataset_path}")
        math_ds_dict.save_to_disk(config.math_dataset_path)
        
        print(f"Saving personality dataset to {config.personality_dataset_path}")
        personality_ds_dict.save_to_disk(config.personality_dataset_path)

    return math_ds_dict, personality_ds_dict

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_arguments(TrainConfig, dest="config")
    args = parser.parse_args()
    split_and_make_dataset(save=True, config=args.config)

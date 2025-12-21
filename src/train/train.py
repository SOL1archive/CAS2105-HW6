from simple_parsing import ArgumentParser

import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig, TaskType, PeftModel

from ..train.train_config import TrainConfig
from .train_utils import get_personality_description


def load_tokenizer(model_path: str):
    try:
        return AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=True)
    except TypeError:
        return AutoTokenizer.from_pretrained(model_path)


def train_stage(config: TrainConfig, stage: str, model, tokenizer):
    """
    Executes a training stage (personality or math).
    
    Args:
        config: Total configuration.
        stage: 'personality' or 'math'.
        model: Example model instance (will be passed to trainer).
        tokenizer: Tokenizer.
    """
    print(f"--- Starting {stage} training stage ---")
    
    train_dataset = None
    if stage == 'personality':
        # Try loading from disk first (for local pre-processed datasets)
        if os.path.isdir(config.personality_original_dataset_path):
             try:
                 from datasets import load_from_disk
                 print(f"Loading personality from disk: {config.personality_original_dataset_path}")
                 ds = load_from_disk(config.personality_original_dataset_path)
             except Exception as e:
                 print(f"Failed to load_from_disk: {e}, falling back to load_dataset")
                 ds = load_dataset(config.personality_original_dataset_path)
        else:
             try:
                 print(f"Loading personality from {config.personality_original_dataset_path}")
                 ds = load_dataset(config.personality_original_dataset_path)
             except Exception as e:
                 print(f"Failed to load from original path: {e}")
                 print(f"Loading personality from {config.personality_dataset_path}")
                 ds = load_dataset(config.personality_dataset_path)

        if isinstance(ds, dict) and 'train' in ds:
            train_dataset = ds['train']
        else:
             train_dataset = ds
                 
        if config.personality_train_dataset_size and train_dataset:
             train_dataset = train_dataset.shuffle(seed=config.dataset_rand_seed, keep_in_memory=True)
             if len(train_dataset) > config.personality_train_dataset_size:
                 train_dataset = train_dataset.select(range(config.personality_train_dataset_size))

    elif stage == 'math':
        success = False
        # Try loading from disk first (for local pre-processed datasets)
        if os.path.isdir(config.math_original_dataset_path):
             try:
                 from datasets import load_from_disk
                 print(f"Loading math from disk: {config.math_original_dataset_path}")
                 ds = load_from_disk(config.math_original_dataset_path)
                 success = True
             except Exception:
                 success = False
        
        if not success:
            try:
                print(f"Loading math from {config.math_original_dataset_path}")
                # First try with 'cot' split (common for OpenMathReasoning)
                try:
                    ds = load_dataset(config.math_original_dataset_path, split='cot')
                    success = True
                except Exception:
                    # Fallback to loading whatever is there (e.g. local dataset or main split)
                    ds = load_dataset(config.math_original_dataset_path)
                    success = True
            except Exception as e:
                print(f"Could not load from {config.math_original_dataset_path}: {e}")
            
        if not success:
            print(f"Loading math from {config.math_dataset_path}")
            ds = load_dataset(config.math_dataset_path)
            
        if isinstance(ds, dict) and 'train' in ds:
            train_dataset = ds['train']
        elif isinstance(ds, dict) and 'cot' in ds:
             train_dataset = ds['cot']
        else:
            train_dataset = ds

        if config.math_train_dataset_size and train_dataset:
             train_dataset = train_dataset.shuffle(seed=config.dataset_rand_seed, keep_in_memory=True)
             if len(train_dataset) > config.math_train_dataset_size:
                 train_dataset = train_dataset.select(range(config.math_train_dataset_size))

    if train_dataset is None:
        print(f"No dataset found for stage {stage}. Skipping.")
        return

    def formatting_prompts_func(example):
        output_texts = []
        # Attempt to handle flexible field names
        # Personality dataset uses 'train_input'; Math might use 'problem', 'question', 'instruction'
        problems = []
        for key in ['problem', 'instruction', 'train_input', 'question']:
            if example.get(key) is not None:
                problems = example[key]
                break

        if isinstance(problems, str):
            problems = [problems]
            
        # Personality dataset uses 'train_output'; Math might use 'ground_truth', 'generated_solution', 'output', 'solution'
        ground_truths = []
        for key in ['ground_truth', 'generated_solution', 'output', 'train_output', 'solution']:
            if example.get(key) is not None:
                ground_truths = example[key]
                break
        if isinstance(ground_truths, str):
            ground_truths = [ground_truths]
            
        model_outputs = example.get('model_output', [])
        if isinstance(model_outputs, str):
            model_outputs = [model_outputs]

        # For personality dataset, we might not have 'problems' in the math sense, just 'instruction'
        # 'problems' var captures 'instruction' via get() above.

        for i in range(len(problems)):
            problem = problems[i]
            ground_truth = ground_truths[i] if i < len(ground_truths) else ""
            system_prompt = ""
            # Inject personality system prompt
            if config.personality_trait_type:
                trait_descs = []
                if isinstance(config.personality_trait_type, list):
                     for item in config.personality_trait_type:
                         if '=' in item:
                             t, l = item.split('=', 1)
                             desc = get_personality_description(t.strip(), l.strip())
                             if desc:
                                 trait_descs.append(desc)
                elif isinstance(config.personality_trait_type, dict):
                     for trait, level in config.personality_trait_type.items():
                         desc = get_personality_description(trait, level)
                         if desc:
                             trait_descs.append(desc)
                else:
                    # Fallback for old str config if somehow passed
                     desc = get_personality_description(config.personality_trait_type, getattr(config, 'personality_trait_level', 'high'))
                     if desc:
                         trait_descs.append(desc)
                
                if trait_descs:
                    # e.g., "imaginative... , organized... , and friendly..."
                    if len(trait_descs) == 1:
                        final_desc = trait_descs[0]
                    elif len(trait_descs) == 2:
                        final_desc = f"{trait_descs[0]} and {trait_descs[1]}"
                    else:
                        final_desc = ", ".join(trait_descs[:-1]) + ", and " + trait_descs[-1]
                        
                    system_prompt = f"You are an AI assistant who is {final_desc}. Please answer the following problem exhibiting this personality.\n\n"

            
            user_msg = ""
            assistant_msg = ""

            if stage == 'math' and config.make_reflection_type_prompt and i < len(model_outputs):
                previous_attempt = model_outputs[i]
                user_msg = f"{system_prompt}Problem: {problem}\n\nHere is a previous incorrect attempt:\n{previous_attempt}\n\nPlease reflect on this error and provide the correct solution."
                assistant_msg = ground_truth
            else:
                user_msg = f"{system_prompt}Problem: {problem}"
                assistant_msg = ground_truth
            
            text = f"User: {user_msg}\n\nAssistant: {assistant_msg}{tokenizer.eos_token}"
            output_texts.append(text)
            
        if not output_texts:
            return ""
        return "\n\n".join(output_texts)

    train_args = SFTConfig(
        output_dir=f"{config.output_path}_{stage}",
        per_device_train_batch_size=config.train_batch_size,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        fp16=not config.bf16,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        dataset_text_field="text",
        packing=False,
        report_to="none",
        max_length=config.max_prompt_length + config.max_completion_length,
    )

    ft_type = config.personality_finetuning_type if stage == 'personality' else config.math_finetuning_type
    print(f"Fine-tuning type for {stage}: {ft_type}")

    peft_config = None
    if ft_type == 'lora':
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=config.lora_rank,
            lora_alpha=config.lora_rank * 2,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"]
        )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=train_args,
        formatting_func=formatting_prompts_func,
        peft_config=peft_config
    )

    trainer.train()
    
    # If LoRA, merge and unload to save full model for next stage/generation
    if ft_type == 'lora' and hasattr(trainer.model, "merge_and_unload"):
        print("Merging LoRA adapters...")
        trainer.model = trainer.model.merge_and_unload()

    trainer.save_model(f"{config.output_path}_{stage}")
    return trainer.model # Return updated model


def main(config: TrainConfig):
    tokenizer = load_tokenizer(config.model_ckpt)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        config.model_ckpt,
        device_map="auto",
        dtype=torch.bfloat16 if config.bf16 else torch.float32,
        trust_remote_code=True
    )
    
    if config.do_personality_train:
        model = train_stage(config, 'personality', model, tokenizer)
        
        # Clean up to save memory before next stage (if any)
        if config.do_math_train:
            print("Cleaning up memory after Personality training...")
            del model
            del tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            
            # Reload from the just-saved checkpoint
            # train_stage saves to {config.output_path}_{stage}
            ckpt_path = f"{config.output_path}_personality"
            print(f"Reloading model from {ckpt_path} for Math training...")
            
            tokenizer = load_tokenizer(ckpt_path)
            model = AutoModelForCausalLM.from_pretrained(
                ckpt_path,
                device_map="auto",
                dtype=torch.bfloat16 if config.bf16 else torch.float32,
                trust_remote_code=True
            )
    
    if config.do_math_train:
        model = train_stage(config, 'math', model, tokenizer)
        
    print("Training finished. Cleaning up...")
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_arguments(TrainConfig, dest="config")
    config = parser.parse_args().config
    main(config)

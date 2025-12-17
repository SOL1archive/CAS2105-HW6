from simple_parsing import ArgumentParser

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from ..train.train_config import TrainConfig


def main(config: TrainConfig):
    tokenizer = AutoTokenizer.from_pretrained(config.model_ckpt)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        config.model_ckpt,
        device_map="auto",
        dtype=torch.bfloat16 if config.bf16 else torch.float32,
        trust_remote_code=True
    )
    
    train_dataset = None
    if config.do_personality_train:
        try:
            print(f"Loading math from {config.math_original_dataset_path}")
            ds = load_dataset(config.math_original_dataset_path, split='cot') 
        except:
            ds = load_dataset(config.math_dataset_path)
             
        if isinstance(ds, dict) and 'train' in ds:
            train_dataset = ds['train']
        else:
            train_dataset = ds
            
    elif config.do_math_train:
        try:
            print(f"Loading math from {config.math_original_dataset_path}")
            ds = load_dataset(config.math_original_dataset_path, split='cot') 
        except:
            ds = load_dataset(config.math_dataset_path)
            
        if isinstance(ds, dict) and 'train' in ds:
            train_dataset = ds['train']
        else:
            train_dataset = ds

    if config.math_train_dataset_size and train_dataset:
         if len(train_dataset) > config.math_train_dataset_size:
             train_dataset = train_dataset.select(range(config.math_train_dataset_size))

    def formatting_prompts_func(example):
        output_texts = []
        problems = example.get('problem', example.get('instruction', []))
        if isinstance(problems, str):
            problems = [problems]
            
        ground_truths = example.get('ground_truth', example.get('generated_solution', example.get('output', [])))
        if isinstance(ground_truths, str):
            ground_truths = [ground_truths]
            
        model_outputs = example.get('model_output', [])
        if isinstance(model_outputs, str):
            model_outputs = [model_outputs]

        for i in range(len(problems)):
            problem = problems[i]
            ground_truth = ground_truths[i] if i < len(ground_truths) else ""
            
            system_prompt = ""
            if config.personality_trait_type:
                trait_desc = ""
                if config.personality_trait_type.lower() == 'openness':
                    if config.personality_trait_level == 'high':
                        trait_desc = "imaginative, curious, and open to new ideas"
                    else:
                        trait_desc = "consistent, cautious, and preferring familiar methods"
                else:
                    trait_desc = f"{config.personality_trait_level} in {config.personality_trait_type}"
                    
                system_prompt = f"You are an AI assistant who is {trait_desc}. Please answer the following math problem exhibiting this personality.\n\n"
            
            if config.make_reflection_type_prompt and i < len(model_outputs):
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
        # SFTTrainer expects a single string per example, so collapse multiple prompts into one.
        return "\n\n".join(output_texts)

    train_args = SFTConfig(
        output_dir=config.output_path,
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

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=train_args,
        formatting_func=formatting_prompts_func,
    )

    trainer.train()
    trainer.save_model(config.output_path)
    tokenizer.save_pretrained(config.output_path)



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_arguments(TrainConfig, dest="config")
    config = parser.parse_args().config
    main(config)

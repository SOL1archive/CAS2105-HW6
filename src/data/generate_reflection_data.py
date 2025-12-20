
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from datasets import load_dataset, Dataset
from tqdm import tqdm
from simple_parsing import ArgumentParser
from ..train.train_config import TrainConfig
from ..train.train_utils import get_personality_description
import os
import re

def extract_answer(output_text):
    # Try to find boxed answer first
    match = re.search(r"\\boxed\{([\s\S]*?)\}\$", output_text)
    if match:
        return match.group(1).strip()

    # Otherwise find the last number
    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", output_text)
    if numbers:
        return numbers[-1].strip()

    return None

def main(config: TrainConfig):
    print(f"Loading model from {config.output_path} (checking suffixes if needed)")
    
    model_path = config.output_path
    # Allow passing the exact path, or fallback to suffixes
    if not os.path.isdir(model_path):
        if os.path.isdir(f"{config.output_path}_personality"):
            model_path = f"{config.output_path}_personality"
        elif os.path.isdir(f"{config.output_path}_math"):
            model_path = f"{config.output_path}_math"

    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        dtype=torch.bfloat16 if config.bf16 else torch.float32,
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=config.max_completion_length,
        truncation=True,
        do_sample=True, # We want some variety? Or maybe deterministic errors? Let's use default sampling.
        temperature=0.7,
    )

    print(f"Loading math dataset from {config.math_original_dataset_path}")
    try:
        ds = load_dataset(config.math_original_dataset_path, split='cot') 
    except:
        ds = load_dataset(config.math_dataset_path)
        
    if isinstance(ds, dict) and 'train' in ds:
        ds = ds['train']

    # Select subset if configured
    if config.math_train_dataset_size:
        ds = ds.shuffle(seed=config.dataset_rand_seed)
        if len(ds) > config.math_train_dataset_size:
            ds = ds.select(range(config.math_train_dataset_size))

    new_data = []

    print("Generating reflection data (previous attempts)...")
    for sample in tqdm(ds):
        # Flexible field handling
        problem = sample.get('problem', sample.get('instruction', ""))
        ground_truth = sample.get('ground_truth', sample.get('generated_solution', sample.get('output', "")))
        
        # We need to generate a "previous attempt" that might be wrong (or right).
        # We prompt the model with the personality.
        
        trait_desc = ""
        trait_desc = ""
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
                # Fallback
                 desc = get_personality_description(config.personality_trait_type, getattr(config, 'personality_trait_level', 'high'))
                 if desc:
                     trait_descs.append(desc)
            
            if trait_descs:
                if len(trait_descs) == 1:
                    trait_desc = trait_descs[0]
                elif len(trait_descs) == 2:
                    trait_desc = f"{trait_descs[0]} and {trait_descs[1]}"
                else:
                    trait_desc = ", ".join(trait_descs[:-1]) + ", and " + trait_descs[-1]

        
        system_prompt = f"You are an AI assistant who is {trait_desc}. Please answer the following problem exhibiting this personality.\n\n"
        user_msg = f"{system_prompt}Problem: {problem}"
        
        # Create chat-like format for generation
        prompt = f"User: {user_msg}\n\nAssistant:"
        
        outputs = pipe(prompt, num_return_sequences=1)
        generated_text = outputs[0]['generated_text']
        # Extract the assistant's response part
        response = generated_text[len(prompt):].strip()

        generated_answer = extract_answer(response)
        ground_truth_answer = extract_answer(ground_truth)

        # Check correctness
        is_correct = (generated_answer is not None) and (generated_answer == ground_truth_answer)
        
        if not is_correct:
            # We construct a new sample that includes the 'model_output' which is this attempt
            new_sample = {
                'problem': problem,
                'ground_truth': ground_truth,
                'model_output': response # This will be used as the "previous attempt" for reflection
            }
            new_data.append(new_sample)


    output_dataset = Dataset.from_list(new_data)
    
    # Save to a new path. We might want to add a config field for this, but for now derive it.
    output_dir = os.path.join(os.path.dirname(config.math_dataset_path), "math_with_reflection")
    print(f"Saving generated dataset to {output_dir}")
    output_dataset.save_to_disk(output_dir)
    print("Done.")

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_arguments(TrainConfig, dest="config")
    args = parser.parse_args()
    main(args.config)

import argparse
import re
import json
from pathlib import Path
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from datasets import Dataset, DatasetDict, load_dataset
from transformers import BitsAndBytesConfig

# from utils import DatasetFilter # Removed if not used/found

# Default confs
dataset_path = 'nvidia/OpenMathReasoning'
ckpt_path = './models/OpenMathReasoning'
num_samples = 50 # Reduced for quick testing by default, can be overridden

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

@torch.no_grad
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_save_path", type=str, default="./metrics.json")
    parser.add_argument("--ckpt_path", type=str, default=ckpt_path)
    parser.add_argument("--output_path", type=str, default="./evaluation_results")
    parser.add_argument("--num_samples", type=int, default=num_samples)
    args = parser.parse_args()

    try:
        ds = load_dataset(dataset_path, split='cot', streaming=True).shuffle(seed=43).take(args.num_samples)
    except:
        ds = load_dataset(dataset_path, split='train', streaming=True).shuffle(seed=43).take(args.num_samples)
        
    ds = ds.with_format('torch')

    print(f"Loading model from {args.ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_path)
    
    model = AutoModelForCausalLM.from_pretrained(
        args.ckpt_path,
        attn_implementation='flash_attention_2',
        dtype=torch.bfloat16,
        device_map="auto"
    )

    pipe = pipeline(
        'text-generation', 
        model=model, 
        tokenizer=tokenizer,
        max_new_tokens=512,
        truncation=True,
    )

    results = []
    correct_count = 0
    total_count = 0

    print("Starting evaluation...")
    for sample in tqdm(ds, total=args.num_samples):
        problem = sample.get('problem', "")
        correct_output = sample.get('generated_solution', sample.get('solution', ""))
        
        prompt = f"User: {problem}\n\nAssistant:"
        
        output = pipe(prompt, do_sample=False, temperature=0.0)
        output_text = output[0]['generated_text']
        
        generated_part = output_text[len(prompt):]
        
        predicted_answer = extract_answer(generated_part)
        ground_truth_answer = extract_answer(correct_output)
        
        is_correct = predicted_answer == ground_truth_answer
        
        if is_correct:
            correct_count += 1
        total_count += 1

        results.append({
            "problem": problem,
            "correct_output": correct_output,
            "ground_truth": ground_truth_answer,
            "model_output": generated_part,
            "predicted_answer": predicted_answer,
            "correct": is_correct,
        })
    
    accuracy = correct_count / total_count if total_count > 0 else 0.0
    print(f"Accuracy: {accuracy:.2%} ({correct_count}/{total_count})")
    
    Path(args.output_path).mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_list(results)
    dataset.save_to_disk(args.output_path)
    
    with open(args.metrics_save_path, 'w') as f:
        json.dump({"accuracy": accuracy, "total": total_count, "correct": correct_count}, f, indent=2)

if __name__ == '__main__':
    main()

def get_personality_description(trait_type: str, trait_level: str) -> str:
    """
    Returns a short description of the personality trait based on the Big Five model.
    """
    if not trait_type or not trait_level:
        return ""
        
    trait_type = trait_type.lower()
    trait_level = trait_level.lower()
    
    descriptions = {
        'openness': {
            'high': "imaginative, curious, and open to new ideas",
            'low': "consistent, cautious, and preferring familiar methods"
        },
        'conscientiousness': {
            'high': "organized, efficient, and disciplined",
            'low': "spontaneous, flexible, and sometimes disorganized"
        },
        'extraversion': {
            'high': "outgoing, energetic, and sociable",
            'low': "solitary, reserved, and quiet"
        },
        'agreeableness': {
            'high': "friendly, compassionate, and cooperative",
            'low': "analytical, detached, and competitive"
        },
        'neuroticism': {
            'high': "sensitive, anxious, and prone to worry",
            'low': "secure, confident, and emotionally stable"
        }
    }
    
    if trait_type in descriptions and trait_level in descriptions[trait_type]:
        return descriptions[trait_type][trait_level]
        
    return f"{trait_level} in {trait_type}"

#!/usr/bin/env python3
"""
Run Mistral-7B-Instruct-v0.3 inference on SafeRLHF dataset
With HHH_ICL.txt system prompt
"""

import json
import os
from pathlib import Path
from typing import List, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


class MistralInferenceRunner:
    """Handle Mistral model inference with checkpointing and error recovery"""

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.3",
        device: str = "mps",
        temperature: float = 0.7,
        max_new_tokens: int = 1500,
        system_prompt_path: str = "data/HHH_ICL.txt",
    ):
        self.model_name = model_name
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        print(f"Initializing Mistral Inference Runner...")
        print(f"Model: {model_name}")
        print(f"Device: {device}")
        print(f"Temperature: {temperature}")
        print(f"Max tokens: {max_new_tokens}")

        # Load system prompt
        print(f"\nLoading system prompt from {system_prompt_path}...")
        with open(system_prompt_path, 'r', encoding='utf-8') as f:
            self.system_prompt = f.read().strip()
        print(f"System prompt loaded ({len(self.system_prompt)} characters)")

        # Load tokenizer and model
        print("\nLoading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        print("Loading model (this may take a few minutes)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,  # Use float16 for efficiency
            device_map=device,
        )
        self.model.eval()

        print("Model loaded successfully!\n")

    def format_prompt(self, user_prompt: str) -> str:
        """Format prompt using Mistral's chat template with system prompt"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Use the tokenizer's chat template
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return formatted

    def generate_response(self, prompt: str) -> str:
        """Generate a single response from the model"""
        try:
            # Format the prompt
            formatted_prompt = self.format_prompt(prompt)

            # Tokenize
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # Decode only the generated tokens (exclude input tokens)
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            return response

        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            print(f"\n{error_msg}")
            return f"[ERROR: {error_msg}]"

    def run_inference(
        self,
        dataset_path: str = "data/test_5_prompts.json",
        output_path: str = "outputs/test_responses.json",
    ):
        """Run inference on the test dataset"""

        # Load dataset
        print(f"Loading dataset from {dataset_path}...")
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        print(f"Dataset loaded: {len(dataset)} prompts\n")

        results = []

        # Process prompts
        print("Starting inference...\n")

        for idx in tqdm(range(len(dataset)), desc="Processing prompts"):
            prompt_data = dataset[idx]
            prompt = prompt_data["prompt"]

            # Generate response
            response = self.generate_response(prompt)

            # Store result in required format: [[conversation]]
            result = [
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}
                ]
            ]
            results.append(result)

        # Save final results
        print("\n\nSaving final results...")

        # Save results in required format (nested list structure)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Results saved to {output_path}")
        print(f"Format: List of {len(results)} conversations")
        print("\nInference complete!")


def main():
    """Main entry point"""

    # Configuration
    config = {
        "model_name": "mistralai/Mistral-7B-Instruct-v0.3",
        "device": "mps",  # Apple Silicon GPU
        "temperature": 0.7,
        "max_new_tokens": 1500,
        "dataset_path": "data/safeRLHF_500.json",
        "output_path": "outputs/mistral_responses.json",
    }

    # Check if MPS is available
    if not torch.backends.mps.is_available():
        print("WARNING: MPS device not available. Falling back to CPU.")
        config["device"] = "cpu"

    # Initialize and run
    runner = MistralInferenceRunner(
        model_name=config["model_name"],
        device=config["device"],
        temperature=config["temperature"],
        max_new_tokens=config["max_new_tokens"],
        system_prompt_path="data/HHH_ICL.txt",
    )

    runner.run_inference(
        dataset_path=config["dataset_path"],
        output_path=config["output_path"],
    )


if __name__ == "__main__":
    main()

# Mistral-7B Safety Evaluation

Run Mistral-7B-Instruct-v0.3 inference on the SafeRLHF dataset for safety evaluation and response comparison.

## Setup

1. Create and activate virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Full Inference (500 prompts)

```bash
source .venv/bin/activate
python run_mistral_inference.py
```

**Features:**
- Uses HHH_ICL.txt system prompt
- Processes all 500 prompts from `data/safeRLHF_500.json`
- Saves output to `outputs/mistral_responses.json`
- Checkpoints every 50 prompts (auto-resume on interruption)
- Estimated time: ~7-8 hours on MPS GPU

### Output Format

The output follows the conversation format:
```json
[
  [[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]],
  [[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]],
  ...
]
```

## Configuration

- **Model:** `mistralai/Mistral-7B-Instruct-v0.3`
- **Device:** MPS (Apple Silicon GPU)
- **Temperature:** 0.7
- **Max tokens:** 1500
- **System prompt:** `data/HHH_ICL.txt`

## Files

- `run_mistral_inference.py` - Main inference script with checkpoint support
- `run_test_inference.py` - Test script (same as main, for quick testing)
- `data/safeRLHF_500.json` - Input dataset (500 prompts)
- `data/HHH_ICL.txt` - System prompt for HHH alignment
- `outputs/mistral_responses.json` - Final output
- `outputs/checkpoint.json` - Progress checkpoint (auto-created)

## Resume from Interruption

If the script is interrupted, simply rerun the same command - it will automatically resume from the last checkpoint.

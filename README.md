# Mental Health Support Assistant - LoRA Fine-Tuning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MikeManzi/chatbot/blob/main/mental_health_assistant.ipynb)

A domain-specific chatbot fine-tuned to provide empathetic mental health support using parameter-efficient training with LoRA (Low-Rank Adaptation).

**Quick Start**: Click the badge above to open the notebook directly in Google Colab, or [download the notebook](mental_health_assistant.ipynb) and upload it manually.

## Project Overview

This project demonstrates fine-tuning TinyLlama-1.1B-Chat on mental health conversations to create a supportive conversational assistant. The model uses 4-bit quantization and LoRA adapters for efficient training on limited GPU resources.

**Model**: TinyLlama/TinyLlama-1.1B-Chat-v1.0  
**Technique**: LoRA with 4-bit quantization  
**Framework**: Hugging Face Transformers, PEFT, BitsAndBytes

## Dataset

The training data consists of mental health conversation pairs (context-response format) sourced from NLP Mental Health Conversations dataset. 

**Preprocessing steps**:
1. Remove null values and duplicates
2. Strip whitespace and normalize spacing
3. Filter samples with fewer than 10 tokens
4. Remove outliers above 95th percentile length
5. Format into instruction-response pairs

**Final dataset**: 1,922 samples (90% train, 10% validation)

## Fine-Tuning Methodology

### LoRA Configuration
- Rank (r): 16
- Alpha: 16
- Dropout: 0.05
- Trainable parameters: ~0.6% of total model parameters

### Training Configuration
Two experiments were conducted with different learning rates:

**Experiment 1**: Learning rate 5e-5  
**Experiment 2**: Learning rate 1e-4 (best performer)

**Training parameters**:
- Batch size: 4 with gradient accumulation (effective batch size: 8)
- Optimizer: AdamW
- Scheduler: Cosine with warmup
- Precision: FP16 mixed precision
- Epochs: 2
- Max sequence length: 512 tokens

## Performance Metrics

### Training Results

| Experiment | Learning Rate | Training Time | Final Loss | Peak Memory |
|------------|---------------|---------------|------------|-------------|
| Exp 1      | 5e-5          | 9.57 min      | 2.2391     | 2.43 GB     |
| Exp 2      | 1e-4          | 9.49 min      | 2.1884     | 3.52 GB     |

### Evaluation Metrics

**Perplexity**: Lower perplexity indicates better language modeling capability.  
**ROUGE scores**: Measure overlap between generated and reference responses.  
**BLEU score**: Evaluates translation quality and text similarity.

The fine-tuned model demonstrates measurable improvements over the base model across all metrics, showing better domain adaptation to mental health conversations.

## Running the Model

### Requirements

```bash
pip install transformers datasets peft accelerate bitsandbytes evaluate rouge_score nltk gradio torch
```

### Quick Start

**Option 1: Use Colab Badge (Recommended)**
1. Click the "Open in Colab" badge at the top of this README
2. The notebook will open directly in Google Colab with free GPU access
3. Update the Colab badge URL by replacing `YOUR_USERNAME/YOUR_REPO` with your GitHub repository details

**Option 2: Manual Upload**
1. Download `mental_health_assistant.ipynb` from this repository
2. Go to [Google Colab](https://colab.research.google.com/)
3. Click File → Upload notebook → Select the downloaded file

**Once in Colab:**

1. **Enable GPU**: Runtime → Change runtime type → Hardware accelerator → T4 GPU

2. **Mount Google Drive**: Place your `train.csv` dataset in `/content/drive/MyDrive/ML/`

3. **Run all cells sequentially**: The notebook is organized into sections:
   - Data loading and preprocessing
   - Model and tokenizer setup
   - LoRA configuration
   - Training (Experiments 1 and 2)
   - Evaluation (perplexity, ROUGE, BLEU)
   - Gradio deployment

5. **Launch Gradio interface**: The final cell creates a web interface with a shareable public link.

### Using the Trained Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load model
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = PeftModel.from_pretrained(model, "./mental_health_assistant_lora/experiment_2/final_model")
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Generate response
prompt = "I've been feeling anxious lately"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=150)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## Example Conversations

### Example 1: Anxiety Support

**User**: "My anxiety is getting worse and I have panic attacks almost daily"

**Base Model**: Generic or off-topic response with limited empathy

**Fine-Tuned Model**: Provides empathetic, domain-appropriate guidance acknowledging the severity of panic attacks, encouraging professional help, and offering supportive language

### Example 2: Depression Query

**User**: "I've been feeling depressed for weeks and can't seem to find motivation"

**Base Model**: May provide shallow or inappropriate responses

**Fine-Tuned Model**: Responds with understanding of depression symptoms, validates feelings, and encourages seeking support while maintaining compassionate tone

### Example 3: Stress Management

**User**: "The stress from work is overwhelming and affecting my personal life"

**Base Model**: Generic stress advice without mental health context

**Fine-Tuned Model**: Acknowledges work-life balance challenges with empathetic language specific to mental health support, suggesting healthy coping strategies

## Key Improvements After Fine-Tuning

1. **Domain Adaptation**: Better understanding of mental health terminology and context
2. **Empathetic Language**: More compassionate and supportive tone
3. **Response Coherence**: Improved structure and relevance to mental health queries
4. **Safety Awareness**: Better handling of sensitive topics with appropriate disclaimers

## Important Disclaimers

This is an AI demonstration project and has significant limitations:

- NOT a medical diagnostic tool
- Cannot replace professional mental health care
- May generate incorrect or inappropriate information
- Should never be used for crisis situations

## Technical Achievements

- **Memory Efficiency**: 4-bit quantization enables training 1B+ parameter model on free Colab GPU
- **Parameter Efficiency**: LoRA reduces trainable parameters to ~0.6% of total
- **Training Speed**: Gradient accumulation and FP16 optimize training time
- **Reproducibility**: Fixed random seeds and documented hyperparameters

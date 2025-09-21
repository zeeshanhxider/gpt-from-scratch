# GPT From Scratch

This repository contains an implementation of a GPT (Generative Pre-trained Transformer) model from scratch using PyTorch. The implementation follows the architecture similar to OpenAI's GPT-2 (124M parameter version) but with a reduced context length for practical training purposes.

## Project Structure

```
GPT from scratch/
├── gpt-from-scratch.ipynb    # Main implementation notebook
├── README.md                 # This file
├── assets/                   # Images and diagrams
│   ├── stages_llm.png       # LLM stages diagram
│   └── transformer.png      # Transformer architecture diagram
└── dataset/                 # Training data
    └── alchemist.txt       # The Alchemist by Paulo Coelho
```

## Model Architecture

The implementation includes the following key components:

1. **Tokenization**: Uses OpenAI's GPT-2 tokenizer (tiktoken) for byte-pair encoding (BPE)
2. **Positional Embeddings**: Learned positional embeddings added to token embeddings
3. **Multi-Head Attention**: Implementation of scaled dot-product attention with multiple heads
4. **Layer Normalization**: Custom implementation for stabilizing deep networks
5. **Feed Forward Networks**: MLP layers with GELU activation
6. **Transformer Blocks**: Combining attention, normalization, and feed-forward layers

### Model Configuration

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length": 256,  # Context window length
    "emb_dim": 768,        # Embedding dimension
    "n_heads": 12,         # Number of attention heads
    "n_layers": 12,        # Number of transformer layers
    "drop_rate": 0.1,      # Dropout rate
    "qkv_bias": False      # Query-key-value bias
}
```

## Training

The model is trained on "The Alchemist" by Paulo Coelho using:
- AdamW optimizer
- Cross-entropy loss
- Train/validation split (90/10)
- Batch processing with sliding window
- Learning rate: 0.0004
- Weight decay: 0.1

## Features

- **Data Loading**: Custom PyTorch Dataset and DataLoader implementations
- **Text Generation**: Greedy decoding for text generation
- **Training Loop**: Complete training pipeline with evaluation
- **Loss Tracking**: Monitoring of training and validation losses
- **Device Agnostic**: Supports both CPU and GPU training

## Usage

To use this implementation:

1. Ensure you have the required dependencies:
```bash
pip install torch tiktoken
```

2. Open and run the Jupyter notebook `gpt-from-scratch.ipynb`

3. The notebook contains detailed explanations and implementations of:
   - Dataset preparation
   - Model architecture
   - Training procedures
   - Text generation

## Implementation Details

The project is structured in modular components:

- `LayerNorm`: Custom layer normalization implementation
- `MultiHeadAttention`: Multi-head self-attention mechanism
- `FeedForward`: Position-wise feed-forward network
- `TransformerBlock`: Complete transformer block implementation
- `GPTModel`: Full GPT model combining all components

## References

The implementation is inspired by:
- GPT-2 paper: "Language Models are Unsupervised Multitask Learners"
- The Transformer architecture: "Attention Is All You Need"
- Vizuara: "Building LLMs from scratch"

### made with 🧡 by zeeshan
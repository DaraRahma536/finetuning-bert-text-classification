**======================**   
**finetuning-bert-text-classification**   
**======================**   

## Project Overview
This project demonstrates fine-tuning BERT-family models for text classification tasks using HuggingFace Transformers. We implement end-to-end pipelines for classifying news articles (AG News) and detecting multiple emotions in text (GoEmotions).

## Tasks Covered
1. **AG News Classification**: 4-class news categorization (World, Sports, Business, Sci/Tech)
2. **GoEmotions Classification**: Multi-label emotion detection across 28 emotion categories

## Dataset Information

### AG News Dataset
- **Source**: HuggingFace `sh0416/ag_news`
- **Samples**: 120,000 training, 7,600 test
- **Classes**: 4 categories
- **Task**: Single-label classification

### GoEmotions Dataset
- **Source**: HuggingFace `google-research-datasets/go_emotions`
- **Samples**: 58,000 training, 5,542 test
- **Classes**: 28 emotion categories + neutral

## Comprehensive evaluation: Accuracy, F1, ROC-AUC, confusion matrices
- **Task**: Multi-label classification

## 🏗️ Architecture
- **Base Model**: BERT-base-uncased (can be switched to DistilBERT/TinyBERT)
- **Framework**: HuggingFace Transformers + PyTorch
- **Training**: Fine-tuning with AdamW optimizer

## Visualization Features
- Confusion matrix for single-label tasks
- Training/validation loss curves
- Label distribution analysis
- Top-k predictions with confidence scores

## Key Features
- End-to-end pipeline: Data loading → preprocessing → training → evaluation
- Multi-label support: Handle GoEmotions with binary cross-entropy loss
- Model flexibility: Switch between BERT, DistilBERT, TinyBERT
- Production-ready: Export models with inference scripts

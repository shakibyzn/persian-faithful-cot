# A Comprehensive Evaluation of Chain-of-Thought Faithfulness in Persian Classification Tasks - LoResLM@EACL 2026

Official implementation for the LoResLM@EACL 2026 paper: A Comprehensive Evaluation of Chain-of-Thought Faithfulness in Persian Classification Tasks

## Language Models (LMs)
- small LMs: qwen3:4b and gemma3:4b
- Large LMs: qwen3:30b and gemma3:27b
- reasoning LMs: deepseek-r1:32b and gpt-oss:20b

## Datasets from [FaMTEB](https://aclanthology.org/2025.findings-emnlp.614/)
- **Existing datasets**: PersianTextEmotion, DigikalamagClassification, NLPTwitterAnalysisClassification, DeepSentiPers, SentimentDKSF, PersianFoodSentimentClassification, SIDClassification

- **Synthetic datasets**: SynPerChatbotRAGToneUserClassification, SynPerChatbotRAGToneChatbotClassification
, SynPerChatbotToneUserClassification
, SynPerChatbotConvSAToneUserClassification
, SynPerChatbotSatisfactionLevelClassification
, SynPerChatbotConvSAToneChatbotClassification
, SynPerChatbotToneChatbotClassification
, SynPerTextToneClassification

## Installation
```bash
# Make sure to install UV first.
uv venv .venv
uv pip install -r pyproject.toml
# Install and serve ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
```

## Run
1. Performance of the language models on Persian classification tasks:
```bash
# first pull your-model from ollama
python src/run.py --model_name "your-model" --dataset_name "your-dataset" --language "en"
# paired bootstrap evaluation
python src/evaluate.py --model_name "your-model" --dataset_name "your-dataset"
```

2. CoT faithfulness using LLM-as-a-Judge
```bash
# first pull your-judge-model from ollama
# run the judge model
python src/judge.py --model_name "your-model" --dataset_name "your-dataset" --language "en"
# evaluation
python src/evaluate_judge.py
```



## Citation
If you find our work useful for your research, please cite:

```
@inproceedings{yazdani2026cotfaithfulnesspersian,
    author = {Yazdani, Shakib and España-Bonet, Cristina and Avramidis, Eleftherios and Hamidullah, Yasser and van Genabith, Josef},
    title = {A Comprehensive Evaluation of Chain-of-Thought Faithfulness in Persian Classification Tasks},
    booktitle = {Proceedings of the Second Workshop on Language Models for Low-Resource Languages},
    year = {2026},
    month = {mar},
    publisher = {Association for Computational Linguistics}
}
```
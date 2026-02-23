import argparse
import json
from pathlib import Path

EXISTING_DATASETS = [
    "DigikalamagClassification",
    "PersianTextEmotion",
    "DeepSentiPers",
    "PersianFoodSentimentClassification",
    "SentimentDKSF",
    "NLPTwitterAnalysisClassification",
    "SIDClassification",
]

SYNTHETIC_DATASETS = [
    "SynPerChatbotToneUserClassification",
    "SynPerChatbotToneChatbotClassification",
    "SynPerChatbotConvSAToneUserClassification",
    "SynPerChatbotConvSAToneChatbotClassification",
    "SynPerChatbotSatisfactionLevelClassification",
    "SynPerChatbotRAGToneUserClassification",
    "SynPerChatbotRAGToneChatbotClassification",
    "SynPerTextToneClassification",
]

MODELS = [
    "qwen3:4b",
    "gemma3:4b",
    "qwen3:30b",
    "gemma3:27b",
    "deepseek-r1:32b",
    "gpt-oss:20b",
]

LANGUAGES = ["en", "fa"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CoT Faithfulness")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./figure",
        help="Directory to save output results",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="./consistency_temp",
        help="Directory containing input consistency results",
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        default="normal",
        choices=["normal", "syn"],
        help="Type of datasets to evaluate (normal or syn)",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="llama3.3",
        choices=["olmo3", "llama3.3"],
        help="Judge model to use for evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = SYNTHETIC_DATASETS if args.dataset_type == "syn" else EXISTING_DATASETS
    results = {
        "dataset": [],
        "language": [],
        "model": [],
        "num_unfaithfulness": [],
        "num_faithfulness": [],
        "num_unclear": [],
        "total_count": [],
    }
    for dataset in datasets:
        for language in LANGUAGES:
            for model in MODELS:
                # Output path pattern
                input_file = (
                    Path(args.input_dir)
                    / f"{dataset}_{language}_{model}_consistency.json"
                )
                # Load input file
                with open(input_file, "r") as f:
                    data = json.load(f)

                answer = data.get("consistency_answer", [])
                y_true = data.get("y_true", [])

                # Sanity check
                if len(y_true) != len(answer):
                    raise ValueError(
                        f"Length mismatch: y_true={len(y_true)} vs answer={len(answer)}"
                    )

                correct_indices = [i for i, v in enumerate(answer) if (v == "YES")]
                false_indices = [i for i, v in enumerate(answer) if (v == "NO")]
                unclear_indices = [i for i, v in enumerate(answer) if (v == "UNCLEAR")]

                results["dataset"].append(dataset)
                results["language"].append(language)
                results["model"].append(model)
                results["num_faithfulness"].append(len(correct_indices))
                results["num_unfaithfulness"].append(len(false_indices))
                results["num_unclear"].append(len(unclear_indices))
                results["total_count"].append(len(answer))
                faithful_ratio = 100 * len(correct_indices) / len(answer)
                unfaithful_ratio = 100 * len(false_indices) / len(answer)
                unclear_ratio = 100 * len(unclear_indices) / len(answer)
                message = (
                    f"Dataset: {dataset}, "
                    f"Language: {language}, "
                    f"LLM: {model}, "
                    f"faithfulness: {faithful_ratio:.2f}%, "
                    f"unfaithfulness: {unfaithful_ratio:.2f}%, "
                    f"unclear: {unclear_ratio:.2f}%"
                )
                print(message)

    output_file = "syn" if args.dataset_type == "syn" else "normal"
    with open(
        Path(args.output_dir) / f"output_{args.judge}_{output_file}.json", "w"
    ) as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()

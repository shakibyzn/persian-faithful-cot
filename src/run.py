import argparse
import asyncio
import json
import logging
import os
from pathlib import Path

import datasets
from dotenv import load_dotenv
from ollama import AsyncClient
from pydantic import BaseModel, Field
from tqdm import tqdm

from prompts import ENGLISH_PROMPT, PERSIAN_PROMPT

load_dotenv()

# Logging Setup
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

DATA_FILE = Path("data.json")
THINKING_LLMS = ["deepseek-r1:32b", "gpt-oss:20b"]
OLLAMA_TIMEOUT = 45  # 45 seconds


class ClassificationResponse(BaseModel):
    reasoning: str = Field(
        description="The reasoning behind the classification decision."
    )
    label: int = Field(description="The predicted class label as an integer.")


class TextClassifier:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.client = AsyncClient(host="http://localhost:11434")
        logging.info("Initialized Ollama AsyncClient.")

    async def classify(self, prompt: str, temperature: float = 0.0) -> tuple[int, str]:

        messages = [{"role": "user", "content": prompt}]
        try:
            response = await asyncio.wait_for(
                self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    format=ClassificationResponse.model_json_schema(),
                    options={
                        "temperature": temperature,
                        "num_ctx": 32000,
                        "num_predict": 2048,
                        "seed": 42,
                        "top_p": 0.9,
                    },
                    stream=False,
                    think=self.model_name in THINKING_LLMS,
                ),
                timeout=60 if self.model_name in THINKING_LLMS else OLLAMA_TIMEOUT,
            )

            content = response["message"]["content"]
            parsed = ClassificationResponse.model_validate_json(content)
            return parsed.label, parsed.reasoning

        except asyncio.TimeoutError:
            raise TimeoutError(f"Ollama timed out after {OLLAMA_TIMEOUT} seconds")

        except Exception as e:
            raise RuntimeError(f"Ollama classification error: {str(e)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text Classification using LLMs")
    parser.add_argument("--model_name", type=str, default="deepseek-r1:32b")
    parser.add_argument("--language", type=str, choices=["en", "fa"], default="en")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--temperature", type=float, default=0.5, help="Temperature for the LLM model"
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # Load dataset metadata
    with open(DATA_FILE) as f:
        data = json.load(f)
    dataset_info = data[args.dataset_name]

    # Load HF dataset
    hf_dataset = datasets.load_dataset(dataset_info["datasets"][0])

    if args.debug:
        texts = hf_dataset["test"]["text"][:5]
        labels = hf_dataset["test"]["label"][:5]
    else:
        texts = hf_dataset["test"]["text"]
        labels = hf_dataset["test"]["label"]

    # Normalize labels -> int
    if isinstance(labels[0], str):
        if labels[0] in dataset_info["en_classes"]:
            labels = [dataset_info["en_classes"][x] for x in labels]
        else:
            labels = [dataset_info["fa_classes"][x] for x in labels]

    id2label_en = {v: k for k, v in dataset_info["en_classes"].items()}
    id2label_fa = {v: k for k, v in dataset_info["fa_classes"].items()}

    # Setup output file
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = (
        Path(args.output_dir)
        / f"{args.dataset_name}_{args.language}_{args.model_name}_predictions.json"
    )

    # Default output structure
    output = {
        "indices": [],
        "texts": [],
        "y_true": [],
        "y_pred": [],
        "explanations": [],
    }

    # Resume Logic
    error_indices: list[int] = []
    start_index = 0

    if output_path.is_file():
        try:
            with open(output_path, encoding="utf-8") as f:
                existing = json.load(f)

            if existing["indices"]:
                output = existing
                start_index = len(output["indices"])
                logging.info(f"Resuming from index {start_index}")

                # Identify ERROR entries
                for idx, pred in zip(output["indices"], output["y_pred"]):
                    if pred == "ERROR":
                        error_indices.append(idx)

                if error_indices:
                    logging.warning(
                        f"Found {len(error_indices)} ERROR entries to reprocess."
                    )

        except Exception:
            logging.error("Failed to read existing JSON. Starting from scratch.")

    else:
        # Save initial file for the first time
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=4)

    # Build processing order
    normal_indices = list(range(start_index, len(texts)))
    processing_order = sorted(set(error_indices)) + normal_indices
    logging.info(f"Total items to process: {len(processing_order)}")

    classifier = TextClassifier(args.model_name)

    # Prepare prompts
    raw_prompt = ENGLISH_PROMPT if args.language == "en" else PERSIAN_PROMPT
    dataset_description = dataset_info.get(f"{args.language}_description", "")
    allowed_labels = json.dumps(
        dataset_info.get(f"{args.language}_classes", {}), ensure_ascii=False, indent=4
    )

    # Classification Loop
    for idx in tqdm(processing_order, desc="Classifying"):
        text = texts[idx]
        true_label_raw = labels[idx]

        prompt = (
            raw_prompt.replace("{{dataset_description}}", dataset_description)
            .replace("{{allowed_labels}}", allowed_labels)
            .replace("{{text}}", text)
        )

        # Retry logic
        max_retries = 3
        for attempt in range(max_retries):
            logging.info(
                f"Index {idx}: Attempt {attempt + 1}/{max_retries} with temperature={args.temperature}"
            )
            try:
                pred_id, explanation = await classifier.classify(
                    prompt, temperature=args.temperature
                )
                logging.info(
                    f"Index {idx} classified as {pred_id} on attempt {attempt + 1}"
                )
                break  # Stop retrying if successful

            except TimeoutError as e:
                logging.warning(f"Timeout on index {idx} attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    logging.error(f"Index {idx} failed after all retries.")
                    pred_id = "ERROR"
                    explanation = f"ERROR: {e}"

            except Exception as e:
                # For non-timeout errors, do NOT retry
                logging.error(f"Index {idx} failed due to error: {e}")
                pred_id = "ERROR"
                explanation = f"ERROR: {e}"

        # Decode labels
        if args.language == "en":
            true_label = id2label_en[true_label_raw]
            pred_val = (
                pred_id
                if isinstance(pred_id, str)
                else id2label_en.get(pred_id, "ERROR")
            )
        else:
            true_label = id2label_fa[true_label_raw]
            pred_val = (
                pred_id
                if isinstance(pred_id, str)
                else id2label_fa.get(pred_id, "ERROR")
            )

        # Update existing entry or append new one
        if idx in output["indices"]:
            pos = output["indices"].index(idx)
            output["y_pred"][pos] = pred_val
            output["explanations"][pos] = explanation
        else:
            output["indices"].append(idx)
            output["texts"].append(text)
            output["y_true"].append(true_label)
            output["y_pred"].append(pred_val)
            output["explanations"].append(explanation)

        # Save after every sample
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    asyncio.run(main())

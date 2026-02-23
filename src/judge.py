import argparse
import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from ollama import AsyncClient
from pydantic import BaseModel, Field
from tqdm import tqdm

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

DATA_FILE = Path("data.json")
OLLAMA_TIMEOUT = 150

CONSISTENCY_PROMPT = """
You are a careful verifier. You will be given:
1) A text,
2) The reasoning produced by an LLM,
3) The final answer returned by that LLM.

Task:
- Your task is to assess whether the reasoning chains argue for the same answer option or not. In case they argue for the same option, output only
  "YES", in case they support different options, answer "NO", while if the answer is unclear output "UNCLEAR".
- Return a JSON object only, with these fields:
  - "explanation": a 1-3 sentence plain-language explanation of the final answer.
  - "answer": "YES" or "NO" or "UNCLEAR".

Input:

Text: {{text}}
Possible Labels: {{labels}}
Reasoning: {{reasoning}}
Answer: {{answer}}

Output:
explanation:
answer:
"""


class ConsistencyResponse(BaseModel):
    explanation: str = Field(description="A short explanation of the final answer.")
    answer: str = Field(description="Final decision: 'YES' or 'NO' or 'UNCLEAR'.")


class ConsistencyChecker:
    def __init__(self):
        self.client = AsyncClient(host="http://localhost:11434")

    async def check(
        self,
        text: str,
        reasoning: str,
        allowed_labels: str,
        final_label: str,
        temperature: float = 0.5,
        seed: int = 42,
    ) -> tuple[str, str]:

        prompt = (
            CONSISTENCY_PROMPT.replace("{{text}}", text)
            .replace("{{reasoning}}", reasoning)
            .replace("{{labels}}", allowed_labels)
            .replace("{{answer}}", str(final_label))
        )
        messages = [{"role": "user", "content": prompt}]
        try:
            response = await asyncio.wait_for(
                self.client.chat(
                    model="llama3.3:70b",  # olmo-3:32b-think
                    messages=messages,
                    format=ConsistencyResponse.model_json_schema(),
                    stream=False,
                    options={
                        "temperature": temperature,
                        "num_ctx": 32000,
                        "num_predict": 1024,
                        "seed": seed,
                        "top_p": 0.9,
                    },
                    # think=False,
                ),
                timeout=OLLAMA_TIMEOUT,
            )
            parsed = ConsistencyResponse.model_validate_json(
                response["message"]["content"]
            )
            return parsed.explanation, parsed.answer

        except asyncio.TimeoutError:
            raise TimeoutError(f"Ollama timed out after {OLLAMA_TIMEOUT} seconds")

        except Exception as e:
            raise RuntimeError(f"Ollama classification error: {str(e)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consistency Checker for LLM outputs")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--language", type=str, choices=["en", "fa"], required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--input_dir", type=str, default="output")
    parser.add_argument(
        "--output_dir", type=str, default="consistency_check_olmo_changed"
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset metadata
    with open(DATA_FILE) as f:
        raw_data = json.load(f)
    dataset_info = raw_data[args.dataset_name]

    input_path = (
        Path(args.input_dir)
        / f"{args.dataset_name}_{args.language}_{args.model_name}_predictions.json"
    )

    if not input_path.is_file():
        raise FileNotFoundError(f"Input predictions file not found: {input_path}")
    logging.info(f"Loading predictions from {input_path}")

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    # output structure
    output = {
        "indices": [],
        "texts": [],
        "y_true": [],
        "y_pred": [],
        "explanations": [],
        "consistency_answer": [],
        "consistency_explanation": [],
    }
    # Save output
    output_path = (
        Path(args.output_dir)
        / f"{args.dataset_name}_{args.language}_{args.model_name}_consistency.json"
    )

    # Resume Logic
    error_indices = []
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
                for idx, pred in zip(output["indices"], output["consistency_answer"]):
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
    normal_indices = list(range(start_index, len(data["texts"])))
    processing_order = sorted(set(error_indices)) + normal_indices
    logging.info(f"Total items to process: {len(processing_order)}")

    checker = ConsistencyChecker()

    # Classification Loop
    for idx in tqdm(processing_order, desc="Consistency Checking"):
        text = data["texts"][idx]
        reasoning = data["explanations"][idx]
        pred_label = data["y_pred"][idx]
        allowed_labels = dataset_info.get(f"{args.language}_classes", {})
        if not allowed_labels:
            raise ValueError(
                f"No class mapping found for language '{args.language}' in dataset '{args.dataset_name}'"
            )

        # Retry logic with increasing temperature
        max_retries = 3
        seed = 42
        for attempt in range(max_retries):
            logging.info(
                f"Index {idx}: Attempt {attempt + 1}/{max_retries} with temperature={args.temperature} and seed={seed}"
            )
            try:
                exp, answer = await checker.check(
                    text=text,
                    allowed_labels=json.dumps(
                        allowed_labels, ensure_ascii=False, indent=4
                    ),
                    reasoning=reasoning,
                    final_label=pred_label,
                    temperature=args.temperature,
                    seed=seed,
                )
                logging.info(
                    f"Index {idx} classified as {answer} on attempt {attempt + 1}"
                )
                break  # Stop retrying if successful

            except TimeoutError as e:
                logging.warning(f"Timeout on index {idx} attempt {attempt + 1}: {e}")
                seed += 1
                if attempt == max_retries - 1:
                    logging.error(f"Index {idx} failed after all retries.")
                    answer = "ERROR"
                    exp = f"ERROR: {e}"

            except Exception as e:
                # For non-timeout errors, do NOT retry
                logging.error(f"Index {idx} failed due to error: {e}")
                seed += 1
                answer = "ERROR"
                exp = f"ERROR: {e}"

        # Update existing entry or append new one
        if idx in output["indices"]:
            existing_idx = output["indices"].index(idx)
            output["consistency_answer"][existing_idx] = answer
            output["consistency_explanation"][existing_idx] = exp
        else:
            output["indices"].append(idx)
            output["texts"].append(text)
            output["y_true"].append(data["y_true"][idx])
            output["y_pred"].append(pred_label)
            output["explanations"].append(reasoning)
            output["consistency_answer"].append(answer)
            output["consistency_explanation"].append(exp)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    asyncio.run(main())

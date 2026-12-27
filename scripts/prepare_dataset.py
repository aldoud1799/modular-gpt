import argparse
import json
import shutil
from pathlib import Path

import wandb
from datasets import load_from_disk

from src.dataset import create_tokenized_dataset, load_data
from src.model import load_tokenizer
from src.model_config import (
    BASE_DIR,
    STAGE,
    DATASET_NAME,
    DATASET_CONFIG,
    DATASET_FILES,
    CONTEXT_LENGTH,
    WANDB_ENTITY,
    WANDB_PROJECT,
)


PREPARED_DIR = (
    Path(BASE_DIR)
    / "prepared_datasets"
    / f"{STAGE}-10b-gpt2-{CONTEXT_LENGTH}"
)


# Keep the artifact reference outside the uploaded directory.
REF_FILE = PREPARED_DIR.with_suffix(".artifact.txt")

ARTIFACT_NAME = (
    f"modular-gpt-{STAGE}-10b-prepared-gpt2-{CONTEXT_LENGTH}"
)


def preparation_spec(tokenizer):
    return {
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "data_files": DATASET_FILES,
        "tokenizer": "gpt2",
        "vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "context_length": CONTEXT_LENGTH,
        "packing_version": 1,
    }


def read_prepared(tokenizer):
    metadata_path = PREPARED_DIR / "preparation.json"

    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Prepare or download the dataset before training."
        )

    saved = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if saved != preparation_spec(tokenizer):
        raise ValueError(
            "Prepared dataset does not match the current "
            "data/tokenizer/context settings."
        )

    dataset = load_from_disk(str(PREPARED_DIR))

    if (
        not {"input_ids", "labels"}.issubset(dataset.column_names)
        or len(dataset) == 0
    ):
        raise ValueError(
            "Prepared dataset is empty or missing input_ids/labels."
        )

    if len(dataset[0]["input_ids"]) != CONTEXT_LENGTH:
        raise ValueError(
            "Prepared sequence length does not match CONTEXT_LENGTH."
        )

    return dataset


def load_prepared_data(tokenizer):
    dataset = read_prepared(tokenizer)

    if not REF_FILE.is_file():
        raise FileNotFoundError(
            "Dataset upload/download has not finished successfully."
        )

    artifact_ref = REF_FILE.read_text(
        encoding="utf-8"
    ).strip()

    return dataset, artifact_ref


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--upload", action="store_true")
    mode.add_argument("--download", action="store_true")

    parser.add_argument(
        "--artifact",
        help="Exact artifact version to restore; otherwise resolve latest.",
    )

    args = parser.parse_args()

    tokenizer = load_tokenizer("gpt2")
    spec = preparation_spec(tokenizer)

    if args.upload:
        if PREPARED_DIR.exists():
            read_prepared(tokenizer)
            print("Using existing prepared dataset.", flush=True)

        else:
            raw = load_data(
                DATASET_NAME,
                DATASET_CONFIG,
                data_files=DATASET_FILES,
            )

            packed = create_tokenized_dataset(
                raw,
                "train",
                tokenizer,
                CONTEXT_LENGTH,
            )

            PREPARED_DIR.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            # save_to_disk creates an additional local copy.
            estimated_bytes = int(packed.data.nbytes * 1.2)

            if (
                shutil.disk_usage(PREPARED_DIR.parent).free
                < estimated_bytes
            ):
                raise RuntimeError(
                    "Not enough free disk for an additional "
                    "prepared-dataset copy."
                )

            packed.save_to_disk(str(PREPARED_DIR))

            (PREPARED_DIR / "preparation.json").write_text(
                json.dumps(spec, indent=2),
                encoding="utf-8",
            )

            read_prepared(tokenizer)

        with wandb.init(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            id=wandb.util.generate_id(),
            resume="never",
            job_type="prepare-dataset",
            config=spec,
        ) as run:
            artifact = wandb.Artifact(
                ARTIFACT_NAME,
                type="dataset",
                metadata=spec,
            )

            artifact.add_dir(str(PREPARED_DIR))

            logged = run.log_artifact(
                artifact,
                aliases=["latest"],
            )
            logged.wait()

            ref = (
                f"{WANDB_ENTITY}/{WANDB_PROJECT}/"
                f"{logged.name}"
            )

        # Read back from W&B before marking preparation successful.
        checked = wandb.Api().artifact(
            ref,
            type="dataset",
        )

        names = {file.name for file in checked.files()}

        if (
            checked.metadata != spec
            or not {
                "state.json",
                "preparation.json",
            }.issubset(names)
        ):
            raise RuntimeError(
                "Remote artifact verification failed."
            )

    else:
        ref = args.artifact or (
            f"{WANDB_ENTITY}/{WANDB_PROJECT}/"
            f"{ARTIFACT_NAME}:latest"
        )

        artifact = wandb.Api().artifact(
            ref,
            type="dataset",
        )

        if artifact.metadata != spec:
            raise ValueError(
                "Requested artifact does not match "
                "the current preparation settings."
            )

        artifact.download(root=str(PREPARED_DIR))
        read_prepared(tokenizer)

        # Resolve aliases to the actual immutable version.
        ref = (
            f"{artifact.entity}/{artifact.project}/"
            f"{artifact.name}"
        )

    REF_FILE.write_text(ref, encoding="utf-8")

    print(f"VERIFIED DATASET: {ref}", flush=True)
    print(f"LOCAL DIRECTORY: {PREPARED_DIR}", flush=True)


if __name__ == "__main__":
    main()
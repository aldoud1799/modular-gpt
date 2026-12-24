from datasets import load_dataset
from transformers import default_data_collator

def load_data(dataset_name, dataset_config=None, data_files=None):
    dataset = load_dataset(
        dataset_name,
        dataset_config,
        data_files=data_files,
        split="train",
        streaming=False,
    )

    if "text" not in dataset.column_names:
        raise ValueError(
            f"Expected a 'text' column; found {dataset.column_names}"
        )

    return dataset

"""def tokenize(batch,tokenizer,context_length):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=context_length
    )"""

def tokenize_and_pack(batch, tokenizer, context_length):

    texts = [
        (text or "") + tokenizer.eos_token
        for text in batch["text"]
    ]

    tokenized = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
    )

    all_tokens = []

    for sequence in tokenized["input_ids"]:
        all_tokens.extend(sequence)

    usable_length = (
        len(all_tokens) // context_length
    ) * context_length

    all_tokens = all_tokens[:usable_length]

    blocks = [
        all_tokens[i:i + context_length]
        for i in range(0, usable_length, context_length)
    ]

    return {
    "input_ids": blocks,
    "labels": [block.copy() for block in blocks],
    }

def create_tokenized_dataset(dataset,split,tokenizer,context_length):
    tokenized_dataset = dataset.map(
        tokenize_and_pack,
        batched=True,
        batch_size=1000,
        fn_kwargs ={
            "tokenizer":tokenizer,
            "context_length":context_length,
        },
        remove_columns = dataset.column_names
    )
    return tokenized_dataset

def create_collator(tokenizer):
    return default_data_collator
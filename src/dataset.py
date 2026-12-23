from datasets import load_dataset
from transformers import DataCollatorForLanguageModeling

def load_data(dataset_name,dataset_config):
    dataset = load_dataset(
    dataset_name,
    dataset_config,
    split="train",
    streaming=True,
    token=True,
)
    return dataset

def tokenize(batch,tokenizer,context_length):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=context_length
    )

def create_tokenized_dataset(dataset,split,tokenizer,context_length):
    tokenized_dataset = dataset.map(
        tokenize,
        batched=True,
        batch_size=1000,
        fn_kwargs ={
            "tokenizer":tokenizer,
            "context_length":context_length,
        },
        remove_columns = dataset[split].column_names
    )
    return tokenized_dataset

def create_collator(tokenizer):
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=False)
    return collator
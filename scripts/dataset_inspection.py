from datasets import load_dataset 

DATASET_NAME = "nvidia/Nemotron-Pretraining-Code-v3"

dataset = load_dataset(DATASET_NAME)

print(dataset)
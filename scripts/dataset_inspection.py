from datasets import load_dataset 

DATASET_NAME = "nvidia/Nemotron-Pretraining-Specialized-v1.2"
DATASET_CONFIG = "Nemotron-Pretraining-Fact-Seeking"

dataset = load_dataset(DATASET_NAME,DATASET_CONFIG)

print(dataset[0])
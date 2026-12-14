from datasets import load_dataset

class DataLoader:
    def __init__(self, datasetName):
        self.datasetName = datasetName

    def load(self):
        if self.datasetName == "EmoEvent":
            return load_dataset("SINAI/EmoEvent")
        elif self.datasetName == "GoEmotions":
            return load_dataset("google-research-datasets/go_emotions","simplified")
        else:
            return ValueError("Wrong datasetName in data loader.")
from datasets import Sequence, Value

from BERT import BERTLoader
from DataLoader import DataLoader
from DistilBERT import DistilBERTLoader
from EmoRoBERTa import EmoRoBERTaLoader
from MetricCallculator import MetricCalculator
from ModelTrainer import TokenizeDataset, TrainAndValidateModel, LoadSavedModel, TestModel, PredictSentence
from RoBERTa import RoBERTaLoader

GO_EMOTIONS = "GoEmotions"
EMO_EVENT = "EmoEvent"

EMOTION2LABEL = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "joy": 3,
    "sadness": 4,
    "surprise": 5,
    "others": 6
}

def CastLabelsToFloat(dataset):

    for split in dataset.keys():
        new_features = dataset[split].features.copy()
        new_features["labels"] = Sequence(Value("float32"))
        dataset[split] = dataset[split].cast(new_features)

    return dataset

def PrepareEmoEvent(dataset):
    def convert(example):
        example["labels"] = EMOTION2LABEL[example["emotion"]]
        return example

    return dataset.map(convert)

def PrepareGoEmotions(dataset):
    def convert(example):
        multi_hot = [0.0] * 28

        for label in example["labels"]:
            multi_hot[label] = 1.0

        example["labels"] = multi_hot
        return example

    return dataset.map(convert)

def BertFlow(dataSet, dataSetName):
    BertLoader = BERTLoader(dataSetName)
    BertTokenizer, BertModel = BertLoader.load()

    bertTrainDataset = dataSet["train"]
    bertValidationDataset = dataSet["validation"]

    # Tokenize
    bertTrainDataset = TokenizeDataset(bertTrainDataset, BertTokenizer, dataSetName)
    bertValidationDataset = TokenizeDataset(bertValidationDataset, BertTokenizer, dataSetName)

    model, validation_results = TrainAndValidateModel(
        BertModel,
        BertTokenizer,
        bertTrainDataset,
        bertValidationDataset,
        dataSetName,
        "BERT"
    )

    return model


def DistilBertFlow(dataSet, dataSetName):
    DistilBertLoader = DistilBERTLoader(dataSetName)
    DistilBertTokenizer, DistilBertModel = DistilBertLoader.load()

    distilBertTrainDataset = dataSet["train"]
    distilBertValidationDataset = dataSet["validation"]

    # Tokenize
    distilBertTrainDataset = TokenizeDataset(distilBertTrainDataset, DistilBertTokenizer, dataSetName)
    distilBertValidationDataset = TokenizeDataset(distilBertValidationDataset, DistilBertTokenizer, dataSetName)

    model, validation_results = TrainAndValidateModel(
        DistilBertModel,
        DistilBertTokenizer,
        distilBertTrainDataset,
        distilBertValidationDataset,
        dataSetName,
        "DistilBERT"
    )

    return model

def RobertaFlow(dataSet, dataSetName):
    RobertaLoader = RoBERTaLoader(dataSetName)
    RobertaTokenizer, RobertaModel = RobertaLoader.load()

    robertaTrainDataset = dataSet["train"]
    robertaValidationDataset = dataSet["validation"]

    # Tokenize
    robertaTrainDataset = TokenizeDataset(robertaTrainDataset, RobertaTokenizer, dataSetName)
    robertaValidationDataset = TokenizeDataset(robertaValidationDataset, RobertaTokenizer, dataSetName)

    model, validation_results = TrainAndValidateModel(
        RobertaModel,
        RobertaTokenizer,
        robertaTrainDataset,
        robertaValidationDataset,
        dataSetName,
        "RoBERTa"
    )

    return model

def EmoRobertaFlow(dataSet, dataSetName):
    EmoRobertaLoader = EmoRoBERTaLoader(dataSetName)
    EmoRobertaTokenizer, EmoRobertaModel = EmoRobertaLoader.load()

    emoRobertaTrainDataset = dataSet["train"]
    emoRobertaValidationDataset = dataSet["validation"]

    # Tokenize
    emoRobertaTrainDataset = TokenizeDataset(emoRobertaTrainDataset, EmoRobertaTokenizer, dataSetName)
    emoRobertaValidationDataset = TokenizeDataset(emoRobertaValidationDataset, EmoRobertaTokenizer, dataSetName)

    model, validation_results = TrainAndValidateModel(
        EmoRobertaModel,
        EmoRobertaTokenizer,
        emoRobertaTrainDataset,
        emoRobertaValidationDataset,
        dataSetName,
        "EmoRoBERTa"
    )

    return model


def GoEmotions():
    dataLoaderGoEmotions = DataLoader(GO_EMOTIONS)
    goEmotionsData = dataLoaderGoEmotions.load()

    goEmotionsData = PrepareGoEmotions(goEmotionsData)
    goEmotionsData = CastLabelsToFloat(goEmotionsData)

    # Models
    # BertFlow(goEmotionsData, GO_EMOTIONS)
    # DistilBertFlow(goEmotionsData, GO_EMOTIONS)
    # RobertaFlow(goEmotionsData, GO_EMOTIONS)
    # EmoRobertaFlow(goEmotionsData, GO_EMOTIONS)


def EmoEvent():
    dataLoaderEmoEvent = DataLoader(EMO_EVENT)
    emoEventData = dataLoaderEmoEvent.load()

    emoEventData = PrepareEmoEvent(emoEventData)

    # Models
    # BertFlow(emoEventData, EMO_EVENT)
    # DistilBertFlow(emoEventData, EMO_EVENT)
    # RobertaFlow(emoEventData, EMO_EVENT)
    # EmoRobertaFlow(emoEventData, EMO_EVENT)


if __name__ == '__main__':
    # Functions are called based on which dataset we have selected.
    dataName = EMO_EVENT
    modelName = "BERT"
    epochAmount = 10
    sentence = 'Wooow… you are sooooo smart, cause I would never have guessed the sky is blue.'

    # if dataName == EMO_EVENT:
         # EmoEvent()
    # elif dataName == GO_EMOTIONS:
         # GoEmotions()

    # print("\n")
    # print("=" * 60)
    # print(f"DATASET: {dataName}")
    # print("=" * 60)

    data_loader = DataLoader(
        dataName
    )

    dataset = data_loader.load()
    if dataName == GO_EMOTIONS:
        MetricCalculator.longestMessage(dataset, dataName, "text")
    elif dataName == EMO_EVENT:
        MetricCalculator.longestMessage(dataset, dataName, "tweet")

    # Prepare GoEmotions labels
    # if dataName == "GoEmotions":
    #     dataset = PrepareGoEmotions(
    #        dataset
    #     )

    #     dataset = CastLabelsToFloat(
    #        dataset
    #     )

    # Prepare EmoEvent labels
    # elif dataName == "EmoEvent":
    #     dataset = PrepareEmoEvent(
    #         dataset
    #     )

    # folder = (
    #     f"./results/"
    #    f"{modelName}_"
    #     f"{dataName}_"
    #     f"epochs{epochAmount}"
    # )

    # print("\n")
    # print(
    #     f"{modelName} - "
    #     f"{dataName} - "
    #     f"{epochAmount} epoch(s)"
    # )


    # tokenizer, model = LoadSavedModel(
    #      folder
    # )

    # emotions = PredictSentence(
    #     model,
    #     tokenizer,
    #     sentence
    # )

    # print(f"Sentence: {sentence}")
    # print(f"Predicted emotions: {', '.join(emotions)}")

    # test_dataset = TokenizeDataset(
    #     dataset["test"],
    #     tokenizer,
    #     dataName
    # )

    # metrics = TestModel(
    #     model,
    #     test_dataset,
    #     dataName
    # )

    # print(
    #     f"Accuracy:  "
    #    f"{metrics['Accuracy']:.4f}"
    # )

    # print(
    #     f"Precision: "
    #     f"{metrics['Precision']:.4f}"
    # )

    # print(
    #     f"Recall:    "
    #     f"{metrics['Recall']:.4f}"
    # )

    # print(
    #     f"F1 Score:  "
    #     f"{metrics['F1']:.4f}"
    # )

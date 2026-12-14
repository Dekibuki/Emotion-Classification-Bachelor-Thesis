import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


class MetricCalculator:

    @staticmethod
    def accuracy(labels, predictions):
        return accuracy_score(labels, predictions)

    @staticmethod
    def precision(labels, predictions):
        return precision_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )

    @staticmethod
    def recall(labels, predictions):
        return recall_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )

    @staticmethod
    def f1(labels, predictions):
        return f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )

    @staticmethod
    def calculate_all(labels, predictions):
        return {
            "Accuracy": MetricCalculator.accuracy(labels, predictions),
            "Precision": MetricCalculator.precision(labels, predictions),
            "Recall": MetricCalculator.recall(labels, predictions),
            "F1": MetricCalculator.f1(labels, predictions)
        }

    @staticmethod
    def longestMessage(dataset, datasetName, textColumn):
        longest_length = 0
        longest_text = ""

        print(datasetName)

        for split in dataset:
            for text in dataset[split][textColumn]:
                word_count = len(str(text).split())

                if word_count > longest_length:
                    longest_length = word_count
                    longest_text = text

        print(f"Maximum word count: {longest_length}")
        print(f"Longest text: {longest_text}")
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification
)

class EmoRoBERTaLoader:

    def __init__(self, dataset_name):
        self.dataset_name = dataset_name

    def load(self):

        tokenizer = RobertaTokenizer.from_pretrained(
            "SamLowe/roberta-base-go_emotions"
        )

        if self.dataset_name == "GoEmotions":

            model = RobertaForSequenceClassification.from_pretrained(
                "SamLowe/roberta-base-go_emotions",
                num_labels=28,
                problem_type='multi_label_classification'
            )

        elif self.dataset_name == "EmoEvent":

            model = RobertaForSequenceClassification.from_pretrained(
                "SamLowe/roberta-base-go_emotions",
                num_labels=7,
                problem_type="single_label_classification",
                ignore_mismatched_sizes=True
            )

        else:
            raise ValueError("Unknown dataset")

        return tokenizer, model
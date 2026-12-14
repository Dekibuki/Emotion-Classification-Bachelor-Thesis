from transformers import RobertaTokenizer, RobertaForSequenceClassification

class RoBERTaLoader:
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name

    def load(self):
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

        if self.dataset_name == 'GoEmotions':
            model = RobertaForSequenceClassification.from_pretrained(
                'roberta-base',
                num_labels=28,
                problem_type="multi_label_classification"
            )

        elif self.dataset_name == 'EmoEvent':
            model = RobertaForSequenceClassification.from_pretrained(
                'roberta-base',
                num_labels=7,
                problem_type="single_label_classification"
            )

        else:
            raise ValueError("Unknown dataset")

        return tokenizer, model
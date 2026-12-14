from transformers import BertForSequenceClassification, BertTokenizer


class BERTLoader:
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name

    def load(self):
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        if self.dataset_name == 'GoEmotions':
            model = BertForSequenceClassification.from_pretrained(
                'bert-base-uncased',
                num_labels=28,
                problem_type='multi_label_classification'
            )
        elif self.dataset_name == 'EmoEvent':
            model = BertForSequenceClassification.from_pretrained(
                'bert-base-uncased',
                num_labels=7,
                problem_type='single_label_classification'
            )

        else:
            raise ValueError("Unknown dataset")

        return tokenizer, model

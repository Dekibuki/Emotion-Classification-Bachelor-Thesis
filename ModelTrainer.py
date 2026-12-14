import os
import time
from datetime import datetime

import numpy as np
import torch

from MetricCallculator import MetricCalculator

from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, AutoTokenizer, \
    AutoModelForSequenceClassification

GO_EMOTIONS = "GoEmotions"
EMO_EVENT = "EmoEvent"

GO_EMOTIONS_LABELS = {
    0: "admiration",
    1: "amusement",
    2: "anger",
    3: "annoyance",
    4: "approval",
    5: "caring",
    6: "confusion",
    7: "curiosity",
    8: "desire",
    9: "disappointment",
    10: "disapproval",
    11: "disgust",
    12: "embarrassment",
    13: "excitement",
    14: "fear",
    15: "gratitude",
    16: "grief",
    17: "joy",
    18: "love",
    19: "nervousness",
    20: "optimism",
    21: "pride",
    22: "realization",
    23: "relief",
    24: "remorse",
    25: "sadness",
    26: "surprise",
    27: "neutral"
}

def TokenizeDataset(dataset, tokenizer, name):
    if name == GO_EMOTIONS:

        return dataset.map(
            lambda examples: tokenizer(
                [
                    "" if text is None else str(text)
                    for text in examples["text"]
                ],
                truncation=True,
                padding="max_length",
                max_length=128
            ),
            batched=True
        )

    elif name == EMO_EVENT:

        return dataset.map(
            lambda examples: tokenizer(
                [
                    "" if tweet is None else str(tweet)
                    for tweet in examples["tweet"]
                ],
                truncation=True,
                padding="max_length",
                max_length=128
            ),
            batched=True
        )

    else:
        raise ValueError("Unknown dataset")

def TrainAndValidateModel(model, tokenizer, train_dataset, validation_dataset, datasetName, modelName):
    epochs = 10
    trainingArgs = TrainingArguments(
        output_dir=f"./results/{modelName}_{datasetName}_epochs{epochs}",
        num_train_epochs=epochs,
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True
    )

    start_time = datetime.now()
    start_counter = time.perf_counter()

    dataCollator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    trainer = Trainer(
        model=model,
        args=trainingArgs,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=dataCollator
    )

    print(f"Training started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    trainer.train()
    validationResults = trainer.evaluate()

    end_time = datetime.now()
    elapsed_time = time.perf_counter() - start_counter

    print(f"Training and validation finished: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {elapsed_time}")

    return model, validationResults

def TestModel(model, test_dataset, dataset_name):
    trainer = Trainer(
        model=model
    )

    output = trainer.predict(test_dataset)

    logits = output.predictions
    labels = output.label_ids

    if dataset_name == "GoEmotions":
        probabilities = 1 / (1 + np.exp(-logits))
        predictions = (probabilities >= 0.5).astype(int)

    elif dataset_name == "EmoEvent":
        predictions = np.argmax(logits, axis=1)

    else:
        raise ValueError("Unknown dataset")

    metrics = MetricCalculator.calculate_all(
        labels,
        predictions
    )

    return metrics

def LoadSavedModel(model_folder):
    checkpoints = [
        folder for folder in os.listdir(model_folder)
        if folder.startswith("checkpoint-")
    ]

    if not checkpoints:
        raise ValueError(f"No checkpoint found in {model_folder}")

    checkpoint_path = os.path.join(
        model_folder,
        checkpoints[0]
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path
    )

    return tokenizer, model

def PredictSentence(model, tokenizer, sentence):

    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.sigmoid(outputs.logits)[0]

    predictions = probabilities >= 0.5

    emotions = [
        GO_EMOTIONS_LABELS[i]
        for i, predicted in enumerate(predictions)
        if predicted
    ]

    # If no emotion reaches 0.5, choose the most likely one
    if not emotions:
        best_emotion = torch.argmax(probabilities).item()
        emotions.append(GO_EMOTIONS_LABELS[best_emotion])

    return emotions

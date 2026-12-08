"""Baseline FER-2013 CNN utilities & Transfer-learned utilies.

Install dependencies with: python -m pip install tensorflow scikit-learn pandas

Expects a dataset root with train/ and test/ directories, each containing
one subdirectory per emotion. Run this file with the dataset root as its
argument for a complete baseline run.
"""

#when running CNN.py as main, it will compile, train, and test the CNN model that we are using as our control.
import argparse
from utils import CLASS_NAMES, load_datasets, compile_model, build_model_CNN, train_model, test_model, per_class_metrics
from sklearn.metrics import accuracy_score, f1_score
#RESULTS_FILEPATH = "results/CNN.txt"

def macro_f1(labels, predictions):
    return f1_score(
        labels, predictions, labels=range(len(CLASS_NAMES)),
        average="macro", zero_division=0,
    )

def main():

    
    parser = argparse.ArgumentParser(description="Train and evaluate the FER-2013 CNN.", usage="%(prog)s \"path/to/folder\" [--validation ratio] [--batch-size] [--epochs]")
    parser.add_argument("data_dir", help="Dataset directory containing train/ and test/")
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    train, validation, test = load_datasets(
        args.data_dir, validation_ratio=args.validation_ratio, batch_size=args.batch_size
    )
    cnn = compile_model(build_model_CNN())
    train_model(cnn, train, validation, epochs=args.epochs)
    test_labels, predictions = test_model(cnn, test)

    print(per_class_metrics(test_labels, predictions).round(4).to_string())
    
    print(f"Test accuracy = {accuracy_score(test_labels, predictions):.4f}")
    print(f"Test macro F1 = {macro_f1(test_labels, predictions):.4f}")
    #with open(RESULTS_FILEPATH, "w") as results:
    #    results.write(test_model(cnn,test).round(4).to_string())


if __name__ == "__main__":
    main()
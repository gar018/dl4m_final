
#when running CNN.py as main, it will compile, train, and test the CNN model that we are using as our control.
import argparse
from utils import load_datasets, compile_model, build_model_CNN, train_model, test_model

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
    print(test_model(cnn, test).round(4).to_string())


if __name__ == "__main__":
    main()
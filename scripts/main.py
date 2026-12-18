"""Entry point of the project: choose by number what to run.

    python scripts/main.py

The menu returns after every action until "Exit" is chosen.
"""

import os

# must be set before NumPy is imported, see scripts/train.py
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from cli import choose, confirm

# Actions import their scripts lazily: the menu starts without loading torch, and DataLoader
# worker processes (which re-import this file on Windows) do not load unused modules.


def prepare():
    print("\nDecodes every UCF101 class into data/cache_240 (16 frames, 240x240) and writes the split")
    print("data/splits/split1_101cls.json. Already cached classes are skipped. Full cache: ~35 GB.")
    if confirm("Prepare the dataset?"):
        import prepare_dataset
        prepare_dataset.main()


def train():
    import train as train_script
    train_script.main()


def test():
    import evaluate
    evaluate.main()


def predict():
    import predict as predict_script
    predict_script.main()


def ucf_report():
    import report_ucf101_test
    report_ucf101_test.main()


ACTIONS = {
    "Prepare dataset (videos -> cache + split)": prepare,
    "Train a model": train,
    "Test a trained model": test,
    "Predict on new videos": predict,
    "UCF101 test report with per-clip images": ucf_report,
}
EXIT = "Exit"


def main():
    while True:
        try:
            action = choose("What to run:", [*ACTIONS, EXIT])
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if action == EXIT:
            return
        try:
            ACTIONS[action]()
        except KeyboardInterrupt:  # Ctrl+C stops the current action, not the whole program
            print("\ninterrupted, back to the menu")


if __name__ == "__main__":
    main()

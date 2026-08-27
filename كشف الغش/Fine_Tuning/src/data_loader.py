from datasets import load_from_disk


TRAIN_PATH = "../data/train_pan_dataset"
VAL_PATH = "../data/val_pan_dataset"
TEST_PATH = "../data/test_pan_dataset"


def load_pan_dataset():

    train_dataset = load_from_disk(TRAIN_PATH)
    val_dataset = load_from_disk(VAL_PATH)
    test_dataset = load_from_disk(TEST_PATH)

    print("Datasets loaded successfully")

    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")

    return (
        train_dataset,
        val_dataset,
        test_dataset
    )
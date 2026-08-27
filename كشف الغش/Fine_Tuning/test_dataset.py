from src.data_loader import load_pan_dataset


train, val, test = load_pan_dataset()


print("\nFirst training example:")
print(train[0])
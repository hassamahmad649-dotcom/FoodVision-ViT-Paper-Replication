
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from data_setup import test_dataloader, test_dataset
from vit_model import VisionTransformer

# Device
device = torch.device("cpu")

# Load model
model = VisionTransformer().to(device)

model.load_state_dict(
    torch.load("models/vit_model.pth", map_location=device)
)

model.eval()

criterion = nn.CrossEntropyLoss()

all_predictions = []
all_labels = []
total_loss = 0

# Evaluation
with torch.no_grad():

    for images, labels in test_dataloader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

# Metrics
correct = sum(
    p == label
    for p, label in zip(all_predictions, all_labels)
)

accuracy = 100 * correct / len(all_labels)
average_loss = total_loss / len(test_dataloader)

print("\nTEST RESULTS")
print("-------------------------")
print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Test Loss: {average_loss:.4f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=test_dataset.classes,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(all_labels, all_predictions))

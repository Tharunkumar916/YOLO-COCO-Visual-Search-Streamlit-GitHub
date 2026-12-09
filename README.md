# YOLO-COCO-Visual-Search-Streamlit-GitHub
AI-Based Animal Image Classification Using Transfer Learning

# 1. AIM
To design and implement an intelligent image recognition system using PyTorch and Deep Learning that can automatically identify and classify animal images into three different classes: Cats, Dogs, and Pandas. The proposed system uses Transfer Learning with the pre-trained ResNet18 Convolutional Neural Network to extract meaningful image features and accurately predict the category of previously unseen images.

# 2. OBJECTIVES
1.To obtain and arrange image datasets containing cats, dogs, and pandas.

2.To prepare images by resizing, converting, and normalizing them into a suitable format.

3.To implement image augmentation techniques to increase dataset diversity and reduce overfitting.

4.To utilize the pre-trained ResNet18 architecture for feature extraction and classification.

5.To train the neural network using training images and monitor its performance through validation.

6.To measure classification performance using test accuracy, a confusion matrix, and a classification report.

7.To identify animal categories from newly uploaded images.

8.To create a user-friendly web interface using Streamlit for real-time image classification.

# 3. INTRODUCTION

Image classification is an important application of Artificial Intelligence that enables computers to recognize and categorize objects present in digital images. Deep Learning, particularly Convolutional Neural Networks (CNNs), plays a major role in developing systems that can automatically learn visual patterns and distinguish between different objects.

In this project, a three-class animal classification system is developed using PyTorch. Instead of building a neural network completely from the beginning, Transfer Learning is applied using the ResNet18 architecture, which has already been trained on a large image dataset. Its pre-trained layers are used to identify useful visual features, while the final classification layer is modified to recognize cats, dogs, and pandas.

The trained model is evaluated using different performance measurements and integrated into a Streamlit application. Users can upload an image through the web interface and receive the predicted animal category along with its confidence score.

# 4. SOFTWARE REQUIREMENTS

Component Technology / Tool Programming Language Python Deep Learning Framework PyTorch Neural Network Architecture ResNet18 Image Processing Pillow (PIL) Deep Learning Utilities Torchvision Numerical Processing NumPy Data Visualization Matplotlib, Seaborn Model Evaluation Scikit-learn Code Editor Visual Studio Code Environment Management Anaconda / Conda Web Application Streamlit Dataset Cats, Dogs, and Pandas Image Dataset.

# 5.PROCEDURE
The implementation of the animal image classification system involves the following stages:
1.Dataset Collection: Gather suitable images of cats, dogs, and pandas from publicly accessible image datasets.
2.Dataset Organization: Separate the collected images into three groups: training, validation, and testing datasets.
3.Library Configuration: Import the necessary Python packages, including PyTorch, Torchvision, NumPy, Matplotlib, and Scikit-learn.
4.Hardware Detection: Identify whether a CUDA-enabled GPU is available and select the appropriate computing device.
5.Image Preparation: Resize all input images to 224 × 224 pixels to maintain a consistent input dimension.
6.Data Augmentation: Apply random horizontal flipping, image rotation, and color adjustments to introduce variations into the training images.
7.Image Normalization: Convert images into tensors and normalize their pixel values using the standard ImageNet mean and standard deviation.
8.Model Initialization: Load the pre-trained ResNet18 architecture with its previously learned ImageNet weights.
9.Transfer Learning Implementation: Freeze the existing model parameters and replace the original final fully connected layer with a new layer containing three output neurons.
10.Model Training: Train the modified network using the Adam optimization algorithm and Cross Entropy Loss function.
11.Validation Process: Evaluate the model after every training epoch using validation images to monitor its performance.1
12.Model Evaluation: Test the best-performing model using unseen images and calculate its classification accuracy and confusion matrix.
13.Model Storage: Save the trained model parameters and class labels for future predictions.
14.Application Development: Build an interactive Streamlit interface that allows users to upload animal images and view classification results.
15.Project Deployment: Execute the application locally through VS Code and Conda, capture the required output screenshots, and publish the source code in a public GitHub repository.

# PROGRAM

```
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_DIR = "dataset"
MODEL_DIR = "models"
RESULT_DIR = "results"
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
IMAGE_SIZE = 224

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "train"),
    transform=train_transform
)

valid_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "valid"),
    transform=test_transform
)

test_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "test"),
    transform=test_transform
)

classes = train_dataset.classes
print("Classes:", classes)

assert len(classes) == 3, "Dataset must contain exactly three classes."

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

valid_loader = DataLoader(
    valid_dataset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, len(classes))
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

train_losses = []
valid_losses = []

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predictions = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in valid_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item()

    val_loss /= len(valid_loader)

    train_losses.append(train_loss)
    valid_losses.append(val_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Validation Loss: {val_loss:.4f}"
    )

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()

        all_preds.extend(predictions)
        all_labels.extend(labels.numpy())

accuracy = accuracy_score(all_labels, all_preds)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_preds,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))

cm = confusion_matrix(
    all_labels,
    all_preds,
    labels=list(range(len(classes)))
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix.png"))
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(valid_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "training_loss.png"))
plt.show()

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": classes
}, os.path.join(MODEL_DIR, "cat_dog_panda_resnet18.pth"))

print("\nModel saved successfully!")
print("Training and evaluation completed.")

#app.py
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="Cat Dog Panda Classifier",
    page_icon="🐾"
)

st.title("🐾 Cat, Dog & Panda Image Classifier")
st.write("Upload an image to identify whether it is a Cat, Dog, or Panda.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(
    "models/cat_dog_panda_resnet18.pth",
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, len(classes))
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = probabilities.max(dim=1)

    predicted_class = classes[prediction.item()]

    st.success(f"Prediction: {predicted_class.title()}")
    st.write(f"Confidence: {confidence.item() * 100:.2f}%")


```
# OUTPUT
<img width="697" height="495" alt="image" src="https://github.com/user-attachments/assets/8df22bba-8086-47c9-84cd-d335a6f71be6" />
<img width="692" height="537" alt="image" src="https://github.com/user-attachments/assets/8d88e007-5922-44a7-a3f2-afdcffe2cfc1" />
<img width="577" height="640" alt="image" src="https://github.com/user-attachments/assets/84bfed84-dcfe-46bf-a1fc-367f012af4e4" />

# RESULT
The AI-based animal image classification system was successfully developed using PyTorch and the ResNet18 Transfer Learning architecture. The model was trained and evaluated using images belonging to three categories: Cats, Dogs, and Pandas. Image preprocessing and data augmentation techniques were applied to improve the model's learning capability. The trained model was integrated into a Streamlit web application, allowing users to upload images and obtain the predicted animal category along with its confidence score. The classification performance was analyzed using test accuracy, a confusion matrix, and a classification report.

Thus, the project successfully demonstrates the implementation of an AI-based image classification system capable of recognizing and distinguishing cats, dogs, and pandas from uploaded images.

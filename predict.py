import torch
import cv2
import numpy as np
from model import FractureCNN

# Load model
model = FractureCNN()
model.load_state_dict(torch.load("model.pth"))
model.eval()

def predict(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Check if image loaded
    if img is None:
        print("Error: Image not found")
        return None, None

    # Preprocess
    img = cv2.resize(img, (224,224))
    img = img / 255.0

    img = np.reshape(img, (1,1,224,224))
    img = torch.tensor(img).float()

    # Model prediction
    with torch.no_grad():
        output = model(img).item()

    # Convert to label + confidence
    if output > 0.5:
        label = "Fracture"
        confidence = output * 100
    else:
        label = "Normal"
        confidence = (1 - output) * 100

    return label, round(confidence, 2)


# For testing directly
if __name__ == "__main__":
    label, confidence = predict(
        "dataset/test/fracture/MURA-v1.1_valid_XR_ELBOW_patient11186_study1_positive_image1.png"
    )

    print("Prediction:", label)
    print("Confidence:", confidence, "%")
# import torch
# import cv2
# import numpy as np
# from model import FractureCNN

# model = FractureCNN()
# model.load_state_dict(torch.load("model.pth"))
# model.eval()

# def predict(image_path):
#     img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

#     if img is None:
#         print("Error: Image not found")
#         return

#     img = cv2.resize(img, (224,224))
#     img = img / 255.0

#     img = np.reshape(img, (1,1,224,224))
#     img = torch.tensor(img).float()

#     output = model(img)

#     return "Fracture" if output.item() > 0.5 else "Normal"


# if __name__ == "__main__":
#     result = predict("dataset/test/fracture/MURA-v1.1_valid_XR_ELBOW_patient11186_study1_positive_image1.png")
#     print("Prediction:", result)
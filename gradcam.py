import torch
import cv2
import numpy as np
from model import FractureCNN
import os

# Load model
model = FractureCNN()
model.load_state_dict(torch.load("model.pth"))
model.eval()

# Lists to store outputs
features = []
gradients = []

# Hook functions
def forward_hook(module, input, output):
    features.append(output)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

# 🔴 IMPORTANT: Change this layer if your model is different
target_layer = model.conv3  # last convolution layer

# Register hooks
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)


def generate_gradcam(image_path):
    features.clear()
    gradients.clear()

    # Read image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print("Error: Image not found")
        return None

    original = cv2.imread(image_path)
    original = cv2.resize(original, (224,224))

    img = cv2.resize(img, (224,224))
    img = img / 255.0

    input_img = np.reshape(img, (1,1,224,224))
    input_img = torch.tensor(input_img).float()

    # Forward pass
    output = model(input_img)

    # Backward pass
    model.zero_grad()
    output.backward()

    # Get gradients and feature maps
    grads = gradients[0].detach().numpy()[0]
    fmap = features[0].detach().numpy()[0]

    # Compute weights
    weights = np.mean(grads, axis=(1,2))

    # Generate CAM
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = np.maximum(cam, 0)

    # Normalize
    if cam.max() != 0:
        cam = cam / cam.max()

    cam = cv2.resize(cam, (224,224))

    # Convert to heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    # Overlay heatmap
    superimposed = heatmap * 0.4 + original

    # Save output
    os.makedirs("static", exist_ok=True)
    output_path = "static/gradcam.jpg"
    cv2.imwrite(output_path, superimposed)

    return output_path


# Test manually
if __name__ == "__main__":
    path = generate_gradcam(
        "dataset/test/fracture/MURA-v1.1_valid_XR_ELBOW_patient11186_study1_positive_image1.png"
    )
    print("Grad-CAM saved at:", path)
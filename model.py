"""
model.py
CNN Architecture for Drowsiness Detection (Eye State Classification)
Classes: Closed (0) vs Open (1)
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class EyeCNN(nn.Module):
    """
    Lightweight CNN optimized for real-time eye state classification.
    Input: 64x64 grayscale eye images
    Output: 2 classes (Closed, Open)
    """
    def __init__(self, num_classes=2, dropout_rate=0.5):
        super(EyeCNN, self).__init__()

        # Convolutional Feature Extractor
        self.features = nn.Sequential(
            # Block 1: 64x64 -> 32x32
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        # Fully Connected Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

        # Initialize weights
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def get_model(num_classes=2, pretrained_path=None, device="cpu"):
    """
    Factory function to create and optionally load a model.

    Args:
        num_classes: Number of output classes (2 for closed/open)
        pretrained_path: Path to .pth checkpoint (optional)
        device: "cpu" or "cuda"

    Returns:
        model: Initialized model on specified device
    """
    model = EyeCNN(num_classes=num_classes)

    if pretrained_path and os.path.exists(pretrained_path):
        checkpoint = torch.load(pretrained_path, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("[INFO] Loaded pretrained model from " + str(pretrained_path))

    model = model.to(device)
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes=2, device=device)

    # Test with dummy input
    dummy_input = torch.randn(1, 1, 64, 64).to(device)
    output = model(dummy_input)

    print("Model Architecture:")
    print(model)
    print("")
    print("Input shape: " + str(dummy_input.shape))
    print("Output shape: " + str(output.shape))
    total_params = sum(p.numel() for p in model.parameters())
    print("Parameters: " + str(total_params))
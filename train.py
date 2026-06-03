"""
train.py
Complete training pipeline for Eye State Classification.
Features: Early stopping, LR scheduling, checkpointing, confusion matrix, loss/accuracy plots.
"""
import os
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import get_model
from dataset import get_data_loaders

# Configuration
DEFAULT_CONFIG = {
    'data_dir': 'dataset',
    'batch_size': 32,
    'epochs': 50,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'patience': 10,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'save_dir': 'models',
    'plot_dir': 'plots',
    'num_workers': 4,
}

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    def __init__(self, patience=7, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print("[EarlyStopping] Counter: %d/%d" % (self.counter, self.patience))
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print("[EarlyStopping] Validation loss decreased (%.6f --> %.6f). Saving model..." % (self.val_loss_min, val_loss))
        torch.save({
            'model_state_dict': model.state_dict(),
            'val_loss': val_loss,
        }, path)
        self.val_loss_min = val_loss


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc, all_preds, all_labels


def plot_training_history(history, save_path='plots/loss_accuracy.png'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(history['train_acc'], label='Train Acc', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("[Plot] Saved training history to %s" % save_path)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='plots/confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("[Plot] Saved confusion matrix to %s" % save_path)
    plt.close()
    print("")
    print("[Classification Report]")
    print(classification_report(y_true, y_pred, target_names=class_names))


def train(config=None):
    if config is None:
        config = {}
    merged_config = DEFAULT_CONFIG.copy()
    merged_config.update(config)
    config = merged_config

    device = torch.device(config['device'])
    print("")
    print("=" * 60)
    print("DROWSINESS DETECTION - EYE CNN TRAINING")
    print("=" * 60)
    print("Device: %s" % str(device))
    print("Config: %s" % str(config))

    os.makedirs(config['save_dir'], exist_ok=True)
    os.makedirs(config['plot_dir'], exist_ok=True)

    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers']
    )

    model = get_model(num_classes=len(class_names), device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    early_stopping = EarlyStopping(patience=config['patience'], verbose=True)

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(config['epochs']):
        epoch_start = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        epoch_time = time.time() - epoch_start
        print("[Epoch %03d/%d] Train Loss: %.4f | Train Acc: %.2f%% | Val Loss: %.4f | Val Acc: %.2f%% | Time: %.1fs" % (
            epoch+1, config['epochs'], train_loss, train_acc, val_loss, val_acc, epoch_time))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(config['save_dir'], 'eye_cnn_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'class_names': class_names,
            }, best_path)

        early_stopping(val_loss, model, os.path.join(config['save_dir'], 'eye_cnn_earlystop.pth'))
        if early_stopping.early_stop:
            print("[INFO] Early stopping triggered at epoch %d" % (epoch+1))
            break

    total_time = time.time() - start_time
    print("")
    print("=" * 60)
    print("Training completed in %.1f minutes" % (total_time/60))
    print("Best Validation Accuracy: %.2f%%" % best_val_acc)
    print("=" * 60)

    plot_training_history(history, os.path.join(config['plot_dir'], 'loss_accuracy.png'))

    print("")
    print("[Final Evaluation on Test Set]")
    test_loss, test_acc, test_preds, test_labels = validate_epoch(model, test_loader, criterion, device)
    print("Test Loss: %.4f | Test Accuracy: %.2f%%" % (test_loss, test_acc))

    plot_confusion_matrix(test_labels, test_preds, class_names,
                          os.path.join(config['plot_dir'], 'confusion_matrix.png'))

    final_path = os.path.join(config['save_dir'], 'eye_cnn_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'config': config,
    }, final_path)
    print("")
    print("[INFO] Final model saved to %s" % final_path)
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Eye CNN for Drowsiness Detection')
    parser.add_argument('--data_dir', type=str, default='dataset', help='Dataset directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--workers', type=int, default=4, help='DataLoader workers')
    args = parser.parse_args()

    config = {
        'data_dir': args.data_dir,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'patience': args.patience,
        'num_workers': args.workers,
    }
    train(config)
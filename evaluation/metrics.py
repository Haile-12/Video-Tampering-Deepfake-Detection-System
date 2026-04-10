import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from typing import Dict, Any, List
from utils.config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

class Evaluator:
    @staticmethod
    def calculate_metrics(y_true: List[int], y_pred: List[int], y_prob: List[float]) -> Dict[str, Any]:
        """
        Calculates all required evaluation metrics.
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob)
        }
        
        logger.info(f"Evaluation Metrics:")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")
            
        return metrics

    @staticmethod
    def plot_confusion_matrix(y_true: List[int], y_pred: List[int], save_path: str = None):
        """
        Plots and saves the confusion matrix.
        """
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Authentic', 'Tampered'], 
                    yticklabels=['Authentic', 'Tampered'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Saved confusion matrix to {save_path}")
        else:
            plt.show()
        plt.close()

    @staticmethod
    def plot_roc_curve(y_true: List[int], y_prob: List[float], save_path: str = None):
        """
        Plots and saves the ROC curve.
        """
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Saved ROC curve to {save_path}")
        else:
            plt.show()
        plt.close()

    @staticmethod
    def plot_training_history(history: Dict[str, List[float]], save_path: str = None):
        """
        Plots training and validation loss/accuracy.
        """
        epochs = range(1, len(history['train_loss']) + 1)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy
        if 'train_acc' in history and 'val_acc' in history:
            ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
            ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
            ax2.set_title('Training and Validation Accuracy')
            ax2.set_xlabel('Epochs')
            ax2.set_ylabel('Accuracy')
            ax2.legend()
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Saved training history to {save_path}")
        else:
            plt.show()
        plt.close()

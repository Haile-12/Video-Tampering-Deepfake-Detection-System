import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import List
from models.deep_learning import ResNetLSTM
import torchvision.transforms as transforms
from utils.config import Config
from PIL import Image

class Visualizer:
    @staticmethod
    def show_frame_heatmaps(frames: List[np.ndarray], diffs: List[np.ndarray], save_path: str = None):
        """
        Visualizes frame differences as heatmaps.
        Useful for traditional CV approach to show local anomalies.
        """
        if len(diffs) == 0:
            return
            
        fig, axes = plt.subplots(2, min(5, len(diffs)), figsize=(15, 6))
        
        for i in range(min(5, len(diffs))):
            ax1 = axes[0, i] if len(diffs) > 1 else axes[0]
            ax2 = axes[1, i] if len(diffs) > 1 else axes[1]
            
            # Show original frame
            ax1.imshow(frames[i+1])
            ax1.set_title(f"Frame {i+1}")
            ax1.axis('off')
            
            # Show diff heatmap
            heatmap = cv2.applyColorMap(diffs[i], cv2.COLORMAP_JET)
            ax2.imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
            ax2.set_title("Diff Heatmap")
            ax2.axis('off')
            
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()
        plt.close()

class GradCAM:
    """
    Grad-CAM for ResNet50 temporal model to show which part of the frame was anomalous.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate_cam(self, input_tensor, target_class=None):
        self.model.eval()
        # Forward
        output = self.model(input_tensor)
        
        # We assume binary classification
        if target_class is None:
            target_class = (output >= 0.5).float().item()
            
        self.model.zero_grad()
        
        # Target for backprop
        loss = output[0, 0] # Simple binary output
        loss.backward(retain_graph=True)
        
        # Get gradients and activations (average over sequence for this simple example)
        # Note: In a real ResNet+LSTM, tracking gradients through time is complex. 
        # Here we perform a simplified Grad-CAM on the feature extractor parts.
        
        # Pool gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3]) # Average over batch, H, W
        
        # Weight activations
        activations = self.activations.detach()
        for i in range(activations.size(1)):
            activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average over sequence and channels
        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap /= torch.max(heatmap)
        
        return heatmap.cpu().numpy()
        
    @staticmethod
    def overlay_heatmap(img: np.ndarray, heatmap: np.ndarray, alpha=0.5, colormap=cv2.COLORMAP_JET):
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        
        superimposed_img = heatmap * alpha + img * (1 - alpha)
        return np.uint8(superimposed_img)

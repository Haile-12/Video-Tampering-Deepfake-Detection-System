import cv2
import torch
import torchvision.transforms as transforms
import numpy as np
from typing import List, Optional
from utils.config import Config
from PIL import Image

default_transform = transforms.Compose([
    transforms.Resize(Config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=Config.NORMALIZE_MEAN, std=Config.NORMALIZE_STD)
])

def extract_frames(video_path: str, interval: int = Config.FRAME_INTERVAL, max_frames: Optional[int] = None, transform=None) -> torch.Tensor:
    """
    Extract frames from a video at a specified interval, applies preprocessing and returns as tensor.
    """
    if transform is None:
        transform = default_transform
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file {video_path}")
        
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % interval == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            img_t = transform(pil_img)
            frames.append(img_t)
            
            if max_frames is not None and len(frames) >= max_frames:
                break
                
        frame_idx += 1
        
    cap.release()
    
    if len(frames) == 0:
        return torch.empty((0,))
        
    # Stack frames to shape [N, C, H, W]
    return torch.stack(frames)

def extract_frames_raw(video_path: str, interval: int = Config.FRAME_INTERVAL) -> List[np.ndarray]:
    """
    Extracts raw numpy frames for traditional ML techniques.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file {video_path}")
        
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % interval == 0:
            # Convert to RGB, resizing optional for traditional ml 
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, Config.IMAGE_SIZE)
            frames.append(frame_resized)
            
        frame_idx += 1
        
    cap.release()
    return frames

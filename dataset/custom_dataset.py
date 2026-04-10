import os
import torch
from torch.utils.data import Dataset
import glob
from utils.config import Config
from utils.logger import get_logger
from preprocessing.video_processor import extract_frames

logger = get_logger(__name__)

class VideoDataset(Dataset):
    """
    Custom Dataset for Deep Learning approach (ResNet50 + LSTM)
    Returns sequences of frames and their labels.
    """
    def __init__(self, data_dirs, label_map, seq_length=Config.SEQ_LENGTH, transform=None):
        self.samples = []
        self.seq_length = seq_length
        self.transform = transform
        
        for d, label in zip(data_dirs, label_map):
            videos = glob.glob(os.path.join(d, "*.mp4")) + glob.glob(os.path.join(d, "*.avi"))
            for v in videos:
                self.samples.append((v, label))
                
        logger.info(f"Initialized Dataset with {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        
        try:
            frames = extract_frames(video_path, max_frames=self.seq_length, transform=self.transform)
        except Exception as e:
            logger.error(f"Error extracting frames from {video_path}: {e}")
            frames = torch.zeros((self.seq_length, 3, Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]))
            
        # Ensure we always return sequence of fixed length by padding or truncating
        if frames.shape[0] < self.seq_length:
            pad = torch.zeros((self.seq_length - frames.shape[0], 3, Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]))
            frames = torch.cat((frames, pad), dim=0)
        elif frames.shape[0] > self.seq_length:
            frames = frames[:self.seq_length]
            
        return frames, torch.tensor(label, dtype=torch.float32)

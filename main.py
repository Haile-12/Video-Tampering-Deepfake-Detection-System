import os
import argparse
import torch
from torch.utils.data import DataLoader, random_split
from dataset.custom_dataset import VideoDataset
from dataset.downloader import download_sample_dataset
from models.deep_learning import ResNetLSTM
from models.traditional_cv import TraditionalClassifier
from training.trainer_dl import ModelTrainer
from preprocessing.video_processor import extract_frames, extract_frames_raw
from evaluation.metrics import Evaluator
from evaluation.visualization import Visualizer, GradCAM
from utils.config import Config
from utils.logger import get_logger
import warnings
import random
import numpy as np
import warnings

warnings.filterwarnings('ignore')

logger = get_logger("Main")

def set_seed(seed=42):
    """Sets random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_dl(epochs=Config.EPOCHS, batch_size=Config.BATCH_SIZE):
    """Trains the Deep Learning model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Check dataset
    if not os.path.exists(Config.AUTH_DIR) or len(os.listdir(Config.AUTH_DIR)) == 0:
        logger.info("Dataset missing. Downloading samples...")
        download_sample_dataset()
        
    # Prepare Dataloaders
    dataset = VideoDataset(
        data_dirs=[Config.AUTH_DIR, Config.TAMP_DIR],
        label_map=[0, 1] # 0 for Authentic, 1 for Tampered
    )
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize Model & Trainer
    # Make sure we import ResNetLSTM from models.deep_learning
    import models.deep_learning as dl_models
    model = dl_models.ResNetLSTM(hidden_dim=256, lstm_layers=1).to(device)
    
    trainer = ModelTrainer(model, device)
    
    # Train
    history = trainer.train(train_loader, val_loader, epochs=epochs)
    
    # Evaluate and Plot
    Evaluator.plot_training_history(history, save_path=os.path.join(Config.OUTPUT_DIR, "training_history.png"))
    
    logger.info("Deep Learning Training Workflow Completed.")

def predict_video(video_path: str, model_type: str = "dl"):
    """
    Predicts if a single video is authentic or tampered.
    """
    if not os.path.exists(video_path):
        logger.error(f"Video {video_path} not found.")
        return
        
    logger.info(f"Analyzing video: {video_path} using {model_type} model")
    
    if model_type == "dl":
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        import models.deep_learning as dl_models
        model = dl_models.ResNetLSTM(hidden_dim=256, lstm_layers=1).to(device)
        
        chk_path = os.path.join(Config.CHECKPOINT_DIR, "best_dl_model.pth")
        if os.path.exists(chk_path):
            model.load_state_dict(torch.load(chk_path, map_location=device))
            logger.info("Loaded pretrained weights.")
        else:
            logger.warning("No checkpoint found. Using untrained model for demonstration.")
            
        model.eval()
        
        frames = extract_frames(video_path, max_frames=Config.SEQ_LENGTH)
        if frames.shape[0] < Config.SEQ_LENGTH:
            pad = torch.zeros((Config.SEQ_LENGTH - frames.shape[0], 3, Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]))
            frames = torch.cat((frames, pad), dim=0)
        elif frames.shape[0] > Config.SEQ_LENGTH:
            frames = frames[:Config.SEQ_LENGTH]
            
        frames = frames.unsqueeze(0).to(device) # Add batch dim
        
        with torch.no_grad():
            output = model(frames)
            prob = output.item()
            
        prediction = "Tampered" if prob >= 0.5 else "Authentic"
        logger.info(f"--- RESULT ---")
        logger.info(f"Prediction: {prediction}")
        logger.info(f"Tampered Probability Score: {prob:.4f}")
        logger.info(f"--------------")
        
    elif model_type == "traditional":
        logger.warning("Traditional CV model needs to be retrained on runtime as weights are not saved by default in this demo.")
        # Minimal testing usage
        # Download sample to fit model
        Config.setup_dirs()
        if not os.path.exists(os.path.join(Config.AUTH_DIR, "auth_0.mp4")):
            download_sample_dataset()
            
        clf = TraditionalClassifier()
        # Fit on sample data
        X = [extract_frames_raw(os.path.join(Config.AUTH_DIR, "auth_0.mp4")), 
             extract_frames_raw(os.path.join(Config.TAMP_DIR, "tamp_0.mp4"))]
        y = [0, 1]
        clf.train(X, y)
        
        test_frames = extract_frames_raw(video_path)
        prob = clf.predict_proba(test_frames)
        prediction = "Tampered" if prob >= 0.5 else "Authentic"
        
        logger.info(f"--- RESULT ---")
        logger.info(f"Prediction: {prediction}")
        logger.info(f"Tampered Probability Score: {prob:.4f}")
        logger.info(f"--------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Tampering Detection System")
    parser.add_argument("--mode", type=str, choices=["train", "predict", "download"], default="train", help="Mode to run")
    parser.add_argument("--model", type=str, choices=["dl", "traditional"], default="dl", help="Model type")
    parser.add_argument("--video", type=str, help="Path to video for prediction")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE, help="Batch size for training")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(42)
    
    Config.setup_dirs()
    
    if args.mode == "download":
        download_sample_dataset()
    elif args.mode == "train":
        if args.model == "dl":
            train_dl(epochs=args.epochs, batch_size=args.batch_size)
        else:
            logger.error("Traditional model training script not fully bundled for CLI. Please use DL mode.")
    elif args.mode == "predict":
        if not args.video:
            logger.error("Please provide --video path for prediction.")
        else:
            predict_video(args.video, args.model)

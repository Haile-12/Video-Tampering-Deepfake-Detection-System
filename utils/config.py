import os

class Config:
    # Project paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATASET_DIR = os.path.join(BASE_DIR, "dataset", "data")
    AUTH_DIR = os.path.join(DATASET_DIR, "authentic")
    TAMP_DIR = os.path.join(DATASET_DIR, "tampered")
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    
    # Preprocessing
    FRAME_INTERVAL = 5
    IMAGE_SIZE = (224, 224)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    # Training (Deep Learning)
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    EPOCHS = 20
    SEQ_LENGTH = 10 # Number of frames per sequence for LSTM
    
    # Traditional
    TRAD_N_ESTIMATORS = 100 # For Random Forest
    
    @staticmethod
    def setup_dirs():
        os.makedirs(Config.AUTH_DIR, exist_ok=True)
        os.makedirs(Config.TAMP_DIR, exist_ok=True)
        os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

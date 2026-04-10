import os
import urllib.request
import zipfile
import shutil
from utils.config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

def download_sample_dataset():
    """
    Downloads the SDFVD (Small-scale Deepfake Forgery Video Dataset) from Mendeley Data.
    This provides 53 real and 53 fake videos for training and testing.
    """
    Config.setup_dirs()
    
    # SDFVD.zip via stable S3 mirror
    url = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/3f316cd3-d8b4-4557-a684-dabb9aeb4086"
    zip_path = os.path.join(Config.DATASET_DIR, "SDFVD.zip")
    extract_path = os.path.join(Config.DATASET_DIR, "temp_extract")

    logger.info("Initializing Dataset Collection (SDFVD - 182MB)...")
    
    # Download with a User-Agent to avoid 403 Forbidden
    if not os.path.exists(zip_path):
        logger.info(f"Downloading dataset from Mendeley Data...")
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        try:
            with urllib.request.urlopen(req) as response, open(zip_path, 'wb') as out_file:
                shutil.copyfileobj(response, out_file)
        except Exception as e:
            logger.error(f"Failed to download dataset: {e}")
            return
            
    # Extract
    logger.info("Extracting dataset...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    except Exception as e:
        logger.error(f"Failed to extract dataset: {e}")
        return
        
    # Organize into Config.AUTH_DIR and Config.TAMP_DIR
    # Structure of SDFVD: SDFVD/videos_real/ and SDFVD/videos_fake/
    real_src = os.path.join(extract_path, "SDFVD", "videos_real")
    fake_src = os.path.join(extract_path, "SDFVD", "videos_fake")

    # Clear old placeholders if any
    for d in [Config.AUTH_DIR, Config.TAMP_DIR]:
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    if os.path.exists(real_src):
        for f in os.listdir(real_src):
            if f.endswith(".mp4"):
                shutil.move(os.path.join(real_src, f), os.path.join(Config.AUTH_DIR, f))
                
    if os.path.exists(fake_src):
        for f in os.listdir(fake_src):
            if f.endswith(".mp4"):
                shutil.move(os.path.join(fake_src, f), os.path.join(Config.TAMP_DIR, f))

    # Cleanup
    shutil.rmtree(extract_path)
    if os.path.exists(zip_path):
        os.remove(zip_path)
        
    logger.info("Dataset Collection and Organization Completed.")
    logger.info(f"Authentic samples: {len(os.listdir(Config.AUTH_DIR))}")
    logger.info(f"Tampered samples: {len(os.listdir(Config.TAMP_DIR))}")

if __name__ == "__main__":
    download_sample_dataset()

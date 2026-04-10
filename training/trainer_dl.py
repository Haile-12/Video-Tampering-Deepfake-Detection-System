import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.logger import get_logger
from utils.config import Config

logger = get_logger(__name__)

class ModelTrainer:
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=Config.LEARNING_RATE)
        
        # Define learning rate scheduler, etc. if needed
        
    def train(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = Config.EPOCHS):
        logger.info(f"Starting training on {self.device} for {epochs} epochs...")
        
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct_train = 0
            total_train = 0
            
            loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Train", leave=False)
            for inputs, labels in loop:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).view(-1, 1) # Match single output node shape
                
                self.optimizer.zero_grad()
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                
                preds = (outputs >= 0.5).float()
                correct_train += (preds == labels).sum().item()
                total_train += labels.size(0)
                
                loop.set_postfix(loss=loss.item())
                
            epoch_train_loss = running_loss / len(train_loader.dataset)
            epoch_train_acc = correct_train / total_train
            
            # Validation
            val_loss, val_acc = self.evaluate(val_loader)
            
            train_losses.append(epoch_train_loss)
            val_losses.append(val_loss)
            train_accs.append(epoch_train_acc)
            val_accs.append(val_acc)
            
            logger.info(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
            
            # Save strictly best model based on validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                chk_path = os.path.join(Config.CHECKPOINT_DIR, "best_dl_model.pth")
                torch.save(self.model.state_dict(), chk_path)
                logger.info(f"Saved new best model at epoch {epoch+1}")
                
        return {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "train_acc": train_accs,
            "val_acc": val_accs
        }

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in dataloader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device).view(-1, 1)
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            
            preds = (outputs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
        val_loss = running_loss / len(dataloader.dataset)
        val_acc = correct / total
        
        return val_loss, val_acc

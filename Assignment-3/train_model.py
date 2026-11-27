import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# --- Model Definition ---
# This CNN is designed to recognize spatial patterns on the 5x4 board.
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # Input has 19 channels (as per `agent_board_state`)
        self.conv1 = nn.Conv2d(19, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 5 * 4, 1024)
        # The output layer must match the number of possible move indices (20*20 + promotions)
        self.fc2 = nn.Linear(1024, 2000) 
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(-1, 128 * 5 * 4) # Flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

if __name__ == '__main__':
    # --- Hyperparameters ---
    EPOCHS = 10
    BATCH_SIZE = 256
    LEARNING_RATE = 0.001

    # Check if a GPU is available for training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}...")

    # --- Load Data ---
    data = np.load("training_data.npz")
    states = torch.from_numpy(data['states'])
    moves = torch.from_numpy(data['moves'])

    # Create a PyTorch Dataset and DataLoader
    dataset = TensorDataset(states, moves)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # --- Initialize Model, Loss, and Optimizer ---
    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training Loop ---
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 100 == 99: # Print progress every 100 batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 100:.3f}')
                running_loss = 0.0

    print('Finished Training')
    
    # Save the trained model's weights
    torch.save(model.state_dict(), "model_weights.pth")
    print("Model weights saved to 'model_weights.pth'")
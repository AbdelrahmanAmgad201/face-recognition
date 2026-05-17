import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(SimpleAutoencoder, self).__init__()
        
        self.encoder_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU()
        )
        
        self.decoder_net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.Sigmoid() 
        )

    def encode(self, x):
        return self.encoder_net(x)

    def decode(self, small_vector):
        return self.decoder_net(small_vector)

    def forward(self, x):
        small_vector = self.encode(x)
        reconstructed = self.decode(small_vector)
        return reconstructed

    def fit(self, x_train, epochs=20, lr=0.001):
        """
        Trains the autoencoder on the provided data.
        Automatically handles numpy array conversions and the training loop.
        """
        # 1. Convert to PyTorch tensor if it's a numpy array
        if not isinstance(x_train, torch.Tensor):
            x_train = torch.tensor(x_train, dtype=torch.float32)
            
        # 2. Setup Loss and Optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)
        
        # 3. Put PyTorch in training mode (required for some layers)
        self.train()
        
        print("Starting training...")
        # 4. The Training Loop
        for epoch in range(epochs):
            optimizer.zero_grad()                 # Clear old gradients
            
            reconstructed_x = self.forward(x_train) # Forward pass
            loss = criterion(reconstructed_x, x_train) # Compare to original
            
            loss.backward()                       # Calculate new gradients
            optimizer.step()                      # Update the weights
            
            # Print progress every 5 epochs
            if (epoch + 1) % 5 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
        print("Training complete!")
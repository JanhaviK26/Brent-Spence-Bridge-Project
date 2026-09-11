import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from datetime import datetime
import random

# Set random seeds for reproducibility
RANDOM_SEED = 42

def set_seed(seed=RANDOM_SEED):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


FF_TRAINING_THRESHOLD_SIGMA = 15.0
# mean + 15σ with 99.995th percentile floor.
FF_TRAINING_THRESHOLD_PERCENTILE = 99.995


def compute_feedforward_training_threshold(mse: np.ndarray) -> float:
    """
    Baseline threshold from feedforward training reconstruction MSE.

    max(99.995th percentile, mean + 15*std)
    """
    if len(mse) == 0:
        return 0.0001
    mean_mse = float(np.mean(mse))
    std_mse = float(np.std(mse))
    threshold = max(
        float(np.percentile(mse, FF_TRAINING_THRESHOLD_PERCENTILE)),
        mean_mse + FF_TRAINING_THRESHOLD_SIGMA * std_mse,
    )
    if threshold <= 0:
        threshold = max(mean_mse, 0.0001)
    return float(threshold)


def ff_block_count(n_points: int, sequence_length: int) -> int:
    """Number of complete non-overlapping strain blocks."""
    return int(n_points) // int(sequence_length)


def ff_align_to_block_ends(series, sequence_length: int, num_blocks: int):
    """Pick series values at the end of each non-overlapping block (1–5, 6–10, …)."""
    seq = int(sequence_length)
    n = min(int(num_blocks), ff_block_count(len(series), seq))
    return [series[(i + 1) * seq - 1] for i in range(n)]

def _tapered_layer_widths(input_dim, bottleneck_dim, num_layers, hidden_dim=None):
    """Build monotonic widths for num_layers linear maps (input -> bottleneck)."""
    num_layers = int(num_layers)
    if num_layers < 2:
        raise ValueError('num_layers must be >= 2')
    if hidden_dim is not None and num_layers == 2:
        return [int(input_dim), int(hidden_dim), int(bottleneck_dim)]

    widths = []
    for step in range(num_layers + 1):
        t = step / num_layers
        width = int(round(input_dim + (bottleneck_dim - input_dim) * t))
        widths.append(width)
    widths[0] = int(input_dim)
    widths[-1] = int(bottleneck_dim)
    for idx in range(1, len(widths)):
        if widths[idx] > widths[idx - 1]:
            widths[idx] = widths[idx - 1]
        widths[idx] = max(widths[idx], int(bottleneck_dim))
    return widths


def _build_mlp(widths, final_activation=None):
    layers = []
    for idx in range(len(widths) - 1):
        layers.append(nn.Linear(widths[idx], widths[idx + 1]))
        if idx < len(widths) - 2:
            layers.append(nn.ReLU())
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=2, hidden_dim=None, num_layers=2):
        super(Autoencoder, self).__init__()
        self.input_dim = input_dim
        self.bottleneck_dim = int(bottleneck_dim)
        self.num_layers = int(num_layers)
        if self.num_layers < 2:
            raise ValueError('num_layers must be >= 2')
        if self.bottleneck_dim >= input_dim:
            raise ValueError(
                f'bottleneck_dim ({self.bottleneck_dim}) must be smaller than input_dim ({input_dim})'
            )
        if hidden_dim is None:
            hidden_dim = max(4, self.bottleneck_dim * 2, (input_dim + 1) // 2)
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim < self.bottleneck_dim:
            self.hidden_dim = self.bottleneck_dim * 2

        enc_widths = _tapered_layer_widths(
            input_dim, self.bottleneck_dim, self.num_layers, hidden_dim=self.hidden_dim
        )
        dec_widths = list(reversed(enc_widths))
        self.encoder = _build_mlp(enc_widths)
        self.decoder = _build_mlp(dec_widths, final_activation=nn.Sigmoid())

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

class StrainAutoencoder:
    def __init__(
        self,
        input_dim=5,
        seed=RANDOM_SEED,
        bottleneck_dim=2,
        hidden_dim=None,
        num_layers=2,
    ):
        # Set random seed for reproducibility
        set_seed(seed)
        self.input_dim = input_dim
        self.bottleneck_dim = int(bottleneck_dim)
        self.hidden_dim = hidden_dim
        self.num_layers = int(num_layers)
        self.scaler = MinMaxScaler()
        self.threshold = None
        self.model = Autoencoder(
            input_dim,
            bottleneck_dim=self.bottleneck_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def prepare_sequences(self, strain_data, temperature_data=None, sequence_length=5):
        """
        Prepare non-overlapping strain blocks for feedforward input.

        Blocks: [1st–5th], [6th–10th], [11th–15th], … (partial tail dropped).
        temperature_data is accepted for API compatibility but not used.
        """
        sequences = []
        seq_len = int(sequence_length)
        for start in range(0, len(strain_data), seq_len):
            end = start + seq_len
            if end > len(strain_data):
                break
            sequences.append(list(strain_data[start:end]))
        return np.array(sequences)
    
    def fit(self, strain_data, temperature_data, epochs=80, batch_size=32, validation_split=0.1, sequence_length=5):
        """
        Fit autoencoder on strain windows (temperature ignored for feedforward).

        Args:
            strain_data: List/array of strain values
            temperature_data: Ignored (kept for call-site compatibility with LSTM pipelines)
            sequence_length: Number of consecutive strain samples per window; input_dim = sequence_length.
        """
        # Prepare sequences with strain and temperature
        sequences = self.prepare_sequences(strain_data, temperature_data, sequence_length=sequence_length)
        
        # Scale the data
        sequences_reshaped = sequences.reshape(-1, self.input_dim)
        sequences_scaled = self.scaler.fit_transform(sequences_reshaped)
        sequences_scaled = sequences_scaled.reshape(sequences.shape)
        
        # Convert to PyTorch tensors
        sequences_tensor = torch.FloatTensor(sequences_scaled).to(self.device)
        
        # Create optimizer
        optimizer = optim.Adam(self.model.parameters())
        criterion = nn.MSELoss()
        
        # Train the autoencoder
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(sequences_tensor)
            loss = criterion(outputs, sequences_tensor)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
        
        # Calculate reconstruction error distribution
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(sequences_tensor)
            mse = torch.mean(torch.pow(sequences_tensor - reconstructed, 2), dim=1)
            mse = mse.cpu().numpy()
        
        # Baseline threshold from feedforward training MSE
        mean_mse = np.mean(mse)
        std_mse = np.std(mse)
        max_mse = np.max(mse)
        self.threshold = compute_feedforward_training_threshold(mse)
        training_anomalies = int(np.sum(mse > self.threshold))
        training_anomaly_rate = training_anomalies / len(mse) if len(mse) > 0 else 0

        print(
            f'FF threshold calculation: mean={mean_mse:.6f}, std={std_mse:.6f}, '
            f'max={max_mse:.6f}, threshold={self.threshold:.6f} '
            f'(max(p{FF_TRAINING_THRESHOLD_PERCENTILE}, mean+{FF_TRAINING_THRESHOLD_SIGMA:.0f}*std)), '
            f'training_anomaly_rate={training_anomaly_rate:.4f} '
            f'({training_anomalies}/{len(mse)} points)'
        )
        
        return {'loss': loss.item(), 'threshold': float(self.threshold)}

    def continue_fit(
        self,
        strain_data,
        temperature_data,
        epochs=10,
        batch_size=64,
        sequence_length=5,
        refit_scaler=False,
    ):
        """Fine-tune existing weights (no random re-init). Uses transform unless refit_scaler."""
        sequences = self.prepare_sequences(
            strain_data, temperature_data, sequence_length=sequence_length,
        )
        if len(sequences) == 0:
            raise ValueError('No sequences for continue_fit')

        sequences_reshaped = sequences.reshape(-1, self.input_dim)
        if refit_scaler:
            sequences_scaled = self.scaler.fit_transform(sequences_reshaped)
        else:
            sequences_scaled = self.scaler.transform(sequences_reshaped)
        sequences_scaled = sequences_scaled.reshape(sequences.shape)

        sequences_tensor = torch.FloatTensor(sequences_scaled).to(self.device)
        optimizer = optim.Adam(self.model.parameters())
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(sequences_tensor)
            loss = criterion(outputs, sequences_tensor)
            loss.backward()
            optimizer.step()

        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(sequences_tensor)
            mse = torch.mean(torch.pow(sequences_tensor - reconstructed, 2), dim=1)
            mse = mse.cpu().numpy()

        self.threshold = compute_feedforward_training_threshold(mse)
        return {'loss': float(loss.item()), 'threshold': float(self.threshold)}

    def detect_anomalies(self, strain_data, temperature_data, timestamps=None, sequence_length=5):
        """
        Detect anomalies using strain windows (temperature ignored for feedforward).

        Args:
            strain_data: List/array of strain values
            temperature_data: Ignored (kept for call-site compatibility)
            timestamps: Optional timestamps for anomaly dates
            sequence_length: Must match fit(); input_dim = sequence_length.
        """
        # Prepare sequences with strain and temperature
        sequences = self.prepare_sequences(strain_data, temperature_data, sequence_length=sequence_length)
        
        # Scale the data
        sequences_reshaped = sequences.reshape(-1, self.input_dim)
        sequences_scaled = self.scaler.transform(sequences_reshaped)
        sequences_scaled = sequences_scaled.reshape(sequences.shape)
        
        # Convert to PyTorch tensor
        sequences_tensor = torch.FloatTensor(sequences_scaled).to(self.device)
        
        # Get reconstructions
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(sequences_tensor)
            mse = torch.mean(torch.pow(sequences_tensor - reconstructed, 2), dim=1)
            mse = mse.cpu().numpy()
        
        # Detect anomalies
        anomalies = mse > self.threshold
        
        # Only return days with unusual patterns
        anomaly_dates = []
        if timestamps is not None:
            block_timestamps = ff_align_to_block_ends(
                timestamps, sequence_length, len(anomalies),
            )
            for i, is_anomaly in enumerate(anomalies):
                if is_anomaly and i < len(block_timestamps):
                    ts = block_timestamps[i]
                    if isinstance(ts, (int, float)):
                        ts = datetime.fromtimestamp(ts)
                    anomaly_dates.append(ts.strftime('%Y-%m-%d'))
        
        # Return only the days with unusual patterns
        return {
            'anomaly_dates': sorted(list(set(anomaly_dates))),
            'total_anomaly_days': len(set(anomaly_dates))
        } 
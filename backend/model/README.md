# ML Models for Anomaly Detection

This folder contains three machine learning models for strain sensor anomaly detection:

## Models Available

### 1. **Autoencoder** (`autoencoder.py`) - Default
- **Type**: Feedforward Neural Network Autoencoder
- **Features**: Strain + Temperature (multivariate)
- **Sequence Length**: 5 timesteps
- **Architecture**: 2-layer encoder → bottleneck → 2-layer decoder
- **Use Case**: Baseline model, fast training

### 2. **LSTM Autoencoder** (`lstm_autoencoder.py`) - Recommended
- **Type**: LSTM-based Autoencoder
- **Features**: Strain + Temperature (multivariate)
- **Sequence Length**: 10 timesteps (longer temporal patterns)
- **Architecture**: LSTM encoder → LSTM decoder
- **Use Case**: Better temporal pattern learning, handles long-term dependencies
- **Advantages**: 
  - Learns temporal relationships better than feedforward
  - Handles sequences more naturally
  - Better for time-series data

### 3. **Isolation Forest** (`isolation_forest.py`)
- **Type**: Ensemble-based Anomaly Detection
- **Features**: Strain + Temperature (multivariate)
- **Sequence Length**: 5 timesteps
- **Architecture**: Random forest of isolation trees
- **Use Case**: Fast anomaly detection, good for outliers
- **Advantages**:
  - Designed specifically for anomaly detection
  - Fast training and inference
  - Handles multivariate data well
  - No need for labeled anomalies

## Usage

### API Endpoint

All models are accessed through the same endpoint with a query parameter:

```
GET /api/mom?model_type={model_type}
```

**Parameters:**
- `model_type`: 
  - `autoencoder` (default) - Uses feedforward autoencoder
  - `lstm` - Uses LSTM autoencoder
  - `isolation_forest` - Uses Isolation Forest

### Examples

```bash
# Use default autoencoder
curl http://localhost:3001/api/mom

# Use LSTM autoencoder
curl http://localhost:3001/api/mom?model_type=lstm

# Use Isolation Forest
curl http://localhost:3001/api/mom?model_type=isolation_forest
```

## Model Comparison

| Feature | Autoencoder | LSTM Autoencoder | Isolation Forest |
|---------|------------|------------------|------------------|
| Training Speed | Fast | Medium | Fast |
| Temporal Learning | Limited | Excellent | Limited |
| Anomaly Detection | Good | Excellent | Excellent |
| Temperature Awareness | Yes | Yes | Yes |
| Baseline Calibration | Yes | Yes | Yes |
| Sequence Length | 5 | 10 | 5 |
| Interpretability | Medium | Medium | Low |

## Recommendations

1. **For Better Temporal Patterns**: Use `lstm` model
   - Better at learning long-term dependencies
   - Handles temperature-strain relationships over time

2. **For Fast Detection**: Use `isolation_forest` model
   - Fastest training and inference
   - Good for real-time monitoring

3. **For Baseline/Comparison**: Use `autoencoder` model (default)
   - Simple and fast
   - Good starting point

## Implementation Details

All models:
- Support baseline calibration (zeroing)
- Include temperature as a feature
- Train individually per sensor (no cross-sensor mixing)
- Use the same threshold calculation approach
- Return compatible results format

## Files

- `autoencoder.py` - Original feedforward autoencoder
- `lstm_autoencoder.py` - LSTM-based autoencoder
- `isolation_forest.py` - Isolation Forest model
- `ml.py` - Additional ML utilities

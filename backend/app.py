from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
import os
import sys
import re
import subprocess
import threading
from functools import wraps
import pandas as pd

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from etl.data_paths import (
    list_analysis_datasets,
    load_analysis_dataframe,
    resolve_record_column,
)
from etl.column_mapping import normalize_logger_dataframe
from etl.pier_data_paths import pier_strain_slot_count, resolve_pier_csv_path
from etl.pier_plot_loader import load_plot_data_from_csv
import mysql.connector
from datetime import datetime, timedelta, timezone
import logging
from utils.db import get_db_connection
import json
import torch
import random
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from model.ml import train_and_predict
from model.autoencoder import StrainAutoencoder, ff_feature_dim, set_seed, ff_align_to_block_ends
from model.lstm_autoencoder import LSTM_SEQUENCE_OVERLAP, StrainLSTMAutoencoder, lstm_pick_window_end_values, lstm_window_end_indices
try:
    from analysis.b27_regime_service import list_b27_strain_sensors, run_b27_regime_adaptation
    from analysis.b27_regime_jobs import get_regime_job, start_regime_job
    from analysis.b27_regime_rolling_jobs import (
        RollingJobBusy,
        get_rolling_regime_job,
        start_rolling_regime_job,
    )
    from analysis.b27_regime_rolling_service import run_b27_regime_rolling
except ImportError:
    list_b27_strain_sensors = None
    run_b27_regime_adaptation = None
    get_regime_job = None
    start_regime_job = None
    RollingJobBusy = Exception
    get_rolling_regime_job = None
    start_rolling_regime_job = None
    run_b27_regime_rolling = None

# Set random seed for reproducibility
RANDOM_SEED = 42
set_seed(RANDOM_SEED)

app = Flask(__name__)
CORS(app)


@app.before_request
def _hide_regime_when_missing():
    if list_b27_strain_sensors is None and request.path.startswith('/b27-regime'):
        return jsonify({'error': 'Regime analysis is not part of this deployment.'}), 404

try:
    from triage.agent import ensure_retriever_server
    ensure_retriever_server()
except Exception as exc:
    logging.getLogger(__name__).warning('retriever server not started: %s', exc)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize autoencoder models
strain_autoencoders = {}
# Values treated as invalid sensor codes in training data.
INVALID_TRAINING_VALUES = {-9999.0, -99999.0}

# Custom JSON encoder to handle datetime objects
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.strftime('%Y-%m-%d %H:%M:%S.%f')
        return super().default(obj)

app.json_encoder = CustomJSONEncoder

def parse_timestamp(ts_str):
    try:
        # First try parsing as complete datetime with pandas (handles MM/DD/YY HH:MM format)
        try:
            # Use pandas to_datetime which handles various formats including MM/DD/YY HH:MM
            parsed_dt = pd.to_datetime(ts_str, infer_datetime_format=True)
            logger.info(f"Successfully parsed timestamp: {ts_str} -> {parsed_dt}")
            return parsed_dt
        except Exception as e:
            logger.warning(f"Pandas parsing failed for {ts_str}: {str(e)}")
            pass

        # Handle MM:SS.f format (fallback for time-only data)
        if ':' in ts_str and '.' in ts_str:
            try:
                parts = ts_str.split(':')
                if len(parts) == 2:  # MM:SS.f format
                    minutes, seconds = parts
                    total_seconds = int(minutes) * 60 + float(seconds)
                elif len(parts) == 3:  # HH:MM:SS format
                    hours, minutes, seconds = parts
                    total_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
                
                # Use current date as reference for time-only data
                base_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
                return base_date + timedelta(seconds=total_seconds)
            except Exception as e:
                logger.warning(f"Failed to parse time-only timestamp {ts_str}: {str(e)}")
                pass

        # If all parsing attempts fail, return None
        logger.warning(f"Could not parse timestamp: {ts_str}")
        return None
    except Exception as e:
        logger.error(f"Error parsing timestamp {ts_str}: {str(e)}")
        return None

def clear_tables():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Clear both tables (only if they exist)
        try:
            cursor.execute("DELETE FROM status_data")
        except mysql.connector.Error as e:
            if e.errno != 1146:  # Table doesn't exist error
                raise
            logger.info("status_data table doesn't exist, skipping clear")
        
        try:
            cursor.execute("DELETE FROM strain_data")
        except mysql.connector.Error as e:
            if e.errno != 1146:  # Table doesn't exist error
                raise
            logger.info("strain_data table doesn't exist, skipping clear")
        
        conn.commit()
        cursor.close()
        conn.close()
        logger.info("Successfully cleared all tables")
    except Exception as e:
        logger.error(f"Error clearing tables: {str(e)}")
        raise

@app.route('/')
def home():
    return jsonify({"message": "Server is running"})

@app.route('/piers', methods=['GET'])
def get_piers():
    """Return list of available piers"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SHOW TABLES")
        tables = [table[0] for table in cursor.fetchall()]
        cursor.close()
        conn.close()
        
        # Extract pier numbers from table names
        piers = set()
        for table in tables:
            if table.startswith('pier') and '_' in table:
                pier_num = table.split('_')[0].replace('pier', '')
                if pier_num.isdigit():
                    piers.add(int(pier_num))
        
        return jsonify({'piers': sorted(list(piers))})
    except Exception as e:
        logger.error(f"Error getting piers: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/columns', methods=['POST'])
def get_columns():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'File must be a CSV'}), 400
        
        # Save file temporarily
        file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads', file.filename)
        file.save(file_path)
        
        try:
            # Read CSV columns
            df = pd.read_csv(file_path)
            columns = list(df.columns)
            os.remove(file_path)  # Clean up
            return jsonify({'columns': columns})
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({'error': f'Failed to read CSV columns: {str(e)}'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/verify-data', methods=['GET'])
def verify_data():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Check status data
        cursor.execute("SELECT COUNT(*) as count FROM status_data")
        status_count = cursor.fetchone()['count']
        
        # Check strain data
        cursor.execute("SELECT strain_type, COUNT(*) as count FROM strain_data GROUP BY strain_type")
        strain_counts = cursor.fetchall()
        
        # Get sample data
        cursor.execute("SELECT * FROM strain_data LIMIT 5")
        sample_strain = cursor.fetchall()
        
        cursor.execute("SELECT * FROM status_data LIMIT 5")
        sample_status = cursor.fetchall()
        
        cursor.close()
        conn.close()
        
        # Convert datetime objects to strings
        for sample in sample_strain:
            if 'timestamp' in sample:
                sample['timestamp'] = sample['timestamp'].strftime('%Y-%m-%d %H:%M:%S.%f')
                
        for sample in sample_status:
            if 'timestamp' in sample:
                sample['timestamp'] = sample['timestamp'].strftime('%Y-%m-%d %H:%M:%S.%f')
        
        return jsonify({
            'status_data_count': status_count,
            'strain_data_counts': strain_counts,
            'sample_strain_data': sample_strain,
            'sample_status_data': sample_status
        })
        
    except Exception as e:
        logger.error(f"Error verifying data: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Lightweight health check for reverse proxies (Apache/nginx)."""
    datasets = []
    try:
        datasets = list_analysis_datasets(_BACKEND_DIR)
    except Exception as exc:
        logger.warning(f'Health check could not list datasets: {exc}')
    return jsonify({
        'status': 'ok',
        'service': 'brent-backend',
        'datasets_available': len(datasets),
    })


CONTACT_TO_EMAIL = os.environ.get('CONTACT_TO_EMAIL', 'brentspenceucii@gmail.com')


def _ensure_contact_messages_table(cursor):
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS contact_messages (
            id INT AUTO_INCREMENT PRIMARY KEY,
            first_name VARCHAR(100),
            last_name VARCHAR(100),
            email VARCHAR(255),
            subject VARCHAR(255),
            message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def _save_contact_message(first_name, last_name, reply_email, subject, message):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        _ensure_contact_messages_table(cursor)
        cursor.execute(
            """
            INSERT INTO contact_messages (first_name, last_name, email, subject, message)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (first_name, last_name, reply_email, subject, message),
        )
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def _send_contact_email(first_name, last_name, reply_email, subject, message):
    """Send contact email via host mail relay (Docker DNS often cannot reach SMTP)."""
    import urllib.error
    import urllib.request

    payload = json.dumps({
        'firstName': first_name,
        'lastName': last_name,
        'email': reply_email,
        'subject': subject,
        'message': message,
    }).encode('utf-8')

    # Prefer explicit relay URL, else Docker bridge gateway, else localhost
    relay_urls = []
    if os.environ.get('CONTACT_MAIL_RELAY_URL'):
        relay_urls.append(os.environ['CONTACT_MAIL_RELAY_URL'].rstrip('/') + '/send')
    relay_urls.extend([
        'http://172.18.0.1:5055/send',
        'http://host.docker.internal:5055/send',
        'http://127.0.0.1:5055/send',
    ])

    last_error = None
    for url in relay_urls:
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                result = json.loads(resp.read().decode('utf-8'))
            if result.get('success'):
                return result.get('method') or 'relay'
            last_error = RuntimeError(result.get('error') or 'relay rejected message')
        except Exception as exc:
            last_error = exc
            continue

    # Optional direct SMTP if password set and DNS works in container
    smtp_password = os.environ.get('CONTACT_SMTP_PASSWORD', '').strip()
    if smtp_password:
        import smtplib
        from email.mime.text import MIMEText
        from email.mime.multipart import MIMEMultipart

        smtp_user = os.environ.get('CONTACT_SMTP_USER', CONTACT_TO_EMAIL)
        smtp_host = os.environ.get('CONTACT_SMTP_HOST', 'smtp.gmail.com')
        smtp_port = int(os.environ.get('CONTACT_SMTP_PORT', '587'))
        full_name = f'{first_name} {last_name}'.strip()
        body = (
            f'New message from the Brent Spence Bridge Contact Us form\n\n'
            f'Name: {full_name}\n'
            f'Email: {reply_email}\n'
            f'Subject: {subject}\n\n'
            f'Message:\n{message}\n'
        )
        msg = MIMEMultipart()
        msg['From'] = smtp_user
        msg['To'] = CONTACT_TO_EMAIL
        msg['Subject'] = f'[Brent Spence Contact] {subject}'
        msg['Reply-To'] = reply_email
        msg.attach(MIMEText(body, 'plain'))
        with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(smtp_user, [CONTACT_TO_EMAIL], msg.as_string())
        return 'smtp'

    if last_error:
        raise last_error
    raise RuntimeError('No mail relay available')


@app.route('/contact', methods=['POST'])
def contact():
    """Receive Contact Us form: store in DB and email when possible."""
    try:
        data = request.get_json(silent=True) or {}
        first_name = (data.get('firstName') or '').strip()
        last_name = (data.get('lastName') or '').strip()
        reply_email = (data.get('email') or '').strip()
        subject = (data.get('subject') or '').strip()
        message = (data.get('message') or '').strip()

        if not first_name or not reply_email or not subject or not message:
            return jsonify({'error': 'First name, email, subject, and message are required.'}), 400
        if '@' not in reply_email or '.' not in reply_email.split('@')[-1]:
            return jsonify({'error': 'Please enter a valid email address.'}), 400
        if len(message) > 5000 or len(subject) > 200:
            return jsonify({'error': 'Message or subject is too long.'}), 400

        _save_contact_message(first_name, last_name, reply_email, subject, message)

        emailed = False
        mail_error = None
        try:
            method = _send_contact_email(first_name, last_name, reply_email, subject, message)
            emailed = bool(method)
            if method:
                logger.info(f'Contact message emailed via {method} to {CONTACT_TO_EMAIL}')
        except Exception as mail_err:
            mail_error = str(mail_err)
            logger.warning(f'Contact email send failed: {mail_err}')

        if emailed:
            return jsonify({
                'success': True,
                'emailed': True,
                'to': CONTACT_TO_EMAIL,
                'message': f'Your message was sent to {CONTACT_TO_EMAIL}.',
            })

        activation = mail_error and ('activat' in mail_error.lower())
        if activation:
            return jsonify({
                'success': False,
                'emailed': False,
                'activation_required': True,
                'error': (
                    'Email delivery is not activated yet. Open Gmail for brentspenceucii@gmail.com '
                    '(check Spam), find the message from FormSubmit, click “Activate Form”, '
                    'then submit the contact form again.'
                ),
            }), 502

        return jsonify({
            'success': False,
            'emailed': False,
            'error': mail_error or (
                f'Could not send email to {CONTACT_TO_EMAIL}. Message was saved; please try again later.'
            ),
        }), 502
    except Exception as e:
        logger.error(f'Contact form failed: {e}')
        return jsonify({
            'error': 'Could not submit your message. Please email brentspenceucii@gmail.com directly.',
        }), 500


@app.route('/analysis-files', methods=['GET'])
def analysis_files():
    """List available analysis CSV sources (B27, dataaaa1, etc.)."""
    datasets = list_analysis_datasets(_BACKEND_DIR)
    return jsonify({
        'files': [
            {
                'id': ds['id'],
                'label': ds['label'],
                'filename': ds['filename'],
                'format': ds['format'],
            }
            for ds in datasets
        ],
        'default': datasets[0]['id'] if datasets else None,
    })


def _score_stats(scores):
    if not scores:
        return {'count': 0, 'mean': None, 'std': None, 'min': None, 'max': None}
    arr = np.array(scores, dtype=float)
    return {
        'count': int(arr.size),
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
    }


def _rate_from_flags(flags):
    if not flags:
        return 0.0
    return float(sum(1 for flag in flags if flag) / len(flags))


def _lstm_reconstructed_strain_series(model, sequences_tensor, reconstructed_tensor, strain_scaler):
    """Last-timestep strain from LSTM reconstruction, inverse-transformed to raw units."""
    recon_np = reconstructed_tensor.cpu().numpy()
    flat = recon_np.reshape(-1, recon_np.shape[-1])
    unscaled_pairs = model.scaler.inverse_transform(flat).reshape(recon_np.shape)
    last_strain_scaled = unscaled_pairs[:, -1, 0]
    return strain_scaler.inverse_transform(
        np.array(last_strain_scaled, dtype=float).reshape(-1, 1)
    ).reshape(-1)


def _run_global_80_20_model(
    model_type,
    train_strain_scaled,
    train_temp_scaled,
    test_strain_scaled,
    test_temp_scaled,
    test_strain,
    test_temp,
    test_records,
    test_timestamps,
    record_numbers,
    timestamps,
    split_idx,
    train_strain,
    baseline,
    threshold_scale,
    sequence_length,
    strain_scaler,
    bottleneck_dim=2,
    hidden_dim=None,
    num_layers=2,
    lstm_hidden_dim=8,
):
    """Train/score feedforward or LSTM autoencoder on 80/20 global split; same response shape."""
    sequence_length = int(sequence_length)
    model_type = str(model_type).strip().lower()

    if model_type == 'lstm':
        set_seed(RANDOM_SEED)
        model = StrainLSTMAutoencoder(seed=RANDOM_SEED, hidden_dim=int(lstm_hidden_dim))
        training_result = model.fit(
            train_strain_scaled,
            train_temp_scaled,
            epochs=40,
            batch_size=128,
            sequence_length=sequence_length,
        )
        train_sequences = model.prepare_sequences(
            train_strain_scaled, train_temp_scaled, sequence_length=sequence_length
        )
        test_sequences = model.prepare_sequences(
            test_strain_scaled, test_temp_scaled, sequence_length=sequence_length
        )
        if len(test_sequences) == 0:
            raise ValueError('No test sequences generated for LSTM scoring')

        train_sequences_reshaped = train_sequences.reshape(-1, train_sequences.shape[-1])
        train_sequences_scaled = model.scaler.transform(train_sequences_reshaped)
        train_sequences_scaled = train_sequences_scaled.reshape(train_sequences.shape)
        train_sequences_tensor = torch.FloatTensor(train_sequences_scaled).to(model.device)

        test_sequences_reshaped = test_sequences.reshape(-1, test_sequences.shape[-1])
        test_sequences_scaled = model.scaler.transform(test_sequences_reshaped)
        test_sequences_scaled = test_sequences_scaled.reshape(test_sequences.shape)
        test_sequences_tensor = torch.FloatTensor(test_sequences_scaled).to(model.device)

        model.model.eval()
        with torch.no_grad():
            reconstructed_train = model.model(train_sequences_tensor)
            train_mse = torch.mean(
                torch.pow(train_sequences_tensor - reconstructed_train, 2), dim=(1, 2)
            )
            train_mse_scores = train_mse.cpu().numpy()
            reconstructed = model.model(test_sequences_tensor)
            mse = torch.mean(
                torch.pow(test_sequences_tensor - reconstructed, 2), dim=(1, 2)
            )
            mse_scores = mse.cpu().numpy()

        first_train_window_first_element_recon_error = None
        first_train_window_mean_mse = float(train_mse_scores[0]) if len(train_mse_scores) > 0 else None
        first_window_mean_mse = float(mse_scores[0]) if len(mse_scores) > 0 else None
        first_window_first_element_recon_error = None

        reconstructed_test_strain = _lstm_reconstructed_strain_series(
            model, test_sequences_tensor, reconstructed, strain_scaler
        )
        reconstructed_train_strain = _lstm_reconstructed_strain_series(
            model, train_sequences_tensor, reconstructed_train, strain_scaler
        )
    else:
        set_seed(RANDOM_SEED)
        model = StrainAutoencoder(
            input_dim=ff_feature_dim(sequence_length),
            bottleneck_dim=int(bottleneck_dim),
            hidden_dim=hidden_dim,
            num_layers=int(num_layers),
        )
        training_result = model.fit(
            train_strain_scaled,
            train_temp_scaled,
            epochs=150,
            batch_size=128,
            sequence_length=sequence_length,
        )
        train_sequences = model.prepare_sequences(
            train_strain_scaled, train_temp_scaled, sequence_length=sequence_length
        )
        train_sequences_reshaped = train_sequences.reshape(-1, model.input_dim)
        train_sequences_scaled = model.scaler.transform(train_sequences_reshaped)
        train_sequences_scaled = train_sequences_scaled.reshape(train_sequences.shape)
        train_sequences_tensor = torch.FloatTensor(train_sequences_scaled).to(model.device)

        test_sequences = model.prepare_sequences(
            test_strain_scaled, test_temp_scaled, sequence_length=sequence_length
        )
        if len(test_sequences) == 0:
            raise ValueError('No test sequences generated for autoencoder scoring')
        test_sequences_reshaped = test_sequences.reshape(-1, model.input_dim)
        test_sequences_scaled = model.scaler.transform(test_sequences_reshaped)
        test_sequences_scaled = test_sequences_scaled.reshape(test_sequences.shape)
        test_sequences_tensor = torch.FloatTensor(test_sequences_scaled).to(model.device)

        model.model.eval()
        with torch.no_grad():
            reconstructed_train = model.model(train_sequences_tensor)
            train_mse = torch.mean(
                torch.pow(train_sequences_tensor - reconstructed_train, 2), dim=1
            )
            train_mse_scores = train_mse.cpu().numpy()
            reconstructed = model.model(test_sequences_tensor)
            mse = torch.mean(
                torch.pow(test_sequences_tensor - reconstructed, 2), dim=1
            )
            mse_scores = mse.cpu().numpy()

        first_train_window_first_element_recon_error = None
        first_train_window_mean_mse = None
        if len(train_mse_scores) > 0:
            first_train_window_mean_mse = float(train_mse_scores[0])
            try:
                first_train_input = train_sequences_tensor[0, 0].item()
                first_train_recon = reconstructed_train[0, 0].item()
                first_train_window_first_element_recon_error = float(
                    (first_train_input - first_train_recon) ** 2
                )
            except Exception:
                first_train_window_first_element_recon_error = None

        first_window_first_element_recon_error = None
        first_window_mean_mse = None
        if len(mse_scores) > 0:
            first_window_mean_mse = float(mse_scores[0])
            try:
                first_input = test_sequences_tensor[0, 0].item()
                first_recon = reconstructed[0, 0].item()
                first_window_first_element_recon_error = float(
                    (first_input - first_recon) ** 2
                )
            except Exception:
                first_window_first_element_recon_error = None

        reconstructed_test_np = reconstructed.cpu().numpy()
        reconstructed_test_flat = reconstructed_test_np.reshape(-1, model.input_dim)
        reconstructed_test_unscaled = model.scaler.inverse_transform(
            reconstructed_test_flat
        ).reshape(reconstructed_test_np.shape)
        reconstructed_test_strain_scaled = reconstructed_test_unscaled[:, sequence_length - 1]
        reconstructed_test_strain = strain_scaler.inverse_transform(
            np.array(reconstructed_test_strain_scaled, dtype=float).reshape(-1, 1)
        ).reshape(-1)

        reconstructed_train_np = reconstructed_train.cpu().numpy()
        reconstructed_train_flat = reconstructed_train_np.reshape(-1, model.input_dim)
        reconstructed_train_unscaled = model.scaler.inverse_transform(
            reconstructed_train_flat
        ).reshape(reconstructed_train_np.shape)
        reconstructed_train_strain_scaled = reconstructed_train_unscaled[:, sequence_length - 1]
        reconstructed_train_strain = strain_scaler.inverse_transform(
            np.array(reconstructed_train_strain_scaled, dtype=float).reshape(-1, 1)
        ).reshape(-1)

    train_timestamps = timestamps[:split_idx]
    if model_type == 'lstm':
        aligned_test_records = lstm_pick_window_end_values(test_records, sequence_length)
        aligned_test_timestamps = lstm_pick_window_end_values(test_timestamps, sequence_length)
        aligned_test_strain_raw = lstm_pick_window_end_values(test_strain, sequence_length)
        aligned_test_temp = lstm_pick_window_end_values(test_temp, sequence_length)
        aligned_train_timestamps = lstm_pick_window_end_values(train_timestamps, sequence_length)
        aligned_train_strain_raw = lstm_pick_window_end_values(train_strain, sequence_length)
    else:
        aligned_test_records = ff_align_to_block_ends(
            test_records, sequence_length, len(mse_scores),
        )
        aligned_test_timestamps = ff_align_to_block_ends(
            test_timestamps, sequence_length, len(mse_scores),
        )
        aligned_test_strain_raw = ff_align_to_block_ends(
            test_strain, sequence_length, len(mse_scores),
        )
        aligned_test_temp = ff_align_to_block_ends(
            test_temp, sequence_length, len(mse_scores),
        )
        aligned_train_timestamps = ff_align_to_block_ends(
            train_timestamps, sequence_length, len(train_mse_scores),
        )
        aligned_train_strain_raw = ff_align_to_block_ends(
            train_strain, sequence_length, len(train_mse_scores),
        )

    # Fair Feedforward vs LSTM comparison: use each model's fit() threshold only.
    # (LSTM may apply its 2% train-rate fallback inside fit(); feedforward uses its own fit() rule.)
    base_threshold = float(model.threshold)
    scaled_threshold = base_threshold
    critical_threshold = base_threshold
    train_is_anomaly = [bool(score > base_threshold) for score in train_mse_scores]
    is_anomaly_raw = [bool(score > base_threshold) for score in mse_scores]
    is_alert_warning = list(is_anomaly_raw)
    is_alert_critical = list(is_anomaly_raw)
    persistence_n = 7
    persistence_k = 4
    is_anomaly_persistent = []
    for idx in range(len(is_alert_warning)):
        start_idx = max(0, idx - persistence_n + 1)
        recent_window = is_alert_warning[start_idx:idx + 1]
        is_anomaly_persistent.append(
            sum(1 for flag in recent_window if flag) >= persistence_k
        )
    is_anomaly = is_anomaly_raw
    anomaly_points = []
    anomaly_points_persistent = []
    for idx, score in enumerate(mse_scores):
        if not is_anomaly[idx]:
            continue
        raw_value = float(aligned_test_strain_raw[idx])
        anomaly_points.append({
            'timestamp': aligned_test_timestamps[idx],
            'record_no': float(aligned_test_records[idx]),
            'strain_value': raw_value,
            'zeroed_strain_value': float(raw_value - baseline),
            'temperature': float(aligned_test_temp[idx]),
            'mse_score': float(score),
            'threshold_used': float(base_threshold),
        })
        if is_anomaly_persistent[idx]:
            anomaly_points_persistent.append({
                'timestamp': aligned_test_timestamps[idx],
                'record_no': float(aligned_test_records[idx]),
                'strain_value': raw_value,
                'zeroed_strain_value': float(raw_value - baseline),
                'temperature': float(aligned_test_temp[idx]),
                'mse_score': float(score),
                'threshold_used': float(base_threshold),
            })

    exact_anomaly_points = []
    run_start = None
    for idx, flag in enumerate(is_anomaly):
        if flag and run_start is None:
            run_start = idx
        if (not flag or idx == len(is_anomaly) - 1) and run_start is not None:
            run_end = idx if flag and idx == len(is_anomaly) - 1 else idx - 1
            if run_end >= run_start:
                peak_idx = max(
                    range(run_start, run_end + 1),
                    key=lambda j: float(mse_scores[j]),
                )
                peak_raw = float(aligned_test_strain_raw[peak_idx])
                exact_anomaly_points.append({
                    'timestamp': aligned_test_timestamps[peak_idx],
                    'record_no': float(aligned_test_records[peak_idx]),
                    'strain_value': peak_raw,
                    'zeroed_strain_value': float(peak_raw - baseline),
                    'temperature': float(aligned_test_temp[peak_idx]),
                    'mse_score': float(mse_scores[peak_idx]),
                    'threshold_used': float(base_threshold),
                    'cause': 'max_mse_in_run',
                    'run_start_index': int(run_start),
                    'run_end_index': int(run_end),
                })
            run_start = None

    train_stats = _score_stats(train_mse_scores.tolist())
    test_stats = _score_stats(mse_scores.tolist())
    train_rate = _rate_from_flags(train_is_anomaly)
    test_rate = _rate_from_flags(is_anomaly)
    test_rate_persistent = _rate_from_flags(is_anomaly_persistent)
    warning_rate = _rate_from_flags(is_alert_warning)
    half = max(1, len(is_anomaly) // 2)
    first_half_rate = _rate_from_flags(is_anomaly[:half])
    second_half_rate = _rate_from_flags(is_anomaly[half:])
    top_anomalies = sorted(
        anomaly_points,
        key=lambda p: p['mse_score'],
        reverse=True,
    )[:10]

    return {
        'status': 'ok',
        'reason': None,
        'train_points': int(len(train_strain)),
        'test_points': int(len(test_strain)),
        'threshold': float(base_threshold),
        'base_threshold': float(base_threshold),
        'scaled_threshold': float(scaled_threshold),
        'critical_threshold': float(critical_threshold),
        'threshold_scale': float(threshold_scale),
        'anomaly_rule': 'model_training_threshold',
        'train_loss': float(training_result.get('loss', 0.0)),
        'train_scores': [float(v) for v in train_mse_scores.tolist()],
        'test_scores': [float(v) for v in mse_scores.tolist()],
        'first_train_window_first_element_recon_error': first_train_window_first_element_recon_error,
        'first_train_window_mean_mse': first_train_window_mean_mse,
        'first_window_first_element_recon_error': first_window_first_element_recon_error,
        'first_window_mean_mse': first_window_mean_mse,
        'adaptive_thresholds': [float(base_threshold) for _ in mse_scores.tolist()],
        'test_record_numbers': [float(v) for v in aligned_test_records],
        'test_timestamps': aligned_test_timestamps,
        'train_timestamps_aligned': aligned_train_timestamps,
        'test_reconstructed_strain': [float(v) for v in reconstructed_test_strain.tolist()],
        'test_original_strain_aligned': [float(v) for v in aligned_test_strain_raw],
        'train_reconstructed_strain': [float(v) for v in reconstructed_train_strain.tolist()],
        'train_original_strain_aligned': [float(v) for v in aligned_train_strain_raw],
        'is_anomaly': is_anomaly,
        'is_anomaly_raw': is_anomaly_raw,
        'is_anomaly_persistent': is_anomaly_persistent,
        'is_alert_warning': is_alert_warning,
        'is_alert_critical': is_alert_critical,
        'anomaly_points': anomaly_points,
        'anomaly_points_persistent': anomaly_points_persistent,
        'exact_anomaly_points': exact_anomaly_points,
        'top_anomalies': top_anomalies,
        'window_metrics': [],
        'evaluation': {
            'train_score_stats': train_stats,
            'test_score_stats': test_stats,
            'train_anomaly_rate': train_rate,
            'test_anomaly_rate': test_rate,
            'test_warning_rate': warning_rate,
            'test_anomaly_rate_persistent': test_rate_persistent,
            'test_anomaly_rate_first_half': first_half_rate,
            'test_anomaly_rate_second_half': second_half_rate,
            'test_anomaly_rate_delta': float(second_half_rate - first_half_rate),
            'persistence_n': int(persistence_n),
            'persistence_k': int(persistence_k),
            'separation_sigma': float(
                (test_stats['mean'] - train_stats['mean'])
                / max(train_stats['std'] or 0.0, 1e-12)
            )
            if train_stats['mean'] is not None and test_stats['mean'] is not None
            else None,
        },
        'split_index': int(split_idx),
        'mode': 'global',
        'model_type': model_type,
        'sequence_length': int(sequence_length),
        'bottleneck_dim': int(model.hidden_dim) if model_type == 'lstm' else int(model.bottleneck_dim),
        'hidden_dim': int(model.hidden_dim) if model_type == 'lstm' else int(model.model.hidden_dim),
        'num_layers': int(model.num_layers) if model_type != 'lstm' else None,
    }


# Model training runs inside the request. One job at a time keeps two visitors
# from fighting over the CPU; a waiting request gives up after this many seconds.
_TRAINING_SLOTS = threading.BoundedSemaphore(1)
_TRAINING_WAIT_S = 600
# Upper bounds on request parameters (the UI uses at most 48 / 8 / 4).
MAX_SEQUENCE_LENGTH = 96
MAX_BOTTLENECK_DIM = 64
MAX_HIDDEN_DIM = 256
MAX_NUM_LAYERS = 6


def one_training_at_a_time(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not _TRAINING_SLOTS.acquire(timeout=_TRAINING_WAIT_S):
            return jsonify({'error': 'The server is busy training another model. Try again in a few minutes.'}), 503
        try:
            return view(*args, **kwargs)
        finally:
            _TRAINING_SLOTS.release()
    return wrapper


@app.route('/dataaaa-analysis', methods=['GET'])
@one_training_at_a_time
def dataaaa_analysis():
    """Return strain/temperature series from a selected analysis CSV (B27 or legacy)."""
    try:
        base_dir = _BACKEND_DIR
        source_id = request.args.get('source') or request.args.get('file')

        df, csv_path, meta, load_error = load_analysis_dataframe(base_dir, source_id)
        if load_error:
            return jsonify({'error': load_error}), 404

        source_name = meta['filename'] if meta else os.path.basename(csv_path)
        source_id = meta['id'] if meta else source_id
        etl_format = meta.get('format', 'unknown') if meta else 'unknown'
        logger.info(f'Analysis source: {csv_path} (id={source_id}, format={etl_format})')

        record_col = resolve_record_column(df.columns) or ('Record no' if 'Record no' in df.columns else None)
        if record_col is None:
            return jsonify({
                'error': f'Record number column not found in {source_name}. Expected RECORD or Record no. Columns: {list(df.columns[:12])}'
            }), 400

        strain_cols = [col for col in df.columns if col.startswith('Strain(')]
        temp_cols = [col for col in df.columns if col.startswith('TT(')]

        if not strain_cols or not temp_cols:
            return jsonify({'error': f'Strain/Temperature columns not found in {source_name}'}), 400

        # Keep consistent ordering by sensor index.
        def sensor_idx(name):
            try:
                return int(name[name.find('(') + 1:name.find(')')])
            except Exception:
                return 9999

        strain_cols = sorted(strain_cols, key=sensor_idx)
        temp_cols = sorted(temp_cols, key=sensor_idx)
        temp_set = set(temp_cols)

        # Resolve timestamp column if present.
        timestamp_col = None
        for candidate in ['TIMESTAMP', 'Timestamp', 'timestamp', 'DateTime', 'datetime', 'Date', 'date']:
            if candidate in df.columns:
                timestamp_col = candidate
                break

        # Coerce numeric columns and parse timestamps.
        numeric_cols = [record_col] + strain_cols + temp_cols
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=[record_col]).copy()

        if timestamp_col is not None:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce', infer_datetime_format=True)
            df = df.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)
        else:
            # Synthetic timestamp fallback: map record number to seconds from Unix epoch.
            df = df.sort_values(record_col).reset_index(drop=True)
            df['__synthetic_timestamp__'] = pd.to_datetime(df[record_col], unit='s', origin='unix')
            timestamp_col = '__synthetic_timestamp__'

        analysis_mode = 'global'

        cutoff_date_str = request.args.get('cutoff_date')
        cutoff_dt = None
        if cutoff_date_str:
            cutoff_dt = pd.to_datetime(cutoff_date_str, errors='coerce')
            if pd.isna(cutoff_dt):
                return jsonify({'error': 'Invalid cutoff_date. Use a parseable date, e.g. 2024-06-03.'}), 400

        try:
            threshold_scale = float(request.args.get('threshold_scale', 1.30))
        except ValueError:
            return jsonify({'error': 'threshold_scale must be numeric.'}), 400
        if threshold_scale <= 0:
            return jsonify({'error': 'threshold_scale must be > 0.'}), 400

        model_type = str(request.args.get('model_type', 'autoencoder')).strip().lower()
        if model_type not in ('autoencoder', 'lstm'):
            return jsonify({'error': 'Invalid model_type. Use "autoencoder" or "lstm".'}), 400
        try:
            requested_sequence_length = int(request.args.get('sequence_length', 5))
        except ValueError:
            return jsonify({'error': 'sequence_length must be an integer.'}), 400
        if requested_sequence_length < 3 or requested_sequence_length > MAX_SEQUENCE_LENGTH:
            return jsonify({'error': f'sequence_length must be from 3 to {MAX_SEQUENCE_LENGTH}.'}), 400

        bottleneck_dim = 2
        hidden_dim = None
        num_layers = 2
        lstm_hidden_dim = 8
        if model_type == 'lstm':
            try:
                lstm_hidden_dim = int(request.args.get('bottleneck_dim', 8))
            except (TypeError, ValueError):
                return jsonify({'error': 'bottleneck_dim must be an integer.'}), 400
            if lstm_hidden_dim < 2 or lstm_hidden_dim > MAX_BOTTLENECK_DIM:
                return jsonify({'error': f'bottleneck_dim (LSTM hidden) must be from 2 to {MAX_BOTTLENECK_DIM}.'}), 400
        elif model_type == 'autoencoder':
            try:
                bottleneck_dim = int(request.args.get('bottleneck_dim', 2))
            except (TypeError, ValueError):
                return jsonify({'error': 'bottleneck_dim must be an integer.'}), 400
            if bottleneck_dim < 2 or bottleneck_dim > MAX_BOTTLENECK_DIM:
                return jsonify({'error': f'bottleneck_dim must be from 2 to {MAX_BOTTLENECK_DIM}.'}), 400
            hidden_dim_raw = request.args.get('hidden_dim')
            if hidden_dim_raw not in (None, ''):
                try:
                    hidden_dim = int(hidden_dim_raw)
                except ValueError:
                    return jsonify({'error': 'hidden_dim must be an integer.'}), 400
                if hidden_dim < bottleneck_dim or hidden_dim > MAX_HIDDEN_DIM:
                    return jsonify({'error': f'hidden_dim must be from bottleneck_dim to {MAX_HIDDEN_DIM}.'}), 400
            input_dim = requested_sequence_length
            if bottleneck_dim >= input_dim:
                return jsonify({
                    'error': (
                        f'bottleneck_dim ({bottleneck_dim}) must be less than input size '
                        f'({input_dim} = sequence_length strain window). '
                        'Use a longer sequence or smaller bottleneck.'
                    )
                }), 400
            try:
                num_layers = int(request.args.get('num_layers', 2))
            except (TypeError, ValueError):
                return jsonify({'error': 'num_layers must be an integer.'}), 400
            if num_layers < 2 or num_layers > MAX_NUM_LAYERS:
                return jsonify({'error': f'num_layers must be from 2 to {MAX_NUM_LAYERS}.'}), 400

        sensors = []
        for strain_col in strain_cols:
            sensor = strain_col.replace('Strain(', '').replace(')', '')
            temp_col = f'TT({sensor})'
            if temp_col not in temp_set:
                continue

            sensor_df = df[[record_col, timestamp_col, strain_col, temp_col]].dropna(subset=[strain_col, temp_col, timestamp_col]).copy()
            if cutoff_dt is not None:
                sensor_df = sensor_df[sensor_df[timestamp_col] <= cutoff_dt].copy()
            if sensor_df.empty:
                continue

            raw_strain = sensor_df[strain_col].astype(float).tolist()
            raw_temp = sensor_df[temp_col].astype(float).tolist()
            record_numbers = sensor_df[record_col].astype(float).tolist()
            timestamp_dt = sensor_df[timestamp_col].tolist()
            timestamps = sensor_df[timestamp_col].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()
            baseline = float(raw_strain[0])
            zeroed_strain = [float(v - baseline) for v in raw_strain]

            # Feedforward autoencoder with 80/20 split on this sensor's data
            autoencoder_result = {
                'status': 'skipped',
                'reason': 'Insufficient data',
                'train_points': 0,
                'test_points': 0,
                'threshold': None,
                'test_scores': [],
                'adaptive_thresholds': [],
                'test_record_numbers': [],
                'test_timestamps': [],
                'train_timestamps_aligned': [],
                'test_reconstructed_strain': [],
                'test_original_strain_aligned': [],
                'train_reconstructed_strain': [],
                'train_original_strain_aligned': [],
                'is_anomaly': [],
                'is_anomaly_raw': [],
                'is_anomaly_persistent': [],
                'is_alert_warning': [],
                'is_alert_critical': [],
                'anomaly_points': [],
                'train_scores': [],
                'evaluation': {},
                'window_metrics': [],
                'top_anomalies': []
            }
            total_points = len(raw_strain)
            split_idx = int(total_points * 0.8)
            min_points = max(10, int(requested_sequence_length))

            try:
                if analysis_mode == 'global':
                    if split_idx >= min_points and (total_points - split_idx) >= min_points:
                        train_strain = raw_strain[:split_idx]
                        train_temp = raw_temp[:split_idx]
                        test_strain = raw_strain[split_idx:]
                        test_temp = raw_temp[split_idx:]
                        test_records = record_numbers[split_idx:]
                        test_timestamps = timestamps[split_idx:]

                        # Training-only cleanup: remove sentinel error-code values.
                        filtered_train_pairs = [
                            (s, t) for s, t in zip(train_strain, train_temp)
                            if s not in INVALID_TRAINING_VALUES and t not in INVALID_TRAINING_VALUES
                        ]
                        train_strain = [pair[0] for pair in filtered_train_pairs]
                        train_temp = [pair[1] for pair in filtered_train_pairs]

                        if len(train_strain) < min_points:
                            autoencoder_result = {
                                'status': 'skipped',
                                'reason': 'Insufficient training data after filtering invalid values (-9999/-99999).',
                                'train_points': int(len(train_strain)),
                                'test_points': int(len(test_strain)),
                                'threshold': None,
                                'test_scores': [],
                                'adaptive_thresholds': [],
                                'test_record_numbers': [],
                                'test_timestamps': [],
                                'train_timestamps_aligned': [],
                                'test_reconstructed_strain': [],
                                'test_original_strain_aligned': [],
                                'train_reconstructed_strain': [],
                                'train_original_strain_aligned': [],
                                'is_anomaly': [],
                                'is_anomaly_raw': [],
                                'is_anomaly_persistent': [],
                                'is_alert_warning': [],
                                'is_alert_critical': [],
                                'anomaly_points': [],
                                'train_scores': [],
                                'evaluation': {},
                                'window_metrics': [],
                                'top_anomalies': [],
                                'mode': 'global'
                            }
                        else:
                            strain_scaler = MinMaxScaler()
                            temp_scaler = MinMaxScaler()
                            train_strain_arr = np.array(train_strain, dtype=float).reshape(-1, 1)
                            train_temp_arr = np.array(train_temp, dtype=float).reshape(-1, 1)
                            test_strain_arr = np.array(test_strain, dtype=float).reshape(-1, 1)
                            test_temp_arr = np.array(test_temp, dtype=float).reshape(-1, 1)

                            strain_scaler.fit(train_strain_arr)
                            temp_scaler.fit(train_temp_arr)

                            train_strain_scaled = strain_scaler.transform(train_strain_arr).reshape(-1).tolist()
                            train_temp_scaled = temp_scaler.transform(train_temp_arr).reshape(-1).tolist()
                            test_strain_scaled = strain_scaler.transform(test_strain_arr).reshape(-1).tolist()
                            test_temp_scaled = temp_scaler.transform(test_temp_arr).reshape(-1).tolist()

                            autoencoder_result = _run_global_80_20_model(
                                model_type,
                                train_strain_scaled,
                                train_temp_scaled,
                                test_strain_scaled,
                                test_temp_scaled,
                                test_strain,
                                test_temp,
                                test_records,
                                test_timestamps,
                                record_numbers,
                                timestamps,
                                split_idx,
                                train_strain,
                                baseline,
                                threshold_scale,
                                requested_sequence_length,
                                strain_scaler,
                                bottleneck_dim=bottleneck_dim,
                                hidden_dim=hidden_dim,
                                num_layers=num_layers,
                                lstm_hidden_dim=lstm_hidden_dim,
                            )
                else:
                    # Sliding-window mode: train on rolling historical window, then score next step-sized chunk.
                    if total_points >= (window_size + min_points):
                        eval_start_idx = window_size

                        all_scores = []
                        all_test_records = []
                        all_test_timestamps = []
                        all_is_anomaly = []
                        all_adaptive_thresholds = []
                        all_train_scores = []
                        all_train_is_anomaly = []
                        anomaly_points = []
                        train_losses = []
                        thresholds = []
                        window_metrics = []
                        total_train_points = 0
                        total_test_points = 0

                        for chunk_start in range(eval_start_idx, total_points, step_size):
                            chunk_end = min(chunk_start + step_size, total_points)
                            train_start = max(0, chunk_start - window_size)

                            train_strain = raw_strain[train_start:chunk_start]
                            train_temp = raw_temp[train_start:chunk_start]
                            test_strain = raw_strain[chunk_start:chunk_end]
                            test_temp = raw_temp[chunk_start:chunk_end]
                            test_records = record_numbers[chunk_start:chunk_end]
                            test_timestamps = timestamps[chunk_start:chunk_end]

                            filtered_train_pairs = [
                                (s, t) for s, t in zip(train_strain, train_temp)
                                if s not in INVALID_TRAINING_VALUES and t not in INVALID_TRAINING_VALUES
                            ]
                            train_strain = [pair[0] for pair in filtered_train_pairs]
                            train_temp = [pair[1] for pair in filtered_train_pairs]

                            if len(train_strain) < min_points or len(test_strain) < 5:
                                continue

                            model = StrainAutoencoder(input_dim=ff_feature_dim(6))
                            training_result = model.fit(
                                train_strain, train_temp, epochs=30, batch_size=128, sequence_length=6,
                            )
                            train_losses.append(float(training_result.get('loss', 0.0)))
                            thresholds.append(float(model.threshold))
                            total_train_points += len(train_strain)
                            total_test_points += len(test_strain)

                            train_sequences = model.prepare_sequences(train_strain, train_temp, sequence_length=6)
                            if len(train_sequences) == 0:
                                continue
                            train_sequences_reshaped = train_sequences.reshape(-1, model.input_dim)
                            train_sequences_scaled = model.scaler.transform(train_sequences_reshaped)
                            train_sequences_scaled = train_sequences_scaled.reshape(train_sequences.shape)
                            train_sequences_tensor = torch.FloatTensor(train_sequences_scaled).to(model.device)

                            test_sequences = model.prepare_sequences(test_strain, test_temp, sequence_length=6)
                            if len(test_sequences) == 0:
                                continue
                            test_sequences_reshaped = test_sequences.reshape(-1, model.input_dim)
                            test_sequences_scaled = model.scaler.transform(test_sequences_reshaped)
                            test_sequences_scaled = test_sequences_scaled.reshape(test_sequences.shape)
                            test_sequences_tensor = torch.FloatTensor(test_sequences_scaled).to(model.device)

                            model.model.eval()
                            with torch.no_grad():
                                reconstructed_train = model.model(train_sequences_tensor)
                                train_mse = torch.mean(torch.pow(train_sequences_tensor - reconstructed_train, 2), dim=1)
                                train_mse_scores = train_mse.cpu().numpy()
                                reconstructed = model.model(test_sequences_tensor)
                                mse = torch.mean(torch.pow(test_sequences_tensor - reconstructed, 2), dim=1)
                                mse_scores = mse.cpu().numpy()

                            aligned_records = test_records[len(test_records) - len(mse_scores):]
                            aligned_timestamps = test_timestamps[len(test_timestamps) - len(mse_scores):]
                            aligned_strain_raw = test_strain[len(test_strain) - len(mse_scores):]
                            aligned_temp = test_temp[len(test_temp) - len(mse_scores):]
                            train_flags = [bool(score > model.threshold) for score in train_mse_scores]
                            chunk_flags = [bool(score > model.threshold) for score in mse_scores]

                            all_train_scores.extend([float(v) for v in train_mse_scores.tolist()])
                            all_train_is_anomaly.extend(train_flags)
                            all_scores.extend([float(v) for v in mse_scores.tolist()])
                            all_adaptive_thresholds.extend([float(model.threshold) for _ in mse_scores.tolist()])
                            all_test_records.extend([float(v) for v in aligned_records])
                            all_test_timestamps.extend(aligned_timestamps)
                            all_is_anomaly.extend(chunk_flags)
                            window_metrics.append({
                                'start_timestamp': test_timestamps[0] if test_timestamps else None,
                                'end_timestamp': test_timestamps[-1] if test_timestamps else None,
                                'threshold': float(model.threshold),
                                'train_anomaly_rate': _rate_from_flags(train_flags),
                                'test_anomaly_rate': _rate_from_flags(chunk_flags),
                                'train_score_mean': float(np.mean(train_mse_scores)),
                                'test_score_mean': float(np.mean(mse_scores))
                            })

                            for idx, score in enumerate(mse_scores):
                                if not chunk_flags[idx]:
                                    continue
                                raw_value = float(aligned_strain_raw[idx])
                                anomaly_points.append({
                                    'timestamp': aligned_timestamps[idx],
                                    'record_no': float(aligned_records[idx]),
                                    'strain_value': raw_value,
                                    'zeroed_strain_value': float(raw_value - baseline),
                                    'temperature': float(aligned_temp[idx]),
                                    'mse_score': float(score),
                                    'threshold_used': float(model.threshold)
                                })

                        if len(all_scores) == 0:
                            autoencoder_result = {
                                'status': 'skipped',
                                'reason': 'No valid sliding windows could be scored. Adjust cutoff/window/step.',
                                'train_points': int(total_train_points),
                                'test_points': int(total_test_points),
                                'threshold': None,
                                'test_scores': [],
                                'adaptive_thresholds': [],
                                'test_record_numbers': [],
                                'test_timestamps': [],
                                'train_timestamps_aligned': [],
                                'test_reconstructed_strain': [],
                                'test_original_strain_aligned': [],
                                'train_reconstructed_strain': [],
                                'train_original_strain_aligned': [],
                                'is_anomaly': [],
                                'is_anomaly_raw': [],
                                'is_anomaly_persistent': [],
                                'is_alert_warning': [],
                                'is_alert_critical': [],
                                'anomaly_points': [],
                                'anomaly_points_persistent': [],
                                'exact_anomaly_points': [],
                                'train_scores': [],
                                'evaluation': {},
                                'window_metrics': [],
                                'top_anomalies': [],
                                'mode': 'sliding',
                                'window_size': int(window_size),
                                'step_size': int(step_size),
                                'cutoff_date': cutoff_date_str
                            }
                        else:
                            train_stats = _score_stats(all_train_scores)
                            test_stats = _score_stats(all_scores)
                            train_rate = _rate_from_flags(all_train_is_anomaly)
                            test_rate = _rate_from_flags(all_is_anomaly)
                            per_window_test_rates = [wm['test_anomaly_rate'] for wm in window_metrics]
                            per_window_thresholds = [wm['threshold'] for wm in window_metrics]
                            max_jump = 0.0
                            if len(per_window_test_rates) > 1:
                                max_jump = float(max(
                                    abs(per_window_test_rates[i] - per_window_test_rates[i - 1])
                                    for i in range(1, len(per_window_test_rates))
                                ))
                            top_anomalies = sorted(
                                anomaly_points,
                                key=lambda p: p['mse_score'],
                                reverse=True
                            )[:10]
                            autoencoder_result = {
                                'status': 'ok',
                                'reason': None,
                                'train_points': int(total_train_points),
                                'test_points': int(total_test_points),
                                'threshold': float(np.mean(thresholds)) if thresholds else None,
                                'train_loss': float(np.mean(train_losses)) if train_losses else 0.0,
                                'train_scores': all_train_scores,
                                'test_scores': all_scores,
                                'adaptive_thresholds': all_adaptive_thresholds,
                                'test_record_numbers': all_test_records,
                                'test_timestamps': all_test_timestamps,
                                'train_timestamps_aligned': [],
                                'test_reconstructed_strain': [],
                                'test_original_strain_aligned': [],
                                'train_reconstructed_strain': [],
                                'train_original_strain_aligned': [],
                                'is_anomaly': all_is_anomaly,
                                'is_anomaly_raw': all_is_anomaly,
                                'is_anomaly_persistent': [],
                                'is_alert_warning': [],
                                'is_alert_critical': [],
                                'anomaly_points': anomaly_points,
                                'anomaly_points_persistent': [],
                                'exact_anomaly_points': [],
                                'top_anomalies': top_anomalies,
                                'window_metrics': window_metrics,
                                'evaluation': {
                                    'train_score_stats': train_stats,
                                    'test_score_stats': test_stats,
                                    'train_anomaly_rate': train_rate,
                                    'test_anomaly_rate': test_rate,
                                    'threshold_std': float(np.std(per_window_thresholds, ddof=1)) if len(per_window_thresholds) > 1 else 0.0,
                                    'threshold_range': float(max(per_window_thresholds) - min(per_window_thresholds)) if per_window_thresholds else 0.0,
                                    'window_test_rate_std': float(np.std(per_window_test_rates, ddof=1)) if len(per_window_test_rates) > 1 else 0.0,
                                    'window_test_rate_range': float(max(per_window_test_rates) - min(per_window_test_rates)) if per_window_test_rates else 0.0,
                                    'max_window_test_rate_jump': max_jump,
                                    'test_rate_first_window': float(per_window_test_rates[0]) if per_window_test_rates else None,
                                    'test_rate_last_window': float(per_window_test_rates[-1]) if per_window_test_rates else None,
                                    'test_rate_first_last_delta': float(per_window_test_rates[-1] - per_window_test_rates[0]) if len(per_window_test_rates) > 1 else 0.0,
                                    'separation_sigma': float(
                                        (test_stats['mean'] - train_stats['mean']) / max(train_stats['std'] or 0.0, 1e-12)
                                    ) if train_stats['mean'] is not None and test_stats['mean'] is not None else None
                                },
                                'split_index': None,
                                'mode': 'sliding',
                                'window_size': int(window_size),
                                'step_size': int(step_size),
                                'cutoff_date': cutoff_date_str
                            }
            except Exception as model_err:
                logger.error(f"Autoencoder failed for {strain_col}: {str(model_err)}")
                autoencoder_result = {
                    'status': 'error',
                    'reason': str(model_err),
                    'train_points': int(split_idx),
                    'test_points': int(total_points - split_idx),
                    'threshold': None,
                    'test_scores': [],
                    'adaptive_thresholds': [],
                    'test_record_numbers': [],
                    'test_timestamps': [],
                    'train_timestamps_aligned': [],
                    'test_reconstructed_strain': [],
                    'test_original_strain_aligned': [],
                    'train_reconstructed_strain': [],
                    'train_original_strain_aligned': [],
                    'is_anomaly': [],
                    'is_anomaly_raw': [],
                    'is_anomaly_persistent': [],
                    'is_alert_warning': [],
                    'is_alert_critical': [],
                    'anomaly_points': [],
                    'anomaly_points_persistent': [],
                    'exact_anomaly_points': [],
                    'train_scores': [],
                    'evaluation': {},
                    'window_metrics': [],
                    'top_anomalies': [],
                    'mode': analysis_mode
                }

            sensors.append({
                'sensor': f'Strain({sensor})',
                'temperature_sensor': temp_col,
                'record_numbers': record_numbers,
                'timestamps': timestamps,
                'strain_raw': raw_strain,
                'strain_zeroed': zeroed_strain,
                'temperature': raw_temp,
                'baseline': baseline,
                'autoencoder_80_20': autoencoder_result
            })

        if not sensors:
            return jsonify({'error': f'No valid strain/temperature sensor pairs found in {source_name}'}), 400

        response = make_response(jsonify({
            'file': source_name,
            'source': source_id,
            'source_label': meta.get('label') if meta else source_name,
            'etl_format': etl_format,
            'x_axis': 'timestamp',
            'analysis_mode': 'global',
            'model_type': model_type,
            'sequence_length': int(requested_sequence_length),
            'cutoff_date': cutoff_date_str,
            'total_rows': int(len(df)),
            'sensor_count': int(len(sensors)),
            'sensors': sensors
        }))
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except Exception as e:
        logger.error(f"Error in dataaaa_analysis: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        logger.info("Starting file upload process...")
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
            
        file = request.files['file']
        file_type = request.form.get('type')
        
        logger.info(f"Received file upload request - Type: {file_type}")
        
        if not file or file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        # First ensure tables exist, then clear existing data
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Create tables if they don't exist
        try:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS status_data (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    status_value FLOAT
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS strain_data (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    strain_type VARCHAR(20),
                    strain_value FLOAT
                )
            """)
            
            conn.commit()
            logger.info("Successfully created/verified database tables")
        except Exception as e:
            logger.error(f"Error creating tables: {str(e)}")
            return jsonify({'error': f'Database setup error: {str(e)}'}), 500
        finally:
            cursor.close()
            conn.close()
        
        # Now clear existing data
        clear_tables()
        logger.info("Cleared existing data from tables")
        
        # Read CSV file
        try:
            # Save the original uploaded file
            upload_folder = 'uploads'
            if not os.path.exists(upload_folder):
                os.makedirs(upload_folder)
            
            original_filename = f"original_upload_{file_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            file_path = os.path.join(upload_folder, original_filename)
            
            # Reset file pointer to beginning
            file.seek(0)
            file.save(file_path)
            logger.info(f"Saved original file to: {file_path}")
            
            # Store the file path in a simple way (you could use database for production)
            with open('uploads/latest_upload_info.txt', 'w') as info_file:
                info_file.write(f"{file_type},{file_path},{original_filename}")
            
            # Reset file pointer again to read for processing
            file.seek(0)
            from etl.column_mapping import normalize_logger_dataframe

            df = normalize_logger_dataframe(pd.read_csv(file))
            logger.info(f"Successfully read CSV file. Columns found: {df.columns.tolist()}")
            logger.info(f"Number of rows in CSV: {len(df)}")
            logger.info(f"First row data: {df.iloc[0].to_dict()}")
        except Exception as e:
            logger.error(f"Error reading CSV file: {str(e)}")
            return jsonify({'error': f'Error reading CSV file: {str(e)}'}), 400
        
        # Ensure required columns exist
        if 'TIMESTAMP' not in df.columns:
            logger.error("TIMESTAMP column not found in CSV")
            return jsonify({'error': 'TIMESTAMP column not found in CSV'}), 400
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Process the data
        success_count = 0
        error_count = 0
        
        # Prepare data for batch insert
        values_to_insert = []
        batch_size = 1000
        
        for index, row in df.iterrows():
            try:
                # Parse timestamp
                timestamp_str = str(row['TIMESTAMP'])
                try:
                    # Parse the timestamp format from your CSV (M/D/YYYY HH:MM)
                    timestamp = pd.to_datetime(timestamp_str)
                    mysql_timestamp = timestamp.strftime('%Y-%m-%d %H:%M:%S')
                except Exception as e:
                    logger.error(f"Error parsing timestamp {timestamp_str}: {str(e)}")
                    error_count += 1
                    continue
                
                if file_type in ('status', 'battv'):
                    try:
                        # Prefer voltage columns; never use RECORD as status (B27 uses Master_Voltage).
                        status_value = None
                        preferred_status = [
                            'Master_Voltage', 'BattV_Min', 'AVW1_Voltage', 'BattV', 'Battery',
                        ]
                        for col_name in preferred_status:
                            if col_name in df.columns:
                                status_value = float(row[col_name])
                                break
                        if status_value is None:
                            status_columns = [
                                col for col in df.columns
                                if any(x in str(col).lower() for x in ['batt', 'voltage', 'volt'])
                                and 'record' not in str(col).lower()
                            ]
                            if not status_columns:
                                error_count += 1
                                continue
                            status_value = float(row[status_columns[0]])
                            
                        if pd.isna(status_value):
                            error_count += 1
                            continue
                            
                        values_to_insert.append((mysql_timestamp, status_value))
                        success_count += 1
                        
                        if len(values_to_insert) >= batch_size:
                            cursor.executemany(
                                "INSERT INTO status_data (timestamp, status_value) VALUES (%s, %s)",
                                values_to_insert
                            )
                            conn.commit()
                            values_to_insert = []
                            
                    except (ValueError, KeyError) as e:
                        logger.error(f"Error processing status data at row {index}: {str(e)}")
                        error_count += 1
                        
                elif file_type == 'strain':
                    try:
                        # Process all strain columns at once
                        strain_columns = [col for col in df.columns if col.startswith('Strain(')]
                        for strain_col in strain_columns:
                            try:
                                strain_value = float(row[strain_col])
                                if pd.isna(strain_value):
                                    continue
                                
                                values_to_insert.append((mysql_timestamp, strain_col, strain_value))
                                success_count += 1
                                
                                if len(values_to_insert) >= batch_size:
                                    cursor.executemany(
                                        "INSERT INTO strain_data (timestamp, strain_type, strain_value) VALUES (%s, %s, %s)",
                                        values_to_insert
                                    )
                                    conn.commit()
                                    values_to_insert = []
                                    
                            except (ValueError, KeyError) as e:
                                logger.error(f"Error processing strain data at row {index}, column {strain_col}: {str(e)}")
                                error_count += 1
                                
                    except Exception as e:
                        logger.error(f"Error processing strain data at row {index}: {str(e)}")
                        error_count += 1
                        
            except Exception as e:
                logger.error(f"Error processing row {index}: {str(e)}")
                error_count += 1
                continue
        
        # Insert any remaining records
        try:
            if values_to_insert:
                if file_type in ('status', 'battv'):
                    cursor.executemany(
                        "INSERT INTO status_data (timestamp, status_value) VALUES (%s, %s)",
                        values_to_insert
                    )
                else:
                    cursor.executemany(
                        "INSERT INTO strain_data (timestamp, strain_type, strain_value) VALUES (%s, %s, %s)",
                        values_to_insert
                    )
                conn.commit()
            
            # Verify data was inserted
            if file_type in ('status', 'battv'):
                cursor.execute("SELECT COUNT(*) FROM status_data")
            else:
                cursor.execute("SELECT COUNT(*) FROM strain_data")
            count = cursor.fetchone()[0]
            logger.info(f"Verified {count} records in database for {'status' if file_type in ('status', 'battv') else 'strain'}")
            
        except Exception as e:
            logger.error(f"Error inserting data: {str(e)}")
            return jsonify({'error': f'Error inserting data: {str(e)}'}), 500
        finally:
            cursor.close()
            conn.close()
        
        logger.info(f"File processing complete. Success: {success_count}, Errors: {error_count}")
        
        if success_count == 0:
            return jsonify({'error': 'No valid data rows were processed. Please check your file format and column names.'}), 400
            
        return jsonify({
            'message': 'File processed',
            'success_count': success_count,
            'error_count': error_count,
            'database_count': count
        })
        
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        return jsonify({'error': str(e)}), 500

def _downsample_plot_payload(response_data, max_points):
    """Evenly subsample monitor plot series when longer than max_points."""
    if not max_points or max_points <= 0:
        return response_data
    timestamps = response_data.get('timestamps') or []
    n = len(timestamps)
    if n <= max_points:
        return response_data
    step = max(1, int(np.ceil(n / float(max_points))))
    idx = list(range(0, n, step))
    out = {
        'timestamps': [timestamps[i] for i in idx],
        'status': [],
        'panel_temp': [],
        'strains': {},
        'temperatures': {},
        'downsampled': True,
        'downsample_step': step,
        'original_points': n,
    }
    status = response_data.get('status') or []
    if status:
        out['status'] = [status[i] for i in idx if i < len(status)]
    panel = response_data.get('panel_temp') or []
    if panel:
        out['panel_temp'] = [panel[i] for i in idx if i < len(panel)]
    for key, series in (response_data.get('strains') or {}).items():
        if isinstance(series, list) and series:
            out['strains'][key] = [series[i] if i < len(series) else None for i in idx]
        else:
            out['strains'][key] = []
    for key, series in (response_data.get('temperatures') or {}).items():
        if isinstance(series, list) and series:
            out['temperatures'][key] = [series[i] if i < len(series) else None for i in idx]
        else:
            out['temperatures'][key] = []
    return out


@app.route('/plot-data', methods=['GET'])
def get_plot_data():
    try:
        # Get pier parameter (default to pier 1 for backward compatibility)
        pier = request.args.get('pier', '1', type=str)
        logger.info(f"Fetching plot data for pier {pier}...")
        pier_num = int(pier)

        def _plot_data_from_csv_or_error():
            csv_path = resolve_pier_csv_path(pier_num)
            if csv_path:
                logger.info(f"Loading pier {pier} plot data from CSV: {csv_path}")
                response_data = load_plot_data_from_csv(csv_path, pier_num)
                return jsonify(_downsample_plot_payload(response_data, max_points))
            return jsonify({
                'error': 'No data available in the database. Please upload data first.'
            }), 404

        # Optional downsample for Monitor UI (large B27 / pier4 payloads).
        max_points = request.args.get('max_points', default=None, type=int)
        if max_points is not None and max_points <= 0:
            max_points = None

        status_table = f"pier{pier}_status_data"
        strain_table = f"pier{pier}_strain_data"
        temperature_table = f"pier{pier}_temperature_data"
        panel_temp_table = f"pier{pier}_panel_temp_data"

        try:
            conn = get_db_connection()
            cursor = conn.cursor(dictionary=True)
        except Exception as db_err:
            logger.warning(f"DB unavailable for pier {pier} plot-data ({db_err}); trying CSV fallback")
            return _plot_data_from_csv_or_error()
        
        # Get status data
        logger.info(f"Fetching status data from {status_table}...")
        try:
            cursor.execute(f"""
                SELECT UNIX_TIMESTAMP(timestamp) as timestamp, status_value 
                FROM {status_table} 
                ORDER BY timestamp
            """)
            status_data = cursor.fetchall()
            logger.info(f"Found {len(status_data)} status data points")
        except mysql.connector.Error as e:
            if e.errno == 1146:  # Table doesn't exist
                logger.warning(f"{status_table} doesn't exist")
                status_data = []
            else:
                raise
        
        # Get strain data (filter out invalid values like -9999.0)
        logger.info(f"Fetching strain data from {strain_table}...")
        try:
            cursor.execute(f"""
                SELECT UNIX_TIMESTAMP(timestamp) as timestamp, strain_type, strain_value 
                FROM {strain_table} 
                WHERE strain_value != -9999.0 AND strain_value IS NOT NULL
                ORDER BY timestamp
            """)
            strain_data = cursor.fetchall()
            logger.info(f"Found {len(strain_data)} valid strain data points (filtered out invalid values)")
        except mysql.connector.Error as e:
            if e.errno == 1146:  # Table doesn't exist
                logger.warning(f"{strain_table} doesn't exist")
                strain_data = []
            else:
                raise

        # Get temperature data (TT(n))
        logger.info(f"Fetching temperature data from {temperature_table}...")
        try:
            cursor.execute(f"""
                SELECT UNIX_TIMESTAMP(timestamp) as timestamp, temp_type, temp_value
                FROM {temperature_table}
                WHERE temp_value IS NOT NULL
                  AND temp_value != -9999.0
                  AND temp_value != -99999.0
                ORDER BY timestamp
            """)
            temperature_rows = cursor.fetchall()
            logger.info(f"Found {len(temperature_rows)} valid temperature data points")
        except mysql.connector.Error as e:
            if e.errno == 1146:
                logger.warning(f"{temperature_table} doesn't exist")
                temperature_rows = []
            else:
                raise

        # Get panel temperature (Panel_Temp)
        logger.info(f"Fetching panel temperature from {panel_temp_table}...")
        try:
            cursor.execute(f"""
                SELECT UNIX_TIMESTAMP(timestamp) as timestamp, panel_temp
                FROM {panel_temp_table}
                WHERE panel_temp IS NOT NULL
                  AND panel_temp != -9999.0
                  AND panel_temp != -99999.0
                ORDER BY timestamp
            """)
            panel_temp_rows = cursor.fetchall()
            logger.info(f"Found {len(panel_temp_rows)} panel temperature points")
        except mysql.connector.Error as e:
            if e.errno == 1146:
                logger.warning(f"{panel_temp_table} doesn't exist")
                panel_temp_rows = []
            else:
                raise
        
        # Process data
        timestamps = []
        status_values = []
        strains = {}
        temperatures = {}
        slot_count = pier_strain_slot_count(pier_num)

        # Initialize strain / temperature arrays for this pier
        for i in range(1, slot_count + 1):
            strains[f'Strain({i})'] = []
            temperatures[f'TT({i})'] = []
            
        # Process status data
        if status_data:
            timestamps = [float(row['timestamp']) for row in status_data]
            status_values = [float(row['status_value']) for row in status_data]
            logger.info(f"Processed {len(status_values)} status values")
            
        # Map strain readings by type and timestamp for alignment to status timeline
        strain_lookup = {}
        if strain_data:
            for row in strain_data:
                strain_type = row['strain_type']
                strain_value = row['strain_value']
                try:
                    strain_value_float = float(strain_value)
                    if strain_value_float == -9999.0 or strain_value_float is None:
                        continue
                    ts = float(row['timestamp'])
                    if strain_type not in strain_lookup:
                        strain_lookup[strain_type] = {}
                    strain_lookup[strain_type][ts] = strain_value_float
                except (ValueError, TypeError) as e:
                    logger.warning(f"Skipping invalid strain value {strain_value} for {strain_type}: {e}")
                    continue

        # Map temperature readings by type and timestamp
        temp_lookup = {}
        if temperature_rows:
            for row in temperature_rows:
                temp_type = row['temp_type']
                try:
                    temp_value_float = float(row['temp_value'])
                    if temp_value_float in (-9999.0, -99999.0):
                        continue
                    ts = float(row['timestamp'])
                    if temp_type not in temp_lookup:
                        temp_lookup[temp_type] = {}
                    temp_lookup[temp_type][ts] = temp_value_float
                except (ValueError, TypeError) as e:
                    logger.warning(f"Skipping invalid temperature value for {temp_type}: {e}")
                    continue

        panel_lookup = {}
        if panel_temp_rows:
            for row in panel_temp_rows:
                try:
                    val = float(row['panel_temp'])
                    if val in (-9999.0, -99999.0):
                        continue
                    panel_lookup[float(row['timestamp'])] = val
                except (ValueError, TypeError):
                    continue

        if not timestamps and strain_lookup:
            all_ts = set()
            for lookup in strain_lookup.values():
                all_ts.update(lookup.keys())
            timestamps = sorted(all_ts)

        if not timestamps and temp_lookup:
            all_ts = set()
            for lookup in temp_lookup.values():
                all_ts.update(lookup.keys())
            timestamps = sorted(all_ts)

        if not timestamps and panel_lookup:
            timestamps = sorted(panel_lookup.keys())

        master_ts = timestamps
        for i in range(1, slot_count + 1):
            key = f'Strain({i})'
            lookup = strain_lookup.get(key, {})
            strains[key] = [lookup.get(ts) for ts in master_ts]
            valid_count = sum(1 for v in strains[key] if v is not None)
            if valid_count:
                logger.info(f"Aligned {valid_count} values for {key}")

        for i in range(1, slot_count + 1):
            key = f'TT({i})'
            lookup = temp_lookup.get(key, {})
            temperatures[key] = [lookup.get(ts) for ts in master_ts]
            valid_count = sum(1 for v in temperatures[key] if v is not None)
            if valid_count:
                logger.info(f"Aligned {valid_count} values for {key}")

        panel_temp = [panel_lookup.get(ts) for ts in master_ts]
                
        cursor.close()
        conn.close()
        
        if (
            not timestamps
            and not any(strains.values())
            and not any(temperatures.values())
            and not any(v is not None for v in panel_temp)
        ):
            logger.info(f"No DB data for pier {pier}; trying CSV fallback")
            return _plot_data_from_csv_or_error()

        response_data = {
            'timestamps': timestamps,
            'status': status_values,
            'panel_temp': panel_temp,
            'strains': strains,
            'temperatures': temperatures,
        }
        response_data = _downsample_plot_payload(response_data, max_points)
        logger.info(f"Returning data with {len(response_data['timestamps'])} timestamps and {len(strains)} strain types")
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error fetching plot data: {str(e)}")
        return jsonify({'error': 'Failed to fetch plot data: ' + str(e)}), 500

@app.route('/predict', methods=['GET'])
def get_predictions():
    try:
        logger.info("Fetching data for predictions...")
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Get status predictions
        cursor.execute("""
            SELECT status_value 
            FROM status_data 
            ORDER BY timestamp
        """)
        status_rows = cursor.fetchall()
        status_pred_values = [float(row['status_value']) for row in status_rows]
        
        # Get strain predictions for each type
        cursor.execute("""
            SELECT strain_type, strain_value 
            FROM strain_data 
            ORDER BY timestamp, strain_type
        """)
        strain_data = cursor.fetchall()
        
        # Group strain data by type
        strain_values = {}
        for row in strain_data:
            strain_type = row['strain_type']
            if strain_type not in strain_values:
                strain_values[strain_type] = []
            strain_values[strain_type].append(float(row['strain_value']))
        
        # Get predictions
        predictions = {
            'status': train_and_predict(status_pred_values) if status_pred_values else {'error': 'No status data available'},
            'strains': {}
        }
        
        # Get predictions for each strain type
        for strain_type, values in strain_values.items():
            predictions['strains'][strain_type] = train_and_predict(values)
        
        cursor.close()
        conn.close()
        
        return jsonify(predictions)
        
    except Exception as e:
        logger.error(f"Error getting predictions: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/detect-anomalies', methods=['GET'])
def detect_anomalies():
    try:
        logger.info("Starting anomaly detection...")
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Get strain type from query params
        strain_type = request.args.get('strain_type', 'Strain(1)')
        
        # Get strain data
        cursor.execute("""
            SELECT UNIX_TIMESTAMP(timestamp) as timestamp, strain_value 
            FROM strain_data 
            WHERE strain_type = %s
            ORDER BY timestamp
        """, (strain_type,))
        
        strain_data = cursor.fetchall()
        if not strain_data:
            return jsonify({'error': f'No data available for {strain_type}'}), 404
            
        # Extract values and timestamps
        values = [float(row['strain_value']) for row in strain_data]
        timestamps = [float(row['timestamp']) for row in strain_data]
        
        # Initialize or get autoencoder for this strain type
        if strain_type not in strain_autoencoders:
            strain_autoencoders[strain_type] = StrainAutoencoder()
            # Train the model
            strain_autoencoders[strain_type].fit(values)
        
        # Detect anomalies
        results = strain_autoencoders[strain_type].detect_anomalies(values, timestamps)
        
        cursor.close()
        conn.close()
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error detecting anomalies: {str(e)}")
        return jsonify({'error': str(e)}), 500

def map_ui_pier_to_db_pier(ui_pier):
    """
    Map UI pier number to database table pier number.
    UI "End Pier 4" is stored in database as "pier2"
    UI "End Pier 1" maps to database "pier1"
    """
    mapping = {
        '1': '1',  # End Pier 1 → pier1
        '2': '2',  # Pier 2 → pier2
        '4': '4',  # End Pier 4 → pier4 (data/endpier4/)
    }
    return mapping.get(str(ui_pier), str(ui_pier))


def _column_sensor_index(name):
    try:
        return int(name[name.find('(') + 1:name.find(')')])
    except Exception:
        return 9999


def train_and_score_global_autoencoder(
    train_strain,
    train_temp,
    test_strain,
    test_temp,
    sequence_length=6,
    threshold_scale=1.30,
    epochs=150,
    batch_size=128,
):
    """
    Feedforward autoencoder train/test pipeline shared with Data Analysis (global mode).
    Strain is zeroed before split; temperature is not zeroed. MinMax scaling fit on train only.
    """
    min_points = max(10, sequence_length)
    if len(train_strain) < min_points or len(test_strain) < min_points:
        raise ValueError(f'Insufficient data (need at least {min_points} train/test points)')

    strain_scaler = MinMaxScaler()
    temp_scaler = MinMaxScaler()
    train_strain_arr = np.array(train_strain, dtype=float).reshape(-1, 1)
    train_temp_arr = np.array(train_temp, dtype=float).reshape(-1, 1)
    test_strain_arr = np.array(test_strain, dtype=float).reshape(-1, 1)
    test_temp_arr = np.array(test_temp, dtype=float).reshape(-1, 1)

    strain_scaler.fit(train_strain_arr)
    temp_scaler.fit(train_temp_arr)

    train_strain_scaled = strain_scaler.transform(train_strain_arr).reshape(-1).tolist()
    train_temp_scaled = temp_scaler.transform(train_temp_arr).reshape(-1).tolist()
    test_strain_scaled = strain_scaler.transform(test_strain_arr).reshape(-1).tolist()
    test_temp_scaled = temp_scaler.transform(test_temp_arr).reshape(-1).tolist()

    set_seed(RANDOM_SEED)
    model = StrainAutoencoder(input_dim=ff_feature_dim(sequence_length))
    training_result = model.fit(
        train_strain_scaled,
        train_temp_scaled,
        epochs=epochs,
        batch_size=batch_size,
        sequence_length=sequence_length,
    )

    train_sequences = model.prepare_sequences(
        train_strain_scaled, train_temp_scaled, sequence_length=sequence_length
    )
    train_sequences_reshaped = train_sequences.reshape(-1, model.input_dim)
    train_sequences_scaled = model.scaler.transform(train_sequences_reshaped)
    train_sequences_scaled = train_sequences_scaled.reshape(train_sequences.shape)
    train_sequences_tensor = torch.FloatTensor(train_sequences_scaled).to(model.device)

    test_sequences = model.prepare_sequences(
        test_strain_scaled, test_temp_scaled, sequence_length=sequence_length
    )
    if len(test_sequences) == 0:
        raise ValueError('No test sequences generated for autoencoder scoring')
    test_sequences_reshaped = test_sequences.reshape(-1, model.input_dim)
    test_sequences_scaled = model.scaler.transform(test_sequences_reshaped)
    test_sequences_scaled = test_sequences_scaled.reshape(test_sequences.shape)
    test_sequences_tensor = torch.FloatTensor(test_sequences_scaled).to(model.device)

    model.model.eval()
    with torch.no_grad():
        reconstructed_train = model.model(train_sequences_tensor)
        train_mse = torch.mean(torch.pow(train_sequences_tensor - reconstructed_train, 2), dim=1)
        train_mse_scores = train_mse.cpu().numpy()
        reconstructed = model.model(test_sequences_tensor)
        mse = torch.mean(torch.pow(test_sequences_tensor - reconstructed, 2), dim=1)
        mse_scores = mse.cpu().numpy()

    base_threshold = float(model.threshold)
    scaled_threshold = float(base_threshold * threshold_scale)
    critical_threshold = float(scaled_threshold * 1.5)

    return {
        'model': model,
        'training_result': training_result,
        'train_mse_scores': [float(v) for v in train_mse_scores.tolist()],
        'test_scores': [float(v) for v in mse_scores.tolist()],
        'base_threshold': base_threshold,
        'scaled_threshold': scaled_threshold,
        'critical_threshold': critical_threshold,
        'threshold': critical_threshold,
        'sequence_length': sequence_length,
    }


@app.route('/mom', methods=['GET'])
@one_training_at_a_time
def mom_analysis():
    """
    MOM (Model of Models) Analysis:
    - Train per-sensor autoencoder on selected CSV (80/20 split)
    - Same training pipeline as Data Analysis (strain + temperature, MinMax scaling, epochs=150)
    - Test each sensor on held-out 20% with matching threshold rules
    """
    try:
        # Get model type from query parameter (default: autoencoder)
        model_type = request.args.get('model_type', 'autoencoder').lower()
        logger.info(f"Starting MOM analysis from CSV files using model type: {model_type}")
        
        base_dir = _BACKEND_DIR
        source_id = request.args.get('source') or request.args.get('file')

        df, csv_path, meta, load_error = load_analysis_dataframe(base_dir, source_id)
        if load_error:
            return jsonify({'error': load_error}), 404

        source_name = meta['filename'] if meta else os.path.basename(csv_path)
        source_id = meta['id'] if meta else source_id
        logger.info(f"Using MOM source file: {csv_path} (id={source_id}), rows={len(df)}")

        record_col = resolve_record_column(df.columns)
        if record_col and record_col != 'Record no' and 'Record no' not in df.columns:
            df = df.rename(columns={record_col: 'Record no'})
            record_col = 'Record no'

        timestamp_col = None
        for candidate in ['TIMESTAMP', 'Timestamp', 'timestamp', 'DateTime', 'datetime', 'Date', 'date']:
            if candidate in df.columns:
                timestamp_col = candidate
                break

        if timestamp_col is not None:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce', infer_datetime_format=True)
            df = df.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)
        else:
            logger.warning(f'No timestamp column found in {source_name}; using row order as synthetic time.')
            df = df.reset_index(drop=True)
            df['__synthetic_timestamp__'] = pd.to_datetime(df.index, unit='s', origin='unix')
            timestamp_col = '__synthetic_timestamp__'

        if model_type not in ('autoencoder', 'lstm'):
            return jsonify({'error': 'Invalid model_type. Use "autoencoder" or "lstm".'}), 400

        try:
            threshold_scale = float(request.args.get('threshold_scale', 1.30))
        except ValueError:
            return jsonify({'error': 'threshold_scale must be numeric.'}), 400
        if threshold_scale <= 0:
            return jsonify({'error': 'threshold_scale must be > 0.'}), 400

        default_sequence_length = 6 if model_type == 'autoencoder' else 12
        try:
            sequence_length = int(request.args.get('sequence_length', default_sequence_length))
        except ValueError:
            return jsonify({'error': 'sequence_length must be an integer.'}), 400
        if sequence_length < 3 or sequence_length > MAX_SEQUENCE_LENGTH:
            return jsonify({'error': f'sequence_length must be from 3 to {MAX_SEQUENCE_LENGTH}.'}), 400

        strain_cols = sorted(
            [col for col in df.columns if col.startswith('Strain(')],
            key=_column_sensor_index,
        )
        temp_cols = sorted(
            [col for col in df.columns if col.startswith('TT(')],
            key=_column_sensor_index,
        )
        temp_set = set(temp_cols)
        if not strain_cols or not temp_cols:
            return jsonify({'error': f'Strain/Temperature columns not found in {source_name}'}), 400

        numeric_cols = strain_cols + temp_cols
        if record_col and record_col in df.columns:
            numeric_cols = [record_col] + numeric_cols
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        training_file_names = [f'{source_name} (80%)']
        testing_file_names = [f'{source_name} (20%)']
        training_data = []
        testing_data = []
        sensor_baselines = {}
        min_points = max(10, sequence_length)

        trained_models = {}
        training_results = {}
        sensor_results = {}
        all_anomaly_scores = []

        pipeline_label = (
            'Data Analysis autoencoder pipeline'
            if model_type == 'autoencoder'
            else 'LSTM autoencoder (strain+TT, same data split as Data Analysis)'
        )
        logger.info(f'Training per-sensor models ({pipeline_label}) on {len(strain_cols)} strain columns...')

        for strain_col in strain_cols:
            sensor_id = strain_col.replace('Strain(', '').replace(')', '')
            temp_col = f'TT({sensor_id})'
            if temp_col not in temp_set:
                continue

            sensor_df = df[[timestamp_col, strain_col, temp_col]].dropna(
                subset=[timestamp_col, strain_col, temp_col]
            ).copy()
            if sensor_df.empty:
                continue

            raw_strain = sensor_df[strain_col].astype(float).tolist()
            raw_temp = sensor_df[temp_col].astype(float).tolist()
            timestamp_series = sensor_df[timestamp_col]
            baseline = float(raw_strain[0])
            sensor_baselines[strain_col] = baseline

            total_points = len(raw_strain)
            split_idx = int(total_points * 0.8)
            if split_idx < min_points or (total_points - split_idx) < min_points:
                logger.warning(f'Insufficient points for {strain_col}, skipping')
                continue

            test_strain = raw_strain[split_idx:]
            test_temp = raw_temp[split_idx:]
            test_timestamps = timestamp_series.iloc[split_idx:]

            filtered_train_pairs = []
            for row_ts, s, t in zip(
                timestamp_series.iloc[:split_idx],
                raw_strain[:split_idx],
                raw_temp[:split_idx],
            ):
                if s not in INVALID_TRAINING_VALUES and t not in INVALID_TRAINING_VALUES:
                    filtered_train_pairs.append((row_ts, s, t))
            train_strain = [pair[1] for pair in filtered_train_pairs]
            train_temp = [pair[2] for pair in filtered_train_pairs]
            if len(train_strain) < min_points:
                logger.warning(f'Insufficient training data for {strain_col} after filtering, skipping')
                continue

            for row_ts, s, t in filtered_train_pairs:
                training_data.append({
                    'timestamp': float(row_ts.timestamp()),
                    'strain_type': strain_col,
                    'strain_value': float(s),
                    'temperature_value': float(t),
                })

            for idx, row_ts in enumerate(test_timestamps):
                testing_data.append({
                    'timestamp': float(row_ts.timestamp()),
                    'strain_type': strain_col,
                    'strain_value': float(test_strain[idx]),
                    'raw_strain_value': float(test_strain[idx]),
                    'temperature_value': float(test_temp[idx]),
                })

            try:
                if model_type == 'autoencoder':
                    scored = train_and_score_global_autoencoder(
                        train_strain,
                        train_temp,
                        test_strain,
                        test_temp,
                        sequence_length=sequence_length,
                        threshold_scale=threshold_scale,
                        epochs=150,
                        batch_size=128,
                    )
                    trained_models[strain_col] = scored['model']
                    base_threshold = float(scored['base_threshold'])
                    critical_threshold = float(scored['critical_threshold'])
                    training_results[strain_col] = {
                        'loss': float(scored['training_result'].get('loss', 0.0)),
                        'threshold': base_threshold,
                        'base_threshold': base_threshold,
                        'scaled_threshold': float(scored['scaled_threshold']),
                        'critical_threshold': critical_threshold,
                        'data_points': int(len(train_strain)),
                        'model_type': model_type,
                    }
                    mse_scores = scored['test_scores']
                else:
                    set_seed(RANDOM_SEED)
                    sensor_model = StrainLSTMAutoencoder(seed=RANDOM_SEED)
                    training_result = sensor_model.fit(
                        train_strain,
                        train_temp,
                        epochs=40,
                        sequence_length=sequence_length,
                    )
                    threshold_value = training_result.get('threshold')
                    if threshold_value is None or threshold_value == 0:
                        threshold_value = (
                            float(sensor_model.threshold)
                            if hasattr(sensor_model, 'threshold') and sensor_model.threshold
                            else 0.0
                        )
                    trained_models[strain_col] = sensor_model
                    base_threshold = float(threshold_value)
                    critical_threshold = base_threshold
                    training_results[strain_col] = {
                        'loss': float(training_result.get('loss', 0.0)),
                        'threshold': base_threshold,
                        'base_threshold': base_threshold,
                        'critical_threshold': critical_threshold,
                        'data_points': int(len(train_strain)),
                        'model_type': model_type,
                    }
                    test_sequences = sensor_model.prepare_sequences(
                        test_strain, test_temp, sequence_length=sequence_length
                    )
                    if len(test_sequences) == 0:
                        raise ValueError('No test sequences generated for LSTM scoring')
                    sequences_reshaped = test_sequences.reshape(-1, test_sequences.shape[-1])
                    sequences_scaled = sensor_model.scaler.transform(sequences_reshaped)
                    sequences_scaled = sequences_scaled.reshape(test_sequences.shape)
                    sequences_tensor = torch.FloatTensor(sequences_scaled).to(sensor_model.device)
                    sensor_model.model.eval()
                    with torch.no_grad():
                        reconstructed = sensor_model.model(sequences_tensor)
                        mse = torch.mean(
                            torch.pow(sequences_tensor - reconstructed, 2), dim=(1, 2)
                        )
                        mse_scores = [float(v) for v in mse.cpu().numpy().tolist()]
            except ValueError as exc:
                logger.warning(f'Skipping {strain_col}: {exc}')
                sensor_results[strain_col] = {
                    'total_points': 0,
                    'anomaly_count': 0,
                    'anomaly_percentage': 0.0,
                    'anomaly_dates': [],
                }
                continue

            base_threshold = float(training_results[strain_col]['base_threshold'])
            critical_threshold = float(
                training_results[strain_col].get('critical_threshold', base_threshold)
            )
            if model_type == 'lstm':
                end_idx = lstm_window_end_indices(len(test_strain), sequence_length)
                valid_timestamps = test_timestamps.iloc[end_idx]
                valid_temp = [test_temp[i] for i in end_idx]
                valid_raw_strain = [test_strain[i] for i in end_idx]
            else:
                valid_timestamps = test_timestamps.iloc[len(test_timestamps) - len(mse_scores):]
                valid_temp = test_temp[len(test_temp) - len(mse_scores):]
                valid_raw_strain = test_strain[len(test_strain) - len(mse_scores):]

            sensor_anomaly_scores = []
            for i, score in enumerate(mse_scores):
                ts = valid_timestamps.iloc[i]
                ts_dt = ts.to_pydatetime() if hasattr(ts, 'to_pydatetime') else ts
                score_float = float(score)
                is_anomaly = bool(score_float > base_threshold)
                sensor_anomaly_scores.append({
                    'timestamp': float(ts_dt.timestamp()),
                    'datetime': ts_dt.strftime('%Y-%m-%d %H:%M:%S'),
                    'date': ts_dt.strftime('%Y-%m-%d'),
                    'score': score_float,
                    'is_anomaly': is_anomaly,
                    'strain_type': strain_col,
                    'temperature': float(valid_temp[i]),
                    'strain_value': float(valid_raw_strain[i]),
                })
                all_anomaly_scores.append(sensor_anomaly_scores[-1])

            sensor_anomaly_count = sum(1 for item in sensor_anomaly_scores if item['is_anomaly'])
            sensor_total_points = len(sensor_anomaly_scores)
            sensor_results[strain_col] = {
                'total_points': sensor_total_points,
                'anomaly_count': sensor_anomaly_count,
                'anomaly_percentage': float(
                    sensor_anomaly_count / sensor_total_points * 100
                ) if sensor_total_points > 0 else 0.0,
                'anomaly_dates': sorted(
                    list({item['date'] for item in sensor_anomaly_scores if item['is_anomaly']})
                ),
            }

            logger.info(
                f'{strain_col}: trained on {len(train_strain)} pts, tested {sensor_total_points} pts, '
                f'base_threshold={base_threshold:.6f}, critical_threshold={critical_threshold:.6f}, '
                f'anomalies_vs_base={sensor_anomaly_count}'
            )

        if not trained_models:
            return jsonify({'error': 'No sensors could be trained. Check data file and column mapping.'}), 400

        logger.info(f'Successfully trained {len(trained_models)} individual {model_type} models')
        
        # Sort all anomaly scores by timestamp for visualization
        all_anomaly_scores.sort(key=lambda x: x['timestamp'])
        
        # Calculate date ranges from actual data
        training_timestamps = [row['timestamp'] for row in training_data]
        testing_timestamps = [row['timestamp'] for row in testing_data]
        
        training_start = datetime.fromtimestamp(min(training_timestamps)) if training_timestamps else None
        training_end = datetime.fromtimestamp(max(training_timestamps)) if training_timestamps else None
        testing_start = datetime.fromtimestamp(min(testing_timestamps)) if testing_timestamps else None
        testing_end = datetime.fromtimestamp(max(testing_timestamps)) if testing_timestamps else None
        
        # Calculate overall statistics - ensure all values are Python types
        total_test_points = int(len(all_anomaly_scores))
        anomaly_count = int(sum(1 for item in all_anomaly_scores if bool(item['is_anomaly'])))
        anomaly_percentage = float(anomaly_count / total_test_points * 100) if total_test_points > 0 else 0.0
        
        # Get anomaly dates - ensure all are strings
        anomaly_dates_list = [str(item['date']) for item in all_anomaly_scores if bool(item['is_anomaly'])]
        unique_anomaly_dates = sorted(list(set(anomaly_dates_list)))
        
        return jsonify({
            'success': True,
            'baseline_calibration': {
                'applied': True,
                'method': (
                    'Series reference baseline (first strain value per sensor); autoencoder uses raw strain+TT with MinMax scaling (same as Data Analysis); LSTM uses same strain+TT split with LSTM-specific training'
                    if model_type == 'autoencoder'
                    else 'Series reference baseline (first strain value per sensor); LSTM uses raw strain+TT 80/20 split (same data prep as Data Analysis autoencoder)'
                ),
                'training_baselines': {sensor: float(baseline) for sensor, baseline in sensor_baselines.items()},
                'testing_baselines': {sensor: float(baseline) for sensor, baseline in sensor_baselines.items()},
            },
            'training_period': {
                'start': training_start.strftime('%Y-%m-%d %H:%M:%S') if training_start else 'N/A',
                'end': training_end.strftime('%Y-%m-%d %H:%M:%S') if training_end else 'N/A',
                'data_points': int(len(training_data)),
                'sensors_trained': int(len(trained_models)),
                'excluded_sensors': [],
                'ui_pier': 'CSV Files',
                'db_pier': 'N/A',
                'training_files': training_file_names,
                'training_method': (
                    f'Individual feedforward autoencoder per sensor (strain+TT, MinMax, 150 epochs) - 80% split from {source_name}'
                    if model_type == 'autoencoder'
                    else f'Individual LSTM autoencoder per sensor (strain+TT, 40 epochs, seq={sequence_length}) - 80% split from {source_name}'
                ),
            },
            'testing_period': {
                'start': testing_start.strftime('%Y-%m-%d %H:%M:%S') if testing_start else 'N/A',
                'end': testing_end.strftime('%Y-%m-%d %H:%M:%S') if testing_end else 'N/A',
                'data_points': int(len(testing_data)),
                'ui_pier': f'20% Split from {source_name}',
                'db_pier': 'N/A',
                'testing_files': testing_file_names
            },
            'model_info': {
                'models_trained': int(len(trained_models)),
                'model_type': model_type,
                'training_method': (
                    'Individual feedforward autoencoder per sensor (matches Data Analysis)'
                    if model_type == 'autoencoder'
                    else f'Individual LSTM autoencoder per sensor (strain+TT, seq={sequence_length})'
                ),
                'trained_on': (
                    f'{len(trained_models)} per-sensor models from {source_name} 80% split (strain+TT, epochs=150, critical threshold)'
                    if model_type == 'autoencoder'
                    else f'{len(trained_models)} per-sensor LSTM models from {source_name} 80% split (strain+TT, epochs=40)'
                ),
                'tested_on': (
                    f'Each sensor scored on {source_name} 20% holdout; anomalies flagged above base_threshold (critical line shown for reference)'
                    if model_type == 'autoencoder'
                    else f'Each sensor scored on {source_name} 20% holdout; anomalies flagged above LSTM base threshold'
                ),
                'anomaly_rule': 'base_threshold',
                'threshold_scale': float(threshold_scale) if model_type == 'autoencoder' else None,
                'sequence_length': int(sequence_length),
                'per_sensor_info': training_results
            },
            'individual_model_info': training_results,  # Frontend expects this: { 'Strain(1)': {threshold: ..., loss: ..., data_points: ...}, ... }
            'results': {
                'total_test_points': total_test_points,
                'anomaly_count': anomaly_count,
                'anomaly_percentage': float(round(anomaly_percentage, 2)),
                'anomaly_dates': unique_anomaly_dates,
                'total_anomaly_days': int(len(unique_anomaly_dates))
            },
            'sensor_results': sensor_results,
            'anomaly_scores': all_anomaly_scores
        })
        
    except Exception as e:
        logger.error(f"Error in MOM analysis: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/export-data', methods=['GET'])
def export_data():
    try:
        logger.info("Exporting original uploaded file...")
        
        # Check if we have a record of the last uploaded file
        info_file_path = 'uploads/latest_upload_info.txt'
        if not os.path.exists(info_file_path):
            return jsonify({'error': 'No uploaded file found. Please upload a file first.'}), 400
        
        # Read the upload info
        with open(info_file_path, 'r') as info_file:
            upload_info = info_file.read().strip().split(',')
            if len(upload_info) != 3:
                return jsonify({'error': 'Invalid upload info. Please upload a file again.'}), 400
            
            file_type, file_path, original_filename = upload_info
        
        # Check if the original file exists
        if not os.path.exists(file_path):
            return jsonify({'error': 'Original uploaded file not found. Please upload the file again.'}), 400
        
        # Read the original file content
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                csv_content = f.read()
        except Exception as e:
            logger.error(f"Error reading original file: {str(e)}")
            return jsonify({'error': 'Error reading original file.'}), 500
        
        # Extract just the filename without path for download
        download_filename = f"exported_{original_filename}"
        
        return jsonify({
            'csv': csv_content,
            'filename': download_filename
        })
        
    except Exception as e:
        logger.error(f"Error exporting original file: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/insert-direct', methods=['POST'])
def insert_direct():
    try:
        data = request.get_json()
        file_path = data.get('file_path')  # Path inside container
        file_type = data.get('type', 'status')
        pier = data.get('pier', '1')  # Default to pier 1
        
        if not file_path:
            return jsonify({'error': 'File path required'}), 400
        
        logger.info(f"Starting direct file insertion - Path: {file_path}, Type: {file_type}, Pier: {pier}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            return jsonify({'error': f'File not found: {file_path}'}), 400
        
        # Set up pier-specific table names
        status_table = f"pier{pier}_status_data"
        strain_table = f"pier{pier}_strain_data"
        temperature_table = f"pier{pier}_temperature_data"
        
        # First ensure tables exist, then clear existing data
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Create tables if they don't exist
        try:
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {status_table} (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    status_value FLOAT
                )
            """)
            
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {strain_table} (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    strain_type VARCHAR(20),
                    strain_value FLOAT
                )
            """)

            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {temperature_table} (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    temp_type VARCHAR(20),
                    temp_value FLOAT
                )
            """)
            
            conn.commit()
            logger.info(f"Successfully created/verified database tables for pier {pier}")
        except Exception as e:
            logger.error(f"Error creating tables: {str(e)}")
            return jsonify({'error': f'Database setup error: {str(e)}'}), 500
        finally:
            cursor.close()
            conn.close()
        
        # Now clear existing data for this pier (only the table being inserted)
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            if file_type in ('status', 'battv'):
                table_to_clear = status_table
            elif file_type == 'temperature':
                table_to_clear = temperature_table
            else:
                table_to_clear = strain_table
            cursor.execute(f"DELETE FROM {table_to_clear}")
            conn.commit()
            cursor.close()
            conn.close()
            logger.info(f"Cleared existing data from {table_to_clear}")
        except Exception as e:
            logger.warning(f"Error clearing table: {str(e)}")
        
        # Read CSV file
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Successfully read CSV file. Columns found: {df.columns.tolist()}")
            logger.info(f"Number of rows in CSV: {len(df)}")
        except Exception as e:
            logger.error(f"Error reading CSV file: {str(e)}")
            return jsonify({'error': f'Error reading CSV file: {str(e)}'}), 400
        
        # Ensure required columns exist
        if 'TIMESTAMP' not in df.columns:
            logger.error("TIMESTAMP column not found in CSV")
            return jsonify({'error': 'TIMESTAMP column not found in CSV'}), 400
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Process the data
        success_count = 0
        error_count = 0
        
        # Prepare data for batch insert
        values_to_insert = []
        batch_size = 1000
        
        for index, row in df.iterrows():
            try:
                # Parse timestamp
                timestamp_str = str(row['TIMESTAMP'])
                try:
                    # Parse the timestamp format from your CSV (M/D/YYYY HH:MM)
                    timestamp = pd.to_datetime(timestamp_str)
                    mysql_timestamp = timestamp.strftime('%Y-%m-%d %H:%M:%S')
                except Exception as e:
                    logger.error(f"Error parsing timestamp {timestamp_str}: {str(e)}")
                    error_count += 1
                    continue
                
                if file_type in ('status', 'battv'):
                    try:
                        # Prefer voltage columns; never use RECORD as status (B27 uses Master_Voltage).
                        status_value = None
                        preferred_status = [
                            'Master_Voltage', 'BattV_Min', 'AVW1_Voltage', 'BattV', 'Battery',
                        ]
                        for col_name in preferred_status:
                            if col_name in df.columns:
                                status_value = float(row[col_name])
                                break
                        if status_value is None:
                            status_columns = [
                                col for col in df.columns
                                if any(x in str(col).lower() for x in ['batt', 'voltage', 'volt'])
                                and 'record' not in str(col).lower()
                            ]
                            if not status_columns:
                                error_count += 1
                                continue
                            status_value = float(row[status_columns[0]])
                            
                        if pd.isna(status_value):
                            error_count += 1
                            continue
                            
                        values_to_insert.append((mysql_timestamp, status_value))
                        success_count += 1
                        
                        if len(values_to_insert) >= batch_size:
                            cursor.executemany(
                                f"INSERT INTO {status_table} (timestamp, status_value) VALUES (%s, %s)",
                                values_to_insert
                            )
                            conn.commit()
                            values_to_insert = []
                            
                    except (ValueError, KeyError) as e:
                        logger.error(f"Error processing status data at row {index}: {str(e)}")
                        error_count += 1
                        
                elif file_type == 'strain':
                    try:
                        # Process all strain columns at once
                        strain_columns = [col for col in df.columns if col.startswith('Strain(')]
                        for strain_col in strain_columns:
                            try:
                                strain_value = float(row[strain_col])
                                if pd.isna(strain_value):
                                    continue
                                
                                values_to_insert.append((mysql_timestamp, strain_col, strain_value))
                                success_count += 1
                                
                                if len(values_to_insert) >= batch_size:
                                    cursor.executemany(
                                        f"INSERT INTO {strain_table} (timestamp, strain_type, strain_value) VALUES (%s, %s, %s)",
                                        values_to_insert
                                    )
                                    conn.commit()
                                    values_to_insert = []
                                    
                            except (ValueError, KeyError) as e:
                                logger.error(f"Error processing strain data at row {index}, column {strain_col}: {str(e)}")
                                error_count += 1
                                
                    except Exception as e:
                        logger.error(f"Error processing strain data at row {index}: {str(e)}")
                        error_count += 1
                        
            except Exception as e:
                logger.error(f"Error processing row {index}: {str(e)}")
                error_count += 1
                continue
        
        # Insert any remaining records
        try:
            if values_to_insert:
                if file_type in ('status', 'battv'):
                    cursor.executemany(
                        f"INSERT INTO {status_table} (timestamp, status_value) VALUES (%s, %s)",
                        values_to_insert
                    )
                else:
                    cursor.executemany(
                        f"INSERT INTO {strain_table} (timestamp, strain_type, strain_value) VALUES (%s, %s, %s)",
                        values_to_insert
                    )
                conn.commit()
            
            # Verify data was inserted
            if file_type in ('status', 'battv'):
                cursor.execute(f"SELECT COUNT(*) FROM {status_table}")
            else:
                cursor.execute(f"SELECT COUNT(*) FROM {strain_table}")
            count = cursor.fetchone()[0]
            logger.info(f"Verified {count} records in pier {pier} database for {'status' if file_type in ('status', 'battv') else 'strain'}")
            
        except Exception as e:
            logger.error(f"Error inserting data: {str(e)}")
            return jsonify({'error': f'Error inserting data: {str(e)}'}), 500
        finally:
            cursor.close()
            conn.close()
        
        logger.info(f"Direct file processing complete for pier {pier}. Success: {success_count}, Errors: {error_count}")
        
        if success_count == 0:
            return jsonify({'error': 'No valid data rows were processed. Please check your file format and column names.'}), 400
            
        return jsonify({
            'message': 'File processed successfully',
            'success_count': success_count,
            'error_count': error_count,
            'database_count': count
        })
        
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/export-filtered-data', methods=['GET'])
def export_filtered_data():
    try:
        start_date_str = request.args.get('startDate')
        end_date_str = request.args.get('endDate')
        plot_type = request.args.get('plotType', 'status')
        selected_sensors = request.args.get('selectedSensors', '')
        pier = request.args.get('pier', '1')
        
        logger.info(f"Exporting filtered data - Type: {plot_type}, Pier: {pier}, Date range: {start_date_str} to {end_date_str}")
        
        # Set table names based on pier
        status_table = f"pier{pier}_status_data"
        strain_table = f"pier{pier}_strain_data"
        panel_temp_table = f"pier{pier}_panel_temp_data"
        
        # Parse dates if provided, otherwise export all data
        start_date = None
        end_date = None
        
        if start_date_str and end_date_str:
            try:
                from datetime import datetime
                start_date = datetime.fromisoformat(start_date_str.replace('Z', '+00:00'))
                end_date = datetime.fromisoformat(end_date_str.replace('Z', '+00:00'))
            except Exception as e:
                logger.error(f"Error parsing dates: {str(e)}")
                return jsonify({'error': 'Invalid date format'}), 400
        
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        sensor_list = []
        if plot_type in ('status', 'battery'):
            # Export status data (filtered or all)
            if start_date and end_date:
                cursor.execute(f"""
                    SELECT timestamp, status_value 
                    FROM {status_table} 
                    WHERE timestamp BETWEEN %s AND %s
                    ORDER BY timestamp
                """, (start_date, end_date))
            else:
                cursor.execute(f"""
                    SELECT timestamp, status_value 
                    FROM {status_table} 
                    ORDER BY timestamp
                """)
            data = cursor.fetchall()
            
            if not data:
                return jsonify({'error': 'No status data available'}), 400
            
            # Create CSV content
            csv_lines = ['TIMESTAMP,Status']
            for row in data:
                timestamp_str = row['timestamp'].strftime('%m/%d/%Y %H:%M')
                csv_lines.append(f"{timestamp_str},{row['status_value']}")

        elif plot_type in ('panel_temp', 'panel'):
            if start_date and end_date:
                cursor.execute(f"""
                    SELECT timestamp, panel_temp
                    FROM {panel_temp_table}
                    WHERE timestamp BETWEEN %s AND %s
                    ORDER BY timestamp
                """, (start_date, end_date))
            else:
                cursor.execute(f"""
                    SELECT timestamp, panel_temp
                    FROM {panel_temp_table}
                    ORDER BY timestamp
                """)
            data = cursor.fetchall()
            if not data:
                return jsonify({'error': 'No panel temperature data available'}), 400
            csv_lines = ['TIMESTAMP,Panel_Temp']
            for row in data:
                timestamp_str = row['timestamp'].strftime('%m/%d/%Y %H:%M')
                csv_lines.append(f"{timestamp_str},{row['panel_temp']}")

        elif plot_type == 'temperature':
            if selected_sensors:
                sensor_list = [s.strip() for s in selected_sensors.split(',') if s.strip()]
            else:
                return jsonify({'error': 'No temperature sensors selected'}), 400

            temperature_table = f"pier{pier}_temperature_data"
            placeholders = ','.join(['%s'] * len(sensor_list))
            try:
                if start_date and end_date:
                    cursor.execute(f"""
                        SELECT timestamp, temp_type, temp_value
                        FROM {temperature_table}
                        WHERE temp_type IN ({placeholders})
                        AND timestamp BETWEEN %s AND %s
                        ORDER BY timestamp, temp_type
                    """, sensor_list + [start_date, end_date])
                else:
                    cursor.execute(f"""
                        SELECT timestamp, temp_type, temp_value
                        FROM {temperature_table}
                        WHERE temp_type IN ({placeholders})
                        ORDER BY timestamp, temp_type
                    """, sensor_list)
            except mysql.connector.Error as e:
                if e.errno == 1146:
                    return jsonify({'error': f'Temperature table {temperature_table} not found'}), 400
                raise

            data = cursor.fetchall()
            if not data:
                return jsonify({'error': 'No temperature data available for selected sensors'}), 400

            timestamps = {}
            for row in data:
                ts = row['timestamp'].strftime('%m/%d/%Y %H:%M')
                if ts not in timestamps:
                    timestamps[ts] = {}
                timestamps[ts][row['temp_type']] = row['temp_value']

            csv_lines = ['TIMESTAMP,' + ','.join(sensor_list)]
            for timestamp in sorted(timestamps.keys()):
                row_data = [timestamp]
                for sensor in sensor_list:
                    value = timestamps[timestamp].get(sensor, '')
                    row_data.append(str(value) if value != '' else '')
                csv_lines.append(','.join(row_data))
                
        else:  # strain data
            # Get selected sensors
            if selected_sensors:
                sensor_list = selected_sensors.split(',')
            else:
                return jsonify({'error': 'No strain sensors selected'}), 400
            
            # Get strain data (filtered or all)
            placeholders = ','.join(['%s'] * len(sensor_list))
            if start_date and end_date:
                cursor.execute(f"""
                    SELECT timestamp, strain_type, strain_value 
                    FROM {strain_table} 
                    WHERE strain_type IN ({placeholders})
                    AND timestamp BETWEEN %s AND %s
                    ORDER BY timestamp, strain_type
                """, sensor_list + [start_date, end_date])
            else:
                cursor.execute(f"""
                    SELECT timestamp, strain_type, strain_value 
                    FROM {strain_table} 
                    WHERE strain_type IN ({placeholders})
                    ORDER BY timestamp, strain_type
                """, sensor_list)
            
            data = cursor.fetchall()
            
            if not data:
                return jsonify({'error': 'No strain data available for selected sensors'}), 400
            
            # Organize data by timestamp
            timestamps = {}
            for row in data:
                ts = row['timestamp'].strftime('%m/%d/%Y %H:%M')
                if ts not in timestamps:
                    timestamps[ts] = {}
                timestamps[ts][row['strain_type']] = row['strain_value']
            
            # Create CSV content
            csv_lines = ['TIMESTAMP,' + ','.join(sorted(sensor_list))]
            for timestamp in sorted(timestamps.keys()):
                row_data = [timestamp]
                for sensor in sorted(sensor_list):
                    value = timestamps[timestamp].get(sensor, '')
                    row_data.append(str(value) if value != '' else '')
                csv_lines.append(','.join(row_data))
        
        cursor.close()
        conn.close()
        
        csv_content = '\n'.join(csv_lines)
        
        # Create filename
        start_str = start_date.strftime('%Y%m%d') if start_date else 'all'
        end_str = end_date.strftime('%Y%m%d') if end_date else 'all'
        if plot_type in ('strain', 'temperature') and selected_sensors:
            filename = f"filtered_{plot_type}_data_{start_str}_to_{end_str}_sensors_{len(sensor_list)}.csv"
        else:
            filename = f"filtered_{plot_type}_data_{start_str}_to_{end_str}.csv"
        
        return jsonify({
            'csv': csv_content,
            'filename': filename
        })
        
    except Exception as e:
        logger.error(f"Error exporting filtered data: {str(e)}")
        return jsonify({'error': str(e)}), 500


def _regime_job_elapsed_seconds(job):
    """Wall-clock seconds from job started/finished timestamps, or result processing_seconds."""
    result = job.get('result') or {}
    proc = job.get('processing_seconds') or result.get('processing_seconds')
    if proc is not None:
        return float(proc)
    sensors = result.get('sensors') or []
    if sensors and sensors[0].get('processing_seconds') is not None:
        return float(sensors[0]['processing_seconds'])
    started_s = job.get('started')
    if not started_s:
        return None
    fmt = '%Y-%m-%d %H:%M:%S UTC'
    try:
        started = datetime.strptime(started_s, fmt).replace(tzinfo=timezone.utc)
        finished_s = job.get('finished')
        if finished_s:
            finished = datetime.strptime(finished_s, fmt).replace(tzinfo=timezone.utc)
        else:
            finished = datetime.now(timezone.utc)
        return round((finished - started).total_seconds(), 1)
    except ValueError:
        return None


@app.route('/b27-regime-adaptation/ping', methods=['GET'])
def b27_regime_adaptation_ping():
    """Instant health check for B27 regime routes (no CSV load)."""
    return jsonify({'ok': True, 'service': 'b27-regime-adaptation'})


@app.route('/b27-regime-sensors', methods=['GET'])
def b27_regime_sensors():
    """List strain sensors for a regime dataset (fast; no training)."""
    try:
        source_id = str(request.args.get('source', 'b27')).strip().lower()
        payload = list_b27_strain_sensors(_BACKEND_DIR, source_id=source_id)
        if payload.get('error'):
            return jsonify(payload), 400
        return jsonify(payload)
    except Exception as e:
        logger.error(f'Error in b27_regime_sensors: {e}')
        return jsonify({'error': str(e)}), 500


def _parse_b27_regime_params():
    from analysis.b27_regime_service import REGIME_SOURCE_IDS

    source_id = str(request.args.get('source', 'b27')).strip().lower()
    if source_id not in REGIME_SOURCE_IDS:
        return None, (jsonify({
            'error': (
                f'Unsupported source "{source_id}". '
                f'Use one of: {", ".join(sorted(REGIME_SOURCE_IDS))}.'
            ),
        }), 400)
    sensor = request.args.get('sensor')
    if not sensor or not str(sensor).strip():
        listing = list_b27_strain_sensors(_BACKEND_DIR, source_id=source_id)
        return None, (jsonify({
            'error': (
                'sensor query parameter is required (e.g. sensor=Strain(1)). '
                'Select one sensor per run.'
            ),
            'available_sensors': listing.get('sensors', []),
        }), 400)
    try:
        sequence_length = int(request.args.get('sequence_length', 6))
    except ValueError:
        return None, (jsonify({'error': 'sequence_length must be an integer.'}), 400)
    if sequence_length < 3:
        return None, (jsonify({'error': 'sequence_length must be >= 3.'}), 400)
    return {
        'source': source_id,
        'sensor': str(sensor).strip(),
        'sequence_length': sequence_length,
    }, None


def _parse_bool_arg(name: str, default: bool = False) -> bool:
    raw = request.args.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ('1', 'true', 'yes', 'on')


def _parse_b27_rolling_params():
    from analysis.b27_regime_rolling_service import (
        ROLLING_WINDOW_SCHEMES,
        _normalize_rolling_scheme,
    )

    params, err = _parse_b27_regime_params()
    if err:
        return None, err
    window_scheme = str(request.args.get('window_scheme', '2mo_15d')).strip().lower()
    try:
        window_scheme = _normalize_rolling_scheme(window_scheme)
    except ValueError as exc:
        return None, (jsonify({
            'error': str(exc),
            'available_schemes': list(ROLLING_WINDOW_SCHEMES.keys()),
        }), 400)
    params['window_scheme'] = window_scheme
    params['include_zeroed'] = _parse_bool_arg('include_zeroed', False)
    return params, None


@app.route('/b27-regime-adaptation/start', methods=['GET', 'POST'])
def b27_regime_adaptation_start():
    """Start background training; returns immediately with job_id (no proxy timeout)."""
    try:
        params, err = _parse_b27_regime_params()
        if err:
            return err
        job_id = start_regime_job(
            _BACKEND_DIR,
            sensor=params['sensor'],
            sequence_length=params['sequence_length'],
            source_id=params['source'],
        )
        return jsonify({
            'job_id': job_id,
            'status': 'pending',
            'sensor': params['sensor'],
            'source': params['source'],
            'poll_url': f'/b27-regime-adaptation/status/{job_id}',
        })
    except Exception as e:
        logger.error(f'Error in b27_regime_adaptation_start: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/b27-regime-adaptation/status/<job_id>', methods=['GET'])
def b27_regime_adaptation_status(job_id):
    """Poll job status; returns full result when complete."""
    try:
        job = get_regime_job(job_id)
        if job is None:
            return jsonify({'error': 'Unknown or expired job_id.', 'job_id': job_id}), 404
        status = job.get('status')
        if status in ('pending', 'running'):
            return jsonify({
                'job_id': job_id,
                'status': status,
                'sensor': job.get('sensor'),
                'created': job.get('created'),
                'started': job.get('started'),
                'elapsed_seconds': _regime_job_elapsed_seconds(job),
            })
        if status == 'error':
            result = job.get('result') or {}
            return jsonify({
                'job_id': job_id,
                'status': 'error',
                'error': job.get('error') or result.get('error') or 'Job failed',
                'result': result,
                'processing_seconds': _regime_job_elapsed_seconds(job),
                'started': job.get('started'),
                'finished': job.get('finished'),
            }), 400
        return jsonify({
            'job_id': job_id,
            'status': 'complete',
            'result': job.get('result'),
            'processing_seconds': _regime_job_elapsed_seconds(job),
            'started': job.get('started'),
            'finished': job.get('finished'),
        })
    except Exception as e:
        logger.error(f'Error in b27_regime_adaptation_status: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/b27-regime-adaptation', methods=['GET'])
def b27_regime_adaptation():
    """Sync run (localhost only); prefer /start + /status behind Apache."""
    try:
        params, err = _parse_b27_regime_params()
        if err:
            return err
        if request.args.get('async', '').lower() in ('1', 'true', 'yes'):
            job_id = start_regime_job(
                _BACKEND_DIR,
                sensor=params['sensor'],
                sequence_length=params['sequence_length'],
                source_id=params['source'],
            )
            return jsonify({
                'job_id': job_id,
                'status': 'pending',
                'poll_url': f'/b27-regime-adaptation/status/{job_id}',
            }), 202

        payload = run_b27_regime_adaptation(
            _BACKEND_DIR,
            sensor=params['sensor'],
            sequence_length=params['sequence_length'],
            source_id=params['source'],
        )
        if payload.get('error'):
            return jsonify(payload), 400
        return jsonify(payload)
    except Exception as e:
        logger.error(f'Error in b27_regime_adaptation: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/b27-regime-rolling/ping', methods=['GET'])
def b27_regime_rolling_ping():
    return jsonify({'ok': True, 'service': 'b27-regime-rolling'})


@app.route('/b27-regime-rolling/schemes', methods=['GET'])
def b27_regime_rolling_schemes():
    from analysis.b27_regime_rolling_service import list_rolling_window_schemes
    return jsonify({'schemes': list_rolling_window_schemes()})


@app.route('/b27-regime-rolling/start', methods=['GET', 'POST'])
def b27_regime_rolling_start():
    """Start rolling walk-forward job (window scheme selectable)."""
    try:
        params, err = _parse_b27_rolling_params()
        if err:
            return err
        job_id = start_rolling_regime_job(
            _BACKEND_DIR,
            sensor=params['sensor'],
            sequence_length=params['sequence_length'],
            source_id=params['source'],
            window_scheme=params['window_scheme'],
            include_zeroed=params['include_zeroed'],
        )
        return jsonify({
            'job_id': job_id,
            'status': 'pending',
            'sensor': params['sensor'],
            'source': params['source'],
            'window_scheme': params['window_scheme'],
            'include_zeroed': params['include_zeroed'],
            'poll_url': f'/b27-regime-rolling/status/{job_id}',
        })
    except RollingJobBusy as busy:
        active = busy.active
        return jsonify({
            'error': str(busy),
            'job_id': active.get('job_id'),
            'status': active.get('status'),
            'sensor': active.get('sensor'),
            'window_scheme': active.get('window_scheme'),
        }), 409
    except Exception as e:
        logger.error(f'Error in b27_regime_rolling_start: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/b27-regime-rolling/status/<job_id>', methods=['GET'])
def b27_regime_rolling_status(job_id):
    try:
        job = get_rolling_regime_job(job_id)
        if job is None:
            return jsonify({'error': 'Unknown or expired job_id.', 'job_id': job_id}), 404
        status = job.get('status')
        if status in ('pending', 'running'):
            return jsonify({
                'job_id': job_id,
                'status': status,
                'sensor': job.get('sensor'),
                'created': job.get('created'),
                'started': job.get('started'),
                'elapsed_seconds': _regime_job_elapsed_seconds(job),
            })
        if status == 'error':
            result = job.get('result') or {}
            return jsonify({
                'job_id': job_id,
                'status': 'error',
                'error': job.get('error') or result.get('error') or 'Job failed',
                'result': result,
                'processing_seconds': _regime_job_elapsed_seconds(job),
                'started': job.get('started'),
                'finished': job.get('finished'),
            }), 400
        return jsonify({
            'job_id': job_id,
            'status': 'complete',
            'result': job.get('result'),
            'processing_seconds': _regime_job_elapsed_seconds(job),
            'started': job.get('started'),
            'finished': job.get('finished'),
        })
    except Exception as e:
        logger.error(f'Error in b27_regime_rolling_status: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/b27-regime-rolling', methods=['GET'])
def b27_regime_rolling():
    try:
        params, err = _parse_b27_rolling_params()
        if err:
            return err
        payload = run_b27_regime_rolling(
            _BACKEND_DIR,
            sensor=params['sensor'],
            sequence_length=params['sequence_length'],
            source_id=params['source'],
            window_scheme=params['window_scheme'],
            include_zeroed=params['include_zeroed'],
        )
        if payload.get('error'):
            return jsonify(payload), 400
        return jsonify(payload)
    except Exception as e:
        logger.error(f'Error in b27_regime_rolling: {e}')
        return jsonify({'error': str(e)}), 500


# --- Chatbot (RAG + tools over existing results; no model retrain) ---
@app.route('/chatbot/health', methods=['GET'])
def triage_health():
    try:
        from triage.agent import list_thesis_documents, _venv_ready
        from triage.ollama_client import probe_ollama
        from triage.paths import (
            OLLAMA_BASE_URL,
            OLLAMA_CHAT_MODEL,
            OLLAMA_EMBED_MODEL,
        )
        probe = probe_ollama(timeout=3.0)
        ollama_ok = bool(probe.get('ok') and probe.get('chat_model_ready'))
        degraded = not ollama_ok
        reason = None
        if not probe.get('ok'):
            reason = probe.get('error') or 'ollama_unreachable'
        elif not probe.get('chat_model_ready'):
            reason = f"chat model '{OLLAMA_CHAT_MODEL}' not pulled"
        elif not probe.get('embed_model_ready'):
            degraded = True
            reason = f"embed model '{OLLAMA_EMBED_MODEL}' not pulled"
        idx_err = _venv_ready()
        if idx_err:
            degraded = True
            reason = reason or idx_err
        return jsonify({
            'status': 'ok',
            'ollama_ok': ollama_ok,
            'ollama_reachable': bool(probe.get('ok')),
            'ollama_base': OLLAMA_BASE_URL,
            'ollama_model': OLLAMA_CHAT_MODEL,
            'ollama_embed_model': OLLAMA_EMBED_MODEL,
            'ollama_models': probe.get('models') or [],
            'chat_model_ready': bool(probe.get('chat_model_ready')),
            'embed_model_ready': bool(probe.get('embed_model_ready')),
            'degraded_mode': degraded,
            'reason': reason,
            'documents': list_thesis_documents(),
            'index_ok': idx_err is None,
            'index_error': idx_err,
        })
    except Exception as e:
        logger.error(f'triage_health: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/chatbot/seed', methods=['POST', 'GET'])
def triage_seed():
    try:
        from triage.agent import list_thesis_documents, _venv_ready
        err = _venv_ready()
        return jsonify({
            'ok': err is None,
            'message': err or 'Using frozen thesis Chroma index (300-word children).',
            'documents': list_thesis_documents(),
        })
    except Exception as e:
        logger.error(f'triage_seed: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/chatbot/documents', methods=['GET'])
def triage_documents():
    try:
        from triage.agent import list_thesis_documents
        return jsonify({'documents': list_thesis_documents()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/chatbot/upload', methods=['POST'])
def triage_upload():
    try:
        return jsonify({
            'error': 'Uploads are disabled. The chatbot uses the frozen local thesis index only.',
        }), 400
    except Exception as e:
        logger.error(f'triage_upload: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/chatbot/chat', methods=['POST'])
def triage_chat():
    try:
        from triage.agent import run_triage_chat
        payload = request.get_json(silent=True) or {}
        message = payload.get('message') or payload.get('question') or ''
        history = payload.get('history') or []
        result = run_triage_chat(message, history=history)
        status = 400 if result.get('error') and not result.get('answer') else 200
        return jsonify(result), status
    except Exception as e:
        logger.error(f'triage_chat: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/chatbot/agent', methods=['POST'])
def triage_agent():
    """ReAct agent over saved detector outputs. /chatbot/chat is unchanged."""
    enabled = os.environ.get('AGENT_ENABLED', 'false').strip().lower() in {'1', 'true', 'yes'}
    if not enabled:
        return jsonify({
            'error': 'Agent is disabled. Set AGENT_ENABLED=true.',
            'answer': '',
            'trace': [],
        }), 503
    payload = request.get_json(silent=True) or {}
    question = (payload.get('message') or payload.get('question') or '').strip()
    if not question:
        return jsonify({'error': 'Empty question', 'answer': '', 'trace': []}), 400
    from triage.agent import THESIS_RAG_DIR as thesis_dir, THESIS_RAG_PYTHON as python
    script = os.path.join(thesis_dir, 'agent_react_once.py')
    env = os.environ.copy()
    env['PYTHONPATH'] = thesis_dir
    env['AGENT_ENABLED'] = 'true'
    try:
        proc = subprocess.run(
            [python, script],
            cwd=thesis_dir,
            env=env,
            input=json.dumps({'question': question}),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return jsonify({'error': 'Agent timed out', 'answer': '', 'trace': []}), 504
    raw = (proc.stdout or '').strip()
    try:
        result = json.loads(raw.splitlines()[-1]) if raw else {}
    except json.JSONDecodeError:
        result = {}
    if proc.returncode != 0 and not result.get('answer'):
        logger.error(
            'triage_agent failed rc=%s err=%s stderr=%s',
            proc.returncode, result.get('error'), (proc.stderr or '')[-2000:],
        )
        return jsonify({
            'error': 'The agent failed. See the backend log for details.',
            'answer': '',
            'trace': result.get('trace') or [],
        }), 500
    # Full tool results stay in thesis_rag/agent/run_log.jsonl; the browser gets
    # tool names, arguments, sizes and errors only.
    trace = [
        {key: value for key, value in step.items() if key != 'result'}
        for step in (result.get('trace') or [])
        if isinstance(step, dict)
    ]
    return jsonify({
        'answer': result.get('answer') or '',
        'trace': trace,
        'steps': result.get('steps'),
        'hit_max_steps': result.get('hit_max_steps'),
        'latency_s': result.get('latency_s'),
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, threaded=True)

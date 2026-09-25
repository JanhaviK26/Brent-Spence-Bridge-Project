from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
import os
import sys
import re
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
from model.autoencoder import StrainAutoencoder, set_seed, ff_align_to_block_ends
from model.lstm_autoencoder import LSTM_SEQUENCE_OVERLAP, StrainLSTMAutoencoder, lstm_pick_window_end_values, lstm_window_end_indices

# Set random seed for reproducibility
RANDOM_SEED = 42
set_seed(RANDOM_SEED)

app = Flask(__name__)
CORS(app)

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


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, threaded=True)

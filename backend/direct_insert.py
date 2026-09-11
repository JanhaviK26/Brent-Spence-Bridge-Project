#!/usr/bin/env python3
"""
Direct File Insertion Script for Brent Spence Project
This script allows direct insertion of CSV files into the database.
"""

import os
import sys
import pandas as pd
import mysql.connector
import argparse
import logging
from datetime import datetime

# Add the backend directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.db import get_db_connection
from etl.column_mapping import normalize_logger_dataframe

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

INVALID_SENSOR_VALUES = {-9999.0, -99999.0}


def clear_tables(pier_num, table_type='all'):
    """Clear existing data from pier-specific tables"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        status_table = f"pier{pier_num}_status_data"
        strain_table = f"pier{pier_num}_strain_data"
        temperature_table = f"pier{pier_num}_temperature_data"
        panel_temp_table = f"pier{pier_num}_panel_temp_data"
        
        # Clear only the specified table type
        if table_type in ['all', 'status', 'battery', 'battv']:
            try:
                cursor.execute(f"DELETE FROM {status_table}")
                logger.info(f"Cleared {status_table} table")
            except mysql.connector.Error as e:
                if e.errno != 1146:  # Table doesn't exist error
                    raise
                logger.info(f"{status_table} table doesn't exist, skipping clear")
        
        if table_type in ['all', 'strain']:
            try:
                cursor.execute(f"DELETE FROM {strain_table}")
                logger.info(f"Cleared {strain_table} table")
            except mysql.connector.Error as e:
                if e.errno != 1146:  # Table doesn't exist error
                    raise
                logger.info(f"{strain_table} table doesn't exist, skipping clear")

        if table_type in ['all', 'temperature', 'temp']:
            try:
                cursor.execute(f"DELETE FROM {temperature_table}")
                logger.info(f"Cleared {temperature_table} table")
            except mysql.connector.Error as e:
                if e.errno != 1146:
                    raise
                logger.info(f"{temperature_table} table doesn't exist, skipping clear")

        if table_type in ['all', 'panel_temp', 'panel']:
            try:
                cursor.execute(f"DELETE FROM {panel_temp_table}")
                logger.info(f"Cleared {panel_temp_table} table")
            except mysql.connector.Error as e:
                if e.errno != 1146:
                    raise
                logger.info(f"{panel_temp_table} table doesn't exist, skipping clear")
        
        conn.commit()
        cursor.close()
        conn.close()
        logger.info(f"Successfully cleared {table_type} table(s) for pier {pier_num}")
    except Exception as e:
        logger.error(f"Error clearing tables: {str(e)}")
        raise

def create_tables(pier_num):
    """Create pier-specific tables if they don't exist"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        status_table = f"pier{pier_num}_status_data"
        strain_table = f"pier{pier_num}_strain_data"
        temperature_table = f"pier{pier_num}_temperature_data"
        panel_temp_table = f"pier{pier_num}_panel_temp_data"
        
        # Create status_data table for this pier
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {status_table} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DATETIME(3),
                status_value FLOAT
            )
        """)
        
        # Create strain_data table for this pier
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {strain_table} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DATETIME(3),
                strain_type VARCHAR(20),
                strain_value FLOAT
            )
        """)

        # Create temperature_data table for this pier (TT(1), TT(2), ...)
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {temperature_table} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DATETIME(3),
                temp_type VARCHAR(20),
                temp_value FLOAT
            )
        """)

        # Panel temperature (single logger channel, e.g. Panel_Temp)
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {panel_temp_table} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DATETIME(3),
                panel_temp FLOAT
            )
        """)
        
        conn.commit()
        cursor.close()
        conn.close()
        logger.info(f"Successfully created/verified database tables for pier {pier_num}")
    except Exception as e:
        logger.error(f"Error creating tables: {str(e)}")
        raise

def insert_status_data(file_path, pier_num):
    """Insert status data from CSV file into pier-specific table"""
    logger.info(f"Processing status data from: {file_path} for pier {pier_num}")
    
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Successfully read CSV file. Columns found: {df.columns.tolist()}")
        logger.info(f"Number of rows in CSV: {len(df)}")
    except Exception as e:
        logger.error(f"Error reading CSV file: {str(e)}")
        raise
    
    # Ensure required columns exist
    if 'TIMESTAMP' not in df.columns:
        logger.error("TIMESTAMP column not found in CSV")
        raise ValueError("TIMESTAMP column not found in CSV")
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    success_count = 0
    error_count = 0
    values_to_insert = []
    batch_size = 1000
    
    for index, row in df.iterrows():
        try:
            # Parse timestamp
            timestamp_str = str(row['TIMESTAMP'])
            try:
                timestamp = pd.to_datetime(timestamp_str)
                mysql_timestamp = timestamp.strftime('%Y-%m-%d %H:%M:%S')
            except Exception as e:
                logger.error(f"Error parsing timestamp {timestamp_str}: {str(e)}")
                error_count += 1
                continue
            
            # Read status from hardware logger CSV voltage columns (headers unchanged)
            status_value = None
            preferred_status = ['Master_Voltage', 'BattV_Min', 'AVW1_Voltage', 'BattV', 'Battery']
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
                
            if pd.isna(status_value) or status_value <= 0:
                error_count += 1
                continue
                
            values_to_insert.append((mysql_timestamp, status_value))
            success_count += 1
            
            # Batch insert
            if len(values_to_insert) >= batch_size:
                status_table = f"pier{pier_num}_status_data"
                cursor.executemany(
                    f"INSERT INTO {status_table} (timestamp, status_value) VALUES (%s, %s)",
                    values_to_insert
                )
                conn.commit()
                values_to_insert = []
                
        except (ValueError, KeyError) as e:
            logger.error(f"Error processing status data at row {index}: {str(e)}")
            error_count += 1
        except Exception as e:
            logger.error(f"Error processing row {index}: {str(e)}")
            error_count += 1
            continue
    
    # Insert any remaining records
    try:
        status_table = f"pier{pier_num}_status_data"
        if values_to_insert:
            cursor.executemany(
                f"INSERT INTO {status_table} (timestamp, status_value) VALUES (%s, %s)",
                values_to_insert
            )
            conn.commit()
        
        # Verify data was inserted
        cursor.execute(f"SELECT COUNT(*) FROM {status_table}")
        count = cursor.fetchone()[0]
        logger.info(f"Verified {count} records in {status_table} table")
        
    except Exception as e:
        logger.error(f"Error inserting data: {str(e)}")
        raise
    finally:
        cursor.close()
        conn.close()
    
    logger.info(f"Status data processing complete. Success: {success_count}, Errors: {error_count}")
    return success_count, error_count, count


# Backward-compatible alias
insert_battery_data = insert_status_data

def insert_strain_data(file_path, pier_num):
    """Insert strain data from CSV file into pier-specific table"""
    logger.info(f"Processing strain data from: {file_path} for pier {pier_num}")
    
    try:
        df = normalize_logger_dataframe(pd.read_csv(file_path))
        logger.info(f"Successfully read CSV file. Columns found: {df.columns.tolist()}")
        logger.info(f"Number of rows in CSV: {len(df)}")
    except Exception as e:
        logger.error(f"Error reading CSV file: {str(e)}")
        raise
    
    # Ensure required columns exist
    if 'TIMESTAMP' not in df.columns:
        logger.error("TIMESTAMP column not found in CSV")
        raise ValueError("TIMESTAMP column not found in CSV")
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    success_count = 0
    error_count = 0
    values_to_insert = []
    batch_size = 1000
    
    for index, row in df.iterrows():
        try:
            # Parse timestamp
            timestamp_str = str(row['TIMESTAMP'])
            try:
                timestamp = pd.to_datetime(timestamp_str)
                mysql_timestamp = timestamp.strftime('%Y-%m-%d %H:%M:%S')
            except Exception as e:
                logger.error(f"Error parsing timestamp {timestamp_str}: {str(e)}")
                error_count += 1
                continue
            
            # Process all strain columns
            strain_columns = [col for col in df.columns if col.startswith('Strain(')]
            for strain_col in strain_columns:
                try:
                    strain_value = float(row[strain_col])
                    if pd.isna(strain_value) or strain_value in INVALID_SENSOR_VALUES:
                        continue
                    
                    values_to_insert.append((mysql_timestamp, strain_col, strain_value))
                    success_count += 1
                    
                    # Batch insert
                    if len(values_to_insert) >= batch_size:
                        strain_table = f"pier{pier_num}_strain_data"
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
            logger.error(f"Error processing row {index}: {str(e)}")
            error_count += 1
            continue
    
    # Insert any remaining records
    try:
        strain_table = f"pier{pier_num}_strain_data"
        if values_to_insert:
            cursor.executemany(
                f"INSERT INTO {strain_table} (timestamp, strain_type, strain_value) VALUES (%s, %s, %s)",
                values_to_insert
            )
            conn.commit()
        
        # Verify data was inserted
        cursor.execute(f"SELECT COUNT(*) FROM {strain_table}")
        count = cursor.fetchone()[0]
        logger.info(f"Verified {count} records in {strain_table} table")
        
    except Exception as e:
        logger.error(f"Error inserting data: {str(e)}")
        raise
    finally:
        cursor.close()
        conn.close()
    
    logger.info(f"Strain data processing complete. Success: {success_count}, Errors: {error_count}")
    return success_count, error_count, count


def insert_temperature_data(file_path, pier_num):
    """Insert temperature data (TT(n)) from CSV into pier-specific table"""
    logger.info(f"Processing temperature data from: {file_path} for pier {pier_num}")

    try:
        df = normalize_logger_dataframe(pd.read_csv(file_path))
        logger.info(f"Successfully read CSV file. Columns found: {df.columns.tolist()}")
        logger.info(f"Number of rows in CSV: {len(df)}")
    except Exception as e:
        logger.error(f"Error reading CSV file: {str(e)}")
        raise

    if 'TIMESTAMP' not in df.columns:
        logger.error("TIMESTAMP column not found in CSV")
        raise ValueError("TIMESTAMP column not found in CSV")

    conn = get_db_connection()
    cursor = conn.cursor()

    success_count = 0
    error_count = 0
    values_to_insert = []
    batch_size = 1000
    temperature_table = f"pier{pier_num}_temperature_data"
    temp_columns = [col for col in df.columns if str(col).startswith('TT(')]

    if not temp_columns:
        logger.error("No TT(n) temperature columns found in CSV after normalization")
        cursor.close()
        conn.close()
        raise ValueError("No TT(n) temperature columns found in CSV")

    for index, row in df.iterrows():
        try:
            timestamp_str = str(row['TIMESTAMP'])
            try:
                timestamp = pd.to_datetime(timestamp_str)
                mysql_timestamp = timestamp.strftime('%Y-%m-%d %H:%M:%S')
            except Exception as e:
                logger.error(f"Error parsing timestamp {timestamp_str}: {str(e)}")
                error_count += 1
                continue

            for temp_col in temp_columns:
                try:
                    temp_value = float(row[temp_col])
                    if pd.isna(temp_value) or temp_value in INVALID_SENSOR_VALUES:
                        continue

                    values_to_insert.append((mysql_timestamp, temp_col, temp_value))
                    success_count += 1

                    if len(values_to_insert) >= batch_size:
                        cursor.executemany(
                            f"INSERT INTO {temperature_table} (timestamp, temp_type, temp_value) VALUES (%s, %s, %s)",
                            values_to_insert
                        )
                        conn.commit()
                        values_to_insert = []

                except (ValueError, KeyError) as e:
                    logger.error(f"Error processing temperature at row {index}, column {temp_col}: {str(e)}")
                    error_count += 1

        except Exception as e:
            logger.error(f"Error processing row {index}: {str(e)}")
            error_count += 1
            continue

    try:
        if values_to_insert:
            cursor.executemany(
                f"INSERT INTO {temperature_table} (timestamp, temp_type, temp_value) VALUES (%s, %s, %s)",
                values_to_insert
            )
            conn.commit()

        cursor.execute(f"SELECT COUNT(*) FROM {temperature_table}")
        count = cursor.fetchone()[0]
        logger.info(f"Verified {count} records in {temperature_table} table")

    except Exception as e:
        logger.error(f"Error inserting temperature data: {str(e)}")
        raise
    finally:
        cursor.close()
        conn.close()

    logger.info(f"Temperature data processing complete. Success: {success_count}, Errors: {error_count}")
    return success_count, error_count, count


def _pick_panel_temp_column(columns):
    preferred = ['Panel_Temp', 'PanelTemp', 'Panel_Temperature', 'Panel Temperature']
    col_list = list(columns)
    for name in preferred:
        if name in col_list:
            return name
    for col in col_list:
        lower = str(col).lower().replace(' ', '_')
        if 'panel' in lower and 'temp' in lower:
            return col
    return None


def insert_panel_temp_data(file_path, pier_num):
    """Insert Panel_Temp from CSV into pier-specific panel_temp table."""
    logger.info(f"Processing panel temperature from: {file_path} for pier {pier_num}")

    try:
        df = normalize_logger_dataframe(pd.read_csv(file_path))
        logger.info(f"Successfully read CSV file. Columns found: {df.columns.tolist()}")
    except Exception as e:
        logger.error(f"Error reading CSV file: {str(e)}")
        raise

    if 'TIMESTAMP' not in df.columns:
        raise ValueError("TIMESTAMP column not found in CSV")

    panel_col = _pick_panel_temp_column(df.columns)
    if panel_col is None:
        raise ValueError("No Panel_Temp column found in CSV")

    conn = get_db_connection()
    cursor = conn.cursor()
    panel_temp_table = f"pier{pier_num}_panel_temp_data"
    success_count = 0
    error_count = 0
    values_to_insert = []
    batch_size = 1000

    for index, row in df.iterrows():
        try:
            timestamp = pd.to_datetime(str(row['TIMESTAMP']), errors='coerce')
            if pd.isna(timestamp):
                error_count += 1
                continue
            mysql_timestamp = timestamp.strftime('%Y-%m-%d %H:%M:%S')
            value = float(row[panel_col])
            if pd.isna(value) or value in INVALID_SENSOR_VALUES:
                continue
            values_to_insert.append((mysql_timestamp, value))
            success_count += 1
            if len(values_to_insert) >= batch_size:
                cursor.executemany(
                    f"INSERT INTO {panel_temp_table} (timestamp, panel_temp) VALUES (%s, %s)",
                    values_to_insert,
                )
                conn.commit()
                values_to_insert = []
        except Exception as e:
            logger.error(f"Error processing panel temp row {index}: {e}")
            error_count += 1

    try:
        if values_to_insert:
            cursor.executemany(
                f"INSERT INTO {panel_temp_table} (timestamp, panel_temp) VALUES (%s, %s)",
                values_to_insert,
            )
            conn.commit()
        cursor.execute(f"SELECT COUNT(*) FROM {panel_temp_table}")
        count = cursor.fetchone()[0]
        logger.info(f"Verified {count} records in {panel_temp_table}")
    finally:
        cursor.close()
        conn.close()

    logger.info(f"Panel temperature processing complete. Success: {success_count}, Errors: {error_count}")
    return success_count, error_count, count


def main():
    parser = argparse.ArgumentParser(description='Insert CSV files directly into the database')
    parser.add_argument('file_path', help='Path to CSV file')
    parser.add_argument(
        '--type',
        choices=['status', 'battv', 'strain', 'temperature', 'panel_temp'],
        required=True,
        help='Data type (status, strain, temperature, or panel_temp)',
    )
    parser.add_argument('--pier', type=int, choices=[1, 2, 3, 4], required=True, help='Pier number (1–4)')
    parser.add_argument('--clear', action='store_true', help='Clear existing data before insertion')
    parser.add_argument('--no-clear', action='store_true', help='Do not clear existing data (default behavior)')
    
    args = parser.parse_args()
    
    # Check if file exists
    if not os.path.exists(args.file_path):
        logger.error(f"File not found: {args.file_path}")
        sys.exit(1)
    
    try:
        # Create tables if they don't exist
        create_tables(args.pier)
        
        # Clear existing data if requested (only the table being inserted)
        if args.clear:
            clear_tables(args.pier, args.type)
        
        # Process the file based on type
        if args.type in ('status', 'battv'):
            success_count, error_count, db_count = insert_status_data(args.file_path, args.pier)
            label = 'Status'
        elif args.type == 'temperature':
            success_count, error_count, db_count = insert_temperature_data(args.file_path, args.pier)
            label = 'Temperature'
        elif args.type == 'panel_temp':
            success_count, error_count, db_count = insert_panel_temp_data(args.file_path, args.pier)
            label = 'Panel temperature'
        else:
            success_count, error_count, db_count = insert_strain_data(args.file_path, args.pier)
            label = 'Strain'

        print(f"\n✅ {label} data insertion completed for Pier {args.pier}!")
        print(f"   Successfully processed: {success_count} rows")
        print(f"   Errors: {error_count} rows")
        print(f"   Total records in database: {db_count}")
        
        if success_count == 0:
            logger.error("No valid data rows were processed. Please check your file format and column names.")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()

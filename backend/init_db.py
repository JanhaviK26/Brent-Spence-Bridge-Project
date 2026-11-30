import mysql.connector
import logging
import os
import sys

# Add the backend directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import functions from direct_insert.py for data insertion
from direct_insert import insert_status_data, insert_strain_data, insert_temperature_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def init_database():
    try:
        # First connect without database
        logger.info("Connecting to MySQL...")
        conn = mysql.connector.connect(
            host="db",
            user="root",
            password=os.environ.get("MYSQL_ROOT_PASSWORD", "")
        )
        cursor = conn.cursor()

        # Create database if it doesn't exist
        logger.info("Creating database if it doesn't exist...")
        cursor.execute("DROP DATABASE IF EXISTS brent_db1")  # Reset database
        cursor.execute("CREATE DATABASE brent_db1")
        cursor.execute("USE brent_db1")
        logger.info("Using database brent_db1")

        # Create tables for each pier
        logger.info("Creating tables for all piers...")
        
        for pier_num in [1, 2, 3, 4]:
            status_table = f"pier{pier_num}_status_data"
            strain_table = f"pier{pier_num}_strain_data"
            temperature_table = f"pier{pier_num}_temperature_data"
            
            # Create status_data table for this pier
            cursor.execute(f"""
                CREATE TABLE {status_table} (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    status_value FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            logger.info(f"{status_table} table created")

            # Create strain_data table for this pier
            cursor.execute(f"""
                CREATE TABLE {strain_table} (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    strain_type VARCHAR(20),
                    strain_value FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            logger.info(f"{strain_table} table created")

            # Create temperature_data table for this pier
            cursor.execute(f"""
                CREATE TABLE {temperature_table} (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp DATETIME(3),
                    temp_type VARCHAR(20),
                    temp_value FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            logger.info(f"{temperature_table} table created")

            # Add indexes for better performance
            cursor.execute(f"CREATE INDEX idx_{status_table}_timestamp ON {status_table}(timestamp)")
            cursor.execute(f"CREATE INDEX idx_{strain_table}_timestamp ON {strain_table}(timestamp)")
            cursor.execute(f"CREATE INDEX idx_{strain_table}_type ON {strain_table}(strain_type)")
            cursor.execute(f"CREATE INDEX idx_{temperature_table}_timestamp ON {temperature_table}(timestamp)")
            cursor.execute(f"CREATE INDEX idx_{temperature_table}_type ON {temperature_table}(temp_type)")
            logger.info(f"Indexes created for pier {pier_num}")
        
        # Show tables for verification
        cursor.execute("SHOW TABLES")
        tables = cursor.fetchall()
        logger.info(f"Tables in database: {[table[0] for table in tables]}")

        cursor.close()
        conn.close()
        
        # Now insert data from CSV files using direct_insert functions
        logger.info("\n" + "="*50)
        logger.info("Starting data insertion from CSV files...")
        logger.info("="*50)
        
        # Define file paths for each pier (relative to project root)
        data_files = {
            1: {
                'status': 'data/endpier1/dataaaa1.csv',
                'strain': 'data/endpier1/dataaaa1.csv',
                'temperature': 'data/endpier1/dataaaa1.csv',
            },
            2: {
                'status': 'data/CR1000XESeries_TableL1 (1).csv',
                'strain': 'data/CR1000XESeries_TableL1 (1).csv',
                'temperature': 'data/CR1000XESeries_TableL1 (1).csv',
            },
            4: {
                'status': 'data/endpier4/B27.csv',
                'strain': 'data/endpier4/B27.csv',
                'temperature': 'data/endpier4/B27.csv',
            }
        }
        
        # Insert data for pier 1, pier 2, and end pier 4
        for pier_num in [1, 2, 4]:
            logger.info(f"\n{'='*50}")
            logger.info(f"Processing Pier {pier_num} data")
            logger.info(f"{'='*50}")
            
            files = data_files[pier_num]
            
            # Insert status data
            if files['status'] and os.path.exists(files['status']):
                logger.info(f"Inserting status data from {files['status']}")
                try:
                    success, errors, count = insert_status_data(files['status'], pier_num)
                    logger.info(f"Status data: Success={success}, Errors={errors}, Total in DB={count}")
                except Exception as e:
                    logger.error(f"Error inserting status data: {str(e)}")
            else:
                logger.warning(f"Status file not found: {files['status']}")
            
            # Insert strain data
            if files['strain'] and os.path.exists(files['strain']):
                logger.info(f"Inserting strain data from {files['strain']}")
                try:
                    success, errors, count = insert_strain_data(files['strain'], pier_num)
                    logger.info(f"Strain data: Success={success}, Errors={errors}, Total in DB={count}")
                except Exception as e:
                    logger.error(f"Error inserting strain data: {str(e)}")
            else:
                logger.warning(f"Strain file not found: {files['strain']}")

            # Insert temperature data
            if files.get('temperature') and os.path.exists(files['temperature']):
                logger.info(f"Inserting temperature data from {files['temperature']}")
                try:
                    success, errors, count = insert_temperature_data(files['temperature'], pier_num)
                    logger.info(f"Temperature data: Success={success}, Errors={errors}, Total in DB={count}")
                except Exception as e:
                    logger.error(f"Error inserting temperature data: {str(e)}")
            else:
                logger.warning(f"Temperature file not found: {files.get('temperature')}")
        
        logger.info("\n" + "="*50)
        logger.info("Database initialization and data insertion complete!")
        logger.info("="*50)
        return True

    except mysql.connector.Error as err:
        logger.error(f"Error initializing database: {err}")
        return False
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    init_database()

import logging
import sys
import os
from datetime import datetime

def get_logger(name: str, log_level: str = "INFO"):
    """
    Creates a configured logger with date and time formatting.
    
    Format: [YYYY-MM-DD HH:MM:SS] [LEVEL] [LoggerName]: Message
    """
    logger = logging.getLogger(name)
    
    # Set Level
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)
    
    # Check if handlers already exist to avoid duplicate logs
    if not logger.handlers:
        # Create Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        # Create Formatter
        # Format: [Date Time] [Level] [Module]: Message
        formatter = logging.Formatter(
            fmt='[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # Optional: File Handler (can be enabled if log_dir is passed)
        # For now, keeping it strictly to console/stdout as per general requirement
        
    return logger

# Example usage if run directly
if __name__ == "__main__":
    log = get_logger("TestLogger")
    log.info("This is an info message with timestamp.")
    log.warning("This is a warning.")
    log.error("This is an error.")

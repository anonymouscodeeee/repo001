import logging
from pathlib import Path

# Only needs to be called once in main
def init_logger(logger_obj:logging.Logger, level = logging.DEBUG, file_level = logging.DEBUG, consol_level = logging.DEBUG, logfile:str = None):
    # Set the overall level of the logger, here set to the lowest level DEBUG, only logs with a level greater than or equal to this level will be output
    logger_obj.setLevel(level)
    
    # Define the output format of the handler
    formatter = logging.Formatter('[%(asctime)s - %(filename)s, line:%(lineno)d] - %(levelname)s: %(message)s')
        
    # Create a handler for outputting to the console
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(consol_level)  # Switch for the log level output to the console, set to WARNING, meaning only WARNING and higher level logs will be output to the console

    # Add the handler to the logger
    logger_obj.addHandler(ch)
    
    # Create a handler for writing to a log file
    if logfile:
        if isinstance(logfile, str): logfile = Path(logfile)
        logfile.parent.mkdir(exist_ok=True, parents=True)
        logfile = str(logfile)        
        fh = logging.FileHandler(logfile, mode='a')  # Open the log file in append mode
        fh.setLevel(file_level)  # Switch for the log level output to the file, set to DEBUG, meaning only DEBUG and higher level logs will be output to the file
        
        fh.setFormatter(formatter)
        logger_obj.addHandler(fh)
    
# Global logger
logger = logging.getLogger('Figma2Code')



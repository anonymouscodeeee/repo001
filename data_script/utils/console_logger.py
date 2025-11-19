import os
import time
import logging
from abc import abstractmethod
from typing import Any
from datetime import datetime
from rich.console import Console
from rich.progress import Progress, TaskID, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.panel import Panel
from rich.table import Table
from rich.logging import RichHandler
from rich.text import Text

# ==================== Rich Console Initialization ====================
console = Console()

# Create custom progress bar style
def create_progress() -> Progress:
    """Create a unified progress bar style"""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(complete_style="green", finished_style="bright_green"),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[status]}[/dim]"),
        console=console,
        refresh_per_second=2
    )

# ==================== Logging System ====================
def setup_logging(log_name: str, output_dir: str) -> logging.Logger:
    """
    Set up an optimized logging system - focusing on errors, warnings, and statistics.
    
    Args:
        log_name (str): Logger name
        output_dir (str): Output directory path
        
    Returns:
        logging.Logger: Configured logger
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a log filename with a timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{log_name}_{timestamp}.log"
    log_path = os.path.join(output_dir, log_filename)
    
    # Create logger
    logger = logging.getLogger(log_name)
    logger.setLevel(logging.DEBUG)
    
    # Clear existing handlers (to avoid duplicate logs)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # Create console handler - use Rich format, only show WARNING level and above
    console_handler = RichHandler(console=console, show_path=False, show_time=False)
    console_handler.setLevel(logging.WARNING)
    
    # Create a simplified formatter
    file_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(funcName)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    file_handler.setFormatter(file_formatter)
    
    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # Log the initialization of the logging system
    console.print(f"[dim]Log file: {log_filename}[/dim]")
    logger.info(f"=== Logging System Initialized - {timestamp} ===")
    
    return logger

# ==================== Base Class for Statistics ====================
class StatsBase:
    """Stage statistics"""
    def __init__(self, stats_name: str):
        self.stats_name = stats_name
        self.start_time = time.time()
        self.errors = []
    
    def add_error(self, error_msg: str):
        self.errors.append(error_msg)
    
    def finish(self):
        self.end_time = time.time()
        self.elapsed_time = self.end_time - self.start_time
    
    @abstractmethod
    def get_summary_table(self):
        pass
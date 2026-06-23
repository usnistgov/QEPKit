""" Logging related utilities """
import os, sys
import logging
from pathlib import Path
# previously used Manager for pickleability, had to swap to Queue for Windows OS
# from queue import SimpleQueue
from multiprocessing import Queue
from logging.handlers import QueueHandler, QueueListener

def setup_analysis_loggers(base_dir: Path, analysis_names: list):
    """
    Sets up a Queue, QueueListeners, and file handlers for each analysis.
    Returns (queue, listeners)
    """
    log_queue = Queue()
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = []
    for analysis_name in analysis_names:
        fh = logging.FileHandler(log_dir / f"{analysis_name}.log", mode='w')
        fmt = "[%(asctime)s] %(levelname)s - %(name)s: %(message)s"
        fh.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
        fh.addFilter(logging.Filter(analysis_name))
        handlers.append(fh)
    listener = QueueListener(log_queue, *handlers, respect_handler_level=True)
    listener.start()
    return log_queue, listener

def init_worker_logging(queue):
    """
    Initialize logging in a child process (Windows spawn-safe).
    """
    root = logging.getLogger()
    root.handlers.clear()         
    root.setLevel(logging.INFO)    
    root.addHandler(QueueHandler(queue))  
    try:
        main_script_path = sys.modules['__main__'].__file__
        base_dir = os.path.dirname(os.path.abspath(main_script_path))
    except (KeyError, AttributeError):
        base_dir = os.getcwd()
    log_dir = os.path.join(base_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)  
    return log_dir
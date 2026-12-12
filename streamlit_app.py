import sys
from pathlib import Path

# Tambahkan root folder ke Python path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.components.app import *  # atau panggil fungsi utama aplikasi
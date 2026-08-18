import re, string
from pathlib import Path
from typing import List, Union, Tuple, Optional


def generate_field_names():
    letters = string.ascii_uppercase
    letters = letters[letters.index('A'): letters.index('I')+1]
    numbers = range(1, 10)
    labels = [f"{l}{n}" for l in letters for n in numbers]
    return labels


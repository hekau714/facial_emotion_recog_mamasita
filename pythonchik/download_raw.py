# run this or download and unpack by hand on https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions

import os
from pathlib import Path
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = "."

# Download latest version
path = kagglehub.dataset_download("samithsachidanandan/human-face-emotions")

print("Path to dataset files:", path)

# should download to "./datasets/samithsachidanandan/human-face-emotions/versions/2/Data"
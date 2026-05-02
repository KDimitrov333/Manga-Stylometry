"""Quick diagnostic: download 5 pages from a failing chapter and print filter results."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from api_client import MangaDexClient
from download_pages import is_too_small, is_colored_page
import cv2
import numpy as np

client = MangaDexClient()

# Chainsaw Man ch2 — got 0/29 saved
chapter_id = "645947a6-d139-4a73-a1fb-bd7b543adffe"

data = client.get(f"/at-home/server/{chapter_id}")
if not data:
    print("Failed to get server info")
    sys.exit(1)

base_url = data["baseUrl"]
chapter_hash = data["chapter"]["hash"]
filenames = data["chapter"]["data"][:5]  # only first 5 pages

for i, filename in enumerate(filenames):
    img_url = f"{base_url}/data/{chapter_hash}/{filename}"
    img_bytes = client.download_image(img_url)
    if img_bytes is None:
        print(f"  Page {i}: DOWNLOAD FAILED")
        continue

    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        print(f"  Page {i}: DECODE FAILED")
        continue

    h, w = img.shape[:2]
    min_dim = min(h, w)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_var = float(np.var(hsv[:, :, 1]))
    hue_var = float(np.var(hsv[:, :, 0]))

    res_fail = "FAIL" if min_dim < 1200 else "pass"
    chroma_fail = "FAIL" if max(sat_var, hue_var) > 500 else "pass"

    print(f"  Page {i}: {w}x{h} min_dim={min_dim} [{res_fail}] | sat_var={sat_var:.0f} hue_var={hue_var:.0f} [{chroma_fail}]")

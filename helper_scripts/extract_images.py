import os
import time
import requests

# Directory resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data', 'raw'))

API_BASE = "https://api.mangadex.org"
DELAY = 0.5 # Strict adherence to MangaDex 5 req/sec limit

# The specific series to target per author to ensure stylistic variance
TARGETS = {
    "Kentaro Miura": ["Berserk", "Gigantomakhia"],
    "Tatsuki Fujimoto": ["Chainsaw Man", "Fire Punch"],
    "Takeshi Obata": ["Death Note", "Bakuman", "Platinum End"],
    "Yusuke Murata": ["One Punch-Man", "Eyeshield 21"]
}

def make_request(url, params=None):
    time.sleep(DELAY)
    response = requests.get(url, params=params)
    if response.status_code == 200:
        return response.json()
    print(f"    [!] API Error {response.status_code} at {url}")
    return None

def get_manga_id(title):
    """Searches MangaDex for the specific series title and returns its UUID."""
    params = {"title": title, "limit": 1}
    data = make_request(f"{API_BASE}/manga", params)
    if data and data.get("data"):
        return data["data"][0]["id"]
    return None

def get_unique_chapters(manga_id, target_count=30):
    """Fetches English chapters, ensuring we don't get duplicates from different groups."""
    chapters_to_download = []
    seen_chapter_numbers = set()
    offset = 0

    while len(chapters_to_download) < target_count:
        params = {
            "translatedLanguage[]": ["en"],
            "limit": 100,
            "offset": offset,
            "order[chapter]": "asc"
        }
        data = make_request(f"{API_BASE}/manga/{manga_id}/feed", params)
        
        if not data or not data.get("data"):
            break # No more chapters available
            
        for chap in data["data"]:
            chap_num = chap["attributes"]["chapter"]
            
            # Skip oneshots or missing numbers, and prevent duplicate chapter downloads
            if chap_num and chap_num not in seen_chapter_numbers:
                seen_chapter_numbers.add(chap_num)
                chapters_to_download.append(chap["id"])
                
                if len(chapters_to_download) >= target_count:
                    break
                    
        offset += 100
        if offset >= data.get("total", 0):
            break
            
    return chapters_to_download

def download_images(chapter_id, series_dir):
    """Hits the MangaDex @Home Network to securely download the actual image arrays."""
    data = make_request(f"{API_BASE}/at-home/server/{chapter_id}")
    if not data:
        return

    base_url = data.get("baseUrl")
    chapter_hash = data["chapter"]["hash"]
    filenames = data["chapter"]["data"]

    for i, filename in enumerate(filenames):
        img_url = f"{base_url}/data/{chapter_hash}/{filename}"
        img_path = os.path.join(series_dir, f"{chapter_id}_{i:03d}.jpg")
        
        if os.path.exists(img_path):
            continue
            
        time.sleep(DELAY)
        img_response = requests.get(img_url)
        if img_response.status_code == 200:
            with open(img_path, 'wb') as f:
                f.write(img_response.content)
            print(f"      Downloaded: Page {i:03d}")
        else:
            print(f"      [!] Failed to download: {img_url}")

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    
    for author, series_list in TARGETS.items():
        print(f"\n========================================")
        print(f"Processing Author: {author}")
        print(f"========================================")
        
        author_dir = os.path.join(RAW_DIR, author)
        os.makedirs(author_dir, exist_ok=True)
        
        for series_title in series_list:
            print(f"\n  -> Searching for: {series_title}")
            manga_id = get_manga_id(series_title)
            
            if not manga_id:
                print(f"  [!] Could not find UUID for {series_title}")
                continue
                
            series_dir = os.path.join(author_dir, series_title.replace(" ", "_"))
            os.makedirs(series_dir, exist_ok=True)
            
            # Fetch up to 20 unique chapters per series to build our dataset
            chapter_ids = get_unique_chapters(manga_id, target_count=20)
            print(f"  -> Found {len(chapter_ids)} unique English chapters. Beginning download...")
            
            for cid in chapter_ids:
                print(f"    -> Fetching Chapter UUID: {cid}")
                download_images(cid, series_dir)

if __name__ == "__main__":
    main()
"""Script to download NASA C-MAPSS dataset."""

import os
import requests
from pathlib import Path

DATASET_URLs = {
    'FD001': {
        'train': 'https://ti.arc.nasa.gov/c-mapss/data/train_FD001.txt',
        'test': 'https://ti.arc.nasa.gov/c-mapss/data/test_FD001.txt',
        'rul': 'https://ti.arc.nasa.gov/c-mapss/data/RUL_FD001.txt',
    },
    'FD002': {
        'train': 'https://ti.arc.nasa.gov/c-mapss/data/train_FD002.txt',
        'test': 'https://ti.arc.nasa.gov/c-mapss/data/test_FD002.txt',
        'rul': 'https://ti.arc.nasa.gov/c-mapss/data/RUL_FD002.txt',
    },
    'FD003': {
        'train': 'https://ti.arc.nasa.gov/c-mapss/data/train_FD003.txt',
        'test': 'https://ti.arc.nasa.gov/c-mapss/data/test_FD003.txt',
        'rul': 'https://ti.arc.nasa.gov/c-mapss/data/RUL_FD003.txt',
    },
    'FD004': {
        'train': 'https://ti.arc.nasa.gov/c-mapss/data/train_FD004.txt',
        'test': 'https://ti.arc.nasa.gov/c-mapss/data/test_FD004.txt',
        'rul': 'https://ti.arc.nasa.gov/c-mapss/data/RUL_FD004.txt',
    },
}


def download_file(url, filepath):
    """Download a file from URL to filepath."""
    try:
        print(f"Downloading {url}...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(filepath, 'w') as f:
            f.write(response.text)
        print(f"✓ Saved to {filepath}")
        return True
    except requests.RequestException as e:
        print(f"✗ Error: {e}")
        return False


def download_dataset(dataset_name='FD001'):
    """Download NASA C-MAPSS dataset."""
    if dataset_name not in DATASET_URLs:
        print(f"Unknown dataset: {dataset_name}")
        return
    data_dir = Path(__file__).parent
    data_dir.mkdir(parents=True, exist_ok=True)
    urls = DATASET_URLs[dataset_name]
    print(f"\nDownloading {dataset_name} dataset...")
    print("="*60)
    for file_type, url in urls.items():
        filename = f"{file_type.upper()}_{dataset_name}.txt"
        filepath = data_dir / filename
        if filepath.exists():
            print(f"File {filename} already exists, skipping.")
        else:
            download_file(url, filepath)
    print(f"\n✓ {dataset_name} download complete!")


def download_all_datasets():
    """Download all NASA C-MAPSS datasets."""
    for dataset_name in ['FD001', 'FD002', 'FD003', 'FD004']:
        download_dataset(dataset_name)


if __name__ == '__main__':
    download_dataset('FD001')

import os
import zipfile
from pathlib import Path

import requests

from common.dataset.util import get_image_dataloader, get_image_dataset


def download_data(
    destination: str | Path,
    source: str = "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip",
    remove_source: bool = True,
) -> Path:
    """Downloads a zipped dataset from source and unzips to destination.

    Args:
        destination (str): A target directory to unzip data to.
        source (str): A link to a zipped file containing data.
        remove_source (bool): Whether to remove the source after downloading and extracting.

    Returns:
        pathlib.Path to downloaded data.

    Example usage:
        download_data(destination="/ai-learning/build")
    """

    if not destination:
        raise ValueError("Empty destination in download_data")

    # Setup path to data folder
    image_path = Path(destination) / "pizza_steak_sushi"

    # If the image folder doesn't exist, download it and prepare it...
    if image_path.is_dir():
        print(f"[INFO] {image_path} directory exists, skipping download.")
    else:
        print(f"[INFO] Did not find {image_path} directory, creating one...")
        image_path.mkdir(parents=True, exist_ok=True)

        # Download pizza, steak, sushi data
        target_file = Path(source).name
        with open(image_path / target_file, "wb") as f:
            request = requests.get(source)
            print(f"[INFO] Downloading {target_file} from {source}...")
            f.write(request.content)

        # Unzip pizza, steak, sushi data
        with zipfile.ZipFile(image_path / target_file, "r") as zip_ref:
            print(f"[INFO] Unzipping {target_file} data...")
            zip_ref.extractall(image_path)

        # Remove .zip file
        if remove_source:
            os.remove(image_path / target_file)

    return image_path

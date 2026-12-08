"""
Contains functionality for creating PyTorch DataLoaders for
image classification data.
"""

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from common.misc.cgroup import available_cpus

# This shows incorrect CPU numbers inside docker/podman
# NUM_WORKERS = os.cpu_count()


def create_dataloaders(
    train_dir: str | Path,
    test_dir: str | Path,
    transform: transforms.Compose | None,
    batch_size: int,
    num_workers: int = available_cpus(),
    shuffle=True,
    pin_memory=True,
):
    """Creates training and testing DataLoaders.

    Takes in a training directory and testing directory path and turns
    them into PyTorch Datasets and then into PyTorch DataLoaders.

    Args:
      train_dir: Path to training directory.
      test_dir: Path to testing directory.
      transform: torchvision transforms to perform on training and testing data.
      batch_size: Number of samples per batch in each of the DataLoaders.
      num_workers: An integer for number of workers per DataLoader.

    Returns:
      A tuple of (train_dataloader, test_dataloader, class_names).
      Where class_names is a list of the target classes.
      Example usage:
        train_dataloader, test_dataloader, class_names = \
          = create_dataloaders(train_dir=path/to/train_dir,
                              test_dir=path/to/test_dir,
                              transform=some_transform,
                              batch_size=32,
                              num_workers=4)
    """
    # Use ImageFolder to create dataset(s)
    train_data = get_image_dataset(train_dir, transform=transform)
    test_data = get_image_dataset(test_dir, transform=transform)

    # Get class names
    class_names = train_data.classes

    # Turn images into data loaders
    train_dataloader = get_image_dataloader(
        dataset=train_data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_dataloader = get_image_dataloader(
        dataset=test_data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_dataloader, test_dataloader, class_names


def get_image_dataset(root: str | Path, transform: transforms.Compose | None):
    return datasets.ImageFolder(root=root, transform=transform)


def get_image_dataloader(
    dataset: datasets.ImageFolder,
    batch_size: int,
    num_workers: int = available_cpus(),
    shuffle=True,
    pin_memory=True,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

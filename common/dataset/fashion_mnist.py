from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


def get_dataset() -> tuple[FashionMNIST, FashionMNIST]:
    """
    Load the FashionMNIST training and test datasets.

    Returns:
        tuple[FashionMNIST, FashionMNIST]:
            A tuple containing (training_dataset, test_dataset).
    """
    return get_training_dataset(), get_testing_dataset()


def get_training_dataset(**kwargs) -> FashionMNIST:
    """
    Load the FashionMNIST training dataset.

    Args:
        **kwargs: Additional keyword arguments forwarded to
            torchvision.datasets.FashionMNIST.

            Defaults:
                root: "/ai-learning/build"
                download: True
                transform: ToTensor()
                target_transform: None

    Returns:
        torchvision.datasets.FashionMNIST: Training dataset.
    """
    defaults = {
        "root": "/ai-learning/build",
        "train": True,
        "download": True,
        "transform": ToTensor(),
        "target_transform": None,
    }

    return FashionMNIST(**(defaults | kwargs))


def get_testing_dataset(**kwargs) -> FashionMNIST:
    """
    Load the FashionMNIST test dataset.

    Args:
        **kwargs: Additional keyword arguments forwarded to
            torchvision.datasets.FashionMNIST.

            Defaults:
                root: "/ai-learning/build"
                train: False
                download: True
                transform: ToTensor()

    Returns:
        torchvision.datasets.FashionMNIST: Training dataset.
    """

    defaults = {
        "root": "/ai-learning/build",
        "train": False,
        "download": True,
        "transform": ToTensor(),
    }

    return FashionMNIST(**(defaults | kwargs))


def get_dataloader(dataset, **kwargs) -> DataLoader:
    """
    Create a DataLoader for the given dataset.

    Args:
        dataset: Dataset to wrap in a DataLoader.
        **kwargs: Additional keyword arguments forwarded to
            torch.utils.data.DataLoader.

            Defaults:
                batch_size: 32
                shuffle: False

    Returns:
        DataLoader: DataLoader wrapping the provided dataset.
    """
    defaults = {
        "batch_size": 32,
        "shuffle": False,
    }

    return DataLoader(dataset, **(defaults | kwargs))

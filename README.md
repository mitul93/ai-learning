# ai-learning


This repository is primarily a **personal educational and learning purposes**. I use it to study, experiment and exploring modern developments in Artificial Intelligence, Machine Learning, and Deep Learning through hands-on projects, implementations, and experiments.

## Requirements

This setup is developed and tested using:

**Host OS**: Ubuntu
**Container runtime**: Podman
**GPU**: NVIDIA GPU

## Project Structure

This repository is organized into independent learning projects. Each project focuses on a particular resource, such as a book, course, website, or topic.

Each project has its own directory and `README.md`.

## Start Devcontainer

Start Devcontainer

Press `Ctrl + Shift + P → Dev Containers: Reopen in Container`

### Dev Container Resources

You can adjust the Dev Container's memory and CPU allocation in `.devcontainer/devcontainer.json`.

For example, the following configuration allocates 8 GB of memory and 4 CPUs:

```json
"runArgs": [
    "--memory",
    "8g",
    "--memory-swap",
    "8g",
    "--cpus",
    "4"
]
```

## Dependency Management

This repository uses [uv](https://docs.astral.sh/uv/) for dependency management.

- This repository is organized into a single **uv project**.
- A single `uv.lock` file at the repository root ensures consistent and reproducible dependency resolution.
- Dependencies are managed in group and group is individual project name. Example `d2l`, `learnpytorch-io`
- All projects use the same virtual environment: `${env:HOME}/.venv/bin/python`.


**GPU and CUDA compatibility:** If you use a different GPU or CUDA version, revisit the [uv PyTorch integration guide](https://docs.astral.sh/uv/guides/integration/pytorch/) and adjust the PyTorch index configuration in `pyproject.toml` accordingly.

### Some useful uv commands

- **Install dependencies for default groups:**
  ```bash
  uv sync
  ```

  - **Install dependencies for all groups:**
  ```bash
  uv sync --all-groups
  ```

  # Add a common dependency at the repository root
  ```bash
  uv add <dependency>
  ```

  # Add a dependency to group
  ```bash
  uv add --group <dependency group> <dependency>
  uv add --group d2l torchvision
  ```

  # Add dependency group to default group in pyproject.toml
  ```toml
  [tool.uv]
  default-groups = ["dev", "d2l", "new_group"]
  ```

### Project structure considerations

- **Flat, not packaged.** Folders like `d2l/` are plain directories of scripts and notebooks. They have no `[build-system]`, are never built or installed, and nothing is published.

## Questions or Suggestions?

Feel free to [open an issue](../../issues) in this repository if you have questions, encounter problems, or have suggestions for improvements.


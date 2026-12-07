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

- All learning projects are organized into a single **uv workspace**, sharing a common dependency resolution and virtual environment.
- Common dependencies used across projects (e.g., `torch` and `torchvision`) are managed at the repository root to simplify dependency management and avoid duplication.
- Each learning project has its own `pyproject.toml` to declare project-specific dependencies.
- A single `uv.lock` file at the repository root ensures consistent and reproducible dependency resolution across the workspace.
- All projects use the same virtual environment: `${env:HOME}/.venv/bin/python`.


**GPU and CUDA compatibility:** If you use a different GPU or CUDA version, revisit the [uv PyTorch integration guide](https://docs.astral.sh/uv/guides/integration/pytorch/) and adjust the PyTorch index configuration in `pyproject.toml` accordingly.

### Some useful uv commands

- **Add new project in workspace**
  ```bash
  uv init --bare <project_name>
  ```
  Make sure to update `tool.uv.workspace` in [pyproject.toml](pyproject.toml)
- **Install dependencies for all projects:**
  ```bash
  uv sync --all-packages
  ```

- **Run a command in a specific project:**
  ```bash
  uv run --package <project-name> <command>
  ```

- **Add dependencies:**
  ```bash
  # Add a dependency to a specific project
  uv add --package <project-name> <dependency>

  # Add a common dependency at the repository root
  uv add <dependency>

  # Add a development dependency
  uv add --dev <dependency>
  ```

### Project structure considerations

- **Flat, not packaged.** Folders like `d2l/` are plain directories of scripts and notebooks. They have no `[build-system]`, are never built or installed, and nothing is published.
- **Workspace members are for dependencies only.** `uv sync` manages project dependency and the dependency of all workspaces of the project. This means that there is no need to `uv sync --all-packages`.
- **Imports work via `PYTHONPATH`.** The devcontainer sets `PYTHONPATH=/ai-learning` (see [devcontainer.json](.devcontainer/devcontainer.json)). Code can use absolute imports from the repo root, such as `from d2l.models.alexnet import AlexNet`.
- **Outside the devcontainer**, set it yourself.

## Questions or Suggestions?

Feel free to [open an issue](../../issues) in this repository if you have questions, encounter problems, or have suggestions for improvements.


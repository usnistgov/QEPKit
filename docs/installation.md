# Installation Guide
QEPKit uses `uv` for dependency management. First, download or clone the QEPKit repository to your local machine or access it via your shared network drive.


## 1. Get the Source Code
First, clone the QEPKit repository to your local machine using Git, or download manually.

```bash
git clone https://github.com/usnistgov/QEPKit
```

## 1. Standard Installation
This standard installation includes everything you need to run batch analysis scripts via the `qepkit-analyze` CLI, as well as the Jupyter tools required to run the interactive tutorial notebooks in VS Code or your browser.
Navigate into the QEPKit folder and install it:

```bash
cd /path/to/QEPKit
uv pip install .
```

## 2. Developer Installation (Source Editing & Documentation)
If you are actively developing the QEPKit source code or need to compile the MkDocs documentation site locally, install the package in editable mode (-e) with the [dev] dependencies:

```bash
cd /path/to/QEPKit
uv pip install -e ".[dev]"
```
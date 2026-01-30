"""PyInstaller hook for insightface."""

from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hiddenimports = collect_submodules('insightface')
datas = collect_data_files('insightface')

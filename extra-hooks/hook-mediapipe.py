"""PyInstaller hook for mediapipe."""

from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hiddenimports = collect_submodules('mediapipe')
datas = collect_data_files('mediapipe')

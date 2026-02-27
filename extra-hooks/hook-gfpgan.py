"""PyInstaller hook for gfpgan, basicsr, and facexlib."""

import sys
import types

from PyInstaller.utils.hooks import collect_submodules, collect_data_files

# Stub missing basicsr training modules so collect_submodules('basicsr') and
# collect_submodules('facexlib') don't fail if they touch these transitive deps.
class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        return type(name, (), {})

for _mod_name in ['basicsr.losses.gan_loss', 'basicsr.losses.basic_loss']:
    if _mod_name not in sys.modules:
        sys.modules[_mod_name] = _StubModule(_mod_name)

# gfpgan: manually list submodules because collect_submodules('gfpgan') fails
# (gfpgan.__init__.py imports basicsr.losses.gan_loss which is missing in basicsr 1.3.x)
hiddenimports = [
    'gfpgan',
    'gfpgan.utils',
    'gfpgan.version',
    'gfpgan.archs',
    'gfpgan.archs.arcface_arch',
    'gfpgan.archs.gfpgan_bilinear_arch',
    'gfpgan.archs.gfpganv1_arch',
    'gfpgan.archs.gfpganv1_clean_arch',
    'gfpgan.archs.restoreformer_arch',
    'gfpgan.archs.stylegan2_bilinear_arch',
    'gfpgan.archs.stylegan2_clean_arch',
    'gfpgan.data',
    'gfpgan.data.ffhq_degradation_dataset',
    'gfpgan.models',
    'gfpgan.models.gfpgan_model',
    'gfpgan.train',
]

# basicsr and facexlib: collect_submodules works for these
hiddenimports += collect_submodules('basicsr')
hiddenimports += collect_submodules('facexlib')

datas = collect_data_files('gfpgan')
datas += collect_data_files('basicsr')
datas += collect_data_files('facexlib')

# C:\Users\pho\repos\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\External\breeze_style_sheets\breeze_resources.py

## This imports the compiled `breeze_resources` from the breeze_stylesheets so that pyuic5 can compile correct imports of resources when the `--import-from=pyphoplacecellanalysis.Resources` argument is provided.
## The complete correct pyuic5 call is: `"C:/Users/pho/miniconda3/envs/phoviz_ultimate/Scripts/pyuic5.exe" C:\Users\pho\repos\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\GUI\Qt\GlobalApplicationMenus\LocalMenus_AddRenderable.ui -o C:\Users\pho\repos\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\GUI\Qt\GlobalApplicationMenus\Uic_AUTOGEN_LocalMenus_AddRenderable.py --resource-suffix="" --execute --import-from=pyphoplacecellanalysis.Resources`

from pathlib import Path


def templates_directory() -> str:
    """Filesystem path to Resources/Templates; replaces pkg_resources.resource_filename(..., 'Templates')."""
    return str(Path(__file__).parent / "Templates")


def __getattr__(name: str):
    # Keep `from pyphoplacecellanalysis.Resources import breeze` working for pyuic5, without importing PyQt5 for templates_directory().
    if name == 'breeze':
        from pyphoplacecellanalysis.External.breeze_style_sheets import breeze_resources as breeze
        globals()['breeze'] = breeze
        return breeze
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')



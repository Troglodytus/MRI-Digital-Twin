"""Launch the MRI Digital Twin desktop viewer."""
import os

os.environ.setdefault("QT_API", "pyqt6")

from mri_twin.viewer import main

if __name__ == "__main__":
    main()

"""Import this at the top of any script that draws or writes pictures: it archives every existing picture
into pictures/ (append-only, see archive_pictures.py) BEFORE the script can overwrite anything."""
import os, runpy
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "archive_pictures.py"), run_name="keep")

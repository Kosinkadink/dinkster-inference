import importlib.metadata
import os

import dinkster_aimdo
import dinkster_inference


def test_where_the_library_is_imported_from():
    print("IMPORTED", os.environ["QUALIFY_MODE"], dinkster_inference.__file__, dinkster_aimdo.__file__,
          "dinkster-aimdo", importlib.metadata.version("dinkster-aimdo"))
    assert (os.environ["QUALIFY_EXPECT"] in dinkster_inference.__file__) == (os.environ["QUALIFY_MODE"] == "installed")

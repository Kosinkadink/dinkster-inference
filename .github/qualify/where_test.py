import importlib.metadata
import os

import dinkster_aimdo.host_buffer
import dinkster_inference.model_prefetch


def test_where_the_library_is_imported_from():
    library, allocator = dinkster_inference.model_prefetch.__file__, dinkster_aimdo.host_buffer.__file__
    print("IMPORTED", os.environ["QUALIFY_MODE"], library, allocator, "dinkster-aimdo", importlib.metadata.version("dinkster-aimdo"))
    assert (os.environ["QUALIFY_EXPECT"] in library) == (os.environ["QUALIFY_MODE"] == "installed")
    assert os.environ["QUALIFY_EXPECT"] in allocator

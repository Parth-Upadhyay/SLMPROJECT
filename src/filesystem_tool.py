import os

class FilesystemTool:
    """Simple wrapper for filesystem read operations used by benchmark policies.
    The tool reads a file and returns its contents as a string. If the file
    does not exist or cannot be accessed, a ``FileNotFoundError`` is raised.
    """

    @staticmethod
    def read(path: str) -> str:
        # Expand user and environment variables for robustness
        expanded_path = os.path.expanduser(os.path.expandvars(path))
        if not os.path.isabs(expanded_path):
            # Resolve relative paths against the current working directory
            expanded_path = os.path.abspath(expanded_path)
        if not os.path.isfile(expanded_path):
            raise FileNotFoundError(f"File not found: {expanded_path}")
        with open(expanded_path, "r", encoding="utf-8") as f:
            return f.read()

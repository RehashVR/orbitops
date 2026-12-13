"""Verify LICENSE is included in the built wheel and source distribution."""

import sys
import tarfile
import zipfile


def main():
    version = sys.argv[1]
    files = [
        f"dist/rehashvr_orbitops-{version}.tar.gz",
        f"dist/rehashvr_orbitops-{version}-py3-none-any.whl",
    ]
    for path in files:
        try:
            if path.endswith(".tar.gz"):
                with tarfile.open(path, "r:gz") as tf:
                    names = tf.getnames()
            else:
                with zipfile.ZipFile(path, "r") as zf:
                    names = zf.namelist()
            if not any("LICENSE" in n for n in names):
                print(f"ERROR: LICENSE not found in {path}")
                sys.exit(1)
            print(f"LICENSE found in {path}")
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR checking {path}: {exc}")
            sys.exit(1)


if __name__ == "__main__":
    main()

"""Validate that exactly one v1.0.1 wheel and one v1.0.1 sdist exist in dist/."""

import glob
import os
import sys


def main():
    wheel_pattern = "dist/rehashvr_orbitops-1.0.1-py3-none-any.whl"
    sdist_pattern = "dist/rehashvr_orbitops-1.0.1.tar.gz"
    wheels = glob.glob(wheel_pattern)
    sdists = glob.glob(sdist_pattern)
    if len(wheels) != 1:
        print("::error::Expected exactly one v1.0.1 wheel, found " + str(len(wheels)))
        sys.exit(1)
    if len(sdists) != 1:
        print("::error::Expected exactly one v1.0.1 source distribution, found " + str(len(sdists)))
        sys.exit(1)
    wheel = wheels[0]
    sdist = sdists[0]
    if not os.path.isfile(wheel):
        print("::error::Wheel not found: " + wheel)
        sys.exit(1)
    if not os.path.isfile(sdist):
        print("::error::Source distribution not found: " + sdist)
        sys.exit(1)
    print("Wheel: " + wheel)
    print("Sdist: " + sdist)


if __name__ == "__main__":
    main()

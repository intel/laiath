# Python packages in a container on a box with no route to PyPI

Use this when a driver or test must run inside a running container on a remote box (the `--container` route of
`skills/pipeline/remote-build-test.md`) and needs a pure-Python or manylinux wheel (`numpy`, `pytest`, `requests`,
`jinja2`, `markupsafe`) that the container does not have, and neither the box nor the container can reach PyPI.

An install into a box is an authorization: the user gives it first (each package of the muse-glimmer enable was
approved by its own decision record before the copy). Never install without it.

## Recipe

The container's Python (3.12 here, read with `docker exec <container> python3 --version`) and platform decide the
wheel. A `pip install --target` run on the box itself fails with `Network is unreachable`, so do the download on the dev
box, which has network:

1. Fetch the wheels, a binary wheel only, for the container's interpreter and platform, into a scratch directory under
   `.laiath/tmp/` (download only: nothing is installed into the dev-box Python):

   ```
   python -m pip download --no-deps --python-version 3.12 --platform manylinux2014_x86_64 --only-binary=:all: \
       -d .laiath/tmp/<wheels dir> <package>
   ```

   With `--no-deps` each dependency is one more `pip download` (for `requests`: `urllib3`, `idna`, `certifi`,
   `charset-normalizer`). Without `--no-deps` pip resolves the dependencies for you; then delete the wheels the
   container does not need (the `pytest` download pulled `colorama`, a Windows-only dependency, which was removed).
2. Copy the wheels to the box with `scp`, either into the host directory the container mounts as `/out` (here host
   `/root/laiath-mg-s1/out`) or into a staging directory on the host.
3. Unpack inside the container, because a wheel is a zip and the container has no pip route. From a staging directory,
   `docker cp <wheel> <container>:/out/` first; then, in the container,
   `python3 -m zipfile -e /out/<wheel> /out/pylib`. A wheel already on the `/out` mount needs no `docker cp`.
4. Put `/out/pylib` on the container's import path with `PYTHONPATH=/out/pylib` (the exec wrapper of the task, or the
   command itself).
5. Check it through the same wrapper the cases use:

   ```
   python .laiath/scripts/remote_test.py --box <user@host> --container <name> -- \
       env PYTHONPATH=/out/pylib python3 -c 'import numpy; print(numpy.__version__)'
   ```

   The same check works for `requests` and `pytest` (the muse-glimmer enable ran it as
   `ssh <user@host> 'docker exec -e PYTHONPATH=/out/pylib <container> python3 ...'`, the same command without the
   wrapper). There it printed `pytest 9.2.0` and `requests 2.34.2`; `/out/pylib` also held `numpy-2.2.6.dist-info`.
6. Remove the copied wheels (the box staging directory, `/out/*.whl` in the container, the `.laiath/tmp/` scratch
   directory); keep only `/out/pylib`.

## Notes

- A compiled wheel works only when its tag matches the container's interpreter and libc; `numpy` is such a wheel
  (`cp312`, manylinux). A source-only package cannot be installed this way.
- `/out/pylib` lives on the host mount, so it survives a container restart; remove it with the box's cleanup, not from
  the repo.
- If the import still fails, the exec environment of the container lacks `PYTHONPATH=/out/pylib`: fix the
  `LAIATH_GPU_EXEC` wrapper of the task, not the wheel.

# Julia setup

These four scripts share one Julia environment. The environment was tested with
Julia 1.12.7. Keep the `Julia` and `Data` folders next to one another so that
the Session 1 and Session 2 scripts can locate their input files.

Before running a script, open a terminal in the `Julia` folder and install the
recorded environment:

```text
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

The first setup may take several minutes and requires an internet connection.
It only needs to be completed once. Run a session file from the same folder:

```text
julia --project=. <session-file>.jl
```

`Manifest.toml` records the exact package versions used for testing, while the
compatibility entries in `Project.toml` permit later patch releases within the
same tested minor-version lines.

The unrestricted Session 1 estimate of the discount factor is approximately
1.0067 and therefore triggers a warning that it lies just outside the
theoretical interval `(0, 1)`. This is an intended feature of the teaching
specification and data, not a failed run.

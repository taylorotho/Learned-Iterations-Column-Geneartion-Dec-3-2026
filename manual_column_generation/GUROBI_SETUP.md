# Installation and Gurobi setup

Python 3.12 is recommended. Create an isolated environment and install the
runtime and test dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

The `gurobipy` package is only the Python interface. Optimization also needs a
valid Gurobi license. Obtain a license appropriate for your use from the
[Gurobi licensing documentation](https://support.gurobi.com/hc/en-us/categories/360000186931-Licensing)
and follow the activation instructions supplied with it. A common named-user
setup is:

```bash
grbgetkey YOUR-LICENSE-KEY
```

This normally writes `gurobi.lic` under the user's home directory. If the
license is elsewhere, set `GRB_LICENSE_FILE` to its path before running the
solver. Verify the package and license together with:

```bash
python -c "import gurobipy as gp; m = gp.Model(); print(gp.gurobi.version())"
```

Do not commit license files or credentials.

## Tests

Run the project suite with:

```bash
pytest
```

`pytest.ini` limits discovery to this project's `tests/` directory, so the
independent suite under `someone_elses_work_for_reference/` is not collected.
Gurobi integration tests skip when the package or license is unavailable.


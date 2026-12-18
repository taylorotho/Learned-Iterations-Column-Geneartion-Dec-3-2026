# Installation and Gurobi setup

Python 3.12 is recommended. Create an isolated environment and install the
runtime and test dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

The `gurobipy` package is the Python interface. Optimization also requires a
valid Gurobi license. Obtain an appropriate license from Gurobi and follow its
activation instructions. A common named-user setup is:

```bash
grbgetkey YOUR-LICENSE-KEY
```

If the license is stored outside Gurobi's standard locations, set
`GRB_LICENSE_FILE` before running the solver. Verify the package and license:

```bash
python -c "import gurobipy as gp; m = gp.Model(); print(gp.gurobi.version())"
```

Do not commit license files or credentials.

Run the test suite with:

```bash
pytest -q
```

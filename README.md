# CascadeILS benchmark

This repository contains the frozen DAG topologies and source code for the CascadeILS multistart benchmark. It includes the C++17 search core, the cost generator and a Python replay audit.

## Files

- `dags/real/` contains 120 normalized WfCommons/WfInstances topologies. `dags/synthetic/` contains 120 synthetic topologies, of which 60 form the held-out cohort.
- `dags/dag_catalog.json` indexes all 240 topologies and their development or held-out membership. `dags/protocol.json` records the case hashes, scalar and matrix panel membership, starts, budgets and seeds. The matrix panel selects 120 of the same topologies.
- `code/native/` contains the frozen C++17 scheduler, including HEFT, PEFT, IPPTS, MPEFT and the benchmark search arms. See `code/baseline_specs_step4.md` for arm definitions.
- `code/run_benchmark.py` runs a single graph or a directory. `code/cost_models.py` creates the costed instance. `code/replay.py` independently reconstructs every recorded schedule.
- `code/java/` contains a separate, JDK 17 walkthrough with a small manual example. Its input and timing protocol are independent of the C++ benchmark.

## Input format

A frozen DAG JSON file has `id`, `n` (task count), `edges` (zero-based `[from, to]` pairs), `virtual` (synthetic boundary tasks, if any), and source metadata. IDs are in topological order.

`load_dag()` in `code/run_benchmark.py` checks each file against the frozen protocol hash. The runner passes the topology to `make_instance()` in `code/cost_models.py`. The resulting instance contains `w[v][p]` (task execution time on processor `p`), `c[e][p][r]` (delay from processor `p` to `r` for edge `e`), `q`, the target and realized CCR, and a reproducible input hash. Costs are integer ticks. Same-processor transfers cost zero. The scalar model uses the same off-diagonal cost for a given edge. The matrix model permits asymmetric processor-pair costs. CCR scales the total mean cross-processor cost relative to total mean task work before rounding.

## Build and run

Use Python 3.10+, NumPy, CMake 3.20+, and a C++17 toolchain. On Windows, run the following from a Developer PowerShell with Visual Studio Build Tools available.

```powershell
python -m pip install -r code/requirements.txt
cmake -S code/native -B build/native
cmake --build build/native --config Release
python code/run_benchmark.py dags/real/real-1000genome-e565c9d2a8068be8.json --library build/native/Release/dag_core.dll --ccr 0.5 --budget-ms 100
python code/run_benchmark.py dags --library build/native/Release/dag_core.dll --panel scalar --start all --method all --output results/scalar.jsonl
python code/run_benchmark.py dags --library build/native/Release/dag_core.dll --panel matrix --start all --method all --output results/matrix.jsonl
```

For a single-configuration CMake generator, use the library path emitted by your build. Search time is measured on the machine running the program. Input hashes reproduce, while measured runtimes and deadline-limited outcomes can vary. This standalone runner rebuilds the frozen native source and uses the frozen input protocol. It does not require the original machine's DLL or execution journals. It reports per-call results rather than regenerating the paper's statistical tables.

The four starting heuristics are built from the same costed instance. Search arms matched on the same start receive the same initialization and wall-clock budget. Calls that exceed the hard deadline are scored at their starting schedule. The independent Python replay is outside the search timer.

To run the Java walkthrough from PowerShell:

```powershell
cd code/java
javac --release 17 -encoding UTF-8 -d out src/cascadeils/*.java
java -cp out cascadeils.ManualVerifyMain
```

## Data provenance

The real topologies are normalized extracts of [WfInstances](https://github.com/wfcommons/WfInstances). The upstream revision is listed in `dags/dag_catalog.json`; individual source paths are recorded in the catalog and topology files. The upstream LGPL notice and its companion GPL text are included in `dags/WfInstances-LICENSE.txt` and `dags/WfInstances-GPL-3.0.txt`. The benchmark also includes generated synthetic topologies. The frozen files are topology extracts; the cost generator supplies the benchmark costs.

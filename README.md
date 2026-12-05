# CascadeILS benchmark

This repository contains the frozen inputs, C++17 scheduler, and numerical records for the v7 DAG scheduling study.

| Panel | Distinct DAGs | Costed inputs |
| --- | ---: | ---: |
| Scalar development | 180 | 360 |
| Scalar held-out | 60 | 120 |
| Asymmetric matrix | 120 reused | 240 |
| Exact synthetic | 30 | 240 |
| Exact workflow-derived | 7 | 28 |

The large benchmark contains 240 distinct DAGs with 50–1,397 original tasks. There are 120 real workflows from 21 application families (72 Pegasus, 22 Nextflow/nf-core, 22 Snakemake, four Makeflow) and 120 synthetic DAGs from six classes. The matrix panel uses 60 of the real workflows and all 60 held-out synthetic graphs. The exact sets use smaller graphs and a separate cost model.

## Run on a laptop

Use Python 3.11+, NumPy, and a C++17 compiler. The build helper accepts `--compiler g++`, `--compiler clang++`, or `--compiler cl`. On Windows it can locate the Visual Studio C++ Build Tools if `cl` is outside PATH.

```sh
python -m pip install -r code/requirements.txt
python scripts/quickstart.py
```

Quickstart builds the library, runs HEFT, CascadeILS and Matched-ILS on five graphs, and independently replays all 15 schedules. Try `python scripts/quickstart.py --budget-ms 500 --ccr 5 --seed 3` to change the search settings.

1. Build the core separately with `python scripts/build_core.py`. The command prints the library path.
2. Run `python scripts/download_real_workflows.py --verify-conversion` to fetch the 120 raw files and reproduce the normalized DAGs. Use `--limit 3` for a small check or `--from-dir PATH` with an existing pinned checkout.
3. Run `python scripts/materialize_costed_graphs.py` to generate and verify all 720 large costed inputs in `data/costed_graphs/`. `--limit 1` generates one input per panel. Three ready-to-read files are already in `data/samples/`. On the reference machine the complete generated ZIP was 79,188,124 bytes, above the 40 MB inclusion threshold. Use `--archive build/costed_graphs.zip` to generate it locally.
4. Run the benchmark on a single frozen JSON or a directory. Substitute the path printed by the build helper for `PATH_TO_LIBRARY`.

   ```sh
   python code/run_benchmark.py dags/real/real-1000genome-e565c9d2a8068be8.json --library PATH_TO_LIBRARY --budget-ms 100 --ccr 0.5
   python code/run_benchmark.py dags --library PATH_TO_LIBRARY --start all --method all --output results/scalar.jsonl
   python scripts/run_v7_experiments.py exact --limit 1
   python scripts/run_v7_experiments.py multiseed --limit 1
   ```

   Use `--panel matrix` with the batch command for the matrix panel. Omit `--limit` for the full exact or repeated-seed run. Each writes replay-verified blocks and resumes from its output journal. Wall-clock trials depend on the laptop and its load. A hard timeout scores the common starting schedule. Independent replay runs outside the search timer.
5. Run `python scripts/rebuild_tables.py` to validate the frozen exact and five-seed journal seals and rebuild their v7 tables. Run `python scripts/rebuild_main_tables.py` to regenerate the main benchmark tables and audit their table bodies against the manuscript. The latter uses SciPy for the tests reported in the paper.

## Inputs and provenance

- `dags/real/` and `dags/synthetic/` contain all 240 normalized topologies. Each JSON has `id`, `n`, zero-based directed `edges` and a list of `virtual` tasks. Real graphs include their upstream source path. The catalog records the topology structure, seed and split. The protocol records panel membership, starts, budgets and `graph_sha256`, the SHA-256 of the exact normalized JSON file.
- `data/real_workflows_120.csv` indexes the raw files from WfInstances at commit `cc98352dbab15b87d0968e3a4e1b7742b60f0ca1`. Cite [WfInstances on Zenodo](https://doi.org/10.5281/zenodo.12510982) and use the commit for the experimental WfFormat 1.6 snapshot. Zenodo labels its release v1.5. CSV `raw_sha256` hashes the pinned Git blob. A Windows checkout may have CRLF line endings while raw GitHub files use LF. CSV `normalized_sha256` hashes the frozen normalized JSON bytes and equals `graph_sha256`. The catalog field with the same name hashes an isomorphism signature.
- `code/run_benchmark.py` loads a normalized graph through `load_dag()`. `make_instance()` in `code/cost_models.py` produces `w[v][p]`, an integer execution time, and `c[e][p][r]`, an integer delay for each directed edge and processor pair, with `q=8`. A workflow trace supplies task dependencies, observed runtimes and file sizes. It cannot supply the full task-by-processor and transfer matrices. We retain the dependencies and generate paired costs for both communication models. Scalar costs are constant across distinct processor pairs for a given edge. Matrix costs can be asymmetric. Same-processor and virtual-edge transfers are free. The CCR target (0.5 or 5) scales summed mean transfer costs relative to summed mean execution costs before rounding. The journal field `input_sha256` hashes the canonical integer instance after cost generation. All 720 expected values are indexed in `data/input_hashes.json`.
- `data/exact/` contains the original small-instance manifests and all 268 costed inputs with their HEFT starts and bounds on \(S,M,O\). The large topology and cost seeds are `620261129` and `62220261129`. Small-instance seeds and conditions are in their manifests, and the repeated runs use seeds 1–5. The real matrix subset uses selection seed `63320261129`. See `data/protocols/seeds.json` for the search and shuffle rules. The complete timing, bootstrap, and input settings are in the bundled protocols.
- `code/native/` contains the compiled benchmark implementation as source. `code/replay.py` checks task order, communication, processor calendars and makespan by independent Python insertion replay. `code/java/` is the separate JDK 17 walkthrough. `data/journals/` contains the compressed v7 closure and repeat journals. `data/table_sources/` contains the audited numerical sources for the main tables. The WfInstances license notices are in `dags/`.

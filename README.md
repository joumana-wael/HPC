# Project 6 – Parallel Cannon's Algorithm for Matrix Multiplication

**CSE421: High Performance Computing – Ain Shams University, Faculty of Engineering**

Cannon's algorithm computes `C = A × B` for two square `n × n` matrices by splitting
them into a `q × q` grid of blocks (`q = √p`). Block `(i, j)` of the grid is responsible
for block `C(i, j)`. The blocks are first aligned (row `i` of A shifted left by `i`,
column `j` of B shifted up by `j`, with wrap-around), and then `q` rounds of
"multiply local blocks, add to C, shift A left by one, shift B up by one" are performed.

This repository contains three implementations of the same algorithm:

| Version    | Folder              | Source file             | Parallelism                                   |
|------------|---------------------|-------------------------|-----------------------------------------------|
| Sequential | `CannonSequential/` | `CannonSequential.cpp`  | None – simulates the `q × q` grid on one core |
| OpenMP     | `CannonOpenMP/`     | `CannonOpenMP.cpp`      | Shared memory, `p` threads (one block each)   |
| MPI        | `CannonMPI/`        | `CannonsAlgoMPI.cpp`    | Distributed memory, `p` processes on a 2D periodic Cartesian grid |


The full report (implementation, screenshots, timing comparison and conclusions) is in
`HPC_Project_Report.pdf`.

## Constraints (checked by all three programs)

* `p` (blocks / threads / processes) must be a **perfect square**: 1, 4, 9, 16, 25, …
* `n` must be **divisible by `q = √p`**.
* Both `n` and `p` are runtime inputs – nothing is hard-coded.
* The sequential version limits `n` to 4096 (memory safety).
* The OpenMP and sequential versions verify `C` against a plain triple-loop
  multiplication when `n ≤ 1024`.

## Requirements

* A C++11 (or newer) compiler: `g++`, MSVC, or MinGW.
* **OpenMP** support for the OpenMP version (`-fopenmp` with g++, `/openmp` in Visual Studio).
* An **MPI** implementation for the MPI version: OpenMPI / MPICH on Linux or macOS,
  Microsoft MPI (MS-MPI) on Windows.

## Build

Always compile with optimisation on (`-O2`) – the timings in the report are only
meaningful for optimised builds.

```bash
# Sequential
g++ -O2 -o cannon_seq CannonSequential/CannonSequential.cpp

# OpenMP
g++ -O2 -fopenmp -o cannon_omp CannonOpenMP/CannonOpenMP.cpp

# MPI
mpicxx -O2 -o cannon_mpi CannonMPI/CannonsAlgoMPI.cpp
```

On Windows, the OpenMP project can also be opened with `CannonOpenMP/CannonOpenMP.sln`
in Visual Studio (build the **x64 / Release** configuration). For MS-MPI, add its
`Include` and `Lib\x64` folders (and link `msmpi.lib`) when compiling the MPI file.

## Run

### Sequential

```bash
./cannon_seq                 # interactive: asks for n, p and random/manual matrices
./cannon_seq 960 16          # n = 960, p = 16 blocks, random matrices
./cannon_seq 4 4 manual      # type matrices A and B yourself
```

### OpenMP

The program prompts for the input (stdin), so it can also be driven from a pipe:

```bash
./cannon_omp                       # then type: n, then number of threads
printf "960\n9\n" | ./cannon_omp   # n = 960, 9 threads
```

### MPI

```bash
mpirun -np 16 ./cannon_mpi 960     # n = 960 on 16 processes
mpiexec -n 4 cannon_mpi.exe 480    # MS-MPI on Windows
mpirun -np 4 ./cannon_mpi          # without an argument it asks for n
```

(Add `--oversubscribe` to `mpirun` if you ask for more processes than the machine has cores.)

## Input and output

* **Input:** matrix dimension `n` and the block/thread/process count `p`. The matrices are
  generated with `srand(42)` and values `rand() % 10`, so all three programs use identical
  data. The sequential version can alternatively read A and B from the keyboard (`manual`).
* **Output:** matrix dimension, grid and block size, execution time, a **checksum** of `C`,
  and (sequential/OpenMP) a correctness verdict. `C` itself is printed when `n ≤ 8`.
  The MPI version also prints the maximum time over all processes for each phase
  (scatter, alignment, multiplication + shifts, gather).
* **Checksum:** for the same `n`, the checksum is the same for every `p` and for every
  version – use it to compare the implementations. The absolute value depends on the C
  library's `rand()`, so it differs between Windows (MSVC) and Linux (glibc).

### Example

```
$ ./cannon_seq 4 4
...
========== Sequential Results ==========
Matrix dimension: 4 x 4
Block grid: 2 x 2 (p = 4)
Block size: 2 x 2
Correctness check: PASSED (matches plain multiplication)
```

## Repository layout

```
CannonSequential/   CannonSequential.cpp, graphs/, testOutput/ (screenshots)
CannonOpenMP/       CannonOpenMP.cpp, .sln/.vcxproj, Screenshots/ (outputs + stats)
CannonMPI/          CannonsAlgoMPI.cpp, TestResults/ (screenshots), comparsionAndGraphs/
```

## Implementation notes

* **Sequential** – blocks are visited with ordinary loops; the alignment and the shifts copy
  blocks into a second buffer (`Anext`/`Bnext`) which is then swapped. Block multiplication
  uses the cache-friendly `i-k-j` loop order.
* **OpenMP** – same layout as the sequential program, but the loops over the `q²` blocks
  (alignment, multiplication, shifts) use `#pragma omp parallel for schedule(static)` with
  `p` threads. Every block of `C` is written by exactly one thread, so no locking is needed.
* **MPI** – `MPI_Cart_create` builds a periodic `q × q` grid, rank 0 scatters the blocks
  (`MPI_Scatter`), alignment and shifts use `MPI_Sendrecv` with the neighbours returned by
  `MPI_Cart_shift`, and `MPI_Gather` collects `C` on rank 0. Each phase is timed separately.

## Results summary

Speedups are measured relative to the same program with one block/thread/process
(see the report for tables, graphs and discussion).

* **Sequential:** speedup ≈ 1 for every `p` (one core only), as expected.
* **OpenMP:** no consistent gain for `n ≤ 960`; 1.36× / 1.52× / 1.51× with 4 / 9 / 16
  threads at `n = 1920`.
* **MPI:** at `n = 960`, 4.16× (4 processes), 8.61× (9) and 11.13× (16).

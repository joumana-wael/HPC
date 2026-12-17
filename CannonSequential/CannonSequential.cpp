// ============================================================
// Project #6: Parallel Cannon's Algorithm  -  SEQUENTIAL version
// Author : Hana
// Branch : hana
//
// This is the baseline (one thread, one process). Joumana's OpenMP
// version and Jada's MPI version are compared against it.
//
// It does Cannon's algorithm on ONE core by "pretending" there is
// a q x q grid of processors (q = sqrt(p)). Each "processor" is just
// one block of the matrix, and we visit the blocks with ordinary loops.
//
// Steps from the project description:
//   1. Split A and B into p blocks (a q x q grid of blocks).
//   2. Block (i,j) has size (n/q) x (n/q).
//   3. Block (i,j) is responsible for block C(i,j).
//   4. Align: shift row i of A blocks LEFT by i, and
//             shift column j of B blocks UP by j (with wraparound).
//   5. Multiply the local blocks and add into C(i,j).
//   6. Shift A one block LEFT and B one block UP (with wraparound).
//   7. Repeat q times in total.
//
// Usage:
//   CannonSequential            -> asks you for n and p
//   CannonSequential n p        -> random matrices (same ones as the OpenMP version)
//   CannonSequential n p manual -> you type the matrices yourself
// ============================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

// Biggest n we allow. 6 matrices of n*n doubles must fit in memory.
const int MAX_N = 4096;
// The slow "plain" check is only run up to this size (it is O(n^3)).
const int MAX_N_FOR_CHECK = 1024;

// ------------------------------------------------------------
// Copy one block (bs x bs) from block position (srcI, srcJ) of
// matrix src to block position (dstI, dstJ) of matrix dst.
// Matrices are stored as one long row-by-row array of n*n numbers.
// ------------------------------------------------------------
void copyBlock(const vector<double>& src, vector<double>& dst,
               int srcI, int srcJ, int dstI, int dstJ, int bs, int n)
{
    for (int r = 0; r < bs; r++)
    {
        size_t from = ((size_t)srcI * bs + r) * n + (size_t)srcJ * bs;
        size_t to   = ((size_t)dstI * bs + r) * n + (size_t)dstJ * bs;
        for (int c = 0; c < bs; c++)
            dst[to + c] = src[from + c];
    }
}

// ------------------------------------------------------------
// C(i,j) += A(i,j) * B(i,j)   (block times block, added to C)
// ------------------------------------------------------------
void multiplyBlock(const vector<double>& A, const vector<double>& B,
                   vector<double>& C, int i, int j, int bs, int n)
{
    for (int r = 0; r < bs; r++)
    {
        for (int k = 0; k < bs; k++)
        {
            double a = A[((size_t)i * bs + r) * n + (size_t)j * bs + k];
            for (int c = 0; c < bs; c++)
            {
                C[((size_t)i * bs + r) * n + (size_t)j * bs + c] +=
                    a * B[((size_t)i * bs + k) * n + (size_t)j * bs + c];
            }
        }
    }
}

// ------------------------------------------------------------
// Cannon's algorithm, one thread. Returns C = A x B.
// ------------------------------------------------------------
vector<double> cannonSequential(const vector<double>& A,
                                const vector<double>& B,
                                int n, int q)
{
    int bs = n / q;                    // block size
    size_t total = (size_t)n * n;

    vector<double> C(total, 0.0);      // the answer, starts at zero
    vector<double> Acur(total), Bcur(total);    // blocks currently "held"
    vector<double> Anext(total), Bnext(total);  // used while shifting

    // Step 4: initial alignment
    // Block (i,j) must hold A(i, j+i) and B(i+j, j)  (indexes wrap around).
    for (int i = 0; i < q; i++)
    {
        for (int j = 0; j < q; j++)
        {
            copyBlock(A, Acur, i, (j + i) % q, i, j, bs, n);
            copyBlock(B, Bcur, (i + j) % q, j, i, j, bs, n);
        }
    }

    // Steps 5-7: multiply, shift, repeat q times
    for (int step = 0; step < q; step++)
    {
        // every block multiplies what it currently holds
        for (int i = 0; i < q; i++)
            for (int j = 0; j < q; j++)
                multiplyBlock(Acur, Bcur, C, i, j, bs, n);

        if (step == q - 1)
            break;                     // no need to shift after the last multiply

        // A moves one block left, B moves one block up (wraparound)
        for (int i = 0; i < q; i++)
        {
            for (int j = 0; j < q; j++)
            {
                copyBlock(Acur, Anext, i, (j + 1) % q, i, j, bs, n);
                copyBlock(Bcur, Bnext, (i + 1) % q, j, i, j, bs, n);
            }
        }
        swap(Acur, Anext);
        swap(Bcur, Bnext);
    }

    return C;
}

// ------------------------------------------------------------
// Plain triple-loop multiplication. Used ONLY to double-check
// that Cannon's answer is correct.
// ------------------------------------------------------------
vector<double> plainMultiply(const vector<double>& A,
                             const vector<double>& B, int n)
{
    vector<double> C((size_t)n * n, 0.0);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
        {
            double a = A[(size_t)i * n + k];
            for (int j = 0; j < n; j++)
                C[(size_t)i * n + j] += a * B[(size_t)k * n + j];
        }
    return C;
}

int main(int argc, char* argv[])
{
    int n = 0, p = 0;
    bool manual = false;

    // ---- Step 1: read n and p ----
    if (argc >= 3)
    {
        n = atoi(argv[1]);
        p = atoi(argv[2]);
        if (argc >= 4 && string(argv[3]) == "manual")
            manual = true;
    }
    else
    {
        cout << "Enter matrix dimension n: ";
        if (!(cin >> n))
        {
            cout << "Invalid matrix dimension.\n";
            return 1;
        }
        cout << "Enter number of blocks p (perfect square): ";
        if (!(cin >> p))
        {
            cout << "Invalid number of blocks.\n";
            return 1;
        }
        cout << "Type the matrices yourself? (1 = yes, 0 = no, use random): ";
        int answer = 0;
        cin >> answer;
        manual = (answer == 1);
    }

    // ---- Step 2: check the input ----
    if (n <= 0 || p <= 0)
    {
        cout << "Error: n and p must be positive numbers.\n";
        return 1;
    }
    if (n > MAX_N)
    {
        cout << "Error: n is limited to " << MAX_N << " (memory safety).\n";
        return 1;
    }

    int q = (int)llround(sqrt((double)p));
    if (q * q != p)
    {
        cout << "Error: p must be a perfect square (1, 4, 9, 16, ...).\n";
        return 1;
    }
    if (n % q != 0)
    {
        cout << "Error: n must be divisible by " << q << ".\n";
        return 1;
    }

    int bs = n / q;
    size_t total = (size_t)n * n;

    // ---- Step 3: build the matrices ----
    vector<double> A(total), B(total);

    if (manual)
    {
        cout << "Enter elements of matrix A (" << total << " numbers):\n";
        for (size_t i = 0; i < total; i++)
            if (!(cin >> A[i]))
            {
                cout << "Error: could not read matrix A.\n";
                return 1;
            }
        cout << "Enter elements of matrix B (" << total << " numbers):\n";
        for (size_t i = 0; i < total; i++)
            if (!(cin >> B[i]))
            {
                cout << "Error: could not read matrix B.\n";
                return 1;
            }
    }
    else
    {
        // Same recipe as the OpenMP version, so both get the same matrices.
        srand(42);
        for (size_t i = 0; i < total; i++)
        {
            A[i] = rand() % 10;
            B[i] = rand() % 10;
        }
        cout << "\nMatrices generated successfully.\n";
    }

    // ---- Step 4: run Cannon's algorithm and time it ----
    auto start = chrono::steady_clock::now();
    vector<double> C = cannonSequential(A, B, n, q);
    auto end = chrono::steady_clock::now();
    double seconds = chrono::duration<double>(end - start).count();

    // ---- Step 5: show the result (small matrices only) ----
    if (n <= 8)
    {
        cout << "\nResult matrix C = A x B:\n";
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                cout << setw(10) << C[(size_t)i * n + j];
            cout << '\n';
        }
    }

    // ---- Step 6: double-check against the plain method ----
    string verdict;
    int exitCode = 0;
    if (n <= MAX_N_FOR_CHECK)
    {
        vector<double> ref = plainMultiply(A, B, n);
        double maxDiff = 0.0;
        for (size_t i = 0; i < total; i++)
            maxDiff = max(maxDiff, fabs(C[i] - ref[i]));
        if (maxDiff < 1e-6)
            verdict = "PASSED (matches plain multiplication)";
        else
        {
            verdict = "FAILED (max difference " + to_string(maxDiff) + ")";
            exitCode = 2;
        }
    }
    else
    {
        verdict = "skipped (n is bigger than " + to_string(MAX_N_FOR_CHECK) + ")";
    }

    double checksum = 0.0;
    for (size_t i = 0; i < total; i++)
        checksum += C[i];

    // ---- Step 7: print the summary ----
    cout << "\n========== Sequential Results ==========\n";
    cout << "Matrix dimension: " << n << " x " << n << '\n';
    cout << "Number of threads: 1\n";
    cout << "Block grid: " << q << " x " << q << " (p = " << p << ")\n";
    cout << "Block size: " << bs << " x " << bs << '\n';
    cout << "Execution time: " << fixed << setprecision(6) << seconds << " seconds\n";
    cout << "Checksum of C: " << fixed << setprecision(0) << checksum << '\n';
    cout << "Correctness check: " << verdict << '\n';
    cout << "========================================\n";

    return exitCode;
}

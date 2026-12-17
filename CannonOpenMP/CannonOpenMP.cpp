
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <omp.h>
#include <string>

using namespace std;

// Copy one block from source matrix to destination matrix
void copyBlock(const double* src, double* dst,
    int srcI, int srcJ,
    int dstI, int dstJ,
    int bs, int n)
{
    for (int r = 0; r < bs; r++)
    {
        size_t srcIndex = ((size_t)srcI * bs + r) * n
            + (size_t)srcJ * bs;

        size_t dstIndex = ((size_t)dstI * bs + r) * n
            + (size_t)dstJ * bs;

        for (int c = 0; c < bs; c++)
            dst[dstIndex + c] = src[srcIndex + c];
    }
}

// Multiply corresponding blocks and accumulate into C
void multiplyBlock(const double* A, const double* B, double* C,
    int i, int j, int bs, int n)
{
    for (int r = 0; r < bs; r++)
    {
        for (int k = 0; k < bs; k++)
        {
            double a = A[((size_t)i * bs + r) * n
                + (size_t)j * bs + k];

            for (int c = 0; c < bs; c++)
            {
                C[((size_t)i * bs + r) * n
                    + (size_t)j * bs + c] +=
                    a * B[((size_t)i * bs + k) * n
                    + (size_t)j * bs + c];
            }
        }
    }
}

int main()
{
    int n, p;

    // Step 1: Read matrix size and number of threads
    cout << "Enter matrix dimension n: ";
    if (!(cin >> n) || n <= 0)
    {
        cout << "Invalid matrix dimension.\n";
        return 1;
    }

    cout << "Enter number of threads (perfect square): ";
    if (!(cin >> p) || p <= 0)
    {
        cout << "Invalid number of threads.\n";
        return 1;
    }

    // Step 2: Create the logical square block grid
    int q = (int)sqrt((double)p);

    if (q * q != p)
    {
        cout << "Error: Number of threads must be a perfect square.\n";
        return 1;
    }

    if (n % q != 0)
    {
        cout << "Error: Matrix dimension must be divisible by "
            << q << ".\n";
        return 1;
    }

    int bs = n / q;
    int nBlocks = q * q;

    size_t total = (size_t)n * n;

    // Step 3: Allocate matrices
    vector<double> A(total);
    vector<double> B(total);
    vector<double> C(total, 0.0);

    vector<double> Acur(total);
    vector<double> Bcur(total);
    vector<double> Anext(total);
    vector<double> Bnext(total);

    // Step 4: Generate matrices automatically
    srand(42);

    for (size_t i = 0; i < total; i++)
    {
        A[i] = rand() % 10;
        B[i] = rand() % 10;
    }

    cout << "\nMatrices generated successfully.\n";

    // Step 5: Configure OpenMP
    omp_set_dynamic(0);
    omp_set_num_threads(p);

    // Step 6: Measure Cannon's algorithm execution time
    double start = omp_get_wtime();

    // Initial alignment:
    // Shift A left by its block-row index.
    // Shift B up by its block-column index.

#pragma omp parallel for num_threads(p) schedule(static)
    for (int idx = 0; idx < nBlocks; idx++)
    {
        int i = idx / q;
        int j = idx % q;

        copyBlock(
            A.data(), Acur.data(),
            i, (j + i) % q,
            i, j, bs, n
        );

        copyBlock(
            B.data(), Bcur.data(),
            (i + j) % q, j,
            i, j, bs, n
        );
    }

    // Step 7: Multiply blocks and perform cyclic shifts

    for (int step = 0; step < q; step++)
    {
        // Parallel block multiplication
#pragma omp parallel for num_threads(p) schedule(static)
        for (int idx = 0; idx < nBlocks; idx++)
        {
            int i = idx / q;
            int j = idx % q;

            multiplyBlock(
                Acur.data(), Bcur.data(),
                C.data(), i, j, bs, n
            );
        }

        // No shift is needed after the last multiplication
        if (step == q - 1)
            break;

        // Shift A one block left and B one block up
#pragma omp parallel for num_threads(p) schedule(static)
        for (int idx = 0; idx < nBlocks; idx++)
        {
            int i = idx / q;
            int j = idx % q;

            copyBlock(
                Acur.data(), Anext.data(),
                i, (j + 1) % q,
                i, j, bs, n
            );

            copyBlock(
                Bcur.data(), Bnext.data(),
                (i + 1) % q, j,
                i, j, bs, n
            );
        }

        swap(Acur, Anext);
        swap(Bcur, Bnext);
    }

    double end = omp_get_wtime();
    // Correctness check against a plain multiplication (not timed)
    string verdict = "skipped (n > 1024)";
    if (n <= 1024)
    {
        vector<double> R(total, 0.0);
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++)
            {
                double a = A[(size_t)i * n + k];
                for (int j = 0; j < n; j++)
                    R[(size_t)i * n + j] += a * B[(size_t)k * n + j];
            }

        double maxDiff = 0.0;
        for (size_t x = 0; x < total; x++)
            maxDiff = max(maxDiff, fabs(R[x] - C[x]));

        verdict = (maxDiff < 1e-6) ? "PASSED (matches plain multiplication)"
            : "FAILED";
    }

    double checksum = 0.0;
    for (size_t x = 0; x < total; x++)
        checksum += C[x];

    // Step 8: Display result only for small matrices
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


    // Step 9: Display execution information
    cout << "\n========== OpenMP Results ==========\n";
    cout << "Matrix dimension: " << n << " x " << n << '\n';
    cout << "Number of threads: " << p << '\n';
    cout << "Process grid: " << q << " x " << q << '\n';
    cout << "Block size: " << bs << " x " << bs << '\n';
    cout << "Execution time: " << fixed << setprecision(6)
        << (end - start) << " seconds\n";
    cout << "Checksum of C: " << fixed << setprecision(0) << checksum << '\n';
    cout << "Correctness check: " << verdict << '\n';

    cout << "====================================\n";

    return 0;
}

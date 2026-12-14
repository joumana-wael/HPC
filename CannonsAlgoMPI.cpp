#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>

using namespace std;

// Multiply two local blocks and accumulate the result
void multiplyBlocks(const vector<double>& A,
                    const vector<double>& B,
                    vector<double>& C,
                    int blockSize)
{
    for (int i = 0; i < blockSize; i++)
    {
        for (int j = 0; j < blockSize; j++)
        {
            for (int k = 0; k < blockSize; k++)
            {
                C[i * blockSize + j] +=
                    A[i * blockSize + k] *
                    B[k * blockSize + j];
            }
        }
    }
}

// Shift a block using MPI_Sendrecv
void shiftBlock(vector<double>& block,
                int source,
                int destination,
                int blockSize,
                MPI_Comm comm)
{
    vector<double> temp(blockSize * blockSize);

    MPI_Sendrecv(
        block.data(), blockSize * blockSize, MPI_DOUBLE,
        destination, 0,
        temp.data(), blockSize * blockSize, MPI_DOUBLE,
        source, 0,
        comm, MPI_STATUS_IGNORE
    );

    block = temp;
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Step 1: Create a 2D Cartesian process grid

    int q = (int)sqrt(size);

    if (q * q != size)
    {
        if (rank == 0)
            cout << "Error: Number of processes must be a perfect square."
                 << endl;

        MPI_Finalize();
        return 1;
    }

    int dims[2] = {q, q};
    int periods[2] = {1, 1}; // Wraparound enabled
    int reorder = 0;

    MPI_Comm cartComm;

    MPI_Cart_create(
        MPI_COMM_WORLD,
        2,
        dims,
        periods,
        reorder,
        &cartComm
    );

    int coords[2];

    MPI_Cart_coords(cartComm, rank, 2, coords);

    int row = coords[0];
    int col = coords[1];

    // Step 2: Read matrix dimension and matrices on process 0

    int n = 0;

    vector<double> A, B, C;

    if (rank == 0)
    {
        cout << "Enter matrix dimension n: ";
        cin >> n;

        if (n <= 0 || n % q != 0)
        {
            cout << "Error: n must be positive and divisible by "
                 << q << "." << endl;

            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        A.resize(n * n);
        B.resize(n * n);
        C.resize(n * n, 0.0);

        cout << "Enter elements of matrix A:" << endl;

        for (int i = 0; i < n * n; i++)
            cin >> A[i];

        cout << "Enter elements of matrix B:" << endl;

        for (int i = 0; i < n * n; i++)
            cin >> B[i];
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int blockSize = n / q;
    int blockElements = blockSize * blockSize;

    // Step 3: Distribute matrix blocks among processes

    vector<double> localA(blockElements);
    vector<double> localB(blockElements);
    vector<double> localC(blockElements, 0.0);

    vector<double> sendA, sendB;

    if (rank == 0)
    {
        sendA.resize(size * blockElements);
        sendB.resize(size * blockElements);

        // Pack matrix blocks in process-grid order

        for (int r = 0; r < q; r++)
        {
            for (int c = 0; c < q; c++)
            {
                int process = r * q + c;

                for (int i = 0; i < blockSize; i++)
                {
                    for (int j = 0; j < blockSize; j++)
                    {
                        int globalIndex =
                            (r * blockSize + i) * n +
                            (c * blockSize + j);

                        int localIndex =
                            process * blockElements +
                            i * blockSize + j;

                        sendA[localIndex] = A[globalIndex];
                        sendB[localIndex] = B[globalIndex];
                    }
                }
            }
        }
    }

    MPI_Scatter(
        rank == 0 ? sendA.data() : nullptr,
        blockElements, MPI_DOUBLE,
        localA.data(),
        blockElements, MPI_DOUBLE,
        0, cartComm
    );

    MPI_Scatter(
        rank == 0 ? sendB.data() : nullptr,
        blockElements, MPI_DOUBLE,
        localB.data(),
        blockElements, MPI_DOUBLE,
        0, cartComm
    );

    // Step 4: Initial alignment (skewing)

    int source, destination;

    // Shift A left by the process row index

    MPI_Cart_shift(
        cartComm, 1, -1,
        &source, &destination
    );

    for (int i = 0; i < row; i++)
    {
        shiftBlock(
            localA, source, destination,
            blockSize, cartComm
        );
    }

    // Shift B up by the process column index

    MPI_Cart_shift(
        cartComm, 0, -1,
        &source, &destination
    );

    for (int i = 0; i < col; i++)
    {
        shiftBlock(
            localB, source, destination,
            blockSize, cartComm
        );
    }

    // Step 5: Perform multiplication and cyclic shifting

    int srcA, dstA, srcB, dstB;

    MPI_Cart_shift(
        cartComm, 1, -1,
        &srcA, &dstA
    );

    MPI_Cart_shift(
        cartComm, 0, -1,
        &srcB, &dstB
    );

    for (int step = 0; step < q; step++)
    {
        // Local block multiplication

        multiplyBlocks(
            localA, localB, localC, blockSize
        );

        // Shift A one position left

        // Shift B one position up

        if (step < q - 1)
        {
            shiftBlock(
                localA, srcA, dstA,
                blockSize, cartComm
            );

            shiftBlock(
                localB, srcB, dstB,
                blockSize, cartComm
            );
        }
    }

    // Step 6: Gather result blocks

    vector<double> gatheredC;

    if (rank == 0)
        gatheredC.resize(size * blockElements);

    MPI_Gather(
        localC.data(),
        blockElements, MPI_DOUBLE,
        rank == 0 ? gatheredC.data() : nullptr,
        blockElements, MPI_DOUBLE,
        0, cartComm
    );

    // Step 7: Reconstruct the complete matrix C

    if (rank == 0)
    {
        for (int r = 0; r < q; r++)
        {
            for (int c = 0; c < q; c++)
            {
                int process = r * q + c;

                for (int i = 0; i < blockSize; i++)
                {
                    for (int j = 0; j < blockSize; j++)
                    {
                        int globalIndex =
                            (r * blockSize + i) * n +
                            (c * blockSize + j);

                        int localIndex =
                            process * blockElements +
                            i * blockSize + j;

                        C[globalIndex] = gatheredC[localIndex];
                    }
                }
            }
        }

        cout << "\nResult matrix C = A x B:\n";

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                cout << C[i * n + j] << "\t";

            cout << endl;
        }
    }

    MPI_Comm_free(&cartComm);

    MPI_Finalize();

    return 0;
}

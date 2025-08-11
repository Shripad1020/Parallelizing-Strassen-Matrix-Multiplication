#include <omp.h>
#include <stdlib.h>
#include <iostream>
#include <math.h>

int matrix_serialization_limit;

int **arrayInitialization(int rows, int cols) {
    int **matrixPtr = new int *[rows];

    int *matrixRowCols = new int[rows * cols];

    for (int i = 0; i < rows; i++) {
        matrixPtr[i] = matrixRowCols + (cols * i);
    }

    return matrixPtr;
}

void memoryClean(int **array) {
    delete[] *array;
    delete[] array;
}

void sequentialMatrixMultiplication(int matrix_size, int **A, int **B, int **C) {
    for (int i = 0; i < matrix_size; i++) {
        for (int j = 0; j < matrix_size; j++) {
            C[i][j] = 0.0;
            for (int k = 0; k < matrix_size; k++)
                C[i][j] += A[i][k] * B[k][j];
        }
    }
}

void matrixCopy(int **X, int m, int **Y, int mf, int nf) {
    for (int i = 0; i < m; i++) {
        X[i] = &Y[mf + i][nf];
    }
}

void addMatrices(int **T, int m, int n, int **X, int **Y) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            T[i][j] = X[i][j] + Y[i][j];
        }
    }
}

void subtractMatrices(int **T, int m, int n, int **X, int **Y) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            T[i][j] = X[i][j] - Y[i][j];
        }
    }
}

void StrassenMatrixMultiplication(int matrix_size, int **A, int **B, int **C) {
    if (matrix_size <= matrix_serialization_limit) {
        sequentialMatrixMultiplication(matrix_size, A, B, C);
    } else {
        int a = matrix_size / 2;
        int b = matrix_size / 2;
        int c = matrix_size / 2;
        int sub_matrix_size = matrix_size / 2;

        int **M1 = arrayInitialization(a, b);
        int **M2 = arrayInitialization(a, b);
        int **M3 = arrayInitialization(a, b);
        int **M4 = arrayInitialization(a, b);
        int **M5 = arrayInitialization(a, b);
        int **M6 = arrayInitialization(a, b);
        int **M7 = arrayInitialization(a, b);

        int **wAM1 = arrayInitialization(a, c);
        int **wBM1 = arrayInitialization(c, b);
        int **wAM2 = arrayInitialization(a, c);
        int **wBM3 = arrayInitialization(c, b);
        int **wBM4 = arrayInitialization(c, b);
        int **wAM5 = arrayInitialization(a, c);
        int **wAM6 = arrayInitialization(a, c);
        int **wBM6 = arrayInitialization(c, b);
        int **wAM7 = arrayInitialization(a, c);
        int **wBM7 = arrayInitialization(c, b);

        int **A11 = new int *[a];
        int **A12 = new int *[a];
        int **A21 = new int *[a];
        int **A22 = new int *[a];

        int **B11 = new int *[c];
        int **B12 = new int *[c];
        int **B21 = new int *[c];
        int **B22 = new int *[c];

        int **C11 = new int *[a];
        int **C12 = new int *[a];
        int **C21 = new int *[a];
        int **C22 = new int *[a];

        matrixCopy(A11, a, A, 0, 0);
        matrixCopy(A12, a, A, 0, c);
        matrixCopy(A21, a, A, a, 0);
        matrixCopy(A22, a, A, a, c);

        matrixCopy(B11, c, B, 0, 0);
        matrixCopy(B12, c, B, 0, b);
        matrixCopy(B21, c, B, c, 0);
        matrixCopy(B22, c, B, c, b);

        matrixCopy(C11, a, C, 0, 0);
        matrixCopy(C12, a, C, 0, b);
        matrixCopy(C21, a, C, a, 0);
        matrixCopy(C22, a, C, a, b);

        #pragma omp task
        {
            addMatrices(wAM1, a, c, A11, A22);
            addMatrices(wBM1, c, b, B11, B22);
            StrassenMatrixMultiplication(sub_matrix_size, wAM1, wBM1, M1);
        }

        #pragma omp task
        {
            addMatrices(wAM2, a, c, A21, A22);
            StrassenMatrixMultiplication(sub_matrix_size, wAM2, B11, M2);
        }

        #pragma omp task
        {
            subtractMatrices(wBM3, c, b, B12, B22);
            StrassenMatrixMultiplication(sub_matrix_size, A11, wBM3, M3);
        }

        #pragma omp task
        {
            subtractMatrices(wBM4, c, b, B21, B11);
            StrassenMatrixMultiplication(sub_matrix_size, A22, wBM4, M4);
        }

        #pragma omp task
        {
            addMatrices(wAM5, a, c, A11, A12);
            StrassenMatrixMultiplication(sub_matrix_size, wAM5, B22, M5);
        }

        #pragma omp task
        {
            subtractMatrices(wAM6, a, c, A21, A11);
            addMatrices(wBM6, c, b, B11, B12);
            StrassenMatrixMultiplication(sub_matrix_size, wAM6, wBM6, M6);
        }

        #pragma omp task
        {
            subtractMatrices(wAM7, a, c, A12, A22);
            addMatrices(wBM7, c, b, B21, B22);
            StrassenMatrixMultiplication(sub_matrix_size, wAM7, wBM7, M7);
        }

        #pragma omp taskwait
        #pragma omp parallel for
        for (int i = 0; i < a; i++) {
            for (int j = 0; j < b; j++) {
                C11[i][j] = M1[i][j] + M4[i][j] - M5[i][j] + M7[i][j];
                C12[i][j] = M3[i][j] + M5[i][j];
                C21[i][j] = M2[i][j] + M4[i][j];
                C22[i][j] = M1[i][j] - M2[i][j] + M3[i][j] + M6[i][j];
            }
        }

        memoryClean(M1);
        memoryClean(M2);
        memoryClean(M3);
        memoryClean(M4);
        memoryClean(M5);
        memoryClean(M6);
        memoryClean(M7);

        memoryClean(wAM1);
        memoryClean(wBM1);
        memoryClean(wAM2);
        memoryClean(wBM3);
        memoryClean(wBM4);
        memoryClean(wAM5);
        memoryClean(wAM6);
        memoryClean(wBM6);
        memoryClean(wAM7);
        memoryClean(wBM7);

        delete[] A11;
        delete[] A12;
        delete[] A21;
        delete[] A22;
        delete[] B11;
        delete[] B12;
        delete[] B21;
        delete[] B22;
        delete[] C11;
        delete[] C12;
        delete[] C21;
        delete[] C22;
    }
}

void mm(int matrix_size, int ** A, int ** B, int ** C) {
    #pragma omp parallel
    {
        #pragma omp single
        {
            StrassenMatrixMultiplication(matrix_size, A, B, C);
        }
    }
}

int main(int argc, char *argv[]) {

    if (argc != 4) {
		printf("Arguments needed: <k> <k'> <No. of threads>\n");
    	exit(0);
    }

    int k = atoi(argv[1]);
    int k1 = atoi(argv[2]);
    int proc = atoi(argv[3]);

    if (k1 > k) {
        printf("k' should be less than or equal to K\n");
        exit(0);
    }

    matrix_serialization_limit = pow(2, (k - k1));


    double start, end;

    int size = pow(2, k);

    int **A = arrayInitialization(size, size);
    int **B = arrayInitialization(size, size);
    int **C = arrayInitialization(size, size);
    int **D = arrayInitialization(size, size);

    srand((unsigned) time(NULL));

    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            B[i][j] = rand() % 100;
            A[i][j] = rand() % 100;

        }
    }

    omp_set_dynamic(0); // Explicitly disable dynamic teams
    omp_set_num_threads(proc);

    start = omp_get_wtime();
    mm(size, A, B, C);
    end = omp_get_wtime();
    double elapsed_secs = end - start;

    // To validate our answer
    sequentialMatrixMultiplication(size, A, B, D);

    int error_count = 0;
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            if (C[i][j] != D[i][j]) {
                error_count++;
            }
        }
    }

    if (error_count == 0) {
        printf("Correct: matrix size = %d, K' = %d, # of proc = %d, Exec time = %lf sec, Errors = %d \n", size, k1, omp_get_max_threads(), elapsed_secs, error_count);
    } else {
        printf("Incorrect: matrix size = %d, K' = %d, # of proc = %d, Exec time = %lf sec, Errors = %d \n", size, k1, omp_get_max_threads(), elapsed_secs, error_count);
    }

    memoryClean(A);
    memoryClean(B);
    memoryClean(C);
    memoryClean(D);

    return 0;
}

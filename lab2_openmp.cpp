#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

#ifdef _WIN32
#include <Windows.h>
#endif

using namespace std;
using namespace std::chrono;

using Matrix = vector<double>;

struct Config {
    string matrixAPath = "matrix_A.txt";
    string matrixBPath = "matrix_B.txt";
    string resultPath = "result_matrix.txt";
    int threads = 1;
    int cores = 0;
};

bool parseArgs(int argc, char* argv[], Config& config) {
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--a" && i + 1 < argc) {
            config.matrixAPath = argv[++i];
        } else if (arg == "--b" && i + 1 < argc) {
            config.matrixBPath = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            config.resultPath = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            config.threads = stoi(argv[++i]);
        } else if (arg == "--cores" && i + 1 < argc) {
            config.cores = stoi(argv[++i]);
        } else {
            return false;
        }
    }
    return config.threads > 0;
}

void printUsage() {
    cout << "Usage: lab2 [--a matrix_A.txt] [--b matrix_B.txt] [--out result_matrix.txt] "
            "[--threads N] [--cores N]\n";
}

Matrix readMatrixFromFile(const string& filename, int& n) {
    ifstream file(filename);
    if (!file.is_open()) {
        throw runtime_error("Cannot open file: " + filename);
    }

    file >> n;
    if (n <= 0) {
        throw runtime_error("Invalid matrix size in file: " + filename);
    }

    Matrix matrix(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (!(file >> matrix[static_cast<size_t>(i) * n + j])) {
                throw runtime_error("Invalid matrix data in file: " + filename);
            }
        }
    }
    return matrix;
}

void writeMatrixToFile(const Matrix& matrix, int n, const string& filename) {
    ofstream file(filename);
    if (!file.is_open()) {
        throw runtime_error("Cannot write file: " + filename);
    }

    file << n << "\n";
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            file << matrix[static_cast<size_t>(i) * n + j];
            if (j + 1 < n) {
                file << ' ';
            }
        }
        file << "\n";
    }
}

Matrix transposeMatrix(const Matrix& matrix, int n) {
    Matrix transposed(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            transposed[static_cast<size_t>(j) * n + i] = matrix[static_cast<size_t>(i) * n + j];
        }
    }
    return transposed;
}

int limitProcessToCores(int cores) {
#ifdef _WIN32
    if (cores <= 0) return 0;

    DWORD_PTR processMask = 0;
    DWORD_PTR systemMask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &processMask, &systemMask)) {
        return 0;
    }

    DWORD_PTR mask = 0;
    int count = 0;
    for (int bit = 0; bit < static_cast<int>(sizeof(DWORD_PTR) * 8); ++bit) {
        DWORD_PTR current = static_cast<DWORD_PTR>(1) << bit;
        if ((systemMask & current) != 0) {
            mask |= current;
            ++count;
            if (count == cores) break;
        }
    }

    if (mask == 0 || !SetProcessAffinityMask(GetCurrentProcess(), mask)) {
        return 0;
    }
    return count;
#else
    (void)cores;
    return 0;
#endif
}

Matrix multiplyMatricesOpenMP(const Matrix& A, const Matrix& B, int n, int threads) {
    Matrix C(static_cast<size_t>(n) * n, 0.0);
    Matrix Bt = transposeMatrix(B, n);

    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += A[static_cast<size_t>(i) * n + k] * Bt[static_cast<size_t>(j) * n + k];
            }
            C[static_cast<size_t>(i) * n + j] = sum;
        }
    }
    return C;
}

int main(int argc, char* argv[]) {
    try {
        Config config;
        if (!parseArgs(argc, argv, config)) {
            printUsage();
            return 1;
        }

        int nA = 0;
        int nB = 0;
        Matrix A = readMatrixFromFile(config.matrixAPath, nA);
        Matrix B = readMatrixFromFile(config.matrixBPath, nB);

        if (nA != nB) {
            throw runtime_error("Matrix dimensions do not match");
        }

        int usedCores = limitProcessToCores(config.cores);

        auto start = high_resolution_clock::now();
        Matrix C = multiplyMatricesOpenMP(A, B, nA, config.threads);
        auto end = high_resolution_clock::now();

        writeMatrixToFile(C, nA, config.resultPath);

        auto ms = duration_cast<milliseconds>(end - start).count();
        long long taskVolume = 2LL * nA * nA * nA;
        cout << "N=" << nA
             << " | Threads: " << config.threads
             << " | Cores: " << (usedCores > 0 ? usedCores : config.cores)
             << " | Time: " << ms << " ms"
             << " | Task volume: " << taskVolume << " operations\n";
        cout << "Saved result: " << config.resultPath << "\n";
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}

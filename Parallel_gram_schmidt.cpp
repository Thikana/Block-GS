#include <iostream>
#include <cmath>
#include <omp.h>

class Matrix {
public:
    double A[4][4] = {
        { 4,  1, -1,  2},
        { 1,  5,  2, -1},
        {-1,  2,  6,  1},
        { 2, -1,  1,  7}
    };

    // Print a 4x4 matrix
    void print4x4(double M[4][4], const char* name) {
        std::cout << name << " =\n";
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++)
                std::cout << M[i][j] << " ";
            std::cout << "\n";
        }
        std::cout << "\n";
    }
};

class MGS {
public:
    void compute(double Ablock[4][2], double Q[4][2], double R[2][2]) {
        double u[4][2];

        // copy columns at once
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 2; j++)
                u[i][j] = Ablock[i][j];

        for (int k = 0; k < 2; k++) {
            // remove projection onto earlier columns
            for (int i = 0; i < k; i++) {
                double dot = 0;
                for (int r = 0; r < 4; r++)
                    dot += Q[r][i] * u[r][k];
                R[i][k] = dot;

                for (int r = 0; r < 4; r++)
                    u[r][k] -= R[i][k] * Q[r][i];
            }

            // normalize
            double norm = 0;
            for (int r = 0; r < 4; r++)
                norm += u[r][k] * u[r][k];
            norm = std::sqrt(norm);
            R[k][k] = norm;

            for (int r = 0; r < 4; r++)
                Q[r][k] = u[r][k] / norm;
        }
    }
};

class Householder {
public:
    void compute(double Z[4][2], double Qhat[4][2], double S[2][2]) {
        double R[4][2];
        double Q[4][4];

        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 2; j++)
                R[i][j] = Z[i][j];

        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                Q[i][j] = (i == j) ? 1.0 : 0.0;

        // two reflection steps (Z has 2 columns)
        for (int k = 0; k < 2; k++) {
            int len = 4 - k;
            double x[4];
            for (int i = 0; i < len; i++)
                x[i] = R[k + i][k];

            double normX = 0;
            for (int i = 0; i < len; i++)
                normX += x[i] * x[i];
            normX = std::sqrt(normX);

            double sign = (x[0] >= 0) ? 1.0 : -1.0;
            double alpha = -sign * normX;

            double v[4];
            for (int i = 0; i < len; i++)
                v[i] = x[i];
            v[0] -= alpha;

            double vNorm2 = 0;
            for (int i = 0; i < len; i++)
                vNorm2 += v[i] * v[i];

            if (vNorm2 == 0) continue;
            double tau = 2.0 / vNorm2;

            // build full 4x4 reflector H
            double H[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    H[i][j] = (i == j) ? 1.0 : 0.0;

            for (int i = 0; i < len; i++)
                for (int j = 0; j < len; j++)
                    H[k + i][k + j] -= tau * v[i] * v[j];

            // R = H * R
            double newR[4][2];
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 2; j++) {
                    double sum = 0;
                    for (int p = 0; p < 4; p++)
                        sum += H[i][p] * R[p][j];
                    newR[i][j] = sum;
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 2; j++)
                    R[i][j] = newR[i][j];

            // Q = Q * H
            double newQ[4][4];
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    double sum = 0;
                    for (int p = 0; p < 4; p++)
                        sum += Q[i][p] * H[p][j];
                    newQ[i][j] = sum;
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    Q[i][j] = newQ[i][j];
        }

        // thin Q = first 2 columns, S = top 2x2 block of R
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 2; j++)
                Qhat[i][j] = Q[i][j];

        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                S[i][j] = R[i][j];
    }
};

class MergeOperator {
public:
    double C[2][2];
    double Z[4][2];
    double Qhat[4][2];
    double S[2][2];

    void compute(double Q1[4][2], double R1[2][2], double Q2[4][2], double R2[2][2],
                 double Qmerged[4][4], double Rmerged[4][4]) {

        // C = Q1^T * Q2
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0;
                for (int r = 0; r < 4; r++)
                    sum += Q1[r][i] * Q2[r][j];
                C[i][j] = sum;
            }

        // Z = Q2 - Q1 * C
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0;
                for (int p = 0; p < 2; p++)
                    sum += Q1[i][p] * C[p][j];
                Z[i][j] = Q2[i][j] - sum;
            }

        // Householder QR on Z
        Householder hh;
        hh.compute(Z, Qhat, S);

        // Qmerged = [ Q1  Qhat ]
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 2; j++) {
                Qmerged[i][j] = Q1[i][j];
                Qmerged[i][j + 2] = Qhat[i][j];
            }

        // C * R2
        double CR2[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0;
                for (int p = 0; p < 2; p++)
                    sum += C[i][p] * R2[p][j];
                CR2[i][j] = sum;
            }

        // S * R2
        double SR2[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0;
                for (int p = 0; p < 2; p++)
                    sum += S[i][p] * R2[p][j];
                SR2[i][j] = sum;
            }

        // Rmerged = [ R1   C*R2 ]
        //           [ 0    S*R2 ]
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                Rmerged[i][j] = R1[i][j];
                Rmerged[i][j + 2] = CR2[i][j];
                Rmerged[i + 2][j] = 0.0;
                Rmerged[i + 2][j + 2] = SR2[i][j];
            }
    }
};

class BlockGS : public Matrix {
public:
    static const int P = 2;   // number of 4x2 blocks

    double Block[P][4][2];
    double Q[P][4][2];
    double R[P][2][2];
    double Qmerged[4][4], Rmerged[4][4];

    MGS block[P];
    MergeOperator merge;

    void run() {
        // split A into P blocks of 4x2 columns each
        for (int b = 0; b < P; b++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 2; j++)
                    Block[b][i][j] = A[i][b * 2 + j];

        print4x4(A, "Original Matrix A");

        // local QR decompositions, run in parallel over block index i
        #pragma omp parallel
        {
            #pragma omp for
            for (int i = 0; i < P; i++) {
                block[i].compute(Block[i], Q[i], R[i]);
            }
        }

        // merge the two local QR results
        merge.compute(Q[0], R[0], Q[1], R[1], Qmerged, Rmerged);

        print4x4(Qmerged, "Final Merged Q");
        print4x4(Rmerged, "Final Merged R");
    }
};

int main() {
    BlockGS obj;
    obj.run();
    return 0;
}

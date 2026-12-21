#include <mpi.h>
#include <cuda_runtime.h>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

bool read_int(const char *s, int &v) {
    char *end;
    errno = 0;
    long x = std::strtol(s, &end, 10);
    if (s == end || *end != '\0' || errno == ERANGE || x < INT_MIN || x > INT_MAX)
        return false;
    v = (int)x;
    return true;
}

bool read_double(const char *s, double &v) {
    char *end;
    errno = 0;
    v = std::strtod(s, &end);
    if (s == end || *end != '\0') return false;
    if (errno == ERANGE || !std::isfinite(v)) return false;
    return true;
}

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(code));
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
}

__global__ void init(double *a, double *old, const double *sx, const double *sy,
                     int nx, int m) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = m * m;
    if (q >= plane) return;
    double yz = sy[q / m] * sy[q % m];
    for (int i = 1; i <= nx; i++) {
        a[i * plane + q] = sx[i] * yz;
        old[i * plane + q] = 0;
    }
}

__global__ void step(const double *a, double *old, const double *sx, const double *sy,
                     double *error, int begin, int end, int m, double rx, double ry, double rz,
                     double ct, bool first, bool edges) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = m * m;
    if (q >= plane) return;
    int j = q / m, k = q % m;
    double e = 0;
    if (j > 0 && j < m - 1 && k > 0 && k < m - 1) {
        double yz = sy[j] * sy[k] * ct;
        int stride = edges ? end - 1 : 1;
        for (int i = begin; i <= end; i += stride) {
            int p = i * plane + q;
            double d = rx * (a[p - plane] - 2 * a[p] + a[p + plane])
                     + ry * (a[p - m] - 2 * a[p] + a[p + m])
                     + rz * (a[p - 1] - 2 * a[p] + a[p + 1]);
            double v;
            if (first)
                v = a[p] + 0.5 * d;
            else
                v = 2 * a[p] - old[p] + d;
            old[p] = v;
            double diff = fabs(v - sx[i] * yz);
            if (!isfinite(v)) e = INFINITY;
            if (diff > e) e = diff;
        }
    }
    if (edges && error[q] > e) e = error[q];
    error[q] = e;
    if (first || e > error[plane + q]) error[plane + q] = e;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procs);
    int n, steps;
    double lx, ly, lz;
    if ((argc != 6 && argc != 7) || !read_int(argv[1], n) || !read_int(argv[2], steps)
        || !read_double(argv[3], lx) || !read_double(argv[4], ly) || !read_double(argv[5], lz)
        || n < 4 || n > 1024 || n < procs || steps < 1 || lx <= 0 || ly <= 0 || lz <= 0) {
        if (rank == 0) std::fprintf(stderr, "wave_cuda N steps Lx Ly Lz [tau], 4 <= N <= 1024\n");
        MPI_Finalize();
        return 1;
    }
    double hx = lx / n, hy = ly / n, hz = lz / n;
    double sum = 1 / (hx * hx) + 1 / (hy * hy) + 1 / (hz * hz);
    double tau = 0.5 / std::sqrt(sum);
    double pi = std::acos(-1.0);
    double w = pi * std::sqrt(4 / (lx * lx) + 1 / (ly * ly) + 1 / (lz * lz));
    if ((argc == 7 && !read_double(argv[6], tau)) || tau <= 0
        || !(tau * tau * sum > 0 && tau * tau * sum <= 1)
        || !std::isfinite(w * (steps * tau))) {
        if (rank == 0) std::fprintf(stderr, "Проверьте размеры области и шаг по времени.\n");
        MPI_Finalize();
        return 1;
    }
    double rx = (tau / hx) * (tau / hx);
    double ry = (tau / hy) * (tau / hy);
    double rz = (tau / hz) * (tau / hz);
    int base = n / procs, rest = n % procs;
    int nx = base + (rank < rest);
    int begin = rank * base + (rank < rest ? rank : rest);
    int left = (rank + procs - 1) % procs, right = (rank + 1) % procs;
    int m = n + 1, plane = m * m;
    size_t bytes = plane * sizeof(double);
    int threads = 512, blocks = (plane + threads - 1) / threads;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    int devices;
    check(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        std::fprintf(stderr, "Нет доступных GPU.\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    check(cudaSetDevice(rank % devices));
    std::vector<double> x(nx + 1), y(m), buf(2 * plane);
    for (int i = 1; i <= nx; i++) x[i] = std::sin(2 * pi * (begin + i - 1) / n);
    for (int j = 1; j < n; j++) y[j] = std::sin(pi * j / n);
    double *a, *old, *sx, *sy, *error;
    check(cudaMalloc(&a, (nx + 2) * bytes));
    check(cudaMalloc(&old, (nx + 2) * bytes));
    check(cudaMalloc(&sx, x.size() * sizeof(double)));
    check(cudaMalloc(&sy, y.size() * sizeof(double)));
    check(cudaMalloc(&error, 2 * bytes));
    bool split = procs > 1 && nx > 2;
    cudaEvent_t start_inner, end_inner;
    if (split) {
        check(cudaEventCreate(&start_inner));
        check(cudaEventCreate(&end_inner));
    }
    double setup = MPI_Wtime() - start;
    double t = MPI_Wtime();
    check(cudaMemcpy(sx, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(sy, y.data(), y.size() * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    double h2d = MPI_Wtime() - t;
    t = MPI_Wtime();
    init<<<blocks, threads>>>(a, old, sx, sy, nx, m);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    double initial = MPI_Wtime() - t;

    MPI_Barrier(MPI_COMM_WORLD);
    double calc = MPI_Wtime();
    double d2h = 0, mpi = 0, periodic = 0, compute = 0;
    for (long long s = 1; s <= steps; s++) {
        double ct = std::cos(w * (s * tau));
        t = MPI_Wtime();
        if (procs == 1) {
            check(cudaMemcpy(a, a + nx * plane, bytes, cudaMemcpyDeviceToDevice));
            check(cudaMemcpy(a + (nx + 1) * plane, a + plane, bytes, cudaMemcpyDeviceToDevice));
            check(cudaDeviceSynchronize());
            periodic += MPI_Wtime() - t;
        } else {
            check(cudaMemcpy(buf.data(), a + plane, bytes, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(buf.data() + plane, a + nx * plane, bytes, cudaMemcpyDeviceToHost));
            d2h += MPI_Wtime() - t;
            if (split) {
                check(cudaEventRecord(start_inner, 0));
                step<<<blocks, threads>>>(a, old, sx, sy, error, 2, nx - 1, m,
                                          rx, ry, rz, ct, s == 1, false);
                check(cudaGetLastError());
                check(cudaEventRecord(end_inner, 0));
            }
            t = MPI_Wtime();
            MPI_Sendrecv_replace(buf.data(), plane, MPI_DOUBLE, left, 0, right, 0,
                                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv_replace(buf.data() + plane, plane, MPI_DOUBLE, right, 1, left, 1,
                                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            mpi += MPI_Wtime() - t;
            if (split) {
                float ms;
                check(cudaEventSynchronize(end_inner));
                check(cudaEventElapsedTime(&ms, start_inner, end_inner));
                compute += ms / 1000.0;
            }
            t = MPI_Wtime();
            check(cudaMemcpy(a + (nx + 1) * plane, buf.data(), bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(a, buf.data() + plane, bytes, cudaMemcpyHostToDevice));
            check(cudaDeviceSynchronize());
            h2d += MPI_Wtime() - t;
        }
        t = MPI_Wtime();
        step<<<blocks, threads>>>(a, old, sx, sy, error, 1, nx, m,
                                  rx, ry, rz, ct, s == 1, split);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        double *temp = a;
        a = old;
        old = temp;
        compute += MPI_Wtime() - t;
    }
    t = MPI_Wtime();
    check(cudaMemcpy(buf.data(), error, 2 * bytes, cudaMemcpyDeviceToHost));
    d2h += MPI_Wtime() - t;
    t = MPI_Wtime();
    double local[2] = {0, 0}, global[2];
    for (int q = 0; q < plane; q++) {
        if (buf[q] > local[0]) local[0] = buf[q];
        if (buf[plane + q] > local[1]) local[1] = buf[plane + q];
    }
    double reduce = MPI_Wtime() - t;
    t = MPI_Wtime();
    MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    mpi += MPI_Wtime() - t;
    double seconds = MPI_Wtime() - calc;
    t = MPI_Wtime();
    if (split) {
        check(cudaEventDestroy(start_inner));
        check(cudaEventDestroy(end_inner));
    }
    check(cudaFree(error));
    check(cudaFree(sy));
    check(cudaFree(sx));
    check(cudaFree(old));
    check(cudaFree(a));
    double finish = MPI_Wtime() - t;
    double times[] = {seconds, MPI_Wtime() - start, setup, initial, periodic, compute,
                      d2h, h2d, mpi, reduce, finish};
    double max_times[11];
    MPI_Reduce(times, max_times, 11, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!std::isfinite(global[1])) MPI_Abort(MPI_COMM_WORLD, 3);
    if (rank == 0) {
        std::printf("N,steps,Lx,Ly,Lz,tau,processes,error_last,error_max,seconds,total_seconds,"
                    "setup,initial,periodic,compute,d2h,h2d,mpi,reduce,finish\n");
        std::printf("%d,%d,%.17g,%.17g,%.17g,%.17g,%d,%.17g,%.17g",
                    n, steps, lx, ly, lz, tau, procs, global[0], global[1]);
        for (double value : max_times) std::printf(",%.10g", value);
        std::printf("\n");
    }
    MPI_Finalize();
    return 0;
}

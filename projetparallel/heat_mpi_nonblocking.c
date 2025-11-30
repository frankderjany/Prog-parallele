//bahzad tabet 211341 
//yoummna kurdi 212176
//frank germain derjany 212759
//cyril boueiz  200312
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define NX_GLOBAL 192
#define NY_GLOBAL 192
#define NSTEPS 1000

const double alpha = 0.01;
const double Lx = 1.0;
const double Ly = 1.0;

#define IDX(i,j,nyh) ((i) * (nyh) + (j))

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);

    int px = dims[0];
    int py = dims[1];

    if (NX_GLOBAL % px != 0 || NY_GLOBAL % py != 0) {
        if (rank == 0) {
            fprintf(stderr, "Grid not divisible by process grid\n");
        }
        MPI_Abort(cart_comm, 1);
    }

    int local_nx = NX_GLOBAL / px;
    int local_ny = NY_GLOBAL / py;
    int nx = local_nx + 2;
    int ny = local_ny + 2;

    double dx  = Lx / (NX_GLOBAL - 1);
    double dy  = Ly / (NY_GLOBAL - 1);
    double dx2 = dx * dx;
    double dy2 = dy * dy;
    double dt  = 0.25 * (dx2 * dy2) / (alpha * (dx2 + dy2));

    double *T     = malloc(nx * ny * sizeof(double));
    double *T_new = malloc(nx * ny * sizeof(double));

    if (!T || !T_new) {
        fprintf(stderr, "Rank %d: Allocation failed\n", rank);
        MPI_Abort(cart_comm, 2);
    }

    int global_i0 = coords[0] * local_nx;
    int global_j0 = coords[1] * local_ny;

    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++)
            T[IDX(i,j,ny)] = 0.0;

    for (int i = 1; i <= local_nx; i++) {
        for (int j = 1; j <= local_ny; j++) {
            int ig = global_i0 + (i - 1);
            int jg = global_j0 + (j - 1);
            if (ig >= NX_GLOBAL/4 && ig < 3*NX_GLOBAL/4 &&
                jg >= NY_GLOBAL/4 && jg < 3*NY_GLOBAL/4) {
                T[IDX(i,j,ny)] = 1.0;
            }
        }
    }

    int north, south, west, east;
    MPI_Cart_shift(cart_comm, 0, 1, &north, &south);
    MPI_Cart_shift(cart_comm, 1, 1, &west,  &east);

    double *send_w = malloc(local_nx * sizeof(double));
    double *recv_w = malloc(local_nx * sizeof(double));
    double *send_e = malloc(local_nx * sizeof(double));
    double *recv_e = malloc(local_nx * sizeof(double));

    for (int step = 0; step < NSTEPS; step++) {

        MPI_Request reqs[8];
        int count = 0;

        if (west != MPI_PROC_NULL) {
            for (int i = 1; i <= local_nx; i++)
                send_w[i-1] = T[IDX(i,1,ny)];
        } else {
            for (int i = 1; i <= local_nx; i++)
                T[IDX(i,0,ny)] = 0.0;
        }

        if (east != MPI_PROC_NULL) {
            for (int i = 1; i <= local_nx; i++)
                send_e[i-1] = T[IDX(i,local_ny,ny)];
        } else {
            for (int i = 1; i <= local_nx; i++)
                T[IDX(i,ny-1,ny)] = 0.0;
        }

        if (north != MPI_PROC_NULL) {
            MPI_Irecv(&T[IDX(0,1,ny)], local_ny, MPI_DOUBLE,
                      north, 1, cart_comm, &reqs[count++]);
            MPI_Isend(&T[IDX(1,1,ny)], local_ny, MPI_DOUBLE,
                      north, 0, cart_comm, &reqs[count++]);
        } else {
            for (int j = 1; j <= local_ny; j++)
                T[IDX(0,j,ny)] = 0.0;
        }

        if (south != MPI_PROC_NULL) {
            MPI_Irecv(&T[IDX(nx-1,1,ny)], local_ny, MPI_DOUBLE,
                      south, 0, cart_comm, &reqs[count++]);
            MPI_Isend(&T[IDX(local_nx,1,ny)], local_ny, MPI_DOUBLE,
                      south, 1, cart_comm, &reqs[count++]);
        } else {
            for (int j = 1; j <= local_ny; j++)
                T[IDX(nx-1,j,ny)] = 0.0;
        }

        if (west != MPI_PROC_NULL) {
            MPI_Irecv(recv_w, local_nx, MPI_DOUBLE,
                      west, 3, cart_comm, &reqs[count++]);
            MPI_Isend(send_w, local_nx, MPI_DOUBLE,
                      west, 2, cart_comm, &reqs[count++]);
        }

        if (east != MPI_PROC_NULL) {
            MPI_Irecv(recv_e, local_nx, MPI_DOUBLE,
                      east, 2, cart_comm, &reqs[count++]);
            MPI_Isend(send_e, local_nx, MPI_DOUBLE,
                      east, 3, cart_comm, &reqs[count++]);
        }

        if (count > 0)
            MPI_Waitall(count, reqs, MPI_STATUSES_IGNORE);

        if (west != MPI_PROC_NULL)
            for (int i = 1; i <= local_nx; i++)
                T[IDX(i,0,ny)] = recv_w[i-1];

        if (east != MPI_PROC_NULL)
            for (int i = 1; i <= local_nx; i++)
                T[IDX(i,ny-1,ny)] = recv_e[i-1];

        for (int i = 1; i <= local_nx; i++) {
            for (int j = 1; j <= local_ny; j++) {

                int ig = global_i0 + (i - 1);
                int jg = global_j0 + (j - 1);

                if (ig == 0 || ig == NX_GLOBAL-1 ||
                    jg == 0 || jg == NY_GLOBAL-1) {
                    T_new[IDX(i,j,ny)] = 0.0;
                    continue;
                }

                double Tij   = T[IDX(i,j,ny)];
                double Tip1  = T[IDX(i+1,j,ny)];
                double Tim1  = T[IDX(i-1,j,ny)];
                double Tjp1  = T[IDX(i,j+1,ny)];
                double Tjm1  = T[IDX(i,j-1,ny)];

                double d2dx2 = (Tip1 - 2*Tij + Tim1) / dx2;
                double d2dy2 = (Tjp1 - 2*Tij + Tjm1) / dy2;

                T_new[IDX(i,j,ny)] = Tij + dt * alpha * (d2dx2 + d2dy2);
            }
        }

        double *tmp = T;
        T = T_new;
        T_new = tmp;
    }

    char fname[64];
    snprintf(fname, sizeof(fname), "final_rank%d.csv", rank);
    FILE *fp = fopen(fname, "w");
    if (fp) {
        for (int i = 1; i <= local_nx; i++) {
            for (int j = 1; j <= local_ny; j++) {
                fprintf(fp, "%lf", T[IDX(i,j,ny)]);
                if (j < local_ny) fprintf(fp, ",");
            }
            fprintf(fp, "\n");
        }
        fclose(fp);
    }

    free(T);
    free(T_new);
    free(send_w);
    free(recv_w);
    free(send_e);
    free(recv_e);

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}

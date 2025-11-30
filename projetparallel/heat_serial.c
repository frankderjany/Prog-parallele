//bahzad tabet 211341 
//yoummna kurdi 212176
//frank germain derjany 212759
//cyril boueiz  200312
#include <stdio.h>
#include <stdlib.h>

#define NX 200 
#define NY 200       
#define NSTEPS 1000   

const double alpha = 0.01;   
const double Lx = 1.0;
const double Ly = 1.0;

#define IDX(i,j) ((i) * NY + (j))

void init_field(double *T) {
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            T[IDX(i,j)] = 0.0;
        }
    }
    for (int i = NX/4; i < 3*NX/4; i++) {
        for (int j = NY/4; j < 3*NY/4; j++) {
            T[IDX(i,j)] = 1.0;   // 1 = hot
        }
    }
}
void apply_dirichlet(double *T) {
    for (int i = 0; i < NX; i++) {
        T[IDX(i,0)]     = 0.0;
        T[IDX(i,NY-1)]  = 0.0;
    }
    for (int j = 0; j < NY; j++) {
        T[IDX(0,j)]     = 0.0;
        T[IDX(NX-1,j)]  = 0.0;
    }
}

int main(void) {
    double dx = Lx / (NX - 1);
    double dy = Ly / (NY - 1);
    double dx2 = dx * dx;
    double dy2 = dy * dy;
    double dt = 0.25 * (dx2 * dy2) / (alpha * (dx2 + dy2));

    printf("dx = %g, dy = %g, dt = %g\n", dx, dy, dt);

    double *T     = malloc(NX * NY * sizeof(double));
    double *T_new = malloc(NX * NY * sizeof(double));

    if (!T || !T_new) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    init_field(T);
    apply_dirichlet(T);

    for (int n = 0; n < NSTEPS; n++) {
        for (int i = 1; i < NX - 1; i++) {
            for (int j = 1; j < NY - 1; j++) {
                double Tij   = T[IDX(i,j)];
                double T_ip1 = T[IDX(i+1,j)];
                double T_im1 = T[IDX(i-1,j)];
                double T_jp1 = T[IDX(i,j+1)];
                double T_jm1 = T[IDX(i,j-1)];

                double d2Tdx2 = (T_ip1 - 2.0*Tij + T_im1) / dx2;
                double d2Tdy2 = (T_jp1 - 2.0*Tij + T_jm1) / dy2;

                T_new[IDX(i,j)] = Tij + dt * alpha * (d2Tdx2 + d2Tdy2);
            }
        }
        apply_dirichlet(T_new);
        double *tmp = T;
        T = T_new;
        T_new = tmp;
    }

    
    FILE *f = fopen("final_field_serial.csv", "w");
    if (!f) {
        perror("fopen");
        return 1;
    }

    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            fprintf(f, "%lf", T[IDX(i,j)]);
            if (j < NY - 1) fprintf(f, ",");
        }
        fprintf(f, "\n");
    }

    fclose(f);
    free(T);
    free(T_new);

    printf("Simulation done. Output written to final_field_serial.csv\n");
    return 0;
}

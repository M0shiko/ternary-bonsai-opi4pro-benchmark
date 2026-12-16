// STREAM-style memory bandwidth (copy & triad), OpenMP. Usage: membw <threads>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N (64*1024*1024/8*4)   // 4 arrays-ish: 32M doubles = 256MB each
int main(int c,char**v){int t=c>1?atoi(v[1]):1;omp_set_num_threads(t);
 double *a=malloc(N*8),*b=malloc(N*8),*d=malloc(N*8);
 #pragma omp parallel for
 for(long i=0;i<N;i++){a[i]=1;b[i]=2;d[i]=0;}
 double bc=0,bt=0;
 for(int r=0;r<5;r++){
  double s=omp_get_wtime();
  #pragma omp parallel for
  for(long i=0;i<N;i++)d[i]=a[i];
  double e=omp_get_wtime(); double g=2.0*N*8/(e-s)/1e9; if(g>bc)bc=g;
  s=omp_get_wtime();
  #pragma omp parallel for
  for(long i=0;i<N;i++)d[i]=a[i]+3.0*b[i];
  e=omp_get_wtime(); g=3.0*N*8/(e-s)/1e9; if(g>bt)bt=g;}
 printf("%.2f,%.2f\n",bc,bt); return d[7]>0?0:1;}

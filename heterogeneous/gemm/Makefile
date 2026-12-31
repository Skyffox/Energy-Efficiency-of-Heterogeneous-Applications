all:
	nvcc -Xcompiler -Ofast -Xcompiler -fopenmp -lcuda -lgomp -o gemm gemm.cu

clean:
	rm -f *.o gemm

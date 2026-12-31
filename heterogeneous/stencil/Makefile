all:
	nvcc -Xcompiler -Ofast -Xcompiler -fopenmp -lcuda -lgomp -o stencil1d stencil1d.cu
	nvcc -Xcompiler -Ofast -Xcompiler -fopenmp -lcuda -lgomp -o stencil2d stencil2d.cu

clean:
	rm -f *.o stencil1d stencil2d

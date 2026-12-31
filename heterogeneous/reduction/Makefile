all:
	nvcc -Xcompiler -Ofast -Xcompiler -fopenmp -lcuda -lgomp -o reduction reduction.cu

clean:
	rm -f *.o reduction

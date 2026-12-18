ARCH = sm_60
HOST_COMP = mpicc
export OMPI_CC = gcc

wave_cuda: main.cu
	nvcc -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) $< -o $@ -lstdc++ -lm

clean:
	rm -f wave_cuda

.PHONY: clean

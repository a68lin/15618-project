# make  -> ./tcomp (simple timing run) and ./tcomp_bench (full benchmark + correctness checks)
# needs nvcc; built and run on GHC
# compress.cpp and compress.cu share a base name, so their objects get distinct names in build/.
NVCC   ?= nvcc
ARCH   ?= native
NVCC_HOSTFLAGS ?=
FLAGS  = $(NVCC_HOSTFLAGS) -O3 -std=c++17 -arch=$(ARCH) -Isrc -Ibenchmark -lineinfo -Xcompiler -Wall

BENCH_OBJS = build/compress_cpu.o build/compress_gpu.o build/gpu_helper.o build/bench_helper.o build/codec.o
HDRS = $(wildcard src/*.h benchmark/*.h)

all: tcomp tcomp_bench tcomp_encode

tcomp: build/main.o build/compress_gpu.o build/gpu_helper.o
	$(NVCC) $(FLAGS) -o $@ $^
tcomp_bench: build/benchmark.o $(BENCH_OBJS)
	$(NVCC) $(FLAGS) -o $@ $^
tcomp_encode: build/parallel_encode.o build/compress_gpu.o build/gpu_helper.o
	$(NVCC) $(FLAGS) -o $@ $^ -lpthread

build/main.o: src/main.cpp $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/benchmark.o: benchmark/benchmark.cpp $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/parallel_encode.o: encode/parallel_encode.cpp $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/compress_cpu.o: src/compress.cpp $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/compress_gpu.o: src/compress.cu $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/gpu_helper.o: src/gpu_helper.cu $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/bench_helper.o: benchmark/bench_helper.cu $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<
build/codec.o: benchmark/codec.cpp $(HDRS)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c -o $@ $<

clean:
	rm -rf tcomp tcomp_bench tcomp_encode build

.PHONY: all clean

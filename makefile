run_serial_tests:
	mkdir -p build
	gcc tests/test_serial.c tests/benchmark_functions.c code/convenience.c code/serial_pso.c -o build/test_serial -lm
	./build/test_serial

run_parallel_tests:
	mkdir -p build
	mpicc tests/test_parallel.c tests/benchmark_functions.c code/convenience.c code/serial_pso.c code/parallel_pso.c -o build/test_parallel -lm
	mpirun ./build/test_parallel

build_parallel:
	mkdir -p build
	mpicc tests/test_parallel.c tests/benchmark_functions.c code/convenience.c code/serial_pso.c code/parallel_pso.c -o build/test_parallel -lm

build_serial:
	mkdir -p build
	mpicc tests/test_serial.c tests/benchmark_functions.c code/convenience.c code/serial_pso.c -o build/test_serial -lm

clean:
	rm -rf build

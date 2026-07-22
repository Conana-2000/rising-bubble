CC = gcc
CFLAGS = -shared -fPIC -O3 -march=native

# Default target: builds both shared libraries
all: libmmg2d_interface.so libmmg3d_interface.so

libmmg2d_interface.so: mmg2d_python_interface.c
	$(CC) $(CFLAGS) -o $@ $< -lmmg2d

libmmg3d_interface.so: mmg3d_python_interface.c
	$(CC) $(CFLAGS) -o $@ $< -lmmg3d

clean:
	rm -f libmmg2d_interface.so libmmg3d_interface.so
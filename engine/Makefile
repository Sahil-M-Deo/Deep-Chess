# Deep Chess engine
#
#   make              -> ./deepchess       NNUE engine (native Linux / WSL / macOS)
#   make classical    -> ./classical       hand-written eval only (no network)
#   make windows      -> deepchess.exe and classical.exe (cross-compiled from Linux/WSL with MinGW)
#
# The network architecture is picked at compile time from nnue_dims.hpp, which
# training/convert_pth_to_bin.py writes next to nnue_weights.bin. The engine
# loads nnue_weights.bin from the folder its executable is in.

CXX       ?= g++
MINGW     ?= x86_64-w64-mingw32-g++-posix
ARCH      ?= -march=native
CXXFLAGS  ?= -std=c++17 -O3 $(ARCH) -ffast-math -I.

SRC  = engine.cpp
DEPS = engine.cpp nnue.hpp nnue_dims.hpp chess.hpp

all: deepchess

deepchess: $(DEPS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@

classical: $(DEPS)
	$(CXX) $(CXXFLAGS) -DFORCE_CLASSICAL $(SRC) -o $@

windows: deepchess.exe classical.exe

deepchess.exe: $(DEPS)
	$(MINGW) $(CXXFLAGS) -static $(SRC) -o $@

classical.exe: $(DEPS)
	$(MINGW) $(CXXFLAGS) -static -DFORCE_CLASSICAL $(SRC) -o $@

clean:
	rm -f deepchess classical deepchess.exe classical.exe

.PHONY: all windows clean

#!/usr/bin/env bash
set -e
g++ main.cpp -o wind_tunnel.exe -lraylib -lopengl32 -lgdi32 -lwinmm -std=c++17
./wind_tunnel.exe
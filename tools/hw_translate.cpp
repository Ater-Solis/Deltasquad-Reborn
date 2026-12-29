#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "HardwareShaderCg.h"

static std::string ReadFile(const char* Path)
{
    std::ifstream F(Path, std::ios::binary);
    std::ostringstream SS;
    SS << F.rdbuf();
    return SS.str();
}

int main(int argc, char** argv)
{
    if (argc != 10)
    {
        fprintf(stderr, "usage: hw_translate v.txt p.txt macros.txt cube color alpha signed out_v.cg out_f.cg\n");
        return 2;
    }
    const std::string VText = ReadFile(argv[1]);
    const std::string PText = ReadFile(argv[2]);
    const std::string Macros = ReadFile(argv[3]);
    const unsigned Cube = static_cast<unsigned>(strtoul(argv[4], nullptr, 0));
    const unsigned Color = static_cast<unsigned>(strtoul(argv[5], nullptr, 0));
    const bool bAlpha = atoi(argv[6]) != 0;
    const unsigned Signed = static_cast<unsigned>(strtoul(argv[7], nullptr, 0));

    std::string OutV, OutF;
    unsigned Inputs = 0;
    if (!TranslateHardwareShaderCg(VText, PText, Macros, Cube, Color, bAlpha, Signed, OutV, OutF, Inputs))
        return 1;
    std::ofstream(argv[8], std::ios::binary) << OutV;
    std::ofstream(argv[9], std::ios::binary) << OutF;
    return 0;
}

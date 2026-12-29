#pragma once

#include <string>

// Translates a material's Xbox vs.1.x and ps.1.x assembly into native PS Vita Cg shaders for SceShaccCg / SceGxm.
// Macros holds the {NAME} blocks expanded in vertex assembly; bit n of CubeStages marks stage n as samplerCUBE.
// Bit n of OutInputs is set when the vertex program reads input register vN (bound via parameter name a_iN).
// Bit n of ColorInputs marks vN as a colour swapped from D3D BGRA byte order when u_half.w > 0.5.
// bAlphaTest emits discard when r0.w < u_aref.
// Bit n of SignedStages marks stage n as carrying biased unsigned bytes (V8U8 / RGBA8Snorm) decoded in shader.
bool TranslateHardwareShaderCg(const std::string& VertexText, const std::string& PixelText, const std::string& Macros, unsigned CubeStages,
    unsigned ColorInputs, bool bAlphaTest, unsigned SignedStages, std::string& OutVertex, std::string& OutFragment, unsigned& OutInputs);

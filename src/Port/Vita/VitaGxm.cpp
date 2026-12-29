// Native PS Vita SceGxm graphics backend for Delta Squad.
// Replaces vitaGL directly with SceGxm + vitashark (SceShaccCg), eliminating GL state-tracking overhead,
// enabling native BGRA8 / signed textures, ring-buffered transient geometry, and native per-scene depth load/store.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <psp2/display.h>
#include <psp2/gxm.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <psp2/kernel/clib.h>
#include <psp2/kernel/cpu.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/power.h>
#include <vitashark.h>

#include "HardwareShaderCg.h"
#include "PortGfx.h"
#include "PortProfile.h"
#include "ShaderPack.h"
#include "VitaGfxImpl.h"
#include "VitaLog.h"

extern unsigned int _newlib_heap_size_user;

using namespace port::gfx;

namespace {

constexpr int ScreenWidth = 960;
constexpr int ScreenHeight = 544;
constexpr int DisplayBuffers = 3;
constexpr int MaxScenesPerTarget = 8;
constexpr size_t ScratchFrameBytes = 2 * 1024 * 1024; // per-frame transient vertex/index scratch (overflows to RAM pool)

inline size_t AlignUp(size_t V, size_t A) { return (V + A - 1) & ~(A - 1); }

// ---------------------------------------------------------------------------
// GPU Pool Allocator (single mapped CDRAM + LPDDR blocks with free-list)
// ---------------------------------------------------------------------------
struct FGpuBlock
{
    size_t Offset = 0;
    size_t Size = 0;
    bool Free = true;
};

struct FGpuAlloc
{
    void* Ptr = nullptr;
    size_t Size = 0;
    bool IsVram = false;
};

class FGpuPool
{
public:
    bool Init(const char* Name, SceKernelMemBlockType Type, size_t Bytes, int Align)
    {
        Bytes = AlignUp(Bytes, Align);
        MemUid = sceKernelAllocMemBlock(Name, Type, static_cast<int>(Bytes), nullptr);
        if (MemUid < 0)
            return false;
        if (sceKernelGetMemBlockBase(MemUid, &Base) < 0)
        {
            sceKernelFreeMemBlock(MemUid);
            MemUid = -1;
            return false;
        }
        if (sceGxmMapMemory(Base, Bytes, static_cast<SceGxmMemoryAttribFlags>(SCE_GXM_MEMORY_ATTRIB_READ | SCE_GXM_MEMORY_ATTRIB_WRITE)) < 0)
        {
            sceKernelFreeMemBlock(MemUid);
            MemUid = -1;
            Base = nullptr;
            return false;
        }
        TotalBytes = Bytes;
        FreeBytesCount = Bytes;
        Blocks.push_back({0, Bytes, true});
        return true;
    }

    void* Alloc(size_t Bytes, size_t Alignment = 16)
    {
        if (!Base || Bytes == 0)
            return nullptr;
        Bytes = AlignUp(Bytes, 16);
        for (size_t i = 0; i < Blocks.size(); i++)
        {
            if (!Blocks[i].Free)
                continue;
            const size_t Start = AlignUp(Blocks[i].Offset, Alignment);
            const size_t Pad = Start - Blocks[i].Offset;
            if (Blocks[i].Size < Pad + Bytes)
                continue;
            const size_t OrigSize = Blocks[i].Size;
            const size_t OrigOffset = Blocks[i].Offset;
            if (Pad > 0)
            {
                Blocks[i].Size = Pad;
                Blocks.insert(Blocks.begin() + static_cast<ptrdiff_t>(i + 1), {Start, OrigSize - Pad, true});
                i++;
            }
            if (Blocks[i].Size > Bytes)
            {
                Blocks.insert(Blocks.begin() + static_cast<ptrdiff_t>(i + 1), {Start + Bytes, Blocks[i].Size - Bytes, true});
                Blocks[i].Size = Bytes;
            }
            Blocks[i].Free = false;
            FreeBytesCount -= Bytes;
            (void)OrigOffset;
            return static_cast<uint8_t*>(Base) + Start;
        }
        return nullptr;
    }

    void Free(void* Ptr)
    {
        if (!Ptr || !Base)
            return;
        const size_t Offset = static_cast<size_t>(static_cast<uint8_t*>(Ptr) - static_cast<uint8_t*>(Base));
        for (size_t i = 0; i < Blocks.size(); i++)
        {
            if (Blocks[i].Offset == Offset && !Blocks[i].Free)
            {
                Blocks[i].Free = true;
                FreeBytesCount += Blocks[i].Size;
                if (i + 1 < Blocks.size() && Blocks[i + 1].Free)
                {
                    Blocks[i].Size += Blocks[i + 1].Size;
                    Blocks.erase(Blocks.begin() + static_cast<ptrdiff_t>(i + 1));
                }
                if (i > 0 && Blocks[i - 1].Free)
                {
                    Blocks[i - 1].Size += Blocks[i].Size;
                    Blocks.erase(Blocks.begin() + static_cast<ptrdiff_t>(i));
                }
                return;
            }
        }
    }

    size_t FreeBytes() const { return FreeBytesCount; }
    size_t Total() const { return TotalBytes; }

private:
    SceUID MemUid = -1;
    void* Base = nullptr;
    size_t TotalBytes = 0;
    size_t FreeBytesCount = 0;
    std::vector<FGpuBlock> Blocks;
};

FGpuPool GVramPool;
FGpuPool GRamPool;

FGpuAlloc GpuAlloc(size_t Bytes, size_t Align = 16, bool PreferVram = true)
{
    FGpuAlloc Out;
    if (PreferVram)
    {
        Out.Ptr = GVramPool.Alloc(Bytes, Align);
        if (Out.Ptr)
        {
            Out.Size = Bytes;
            Out.IsVram = true;
            return Out;
        }
    }
    Out.Ptr = GRamPool.Alloc(Bytes, Align);
    if (Out.Ptr)
    {
        Out.Size = Bytes;
        Out.IsVram = false;
    }
    return Out;
}

void GpuFreeImmediate(const FGpuAlloc& A)
{
    if (!A.Ptr)
        return;
    if (A.IsVram)
        GVramPool.Free(A.Ptr);
    else
        GRamPool.Free(A.Ptr);
}

// Deferred GPU-safe frees (4 frames ring)
constexpr int DeferredRings = 4;
std::vector<FGpuAlloc> GDeferredAllocs[DeferredRings];
std::vector<SceGxmRenderTarget*> GDeferredTargets[DeferredRings];
int GDeferredSlot = 0;

void DeferFree(const FGpuAlloc& A)
{
    if (A.Ptr)
        GDeferredAllocs[GDeferredSlot].push_back(A);
}

void DeferDestroyTarget(SceGxmRenderTarget* RT)
{
    if (RT)
        GDeferredTargets[GDeferredSlot].push_back(RT);
}

void DrainDeferredSlot(int Slot)
{
    for (SceGxmRenderTarget* RT : GDeferredTargets[Slot])
        sceGxmDestroyRenderTarget(RT);
    GDeferredTargets[Slot].clear();
    for (const FGpuAlloc& A : GDeferredAllocs[Slot])
        GpuFreeImmediate(A);
    GDeferredAllocs[Slot].clear();
}

// Dedicated memblock helpers for GXM init/patcher
void* AllocGxmBlock(const char* Name, SceKernelMemBlockType Type, size_t Bytes, size_t Align, int Attrib, SceUID* OutUid)
{
    Bytes = AlignUp(Bytes, Align);
    SceUID Uid = sceKernelAllocMemBlock(Name, Type, static_cast<int>(Bytes), nullptr);
    if (Uid < 0)
        return nullptr;
    void* Base = nullptr;
    if (sceKernelGetMemBlockBase(Uid, &Base) < 0)
    {
        sceKernelFreeMemBlock(Uid);
        return nullptr;
    }
    if (Attrib && sceGxmMapMemory(Base, Bytes, static_cast<SceGxmMemoryAttribFlags>(Attrib)) < 0)
    {
        sceKernelFreeMemBlock(Uid);
        return nullptr;
    }
    if (OutUid)
        *OutUid = Uid;
    return Base;
}

void* AllocUsseBlock(const char* Name, size_t Bytes, bool Fragment, SceUID* OutUid, unsigned int* OutOffset)
{
    Bytes = AlignUp(Bytes, 4096);
    SceUID Uid = sceKernelAllocMemBlock(Name, SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, static_cast<int>(Bytes), nullptr);
    if (Uid < 0)
        return nullptr;
    void* Base = nullptr;
    if (sceKernelGetMemBlockBase(Uid, &Base) < 0)
    {
        sceKernelFreeMemBlock(Uid);
        return nullptr;
    }
    const int Res = Fragment ? sceGxmMapFragmentUsseMemory(Base, Bytes, OutOffset) : sceGxmMapVertexUsseMemory(Base, Bytes, OutOffset);
    if (Res < 0)
    {
        sceKernelFreeMemBlock(Uid);
        return nullptr;
    }
    if (OutUid)
        *OutUid = Uid;
    return Base;
}

void* PatcherHostAlloc(void*, SceSize Size) { return malloc(Size); }
void PatcherHostFree(void*, void* Mem) { free(Mem); }

// ---------------------------------------------------------------------------
// Core SceGxm Context, Swapchain, Scratch Ring
// ---------------------------------------------------------------------------
SceGxmContext* GContext = nullptr;
SceGxmShaderPatcher* GPatcher = nullptr;
SceGxmRenderTarget* GScreenRT = nullptr;

struct FDisplayData
{
    void* Address;
};

FGpuAlloc GDisplayColorAlloc[DisplayBuffers];
SceGxmColorSurface GDisplaySurface[DisplayBuffers];
SceGxmSyncObject* GDisplaySync[DisplayBuffers] = {};
FGpuAlloc GScreenDepthAlloc;
SceGxmDepthStencilSurface GScreenDepth;
int GBackBuffer = 0;
int GFrontBuffer = 0;
bool GVSync = false;

// Per-frame transient scratch ring (3 slots)
uint8_t* GScratchBase[DisplayBuffers] = {};
size_t GScratchUsed = 0;
int GScratchSlot = 0;

// Pre-filled linear 16-bit index buffer for non-indexed draws
FGpuAlloc GLinearIndicesAlloc;
uint16_t* GLinearIndices = nullptr;

void* ScratchAlloc(size_t Bytes, size_t Align = 16)
{
    const size_t Off = AlignUp(GScratchUsed, Align);
    if (!GScratchBase[GScratchSlot] || Off + Bytes > ScratchFrameBytes)
    {
        // Overflow fallback: allocate from RAM pool and defer-free
        FGpuAlloc Temp = GpuAlloc(Bytes, Align, false);
        DeferFree(Temp);
        return Temp.Ptr;
    }
    GScratchUsed = Off + Bytes;
    return GScratchBase[GScratchSlot] + Off;
}

void DisplayCallback(const void* CallbackData)
{
    const FDisplayData* Data = static_cast<const FDisplayData*>(CallbackData);
    SceDisplayFrameBuf FrameBuf;
    memset(&FrameBuf, 0, sizeof(FrameBuf));
    FrameBuf.size = sizeof(FrameBuf);
    FrameBuf.base = Data->Address;
    FrameBuf.pitch = ScreenWidth;
    FrameBuf.pixelformat = SCE_DISPLAY_PIXELFORMAT_A8B8G8R8;
    FrameBuf.width = ScreenWidth;
    FrameBuf.height = ScreenHeight;
    sceDisplaySetFrameBuf(&FrameBuf, SCE_DISPLAY_SETBUF_NEXTFRAME);
    if (GVSync)
        sceDisplayWaitVblankStart();
    VitaLogDisplayed();
}

// ---------------------------------------------------------------------------
// Textures, Buffers, Render Targets
// ---------------------------------------------------------------------------
struct FTexture
{
    SceGxmTexture Tex;
    FGpuAlloc Mem;
    Format Fmt = Format::BGRA8;
    int Mips = 1;
    bool Cube = false;
    bool LinearStrided = false;
    bool Ready = false;
    int Width = 0, Height = 0;
    // sceGxmTextureInit* always initializes hardware U/V addressing to CLAMP!
    SceGxmTextureAddrMode WrapS = SCE_GXM_TEXTURE_ADDR_CLAMP;
    SceGxmTextureAddrMode WrapT = SCE_GXM_TEXTURE_ADDR_CLAMP;
};

struct FTarget
{
    FTexture Color;
    FGpuAlloc DepthMem;
    SceGxmColorSurface ColorSurface;
    SceGxmDepthStencilSurface DepthSurface;
    SceGxmRenderTarget* RT = nullptr;
    int Width = 0, Height = 0;
    float Scale = 1.f;
    int StoreW = 0, StoreH = 0;
};

struct FBuffer
{
    FGpuAlloc Mem;
    int Bytes = 0;
    FGpuAlloc NarrowMem;
    int NarrowCount = 0;
    bool NarrowChecked = false;
};

bool GOpen = false;
bool GSceneOpen = false;
FTarget* GCurrentTarget = nullptr;
int GNextDepthMode = 3; // bit 0 load, bit 1 store
int GViewportX = 0, GViewportY = 0, GViewportW = ScreenWidth, GViewportH = ScreenHeight;
unsigned GWindowStencil = 0;
unsigned GDrawSerial = 0;
int GTargetCount = 0;

struct FPendingClear
{
    bool Color, Depth, Stencil;
    float R, G, B, A, Z;
    unsigned StencilVal;
    int X, Y, W, H;
};
std::vector<FPendingClear> GScreenClears;
bool GScreenDrawn = false;

// Dynamic render scale (672x381 .. 960x544; starts at 0.80 so 166 MHz SGX543 hits 25-30 FPS smoothly)
constexpr float MinScale = 0.70f, MaxScale = 1.f, ScaleStep = 0.05f;
std::atomic<float> GWantedScale{0.80f};
float GAppliedScale = 0.80f;
bool GFixedScale = false;
std::vector<FTarget*> GScreenTargets;

unsigned GFramesBegun = 0;
unsigned long long GPortVertexBytes = 0;
unsigned GPortProgramBinds = 0;
unsigned GDepthModeCounts[4] = {};

int TargetWidth() { return GCurrentTarget ? GCurrentTarget->Width : ScreenWidth; }
int TargetHeight() { return GCurrentTarget ? GCurrentTarget->Height : ScreenHeight; }

float RenderScale()
{
    static bool Read = false;
    if (!Read)
    {
        Read = true;
        if (FILE* F = fopen("ux0:data/deltasquad/renderscale", "rb"))
        {
            float Value;
            if (fscanf(F, "%f", &Value) == 1 && Value >= 0.5f && Value <= 1.f)
            {
                GAppliedScale = Value;
                GWantedScale = Value;
                GFixedScale = true;
            }
            fclose(F);
        }
        VitaLog("VitaGxm: screen targets at %.2f scale (%dx%d), %s", GAppliedScale, static_cast<int>(ScreenWidth * GAppliedScale + 0.5f),
            static_cast<int>(ScreenHeight * GAppliedScale + 0.5f), GFixedScale ? "fixed" : "dynamic");
    }
    return GAppliedScale;
}

void StoredSpan(int At, int Size, int& OutAt, int& OutSize)
{
    const float S = GCurrentTarget ? GCurrentTarget->Scale : 1.f;
    if (S == 1.f)
    {
        OutAt = At;
        OutSize = Size;
        return;
    }
    OutAt = static_cast<int>(At * S + 0.5f);
    OutSize = static_cast<int>((At + Size) * S + 0.5f) - OutAt;
}

// ---------------------------------------------------------------------------
// Shader Compilation & Caching (SceShaccCg via vitashark + ShaderPack)
// ---------------------------------------------------------------------------
void SharkLogCallback(const char* Msg, shark_log_level Level, int Line)
{
    if (Level == SHARK_LOG_ERROR)
        VitaLog("ERROR: SceShaccCg line %d: %s", Line, Msg ? Msg : "");
}

struct FCompiledProgram
{
    SceGxmProgram* Program = nullptr;
    SceGxmShaderPatcherId PatcherId = nullptr;
    std::vector<uint8_t> OwnedBytes; // backing store if loaded from ShaderPack or copied from vitashark
};

bool CompileOrLoadCg(const std::string& Source, bool bFragment, FCompiledProgram& Out)
{
    // FP32 for vertex shaders (UE2 world coords exceed FP16), FP16 for fragment shaders (2x SGX543 ALU throughput!)
    const uint64_t Hash = shaderpack::Hash(Source.data(), Source.size()) ^ (bFragment ? 0x46503136ull : 0x46503332ull);
    std::string Cached;
    if (shaderpack::Find(bFragment, Hash, Cached) && Cached.size() >= 64 && memcmp(Cached.data(), "GXP", 4) == 0)
    {
        Out.OwnedBytes.assign(Cached.begin(), Cached.end());
        Out.Program = reinterpret_cast<SceGxmProgram*>(Out.OwnedBytes.data());
        if (sceGxmShaderPatcherRegisterProgram(GPatcher, Out.Program, &Out.PatcherId) == 0)
            return true;
        Out.OwnedBytes.clear();
        Out.Program = nullptr;
    }
    uint32_t Size = static_cast<uint32_t>(Source.size());
    SceGxmProgram* Compiled = shark_compile_shader_extended(Source.c_str(), &Size,
        bFragment ? SHARK_FRAGMENT_SHADER : SHARK_VERTEX_SHADER,
        SHARK_OPT_FAST, SHARK_ENABLE, bFragment ? SHARK_ENABLE : SHARK_DISABLE, SHARK_ENABLE);
    if (!Compiled || Size < 64)
    {
        VitaLog("ERROR: VitaGxm: Cg %s compile failed (size %u)", bFragment ? "fragment" : "vertex", Size);
        shark_clear_output();
        return false;
    }
    Out.OwnedBytes.resize(Size);
    memcpy(Out.OwnedBytes.data(), Compiled, Size);
    shark_clear_output();
    shaderpack::Store(bFragment, Hash, Out.OwnedBytes.data(), Size);
    Out.Program = reinterpret_cast<SceGxmProgram*>(Out.OwnedBytes.data());
    const int Reg = sceGxmShaderPatcherRegisterProgram(GPatcher, Out.Program, &Out.PatcherId);
    if (Reg < 0)
    {
        VitaLog("ERROR: VitaGxm: sceGxmShaderPatcherRegisterProgram failed (0x%08x)", Reg);
        Out.OwnedBytes.clear();
        Out.Program = nullptr;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Clear Shader (full-screen quad)
// ---------------------------------------------------------------------------
FCompiledProgram GClearVert, GClearFrag;
SceGxmVertexProgram* GClearVertProg = nullptr;
SceGxmFragmentProgram* GClearFragColor = nullptr;
SceGxmFragmentProgram* GClearFragNoColor = nullptr;
const SceGxmProgramParameter* GClearZParam = nullptr;
const SceGxmProgramParameter* GClearColorParam = nullptr;
FGpuAlloc GClearQuadAlloc;
FGpuAlloc GClearIdxAlloc;

void InitClearPipeline()
{
    const std::string VS = R"(
void main(float2 a_pos : POSITION, uniform float u_z, out float4 outPos : POSITION)
{
    outPos = float4(a_pos.x, a_pos.y, 2.0 * u_z - 1.0, 1.0);
}
)";
    const std::string FS = R"(
float4 main(uniform float4 u_color) : COLOR
{
    return u_color;
}
)";
    if (!CompileOrLoadCg(VS, false, GClearVert) || !CompileOrLoadCg(FS, true, GClearFrag))
    {
        VitaLog("ERROR: VitaGxm: failed to compile clear shader");
        return;
    }
    GClearZParam = sceGxmProgramFindParameterByName(GClearVert.Program, "u_z");
    GClearColorParam = sceGxmProgramFindParameterByName(GClearFrag.Program, "u_color");
    const SceGxmProgramParameter* PosParam = sceGxmProgramFindParameterByName(GClearVert.Program, "a_pos");

    SceGxmVertexAttribute Attr = {};
    Attr.streamIndex = 0;
    Attr.offset = 0;
    Attr.format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
    Attr.componentCount = 2;
    Attr.regIndex = sceGxmProgramParameterGetResourceIndex(PosParam);

    SceGxmVertexStream Stream = {};
    Stream.stride = 8;
    Stream.indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;

    sceGxmShaderPatcherCreateVertexProgram(GPatcher, GClearVert.PatcherId, &Attr, 1, &Stream, 1, &GClearVertProg);

    SceGxmBlendInfo BlendColor = {};
    BlendColor.colorMask = SCE_GXM_COLOR_MASK_ALL;
    BlendColor.colorFunc = SCE_GXM_BLEND_FUNC_NONE;
    BlendColor.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
    sceGxmShaderPatcherCreateFragmentProgram(GPatcher, GClearFrag.PatcherId, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
        SCE_GXM_MULTISAMPLE_NONE, &BlendColor, GClearVert.Program, &GClearFragColor);

    SceGxmBlendInfo BlendNone = BlendColor;
    BlendNone.colorMask = SCE_GXM_COLOR_MASK_NONE;
    sceGxmShaderPatcherCreateFragmentProgram(GPatcher, GClearFrag.PatcherId, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
        SCE_GXM_MULTISAMPLE_NONE, &BlendNone, GClearVert.Program, &GClearFragNoColor);

    GClearQuadAlloc = GpuAlloc(4 * 8, 16, false);
    const float Quad[8] = {-1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f};
    memcpy(GClearQuadAlloc.Ptr, Quad, sizeof(Quad));

    GClearIdxAlloc = GpuAlloc(4 * 2, 16, false);
    const uint16_t Idx[4] = {0, 1, 2, 3};
    memcpy(GClearIdxAlloc.Ptr, Idx, sizeof(Idx));
}

// ---------------------------------------------------------------------------
// Scene Management
// ---------------------------------------------------------------------------
void CloseScene()
{
    if (!GSceneOpen)
        return;
    sceGxmEndScene(GContext, nullptr, nullptr);
    GSceneOpen = false;
}

void EnsureScene()
{
    if (GSceneOpen)
        return;
    const int Mode = GNextDepthMode < 0 ? 3 : (GNextDepthMode & 3);
    GDepthModeCounts[Mode]++;
    const SceGxmDepthStencilForceLoadMode LoadMode = (Mode & 1) ? SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED : SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_DISABLED;
    const SceGxmDepthStencilForceStoreMode StoreMode = (Mode & 2) ? SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED : SCE_GXM_DEPTH_STENCIL_FORCE_STORE_DISABLED;

    if (GCurrentTarget)
    {
        sceGxmDepthStencilSurfaceSetForceLoadMode(&GCurrentTarget->DepthSurface, LoadMode);
        sceGxmDepthStencilSurfaceSetForceStoreMode(&GCurrentTarget->DepthSurface, StoreMode);
        sceGxmBeginScene(GContext, 0, GCurrentTarget->RT, nullptr, nullptr, nullptr, &GCurrentTarget->ColorSurface, &GCurrentTarget->DepthSurface);
    }
    else
    {
        sceGxmDepthStencilSurfaceSetForceLoadMode(&GScreenDepth, LoadMode);
        sceGxmDepthStencilSurfaceSetForceStoreMode(&GScreenDepth, StoreMode);
        sceGxmBeginScene(GContext, 0, GScreenRT, nullptr, nullptr, GDisplaySync[GBackBuffer], &GDisplaySurface[GBackBuffer], &GScreenDepth);
    }
    GSceneOpen = true;
}

void ExecuteClear(const FPendingClear& C)
{
    if (!GClearVertProg || !GClearFragColor)
        return;
    EnsureScene();
    int X, Y, W, H;
    StoredSpan(C.X, C.W, X, W);
    StoredSpan(C.Y, C.H, Y, H);
    const int TW = GCurrentTarget ? GCurrentTarget->StoreW : ScreenWidth;
    const int TH = GCurrentTarget ? GCurrentTarget->StoreH : ScreenHeight;
    X = std::max(0, std::min(X, TW));
    Y = std::max(0, std::min(Y, TH));
    W = std::max(1, std::min(W, TW - X));
    H = std::max(1, std::min(H, TH - Y));

    sceGxmSetViewport(GContext, X + W * 0.5f, W * 0.5f, Y + H * 0.5f, -H * 0.5f, 0.5f, 0.5f);
    sceGxmSetRegionClip(GContext, SCE_GXM_REGION_CLIP_OUTSIDE, X, Y, X + W - 1, Y + H - 1);
    sceGxmSetCullMode(GContext, SCE_GXM_CULL_NONE);

    sceGxmSetFrontDepthFunc(GContext, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetBackDepthFunc(GContext, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(GContext, C.Depth ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED);
    sceGxmSetBackDepthWriteEnable(GContext, C.Depth ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED);

    if (C.Stencil)
    {
        sceGxmSetFrontStencilRef(GContext, C.StencilVal & 0xff);
        sceGxmSetBackStencilRef(GContext, C.StencilVal & 0xff);
        sceGxmSetFrontStencilFunc(GContext, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_REPLACE, SCE_GXM_STENCIL_OP_REPLACE, SCE_GXM_STENCIL_OP_REPLACE, 0xff, 0xff);
        sceGxmSetBackStencilFunc(GContext, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_REPLACE, SCE_GXM_STENCIL_OP_REPLACE, SCE_GXM_STENCIL_OP_REPLACE, 0xff, 0xff);
    }
    else
    {
        sceGxmSetFrontStencilFunc(GContext, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
        sceGxmSetBackStencilFunc(GContext, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
    }

    sceGxmSetVertexProgram(GContext, GClearVertProg);
    sceGxmSetFragmentProgram(GContext, C.Color ? GClearFragColor : GClearFragNoColor);

    void* VBuf = nullptr;
    if (GClearZParam && sceGxmReserveVertexDefaultUniformBuffer(GContext, &VBuf) == 0)
        sceGxmSetUniformDataF(VBuf, GClearZParam, 0, 1, &C.Z);
    void* FBuf = nullptr;
    if (C.Color && GClearColorParam && sceGxmReserveFragmentDefaultUniformBuffer(GContext, &FBuf) == 0)
    {
        const float Col[4] = {C.R, C.G, C.B, C.A};
        sceGxmSetUniformDataF(FBuf, GClearColorParam, 0, 4, Col);
    }
    sceGxmSetVertexStream(GContext, 0, GClearQuadAlloc.Ptr);
    sceGxmDraw(GContext, SCE_GXM_PRIMITIVE_TRIANGLE_STRIP, SCE_GXM_INDEX_FORMAT_U16, GClearIdxAlloc.Ptr, 4);
}

void FlushScreenClears()
{
    if (GCurrentTarget)
        return;
    GScreenDrawn = true;
    for (const FPendingClear& C : GScreenClears)
        ExecuteClear(C);
    GScreenClears.clear();
}

// ---------------------------------------------------------------------------
// Texture Formats, Morton Swizzle, Empty Fallback
// ---------------------------------------------------------------------------
bool IsCompressed(Format F) { return F == Format::DXT1 || F == Format::DXT3 || F == Format::DXT5; }

SceGxmTextureFormat ToGxmFormat(Format F)
{
    switch (F)
    {
    case Format::DXT1: return SCE_GXM_TEXTURE_FORMAT_UBC1_ABGR;
    case Format::DXT3: return SCE_GXM_TEXTURE_FORMAT_UBC2_ABGR;
    case Format::DXT5: return SCE_GXM_TEXTURE_FORMAT_UBC3_ABGR;
    case Format::V8U8: return SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
    case Format::RGBA8Snorm: return SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
    default: return SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ARGB; // native Xbox BGRA8!
    }
}

// SGX543 Morton Z-order index for swizzled Vita textures: Y occupies even bits, X occupies odd bits
inline unsigned int Morton2D(unsigned int x, unsigned int y, unsigned int w, unsigned int h)
{
    unsigned int Res = 0;
    unsigned int Bit = 0;
    unsigned int Shift = 0;
    while ((1u << Bit) < w || (1u << Bit) < h)
    {
        if ((1u << Bit) < h)
            Res |= ((y >> Bit) & 1u) << Shift++;
        if ((1u << Bit) < w)
            Res |= ((x >> Bit) & 1u) << Shift++;
        Bit++;
    }
    return Res;
}

void SwizzleBlocks(uint8_t* Dst, const uint8_t* Src, int BlocksW, int BlocksH, int SrcRowBytes, int BlockBytes)
{
    const unsigned int W = static_cast<unsigned int>(BlocksW);
    const unsigned int H = static_cast<unsigned int>(BlocksH);
    if (W == 1 && H == 1)
    {
        memcpy(Dst, Src, BlockBytes);
        return;
    }
    // Fast LUT-accelerated SGX543 Morton Z-order (Y in even bits, X in odd bits) for square POT textures <= 512x512 blocks;
    // exact match for sceGxmTextureInitSwizzled (UBC1/UBC2/UBC3 and cubemaps) with zero hardware transfer swizzle quirks.
    static unsigned int MortonY[512];
    static unsigned int MortonX[512];
    static bool bLutReady = false;
    if (!bLutReady)
    {
        for (unsigned int i = 0; i < 512; i++)
        {
            unsigned int v = i;
            v = (v | (v << 8)) & 0x00FF00FFu;
            v = (v | (v << 4)) & 0x0F0F0F0Fu;
            v = (v | (v << 2)) & 0x33333333u;
            v = (v | (v << 1)) & 0x55555555u;
            MortonY[i] = v;
            MortonX[i] = v << 1;
        }
        bLutReady = true;
    }
    if (W == H && (W & (W - 1)) == 0 && W <= 512)
    {
        if (BlockBytes == 8)
        {
            for (unsigned int y = 0; y < H; y++)
            {
                const uint8_t* Row = Src + static_cast<size_t>(y) * SrcRowBytes;
                const unsigned int my = MortonY[y];
                for (unsigned int x = 0; x < W; x++)
                    memcpy(Dst + static_cast<size_t>(my | MortonX[x]) * 8, Row + static_cast<size_t>(x) * 8, 8);
            }
            return;
        }
        if (BlockBytes == 16)
        {
            for (unsigned int y = 0; y < H; y++)
            {
                const uint8_t* Row = Src + static_cast<size_t>(y) * SrcRowBytes;
                const unsigned int my = MortonY[y];
                for (unsigned int x = 0; x < W; x++)
                    memcpy(Dst + static_cast<size_t>(my | MortonX[x]) * 16, Row + static_cast<size_t>(x) * 16, 16);
            }
            return;
        }
    }
    for (unsigned int y = 0; y < H; y++)
    {
        const uint8_t* Row = Src + static_cast<size_t>(y) * SrcRowBytes;
        for (unsigned int x = 0; x < W; x++)
        {
            const unsigned int Idx = Morton2D(x, y, W, H);
            memcpy(Dst + static_cast<size_t>(Idx) * BlockBytes, Row + static_cast<size_t>(x) * BlockBytes, BlockBytes);
        }
    }
}

size_t MipChainBytes(Format F, int BaseW, int BaseH, int Mips)
{
    size_t Total = 0;
    int W = BaseW, H = BaseH;
    const int BlockBytes = F == Format::DXT1 ? 8 : 16;
    for (int m = 0; m < Mips; m++)
    {
        if (IsCompressed(F))
        {
            const int BW = std::max(1, (W + 3) / 4);
            const int BH = std::max(1, (H + 3) / 4);
            Total += static_cast<size_t>(BW) * BH * BlockBytes;
        }
        else
        {
            const int Bpp = F == Format::V8U8 ? 2 : 4;
            Total += static_cast<size_t>(W) * H * Bpp;
        }
        W = std::max(1, W >> 1);
        H = std::max(1, H >> 1);
    }
    return Total;
}

size_t MipOffset(Format F, int BaseW, int BaseH, int Mip)
{
    return MipChainBytes(F, BaseW, BaseH, Mip);
}

FTexture* EmptyTexture(bool Cube)
{
    static FTexture* Empty[2] = {};
    FTexture*& T = Empty[Cube ? 1 : 0];
    if (!T)
    {
        T = new FTexture;
        T->Fmt = Format::BGRA8;
        T->Mips = 1;
        T->Cube = Cube;
        T->Width = T->Height = 8;
        const size_t FaceBytes = 8 * 8 * 4;
        const size_t Total = Cube ? FaceBytes * 6 : FaceBytes;
        T->Mem = GpuAlloc(Total, 16, true);
        if (T->Mem.Ptr)
        {
            uint32_t* Px = static_cast<uint32_t*>(T->Mem.Ptr);
            for (size_t i = 0; i < Total / 4; i++)
                Px[i] = 0xff000000u;
            if (Cube)
                sceGxmTextureInitCube(&T->Tex, T->Mem.Ptr, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ARGB, 8, 8, 1);
            else
                sceGxmTextureInitLinear(&T->Tex, T->Mem.Ptr, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ARGB, 8, 8, 1);
            sceGxmTextureSetMagFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMinFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            T->WrapS = SCE_GXM_TEXTURE_ADDR_CLAMP;
            T->WrapT = SCE_GXM_TEXTURE_ADDR_CLAMP;
            T->Ready = true;
        }
    }
    return T;
}

void BindGxmTexture(int Unit, void* Handle, bool ClampU, bool ClampV, bool ExpectCube = false)
{
    FTexture* T = static_cast<FTexture*>(Handle);
    if (!T || !T->Ready || T->Cube != ExpectCube)
        T = EmptyTexture(ExpectCube);
    const SceGxmTextureAddrMode U = (T->LinearStrided || ClampU) ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT;
    const SceGxmTextureAddrMode V = (T->LinearStrided || ClampV) ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT;
    if (T->WrapS != U)
    {
        sceGxmTextureSetUAddrMode(&T->Tex, U);
        T->WrapS = U;
    }
    if (T->WrapT != V)
    {
        sceGxmTextureSetVAddrMode(&T->Tex, V);
        T->WrapT = V;
    }
    sceGxmSetFragmentTexture(GContext, Unit, &T->Tex);
}

// ---------------------------------------------------------------------------
// State Mapping Helpers (Blend, Depth, Stencil, Cull, Prim)
// ---------------------------------------------------------------------------
SceGxmBlendInfo MakeBlendInfo(Blend Mode)
{
    SceGxmBlendInfo B = {};
    B.colorMask = SCE_GXM_COLOR_MASK_ALL;
    if (Mode == Blend::Opaque)
    {
        B.colorFunc = SCE_GXM_BLEND_FUNC_NONE;
        B.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
        return B;
    }
    B.colorFunc = SCE_GXM_BLEND_FUNC_ADD;
    B.alphaFunc = SCE_GXM_BLEND_FUNC_ADD;
    switch (Mode)
    {
    case Blend::Alpha:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        break;
    case Blend::Add:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE;
        break;
    case Blend::Modulate:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_DST_COLOR;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
        break;
    case Blend::Modulate2X:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_DST_COLOR;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_SRC_COLOR;
        break;
    case Blend::Premultiplied:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        break;
    case Blend::Invisible:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_ZERO;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE;
        break;
    case Blend::Darken:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_ZERO;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        break;
    case Blend::Screen:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        break;
    case Blend::AlphaAdd:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ONE;
        break;
    default:
        B.colorSrc = B.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
        B.colorDst = B.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
        break;
    }
    return B;
}

SceGxmBlendFactor HwBlendFactor(int Value)
{
    switch (Value)
    {
    case 1: return SCE_GXM_BLEND_FACTOR_ZERO;
    case 3: return SCE_GXM_BLEND_FACTOR_SRC_COLOR;
    case 4: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 5: return SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
    case 6: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 7: return SCE_GXM_BLEND_FACTOR_DST_ALPHA;
    case 8: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 9: return SCE_GXM_BLEND_FACTOR_DST_COLOR;
    case 10: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 11: return SCE_GXM_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    default: return SCE_GXM_BLEND_FACTOR_ONE;
    }
}

uint32_t PackBlendKey(const SceGxmBlendInfo& B)
{
    uint32_t K = 0;
    memcpy(&K, &B, sizeof(B) <= sizeof(K) ? sizeof(B) : sizeof(K));
    return K;
}

SceGxmStencilFunc StencilCompare(int Value)
{
    switch (Value)
    {
    case 1: return SCE_GXM_STENCIL_FUNC_NEVER;
    case 2: return SCE_GXM_STENCIL_FUNC_LESS;
    case 3: return SCE_GXM_STENCIL_FUNC_EQUAL;
    case 4: return SCE_GXM_STENCIL_FUNC_LESS_EQUAL;
    case 5: return SCE_GXM_STENCIL_FUNC_GREATER;
    case 6: return SCE_GXM_STENCIL_FUNC_NOT_EQUAL;
    case 7: return SCE_GXM_STENCIL_FUNC_GREATER_EQUAL;
    default: return SCE_GXM_STENCIL_FUNC_ALWAYS;
    }
}

SceGxmStencilOp StencilOperation(int Value)
{
    switch (Value)
    {
    case 2: return SCE_GXM_STENCIL_OP_ZERO;
    case 3: return SCE_GXM_STENCIL_OP_REPLACE;
    case 4: return SCE_GXM_STENCIL_OP_INCR;
    case 5: return SCE_GXM_STENCIL_OP_DECR;
    case 6: return SCE_GXM_STENCIL_OP_INVERT;
    case 7: return SCE_GXM_STENCIL_OP_INCR_WRAP;
    case 8: return SCE_GXM_STENCIL_OP_DECR_WRAP;
    default: return SCE_GXM_STENCIL_OP_KEEP;
    }
}

void ApplyDepthStencil(const DrawState& S)
{
    const SceGxmDepthFunc DF = S.DepthTest ? SCE_GXM_DEPTH_FUNC_LESS_EQUAL : SCE_GXM_DEPTH_FUNC_ALWAYS;
    const SceGxmDepthWriteMode DW = S.DepthWrite ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
    sceGxmSetFrontDepthFunc(GContext, DF);
    sceGxmSetBackDepthFunc(GContext, DF);
    sceGxmSetFrontDepthWriteEnable(GContext, DW);
    sceGxmSetBackDepthWriteEnable(GContext, DW);

    const bool Stencil = (S.StencilTest != 0 && S.StencilTest != 8) || S.StencilFail > 1 || S.StencilZFail > 1 || S.StencilPass > 1;
    if (!Stencil)
    {
        sceGxmSetFrontStencilFunc(GContext, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
        sceGxmSetBackStencilFunc(GContext, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
        return;
    }
    const SceGxmStencilFunc SF = StencilCompare(S.StencilTest);
    const SceGxmStencilOp Fail = StencilOperation(S.StencilFail);
    const SceGxmStencilOp ZFail = StencilOperation(S.StencilZFail);
    const SceGxmStencilOp Pass = StencilOperation(S.StencilPass);
    sceGxmSetFrontStencilRef(GContext, S.StencilRef & 0xff);
    sceGxmSetBackStencilRef(GContext, S.StencilRef & 0xff);
    sceGxmSetFrontStencilFunc(GContext, SF, Fail, ZFail, Pass, S.StencilMask & 0xff, S.StencilWriteMask & 0xff);
    sceGxmSetBackStencilFunc(GContext, SF, Fail, ZFail, Pass, S.StencilMask & 0xff, S.StencilWriteMask & 0xff);
}

void ApplyRaster(int Cull)
{
    if (Cull == 0)
        sceGxmSetCullMode(GContext, SCE_GXM_CULL_NONE);
    else if (Cull == 2)
        sceGxmSetCullMode(GContext, SCE_GXM_CULL_CCW);
    else
        sceGxmSetCullMode(GContext, SCE_GXM_CULL_CW);

    int X, Y, W, H;
    StoredSpan(GViewportX, GViewportW, X, W);
    StoredSpan(GViewportY, GViewportH, Y, H);
    const int TW = GCurrentTarget ? GCurrentTarget->StoreW : ScreenWidth;
    const int TH = GCurrentTarget ? GCurrentTarget->StoreH : ScreenHeight;
    W = std::max(1, W);
    H = std::max(1, H);
    sceGxmSetViewport(GContext, X + W * 0.5f, W * 0.5f, Y + H * 0.5f, -H * 0.5f, 0.5f, 0.5f);
    const int RX0 = std::max(0, std::min(X, TW - 1));
    const int RY0 = std::max(0, std::min(Y, TH - 1));
    const int RX1 = std::max(RX0, std::min(X + W - 1, TW - 1));
    const int RY1 = std::max(RY0, std::min(Y + H - 1, TH - 1));
    sceGxmSetRegionClip(GContext, SCE_GXM_REGION_CLIP_OUTSIDE, RX0, RY0, RX1, RY1);
}

SceGxmPrimitiveType PrimMode(Prim P)
{
    switch (P)
    {
    case Prim::Points: return SCE_GXM_PRIMITIVE_POINTS;
    case Prim::Lines: return SCE_GXM_PRIMITIVE_LINES;
    case Prim::LineStrip: return SCE_GXM_PRIMITIVE_LINES;
    case Prim::TriangleStrip: return SCE_GXM_PRIMITIVE_TRIANGLE_STRIP;
    default: return SCE_GXM_PRIMITIVE_TRIANGLES;
    }
}

float DepthBiasScale()
{
    static float Scale = -1.f;
    if (Scale < 0.f)
    {
        Scale = 1.f;
        if (FILE* F = fopen("ux0:data/deltasquad/zbias", "rb"))
        {
            float Value;
            if (fscanf(F, "%f", &Value) == 1 && Value >= 0.f)
                Scale = Value;
            fclose(F);
        }
    }
    return Scale;
}
constexpr float FlatDepthBiasStep = 2e-5f;

void SetUniformF(void* Buf, const SceGxmProgramParameter* Param, const float* Data, unsigned int MaxFloats, bool bMatrix = false)
{
    (void)bMatrix;
    if (!Buf || !Param)
        return;
    const unsigned int Comp = sceGxmProgramParameterGetComponentCount(Param);
    const unsigned int Arr = std::max(1u, static_cast<unsigned int>(sceGxmProgramParameterGetArraySize(Param)));
    if (Arr > 1 && Comp > 0 && Comp < 4 && MaxFloats >= Arr * 4)
    {
        static int PackLogs = 0;
        if (PackLogs < 16)
        {
            PackLogs++;
            VitaLog("VitaGxm: packing stride-4 uniform array %s to comp=%u arr=%u",
                sceGxmProgramParameterGetName(Param), Comp, Arr);
        }
        float Packed[96 * 4];
        const unsigned int ElemCount = std::min(Arr, 96u);
        for (unsigned int i = 0; i < ElemCount; i++)
            for (unsigned int c = 0; c < Comp; c++)
                Packed[i * Comp + c] = Data[i * 4 + c];
        sceGxmSetUniformDataF(Buf, Param, 0, ElemCount * Comp, Packed);
        return;
    }
    const unsigned int Count = std::min(MaxFloats, Comp * Arr);
    if (Count > 0)
    {
        const int Res = sceGxmSetUniformDataF(Buf, Param, 0, Count, Data);
        if (Res < 0)
        {
            static int ErrLogs = 0;
            if (ErrLogs < 16)
            {
                ErrLogs++;
                VitaLog("ERROR: VitaGxm: sceGxmSetUniformDataF(%s) failed (0x%08x, comp=%u arr=%u count=%u max=%u)",
                    sceGxmProgramParameterGetName(Param), Res, Comp, Arr, Count, MaxFloats);
            }
        }
    }
}

void SplitUV(const float UV[6], float* Rows)
{
    Rows[0] = UV[0]; Rows[1] = UV[2]; Rows[2] = UV[4]; Rows[3] = 0.f;
    Rows[4] = UV[1]; Rows[5] = UV[3]; Rows[6] = UV[5]; Rows[7] = 0.f;
}

// ---------------------------------------------------------------------------
// Fixed-Function UE2 Cg Shaders (Native SceGxm)
// ---------------------------------------------------------------------------
const char* const GVertexCg = R"(
struct VSOut {
    float4 pos : POSITION;
    float4 v_color : COLOR0;
#ifdef V_UV
    float2 v_uv : SEM_V_UV;
#endif
#ifdef V_UV2
    float2 v_uv2 : SEM_V_UV2;
#endif
#ifdef V_UVB
    float2 v_uvB : SEM_V_UVB;
#endif
#ifdef V_UVM
    float2 v_uvM : SEM_V_UVM;
#endif
#ifdef V_UVE
    float2 v_uvE : SEM_V_UVE;
#endif
#ifdef V_UVEM
    float2 v_uvEM : SEM_V_UVEM;
#endif
#ifdef V_UVCM
    float2 v_uvCM : SEM_V_UVCM;
#endif
#ifdef V_REFL
    float3 v_refl : SEM_V_REFL;
#endif
#ifdef V_FOG
    float v_fog : SEM_V_FOG;
#endif
#ifdef V_PROJ
    float3 v_proj : SEM_V_PROJ;
    float v_atten : SEM_V_ATTEN;
#endif
#ifdef V_GRAD
    float2 v_grad : SEM_V_GRAD;
#endif
#ifdef V_UVD
    float2 v_uvD : SEM_V_UVD;
#endif
#ifdef V_UVO
    float2 v_uvO : SEM_V_UVO;
#endif
#ifdef V_ENV
    float3 v_env : SEM_V_ENV;
#endif
#ifdef V_UVBUMP
    float2 v_uvBump : SEM_V_UVBUMP;
#endif
#ifdef V_SENV
    float3 v_senv : SEM_V_SENV;
#endif
#ifdef V_UVSM
    float2 v_uvSM : SEM_V_UVSM;
#endif
};

float4 mul4(float4 v, float4 m[4]) { return v.x * m[0] + v.y * m[1] + v.z * m[2] + v.w * m[3]; }
float2 rows(float3 t, int i, float4 u_rows[20]) { return float2(dot(t, u_rows[i].xyz), dot(t, u_rows[i + 1].xyz)); }
float3 safeNormal(float3 v) { return v * rsqrt(max(dot(v, v), 1e-16)); }
#ifdef CAMERA
float3 gen(float4 f, float4 c0, float4 c1, float4 c2, float3 n, float3 r, float4 u_c2w[4])
{
    float3 v = lerp(r, n, f.x);
    v = lerp(v, (v.x * u_c2w[0] + v.y * u_c2w[1] + v.z * u_c2w[2]).xyz, f.y);
    v = float3(dot(v, c0.xyz), dot(v, c1.xyz), dot(v, c2.xyz));
    return lerp(v, float3(0.5 * v.x + 0.5, 0.5 - 0.5 * v.y, 0.0), f.z);
}
#endif

VSOut main(
#ifdef A_POS
    float3 a_pos,
#endif
#ifdef A_NORMAL
    float3 a_normal,
#endif
#ifdef A_DIFFUSE
    float4 a_diffuse,
#endif
#ifdef A_SPECULAR
    float4 a_specular,
#endif
#ifdef A_UV
    float2 a_uv,
#endif
#ifdef A_UV2
    float2 a_uv2,
#endif
#ifdef A_PROJ
    float3 a_proj,
#endif
    uniform float4 u_m[4],
    uniform float4 u_tint,
    uniform float4 u_rows[20],
    uniform float4 u_flip,
#ifdef WORLD
    uniform float4 u_l2w[4],
#endif
#ifdef CAMERA
    uniform float4 u_l2c[4],
    uniform float4 u_c2w[4],
#endif
    uniform float4 u_eye,
    uniform float4 u_gcolor,
    uniform float4 u_amb,
#if N_LIGHTS > 0
    uniform float4 u_lights[N_LIGHTS * 5],
#endif
    uniform float4 u_terrain[2],
    uniform float4 u_proj[6],
    uniform float4 u_gen[16],
    uniform float4 u_envuv[2])
{
    VSOut o;
#ifdef A_POS
    float4 local = float4(a_pos, 1.0);
#else
    float4 local = float4(0.0, 0.0, 0.0, 1.0);
#endif
#ifdef A_NORMAL
    float4 normal = float4(a_normal, 0.0);
#else
    float4 normal = float4(0.0, 0.0, 1.0, 0.0);
#endif
    float4 p = mul4(local, u_m);
    float pull = min(u_flip.y * (0.5 + 0.001 * p.w), 0.5 * p.w);
    float pulled = p.w - (p.w - p.z) * p.w / (p.w - pull);
    float depth = u_flip.y > 0.0 && p.w > 1.0 ? pulled : p.z;
    // SceGxm hardware frustum clipping uses [-w, +w] (mapped to [0, 1] by viewport zOffset=0.5, zScale=0.5)
    o.pos = float4(p.x, p.y * u_flip.x, 2.0 * depth - p.w, p.w);

#if COLOR_SOURCE == 1
    float4 c = a_diffuse.bgra;
#elif COLOR_SOURCE == 2
    float4 c = float4(a_specular.bgr, 1.0);
#elif COLOR_SOURCE == 3
    float4 c = u_gcolor;
#else
    float4 c = float4(1.0, 1.0, 1.0, 1.0);
#endif
#ifdef LIT
    float3 wpos = mul4(local, u_l2w).xyz;
    float3 wn = safeNormal(mul4(normal, u_l2w).xyz);
    float3 sum = u_amb.rgb;
#ifdef STATIC_ADD
    sum += c.rgb;
#endif
#if N_LIGHTS > 0
    for (int i = 0; i < N_LIGHTS; i++)
    {
        float4 lp = u_lights[i * 5];
        float4 ld = u_lights[i * 5 + 1];
        float4 ls = u_lights[i * 5 + 2];
        float4 lc = u_lights[i * 5 + 3];
        float4 la = u_lights[i * 5 + 4];
        float a = 0.0;
        if (lp.w == 2.0)
            a = max(0.0, -dot(ld.xyz, wn)) * 1.75;
        else if (lp.w != 0.0)
        {
            float3 l = lp.xyz - wpos;
            float d2 = dot(l, l);
            float inv = rsqrt(max(d2, 1e-12));
            float d = d2 * inv;
            float inRange = (1.0 - step(ld.w, d)) * step(1e-12, d2);
            a = max(0.0, dot(l, wn) * inv) / max(la.x + la.y * d + la.z * d * d, 1e-6) * inRange;
            if (lp.w == 4.0)
                a *= saturate((-dot(l, ls.xyz) * inv - lc.w) / max(ls.w - lc.w, 1e-6));
        }
        sum += lc.rgb * a;
    }
#endif
    c.rgb = min(sum, float3(1.0, 1.0, 1.0));
#endif
    o.v_color = c * u_tint;

#ifdef A_UV
    float2 uv = a_uv;
#else
    float2 uv = float2(0.0, 0.0);
#endif
#ifdef A_UV2
    float2 uv2 = a_uv2;
#else
    float2 uv2 = float2(0.0, 0.0);
#endif
#ifdef TERRAIN
    uv2 = uv;
    uv = float2(dot(local, u_terrain[0]), dot(local, u_terrain[1]));
#endif
    float3 proj = float3(0.0, 0.0, 0.0);
    float2 grad = float2(0.0, 0.0);
    float atten = 1.0;
#if PROJ_MODE == 1
    proj = a_proj;
    uv = uv2;
#elif PROJ_MODE == 2
    proj = float3(dot(local, u_proj[0]), dot(local, u_proj[1]), dot(local, u_proj[2]));
    grad = float2(dot(local, u_proj[3]), dot(local, u_proj[4]));
#ifdef PROJ_ATTEN
    atten = max(0.0, -dot(safeNormal(mul4(normal, u_l2w).xyz), u_proj[5].xyz));
#endif
#endif
#ifdef CAMERA
    float3 cpos = mul4(local, u_l2c).xyz;
    float3 cn = safeNormal(mul4(normal, u_l2c).xyz);
    float3 inc = safeNormal(cpos);
    float3 crefl = inc - cn * (2.0 * dot(inc, cn));
#else
    float3 cn = float3(0.0, 0.0, 0.0);
    float3 crefl = float3(0.0, 0.0, 0.0);
#endif
    float3 refl = float3(0.0, 0.0, 0.0);
#ifdef CUBE_REFLECT
#ifdef CUBE_GEN
    refl = gen(u_gen[0], u_gen[1], u_gen[2], u_gen[3], cn, crefl, u_c2w);
#else
    float3 tv = safeNormal(mul4(local, u_l2w).xyz - u_eye.xyz);
    float3 wn2 = safeNormal(mul4(normal, u_l2w).xyz);
    refl = tv - wn2 * (2.0 * dot(tv, wn2));
#endif
#endif
#ifdef DIFFUSE_GEN
    float3 env = gen(u_gen[4], u_gen[5], u_gen[6], u_gen[7], cn, crefl, u_c2w);
#else
    float3 env = float3(0.5, 0.5, 0.0);
#endif
#ifdef SPEC_GEN
    float3 senv = gen(u_gen[8], u_gen[9], u_gen[10], u_gen[11], cn, crefl, u_c2w);
#else
    float3 senv = float3(0.5, 0.5, 0.0);
#endif
#ifdef COORDS_GEN
    float2 st = gen(u_gen[12], u_gen[13], u_gen[14], u_gen[15], cn, crefl, u_c2w).xy;
#ifdef COORDS_TO_REFL
    refl = float3(u_envuv[0].x * st.x + u_envuv[0].z * st.y + u_envuv[1].x, u_envuv[0].y * st.x + u_envuv[0].w * st.y + u_envuv[1].y, 0.0);
#else
    uv = st;
#endif
#endif

    float3 t = float3(uv, 1.0);
#ifdef V_UV
#ifdef BASE_FROM_UV2
    o.v_uv = rows(float3(uv2, 1.0), 0, u_rows);
#else
    o.v_uv = rows(t, 0, u_rows);
#endif
#endif
#ifdef V_UVB
#ifdef SECOND_FROM_UV2
    o.v_uvB = rows(float3(uv2, 1.0), 2, u_rows);
#else
    o.v_uvB = rows(t, 2, u_rows);
#endif
#endif
#ifdef V_UVM
    o.v_uvM = rows(t, 4, u_rows);
#endif
#ifdef V_UVE
    o.v_uvE = rows(t, 6, u_rows);
#endif
#ifdef V_UVEM
    o.v_uvEM = rows(t, 8, u_rows);
#endif
#ifdef V_UVCM
    o.v_uvCM = rows(t, 10, u_rows);
#endif
#ifdef V_UVD
    o.v_uvD = rows(t, 12, u_rows);
#endif
#ifdef V_UVO
    o.v_uvO = rows(t, 14, u_rows);
#endif
#ifdef V_UVBUMP
    o.v_uvBump = rows(t, 16, u_rows);
#endif
#ifdef V_UVSM
    o.v_uvSM = rows(t, 18, u_rows);
#endif
#ifdef V_UV2
    o.v_uv2 = uv2;
#endif
#ifdef V_REFL
    o.v_refl = refl;
#endif
#ifdef V_ENV
    o.v_env = env;
#endif
#ifdef V_SENV
    o.v_senv = senv;
#endif
#ifdef V_FOG
    o.v_fog = saturate((u_flip.w - p.w) / max(u_flip.w - u_flip.z, 0.001));
#endif
#ifdef V_PROJ
    o.v_proj = float3(dot(proj, u_rows[0].xyz), dot(proj, u_rows[1].xyz), proj.z);
    o.v_atten = atten;
#endif
#ifdef V_GRAD
    o.v_grad = grad;
#endif
    return o;
}
)";

const char* const GFragmentCg = R"(
float4 main(
    float4 v_color : COLOR0,
#ifdef V_UV
    float2 v_uv : SEM_V_UV,
#endif
#ifdef V_UV2
    float2 v_uv2 : SEM_V_UV2,
#endif
#ifdef V_UVB
    float2 v_uvB : SEM_V_UVB,
#endif
#ifdef V_UVM
    float2 v_uvM : SEM_V_UVM,
#endif
#ifdef V_UVE
    float2 v_uvE : SEM_V_UVE,
#endif
#ifdef V_UVEM
    float2 v_uvEM : SEM_V_UVEM,
#endif
#ifdef V_UVCM
    float2 v_uvCM : SEM_V_UVCM,
#endif
#ifdef V_REFL
    float3 v_refl : SEM_V_REFL,
#endif
#ifdef V_FOG
    float v_fog : SEM_V_FOG,
#endif
#ifdef V_PROJ
    float3 v_proj : SEM_V_PROJ,
    float v_atten : SEM_V_ATTEN,
#endif
#ifdef V_GRAD
    float2 v_grad : SEM_V_GRAD,
#endif
#ifdef V_UVD
    float2 v_uvD : SEM_V_UVD,
#endif
#ifdef V_UVO
    float2 v_uvO : SEM_V_UVO,
#endif
#ifdef V_ENV
    float3 v_env : SEM_V_ENV,
#endif
#ifdef V_UVBUMP
    float2 v_uvBump : SEM_V_UVBUMP,
#endif
#ifdef V_SENV
    float3 v_senv : SEM_V_SENV,
#endif
#ifdef V_UVSM
    float2 v_uvSM : SEM_V_UVSM,
#endif
    uniform sampler2D t0 : TEXUNIT0,
    uniform sampler2D t1 : TEXUNIT1,
    uniform sampler2D t2 : TEXUNIT2,
    uniform sampler2D t3 : TEXUNIT3,
    uniform sampler2D t4 : TEXUNIT4,
    uniform sampler2D t5 : TEXUNIT5,
    uniform samplerCUBE t6 : TEXUNIT6,
    uniform sampler2D t7 : TEXUNIT7,
    uniform sampler2D t8 : TEXUNIT8,
    uniform sampler2D t9 : TEXUNIT9,
    uniform sampler2D t10 : TEXUNIT10,
    uniform sampler2D t11 : TEXUNIT11,
#ifdef DENV_CUBE
    uniform samplerCUBE t12c : TEXUNIT12,
#else
    uniform sampler2D t12 : TEXUNIT12,
#endif
    uniform sampler2D t13 : TEXUNIT13,
#ifdef SENV_CUBE
    uniform samplerCUBE t14c : TEXUNIT14,
#else
    uniform sampler2D t14 : TEXUNIT14,
#endif
    uniform sampler2D t15 : TEXUNIT15,
    uniform float4 u_fp[5]) : COLOR
{
#ifdef PROJECTOR
    float4 p = v_proj.z > 0.0 ? tex2D(t0, v_proj.xy / max(v_proj.z, 1e-6)) : tex2D(t0, float2(-1.0, -1.0));
    float3 rgb = p.rgb;
    float alpha = p.a;
#ifdef BASE
    float4 b = tex2D(t2, v_uvB);
#if PROJ_BASE == 1
    rgb = p.rgb * b.rgb * 2.0;
#elif PROJ_BASE == 2
    rgb = lerp(b.rgb, p.rgb, p.a);
#elif PROJ_BASE == 4
    rgb = p.rgb * b.rgb * 4.0;
#endif
#endif
    float3 fade = float3(v_atten, v_atten, v_atten) * v_color.rgb;
    float fadeAlpha = v_atten * v_color.a;
    float stages = 1.0;
#ifdef GRADIENT
    float4 g = tex2D(t8, v_grad);
    fade *= g.rgb;
    fadeAlpha *= g.a;
    stages = 2.0;
#endif
#if PROJ_FB == 2
    alpha *= fadeAlpha;
#elif PROJ_FB == 3
    rgb *= fade;
#elif PROJ_FB == 4
    rgb *= fade * stages * 2.0;
    alpha *= fadeAlpha;
#else
    rgb = lerp(float3(0.5, 0.5, 0.5), rgb, fade);
#endif
#ifdef FOG
    rgb = lerp(u_fp[1].rgb, rgb, v_fog);
#endif
    float4 o = float4(rgb, alpha);
#ifdef ALPHA_TEST
    if (o.a < u_fp[0].x)
        discard;
#endif
    return o;
#else
    float4 c = v_color;
    float baseAlpha = 1.0;
    float emission = 0.0;
    float3 unlit = float3(0.0, 0.0, 0.0);
#ifdef TEX
    float4 a = tex2D(t0, v_uv);
    baseAlpha = a.a;
#ifdef COMBINE
    float4 b = tex2D(t2, v_uvB);
#if MASK_SOURCE == 2
    float4 m = float4(u_fp[1].w, u_fp[1].w, u_fp[1].w, u_fp[1].w);
#elif MASK_SOURCE == 3
    float4 m = a;
#elif MASK_SOURCE == 0
#ifdef MASK
    float4 m = tex2D(t3, v_uvM);
#else
    float4 m = float4(1.0, 1.0, 1.0, 1.0);
#endif
#ifdef INVERT_MASK
    m = 1.0 - m;
#endif
#else
    float4 m = v_color;
#endif
    float3 rgb = a.rgb;
#if COMBINE_OP == 1
    rgb = b.rgb;
#elif COMBINE_OP == 2
    rgb = a.rgb * b.rgb;
#elif COMBINE_OP == 3
    rgb = a.rgb + b.rgb;
#elif COMBINE_OP == 4
    rgb = a.rgb - b.rgb;
#elif COMBINE_OP == 5
    rgb = lerp(a.rgb, b.rgb, m.a);
#elif COMBINE_OP == 6
    rgb = a.rgb + b.rgb * m.a;
#elif COMBINE_OP == 7
    rgb = m.rgb;
#endif
    float alpha = m.a;
#if ALPHA_OP == 1
    alpha = a.a * b.a;
#elif ALPHA_OP == 2
    alpha = a.a + b.a;
#elif ALPHA_OP == 3
    alpha = a.a;
#elif ALPHA_OP == 4
    alpha = b.a;
#elif ALPHA_OP == 5
    alpha = lerp(a.a, b.a, m.a);
#endif
    a = float4(rgb * u_fp[0].y, alpha);
    emission = m.a;
    unlit = a.rgb;
#endif
#if PARTICLE_MODE == 2
    a = lerp(a, tex2D(t0, v_uv2), v_color.a);
    c.a = 1.0;
#elif PARTICLE_MODE == 1
    a.rgb = lerp(v_color.rgb, a.rgb, v_color.a);
    c.rgb = float3(1.0, 1.0, 1.0);
#endif
#ifdef OPACITY
    a.a = tex2D(t11, v_uvO).a;
#elif defined(IGNORE_TEX_ALPHA)
    a.a = 1.0;
#endif
    c *= a;
#endif
#if TERRAIN_WEIGHT == 1
    c.rgb *= tex2D(t3, v_uv2).a;
#elif TERRAIN_WEIGHT == 2
    c.a *= tex2D(t3, v_uv2).a;
#endif
#ifdef LIGHTMAP
    c.rgb *= tex2D(t1, v_uv2).rgb;
#endif
#ifdef MODULATE_2X
    c.rgb *= 2.0;
#endif
#ifdef MASK_EMISSION
    c.rgb = lerp(c.rgb, unlit, emission);
#endif
#if defined(DENV) || defined(SENV)
#ifdef BUMP
    // Signed bump maps are kept biased by half (matching VitaGfx.cpp); L6V5U5 luminance is also biased by +0.5 while V8U8 alpha is 1.0
    float4 bBump = tex2D(t13, v_uvBump);
    float4 envBump = float4(bBump.rg * 2.0 - 1.0, bBump.b, bBump.a * 2.0 - 1.0);
#else
    float4 envBump = float4(0.0, 0.0, 0.0, 1.0);
#endif
#endif
#ifdef DENV
    {
#ifdef DENV_CUBE
        float3 e = texCUBE(t12c, v_env).rgb;
#else
        float3 e = tex2D(t12, v_env.xy + envBump.rg * u_fp[2].x).rgb;
#endif
#ifdef BUMP_LUMA
        e *= saturate(envBump.a * u_fp[2].y + u_fp[2].z);
#endif
#if DENV_OP == 1
        c.rgb = c.rgb + e;
#else
        c.rgb = c.rgb * e * 2.0;
#endif
    }
#endif
#ifdef SENV
    {
#ifdef SENV_CUBE
        float3 e = texCUBE(t14c, v_senv).rgb;
#else
        float3 e = tex2D(t14, v_senv.xy + envBump.rg * u_fp[2].w).rgb;
#endif
#ifdef BUMP
        e *= saturate(envBump.a * u_fp[3].x + u_fp[3].y);
#endif
#if S_OP == 0
        c.rgb += e * v_color.rgb;
#elif S_OP == 1
        c.rgb += e;
#elif defined(S_MASK_FROM_BASE)
        c.rgb += e * baseAlpha;
#elif defined(S_MASK)
        c.rgb += e * tex2D(t15, v_uvSM).a;
#else
        c.rgb += e;
#endif
    }
#endif
#ifdef DETAIL
    c.rgb = saturate(c.rgb * tex2D(t10, v_uvD).rgb * 2.0);
#endif
#ifdef EMISSIVE
#ifdef EMISSIVE_MASK
    c.rgb = lerp(c.rgb, tex2D(t4, v_uvE).rgb, tex2D(t5, v_uvEM).a);
#else
    c.rgb = tex2D(t4, v_uvE).rgb;
#endif
#endif
#ifdef EMISSIVE_COLOR
    c.rgb = u_fp[4].rgb;
#endif
#ifdef CUBE_MASK
    float cubeMask = tex2D(t7, v_uvCM).a;
#else
    float cubeMask = 1.0;
#endif
#ifdef CUBE
    c.rgb += texCUBE(t6, v_refl).rgb * cubeMask;
#endif
#ifdef ENV
    c.rgb += tex2D(t9, v_refl.xy).rgb * cubeMask;
#endif
#ifdef FOG
    c.rgb = lerp(u_fp[1].rgb, c.rgb, v_fog);
#endif
#ifdef ALPHA_TEST
    if (c.a < u_fp[0].x)
        discard;
#endif
    return c;
#endif
}
)";

// ---------------------------------------------------------------------------
// Fixed-Function Program Cache
// ---------------------------------------------------------------------------
struct FVertexFeatures
{
    bool Attr[AttribCount] = {};
    int ColorSource = 0;
    int Lights = 0;
    int Projector = 0;
    bool Lit = false, StaticAdd = false, Terrain = false, ProjAtten = false;
    bool CubeReflect = false, CubeGen = false, DiffuseGen = false, SpecGen = false, CoordsGen = false, CoordsToRefl = false, Camera = false;
    int UVSplit = 0;
};

FVertexFeatures VertexFeatures(const DrawState& S, const Geometry& G)
{
    const VertexWork& W = S.Work;
    FVertexFeatures F;
    F.ColorSource = W.ColorSource;
    F.Lit = W.Lit;
    if (F.Lit)
    {
        F.StaticAdd = W.StaticAdd;
        while (F.Lights < W.NumLights)
            F.Lights = F.Lights ? F.Lights * 2 : 1;
    }
    F.Terrain = W.Terrain;
    F.Projector = S.ProjectorFB >= 0 ? W.Projector : 0;
    F.ProjAtten = F.Projector == 2 && W.ProjectorAtten;
    F.CubeReflect = W.CubeReflect;
    F.CubeGen = W.CubeReflect && W.CubeGen.On;
    F.DiffuseGen = W.DiffuseGen.On;
    F.SpecGen = W.SpecGen.On;
    F.CoordsGen = W.CoordsGen.On;
    F.CoordsToRefl = F.CoordsGen && W.CoordsToRefl;
    F.Camera = F.CubeGen || F.DiffuseGen || F.SpecGen || F.CoordsGen;
    const auto Present = [&](Attrib A) { return G.Attribs[A].Type != AttribType::None; };
    F.Attr[AttribPosition] = Present(AttribPosition);
    F.Attr[AttribNormal] = Present(AttribNormal) && (F.Lit || F.ProjAtten || F.CubeReflect || F.Camera);
    F.Attr[AttribDiffuse] = Present(AttribDiffuse) && F.ColorSource == 1;
    F.Attr[AttribSpecular] = Present(AttribSpecular) && F.ColorSource == 2;
    F.Attr[AttribUV] = Present(AttribUV);
    F.Attr[AttribUV2] = Present(AttribUV2);
    F.Attr[AttribProjector] = Present(AttribProjector) && F.Projector == 1;
    F.UVSplit = F.Attr[AttribUV] && F.Attr[AttribUV2] && !F.Terrain ? W.UVSplit : 0;
    return F;
}

uint64_t VertexKey(const FVertexFeatures& F)
{
    uint64_t K = 0;
    int Bit = 0;
    const auto Put = [&](uint64_t Value, int Bits) { K |= (Value & ((1ull << Bits) - 1)) << Bit; Bit += Bits; };
    for (int i = 0; i < AttribCount; i++)
        Put(F.Attr[i], 1);
    Put(F.ColorSource, 2);
    Put(F.Lit, 1);
    Put(F.Lights, 5);
    Put(F.StaticAdd, 1);
    Put(F.Terrain, 1);
    Put(F.Projector, 2);
    Put(F.ProjAtten, 1);
    Put(F.CubeReflect, 1);
    Put(F.CubeGen, 1);
    Put(F.DiffuseGen, 1);
    Put(F.SpecGen, 1);
    Put(F.CoordsGen, 1);
    Put(F.CoordsToRefl, 1);
    Put(F.UVSplit, 2);
    return K;
}

uint64_t FragmentKey(const DrawState& S)
{
    uint64_t K = 0;
    int Bit = 0;
    const auto Put = [&](uint64_t Value, int Bits) { K |= (Value & ((1ull << Bits) - 1)) << Bit; Bit += Bits; };
    const bool Projector = S.ProjectorFB >= 0;
    Put(Projector, 1);
    if (Projector)
    {
        Put(S.ProjectorFB, 3);
        Put(S.Texture2 != nullptr, 1);
        Put(S.ProjectorBase, 3);
        Put(S.Gradient != nullptr, 1);
        Put(S.Fog, 1);
        Put(S.AlphaRef >= 0.f, 1);
        return K;
    }
    const bool Combine = S.Texture && S.Texture2 && S.CombineOp >= 0;
    Put(S.Texture != nullptr, 1);
    Put(Combine, 1);
    Put(Combine ? S.CombineOp : 0, 3);
    Put(Combine ? S.AlphaOp : 0, 3);
    Put(Combine ? S.MaskSource : 0, 2);
    Put(S.MaskTexture != nullptr, 1);
    Put(S.InvertMask, 1);
    Put(S.Texture ? S.ParticleMode : 0, 2);
    Put(S.Opacity != nullptr, 1);
    Put(S.IgnoreTextureAlpha, 1);
    Put(S.MaskTexture ? S.TerrainWeight : 0, 2);
    Put(S.Lightmap != nullptr, 1);
    Put(S.Modulate2X, 1);
    Put(S.MaskEmission, 1);
    Put(S.DiffuseEnv != nullptr, 1);
    Put(S.DiffuseEnvCube, 1);
    Put(S.DiffuseEnvOp, 1);
    Put(S.Bump != nullptr, 1);
    Put(S.BumpLuma, 1);
    Put(S.SpecEnv != nullptr, 1);
    Put(S.SpecEnvCube, 1);
    Put(S.SpecOp, 2);
    Put(S.SpecMask != nullptr, 1);
    Put(S.SpecMaskFromBase, 1);
    Put(S.Detail != nullptr, 1);
    Put(S.Emissive != nullptr, 1);
    Put(S.EmissiveMask != nullptr, 1);
    Put(S.EmissiveColorEnable, 1);
    Put(S.Cube != nullptr, 1);
    Put(S.CubeMask != nullptr, 1);
    Put(S.EnvTexture != nullptr, 1);
    Put(S.Fog, 1);
    Put(S.AlphaRef >= 0.f, 1);
    return K;
}

std::string VertexDefines(const FVertexFeatures& F)
{
    std::string D;
    const auto Flag = [&](bool On, const char* Name) { if (On) D += std::string("#define ") + Name + "\n"; };
    const auto Value = [&](const char* Name, int V) { D += std::string("#define ") + Name + " " + std::to_string(V) + "\n"; };
    static const char* const Names[AttribCount] = {"A_POS", "A_NORMAL", "A_DIFFUSE", "A_SPECULAR", "A_UV", "A_UV2", "A_PROJ"};
    for (int i = 0; i < AttribCount; i++)
        Flag(F.Attr[i], Names[i]);
    Value("COLOR_SOURCE", F.ColorSource);
    Flag(F.Lit, "LIT");
    Value("N_LIGHTS", F.Lights);
    Flag(F.StaticAdd, "STATIC_ADD");
    Flag(F.Terrain, "TERRAIN");
    Value("PROJ_MODE", F.Projector);
    Flag(F.ProjAtten, "PROJ_ATTEN");
    Flag(F.CubeReflect, "CUBE_REFLECT");
    Flag(F.CubeGen, "CUBE_GEN");
    Flag(F.DiffuseGen, "DIFFUSE_GEN");
    Flag(F.SpecGen, "SPEC_GEN");
    Flag(F.CoordsGen, "COORDS_GEN");
    Flag(F.CoordsToRefl, "COORDS_TO_REFL");
    Flag(F.UVSplit == 1, "BASE_FROM_UV2");
    Flag(F.UVSplit == 2, "SECOND_FROM_UV2");
    Flag(F.Camera, "CAMERA");
    Flag(F.Lit || F.ProjAtten || (F.CubeReflect && !F.CubeGen), "WORLD");
    return D;
}

std::string FragmentDefines(const DrawState& S)
{
    std::string D;
    const auto Flag = [&](bool On, const char* Name) { if (On) D += std::string("#define ") + Name + "\n"; };
    const auto Value = [&](const char* Name, int V) { D += std::string("#define ") + Name + " " + std::to_string(V) + "\n"; };
    Flag(S.Fog, "FOG");
    Flag(S.AlphaRef >= 0.f, "ALPHA_TEST");
    if (S.ProjectorFB >= 0)
    {
        Flag(true, "PROJECTOR");
        Value("PROJ_FB", S.ProjectorFB);
        Flag(S.Texture2 != nullptr, "BASE");
        Value("PROJ_BASE", S.ProjectorBase);
        Flag(S.Gradient != nullptr, "GRADIENT");
        Flag(S.Texture2 != nullptr, "V_UVB");
        Flag(true, "V_PROJ");
        Flag(S.Gradient != nullptr, "V_GRAD");
        Flag(S.Fog, "V_FOG");
        return D;
    }
    const bool Combine = S.Texture && S.Texture2 && S.CombineOp >= 0;
    Flag(S.Texture != nullptr, "TEX");
    Flag(Combine, "COMBINE");
    Value("COMBINE_OP", Combine ? S.CombineOp : 0);
    Value("ALPHA_OP", Combine ? S.AlphaOp : 0);
    Value("MASK_SOURCE", Combine ? S.MaskSource : 0);
    Flag(S.MaskTexture != nullptr, "MASK");
    Flag(S.InvertMask, "INVERT_MASK");
    Value("PARTICLE_MODE", S.Texture ? S.ParticleMode : 0);
    Flag(S.Opacity != nullptr, "OPACITY");
    Flag(S.IgnoreTextureAlpha, "IGNORE_TEX_ALPHA");
    Value("TERRAIN_WEIGHT", S.MaskTexture ? S.TerrainWeight : 0);
    Flag(S.Lightmap != nullptr, "LIGHTMAP");
    Flag(S.Modulate2X, "MODULATE_2X");
    Flag(S.MaskEmission, "MASK_EMISSION");
    Flag(S.DiffuseEnv != nullptr, "DENV");
    Flag(S.DiffuseEnvCube, "DENV_CUBE");
    Value("DENV_OP", S.DiffuseEnvOp);
    Flag(S.Bump != nullptr, "BUMP");
    Flag(S.BumpLuma, "BUMP_LUMA");
    Flag(S.SpecEnv != nullptr, "SENV");
    Flag(S.SpecEnvCube, "SENV_CUBE");
    Value("S_OP", S.SpecOp);
    Flag(S.SpecMask != nullptr, "S_MASK");
    Flag(S.SpecMaskFromBase, "S_MASK_FROM_BASE");
    Flag(S.Detail != nullptr, "DETAIL");
    Flag(S.Emissive != nullptr, "EMISSIVE");
    Flag(S.EmissiveMask != nullptr, "EMISSIVE_MASK");
    Flag(S.EmissiveColorEnable, "EMISSIVE_COLOR");
    Flag(S.Cube != nullptr, "CUBE");
    Flag(S.CubeMask != nullptr, "CUBE_MASK");
    Flag(S.EnvTexture != nullptr, "ENV");
    Flag(S.Texture != nullptr, "V_UV");
    Flag(S.Lightmap || (S.MaskTexture && S.TerrainWeight) || (S.Texture && S.ParticleMode == 2), "V_UV2");
    Flag(Combine, "V_UVB");
    Flag(S.MaskTexture != nullptr, "V_UVM");
    Flag(S.Emissive != nullptr, "V_UVE");
    Flag(S.EmissiveMask != nullptr, "V_UVEM");
    Flag(S.CubeMask != nullptr, "V_UVCM");
    Flag(S.Cube || S.EnvTexture, "V_REFL");
    Flag(S.Fog, "V_FOG");
    Flag(S.Detail != nullptr, "V_UVD");
    Flag(S.Opacity != nullptr, "V_UVO");
    Flag(S.DiffuseEnv != nullptr, "V_ENV");
    Flag(S.Bump != nullptr, "V_UVBUMP");
    Flag(S.SpecEnv != nullptr, "V_SENV");
    Flag(S.SpecMask != nullptr, "V_UVSM");
    return D;
}

struct FProgramKey
{
    uint64_t Fragment, Vertex;
    bool operator==(const FProgramKey& Other) const { return Fragment == Other.Fragment && Vertex == Other.Vertex; }
};
struct FProgramKeyHash
{
    size_t operator()(const FProgramKey& K) const { return std::hash<uint64_t>()(K.Fragment * 0x9e3779b97f4a7c15ull ^ K.Vertex); }
};

struct FGxmProgram
{
    bool Valid = false;
    FCompiledProgram Vert, Frag;
    const SceGxmProgramParameter* Matrix = nullptr;
    const SceGxmProgramParameter* Tint = nullptr;
    const SceGxmProgramParameter* Rows = nullptr;
    const SceGxmProgramParameter* Flip = nullptr;
    const SceGxmProgramParameter* Params = nullptr;
    const SceGxmProgramParameter* LocalToWorld = nullptr;
    const SceGxmProgramParameter* LocalToCamera = nullptr;
    const SceGxmProgramParameter* CameraToWorld = nullptr;
    const SceGxmProgramParameter* Eye = nullptr;
    const SceGxmProgramParameter* GlobalColor = nullptr;
    const SceGxmProgramParameter* Ambient = nullptr;
    const SceGxmProgramParameter* Lights = nullptr;
    const SceGxmProgramParameter* Terrain = nullptr;
    const SceGxmProgramParameter* Proj = nullptr;
    const SceGxmProgramParameter* Gen = nullptr;
    const SceGxmProgramParameter* EnvUV = nullptr;
    int AttrReg[AttribCount] = {-1, -1, -1, -1, -1, -1, -1};
    std::unordered_map<uint64_t, SceGxmVertexProgram*> VertVariants;
    std::unordered_map<uint32_t, SceGxmFragmentProgram*> FragVariants;
};

std::unordered_map<FProgramKey, FGxmProgram, FProgramKeyHash> GPrograms;

FGxmProgram& ProgramFor(const DrawState& S, const FVertexFeatures& F)
{
    const FProgramKey Key = {FragmentKey(S), VertexKey(F)};
    auto Found = GPrograms.find(Key);
    if (Found != GPrograms.end())
        return Found->second;

    const unsigned long long Start = sceKernelGetProcessTimeWide();
    std::string FragHead, VaryHead;
    const std::string All = FragmentDefines(S);
    int NextSlot = 0;
    const auto AllocSem = [&]() -> std::string
    {
        if (NextSlot < 10)
            return "TEXCOORD" + std::to_string(NextSlot++);
        return "COLOR1";
    };
    for (size_t Line = 0; Line < All.size();)
    {
        const size_t End = All.find('\n', Line) + 1;
        const std::string Row = All.substr(Line, End - Line);
        if (All.compare(Line, 10, "#define V_") == 0)
        {
            VaryHead += Row;
            std::string Name = Row.substr(8);
            while (!Name.empty() && (Name.back() == '\n' || Name.back() == '\r' || Name.back() == ' '))
                Name.pop_back();
            VaryHead += "#define SEM_" + Name + " " + AllocSem() + "\n";
            if (Name == "V_PROJ")
                VaryHead += "#define SEM_V_ATTEN " + AllocSem() + "\n";
        }
        else
            FragHead += Row;
        Line = End;
    }

    FGxmProgram& P = GPrograms[Key];
    if (!CompileOrLoadCg(VertexDefines(F) + VaryHead + GVertexCg, false, P.Vert) ||
        !CompileOrLoadCg(FragHead + VaryHead + GFragmentCg, true, P.Frag))
    {
        VitaLog("ERROR: VitaGxm: program build failed for key %016llx %016llx",
            static_cast<unsigned long long>(Key.Fragment), static_cast<unsigned long long>(Key.Vertex));
        return P;
    }
    P.Valid = true;
    static const char* const AttrNames[AttribCount] = {"a_pos", "a_normal", "a_diffuse", "a_specular", "a_uv", "a_uv2", "a_proj"};
    for (int i = 0; i < AttribCount; i++)
    {
        const SceGxmProgramParameter* Param = sceGxmProgramFindParameterByName(P.Vert.Program, AttrNames[i]);
        P.AttrReg[i] = Param ? static_cast<int>(sceGxmProgramParameterGetResourceIndex(Param)) : -1;
    }
    P.Matrix = sceGxmProgramFindParameterByName(P.Vert.Program, "u_m");
    P.Tint = sceGxmProgramFindParameterByName(P.Vert.Program, "u_tint");
    P.Rows = sceGxmProgramFindParameterByName(P.Vert.Program, "u_rows");
    P.Flip = sceGxmProgramFindParameterByName(P.Vert.Program, "u_flip");
    P.LocalToWorld = sceGxmProgramFindParameterByName(P.Vert.Program, "u_l2w");
    P.LocalToCamera = sceGxmProgramFindParameterByName(P.Vert.Program, "u_l2c");
    P.CameraToWorld = sceGxmProgramFindParameterByName(P.Vert.Program, "u_c2w");
    P.Eye = sceGxmProgramFindParameterByName(P.Vert.Program, "u_eye");
    P.GlobalColor = sceGxmProgramFindParameterByName(P.Vert.Program, "u_gcolor");
    P.Ambient = sceGxmProgramFindParameterByName(P.Vert.Program, "u_amb");
    P.Lights = sceGxmProgramFindParameterByName(P.Vert.Program, "u_lights");
    P.Terrain = sceGxmProgramFindParameterByName(P.Vert.Program, "u_terrain");
    P.Proj = sceGxmProgramFindParameterByName(P.Vert.Program, "u_proj");
    P.Gen = sceGxmProgramFindParameterByName(P.Vert.Program, "u_gen");
    P.EnvUV = sceGxmProgramFindParameterByName(P.Vert.Program, "u_envuv");
    P.Params = sceGxmProgramFindParameterByName(P.Frag.Program, "u_fp");
    VitaLogCompile(sceKernelGetProcessTimeWide() - Start);
    return P;
}

uint64_t HashBytes(const void* Data, size_t Bytes)
{
    uint64_t H = 14695981039346656037ull;
    const uint8_t* P = static_cast<const uint8_t*>(Data);
    for (size_t i = 0; i < Bytes; i++)
        H = (H ^ P[i]) * 1099511628211ull;
    return H;
}

SceGxmFragmentProgram* GetFragVariant(std::unordered_map<uint32_t, SceGxmFragmentProgram*>& Map,
    SceGxmShaderPatcherId FragId, const SceGxmProgram* VertProg, const SceGxmBlendInfo& BlendInfo)
{
    const uint32_t Key = PackBlendKey(BlendInfo);
    auto It = Map.find(Key);
    if (It != Map.end())
        return It->second;
    SceGxmFragmentProgram* Prog = nullptr;
    sceGxmShaderPatcherCreateFragmentProgram(GPatcher, FragId, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
        SCE_GXM_MULTISAMPLE_NONE, &BlendInfo, VertProg, &Prog);
    Map.emplace(Key, Prog);
    return Prog;
}

SceGxmVertexProgram* GetVertVariant(std::unordered_map<uint64_t, SceGxmVertexProgram*>& Map,
    SceGxmShaderPatcherId VertId, const SceGxmVertexAttribute* Attrs, unsigned int AttrCount,
    const SceGxmVertexStream* Streams, unsigned int StreamCount)
{
    uint64_t Key = HashBytes(Attrs, AttrCount * sizeof(SceGxmVertexAttribute)) ^
        (HashBytes(Streams, StreamCount * sizeof(SceGxmVertexStream)) * 0x9e3779b97f4a7c15ull);
    auto It = Map.find(Key);
    if (It != Map.end())
        return It->second;
    SceGxmVertexProgram* Prog = nullptr;
    sceGxmShaderPatcherCreateVertexProgram(GPatcher, VertId, Attrs, AttrCount, Streams, StreamCount, &Prog);
    Map.emplace(Key, Prog);
    return Prog;
}

// ---------------------------------------------------------------------------
// Hardware Shader Programs (Xbox vs.1.x / ps.1.x -> Cg -> SceGxm)
// ---------------------------------------------------------------------------
struct FHwProgram
{
    bool Valid = false;
    FCompiledProgram Vert, Frag;
    const SceGxmProgramParameter* C = nullptr;
    const SceGxmProgramParameter* Half = nullptr;
    const SceGxmProgramParameter* PixelC = nullptr;
    const SceGxmProgramParameter* TexScale = nullptr;
    const SceGxmProgramParameter* VertexTexScale = nullptr;
    const SceGxmProgramParameter* Bump = nullptr;
    const SceGxmProgramParameter* AlphaRef = nullptr;
    int InputReg[16] = {};
    unsigned Inputs = 0;
    int ConstCount = 96;
    std::string VertexText, PixelText, Macros;
    unsigned CubeStages = 0, ColorInputs = 0;
    std::unordered_map<unsigned, FHwProgram*> Variants;
    std::unordered_map<uint64_t, SceGxmVertexProgram*> VertVariants;
    std::unordered_map<uint32_t, SceGxmFragmentProgram*> FragVariants;
};

FHwProgram* BuildHwProgram(const char* vertexText, const char* pixelText, const char* macros, unsigned cubeStages, unsigned colorInputs, bool bAlphaTest, unsigned signedStages)
{
    std::string VertexSource, FragmentSource;
    unsigned Inputs = 0;
    const unsigned long long Start = sceKernelGetProcessTimeWide();
    if (!TranslateHardwareShaderCg(vertexText, pixelText, macros, cubeStages, colorInputs, bAlphaTest, signedStages, VertexSource, FragmentSource, Inputs))
    {
        VitaLog("VitaGxm: hardware shader not translated");
        return nullptr;
    }
    FHwProgram* P = new FHwProgram;
    for (int i = 0; i < 16; i++)
        P->InputReg[i] = -1;
    if (!CompileOrLoadCg(VertexSource, false, P->Vert) || !CompileOrLoadCg(FragmentSource, true, P->Frag))
    {
        delete P;
        return nullptr;
    }
    P->Valid = true;
    P->Inputs = Inputs;
    P->ConstCount = 0;
    for (size_t At = VertexSource.find("c["); At != std::string::npos; At = VertexSource.find("c[", At + 2))
    {
        if (At > 0 && (isalnum(static_cast<unsigned char>(VertexSource[At - 1])) || VertexSource[At - 1] == '_'))
            continue;
        const int Index = atoi(VertexSource.c_str() + At + 2);
        if (Index >= 0 && Index < 96 && VertexSource.compare(At, 6, "c[96],") != 0)
            P->ConstCount = std::max(P->ConstCount, Index + 1);
    }
    for (int i = 0; i < 16; i++)
    {
        if (!(Inputs & (1u << i)))
            continue;
        const SceGxmProgramParameter* Param = sceGxmProgramFindParameterByName(P->Vert.Program, ("a_i" + std::to_string(i)).c_str());
        P->InputReg[i] = Param ? static_cast<int>(sceGxmProgramParameterGetResourceIndex(Param)) : -1;
    }
    P->C = sceGxmProgramFindParameterByName(P->Vert.Program, "c");
    P->Half = sceGxmProgramFindParameterByName(P->Vert.Program, "u_half");
    P->VertexTexScale = sceGxmProgramFindParameterByName(P->Vert.Program, "u_vts");
    P->PixelC = sceGxmProgramFindParameterByName(P->Frag.Program, "u_c");
    P->TexScale = sceGxmProgramFindParameterByName(P->Frag.Program, "u_ts");
    P->Bump = sceGxmProgramFindParameterByName(P->Frag.Program, "u_bump");
    P->AlphaRef = sceGxmProgramFindParameterByName(P->Frag.Program, "u_aref");
    VitaLogCompile(sceKernelGetProcessTimeWide() - Start);
    return P;
}

int HwStride(const FHwProgram* P, int Given)
{
    int Stride = Given;
    for (int i = Given; i < 16; i++)
        if (P->Inputs & (1u << i))
            Stride = i + 1;
    return Stride;
}

// Constant zero/one vertex rows for unbound HW shader inputs
struct FConstRows
{
    FGpuAlloc Mem;
    int Rows = 0;
};
FConstRows GZeroRows, GOneRows;

void* ConstRowsPtr(FConstRows& R, int Rows, float W)
{
    if (R.Rows < Rows)
    {
        const int Count = std::max(std::max(Rows, R.Rows * 2), 1024);
        DeferFree(R.Mem);
        R.Mem = GpuAlloc(static_cast<size_t>(Count) * 16, 16, false);
        if (R.Mem.Ptr)
        {
            float* Out = static_cast<float*>(R.Mem.Ptr);
            memset(Out, 0, static_cast<size_t>(Count) * 16);
            for (int i = 0; i < Count; i++)
                Out[i * 4 + 3] = W;
            R.Rows = Count;
        }
    }
    return R.Mem.Ptr;
}

void MakeTargetStorage(FTarget* T, int Width, int Height)
{
    const float Scale = Width == ScreenWidth && Height == ScreenHeight ? RenderScale() : 1.f;
    // Match StoredSpan() exactly so the full [0, StoreW) x [0, StoreH) texture is rendered with zero right/top garbage
    const int StoreW = std::max(8, static_cast<int>(Width * Scale + 0.5f));
    const int StoreH = std::max(8, static_cast<int>(Height * Scale + 0.5f));

    if (T->RT)
        DeferDestroyTarget(T->RT);
    DeferFree(T->Color.Mem);
    DeferFree(T->DepthMem);

    const int ColorStride = static_cast<int>(AlignUp(StoreW, 64));
    const size_t ColorBytes = static_cast<size_t>(ColorStride) * AlignUp(StoreH, 8) * 4;
    // SCE_GXM_DEPTH_STENCIL_SURFACE_TILED uses 32x32 tiles: both stride AND height must be 32-aligned!
    const int DepthStride = static_cast<int>(AlignUp(StoreW, 32));
    const int DepthH = static_cast<int>(AlignUp(StoreH, 32));
    const size_t DepthBytes = static_cast<size_t>(DepthStride) * DepthH * 4;

    T->Color.Mem = GpuAlloc(ColorBytes, 64, true);
    T->DepthMem = GpuAlloc(DepthBytes, 64, true);
    if (!T->Color.Mem.Ptr || !T->DepthMem.Ptr)
    {
        VitaLog("ERROR: VitaGxm: out of GPU memory for render target %dx%d (stored %dx%d)", Width, Height, StoreW, StoreH);
        return;
    }
    memset(T->Color.Mem.Ptr, 0, ColorBytes);

    SceGxmRenderTargetParams Params = {};
    Params.flags = 0;
    Params.width = StoreW;
    Params.height = StoreH;
    Params.scenesPerFrame = MaxScenesPerTarget;
    Params.multisampleMode = SCE_GXM_MULTISAMPLE_NONE;
    Params.multisampleLocations = 0;
    Params.driverMemBlock = -1;
    const int Res = sceGxmCreateRenderTarget(&Params, &T->RT);
    if (Res < 0)
    {
        VitaLog("ERROR: VitaGxm: sceGxmCreateRenderTarget %dx%d failed (0x%08x)", StoreW, StoreH, Res);
        return;
    }

    sceGxmColorSurfaceInit(&T->ColorSurface, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
        SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, StoreW, StoreH, ColorStride, T->Color.Mem.Ptr);
    sceGxmDepthStencilSurfaceInit(&T->DepthSurface, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED,
        DepthStride, T->DepthMem.Ptr, nullptr);

    sceGxmTextureInitLinearStrided(&T->Color.Tex, T->Color.Mem.Ptr, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, StoreW, StoreH, ColorStride * 4);
    sceGxmTextureSetMagFilter(&T->Color.Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
    T->Color.LinearStrided = true;
    T->Color.WrapS = SCE_GXM_TEXTURE_ADDR_CLAMP;
    T->Color.WrapT = SCE_GXM_TEXTURE_ADDR_CLAMP;
    T->Color.Ready = true;
    T->Color.Width = Width;
    T->Color.Height = Height;
    T->Width = Width;
    T->Height = Height;
    T->Scale = Scale;
    T->StoreW = StoreW;
    T->StoreH = StoreH;

    const bool Listed = std::find(GScreenTargets.begin(), GScreenTargets.end(), T) != GScreenTargets.end();
    if (Scale != 1.f || (Width == ScreenWidth && Height == ScreenHeight))
    {
        if (!Listed)
            GScreenTargets.push_back(T);
    }
    else if (Listed)
        GScreenTargets.erase(std::find(GScreenTargets.begin(), GScreenTargets.end(), T));
}

} // namespace

// ---------------------------------------------------------------------------
// port::gfx::vgl Public Implementation (called by VitaGfxThread.cpp)
// ---------------------------------------------------------------------------
void port::gfx::vgl::Open(int width, int height)
{
    if (GOpen)
        return;
    VitaLog("VitaGxm: initializing native SceGxm backend (%dx%d requested)", width, height);
    shaderpack::Open();

    // Initialize vitashark / SceShaccCg runtime compiler (Vita3K + hardware compatible)
    shark_install_log_cb(SharkLogCallback);
    shark_set_warnings_level(SHARK_WARN_SILENT);
    const char* ShaccPath = "ur0:data/libshacccg.suprx";
    SceIoStat Stat;
    if (sceIoGetstat(ShaccPath, &Stat) < 0 && sceIoGetstat("ur0:data/external/libshacccg.suprx", &Stat) >= 0)
        ShaccPath = "ur0:data/external/libshacccg.suprx";
    if (shark_init_simple(ShaccPath) < 0)
        VitaLog("WARNING: VitaGxm: shark_init_simple(%s) failed; trying default path", ShaccPath);

    SceGxmInitializeParams InitParams = {};
    InitParams.flags = 0;
    InitParams.displayQueueMaxPendingCount = DisplayBuffers - 1;
    InitParams.displayQueueCallback = DisplayCallback;
    InitParams.displayQueueCallbackDataSize = sizeof(FDisplayData);
    InitParams.parameterBufferSize = SCE_GXM_DEFAULT_PARAMETER_BUFFER_SIZE;
    int Err = sceGxmInitialize(&InitParams);
    if (Err < 0)
    {
        VitaLog("ERROR: VitaGxm: sceGxmInitialize failed (0x%08x)", Err);
        return;
    }

    // Create GXM context (sized cleanly for real Vita's 93 MB free user RAM after the 256 MB heap)
    SceUID VdmUid, VertUid, FragUid, UsseUid;
    unsigned int FragUsseOffset = 0;
    void* HostMem = malloc(SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE);
    void* VdmRing = AllocGxmBlock("gxm_vdm", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 512 * 1024, 4096, SCE_GXM_MEMORY_ATTRIB_READ, &VdmUid);
    void* VertRing = AllocGxmBlock("gxm_vert", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 2 * 1024 * 1024, 4096, SCE_GXM_MEMORY_ATTRIB_READ, &VertUid);
    void* FragRing = AllocGxmBlock("gxm_frag", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 2 * 1024 * 1024, 4096, SCE_GXM_MEMORY_ATTRIB_READ, &FragUid);
    void* FragUsse = AllocUsseBlock("gxm_fusse", 1 * 1024 * 1024, true, &UsseUid, &FragUsseOffset);

    SceGxmContextParams CtxParams = {};
    CtxParams.hostMem = HostMem;
    CtxParams.hostMemSize = SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE;
    CtxParams.vdmRingBufferMem = VdmRing;
    CtxParams.vdmRingBufferMemSize = 512 * 1024;
    CtxParams.vertexRingBufferMem = VertRing;
    CtxParams.vertexRingBufferMemSize = 2 * 1024 * 1024;
    CtxParams.fragmentRingBufferMem = FragRing;
    CtxParams.fragmentRingBufferMemSize = 2 * 1024 * 1024;
    CtxParams.fragmentUsseRingBufferMem = FragUsse;
    CtxParams.fragmentUsseRingBufferMemSize = 1 * 1024 * 1024;
    CtxParams.fragmentUsseRingBufferOffset = FragUsseOffset;

    Err = sceGxmCreateContext(&CtxParams, &GContext);
    if (Err < 0)
    {
        VitaLog("ERROR: VitaGxm: sceGxmCreateContext failed (0x%08x)", Err);
        return;
    }

    // Create Shader Patcher
    SceUID PatchBufUid, PatchVUsseUid, PatchFUsseUid;
    unsigned int PatchVOff = 0, PatchFOff = 0;
    void* PatchBuf = AllocGxmBlock("gxm_pbuf", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 256 * 1024, 4096,
        SCE_GXM_MEMORY_ATTRIB_READ | SCE_GXM_MEMORY_ATTRIB_WRITE, &PatchBufUid);
    void* PatchVUsse = AllocUsseBlock("gxm_pvusse", 1 * 1024 * 1024, false, &PatchVUsseUid, &PatchVOff);
    void* PatchFUsse = AllocUsseBlock("gxm_pfusse", 2 * 1024 * 1024, true, &PatchFUsseUid, &PatchFOff);

    SceGxmShaderPatcherParams PatchParams = {};
    PatchParams.hostAllocCallback = PatcherHostAlloc;
    PatchParams.hostFreeCallback = PatcherHostFree;
    PatchParams.bufferMem = PatchBuf;
    PatchParams.bufferMemSize = 256 * 1024;
    PatchParams.vertexUsseMem = PatchVUsse;
    PatchParams.vertexUsseMemSize = 1 * 1024 * 1024;
    PatchParams.vertexUsseOffset = PatchVOff;
    PatchParams.fragmentUsseMem = PatchFUsse;
    PatchParams.fragmentUsseMemSize = 2 * 1024 * 1024;
    PatchParams.fragmentUsseOffset = PatchFOff;

    Err = sceGxmShaderPatcherCreate(&PatchParams, &GPatcher);
    if (Err < 0)
    {
        VitaLog("ERROR: VitaGxm: sceGxmShaderPatcherCreate failed (0x%08x)", Err);
        return;
    }

    // Allocate per-frame transient scratch buffers FIRST so they never fail on real Vita
    for (int i = 0; i < DisplayBuffers; i++)
    {
        SceUID Uid;
        GScratchBase[i] = static_cast<uint8_t*>(AllocGxmBlock("gxm_scratch", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE,
            ScratchFrameBytes, 4096, SCE_GXM_MEMORY_ATTRIB_READ | SCE_GXM_MEMORY_ATTRIB_WRITE, &Uid));
        if (!GScratchBase[i])
            VitaLog("ERROR: VitaGxm: scratch buffer %d alloc failed (%u KB)", i, static_cast<unsigned>(ScratchFrameBytes / 1024));
    }

    // Allocate CDRAM + LPDDR pools (leaving 20 MB user RAM free for GXM render targets & OS)
    SceKernelFreeMemorySizeInfo FreeInfo;
    FreeInfo.size = sizeof(FreeInfo);
    sceKernelGetFreeMemorySize(&FreeInfo);
    const size_t VramTarget = FreeInfo.size_cdram > 8 * 1024 * 1024 ? FreeInfo.size_cdram - 4 * 1024 * 1024 : 64 * 1024 * 1024;
    const size_t RamTarget = FreeInfo.size_user > 28 * 1024 * 1024 ? std::min<size_t>(FreeInfo.size_user - 20 * 1024 * 1024, 64 * 1024 * 1024) : 16 * 1024 * 1024;
    if (!GVramPool.Init("gxm_vram_pool", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, VramTarget, 256 * 1024))
        VitaLog("WARNING: VitaGxm: CDRAM pool init failed (%u KB requested)", static_cast<unsigned>(VramTarget / 1024));
    if (!GRamPool.Init("gxm_ram_pool", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, RamTarget, 4096))
        VitaLog("ERROR: VitaGxm: RAM pool init failed (%u KB requested)", static_cast<unsigned>(RamTarget / 1024));

    // Pre-filled 16-bit linear index buffer
    GLinearIndicesAlloc = GpuAlloc(65536 * sizeof(uint16_t), 16, false);
    GLinearIndices = static_cast<uint16_t*>(GLinearIndicesAlloc.Ptr);
    for (int i = 0; i < 65536; i++)
        GLinearIndices[i] = static_cast<uint16_t>(i);

    // Screen RenderTarget + Swapchain
    SceGxmRenderTargetParams RtParams = {};
    RtParams.width = ScreenWidth;
    RtParams.height = ScreenHeight;
    RtParams.scenesPerFrame = MaxScenesPerTarget;
    RtParams.multisampleMode = SCE_GXM_MULTISAMPLE_NONE;
    RtParams.driverMemBlock = -1;
    Err = sceGxmCreateRenderTarget(&RtParams, &GScreenRT);
    if (Err < 0)
    {
        VitaLog("ERROR: VitaGxm: screen sceGxmCreateRenderTarget failed (0x%08x)", Err);
        return;
    }

    for (int i = 0; i < DisplayBuffers; i++)
    {
        GDisplayColorAlloc[i] = GpuAlloc(ScreenWidth * ScreenHeight * 4, 64, true);
        sceGxmColorSurfaceInit(&GDisplaySurface[i], SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
            SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, ScreenWidth, ScreenHeight, ScreenWidth, GDisplayColorAlloc[i].Ptr);
        sceGxmSyncObjectCreate(&GDisplaySync[i]);
    }
    GScreenDepthAlloc = GpuAlloc(ScreenWidth * ScreenHeight * 4, 64, true);
    sceGxmDepthStencilSurfaceInit(&GScreenDepth, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED,
        ScreenWidth, GScreenDepthAlloc.Ptr, nullptr);

    InitClearPipeline();
    GOpen = true;
    VitaLog("VitaGxm: native SceGxm ready (CDRAM pool %u KB, RAM pool %u KB)",
        static_cast<unsigned>(GVramPool.Total() / 1024), static_cast<unsigned>(GRamPool.Total() / 1024));
}

void port::gfx::vgl::SetVSync(bool vsync) { GVSync = vsync; }

bool port::gfx::vgl::PrebuildPending() { return false; }
void port::gfx::vgl::PrebuildOne() {}

void port::gfx::vgl::UpdateDynamicScale(unsigned long long WaitedUs)
{
    if (GFixedScale)
        return;
    static double AverageMs = 0.0;
    static unsigned long long LastChange = 0, CalmSince = 0;
    static unsigned Frames = 0;
    const unsigned long long Now = sceKernelGetProcessTimeWide();
    AverageMs = AverageMs * 0.9 + WaitedUs / 1000.0 * 0.1;
    Frames++;
    if (AverageMs > 0.75)
        CalmSince = Now;
    if (Frames < 20 || Now - LastChange < 4000000)
        return;
    const float Current = GWantedScale.load();
    float Next = Current;
    if (AverageMs > 6.0 && Current > MinScale)
        Next = std::max(MinScale, Current - (AverageMs > 12.0 ? 2.f : 1.f) * ScaleStep);
    else if (Now - CalmSince > 10000000 && Current < MaxScale && Now - LastChange > 10000000)
        Next = std::min(MaxScale, Current + ScaleStep);
    if (Next == Current)
        return;
    GWantedScale = Next;
    LastChange = Now;
    CalmSince = Now;
    Frames = 0;
}

float port::gfx::vgl::CurrentScale() { return GAppliedScale; }

bool GLoadBoosted = true;
unsigned GFramesSinceBoost = 0;

void port::gfx::vgl::PrepareFrame()
{
    GFramesBegun++;
    if (GLoadBoosted && ++GFramesSinceBoost >= 5)
    {
        GLoadBoosted = false;
        scePowerSetArmClockFrequency(333);
        scePowerSetBusClockFrequency(166);
        scePowerSetGpuClockFrequency(166);
        scePowerSetGpuXbarClockFrequency(166);
    }
    static unsigned long long NextLine = 0;
    const unsigned long long Now = sceKernelGetProcessTimeWide();
    if (Now > NextLine)
    {
        NextLine = Now + 10000000ull;
        VitaLog("VitaGxm: pool free: cdram %u KB, ram %u KB; scale %.4f; programs %u",
            static_cast<unsigned>(GVramPool.FreeBytes() / 1024), static_cast<unsigned>(GRamPool.FreeBytes() / 1024),
            GAppliedScale, static_cast<unsigned>(GPrograms.size()));
    }
    const float Wanted = GWantedScale.load();
    if (Wanted != GAppliedScale && !GFixedScale && GVramPool.FreeBytes() > 12 * 1024 * 1024)
    {
        CloseScene();
        GAppliedScale = Wanted;
        for (FTarget* T : GScreenTargets)
            MakeTargetStorage(T, T->Width, T->Height);
    }
}

void port::gfx::vgl::StartTimedFrame() {}

void port::gfx::vgl::BeginFrame(int depthMode)
{
    GDrawSerial++;
    CloseScene();
    GCurrentTarget = nullptr;
    GScreenDrawn = false;
    GNextDepthMode = depthMode < 0 ? 3 : depthMode;
    SetViewport(0, 0, ScreenWidth, ScreenHeight);
}

void port::gfx::vgl::SetViewport(int x, int y, int width, int height)
{
    GViewportX = x;
    GViewportY = y;
    GViewportW = width;
    GViewportH = height;
}

void port::gfx::vgl::Clear(bool color, float r, float g, float b, float a, bool depth, float z, bool stencil, unsigned stencilValue)
{
    if (!GOpen || (!color && !depth && !stencil))
        return;
    FPendingClear C{color, depth, stencil, r, g, b, a, z, stencilValue & 0xff, GViewportX, GViewportY, GViewportW, GViewportH};
    if (stencil && !GCurrentTarget)
        GWindowStencil = stencilValue & 0xff;
    if (!GCurrentTarget && !GScreenDrawn)
        GScreenClears.push_back(C);
    else
        ExecuteClear(C);
}

void* port::gfx::vgl::NewTexture(Format format, int mips, bool cube)
{
    FTexture* T = new FTexture;
    T->Fmt = format;
    T->Mips = cube ? 1 : std::max(1, mips);
    T->Cube = cube;
    return T;
}

void port::gfx::vgl::InitTexture(void*) {}

size_t port::gfx::vgl::UploadBytes(void* texture, int width, int height, int bytesPerRow)
{
    const FTexture* T = static_cast<const FTexture*>(texture);
    if (IsCompressed(T->Fmt))
        return static_cast<size_t>(bytesPerRow) * ((height + 3) / 4);
    if (height <= 0)
        return 0;
    const int Row = width * (T->Fmt == Format::V8U8 ? 2 : 4);
    return static_cast<size_t>(bytesPerRow) * (height - 1) + Row;
}

void port::gfx::vgl::UploadTexture(void* texture, int mip, int width, int height, const void* data, int bytesPerRow)
{
    FTexture* T = static_cast<FTexture*>(texture);
    if (!T || !data || width <= 0 || height <= 0)
        return;

    if (IsCompressed(T->Fmt))
    {
        if (mip == 0)
        {
            DeferFree(T->Mem);
            T->Width = width;
            T->Height = height;
            const size_t Total = MipChainBytes(T->Fmt, width, height, T->Mips);
            T->Mem = GpuAlloc(Total, 16, true);
            if (!T->Mem.Ptr)
                return;
            const bool IsPot = (width & (width - 1)) == 0 && (height & (height - 1)) == 0;
            const int InitRes = IsPot
                ? sceGxmTextureInitSwizzled(&T->Tex, T->Mem.Ptr, ToGxmFormat(T->Fmt), width, height, T->Mips)
                : sceGxmTextureInitSwizzledArbitrary(&T->Tex, T->Mem.Ptr, ToGxmFormat(T->Fmt), width, height, T->Mips);
            if (InitRes < 0)
                VitaLog("ERROR: VitaGxm: compressed texture init %dx%d mips %d failed (0x%08x)", width, height, T->Mips, InitRes);
            sceGxmTextureSetMagFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMinFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMipFilter(&T->Tex, T->Mips > 1 ? SCE_GXM_TEXTURE_MIP_FILTER_ENABLED : SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
            T->LinearStrided = false;
            T->WrapS = SCE_GXM_TEXTURE_ADDR_CLAMP;
            T->WrapT = SCE_GXM_TEXTURE_ADDR_CLAMP;
            T->Ready = true;
        }
        if (!T->Mem.Ptr || mip >= T->Mips)
            return;
        const size_t Off = MipOffset(T->Fmt, T->Width, T->Height, mip);
        const int BW = std::max(1, (width + 3) / 4);
        const int BH = std::max(1, (height + 3) / 4);
        const int BlockBytes = T->Fmt == Format::DXT1 ? 8 : 16;
        SwizzleBlocks(static_cast<uint8_t*>(T->Mem.Ptr) + Off, static_cast<const uint8_t*>(data), BW, BH, bytesPerRow, BlockBytes);
        return;
    }

    // Uncompressed formats (BGRA8 native ARGB, V8U8 expanded to S8S8S8S8 with A=1.0, RGBA8Snorm native S8S8S8S8).
    // Power-of-two textures use sceGxmTextureInitLinear (row-major, zero CPU swizzle, supports hardware REPEAT on SGX543);
    // non-power-of-two textures (UI icons, odd-size movies) use LinearStrided (clamped).
    if (mip > 0)
        return;
    const bool IsPot = (width & (width - 1)) == 0 && (height & (height - 1)) == 0 && width >= 8 && height >= 8;
    const uint8_t* Src = static_cast<const uint8_t*>(data);
    const int DstBpp = 4;
    const int StridePx = static_cast<int>(AlignUp(width, 8));
    const size_t StrideBytes = static_cast<size_t>(StridePx) * DstBpp;
    const size_t Total = StrideBytes * height;
    if (!T->Mem.Ptr || T->Width != width || T->Height != height)
    {
        DeferFree(T->Mem);
        T->Width = width;
        T->Height = height;
        T->Mem = GpuAlloc(Total, 16, true);
        if (!T->Mem.Ptr)
            return;
        int InitRes = 0;
        if (IsPot)
        {
            InitRes = sceGxmTextureInitLinear(&T->Tex, T->Mem.Ptr, ToGxmFormat(T->Fmt), width, height, 1);
            sceGxmTextureSetMagFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMinFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMipFilter(&T->Tex, SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
            T->LinearStrided = false;
        }
        else
        {
            InitRes = sceGxmTextureInitLinearStrided(&T->Tex, T->Mem.Ptr, ToGxmFormat(T->Fmt), width, height, static_cast<unsigned int>(StrideBytes));
            sceGxmTextureSetMagFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
            T->LinearStrided = true;
        }
        if (InitRes < 0)
            VitaLog("ERROR: VitaGxm: uncompressed texture init %dx%d pot=%d failed (0x%08x)", width, height, IsPot ? 1 : 0, InitRes);
        T->WrapS = SCE_GXM_TEXTURE_ADDR_CLAMP;
        T->WrapT = SCE_GXM_TEXTURE_ADDR_CLAMP;
        T->Ready = true;
    }
    uint8_t* Dst = static_cast<uint8_t*>(T->Mem.Ptr);
    if (T->Fmt == Format::V8U8)
    {
        for (int y = 0; y < height; y++)
        {
            const uint8_t* Row = Src + static_cast<size_t>(y) * bytesPerRow;
            uint8_t* Out = Dst + static_cast<size_t>(y) * StrideBytes;
            for (int x = 0; x < width; x++)
            {
                Out[x * 4 + 0] = Row[x * 2 + 0] ^ 0x80;
                Out[x * 4 + 1] = Row[x * 2 + 1] ^ 0x80;
                Out[x * 4 + 2] = 0x80;
                Out[x * 4 + 3] = 0xff;
            }
        }
    }
    else if (T->Fmt == Format::RGBA8Snorm)
    {
        for (int y = 0; y < height; y++)
        {
            const uint8_t* Row = Src + static_cast<size_t>(y) * bytesPerRow;
            uint8_t* Out = Dst + static_cast<size_t>(y) * StrideBytes;
            for (int x = 0; x < width * 4; x++)
                Out[x] = Row[x] ^ 0x80;
        }
    }
    else
    {
        const size_t CopyRow = static_cast<size_t>(width) * 4;
        if (StrideBytes == CopyRow && static_cast<size_t>(bytesPerRow) == CopyRow)
            memcpy(Dst, Src, Total);
        else
            for (int y = 0; y < height; y++)
                memcpy(Dst + y * StrideBytes, Src + y * bytesPerRow, CopyRow);
    }
}

void port::gfx::vgl::UploadCubeFace(void* texture, int face, int size, const void* data, int bytesPerRow)
{
    FTexture* T = static_cast<FTexture*>(texture);
    if (!T || !data || size <= 0 || face < 0 || face >= 6)
        return;
    const bool Comp = IsCompressed(T->Fmt);
    const int BlockBytes = T->Fmt == Format::DXT1 ? 8 : (Comp ? 16 : (T->Fmt == Format::V8U8 ? 2 : 4));
    const int Dim = Comp ? std::max(1, (size + 3) / 4) : size;
    const size_t FaceBytes = AlignUp(static_cast<size_t>(Dim) * Dim * BlockBytes, 16);
    if (!T->Mem.Ptr || T->Width != size)
    {
        DeferFree(T->Mem);
        T->Width = T->Height = size;
        T->Mem = GpuAlloc(FaceBytes * 6, 16, true);
        if (!T->Mem.Ptr)
            return;
        sceGxmTextureInitCube(&T->Tex, T->Mem.Ptr, ToGxmFormat(T->Fmt), size, size, 1);
        sceGxmTextureSetMagFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
        sceGxmTextureSetMinFilter(&T->Tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
        sceGxmTextureSetMipFilter(&T->Tex, SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
        T->LinearStrided = false;
        T->WrapS = SCE_GXM_TEXTURE_ADDR_CLAMP;
        T->WrapT = SCE_GXM_TEXTURE_ADDR_CLAMP;
        T->Ready = true;
    }
    SwizzleBlocks(static_cast<uint8_t*>(T->Mem.Ptr) + face * FaceBytes, static_cast<const uint8_t*>(data), Dim, Dim, bytesPerRow, BlockBytes);
}

void port::gfx::vgl::DestroyTexture(void* texture)
{
    FTexture* T = static_cast<FTexture*>(texture);
    if (!T)
        return;
    DeferFree(T->Mem);
    delete T;
}

void* port::gfx::vgl::NewBuffer(int bytes)
{
    FBuffer* B = new FBuffer;
    B->Bytes = bytes;
    return B;
}

void port::gfx::vgl::InitBuffer(void* buffer, const void* data)
{
    FBuffer* B = static_cast<FBuffer*>(buffer);
    if (!B || B->Bytes <= 0)
        return;
    // prefer CDRAM (~62 MB free, faster GPU fetch, automatic fallback to GRamPool) so large static mesh batches don't exhaust the 28 MB RAM pool
    B->Mem = GpuAlloc(B->Bytes, 16, true);
    if (B->Mem.Ptr && data)
        memcpy(B->Mem.Ptr, data, B->Bytes);
}

int port::gfx::vgl::BufferBytes(void* buffer) { return static_cast<FBuffer*>(buffer)->Bytes; }

bool port::gfx::vgl::TakeNarrowCheck(void* buffer)
{
    FBuffer* B = static_cast<FBuffer*>(buffer);
    if (B->NarrowChecked)
        return false;
    B->NarrowChecked = true;
    return true;
}

void port::gfx::vgl::InitNarrow(void* buffer, const uint16_t* indices, int count)
{
    FBuffer* B = static_cast<FBuffer*>(buffer);
    if (!B || count <= 0)
        return;
    B->NarrowMem = GpuAlloc(static_cast<size_t>(count) * 2, 16, false);
    if (B->NarrowMem.Ptr && indices)
    {
        memcpy(B->NarrowMem.Ptr, indices, static_cast<size_t>(count) * 2);
        B->NarrowCount = count;
    }
}

void port::gfx::vgl::DestroyBuffer(void* buffer)
{
    FBuffer* B = static_cast<FBuffer*>(buffer);
    if (!B)
        return;
    DeferFree(B->Mem);
    DeferFree(B->NarrowMem);
    delete B;
}

void* port::gfx::vgl::NewRenderTarget() { return new FTarget; }

void port::gfx::vgl::InitRenderTarget(void* target, int width, int height)
{
    GTargetCount++;
    MakeTargetStorage(static_cast<FTarget*>(target), width, height);
}

void port::gfx::vgl::ResizeRenderTarget(void* target, int width, int height)
{
    MakeTargetStorage(static_cast<FTarget*>(target), width, height);
}

void port::gfx::vgl::DestroyRenderTarget(void* target)
{
    FTarget* T = static_cast<FTarget*>(target);
    if (!T)
        return;
    if (T == GCurrentTarget)
    {
        CloseScene();
        GCurrentTarget = nullptr;
    }
    const auto It = std::find(GScreenTargets.begin(), GScreenTargets.end(), T);
    if (It != GScreenTargets.end())
        GScreenTargets.erase(It);
    DeferDestroyTarget(T->RT);
    DeferFree(T->Color.Mem);
    DeferFree(T->DepthMem);
    GTargetCount--;
    delete T;
}

void port::gfx::vgl::SetRenderTarget(void* target, int depthMode)
{
    FTarget* T = static_cast<FTarget*>(target);
    if (T == GCurrentTarget)
        return;
    CloseScene();
    GDrawSerial++;
    GCurrentTarget = T;
    VitaLogTargetSwitch(T == nullptr);
    if (!T)
        GScreenDrawn = false;
    GNextDepthMode = depthMode < 0 ? 3 : depthMode;
    SetViewport(0, 0, TargetWidth(), TargetHeight());
    if (T && T->Width == ScreenWidth && T->Height == ScreenHeight)
        Clear(false, 0.f, 0.f, 0.f, 0.f, false, 1.f, true, GWindowStencil);
}

bool port::gfx::vgl::TargetSize(void* target, int& width, int& height)
{
    const FTarget* T = static_cast<const FTarget*>(target);
    width = T ? T->Width : ScreenWidth;
    height = T ? T->Height : ScreenHeight;
    return width > 0 && height > 0;
}

bool port::gfx::vgl::DepthModesAllowed()
{
    static const bool bKeep = [] { FILE* F = fopen("ux0:data/deltasquad/depthkeep", "rb"); if (F) fclose(F); return F != nullptr; }();
    return !bKeep;
}

void* port::gfx::vgl::RenderTargetColor(void* target)
{
    return target ? &static_cast<FTarget*>(target)->Color : nullptr;
}

void* port::gfx::vgl::CreateHwProgram(const char* vertexText, const char* pixelText, const char* macros, unsigned cubeStages, unsigned colorInputs)
{
    FHwProgram* P = BuildHwProgram(vertexText, pixelText, macros, cubeStages, colorInputs, false, 0);
    if (P)
    {
        P->VertexText = vertexText;
        P->PixelText = pixelText;
        P->Macros = macros ? macros : "";
        P->CubeStages = cubeStages;
        P->ColorInputs = colorInputs;
    }
    return P;
}

int port::gfx::vgl::HwRowWidth(void* program, int given)
{
    return program ? HwStride(static_cast<const FHwProgram*>(program), given) : given;
}

int port::gfx::vgl::HwConstCount(void* program)
{
    return program ? static_cast<const FHwProgram*>(program)->ConstCount : 96;
}

int port::gfx::vgl::HwProgramInputCount(void* program)
{
    return program ? HwStride(static_cast<const FHwProgram*>(program), 0) : 0;
}

namespace {

void DrawIndexedOrArrays(Prim prim, int vertexCount, int firstVertex, const uint32_t* indices, int indexCount, void* keptIndices16)
{
    const SceGxmPrimitiveType Mode = PrimMode(prim);
    if (keptIndices16)
    {
        FBuffer* B = static_cast<FBuffer*>(keptIndices16);
        if (B->Mem.Ptr)
            sceGxmDraw(GContext, Mode, SCE_GXM_INDEX_FORMAT_U16, B->Mem.Ptr, indexCount);
        return;
    }
    if (indices && indexCount > 0)
    {
        if (vertexCount <= 0xffff)
        {
            uint16_t* Out = static_cast<uint16_t*>(ScratchAlloc(static_cast<size_t>(indexCount) * 2, 4));
            for (int i = 0; i < indexCount; i++)
                Out[i] = static_cast<uint16_t>(indices[i]);
            sceGxmDraw(GContext, Mode, SCE_GXM_INDEX_FORMAT_U16, Out, indexCount);
        }
        else
        {
            uint32_t* Out = static_cast<uint32_t*>(ScratchAlloc(static_cast<size_t>(indexCount) * 4, 4));
            memcpy(Out, indices, static_cast<size_t>(indexCount) * 4);
            sceGxmDraw(GContext, Mode, SCE_GXM_INDEX_FORMAT_U32, Out, indexCount);
        }
        return;
    }
    if (firstVertex + vertexCount <= 65536 && GLinearIndices)
    {
        sceGxmDraw(GContext, Mode, SCE_GXM_INDEX_FORMAT_U16, GLinearIndices + firstVertex, vertexCount);
    }
    else
    {
        uint32_t* Out = static_cast<uint32_t*>(ScratchAlloc(static_cast<size_t>(vertexCount) * 4, 4));
        for (int i = 0; i < vertexCount; i++)
            Out[i] = static_cast<uint32_t>(firstVertex + i);
        sceGxmDraw(GContext, Mode, SCE_GXM_INDEX_FORMAT_U32, Out, vertexCount);
    }
}

FHwProgram* PrepareHwDraw(const HwDrawState& state)
{
    FHwProgram* Base = static_cast<FHwProgram*>(state.Program);
    if (!Base || !Base->Valid)
        return nullptr;
    unsigned SignedStages = 0;
    for (int i = 0; i < 4; i++)
    {
        FTexture* T = static_cast<FTexture*>(state.Textures[i]);
        if (T && (T->Fmt == Format::V8U8 || T->Fmt == Format::RGBA8Snorm))
            SignedStages |= 1u << i;
    }
    const bool bAlphaTest = state.Base.AlphaRef >= 0.f;
    const unsigned VariantKey = (bAlphaTest ? 16u : 0u) | SignedStages;
    FHwProgram* P = Base;
    if (VariantKey != 0)
    {
        auto It = Base->Variants.find(VariantKey);
        if (It == Base->Variants.end())
        {
            FHwProgram* Variant = BuildHwProgram(Base->VertexText.c_str(), Base->PixelText.c_str(), Base->Macros.c_str(),
                Base->CubeStages, Base->ColorInputs, bAlphaTest, SignedStages);
            It = Base->Variants.emplace(VariantKey, Variant).first;
        }
        if (It->second && It->second->Valid)
            P = It->second;
    }
    if (!GCurrentTarget && !GScreenDrawn)
        FlushScreenClears();
    EnsureScene();
    ApplyDepthStencil(state.Base);
    ApplyRaster(state.Base.Cull);

    SceGxmBlendInfo BlendInfo = {};
    BlendInfo.colorMask = SCE_GXM_COLOR_MASK_ALL;
    if (state.BlendEnable)
    {
        BlendInfo.colorFunc = BlendInfo.alphaFunc = SCE_GXM_BLEND_FUNC_ADD;
        BlendInfo.colorSrc = BlendInfo.alphaSrc = HwBlendFactor(state.SrcBlend);
        BlendInfo.colorDst = BlendInfo.alphaDst = HwBlendFactor(state.DestBlend);
    }
    else
    {
        BlendInfo.colorFunc = BlendInfo.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
    }
    SceGxmFragmentProgram* FragProg = GetFragVariant(P->FragVariants, P->Frag.PatcherId, P->Vert.Program, BlendInfo);
    if (!FragProg)
        return nullptr;
    sceGxmSetFragmentProgram(GContext, FragProg);
    GPortProgramBinds++;

    float TexScale[16];
    for (int i = 0; i < 4; i++)
    {
        const bool Cube = (state.CubeStages & (1u << i)) != 0;
        FTexture* T = static_cast<FTexture*>(state.Textures[i]);
        BindGxmTexture(i, T, state.ClampU[i], state.ClampV[i], Cube);
        const bool Linear = state.Linear[i] && T && T->Width > 0 && T->Height > 0;
        TexScale[i * 4 + 0] = Linear ? 1.f / static_cast<float>(T->Width) : 1.f;
        TexScale[i * 4 + 1] = Linear ? 1.f / static_cast<float>(T->Height) : 1.f;
        TexScale[i * 4 + 2] = TexScale[i * 4 + 3] = 1.f;
    }

    void* FBuf = nullptr;
    if (sceGxmReserveFragmentDefaultUniformBuffer(GContext, &FBuf) == 0)
    {
        SetUniformF(FBuf, P->PixelC, state.PixelConstants, 32);
        SetUniformF(FBuf, P->Bump, state.BumpScale, 4);
        SetUniformF(FBuf, P->AlphaRef, &state.Base.AlphaRef, 1);
        SetUniformF(FBuf, P->TexScale, TexScale, 16);
    }
    return P;
}

void UploadHwVertexUniforms(FHwProgram* P, const HwDrawState& state, bool bByteColorOrder)
{
    float TexScale[16];
    for (int i = 0; i < 4; i++)
    {
        FTexture* T = static_cast<FTexture*>(state.Textures[i]);
        const bool Linear = state.Linear[i] && T && T->Width > 0 && T->Height > 0;
        TexScale[i * 4 + 0] = Linear ? 1.f / static_cast<float>(T->Width) : 1.f;
        TexScale[i * 4 + 1] = Linear ? 1.f / static_cast<float>(T->Height) : 1.f;
        TexScale[i * 4 + 2] = TexScale[i * 4 + 3] = 1.f;
    }
    void* VBuf = nullptr;
    if (sceGxmReserveVertexDefaultUniformBuffer(GContext, &VBuf) == 0)
    {
        if (P->C && P->ConstCount > 0)
            SetUniformF(VBuf, P->C, state.VertexConstants, static_cast<unsigned int>(P->ConstCount * 4));
        const float ViewScale = GCurrentTarget ? GCurrentTarget->Scale : 1.f;
        const float Half[4] = {1.f / (GViewportW * ViewScale), 1.f / (GViewportH * ViewScale), 1.f, bByteColorOrder ? 1.f : 0.f};
        SetUniformF(VBuf, P->Half, Half, 4);
        SetUniformF(VBuf, P->VertexTexScale, TexScale, 16);
    }
}

} // namespace

void port::gfx::vgl::DrawHw(const HwDrawState& state, Prim prim, const float* inputs, int vertexCount, int inputsPerVertex,
    const uint32_t* indices, int indexCount, void* keptInputs, void* keptIndices16)
{
    if (!GOpen || vertexCount <= 0 || !state.Program)
        return;
    GDrawSerial++;
    FHwProgram* P = PrepareHwDraw(state);
    if (!P)
        return;

    const int Stride = HwStride(P, inputsPerVertex);
    void* StreamPtr = nullptr;
    if (keptInputs && Stride == inputsPerVertex)
    {
        StreamPtr = static_cast<FBuffer*>(keptInputs)->Mem.Ptr;
    }
    else
    {
        const size_t Bytes = static_cast<size_t>(vertexCount) * Stride * 16;
        StreamPtr = ScratchAlloc(Bytes, 16);
        if (Stride == inputsPerVertex)
            memcpy(StreamPtr, inputs, Bytes);
        else
        {
            memset(StreamPtr, 0, Bytes);
            for (int v = 0; v < vertexCount; v++)
                memcpy(static_cast<uint8_t*>(StreamPtr) + static_cast<size_t>(v) * Stride * 16,
                    inputs + static_cast<size_t>(v) * inputsPerVertex * 4, inputsPerVertex * 16);
        }
        GPortVertexBytes += Bytes;
    }

    SceGxmVertexAttribute Attrs[16];
    unsigned int AttrCount = 0;
    for (int i = 0; i < 16; i++)
    {
        if (P->InputReg[i] < 0)
            continue;
        SceGxmVertexAttribute& A = Attrs[AttrCount++];
        A.streamIndex = 0;
        A.offset = static_cast<unsigned short>(i * 16);
        A.format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
        A.componentCount = 4;
        A.regIndex = static_cast<unsigned short>(P->InputReg[i]);
    }
    SceGxmVertexStream Stream = {};
    Stream.stride = static_cast<unsigned short>(Stride * 16);
    Stream.indexSource = (!keptIndices16 && indices && vertexCount > 0xffff) ? SCE_GXM_INDEX_SOURCE_INDEX_32BIT : SCE_GXM_INDEX_SOURCE_INDEX_16BIT;

    SceGxmVertexProgram* VertProg = GetVertVariant(P->VertVariants, P->Vert.PatcherId, Attrs, AttrCount, &Stream, 1);
    if (!VertProg)
        return;
    sceGxmSetVertexProgram(GContext, VertProg);
    UploadHwVertexUniforms(P, state, false);
    sceGxmSetVertexStream(GContext, 0, StreamPtr);
    DrawIndexedOrArrays(prim, vertexCount, 0, indices, indexCount, keptIndices16);
}

void port::gfx::vgl::DrawHwStreams(const HwDrawState& state, Prim prim, const Stream* streams, int numStreams, const HwInput* inputs, int numInputs,
    int firstVertex, int vertexCount, const uint32_t* indices, int indexCount, void* keptIndices16)
{
    if (!GOpen || vertexCount <= 0 || !state.Program)
        return;
    GDrawSerial++;
    FHwProgram* P = PrepareHwDraw(state);
    if (!P)
        return;

    const bool Index32 = !keptIndices16 && indices && vertexCount > 0xffff;
    const SceGxmIndexSource IdxSrc = Index32 ? SCE_GXM_INDEX_SOURCE_INDEX_32BIT : SCE_GXM_INDEX_SOURCE_INDEX_16BIT;

    void* StreamPtrs[MaxStreams + 2] = {};
    SceGxmVertexStream GxmStreams[MaxStreams + 2] = {};
    int UsedStreams = std::min(numStreams, MaxStreams);
    for (int i = 0; i < UsedStreams; i++)
    {
        const Stream& From = streams[i];
        GxmStreams[i].stride = static_cast<unsigned short>(From.Stride);
        GxmStreams[i].indexSource = IdxSrc;
        if (From.Buffer)
        {
            uint8_t* Base = static_cast<uint8_t*>(static_cast<FBuffer*>(From.Buffer)->Mem.Ptr);
            StreamPtrs[i] = Base ? Base + static_cast<size_t>(firstVertex) * From.Stride : nullptr;
        }
        else if (From.Data && From.Stride > 0)
        {
            const size_t Bytes = static_cast<size_t>(vertexCount) * From.Stride;
            void* Copy = ScratchAlloc(Bytes, 16);
            memcpy(Copy, static_cast<const uint8_t*>(From.Data) + static_cast<size_t>(firstVertex) * From.Stride, Bytes);
            StreamPtrs[i] = Copy;
            GPortVertexBytes += Bytes;
        }
    }

    int ZeroStream = -1, OneStream = -1;
    SceGxmVertexAttribute Attrs[16];
    unsigned int AttrCount = 0;
    for (int i = 0; i < 16; i++)
    {
        if (P->InputReg[i] < 0)
            continue;
        SceGxmVertexAttribute& A = Attrs[AttrCount++];
        A.regIndex = static_cast<unsigned short>(P->InputReg[i]);
        const HwInput* In = i < numInputs ? &inputs[i] : nullptr;
        if (In && In->Components > 0 && In->Stream < UsedStreams && StreamPtrs[In->Stream])
        {
            A.streamIndex = static_cast<unsigned short>(In->Stream);
            A.offset = static_cast<unsigned short>(In->Offset);
            A.format = In->Bytes ? SCE_GXM_ATTRIBUTE_FORMAT_U8N : SCE_GXM_ATTRIBUTE_FORMAT_F32;
            A.componentCount = In->Bytes ? 4 : static_cast<unsigned char>(In->Components);
        }
        else
        {
            const bool One = In && In->Constant[3] != 0.f;
            int& Slot = One ? OneStream : ZeroStream;
            if (Slot < 0)
            {
                Slot = UsedStreams++;
                GxmStreams[Slot].stride = 16;
                GxmStreams[Slot].indexSource = IdxSrc;
                StreamPtrs[Slot] = ConstRowsPtr(One ? GOneRows : GZeroRows, vertexCount, One ? 1.f : 0.f);
            }
            A.streamIndex = static_cast<unsigned short>(Slot);
            A.offset = 0;
            A.format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
            A.componentCount = 4;
        }
    }

    SceGxmVertexProgram* VertProg = GetVertVariant(P->VertVariants, P->Vert.PatcherId, Attrs, AttrCount, GxmStreams, UsedStreams);
    if (!VertProg)
        return;
    sceGxmSetVertexProgram(GContext, VertProg);
    UploadHwVertexUniforms(P, state, true);
    for (int i = 0; i < UsedStreams; i++)
        if (StreamPtrs[i])
            sceGxmSetVertexStream(GContext, i, StreamPtrs[i]);
    DrawIndexedOrArrays(prim, vertexCount, 0, indices, indexCount, keptIndices16);
}

void port::gfx::vgl::Draw(const DrawState& state, const Geometry& geometry)
{
    const int Count = geometry.IndexData ? geometry.IndexCount : geometry.VertexCount;
    if (!GOpen || Count <= 0)
        return;
    GDrawSerial++;
    if (!GCurrentTarget && !GScreenDrawn)
        FlushScreenClears();
    EnsureScene();

    const FVertexFeatures F = VertexFeatures(state, geometry);
    FGxmProgram& P = ProgramFor(state, F);
    if (!P.Valid)
        return;

    ApplyDepthStencil(state);
    ApplyRaster(state.Cull);

    const SceGxmBlendInfo BlendInfo = MakeBlendInfo(state.BlendMode);
    SceGxmFragmentProgram* FragProg = GetFragVariant(P.FragVariants, P.Frag.PatcherId, P.Vert.Program, BlendInfo);
    if (!FragProg)
        return;
    sceGxmSetFragmentProgram(GContext, FragProg);
    GPortProgramBinds++;

    void* FBuf = nullptr;
    if (P.Params && sceGxmReserveFragmentDefaultUniformBuffer(GContext, &FBuf) == 0)
    {
        const float Params[20] = {
            state.AlphaRef, state.CombineScale, state.FogStart, state.FogEnd,
            state.FogColor[0], state.FogColor[1], state.FogColor[2], state.MaskConstant,
            state.BumpScale, state.LumaScale, state.LumaOffset, state.SpecBumpScale,
            state.SpecLumaScale, state.SpecLumaOffset, 0.f, 0.f,
            state.EmissiveColor[0], state.EmissiveColor[1], state.EmissiveColor[2], 0.f};
        SetUniformF(FBuf, P.Params, Params, 20);
    }

    // Bind only active texture units
    if (state.Texture) BindGxmTexture(0, state.Texture, state.ClampU || state.ProjectorFB >= 0, state.ClampV || state.ProjectorFB >= 0);
    if (state.Lightmap) BindGxmTexture(1, state.Lightmap, true, true);
    if (state.Texture2) BindGxmTexture(2, state.Texture2, false, false);
    if (state.MaskTexture) BindGxmTexture(3, state.MaskTexture, state.TerrainWeight != 0, state.TerrainWeight != 0);
    if (state.Emissive) BindGxmTexture(4, state.Emissive, false, false);
    if (state.EmissiveMask) BindGxmTexture(5, state.EmissiveMask, false, false);
    if (state.Cube) BindGxmTexture(6, state.Cube, true, true, true);
    if (state.CubeMask) BindGxmTexture(7, state.CubeMask, false, false);
    if (state.Gradient) BindGxmTexture(8, state.Gradient, true, true);
    if (state.EnvTexture) BindGxmTexture(9, state.EnvTexture, false, false);
    if (state.Detail) BindGxmTexture(10, state.Detail, false, false);
    if (state.Opacity) BindGxmTexture(11, state.Opacity, false, false);
    if (state.DiffuseEnv) BindGxmTexture(12, state.DiffuseEnv, true, true, state.DiffuseEnvCube);
    if (state.Bump) BindGxmTexture(13, state.Bump, false, false);
    if (state.SpecEnv) BindGxmTexture(14, state.SpecEnv, true, true, state.SpecEnvCube);
    if (state.SpecMask) BindGxmTexture(15, state.SpecMask, false, false);

    // Prepare indices first to know 16-bit vs 32-bit index source
    SceGxmIndexFormat IdxFmt = SCE_GXM_INDEX_FORMAT_U16;
    const void* IdxPtr = nullptr;
    if (!geometry.IndexData)
    {
        if (geometry.FirstVertex + Count <= 65536 && GLinearIndices)
        {
            IdxFmt = SCE_GXM_INDEX_FORMAT_U16;
            IdxPtr = GLinearIndices + geometry.FirstVertex;
        }
        else
        {
            uint32_t* Out = static_cast<uint32_t*>(ScratchAlloc(static_cast<size_t>(Count) * 4, 4));
            for (int i = 0; i < Count; i++)
                Out[i] = static_cast<uint32_t>(geometry.FirstVertex + i);
            IdxFmt = SCE_GXM_INDEX_FORMAT_U32;
            IdxPtr = Out;
        }
    }
    else if (geometry.IndexBuffer && !geometry.BaseVertex)
    {
        FBuffer* B = static_cast<FBuffer*>(geometry.IndexBuffer);
        if (geometry.IndexSize == 4 && B->NarrowMem.Ptr)
        {
            IdxFmt = SCE_GXM_INDEX_FORMAT_U16;
            IdxPtr = static_cast<const uint8_t*>(B->NarrowMem.Ptr) + geometry.FirstIndex * 2;
        }
        else if (B->Mem.Ptr)
        {
            IdxFmt = geometry.IndexSize == 4 ? SCE_GXM_INDEX_FORMAT_U32 : SCE_GXM_INDEX_FORMAT_U16;
            IdxPtr = static_cast<const uint8_t*>(B->Mem.Ptr) + geometry.FirstIndex * geometry.IndexSize;
        }
    }
    else
    {
        const uint32_t Base = geometry.BaseVertex;
        uint32_t Highest = 0;
        if (geometry.IndexSize == 4)
        {
            const uint32_t* In = static_cast<const uint32_t*>(geometry.IndexData);
            for (int i = 0; i < Count; i++)
                Highest = std::max(Highest, In[i] + Base);
            if (Highest <= 0xffff)
            {
                uint16_t* Out = static_cast<uint16_t*>(ScratchAlloc(static_cast<size_t>(Count) * 2, 4));
                for (int i = 0; i < Count; i++)
                    Out[i] = static_cast<uint16_t>(In[i] + Base);
                IdxFmt = SCE_GXM_INDEX_FORMAT_U16;
                IdxPtr = Out;
            }
            else
            {
                uint32_t* Out = static_cast<uint32_t*>(ScratchAlloc(static_cast<size_t>(Count) * 4, 4));
                for (int i = 0; i < Count; i++)
                    Out[i] = In[i] + Base;
                IdxFmt = SCE_GXM_INDEX_FORMAT_U32;
                IdxPtr = Out;
            }
        }
        else
        {
            const uint16_t* In = static_cast<const uint16_t*>(geometry.IndexData);
            if (Base == 0)
            {
                uint16_t* Out = static_cast<uint16_t*>(ScratchAlloc(static_cast<size_t>(Count) * 2, 4));
                memcpy(Out, In, static_cast<size_t>(Count) * 2);
                IdxFmt = SCE_GXM_INDEX_FORMAT_U16;
                IdxPtr = Out;
            }
            else
            {
                for (int i = 0; i < Count; i++)
                    Highest = std::max(Highest, static_cast<uint32_t>(In[i]) + Base);
                if (Highest <= 0xffff)
                {
                    uint16_t* Out = static_cast<uint16_t*>(ScratchAlloc(static_cast<size_t>(Count) * 2, 4));
                    for (int i = 0; i < Count; i++)
                        Out[i] = static_cast<uint16_t>(In[i] + Base);
                    IdxFmt = SCE_GXM_INDEX_FORMAT_U16;
                    IdxPtr = Out;
                }
                else
                {
                    uint32_t* Out = static_cast<uint32_t*>(ScratchAlloc(static_cast<size_t>(Count) * 4, 4));
                    for (int i = 0; i < Count; i++)
                        Out[i] = static_cast<uint32_t>(In[i]) + Base;
                    IdxFmt = SCE_GXM_INDEX_FORMAT_U32;
                    IdxPtr = Out;
                }
            }
        }
    }
    if (!IdxPtr)
        return;

    const SceGxmIndexSource IdxSrc = IdxFmt == SCE_GXM_INDEX_FORMAT_U32 ? SCE_GXM_INDEX_SOURCE_INDEX_32BIT : SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
    void* StreamPtrs[MaxStreams] = {};
    SceGxmVertexStream GxmStreams[MaxStreams] = {};
    const int NumStreams = std::min(geometry.NumStreams, MaxStreams);
    for (int i = 0; i < NumStreams; i++)
    {
        const Stream& From = geometry.Streams[i];
        GxmStreams[i].stride = static_cast<unsigned short>(From.Stride);
        GxmStreams[i].indexSource = IdxSrc;
        if (From.Buffer)
            StreamPtrs[i] = static_cast<FBuffer*>(From.Buffer)->Mem.Ptr;
        else if (From.Data && From.Bytes > 0)
        {
            void* Copy = ScratchAlloc(From.Bytes, 16);
            memcpy(Copy, From.Data, From.Bytes);
            StreamPtrs[i] = Copy;
            GPortVertexBytes += From.Bytes;
        }
    }

    SceGxmVertexAttribute Attrs[AttribCount];
    unsigned int AttrCount = 0;
    for (int a = 0; a < AttribCount; a++)
    {
        if (P.AttrReg[a] < 0)
            continue;
        const AttribSource& From = geometry.Attribs[a];
        if (From.Stream >= NumStreams || !StreamPtrs[From.Stream])
            continue;
        SceGxmVertexAttribute& A = Attrs[AttrCount++];
        A.streamIndex = static_cast<unsigned short>(From.Stream);
        A.offset = static_cast<unsigned short>(From.Offset);
        A.regIndex = static_cast<unsigned short>(P.AttrReg[a]);
        switch (From.Type)
        {
        case AttribType::Float2: A.format = SCE_GXM_ATTRIBUTE_FORMAT_F32; A.componentCount = 2; break;
        case AttribType::Float3: A.format = SCE_GXM_ATTRIBUTE_FORMAT_F32; A.componentCount = 3; break;
        case AttribType::Color: A.format = SCE_GXM_ATTRIBUTE_FORMAT_U8N; A.componentCount = 4; break;
        default: AttrCount--; break;
        }
    }

    SceGxmVertexProgram* VertProg = GetVertVariant(P.VertVariants, P.Vert.PatcherId, Attrs, AttrCount, GxmStreams, NumStreams);
    if (!VertProg)
        return;
    sceGxmSetVertexProgram(GContext, VertProg);

    // Upload vertex uniforms AFTER sceGxmSetVertexProgram (GXM reserves buffer for the bound vertex program)
    float Matrix[16];
    memcpy(Matrix, state.Matrix, sizeof(Matrix));
    const float ViewScale = GCurrentTarget ? GCurrentTarget->Scale : 1.f;
    for (int Col = 0; Col < 4; Col++)
    {
        Matrix[Col * 4 + 0] += Matrix[Col * 4 + 3] / (GViewportW * ViewScale);
        Matrix[Col * 4 + 1] -= Matrix[Col * 4 + 3] / (GViewportH * ViewScale);
    }
    const int ZBias = state.ZBias ? state.ZBias : (state.ProjectorFB >= 0 ? 1 : 0);
    float ZPull = 0.f;
    if (ZBias)
    {
        const bool bPerspective = state.Matrix[3] != 0.f || state.Matrix[7] != 0.f || state.Matrix[11] != 0.f;
        if (bPerspective)
            ZPull = DepthBiasScale() * static_cast<float>(ZBias);
        else
        {
            const float Step = FlatDepthBiasStep * static_cast<float>(ZBias);
            for (int Col = 0; Col < 4; Col++)
                Matrix[Col * 4 + 2] -= Step * Matrix[Col * 4 + 3];
        }
    }

    void* VBuf = nullptr;
    if (sceGxmReserveVertexDefaultUniformBuffer(GContext, &VBuf) == 0)
    {
        SetUniformF(VBuf, P.Matrix, Matrix, 16, true);
        SetUniformF(VBuf, P.Tint, state.Tint, 4);
        if (P.Rows)
        {
            float Rows[80];
            SplitUV(state.UV, Rows + 0);
            SplitUV(state.UV2, Rows + 8);
            SplitUV(state.MaskUV, Rows + 16);
            SplitUV(state.EmissiveUV, Rows + 24);
            SplitUV(state.EmissiveMaskUV, Rows + 32);
            SplitUV(state.CubeMaskUV, Rows + 40);
            SplitUV(state.DetailUV, Rows + 48);
            SplitUV(state.OpacityUV, Rows + 56);
            SplitUV(state.BumpUV, Rows + 64);
            SplitUV(state.SpecMaskUV, Rows + 72);
            SetUniformF(VBuf, P.Rows, Rows, 80);
        }
        if (P.Flip)
        {
            const float Flip[4] = {1.f, ZPull, state.FogStart, state.FogEnd};
            SetUniformF(VBuf, P.Flip, Flip, 4);
        }
        const VertexWork& W = state.Work;
        SetUniformF(VBuf, P.LocalToWorld, W.LocalToWorld, 16, true);
        SetUniformF(VBuf, P.LocalToCamera, W.LocalToCamera, 16, true);
        SetUniformF(VBuf, P.CameraToWorld, W.CameraToWorld, 16, true);
        if (P.Eye)
        {
            const float Eye[4] = {W.Eye[0], W.Eye[1], W.Eye[2], 0.f};
            SetUniformF(VBuf, P.Eye, Eye, 4);
        }
        if (P.Ambient)
        {
            const float Ambient[4] = {W.Ambient[0], W.Ambient[1], W.Ambient[2], 0.f};
            SetUniformF(VBuf, P.Ambient, Ambient, 4);
        }
        SetUniformF(VBuf, P.GlobalColor, W.GlobalColor, 4);
        if (P.Lights && F.Lights > 0)
        {
            float Lights[MaxLights * 20] = {};
            for (int i = 0; i < W.NumLights && i < F.Lights; i++)
            {
                const Light& L = W.Lights[i];
                const float Rows[20] = {L.Position[0], L.Position[1], L.Position[2], static_cast<float>(L.Type),
                    L.Direction[0], L.Direction[1], L.Direction[2], L.Range,
                    L.SpotDirection[0], L.SpotDirection[1], L.SpotDirection[2], L.CosTheta,
                    L.Color[0], L.Color[1], L.Color[2], L.CosPhi, L.A0, L.A1, L.A2, 0.f};
                memcpy(Lights + i * 20, Rows, sizeof(Rows));
            }
            SetUniformF(VBuf, P.Lights, Lights, static_cast<unsigned int>(F.Lights * 20));
        }
        if (P.Terrain)
        {
            float Terrain[8];
            memcpy(Terrain, W.TerrainU, 16);
            memcpy(Terrain + 4, W.TerrainV, 16);
            SetUniformF(VBuf, P.Terrain, Terrain, 8);
        }
        if (P.Proj)
        {
            float Proj[24] = {};
            memcpy(Proj + 0, W.ProjS, 16);
            memcpy(Proj + 4, W.ProjT, 16);
            memcpy(Proj + 8, W.ProjQ, 16);
            memcpy(Proj + 12, W.GradS, 16);
            memcpy(Proj + 16, W.GradT, 16);
            memcpy(Proj + 20, W.ProjectorAxis, 12);
            SetUniformF(VBuf, P.Proj, Proj, 24);
        }
        if (P.Gen)
        {
            float Gen[64] = {};
            const EnvGen* Gens[4] = {&W.CubeGen, &W.DiffuseGen, &W.SpecGen, &W.CoordsGen};
            for (int g = 0; g < 4; g++)
            {
                float* Out = Gen + g * 16;
                Out[0] = Gens[g]->Normal ? 1.f : 0.f;
                Out[1] = Gens[g]->World ? 1.f : 0.f;
                Out[2] = Gens[g]->Sphere ? 1.f : 0.f;
                for (int Col = 0; Col < 3; Col++)
                    for (int Row = 0; Row < 3; Row++)
                        Out[4 + Col * 4 + Row] = Gens[g]->HasMatrix ? Gens[g]->Matrix[Row * 3 + Col] : (Row == Col ? 1.f : 0.f);
            }
            SetUniformF(VBuf, P.Gen, Gen, 64);
        }
        if (P.EnvUV)
        {
            const float EnvUV[8] = {W.EnvUV[0], W.EnvUV[1], W.EnvUV[2], W.EnvUV[3], W.EnvUV[4], W.EnvUV[5], 0.f, 0.f};
            SetUniformF(VBuf, P.EnvUV, EnvUV, 8);
        }
    }

    for (int i = 0; i < NumStreams; i++)
        if (StreamPtrs[i])
            sceGxmSetVertexStream(GContext, i, StreamPtrs[i]);

    sceGxmDraw(GContext, PrimMode(geometry.Primitive), IdxFmt, IdxPtr, Count);
}

void port::gfx::vgl::EndFrame(bool show)
{
    if (!GScreenClears.empty())
    {
        if (GCurrentTarget)
        {
            CloseScene();
            GCurrentTarget = nullptr;
        }
        FlushScreenClears();
    }
    CloseScene();
    if (GOpen && show)
    {
        const unsigned long long SwapStart = sceKernelGetProcessTimeWide();
        {
            FPortZone Zone(PZ_Present);
            sceGxmPadHeartbeat(&GDisplaySurface[GBackBuffer], GDisplaySync[GBackBuffer]);
            FDisplayData Data{GDisplayColorAlloc[GBackBuffer].Ptr};
            sceGxmDisplayQueueAddEntry(GDisplaySync[GFrontBuffer], GDisplaySync[GBackBuffer], &Data);
            GFrontBuffer = GBackBuffer;
            GBackBuffer = (GBackBuffer + 1) % DisplayBuffers;
        }
        VitaLogSwap(sceKernelGetProcessTimeWide() - SwapStart);
        // Advance scratch ring and drain oldest deferred free slot
        GScratchSlot = (GScratchSlot + 1) % DisplayBuffers;
        GScratchUsed = 0;
        GDeferredSlot = (GDeferredSlot + 1) % DeferredRings;
        DrainDeferredSlot(GDeferredSlot);
    }
}

void port::gfx::vgl::ReleaseFreed()
{
    if (!GOpen)
        return;
    CloseScene();
    sceGxmFinish(GContext);
    for (int i = 0; i < DeferredRings; i++)
        DrainDeferredSlot(i);
    // Temporarily boost CPU/Bus to 444/222 MHz during level load; PrepareFrame() drops back to 333/166 MHz after 5 frames
    scePowerSetArmClockFrequency(444);
    scePowerSetBusClockFrequency(222);
    GLoadBoosted = true;
    GFramesSinceBoost = 0;
    VitaLog("VitaGxm: flushed deferred frees (cdram free %u KB, ram free %u KB)",
        static_cast<unsigned>(GVramPool.FreeBytes() / 1024), static_cast<unsigned>(GRamPool.FreeBytes() / 1024));
}

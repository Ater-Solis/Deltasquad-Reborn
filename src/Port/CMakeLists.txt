# the engine side the port shares with the Vita host: client, viewports, render device, audio and movies.
set(PORT_COMMON
    Common/UnPortClient.cpp
    Common/PortAutoTest.cpp
    Common/PortAiTrace.cpp
    Common/UnPortAudio.cpp
    Common/UnPortMovie.cpp
    Common/UnPortRenderDevice.cpp
    Movie/XmvMovie.cpp
    Audio/I3DL2Reverb.cpp
)

if(VITA)
    add_library(PortDrv STATIC
        ${PORT_COMMON}
        Vita/VitaApp.cpp
        Vita/VitaAudio.cpp
        Vita/VitaGxm.cpp
        Vita/VitaGfxThread.cpp
        Vita/VitaLog.cpp
        Vita/HardwareShaderCg.cpp
        Vita/ShaderPack.cpp
    )
    target_include_directories(PortDrv PUBLIC Inc Movie Audio)
    target_link_libraries(PortDrv PUBLIC Core Engine vitashark SceShaccCgExt mathneon taihen_stub SceShaccCg_stub
        SceKernelDmacMgr_stub SceGxm_stub SceDisplay_stub SceCommonDialog_stub SceAppMgr_stub SceCtrl_stub SceRtc_stub SceAudio_stub SceTouch_stub)
endif()

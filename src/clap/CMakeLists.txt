set(CLAP_SOURCES
    clap_entry.cpp
    clap_fx_plugin.cpp
    clap_plugin.cpp
    clap_params.cpp
    param_table.cpp
    clap_note_ports.cpp
    clap_state.cpp
    clap_audio_ports.cpp
    clap_tail.cpp
    clap_latency.cpp
    preset_bank.cpp
    preset_codec.cpp
    preset_paths.cpp
    gui_common.cpp
)

# Exactly one GUI backend implements the gui_backend_* seam declared in
# gui_backend.h. Anything else (macOS, BSDs, ...) gets gui_stub.cpp, which
# reports the GUI as unsupported until a native backend exists.
if(CMAKE_SYSTEM_NAME MATCHES "Linux")
list(APPEND CLAP_SOURCES gui_x11.cpp)
elseif(CMAKE_SYSTEM_NAME MATCHES "Windows")
list(APPEND CLAP_SOURCES gui_win32.cpp)
else()
list(APPEND CLAP_SOURCES gui_stub.cpp)
endif()

# Common properties shared by both synth and FX plugin targets.
function(emt_clap_target target_name output_name plugin_define synth_define fx_define)
    add_library(${target_name} SHARED ${CLAP_SOURCES})

    target_include_directories(${target_name}
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${PROJECT_SOURCE_DIR}/extern/clap/include
    )

    target_link_libraries(${target_name} PRIVATE core common ara_plugin)

    # Define which plugin(s) this .clap file exposes.
    target_compile_definitions(${target_name} PRIVATE
        EMT_PLUGIN_SYNTH=${synth_define}
        EMT_PLUGIN_FX=${fx_define}
    )

    set_target_properties(${target_name} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        OUTPUT_NAME ${output_name}
        SUFFIX ".clap"
        PREFIX ""
    )

    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        set_target_properties(${target_name} PROPERTIES
            LINK_FLAGS "/STACK:16777216"
        )
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_target_properties(${target_name} PROPERTIES
            LINK_FLAGS "-Wl,--stack=0x1000000"
        )
    endif()

    target_link_libraries(${target_name} PRIVATE user32 gdi32)
endfunction()

# Build two separate .clap files so DAWs see each plugin individually.
emt_clap_target(mamba_synth EmTSynth 1 1 0)
emt_clap_target(mamba_fx EmTFx 1 0 1)

if(CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_link_libraries(mamba_synth PRIVATE ${X11_LIBRARIES})
    target_link_libraries(mamba_fx PRIVATE ${X11_LIBRARIES})
    target_include_directories(mamba_synth PRIVATE ${X11_INCLUDE_DIR})
    target_include_directories(mamba_fx PRIVATE ${X11_INCLUDE_DIR})
    install(TARGETS mamba_synth DESTINATION lib/clap)
    install(TARGETS mamba_fx DESTINATION lib/clap)
elseif(CMAKE_SYSTEM_NAME MATCHES "Darwin")
    install(TARGETS mamba_synth DESTINATION /Library/Audio/Plug-Ins/CLAP)
    install(TARGETS mamba_fx DESTINATION /Library/Audio/Plug-Ins/CLAP)
elseif(CMAKE_SYSTEM_NAME MATCHES "Windows")
    install(TARGETS mamba_synth DESTINATION "C:/Program Files/Common Files/CLAP")
    install(TARGETS mamba_fx DESTINATION "C:/Program Files/Common Files/CLAP")
endif()

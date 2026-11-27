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

add_library(mamba_synth SHARED ${CLAP_SOURCES})

target_include_directories(mamba_synth
PRIVATE
${CMAKE_CURRENT_SOURCE_DIR}/..
${PROJECT_SOURCE_DIR}/extern/clap/include
)

target_link_libraries(mamba_synth PRIVATE core common ara_plugin)

set_target_properties(mamba_synth PROPERTIES
CXX_VISIBILITY_PRESET hidden
VISIBILITY_INLINES_HIDDEN ON
)

if(CMAKE_SYSTEM_NAME MATCHES "Linux")
find_package(X11 REQUIRED)
target_link_libraries(mamba_synth PRIVATE ${X11_LIBRARIES})
target_include_directories(mamba_synth PRIVATE ${X11_INCLUDE_DIR})
set_target_properties(mamba_synth PROPERTIES
OUTPUT_NAME "EmTSynth"
SUFFIX ".clap"
PREFIX ""
)
install(TARGETS mamba_synth DESTINATION lib/clap)
elseif(CMAKE_SYSTEM_NAME MATCHES "Darwin")
set_target_properties(mamba_synth PROPERTIES
OUTPUT_NAME "EmTSynth"
SUFFIX ""
PREFIX ""
)
install(TARGETS mamba_synth DESTINATION /Library/Audio/Plug-Ins/CLAP)
elseif(CMAKE_SYSTEM_NAME MATCHES "Windows")
set_target_properties(mamba_synth PROPERTIES
OUTPUT_NAME "EmTSynth"
SUFFIX ".clap"
PREFIX ""
)
# 16 MB stack reserve so clap-validator child processes (one per test)
# inherit enough stack for SSMWeights + SSMBlock working set.
# The plugin DLL's /STACK doesn't apply to the validator's children.
if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    set_target_properties(mamba_synth PROPERTIES
    LINK_FLAGS "/STACK:16777216"
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_target_properties(mamba_synth PROPERTIES
    LINK_FLAGS "-Wl,--stack=0x1000000"
    )
endif()
target_link_libraries(mamba_synth PRIVATE user32 gdi32)
install(TARGETS mamba_synth DESTINATION "C:/Program Files/Common Files/CLAP")
endif()

# Shared test helpers (tests/fixtures/*). Header-only, no GTest dependency.
add_library(test_fixtures INTERFACE)
target_include_directories(test_fixtures INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

include(GoogleTest)

# Needed for std::thread in test_conditioning.cpp and test_ara.cpp.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Test executables get warnings but keep C++ exceptions/RTTI: GTest needs
# exceptions, and several fixtures use throwing APIs (std::filesystem).
# MSVC targets get a 16 MB stack: SSMWeights is ~4 MB at max config while
# the default 1 MB stack is too small.
function(emt_add_test target)
    cmake_parse_arguments(PARSE_ARGV 1 EMT_TEST "" "" "DISCOVER_PROPERTIES")
    add_executable(${target} ${EMT_TEST_UNPARSED_ARGUMENTS})
    target_link_libraries(${target} PRIVATE
        core common test_fixtures GTest::gtest GTest::gtest_main)
    target_compile_options(${target} PRIVATE ${EMT_WARN_FLAGS})
    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_link_options(${target} PRIVATE "/STACK:16777216")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_link_options(${target} PRIVATE "-Wl,--stack=0x1000000")
    endif()
    if(EMT_TEST_DISCOVER_PROPERTIES)
        gtest_discover_tests(${target} PROPERTIES ${EMT_TEST_DISCOVER_PROPERTIES})
    else()
        gtest_discover_tests(${target})
    endif()
endfunction()

emt_add_test(test_ssm_block test_ssm_block.cpp)

emt_add_test(test_weight_loader test_weight_loader.cpp)

emt_add_test(test_conditioning
    test_conditioning.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/preset_bank.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/preset_codec.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/preset_paths.cpp)
target_link_libraries(test_conditioning PRIVATE Threads::Threads)
target_include_directories(test_conditioning PRIVATE
    ${PROJECT_SOURCE_DIR}/extern/clap/include)

emt_add_test(test_param_table
    test_param_table.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/param_table.cpp)
target_include_directories(test_param_table PRIVATE
    ${PROJECT_SOURCE_DIR}/extern/clap/include)

# GUI dispatch pins link the fallback stub backend (no display needed) plus
# preset_paths.cpp for get_preset_directory (referenced, never called here).
emt_add_test(test_gui
    test_gui.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/gui_common.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/gui_stub.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/preset_paths.cpp)
target_include_directories(test_gui PRIVATE
    ${PROJECT_SOURCE_DIR}/extern/clap/include)

# Optimization level for the benchmark translation unit.  The root
# CMakeLists already sets -O3 -mavx2 -mfma (or /O2 /arch:AVX2) in the Release
# flags, and target_compile_options appends *after* those - so this is a
# deliberate belt-and-braces repeat of the optimization level, not an
# override of the ISA flags (which are not optimization-level flags and
# cannot be cancelled by a later -O3).  The measured cost lives in `core`,
# which is compiled with the Release flags above.
if(MSVC)
    set(_MAMBA_BENCH_OPT_FLAGS /O2)
else()
    set(_MAMBA_BENCH_OPT_FLAGS -O3)
endif()

add_executable(benchmark_ssm_block benchmark_ssm_block.cpp)
target_link_libraries(benchmark_ssm_block PRIVATE core common)
target_compile_options(benchmark_ssm_block PRIVATE
    ${EMT_WARN_FLAGS} ${_MAMBA_BENCH_OPT_FLAGS})
if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    target_link_options(benchmark_ssm_block PRIVATE "/STACK:16777216")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_options(benchmark_ssm_block PRIVATE "-Wl,--stack=0x1000000")
endif()

emt_add_test(test_dsp_helpers test_dsp_helpers.cpp)

emt_add_test(test_stability test_stability.cpp)

# Audio-thread vs main-thread stress (TSan target; see test_rt_stress.cpp).
emt_add_test(test_rt_stress test_rt_stress.cpp)
target_link_libraries(test_rt_stress PRIVATE Threads::Threads)

# Stage 03 acceptance: MXCSR restore + per-instance conditioning.
emt_add_test(test_rt_safety test_rt_safety.cpp)

# Stage 05: state save -> load -> save byte-equality (E3).
emt_add_test(test_state_roundtrip
    test_state_roundtrip.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_state.cpp)
target_link_libraries(test_state_roundtrip PRIVATE Threads::Threads)
target_include_directories(test_state_roundtrip PRIVATE
    ${PROJECT_SOURCE_DIR}/extern/clap/include)

# Recurrence kernel pins (F1 §a extraction): coefficients, per-element and
# per-head arithmetic bit-identical to the pre-extraction inline loop, slice
# isolation, and decay for every clamped pole.
emt_add_test(test_recurrence_kernel test_recurrence_kernel.cpp)

# CLAP state extension: value round-trip, byte-identical re-save, prime-byte reads
emt_add_test(test_clap_state
    test_clap_state.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_fx_plugin.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_plugin.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/param_table.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_audio_ports.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_latency.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_state.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_params.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_note_ports.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_tail.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/gui_common.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/gui_stub.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/preset_paths.cpp)
target_link_libraries(test_clap_state PRIVATE Threads::Threads)
target_include_directories(test_clap_state PRIVATE
    ${PROJECT_SOURCE_DIR}/extern/clap/include)

emt_add_test(test_realtime_safety
    test_realtime_safety.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_fx_plugin.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/param_table.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_audio_ports.cpp
    ${PROJECT_SOURCE_DIR}/src/clap/clap_latency.cpp)
target_include_directories(test_realtime_safety PRIVATE
    ${PROJECT_SOURCE_DIR}/extern/clap/include)

emt_add_test(test_cpp_parity test_cpp_parity.cpp)

# Generate parity vectors automatically during build if Python3 is available,
# ensuring tests run locally without manual pre-generation steps.
if(Python3_FOUND)
    add_custom_target(generate_parity_vectors
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/reference_mamba3.py --generate --output-dir ${CMAKE_CURRENT_BINARY_DIR}
        BYPRODUCTS
            ${CMAKE_CURRENT_BINARY_DIR}/parity_test_weights.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_expected.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_multilayer_weights.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_multilayer_expected.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_train4070_weights.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_train4070_expected.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_extreme_dt_weights.bin
            ${CMAKE_CURRENT_BINARY_DIR}/parity_extreme_dt_expected.bin
        COMMENT "Generating C++ parity test vectors via reference_mamba3.py"
    )
    add_dependencies(test_cpp_parity generate_parity_vectors)
endif()

emt_add_test(test_ara test_ara.cpp)
target_link_libraries(test_ara PRIVATE ara_plugin Threads::Threads)

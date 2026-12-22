cmake_minimum_required(VERSION 3.10)
project(nilm_c C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(nilm STATIC
    src/nilm.c
    src/nilm_preprocess.c
    src/nilm_detect.c
    src/nilm_recognize.c
    src/nilm_templates.c
    src/nilm_util.c
)
target_include_directories(nilm PUBLIC include PRIVATE src)

if(MSVC)
    target_compile_options(nilm PRIVATE /W3 /O2 /utf-8)
else()
    target_compile_options(nilm PRIVATE -Wall -Wextra -O2
        -finput-charset=UTF-8 -fexec-charset=UTF-8)
endif()

add_executable(nilm_app app/main.c)
target_link_libraries(nilm_app PRIVATE nilm)

if(NOT MSVC)
    target_link_libraries(nilm_app PRIVATE m)
endif()

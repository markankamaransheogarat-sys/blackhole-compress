cmake_minimum_required(VERSION 3.22.1)
project("bh_native" C)

add_library(
    bh_native
    SHARED
    bh_cmix.c
    bh_jni.c
)

target_link_libraries(
    bh_native
    m
    log
)

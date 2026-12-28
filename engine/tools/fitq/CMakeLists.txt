set(TARGET llama-fitq)
add_executable(${TARGET} allocate.cpp allocate.h encode.cpp encode.h fitq.cpp measure.cpp measure.h moments.cpp moments.h source.cpp source.h temperature.cpp temperature.h)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

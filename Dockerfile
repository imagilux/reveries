ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:7.2.1-complete

FROM ${ROCM_IMAGE} AS build
ARG LLAMA_CPP=13449
ARG GPU_TARGETS=gfx1201
ARG JOBS
ENV HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm CMAKE_PREFIX_PATH=/opt/rocm
RUN apt-get update && apt-get install -y --no-install-recommends cmake libssl-dev
COPY --from=node:24-slim /usr/local/ /usr/local/
WORKDIR /src
RUN curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/b${LLAMA_CPP}.tar.gz" | tar xz --strip-components=1
COPY engine/ ./
COPY llama.cpp.patch ./
RUN patch -p1 -F0 < llama.cpp.patch
COPY delta-net.patch ./
RUN patch -p1 -F0 < delta-net.patch
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DGGML_HIP=ON -DAMDGPU_TARGETS="${GPU_TARGETS}" -DGGML_OPENMP=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_BUILD_NUMBER="${LLAMA_CPP}" -DLLAMA_BUILD_COMMIT=reveries \
    && cmake --build build -j"${JOBS:-$(nproc)}" --target llama-server llama-perplexity llama-fitq \
    && test -f build/ui/apps/chat/dist/index.html \
    && mkdir /app && cp -a build/bin/llama-server build/bin/llama-perplexity build/bin/llama-fitq build/bin/*.so* /app/

FROM build AS test
ARG JOBS
RUN cmake -S . -B build -DLLAMA_BUILD_TESTS=ON \
    && cmake --build build -j"${JOBS:-$(nproc)}" --target test-io-engine test-kv-tier test-kv-paging test-draft-vocab test-draft-control \
        test-gpu-options test-moe-cache-ops test-backend-sched test-llama-archs test-backend-ops test-fitq
COPY card/ card/
RUN /opt/rocm/llvm/bin/clang++ -std=c++17 -O2 -Iggml/include card/gdn-check.cpp -Lbuild/bin -lggml -lggml-base \
        -Wl,-rpath,/src/build/bin -Wl,--allow-shlib-undefined -o build/bin/gdn-check
CMD ["sh", "tests/test-reveries.sh"]

FROM ${ROCM_IMAGE}
COPY --from=build /app /app
ENV LD_LIBRARY_PATH=/app
HEALTHCHECK --interval=30s --start-period=120s CMD ["curl", "-fs", "http://localhost:8080/health"]
ENTRYPOINT ["/app/llama-server"]

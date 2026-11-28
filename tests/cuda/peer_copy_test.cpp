// tests/cuda/peer_copy_test.cpp - an ordered pair's device-to-device copies, over the peer access the engine enables,
// return the source bytes exactly: the gate Volta P2P runs behind. Skips (77) with fewer than two cards.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr size_t kBytes = (4u << 20) + 64;   // not a round size: an off-by-an-alignment copy shows

bool pair_exact(int a, int b, std::string& err) {
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can) {
        err = "the driver does not allow access";
        return false;
    }
    if (cudaSetDevice(a) != cudaSuccess) { err = "cudaSetDevice"; cudaGetLastError(); return false; }
    const cudaError_t en = cudaDeviceEnablePeerAccess(b, 0);
    if (en != cudaSuccess && en != cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        err = std::string("cudaDeviceEnablePeerAccess: ") + cudaGetErrorString(en);
        return false;
    }
    void* da = nullptr;
    void* db = nullptr;
    bool ok = cudaMalloc(&da, kBytes) == cudaSuccess;
    if (ok) ok = cudaSetDevice(b) == cudaSuccess && cudaMalloc(&db, kBytes) == cudaSuccess;
    if (!ok) { cudaGetLastError(); err = "cudaMalloc"; }
    std::vector<unsigned char> want(kBytes), got(kBytes);
    if (ok) {
        for (size_t i = 0; i < kBytes; ++i) want[i] = (unsigned char) ((i * 131u + (unsigned) a * 17u + (unsigned) b) >> 3);
        ok = cudaSetDevice(a) == cudaSuccess && cudaMemcpy(da, want.data(), kBytes, cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) { cudaGetLastError(); err = "cudaMemcpy host to device"; }
    }
    for (int mode = 0; ok && mode < 2; ++mode) {
        // 0: the expert tiers' peer copy; 1: the plain device-to-device copy (the verify plan's)
        ok = cudaSetDevice(b) == cudaSuccess && cudaMemset(db, 0, kBytes) == cudaSuccess && cudaSetDevice(a) == cudaSuccess;
        const cudaError_t ce = !ok ? cudaSuccess
                              : mode == 0 ? cudaMemcpyPeerAsync(db, b, da, a, kBytes)
                                          : cudaMemcpyAsync(db, da, kBytes, cudaMemcpyDeviceToDevice);
        if (!ok || ce != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(got.data(), db, kBytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = mode == 0 ? "cudaMemcpyPeerAsync" : "cudaMemcpyAsync";
            ok = false;
            break;
        }
        if (std::memcmp(want.data(), got.data(), kBytes) != 0) {
            size_t at = 0;
            while (at < kBytes && want[at] == got[at]) ++at;
            err = std::string(mode == 0 ? "cudaMemcpyPeerAsync" : "cudaMemcpyAsync") + " differs at byte " +
                  std::to_string(at) + " (" + std::to_string((unsigned) want[at]) + " != " +
                  std::to_string((unsigned) got[at]) + ")";
            ok = false;
        }
    }
    if (da != nullptr) { (void) cudaSetDevice(a); (void) cudaFree(da); }
    if (db != nullptr) { (void) cudaSetDevice(b); (void) cudaFree(db); }
    (void) cudaSetDevice(a);
    (void) cudaDeviceDisablePeerAccess(b);
    cudaGetLastError();
    return ok;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) {
        std::printf("peer_copy_test: fewer than two GPUs, skipped\n");
        return 77;
    }
    int failures = 0;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
            if (a == b) continue;
            std::string err;
            if (!pair_exact(a, b, err)) {
                std::printf("FAIL pair %d -> %d: %s\n", a, b, err.c_str());
                ++failures;
            }
        }
    if (failures == 0) std::printf("peer_copy_test: every ordered pair is byte-exact\n");
    return failures == 0 ? 0 : 1;
}

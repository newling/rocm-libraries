// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// While HIPBLASLT_TEST_MOCK_FOUR_XCDS is set, every caller in the process,
// including hipBLASLt, sees four XCDs. This lets an eight-XCD gfx950 check that
// work stealing compiled for eight queues is rejected. CMake links this file
// only where the executable's definition replaces libamdhip64's.

#include <hip/hip_runtime_api.h>

#include <cstdlib>
#include <dlfcn.h>

extern "C" hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attribute, int device)
{
    if(attribute == hipDeviceAttributeNumberOfXccs && std::getenv("HIPBLASLT_TEST_MOCK_FOUR_XCDS"))
    {
        *value = 4;
        return hipSuccess;
    }

    static const auto real = reinterpret_cast<decltype(&hipDeviceGetAttribute)>(
        dlsym(RTLD_NEXT, "hipDeviceGetAttribute"));
    return real ? real(value, attribute, device) : hipErrorNotInitialized;
}
